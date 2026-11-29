"""Small exact staged state save/load; no retry, recovery graph, or base checkpoint."""

from __future__ import annotations

import hashlib
import json
import random
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from safetensors.torch import load_file, save_file
from torch import nn

from tools.student_rl14b.contracts import Position, canonical, file_sha


def adapter_tensors(model: nn.Module) -> dict[str, torch.Tensor]:
    return {
        n: p.detach().cpu().contiguous().clone()
        for n, p in sorted(model.named_parameters())
        if "lora_" in n
    }


def tensor_hash(values: dict[str, torch.Tensor]) -> str:
    h = hashlib.sha256()
    for n, t in sorted(values.items()):
        t = t.detach().cpu().contiguous()
        h.update(canonical([n, str(t.dtype), list(t.shape)]))
        h.update(t.reshape(-1).view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def adapter_hash(model: nn.Module) -> str:
    return tensor_hash(adapter_tensors(model))


def optimizer_hash(opt: torch.optim.Optimizer) -> str:
    state = opt.state_dict()
    tensors = {}
    for index, values in state["state"].items():
        for key, value in values.items():
            tensors[f"{index}/{key}"] = (
                value if isinstance(value, torch.Tensor) else torch.tensor(value)
            )
    return hashlib.sha256(
        canonical(state["param_groups"]) + tensor_hash(tensors).encode()
    ).hexdigest()


def _tuples(value: Any) -> Any:
    return tuple(_tuples(v) for v in value) if isinstance(value, list) else value


def save(
    path: Path,
    model: nn.Module,
    opt: torch.optim.Optimizer,
    position: Position,
    bindings: dict[str, str],
) -> dict[str, Any]:
    path.mkdir(parents=True, exist_ok=False)
    save_file(adapter_tensors(model), str(path / "adapter.safetensors"))
    torch.save(opt.state_dict(), path / "optimizer.pt")
    rng = {"cpu": torch.get_rng_state()}
    device = next(model.parameters()).device
    if device.type == "cuda":
        rng["cuda"] = torch.cuda.get_rng_state(device)
    save_file(rng, str(path / "rng.safetensors"))
    ns = np.random.get_state()
    (path / "rng.json").write_bytes(
        canonical(
            dict(python=random.getstate(), numpy=[ns[0], ns[1].tolist(), ns[2], ns[3], ns[4]])
        )
    )
    body = dict(
        version="student14b-minimal-state-v1",
        bindings=bindings,
        position=asdict(position),
        adapter_sha256=adapter_hash(model),
        optimizer_sha256=optimizer_hash(opt),
        files_sha256={p.name: file_sha(p) for p in sorted(path.iterdir())},
    )
    (path / "manifest.json").write_bytes(canonical(body))
    return body


def load(
    path: Path, model: nn.Module, opt: torch.optim.Optimizer, bindings: dict[str, str]
) -> Position:
    body = json.loads((path / "manifest.json").read_bytes())
    if body["version"] != "student14b-minimal-state-v1" or body["bindings"] != bindings:
        raise ValueError("state protocol/source/branch bindings")
    if set(body["files_sha256"]) != {
        "adapter.safetensors",
        "optimizer.pt",
        "rng.safetensors",
        "rng.json",
    }:
        raise ValueError("state file set")
    for name, sha in body["files_sha256"].items():
        if file_sha(path / name) != sha:
            raise ValueError("state hash mismatch")
    tensors = load_file(str(path / "adapter.safetensors"))
    ps = dict(model.named_parameters())
    if (
        set(tensors) != set(adapter_tensors(model))
        or tensor_hash(tensors) != body["adapter_sha256"]
    ):
        raise ValueError("adapter names/hash")
    if any(t.dtype != ps[n].dtype or t.shape != ps[n].shape for n, t in tensors.items()):
        raise ValueError("adapter shape/dtype")
    with torch.no_grad():
        for n, t in tensors.items():
            ps[n].copy_(t)
    opt.load_state_dict(torch.load(path / "optimizer.pt", weights_only=True, map_location="cpu"))
    if optimizer_hash(opt) != body["optimizer_sha256"]:
        raise ValueError("optimizer restored identity")
    rng = load_file(str(path / "rng.safetensors"))
    torch.set_rng_state(rng["cpu"])
    device = next(model.parameters()).device
    if device.type == "cuda":
        torch.cuda.set_rng_state(rng["cuda"], device)
    elif "cuda" in rng:
        raise ValueError("cross-device RNG restore unsupported")
    other = json.loads((path / "rng.json").read_bytes())
    random.setstate(_tuples(other["python"]))
    ns = other["numpy"]
    np.random.set_state((ns[0], np.asarray(ns[1], dtype=np.uint32), ns[2], ns[3], ns[4]))
    return Position(**body["position"])
