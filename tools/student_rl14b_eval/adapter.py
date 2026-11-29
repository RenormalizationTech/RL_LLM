"""Read-only final LoRA loading: never deserialize optimizer or restore training RNG."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from tools.student_rl14b import runtime as core
from tools.student_rl14b.contracts import file_sha


def validate_final_state(
    path: Path, expected_manifest_sha256: str, report: dict[str, Any], branch: str = "rlvr"
) -> dict[str, Any]:
    if branch != "rlvr":
        raise ValueError(
            "RLAIF eval needs qualified judge/reviewed branch integration; closed here"
        )
    if file_sha(path / "manifest.json") != expected_manifest_sha256:
        raise ValueError("exact final checkpoint manifest")
    body: dict[str, Any] = json.loads((path / "manifest.json").read_bytes())
    if body["version"] != "student14b-minimal-state-v1" or body["position"] != dict(
        branch=branch, next_update=4
    ):
        raise ValueError("finalstep4 only; no earlier/best checkpoint")
    b = body["bindings"]
    if (
        b.get("branch") != branch
        or b.get("initial_adapter") != core.INITIAL
        or b.get("protocol") != core.FIXED[core.PROTOCOL]
        or b.get("clarification") != core.FIXED[core.CLARIFICATION]
    ):
        raise ValueError("branch/protocol/initial binding")
    if report.get("memory_decision") != "passed":
        raise ValueError("finished branch memory must pass")
    if (
        report.get("status"),
        report.get("updates"),
        report.get("optimizer_steps"),
        report.get("final_step4_only"),
    ) != ("RLVR_four_update_complete", 4, 4, True):
        raise ValueError("finished four-update branch required")
    if (
        Path(report["final_state"]).resolve() != path.resolve()
        or report.get("final_adapter_sha256") != body["adapter_sha256"]
        or report.get("initial_adapter_sha256") != core.INITIAL
    ):
        raise ValueError("report/final state/initial identity")
    expected = {"adapter.safetensors", "optimizer.pt", "rng.safetensors", "rng.json"}
    if set(body["files_sha256"]) != expected:
        raise ValueError("checkpoint file inventory")
    # Hash integrity only. optimizer.pt is NEVER unpickled or loaded.
    for name, sha in body["files_sha256"].items():
        if file_sha(path / name) != sha:
            raise ValueError("checkpoint bytes changed")
    return body


def copy_frozen_adapter(model: Any, path: Path, expected_sha256: str) -> None:
    import torch
    from safetensors.torch import load_file

    from tools.student_rl14b.state import adapter_hash, tensor_hash

    tensors = load_file(str(path), device="cpu")
    ps = {n: p for n, p in model.named_parameters() if "lora_" in n}
    if set(ps) != set(tensors) or tensor_hash(tensors) != expected_sha256:
        raise ValueError("trained LoRA exact names/semantic hash")
    if any(
        t.dtype != torch.float32
        or p.dtype != torch.float32
        or t.shape != p.shape
        or not bool(torch.isfinite(t).all())
        for (n, t) in tensors.items()
        for p in (ps[n],)
    ):
        raise ValueError("FP32 finite LoRA shapes required")
    with torch.no_grad():
        for name, t in tensors.items():
            ps[name].copy_(t)
    model.requires_grad_(False)
    model.eval()
    if (
        any(p.requires_grad or p.grad is not None for p in model.parameters())
        or adapter_hash(model) != expected_sha256
    ):
        raise ValueError("read-only adapter load identity")


def load_runtime(args: Any, body: dict[str, Any]) -> tuple[Any, Any, Any]:
    """Future exact eval grant ONLY. Unlike old runner, trained B may be nonzero."""
    import os

    from tools.student_feasibility import runtime_14b_r3 as accepted

    audit = json.loads(
        (core.ROOT / "results/reviews/model_cache_audit_qwen3_14b_v1.json").read_bytes()
    )
    if (
        args.snapshot.resolve() != Path(audit["snapshot"]).resolve()
        or args.snapshot.name != accepted.REVISION
    ):
        raise ValueError("pinned14B snapshot")
    for row in audit["files"]:
        if file_sha(args.snapshot / row["name"]) != row["sha256"]:
            raise ValueError("cache17 integrity")
    os.environ.update(
        CUDA_VISIBLE_DEVICES=accepted.GPU_UUID,
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        TOKENIZERS_PARALLELISM="false",
    )
    accepted.gpu_preflight(args.output)
    torch = accepted.initialize_cuda(args)
    import importlib

    peft: Any = importlib.import_module("peft")
    transformers: Any = importlib.import_module("transformers")

    tokenizer = transformers.AutoTokenizer.from_pretrained(
        args.snapshot, local_files_only=True, trust_remote_code=False
    )
    import hashlib

    preflight = json.loads(
        (core.ROOT / "results/reviews/t7_14b_tokenizer_preflight_v1.json").read_bytes()
    )
    if (
        hashlib.sha256(tokenizer.chat_template.encode()).hexdigest()
        != preflight["chat_template_sha256"]
    ):
        raise ValueError("original T14 template identity")
    model = transformers.AutoModelForCausalLM.from_pretrained(
        args.snapshot,
        local_files_only=True,
        trust_remote_code=False,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        device_map=None,
    )
    model.to("cuda:0")
    model = peft.PeftModel.from_pretrained(
        model, core.INITIAL_DIR, is_trainable=False, autocast_adapter_dtype=True
    )
    if accepted.adapter_state_hash(model) != core.INITIAL:
        raise ValueError("original a56 architecture/config binding")
    copy_frozen_adapter(model, args.final_state / "adapter.safetensors", body["adapter_sha256"])
    structure = accepted.adapter_structure(torch, model, require_grad=False)
    if (structure["tensor_count"], structure["parameter_count"]) != (320, 10485760):
        raise ValueError("320 FP32 LoRA tensors")
    if any(p.dtype != torch.bfloat16 for n, p in model.named_parameters() if "lora_" not in n):
        raise ValueError("frozen BF16 base")
    model.gradient_checkpointing_disable()
    model.config.use_cache = True
    return torch, model, tokenizer
