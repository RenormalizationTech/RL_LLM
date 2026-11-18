"""One gated CPU random-tiny native-state interoperability probe, never RL training."""

import os

for _key, _value in {
    "CUDA_VISIBLE_DEVICES": "-1",
    "ROCR_VISIBLE_DEVICES": "-1",
    "HF_HUB_OFFLINE": "1",
    "TRANSFORMERS_OFFLINE": "1",
    "HF_DATASETS_OFFLINE": "1",
    "HF_HUB_DISABLE_TELEMETRY": "1",
    "TOKENIZERS_PARALLELISM": "false",
    "OMP_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "NUMEXPR_NUM_THREADS": "1",
}.items():
    os.environ[_key] = _value

import hashlib
import importlib.metadata
import json
import math
import random
import sys
import time
import traceback
from pathlib import Path

WORKSPACE = Path("/home/angkunwu/Documents/RL_LLM")
OUTPUT = WORKSPACE / "artifacts/t9-cpu-recovery/native-layouts-v1"
APPROVAL = WORKSPACE / "results/reviews/t9_cpu_c0_execution_approval.json"
STARTED = time.monotonic()
OUTPUT_CAP = 16 * 1024 * 1024
WRITTEN = 0
OUTPUT_OWNED = False
DIAGNOSTICS = []


def network_guard(event, args):
    if event in ("socket.connect", "socket.getaddrinfo", "socket.bind"):
        raise RuntimeError("Network prohibited in C0")


sys.addaudithook(network_guard)


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def encode(value):
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False
    ).encode()


def save(name, raw):
    global WRITTEN
    assert type(raw) is bytes and "/" not in name and "\\" not in name
    assert time.monotonic() - STARTED < 180
    assert WRITTEN + len(raw) <= OUTPUT_CAP - 65536
    with (OUTPUT / name).open("xb") as handle:
        handle.write(raw)
    WRITTEN += len(raw)
    return {"bytes": len(raw), "sha256": digest(raw)}


def remember(label, **values):
    """Own bounded immutable diagnostic JSON before an assertion can discard context."""
    raw = encode(dict(label=label, **values))
    assert len(raw) <= 4096 and len(DIAGNOSTICS) < 64
    assert sum(len(x.encode("ascii")) for x in DIAGNOSTICS) + len(raw) <= 32768
    DIAGNOSTICS.append(raw.decode("ascii"))


def observed_keys(value):
    assert isinstance(value, dict) and len(value) <= 64
    assert all(type(key) is str and len(key) <= 256 for key in value)
    return sorted(value)


def require_native_keys(label, value, expected, **metadata):
    remember(label, expected_keys=sorted(expected), observed_keys=observed_keys(value), **metadata)
    assert set(value) == set(expected), label


def record_failure(error):
    # Rejected preflight must never append evidence to an older invocation's directory.
    if OUTPUT_OWNED and OUTPUT.is_dir():
        failure = {
            "status": "failed_original_preserved",
            "error": error[-16000:],
            "wall_seconds": time.monotonic() - STARTED,
            "partial_files": sorted(p.name for p in OUTPUT.iterdir()),
            "diagnostic_records_json": tuple(DIAGNOSTICS),
        }
        save("failure.json", encode(failure))


def preflight():
    global OUTPUT_OWNED
    assert Path.cwd().resolve() == WORKSPACE and not OUTPUT.exists()
    assert sys.prefix == str(WORKSPACE / ".venv-t9-cpu-recovery")
    gate = json.loads(APPROVAL.read_bytes())
    assert gate["decision"] == "approve_one_C0_CPU_native_layout_original"
    assert gate["source_sha256"] == digest(Path(__file__).read_bytes())
    assert gate["output"] == str(OUTPUT) and gate["attempts"] == 1
    assert gate["wall_seconds"] == 180 and gate["output_bytes_cap"] == OUTPUT_CAP
    for path, expected in gate["input_sha256"].items():
        assert digest((WORKSPACE / path).read_bytes()) == expected, path
    prepared = json.loads(
        (WORKSPACE / "results/reviews/t9_cpu_environment_preparation.json").read_bytes()
    )
    versions = {
        name: importlib.metadata.version(name) for name in prepared["distribution_versions"]
    }
    assert versions == prepared["distribution_versions"]
    site = Path(sys.prefix) / "lib/python3.13/site-packages"
    for name, expected in prepared["source_matches_pinned_CPU_probe"].items():
        assert digest((site / name).read_bytes()) == expected, name
    for name, expected in gate["Qwen_source_sha256"].items():
        assert digest((site / name).read_bytes()) == expected, name
    assert "torch" not in sys.modules
    OUTPUT.mkdir(exist_ok=False)
    OUTPUT_OWNED = True
    return gate, versions


def main():
    gate, versions = preflight()
    # Native imports occur only after the complete gate/source/CPU/offline preflight.
    import numpy as np
    import torch
    from peft import LoraConfig, get_peft_model
    from safetensors.torch import load as native_load
    from safetensors.torch import save as native_save
    from transformers import Qwen3Config, Qwen3ForCausalLM

    sys.path.insert(0, str(WORKSPACE))
    from tools.t9_cpu_recovery.leaf_contracts import ADAPTER, named_layout
    from tools.t9_cpu_recovery.safetensors_bytes import validate_safetensors_bytes
    from tools.t9_cpu_recovery.state_bytes import FrozenStateContext, validate_state_bytes

    assert torch.version.cuda is None and not torch.cuda.is_initialized()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.set_default_dtype(torch.float32)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(20261130)
    model_config = {
        "vocab_size": 101,
        "hidden_size": 32,
        "intermediate_size": 64,
        "num_hidden_layers": 1,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 8,
        "hidden_act": "silu",
        "max_position_embeddings": 4096,
        "initializer_range": 0.02,
        "rms_norm_eps": 1e-6,
        "use_cache": True,
        "tie_word_embeddings": True,
        "rope_theta": 10000.0,
        "rope_scaling": None,
        "attention_bias": False,
        "use_sliding_window": False,
        "sliding_window": 4096,
        "max_window_layers": 28,
        "layer_types": ["full_attention"],
        "attention_dropout": 0.0,
        "pad_token_id": 0,
        "eos_token_id": 1,
        "bos_token_id": None,
    }
    config = Qwen3Config(**model_config)
    config._attn_implementation = "eager"
    base = Qwen3ForCausalLM(config).to(device="cpu", dtype=torch.float32)
    pristine = {n: p.detach().clone().contiguous() for n, p in base.state_dict().items()}
    records, native_keys = [], []

    def same_bits(left, right):
        assert left.device.type == right.device.type == "cpu"
        if left.dtype != right.dtype or left.shape != right.shape:
            return False
        a = left.detach().contiguous().reshape(-1).view(torch.uint8)
        b = right.detach().contiguous().reshape(-1).view(torch.uint8)
        return torch.equal(a, b)

    def tensor_file(name, tensors, layout):
        remember(
            "native_tensor_metadata",
            filename=name,
            tensors={
                n: dict(shape=list(t.shape), dtype=str(t.dtype), device=str(t.device))
                for n, t in tensors.items()
            },
        )
        owned = {n: t.detach().clone().contiguous() for n, t in tensors.items()}
        for tensor in owned.values():
            assert tensor.device.type == "cpu" and tensor.dtype == torch.float32
            assert bool(torch.isfinite(tensor).all())
        raw = native_save(owned, metadata=None)
        ref = save(name, raw)
        validated = validate_safetensors_bytes(raw, ref, layout)
        reloaded = native_load(raw)
        assert set(reloaded) == set(owned)
        for n, value in owned.items():
            actual = reloaded[n]
            assert actual.dtype == value.dtype and actual.shape == value.shape
            assert same_bits(actual, value)
        records.append(
            {
                "file": name,
                "ref": ref,
                "tensor_count": len(owned),
                "layout_sha256": validated.layout_sha256,
                "semantic_sha256": validated.semantic_sha256,
            }
        )

    tensor_file("probe-base.safetensors", pristine, named_layout("base"))
    peft_config = LoraConfig(
        r=2,
        lora_alpha=4,
        lora_dropout=0.0,
        bias="none",
        target_modules=["q_proj", "v_proj"],
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(base, peft_config)
    with torch.no_grad():
        for n, p in model.named_parameters():
            if "lora_B" in n:
                p.fill_(0.15)
    trainable = sorted((n, p) for n, p in model.named_parameters() if p.requires_grad)
    assert [(n, tuple(p.shape)) for n, p in trainable] == sorted(ADAPTER)
    assert all(p.device.type == "cpu" and p.dtype == torch.float32 for p in model.parameters())
    frozen = {n: p.detach().clone() for n, p in model.named_parameters() if not p.requires_grad}
    initial_adapter = {n: p.detach().clone() for n, p in trainable}
    optimizer = torch.optim.AdamW(
        [p for _, p in trainable],
        lr=0.003,
        betas=(0.9, 0.999),
        eps=1e-8,
        weight_decay=0.0,
        amsgrad=False,
        foreach=False,
        fused=False,
        maximize=False,
        capturable=False,
        differentiable=False,
    )
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1, gamma=0.8, last_epoch=-1)
    random.seed(20261201)
    np.random.seed(20261201)
    torch.manual_seed(20261201)
    sampler = torch.Generator(device="cpu").manual_seed(20261202)
    losses, files = [], {}

    def capture(step):
        cursor = {
            "schema_version": 2,
            "kind": "t9cpu_cursor_v2",
            "next_update_index": step,
            "data_cursor": 0,
            "sampler_cursor": 0,
            "rollout_calls": 0,
            "scripted_provider_calls": 0,
            "trainer_global_step": step,
            "trainer_private_step": 0,
            "num_input_tokens_seen": 0,
            "scheduler_steps": step,
            "optimizer_steps": step,
        }
        py, nr = random.getstate(), np.random.get_state()
        tr, sr = torch.get_rng_state().tolist(), sampler.get_state().tolist()
        assert type(py) is tuple and len(py) == 3 and py[0] == 3
        assert type(nr) is tuple and len(nr) == 5 and nr[0] == "MT19937"
        assert nr[1].dtype == np.uint32 and nr[1].shape == (624,)
        rng = {
            "schema_version": 2,
            "kind": "t9cpu_rng_v2",
            "python": {
                "version": py[0],
                "mt_state": list(py[1]),
                "gauss_hex_or_null": None if py[2] is None else py[2].hex(),
            },
            "numpy": {
                "algorithm": nr[0],
                "keys": nr[1].tolist(),
                "position": nr[2],
                "has_gauss": nr[3],
                "cached_gauss_hex": nr[4].hex(),
            },
            "torch_cpu": {"device": "cpu", "state_u8": tr},
            "sampler_torch_cpu": {"device": "cpu", "state_u8": sr},
        }
        context = FrozenStateContext(
            "t9cpu-state-context-v1", step, encode(cursor), len(tr), len(sr)
        )
        float_fields = {"lr", "initial_lr", "betas", "eps", "weight_decay"}
        flags = {
            "amsgrad",
            "foreach",
            "fused",
            "maximize",
            "capturable",
            "differentiable",
            "decoupled_weight_decay",
        }
        remember(
            "native_optimizer_groups",
            step=step,
            expected_keys=sorted({"params"} | float_fields | flags),
            observed_group_keys=[observed_keys(g) for g in optimizer.param_groups],
        )
        assert len(optimizer.param_groups) == 1
        group = optimizer.param_groups[0]
        require_native_keys(
            "native_optimizer_group", group, {"params"} | float_fields | flags, step=step
        )
        remember(
            "native_parameter_order",
            step=step,
            expected=[n for n, _ in trainable],
            observed=[
                next((n for n, expected in trainable if expected is p), "FOREIGN")
                for p in group["params"]
            ],
        )
        assert len(group["params"]) == 4
        assert all(
            p is expected for p, (_, expected) in zip(group["params"], trainable, strict=True)
        )
        normalized = {k: group[k] for k in flags}
        for key in float_fields - {"betas"}:
            assert type(group[key]) is float and math.isfinite(group[key])
            normalized[key + "_hex"] = group[key].hex()
        assert type(group["betas"]) is tuple and len(group["betas"]) == 2
        assert all(type(x) is float and math.isfinite(x) for x in group["betas"])
        normalized["betas_hex"] = [x.hex() for x in group["betas"]]
        opt = {
            "schema_version": 2,
            "kind": "t9cpu_optimizer_v2",
            "param_names": [n for n, _ in trainable],
            "step_count": step,
            "group": normalized,
        }
        state = scheduler.state_dict()
        expected_scheduler = {
            "step_size",
            "gamma",
            "base_lrs",
            "last_epoch",
            "_step_count",
            "_is_initial",
            "_get_lr_called_within_step",
            "_last_lr",
        }
        require_native_keys(
            "native_scheduler",
            state,
            expected_scheduler,
            step=step,
        )
        sch = {"schema_version": 2, "kind": "t9cpu_scheduler_v2"}
        for key, value in state.items():
            if key in ("base_lrs", "_last_lr"):
                assert type(value) is list and all(type(x) is float for x in value)
                sch[key + "_hex"] = [x.hex() for x in value]
            elif key == "gamma":
                assert type(value) is float
                sch["gamma_hex"] = value.hex()
            else:
                sch[key] = value
        moments = {}
        remember(
            "native_optimizer_state_count",
            step=step,
            observed=len(optimizer.state),
            expected=4 if step else 0,
        )
        assert len(optimizer.state) == (4 if step else 0)
        for name, parameter in trainable:
            if not step:
                assert parameter not in optimizer.state
                continue
            st = optimizer.state[parameter]
            require_native_keys(
                "native_parameter_moments",
                st,
                {"exp_avg", "exp_avg_sq", "step"},
                step=step,
                parameter=name,
                metadata={
                    k: dict(shape=list(t.shape), dtype=str(t.dtype), device=str(t.device))
                    if type(t) is torch.Tensor
                    else dict(type=type(t).__name__)
                    for k, t in st.items()
                },
            )
            for key, tensor in st.items():
                assert type(tensor) is torch.Tensor
                assert tensor.dtype == torch.float32 and tensor.device.type == "cpu"
                assert tensor.shape == (() if key == "step" else parameter.shape)
                if key == "step":
                    assert tensor.item() == step
                moments[key + "::" + name] = tensor.detach().clone()
        tensor_file(
            f"probe-adapter-step{step}.safetensors", dict(trainable), named_layout("adapter")
        )
        tensor_file(
            f"probe-optimizer-step{step}.safetensors",
            moments,
            named_layout("optimizer", logical_step=step),
        )
        for kind, value in (
            ("optimizer", opt),
            ("scheduler", sch),
            ("cursor", cursor),
            ("rng", rng),
        ):
            raw = encode(value)
            name = f"probe-{kind}-step{step}.json"
            ref = save(name, raw)
            leaf = validate_state_bytes(raw, ref, kind, context)
            assert leaf.runtime_compatibility_unassessed and not leaf.restore_authorized
            files[name] = ref
        native_keys.append(
            {
                "step": step,
                "optimizer_group": sorted(group),
                "scheduler": sorted(state),
                "moment_entries": sorted(moments),
                "torch_rng_bytes": len(tr),
                "sampler_rng_bytes": len(sr),
                "optimizer_lr_hex": group["lr"].hex(),
            }
        )

    capture(0)
    ids = torch.tensor([[3, 4, 5, 6]], dtype=torch.int64, device="cpu")
    mask = torch.ones_like(ids)
    model.train()
    for step in (1, 2, 3):
        optimizer.zero_grad(set_to_none=True)
        loss = model(input_ids=ids, attention_mask=mask, labels=ids, use_cache=False).loss
        assert bool(torch.isfinite(loss))
        loss.backward()
        assert all(p.grad is not None and bool(torch.isfinite(p.grad).all()) for _, p in trainable)
        assert any(bool((p.grad != 0).any()) for _, p in trainable)
        optimizer.step()
        scheduler.step()
        assert all(same_bits(p, frozen[n]) for n, p in model.named_parameters() if n in frozen)
        assert any(not same_bits(p, initial_adapter[n]) for n, p in trainable)
        losses.append(float(loss.detach()))
        capture(step)
    assert not torch.cuda.is_initialized() and torch.get_num_threads() == 1
    report = {
        "schema_version": 1,
        "status": "passed_native_layout_interop_only",
        "source_sha256": gate["source_sha256"],
        "execution_approval_sha256": digest(APPROVAL.read_bytes()),
        "versions": versions,
        "model_config": model_config,
        "attention": "eager",
        "seeds": {"model": 20261130, "training": 20261201, "sampler": 20261202},
        "native_keys": native_keys,
        "diagnostic_records_json": tuple(DIAGNOSTICS),
        "tensor_files": records,
        "state_files": files,
        "ordinary_CE_losses": losses,
        "base_frozen_all_steps": True,
        "threads": 1,
        "GPU_initialized": False,
        "wall_seconds": time.monotonic() - STARTED,
        "limits": [
            "Random tiny ordinary CE only; no trained project adapter or RL/model-quality result.",
            "No restoration, RNG prediction, Trainer/GRPO/G4, generation or crash recovery.",
            "Native self-produced artifacts only; static RNG native validity remains unassessed.",
        ],
    }
    save("report.json", encode(report))
    print(
        json.dumps(
            {
                "status": report["status"],
                "files": len(list(OUTPUT.iterdir())),
                "bytes": WRITTEN,
                "wall_seconds": report["wall_seconds"],
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    try:
        main()
    except BaseException:
        try:
            record_failure(traceback.format_exc())
        except BaseException:
            pass
        raise
