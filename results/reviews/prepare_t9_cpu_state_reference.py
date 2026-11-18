"""Independent literal JSON state vectors; no product parser or numerical imports."""

import hashlib
import json
from pathlib import Path


def encode(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True,
                      allow_nan=False).encode("ascii")


NAMES = sorted([
    "base_model.model.model.layers.0.self_attn.q_proj.lora_A.default.weight",
    "base_model.model.model.layers.0.self_attn.q_proj.lora_B.default.weight",
    "base_model.model.model.layers.0.self_attn.v_proj.lora_A.default.weight",
    "base_model.model.model.layers.0.self_attn.v_proj.lora_B.default.weight",
])


def optimizer(step):
    lr = 0.003
    for _ in range(step):
        lr *= 0.8
    return {
        "schema_version": 2, "kind": "t9cpu_optimizer_v2", "param_names": NAMES,
        "step_count": step,
        "group": {
            "lr_hex": lr.hex(), "initial_lr_hex": (0.003).hex(),
            "betas_hex": [(0.9).hex(), (0.999).hex()], "eps_hex": (1e-8).hex(),
            "weight_decay_hex": (0.0).hex(), "amsgrad": False, "foreach": False,
            "fused": False, "maximize": False, "capturable": False,
            "differentiable": False, "decoupled_weight_decay": True,
        },
    }


def scheduler(step):
    lr = 0.003
    for _ in range(step):
        lr *= 0.8
    return {
        "schema_version": 2, "kind": "t9cpu_scheduler_v2", "step_size": 1,
        "gamma_hex": (0.8).hex(), "base_lrs_hex": [(0.003).hex()],
        "last_epoch": step, "_step_count": step + 1, "_is_initial": False,
        "_get_lr_called_within_step": False, "_last_lr_hex": [lr.hex()],
    }


def cursor(step):
    return {
        "schema_version": 2, "kind": "t9cpu_cursor_v2", "next_update_index": step,
        "data_cursor": step, "sampler_cursor": step,
        "rollout_calls": 0, "scripted_provider_calls": step,
        "trainer_global_step": step, "trainer_private_step": step,
        "num_input_tokens_seen": 0, "scheduler_steps": step, "optimizer_steps": step,
    }


def rng():
    # Synthetic bounded storage only. These are not captured native RNG states.
    return {
        "schema_version": 2, "kind": "t9cpu_rng_v2",
        "python": {"version": 3, "mt_state": [0] * 624 + [624],
                   "gauss_hex_or_null": None},
        "numpy": {"algorithm": "MT19937", "keys": [0] * 624, "position": 624,
                  "has_gauss": 0, "cached_gauss_hex": (0.0).hex()},
        "torch_cpu": {"device": "cpu", "state_u8": [0, 255, 1, 127]},
        "sampler_torch_cpu": {"device": "cpu", "state_u8": [255, 0, 127, 1]},
    }


def main():
    root = Path("artifacts/t9-cpu-recovery/state-reference-v1")
    root.mkdir(parents=True, exist_ok=False)
    vectors = []
    for step in (0, 1, 3):
        for kind, value in (("optimizer", optimizer(step)),
                            ("scheduler", scheduler(step)), ("cursor", cursor(step))):
            raw = encode(value)
            path = root / f"{kind}-step{step}.json"
            path.write_bytes(raw)
            vectors.append({"path": str(path), "kind": kind, "step": step,
                            "bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest(),
                            "expected": "valid_static_schema_only"})
    raw = encode(rng())
    path = root / "rng-synthetic.json"
    path.write_bytes(raw)
    vectors.append({"path": str(path), "kind": "rng", "step": 0,
                    "bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest(),
                    "expected": "valid_static_schema_only_native_compatibility_unassessed"})
    report = {
        "schema_version": 1, "purpose": "independent preimplementation literal vectors",
        "generator_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "native_RNG_or_optimizer_compatibility": False, "vectors": vectors,
        "learning_rates_hex": [optimizer(s)["group"]["lr_hex"] for s in range(4)],
        "note": "Iterative native-float multiplication, not closed-form pow; synthetic RNG bytes are intentionally short and not restorable native states.",
    }
    Path("results/reviews/t9_cpu_state_reference.json").write_text(
        json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
