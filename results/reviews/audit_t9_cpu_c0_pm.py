"""Independent stdlib audit of one original native interoperability run, no rerun."""

import hashlib
import json
import math
import struct
from pathlib import Path


def H(raw):
    return hashlib.sha256(raw).hexdigest()


def C(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True,
                      allow_nan=False).encode()


def unique(pairs):
    obj = {}
    for key, value in pairs:
        assert key not in obj
        obj[key] = value
    return obj


def main():
    root = Path("artifacts/t9-cpu-recovery/native-layouts-v1")
    supervision_path = Path("artifacts/t9-cpu-recovery/c0-supervision-v1.json")
    supervision = json.loads(supervision_path.read_bytes())
    report = json.loads((root / "report.json").read_bytes())
    gate_path = Path("results/reviews/t9_cpu_c0_execution_approval.json")
    gate = json.loads(gate_path.read_bytes())
    assert supervision["status"] == "passed" and supervision["child_exit"] == 0
    assert supervision["child_reaped"] and supervision["attempts"] == 1
    assert supervision["elapsed_seconds"] < 180 and supervision["log_bytes"] <= 32768
    assert supervision["gate_sha256"] == report["execution_approval_sha256"] == H(gate_path.read_bytes())
    assert report["source_sha256"] == gate["source_sha256"]
    assert H(Path(gate["source"]).read_bytes()) == gate["source_sha256"]
    assert H(Path(gate["supervisor"]).read_bytes()) == gate["supervisor_sha256"]
    for name, expected in gate["input_sha256"].items():
        assert H(Path(name).read_bytes()) == expected, name
    assert set(p.name for p in root.iterdir()) == set(supervision["inventory"])
    total = 0
    for name, ref in supervision["inventory"].items():
        path = root / name
        assert path.is_file() and not path.is_symlink()
        raw = path.read_bytes()
        assert len(raw) == ref["bytes"] and H(raw) == ref["sha256"]
        total += len(raw)
    assert total + supervision["log_bytes"] + supervision_path.stat().st_size < 16777216
    design = json.loads(Path("results/reviews/t9_cpu_leaf_validation_stage_design.json").read_bytes())
    shapes = {role: {n: tuple(s) for n, s in design["tensor_roles"][role + ".safetensors"]["keys_shapes"].items()}
              for role in ("base", "adapter")}
    tensor_checks = []
    for record in report["tensor_files"]:
        name = record["file"]
        raw = (root / name).read_bytes()
        size = struct.unpack("<Q", raw[:8])[0]
        assert 2 <= size <= 65536
        header = json.loads(raw[8:8 + size], object_pairs_hook=unique)
        if "__metadata__" in header:
            assert header.pop("__metadata__") == {}
        payload = raw[8 + size:]
        if name == "probe-base.safetensors":
            expected = shapes["base"]
        elif name.startswith("probe-adapter"):
            expected = shapes["adapter"]
        else:
            step = int(name.split("step")[1].split(".")[0])
            expected = {} if step == 0 else {k + "::" + n: (() if k == "step" else s)
                        for n, s in shapes["adapter"].items() for k in ("step", "exp_avg", "exp_avg_sq")}
        assert set(header) == set(expected) and record["tensor_count"] == len(expected)
        slices, semantic, values = [], [], {}
        for n in sorted(expected):
            entry = header[n]
            assert set(entry) == {"dtype", "shape", "data_offsets"}
            assert entry["dtype"] == "F32" and tuple(entry["shape"]) == expected[n]
            a, b = entry["data_offsets"]
            count = math.prod(expected[n])
            assert 0 <= a < b <= len(payload) and b - a == 4 * count
            blob = payload[a:b]
            vals = tuple(x[0] for x in struct.iter_unpack("<f", blob))
            assert len(vals) == count and all(math.isfinite(x) for x in vals)
            if n.startswith("exp_avg_sq::"):
                assert all(x >= 0 for x in vals)
            if n.startswith("step::"):
                assert vals == (float(step),)
            values[n] = blob
            slices.append((a, b))
            semantic.append(dict(name=n, dtype="F32", shape=list(expected[n]), data_sha256=H(blob)))
        cursor = 0
        for a, b in sorted(slices):
            assert a == cursor
            cursor = b
        assert cursor == len(payload)
        if name == "probe-base.safetensors":
            assert values["lm_head.weight"] == values["model.embed_tokens.weight"]
        assert H(b"t9cpu-tensor-semantic-v1\0" + C(semantic)) == record["semantic_sha256"]
        tensor_checks.append(dict(name=name, count=len(header), finite_scalars=sum(len(x) // 4 for x in values.values())))
    assert len(tensor_checks) == 9 and len(report["state_files"]) == 16
    rate = .003
    for step, native in enumerate(report["native_keys"]):
        assert native["step"] == step and native["optimizer_lr_hex"] == rate.hex()
        for kind in ("optimizer", "scheduler", "cursor", "rng"):
            name = f"probe-{kind}-step{step}.json"
            raw = (root / name).read_bytes()
            assert H(raw) == report["state_files"][name]["sha256"]
            obj = json.loads(raw, object_pairs_hook=unique)
            assert raw == C(obj) and obj["kind"] == "t9cpu_" + kind + "_v2"
            if kind == "optimizer":
                assert obj["group"]["lr_hex"] == rate.hex() and obj["step_count"] == step
            elif kind == "scheduler":
                assert obj["_last_lr_hex"] == [rate.hex()] and obj["last_epoch"] == step
            elif kind == "cursor":
                assert obj["data_cursor"] == obj["sampler_cursor"] == obj["rollout_calls"] == 0
            else:
                assert len(obj["python"]["mt_state"]) == 625 and len(obj["numpy"]["keys"]) == 624
                assert len(obj["torch_cpu"]["state_u8"]) == native["torch_rng_bytes"] == 5056
                assert len(obj["sampler_torch_cpu"]["state_u8"]) == native["sampler_rng_bytes"] == 5056
        rate *= .8
    assert report["GPU_initialized"] is False and report["threads"] == 1
    assert report["seeds"] == {"model": 20261130, "training": 20261201, "sampler": 20261202}
    assert report["base_frozen_all_steps"] and len(report["ordinary_CE_losses"]) == 3
    assert all(math.isfinite(x) for x in report["ordinary_CE_losses"])
    result = dict(schema_version=1, status="passed", source_sha256=H(Path(__file__).read_bytes()),
                  supervisor_sha256=H(supervision_path.read_bytes()), report_sha256=H((root / "report.json").read_bytes()),
                  input_pins=len(gate["input_sha256"]), inventory_files=len(supervision["inventory"]),
                  tensor_checks=tensor_checks, state_files=16, native_RNG_bytes=5056,
                  limits="Independent stdlib wire/state audit plus executed source assertion evidence. No native rerun, actual resume/RNGrestore/Trainer/GRPO or project training acceptance.")
    with Path("results/reviews/t9_cpu_c0_pm_audit.json").open("x") as handle:
        handle.write(json.dumps(result, indent=2) + "\n")
    print(json.dumps(dict(status="passed", files=26, tensors=9, state_files=16, input_pins=86)))


if __name__ == "__main__":
    main()
