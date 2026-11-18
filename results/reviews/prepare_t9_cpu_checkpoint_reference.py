"""Static checkpoint packets from old tiny artifacts; no native imports or recovery."""

import hashlib
import json
from pathlib import Path


def C(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True,
                      allow_nan=False).encode()


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def ref(raw):
    return dict(bytes=len(raw), sha256=sha(raw))


def main():
    native = Path("artifacts/t9-cpu-recovery/native-layouts-v1")
    report = json.loads((native / "report.json").read_bytes())
    tensors = {r["file"]: r for r in report["tensor_files"]}
    base = tensors["probe-base.safetensors"]["semantic_sha256"]
    config_path = Path("artifacts/t9-cpu-recovery/config-reference-v1/config-0.json")
    config = config_path.read_bytes()
    root = Path("artifacts/t9-cpu-recovery/checkpoint-reference-v1")
    root.mkdir(exist_ok=False)
    vectors = []
    for step in (0, 3):
        output = root / f"step{step}"
        output.mkdir()
        files = {"config.json": config, "base.safetensors": (native / "probe-base.safetensors").read_bytes()}
        for kind, suffix in (("adapter", "safetensors"), ("optimizer", "safetensors"),
                             ("optimizer", "json"), ("scheduler", "json"), ("rng", "json"),
                             ("cursor", "json")):
            files[kind + "." + suffix] = (native / f"probe-{kind}-step{step}.{suffix}").read_bytes()
        assert len(files) == 8
        adapter = tensors[f"probe-adapter-step{step}.safetensors"]["semantic_sha256"]
        policy_body = dict(config_sha256=sha(config), base_tensor_sha256=base,
                           adapter_tensor_sha256=adapter)
        policy = sha(b"t9cpu-policy-state-v1\0" + C(policy_body))
        # Deliberately unresolved graph refs, never executable recovery authority.
        produced = None if step == 0 else dict(
            prepared_update=dict(bytes=2, sha256="1" * 64, object_id="2" * 64),
            step_intent=dict(bytes=2, sha256="3" * 64, object_id="4" * 64),
            reward_vector_sha256="5" * 64)
        manifest = dict(schema_version=2, kind="checkpoint", run_id="cpu-leaf-software",
                        logical_step=step, policy_snapshot_sha256=policy,
                        frozen_base_tensor_sha256=base, reference_tensor_sha256=base,
                        files={name: ref(raw) for name, raw in files.items()}, produced_by=produced)
        raw = C(manifest)
        expected = dict(**ref(raw), object_id=sha(b"rl-llm/t9cpu/checkpoint/v2\0" + raw))
        for name, blob in files.items():
            (output / name).write_bytes(blob)
        (output / "checkpoint.json").write_bytes(raw)
        vectors.append(dict(root=str(output), logical_step=step, expected_manifest_ref=expected,
                            expected_frozen_base_semantic_sha256=base,
                            expected_policy_body=policy_body, expected_policy_sha256=policy,
                            native_RNG_lengths=dict(torch_cpu=5056, sampler_torch_cpu=5056),
                            expected_cursor_ref=ref(files["cursor.json"]),
                            file_refs={name: ref(blob) for name, blob in files.items()},
                            graph_verification="unassessed; step3 producerrefs unresolved",
                            restoration_or_training_authorized=False))
    result = dict(schema_version=1, scope="Static supplied-byte checkpoints only; existing tiny CE software artifacts",
                  generator_sha256=sha(Path(__file__).read_bytes()),
                  input_sha256={str(p): sha(p.read_bytes()) for p in [native / "report.json", config_path,
                    Path("results/reviews/t9_cpu_c0_acceptance.json"), Path("results/reviews/t9_cpu_config_reference.json")]},
                  vectors=vectors, native_or_model_calls=0, production_rows=False,
                  authority="No S0graph/G4proof/native RNG restore/training authority; never executable checkpoints.")
    with Path("results/reviews/t9_cpu_checkpoint_reference.json").open("x") as handle:
        handle.write(json.dumps(result, indent=2) + "\n")
    print(json.dumps(dict(vectors=2, base_semantic_sha256=base,
                          checkpoint_ids=[v["expected_manifest_ref"]["object_id"] for v in vectors])))


if __name__ == "__main__":
    main()
