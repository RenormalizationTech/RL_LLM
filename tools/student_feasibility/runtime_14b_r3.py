"""T14 execution helpers, separate from immutable 4B runners.

Importing this module loads no training stack or data.

GPU entrypoints require a root-issued, source/input-pinned grant. This is an
execution consistency check, not a cryptographic authority or a job scheduler.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import importlib.metadata
import importlib.util
import json
import os
import re
import subprocess
import sys
import traceback
from collections import Counter
from pathlib import Path
from typing import Any

GIB = 1024**3
GPU_UUID = "GPU-aa216da4-ec97-3a00-c0e0-1d658433b27e"
REVISION = "40c069824f4251a91eefaf281ebe4c544efd3e18"
ROOT = Path(__file__).resolve().parents[2]
REVIEW = ROOT / "results/reviews"
EVIDENCE = (
    "t7_14b_r3_scientific_decision_brief_v1.json",
    "t7_14b_protocol_r3_adoption_v1.json",
    "t7_14b_feasibility_protocol_v1r3_draft.json",
    "t7_14b_selection_preflight_acceptance_v1.json",
    "student14b_cpu_proof_acceptance_v2.json",
    "t7_14b_feasibility_protocol_v1r2.json",
    "t7_14b_feasibility_protocol_v1r2_clarification_v1.json",
    "t7_14b_feasibility_protocol_v1r2_clarification_v2.json",
    "t7_14b_protocol_acceptance_v1.json",
    "t7_14b_protocol_acceptance_addendum_v1.json",
    "t7_14b_selection_v1.json",
    "t7_14b_tokenizer_preflight_v1.json",
    "model_cache_audit_qwen3_14b_v1.json",
    "t7_decode_semantics_addendum_v3.json",
    "student14b_cpu_integration_proof_v2.json",
    "student14b_cpu_integration_proof_source_science_review_v1.json",
)
SOURCES = tuple(
    ROOT / "tools/student_feasibility" / n
    for n in (
        "runtime_14b_r3.py",
        "gpu_kernel_14b.py",
        "gpu_probe_14b_r3.py",
        "matched_autograd_14b_r3.py",
        "smoke_14b_r3.py",
        "behavior_14b_r3.py",
    )
)
PROTOCOL_VERSION = "t7-14b-feasibility-v1"
SELECTION_VERSION = "t7-14b-selection-v1"
SAMPLING_NAMESPACE = "t7-14b-sampling-v1"
SYSTEM_MESSAGE_SHA256 = "993dc3dccab4c5a8669f6e3327c3def32caa5a357e4c218489fabedb63b149c7"
FROZEN_INPUTS = {
    "t7_14b_r3_scientific_decision_brief_v1.json": (
        "62a6a0f66a1f857d4d0d1d568bb78bb6fee2c545b39878db85e33c66babf32ea"
    ),
    "t7_14b_protocol_r3_adoption_v1.json": (
        "76b960a209d0b421e80250c19e8e8762cadc8cfc0f5acf1c08e289f20237b514"
    ),
    "t7_14b_feasibility_protocol_v1r3_draft.json": (
        "456c533e8ccb97ef81fdd17081ce5f8c38b5f146dc963ce6bf57b6151fa95b94"
    ),
    "t7_14b_selection_preflight_acceptance_v1.json": (
        "b29562063b1e7fae5091570a3c4811c82a28225097954c11611f1d0e73e73d7e"
    ),
    "student14b_cpu_proof_acceptance_v2.json": (
        "cf04105d122b6958ce14a80308fa42b9bd28ffbd5fc6a237cb2aa0054c80bdd6"
    ),
    "t7_14b_feasibility_protocol_v1r2.json": (
        "460c76e3ce7b13b54e0feafec3ec02f4749a358d5295eea76fe7b469fdc120aa"
    ),
    "t7_14b_feasibility_protocol_v1r2_clarification_v1.json": (
        "4470857ad526536ba115265498c626ac766cee3cc210d4705e972e3512e800b7"
    ),
    "t7_14b_feasibility_protocol_v1r2_clarification_v2.json": (
        "114d83c49e79fde01ba0d80d3b73dd5dc057941710e8a09e1c8c9807f45ab6e2"
    ),
    "t7_14b_protocol_acceptance_v1.json": (
        "722daa9dd1146be7d2bd44d037c060bc36a624082b7dae0b00c84f32457c2c53"
    ),
    "t7_14b_protocol_acceptance_addendum_v1.json": (
        "5a1abf66a193938ad227cd719ac6675ca4dfa4089e56654269055c699990af34"
    ),
    "t7_14b_selection_v1.json": (
        "94e962d5dd77067a9cf87d9d8910607421a5828d836f94faabd12e527f528374"
    ),
    "t7_14b_tokenizer_preflight_v1.json": (
        "05fa7942a01d958226294955b700ac65d8b09bfb6a298cb95100de8b5e201b85"
    ),
    "model_cache_audit_qwen3_14b_v1.json": (
        "5c48bcdaba1f6fef2a761bbc52ddc096a2e54d3ea8ed45b5e4a38c07ed1480f9"
    ),
    "t7_decode_semantics_addendum_v3.json": (
        "aa7b5b87f09819d7ad155ebee9efd50ace082eb429021c322932d468e7b0cc01"
    ),
    "student14b_cpu_integration_proof_v2.json": (
        "c90e93d8ac14ee4254fea35f07b3f09bb877136a80e6aa12da4c3b3bfba28547"
    ),
    "student14b_cpu_integration_proof_source_science_review_v1.json": (
        "3d84c52ad136d56166c08e340834de5946f92c0dd2a6fc0543229ce4d31478e2"
    ),
}


def revision_identity() -> dict[str, str]:
    return {
        "probe_revision": "t7-14b-probe-r3",
        "probe_protocol_sha256": FROZEN_INPUTS["t7_14b_feasibility_protocol_v1r3_draft.json"],
        "probe_adoption_sha256": FROZEN_INPUTS["t7_14b_protocol_r3_adoption_v1.json"],
        "protocol_version": PROTOCOL_VERSION,
        "protocol_sha256": FROZEN_INPUTS["t7_14b_feasibility_protocol_v1r2.json"],
        "selection_version": SELECTION_VERSION,
        "sampling_namespace": SAMPLING_NAMESPACE,
        "system_message_sha256": SYSTEM_MESSAGE_SHA256,
        "tokenizer_preflight_sha256": FROZEN_INPUTS["t7_14b_tokenizer_preflight_v1.json"],
    }


class InfrastructureError(RuntimeError):
    """Stop without inferring a configuration outcome or starting a new search."""


def require(condition: bool, message: str) -> None:
    if not condition:
        raise InfrastructureError(message)


def validate_protocol(protocol: dict[str, Any]) -> None:
    require(protocol.get("version") == PROTOCOL_VERSION, "Foreign protocol rejected")
    require(protocol.get("model", {}).get("revision") == REVISION, "Wrong student revision")
    c = protocol["configuration"]
    require(
        all(
            c.get(k) == v
            for k, v in dict(
                id="T14",
                enable_thinking=True,
                temperature=0.6,
                top_p=0.95,
                top_k=20,
                min_p=0.0,
                max_new_tokens=4096,
                do_sample=True,
                num_beams=1,
            ).items()
        ),
        "Only T14 allowed",
    )
    system = protocol["prompting"]["system_message"]
    raw = system["text"].encode()
    require(
        len(raw) == len(system["text"]) == 870
        and hashlib.sha256(raw).hexdigest() == SYSTEM_MESSAGE_SHA256,
        "Wrong system message",
    )


def messages_for(prompt: str, protocol: dict[str, Any]) -> list[dict[str, str]]:
    validate_protocol(protocol)
    return [
        {"role": "system", "content": protocol["prompting"]["system_message"]["text"]},
        {"role": "user", "content": prompt},
    ]


def validate_selection(selection: dict[str, Any]) -> None:
    require(
        selection.get("selection_version") == SELECTION_VERSION
        and selection.get("sampling_namespace") == SAMPLING_NAMESPACE
        and selection.get("partition") == "ml_development"
        and selection.get("role") == "model_selection"
        and selection.get("selection_seed") == 20261121,
        "Wrong 14B selection identity",
    )
    entries = selection["entries"]
    require(
        len(entries)
        == len({e["example_id"] for e in entries})
        == len({e["leakage_group_id"] for e in entries})
        == 32,
        "Wrong unique quota",
    )
    require(
        Counter(e["stratum"] for e in entries)
        == dict(
            p1_d2=3,
            p1_d3_interior=3,
            p1_d3_extreme=3,
            p1_d4_extreme=3,
            sw_d3=6,
            sw_d4=6,
            normal_order=8,
        ),
        "Wrong strata",
    )
    require(
        len(set(selection["pool_group_ids"])) == 64
        and {e["leakage_group_id"] for e in entries} <= set(selection["pool_group_ids"]),
        "Wrong pool",
    )
    for e in entries:
        require(
            e["sampling_seeds"]
            == {"T14": [seed_for("T14", e["leakage_group_id"], i) for i in range(4)]},
            "Wrong frozen seeds",
        )


def validate_preflight(preflight: dict[str, Any]) -> None:
    expected = revision_identity()
    require(
        all(
            preflight.get(k) == expected[k]
            for k in (
                "protocol_version",
                "selection_version",
                "sampling_namespace",
                "system_message_sha256",
            )
        ),
        "V1/foreign tokenizer preflight rejected",
    )
    require(
        preflight.get("rendered_configurations") == 1
        and preflight.get("model_selection_groups") == 32
        and set(preflight["resolved_generation_settings"]) == {"T14"},
        "T14-only preflight required",
    )
    settings = preflight["resolved_generation_settings"]["T14"]
    require(
        all(
            settings.get(k) == value
            for k, value in {
                "max_new_tokens": 4096,
                "temperature": 0.6,
                "top_p": 0.95,
                "top_k": 20,
                "min_p": 0.0,
                "do_sample": True,
                "num_beams": 1,
            }.items()
        ),
        "A settings differ",
    )
    rows = preflight["rendered_inputs"]
    require(
        len(rows) == len({r["example_id"] for r in rows}) == 32
        and all(
            r["config_id"] == "T14"
            and type(r["prompt_tokens"]) is int
            and 0 < r["prompt_tokens"] <= 4096
            for r in rows
        ),
        "Wrong T14 token summary",
    )
    counts = [r["prompt_tokens"] for r in rows]
    require(
        preflight["prompt_token_ranges"] == {"T14": [min(counts), max(counts)]},
        "Prompt geometry differs from frozen token summaries",
    )


def validate_gpu_uuid(raw: str) -> str:
    """Accept the selected CUDA/NVML UUID with or without NVML's GPU- prefix."""
    match = re.fullmatch(
        r"(?:GPU-)?([0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12})",
        raw,
    )
    require(match is not None, "malformed CUDA UUID")
    canonical_uuid = "GPU-" + match.group(1) if match is not None else ""
    require(canonical_uuid == GPU_UUID, "CUDA UUID mismatch")
    return canonical_uuid


def canonical(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def digest(value: Any) -> str:
    return hashlib.sha256(canonical(value)).hexdigest()


def file_sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read_json(path: Path) -> Any:
    return json.loads(path.read_bytes())


def write_json(path: Path, value: Any) -> None:
    # Output directory is private; exclusive writes prevent silent retries/overwrites.
    with path.open("xb") as stream:
        stream.write(canonical(value) + b"\n")
        stream.flush()
        os.fsync(stream.fileno())


def seed_for(config: str, group: str, index: int) -> int:
    require(config == "T14", "T7 14B is T14-only; B and configuration search are forbidden")
    return int(digest([SAMPLING_NAMESPACE, config, 20261121, group, index])[:8], 16)


def smoke_geometry(config: str, preflight: dict[str, Any]) -> tuple[int, int]:
    require(config == "T14", "T7 14B smoke is T14-only")
    validate_preflight(preflight)
    return preflight["prompt_token_ranges"]["T14"][1], 4096


def completion_ids(ids: list[int], settings: dict[str, Any]) -> dict[str, Any]:
    eos_value = settings["eos_token_id"]
    eos = set(eos_value if isinstance(eos_value, list) else [eos_value])
    require(
        eos == {151645, 151643} and settings["pad_token_id"] == 151643,
        "EOS/pad differs from frozen preflight",
    )
    cap = settings["max_new_tokens"]
    require(0 < len(ids) <= cap, "invalid generated length")
    first = next((i for i, token in enumerate(ids) if token in eos), None)
    require(first is None or first == len(ids) - 1, "EOS before last batch-one token")
    terminated = first is not None
    require(terminated or len(ids) == cap, "early stop without configured EOS")
    end = len(ids)
    while end and ids[end - 1] in eos | {settings["pad_token_id"]}:
        end -= 1
    return {
        "ids": ids[:end],
        "terminated_by_eos": terminated,
        "truncated": not terminated,
        "generated_tokens": len(ids),
        "stripped_tokens": len(ids) - end,
    }


def memory_decision(points: list[dict[str, Any]], *, oom: bool = False) -> str:
    require(bool(points), "missing native memory checkpoints")
    intrinsic = any(
        p["peak_reserved"] / p["total"] > 0.85 or p["total"] - p["peak_reserved"] < 6 * GIB
        for p in points
    )
    if intrinsic:
        return "failed"
    if oom:
        return "incomplete_infrastructure" if points[-1]["foreign_bytes"] > GIB else "failed"
    shortage = [p for p in points if p["free"] < 6 * GIB]
    if shortage:
        # No intrinsic failure: a shortfall is never silently counted as a pass.
        return "incomplete_infrastructure"
    return "passed"


def reduce_slots(slots: list[dict[str, Any]], selection: dict[str, Any]) -> dict[str, Any]:
    expected = {(e["example_id"], i): e for e in selection["entries"] for i in range(4)}
    seen: set[tuple[str, int]] = set()
    by_family: dict[str, Counter[str]] = {f: Counter() for f in ("p1", "sw", "normal_order")}
    groups: dict[str, set[str]] = {e["example_id"]: set() for e in selection["entries"]}
    unresolved = False
    for slot in slots:
        key = slot["example_id"], slot["sample_index"]
        require(key in expected and key not in seen, "unexpected or duplicate slot")
        entry = expected[key]
        require(slot["family"] == entry["family"], "slot family mismatch")
        require(
            slot["seed"] == seed_for(slot["config_id"], entry["leakage_group_id"], key[1]),
            "slot seed mismatch",
        )
        seen.add(key)
        status = slot["verifier_status"]
        require(
            status in {"correct", "incorrect", "invalid", "unknown", "timeout", "error"},
            "unrecognized verifier status",
        )
        unresolved |= status not in {"correct", "incorrect", "invalid"}
        by_family[entry["family"]][status] += 1
        groups[key[0]].add(status)
    mixed = Counter(
        e["family"]
        for e in selection["entries"]
        if {"correct", "incorrect"} <= groups[e["example_id"]]
    )
    valid = {f: c["correct"] + c["incorrect"] for f, c in by_family.items()}
    truncated = sum(bool(s["truncated"]) for s in slots)
    complete = seen == set(expected) and not unresolved
    gates = {
        "accounted_slots": len(seen) == 128 and complete,
        "valid_total": sum(valid.values()) >= 116,
        "valid_by_family": all(
            valid[f] >= n for f, n in {"p1": 41, "sw": 41, "normal_order": 28}.items()
        ),
        "truncated": truncated <= 6,
        "mixed_total": sum(mixed.values()) >= 8,
        "mixed_by_family": all(mixed[f] >= 2 for f in by_family),
    }
    return {
        "status": (
            "incomplete_infrastructure"
            if not complete
            else "passed"
            if all(gates.values())
            else "failed"
        ),
        "gates": gates,
        "accounted_slots": len(seen),
        "scheduled_slots": 128,
        "by_family": by_family,
        "valid_by_family": valid,
        "budget_truncated": truncated,
        "mixed_by_family": dict(mixed),
        "group_denominator": len(groups),
        "all_correct_groups": sum(v == {"correct"} for v in groups.values()),
        "all_invalid_groups": sum(v == {"invalid"} for v in groups.values()),
        "termination_causes": dict(Counter(s["termination"] for s in slots)),
        "generated_token_counts": [s["generated_tokens"] for s in slots],
        "raw_byte_counts": [s["raw_bytes"] for s in slots],
    }


def check_preflight(gpu: dict[str, Any], processes: list[str]) -> None:
    require(gpu["uuid"] == GPU_UUID, "wrong physical GPU UUID")
    require(not processes, "compute PID present: defer without CUDA initialization")
    require(int(gpu["free_mib"]) * 1024**2 >= 40 * GIB, "less than 40 GiB free")


def gpu_preflight(out: Path) -> dict[str, Any]:
    commands = [
        [
            "nvidia-smi",
            "-i",
            GPU_UUID,
            "--query-gpu=uuid,name,memory.total,memory.free,driver_version",
            "--format=csv,noheader,nounits",
        ],
        ["nvidia-smi", "-i", GPU_UUID, "--query-compute-apps=pid", "--format=csv,noheader,nounits"],
    ]
    raw = [subprocess.run(c, check=True, capture_output=True, text=True).stdout for c in commands]
    write_json(out / "gpu_preflight.json", {"commands": commands, "stdout": raw})
    fields = [v.strip() for v in raw[0].strip().split(",")]
    require(len(fields) == 5, "unexpected nvidia-smi GPU output")
    gpu = dict(zip(("uuid", "name", "total_mib", "free_mib", "driver"), fields, strict=True))
    check_preflight(gpu, raw[1].split())
    return gpu


def parser(stage: str) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=f"T7 {stage}: root-reviewed execution only")
    p.add_argument("--grant", required=True, type=Path)
    p.add_argument("--config", required=True, choices=["T14"])
    p.add_argument("--snapshot", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--adapter", type=Path)
    if stage == "behavior":
        p.add_argument("--smoke", required=True, type=Path)
        p.add_argument("--public", required=True, type=Path)
        p.add_argument("--tokens", required=True, type=Path)
        p.add_argument("--dataset", required=True, type=Path)
    return p


def check_pins(paths: list[Path], pins: dict[str, str]) -> None:
    for path in paths:
        # Grant uses absolute paths; avoids ambiguous relative runtime identities.
        key = str(path.resolve())
        require(key in pins and file_sha(path) == pins[key], f"missing/mismatched pin: {path.name}")


def package_pins(grant: dict[str, Any]) -> dict[str, str]:
    pins = grant["installed_files_sha256"]
    actual: set[str] = set()
    for package in ("cmt_rl", "cmt_verifier"):
        spec = importlib.util.find_spec(package)
        require(
            spec is not None and spec.submodule_search_locations is not None,
            "project package not installed",
        )
        for directory in spec.submodule_search_locations:  # type: ignore[union-attr]
            actual.update(str(p.resolve()) for p in Path(directory).glob("*.py"))
    require(actual == set(pins), "installed package Python file set mismatch")
    check_pins([Path(p) for p in actual], pins)
    return dict(pins)


def prepare(args: argparse.Namespace, stage: str) -> dict[str, Any]:
    require(sys.flags.optimize == 0, "Python optimization must be disabled")
    require(args.config == "T14", "T7 14B is T14-only; B grant forbidden")
    grant = read_json(args.grant)
    require(grant["version"] == "t7-14b-execution-grant-r3-v1", "wrong grant version")
    require(grant.get("revision") == revision_identity(), "wrong 14B grant identity")
    require(grant["stage"] == stage and grant["config_id"] == args.config, "grant scope mismatch")
    require(grant["gpu_uuid"] == GPU_UUID, "grant GPU mismatch")
    require(
        Path(grant["python"]).absolute() == Path(sys.executable).absolute(), "wrong interpreter"
    )
    require(Path.cwd().resolve() == ROOT, "run from repository root")
    require(Path(grant["output"]).resolve() == args.output.resolve(), "grant output mismatch")
    new_outputs = (ROOT / "artifacts/t7-14b").resolve()
    require(
        args.output.resolve() != new_outputs and args.output.resolve().is_relative_to(new_outputs),
        "New 14B outputs must stay under artifacts/t7-14b; never v1 paths",
    )
    if stage == "behavior":
        require(
            Path(grant["dataset_root"]).resolve() == args.dataset.resolve(),
            "grant dataset root mismatch",
        )
    require(not args.output.exists(), "output already exists; no automatic retry")
    args.output.mkdir(mode=0o700, parents=True)
    args.output_created = True
    pins = grant["files_sha256"]
    paths = list(SOURCES) + [REVIEW / name for name in EVIDENCE]
    if stage == "smoke":
        require(args.adapter is None, "S1 requires fresh 14B adapter")
    if args.adapter is not None:
        require(args.adapter.is_dir(), "adapter directory missing")
        paths += list(args.adapter.rglob("*"))
        paths = [p for p in paths if p.is_file()]
    if stage == "behavior":
        require(
            grant.get("accepted_s1_report_sha256") == file_sha(args.smoke),
            "S2 grant must explicitly accept this S1 report",
        )
        paths += [args.public, args.tokens, args.smoke]
    check_pins(paths, pins)
    installed = package_pins(grant)
    for name, expected in FROZEN_INPUTS.items():
        require(file_sha(REVIEW / name) == expected, f"Wrong frozen 14B input: {name}")
    protocol = read_json(REVIEW / "t7_14b_feasibility_protocol_v1r2.json")
    selection = read_json(REVIEW / "t7_14b_selection_v1.json")
    preflight = read_json(REVIEW / "t7_14b_tokenizer_preflight_v1.json")
    validate_protocol(protocol)
    adopted = read_json(REVIEW / "t7_14b_protocol_r3_adoption_v1.json")
    require(
        adopted["probe_revision"] == "t7-14b-probe-r3"
        and adopted["adopted_protocol"]["sha256"] == revision_identity()["probe_protocol_sha256"],
        "wrong adopted r3 probe",
    )
    validate_selection(selection)
    validate_preflight(preflight)
    require(
        {r["example_id"] for r in preflight["rendered_inputs"]}
        == {r["example_id"] for r in selection["entries"]},
        "Selection/preflight IDs differ",
    )
    if stage == "behavior":
        require(
            args.public.resolve() == (ROOT / "artifacts/t7-14b/public.jsonl").resolve()
            and args.tokens.resolve() == (ROOT / "artifacts/t7-14b/tokens.jsonl").resolve(),
            "Wrong 14B public/token artifact paths",
        )
        require(
            read_json(args.smoke).get("revision") == revision_identity(),
            "V1 or foreign smoke evidence cannot satisfy 14B",
        )
    audit = read_json(REVIEW / "model_cache_audit_qwen3_14b_v1.json")
    require(
        args.snapshot.resolve() == Path(audit["snapshot"]).resolve()
        and args.snapshot.name == audit["revision"] == REVISION,
        "wrong project snapshot",
    )
    require(len(audit["files"]) == 17, "incomplete 14B cache audit")
    for entry in audit["files"]:
        require(file_sha(args.snapshot / entry["name"]) == entry["sha256"], "cache hash mismatch")
    manifest = {
        "revision": revision_identity(),
        "protocol": protocol,
        "probe_protocol": read_json(REVIEW / "t7_14b_feasibility_protocol_v1r3_draft.json"),
        "probe_adoption": adopted,
        "stage": stage,
        "config_id": args.config,
        "grant_sha256": file_sha(args.grant),
        "files_sha256": {str(p.resolve()): file_sha(p) for p in paths},
        "installed_files_sha256": installed,
        "model_files": audit["files"],
        "adapter_seed": 20261121,
        "attention_implementation": "sdpa",
        "cudnn_benchmark": False,
        "cudnn_deterministic": False,
        "deterministic_algorithms": False,
        "decode_rule": "t7_decode_semantics_addendum_v3.json",
        "selection": selection,
        "tokenizer_preflight": preflight,
    }
    write_json(args.output / "freeze.json", manifest)
    os.environ.update(
        CUDA_VISIBLE_DEVICES=GPU_UUID,
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        TOKENIZERS_PARALLELISM="false",
        HF_HUB_DISABLE_PROGRESS_BARS="1",
    )
    return manifest


def native_point(torch: Any, name: str) -> dict[str, Any]:
    torch.cuda.synchronize()
    free, total = torch.cuda.mem_get_info()
    reserved = torch.cuda.memory_reserved()
    peak = torch.cuda.max_memory_reserved()
    return {
        "checkpoint": name,
        "free": free,
        "total": total,
        "reserved": reserved,
        "allocated": torch.cuda.memory_allocated(),
        "peak_reserved": peak,
        "peak_allocated": torch.cuda.max_memory_allocated(),
        "foreign_bytes": max(0, total - free - reserved),
        "intrinsic_headroom": total - peak,
        "peak_reserved_fraction": peak / total,
    }


def checkpoint(torch: Any, out: Path, name: str, points: list[dict[str, Any]]) -> None:
    point = native_point(torch, name)
    points.append(point)
    write_json(out / f"memory-{name}.json", point)
    status = memory_decision(points)
    if status != "passed":
        snapshot_failure(torch, out)
        if status == "failed":
            raise MemoryError("intrinsic memory gate failed")
        raise InfrastructureError("observed physical free below 6 GiB")


def snapshot_failure(torch: Any, out: Path) -> None:
    if (out / "memory_failure.json").exists():
        return
    value: dict[str, Any] = {}
    try:
        value["native"] = native_point(torch, "failure")
        value["summary"] = torch.cuda.memory_summary()
    except Exception as exc:
        value["snapshot_error"] = type(exc).__name__
    try:
        command = [
            "nvidia-smi",
            "-i",
            GPU_UUID,
            "--query-compute-apps=pid,used_gpu_memory",
            "--format=csv,noheader,nounits",
        ]
        result = subprocess.run(command, check=False, capture_output=True, text=True)
        value["process_query"] = {
            "command": command,
            "stdout": result.stdout,
            "stderr": result.stderr,
            "returncode": result.returncode,
        }
    except Exception as exc:
        value["process_query_error"] = type(exc).__name__
    write_json(out / "memory_failure.json", value)


def failure(args: argparse.Namespace, exc: Exception) -> None:
    status = (
        "failed"
        if isinstance(exc, NumericalFailure) and args.stage == "smoke"
        else "incomplete_infrastructure"
    )
    torch = sys.modules.get("torch")
    if getattr(args, "output_created", False) and torch is not None and torch.cuda.is_initialized():
        snapshot_failure(torch, args.output)
        if isinstance(exc, torch.cuda.OutOfMemoryError):
            snapshot = read_json(args.output / "memory_failure.json")
            if "native" in snapshot:
                status = memory_decision([snapshot["native"]], oom=True)
        elif isinstance(exc, MemoryError):
            status = "failed"
    # Detailed causes stay in the private artifact; stdout is aggregate-only.
    if getattr(args, "output_created", False) and not (args.output / "FAILED.json").exists():
        write_json(
            args.output / "FAILED.json",
            {
                "stage": args.stage,
                "phase": getattr(args, "phase", args.stage),
                "config_id": args.config,
                "status": status,
                "error_type": type(exc).__name__,
                "private_error": str(exc),
                "private_traceback": traceback.format_exc(),
                "automatic_retry": False,
                "optimizer_updates": 0,
            },
        )
    print(f"T7 {args.stage}: {status}", flush=True)


def load_runtime(args: argparse.Namespace, *, trainable: bool) -> tuple[Any, Any, Any]:
    torch = importlib.import_module("torch")
    transformers = importlib.import_module("transformers")
    peft = importlib.import_module("peft")
    tokenizer = transformers.AutoTokenizer.from_pretrained(
        args.snapshot, local_files_only=True, trust_remote_code=False
    )
    tokenizer.padding_side = "left"
    preflight = read_json(REVIEW / "t7_14b_tokenizer_preflight_v1.json")
    require(
        hashlib.sha256(tokenizer.chat_template.encode()).hexdigest()
        == preflight["chat_template_sha256"],
        "template mismatch",
    )
    require(not (set(range(42, 46)) & set(tokenizer.all_special_ids)), "synthetic token special")
    model = transformers.AutoModelForCausalLM.from_pretrained(
        args.snapshot,
        local_files_only=True,
        trust_remote_code=False,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        device_map=None,
    )
    model.to("cuda:0")
    if args.adapter is None:
        require(args.stage == "smoke", "fresh adapter only in S1")
        model = attach_adapter(torch, peft, model)
    else:
        model = peft.PeftModel.from_pretrained(
            model, args.adapter, is_trainable=trainable, autocast_adapter_dtype=True
        )
    structure = adapter_structure(torch, model, require_grad=trainable)
    b = [p for n, p in model.named_parameters() if "lora_B" in n]
    require(all(bool(torch.count_nonzero(p) == 0) for p in b), "initial B not zero")
    require(
        all(p.dtype == torch.bfloat16 for n, p in model.named_parameters() if "lora_" not in n),
        "base not BF16",
    )
    require(
        type(model.get_output_embeddings()) is torch.nn.Linear
        and model.get_output_embeddings().weight.dtype == torch.bfloat16
        and not model.get_output_embeddings().weight.requires_grad,
        "head contract",
    )
    write_json(
        args.output / "runtime.json",
        dict(
            revision=revision_identity(),
            versions={
                n: importlib.metadata.version(n)
                for n in ("torch", "transformers", "peft", "accelerate", "trl", "safetensors")
            },
            adapter=structure,
            cuda=torch.version.cuda,
            attention="sdpa",
        ),
    )
    return torch, model, tokenizer


def attach_adapter(torch: Any, peft: Any, model: Any) -> Any:
    torch.manual_seed(20261121)
    return peft.get_peft_model(
        model,
        peft.LoraConfig(
            r=8,
            lora_alpha=16,
            lora_dropout=0.0,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        ),
        autocast_adapter_dtype=True,
    )


def adapter_structure(torch: Any, model: Any, *, require_grad: bool) -> dict[str, Any]:
    config = model.config
    hidden, heads, kv, dim = (
        config.hidden_size,
        config.num_attention_heads,
        config.num_key_value_heads,
        config.head_dim,
    )
    expected = config.num_hidden_layers * 8 * (4 * hidden + 2 * heads * dim + 2 * kv * dim)
    params = {n: p for n, p in model.named_parameters() if "lora_" in n}
    require(
        len(params) == config.num_hidden_layers * 8
        and sum(p.numel() for p in params.values()) == expected,
        "LoRA structure mismatch with config",
    )
    require(
        all(p.dtype == torch.float32 and p.requires_grad == require_grad for p in params.values()),
        "LoRA parameters must be FP32",
    )
    return dict(
        tensors={n: dict(shape=list(p.shape), dtype=str(p.dtype)) for n, p in params.items()},
        tensor_count=len(params),
        parameter_count=expected,
    )


def initialize_cuda(args: argparse.Namespace) -> Any:
    torch = importlib.import_module("torch")
    require(torch.cuda.device_count() == 1, "exactly one visible GPU required")
    props = torch.cuda.get_device_properties(0)
    raw = str(props.uuid)
    canonical_uuid = validate_gpu_uuid(raw)
    require(torch.cuda.is_bf16_supported(), "BF16 unavailable")
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = False
    torch.use_deterministic_algorithms(False)
    torch.cuda.reset_peak_memory_stats()
    write_json(
        args.output / "device.json",
        dict(
            gpu_uuid_raw=raw,
            gpu_uuid=canonical_uuid,
            total_memory=props.total_memory,
            device=props.name,
        ),
    )
    return torch


def adapter_state_hash(model: Any) -> str:
    h = hashlib.sha256()
    for name, tensor in sorted(model.named_parameters()):
        if "lora_" in name:
            raw = tensor.detach().cpu().contiguous()
            h.update(canonical([name, str(raw.dtype), list(raw.shape)]))
            h.update(raw.view(importlib.import_module("torch").uint8).numpy().tobytes())
    return h.hexdigest()


def generation_settings(config: str) -> dict[str, Any]:
    require(config == "T14", "T7 14B generation settings are T14-only")
    return dict(
        read_json(REVIEW / "t7_14b_tokenizer_preflight_v1.json")["resolved_generation_settings"][
            config
        ]
    )


def run_generation(torch: Any, model: Any, ids: Any, seed: int, settings: dict[str, Any]) -> Any:
    transformers = importlib.import_module("transformers")
    config = transformers.GenerationConfig.from_dict(settings)
    mask = torch.ones_like(ids)
    torch.manual_seed(seed)  # Immediately before this individual generate call.
    return model.generate(input_ids=ids, attention_mask=mask, generation_config=config)


class NumericalFailure(ArithmeticError):
    """A finite-value gate failure, rather than a filtered sampling score."""


def finite(torch: Any, value: Any, name: str) -> None:
    if not bool(torch.isfinite(value).all()):
        raise NumericalFailure(name)


def raw_logit_hook(torch: Any) -> Any:
    def check(_module: Any, _inputs: Any, output: Any) -> None:
        finite(torch, output, "raw output-head logits")

    return check
