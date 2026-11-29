"""Reviewable stage binding checks. Not an execution grant or judge qualification."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any, cast

from tools.student_rl14b.contracts import canonical, digest, file_sha

ROOT = Path(__file__).resolve().parents[2]
PROTOCOL = "results/reviews/student14b_RL_pilot_protocol_v1.json"
CLARIFICATION = "results/reviews/student14b_RL_pilot_protocol_v1_clarification_v1.json"
INITIAL = "a56e78ecdd48273d099fc767789e6670fdd3802a7e02ae5debbfae42f4605ab0"
INITIAL_DIR = ROOT / "artifacts/t7-14b/S1-smoke-v3/initial_adapter"
FIXED = {
    PROTOCOL: "5173d78cc10056afb22bf50cbc6d4c357a09c51a763e1e2f1f50f49f644cf39d",
    CLARIFICATION: "6248bdf97dd84c1569105f9b65199940a714bb33e2151b62b633ae0ef263dc78",
}
STAGES = ("train_public_preflight", "L1_optimizer_smoke", "rlvr_update", "rlaif_update")


def source_paths() -> tuple[Path, ...]:
    return (
        tuple(sorted((ROOT / "tools/student_rl14b").glob("*.py")))
        + (
            ROOT / "tools/student_feasibility/gpu_kernel_14b.py",
            ROOT / "tools/student_feasibility/runtime_14b_r3.py",
        )
        + tuple(sorted((ROOT / "src/cmt_rl").glob("*.py")))
        + tuple(sorted((ROOT / "src/cmt_verifier").glob("*.py")))
    )


def input_paths() -> tuple[Path, ...]:
    names = (
        "model_cache_audit_qwen3_14b_v1.json",
        "t7_14b_tokenizer_preflight_v1.json",
        "t7_14b_selection_v1.json",
        "t7_14b_feasibility_protocol_v1r2.json",
        "t7_14b_S1_operational_acceptance_v3.json",
        "t7_14b_S2_operational_acceptance_v1.json",
        "student14b_RL_direction_adoption_v1.json",
    )
    return tuple(ROOT / "results/reviews" / n for n in names) + (
        INITIAL_DIR / "adapter_config.json",
        INITIAL_DIR / "adapter_model.safetensors",
    )


def validate_grant(
    value: dict[str, Any],
    stage: str,
    output: Path,
    *,
    root: Path = ROOT,
    required_sources: tuple[Path, ...] | None = None,
) -> None:
    if (
        sys.flags.optimize
        or stage not in STAGES
        or value.get("version") != "student14b-RL-stage-grant-v1"
    ):
        raise ValueError("stage/version/optimized interpreter")
    if value.get("stage") != stage or value.get("output") != str(output.resolve()):
        raise ValueError("exact stage/output")
    if (
        value.get("initial_adapter_sha256") != INITIAL
        or value.get("protocol_sha256") != FIXED[PROTOCOL]
        or value.get("clarification_sha256") != FIXED[CLARIFICATION]
    ):
        raise ValueError("adopted protocol/clarification/initial adapter")
    if (
        value.get("training_partition") != "train"
        or value.get("training_development_role") is not None
    ):
        raise ValueError("TRAIN only; never model_selection training")
    gpu = stage != "train_public_preflight"
    if value.get("allow_gpu") is not gpu or value.get("allow_model_load") is not gpu:
        raise ValueError("stage resource authority")
    if value.get("allow_private_references") is not (stage == "rlvr_update"):
        raise ValueError("private references only exact RLVR stage")
    if value.get("allow_train_public") is not (stage == "train_public_preflight"):
        raise ValueError("public loader only separate preflight stage")
    if value.get("allow_live_judge") is not False:
        raise ValueError("no judge/student co-residency or implicit transport")
    pins = value.get("inputs_sha256", {})
    for relative, sha in FIXED.items():
        if pins.get(relative) != sha or file_sha(root / relative) != sha:
            raise ValueError("fixed protocol input pin")
    for path in source_paths() + input_paths() if required_sources is None else required_sources:
        relative = str(path.relative_to(root))
        if pins.get(relative) != file_sha(path):
            raise ValueError("all new source and native implementation pins required")
    for relative, sha in pins.items():
        path = root / relative
        if not path.resolve().is_relative_to(root.resolve()) or file_sha(path) != sha:
            raise ValueError("grant input mismatch")
    if gpu:
        for field in ("train_preflight", "train_selection"):
            entry = value.get(field, {})
            if entry.get("path") not in pins or pins[entry["path"]] != entry.get("sha256"):
                raise ValueError("GPU requires pinned TRAIN geometry/selection")
        pre = json.loads((root / value["train_preflight"]["path"]).read_bytes())
        if (
            pre.get("status") != "complete_train_public_preflight"
            or pre.get("partition") != "train"
            or pre.get("max_new_tokens") != 4096
        ):
            raise ValueError("real frozen TRAIN prompt geometry required before L1")
        if pre.get("selection_sha256") != value["train_selection"]["sha256"]:
            raise ValueError("TRAIN geometry/selection mismatch")
        if value.get("gpu_uuid") != "GPU-aa216da4-ec97-3a00-c0e0-1d658433b27e":
            raise ValueError("physical GPU1 only")
        if stage == "rlaif_update":
            raise NotImplementedError(
                "Live RLAIF admission is not implemented in this L0 skeleton: "
                "qualification/ledger binding needs independent source review; "
                "a pinned file or software-probe flag is not qualification."
            )


def prepare(grant: Path, stage: str, output: Path) -> dict[str, Any]:
    value = json.loads(grant.read_bytes())
    validate_grant(value, stage, output)
    verify_import_profile(value)
    output.mkdir(parents=True, exist_ok=False)
    (output / "freeze.json").write_bytes(
        canonical(
            dict(
                grant_sha256=file_sha(grant),
                grant=value,
                stage=stage,
                initial_adapter_sha256=INITIAL,
                execution="new separately reviewed stage only",
            )
        )
    )
    return cast(dict[str, Any], value)


def bindings(branch: str) -> dict[str, str]:
    return dict(
        protocol=FIXED[PROTOCOL],
        clarification=FIXED[CLARIFICATION],
        initial_adapter=INITIAL,
        branch=branch,
        source_sha256=digest({str(p.relative_to(ROOT)): file_sha(p) for p in source_paths()}),
    )


def load_initial(args: Any) -> tuple[Any, Any, Any]:
    """Only called by a separately granted GPU entrypoint. No model load at import."""
    from tools.student_feasibility import runtime_14b_r3 as old

    audit = json.loads((ROOT / "results/reviews/model_cache_audit_qwen3_14b_v1.json").read_bytes())
    if (
        args.snapshot.resolve() != Path(audit["snapshot"]).resolve()
        or args.snapshot.name != old.REVISION
    ):
        raise ValueError("exact project cache/revision")
    for entry in audit["files"]:
        if file_sha(args.snapshot / entry["name"]) != entry["sha256"]:
            raise ValueError("cache17 recheck failed")
    if args.adapter.resolve() != INITIAL_DIR.resolve():
        raise ValueError(
            "both branches and L1 require original initial adapter, never a trained branch"
        )
    os.environ.update(
        CUDA_VISIBLE_DEVICES=old.GPU_UUID,
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        TOKENIZERS_PARALLELISM="false",
    )
    old.gpu_preflight(args.output)
    torch = old.initialize_cuda(args)
    result = old.load_runtime(args, trainable=True)
    if old.adapter_state_hash(result[1]) != INITIAL:
        raise ValueError("initial semantic state hash")
    structure = old.adapter_structure(torch, result[1], require_grad=True)
    if structure["tensor_count"] != 320 or structure["parameter_count"] != 10485760:
        raise ValueError("14B320-tensor LoRA topology")
    return result


def verify_import_profile(value: dict[str, Any]) -> None:
    """Explicit parent-current-src / isolated-installed child; no path fallbacks."""
    import importlib.util
    import subprocess

    profile = value.get("runtime_profile", {})
    if profile.get("version") != "current-src-parent-installed-isolated-verifier-v1":
        raise ValueError("new import/runtime profile requires explicit review and grant")
    for name in (
        "cmt_rl",
        "cmt_rl.reward_ledger",
        "cmt_rl.reward_ledger_contracts",
        "cmt_verifier",
    ):
        spec = importlib.util.find_spec(name)
        if (
            spec is None
            or spec.origin is None
            or not Path(spec.origin).resolve().is_relative_to(ROOT / "src")
        ):
            raise ValueError("current-src parent missing/misresolved module: " + name)
    code = (
        "import importlib.util,json; "
        "print(json.dumps({n:importlib.util.find_spec(n).origin "
        "for n in ('cmt_rl','cmt_verifier','cmt_verifier.worker')}))"
    )
    child = json.loads(subprocess.check_output([sys.executable, "-I", "-c", code], text=True))
    installed = Path(profile.get("isolated_installed_root", ""))
    if not installed.is_absolute() or any(
        not Path(p).resolve().is_relative_to(installed.resolve()) for p in child.values()
    ):
        raise ValueError("isolated verifier import profile mismatch")
    actual = {
        str(p.resolve()): file_sha(p)
        for directory in ("cmt_rl", "cmt_verifier")
        for p in (installed / directory).glob("*.py")
    }
    if not actual or profile.get("installed_files_sha256") != actual:
        raise ValueError("all actual isolated installed CMT bytes must be pinned")
