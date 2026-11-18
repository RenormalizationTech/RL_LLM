"""Prepare a reviewable exclusion freeze without generating any sealed candidates."""

from pathlib import Path

from cmt_rl.dataset_exclusions import extend_inspection_exclusions
from cmt_rl.dataset_io import _bytes, _hash, _write_new, load_registry
from cmt_rl.dataset_protocol import FINAL_TARGETS, ExclusionRegistry, FileHash, PoolCaps
from cmt_rl.dataset_sealed_protocol import (
    ACCEPTED_STAGE_A_REGISTRY_SHA256,
    ExclusionFreeze,
    StageBConfig,
)


def discover_inspections(roots: tuple[str, ...]) -> tuple[Path, ...]:
    """Inspect journal filenames only; never open dataset public/private files."""
    paths: set[Path] = set()
    for name in roots:
        root = Path(name)
        if not root.is_dir():
            raise ValueError("Inspection root is missing or not a directory: " + name)
        paths.update(root.rglob("*.inspected.json"))
        for directory in root.rglob("test-inspections"):
            paths.update(directory.glob("*.jsonl"))
    return tuple(sorted(paths))


def merge_inspections(registry: ExclusionRegistry, paths: tuple[Path, ...]) -> ExclusionRegistry:
    """Existing immutable sources are verified and retained, never appended twice."""
    known = {source.name: source for source in registry.sources}
    new = []
    for path in paths:
        previous = known.get(path.as_posix())
        if previous is not None:
            if _hash(path.read_bytes()) != previous.sha256:
                raise ValueError("Already-recorded inspection source changed")
        else:
            new.append(path)
    return extend_inspection_exclusions(registry, tuple(new))


def freeze_stage_b_exclusions(
    *,
    base: Path,
    registry_output: Path,
    freeze_output: Path,
    config_output: Path,
    journal_roots: tuple[str, ...] = ("artifacts/t6", "artifacts/t6b"),
    extra_inspections: tuple[Path, ...] = (),
) -> StageBConfig:
    """Exclusive new files, fixed production RNG/caps/quotas, no generation.

    Reviewed advisor journals outside journal_roots must be supplied explicitly.
    Missing or malformed sources fail closed. Further journals require a new
    reviewable freeze before production generation can start.
    """
    targets = (registry_output, freeze_output, config_output)
    if len(set(targets)) != 3 or any(path.exists() for path in targets):
        raise FileExistsError("Freeze outputs must be distinct fresh paths")
    registry = load_registry(base, ACCEPTED_STAGE_A_REGISTRY_SHA256)
    if len(registry.groups) != 3624:
        raise ValueError("Unexpected accepted cumulative exclusion base")
    paths = tuple(sorted(set(discover_inspections(journal_roots)) | set(extra_inspections)))
    registry = merge_inspections(registry, paths)
    registry_raw = _bytes(registry.model_dump(mode="json"))
    freeze = ExclusionFreeze(
        base=FileHash(path=base.as_posix(), sha256=ACCEPTED_STAGE_A_REGISTRY_SHA256),
        journal_roots=journal_roots,
        inspections=tuple(
            FileHash(path=path.as_posix(), sha256=_hash(path.read_bytes())) for path in paths
        ),
        registry_sha256=_hash(registry_raw),
    )
    freeze_raw = _bytes(freeze.model_dump(mode="json"))
    config = StageBConfig(
        stage="sealed_ml",
        seed=20261122,
        salt="t6-stage-b-sealed-v1",
        pool_caps=PoolCaps(p1=1000, sw=1000, normal_order=1000),
        counts=FINAL_TARGETS,
        proposal_attempts=64,
        exclusion_registry_sha256=_hash(registry_raw),
        exclusion_freeze_sha256=_hash(freeze_raw),
    )
    for path, raw in (
        (registry_output, registry_raw),
        (freeze_output, freeze_raw),
        (config_output, _bytes(config.model_dump(mode="json"))),
    ):
        path.parent.mkdir(parents=True, exist_ok=True)
        _write_new(path, raw)
    return config
