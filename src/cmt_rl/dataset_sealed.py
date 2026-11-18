"""Stage-B publication and explicitly selected public/reference access.

All reference access opens only the selected public/private pair. Whole-pool
reference certification belongs to the explicit audit entrypoint.
"""

import os
import sys
from collections import Counter
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from pathlib import Path

from cmt_rl.dataset_build import (
    FAMILIES,
    PARTITIONS,
    BuildProduct,
    DatasetError,
    InspectedBuildError,
    ShortfallError,
    _build_product,
    certify,
    render_public,
    source_hashes,
)
from cmt_rl.dataset_io import (
    VIEW_SELECTIONS,
    Publication,
    _bytes,
    _hash,
    _policy_payloads,
    _write_new,
)
from cmt_rl.dataset_keys import eligibility, family_of, is_structural, leakage_group_id
from cmt_rl.dataset_pool import opaque_problem
from cmt_rl.dataset_protocol import (
    FINAL_TARGETS,
    Assignment,
    Candidate,
    CompleteMarker,
    ExclusionRegistry,
    ExecutionMetadata,
    FileHash,
    InspectionInventory,
    Partition,
    PolicyExample,
    PoolReport,
    PrivateRow,
    PublicRow,
    Role,
)
from cmt_rl.dataset_sealed_protocol import (
    ExclusionFreeze,
    Purpose,
    ReferenceExample,
    StageBConfig,
    StageBManifest,
)

PRIVATE_SELECTIONS = tuple(
    (name.replace("public_", "private_"), p, r) for name, p, r in VIEW_SELECTIONS
)
STAGE_B_FILES = (
    "pool_report.json",
    *(row[0] for row in VIEW_SELECTIONS),
    *(row[0] for row in PRIVATE_SELECTIONS),
)
STAGE_B_ALL_FILES = (*STAGE_B_FILES, "content_manifest.json", "execution.json", "COMPLETE.json")


@dataclass(frozen=True)
class AuditedStageB:
    manifest: StageBManifest
    public: tuple[PublicRow, ...]
    private: tuple[PrivateRow, ...]
    report: PoolReport


def validate_freeze(
    config: StageBConfig,
    registry: ExclusionRegistry,
    freeze: ExclusionFreeze | None,
    *,
    check_inputs: bool,
) -> None:
    if _hash(_bytes(registry.model_dump(mode="json"))) != config.exclusion_registry_sha256:
        raise DatasetError("Pinned exclusion registry mismatch")
    if config.stage == "software_validation" and freeze is None:
        if config.exclusion_freeze_sha256 is not None:
            raise DatasetError("Missing software exclusion freeze")
        return
    if (
        freeze is None
        or _hash(_bytes(freeze.model_dump(mode="json"))) != config.exclusion_freeze_sha256
    ):
        raise DatasetError("Pinned exclusion freeze mismatch")
    if freeze.registry_sha256 != config.exclusion_registry_sha256:
        raise DatasetError("Freeze registry mismatch")
    if check_inputs:
        # Read raw journal bytes before generation, never during public/reference loading.
        from cmt_rl.dataset_io import load_registry
        from cmt_rl.dataset_sealed_freeze import merge_inspections

        for source in (freeze.base, *freeze.inspections):
            if _hash(Path(source.path).read_bytes()) != source.sha256:
                raise DatasetError("Exclusion input changed after freeze")
        base = load_registry(Path(freeze.base.path), freeze.base.sha256)
        rebuilt = merge_inspections(base, tuple(Path(row.path) for row in freeze.inspections))
        if rebuilt != registry:
            raise DatasetError("Freeze does not reconstruct the supplied registry")


def build_stage_b(
    config: StageBConfig,
    registry: ExclusionRegistry,
    *,
    freeze: ExclusionFreeze | None = None,
    workers: int = 1,
    inspection_output: Path | None = None,
) -> BuildProduct:
    config = StageBConfig.model_validate(config)
    registry = ExclusionRegistry.model_validate(registry)
    if config.stage == "sealed_ml":
        if inspection_output is None or not inspection_output.name.endswith(".inspected.json"):
            raise DatasetError(
                "Sealed generation requires a durable .inspected.json inventory path"
            )
        generation = inspection_output.with_name(
            inspection_output.name.removesuffix(".inspected.json") + ".generation.json"
        )
        failed_path = inspection_output.with_name(
            inspection_output.name.removesuffix(".inspected.json") + ".failed.inspected.json"
        )
        if inspection_output.exists() or generation.exists() or failed_path.exists():
            raise FileExistsError("Generation/inventory paths must be fresh")
    if freeze is not None:
        freeze = ExclusionFreeze.model_validate(freeze)
    validate_freeze(config, registry, freeze, check_inputs=True)
    if freeze is not None:
        from cmt_rl.dataset_sealed_freeze import discover_inspections

        frozen = {row.path for row in freeze.inspections}
        if any(
            path.as_posix() not in frozen for path in discover_inspections(freeze.journal_roots)
        ):
            raise DatasetError("New inspection journals require a refreshed exclusion freeze")
    try:
        product = _build_product(
            config, registry, workers=workers, inspection_output=inspection_output
        )
    except (InspectedBuildError, ShortfallError) as exc:
        if config.stage == "sealed_ml" and exc.inventory is not None:
            failed = exc.inventory.model_copy(update={"purpose": "failed_sealed_pool_inspection"})
            if inspection_output is not None:
                _finish_inventory(inspection_output, failed, "failed.inspected.json")
            exc.inventory = failed
        raise
    return replace(
        product, pending_inventory=inspection_output if config.stage == "sealed_ml" else None
    )


def _quotas(manifest: StageBManifest) -> None:
    assignments = manifest.assignments
    ids = [a.example_id for a in assignments]
    groups = [a.leakage_group_id for a in assignments]
    excluded = {g.leakage_group_id for g in manifest.exclusion_registry.groups}
    if (
        ids != sorted(ids)
        or len(ids) != len(set(ids))
        or len(groups) != len(set(groups))
        or excluded.intersection(groups)
    ):
        raise DatasetError("Stage-B duplicate identity/group or excluded allocation")
    for family in FAMILIES:
        counts = getattr(manifest.config.counts, family)
        for partition in PARTITIONS:
            rows = [a for a in assignments if a.family == family and a.partition == partition]
            if len(rows) != getattr(counts, partition):
                raise DatasetError("Stage-B partition quota mismatch")
            labels = Counter(a.predicate for a in rows)
            allowed: tuple[str, ...]
            if family == "p1":
                from cmt_rl.dataset_keys import ORDINARY_P1, STRUCTURAL_P1

                allowed = STRUCTURAL_P1 if partition == "structural_test" else ORDINARY_P1
            else:
                prefix = "sw" if family == "sw" else "normal"
                allowed = (
                    prefix + ("_structural" if partition == "structural_test" else "_ordinary"),
                )
            if labels != Counter({label: len(rows) // len(allowed) for label in allowed}):
                raise DatasetError("Stage-B structural/ordinary balance mismatch")
            if partition == "ml_development":
                expected = Counter(
                    {
                        "model_selection": len(rows) // 2,
                        "judge_rubric_tuning": len(rows) // 4,
                        "judge_acceptance": len(rows) // 4,
                    }
                )
                if Counter(a.development_role for a in rows) != expected:
                    raise DatasetError("Stage-B development role quota mismatch")


def _validate_manifest(manifest: StageBManifest, purpose: Purpose) -> None:
    if manifest.purpose != purpose or manifest.planned_final_targets != FINAL_TARGETS:
        raise DatasetError("Wrong stage-B purpose/targets")
    if tuple(row.path for row in manifest.files) != STAGE_B_FILES:
        raise DatasetError("Noncanonical stage-B files")
    validate_freeze(
        manifest.config, manifest.exclusion_registry, manifest.exclusion_freeze, check_inputs=False
    )
    _quotas(manifest)


def _publish_stage_b(
    root: Path,
    config: StageBConfig,
    registry: ExclusionRegistry,
    product: BuildProduct,
    *,
    workers: int,
    freeze: ExclusionFreeze | None = None,
) -> Publication:
    config = StageBConfig.model_validate(config)
    validate_freeze(config, registry, freeze, check_inputs=True)
    assignments = tuple(row.assignment for row in product.private)
    payloads = {"pool_report.json": _bytes(product.report.model_dump(mode="json"))}
    payloads.update(_policy_payloads(product.public, assignments))
    for name, partition, role in PRIVATE_SELECTIONS:
        payloads[name] = b"".join(
            _bytes(row.model_dump(mode="json"))
            for row in product.private
            if row.assignment.partition == partition and row.assignment.development_role == role
        )
    manifest = StageBManifest(
        purpose=config.stage,
        config=config,
        source_hashes=source_hashes(),
        exclusion_registry=registry,
        exclusion_freeze=freeze,
        pool_sha256=product.pool_sha256,
        files=tuple(FileHash(path=name, sha256=_hash(payloads[name])) for name in STAGE_B_FILES),
        assignments=assignments,
    )
    _validate_manifest(manifest, config.stage)
    _audit_rows(manifest, product.public, product.private, product.report)
    content = _bytes(manifest.model_dump(mode="json"))
    execution = _bytes(
        ExecutionMetadata(
            workers=workers, python=sys.version, recorded_at_utc=datetime.now(UTC).isoformat()
        ).model_dump(mode="json")
    )
    marker = CompleteMarker(content_sha256=_hash(content), execution_sha256=_hash(execution))
    root.mkdir(parents=True, exist_ok=False)
    for name, raw in (
        *payloads.items(),
        ("content_manifest.json", content),
        ("execution.json", execution),
    ):
        _write_new(root / name, raw)
    _write_new(root / "COMPLETE.pending", _bytes(marker.model_dump(mode="json")))
    _audit_stage_b(
        root,
        expected_content_sha256=marker.content_sha256,
        expected_purpose=config.stage,
        pending=True,
    )
    if product.pending_inventory is not None:
        _validate_inventory(product.pending_inventory, manifest, product.report)
    os.replace(root / "COMPLETE.pending", root / "COMPLETE.json")
    fd = os.open(root, os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)
    if product.pending_inventory is not None:
        _commit_inventory(product.pending_inventory, manifest, product.report)
    return Publication(
        content_sha256=marker.content_sha256, execution_sha256=marker.execution_sha256
    )


def _header(
    root: Path, expected: str, purpose: Purpose, *, pending: bool = False
) -> StageBManifest:
    marker_name = "COMPLETE.pending" if pending else "COMPLETE.json"
    names = tuple(marker_name if name == "COMPLETE.json" else name for name in STAGE_B_ALL_FILES)
    if (
        root.is_symlink()
        or {p.name for p in root.iterdir()} != set(names)
        or any((root / name).is_symlink() or not (root / name).is_file() for name in names)
    ):
        raise DatasetError("Incomplete/unexpected stage-B files")
    marker = CompleteMarker.from_json((root / marker_name).read_text())
    raw = (root / "content_manifest.json").read_bytes()
    if _hash(raw) != expected or marker.content_sha256 != expected:
        raise DatasetError("Pinned stage-B content mismatch")
    execution = (root / "execution.json").read_bytes()
    if _hash(execution) != marker.execution_sha256:
        raise DatasetError("Stage-B execution metadata mismatch")
    ExecutionMetadata.from_json(execution.decode())
    manifest = StageBManifest.from_json(raw.decode())
    _validate_manifest(manifest, purpose)
    return manifest


def _selection(
    manifest: StageBManifest, partition: Partition, role: Role | None
) -> tuple[str, tuple[Assignment, ...]]:
    matches = [name for name, p, r in VIEW_SELECTIONS if p == partition and r == role]
    if len(matches) != 1:
        raise DatasetError("An exact partition/development role is required")
    return matches[0], tuple(
        a for a in manifest.assignments if a.partition == partition and a.development_role == role
    )


def _read(root: Path, manifest: StageBManifest, name: str) -> bytes:
    raw = (root / name).read_bytes()
    if _hash(raw) != next(row.sha256 for row in manifest.files if row.path == name):
        raise DatasetError("Stage-B view hash mismatch")
    return raw


def _public(
    root: Path, manifest: StageBManifest, name: str, assignments: tuple[Assignment, ...]
) -> tuple[PublicRow, ...]:
    rows = tuple(
        PublicRow.from_json(line) for line in _read(root, manifest, name).decode().splitlines()
    )
    if [row.example_id for row in rows] != [a.example_id for a in assignments]:
        raise DatasetError("Selected public IDs/counts mismatch")
    for row, a in zip(rows, assignments, strict=True):
        if (
            row.problem.problem_id != a.example_id
            or opaque_problem(row.problem).problem_id != a.example_id
            or family_of(row.problem) != a.family
            or row.prompt != render_public(row.problem)
        ):
            raise DatasetError("Selected public problem/prompt mismatch")
    return rows


def load_policy_examples(
    root: Path,
    *,
    expected_content_sha256: str,
    partition: Partition,
    role: Role | None = None,
    expected_purpose: Purpose = "sealed_ml",
) -> tuple[PolicyExample, ...]:
    """Reference-free RLAIF/evaluation path; software purpose must be explicit."""
    try:
        manifest = _header(root, expected_content_sha256, expected_purpose)
        name, assignments = _selection(manifest, partition, role)
        rows = _public(root, manifest, name, assignments)
        return tuple(PolicyExample(example_id=row.example_id, prompt=row.prompt) for row in rows)
    except (OSError, ValueError) as exc:
        raise DatasetError("Stage-B public selection failed") from exc


def _check_reference_identity(visible: PublicRow, secret: PrivateRow) -> None:
    a = secret.assignment
    methods = {
        "p1": ("nondegenerate-formula-v1", "characteristic-polynomial-v1"),
        "sw": ("symmetric-denominators-v1", "linear-solve-bch-v1"),
        "normal_order": ("bounded-rewrite-hp1-v1", "unnormalized-ladder-degree4-v1"),
    }
    if (secret.reference.method, secret.oracle.method) != methods[a.family]:
        raise DatasetError("Selected reference/oracle family mismatch")
    if (
        visible.example_id != a.example_id
        or opaque_problem(visible.problem).problem_id != a.example_id
        or visible.problem.problem_id != a.example_id
        or family_of(visible.problem) != a.family
        or visible.problem.digest() != secret.full_instance_hash
        or secret.reference.problem_digest != secret.full_instance_hash
        or leakage_group_id(visible.problem) != a.leakage_group_id
        or eligibility(visible.problem) != a.predicate
        or not secret.oracle.accepted
    ):
        raise DatasetError("Selected reference physics identity mismatch")


def _references(
    root: Path, manifest: StageBManifest, name: str, assignments: tuple[Assignment, ...]
) -> tuple[ReferenceExample, ...]:
    public = _public(root, manifest, name, assignments)
    private = tuple(
        PrivateRow.from_json(line)
        for line in _read(root, manifest, name.replace("public_", "private_")).decode().splitlines()
    )
    if tuple(row.assignment for row in private) != assignments:
        raise DatasetError("Selected reference IDs/counts mismatch")
    for visible, secret in zip(public, private, strict=True):
        _check_reference_identity(visible, secret)
    return tuple(
        ReferenceExample(public=p, private=r) for p, r in zip(public, private, strict=True)
    )


def load_reference_examples(
    root: Path,
    *,
    expected_content_sha256: str,
    partition: Partition,
    role: Role | None = None,
    expected_purpose: Purpose = "sealed_ml",
) -> tuple[ReferenceExample, ...]:
    """RLVR/grading path: only this explicitly selected public/private pair."""
    try:
        manifest = _header(root, expected_content_sha256, expected_purpose)
        name, assignments = _selection(manifest, partition, role)
        return _references(root, manifest, name, assignments)
    except (OSError, ValueError) as exc:
        raise DatasetError("Stage-B reference selection failed") from exc


def load_ml_development(
    root: Path, *, expected_content_sha256: str, role: Role
) -> tuple[PolicyExample, ...]:
    """T7/judge role selection always rejects software artifacts."""
    return load_policy_examples(
        root,
        expected_content_sha256=expected_content_sha256,
        partition="ml_development",
        role=role,
        expected_purpose="sealed_ml",
    )


def _audit_rows(
    manifest: StageBManifest,
    public: tuple[PublicRow, ...],
    private: tuple[PrivateRow, ...],
    report: PoolReport,
) -> None:
    if report.shortfalls or tuple(row.assignment for row in private) != manifest.assignments:
        raise DatasetError("Stage-B incomplete certification/allocation")
    if [row.example_id for row in public] != [a.example_id for a in manifest.assignments]:
        raise DatasetError("Stage-B full public identity mismatch")
    expected_jobs = [
        (family, index)
        for family in FAMILIES
        for index in range(getattr(manifest.config.pool_caps, family))
    ]
    if [(row.family, row.index) for row in report.rows] != expected_jobs:
        raise DatasetError("Incomplete complete-pool audit ledger")
    excluded = {row.leakage_group_id for row in manifest.exclusion_registry.groups}
    if any(row.excluded != (row.leakage_group_id in excluded) for row in report.rows):
        raise DatasetError("Pool ledger exclusion mismatch")
    labels: dict[str, set[str]] = {}
    observed: set[str] = set()
    for row in report.rows:
        if row.leakage_group_id:
            observed.add(row.leakage_group_id)
            if row.predicate:
                labels.setdefault(row.leakage_group_id, set()).add(row.predicate)
    for visible, secret in zip(public, private, strict=True):
        a = secret.assignment
        _check_reference_identity(visible, secret)
        if not any(
            row.family == a.family
            and row.index == secret.candidate_index
            and row.full_instance_hash == secret.full_instance_hash
            and row.leakage_group_id == a.leakage_group_id
            and row.predicate == a.predicate
            and not row.excluded
            for row in report.rows
        ):
            raise DatasetError("Selected representative absent from pool ledger")
        if a.leakage_group_id not in observed:
            raise DatasetError("Allocated group missing from complete pool")
        if any(
            is_structural(label) for label in labels.get(a.leakage_group_id, set())
        ) != is_structural(a.predicate):
            raise DatasetError("Complete-pool structural priority violated")
        expected = certify(
            a, Candidate(family=a.family, index=secret.candidate_index, problem=visible.problem)
        )
        if expected != (visible, secret):
            raise DatasetError("Stage-B independent oracle/reference mismatch")


def _audit_stage_b(
    root: Path,
    *,
    expected_content_sha256: str,
    expected_purpose: Purpose = "sealed_ml",
    pending: bool = False,
) -> AuditedStageB:
    """Explicit full audit; this is the only loader that opens every reference view."""
    try:
        manifest = _header(root, expected_content_sha256, expected_purpose, pending=pending)
        for name in STAGE_B_FILES:
            _read(root, manifest, name)
        public: list[PublicRow] = []
        private: list[PrivateRow] = []
        for _, partition, role in VIEW_SELECTIONS:
            name, assignments = _selection(manifest, partition, role)
            selected = _references(root, manifest, name, assignments)
            public.extend(row.public for row in selected)
            private.extend(row.private for row in selected)
        visible = tuple(sorted(public, key=lambda row: row.example_id))
        secret = tuple(sorted(private, key=lambda row: row.assignment.example_id))
        report = PoolReport.from_json(_read(root, manifest, "pool_report.json").decode())
        _audit_rows(manifest, visible, secret, report)
        return AuditedStageB(manifest=manifest, public=visible, private=secret, report=report)
    except (OSError, ValueError) as exc:
        raise DatasetError("Stage-B full audit failed") from exc


def _terminal_path(path: Path, suffix: str) -> Path:
    return path.with_name(path.name.removesuffix(".inspected.json") + "." + suffix)


def _fsync_directory(path: Path) -> None:
    fd = os.open(path, os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _finish_inventory(path: Path, inventory: InspectionInventory, suffix: str) -> Path:
    target = _terminal_path(path, suffix)
    conflict = _terminal_path(
        path, "failed.inspected.json" if suffix == "generation.json" else "generation.json"
    )
    if conflict.exists():
        raise DatasetError("Conflicting terminal inventory phase")
    raw = _bytes(inventory.model_dump(mode="json"))
    if target.exists():
        if target.read_bytes() != raw:
            raise DatasetError("Conflicting terminal inventory")
    else:
        inventory.write_new(target)
    # Establish terminal directory-entry durability before removing pending.
    _fsync_directory(path.parent)
    if path.exists():
        path.unlink()
    _fsync_directory(path.parent)
    return target


def _validate_inventory(
    path: Path, manifest: StageBManifest, report: PoolReport
) -> InspectionInventory:
    """Pure preflight: reject wrong journals/terminal conflicts before dataset commit."""
    from cmt_rl.dataset_keys import digest

    committed_path = _terminal_path(path, "generation.json")
    if _terminal_path(path, "failed.inspected.json").exists():
        raise DatasetError("Failed terminal inventory cannot be committed")
    recovering_committed = not path.exists()
    inventory = InspectionInventory.from_json(
        (committed_path if recovering_committed else path).read_text()
    )
    expected_phase = (
        "sealed_generation_provenance" if recovering_committed else "pending_sealed_pool_inspection"
    )
    if (
        inventory.purpose != expected_phase
        or inventory.pool_sha256 != manifest.pool_sha256
        or inventory.config_sha256 != digest(manifest.config.model_dump(mode="json"))
    ):
        raise DatasetError("Pending inventory does not belong to this publication")
    required = {row.leakage_group_id for row in report.rows if row.leakage_group_id}
    required.update(row.leakage_group_id for row in manifest.exclusion_registry.groups)
    if not required <= {
        row.leakage_group_id for row in inventory.groups
    } or inventory.attempted_rows != len(report.rows):
        raise DatasetError("Pending inventory omits inspected pool groups/rows")
    if committed_path.exists():
        expected = inventory.model_copy(update={"purpose": "sealed_generation_provenance"})
        if committed_path.read_bytes() != _bytes(expected.model_dump(mode="json")):
            raise DatasetError("Conflicting committed inventory")
    return inventory


def _commit_inventory(path: Path, manifest: StageBManifest, report: PoolReport) -> None:
    inventory = _validate_inventory(path, manifest, report)
    if inventory.purpose == "sealed_generation_provenance":
        return
    _finish_inventory(
        path,
        inventory.model_copy(update={"purpose": "sealed_generation_provenance"}),
        "generation.json",
    )


def publish_stage_b(
    root: Path,
    config: StageBConfig,
    registry: ExclusionRegistry,
    product: BuildProduct,
    *,
    workers: int,
    freeze: ExclusionFreeze | None = None,
) -> Publication:
    """Direct API and CLI share pending/audit/commit/failure handling."""
    if config.stage == "sealed_ml" and product.pending_inventory is None:
        raise DatasetError("Sealed publication requires its pending inventory")
    if product.pending_inventory is not None:
        from cmt_rl.dataset_keys import digest

        pending = InspectionInventory.from_json(product.pending_inventory.read_text())
        if (
            pending != product.inventory
            or pending.purpose != "pending_sealed_pool_inspection"
            or pending.config_sha256 != digest(config.model_dump(mode="json"))
            or pending.pool_sha256 != product.pool_sha256
        ):
            raise DatasetError("Pending inventory/product/config mismatch")
    try:
        return _publish_stage_b(root, config, registry, product, workers=workers, freeze=freeze)
    except Exception:
        # A committed dataset with a remaining journal can be finalized by recovery.
        # Earlier failures are explicitly retired, including direct API failures.
        if (
            product.pending_inventory is not None
            and product.pending_inventory.exists()
            and not (root / "COMPLETE.json").exists()
        ):
            inventory = InspectionInventory.from_json(product.pending_inventory.read_text())
            failed = inventory.model_copy(update={"purpose": "failed_sealed_pool_inspection"})
            _finish_inventory(product.pending_inventory, failed, "failed.inspected.json")
        raise


def audit_stage_b(
    root: Path, *, expected_content_sha256: str, expected_purpose: Purpose = "sealed_ml"
) -> AuditedStageB:
    return _audit_stage_b(
        root, expected_content_sha256=expected_content_sha256, expected_purpose=expected_purpose
    )


def recover_stage_b_publication(
    root: Path,
    *,
    expected_content_sha256: str,
    pending_inventory: Path,
    expected_purpose: Purpose = "sealed_ml",
) -> None:
    """Resume only a fully written/auditable publication; never generate/refill."""
    pending_marker = not (root / "COMPLETE.json").exists()
    audited = _audit_stage_b(
        root,
        expected_content_sha256=expected_content_sha256,
        expected_purpose=expected_purpose,
        pending=pending_marker,
    )
    _validate_inventory(pending_inventory, audited.manifest, audited.report)
    if pending_marker:
        os.replace(root / "COMPLETE.pending", root / "COMPLETE.json")
        fd = os.open(root, os.O_DIRECTORY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    _commit_inventory(pending_inventory, audited.manifest, audited.report)


def retire_pending_stage_b_inventory(path: Path) -> Path:
    """Idempotent explicit abandonment; committed/conflicting states are rejected."""
    failed = _terminal_path(path, "failed.inspected.json")
    if _terminal_path(path, "generation.json").exists():
        raise DatasetError("Committed provenance cannot be retired as a failed pool")
    if not path.exists():
        inventory = InspectionInventory.from_json(failed.read_text())
        if inventory.purpose != "failed_sealed_pool_inspection":
            raise DatasetError("Invalid failed terminal inventory")
        return failed
    inventory = InspectionInventory.from_json(path.read_text())
    if inventory.purpose != "pending_sealed_pool_inspection":
        raise DatasetError("Only pending sealed inspections can be explicitly retired")
    return _finish_inventory(
        path,
        inventory.model_copy(update={"purpose": "failed_sealed_pool_inspection"}),
        "failed.inspected.json",
    )
