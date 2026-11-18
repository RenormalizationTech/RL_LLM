"""Fresh-directory publication and pinned, fail-closed software policy loading."""

import hashlib
import os
import sys
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from pydantic import ValidationError

from cmt_rl.dataset_build import (
    FAMILIES,
    PARTITIONS,
    BuildProduct,
    DatasetError,
    certify,
    render_public,
    source_hashes,
)
from cmt_rl.dataset_keys import (
    canonical_json,
    eligibility,
    family_of,
    is_structural,
    leakage_group_id,
)
from cmt_rl.dataset_protocol import (
    FINAL_TARGETS,
    Assignment,
    BuildConfig,
    Candidate,
    CompleteMarker,
    ContentManifest,
    ExclusionRegistry,
    ExecutionMetadata,
    FileHash,
    Partition,
    PolicyExample,
    PoolReport,
    PrivateRow,
    PublicRow,
    Role,
)

VIEW_SELECTIONS: tuple[tuple[str, Partition, Role | None], ...] = (
    ("public_train.jsonl", "train", None),
    ("public_ml_model_selection.jsonl", "ml_development", "model_selection"),
    ("public_ml_judge_rubric_tuning.jsonl", "ml_development", "judge_rubric_tuning"),
    ("public_ml_judge_acceptance.jsonl", "ml_development", "judge_acceptance"),
    ("public_parameter_test.jsonl", "parameter_test", None),
    ("public_structural_test.jsonl", "structural_test", None),
)
DATA_FILES = (
    "public.jsonl",
    "private.jsonl",
    "pool_report.json",
    *(view[0] for view in VIEW_SELECTIONS),
)
ALL_FILES = (*DATA_FILES, "content_manifest.json", "execution.json", "COMPLETE.json")


@dataclass(frozen=True)
class Publication:
    content_sha256: str
    execution_sha256: str


@dataclass(frozen=True)
class SoftwareDataset:
    manifest: ContentManifest
    public: tuple[PublicRow, ...]
    private: tuple[PrivateRow, ...]
    report: PoolReport


def _bytes(value: object) -> bytes:
    return (canonical_json(value) + "\n").encode()


def _hash(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _policy_payloads(
    public: tuple[PublicRow, ...], assignments: tuple[Assignment, ...]
) -> dict[str, bytes]:
    payloads = {}
    for name, partition, role in VIEW_SELECTIONS:
        ids = {
            a.example_id
            for a in assignments
            if a.partition == partition and a.development_role == role
        }
        payloads[name] = b"".join(
            _bytes(row.model_dump(mode="json")) for row in public if row.example_id in ids
        )
    return payloads


def _write_new(path: Path, raw: bytes) -> None:
    with path.open("xb") as stream:
        stream.write(raw)
        stream.flush()
        os.fsync(stream.fileno())


def publish_software_dataset(
    root: Path,
    config: BuildConfig,
    registry: ExclusionRegistry,
    product: BuildProduct,
    *,
    workers: int,
) -> Publication:
    if product.report.shortfalls:
        raise DatasetError("Cannot publish a shortfall")
    payloads = {
        "public.jsonl": b"".join(_bytes(row.model_dump(mode="json")) for row in product.public),
        "private.jsonl": b"".join(_bytes(row.model_dump(mode="json")) for row in product.private),
        "pool_report.json": _bytes(product.report.model_dump(mode="json")),
    }
    payloads.update(
        _policy_payloads(product.public, tuple(row.assignment for row in product.private))
    )
    manifest = ContentManifest(
        config=config,
        source_hashes=source_hashes(),
        exclusion_registry=registry,
        pool_sha256=product.pool_sha256,
        files=tuple(FileHash(path=name, sha256=_hash(payloads[name])) for name in DATA_FILES),
        assignments=tuple(row.assignment for row in product.private),
        future_ml_exclusions=product.future_exclusions,
    )
    _validate_bundle(manifest, product.public, product.private, product.report)
    content = _bytes(manifest.model_dump(mode="json"))
    execution = _bytes(
        ExecutionMetadata(
            workers=workers, python=sys.version, recorded_at_utc=datetime.now(UTC).isoformat()
        ).model_dump(mode="json")
    )
    marker = CompleteMarker(content_sha256=_hash(content), execution_sha256=_hash(execution))
    root.mkdir(parents=True, exist_ok=False)
    # Incomplete failed publications are retained and rejected; never overwrite/reuse them.
    for name, raw in (
        *payloads.items(),
        ("content_manifest.json", content),
        ("execution.json", execution),
    ):
        _write_new(root / name, raw)
    _write_new(root / "COMPLETE.pending", _bytes(marker.model_dump(mode="json")))
    os.replace(root / "COMPLETE.pending", root / "COMPLETE.json")
    descriptor = os.open(root, os.O_DIRECTORY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)
    return Publication(
        content_sha256=marker.content_sha256, execution_sha256=marker.execution_sha256
    )


def load_registry(path: Path, expected_sha256: str) -> ExclusionRegistry:
    raw = path.read_bytes()
    if _hash(raw) != expected_sha256:
        raise DatasetError("Exclusion registry hash mismatch")
    return ExclusionRegistry.from_json(raw.decode())


def load_software_dataset(root: Path, *, expected_content_sha256: str) -> SoftwareDataset:
    try:
        return _load(root, expected_content_sha256)
    except (OSError, ValueError, ValidationError) as exc:
        raise DatasetError("Software dataset validation failed") from exc


def _load_header(root: Path, expected: str) -> ContentManifest:
    if root.is_symlink() or set(path.name for path in root.iterdir()) != set(ALL_FILES):
        raise DatasetError("Incomplete or unexpected dataset files")
    if any((root / name).is_symlink() or not (root / name).is_file() for name in ALL_FILES):
        raise DatasetError("Dataset files must be ordinary local files")
    marker = CompleteMarker.from_json((root / "COMPLETE.json").read_text())
    raw = (root / "content_manifest.json").read_bytes()
    if _hash(raw) != expected or marker.content_sha256 != expected:
        raise DatasetError("Pinned content manifest mismatch")
    execution = (root / "execution.json").read_bytes()
    if marker.execution_sha256 != _hash(execution):
        raise DatasetError("Execution metadata hash mismatch")
    ExecutionMetadata.from_json(execution.decode())
    manifest = ContentManifest.from_json(raw.decode())
    # Source hashes are immutable provenance, not a whole-package compatibility lock.
    # Literal schema/protocol/descriptor versions above reject unsupported formats.
    if manifest.planned_final_targets != FINAL_TARGETS:
        raise DatasetError("Dataset target convention mismatch")
    if tuple(row.path for row in manifest.files) != DATA_FILES:
        raise DatasetError("Noncanonical data file allowlist")
    if (
        _hash(_bytes(manifest.exclusion_registry.model_dump(mode="json")))
        != manifest.config.exclusion_registry_sha256
    ):
        raise DatasetError("Embedded exclusion registry pin mismatch")
    return manifest


def _load(root: Path, expected: str) -> SoftwareDataset:
    manifest = _load_header(root, expected)
    for item in manifest.files:
        if _hash((root / item.path).read_bytes()) != item.sha256:
            raise DatasetError("Data file hash mismatch")
    public = tuple(
        PublicRow.from_json(line) for line in (root / "public.jsonl").read_text().splitlines()
    )
    private = tuple(
        PrivateRow.from_json(line) for line in (root / "private.jsonl").read_text().splitlines()
    )
    report = PoolReport.from_json((root / "pool_report.json").read_text())
    for name, expected_bytes in _policy_payloads(public, manifest.assignments).items():
        if (root / name).read_bytes() != expected_bytes:
            raise DatasetError("Policy view/assignment mismatch")
    return _validate_bundle(manifest, public, private, report)


def _validate_bundle(
    manifest: ContentManifest,
    public: tuple[PublicRow, ...],
    private: tuple[PrivateRow, ...],
    report: PoolReport,
) -> SoftwareDataset:
    if (
        _hash(_bytes(manifest.exclusion_registry.model_dump(mode="json")))
        != manifest.config.exclusion_registry_sha256
    ):
        raise DatasetError("Embedded exclusion registry pin mismatch")
    if (
        report.shortfalls
        or len(public) != len(private)
        or len(private) != len(manifest.assignments)
    ):
        raise DatasetError("Incomplete row/accounting set")
    if tuple(row.assignment for row in private) != manifest.assignments:
        raise DatasetError("Private assignment mismatch")
    ids = [row.example_id for row in public]
    groups = [row.assignment.leakage_group_id for row in private]
    excluded = {row.leakage_group_id for row in manifest.exclusion_registry.groups}
    observed = {row.leakage_group_id for row in report.rows if row.leakage_group_id}
    exported = {row.leakage_group_id for row in manifest.future_ml_exclusions}
    if (
        len(ids) != len(set(ids))
        or ids != sorted(ids)
        or len(groups) != len(set(groups))
        or set(groups) & excluded
        or not (observed | excluded) <= exported
    ):
        raise DatasetError("Leakage/exclusion/export accounting mismatch")
    label_sets: dict[str, set[str]] = {}
    for row in report.rows:
        if row.leakage_group_id and row.predicate:
            label_sets.setdefault(row.leakage_group_id, set()).add(row.predicate)
    for visible, secret in zip(public, private, strict=True):
        a = secret.assignment
        if (
            visible.example_id != visible.problem.problem_id
            or visible.example_id != a.example_id
            or family_of(visible.problem) != a.family
            or leakage_group_id(visible.problem) != a.leakage_group_id
            or visible.problem.digest() != secret.full_instance_hash
            or eligibility(visible.problem) != a.predicate
            or visible.prompt != render_public(visible.problem)
            or secret.reference.problem_digest != secret.full_instance_hash
        ):
            raise DatasetError("Public/private physics identity mismatch")
        structural = any(
            is_structural(label) for label in label_sets.get(a.leakage_group_id, set())
        )
        if (a.partition == "structural_test") != is_structural(
            a.predicate
        ) or structural != is_structural(a.predicate):
            raise DatasetError("Raw structural-priority predicate mismatch")
        recomputed_public, recomputed_private = certify(
            a, Candidate(family=a.family, index=secret.candidate_index, problem=visible.problem)
        )
        if recomputed_public != visible or recomputed_private != secret:
            raise DatasetError("Independent oracle/reference mismatch")
    for family in FAMILIES:
        counts = getattr(manifest.config.counts, family)
        for partition in PARTITIONS:
            if sum(
                a.family == family and a.partition == partition for a in manifest.assignments
            ) != getattr(counts, partition):
                raise DatasetError("Partition quota mismatch")
        dev = [
            a
            for a in manifest.assignments
            if a.family == family and a.partition == "ml_development"
        ]
        for role, fraction in (
            ("model_selection", 2),
            ("judge_rubric_tuning", 4),
            ("judge_acceptance", 4),
        ):
            if sum(a.development_role == role for a in dev) != len(dev) // fraction:
                raise DatasetError("Development role quota mismatch")
    return SoftwareDataset(manifest, public, private, report)


def load_software_policy_examples(
    root: Path, *, expected_content_sha256: str, partition: Partition, role: Role | None = None
) -> tuple[PolicyExample, ...]:
    """Open only the requested public view; never private data or other views."""
    try:
        manifest = _load_header(root, expected_content_sha256)
        matches = [name for name, p, r in VIEW_SELECTIONS if p == partition and r == role]
        if len(matches) != 1:
            raise DatasetError("An exact public partition/development role is required")
        name = matches[0]
        raw = (root / name).read_bytes()
        expected_hash = next(item.sha256 for item in manifest.files if item.path == name)
        if _hash(raw) != expected_hash:
            raise DatasetError("Public policy view hash mismatch")
        rows = tuple(PublicRow.from_json(line) for line in raw.decode().splitlines())
        allowed = sorted(
            a.example_id
            for a in manifest.assignments
            if a.partition == partition and a.development_role == role
        )
        if [row.example_id for row in rows] != allowed:
            raise DatasetError("Public policy view identity mismatch")
        for row in rows:
            if row.example_id != row.problem.problem_id or row.prompt != render_public(row.problem):
                raise DatasetError("Policy prompt must contain only its public physics fields")
        return tuple(PolicyExample(example_id=row.example_id, prompt=row.prompt) for row in rows)
    except (OSError, ValueError, ValidationError) as exc:
        raise DatasetError("Public policy view validation failed") from exc


def load_ml_development(
    root: Path, *, expected_content_sha256: str, role: Role
) -> tuple[PolicyExample, ...]:
    _load_header(root, expected_content_sha256)
    raise DatasetError("Software-validation pilots are ineligible for ML development/T7")
