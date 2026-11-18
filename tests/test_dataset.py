"""Software-only protocol integration, failure retention and independent storage checks."""

import hashlib
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import pytest

import cmt_rl.dataset_build as builder
import cmt_rl.dataset_io as storage
from cmt_rl.dataset_build import (
    BuildProduct,
    DatasetError,
    InspectedBuildError,
    ShortfallError,
    build_product,
    inspection_inventory,
    resolve_pool,
)
from cmt_rl.dataset_exclusions import compile_software_exclusions
from cmt_rl.dataset_io import (
    Publication,
    load_ml_development,
    load_registry,
    load_software_dataset,
    load_software_policy_examples,
    publish_software_dataset,
)
from cmt_rl.dataset_keys import canonical_json, eligibility, leakage_group_id
from cmt_rl.dataset_pool import generate_candidate, opaque_problem
from cmt_rl.dataset_protocol import (
    BuildConfig,
    Candidate,
    ExclusionRegistry,
    InspectionInventory,
    PoolCaps,
    PrimaryFamily,
)
from cmt_verifier.p1_contracts import P1Problem
from tests.test_dataset_keys import Record, op, p1

ROOT = Path(__file__).resolve().parents[1]
REGISTRY = ROOT / "data/manifests/software_exclusions_v1.json"
CONFIG = ROOT / "configs/dataset_stage_a.json"


@pytest.fixture(scope="session")
def config() -> BuildConfig:
    return BuildConfig.load(CONFIG)


@pytest.fixture(scope="session")
def registry(config: BuildConfig) -> ExclusionRegistry:
    return load_registry(REGISTRY, config.exclusion_registry_sha256)


@pytest.fixture(scope="session")
def pilot(
    config: BuildConfig, registry: ExclusionRegistry, record_inspection: Record
) -> BuildProduct:
    product = build_product(config, registry)
    record_inspection(product.inventory)
    return product


@pytest.fixture
def published(
    tmp_path: Path, config: BuildConfig, registry: ExclusionRegistry, pilot: BuildProduct
) -> tuple[Path, Publication]:
    path = tmp_path / "pilot"
    return path, publish_software_dataset(path, config, registry, pilot, workers=1)


def zero_config(config: BuildConfig, **caps: int) -> BuildConfig:
    value = config.model_dump(mode="json")
    value["pool_caps"] = {"p1": 0, "sw": 0, "normal_order": 0} | caps
    for counts in value["counts"].values():
        for key in counts:
            counts[key] = 0
    return BuildConfig.from_json(json.dumps(value))


def test_registry_complete_and_pin(
    config: BuildConfig, registry: ExclusionRegistry, tmp_path: Path
) -> None:
    assert compile_software_exclusions(ROOT) == registry
    assert len(registry.groups) == 173
    assert "t6-advisor-inspected-groups" in {s.name for s in registry.sources}
    different = ExclusionRegistry(sources=(), groups=())
    with pytest.raises(DatasetError, match="registry mismatch"):
        build_product(zero_config(config), different)
    bad = tmp_path / "registry.json"
    bad.write_text(registry.model_dump_json(indent=2))
    with pytest.raises(DatasetError):
        load_registry(bad, config.exclusion_registry_sha256)


@pytest.mark.parametrize(
    "payload",
    [
        '{"seed":1,"seed":2}',
        '{"seed":1,"s\\u0065ed":2}',
        '{"seed":NaN}',
        '{"seed":Infinity}',
        '{"seed":true}',
    ],
)
def test_strict_config_no_output(payload: str, tmp_path: Path) -> None:
    cfg = tmp_path / "config.json"
    cfg.write_text(payload)
    output = tmp_path / "output"
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "cmt_rl.dataset_stage_a",
            "--config",
            str(cfg),
            "--exclusions",
            str(REGISTRY),
            "--output",
            str(output),
        ],
        capture_output=True,
    )
    assert result.returncode != 0
    assert not output.exists()
    assert not output.with_name(output.name + ".inspected.json").exists()


def test_pilot_allocation_and_inventory(pilot: BuildProduct, registry: ExclusionRegistry) -> None:
    assert len(pilot.public) == 56
    assert not pilot.report.shortfalls
    assert pilot.report.final_target_shortfalls
    assert len(pilot.report.raw_structural_patterns) == 4
    assert pilot.report.raw_structural_adjoint_classes == 3
    assignments = [row.assignment for row in pilot.private]
    keys = {a.leakage_group_id for a in assignments}
    assert len(keys) == 56
    assert not keys & {g.leakage_group_id for g in registry.groups}
    future = {g.leakage_group_id for g in pilot.future_exclusions}
    assert future == {g.leakage_group_id for g in registry.groups} | {
        r.leakage_group_id for r in pilot.report.rows if r.leakage_group_id
    }
    for family in ("p1", "sw", "normal_order"):
        dev = [a for a in assignments if a.family == family and a.partition == "ml_development"]
        assert Counter(a.development_role for a in dev) == {
            "model_selection": 2,
            "judge_rubric_tuning": 1,
            "judge_acceptance": 1,
        }
    for visible, secret in zip(pilot.public, pilot.private, strict=True):
        assert "partition" not in visible.model_dump()
        assert "reference" not in visible.model_dump()
        assert visible.problem.problem_id == secret.assignment.example_id
        assert len(visible.problem.problem_id) == 64
        assert secret.oracle.accepted
    assert len(pilot.inventory.groups) == len(future)


def test_structural_priority_synthetic(
    config: BuildConfig, registry: ExclusionRegistry, record_inspection: Record
) -> None:
    # Same exact channels, different active raw presentations/dimensions.
    ordinary = p1((0, -1, 2), (2, (1, 1)))
    structural = p1((0, -1, 2, 2), (2, 1, 1))
    normal_ordinary = op((1, ("a", "adag", "adag", "a")), (1, ("a", "adag")))
    normal_structural = op((1, ("a", "adag", "a", "adag")))
    pairs = ((ordinary, structural), (normal_ordinary, normal_structural))
    for a, b in pairs:
        for p in (a, b):
            record_inspection(p)
        assert leakage_group_id(a) == leakage_group_id(b)
        family: PrimaryFamily = "p1" if isinstance(a, P1Problem) else "normal_order"
        candidates = (
            Candidate(family=family, index=0, problem=opaque_problem(a)),
            Candidate(family=family, index=1, problem=opaque_problem(b)),
        )
        jobs = tuple((config, family, i) for i in range(2))
        # Deliberately no software exclusions: this is a pure resolution fixture.
        groups, report = resolve_pool(
            config, ExclusionRegistry(sources=(), groups=()), candidates, jobs
        )
        record_inspection(inspection_inventory(config, registry, candidates, jobs, report))
        assert report.structural_promotions == (leakage_group_id(a),)
        assert len(groups) == 1
        assert groups[0].representative.problem == candidates[1].problem
        assert eligibility(groups[0].representative.problem) == groups[0].label


def test_resolution_failure_retains_prefix(
    config: BuildConfig, registry: ExclusionRegistry, record_inspection: Record, tmp_path: Path
) -> None:
    cfg = zero_config(config, p1=2)
    first = generate_candidate((cfg, "p1", 0))
    assert first is not None
    record_inspection(first.problem)
    invalid = first.model_copy(update={"index": 17})
    path = tmp_path / "failed.inspected.json"
    with pytest.raises(InspectedBuildError, match="resolution failed") as caught:
        build_product(cfg, registry, candidates=(first, invalid), inspection_output=path)
    error = caught.value
    record_inspection(error.inventory)
    assert leakage_group_id(first.problem) in {g.leakage_group_id for g in error.inventory.groups}
    assert len(error.report.rows) == 1
    assert InspectionInventory.from_json(path.read_text()) == error.inventory
    assert isinstance(error.__cause__, DatasetError)
    jobs: tuple[tuple[BuildConfig, PrimaryFamily, int], ...] = ((cfg, "p1", 0), (cfg, "p1", 1))
    with pytest.raises(InspectedBuildError) as direct:
        resolve_pool(cfg, registry, (first, invalid), jobs)
    assert direct.value.inventory == error.inventory


@pytest.mark.parametrize(
    "stage", ["allocate", "energy_reference", "series_final", "check_energy_series"]
)
def test_postresolution_failure_keeps_inventory(
    stage: str,
    config: BuildConfig,
    registry: ExclusionRegistry,
    record_inspection: Record,
    tmp_path: Path,
) -> None:
    path = tmp_path / "inspection.json"
    with patch.object(builder, stage, side_effect=RuntimeError("injected")):
        with pytest.raises(InspectedBuildError) as caught:
            build_product(config, registry, inspection_output=path)
    record_inspection(caught.value.inventory)
    assert len(caught.value.inventory.groups) >= 534
    assert InspectionInventory.from_json(path.read_text()) == caught.value.inventory
    with pytest.raises(FileExistsError):
        caught.value.inventory.write_new(path)


def test_shortfall_and_construction_failure(
    config: BuildConfig, registry: ExclusionRegistry, record_inspection: Record, tmp_path: Path
) -> None:
    cfg = config.model_copy(update={"pool_caps": PoolCaps(p1=1, sw=0, normal_order=0)})
    path = tmp_path / "shortfall.json"
    with pytest.raises(ShortfallError) as caught:
        build_product(cfg, registry, candidates=(None,), inspection_output=path)
    inventory = caught.value.inventory
    assert inventory is not None
    record_inspection(inventory)
    assert inventory.attempted_rows == 1 and inventory.constructed_rows == 0
    assert len(inventory.construction_failures) == 1
    assert path.exists()


def test_count_and_process_independent(
    config: BuildConfig,
    registry: ExclusionRegistry,
    pilot: BuildProduct,
    record_inspection: Record,
    tmp_path: Path,
) -> None:
    cfg = zero_config(config, p1=1, sw=1, normal_order=1)
    for family in ("p1", "sw", "normal_order"):
        a = generate_candidate((config, family, 0))
        b = generate_candidate((cfg, family, 0))
        assert a == b and a is not None
        record_inspection(a.problem)
    other = build_product(config, registry, workers=2)
    record_inspection(other.inventory)
    assert other == pilot
    one = publish_software_dataset(tmp_path / "one", config, registry, pilot, workers=1)
    two = publish_software_dataset(tmp_path / "two", config, registry, other, workers=2)
    assert one.content_sha256 == two.content_sha256
    assert one.execution_sha256 != two.execution_sha256


def test_full_audit_and_public_boundary(published: tuple[Path, Publication]) -> None:
    root, pub = published
    assert len(load_software_dataset(root, expected_content_sha256=pub.content_sha256).public) == 56
    original = Path.read_bytes
    allowed = {
        "COMPLETE.json",
        "content_manifest.json",
        "execution.json",
        "public_ml_model_selection.jsonl",
    }

    def guarded(path: Path) -> bytes:
        if path.parent == root and path.name not in allowed:
            raise AssertionError(path.name)
        return original(path)

    with (
        patch.object(Path, "read_bytes", guarded),
        patch.object(storage, "certify", side_effect=AssertionError),
    ):
        rows = load_software_policy_examples(
            root,
            expected_content_sha256=pub.content_sha256,
            partition="ml_development",
            role="model_selection",
        )
    assert len(rows) == 6
    (root / "private.jsonl").write_bytes(b"corrupt")
    assert (
        load_software_policy_examples(
            root,
            expected_content_sha256=pub.content_sha256,
            partition="ml_development",
            role="model_selection",
        )
        == rows
    )
    with pytest.raises(DatasetError):
        load_software_dataset(root, expected_content_sha256=pub.content_sha256)
    with pytest.raises(DatasetError):
        load_ml_development(
            root, expected_content_sha256=pub.content_sha256, role="model_selection"
        )


@pytest.mark.parametrize(
    "failure", ["pin", "ambiguous_role", "marker", "extra", "selected", "execution", "symlink"]
)
def test_storage_fail_closed(failure: str, published: tuple[Path, Publication]) -> None:
    root, pub = published
    expected = pub.content_sha256
    if failure == "pin":
        expected = "0" * 64
    elif failure == "marker":
        (root / "COMPLETE.json").unlink()
    elif failure == "extra":
        (root / "extra").write_text("")
    elif failure == "selected":
        (root / "public_ml_model_selection.jsonl").write_text("")
    elif failure == "execution":
        (root / "execution.json").write_text("{}")
    elif failure == "symlink":
        path = root / "private.jsonl"
        path.unlink()
        path.symlink_to(root / "public.jsonl")
    with pytest.raises(DatasetError):
        load_software_policy_examples(
            root,
            expected_content_sha256=expected,
            partition="ml_development",
            role=None if failure == "ambiguous_role" else "model_selection",
        )


def repin(root: Path, manifest: dict[str, object]) -> str:
    raw = (canonical_json(manifest) + "\n").encode()
    (root / "content_manifest.json").write_bytes(raw)
    identity = hashlib.sha256(raw).hexdigest()
    marker = json.loads((root / "COMPLETE.json").read_text())
    marker["content_sha256"] = identity
    (root / "COMPLETE.json").write_text(json.dumps(marker))
    return identity


@pytest.mark.parametrize("failure", ["protocol", "descriptor", "schema", "registry"])
def test_incompatible_manifest(failure: str, published: tuple[Path, Publication]) -> None:
    root, _ = published
    manifest = json.loads((root / "content_manifest.json").read_text())
    if failure == "protocol":
        manifest["config"]["protocol"] = "future"
    elif failure == "descriptor":
        manifest["descriptor_versions"]["p1"] = "future"
    elif failure == "schema":
        manifest["schema_version"] = 2
    else:
        manifest["config"]["exclusion_registry_sha256"] = "0" * 64
    expected = repin(root, manifest)
    with pytest.raises(DatasetError):
        load_software_policy_examples(root, expected_content_sha256=expected, partition="train")
    with pytest.raises(DatasetError):
        load_software_dataset(root, expected_content_sha256=expected)


def test_unrelated_sources_compatible(published: tuple[Path, Publication]) -> None:
    root, pub = published
    from cmt_rl.dataset_protocol import FileHash

    changed = (*builder.source_hashes(), FileHash(path="cmt_rl/future_judge.py", sha256="0" * 64))
    with patch.object(storage, "source_hashes", return_value=changed):
        assert load_software_policy_examples(
            root, expected_content_sha256=pub.content_sha256, partition="train"
        )
        assert load_software_dataset(root, expected_content_sha256=pub.content_sha256)


def test_publish_rejects_wrong_registry_and_overwrite(
    config: BuildConfig, pilot: BuildProduct, registry: ExclusionRegistry, tmp_path: Path
) -> None:
    root = tmp_path / "data"
    with pytest.raises(DatasetError):
        publish_software_dataset(
            root, config, ExclusionRegistry(sources=(), groups=()), pilot, workers=1
        )
    assert not root.exists()
    publish_software_dataset(root, config, registry, pilot, workers=1)
    with pytest.raises(FileExistsError):
        publish_software_dataset(root, config, registry, pilot, workers=1)


@pytest.mark.parametrize("injection", ["private_field", "prompt"])
def test_rehashed_public_injection_rejected(
    injection: str, published: tuple[Path, Publication]
) -> None:
    root, _ = published
    name = "public_ml_model_selection.jsonl"
    rows = [json.loads(line) for line in (root / name).read_text().splitlines()]
    if injection == "private_field":
        rows[0]["reference"] = {"coefficient": "123"}
    else:
        rows[0]["prompt"] += "\nPrivate split: judge acceptance"
    raw = "".join(canonical_json(row) + "\n" for row in rows).encode()
    (root / name).write_bytes(raw)
    manifest = json.loads((root / "content_manifest.json").read_text())
    for item in manifest["files"]:
        if item["path"] == name:
            item["sha256"] = hashlib.sha256(raw).hexdigest()
    expected = repin(root, manifest)
    with pytest.raises(DatasetError):
        load_software_policy_examples(
            root,
            expected_content_sha256=expected,
            partition="ml_development",
            role="model_selection",
        )


def test_inspection_extension_and_advisor_inventory(
    registry: ExclusionRegistry, pilot: BuildProduct, tmp_path: Path
) -> None:
    from pydantic import TypeAdapter

    from cmt_rl.dataset_exclusions import extend_inspection_exclusions
    from cmt_rl.dataset_protocol import Problem

    advisor = json.loads((ROOT / "results/reviews/t6_advisor_inspected_groups.json").read_text())
    adapter: TypeAdapter[Problem] = TypeAdapter(Problem)  # type: ignore[arg-type]
    for case in advisor["cases"]:
        problem = adapter.validate_json(json.dumps(case["problem"]))
        assert leakage_group_id(problem) == case["leakage_group_id"]
    path = tmp_path / "inspection.json"
    pilot.inventory.write_new(path)
    combined = extend_inspection_exclusions(registry, (path,))
    assert {g.leakage_group_id for g in combined.groups} == {
        g.leakage_group_id for g in pilot.inventory.groups
    }
    assert combined.sources[-1].sha256 == hashlib.sha256(path.read_bytes()).hexdigest()
    with pytest.raises(ValueError, match="Duplicate"):
        extend_inspection_exclusions(combined, (path,))
    journal = tmp_path / "journal.jsonl"
    journal.write_text(pilot.inventory.groups[0].model_dump_json() + "\n")
    assert extend_inspection_exclusions(registry, (journal,)).sources[-1].groups == (
        pilot.inventory.groups[0].leakage_group_id,
    )
