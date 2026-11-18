"""Stage-B software tests: no production RNG stream is ever generated."""

import hashlib
import json
from dataclasses import replace
from pathlib import Path
from typing import IO, Any, cast
from unittest.mock import patch

import pytest
from pydantic import ValidationError

import cmt_rl.dataset_sealed as sealed
from cmt_rl.dataset_build import BuildProduct, DatasetError, build_product
from cmt_rl.dataset_io import (
    VIEW_SELECTIONS,
    Publication,
    load_registry,
    load_software_dataset,
    load_software_policy_examples,
    publish_software_dataset,
)
from cmt_rl.dataset_protocol import (
    BuildConfig,
    ExclusionRegistry,
    InspectionInventory,
    Partition,
    Role,
)
from cmt_rl.dataset_sealed import (
    audit_stage_b,
    build_stage_b,
    load_ml_development,
    load_policy_examples,
    load_reference_examples,
    publish_stage_b,
)
from cmt_rl.dataset_sealed_freeze import freeze_stage_b_exclusions
from cmt_rl.dataset_sealed_protocol import (
    ACCEPTED_STAGE_A_REGISTRY_SHA256,
    ExclusionFreeze,
    ReferenceExample,
    StageBConfig,
    StageBManifest,
)
from tests.test_dataset import repin
from tests.test_dataset_keys import Record

BASE = Path("data/manifests/software_exclusions_t6_stage_a.json")


@pytest.fixture(scope="session")
def b_config() -> StageBConfig:
    values = BuildConfig.load("configs/dataset_stage_a.json").model_dump()
    values["protocol"] = "cmt-dataset-stage-b-v1"
    return StageBConfig.model_validate(values)


@pytest.fixture(scope="session")
def b_registry(b_config: StageBConfig) -> ExclusionRegistry:
    return load_registry(
        Path("data/manifests/software_exclusions_v1.json"), b_config.exclusion_registry_sha256
    )


@pytest.fixture(scope="session")
def b_product(
    b_config: StageBConfig, b_registry: ExclusionRegistry, record_inspection: Record
) -> BuildProduct:
    product = build_stage_b(b_config, b_registry)
    record_inspection(product.inventory)
    return product


@pytest.fixture
def b_published(
    tmp_path: Path, b_config: StageBConfig, b_registry: ExclusionRegistry, b_product: BuildProduct
) -> tuple[Path, Publication]:
    root = tmp_path / "stage-b-software"
    return root, publish_stage_b(root, b_config, b_registry, b_product, workers=1)


def test_stage_separation(
    b_published: tuple[Path, Publication],
    b_config: StageBConfig,
    b_registry: ExclusionRegistry,
    b_product: BuildProduct,
    tmp_path: Path,
) -> None:
    root, pin = b_published
    assert (
        audit_stage_b(
            root, expected_content_sha256=pin.content_sha256, expected_purpose="software_validation"
        ).public
        == b_product.public
    )
    for loader in (load_policy_examples, load_reference_examples):
        with pytest.raises(DatasetError):
            loader(root, expected_content_sha256=pin.content_sha256, partition="train")
    with pytest.raises(DatasetError):
        load_ml_development(
            root, expected_content_sha256=pin.content_sha256, role="model_selection"
        )
    with pytest.raises(DatasetError):
        audit_stage_b(root, expected_content_sha256=pin.content_sha256)
    with pytest.raises(DatasetError):
        load_software_dataset(root, expected_content_sha256=pin.content_sha256)
    with pytest.raises(DatasetError):
        load_software_policy_examples(
            root, expected_content_sha256=pin.content_sha256, partition="train"
        )
    old_config = BuildConfig.load("configs/dataset_stage_a.json")
    stage_a = tmp_path / "stage-a"
    old_pin = publish_software_dataset(stage_a, old_config, b_registry, b_product, workers=1)
    with pytest.raises(DatasetError):
        load_policy_examples(
            stage_a,
            expected_content_sha256=old_pin.content_sha256,
            partition="train",
            expected_purpose="software_validation",
        )
    with pytest.raises(ValidationError):
        build_product(b_config, b_registry)  # type: ignore[arg-type]


@pytest.mark.parametrize("private", [False, True])
@pytest.mark.parametrize(
    ("partition", "role", "count"),
    [
        ("train", None, 20),
        ("ml_development", "model_selection", 6),
        ("ml_development", "judge_rubric_tuning", 3),
        ("ml_development", "judge_acceptance", 3),
        ("parameter_test", None, 12),
        ("structural_test", None, 12),
    ],
)
def test_selected_pair_read_traps(
    private: bool,
    partition: Partition,
    role: Role | None,
    count: int,
    b_published: tuple[Path, Publication],
) -> None:
    root, pin = b_published
    view = next(name for name, p, r in VIEW_SELECTIONS if p == partition and r == role)
    allowed = {"COMPLETE.json", "content_manifest.json", "execution.json", view}
    if private:
        allowed.add(view.replace("public_", "private_"))
    original = Path.open
    opened: set[str] = set()

    def guarded(path: Path, *args: Any, **kwargs: Any) -> IO[Any]:
        if path.parent == root:
            assert path.name in allowed, path.name
            opened.add(path.name)
        return cast(IO[Any], original(path, *args, **kwargs))

    loader = load_reference_examples if private else load_policy_examples
    with (
        patch.object(Path, "open", guarded),
        patch.object(sealed, "certify", side_effect=AssertionError("no runtime full audit")),
    ):
        rows = loader(
            root,
            expected_content_sha256=pin.content_sha256,
            partition=partition,
            role=role,
            expected_purpose="software_validation",
        )
    assert len(rows) == count
    assert opened == allowed
    public = load_policy_examples(
        root,
        expected_content_sha256=pin.content_sha256,
        partition=partition,
        role=role,
        expected_purpose="software_validation",
    )
    if private:
        assert [r.public.prompt for r in cast(tuple[ReferenceExample, ...], rows)] == [
            r.prompt for r in public
        ]


@pytest.mark.parametrize(
    ("partition", "role"),
    [
        ("ml_development", None),
        ("train", "model_selection"),
        ("ml_development", "bogus"),
        ("bogus", None),
    ],
)
def test_ambiguous_roles_fail(
    partition: str, role: str | None, b_published: tuple[Path, Publication]
) -> None:
    root, pin = b_published
    for loader in (load_policy_examples, load_reference_examples):
        with pytest.raises(DatasetError):
            loader(
                root,
                expected_content_sha256=pin.content_sha256,
                partition=cast(Partition, partition),
                role=cast(Role | None, role),
                expected_purpose="software_validation",
            )


@pytest.mark.parametrize(
    "failure", ["pin", "marker", "extra", "execution", "public", "private", "symlink"]
)
def test_tamper_and_incomplete(failure: str, b_published: tuple[Path, Publication]) -> None:
    root, pin = b_published
    expected = pin.content_sha256
    if failure == "pin":
        expected = "0" * 64
    elif failure == "marker":
        (root / "COMPLETE.json").unlink()
    elif failure == "extra":
        (root / "unexpected").write_text("")
    elif failure == "execution":
        (root / "execution.json").write_text("{}")
    elif failure == "public":
        (root / "public_ml_model_selection.jsonl").write_text("")
    elif failure == "private":
        (root / "private_ml_model_selection.jsonl").write_text("")
    else:
        path = root / "private_train.jsonl"
        path.unlink()
        path.symlink_to(root / "public_train.jsonl")
    if failure == "private":
        assert (
            len(
                load_policy_examples(
                    root,
                    expected_content_sha256=expected,
                    partition="ml_development",
                    role="model_selection",
                    expected_purpose="software_validation",
                )
            )
            == 6
        )
    else:
        with pytest.raises(DatasetError):
            load_policy_examples(
                root,
                expected_content_sha256=expected,
                partition="ml_development",
                role="model_selection",
                expected_purpose="software_validation",
            )
    with pytest.raises(DatasetError):
        load_reference_examples(
            root,
            expected_content_sha256=expected,
            partition="ml_development",
            role="model_selection",
            expected_purpose="software_validation",
        )
    with pytest.raises(DatasetError):
        audit_stage_b(
            root, expected_content_sha256=expected, expected_purpose="software_validation"
        )


def test_other_private_test_corruption_does_not_affect_selected(
    b_published: tuple[Path, Publication],
) -> None:
    root, pin = b_published
    (root / "private_structural_test.jsonl").write_text("corrupt")
    (root / "public_parameter_test.jsonl").write_text("corrupt")
    assert (
        len(
            load_reference_examples(
                root,
                expected_content_sha256=pin.content_sha256,
                partition="ml_development",
                role="model_selection",
                expected_purpose="software_validation",
            )
        )
        == 6
    )
    with pytest.raises(DatasetError):
        audit_stage_b(
            root, expected_content_sha256=pin.content_sha256, expected_purpose="software_validation"
        )


@pytest.mark.parametrize(
    "field", ["schema_version", "protocol", "purpose", "role", "quota", "descriptor"]
)
def test_manifest_compatibility_and_metadata(
    field: str, b_published: tuple[Path, Publication]
) -> None:
    root, _ = b_published
    data = json.loads((root / "content_manifest.json").read_text())
    if field == "schema_version":
        data[field] = 2
    elif field == "protocol":
        data[field] = "future"
    elif field == "purpose":
        data[field] = "sealed_ml"
    elif field == "descriptor":
        data["descriptor_versions"]["sw"] = "future"
    elif field == "role":
        next(a for a in data["assignments"] if a["development_role"] == "judge_acceptance")[
            "development_role"
        ] = "model_selection"
    else:
        data["assignments"].pop()
    expected = repin(root, data)
    with pytest.raises(DatasetError):
        load_policy_examples(
            root,
            expected_content_sha256=expected,
            partition="train",
            expected_purpose="software_validation",
        )


@pytest.mark.parametrize("version", [True, 1.0])
def test_schema_version_strict(
    version: bool | float, b_published: tuple[Path, Publication]
) -> None:
    freeze: dict[str, object] = {
        "base": {"path": str(BASE), "sha256": ACCEPTED_STAGE_A_REGISTRY_SHA256},
        "journal_roots": [],
        "inspections": [],
        "registry_sha256": "0" * 64,
        "schema_version": version,
    }
    with pytest.raises(ValidationError):
        ExclusionFreeze.from_json(json.dumps(freeze))
    root, _ = b_published
    manifest = json.loads((root / "content_manifest.json").read_text())
    manifest["schema_version"] = version
    with pytest.raises(ValidationError):
        StageBManifest.from_json(json.dumps(manifest))
    manifest["config"]["schema_version"] = version
    with pytest.raises(ValidationError):
        StageBConfig.from_json(json.dumps(manifest["config"]))


def test_missing_rows_and_identity_rejected(b_published: tuple[Path, Publication]) -> None:
    root, _ = b_published
    name = "private_train.jsonl"
    rows = (root / name).read_text().splitlines()
    rows.pop()
    raw = ("\n".join(rows) + "\n").encode()
    (root / name).write_bytes(raw)
    data = json.loads((root / "content_manifest.json").read_text())
    next(r for r in data["files"] if r["path"] == name)["sha256"] = hashlib.sha256(raw).hexdigest()
    expected = repin(root, data)
    with pytest.raises(DatasetError):
        load_reference_examples(
            root,
            expected_content_sha256=expected,
            partition="train",
            expected_purpose="software_validation",
        )


def test_process_content_stability(
    b_config: StageBConfig,
    b_registry: ExclusionRegistry,
    b_product: BuildProduct,
    tmp_path: Path,
    record_inspection: Record,
) -> None:
    repeat = build_stage_b(b_config, b_registry, workers=2)
    record_inspection(repeat.inventory)
    assert repeat == b_product
    a = publish_stage_b(tmp_path / "one", b_config, b_registry, b_product, workers=1)
    b = publish_stage_b(tmp_path / "two", b_config, b_registry, repeat, workers=2)
    assert a.content_sha256 == b.content_sha256
    assert a.execution_sha256 != b.execution_sha256
    with pytest.raises(FileExistsError):
        publish_stage_b(tmp_path / "one", b_config, b_registry, b_product, workers=1)
    broken = replace(b_product, private=b_product.private[:-1])
    with pytest.raises(DatasetError):
        publish_stage_b(tmp_path / "broken", b_config, b_registry, broken, workers=1)
    assert not (tmp_path / "broken").exists()


def test_freeze_and_production_guard_no_generation(tmp_path: Path, b_product: BuildProduct) -> None:
    journal = tmp_path / "journals"
    journal.mkdir()
    inventory = journal / "software.inspected.json"
    b_product.inventory.write_new(inventory)
    registry_path = tmp_path / "registry.json"
    freeze_path = tmp_path / "freeze.json"
    config_path = tmp_path / "config.json"
    config = freeze_stage_b_exclusions(
        base=BASE,
        registry_output=registry_path,
        freeze_output=freeze_path,
        config_output=config_path,
        journal_roots=(str(journal),),
    )
    assert config.seed == 20261122 and config.salt == "t6-stage-b-sealed-v1"
    assert sum(sum(c.values()) for c in config.counts.model_dump().values()) == 1640
    freeze = ExclusionFreeze.from_json(freeze_path.read_text())
    registry = load_registry(registry_path, config.exclusion_registry_sha256)
    with patch.object(
        sealed, "_build_product", side_effect=RuntimeError("generation stub")
    ) as call:
        with pytest.raises(RuntimeError, match="generation stub"):
            build_stage_b(
                config, registry, freeze=freeze, inspection_output=tmp_path / "run.inspected.json"
            )
        call.assert_called_once()
        call.reset_mock()
        (journal / "new.inspected.json").write_bytes(inventory.read_bytes())
        with pytest.raises(DatasetError, match="New inspection"):
            build_stage_b(
                config, registry, freeze=freeze, inspection_output=tmp_path / "run.inspected.json"
            )
        call.assert_not_called()
        (journal / "new.inspected.json").unlink()
        inventory.write_text(inventory.read_text() + " ")
        with pytest.raises(DatasetError, match="changed after freeze"):
            build_stage_b(
                config, registry, freeze=freeze, inspection_output=tmp_path / "run.inspected.json"
            )
        call.assert_not_called()
        with pytest.raises(DatasetError):
            build_stage_b(config, registry)
        call.assert_not_called()
    # Fixed production configuration cannot be shrunk/refilled/reseeded to pass.
    for key, value in [
        ("seed", 20261123),
        ("salt", "other"),
        ("proposal_attempts", 63),
        ("pool_caps", dict(p1=999, sw=1000, normal_order=1000)),
        ("counts", b_product.inventory.model_dump()),
    ]:
        data = config.model_dump()
        data[key] = value
        with pytest.raises(ValidationError):
            StageBConfig.model_validate(data)
    for key in ("seed", "salt"):
        data = BuildConfig.load("configs/dataset_stage_a.json").model_dump()
        data["protocol"] = "cmt-dataset-stage-b-v1"
        data[key] = config.model_dump()[key]
        with pytest.raises(ValidationError):
            StageBConfig.model_validate(data)


def test_actual_base_existing_sources_are_verified_once(tmp_path: Path) -> None:
    from cmt_rl.dataset_sealed import validate_freeze

    with patch(
        "cmt_rl.dataset_build.generate_candidate", side_effect=AssertionError("freeze-only")
    ):
        config = freeze_stage_b_exclusions(
            base=BASE,
            registry_output=tmp_path / "registry.json",
            freeze_output=tmp_path / "freeze.json",
            config_output=tmp_path / "config.json",
            journal_roots=("artifacts/t6",),
        )
        registry = load_registry(tmp_path / "registry.json", config.exclusion_registry_sha256)
        freeze = ExclusionFreeze.from_json((tmp_path / "freeze.json").read_text())
        original = load_registry(BASE, ACCEPTED_STAGE_A_REGISTRY_SHA256)
        assert {g.leakage_group_id for g in original.groups} <= {
            g.leakage_group_id for g in registry.groups
        }
        assert len({s.name for s in registry.sources}) == len(registry.sources)
        assert {s.name for s in original.sources} & {s.path for s in freeze.inspections}
        validate_freeze(config, registry, freeze, check_inputs=True)
    # Changed known source is an error instead of being silently appended or replaced.
    from cmt_rl.dataset_sealed_freeze import merge_inspections

    source = next(s for s in original.sources if s.name.endswith(".inspected.json"))
    old = Path.read_bytes

    def changed(path: Path) -> bytes:
        return b"changed" if path.as_posix() == source.name else old(path)

    with patch.object(Path, "read_bytes", changed), pytest.raises(ValueError, match="changed"):
        merge_inspections(original, (Path(source.name),))


def test_successful_generation_provenance_is_not_software(
    tmp_path: Path,
    b_config: StageBConfig,
    b_registry: ExclusionRegistry,
    b_product: BuildProduct,
) -> None:
    from cmt_rl.dataset_exclusions import extend_inspection_exclusions
    from cmt_rl.dataset_sealed_freeze import discover_inspections

    journal = tmp_path / "journals"
    journal.mkdir()
    config = freeze_stage_b_exclusions(
        base=BASE,
        registry_output=tmp_path / "registry.json",
        freeze_output=tmp_path / "freeze.json",
        config_output=tmp_path / "config.json",
        journal_roots=(str(journal),),
    )
    registry = load_registry(tmp_path / "registry.json", config.exclusion_registry_sha256)
    freeze = ExclusionFreeze.from_json((tmp_path / "freeze.json").read_text())
    pending = b_product.inventory.model_copy(update={"purpose": "pending_sealed_pool_inspection"})
    for name in ("first", "repeat"):
        path = journal / (name + ".inspected.json")
        pending.write_new(path)
        phase = replace(b_product, inventory=pending, pending_inventory=path)
        assert path in discover_inspections(freeze.journal_roots)
        publish_stage_b(journal / name, b_config, b_registry, phase, workers=1)
        assert not path.exists()
        saved = journal / (name + ".generation.json")
        assert (
            InspectionInventory.from_json(saved.read_text()).purpose
            == "sealed_generation_provenance"
        )
        assert discover_inspections(freeze.journal_roots) == ()
        # The production boundary still accepts the original frozen registry;
        # generation is stubbed, so no production candidate is touched.
        with patch.object(sealed, "_build_product", side_effect=RuntimeError("generation stub")):
            with pytest.raises(RuntimeError, match="generation stub"):
                build_stage_b(
                    config,
                    registry,
                    freeze=freeze,
                    inspection_output=journal / "unused.inspected.json",
                )
    with pytest.raises(ValueError, match="provenance"):
        extend_inspection_exclusions(registry, (journal / "first.generation.json",))
    software = journal / "genuine.inspected.json"
    b_product.inventory.write_new(software)
    with patch.object(sealed, "_build_product", side_effect=AssertionError("must not generate")):
        with pytest.raises(DatasetError, match="New inspection"):
            build_stage_b(
                config,
                registry,
                freeze=freeze,
                inspection_output=journal / "blocked.inspected.json",
            )


@pytest.mark.parametrize("swapped", ["reference", "oracle", "both"])
def test_crossfamily_reference_oracle_rejected(
    swapped: str, b_published: tuple[Path, Publication]
) -> None:
    root, _ = b_published
    name = "private_train.jsonl"
    rows = [json.loads(line) for line in (root / name).read_text().splitlines()]
    target = next(row for row in rows if row["assignment"]["family"] == "p1")
    other = next(row for row in rows if row["assignment"]["family"] == "sw")
    if swapped in ("reference", "both"):
        target["reference"] = dict(other["reference"])
        target["reference"]["problem_digest"] = target["full_instance_hash"]
    if swapped in ("oracle", "both"):
        target["oracle"] = other["oracle"]
    raw = "".join(
        json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n" for row in rows
    ).encode()
    (root / name).write_bytes(raw)
    manifest = json.loads((root / "content_manifest.json").read_text())
    next(item for item in manifest["files"] if item["path"] == name)["sha256"] = hashlib.sha256(
        raw
    ).hexdigest()
    expected = repin(root, manifest)
    with pytest.raises(DatasetError):
        load_reference_examples(
            root,
            expected_content_sha256=expected,
            partition="train",
            expected_purpose="software_validation",
        )


def test_changed_public_instance_cannot_retain_opaque_id(
    b_published: tuple[Path, Publication],
    record_inspection: Record,
) -> None:
    from fractions import Fraction

    from cmt_rl.dataset_build import render_public
    from cmt_rl.dataset_protocol import PublicRow
    from cmt_verifier.p1_contracts import P1Problem, RationalComplex, exact

    root, _ = b_published
    name = "public_train.jsonl"
    rows = [PublicRow.from_json(line) for line in (root / name).read_text().splitlines()]
    index = next(i for i, row in enumerate(rows) if isinstance(row.problem, P1Problem))
    row = rows[index]
    assert isinstance(row.problem, P1Problem)
    problem = row.problem
    matrix = [list(line) for line in problem.v]
    n = problem.target
    matrix[n][n] = RationalComplex(real=exact(matrix[n][n].real.as_fraction() + Fraction(1, 101)))
    changed = P1Problem.model_validate(
        problem.model_copy(update={"v": tuple(tuple(line) for line in matrix)})
    )
    record_inspection(changed)
    rows[index] = PublicRow(
        example_id=row.example_id, problem=changed, prompt=render_public(changed)
    )
    raw = "".join(item.model_dump_json() + "\n" for item in rows).encode()
    (root / name).write_bytes(raw)
    manifest = json.loads((root / "content_manifest.json").read_text())
    next(item for item in manifest["files"] if item["path"] == name)["sha256"] = hashlib.sha256(
        raw
    ).hexdigest()
    expected = repin(root, manifest)
    with patch.object(sealed, "certify", side_effect=AssertionError("public-only")):
        with pytest.raises(DatasetError):
            load_policy_examples(
                root,
                expected_content_sha256=expected,
                partition="train",
                expected_purpose="software_validation",
            )
    with pytest.raises(DatasetError):
        audit_stage_b(
            root, expected_content_sha256=expected, expected_purpose="software_validation"
        )


@pytest.mark.parametrize("field", ["seed", "salt"])
def test_reserved_identity_all_software_pool_entrypoints(field: str) -> None:
    from cmt_rl.dataset_pool import generate_candidate
    from cmt_rl.dataset_protocol import PoolConfig

    original = BuildConfig.load("configs/dataset_stage_a.json")
    value = 20261122 if field == "seed" else "t6-stage-b-sealed-v1"
    for config_type, values in (
        (BuildConfig, original.model_dump()),
        (PoolConfig, original.model_dump(exclude={"stage", "protocol"})),
        (StageBConfig, dict(original.model_dump(), protocol="cmt-dataset-stage-b-v1")),
    ):
        values[field] = value
        with pytest.raises(ValidationError):
            config_type.model_validate(values)
    # Even a caller using unchecked model_copy cannot reach the PRNG.
    unsafe = original.model_copy(update={field: value})
    with patch("cmt_rl.dataset_pool.random.Random", side_effect=AssertionError("no RNG")):
        with pytest.raises(ValidationError):
            generate_candidate((unsafe, "p1", 0))


def test_reserved_seed_all_development_generators() -> None:
    from cmt_rl.operator_development import OperatorDevelopmentConfig
    from cmt_rl.p1_development import DevelopmentConfig
    from cmt_rl.sw_development import SWDevelopmentConfig

    for cls in (DevelopmentConfig, SWDevelopmentConfig, OperatorDevelopmentConfig):
        with pytest.raises(ValidationError):
            cls(seed=20261122)


@pytest.mark.parametrize("kind", ["missing", "file"])
def test_missing_inspection_root_is_not_empty(kind: str, tmp_path: Path) -> None:
    from cmt_rl.dataset_sealed_freeze import discover_inspections

    root = tmp_path / "root"
    if kind == "file":
        root.write_text("not a directory")
    with pytest.raises(ValueError, match="missing or not a directory"):
        discover_inspections((str(root),))
    with pytest.raises(ValueError):
        freeze_stage_b_exclusions(
            base=BASE,
            registry_output=tmp_path / "registry.json",
            freeze_output=tmp_path / "freeze.json",
            config_output=tmp_path / "config.json",
            journal_roots=(str(root),),
        )
    assert not (tmp_path / "config.json").exists()
    empty = tmp_path / "empty"
    empty.mkdir()
    assert discover_inspections((str(empty),)) == ()


def test_pending_survives_build_until_shared_publish_failure(
    tmp_path: Path, b_product: BuildProduct
) -> None:
    journal = tmp_path / "journals"
    journal.mkdir()
    config = freeze_stage_b_exclusions(
        base=BASE,
        registry_output=tmp_path / "registry.json",
        freeze_output=tmp_path / "freeze.json",
        config_output=tmp_path / "config.json",
        journal_roots=(str(journal),),
    )
    registry = load_registry(tmp_path / "registry.json", config.exclusion_registry_sha256)
    freeze = ExclusionFreeze.from_json((tmp_path / "freeze.json").read_text())
    from cmt_rl.dataset_keys import digest

    path = journal / "pending.inspected.json"
    pending = b_product.inventory.model_copy(
        update={
            "purpose": "pending_sealed_pool_inspection",
            "config_sha256": digest(config.model_dump(mode="json")),
        }
    )

    def stub(*args: object, **kwargs: Any) -> BuildProduct:
        pending.write_new(kwargs["inspection_output"])
        return replace(b_product, inventory=pending)

    with patch.object(sealed, "_build_product", side_effect=stub):
        product = build_stage_b(config, registry, freeze=freeze, inspection_output=path)
    assert path.exists() and product.pending_inventory == path
    assert not (journal / "pending.generation.json").exists()
    # This intentionally small software fixture cannot satisfy sealed quotas.
    # The shared direct publisher must retain a failed-pool journal on rejection.
    with pytest.raises(DatasetError):
        publish_stage_b(tmp_path / "rejected", config, registry, product, workers=1, freeze=freeze)
    failed = journal / "pending.failed.inspected.json"
    assert not path.exists()
    assert (
        InspectionInventory.from_json(failed.read_text()).purpose == "failed_sealed_pool_inspection"
    )
    assert not (tmp_path / "rejected").exists()


@pytest.mark.parametrize("interruption", ["before_complete", "after_complete"])
def test_interrupted_publication_recovers_without_generation(
    interruption: str,
    tmp_path: Path,
    b_config: StageBConfig,
    b_registry: ExclusionRegistry,
    b_product: BuildProduct,
) -> None:
    from cmt_rl.dataset_sealed import recover_stage_b_publication

    path = tmp_path / "run.inspected.json"
    pending = b_product.inventory.model_copy(update={"purpose": "pending_sealed_pool_inspection"})
    pending.write_new(path)
    product = replace(b_product, inventory=pending, pending_inventory=path)
    root = tmp_path / "data"
    function = "_audit_stage_b" if interruption == "before_complete" else "_commit_inventory"
    with patch.object(sealed, function, side_effect=KeyboardInterrupt("simulated interruption")):
        with pytest.raises(KeyboardInterrupt):
            publish_stage_b(root, b_config, b_registry, product, workers=1)
    assert path.exists()
    marker = root / ("COMPLETE.pending" if interruption == "before_complete" else "COMPLETE.json")
    expected = json.loads(marker.read_text())["content_sha256"]
    if interruption == "before_complete":
        with pytest.raises(DatasetError):
            load_policy_examples(
                root,
                expected_content_sha256=expected,
                partition="train",
                expected_purpose="software_validation",
            )
    with patch(
        "cmt_rl.dataset_build.generate_candidate",
        side_effect=AssertionError("recovery must not generate"),
    ):
        recover_stage_b_publication(
            root,
            expected_content_sha256=expected,
            pending_inventory=path,
            expected_purpose="software_validation",
        )
    recover_stage_b_publication(
        root,
        expected_content_sha256=expected,
        pending_inventory=path,
        expected_purpose="software_validation",
    )
    assert (root / "COMPLETE.json").exists() and not path.exists()
    assert (
        InspectionInventory.from_json((tmp_path / "run.generation.json").read_text()).purpose
        == "sealed_generation_provenance"
    )
    assert (
        len(
            load_policy_examples(
                root,
                expected_content_sha256=expected,
                partition="train",
                expected_purpose="software_validation",
            )
        )
        == 20
    )


def test_explicit_retirement_of_unrecoverable_pending(
    tmp_path: Path, b_product: BuildProduct
) -> None:
    from cmt_rl.dataset_exclusions import extend_inspection_exclusions
    from cmt_rl.dataset_sealed import retire_pending_stage_b_inventory

    path = tmp_path / "failed.inspected.json"
    b_product.inventory.model_copy(update={"purpose": "pending_sealed_pool_inspection"}).write_new(
        path
    )
    registry = load_registry(BASE, ACCEPTED_STAGE_A_REGISTRY_SHA256)
    with pytest.raises(ValueError, match="recovery or explicit retirement"):
        extend_inspection_exclusions(registry, (path,))
    retired = retire_pending_stage_b_inventory(path)
    assert not path.exists() and retired.exists()
    assert len(extend_inspection_exclusions(registry, (retired,)).groups) >= 3624


@pytest.mark.parametrize(
    "failure", ["pool", "config", "coverage", "failed_terminal", "committed_conflict"]
)
def test_recovery_preflight_never_promotes_wrong_or_conflicting_journal(
    failure: str,
    b_published: tuple[Path, Publication],
    b_product: BuildProduct,
    tmp_path: Path,
) -> None:
    from cmt_rl.dataset_sealed import recover_stage_b_publication

    root, pin = b_published
    audited = audit_stage_b(
        root, expected_content_sha256=pin.content_sha256, expected_purpose="software_validation"
    )
    (root / "COMPLETE.json").rename(root / "COMPLETE.pending")
    path = tmp_path / "recovery.inspected.json"
    pending = b_product.inventory.model_copy(update={"purpose": "pending_sealed_pool_inspection"})
    if failure == "pool":
        pending = pending.model_copy(update={"pool_sha256": "0" * 64})
    elif failure == "config":
        pending = pending.model_copy(update={"config_sha256": "0" * 64})
    elif failure == "coverage":
        pending = pending.model_copy(update={"groups": ()})
    pending.write_new(path)
    if failure == "failed_terminal":
        pending.model_copy(update={"purpose": "failed_sealed_pool_inspection"}).write_new(
            tmp_path / "recovery.failed.inspected.json"
        )
    elif failure == "committed_conflict":
        pending.model_copy(
            update={"purpose": "sealed_generation_provenance", "pool_sha256": "0" * 64}
        ).write_new(tmp_path / "recovery.generation.json")
    with patch.object(sealed, "_audit_stage_b", return_value=audited):
        with pytest.raises(DatasetError):
            recover_stage_b_publication(
                root,
                expected_content_sha256=pin.content_sha256,
                pending_inventory=path,
                expected_purpose="software_validation",
            )
    assert (root / "COMPLETE.pending").exists()
    assert not (root / "COMPLETE.json").exists()
    assert path.exists()


def test_inventory_and_terminal_directory_durability(
    tmp_path: Path, b_product: BuildProduct
) -> None:
    import os
    import stat

    from cmt_rl.dataset_sealed import retire_pending_stage_b_inventory

    real_fsync = os.fsync
    events: list[str] = []

    def synced(fd: int) -> None:
        events.append("directory" if stat.S_ISDIR(os.fstat(fd).st_mode) else "file")
        real_fsync(fd)

    path = tmp_path / "durable.inspected.json"
    pending = b_product.inventory.model_copy(update={"purpose": "pending_sealed_pool_inspection"})
    with patch("os.fsync", synced):
        pending.write_new(path)
    assert events == ["file", "directory"]
    events.clear()
    real_unlink = Path.unlink

    def unlinked(target: Path, missing_ok: bool = False) -> None:
        events.append("unlink_pending")
        real_unlink(target, missing_ok=missing_ok)

    with patch("os.fsync", synced), patch.object(Path, "unlink", unlinked):
        retire_pending_stage_b_inventory(path)
    unlink = events.index("unlink_pending")
    assert events[0] == "file"
    assert "directory" in events[1:unlink]
    assert events[-1] == "directory" and unlink < len(events) - 1


def test_retirement_retry_idempotent_and_committed_conflicts(
    tmp_path: Path, b_product: BuildProduct
) -> None:
    from cmt_rl.dataset_sealed import retire_pending_stage_b_inventory

    path = tmp_path / "retire.inspected.json"
    pending = b_product.inventory.model_copy(update={"purpose": "pending_sealed_pool_inspection"})
    pending.write_new(path)
    failed = retire_pending_stage_b_inventory(path)
    raw = failed.read_bytes()
    assert retire_pending_stage_b_inventory(path) == failed
    assert failed.read_bytes() == raw
    pending.model_copy(update={"purpose": "sealed_generation_provenance"}).write_new(
        tmp_path / "retire.generation.json"
    )
    with pytest.raises(DatasetError, match="Committed"):
        retire_pending_stage_b_inventory(path)
    assert failed.read_bytes() == raw


def test_pending_plus_identical_failed_retires_idempotently(
    tmp_path: Path, b_product: BuildProduct
) -> None:
    from cmt_rl.dataset_sealed import retire_pending_stage_b_inventory

    path = tmp_path / "retry.inspected.json"
    pending = b_product.inventory.model_copy(update={"purpose": "pending_sealed_pool_inspection"})
    pending.write_new(path)
    failed = tmp_path / "retry.failed.inspected.json"
    pending.model_copy(update={"purpose": "failed_sealed_pool_inspection"}).write_new(failed)
    assert retire_pending_stage_b_inventory(path) == failed
    assert not path.exists()
    assert retire_pending_stage_b_inventory(path) == failed
