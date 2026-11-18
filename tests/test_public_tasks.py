"""Public-only loading from the accepted, excluded software artifact, never ML data."""

import hashlib
import json
import shutil
from pathlib import Path
from typing import IO, Any, cast
from unittest.mock import patch

import pytest
from pydantic import ValidationError

import cmt_rl.dataset_build as build
import cmt_rl.dataset_sealed as sealed
from cmt_rl.dataset_build import DatasetError
from cmt_rl.dataset_io import VIEW_SELECTIONS
from cmt_rl.dataset_protocol import Partition, PolicyExample, Role
from cmt_rl.public_tasks import PublicTask, answer_contract_for, load_public_tasks
from cmt_verifier.contracts import MatrixSeries, OperatorPolynomial, Series
from cmt_verifier.format_contracts import (
    MatrixAnswerContract,
    OperatorAnswerContract,
    SeriesAnswerContract,
)
from cmt_verifier.operator_contracts import OperatorProblem
from cmt_verifier.p1_contracts import P1Problem
from cmt_verifier.sw_contracts import SWProblem

ROOT = Path("artifacts/t6b/software-wheel-reviewed")
PIN = "04a08d2050c04cf787df51a0a2d437efe2ae92a4de0c99489d07a412deb0f69b"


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
def test_public_task_scope_and_policy_compatibility(
    partition: Partition, role: Role | None, count: int
) -> None:
    selected = next(name for name, p, r in VIEW_SELECTIONS if p == partition and r == role)
    allowed = {"COMPLETE.json", "content_manifest.json", "execution.json", selected}
    opened: set[str] = set()
    original = Path.open

    def guarded(path: Path, *args: Any, **kwargs: Any) -> IO[Any]:
        if path.parent == ROOT:
            assert path.name in allowed, path.name
            opened.add(path.name)
        return cast(IO[Any], original(path, *args, **kwargs))

    with (
        patch.object(Path, "open", guarded),
        patch.object(sealed, "certify", side_effect=AssertionError("private certification")),
        patch.object(build, "energy_reference", side_effect=AssertionError("private reference")),
        patch.object(build, "sw_reference", side_effect=AssertionError("private reference")),
        patch.object(build, "operator_reference", side_effect=AssertionError("private reference")),
        patch.object(build, "check_energy_series", side_effect=AssertionError("oracle")),
        patch.object(build, "check_sw_series", side_effect=AssertionError("oracle")),
        patch.object(build, "check_operator_polynomial", side_effect=AssertionError("oracle")),
        patch.object(
            sealed, "leakage_group_id", side_effect=AssertionError("no leakage computation")
        ),
    ):
        tasks = load_public_tasks(
            ROOT,
            expected_content_sha256=PIN,
            partition=partition,
            role=role,
            expected_purpose="software_validation",
        )
    assert len(tasks) == count and opened == allowed
    legacy = sealed.load_policy_examples(
        ROOT,
        expected_content_sha256=PIN,
        partition=partition,
        role=role,
        expected_purpose="software_validation",
    )
    assert tuple(task.as_policy_example() for task in tasks) == legacy
    for task in tasks:
        assert isinstance(task, PolicyExample)
        assert task.content_sha256 == PIN and task.purpose == "software_validation"
        assert task.partition == partition and task.development_role == role
        assert task.answer_contract == answer_contract_for(task.problem)
        assert PublicTask.model_validate_json(task.model_dump_json()) == task
        if isinstance(task.problem, P1Problem):
            assert isinstance(task.answer_contract, SeriesAnswerContract)
        elif isinstance(task.problem, SWProblem):
            assert isinstance(task.answer_contract, MatrixAnswerContract)
        else:
            assert isinstance(task.answer_contract, OperatorAnswerContract)
            assert task.answer_contract.max_eta == 0


def test_public_loader_default_rejects_software_and_ambiguous_roles() -> None:
    with pytest.raises(DatasetError):
        load_public_tasks(ROOT, expected_content_sha256=PIN, partition="train")
    with pytest.raises(DatasetError):
        load_public_tasks(
            ROOT,
            expected_content_sha256=PIN,
            partition="ml_development",
            expected_purpose="software_validation",
        )
    with pytest.raises(DatasetError):
        load_public_tasks(
            ROOT,
            expected_content_sha256="0" * 64,
            partition="train",
            expected_purpose="software_validation",
        )
    with pytest.raises(DatasetError):
        load_public_tasks(
            ROOT,
            expected_content_sha256=PIN,
            partition="train",
            role="model_selection",
            expected_purpose="software_validation",
        )


def test_private_and_unselected_corruption_irrelevant(tmp_path: Path) -> None:
    copy = tmp_path / "software"
    shutil.copytree(ROOT, copy)
    (copy / "private_ml_model_selection.jsonl").write_text("invalid private data")
    (copy / "private_structural_test.jsonl").write_text("invalid private data")
    (copy / "public_parameter_test.jsonl").write_text("unselected invalid public data")
    result = load_public_tasks(
        copy,
        expected_content_sha256=PIN,
        partition="ml_development",
        role="model_selection",
        expected_purpose="software_validation",
    )
    assert len(result) == 6
    (copy / "COMPLETE.json").unlink()
    with pytest.raises(DatasetError):
        load_public_tasks(
            copy,
            expected_content_sha256=PIN,
            partition="ml_development",
            role="model_selection",
            expected_purpose="software_validation",
        )


def test_typed_task_contract_and_metadata_cannot_be_spoofed() -> None:
    task = load_public_tasks(
        ROOT, expected_content_sha256=PIN, partition="train", expected_purpose="software_validation"
    )[0]
    for update in (
        {"answer_contract": {"kind": "series", "shape": (4,)}},
        {"development_role": "judge_acceptance"},
        {"example_id": "0" * 64},
        {"prompt": task.prompt + "\nsecret reference: 1"},
    ):
        with pytest.raises(ValidationError):
            PublicTask.model_validate(task.model_copy(update=update))


def test_hp_derived_contracts_from_excluded_analytic_anchors(
    operator_examples: dict[str, tuple[OperatorProblem, OperatorPolynomial]],
    p1_examples: dict[str, tuple[P1Problem, Series]],
    sw_examples: dict[str, tuple[SWProblem, MatrixSeries]],
) -> None:
    for problem, _ in operator_examples.values():
        contract = answer_contract_for(problem)
        assert isinstance(contract, OperatorAnswerContract)
        assert contract.max_eta == (0 if problem.task == "normal_order" else 1)
        assert contract.task == problem.task
    for p1_problem, _ in p1_examples.values():
        assert answer_contract_for(p1_problem) == SeriesAnswerContract()
    for sw_problem, _ in sw_examples.values():
        assert answer_contract_for(sw_problem) == MatrixAnswerContract()


def test_t6_source_and_review_artifacts_stay_immutable() -> None:
    accepted = json.loads(Path("results/reviews/t6_stage_b_preexecution.json").read_text())
    for record in accepted["source_hashes"]:
        assert (
            hashlib.sha256((Path("src") / record["path"]).read_bytes()).hexdigest()
            == record["sha256"]
        )
    for name, digest in accepted["pins"].items():
        assert hashlib.sha256(Path(name).read_bytes()).hexdigest() == digest


def test_valid_but_wrong_answer_contract_rejected() -> None:
    tasks = load_public_tasks(
        ROOT,
        expected_content_sha256=PIN,
        partition="ml_development",
        role="model_selection",
        expected_purpose="software_validation",
    )
    for task in tasks:
        wrong = (
            MatrixAnswerContract()
            if task.answer_contract.kind == "series"
            else SeriesAnswerContract()
        )
        with pytest.raises(ValidationError):
            PublicTask.model_validate(task.model_copy(update={"answer_contract": wrong}))


def test_software_task_groups_are_already_excluded() -> None:
    from cmt_rl.dataset_protocol import ExclusionRegistry
    from cmt_rl.dataset_sealed_protocol import StageBManifest

    manifest = StageBManifest.from_json((ROOT / "content_manifest.json").read_text())
    registry = ExclusionRegistry.from_json(
        Path("data/manifests/software_exclusions_t6_stage_b_review.json").read_text()
    )
    assert {a.leakage_group_id for a in manifest.assignments} <= {
        g.leakage_group_id for g in registry.groups
    }
