"""Bounded inventories on existing excluded/manual examples, never role rows."""

import pytest

from cmt_rl.private_fixture_transforms import enumerate_slot_transforms, serialize_map
from cmt_rl.private_rubric import grade_private
from cmt_rl.private_rubric_contracts import TruthIdentity, VerifiedTruth, digest
from cmt_rl.private_truth_worker import certify_proposed_truth, complete_map


@pytest.mark.parametrize("family", ["p1", "sw", "operator"])
def test_inventory_bounded_deterministic_and_regraded(
    family, p1_examples, sw_examples, operator_examples
):
    groups = {"p1": p1_examples, "sw": sw_examples, "operator": operator_examples}[family]
    # Already accepted analytic anchors, no generated input groups.
    for problem, values in groups.values():
        raw = serialize_map(problem, dict(complete_map(problem, values)))
        truth = certify_proposed_truth(
            problem, raw, TruthIdentity(case_id=problem.problem_id, purpose="excluded_software")
        )
        assert isinstance(truth, VerifiedTruth)
        for kind in ("exact", "equivalent", "critical", "partial25", "partial50", "partial75"):
            first = enumerate_slot_transforms(problem, truth, kind)
            second = enumerate_slot_transforms(problem, truth, kind)
            assert first == second and len(first.attempts) <= 32
            assert first.problem_sha256 == truth.certificate.problem_sha256
            for index, attempt in enumerate(first.attempts):
                assert attempt.index == index
                assert attempt.candidate_sha256 == digest(attempt.candidate_final_json)
                assert attempt.annotation == grade_private(
                    problem, attempt.candidate_final_json, truth
                )
                assert attempt.eligible == (attempt.rejection is None)
            if first.selected_index is not None:
                selected = first.attempts[first.selected_index]
                assert selected.eligible and first.state == "selected"
                assert (
                    selected.annotation.ticks
                    == {
                        "exact": 4,
                        "equivalent": 4,
                        "critical": 0,
                        "partial25": 1,
                        "partial50": 2,
                        "partial75": 3,
                    }[kind]
                )
            else:
                assert first.state == "infeasible"
            if kind in ("exact", "equivalent", "critical"):
                assert first.state == "selected"
            if family == "p1" and kind in ("partial25", "partial50"):
                assert first.state == "infeasible"


def test_zero_equivalence_minimum_not_fabricated(operator_examples):
    problem, values = operator_examples["zero_cancellation"]
    truth = certify_proposed_truth(
        problem,
        serialize_map(problem, dict(complete_map(problem, values))),
        TruthIdentity(case_id="zero", purpose="manual_software"),
    )
    assert isinstance(truth, VerifiedTruth)
    inventory = enumerate_slot_transforms(problem, truth, "equivalent")
    assert inventory.state == "selected"
    # Empty map has no coefficient to change algebraically: do not invent one.
    assert all(not a.eligible for a in inventory.attempts if a.algebraic_equivalence)
    assert any(a.rejection == "duplicate_candidate" for a in inventory.attempts)
    for kind in ("partial25", "partial50", "partial75"):
        assert enumerate_slot_transforms(problem, truth, kind).state == "infeasible"


def test_public_request_never_contains_private_annotation(monkeypatch):
    # Import and run the actual frozen public request path with private-module
    # imports/open calls blocked. Only an accepted excluded public task is used.
    import builtins

    from cmt_rl.judge_binding import validate_original_format
    from cmt_rl.judge_request import prepare_judge_request
    from tests.g1_helpers import original, snapshot, spec, tasks

    names = ("private_rubric", "private_truth", "private_fixture")
    real_import, real_open = builtins.__import__, builtins.open

    def guarded_import(name, *args, **kwargs):
        if any(part in name for part in names):
            pytest.fail("Private runtime import")
        return real_import(name, *args, **kwargs)

    def guarded_open(file, *args, **kwargs):
        if any(part in str(file) for part in names):
            pytest.fail("Private runtime file access")
        return real_open(file, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", guarded_import)
    monkeypatch.setattr(builtins, "open", guarded_open)
    value = original(tasks()[0])
    # The frozen public API signatures are checked below; no private labels supplied.
    expected = snapshot(value)
    result = validate_original_format(value, expected)
    assert result.status == "valid"
    prepared = prepare_judge_request(value, expected, spec())
    for forbidden in (
        b"truth_sha256",
        b"certificate_sha256",
        b"candidate_sha256",
        b"expected_ticks",
    ):
        assert forbidden not in prepared.wire_bytes


@pytest.mark.parametrize(
    "change",
    [
        {"state": "infeasible"},
        {"selected_index": None},
        {"selected_index": 1},
        {"problem_sha256": "0" * 64},
        {"truth_sha256": "0" * 64},
        {"slot_kind": "critical"},
    ],
)
def test_inventory_rejects_contradictory_state(change, p1_examples):
    from pydantic import ValidationError

    from cmt_rl.private_fixture_transforms import TransformInventory

    problem, values = p1_examples["nonzero_cubic"]
    truth = certify_proposed_truth(
        problem,
        serialize_map(problem, dict(complete_map(problem, values))),
        TruthIdentity(case_id="schema-inventory", purpose="manual_software"),
    )
    assert isinstance(truth, VerifiedTruth)
    inventory = enumerate_slot_transforms(problem, truth, "exact")
    with pytest.raises(ValidationError):
        TransformInventory.model_validate(inventory.model_copy(update=change))


def test_attempt_bytes_annotation_and_inventory_index_binding(p1_examples):
    from pydantic import ValidationError

    from cmt_rl.private_fixture_transforms import TransformAttempt, TransformInventory

    problem, values = p1_examples["nonzero_cubic"]
    truth = certify_proposed_truth(
        problem,
        serialize_map(problem, dict(complete_map(problem, values))),
        TruthIdentity(case_id="attempt-binding", purpose="manual_software"),
    )
    assert isinstance(truth, VerifiedTruth)
    inventory = enumerate_slot_transforms(problem, truth, "exact")
    attempt = inventory.attempts[0]
    for change in (
        {"candidate_final_json": b"{}"},
        {"candidate_sha256": "0" * 64},
        {"eligible": False},
        {"rejection": "duplicate_candidate"},
    ):
        with pytest.raises(ValidationError):
            TransformAttempt.model_validate(attempt.model_copy(update=change))
    forged = attempt.model_copy(update={"index": 1})
    with pytest.raises(ValidationError):
        TransformInventory.model_validate(inventory.model_copy(update={"attempts": (forged,)}))


def test_empty_and_hash_bad_inventories_reject():
    from pydantic import ValidationError

    from cmt_rl.private_fixture_transforms import TransformInventory

    base = dict(
        problem_sha256="a" * 64,
        truth_sha256="b" * 64,
        slot_kind="exact",
        attempts=(),
        selected_index=None,
        state="infeasible",
    )
    TransformInventory(**base)
    for change in (
        {"state": "selected", "selected_index": 31},
        {"problem_sha256": "wrong"},
        {"truth_sha256": "wrong"},
        {"max_attempts": True},
    ):
        with pytest.raises(ValidationError):
            TransformInventory(**dict(base, **change))


def test_equivalent_original_and_duplicate_selection_reject(p1_examples):
    from pydantic import ValidationError

    from cmt_rl.private_fixture_transforms import TransformInventory

    problem, values = p1_examples["nonzero_cubic"]
    truth = certify_proposed_truth(
        problem,
        serialize_map(problem, dict(complete_map(problem, values))),
        TruthIdentity(case_id="duplicate-schema", purpose="manual_software"),
    )
    assert isinstance(truth, VerifiedTruth)
    exact = enumerate_slot_transforms(problem, truth, "exact")
    with pytest.raises(ValidationError):
        TransformInventory.model_validate(exact.model_copy(update={"slot_kind": "equivalent"}))
    duplicate = exact.attempts[0].model_copy(update={"index": 1})
    with pytest.raises(ValidationError):
        TransformInventory.model_validate(
            exact.model_copy(update={"attempts": exact.attempts + (duplicate,)})
        )


def test_exact_attempt_cannot_be_hidden_as_false_shortfall(p1_examples):
    from pydantic import ValidationError

    from cmt_rl.private_fixture_transforms import TransformInventory

    problem, values = p1_examples["nonzero_cubic"]
    truth = certify_proposed_truth(
        problem,
        serialize_map(problem, dict(complete_map(problem, values))),
        TruthIdentity(case_id="residual-P2", purpose="manual_software"),
    )
    assert isinstance(truth, VerifiedTruth)
    inventory = enumerate_slot_transforms(problem, truth, "exact")
    attempt = inventory.attempts[0].model_copy(
        update={"eligible": False, "rejection": "target_anchor_not_reached"}
    )
    bad = inventory.model_copy(
        update={"attempts": (attempt,), "selected_index": None, "state": "infeasible"}
    )
    with pytest.raises(ValidationError, match="ordered attempt admission"):
        TransformInventory.model_validate(bad)


def test_every_rejected_attempt_reason_recomputed(p1_examples, operator_examples):
    from pydantic import ValidationError

    from cmt_rl.private_fixture_transforms import TransformInventory

    # Existing zero map exercises duplicate and not-distinct precedence. HP and
    # scalar partial slots exercise wrong-anchor failures; all original attempts retained.
    for problem, values in [
        p1_examples["nonzero_cubic"],
        operator_examples["zero_cancellation"],
        operator_examples["hp_plus"],
    ]:
        truth = certify_proposed_truth(
            problem,
            serialize_map(problem, dict(complete_map(problem, values))),
            TruthIdentity(case_id="sequence-" + problem.problem_id, purpose="manual_software"),
        )
        assert isinstance(truth, VerifiedTruth)
        for kind in ("exact", "equivalent", "critical", "partial50", "partial75"):
            inventory = enumerate_slot_transforms(problem, truth, kind)
            assert TransformInventory.model_validate_json(inventory.model_dump_json()) == inventory
            for index, attempt in enumerate(inventory.attempts):
                for rejection in (
                    None,
                    "duplicate_candidate",
                    "target_anchor_not_reached",
                    "not_distinct_bytes",
                    "not_critical",
                ):
                    if rejection == attempt.rejection:
                        continue
                    forged = attempt.model_copy(
                        update={"eligible": rejection is None, "rejection": rejection}
                    )
                    entries = (
                        inventory.attempts[:index] + (forged,) + inventory.attempts[index + 1 :]
                    )
                    with pytest.raises(ValidationError, match="ordered attempt admission"):
                        TransformInventory.model_validate(
                            inventory.model_copy(update={"attempts": entries})
                        )


def test_format_precedes_duplicate_and_duplicate_precedes_target(p1_examples):
    from cmt_rl.private_fixture_transforms import TransformAttempt, TransformInventory

    problem, values = p1_examples["nonzero_cubic"]
    truth = certify_proposed_truth(
        problem,
        serialize_map(problem, dict(complete_map(problem, values))),
        TruthIdentity(case_id="all-rejection-order", purpose="manual_software"),
    )
    assert isinstance(truth, VerifiedTruth)

    def attempt(index, raw, rejection):
        annotation = grade_private(problem, raw, truth)
        return TransformAttempt(
            index=index,
            algorithm="pure-software-order",
            candidate_final_json=raw,
            candidate_sha256=digest(raw),
            annotation=annotation,
            eligible=False,
            rejection=rejection,
            algebraic_equivalence=False,
        )

    # Invalid duplicates remain format rejections, never assessed judge zeros.
    entries = (attempt(0, b"{}", "format_rejected"), attempt(1, b"{}", "format_rejected"))
    TransformInventory(
        problem_sha256=truth.certificate.problem_sha256,
        truth_sha256=truth.certificate.proposed_sha256,
        slot_kind="exact",
        attempts=entries,
        selected_index=None,
        state="infeasible",
    )
    data = dict(truth.coefficients)
    data[(2, 0, 0)] *= 2
    wrong = serialize_map(problem, data)
    entries = (
        attempt(0, wrong, "target_anchor_not_reached"),
        attempt(1, wrong, "duplicate_candidate"),
    )
    TransformInventory(
        problem_sha256=truth.certificate.problem_sha256,
        truth_sha256=truth.certificate.proposed_sha256,
        slot_kind="exact",
        attempts=entries,
        selected_index=None,
        state="infeasible",
    )
