"""All-status original-slot binding; no cache/zero/send path on foreign proof."""

from unittest.mock import patch

import pytest

import cmt_rl.judge_binding as binding
from cmt_rl.judge_binding import (
    OriginalBindingError,
    check_format_binding,
    validate_original_format,
)
from cmt_rl.judge_contracts import OriginalSlotInput, OriginalSlotSnapshot
from cmt_rl.judge_request import FormatNotReady, prepare_judge_request
from cmt_rl.judge_transport import MockReply, ScriptedMockTransport
from cmt_verifier import CompletionInput
from cmt_verifier.format_contracts import FormatValidation, completion_digest, make_receipt
from cmt_verifier.rational import RAW_BYTES
from tests.g1_helpers import candidate, original, snapshot, spec, tasks


@pytest.fixture(scope="module")
def task_inputs() -> tuple[OriginalSlotInput, ...]:
    return tuple(original(task, token=str(i)) for i, task in enumerate(tasks()))


def test_bound_all_three_kinds_and_snapshot_binary_roundtrip(
    task_inputs: tuple[OriginalSlotInput, ...],
) -> None:
    kinds = set()
    for value in task_inputs:
        saved = snapshot(value)
        assert OriginalSlotSnapshot.model_validate_json(saved.model_dump_json()) == saved
        checked = validate_original_format(value, saved)
        assert checked.status == "valid"
        assert check_format_binding(value, saved, checked) == checked
        kinds.add(value.task.answer_contract.kind)
    assert kinds == {"series", "matrix_series", "operator_polynomial"}
    value = original(task_inputs[0].task, b"\xff")
    saved = snapshot(value)
    assert OriginalSlotSnapshot.model_validate_json(saved.model_dump_json()).raw == b"\xff"
    assert validate_original_format(value, saved).reason == "encoding"


@pytest.mark.parametrize(
    "update",
    [
        {"request_id": "foreign"},
        {"problem_id": "foreign"},
        {"group_id": "foreign"},
        {"sample_id": "foreign"},
        {"schema_version": True},
        {"validator_version": "future"},
        {"contract_version": "future"},
        {"grammar_version": "future"},
        {"request_digest": "0" * 64},
        {"answer_contract_digest": "0" * 64},
        {"completion_digest": "0" * 64},
        {"kind": "matrix_series"},
        {"completion_bytes": 1},
        {"truncated": True},
    ],
)
def test_foreign_invalid_receipts_never_authorize_zero(
    update: dict[str, object], task_inputs: tuple[OriginalSlotInput, ...]
) -> None:
    value = task_inputs[0]
    saved = snapshot(value)
    receipt = make_receipt(
        value.format_request,
        value.completion,
        completion_digest(value.completion),
        "format_invalid",
        "json",
    )
    bad = FormatValidation(receipt=receipt).model_copy(
        update={"receipt": receipt.model_copy(update=update)}
    )
    transport = ScriptedMockTransport((MockReply(),))
    with patch.object(
        binding,
        "validate_format",
        side_effect=AssertionError("must reject before fresh validation"),
    ):
        with pytest.raises(OriginalBindingError):
            prepare_judge_request(value, saved, spec(), prior_validation=bad)
    assert transport.calls == ()


def test_coherent_same_binding_but_forged_invalid_rejected_by_fresh_validator(
    task_inputs: tuple[OriginalSlotInput, ...],
) -> None:
    value = task_inputs[0]
    forged = FormatValidation(
        receipt=make_receipt(
            value.format_request,
            value.completion,
            completion_digest(value.completion),
            "format_invalid",
            "json",
        )
    )
    # A coherent digest alone is not proof that the parser actually ran.
    with pytest.raises(OriginalBindingError):
        validate_original_format(value, snapshot(value), prior_validation=forged)


def test_swap_prefix_same_final_and_same_length_payload(
    task_inputs: tuple[OriginalSlotInput, ...],
) -> None:
    task = task_inputs[0].task
    a = original(task, candidate(task, prefix=b"aaaa"))
    b = original(task, candidate(task, prefix=b"bbbb"))
    receipt = validate_original_format(a, snapshot(a))
    with pytest.raises(OriginalBindingError):
        validate_original_format(b, snapshot(b), prior_validation=receipt)
    assert receipt.final_json is not None
    forged = receipt.model_copy(update={"final_json": b"X" * len(receipt.final_json)})
    with pytest.raises(OriginalBindingError):
        check_format_binding(a, snapshot(a), forged)


@pytest.mark.parametrize("branch", ["valid", "invalid", "unavailable", "raw_limit"])
def test_original_snapshot_required_before_every_branch(
    branch: str, task_inputs: tuple[OriginalSlotInput, ...]
) -> None:
    value = task_inputs[0]
    raw = (
        value.completion.raw
        if branch == "valid"
        else b"invalid"
        if branch == "invalid"
        else b"x" * (RAW_BYTES + 1)
        if branch == "raw_limit"
        else value.completion.raw
    )
    value = original(value.task, raw)
    saved = snapshot(value)
    forged = value.model_copy(update={"completion": CompletionInput(raw=b"y" * len(raw))})
    with pytest.raises(OriginalBindingError):
        validate_original_format(forged, saved)
    if branch == "unavailable":
        unavailable = FormatValidation(
            receipt=make_receipt(
                value.format_request,
                value.completion,
                completion_digest(value.completion),
                "unavailable",
                "timeout",
            )
        )
        with patch.object(binding, "validate_format", return_value=unavailable):
            assert validate_original_format(value, saved).status == "unavailable"
    else:
        result = validate_original_format(value, saved)
        assert result.status == ("valid" if branch == "valid" else "format_invalid")


def test_raw_limit_explicit_and_no_admitted_hash(
    task_inputs: tuple[OriginalSlotInput, ...],
) -> None:
    value = original(task_inputs[0].task, b"x" * (RAW_BYTES + 1), truncated=True)
    saved = snapshot(value)
    with patch.object(
        binding, "completion_digest", side_effect=AssertionError("oversize is not admitted")
    ):
        result = validate_original_format(value, saved)
    assert result.reason == "raw_limit" and result.receipt.completion_digest is None
    valid = task_inputs[0]
    with pytest.raises(OriginalBindingError):
        prepare_judge_request(valid, snapshot(valid), spec(), prior_validation=result)
    with pytest.raises(FormatNotReady) as stopped:
        prepare_judge_request(value, saved, spec())
    assert stopped.value.validation.reason == "raw_limit"


@pytest.mark.parametrize("field", ["identity", "task", "format_request", "completion"])
def test_original_nested_and_replay_tampering(
    field: str, task_inputs: tuple[OriginalSlotInput, ...]
) -> None:
    value = task_inputs[0]
    saved = snapshot(value)
    altered = {
        "identity": value.identity.model_copy(update={"policy_snapshot_sha256": "0" * 64}),
        "task": value.task.model_copy(update={"purpose": "sealed_ml"}),
        "format_request": value.format_request.model_copy(update={"request_id": "stale"}),
        "completion": value.completion.model_copy(update={"truncated": True}),
    }[field]
    bad = value.model_copy(update={field: altered})
    with pytest.raises(OriginalBindingError):
        validate_original_format(bad, saved)
    fresh = validate_original_format(value, saved)
    corrupt = fresh.model_copy(
        update={"receipt": fresh.receipt.model_copy(update={"sample_id": "stale"})}
    )
    with pytest.raises(OriginalBindingError):
        validate_original_format(value, saved, prior_validation=corrupt)


def test_snapshot_views_are_defensive(task_inputs: tuple[OriginalSlotInput, ...]) -> None:
    value = task_inputs[0]
    saved = snapshot(value)
    view = saved.original()
    view.task.__dict__["prompt"] = "mutated"
    assert saved.original().task.prompt == value.task.prompt
    assert validate_original_format(value, saved).status == "valid"


def test_matched_unavailable_cannot_become_zero_or_request(
    task_inputs: tuple[OriginalSlotInput, ...],
) -> None:
    value = task_inputs[0]
    saved = snapshot(value)
    unavailable = FormatValidation(
        receipt=make_receipt(
            value.format_request,
            value.completion,
            completion_digest(value.completion),
            "unavailable",
            "timeout",
        )
    )
    with patch.object(binding, "validate_format", return_value=unavailable):
        with pytest.raises(FormatNotReady) as stopped:
            prepare_judge_request(value, saved, spec())
    assert stopped.value.validation.status == "unavailable"
    assert not hasattr(stopped.value, "score")


@pytest.mark.parametrize(
    "change", ["request_contract", "task_contract", "request_schema", "raw_flag"]
)
def test_contract_kind_eta_versions_bound_independently(
    change: str, task_inputs: tuple[OriginalSlotInput, ...]
) -> None:
    from cmt_verifier.format_contracts import OperatorAnswerContract

    value = task_inputs[0]
    saved = snapshot(value)
    if change == "request_contract":
        altered = value.model_copy(
            update={
                "format_request": value.format_request.model_copy(
                    update={"answer_contract": OperatorAnswerContract(task="hp_plus", max_eta=1)}
                )
            }
        )
    elif change == "task_contract":
        altered = value.model_copy(
            update={
                "task": value.task.model_copy(
                    update={"answer_contract": OperatorAnswerContract(task="hp_minus", max_eta=1)}
                )
            }
        )
    elif change == "request_schema":
        altered = value.model_copy(
            update={
                "format_request": value.format_request.model_copy(update={"schema_version": 1.0})
            }
        )
    else:
        altered = value.model_copy(
            update={"completion": value.completion.model_copy(update={"truncated": 1})}
        )
    with pytest.raises(OriginalBindingError):
        validate_original_format(altered, saved)


def test_prior_unavailable_recovers_only_on_same_original(
    task_inputs: tuple[OriginalSlotInput, ...],
) -> None:
    value = task_inputs[0]
    saved = snapshot(value)
    unavailable = FormatValidation(
        receipt=make_receipt(
            value.format_request,
            value.completion,
            completion_digest(value.completion),
            "unavailable",
            "worker_error",
        )
    )
    assert validate_original_format(value, saved, prior_validation=unavailable).status == "valid"
