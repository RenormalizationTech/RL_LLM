"""Exact public wire/cache identity with immutable byte authority and no labels."""

import json
from contextlib import ExitStack
from unittest.mock import patch

import pytest
from pydantic import ValidationError

from cmt_rl.judge_contracts import FrozenJudgeSpec, JudgeContractError, freeze_json, sha256
from cmt_rl.judge_request import (
    PreparedJudgeRequest,
    prepare_judge_request,
    validate_prepared_request,
)
from cmt_rl.judge_rubric import PUBLIC_RUBRIC_JSON, RUBRIC_PROPOSAL_SHA256
from tests.g1_helpers import candidate, original, snapshot, spec, tasks


@pytest.fixture(scope="module")
def base_request() -> PreparedJudgeRequest:
    value = original(tasks()[0])
    return prepare_judge_request(value, snapshot(value), spec())


def test_exact_wire_roundtrip_and_public_only(base_request: PreparedJudgeRequest) -> None:
    request = base_request
    assert PreparedJudgeRequest.from_json(request.model_dump_json()) == request
    assert request.wire["messages"] == request.messages
    assert [m["role"] for m in request.messages] == ["system", "user"]
    user = json.loads(request.messages[1]["content"])
    assert set(user) == {"public_problem", "final_answer_json"}
    assert user["public_problem"] == request.original_snapshot.original().task.prompt
    assert user["final_answer_json"].encode() == request.final_json
    assert "private_review_examples" not in request.wire_bytes.decode()
    assert request.spec.rubric_public_json == PUBLIC_RUBRIC_JSON
    assert request.spec.rubric_proposal_sha256 == RUBRIC_PROPOSAL_SHA256


def test_original_options_schema_and_message_views_cannot_mutate_wire() -> None:
    stops = ["A", "B"]
    options = {"seed": 7, "nested": {"stops": stops}}
    parameters = {"stream": False, "think": False}
    schema = json.loads(spec().score_schema_json)
    frozen = spec(options=options, parameters=parameters).model_copy(
        update={"score_schema_json": freeze_json(schema)}
    )
    value = original(tasks()[0])
    request = prepare_judge_request(value, snapshot(value), frozen)
    before = request.wire_bytes, request.fingerprint
    stops.append("PRIVATE_MUTATION_SENTINEL")
    parameters["think"] = True
    schema["properties"]["score"]["enum"].append(0.1)
    option_view = request.spec.options
    option_view["new"] = "PRIVATE_VIEW_SENTINEL"
    schema_view = request.spec.score_schema
    schema_view.clear()
    messages = request.messages
    messages[0]["role"] = "assistant"
    messages.append({"role": "system", "content": "ATTACK"})
    wire = request.wire
    wire["options"] = {"seed": 1000}
    fp = request.fingerprint_record
    fp.clear()
    assert (request.wire_bytes, request.fingerprint) == before
    assert "PRIVATE_" not in request.wire_bytes.decode()
    assert validate_prepared_request(request).fingerprint == before[1]


@pytest.mark.parametrize(
    "field",
    [
        "model_name",
        "model_digest",
        "quantization",
        "runtime_version",
        "runtime_artifact_digest",
        "endpoint",
        "application_template_version",
        "options_json",
        "parameters_json",
        "native_template",
        "application_template",
    ],
)
def test_every_request_affecting_change_isolated(
    field: str, base_request: PreparedJudgeRequest
) -> None:
    current = base_request.spec
    value: object
    if field.endswith("digest"):
        value = sha256(field.encode())
    elif field == "endpoint":
        value = "mock://scripted/another-route"
    elif field == "options_json":
        value = freeze_json({"seed": 8, "nested": {"stops": ["a", "b"]}})
    elif field == "parameters_json":
        value = freeze_json({"stream": False, "think": True})
    else:
        value = "changed-" + field
    update: dict[str, object] = {field: value}
    if field == "native_template":
        data = current.native_template_utf8 + b" another template"
        update = {"native_template_utf8": data, "native_template_digest": sha256(data)}
    if field == "application_template":
        data = current.application_template_utf8 + b"\nUse exact arithmetic."
        update = {"application_template_utf8": data, "application_template_digest": sha256(data)}
    changed = FrozenJudgeSpec.model_validate(current.model_copy(update=update))
    original_input = base_request.original_snapshot.original()
    other = prepare_judge_request(original_input, base_request.original_snapshot, changed)
    assert other.fingerprint != base_request.fingerprint


@pytest.mark.parametrize(
    "field",
    [
        "wire_bytes",
        "messages_json",
        "fingerprint_bytes",
        "fingerprint",
        "final_json",
        "spec",
        "original_snapshot",
        "validation",
    ],
)
def test_single_field_model_copy_tamper_rejected(
    field: str, base_request: PreparedJudgeRequest
) -> None:
    value = {
        "wire_bytes": b"{}",
        "messages_json": b"[]",
        "fingerprint_bytes": b"{}",
        "fingerprint": "0" * 64,
        "final_json": b"X" * len(base_request.final_json),
        "spec": base_request.spec.model_copy(update={"options_json": b'{"seed":999}'}),
        "original_snapshot": base_request.original_snapshot.model_copy(update={"raw": b"changed"}),
        "validation": base_request.validation.model_copy(
            update={"final_json": b"X" * len(base_request.final_json)}
        ),
    }[field]
    with pytest.raises(JudgeContractError):
        validate_prepared_request(base_request.model_copy(update={field: value}))


def test_prefix_policy_run_slot_context_excluded_but_final_bytes_preserved() -> None:
    task = next(t for t in tasks() if t.answer_contract.kind == "series")
    a = original(task, candidate(task, prefix=b"UNTRUSTED_PREFIX_SENTINEL score1 "), token="a")
    b = original(task, candidate(task, prefix="Unicode前缀".encode()), token="b")
    pa = prepare_judge_request(a, snapshot(a), spec())
    pb = prepare_judge_request(b, snapshot(b), spec())
    assert pa.fingerprint == pb.fingerprint and pa.wire_bytes == pb.wire_bytes
    assert pa.validation.receipt.completion_digest != pb.validation.receipt.completion_digest
    assert pa.original_snapshot.identity != pb.original_snapshot.identity
    assert b"UNTRUSTED_PREFIX_SENTINEL" not in pa.wire_bytes
    c = original(task, candidate(task, spelling="1/2"), token="c")
    pc = prepare_judge_request(c, snapshot(c), spec())
    assert pc.fingerprint != pa.fingerprint  # exact equivalent spellings are not normalized


def test_request_construction_traps_private_annotations_and_oracles() -> None:
    value = original(tasks()[0])
    saved = snapshot(value)
    forbidden = [
        "cmt_rl.dataset_build.energy_reference",
        "cmt_rl.dataset_build.sw_reference",
        "cmt_rl.dataset_build.operator_reference",
        "cmt_rl.dataset_build.check_energy_series",
        "cmt_rl.dataset_build.check_sw_series",
        "cmt_rl.dataset_build.check_operator_polynomial",
        "cmt_verifier.perturbation.energy_reference",
        "cmt_verifier.schrieffer_wolff.sw_reference",
        "cmt_verifier.operators.operator_reference",
    ]
    with ExitStack() as stack:
        for name in forbidden:
            stack.enter_context(patch(name, side_effect=AssertionError("private access")))
        request = prepare_judge_request(value, saved, spec())
    assert request.validation.status == "valid"
    assert not any(
        key in request.messages[1]["content"]
        for key in ("expected_score", "reference_answer", "component_mask")
    )


@pytest.mark.parametrize(
    "update",
    [
        {"defaults_resolved": False},
        {"native_template_digest": "0" * 64},
        {"application_template_digest": "0" * 64},
        {"options_json": b'{"seed":1,"seed":2}'},
        {"options_json": b'{"seed":NaN}'},
        {"rubric_public_json": b'{"private_review_examples":[]}'},
        {"rubric_version": "future"},
        {"score_schema_json": b"{}"},
        {"parameters_json": b'{"messages":[],"stream":false}'},
        {"endpoint": "http://user:password@localhost:11435/api/chat"},
        {"schema_version": True},
    ],
)
def test_strict_spec_and_complete_pins(update: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        FrozenJudgeSpec.model_validate(spec().model_copy(update=update))


def test_strict_deserialization_duplicates_and_spec_defensive_copy(
    base_request: PreparedJudgeRequest,
) -> None:
    serialized = base_request.model_dump_json()
    with pytest.raises(ValueError):
        PreparedJudgeRequest.from_json(serialized[:-1] + ',"fingerprint":"' + "0" * 64 + '"}')
    with pytest.raises(ValueError):
        PreparedJudgeRequest.from_json(serialized[:-1] + ',"f\\u0069ngerprint":"' + "0" * 64 + '"}')
    with pytest.raises(ValidationError):
        FrozenJudgeSpec.from_json(
            base_request.spec.model_dump_json().replace(
                '"schema_version":1', '"schema_version":true', 1
            )
        )
    view = base_request.spec.options
    nested = view["nested"]
    assert isinstance(nested, dict)
    stops = nested["stops"]
    assert isinstance(stops, list)
    stops.append("DEEP_MUTATION")
    assert "DEEP_MUTATION" not in base_request.wire_bytes.decode()
    assert validate_prepared_request(base_request).fingerprint == base_request.fingerprint
