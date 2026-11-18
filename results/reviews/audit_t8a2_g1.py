"""PM installed-wheel integrity audit using existing excluded public fixtures."""

import hashlib
import json
import sys
import time
from pathlib import Path

from cmt_rl.judge_binding import OriginalBindingError
from cmt_rl.judge_contracts import (
    AttemptContext,
    FrozenJudgeSpec,
    JudgeContractError,
    OriginalSlotInput,
    OriginalSlotSnapshot,
    SlotIdentity,
)
from cmt_rl.judge_request import prepare_judge_request
from cmt_rl.judge_transport import MockReply, ScriptedMockTransport, score_transport_outcome
from cmt_rl.public_tasks import load_public_tasks
from cmt_verifier import CompletionInput
from cmt_verifier.format_contracts import FormatRequest


def main() -> None:
    assert Path(sys.prefix).name == ".venv-t8a2-core"
    tasks = load_public_tasks(
        Path("artifacts/t6b/software-wheel-reviewed"),
        expected_content_sha256="04a08d2050c04cf787df51a0a2d437efe2ae92a4de0c99489d07a412deb0f69b",
        partition="ml_development",
        role="model_selection",
        expected_purpose="software_validation",
    )
    task = next(value for value in tasks if value.answer_contract.kind == "series")
    options = {"temperature": 0.0, "nested": {"values": [1, 2]}}
    spec = FrozenJudgeSpec.from_options(
        options=options,
        parameters={"stream": False},
        transport_kind="mock",
        defaults_resolved=True,
        endpoint="mock://pm-g1/judge",
        model_name="pm-model",
        model_digest="a" * 64,
        quantization="mock",
        runtime_name="pm-runtime",
        runtime_version="1",
        runtime_artifact_digest="b" * 64,
        native_template_version="pm-template-v1",
        native_template_utf8=b"mock-template",
        native_template_digest=hashlib.sha256(b"mock-template").hexdigest(),
    )
    final = b'{"kind":"series","coefficients":["17","2/4","0"]}'

    def original(index: int) -> OriginalSlotInput:
        identity = SlotIdentity(
            update_id="pm-update",
            slot_id=f"slot-{index}",
            slot_index=index,
            policy_snapshot_sha256="c" * 64,
            batch_sha256="d" * 64,
            request_id=f"request-{index}",
            problem_id=task.example_id,
            group_id=f"runtime-group-{index}",
            sample_id=f"sample-{index}",
        )
        request = FormatRequest(
            request_id=identity.request_id,
            problem_id=identity.problem_id,
            group_id=identity.group_id,
            sample_id=identity.sample_id,
            answer_contract=task.answer_contract,
        )
        prefix = f"PRIVATE-PREFIX-{index}-DO-NOT-SEND π".encode()
        return OriginalSlotInput(
            identity=identity,
            task=task,
            format_request=request,
            completion=CompletionInput(raw=prefix + b"<final>" + final + b"</final>"),
        )

    first, second = original(0), original(1)
    a, b = OriginalSlotSnapshot.capture(first), OriginalSlotSnapshot.capture(second)
    p = prepare_judge_request(first, a, spec)
    q = prepare_judge_request(second, b, spec)
    assert p.fingerprint == q.fingerprint and p.wire_bytes == q.wire_bytes
    assert p.validation.receipt.completion_digest != q.validation.receipt.completion_digest
    assert b"PRIVATE-PREFIX" not in p.wire_bytes and p.final_json == final
    old_wire, old_key = p.wire_bytes, p.fingerprint
    options["nested"]["values"].append(3)
    view = spec.options
    view["nested"]["values"].append(4)
    messages = p.messages
    messages[1]["content"] = "forged"
    assert p.wire_bytes == old_wire and p.fingerprint == old_key
    assert p.messages[1]["content"] != "forged"
    try:
        prepare_judge_request(second, b, spec, prior_validation=p.validation)
    except OriginalBindingError:
        pass
    else:
        raise AssertionError("Foreign receipt was accepted")
    now = time.time_ns()
    context = AttemptContext(
        attempt_id="pm-attempt",
        request_fingerprint=p.fingerprint,
        logical_resolution_id="pm-resolution",
        fence_epoch=1,
        lease_token="pm-token",
        attempt_number=1,
        attempt_deadline_unix_ns=now + 60_000_000_000,
        lease_expires_unix_ns=now + 120_000_000_000,
    )
    unavailable = {}
    for execution in ("uncertain", "not_executed"):
        transport = ScriptedMockTransport((MockReply(execution=execution),))
        outcome = transport.send(p, context)
        scored = score_transport_outcome(p, context, outcome)
        assert scored.state == "unavailable" and scored.score_ticks is None
        unavailable[execution] = scored.reason
    transport = ScriptedMockTransport(
        (MockReply(raw_response=b'{"score":0}', score_content=b'{"score":1}'),)
    )
    assert score_transport_outcome(p, context, transport.send(p, context)).state == "unavailable"
    good = ScriptedMockTransport((MockReply(raw_response=b'{"score":0.75}'),))
    outcome = good.send(p, context)
    assert score_transport_outcome(p, context, outcome).score_ticks == 3
    replacement = b'{"score":1}'
    forged = outcome.model_copy(
        update={
            "score_content": replacement,
            "score_content_sha256": hashlib.sha256(replacement).hexdigest(),
        }
    )
    try:
        score_transport_outcome(p, context, forged)
    except JudgeContractError:
        pass
    else:
        raise AssertionError("Rehashed content forgery was accepted")
    bad_request = p.model_copy(update={"final_json": final.replace(b'"17"', b'"18"')})
    empty = ScriptedMockTransport((MockReply(),))
    try:
        empty.send(bad_request, context)
    except JudgeContractError:
        pass
    else:
        raise AssertionError("Replaced final bytes were accepted")
    assert not empty.calls
    record = {
        "status": "passed",
        "environment": sys.prefix,
        "same_final_different_prefix_shares_cache_identity": True,
        "original_completion_receipts_remain_distinct": True,
        "prefix_not_forwarded": True,
        "nested_mutations_defensively_isolated": True,
        "foreign_receipt_rejected": True,
        "execution_states_unavailable": unavailable,
        "raw_content_mismatch_unavailable": True,
        "rehashed_content_forgery_rejected": True,
        "changed_final_rejected_before_mock_send": True,
        "valid_anchor_ticks": 3,
        "physics_groups_generated": 0,
        "production_views_read": False,
        "real_model_calls": 0,
    }
    Path("results/reviews/t8a2_g1_pm_audit.json").write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()
