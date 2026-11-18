"""Only accepted excluded software tasks and pure protocol/answer fixtures."""

import json
from pathlib import Path

from cmt_rl.judge_contracts import (
    AttemptContext,
    FrozenJudgeSpec,
    OriginalSlotInput,
    OriginalSlotSnapshot,
    SlotIdentity,
    sha256,
)
from cmt_rl.public_tasks import PublicTask, load_public_tasks
from cmt_verifier.contracts import CompletionInput
from cmt_verifier.format_contracts import FormatRequest

ROOT = Path("artifacts/t6b/software-wheel-reviewed")
PIN = "04a08d2050c04cf787df51a0a2d437efe2ae92a4de0c99489d07a412deb0f69b"


def tasks() -> tuple[PublicTask, ...]:
    return load_public_tasks(
        ROOT,
        expected_content_sha256=PIN,
        partition="ml_development",
        role="model_selection",
        expected_purpose="software_validation",
    )


def candidate(task: PublicTask, *, prefix: bytes = b"", spelling: str = "2/4") -> bytes:
    kind = task.answer_contract.kind
    value = (
        {"kind": kind, "terms": []}
        if kind == "operator_polynomial"
        else {
            "kind": kind,
            "coefficients": (
                [spelling, "0", "0"] if kind == "series" else [[[spelling, "0"], ["0", "0"]]] * 3
            ),
        }
    )
    return (
        prefix
        + b"<final> "
        + json.dumps(value, separators=(",", ":")).encode()
        + b" \n</final> tail"
    )


def original(
    task: PublicTask, raw: bytes | None = None, *, token: str = "0", truncated: bool = False
) -> OriginalSlotInput:
    identity = SlotIdentity(
        update_id="update-" + token,
        slot_id="slot-" + token,
        slot_index=0,
        policy_snapshot_sha256=sha256(("policy-" + token).encode()),
        batch_sha256=sha256(("batch-" + token).encode()),
        request_id="request-" + token,
        problem_id=task.example_id,
        group_id="group-" + token,
        sample_id="sample-" + token,
    )
    request = FormatRequest(
        request_id=identity.request_id,
        problem_id=identity.problem_id,
        group_id=identity.group_id,
        sample_id=identity.sample_id,
        answer_contract=task.answer_contract,
    )
    return OriginalSlotInput(
        identity=identity,
        task=task,
        format_request=request,
        completion=CompletionInput(
            raw=candidate(task) if raw is None else raw, truncated=truncated
        ),
    )


def snapshot(value: OriginalSlotInput) -> OriginalSlotSnapshot:
    return OriginalSlotSnapshot.capture(value)


def spec(*, options: object | None = None, parameters: object | None = None) -> FrozenJudgeSpec:
    native = b"mock native template; messages only"
    return FrozenJudgeSpec.from_options(
        transport_kind="mock",
        defaults_resolved=True,
        endpoint="mock://scripted/score",
        model_name="mock-independent-judge-A",
        model_digest=sha256(b"mock-model-A"),
        quantization="mock-exact",
        runtime_name="scripted-mock",
        runtime_version="1",
        runtime_artifact_digest=sha256(b"mock-runtime"),
        native_template_version="mock-native-v1",
        native_template_utf8=native,
        native_template_digest=sha256(native),
        options={"seed": 7, "nested": {"stops": ["a", "b"]}} if options is None else options,
        parameters={"stream": False, "think": False} if parameters is None else parameters,
    )


def context(fingerprint: str, *, token: str = "a") -> AttemptContext:
    return AttemptContext(
        attempt_id="attempt-" + token,
        request_fingerprint=fingerprint,
        logical_resolution_id="logical-" + token,
        fence_epoch=1,
        lease_token="lease-" + token,
        attempt_number=1,
        attempt_deadline_unix_ns=100,
        lease_expires_unix_ns=200,
    )
