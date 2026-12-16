"""Independent literal digest reference and pure/excluded batch contract checks."""

import base64
import copy
import hashlib
import inspect
import json
from pathlib import Path

import pytest

from cmt_rl.judge_cache_contracts import RetryPolicy
from cmt_rl.judge_contracts import sha256
from cmt_rl.public_tasks import PublicTask
from cmt_rl.reward_ledger_contracts import (
    BatchDigestInput,
    BatchPrimitive,
    DataProvenance,
    GroupConditioning,
    IdentityWithoutBatch,
    ParentLineage,
    RewardIntegrityError,
    RewardPolicy,
    UpdateHeader,
    UpdateLimits,
    UpdateSnapshot,
    build_snapshot,
    compute_batch_digest,
    make_batch_digest_input,
    model_bytes,
    validate_group_conditioning,
)
from cmt_verifier.format_contracts import FormatRequest
from tests.g1_helpers import candidate, spec

LIMITS = UpdateLimits(max_slots=256, max_slot_raw_bytes=65536, max_snapshot_bytes=67108864)
REFERENCE = Path("data/fixtures/g4_batch_digest_reference.json")


def literal_reference():  # type: ignore[no-untyped-def]
    raw = REFERENCE.read_bytes()
    assert (
        hashlib.sha256(raw).hexdigest()
        == "40fae864c4ab96433a7417586957268c3bdc89edcdd4420983607ab5307b2f2f"
    )
    return json.loads(raw)


def reference_primitives():  # type: ignore[no-untyped-def]
    ref = literal_reference()
    result = []
    for entry, raw in zip(ref["payload"]["slots"], ref["raw_base64"], strict=True):
        result.append(
            BatchPrimitive(
                identity_without_batch=IdentityWithoutBatch.model_validate(
                    entry["identity_without_batch"]
                ),
                task=PublicTask.model_validate_json(entry["task_json_utf8"]),
                format_request=FormatRequest.from_json(entry["format_request_json_utf8"]),
                raw=base64.b64decode(raw, validate=True),
                truncated=entry["truncated"],
            )
        )
    return tuple(result)


def primitives(n=4, *, task=None, raws=None, update_id="g4-update", group_size=2):  # type: ignore[no-untyped-def]
    task = reference_primitives()[0].task if task is None else task
    result = []
    for i in range(n):
        identity = IdentityWithoutBatch(
            update_id=update_id,
            slot_id=f"slot-{i}",
            slot_index=i,
            policy_snapshot_sha256="c" * 64,
            request_id=f"request-{i}",
            problem_id=task.example_id,
            group_id=f"runtime-group-{i // group_size}",
            sample_id=f"sample-{i}",
        )
        request = FormatRequest(
            request_id=identity.request_id,
            problem_id=identity.problem_id,
            group_id=identity.group_id,
            sample_id=identity.sample_id,
            answer_contract=task.answer_contract,
        )
        raw = candidate(task, spelling=str(i)) if raws is None else raws[i]
        result.append(
            BatchPrimitive(
                identity_without_batch=identity,
                task=task,
                format_request=request,
                raw=raw,
                truncated=False,
            )
        )
    return tuple(result)


def header(ps, *, policy=None, budget=10, key=None, group_size=2):  # type: ignore[no-untyped-def]
    return UpdateHeader(
        update_id=ps[0].identity_without_batch.update_id,
        run_metadata_json=b'{"run":"software"}',
        base_sha256=sha256(b"base"),
        adapter_sha256=sha256(b"adapter"),
        policy_snapshot_sha256=ps[0].identity_without_batch.policy_snapshot_sha256,
        parent=ParentLineage(
            lineage_id="lineage" if key is None else key,
            parent_checkpoint_sha256=sha256(b"checkpoint"),
            expected_next_step=1,
        ),
        group_size=group_size,
        group_count=len(ps) // group_size,
        conditioning_json=b'{"renderer":"software-v1","system":""}',
        provenance=DataProvenance.from_task(ps[0].task),
        reward_policy=RewardPolicy(
            spec=spec(),
            retry_policy=RetryPolicy() if policy is None else policy,
            total_update_submissions=budget,
            cache_namespace="software-cache",
        ),
    )


def snapshot(n=4, **kwargs):  # type: ignore[no-untyped-def]
    ps = primitives(n, **kwargs)
    return build_snapshot(header(ps), ps, LIMITS)


def test_literal_pm_bytes_hash_and_independent_reverse_reference() -> None:
    # The fixed file/bytes/hash predates product source. PM helper source is not imported/read.
    ref = literal_reference()
    ps = reference_primitives()
    payload = make_batch_digest_input(ps, LIMITS)
    assert payload.payload_bytes(LIMITS) == ref["canonical_payload_utf8"].encode("utf-8")
    assert (
        compute_batch_digest(payload, LIMITS)
        == "8bd0246b8580a0148ef6f3be92f171ec16df64fbfa08e4e94f61e32797dc1a3a"
    )
    reversed_payload = make_batch_digest_input(tuple(reversed(ps)), LIMITS)
    assert (
        compute_batch_digest(reversed_payload, LIMITS)
        == "5f9c621c4775d01a0bbed3c083774c7d4902508a03d73bab626729f598c19908"
    )
    assert (
        hashlib.sha256(payload.payload_bytes(LIMITS)).hexdigest()
        == "107ec2aef8d574c6ec6efe6e5f4f41937256c2d5621e0e8275e65fd1fac03f25"
    )


def test_no_expected_argument_or_nested_traversal_and_completed_packet_mismatch() -> None:
    assert "expected" not in inspect.signature(make_batch_digest_input).parameters

    class TrapPrimitive(BatchPrimitive):
        @property
        def expected(self):  # type: ignore[no-untyped-def]
            raise AssertionError("No expected traversal")

        @property
        def identity_json(self):  # type: ignore[no-untyped-def]
            raise AssertionError("No identity_json traversal")

    ps = reference_primitives()
    trapped = tuple(TrapPrimitive.model_validate(p.model_dump()) for p in ps)
    payload = make_batch_digest_input(trapped, LIMITS)
    assert compute_batch_digest(payload, LIMITS) == literal_reference()["batch_sha256"]
    s = build_snapshot(header(ps, group_size=2), ps, LIMITS)
    for wrong in ("a" * 64, "b" * 64):
        old = s.slots[0]
        altered = old.expected.model_copy(
            update={"identity": old.expected.identity.model_copy(update={"batch_sha256": wrong})}
        )
        forged = s.model_copy(
            update={"slots": (old.model_copy(update={"expected": altered}),) + s.slots[1:]}
        )
        assert compute_batch_digest(payload, LIMITS) == literal_reference()["batch_sha256"]
        with pytest.raises(ValueError):
            UpdateSnapshot.model_validate(forged)


@pytest.mark.parametrize("level", ["root", "entry", "identity"])
@pytest.mark.parametrize("name", ["unexpected", "expected", "identity_json", "batch_sha256"])
def test_whitelist_unknown_fields_rejected(level, name):  # type: ignore[no-untyped-def]
    value = copy.deepcopy(literal_reference()["payload"])
    target = (
        value
        if level == "root"
        else value["slots"][0]
        if level == "entry"
        else value["slots"][0]["identity_without_batch"]
    )
    target[name] = "a" * 64
    with pytest.raises(ValueError):
        BatchDigestInput.from_json(json.dumps(value))


@pytest.mark.parametrize("field", ["update_id", "slot_id", "slot_index", "policy_snapshot_sha256"])
def test_independent_identity_mutations_change_digest(field):  # type: ignore[no-untyped-def]
    value = copy.deepcopy(literal_reference()["payload"])
    identity = value["slots"][0]["identity_without_batch"]
    identity[field] = (
        identity[field] + 1
        if field == "slot_index"
        else ("b" * 64 if field == "policy_snapshot_sha256" else identity[field] + "x")
    )
    assert (
        compute_batch_digest(BatchDigestInput.from_json(json.dumps(value)), LIMITS)
        != literal_reference()["batch_sha256"]
    )


@pytest.mark.parametrize("field", ["request_id", "sample_id", "group_id"])
def test_request_identity_pair_mutations_change_digest(field):  # type: ignore[no-untyped-def]
    value = copy.deepcopy(literal_reference()["payload"])
    entry = value["slots"][0]
    entry["identity_without_batch"][field] += "x"
    with pytest.raises(ValueError):
        BatchDigestInput.from_json(json.dumps(value))
    request = json.loads(entry["format_request_json_utf8"])
    request[field] = entry["identity_without_batch"][field]
    entry["format_request_json_utf8"] = json.dumps(
        request, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    )
    assert (
        compute_batch_digest(BatchDigestInput.from_json(json.dumps(value)), LIMITS)
        != literal_reference()["batch_sha256"]
    )


@pytest.mark.parametrize(
    "field,value", [("raw_length", 76), ("raw_sha256", "a" * 64), ("truncated", True)]
)
def test_independent_raw_metadata_mutation(field, value):  # type: ignore[no-untyped-def]
    payload = copy.deepcopy(literal_reference()["payload"])
    payload["slots"][0][field] = value
    assert (
        compute_batch_digest(BatchDigestInput.from_json(json.dumps(payload)), LIMITS)
        != literal_reference()["batch_sha256"]
    )


@pytest.mark.parametrize(
    "field,value",
    [
        ("schema_version", True),
        ("schema_version", 1.0),
        ("raw_length", True),
        ("raw_length", 75.0),
        ("truncated", 1),
    ],
)
def test_strict_payload_types(field, value):  # type: ignore[no-untyped-def]
    payload = copy.deepcopy(literal_reference()["payload"])
    (payload if field == "schema_version" else payload["slots"][0])[field] = value
    with pytest.raises(ValueError):
        BatchDigestInput.from_json(json.dumps(payload))


@pytest.mark.parametrize("variation", [b"prompt ", b"prompt\r\n", b"e\xcc\x81", b"\xc3\xa9"])
def test_group_conditioning_prompt_exact_bytes(variation):  # type: ignore[no-untyped-def]
    base = GroupConditioning(
        public_task_key="a" * 64, prompt_bytes=b"prompt", answer_contract_bytes=b"{}"
    )
    with pytest.raises(RewardIntegrityError):
        validate_group_conditioning((base, base.model_copy(update={"prompt_bytes": variation})))
    with pytest.raises(RewardIntegrityError):
        validate_group_conditioning(
            (base, base.model_copy(update={"answer_contract_bytes": b'{"shape":[2]}'}))
        )
    validate_group_conditioning((base, base))


def test_complete_snapshot_roundtrip_binary_raw_and_fixed_groups() -> None:
    s = snapshot(raws=(b"\xff", b"\x00", b"bad", b"bad2"))
    assert len(s.slots) == 4 and s.header.group_size == 2
    recovered = UpdateSnapshot.from_json(model_bytes(s))
    assert recovered == s and recovered.slots[0].original.completion.raw == b"\xff"
    assert len({x.original.identity.slot_id for x in recovered.slots}) == 4


@pytest.mark.parametrize(
    "attack", ["prompt", "contract", "order", "missing", "policy", "group", "leakage"]
)
def test_forged_snapshot_rejects_without_normalizing_inputs(attack):  # type: ignore[no-untyped-def]
    s = snapshot()
    first = s.slots[0]
    if attack == "prompt":
        task = first.original.task.model_copy(update={"prompt": first.original.task.prompt + " "})
        bad = first.model_copy(
            update={"original": first.original.model_copy(update={"task": task})}
        )
        s = s.model_copy(update={"slots": (bad,) + s.slots[1:]})
    elif attack == "contract":
        bad = first.model_copy(
            update={
                "conditioning": first.conditioning.model_copy(
                    update={"answer_contract_bytes": b"{}"}
                )
            }
        )
        s = s.model_copy(update={"slots": (bad,) + s.slots[1:]})
    elif attack == "order":
        s = s.model_copy(update={"slots": tuple(reversed(s.slots))})
    elif attack == "missing":
        s = s.model_copy(update={"slots": s.slots[:-1]})
    elif attack == "policy":
        s = s.model_copy(
            update={"header": s.header.model_copy(update={"policy_snapshot_sha256": "a" * 64})}
        )
    elif attack == "group":
        s = s.model_copy(
            update={"header": s.header.model_copy(update={"group_size": 4, "group_count": 1})}
        )
    else:
        ps = primitives(2)
        gid = "a" * 64
        altered = []
        for p in ps:
            altered.append(
                p.model_copy(
                    update={
                        "identity_without_batch": p.identity_without_batch.model_copy(
                            update={"group_id": gid}
                        ),
                        "format_request": p.format_request.model_copy(update={"group_id": gid}),
                        "dataset_leakage_group_id": gid,
                    }
                )
            )
        with pytest.raises(ValueError):
            build_snapshot(header(tuple(altered)), tuple(altered), LIMITS)
        return
    with pytest.raises(ValueError):
        UpdateSnapshot.model_validate(s)


def test_snapshot_limits_explicit_no_truncation() -> None:
    ps = primitives(2, raws=(b"x" * 32769, b"bad"))
    s = build_snapshot(header(ps), ps, LIMITS)
    assert len(s.slots[0].expected.raw) == 32769
    with pytest.raises(ValueError):
        build_snapshot(header(ps), ps, LIMITS.model_copy(update={"max_slots": 1}))
    large = primitives(2, raws=(b"x" * 65537, b"bad"))
    with pytest.raises(ValueError):
        build_snapshot(header(large), large, LIMITS)
    size = len(model_bytes(s))
    assert build_snapshot(
        header(ps), ps, LIMITS.model_copy(update={"max_snapshot_bytes": size + 10})
    )
    with pytest.raises(ValueError):
        build_snapshot(header(ps), ps, LIMITS.model_copy(update={"max_snapshot_bytes": size - 100}))


def test_literal_expected_packets_match_only_after_digest_binding() -> None:
    ref = literal_reference()
    ps = reference_primitives()
    s = build_snapshot(header(ps), ps, LIMITS)
    for slot, expected in zip(
        s.slots, ref["expected_packets_created_AFTER_batch_digest"], strict=True
    ):
        assert slot.expected.model_dump(mode="json") == expected


def test_exact_serialized_snapshot_limit_and_one_below() -> None:
    s = snapshot(2)
    value = s.limits.max_snapshot_bytes
    for _ in range(10):
        trial = s.model_copy(
            update={"limits": s.limits.model_copy(update={"max_snapshot_bytes": value})}
        )
        new = len(model_bytes(trial))
        if new == value:
            break
        value = new
    exact = s.model_copy(
        update={"limits": s.limits.model_copy(update={"max_snapshot_bytes": value})}
    )
    assert len(model_bytes(exact)) == value
    UpdateSnapshot.model_validate(exact)
    smaller = exact.model_copy(
        update={"limits": exact.limits.model_copy(update={"max_snapshot_bytes": value - 1})}
    )
    with pytest.raises(ValueError):
        UpdateSnapshot.model_validate(smaller)
