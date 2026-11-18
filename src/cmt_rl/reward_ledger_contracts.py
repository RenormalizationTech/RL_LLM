"""Full original batch identity and sealed-vector contracts, without reward execution."""

import json
from pathlib import Path
from typing import Annotated, Literal, Self, cast

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_serializer,
    field_validator,
    model_validator,
)

from cmt_rl.judge_binding import bind_original
from cmt_rl.judge_cache_contracts import ParentBinding, ParentRegistration, RetryPolicy
from cmt_rl.judge_contracts import (
    FrozenJudgeSpec,
    Hash,
    JudgeContractError,
    JudgeRecord,
    OriginalSlotInput,
    OriginalSlotSnapshot,
    SlotIdentity,
    decode_json,
    sha256,
)
from cmt_rl.public_tasks import PublicTask
from cmt_verifier.contracts import CompletionInput, Identity, VersionOne
from cmt_verifier.format_contracts import FormatRequest

MAX_BYTES = 268435456
BATCH_DOMAIN = b"reward-batch-input-v1\0"
Count = Annotated[int, Field(ge=0, le=1000000)]
Tick = Annotated[int, Field(ge=0, le=4)]


class RewardIntegrityError(JudgeContractError):
    pass


class RewardStorageError(RuntimeError):
    pass


class RewardDeadlineError(RewardStorageError):
    pass


class CacheOnlyOperation(RewardStorageError):
    pass


class Record(JudgeRecord):
    model_config = ConfigDict(ser_json_bytes="base64", val_json_bytes="base64")


def canonical(value: object, limit: int = MAX_BYTES) -> bytes:
    result = json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    ).encode("utf-8", "strict")
    if len(result) > min(limit, MAX_BYTES):
        raise RewardIntegrityError("Canonical byte bound exceeded")
    return result


def model_bytes(value: BaseModel, limit: int = MAX_BYTES) -> bytes:
    return canonical(value.model_dump(mode="json"), limit)


def json_object(raw: bytes, limit: int = MAX_BYTES) -> dict[str, object]:
    if type(raw) is not bytes or len(raw) > min(limit, MAX_BYTES):
        raise RewardIntegrityError("JSON byte bound exceeded")
    value = decode_json(raw)
    if type(value) is not dict or canonical(value, limit) != raw:
        raise RewardIntegrityError("Noncanonical JSON object")
    return cast(dict[str, object], value)


class UpdateLimits(Record):
    max_slots: Annotated[int, Field(ge=1, le=4096)]
    max_slot_raw_bytes: Annotated[int, Field(ge=32769, le=1048576)]
    max_snapshot_bytes: Annotated[int, Field(ge=1, le=MAX_BYTES)]


class IdentityWithoutBatch(Record):
    schema_version: VersionOne = 1
    update_id: Identity
    slot_id: Identity
    slot_index: Count
    policy_snapshot_sha256: Hash
    request_id: Identity
    problem_id: Identity
    group_id: Identity
    sample_id: Identity

    def fields(self) -> dict[str, object]:
        # Exact protocol whitelist, independent of future nested model fields.
        return {
            "schema_version": self.schema_version,
            "update_id": self.update_id,
            "slot_id": self.slot_id,
            "slot_index": self.slot_index,
            "policy_snapshot_sha256": self.policy_snapshot_sha256,
            "request_id": self.request_id,
            "problem_id": self.problem_id,
            "group_id": self.group_id,
            "sample_id": self.sample_id,
        }


class BatchPrimitive(Record):
    identity_without_batch: IdentityWithoutBatch
    task: PublicTask
    format_request: FormatRequest
    raw: bytes
    truncated: bool
    dataset_leakage_group_id: Hash | None = None

    @model_validator(mode="after")
    def coherent(self) -> Self:
        i, r = self.identity_without_batch, self.format_request
        if (
            (i.request_id, i.problem_id, i.group_id, i.sample_id)
            != (r.request_id, r.problem_id, r.group_id, r.sample_id)
            or r.problem_id != self.task.example_id
            or r.answer_contract != self.task.answer_contract
        ):
            raise ValueError("Independent primitive task/request/identity mismatch")
        return self


class BatchEntry(Record):
    identity_without_batch: IdentityWithoutBatch
    task_json_utf8: Annotated[str, Field(max_length=1048576)]
    format_request_json_utf8: Annotated[str, Field(max_length=16384)]
    raw_length: Annotated[int, Field(ge=0, le=1048576)]
    raw_sha256: Hash
    truncated: bool

    @model_validator(mode="after")
    def canonical_inputs(self) -> Self:
        task_json = json_object(self.task_json_utf8.encode(), 1048576)
        if set(task_json) != {
            "example_id",
            "prompt",
            "problem",
            "answer_contract",
            "content_sha256",
            "purpose",
            "partition",
            "development_role",
        }:
            raise ValueError("Unsupported public task packet keys")
        task = PublicTask.model_validate_json(self.task_json_utf8)
        req_json = json_object(self.format_request_json_utf8.encode(), 16384)
        if set(req_json) != {
            "schema_version",
            "request_id",
            "problem_id",
            "group_id",
            "sample_id",
            "answer_contract",
        }:
            raise ValueError("Unsupported format request packet keys")
        request = FormatRequest.from_json(self.format_request_json_utf8)
        if (
            model_bytes(task) != self.task_json_utf8.encode()
            or model_bytes(request) != self.format_request_json_utf8.encode()
        ):
            raise ValueError("Canonical task/request encoding mismatch")
        i = self.identity_without_batch
        if (
            (i.request_id, i.problem_id, i.group_id, i.sample_id)
            != (request.request_id, request.problem_id, request.group_id, request.sample_id)
            or task.example_id != i.problem_id
            or task.answer_contract != request.answer_contract
        ):
            raise ValueError("Whitelisted request identity mismatch")
        return self


class BatchDigestInput(Record):
    schema_version: VersionOne = 1
    slots: Annotated[tuple[BatchEntry, ...], Field(min_length=1, max_length=4096)]

    def payload_bytes(self, limits: UpdateLimits) -> bytes:
        checked = type(self).model_validate(self)
        limits = UpdateLimits.model_validate(limits)
        if len(checked.slots) > limits.max_slots:
            raise RewardIntegrityError("Batch slot bound")
        entries = []
        for e in checked.slots:
            if e.raw_length > limits.max_slot_raw_bytes:
                raise RewardIntegrityError("Raw byte bound")
            entries.append(
                {
                    "identity_without_batch": e.identity_without_batch.fields(),
                    "task_json_utf8": e.task_json_utf8,
                    "format_request_json_utf8": e.format_request_json_utf8,
                    "raw_length": e.raw_length,
                    "raw_sha256": e.raw_sha256,
                    "truncated": e.truncated,
                }
            )
        return canonical(
            {"schema_version": checked.schema_version, "slots": entries}, limits.max_snapshot_bytes
        )


def make_batch_digest_input(
    primitives: tuple[BatchPrimitive, ...], limits: UpdateLimits
) -> BatchDigestInput:
    limits = UpdateLimits.model_validate(limits)
    if type(primitives) is not tuple or not 0 < len(primitives) <= limits.max_slots:
        raise RewardIntegrityError("Full bounded primitive tuple required")
    entries = []
    for p in primitives:
        p = BatchPrimitive.model_validate(p)
        if len(p.raw) > limits.max_slot_raw_bytes:
            raise RewardIntegrityError("Original raw bound exceeded")
        entries.append(
            BatchEntry(
                identity_without_batch=p.identity_without_batch,
                task_json_utf8=model_bytes(p.task).decode(),
                format_request_json_utf8=model_bytes(p.format_request).decode(),
                raw_length=len(p.raw),
                raw_sha256=sha256(p.raw),
                truncated=p.truncated,
            )
        )
    result = BatchDigestInput(slots=tuple(entries))
    result.payload_bytes(limits)
    return result


def compute_batch_digest(payload: BatchDigestInput, limits: UpdateLimits) -> str:
    return sha256(BATCH_DOMAIN + payload.payload_bytes(limits))


class ParentLineage(Record):
    lineage_id: Identity
    parent_checkpoint_sha256: Hash
    expected_next_step: Count


class ExecutionMode(Record):
    processes: VersionOne = 1
    gradient_accumulation_steps: VersionOne = 1
    steps_per_generation: VersionOne = 1
    num_iterations: VersionOne = 1
    asynchronous_generation: bool = False
    vllm: bool = False

    @model_validator(mode="after")
    def supported(self) -> Self:
        if self.asynchronous_generation or self.vllm:
            raise ValueError("Unsupported rollout mode")
        return self


class DataProvenance(Record):
    content_sha256: Hash
    purpose: Literal["software_validation", "sealed_ml"]
    partition: Literal["train", "ml_development", "parameter_test", "structural_test"]
    development_role: Literal["model_selection", "judge_rubric_tuning", "judge_acceptance"] | None

    @classmethod
    def from_task(cls, t: PublicTask) -> Self:
        return cls(
            content_sha256=t.content_sha256,
            purpose=t.purpose,
            partition=t.partition,
            development_role=t.development_role,
        )


class ArtifactRef(Record):
    role: Literal["old_policy_stats", "rng", "sampler"]
    sha256: Hash
    byte_count: Annotated[int, Field(ge=0, le=MAX_BYTES)]


class RewardPolicy(Record):
    spec: FrozenJudgeSpec
    retry_policy: RetryPolicy
    total_update_submissions: Count
    cache_namespace: Identity
    format_version: Literal["cmt-format-v1"] = "cmt-format-v1"


class UpdateHeader(Record):
    schema_version: VersionOne = 1
    update_id: Identity
    run_metadata_json: bytes
    base_sha256: Hash
    adapter_sha256: Hash
    policy_snapshot_sha256: Hash
    parent: ParentLineage
    execution: ExecutionMode = ExecutionMode()
    group_size: Annotated[int, Field(ge=2, le=4096)]
    group_count: Annotated[int, Field(ge=1, le=4096)]
    conditioning_json: bytes
    provenance: DataProvenance
    reward_policy: RewardPolicy
    artifact_refs: Annotated[tuple[ArtifactRef, ...], Field(max_length=3)] = ()

    @model_validator(mode="after")
    def coherent(self) -> Self:
        json_object(self.run_metadata_json, 1048576)
        json_object(self.conditioning_json, 1048576)
        if len({r.role for r in self.artifact_refs}) != len(self.artifact_refs):
            raise ValueError("Duplicate artifact role")
        return self


class GroupConditioning(Record):
    public_task_key: Hash
    prompt_bytes: bytes
    answer_contract_bytes: bytes


def public_task_key(task: PublicTask) -> str:
    task = PublicTask.model_validate(task)
    public = task.problem.model_dump(mode="json")
    public.pop("problem_id")
    return sha256(b"reward-public-task-v1\0" + canonical(public))


def conditioning(task: PublicTask) -> GroupConditioning:
    return GroupConditioning(
        public_task_key=public_task_key(task),
        prompt_bytes=task.prompt.encode("utf-8", "strict"),
        answer_contract_bytes=model_bytes(task.answer_contract),
    )


def validate_group_conditioning(members: tuple[GroupConditioning, ...]) -> None:
    if not members:
        raise RewardIntegrityError("Empty group")
    first = GroupConditioning.model_validate(members[0])
    for item in members:
        item = GroupConditioning.model_validate(item)
        if item != first:
            raise RewardIntegrityError("Group physical/prompt/contract conditioning differs")


class SlotSnapshot(Record):
    original: OriginalSlotInput
    expected: OriginalSlotSnapshot
    conditioning: GroupConditioning
    dataset_leakage_group_id: Hash | None = None

    @field_serializer("original")
    def serialize_original(self, value: OriginalSlotInput) -> dict[str, object]:
        # Frozen G1 CompletionInput uses UTF8 serialization; the G4 full snapshot
        # must also preserve arbitrary invalid UTF8 raw bytes without touching G1.
        return {
            "encoding": "g1-original-snapshot-v1",
            "snapshot": OriginalSlotSnapshot.capture(value).model_dump(mode="json"),
        }

    @field_validator("original", mode="before")
    @classmethod
    def deserialize_original(cls, value: object) -> object:
        if isinstance(value, dict) and "encoding" in value:
            if (
                set(value) != {"encoding", "snapshot"}
                or value["encoding"] != "g1-original-snapshot-v1"
            ):
                raise ValueError("Unknown original byte envelope")
            packet = value["snapshot"]
            if not isinstance(packet, dict):
                raise ValueError("Original snapshot packet required")
            raw = packet.get("raw")
            if not isinstance(raw, str) or len(raw) > 1398104:
                raise ValueError("Original binary snapshot bound")
            return OriginalSlotSnapshot.from_json(canonical(packet)).original()
        return value

    @model_validator(mode="after")
    def coherent(self) -> Self:
        o = bind_original(self.original, self.expected)
        if self.conditioning != conditioning(o.task):
            raise ValueError("Actual conditioning bytes mismatch")
        return self

    @property
    def original_sha(self) -> str:
        return sha256(self.expected.model_dump_json().encode())

    @property
    def slot_binding_sha(self) -> str:
        return sha256(b"reward-slot-v1\0" + model_bytes(self))


def _primitive(slot: SlotSnapshot) -> BatchPrimitive:
    # Explicit named independent scalars. No expected packet or batch identity traversed.
    o = slot.original
    i = o.identity
    identity = IdentityWithoutBatch(
        schema_version=i.schema_version,
        update_id=i.update_id,
        slot_id=i.slot_id,
        slot_index=i.slot_index,
        policy_snapshot_sha256=i.policy_snapshot_sha256,
        request_id=i.request_id,
        problem_id=i.problem_id,
        group_id=i.group_id,
        sample_id=i.sample_id,
    )
    return BatchPrimitive(
        identity_without_batch=identity,
        task=o.task,
        format_request=o.format_request,
        raw=o.completion.raw,
        truncated=o.completion.truncated,
        dataset_leakage_group_id=slot.dataset_leakage_group_id,
    )


class UpdateSnapshot(Record):
    schema_version: VersionOne = 1
    header: UpdateHeader
    limits: UpdateLimits
    batch_input_json_utf8: bytes
    batch_sha256: Hash
    slots: Annotated[tuple[SlotSnapshot, ...], Field(min_length=1, max_length=4096)]

    @model_validator(mode="after")
    def coherent(self) -> Self:
        h = self.header
        b = len(self.slots)
        if b != h.group_size * h.group_count or b > self.limits.max_slots:
            raise ValueError("Incomplete B=K*G snapshot")
        payload = make_batch_digest_input(tuple(_primitive(s) for s in self.slots), self.limits)
        if (
            payload.payload_bytes(self.limits) != self.batch_input_json_utf8
            or compute_batch_digest(payload, self.limits) != self.batch_sha256
        ):
            raise ValueError("Standalone batch payload/hash mismatch")
        seen_slots = set()
        seen_requests = set()
        seen_samples = set()
        seen_groups = set()
        leakage = {
            s.dataset_leakage_group_id for s in self.slots if s.dataset_leakage_group_id is not None
        }
        for pos, s in enumerate(self.slots):
            o = s.original
            i = o.identity
            if (
                i.update_id != h.update_id
                or i.slot_index != pos
                or i.policy_snapshot_sha256 != h.policy_snapshot_sha256
                or i.batch_sha256 != self.batch_sha256
                or DataProvenance.from_task(o.task) != h.provenance
            ):
                raise ValueError("Original header/position/policy/batch/provenance mismatch")
            if (
                i.slot_id in seen_slots
                or i.request_id in seen_requests
                or i.sample_id in seen_samples
            ):
                raise ValueError("Duplicate slot/request/sample identity")
            seen_slots.add(i.slot_id)
            seen_requests.add(i.request_id)
            seen_samples.add(i.sample_id)
            if i.group_id in leakage:
                raise ValueError("Runtime group is a dataset leakage group")
        for start in range(0, b, h.group_size):
            group = self.slots[start : start + h.group_size]
            gid = group[0].original.identity.group_id
            if gid in seen_groups or any(s.original.identity.group_id != gid for s in group):
                raise ValueError("Runtime groups must be contiguous and distinct")
            seen_groups.add(gid)
            validate_group_conditioning(tuple(s.conditioning for s in group))
        model_bytes(self, self.limits.max_snapshot_bytes)
        return self

    @property
    def snapshot_sha256(self) -> str:
        return sha256(b"reward-snapshot-v1\0" + model_bytes(self))

    @property
    def execution_config_sha256(self) -> str:
        return sha256(
            b"reward-execution-v1\0"
            + canonical(
                {
                    "header": self.header.model_dump(mode="json"),
                    "limits": self.limits.model_dump(mode="json"),
                }
            )
        )

    def parent_registration(self) -> ParentRegistration:
        h = self.header
        return ParentRegistration(
            binding=ParentBinding(
                lineage_id=h.parent.lineage_id,
                parent_checkpoint_sha256=h.parent.parent_checkpoint_sha256,
                expected_next_step=h.parent.expected_next_step,
                policy_snapshot_sha256=h.policy_snapshot_sha256,
                batch_snapshot_sha256=self.batch_sha256,
                execution_config_sha256=self.execution_config_sha256,
            ),
            policy=h.reward_policy.retry_policy,
            max_submissions=h.reward_policy.total_update_submissions,
        )


def build_snapshot(
    header_without_batch: UpdateHeader, primitives: tuple[BatchPrimitive, ...], limits: UpdateLimits
) -> UpdateSnapshot:
    header = UpdateHeader.model_validate(header_without_batch)
    limits = UpdateLimits.model_validate(limits)
    payload = make_batch_digest_input(primitives, limits)
    digest = compute_batch_digest(payload, limits)
    slots = []
    for p in primitives:
        p = BatchPrimitive.model_validate(p)
        identity = SlotIdentity.model_validate(
            dict(p.identity_without_batch.fields(), batch_sha256=digest)
        )
        original = OriginalSlotInput(
            identity=identity,
            task=p.task,
            format_request=p.format_request,
            completion=CompletionInput(raw=p.raw, truncated=p.truncated),
        )
        slots.append(
            SlotSnapshot(
                original=original,
                expected=OriginalSlotSnapshot.capture(original),
                conditioning=conditioning(p.task),
                dataset_leakage_group_id=p.dataset_leakage_group_id,
            )
        )
    return UpdateSnapshot(
        header=header,
        limits=limits,
        batch_input_json_utf8=payload.payload_bytes(limits),
        batch_sha256=digest,
        slots=tuple(slots),
    )


class SnapshotExpectation(Record):
    update_id: Identity
    policy_snapshot_sha256: Hash
    batch_sha256: Hash
    snapshot_sha256: Hash
    parent: ParentLineage

    @classmethod
    def from_snapshot(cls, s: UpdateSnapshot) -> Self:
        return cls(
            update_id=s.header.update_id,
            policy_snapshot_sha256=s.header.policy_snapshot_sha256,
            batch_sha256=s.batch_sha256,
            snapshot_sha256=s.snapshot_sha256,
            parent=s.header.parent,
        )


class SnapshotRegistration(Record):
    expectation: SnapshotExpectation


class SlotDiagnostic(Record):
    slot_id: Identity
    status: Literal["ready", "unresolved"]
    reason: Literal[
        "ready",
        "format_unavailable",
        "judge_unavailable",
        "proof_unavailable",
        "parent_pending",
        "unresolved",
        "readonly_unsealed",
        "missing",
    ]


class UpdateDiagnostics(Record):
    update_id: Identity
    state: Literal["missing", "pending", "sealed"]
    total_slots: Count
    ready_count: Count
    unresolved_ids: tuple[str, ...]
    slots: tuple[SlotDiagnostic, ...]


class PendingRewards(RewardStorageError):
    def __init__(self, diagnostics: UpdateDiagnostics) -> None:
        self.diagnostics = UpdateDiagnostics.model_validate(diagnostics)
        super().__init__("Original rewards pending: " + self.diagnostics.update_id)


class VectorContent(Record):
    schema_version: VersionOne = 1
    expectation: SnapshotExpectation
    slot_count: Annotated[int, Field(ge=1, le=4096)]
    group_size: Annotated[int, Field(ge=2, le=4096)]
    group_count: Annotated[int, Field(ge=1, le=4096)]
    slot_ids: tuple[Identity, ...]
    ticks: tuple[Tick, ...]
    association_set_sha256: Hash

    @model_validator(mode="after")
    def coherent(self) -> Self:
        if (
            self.slot_count != self.group_size * self.group_count
            or len(self.slot_ids) != self.slot_count
            or len(self.ticks) != self.slot_count
            or len(set(self.slot_ids)) != self.slot_count
        ):
            raise ValueError("Incomplete/duplicate sealed vector")
        return self


class CompleteRewardVector(Record):
    content_bytes: bytes
    content_sha256: Hash
    seal_id: Hash

    @model_validator(mode="after")
    def coherent(self) -> Self:
        content = VectorContent.from_json(self.content_bytes)
        if (
            model_bytes(content) != self.content_bytes
            or sha256(self.content_bytes) != self.content_sha256
            or self.seal_id != sha256(b"reward-seal-v1\0" + self.content_bytes)
        ):
            raise ValueError("Sealed vector bytes/digests mismatch")
        return self

    @property
    def content(self) -> VectorContent:
        checked = type(self).model_validate(self)
        return VectorContent.from_json(checked.content_bytes)

    def trainer_floats(self) -> tuple[float, ...]:
        return tuple(t / 4.0 for t in self.content.ticks)


class JudgeSuccessPointer(Record):
    cache_namespace: Identity
    request_fingerprint: Hash
    attempt_id: Identity
    outcome_id: Hash
    proof_sha256: Hash
    score_ticks: Tick


class ReadyAssociation(Record):
    """Private backend/ledger packet, never a pending public reward response."""

    source: Literal["shared_format_policy", "judge_cache"]
    score_ticks: Tick
    original_sha: Hash
    slot_binding_sha: Hash
    format_validation_bytes: bytes
    current_request_fp: Hash | None = None
    current_fingerprint_bytes: bytes | None = None
    current_wire_bytes: bytes | None = None
    current_spec_bytes: bytes | None = None
    judge_success: JudgeSuccessPointer | None = None

    @model_validator(mode="after")
    def coherent(self) -> Self:
        from cmt_verifier.format_contracts import FormatValidation

        json_object(self.format_validation_bytes, 65536)
        validation = FormatValidation.model_validate_json(self.format_validation_bytes)
        if self.source == "shared_format_policy":
            if (
                self.score_ticks != 0
                or validation.status != "format_invalid"
                or any(
                    v is not None
                    for v in (
                        self.current_request_fp,
                        self.current_fingerprint_bytes,
                        self.current_wire_bytes,
                        self.current_spec_bytes,
                        self.judge_success,
                    )
                )
            ):
                raise ValueError("Policy zero requires bound invalid format only")
        else:
            if (
                validation.status != "valid"
                or self.judge_success is None
                or any(
                    v is None
                    for v in (
                        self.current_request_fp,
                        self.current_fingerprint_bytes,
                        self.current_wire_bytes,
                        self.current_spec_bytes,
                    )
                )
                or self.judge_success.score_ticks != self.score_ticks
                or self.judge_success.request_fingerprint != self.current_request_fp
            ):
                raise ValueError("Judge ready association missing coherent provenance")
        return self


class CacheLocation(Record):
    """Operational path is separate from the immutable logical cache namespace."""

    namespace: Identity
    path: Path
