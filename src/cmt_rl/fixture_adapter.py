"""Private software catalog projection and one-shot checked solver integration.

Preparation requires original live S1 authority. This module NEVER certifies it.
No dataset loader, provider, publication or training authority is exposed.
"""

from __future__ import annotations

import math
import os
import threading
import weakref
from dataclasses import dataclass
from typing import Any, cast

from pydantic import ValidationError

from cmt_rl import fixture_adapter_contracts as c
from cmt_rl import fixture_solver as solver
from cmt_rl import fixture_solver_contracts as sc
from cmt_rl.dataset_build import render_public
from cmt_rl.dataset_pool import opaque_problem
from cmt_rl.fixture_catalog import validate_pool
from cmt_rl.fixture_catalog_construct import pairs
from cmt_rl.fixture_catalog_contracts import CatalogPool, SoftwareBinding
from cmt_rl.fixture_catalog_spec import plain, software_bindings
from cmt_rl.private_rubric_contracts import PROBLEM_ADAPTER, Problem, RubricSpec
from cmt_rl.private_truth_worker import require_authority
from cmt_rl.public_tasks import answer_contract_for

_SPEC = c.normative()
SLOTS: tuple[str, ...] = tuple(_SPEC["SLOTS"])
FAMILIES: tuple[str, ...] = tuple(_SPEC["FAMILIES"])


def _record[R: c.Record](cls: type[R], value: object) -> R:
    return cls.model_validate_json(c.canonical(value))


def _reference(raw: bytes) -> c.PositiveFileRef:
    return c.PositiveFileRef(bytes=len(raw), sha256=c.sha(raw))


class _Capture:
    def __init__(self, bundle: c.OwnedEvidenceBundle | None = None, *, reserve: int = 0) -> None:
        if bundle is not None:
            c.require(type(bundle) is c.OwnedEvidenceBundle, "invalid_evidence")
            bundle = c.OwnedEvidenceBundle(bundle.items)
        self.reserve = reserve
        self.raw: dict[str, bytes] = (
            {} if bundle is None else {r.sha256: b for r, b in bundle.items}
        )
        self.total = sum(len(b) for b in self.raw.values())

    def add(self, raw: bytes, maximum: int = 8388608) -> c.PositiveFileRef:
        c.require(type(raw) is bytes and 0 < len(raw) <= maximum, "capture_overflow")
        reference = _reference(raw)
        if reference.sha256 in self.raw:
            c.require(self.raw[reference.sha256] == raw, "evidence_collision")
        else:
            c.require(self.total + len(raw) <= 67108864 - self.reserve, "capture_overflow")
            self.raw[reference.sha256] = raw
            self.total += len(raw)
        return reference

    def packet(self, value: c.Record) -> c.PositiveFileRef:
        return self.add(value.raw())

    def bundle(self) -> c.OwnedEvidenceBundle:
        return c.OwnedEvidenceBundle(
            tuple((_reference(raw), raw) for _, raw in sorted(self.raw.items()))
        )


def _attach[R: c.Record](value: R, capture: _Capture) -> R:
    value._evidence = capture.bundle().items
    return value


@dataclass(frozen=True, slots=True)
class _Original:
    carrier: c.SoftwareCaseInput
    binding: SoftwareBinding
    problem: Problem
    pools: tuple[CatalogPool, ...]


@dataclass(frozen=True, slots=True)
class _Prepared:
    pid: int
    originals: tuple[_Original, ...]
    bundle: c.OwnedEvidenceBundle
    joint: c.JointPoolCommitment
    plan: c.AdapterPlan
    execution: c.ExecutionBinding
    input_raw: bytes
    input_domain: str


class PreparedSoftwareGraph:
    """Only a live issuer-registry entry is consumable, never a serialized packet."""

    __slots__ = ("__weakref__",)

    def __new__(cls) -> PreparedSoftwareGraph:
        raise c.AdapterContractError("private_handle_constructor")

    @property
    def evidence(self) -> c.OwnedEvidenceBundle:
        return c.OwnedEvidenceBundle(_issued(self).bundle.items)

    @property
    def input_bytes(self) -> bytes:
        return _issued(self).input_raw

    @property
    def execution_sha256(self) -> str:
        return _issued(self).execution.content_sha256()

    @property
    def joint_bytes(self) -> bytes:
        return _issued(self).joint.raw()

    @property
    def plan_bytes(self) -> bytes:
        return _issued(self).plan.raw()

    @property
    def execution_bytes(self) -> bytes:
        return _issued(self).execution.raw()


_LOCK = threading.Lock()
_REGISTRY: weakref.WeakKeyDictionary[PreparedSoftwareGraph, _Prepared] = weakref.WeakKeyDictionary()


def _issued(handle: PreparedSoftwareGraph) -> _Prepared:
    c.require(type(handle) is PreparedSoftwareGraph, "invalid_handle")
    with _LOCK:
        state = _REGISTRY.get(handle)
        c.require(state is not None and state.pid == os.getpid(), "invalid_handle")
        return cast(_Prepared, state)


def _check_original(original: _Original) -> None:
    carrier = c.owned_case(original.carrier)
    require_authority(original.problem, carrier.original_truth)
    truth = carrier.original_truth
    c.require(
        truth.problem_json == carrier.original_problem_raw
        and truth.proposed_json == carrier.proposed_final_raw
        and truth.certificate.model_dump_json().encode() == carrier.truth_certificate_raw
        and truth.identity.case_id == original.binding.software_case_id
        and truth.identity.purpose == original.binding.software_purpose,
        "authority_invalid",
    )


def prepare_software_graph(
    cases: tuple[c.SoftwareCaseInput, ...],
    *,
    expected_s2b_spec_sha256: str,
    expected_s2c_spec_sha256: str,
    expected_adapter_spec_sha256: str,
    expected_source_sha256: tuple[tuple[str, str], ...],
    rubric: RubricSpec,
) -> PreparedSoftwareGraph | c.PreparationFailure:
    """Own/validate complete49 inventory before issuing a software-only handle."""
    capture = _Capture()
    stage = "preflight"
    inventory_ref: c.PositiveFileRef | None = None
    validation_ref: c.PositiveFileRef | None = None
    joint_hash: str | None = None
    plan_hash: str | None = None
    input_ref: c.PositiveFileRef | None = None
    entries: list[dict[str, Any]] = []
    reason = "invalid_carrier"
    try:
        reason = "invalid_source_pin"
        source_pins = c.validate_source_pins(expected_source_sha256)
        reason = "invalid_spec_pin"
        for actual, expected in (
            (expected_s2b_spec_sha256, _SPEC["pins"]["s2b_spec_sha256"]),
            (expected_s2c_spec_sha256, _SPEC["pins"]["s2c_spec_sha256"]),
            (expected_adapter_spec_sha256, c.SPEC_SHA256),
        ):
            c.require(type(actual) is str and actual == expected, reason)
        reason = "invalid_carrier"
        c.require(type(rubric) is RubricSpec, reason)
        rubric = RubricSpec.model_validate(rubric)
        c.require(type(cases) is tuple and len(cases) == 7, reason)
        # Revalidate original exact carriers BEFORE coercion, callbacks or hashing.
        owned = tuple(c.owned_case(item) for item in cases)
        stage = "inventory_capture"
        reason = "byte_limit"
        pool_bytes = 0
        for case in owned:
            for raw, maximum in (
                (case.binding_raw, 4096),
                (case.original_problem_raw, 65536),
                (case.proposed_final_raw, 4096),
                (case.truth_certificate_raw, 65536),
            ):
                c.require(len(raw) <= maximum, reason)
            pool_bytes += sum(len(pool.pool_raw) for pool in case.catalogs)
        c.require(pool_bytes <= 33554432, reason)
        for case in owned:
            for raw in (
                case.binding_raw,
                case.original_problem_raw,
                case.proposed_final_raw,
                case.truth_certificate_raw,
            ):
                capture.add(raw, 65536)
            for raw_catalog in case.catalogs:
                capture.add(raw_catalog.pool_raw, 2097152)
        reason = "inventory_mismatch"
        parsed: list[tuple[c.SoftwareCaseInput, SoftwareBinding]] = []
        for case in owned:
            c.decode(case.binding_raw, maximum=4096)
            binding = SoftwareBinding.model_validate_json(case.binding_raw)
            parsed.append((case, binding))
        parsed.sort(key=lambda row: row[1].sha256)
        c.require(
            [b.sha256 for _, b in parsed]
            == sorted(r["binding_sha256"] for r in _SPEC["scope"]["allowed_inputs"]),
            reason,
        )
        supplied = _record(
            c.SuppliedInventory,
            dict(
                schema_version=1,
                protocol="fixture-s2d-software-supplied-inventory-v1",
                purpose="software_catalog_adapter",
                role="software",
                adapter_spec_sha256=c.SPEC_SHA256,
                cases=[
                    dict(
                        binding_sha256=b.sha256,
                        binding_raw_ref=_reference(case.binding_raw).wire(),
                        original_problem_ref=_reference(case.original_problem_raw).wire(),
                        proposed_final_ref=_reference(case.proposed_final_raw).wire(),
                        truth_certificate_ref=_reference(case.truth_certificate_raw).wire(),
                        catalogs=[
                            dict(
                                catalog_id=slot,
                                pool_raw_ref=_reference(
                                    next(r.pool_raw for r in case.catalogs if r.catalog_id == slot)
                                ).wire(),
                            )
                            for slot in SLOTS
                        ],
                    )
                    for case, b in parsed
                ],
            ),
        )
        inventory_ref = capture.packet(supplied)
        for case, b in parsed:
            for slot in SLOTS:
                entries.append(
                    dict(
                        binding_sha256=b.sha256,
                        catalog_id=slot,
                        state="not_checked",
                        attempted=False,
                        supplied_pool_raw_ref=_reference(
                            next(r.pool_raw for r in case.catalogs if r.catalog_id == slot)
                        ).wire(),
                        rebuilt_unavailable_raw_ref=None,
                        diagnostic_ref=None,
                    )
                )
        stage = "authority"
        reason = "original_binding_mismatch"
        allowed = {entry["binding_sha256"]: entry for entry in software_bindings()}
        originals: list[_Original] = []
        for case, binding in parsed:
            reason = "original_binding_mismatch"
            known = allowed[binding.sha256]
            c.require(
                case.binding_raw == c.canonical(plain(known["binding"]))
                and case.original_problem_raw == known["problem_json"].encode()
                and case.proposed_final_raw == known["proposed_final_json"].encode(),
                reason,
            )
            problem = PROBLEM_ADAPTER.validate_json(case.original_problem_raw)
            original = _Original(case, binding, problem, ())
            reason = "authority_invalid"
            _check_original(original)
            originals.append(original)
        stage = "catalog_validation"
        checked_originals: list[_Original] = []
        index = 0
        for original in originals:
            pools = []
            for slot in SLOTS:
                row = entries[index]
                row["attempted"] = True
                reason = "catalog_invalid"
                raw = next(p.pool_raw for p in original.carrier.catalogs if p.catalog_id == slot)
                try:
                    c.decode(raw, maximum=2097152)
                    pool = CatalogPool.model_validate_json(raw)
                    c.require(
                        pool.catalog_id == slot
                        and pool.software_binding_sha256 == original.binding.sha256,
                        reason,
                    )
                    checked = validate_pool(
                        pool,
                        original.problem,
                        original.carrier.original_truth,
                        original.binding,
                        expected_s2b_spec_sha256,
                        rubric=rubric,
                    )
                    checked = CatalogPool.model_validate(checked)
                    if checked.state == "unavailable":
                        row.update(
                            state="unavailable",
                            rebuilt_unavailable_raw_ref=capture.add(
                                checked.model_dump_json().encode()
                            ).wire(),
                        )
                        reason = "catalog_unavailable"
                        raise _PreparationStop("allocation_unavailable")
                    c.require(
                        c.canonical(checked.model_dump(mode="json"))
                        == c.canonical(pool.model_dump(mode="json")),
                        reason,
                    )
                    row["state"] = "checked"
                    pools.append(checked)
                except _PreparationStop:
                    raise
                except Exception as exc:
                    row["diagnostic_ref"] = capture.add(b"catalog_validation_failed").wire()
                    if isinstance(exc, MemoryError):
                        reason = "memory_limit"
                    elif not isinstance(exc, (ValueError, TypeError, AttributeError)):
                        reason = "internal_error"
                    raise
                index += 1
            checked_originals.append(
                _Original(original.carrier, original.binding, original.problem, tuple(pools))
            )
        validation_ref = capture.packet(
            _record(
                c.ValidationSnapshot,
                dict(
                    schema_version=1,
                    protocol="fixture-s2d-software-validation-v1",
                    purpose="software_catalog_adapter",
                    role="software",
                    entries=entries,
                ),
            )
        )
        stage = "projection"
        reason = "projection_mismatch"
        groups: list[c.GroupCommitment] = []
        public: dict[str, c.SoftwareTaskProjection] = {}
        for original in checked_originals:
            problem = opaque_problem(original.problem)
            problem_raw = c.canonical(problem.model_dump(mode="json"))
            contract_raw = c.canonical(answer_contract_for(problem).model_dump(mode="json"))
            prompt = render_public(problem)
            physical_body = problem.model_dump(mode="json", exclude={"problem_id"})
            physical = c.domain_hash("reward-public-task-v1", physical_body)
            projection = _record(
                c.SoftwareTaskProjection,
                dict(
                    schema_version=1,
                    protocol="fixture-s2d-software-task-v1",
                    purpose="software_catalog_adapter",
                    role="software",
                    binding_sha256=original.binding.sha256,
                    task=next(
                        r["task"]
                        for r in _SPEC["scope"]["allowed_inputs"]
                        if r["binding_sha256"] == original.binding.sha256
                    ),
                    physical_key=physical,
                    example_id=problem.problem_id,
                    public_problem_json=problem_raw.decode(),
                    prompt=prompt,
                    answer_contract_json=contract_raw.decode(),
                ),
            )
            capture.packet(projection)
            public[original.binding.sha256] = projection
            group = _record(
                c.GroupCommitment,
                dict(
                    schema_version=1,
                    protocol="fixture-s2d-software-group-v1",
                    purpose="software_catalog_adapter",
                    role="software",
                    binding_sha256=original.binding.sha256,
                    task=projection.task,
                    physical_key=physical,
                    public_problem_ref=capture.add(problem_raw).wire(),
                    prompt_ref=capture.add(prompt.encode()).wire(),
                    answer_contract_ref=capture.add(contract_raw).wire(),
                    truth_map=pairs(original.carrier.original_truth.coefficients),
                    catalogs=[
                        dict(catalog_id=p.catalog_id, pool_content_sha256=p.pool_content_sha256)
                        for p in original.pools
                    ],
                ),
            )
            capture.packet(group)
            groups.append(group)
        joint = _record(
            c.JointPoolCommitment,
            dict(
                schema_version=1,
                protocol="fixture-s2d-software-joint-v1",
                purpose="software_catalog_adapter",
                role="software",
                adapter_spec_sha256=c.SPEC_SHA256,
                groups=[g.wire() for g in groups],
                hp_related_bindings=sorted(
                    r["binding_sha256"]
                    for r in _SPEC["scope"]["allowed_inputs"]
                    if not r["solver_admitted"]
                ),
                rubric_sha256=c.sha(rubric.model_dump_json().encode()),
                **_SPEC["pins"],
            ),
        )
        capture.packet(joint)
        joint_hash = joint.content_sha256()
        stage = "solver_input_capture"
        group_records = []
        primary = []
        keys: set[str] = set()
        physicals: set[bytes] = set()
        for original, g in zip(checked_originals, groups, strict=True):
            if g.task not in FAMILIES:
                continue
            p = public[g.binding_sha256]
            physical_raw = c.canonical(
                {
                    k: v
                    for k, v in c.decode(p.public_problem_json.encode()).items()
                    if k != "problem_id"
                }
            )
            reason = "identity_conflict"
            c.require(p.example_id not in keys and physical_raw not in physicals, reason)
            keys.add(p.example_id)
            physicals.add(physical_raw)
            gid = "swg-" + g.physical_key
            candidates = []
            tier = "none"
            for pool in original.pools:
                if pool.catalog_id == "base_control":
                    tier = pool.control_tier_summary.active_tier
                for descriptor, catalog_row in zip(pool.descriptors, pool.records, strict=True):
                    graded = catalog_row.admission_state == "graded"
                    c.require(
                        graded
                        or catalog_row.construction_state == "construction_ineligible"
                        or catalog_row.admission_state == "format_rejected",
                        "projection_mismatch",
                    )
                    ann = catalog_row.annotation_or_null
                    pred = () if not graded else cast(Any, ann).critical_predicates
                    c.require(len(set(pred)) == len(pred), "projection_mismatch")
                    candidates.append(
                        dict(
                            catalog_id=pool.catalog_id,
                            position=catalog_row.position,
                            descriptor_sha256=catalog_row.descriptor_sha256,
                            state="graded" if graded else "unadmitted",
                            admitted_final_json=None
                            if not graded
                            else cast(bytes, catalog_row.admitted_final_json_or_null).decode(),
                            candidate_map=catalog_row.proposed_complete_map_or_null
                            if graded
                            else None,
                            ticks=None if not graded else cast(Any, ann).ticks,
                            critical_predicates=sorted(pred),
                            algebraic=graded
                            and pool.catalog_id == "equivalent"
                            and descriptor.admission_gate.algebraic is True,
                            locally_eligible=catalog_row.locally_eligible,
                            active_tier_eligible=catalog_row.active_tier_eligible,
                            rejection=catalog_row.local_rejection_or_null
                            if graded
                            else (
                                "construction_ineligible"
                                if catalog_row.construction_state == "construction_ineligible"
                                else "format_rejected"
                            ),
                        )
                    )
            group_records.append(
                dict(
                    group_id=gid,
                    example_id=p.example_id,
                    family=g.task,
                    public_problem_json=p.public_problem_json,
                    prompt=p.prompt,
                    answer_contract_json=p.answer_contract_json,
                    truth_map=g.wire()["truth_map"],
                    pool_sha256=g.content_sha256(),
                    control_tier=tier,
                    candidates=candidates,
                )
            )
            primary.append(
                dict(
                    group_id=gid,
                    example_id=p.example_id,
                    family=g.task,
                    binding_sha256=g.binding_sha256,
                    group_pool_sha256=g.content_sha256(),
                )
            )

        def order(r: dict[str, Any]) -> tuple[int, str, str]:
            return (FAMILIES.index(r["family"]), r["group_id"], r["example_id"])

        group_records.sort(key=order)
        primary.sort(key=order)
        plan = _record(
            c.AdapterPlan,
            dict(
                schema_version=1,
                protocol="fixture-s2d-software-plan-v1",
                purpose="software_catalog_adapter",
                role="software",
                adapter_spec_sha256=c.SPEC_SHA256,
                joint_pool_sha256=joint_hash,
                primary_groups=primary,
                quotas=_SPEC["quotas"],
            ),
        )
        capture.packet(plan)
        plan_hash = plan.content_sha256()
        reason = "projection_mismatch"
        input_data = dict(
            schema_version=1,
            protocol=sc.PROTOCOL,
            purpose="abstract_software_graph",
            role="software",
            plan_sha256=plan_hash,
            solver_spec_sha256=_SPEC["pins"]["s2c_spec_sha256"],
            nomination_spec_sha256=_SPEC["pins"]["s2b_spec_sha256"],
            quotas=_SPEC["quotas"],
            groups=group_records,
        )
        # Typed packet construction is not a solver/checker invocation.
        typed = sc.Input.model_validate(sc.owned(input_data))
        input_raw = c.canonical(typed.wire())
        reason = "byte_limit"
        input_ref = capture.add(input_raw, 4194304)
        execution = _record(
            c.ExecutionBinding,
            dict(
                schema_version=1,
                protocol="fixture-s2d-software-execution-v1",
                purpose="software_catalog_adapter",
                role="software",
                joint_pool_sha256=joint_hash,
                adapter_plan_sha256=plan_hash,
                solver_input_ref=input_ref.wire(),
                source_sha256=dict(source_pins),
                supplied_inventory_ref=inventory_ref.wire(),
                validation_ref=validation_ref.wire(),
                cases=[
                    dict(
                        binding_sha256=o.binding.sha256,
                        original_problem_ref=_reference(o.carrier.original_problem_raw).wire(),
                        proposed_final_ref=_reference(o.carrier.proposed_final_raw).wire(),
                        public_projection_ref=_reference(public[o.binding.sha256].raw()).wire(),
                        truth_certificate_ref=_reference(o.carrier.truth_certificate_raw).wire(),
                        catalogs=[
                            dict(
                                catalog_id=p.catalog_id,
                                supplied_pool_raw_ref=_reference(
                                    next(
                                        r.pool_raw
                                        for r in o.carrier.catalogs
                                        if r.catalog_id == p.catalog_id
                                    )
                                ).wire(),
                                supplied_pool_execution_sha256=p.execution_sha256,
                                checked_pool_execution_sha256=p.execution_sha256,
                            )
                            for p in o.pools
                        ],
                    )
                    for o in checked_originals
                ],
            ),
        )
        capture.packet(execution)
        state = _Prepared(
            os.getpid(),
            tuple(checked_originals),
            capture.bundle(),
            joint,
            plan,
            execution,
            input_raw,
            sc.packet_hash("input", input_raw),
        )
        handle = object.__new__(PreparedSoftwareGraph)
        with _LOCK:
            _REGISTRY[handle] = state
        return handle
    except Exception as exc:
        if entries:
            validation_ref = capture.packet(
                _record(
                    c.ValidationSnapshot,
                    dict(
                        schema_version=1,
                        protocol="fixture-s2d-software-validation-v1",
                        purpose="software_catalog_adapter",
                        role="software",
                        entries=entries,
                    ),
                )
            )
        operational = isinstance(exc, (MemoryError, _PreparationStop)) or reason in (
            "byte_limit",
            "capture_overflow",
            "memory_limit",
            "internal_error",
        )
        if isinstance(exc, MemoryError):
            reason = "memory_limit"
        if (
            isinstance(exc, c.AdapterContractError)
            and str(exc) in _SPEC["type_language"]["FailureReason"]
        ):
            reason = str(exc)
        failure = _record(
            c.PreparationFailure,
            dict(
                schema_version=1,
                protocol="fixture-s2d-software-preparation-failure-v1",
                purpose="software_catalog_adapter",
                role="software",
                state="allocation_unavailable" if operational else "input_integrity_error",
                stage=stage,
                reason=reason,
                diagnostic="preparation_failed",
                supplied_inventory_ref=None if inventory_ref is None else inventory_ref.wire(),
                validation_ref=None if validation_ref is None else validation_ref.wire(),
                joint_pool_sha256=joint_hash,
                adapter_plan_sha256=plan_hash,
                solver_input_ref=None if input_ref is None else input_ref.wire(),
            ),
        )
        return _attach(failure, capture)


class _PreparationStop(Exception):
    pass


class _SolveStop(Exception):
    def __init__(self, state: str, reason: str, stage: str) -> None:
        self.state, self.reason, self.stage = state, reason, stage
        super().__init__(reason)


def _execution(value: sc.ExecutionEvidence) -> dict[str, Any]:
    c.require(type(value) is sc.ExecutionEvidence, "invalid_proof")
    c.require(
        type(value.wall_seconds) is float
        and math.isfinite(value.wall_seconds)
        and value.wall_seconds >= 0
        and value.hard_CPU_or_AS_isolation_proven is False,
        "invalid_proof",
    )
    c.require(type(value.counters) is tuple and len(value.counters) <= 16, "invalid_proof")
    counters = []
    for item in value.counters:
        c.require(type(item) is tuple and len(item) == 2, "invalid_proof")
        name, count = item
        c.require(
            type(name) is str
            and name.isascii()
            and 1 <= len(name) <= 128
            and "\0" not in name
            and type(count) is int
            and 0 <= count <= 1000000000,
            "invalid_proof",
        )
        counters.append(dict(name=name, value=count))
    c.require(len({r["name"] for r in counters}) == len(counters), "invalid_proof")
    return dict(
        counters=sorted(counters, key=lambda r: r["name"]),
        wall_seconds_hex=value.wall_seconds.hex(),
        hard_CPU_or_AS_isolation_proven=False,
    )


def _packet_header(packet: sc.ProofPacket) -> None:
    c.require(type(packet) is sc.ProofPacket and type(packet.ref) is sc.PacketRef, "invalid_proof")
    reference = packet.ref
    c.require(
        type(packet.kind) is str
        and packet.kind in ("local", "family", "summary")
        and type(reference.kind) is str
        and reference.kind == packet.kind
        and type(reference.bytes) is int
        and type(packet.raw) is bytes
        and 0 < len(packet.raw)
        and reference.bytes == len(packet.raw)
        and sc.is_hash(reference.sha256),
        "invalid_proof",
    )


def _validate_packet(packet: sc.ProofPacket) -> None:
    _packet_header(packet)
    c.require(len(packet.raw) <= 8388608, "invalid_proof")
    c.require(packet.ref.sha256 == sc.packet_hash(packet.kind, packet.raw), "invalid_proof")


def _metadata(result: sc.SolveResult | sc.CheckResult, capture: _Capture) -> dict[str, Any]:
    c.require(
        type(result.state) is str
        and result.state
        in (
            "software_graph_feasible",
            "quota_infeasible",
            "allocation_unavailable",
            "input_integrity_error",
        ),
        "invalid_proof",
    )
    c.require(
        result.input_sha256 is None
        or type(result.input_sha256) is str
        and len(result.input_sha256) == 64
        and all(ch in "abcdef0123456789" for ch in result.input_sha256),
        "invalid_proof",
    )
    failed_ref: dict[str, Any] | None = None
    if result.failure is not None:
        c.require(type(result.failure) is sc.EarlyFailure, "invalid_proof")
        failed = sc.EarlyFailure.model_validate(result.failure)
        failed_ref = capture.add(c.canonical(failed.wire())).wire()
    metadata = dict(
        state=result.state,
        verified_input_sha256=result.input_sha256,
        early_failure_raw_ref=failed_ref,
        **_execution(result.execution),
    )
    if type(result) is sc.CheckResult:
        stop = result.operational_stop
        c.require(stop is None or type(stop) is sc.Stop, "invalid_proof")
        metadata["operational_stop"] = None if stop is None else sc.Stop.model_validate(stop).wire()
    return metadata


def _capture_checker_return(
    result: sc.CheckResult, metadata: dict[str, Any], capture: _Capture
) -> None:
    """Retain a bounded safe raw diagnostic, never an admitted observation/proof."""
    references: list[dict[str, Any]] | None = None
    if type(result.packet_refs) is tuple and len(result.packet_refs) <= 5:
        references = []
        for reference in result.packet_refs:
            if not (
                type(reference) is sc.PacketRef
                and type(reference.kind) is str
                and reference.kind.isascii()
                and len(reference.kind) <= 128
                and type(reference.bytes) is int
                and -(10**78) < reference.bytes < 10**78
                and type(reference.sha256) is str
                and len(reference.sha256) <= 128
                and reference.sha256.isascii()
            ):
                references = None
                break
            references.append(
                dict(kind=reference.kind, bytes=reference.bytes, sha256=reference.sha256)
            )
    capture.add(
        c.canonical(dict(returned_checker_metadata=metadata, returned_packet_refs=references)),
        65536,
    )


def _result_binding(result: sc.SolveResult | sc.CheckResult, expected: str) -> None:
    c.require(result.input_sha256 is None or result.input_sha256 == expected, "invalid_proof")
    if result.failure is not None:
        failure = sc.EarlyFailure.model_validate(result.failure)
        c.require(
            failure.expected_input_sha256 == expected
            and result.state == failure.state
            and result.input_sha256 is None,
            "invalid_proof",
        )
    if type(result) is sc.CheckResult and result.operational_stop is not None:
        c.require(
            result.state == "allocation_unavailable" and result.failure is None, "invalid_proof"
        )


def _selection(state: _Prepared, summary: sc.Summary) -> list[dict[str, Any]]:
    graph = c.decode(state.input_raw, maximum=4194304)
    groups = {g["group_id"]: g for g in graph["groups"]}
    bindings = {g.group_id: g.binding_sha256 for g in state.plan.primary_groups}
    rows = []
    for selected in summary.selected_refs:
        c.require(selected.group_id in groups, "invalid_proof")
        group = groups[selected.group_id]
        found = [
            r
            for r in group["candidates"]
            if r["catalog_id"] == selected.slot and r["position"] == selected.candidate_ref.position
        ]
        c.require(len(found) == 1, "invalid_proof")
        row = found[0]
        c.require(
            row["state"] == "graded"
            and row["locally_eligible"]
            and row["active_tier_eligible"]
            and selected.candidate_ref.catalog_id == selected.slot,
            "invalid_proof",
        )
        rows.append(
            dict(
                group_id=selected.group_id,
                slot=selected.slot,
                binding_sha256=bindings[selected.group_id],
                catalog_id=row["catalog_id"],
                position=row["position"],
                descriptor_sha256=row["descriptor_sha256"],
                admitted_final_ref=_reference(row["admitted_final_json"].encode()).wire(),
                full_map_resource_sha256=sc.domain_hash("fixture-s2c-map-v2", row["candidate_map"]),
                ticks=row["ticks"],
                critical_predicates=row["critical_predicates"],
            )
        )
    order = {g["group_id"]: i for i, g in enumerate(graph["groups"])}
    rows.sort(key=lambda r: (order[r["group_id"]], SLOTS.index(r["slot"])))
    c.require(
        len(rows) == 23 and len({(r["group_id"], r["slot"]) for r in rows}) == 23, "invalid_proof"
    )
    for gid in groups:
        chosen = [r for r in rows if r["group_id"] == gid]
        slots = {r["slot"] for r in chosen}
        c.require({"exact", "equivalent", "critical", "base_control"} <= slots, "invalid_proof")
        c.require(
            len({r["admitted_final_ref"]["sha256"] for r in chosen}) == len(chosen), "invalid_proof"
        )
        negatives = [r for r in chosen if r["slot"] not in ("exact", "equivalent")]
        c.require(
            len({r["full_map_resource_sha256"] for r in negatives}) == len(negatives),
            "invalid_proof",
        )
    c.require(
        sum(r["slot"] == "panel_p1_75" for r in rows) == 1
        and sum(r["slot"] == "panel_sw_25" for r in rows) == 1
        and sum(r["slot"] == "panel_sw_50" for r in rows) == 1,
        "invalid_proof",
    )
    c.require(summary.counts is not None, "invalid_proof")
    counts = cast(sc.Counts, summary.counts)
    c.require(
        counts.groups == 5
        and counts.base_cases == 20
        and counts.panel_cases == 3
        and counts.unique_cases == 23,
        "invalid_proof",
    )
    algebraic = []
    for family in FAMILIES:
        number = 0
        for row in rows:
            group = groups[row["group_id"]]
            if group["family"] == family and row["slot"] == "equivalent":
                number += int(
                    next(
                        r
                        for r in group["candidates"]
                        if r["catalog_id"] == "equivalent" and r["position"] == row["position"]
                    )["algebraic"]
                )
        algebraic.append(dict(family=family, count=number))
    c.require([r.wire() for r in counts.algebraic_by_family] == algebraic, "invalid_proof")
    tiers = [
        dict(tier=t, count=sum(g["control_tier"] == t for g in groups.values())) for t in sc.TIERS
    ]
    c.require([r.wire() for r in counts.control_tiers] == tiers, "invalid_proof")
    return rows


def _capture_selected(state: _Prepared, selected: list[dict[str, Any]], capture: _Capture) -> None:
    graph = c.decode(state.input_raw)
    for chosen in selected:
        group = next(g for g in graph["groups"] if g["group_id"] == chosen["group_id"])
        row = next(
            r
            for r in group["candidates"]
            if r["catalog_id"] == chosen["catalog_id"] and r["position"] == chosen["position"]
        )
        c.require(
            capture.add(row["admitted_final_json"].encode()).wire() == chosen["admitted_final_ref"],
            "invalid_proof",
        )


def solve_checked_software(
    prepared: PreparedSoftwareGraph, *, expected_execution_sha256: str
) -> c.AdapterOutcome:
    """Atomically consume one original handle; failure never permits a replacement send."""
    c.require(type(prepared) is PreparedSoftwareGraph, "invalid_handle")
    c.require(type(expected_execution_sha256) is str, "invalid_execution_pin")
    with _LOCK:
        state = _REGISTRY.get(prepared)
        c.require(state is not None and state.pid == os.getpid(), "invalid_handle")
        state = cast(_Prepared, state)
        c.require(
            state.execution.content_sha256() == expected_execution_sha256, "invalid_execution_pin"
        )
        del _REGISTRY[prepared]  # Atomic burn before authority recheck, no retired-history table.
    capture = _Capture()
    observation: dict[str, Any] = dict(
        schema_version=1,
        protocol="fixture-s2d-software-solve-observation-v1",
        purpose="software_catalog_adapter",
        role="software",
        input_ref=_reference(state.input_raw).wire(),
        expected_input_domain_sha256=state.input_domain,
        solver_call_started=False,
        checker_call_started=False,
        solver=None,
        checker=None,
        delivered_proofs=[],
        observed_delivery_count=None,
        proof_capture_complete=False,
    )
    stage = "authority_recheck"
    outcome = "allocation_unavailable"
    reason: str
    failure: dict[str, Any] | None = None
    selected: list[dict[str, Any]] | None = None
    try:
        capture = _Capture(state.bundle, reserve=1048576)
        for original in state.originals:
            _check_original(original)
        # Revalidate immutable captured bytes/bindings, never fresh grading here.
        state.bundle.__post_init__()
        c.require(
            state.execution.solver_input_ref == _reference(state.input_raw)
            and sc.packet_hash("input", state.input_raw) == state.input_domain,
            "invalid_proof",
        )
        stage = "solver"
        observation["solver_call_started"] = True
        result = solver.solve_abstract(state.input_raw, state.input_domain)
        stage = "proof_capture"
        c.require(type(result) is sc.SolveResult, "invalid_proof")
        # Cheap count/aggregate admission before hashing/capturing any delivery.
        c.require(type(result.packets) is tuple, "invalid_proof")
        count = len(result.packets)
        over_count = count > 5
        total = 0
        for packet in result.packets[:5]:
            c.require(type(packet) is sc.ProofPacket and type(packet.raw) is bytes, "invalid_proof")
            total += len(packet.raw)
        over_bytes = total > 8388608
        if over_count or over_bytes:
            # Inspect only the retained bounded prefix, before any operational
            # disposition. A concrete identity violation still dominates excess.
            retained = 0
            for packet in result.packets[:5]:
                fits = retained + len(packet.raw) <= 8388608
                if fits and packet.raw:
                    capture.add(packet.raw, 8388608)
                _packet_header(packet)
                if not fits:
                    break
                _validate_packet(packet)
                retained += len(packet.raw)
            meta = _metadata(result, capture)
            _result_binding(result, state.input_domain)
            c.require(
                result.failure is None and result.input_sha256 == state.input_domain,
                "invalid_proof",
            )
            observation.update(
                solver=meta, observed_delivery_count=count if count <= 100000 else None
            )
            raise _SolveStop(
                "allocation_unavailable",
                "incomplete_delivery" if over_count else "capture_overflow",
                stage,
            )
        # Every safely returned bounded raw delivery survives later validation errors.
        for packet in result.packets:
            if packet.raw:
                capture.add(packet.raw, 8388608)
        meta = _metadata(result, capture)
        _result_binding(result, state.input_domain)
        stage = "proof_capture"
        if not result.packets:
            early = result.failure
            c.require(
                type(early) is sc.EarlyFailure
                and result.input_sha256 is None
                and result.state == early.state
                and early.expected_input_sha256 == state.input_domain,
                "invalid_proof",
            )
            early = cast(sc.EarlyFailure, early)
            observation.update(solver=meta, observed_delivery_count=0, proof_capture_complete=True)
            reason = early.reason if early.state == "allocation_unavailable" else "invalid_proof"
            raise _SolveStop(early.state, reason, "solver")
        c.require(
            result.failure is None and result.input_sha256 == state.input_domain, "invalid_proof"
        )
        stage = "proof_capture"
        if len(result.packets) > 5:
            observation.update(solver=meta, observed_delivery_count=len(result.packets))
            raise _SolveStop("allocation_unavailable", "incomplete_delivery", stage)
        proofs = []
        total = 0
        for packet in result.packets:
            _validate_packet(packet)
            total += len(packet.raw)
            if total > 8388608:
                raise _SolveStop("allocation_unavailable", "capture_overflow", stage)
            proofs.append(
                dict(
                    kind=packet.kind,
                    raw_ref=capture.add(packet.raw).wire(),
                    domain_sha256=packet.ref.sha256,
                )
            )
        observation.update(
            solver=meta,
            observed_delivery_count=len(result.packets),
            delivered_proofs=proofs,
            proof_capture_complete=True,
        )
        stage = "checker"
        observation["checker_call_started"] = True
        checked = solver.check_abstract(
            state.input_raw,
            state.input_domain,
            tuple(p.raw for p in result.packets),
            tuple(p.ref for p in result.packets),
        )
        c.require(type(checked) is sc.CheckResult, "invalid_proof")
        checker_meta = _metadata(checked, capture)
        _capture_checker_return(checked, checker_meta, capture)
        _result_binding(checked, state.input_domain)
        c.require(
            type(checked.packet_refs) is tuple and len(checked.packet_refs) <= 5, "invalid_proof"
        )
        for reference in checked.packet_refs:
            c.require(
                type(reference) is sc.PacketRef
                and type(reference.bytes) is int
                and reference.bytes > 0
                and sc.is_hash(reference.sha256)
                and type(reference.kind) is str
                and reference.kind in ("local", "family", "summary"),
                "invalid_proof",
            )
        c.require(
            not checked.packet_refs or checked.packet_refs == tuple(p.ref for p in result.packets),
            "invalid_proof",
        )
        if checked.packet_refs:
            c.require(checked.input_sha256 == state.input_domain, "invalid_proof")
        if checked.failure is not None or checked.operational_stop is not None:
            c.require(not checked.packet_refs, "invalid_proof")
        if checked.state in ("software_graph_feasible", "quota_infeasible"):
            c.require(
                checked.input_sha256 == state.input_domain
                and checked.failure is None
                and checked.operational_stop is None
                and bool(checked.packet_refs),
                "invalid_proof",
            )
        # Publish only ADMITTED result metadata; earlier raw snapshots are diagnostic.
        observation["checker"] = _record(c.CheckerObservation, checker_meta).wire()
        if checked.state == "input_integrity_error":
            raise _SolveStop("input_integrity_error", "invalid_proof", stage)
        if checked.operational_stop is not None:
            raise _SolveStop("allocation_unavailable", checked.operational_stop.reason, stage)
        if checked.state == "allocation_unavailable" or result.state == "allocation_unavailable":
            summary = c.decode(result.packets[-1].raw)
            reason = (
                summary.get("stop", {}).get("reason", "internal_error")
                if isinstance(summary, dict)
                else "internal_error"
            )
            if reason not in _SPEC["type_language"]["FailureReason"]:
                reason = "internal_error"
            raise _SolveStop("allocation_unavailable", reason, stage)
        c.require(
            checked.input_sha256 == state.input_domain
            and type(checked.packet_refs) is tuple
            and checked.packet_refs == tuple(p.ref for p in result.packets),
            "invalid_proof",
        )
        if result.state != checked.state:
            raise _SolveStop("input_integrity_error", "solver_checker_disagreement", stage)
        stage = "selection_binding"
        c.require(result.packets[-1].kind == "summary", "invalid_proof")
        summary = sc.Summary.model_validate(sc.owned(c.decode(result.packets[-1].raw)))
        c.require(
            summary.state == checked.state and summary.input_sha256 == state.input_domain,
            "invalid_proof",
        )
        if checked.state == "software_graph_feasible":
            selected = _selection(state, summary)
            _capture_selected(state, selected, capture)
        outcome = checked.state
    except _SolveStop as exc:
        outcome = exc.state
        failure = dict(reason=exc.reason, stage=exc.stage, diagnostic="solver_resolution_stopped")
    except Exception as exc:
        explicit = isinstance(exc, (c.AdapterContractError, ValidationError, sc.InvalidPacket))
        capture_overflow = (
            isinstance(exc, c.AdapterContractError) and str(exc) == "capture_overflow"
        )
        if capture_overflow:
            explicit = False
        if stage == "authority_recheck":
            reason = "authority_invalid"
            explicit = True
        elif explicit:
            reason = "invalid_proof"
        else:
            reason = (
                "capture_overflow"
                if capture_overflow
                else "memory_limit"
                if isinstance(exc, MemoryError)
                else "internal_error"
            )
        outcome = "input_integrity_error" if explicit else "allocation_unavailable"
        failure = dict(reason=reason, stage=stage, diagnostic="solver_resolution_failed")
    if outcome != "software_graph_feasible":
        selected = None
    capture.reserve = 0
    obs = _record(c.SolveObservation, observation)
    obs_ref = capture.packet(obs)
    value = _record(
        c.AdapterOutcome,
        dict(
            schema_version=1,
            protocol="fixture-s2d-software-outcome-v1",
            purpose="software_catalog_adapter",
            role="software",
            state=outcome,
            joint_pool_sha256=state.joint.content_sha256(),
            adapter_plan_sha256=state.plan.content_sha256(),
            execution_sha256=state.execution.content_sha256(),
            solver_input_ref=_reference(state.input_raw).wire(),
            solve_observation_ref=obs_ref.wire(),
            proof_refs=observation["delivered_proofs"],
            checker_state=None
            if observation["checker"] is None
            else observation["checker"]["state"],
            selection=selected,
            failure=failure,
        ),
    )
    return _attach(value, capture)
