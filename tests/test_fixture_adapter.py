"""Genuine seven software authorities; solver/checker are ALWAYS test mocks."""

from __future__ import annotations

import concurrent.futures
import dataclasses
import json
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any, cast
from unittest.mock import Mock, patch

import pytest

from cmt_rl import fixture_adapter as adapter
from cmt_rl import fixture_adapter_contracts as c
from cmt_rl import fixture_solver as solver_mocks
from cmt_rl import fixture_solver_contracts as sc
from cmt_rl.fixture_catalog import build_software_catalog
from cmt_rl.fixture_catalog import validate_pool as accepted_validate_pool
from cmt_rl.fixture_catalog_contracts import CatalogPool, CatalogRow, SoftwareBinding
from cmt_rl.fixture_catalog_spec import plain, software_bindings
from cmt_rl.private_rubric_contracts import (
    PROBLEM_ADAPTER,
    RubricSpec,
    TruthIdentity,
    VerifiedTruth,
)
from cmt_rl.private_truth_worker import certify_proposed_truth

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT / "artifacts/judge-fixtures/s2d/actual-independent-reference-v3"
FAILURES = ROOT / "artifacts/judge-fixtures/s2d/engineering-failure-vectors-v2"
if not FAILURES.exists():
    pytest.skip("Requires archived S2d engineering failure vectors", allow_module_level=True)
VECTORS = json.loads((FAILURES / "manifest.json").read_bytes())
Cases = tuple[c.SoftwareCaseInput, ...]


@pytest.fixture(autouse=True)
def no_actual_solver(monkeypatch: pytest.MonkeyPatch) -> None:
    def forbidden(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("ACTUAL_SOLVER_OR_CHECKER_FORBIDDEN")

    monkeypatch.setattr(solver_mocks, "solve_abstract", forbidden)
    monkeypatch.setattr(solver_mocks, "check_abstract", forbidden)


@pytest.fixture(scope="module")
def cases() -> Cases:
    rows = []
    calls = 0
    for entry in software_bindings():
        binding = SoftwareBinding.model_validate_json(c.canonical(plain(entry["binding"])))
        raw_problem = entry["problem_json"].encode()
        problem = PROBLEM_ADAPTER.validate_json(raw_problem)
        truth = certify_proposed_truth(
            problem,
            entry["proposed_final_json"].encode(),
            TruthIdentity(case_id=binding.software_case_id, purpose=binding.software_purpose),
        )
        calls += 1
        assert type(truth) is VerifiedTruth, truth
        pools = []
        for slot in c.normative()["SLOTS"]:
            pool = build_software_catalog(
                problem, truth, binding, slot, c.normative()["pins"]["s2b_spec_sha256"]
            )
            assert pool.state == "complete"
            pools.append(c.RawCatalogInput(slot, pool.model_dump_json().encode()))
        rows.append(
            c.SoftwareCaseInput(
                c.canonical(binding.model_dump(mode="json")),
                raw_problem,
                entry["proposed_final_json"].encode(),
                truth.certificate.model_dump_json().encode(),
                truth,
                tuple(pools),
            )
        )
    print(
        json.dumps(
            {
                "actual_existing_manual_certifications": calls,
                "actual_S2b_catalog_constructions": 49,
                "scope": "same7 excluded/manual anchors; no new physical groups or solver/checker",
            }
        )
    )
    return tuple(rows)


def pins() -> tuple[tuple[str, str], ...]:
    baseline = c.normative()["accepted_baseline_source_sha256"]
    return tuple(
        sorted(
            {
                **baseline,
                **{
                    p: c.sha((ROOT / p).read_bytes())
                    for p in (
                        "src/cmt_rl/fixture_adapter.py",
                        "src/cmt_rl/fixture_adapter_contracts.py",
                    )
                },
            }.items()
        )
    )


def kwargs() -> dict[str, Any]:
    return dict(
        expected_s2b_spec_sha256=c.normative()["pins"]["s2b_spec_sha256"],
        expected_s2c_spec_sha256=c.normative()["pins"]["s2c_spec_sha256"],
        expected_adapter_spec_sha256=c.SPEC_SHA256,
        expected_source_sha256=pins(),
        rubric=RubricSpec(),
    )


def prepare(cases: Cases, **changes: Any) -> adapter.PreparedSoftwareGraph | c.PreparationFailure:
    args = {**kwargs(), **changes}
    return adapter.prepare_software_graph(cases, **args)


@pytest.fixture
def mint(cases: Cases) -> Callable[[], adapter.PreparedSoftwareGraph]:
    def run() -> adapter.PreparedSoftwareGraph:
        # For unit routing, only accepted validate_pool is mocked to its supplied
        # already-real-constructed pool. Live authority checks remain real.
        with patch.object(adapter, "validate_pool", side_effect=lambda pool, *a, **k: pool):
            value = prepare(cases)
        assert type(value) is adapter.PreparedSoftwareGraph, value
        return value

    return run


def observation(outcome: c.AdapterOutcome) -> c.SolveObservation:
    return c.SolveObservation.model_validate_json(
        outcome.evidence.get(outcome.solve_observation_ref)
    )


def evidence(execution: dict[str, Any]) -> sc.ExecutionEvidence:
    return sc.ExecutionEvidence(
        tuple(tuple(x) for x in execution["counters"]),
        float.fromhex(execution["wall_seconds_hex"]),
        False,
    )


def packet(raw: bytes, kind: str = "summary") -> sc.ProofPacket:
    return sc.ProofPacket(kind, raw, sc.PacketRef(kind, len(raw), sc.packet_hash(kind, raw)))


def mock_result(value: dict[str, Any], checker: bool = False) -> sc.SolveResult | sc.CheckResult:
    execution = evidence(value["execution"])
    failure = (
        None
        if value["failure"] is None
        else sc.EarlyFailure.model_validate(sc.owned(value["failure"]))
    )
    if checker:
        refs = tuple(sc.PacketRef(**p) for p in value["packet_refs"])
        stop = (
            None
            if value["operational_stop"] is None
            else sc.Stop.model_validate(sc.owned(value["operational_stop"]))
        )
        return sc.CheckResult(value["state"], value["input_sha256"], refs, failure, execution, stop)
    packets = []
    for p in value["packets"]:
        raw = (FAILURES / "raw" / (p["raw_ref"]["sha256"] + ".bin")).read_bytes()
        assert len(raw) == p["raw_ref"]["bytes"] and c.sha(raw) == p["raw_ref"]["sha256"]
        packets.append(sc.ProofPacket(p["kind"], raw, sc.PacketRef(**p["ref"])))
    return sc.SolveResult(value["state"], value["input_sha256"], tuple(packets), failure, execution)


def test_real49_validation_matches_complete_actual_reference(cases: Cases) -> None:
    with patch.object(adapter, "validate_pool", wraps=accepted_validate_pool) as validation:
        value = prepare(cases)
    assert type(value) is adapter.PreparedSoftwareGraph, value
    assert validation.call_count == 49
    print(json.dumps({"actual_validate_pool_calls": 49, "solver_or_checker_calls": 0}))
    assert value.joint_bytes == (REFERENCE / "joint.json").read_bytes()
    assert value.plan_bytes == (REFERENCE / "plan.json").read_bytes()
    assert value.input_bytes == (REFERENCE / "solver-input.json").read_bytes()
    execution = c.ExecutionBinding.model_validate_json(value.execution_bytes)
    assert len(execution.cases) == 7
    bundle = value.evidence
    assert bundle.get(execution.solver_input_ref) == value.input_bytes
    snapshot = c.ValidationSnapshot.model_validate_json(bundle.get(execution.validation_ref))
    assert len(snapshot.entries) == 49 and all(
        e.state == "checked" and e.attempted for e in snapshot.entries
    )
    assert all(
        p.supplied_pool_execution_sha256 == p.checked_pool_execution_sha256
        for row in execution.cases
        for p in row.catalogs
    )


@pytest.mark.parametrize("vector", VECTORS["mock_result_cases"], ids=lambda v: v["case_id"])
def test_frozen_eight_mock_routes(
    vector: dict[str, Any], mint: Callable[[], adapter.PreparedSoftwareGraph]
) -> None:
    handle = mint()
    pin = handle.execution_sha256
    solve = Mock(return_value=mock_result(vector["mock_solver_return"]))
    check = Mock(
        return_value=None
        if vector["mock_checker_return"] is None
        else mock_result(vector["mock_checker_return"], True)
    )
    with (
        patch.object(solver_mocks, "solve_abstract", solve),
        patch.object(solver_mocks, "check_abstract", check),
    ):
        result = adapter.solve_checked_software(handle, expected_execution_sha256=pin)
        with pytest.raises(c.AdapterContractError):
            adapter.solve_checked_software(handle, expected_execution_sha256=pin)
    expected = vector["expected"]
    obs = observation(result)
    assert solve.call_count == expected["solve_invocations"]
    assert check.call_count == expected["check_invocations"]
    assert result.state == expected["outcome_state"] and result.selection is None
    assert result.failure is not None
    assert (
        result.failure.reason == expected["failure_reason"]
        and result.failure.stage == expected["failure_stage"]
    )
    assert result.checker_state == expected["checker_state"]
    assert (
        obs.solver_call_started == expected["solver_call_started"]
        and obs.checker_call_started == expected["checker_call_started"]
    )
    assert (obs.solver is not None) == expected["solver_observation_present"]
    assert (obs.checker is not None) == expected["checker_observation_present"]
    assert obs.observed_delivery_count == expected["observed_delivery_count"]
    assert obs.proof_capture_complete == expected["proof_capture_complete"]
    assert len(result.proof_refs) == expected["retained_proof_refs_count"]
    for delivered in obs.delivered_proofs:
        assert result.evidence.get(delivered.raw_ref)


@pytest.mark.parametrize("case_id", [v["case_id"] for v in VECTORS["source_pin_cases"]])
def test_five_source_pin_cases(case_id: str, cases: Cases) -> None:
    args = kwargs()
    original = args["expected_source_sha256"]
    if case_id == "missing_required_source_keyword":
        del args["expected_source_sha256"]
        with pytest.raises(TypeError):
            adapter.prepare_software_graph(cases, **args)
        return
    if case_id == "missing_one_source_pin":
        args["expected_source_sha256"] = original[:-1]
    if case_id == "contradictory_baseline_source_pin":
        args["expected_source_sha256"] = tuple(
            (k, "0" * 64 if i == 0 else v) for i, (k, v) in enumerate(original)
        )
    if case_id == "mapping_not_immutable_tuple":
        args["expected_source_sha256"] = dict(original)
    if case_id == "unsorted_source_tuple":
        args["expected_source_sha256"] = original[::-1]
    with patch.object(adapter, "validate_pool", side_effect=AssertionError("grade")):
        result = adapter.prepare_software_graph(cases, **args)
    assert type(result) is c.PreparationFailure
    expected = next(v["expected"] for v in VECTORS["source_pin_cases"] if v["case_id"] == case_id)
    for k in (
        "state",
        "stage",
        "reason",
        "supplied_inventory_ref",
        "validation_ref",
        "joint_pool_sha256",
        "adapter_plan_sha256",
        "solver_input_ref",
    ):
        assert getattr(result, k) == expected[k]


@pytest.mark.parametrize("stage", ["authority", "solver", "checker"])
def test_three_no_call_or_raised_before_result(
    mint: Callable[[], adapter.PreparedSoftwareGraph], stage: str
) -> None:
    handle = mint()
    pin = handle.execution_sha256
    returned = cast(
        sc.SolveResult, mock_result(VECTORS["mock_result_cases"][4]["mock_solver_return"])
    )
    solve = (
        Mock(side_effect=RuntimeError("mock only"))
        if stage == "solver"
        else Mock(return_value=returned)
    )
    check = Mock(side_effect=RuntimeError("mock only"))
    with (
        patch.object(solver_mocks, "solve_abstract", solve),
        patch.object(solver_mocks, "check_abstract", check),
    ):
        if stage == "authority":
            with patch.object(
                adapter, "require_authority", side_effect=ValueError("mock authority failure")
            ):
                result = adapter.solve_checked_software(handle, expected_execution_sha256=pin)
        else:
            result = adapter.solve_checked_software(handle, expected_execution_sha256=pin)
    obs = observation(result)
    assert (solve.call_count, check.call_count) == (
        (0, 0) if stage == "authority" else (1, 0) if stage == "solver" else (1, 1)
    )
    assert obs.solver_call_started == (stage != "authority") and obs.checker_call_started == (
        stage == "checker"
    )
    assert (obs.solver is not None) == (stage == "checker") and obs.checker is None
    assert result.selection is None
    with pytest.raises(c.AdapterContractError):
        adapter.solve_checked_software(handle, expected_execution_sha256=pin)


def test_public_evidence_deep_copy_and_bypass_mutation(
    mint: Callable[[], adapter.PreparedSoftwareGraph],
) -> None:
    handle = mint()
    pin = handle.execution_sha256
    public = handle.evidence
    original = handle.input_bytes
    object.__setattr__(public.items[0][0], "sha256", "0" * 64)

    class Trap:
        def __iter__(self) -> Any:
            raise AssertionError("foreign iteration")

    object.__setattr__(public, "items", Trap())
    assert handle.input_bytes == original and handle.evidence.items[0][0].sha256 != "0" * 64
    returned = mock_result(VECTORS["mock_result_cases"][0]["mock_solver_return"])
    with patch.object(solver_mocks, "solve_abstract", return_value=returned) as solve:
        result = adapter.solve_checked_software(handle, expected_execution_sha256=pin)
    assert solve.call_count == 1 and result.state == "allocation_unavailable"


def test_one_shot_concurrent_reentrant_and_stale_pin(
    mint: Callable[[], adapter.PreparedSoftwareGraph],
) -> None:
    handle = mint()
    pin = handle.execution_sha256
    with pytest.raises(c.AdapterContractError):
        adapter.solve_checked_software(handle, expected_execution_sha256="0" * 64)
    entered = threading.Event()
    finish = threading.Event()
    returned = mock_result(VECTORS["mock_result_cases"][0]["mock_solver_return"])

    def send(*args: Any) -> Any:
        entered.set()
        with pytest.raises(c.AdapterContractError):
            adapter.solve_checked_software(handle, expected_execution_sha256=pin)
        assert finish.wait(5)
        return returned

    with (
        patch.object(solver_mocks, "solve_abstract", side_effect=send) as solve,
        concurrent.futures.ThreadPoolExecutor(max_workers=2) as executor,
    ):
        future = executor.submit(
            adapter.solve_checked_software, handle, expected_execution_sha256=pin
        )
        assert entered.wait(5)
        with pytest.raises(c.AdapterContractError):
            adapter.solve_checked_software(handle, expected_execution_sha256=pin)
        finish.set()
        result = future.result(timeout=10)
    assert solve.call_count == 1 and result.selection is None
    with pytest.raises(c.AdapterContractError):
        adapter.PreparedSoftwareGraph()
    with pytest.raises(c.AdapterContractError):
        adapter.solve_checked_software(
            object.__new__(adapter.PreparedSoftwareGraph), expected_execution_sha256=pin
        )


def test_validation_failure_retains_fixed49_inventory(cases: Cases) -> None:
    count = 0

    def validate(pool: CatalogPool, *args: Any, **kw: Any) -> CatalogPool:
        nonlocal count
        count += 1
        if count == 9:
            raise RuntimeError("injected unit failure")
        return pool

    with patch.object(adapter, "validate_pool", side_effect=validate):
        result = prepare(cases)
    assert type(result) is c.PreparationFailure and result.state == "allocation_unavailable"
    assert result.validation_ref is not None and result.supplied_inventory_ref is not None
    snapshot = c.ValidationSnapshot.model_validate_json(result.evidence.get(result.validation_ref))
    assert len(snapshot.entries) == 49
    assert all(e.state == "checked" and e.attempted for e in snapshot.entries[:8])
    assert snapshot.entries[8].state == "not_checked" and snapshot.entries[8].attempted
    assert all(e.state == "not_checked" and not e.attempted for e in snapshot.entries[9:])
    for e in snapshot.entries:
        assert e.supplied_pool_raw_ref is not None
        result.evidence.get(e.supplied_pool_raw_ref)


def test_wrong_checker_identity_dominates_unavailable(
    mint: Callable[[], adapter.PreparedSoftwareGraph],
) -> None:
    for field in ("input", "early_failure"):
        handle = mint()
        pin = handle.execution_sha256
        solve = mock_result(VECTORS["mock_result_cases"][4]["mock_solver_return"])
        checked = cast(
            sc.CheckResult,
            mock_result(VECTORS["mock_result_cases"][5]["mock_checker_return"], True),
        )
        if field == "input":
            checked = dataclasses.replace(checked, input_sha256="0" * 64)
        else:
            failure = sc.EarlyFailure(
                state="allocation_unavailable",
                stage="input",
                reason="byte_limit",
                expected_input_sha256="0" * 64,
            )
            checked = dataclasses.replace(
                checked, input_sha256=None, failure=failure, operational_stop=None
            )
        with (
            patch.object(solver_mocks, "solve_abstract", return_value=solve),
            patch.object(solver_mocks, "check_abstract", return_value=checked),
        ):
            result = adapter.solve_checked_software(handle, expected_execution_sha256=pin)
        assert result.state == "input_integrity_error" and result.selection is None


@pytest.mark.parametrize("count", [6, 100001])
def test_oversized_packet_count_bounded_failure(
    mint: Callable[[], adapter.PreparedSoftwareGraph], count: int
) -> None:
    handle = mint()
    pin = handle.execution_sha256
    returned = cast(
        sc.SolveResult, mock_result(VECTORS["mock_result_cases"][4]["mock_solver_return"])
    )
    returned = dataclasses.replace(returned, packets=(returned.packets[0],) * count)
    with (
        patch.object(solver_mocks, "solve_abstract", return_value=returned),
        patch.object(solver_mocks, "check_abstract") as check,
    ):
        result = adapter.solve_checked_software(handle, expected_execution_sha256=pin)
    assert (
        result.state == "allocation_unavailable"
        and result.selection is None
        and check.call_count == 0
    )
    obs = observation(result)
    assert obs.observed_delivery_count == (count if count <= 100000 else None)
    assert not obs.proof_capture_complete


def test_aggregate_capture_overflow_is_unavailable(
    mint: Callable[[], adapter.PreparedSoftwareGraph],
) -> None:
    handle = mint()
    pin = handle.execution_sha256
    raw = b"x" * 5000000
    returned = sc.SolveResult(
        "allocation_unavailable",
        sc.packet_hash("input", handle.input_bytes),
        (packet(raw), packet(raw)),
        None,
        sc.ExecutionEvidence((), 0.0),
    )
    with (
        patch.object(solver_mocks, "solve_abstract", return_value=returned),
        patch.object(solver_mocks, "check_abstract") as check,
    ):
        result = adapter.solve_checked_software(handle, expected_execution_sha256=pin)
    assert result.state == "allocation_unavailable" and result.failure is not None
    assert result.failure.reason == "capture_overflow" and check.call_count == 0
    assert not observation(result).proof_capture_complete


def test_invalid_return_preserves_safe_raw_bytes(
    mint: Callable[[], adapter.PreparedSoftwareGraph],
) -> None:
    handle = mint()
    pin = handle.execution_sha256
    raw = b"bad but safely captured proof"
    returned = sc.SolveResult(
        "allocation_unavailable",
        sc.packet_hash("input", handle.input_bytes),
        (sc.ProofPacket("summary", raw, sc.PacketRef("summary", len(raw), "0" * 64)),),
        None,
        sc.ExecutionEvidence((), 0.0),
    )
    with patch.object(solver_mocks, "solve_abstract", return_value=returned):
        result = adapter.solve_checked_software(handle, expected_execution_sha256=pin)
    assert result.state == "input_integrity_error"
    assert result.evidence.get(c.PositiveFileRef(bytes=len(raw), sha256=c.sha(raw))) == raw


def test_postselection_capture_failure_clears_partial_selection(
    mint: Callable[[], adapter.PreparedSoftwareGraph],
) -> None:
    handle = mint()
    pin = handle.execution_sha256
    input_hash = sc.packet_hash("input", handle.input_bytes)
    summary = sc.Summary(
        schema_version=1,
        protocol=sc.PROTOCOL,
        input_sha256=input_hash,
        local_proof_sha256="a" * 64,
        family_proofs=(),
        state="software_graph_feasible",
        selected_refs=(),
        counts=sc.Counts(
            groups=5,
            base_cases=20,
            panel_cases=3,
            unique_cases=23,
            algebraic_by_family=(),
            control_tiers=tuple(sc.TierCount(tier=cast(Any, t), count=0) for t in sc.TIERS),
        ),
        stop=None,
    )
    delivery = packet(c.canonical(summary.wire()))
    solve = sc.SolveResult(
        "software_graph_feasible", input_hash, (delivery,), None, sc.ExecutionEvidence((), 0.0)
    )
    check = sc.CheckResult(
        "software_graph_feasible", input_hash, (delivery.ref,), None, sc.ExecutionEvidence((), 0.0)
    )
    # Explicit synthetic post-check routing control, NOT a valid matching proof.
    with (
        patch.object(solver_mocks, "solve_abstract", return_value=solve),
        patch.object(solver_mocks, "check_abstract", return_value=check),
        patch.object(adapter, "_selection", return_value=[{"literal_unit_control": True}] * 23),
        patch.object(
            adapter, "_capture_selected", side_effect=c.AdapterContractError("capture_overflow")
        ),
    ):
        result = adapter.solve_checked_software(handle, expected_execution_sha256=pin)
    assert result.state == "allocation_unavailable" and result.selection is None
    assert result.failure is not None and result.failure.reason == "capture_overflow"


def test_selected_raw_reference_capture_helper(
    mint: Callable[[], adapter.PreparedSoftwareGraph],
) -> None:
    handle = mint()
    state = adapter._issued(handle)
    graph = c.decode(handle.input_bytes)
    group = graph["groups"][0]
    row = group["candidates"][0]
    raw = row["admitted_final_json"].encode()
    selected = [
        dict(
            group_id=group["group_id"],
            catalog_id=row["catalog_id"],
            position=row["position"],
            admitted_final_ref=dict(bytes=len(raw), sha256=c.sha(raw)),
        )
    ]
    capture = adapter._Capture(state.bundle)
    adapter._capture_selected(state, selected, capture)
    assert capture.bundle().get(c.PositiveFileRef(bytes=len(raw), sha256=c.sha(raw))) == raw


def test_unavailable_validation_snapshot_preserves_returned_failure(cases: Cases) -> None:
    calls = 0

    def validate(pool: CatalogPool, *args: Any, **kw: Any) -> CatalogPool:
        nonlocal calls
        calls += 1
        if calls != 8:
            return pool
        assert pool.catalog_id == "exact"
        row = pool.records[0].model_copy(
            update=dict(
                admission_state="unavailable",
                admitted_final_json_or_null=None,
                admitted_sha256_or_null=None,
                candidate_map_sha256_or_null=None,
                local_rejection_or_null=None,
                locally_eligible=False,
                active_tier_eligible=False,
            )
        )
        row = CatalogRow.model_validate(row)
        value = pool.model_copy(
            update=dict(records=(row,), state="unavailable", abort_reason="internal_error")
        )
        value = value.model_copy(
            update=dict(
                pool_content_sha256=c.domain_hash("fixture-s2b-pool-v1", value.content_projection())
            )
        )
        value = value.model_copy(
            update=dict(
                execution_sha256=c.domain_hash(
                    "fixture-s2b-execution-v1", value.execution_projection()
                )
            )
        )
        return CatalogPool.model_validate(value)

    with patch.object(adapter, "validate_pool", side_effect=validate):
        result = prepare(cases)
    assert type(result) is c.PreparationFailure and result.reason == "catalog_unavailable"
    assert result.validation_ref is not None
    snapshot = c.ValidationSnapshot.model_validate_json(result.evidence.get(result.validation_ref))
    assert all(e.state == "checked" for e in snapshot.entries[:7])
    stopped = snapshot.entries[7]
    assert (
        stopped.state == "unavailable"
        and stopped.attempted
        and stopped.rebuilt_unavailable_raw_ref is not None
    )
    assert (
        CatalogPool.model_validate_json(
            result.evidence.get(stopped.rebuilt_unavailable_raw_ref)
        ).state
        == "unavailable"
    )
    assert all(not e.attempted for e in snapshot.entries[8:])


def test_same_anchor_fresh_certificate_changes_execution_only(
    cases: Cases, mint: Callable[[], adapter.PreparedSoftwareGraph]
) -> None:
    before = mint()
    original = cases[0]
    binding = SoftwareBinding.model_validate_json(original.binding_raw)
    problem = PROBLEM_ADAPTER.validate_json(original.original_problem_raw)
    truth = certify_proposed_truth(
        problem,
        original.proposed_final_raw,
        TruthIdentity(case_id=binding.software_case_id, purpose=binding.software_purpose),
    )
    assert type(truth) is VerifiedTruth
    fresh = []
    for slot in c.normative()["SLOTS"]:
        pool = build_software_catalog(
            problem, truth, binding, slot, c.normative()["pins"]["s2b_spec_sha256"]
        )
        assert pool.state == "complete"
        fresh.append(c.RawCatalogInput(slot, pool.model_dump_json().encode()))
    case = c.SoftwareCaseInput(
        original.binding_raw,
        original.original_problem_raw,
        original.proposed_final_raw,
        truth.certificate.model_dump_json().encode(),
        truth,
        tuple(fresh),
    )
    with patch.object(adapter, "validate_pool", side_effect=lambda pool, *a, **k: pool):
        after = prepare((case,) + cases[1:])
    assert type(after) is adapter.PreparedSoftwareGraph
    assert (
        before.joint_bytes == after.joint_bytes
        and before.plan_bytes == after.plan_bytes
        and before.input_bytes == after.input_bytes
    )
    assert before.execution_sha256 != after.execution_sha256

    # Actual accepted authority check rejects old pool annotations paired to a new
    # original capability, without a second49-position reconstruction pass.
    def check_binding(pool: CatalogPool, *a: Any, **kw: Any) -> CatalogPool:
        return (
            accepted_validate_pool(pool, *a, **kw)
            if pool.software_binding_sha256 == binding.sha256
            else pool
        )

    stale = dataclasses.replace(case, catalogs=original.catalogs)
    with patch.object(adapter, "validate_pool", side_effect=check_binding):
        rejected = prepare((stale,) + cases[1:])
    assert type(rejected) is c.PreparationFailure and rejected.reason == "catalog_invalid"
    print(
        json.dumps(
            {
                "additional_existing_anchor_certifications": 1,
                "additional_catalog_constructions": 7,
                "fresh_cert_semantic_identity": "equal",
                "execution_identity": "different",
            }
        )
    )


@pytest.mark.parametrize("field", ["kind", "sha256", "bytes"])
def test_packet_ref_foreign_values_rejected_before_comparison(field: str) -> None:
    calls = []

    class Foreign:
        def __eq__(self, other: Any) -> Any:
            calls.append(True)
            raise AssertionError("foreign equality")

    reference = sc.PacketRef("summary", 1, "a" * 64)
    object.__setattr__(reference, field, Foreign())
    delivery = sc.ProofPacket("summary", b"x", reference)
    with pytest.raises(c.AdapterContractError):
        adapter._validate_packet(delivery)
    assert calls == []


@pytest.mark.parametrize("excess", ["count", "aggregate"])
def test_sci_p1_bounded_bad_ref_dominates_overcap(
    mint: Callable[[], adapter.PreparedSoftwareGraph], excess: str
) -> None:
    handle = mint()
    pin = handle.execution_sha256
    raw = b"bounded bad ref"
    wrong = sc.ProofPacket("summary", raw, sc.PacketRef("summary", len(raw), "0" * 64))
    deliveries = (wrong,) * 6 if excess == "count" else (wrong, packet(b"x" * 8388608))
    returned = sc.SolveResult(
        "allocation_unavailable",
        sc.packet_hash("input", handle.input_bytes),
        deliveries,
        None,
        sc.ExecutionEvidence((), 0.0),
    )
    with (
        patch.object(solver_mocks, "solve_abstract", return_value=returned),
        patch.object(solver_mocks, "check_abstract") as check,
    ):
        result = adapter.solve_checked_software(handle, expected_execution_sha256=pin)
    assert check.call_count == 0 and result.state == "input_integrity_error"
    assert result.failure is not None and result.failure.reason == "invalid_proof"
    assert result.selection is None
    assert result.evidence.get(c.PositiveFileRef(bytes=len(raw), sha256=c.sha(raw))) == raw


@pytest.mark.parametrize("foreign", ["input", "early_failure", "ref"])
def test_sci_p2_malformed_checker_is_not_admitted(
    mint: Callable[[], adapter.PreparedSoftwareGraph], foreign: str
) -> None:
    handle = mint()
    pin = handle.execution_sha256
    returned = cast(
        sc.SolveResult, mock_result(VECTORS["mock_result_cases"][4]["mock_solver_return"])
    )
    checked = cast(
        sc.CheckResult, mock_result(VECTORS["mock_result_cases"][4]["mock_checker_return"], True)
    )
    if foreign == "input":
        checked = dataclasses.replace(checked, input_sha256="0" * 64)
    if foreign == "early_failure":
        checked = dataclasses.replace(
            checked,
            input_sha256=None,
            packet_refs=(),
            failure=sc.EarlyFailure(
                state="allocation_unavailable",
                stage="input",
                reason="byte_limit",
                expected_input_sha256="0" * 64,
            ),
        )
    if foreign == "ref":
        checked = dataclasses.replace(
            checked, packet_refs=(sc.PacketRef("summary", returned.packets[0].ref.bytes, "0" * 64),)
        )
    with (
        patch.object(solver_mocks, "solve_abstract", return_value=returned),
        patch.object(solver_mocks, "check_abstract", return_value=checked),
    ):
        result = adapter.solve_checked_software(handle, expected_execution_sha256=pin)
    obs = observation(result)
    assert result.state == "input_integrity_error" and result.selection is None
    assert obs.checker_call_started and obs.checker is None and result.checker_state is None


@pytest.mark.parametrize("excess", ["count", "aggregate"])
@pytest.mark.parametrize("foreign", ["input", "early_failure"])
def test_sci_combined_foreign_solver_binding_and_resource_excess(
    mint: Callable[[], adapter.PreparedSoftwareGraph], excess: str, foreign: str
) -> None:
    handle = mint()
    pin = handle.execution_sha256
    small = packet(b"bounded diagnostic")
    deliveries = (small,) * 6 if excess == "count" else (small, packet(b"x" * 8388608))
    wrong = (
        None
        if foreign == "input"
        else sc.EarlyFailure(
            state="allocation_unavailable",
            stage="input",
            reason="byte_limit",
            expected_input_sha256="0" * 64,
        )
    )
    returned = sc.SolveResult(
        "allocation_unavailable",
        "0" * 64 if foreign == "input" else None,
        deliveries,
        wrong,
        sc.ExecutionEvidence((), 0.0),
    )
    with (
        patch.object(solver_mocks, "solve_abstract", return_value=returned),
        patch.object(solver_mocks, "check_abstract") as check,
    ):
        result = adapter.solve_checked_software(handle, expected_execution_sha256=pin)
    assert check.call_count == 0 and result.state == "input_integrity_error"
    assert observation(result).solver is None and result.selection is None
    assert (
        result.evidence.get(c.PositiveFileRef(bytes=len(small.raw), sha256=c.sha(small.raw)))
        == small.raw
    )


@pytest.mark.parametrize("fault", ["empty", "kind", "length", "type"])
def test_bounded_prefix_primitive_fault_overcount(
    mint: Callable[[], adapter.PreparedSoftwareGraph], fault: str
) -> None:
    handle = mint()
    pin = handle.execution_sha256
    raw = b"x" if fault != "empty" else b""
    reference = sc.PacketRef("summary", len(raw), sc.packet_hash("summary", raw))
    if fault == "kind":
        object.__setattr__(reference, "kind", "foreign")
    if fault == "length":
        object.__setattr__(reference, "bytes", len(raw) + 1)
    if fault == "type":
        object.__setattr__(reference, "bytes", True)
    bad = sc.ProofPacket("summary", raw, reference)
    returned = sc.SolveResult(
        "allocation_unavailable",
        sc.packet_hash("input", handle.input_bytes),
        (bad,) * 6,
        None,
        sc.ExecutionEvidence((), 0.0),
    )
    with (
        patch.object(solver_mocks, "solve_abstract", return_value=returned),
        patch.object(solver_mocks, "check_abstract") as check,
    ):
        result = adapter.solve_checked_software(handle, expected_execution_sha256=pin)
    assert check.call_count == 0 and result.state == "input_integrity_error"


def test_prefix_never_hashes_or_inspects_unbounded_remainder(
    mint: Callable[[], adapter.PreparedSoftwareGraph],
) -> None:
    handle = mint()
    pin = handle.execution_sha256
    small = packet(b"small valid prefix")

    class Foreign:
        @property
        def raw(self) -> Any:
            raise AssertionError("inspected unbounded suffix")

    returned = sc.SolveResult(
        "allocation_unavailable",
        sc.packet_hash("input", handle.input_bytes),
        cast(Any, (small,) * 5 + (Foreign(),)),
        None,
        sc.ExecutionEvidence((), 0.0),
    )
    calls = []
    original = sc.packet_hash

    def hashed(kind: str, raw: bytes) -> str:
        calls.append(len(raw))
        return original(kind, raw)

    with (
        patch.object(solver_mocks, "solve_abstract", return_value=returned),
        patch.object(sc, "packet_hash", side_effect=hashed),
    ):
        result = adapter.solve_checked_software(handle, expected_execution_sha256=pin)
    assert result.state == "allocation_unavailable" and result.selection is None
    assert sum(n == len(small.raw) for n in calls) == 5


def test_unadmitted_checker_raw_diagnostic_retained(
    mint: Callable[[], adapter.PreparedSoftwareGraph],
) -> None:
    handle = mint()
    pin = handle.execution_sha256
    returned = mock_result(VECTORS["mock_result_cases"][4]["mock_solver_return"])
    checked = cast(
        sc.CheckResult, mock_result(VECTORS["mock_result_cases"][4]["mock_checker_return"], True)
    )
    checked = dataclasses.replace(checked, input_sha256="0" * 64)
    with (
        patch.object(solver_mocks, "solve_abstract", return_value=returned),
        patch.object(solver_mocks, "check_abstract", return_value=checked),
    ):
        result = adapter.solve_checked_software(handle, expected_execution_sha256=pin)
    snapshots = []
    for _, raw in result.evidence.items:
        try:
            value = json.loads(raw)
        except (ValueError, UnicodeError):
            continue
        if type(value) is dict and "returned_checker_metadata" in value:
            snapshots.append(value)
    assert len(snapshots) == 1
    assert snapshots[0]["returned_checker_metadata"]["verified_input_sha256"] == "0" * 64
    assert observation(result).checker is None and result.checker_state is None


def test_p3_huge_diagnostic_integer_cannot_mask_checker_identity() -> None:
    """White-box routing only: injected registry state is NOT live truth authority.

    Seven original-check positions and both semantic entrypoints are test mocks;
    this does not invoke certification, catalog construction or an actual solver.
    """
    import os
    from types import SimpleNamespace

    raw_input = b'{"unit":"diagnostic-integer-bound"}'
    input_ref = c.PositiveFileRef(bytes=len(raw_input), sha256=c.sha(raw_input))
    input_hash = sc.packet_hash("input", raw_input)
    fake_digest = SimpleNamespace(content_sha256=lambda: "a" * 64)
    state = adapter._Prepared(
        os.getpid(),
        cast(Any, (None,) * 7),
        c.OwnedEvidenceBundle(((input_ref, raw_input),)),
        cast(Any, fake_digest),
        cast(Any, fake_digest),
        cast(Any, SimpleNamespace(content_sha256=lambda: "b" * 64, solver_input_ref=input_ref)),
        raw_input,
        input_hash,
    )
    handle = object.__new__(adapter.PreparedSoftwareGraph)
    with adapter._LOCK:
        adapter._REGISTRY[handle] = state
    delivery = packet(b'{"unit":"bounded-proof-diagnostic"}')
    returned = sc.SolveResult(
        "allocation_unavailable", input_hash, (delivery,), None, sc.ExecutionEvidence((), 0.0)
    )
    checked = sc.CheckResult(
        "allocation_unavailable",
        "f" * 64,
        (sc.PacketRef("summary", 10**5000, "0" * 64),),
        None,
        sc.ExecutionEvidence((), 0.0),
    )
    with (
        patch.object(adapter, "_check_original") as authority,
        patch.object(solver_mocks, "solve_abstract", return_value=returned) as solve,
        patch.object(solver_mocks, "check_abstract", return_value=checked) as check,
    ):
        result = adapter.solve_checked_software(handle, expected_execution_sha256="b" * 64)
        with pytest.raises(c.AdapterContractError):
            adapter.solve_checked_software(handle, expected_execution_sha256="b" * 64)
    assert authority.call_count == 7 and solve.call_count == 1 and check.call_count == 1
    assert result.state == "input_integrity_error"
    assert result.failure is not None and result.failure.reason == "invalid_proof"
    assert result.selection is None and result.checker_state is None
    obs = observation(result)
    assert obs.checker_call_started and obs.checker is None
    captures = [
        json.loads(raw) for _, raw in result.evidence.items if b"returned_checker_metadata" in raw
    ]
    assert len(captures) == 1 and captures[0]["returned_packet_refs"] is None


@pytest.mark.parametrize(
    "number,retained",
    [
        (0, True),
        (1, True),
        (-1, True),
        (10**78 - 1, True),
        (-(10**78 - 1), True),
        (10**78, False),
        (-(10**78), False),
    ],
)
def test_p3_diagnostic_integer_exact_bound_controls(number: int, retained: bool) -> None:
    result = sc.CheckResult(
        "allocation_unavailable",
        "a" * 64,
        (sc.PacketRef("summary", number, "0" * 64),),
        None,
        sc.ExecutionEvidence((), 0.0),
    )
    capture = adapter._Capture()
    metadata = adapter._metadata(result, capture)
    adapter._capture_checker_return(result, metadata, capture)
    snapshot = json.loads(capture.bundle().items[-1][1])
    assert (snapshot["returned_packet_refs"] is not None) == retained
    if retained:
        assert snapshot["returned_packet_refs"][0]["bytes"] == number
