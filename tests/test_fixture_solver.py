"""Pinned exhaustive packets plus independent small-graph and proof attacks."""

import ast
import copy
import hashlib
import itertools
import json
from pathlib import Path
from typing import Any, cast

import pytest

import cmt_rl.fixture_solver as solver
from cmt_rl.fixture_solver import check_abstract, solve_abstract
from cmt_rl.fixture_solver_contracts import (
    PROOF_BYTES,
    LimitReached,
    PacketRef,
    canonical,
    owned,
    packet_hash,
)

ROOT = Path(__file__).resolve().parents[1]
CASES = (
    ("five_groups_panel", ROOT / "artifacts/judge-fixtures/s2c/abstract-reference-v2"),
    ("six_groups_saturation", ROOT / "artifacts/judge-fixtures/s2c/abstract-reference-v2"),
    ("zero", ROOT / "artifacts/judge-fixtures/s2c/zero-min-reference-v1"),
)


def files(case: tuple[str, Path]) -> tuple[bytes, tuple[bytes, ...], tuple[PacketRef, ...]]:
    name, root = case

    def read(kind: str) -> bytes:
        return (
            root
            / (
                kind + ".canonical.json"
                if name == "zero"
                else name + "-" + kind + ".canonical.json"
            )
        ).read_bytes()

    raw = read("input")
    kinds = ("local", "family", "summary")
    packets = tuple(read(k) for k in kinds)
    refs = tuple(
        PacketRef(k, len(p), packet_hash(k, p)) for k, p in zip(kinds, packets, strict=True)
    )
    return raw, packets, refs


@pytest.mark.parametrize("case", CASES, ids=lambda c: c[0])
def test_exact_independent_all_twelve_literal_packets(case: tuple[str, Path]) -> None:
    raw, packets, refs = files(case)
    pin = packet_hash("input", raw)
    result = solve_abstract(raw, pin)
    assert result.state == "software_graph_feasible" and result.failure is None
    assert tuple(p.raw for p in result.packets) == packets
    assert tuple(p.ref for p in result.packets) == refs
    verified = check_abstract(raw, pin, packets, refs)
    assert verified.state == "software_graph_feasible" and verified.failure is None
    assert not verified.execution.hard_CPU_or_AS_isolation_proven
    family = json.loads(result.packets[1].raw)
    assert family["actual_algebraic_count"] == (
        0 if case[0] == "zero" else 5 if case[0] == "five_groups_panel" else 6
    )


def rehash(
    packets: tuple[bytes, ...], refs: tuple[PacketRef, ...], index: int, changed: dict[str, Any]
) -> tuple[tuple[bytes, ...], tuple[PacketRef, ...]]:
    bodies = [json.loads(p) for p in packets]
    bodies[index] = changed
    if index == 0:
        local_hash = packet_hash("local", canonical(changed))
        bodies[1]["local_proof_sha256"] = local_hash
        bodies[-1]["local_proof_sha256"] = local_hash
    if index in (0, 1):
        bodies[-1]["family_proofs"][0]["family_proof_sha256"] = packet_hash(
            "family", canonical(bodies[1])
        )
    raws = tuple(canonical(b) for b in bodies)
    return raws, tuple(
        PacketRef(r.kind, len(b), packet_hash(r.kind, b)) for r, b in zip(refs, raws, strict=True)
    )


@pytest.mark.parametrize(
    "attack",
    [
        "missing_profile",
        "missing_edge",
        "false_infeasible",
        "wrong_witness",
        "bad_hall",
        "forward",
        "suffix",
        "false_family_state",
        "unsaturated_count",
        "noncanonical_choice",
        "summary_counts",
        "summary_infeasible",
        "summary_partial",
    ],
)
def test_checker_rejects_rehashed_full_proof_forgery(attack: str) -> None:
    raw, packets, refs = files(CASES[0])
    index = (
        0
        if attack
        in ("missing_profile", "missing_edge", "false_infeasible", "wrong_witness", "bad_hall")
        else 1
        if attack
        in ("forward", "suffix", "false_family_state", "unsaturated_count", "noncanonical_choice")
        else 2
    )
    body = json.loads(packets[index])
    if index == 0:
        profiles = body["groups"][0]["profiles"]
        if attack == "missing_profile":
            profiles.pop()
        elif attack == "missing_edge":
            profiles[0]["slot_candidates"][0]["candidate_refs"] = []
        elif attack == "false_infeasible":
            target = next(p for p in profiles if p["state"] == "feasible")
            target["state"] = "infeasible"
            target["chosen_rows"] = []
        elif attack == "wrong_witness":
            profiles[0]["matching"] = []
            profiles[0]["chosen_rows"] = []
        else:
            profiles[0]["hall"] = {
                "resource_kind": "negative_maps",
                "slots": ["critical"],
                "neighbor_sha256": [],
            }
    elif index == 1:
        if attack in ("forward", "suffix"):
            field = attack + "_layers"
            blob = bytearray.fromhex(body[field][1])
            blob[0] ^= 1
            body[field][1] = blob.hex()
        elif attack == "false_family_state":
            body["state"] = "infeasible"
            body["chosen_options"] = []
            body["actual_algebraic_count"] = None
        elif attack == "unsaturated_count":
            body["actual_algebraic_count"] = 4
        else:
            body["chosen_options"][0]["option_rank_sha256"] = "0" * 64
    elif attack == "summary_counts":
        body["counts"]["unique_cases"] -= 1
    elif attack == "summary_partial":
        body["selected_refs"].pop()
    else:
        body.update(
            state="quota_infeasible",
            selected_refs=[],
            counts=None,
            stop={
                "stage": "family_dp",
                "reason": "terminal_unreachable",
                "family": "p1",
                "group_id": None,
            },
        )
    changed, updated = rehash(packets, refs, index, body)
    result = check_abstract(raw, packet_hash("input", raw), changed, updated)
    assert result.state == "input_integrity_error" and result.packet_refs == ()


def test_checker_not_solve_comparison_and_copies_external_refs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    raw, packets, refs = files(CASES[0])
    pin = packet_hash("input", raw)

    def never(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("Checker called solver")

    monkeypatch.setattr(solver, "solve_abstract", never)
    original = solver._decode
    mutated = False

    def mutate(*args: Any, **kwargs: Any) -> Any:
        nonlocal mutated
        if not mutated:
            mutated = True
            object.__setattr__(refs[0], "sha256", "0" * 64)
        return original(*args, **kwargs)

    monkeypatch.setattr(solver, "_decode", mutate)
    result = check_abstract(raw, pin, packets, refs)
    assert result.state == "software_graph_feasible"
    assert result.packet_refs[0] is not refs[0] and result.packet_refs[0].sha256 != "0" * 64


@pytest.mark.parametrize(
    "attack", ["wrong_hash", "wrong_kind", "bool_size", "extra_packet", "list", "large"]
)
def test_checker_ref_byte_and_inventory_boundary(attack: str) -> None:
    raw, packets, original_refs = files(CASES[0])
    refs = list(original_refs)
    if attack == "wrong_hash":
        refs[0] = PacketRef("local", len(packets[0]), "0" * 64)
    elif attack == "wrong_kind":
        refs[0] = PacketRef("family", len(packets[0]), packet_hash("family", packets[0]))
    elif attack == "bool_size":
        refs[0] = PacketRef("local", True, refs[0].sha256)
    elif attack == "extra_packet":
        packets = packets + (packets[-1],)
        refs.append(refs[-1])
    elif attack == "large":
        packets = (b"x" * (PROOF_BYTES + 1),) + packets[1:]
    result = check_abstract(
        raw,
        packet_hash("input", raw),
        cast(Any, list(packets)) if attack == "list" else packets,
        tuple(refs),
    )
    assert result.state == (
        "allocation_unavailable" if attack == "large" else "input_integrity_error"
    )


def graph_input(
    negative_edges: tuple[tuple[int, ...], ...], *, active_fallback: bool = False
) -> bytes:
    raw, _, _ = files(CASES[2])
    value = json.loads(raw)
    group = value["groups"][0]
    base = group["candidates"][0]
    candidates = []
    slots = ("exact", "equivalent", "critical", "base_control")
    for i, slot in enumerate(slots):
        labels = (0,) if i < 2 else negative_edges[i - 2]
        for pos, label in enumerate(labels):
            c = copy.deepcopy(base)
            c.update(
                catalog_id=slot,
                position=pos,
                descriptor_sha256=hashlib.sha256(f"{slot}/{pos}".encode()).hexdigest(),
                admitted_final_json=f"{slot}-{label}",
                candidate_map=[[[0, 0, 0], [label, 1]]],
                ticks=4 if i < 2 else 0,
                critical_predicates=["critical"] if slot == "critical" else [],
                algebraic=False,
                locally_eligible=True,
                active_tier_eligible=True,
                rejection=None,
            )
            candidates.append(c)
    group.update(
        candidates=candidates, control_tier="noncritical_zero" if negative_edges[1] else "none"
    )
    if active_fallback:
        # Highest tierpartial remains fixed, even though inactivefallback provides map2.
        controls = [c for c in candidates if c["catalog_id"] == "base_control"]
        controls[0]["ticks"] = 3
        fallback = copy.deepcopy(controls[0])
        fallback.update(
            position=1,
            ticks=0,
            critical_predicates=["fallback"],
            candidate_map=[[[0, 0, 0], [2, 1]]],
            admitted_final_json="fallback-map2",
            active_tier_eligible=False,
            descriptor_sha256="a" * 64,
        )
        candidates.append(fallback)
        group["control_tier"] = "partial"
    return canonical(value)


@pytest.mark.parametrize(
    "edges", list(itertools.product(((1,), (2,), (1, 2), (2, 1), ()), repeat=2))
)
def test_independent_exhaustive_two_slot_feasibility(edges: tuple[tuple[int, ...], ...]) -> None:
    raw = graph_input(edges)
    expected = any(a != b for a in edges[0] for b in edges[1])
    result = solve_abstract(raw, packet_hash("input", raw))
    assert result.state == ("software_graph_feasible" if expected else "quota_infeasible")
    checked = check_abstract(
        raw,
        packet_hash("input", raw),
        tuple(p.raw for p in result.packets),
        tuple(p.ref for p in result.packets),
    )
    assert checked.state == result.state
    local = json.loads(result.packets[0].raw)
    if not expected:
        proof = local["groups"][0]["profiles"][0]
        hall = proof["hall"]
        assert len(hall["neighbor_sha256"]) < len(hall["slots"])


def test_no_tier_downgrade_and_exact_algebraic_zero_minimum() -> None:
    raw = graph_input(((1,), (1,)), active_fallback=True)
    result = solve_abstract(raw, packet_hash("input", raw))
    assert result.state == "quota_infeasible"
    raw, _, _ = files(CASES[2])
    value = json.loads(raw)
    value["quotas"][0]["algebraic_minimum"] = 5
    changed = canonical(value)
    assert solve_abstract(changed, packet_hash("input", changed)).state == "quota_infeasible"


@pytest.mark.parametrize("counter,cap", solver.COUNTER_LIMITS)
def test_exact_operation_bound_checked_before_increment(counter: str, cap: int) -> None:
    budget = solver._Budget()
    budget.counters[counter] = cap - 1
    budget.charge(counter)
    assert budget.counters[counter] == cap
    with pytest.raises(LimitReached):
        budget.charge(counter)
    assert budget.counters[counter] == cap


@pytest.mark.parametrize("fault", ["operation", "memory", "wall"])
def test_unavailable_retains_no_partial_selection(
    fault: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    raw, _, _ = files(CASES[0])
    pin = packet_hash("input", raw)

    def fail(*args: Any, **kwargs: Any) -> Any:
        if fault == "memory":
            raise MemoryError()
        if fault == "wall":
            raise LimitReached("wall_limit", "local_matching")
        raise LimitReached("operation_limit", "local_matching")

    monkeypatch.setattr(solver, "_local", fail)
    result = solve_abstract(raw, pin)
    assert result.state == "allocation_unavailable"
    assert result.failure is None and len(result.packets) == 1
    summary = json.loads(result.packets[0].raw)
    assert summary["selected_refs"] == [] and summary["counts"] is None
    assert summary["local_proof_sha256"] is None
    verified = check_abstract(
        raw, pin, tuple(p.raw for p in result.packets), tuple(p.ref for p in result.packets)
    )
    assert verified.state == "allocation_unavailable"


def test_streaming_output_exact_limit_and_aggregate(monkeypatch: pytest.MonkeyPatch) -> None:
    from cmt_rl.fixture_solver_contracts import LocalProof

    raw, packets, _ = files(CASES[2])
    obj = LocalProof.model_validate(owned(json.loads(packets[0])))
    budget = solver._Budget()
    monkeypatch.setattr(solver, "PROOF_BYTES", len(packets[0]))
    packet = solver._serialize(obj, "local", budget)
    assert packet.raw == packets[0] and budget.output_bytes == len(packets[0])
    with pytest.raises(LimitReached):
        solver._serialize(obj, "local", budget)
    assert budget.output_bytes == len(packets[0])
    result = solve_abstract(raw, packet_hash("input", raw))
    assert result.state == "allocation_unavailable" and result.failure is not None
    assert result.failure.reason == "byte_limit" and not result.packets


def test_no_reference_import_IO_or_global_RLIMIT() -> None:
    for name in ["fixture_solver.py", "fixture_solver_contracts.py"]:
        tree = ast.parse((ROOT / "src/cmt_rl" / name).read_text())
        imports = [n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)]
        imports += [a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names]
        assert not any(
            x
            and any(
                bad in x
                for bad in (
                    "reviews",
                    "reference",
                    "fixture_catalog",
                    "oracle",
                    "resource",
                    "torch",
                    "sqlite",
                    "http",
                )
            )
            for x in imports
        )
        assert not any(
            isinstance(n, ast.Call)
            and isinstance(n.func, ast.Name)
            and n.func.id in ("open", "eval", "exec")
            for n in ast.walk(tree)
        )


@pytest.mark.parametrize("missing_last", [False, True])
def test_four_negative_SW_Hall_chain_with_parallel_candidates(missing_last: bool) -> None:
    value = json.loads(graph_input(((1, 2), (1,))))
    group = value["groups"][0]
    group["family"] = "sw"
    quota = value["quotas"][0]
    quota.update(family="sw", panel_sw_25=1, panel_sw_50=1)
    template = group["candidates"][-1]
    for slot, labels, ticks in [
        ("panel_sw_25", (2, 3), 1),
        ("panel_sw_50", (3,) if missing_last else (3, 4), 2),
    ]:
        for pos, label in enumerate(labels):
            row = copy.deepcopy(template)
            row.update(
                catalog_id=slot,
                position=pos,
                ticks=ticks,
                candidate_map=[[[0, 0, 0], [label, 1]]],
                admitted_final_json=f"{slot}/{label}",
                descriptor_sha256=hashlib.sha256(f"{slot}/{pos}".encode()).hexdigest(),
            )
            group["candidates"].append(row)
    raw = canonical(value)
    pin = packet_hash("input", raw)
    result = solve_abstract(raw, pin)
    assert result.state == ("quota_infeasible" if missing_last else "software_graph_feasible")
    verified = check_abstract(
        raw, pin, tuple(p.raw for p in result.packets), tuple(p.ref for p in result.packets)
    )
    assert verified.state == result.state
    local = json.loads(result.packets[0].raw)
    profile = next(p for p in local["groups"][0]["profiles"] if p["profile"] == [1, 1, 0])
    if missing_last:
        assert profile["state"] == "infeasible"
        assert len(profile["hall"]["slots"]) == 4 and len(profile["hall"]["neighbor_sha256"]) == 3
    else:
        # Independent Cartesian witness enumeration, ranked directly from normative arrays.
        def H(domain: str, obj: Any) -> str:
            return hashlib.sha256(
                domain.encode()
                + b"\0"
                + json.dumps(
                    obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False
                ).encode()
            ).hexdigest()

        slots = ["exact", "equivalent", "critical", "base_control", "panel_sw_25", "panel_sw_50"]
        choices = [[c for c in group["candidates"] if c["catalog_id"] == s] for s in slots]
        feasible = []
        for assignment in itertools.product(*choices):
            if len({canonical(c["candidate_map"]) for c in assignment[2:]}) != 4:
                continue
            ranks = tuple(
                H(
                    "fixture-s2c-candidate-rank-v2",
                    [
                        value["protocol"],
                        value["plan_sha256"],
                        value["role"],
                        group["group_id"],
                        group["pool_sha256"],
                        c["catalog_id"],
                        c["position"],
                        c["descriptor_sha256"],
                        hashlib.sha256(c["admitted_final_json"].encode()).hexdigest(),
                        H("fixture-s2c-map-v2", c["candidate_map"]),
                    ],
                )
                for c in assignment
            )
            feasible.append((ranks, assignment))
        expected = min(feasible, key=lambda x: x[0])[1]
        assert [a["candidate_ref"]["position"] for a in profile["chosen_rows"]] == [
            c["position"] for c in expected
        ]


def test_three_family_factorization_and_shared_strings_are_context_local() -> None:
    value = json.loads(graph_input(((1, 2), (1,))))
    base = value["groups"][0]
    quota = value["quotas"][0]
    groups = []
    quotas = []
    for i, family in enumerate(("p1", "sw", "normal_order")):
        group = copy.deepcopy(base)
        group.update(family=family, group_id=f"g{i}", example_id=f"e{i}")
        group["public_problem_json"] = canonical({"problem_id": f"e{i}", "instance": i}).decode()
        groups.append(group)
        q = copy.deepcopy(quota)
        q["family"] = family
        quotas.append(q)
    value.update(groups=groups, quotas=quotas)
    raw = canonical(value)
    pin = packet_hash("input", raw)
    result = solve_abstract(raw, pin)
    assert result.state == "software_graph_feasible" and len(result.packets) == 5
    families = [json.loads(p.raw) for p in result.packets if p.kind == "family"]
    assert [p["state_shape"] for p in families] == [[11, 6], [6, 6, 6], [6]]
    summary = json.loads(result.packets[-1].raw)
    assert summary["counts"]["groups"] == 3 and summary["counts"]["unique_cases"] == 12
    assert (
        check_abstract(
            raw, pin, tuple(p.raw for p in result.packets), tuple(p.ref for p in result.packets)
        ).state
        == "software_graph_feasible"
    )


def test_all_source_approval_pins_match() -> None:
    approval = ROOT / "results/reviews/judge_fixture_s2c_implementation_approval.json"
    if not approval.exists():
        pytest.skip("Requires the archived S2c approval and its input records")
    gate = json.loads(approval.read_bytes())
    assert all(
        hashlib.sha256((ROOT / path).read_bytes()).hexdigest() == pin
        for path, pin in gate["input_sha256"].items()
    )


@pytest.mark.parametrize("counter", tuple(name for name, _ in solver.COUNTER_LIMITS))
def test_checker_operation_exhaustion_is_nonproof_unavailable(
    monkeypatch: pytest.MonkeyPatch, counter: str
) -> None:
    raw, packets, refs = files(CASES[-1])
    expected = packet_hash("input", raw)
    original_budget = solver._Budget

    def at_cap() -> solver._Budget:
        budget = original_budget()
        budget.counters[counter] = dict(solver.COUNTER_LIMITS)[counter]
        return budget

    monkeypatch.setattr(solver, "_Budget", at_cap)
    checked = check_abstract(raw, expected, packets, refs)
    assert checked.state == "allocation_unavailable"
    assert checked.packet_refs == () and checked.failure is None
    assert checked.operational_stop is not None
    assert checked.operational_stop.reason == "operation_limit"
    if counter == "candidate_rows_validated":
        assert checked.input_sha256 is None  # Full input validation did not finish.
        assert checked.operational_stop.stage == "input"
    else:
        assert checked.input_sha256 == expected
    assert not checked.execution.hard_CPU_or_AS_isolation_proven


def test_successful_checker_has_no_operational_stop() -> None:
    raw, packets, refs = files(CASES[-1])
    result = check_abstract(raw, packet_hash("input", raw), packets, refs)
    assert result.state == "software_graph_feasible"
    assert result.failure is None and result.operational_stop is None
