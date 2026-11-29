"""Abstract50-node graphs are not physics problems or acceptance feasibility evidence."""

import ast
import json
from collections import Counter
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from cmt_rl.acceptance_fixture_allocation import (
    PLAN_SHA256,
    AcceptanceFreeze,
    AcceptanceGraph,
    AllocationEvidence,
    Binding,
    CatalogInput,
    GraphGroup,
    allocate_graph,
    audit_catalogs,
    check_graph,
    compare_annotation,
    implementation_sha256,
    validate_eligibility,
)
from cmt_rl.acceptance_fixture_catalogs import _annotate, build_acceptance_catalogs
from cmt_rl.acceptance_fixture_contracts import AcceptanceCatalogRow
from cmt_rl.dataset_build import render_public
from cmt_rl.fixture_catalog_contracts import digest
from cmt_rl.fixture_solver_contracts import Candidate, Slot
from cmt_rl.independent_annotation import IndependentAnnotation, annotate
from cmt_verifier.contracts import Series
from cmt_verifier.p1_contracts import P1Problem, P1Reference
from tests.rlaif.test_acceptance_fixture_truth import software_input


def abstract_graph() -> AcceptanceGraph:
    groups = []
    for family, count in (("p1", 20), ("sw", 20), ("normal_order", 10)):
        for i in range(count):
            gid = f"abstract-{family}-{i:02}"
            rows: list[Candidate] = []
            specs: list[tuple[Slot, int, int, bool]] = [
                ("exact", 0, 4, False),
                ("equivalent", 0, 4, True),
                ("equivalent", 1, 4, False),
                ("critical", 0, 0, False),
                ("base_control", 0, 0, False),
            ]
            if family == "p1":
                specs.append(("panel_p1_75", 0, 3, False))
            if family == "sw":
                specs.extend((("panel_sw_25", 0, 1, False), ("panel_sw_50", 0, 2, False)))
            for slot, position, ticks, algebraic in specs:
                # Formal resources only: no Hamiltonian, problem or real reference exists.
                marker = {
                    "exact": 1,
                    "equivalent": 1,
                    "critical": -1,
                    "base_control": -2,
                    "panel_p1_75": -3,
                    "panel_sw_25": -4,
                    "panel_sw_50": -5,
                }[slot]
                rows.append(
                    Candidate(
                        catalog_id=slot,
                        position=position,
                        descriptor_sha256=digest(f"{slot}:{position}".encode()),
                        state="graded",
                        admitted_final_json=json.dumps(
                            {"abstract_node": gid, "edge": slot, "p": position}
                        ),
                        candidate_map=tuple(((o, 0, 0), (marker, 1)) for o in range(3)),
                        ticks=ticks,
                        critical_predicates=("abstract_critical",) if slot == "critical" else (),
                        algebraic=algebraic,
                        locally_eligible=True,
                        active_tier_eligible=True,
                        rejection=None,
                    )
                )
            groups.append(
                GraphGroup(
                    group_id=gid,
                    family=family,  # type: ignore[arg-type]
                    pool_sha256=digest(gid.encode()),
                    control_tier="noncritical_zero",
                    candidates=tuple(rows),
                )
            )
    return AcceptanceGraph(
        evidence_mode="abstract_software_test", context_sha256="3" * 64, groups=tuple(groups)
    )


@pytest.fixture(scope="module")
def graph() -> AcceptanceGraph:
    return abstract_graph()


@pytest.fixture(scope="module")
def proof(graph: AcceptanceGraph) -> AllocationEvidence:
    return allocate_graph(graph)


@pytest.fixture(scope="module")
def software_item(p1_examples: dict[str, tuple[P1Problem, Series]]) -> CatalogInput:
    p, coefficients = p1_examples["nonzero_cubic"]
    value = software_input(p, P1Reference(problem_digest=p.digest(), coefficients=coefficients))
    return CatalogInput(
        build=build_acceptance_catalogs(value), public_prompt=render_public(value.problem)
    )


def test_full_abstract_quotas_and_independent_checker(
    graph: AcceptanceGraph, proof: AllocationEvidence, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert proof.status == "math_feasible"
    assert len(proof.local) == 260 and len(proof.selected) == 220
    assert Counter(a.slot for _, a in proof.selected) == Counter(
        exact=50,
        equivalent=50,
        critical=50,
        base_control=50,
        panel_p1_75=10,
        panel_sw_25=5,
        panel_sw_50=5,
    )
    assert check_graph(graph, proof)
    assert allocate_graph(graph) == proof

    def forbidden(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("Checker must not call producer orchestration/DP")

    monkeypatch.setattr("cmt_rl.acceptance_fixture_allocation.allocate_graph", forbidden)
    monkeypatch.setattr("cmt_rl.acceptance_fixture_allocation._layer", forbidden)
    monkeypatch.setattr("cmt_rl.acceptance_fixture_allocation._choose", forbidden)
    assert check_graph(graph, proof)


def test_abstract_order_does_not_change_ranking(
    graph: AcceptanceGraph, proof: AllocationEvidence
) -> None:
    permuted = graph.model_copy(update={"groups": tuple(reversed(graph.groups))})
    other = allocate_graph(permuted)
    assert other.selected == proof.selected and other.local == proof.local
    assert other.graph_sha256 != proof.graph_sha256  # Exact input order is still bound as evidence.


@pytest.mark.parametrize("field", ["forward", "selection", "profiles", "graph"])
def test_checker_rejects_tampering(
    graph: AcceptanceGraph, proof: AllocationEvidence, field: str
) -> None:
    if field == "forward":
        first = proof.families[0]
        layers = (*first.forward[:-1], bytes(len(first.forward[-1])))
        changed = first.model_copy(update={"forward": layers})
        bad = proof.model_copy(update={"families": (changed, *proof.families[1:])})
    elif field == "selection":
        bad = proof.model_copy(update={"selected": proof.selected[:-1]})
    elif field == "profiles":
        bad = proof.model_copy(update={"local": proof.local[:-1]})
    else:
        bad = proof.model_copy(update={"graph_sha256": "0" * 64})
    if field == "graph":
        assert not check_graph(graph, bad)
    else:
        with pytest.raises(ValueError):
            check_graph(graph, bad)


def test_hall_and_algebraic_shortfalls_remain_infeasible(graph: AcceptanceGraph) -> None:
    first = graph.groups[0]
    no_critical = first.model_copy(
        update={"candidates": tuple(c for c in first.candidates if c.catalog_id != "critical")}
    )
    deficient = graph.model_copy(update={"groups": (no_critical, *graph.groups[1:])})
    p = allocate_graph(deficient)
    assert p.status == "infeasible" and not p.selected and check_graph(deficient, p)
    assert any(w.hall for w in p.local)
    groups = tuple(
        g.model_copy(update={"candidates": tuple(c for c in g.candidates if not c.algebraic)})
        for g in graph.groups
    )
    deficient = graph.model_copy(update={"groups": groups})
    p = allocate_graph(deficient)
    assert p.status == "infeasible" and check_graph(deficient, p)


def test_control_score_one_is_not_a_negative(graph: AcceptanceGraph) -> None:
    first = graph.groups[0]
    rows = tuple(
        c.model_copy(update={"ticks": 4}) if c.catalog_id == "base_control" else c
        for c in first.candidates
    )
    changed = first.model_copy(update={"candidates": rows})
    with pytest.raises(ValueError, match="must be negative"):
        allocate_graph(graph.model_copy(update={"groups": (changed, *graph.groups[1:])}))


def test_every_constructed_rejected_and_inactive_row_audited(software_item: CatalogInput) -> None:
    result = audit_catalogs(software_item)
    assert result.status == "agreed"
    constructed = sum(
        bool(r.construction and r.construction.raw is not None)
        for c in software_item.build.catalogs
        for r in c.records
    )
    assert result.checked_rows == constructed == len(result.annotations)
    assert any(r.rejection for c in software_item.build.catalogs for r in c.records)
    assert all(
        a.truth == software_item.build.source_input.values() for _, _, a in result.annotations
    )


def test_format_rejected_explicit_R1_state_and_reason_mapping(software_item: CatalogInput) -> None:
    value = software_item.build.source_input
    original = software_item.build.catalogs[2].records[0]
    assert original.construction is not None
    raw = b"{"
    proposal = original.construction.model_copy(update={"raw": raw})
    row = AcceptanceCatalogRow(
        descriptor=original.descriptor,
        construction=proposal,
        admission_state="format_rejected",
        annotation=_annotate(value, raw),
        rejection="format_rejected",
    )
    result = compare_annotation(value, row)
    assert result.state == "format_invalid" and result.reasons == ("json",)
    wrong = row.model_copy(
        update={
            "annotation": row.annotation.model_copy(  # type: ignore[union-attr]
                update={"reasons": ("bounds",)}
            )
        }
    )
    with pytest.raises(ValueError, match="reason mismatch"):
        compare_annotation(value, wrong)


@pytest.mark.parametrize("mode", ["mismatch", "unavailable", "truth_mismatch"])
def test_R1_failure_blocks_instead_of_dropping(
    software_item: CatalogInput, monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    def altered(*args: Any, **kwargs: Any) -> IndependentAnnotation:
        result = annotate(*args, **kwargs)
        return (
            replace(
                result,
                state="unavailable",
                reason="off_block_residual" if mode == "unavailable" else "supplied_truth_mismatch",
            )
            if mode in ("unavailable", "truth_mismatch")
            else replace(result, ticks=0)
        )

    monkeypatch.setattr("cmt_rl.acceptance_fixture_allocation.annotate", altered)
    result = audit_catalogs(software_item)
    assert result.status == ("unavailable" if mode == "unavailable" else "disagreement")
    assert result.checked_rows == 0


def test_returned_unavailable_rebuild_is_not_validation_success(
    software_item: CatalogInput, monkeypatch: pytest.MonkeyPatch
) -> None:
    from cmt_rl.acceptance_fixture_catalogs import build_acceptance_catalogs

    with monkeypatch.context() as patch:

        def timeout(raw: bytes) -> bytes:
            raise TimeoutError

        patch.setattr("cmt_rl.acceptance_fixture_truth._exchange", timeout)
        unavailable = build_acceptance_catalogs(software_item.build.source_input)
    monkeypatch.setattr(
        "cmt_rl.acceptance_fixture_allocation.validate_acceptance_catalogs",
        lambda *args: unavailable,
    )
    result = audit_catalogs(software_item)
    assert result.status == "unavailable" and result.checked_rows == 0


def metadata_freeze() -> tuple[bytes, bytes, AcceptanceFreeze]:
    # Official ID metadata only. No public/private row file is opened.
    root = Path(__file__).resolve().parents[2]
    inventory = (root / "data/manifests/judge_role_inventory_v1.json").read_bytes()
    from cmt_rl.acceptance_fixture_allocation import DEPENDENCIES, PLAN_FILE_SHA256
    from cmt_rl.fixture_plan import dump_plan, load_inventory, plan_from_inventory
    from cmt_rl.fixture_plan_contracts import REVIEW_PINS, PlannerSourceClaim

    snapshot = load_inventory(inventory, expected_file_sha256=REVIEW_PINS["inventory_file_sha256"])
    sources = PlannerSourceClaim(
        version="fixture-metadata-planner-source-v1",
        attestation="caller_provided_provenance_not_authorization",
        fixture_plan_contracts_sha256=DEPENDENCIES["cmt_rl/fixture_plan_contracts.py"],
        fixture_plan_sha256=DEPENDENCIES["cmt_rl/fixture_plan.py"],
    )
    plan = plan_from_inventory(snapshot, planner_sources=sources)
    plan_raw = dump_plan(plan, snapshot, expected_planner_sources=sources)
    assert plan.plan_sha256 == PLAN_SHA256 and digest(plan_raw) == PLAN_FILE_SHA256
    rows = json.loads(plan_raw)["body"]["roles"]["judge_acceptance"]["groups"]
    freeze = AcceptanceFreeze(
        content_sha256="bd58dc2e2a271e0c793062cd0f585700eeed3032a3b7f7b24ec6ebe4f89cd7ab",
        plan_sha256=PLAN_SHA256,
        implementation_sha256=implementation_sha256(),
        # Placeholder bindings are for negative tests only, never an actual-run freeze.
        bindings=tuple(Binding(example_id=r["example_id"], binding_sha256="0" * 64) for r in rows),
    )
    return inventory, plan_raw, freeze


def test_negative_real_eligibility_and_canonical_binding_order(software_item: CatalogInput) -> None:
    inventory, plan, freeze = metadata_freeze()
    with pytest.raises(ValueError, match="Exact50"):
        validate_eligibility(inventory, plan, freeze, (software_item,))
    reversed_freeze = freeze.model_copy(update={"bindings": tuple(reversed(freeze.bindings))})
    with pytest.raises(ValueError, match="canonical metadata order"):
        validate_eligibility(inventory, plan, reversed_freeze, (software_item,))
    wrong = freeze.model_copy(update={"plan_sha256": "0" * 64})
    with pytest.raises(ValueError, match="freeze mismatch"):
        validate_eligibility(inventory, plan, wrong, ())


def test_no_closed_Input_or_old_raw_solver_imports() -> None:
    root = Path(__file__).resolve().parents[2] / "src/cmt_rl"
    forbidden = {
        "Input",
        "SoftwareBinding",
        "VerifiedTruth",
        "solve_abstract",
        "check_abstract",
        "prepare_software_graph",
        "model_construct",
        "cast",
    }
    for name in ("acceptance_fixture_allocation.py", "acceptance_fixture_export.py"):
        tree = ast.parse((root / name).read_text())
        names = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
        names |= {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
        assert not names.intersection(forbidden)


def test_bounded_math_unavailable_never_infeasible_or_selected(
    graph: AcceptanceGraph, monkeypatch: pytest.MonkeyPatch
) -> None:
    from cmt_rl.fixture_solver_contracts import LimitReached

    def exhausted(*args: Any, **kwargs: Any) -> Any:
        raise LimitReached("operation_limit", "local_matching")

    monkeypatch.setattr("cmt_rl.acceptance_fixture_allocation._match", exhausted)
    proof = allocate_graph(graph)
    assert proof.status == "unavailable" and not proof.selected
    assert not check_graph(graph, proof)


def test_forged_supplied_catalog_labels_rejected_before_R1(
    software_item: CatalogInput, monkeypatch: pytest.MonkeyPatch
) -> None:
    build = software_item.build
    catalog = build.catalogs[2]
    position = next(i for i, r in enumerate(catalog.records) if r.annotation is not None)
    row = catalog.records[position]
    assert row.annotation is not None
    changed = row.model_copy(
        update={"annotation": row.annotation.model_copy(update={"reasons": ("forged",)})}
    )
    rows = (*catalog.records[:position], changed, *catalog.records[position + 1 :])
    pool = catalog.model_copy(update={"records": rows})
    forged = build.model_copy(update={"catalogs": (*build.catalogs[:2], pool, *build.catalogs[3:])})

    def forbidden(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("Forged product records must fail before independent comparison")

    monkeypatch.setattr("cmt_rl.acceptance_fixture_allocation.annotate", forbidden)
    with pytest.raises(ValueError, match="evidence mismatch"):
        audit_catalogs(software_item.model_copy(update={"build": forged}))


@pytest.mark.parametrize("shortfall", ["panel", "distinctness"])
def test_panel_shortfall_and_negative_map_conflict_have_checked_proofs(
    graph: AcceptanceGraph, shortfall: str
) -> None:
    groups = list(graph.groups)
    if shortfall == "panel":
        # Only9 eligible P1 panel groups: all50 base groups remain present.
        for i in range(9, 20):
            g = groups[i]
            groups[i] = g.model_copy(
                update={
                    "candidates": tuple(c for c in g.candidates if c.catalog_id != "panel_p1_75")
                }
            )
    else:
        g = groups[0]
        critical = next(c for c in g.candidates if c.catalog_id == "critical")
        groups[0] = g.model_copy(
            update={
                "candidates": tuple(
                    c.model_copy(update={"candidate_map": critical.candidate_map})
                    if c.catalog_id == "base_control"
                    else c
                    for c in g.candidates
                )
            }
        )
    changed = graph.model_copy(update={"groups": tuple(groups)})
    proof = allocate_graph(changed)
    assert proof.status == "infeasible" and not proof.selected
    assert proof.reason == "family_quota_unreachable" and check_graph(changed, proof)


def test_normalized_source_mirror_with_explicit_whitelist() -> None:
    import re

    root = Path(__file__).resolve().parents[2]
    # Reviewed substitution table from the advisor's tool, tracked inline for clean checkouts.
    table = [
        (r"judge_rubric_tuning", "judge_acceptance"),
        (r"tuning_candidate", "acceptance_candidate"),
        (r"\btuning-", "acceptance-"),
        (r"tuning_fixture_", "acceptance_fixture_"),
        (r"_tuning_fixture_", "_acceptance_fixture_"),
        (r"\bTuning", "Acceptance"),
        (r"\btuning\b", "acceptance"),
        (r"_tuning_", "_acceptance_"),
        (r"\btuning_", "acceptance_"),
    ]
    contract_defs = {
        "ReferenceCheck",
        "AcceptanceAnnotation",
        "AcceptanceCatalogRow",
        "AcceptanceCatalog",
        "admission_rejection",
        "catalogs_for_family",
    }
    allocation_defs = {
        "Binding",
        "GraphGroup",
        "LocalWitness",
        "FamilyWitness",
        "AllocationEvidence",
    }
    extra_imports = {
        ("cmt_rl.tuning_fixture_contracts", "ReferenceCheck", "ReferenceCheck"),
        ("cmt_rl.tuning_fixture_contracts", "TuningAnnotation", "AcceptanceAnnotation"),
        ("cmt_rl.tuning_fixture_contracts", "TuningCatalogRow", "AcceptanceCatalogRow"),
        ("cmt_rl.tuning_fixture_contracts", "TuningCatalog", "AcceptanceCatalog"),
        ("cmt_rl.tuning_fixture_contracts", "admission_rejection", "admission_rejection"),
        ("cmt_rl.tuning_fixture_contracts", "catalogs_for_family", "catalogs_for_family"),
        *(("cmt_rl.tuning_fixture_allocation", n, n) for n in allocation_defs),
    }

    def imports(tree: ast.Module) -> set[tuple[str, str, str | None]]:
        return {
            (n.module or "", a.name, a.asname)
            for n in tree.body
            if isinstance(n, ast.ImportFrom)
            for a in n.names
        } | {
            ("", a.name, a.asname) for n in tree.body if isinstance(n, ast.Import) for a in n.names
        }

    for suffix in ("contracts", "truth", "catalogs", "allocation", "export", "child"):
        old_name = (
            "_tuning_fixture_truth_entry.py"
            if suffix == "child"
            else "tuning_fixture_" + suffix + ".py"
        )
        new_name = (
            "_acceptance_fixture_truth_entry.py"
            if suffix == "child"
            else "acceptance_fixture_" + suffix + ".py"
        )
        text = (root / "src/cmt_rl" / old_name).read_text()
        for pat, replacement in table:
            text = re.sub(pat, replacement, text)
        expected = ast.parse(text)
        actual = ast.parse((root / "src/cmt_rl" / new_name).read_text())
        assert imports(actual) <= imports(expected) | extra_imports
        skip_defs = (
            contract_defs
            if suffix == "contracts"
            else allocation_defs
            if suffix == "allocation"
            else set()
        )

        def trim(tree: ast.Module, skipped: set[str]) -> ast.Module:
            tree.body = [
                n
                for n in tree.body
                if not isinstance(n, (ast.Import, ast.ImportFrom))
                and not (isinstance(n, (ast.ClassDef, ast.FunctionDef)) and n.name in skipped)
                and not (
                    isinstance(n, ast.AnnAssign)
                    and isinstance(n.target, ast.Name)
                    and n.target.id in ("REUSED_SOURCE_SHA256", "DEPENDENCIES")
                )
                and not (
                    isinstance(n, ast.Assign)
                    and any(isinstance(t, ast.Name) and t.id == "__all__" for t in n.targets)
                )
            ]
            return tree

        expected, actual = trim(expected, skip_defs), trim(actual, skip_defs)
        if suffix == "export":
            actual.body = [
                n
                for n in actual.body
                if not (isinstance(n, ast.FunctionDef) and n.name == "release_summary")
            ]
            bundle = next(
                n
                for n in expected.body
                if isinstance(n, ast.ClassDef) and n.name == "PayloadBundle"
            )
            bundle.body.append(ast.parse("release_summary_json: bytes").body[0])
            function = next(
                n
                for n in expected.body
                if isinstance(n, ast.FunctionDef) and n.name == "prepare_acceptance_export"
            )
            # Only approved export delta: summary of the four sealed files, no circular hash.
            function.body = (
                function.body[:-1]
                + ast.parse("""
manifest_bytes = canonical(manifest)
summary_bytes = canonical(release_summary(audits, private_rows, coverage, {
    "manifest.json": manifest_bytes, "public_payloads.jsonl": public_bytes,
    "private_annotations.jsonl": private_bytes, "payload_schedule.json": schedule_bytes,
}))
return PayloadBundle("pending_frozen_judge_spec", public_bytes, private_bytes,
                     schedule_bytes, manifest_bytes, summary_bytes)
""").body
            )
        assert ast.dump(actual, include_attributes=False) == ast.dump(
            expected, include_attributes=False
        ), suffix


def test_acceptance_and_tuning_envelopes_reject_each_other(software_item: CatalogInput) -> None:
    from pydantic import ValidationError

    from cmt_rl.acceptance_fixture_contracts import AcceptanceReferenceInput
    from cmt_rl.tuning_fixture_contracts import TuningReferenceInput
    from tests.rlaif.test_tuning_fixture_truth import software_input as tuning_software_input

    value = software_item.build.source_input
    for update in ({"role": "judge_rubric_tuning"}, {"input_evidence": "tuning_candidate"}):
        with pytest.raises(ValidationError):
            AcceptanceReferenceInput.model_validate(value.model_copy(update=update))
    with pytest.raises(ValidationError):
        TuningReferenceInput.model_validate(value)
    with pytest.raises(ValidationError):
        TuningReferenceInput.model_validate(value.model_dump())
    tuning_value = tuning_software_input(value.problem, value.reference)
    with pytest.raises(ValidationError):
        AcceptanceReferenceInput.model_validate(tuning_value)
    with pytest.raises(ValidationError):
        AcceptanceReferenceInput.model_validate(tuning_value.model_dump())


@pytest.mark.parametrize("scenario", ["feasible", "algebraic", "panel", "distinctness", "control4"])
def test_differential_math_with_identical_injected_rank_context(
    monkeypatch: pytest.MonkeyPatch,
    scenario: str,
) -> None:
    from cmt_rl import acceptance_fixture_allocation as accept
    from cmt_rl import tuning_fixture_allocation as tune
    from cmt_rl.fixture_catalog_contracts import domain_hash as original_hash
    from tests.rlaif.test_tuning_fixture_allocation import abstract_graph as tuning_graph

    g = tuning_graph()
    groups = list(g.groups)
    if scenario == "algebraic":
        groups = [
            node.model_copy(
                update={"candidates": tuple(c for c in node.candidates if not c.algebraic)}
            )
            for node in groups
        ]
    elif scenario == "panel":
        groups = [
            node.model_copy(
                update={
                    "candidates": tuple(c for c in node.candidates if c.catalog_id != "panel_p1_75")
                }
            )
            if i in range(9, 20)
            else node
            for i, node in enumerate(groups)
        ]
    elif scenario in ("distinctness", "control4"):
        critical = next(c for c in groups[0].candidates if c.catalog_id == "critical")
        update = (
            {"candidate_map": critical.candidate_map}
            if scenario == "distinctness"
            else {"ticks": 4}
        )
        groups[0] = groups[0].model_copy(
            update={
                "candidates": tuple(
                    c.model_copy(update=update) if c.catalog_id == "base_control" else c
                    for c in groups[0].candidates
                )
            }
        )
    g = g.model_copy(update={"groups": tuple(groups)})
    a = accept.AcceptanceGraph(
        evidence_mode="abstract_software_test", context_sha256=g.context_sha256, groups=g.groups
    )

    # Both envelopes keep their real role literal. Only the test hash primitive is
    # injected to give the mathematics byte-identical rankings for comparison.
    def normalize(value: Any) -> Any:
        if value == "judge_acceptance":
            return "judge_rubric_tuning"
        if isinstance(value, dict):
            return {k: normalize(v) for k, v in value.items()}
        if isinstance(value, (tuple, list)):
            return [normalize(v) for v in value]
        return value

    def same_rank(domain: str, value: Any) -> str:
        return original_hash(domain.replace("acceptance-", "tuning-"), normalize(value))

    monkeypatch.setattr(accept, "domain_hash", same_rank)
    if scenario == "control4":
        with pytest.raises(ValueError, match="must be negative"):
            tune.allocate_graph(g)
        with pytest.raises(ValueError, match="must be negative"):
            accept.allocate_graph(a)
        return
    left, right = tune.allocate_graph(g), accept.allocate_graph(a)
    assert left == right and accept.check_graph(a, right) and tune.check_graph(g, left)
    if scenario == "feasible":
        family = right.families[0]
        choice = family.chosen[0].model_copy(update={"option_rank_sha256": "0" * 64})
        bad_family = family.model_copy(update={"chosen": (choice, *family.chosen[1:])})
        mutations = [
            right.model_copy(update={"selected": tuple(reversed(right.selected))}),
            right.model_copy(update={"families": (bad_family, *right.families[1:])}),
            right.model_copy(
                update={
                    "families": (
                        family.model_copy(
                            update={
                                "forward": (*family.forward[:-1], bytes(len(family.forward[-1])))
                            }
                        ),
                        *right.families[1:],
                    )
                }
            ),
            right.model_copy(update={"status": "infeasible", "selected": ()}),
            right.model_copy(update={"local": right.local[:-1]}),
        ]
        for bad in mutations:
            with pytest.raises(ValueError):
                accept.check_graph(a, bad)
            with pytest.raises(ValueError):
                tune.check_graph(g, bad)
    with monkeypatch.context() as patch:
        patch.setattr(accept, "domain_hash", original_hash)
        own = accept.allocate_graph(a)
        assert own.status == left.status and own.graph_sha256 != left.graph_sha256
        assert Counter(x.slot for _, x in own.selected) == Counter(x.slot for _, x in left.selected)


def test_role_domains_graphs_and_metadata_are_separate() -> None:
    from pydantic import ValidationError

    from cmt_rl import tuning_fixture_allocation as tune

    graph = abstract_graph()
    old = tune.TuningGraph(
        evidence_mode="abstract_software_test",
        context_sha256=graph.context_sha256,
        groups=graph.groups,
    )
    with pytest.raises(ValidationError):
        AcceptanceGraph.model_validate(old.model_dump())
    with pytest.raises(ValidationError):
        tune.TuningGraph.model_validate(graph.model_dump())
    with pytest.raises(ValidationError):
        AcceptanceGraph.model_validate(
            graph.model_copy(update={"evidence_mode": "tuning_candidate"})
        )
    inventory, plan_raw, freeze = metadata_freeze()
    other = json.loads(plan_raw)["body"]["roles"]["judge_rubric_tuning"]["groups"]
    wrong_bindings = tuple(
        Binding(example_id=r["example_id"], binding_sha256="0" * 64) for r in other
    )
    with pytest.raises(ValueError, match="canonical metadata order"):
        validate_eligibility(
            inventory, plan_raw, freeze.model_copy(update={"bindings": wrong_bindings}), ()
        )
    root = Path(__file__).resolve().parents[2] / "src/cmt_rl"
    domains: dict[str, set[str]] = {}
    for prefix in ("tuning", "acceptance"):
        found: set[str] = set()
        for suffix in ("contracts", "allocation", "export"):
            tree = ast.parse((root / (prefix + "_fixture_" + suffix + ".py")).read_text())
            found.update(
                n.args[0].value
                for n in ast.walk(tree)
                if isinstance(n, ast.Call)
                and getattr(n.func, "id", None) == "domain_hash"
                and n.args
                and isinstance(n.args[0], ast.Constant)
                and isinstance(n.args[0].value, str)
                and n.args[0].value.startswith(prefix + "-")
            )
        domains[prefix] = found
    assert domains["tuning"] and not domains["tuning"].intersection(domains["acceptance"])
    assert {s.replace("tuning-", "acceptance-", 1) for s in domains["tuning"]} == domains[
        "acceptance"
    ]
