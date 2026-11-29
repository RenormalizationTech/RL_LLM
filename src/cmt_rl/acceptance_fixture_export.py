"""Payload-only export bytes with private annotations separate; never transport/I/O."""

from collections import Counter
from dataclasses import dataclass
from typing import Any

from cmt_rl.acceptance_fixture_allocation import (
    AcceptanceFreeze,
    AllocationEvidence,
    CatalogInput,
    GroupAudit,
    check_graph,
    prepare_graph,
    verify_dependencies,
)
from cmt_rl.dataset_build import render_public
from cmt_rl.dataset_keys import family_of
from cmt_rl.fixture_catalog_contracts import canonical, digest, domain_hash
from cmt_rl.fixture_solver_contracts import Assignment


@dataclass(frozen=True)
class PayloadBundle:
    """Named file contents only. Caller needs its separate grant before writing rows."""

    status: str
    public_payloads_jsonl: bytes
    private_annotations_jsonl: bytes
    payload_schedule_json: bytes
    manifest_json: bytes
    release_summary_json: bytes


def encode_export_case(
    item: CatalogInput, audit: GroupAudit, assignment: Assignment
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Project one freshly audited software/acceptance case; no role readiness is granted."""
    if audit.status != "agreed" or item.build != audit.build:
        raise ValueError("Case export requires agreement on the identical original build")
    build = audit.build
    source = build.source_input
    if item.public_prompt != render_public(source.problem):
        raise ValueError("Original public prompt mismatch")
    catalog = next(c for c in build.catalogs if c.catalog_id == assignment.slot)
    if assignment.candidate_ref.catalog_id != assignment.slot:
        raise ValueError("Cross-slot candidate reference")
    row = catalog.records[assignment.candidate_ref.position]
    proposal, annotation = row.construction, row.annotation
    if (
        not row.locally_eligible
        or not row.active_tier_eligible
        or proposal is None
        or proposal.raw is None
        or annotation is None
        or annotation.state != "graded"
    ):
        raise ValueError("Only original active graded candidates can be projected")
    independent = next(
        r
        for cid, position, r in audit.annotations
        if cid == catalog.catalog_id and position == row.descriptor.position
    )
    if independent.state != "graded":
        raise ValueError("Missing independent graded comparison")
    # Preserve the original nominated bytes, including JSON layout/outer whitespace.
    payload = {
        "public_prompt": item.public_prompt,
        "final_json": proposal.raw.decode("utf-8"),
    }
    case_id = domain_hash(
        "acceptance-opaque-case-id-v1",
        [
            source.role,
            source.example_id,
            source.binding_sha256,
            assignment.slot,
            row.descriptor.position,
        ],
    )
    payload_sha = domain_hash("acceptance-public-payload-v1", payload)
    public = {"case_id": case_id, "payload_sha256": payload_sha, "payload": payload}
    trace = annotation.trace
    assert trace is not None
    masks = (set(trace.mandatory), set(trace.secondary), set(trace.essential), set(trace.zero))
    names = ("mandatory", "secondary", "essential", "required_zero")
    changed_classes = {
        name
        for name, mask in zip(names, masks, strict=True)
        if mask.intersection(proposal.changed_keys)
    }
    component_class: str | None = (
        next(iter(changed_classes))
        if len(changed_classes) == 1
        else ("mixed" if changed_classes else "unspecified")
    )
    if not annotation.critical_predicates:
        component_class = None
    elif row.descriptor.operation == "alternative":
        component_class = "alternative"
    private = {
        "case_id": case_id,
        "payload_sha256": payload_sha,
        "role": source.role,
        "family": family_of(source.problem),
        "calibration_slot": "control"
        if assignment.slot == "base_control"
        else ("panel" if assignment.slot.startswith("panel_") else assignment.slot),
        "equivalence_subtype": (
            "algebraic" if row.descriptor.admission_gate.algebraic else "serialization"
        )
        if assignment.slot == "equivalent"
        else None,
        "control_tier": next(
            c.control_tier_summary.active_tier
            for c in build.catalogs
            if c.catalog_id == "base_control"
        )
        if assignment.slot == "base_control"
        else None,
        "input_evidence": source.input_evidence,
        "group_id": source.leakage_group_id,
        "example_id": source.example_id,
        "binding_sha256": source.binding_sha256,
        "slot": assignment.slot,
        "descriptor_position": row.descriptor.position,
        "expected_ticks": annotation.ticks,
        "critical": bool(annotation.critical_predicates),
        "altered_component_class": component_class,
        "constructor_annotation": annotation.model_dump(mode="json"),
        "independent_annotation": independent.to_json(),
        "source_input_sha256": build.input_sha256,
        "catalog_inventory_sha256": domain_hash(
            "acceptance-private-inventory-v1", build.model_dump(mode="json")
        ),
    }
    return public, private


def _jsonl(rows: list[dict[str, Any]]) -> bytes:
    return b"".join(canonical(r) + b"\n" for r in rows)


def public_case_order(plan_sha256: str, case_id: str) -> tuple[str, str]:
    return (
        domain_hash("acceptance-public-case-order-v1", [plan_sha256, "judge_acceptance", case_id]),
        case_id,
    )


def payload_schedule(
    plan_sha256: str, public: list[dict[str, Any]], private: list[dict[str, Any]], repeats: set[str]
) -> list[dict[str, Any]]:
    """Payload identities only; originals first, then hash-permuted identical-payload repeats."""
    if len(public) != 220 or len({r["case_id"] for r in public}) != 220:
        raise ValueError("220 unique original payloads required")
    by_case = {r["case_id"]: r for r in public}
    repeat_ids = [
        r["case_id"]
        for r in private
        if r["group_id"] in repeats
        and r["slot"] in ("exact", "equivalent", "critical", "base_control")
    ]
    repeat_ids.sort(
        key=lambda cid: (
            domain_hash("acceptance-repeat-order-v1", [plan_sha256, "judge_acceptance", cid]),
            cid,
        )
    )
    if len(repeat_ids) != 40 or len(set(repeat_ids)) != 40:
        raise ValueError("Frozen40 repeat cases required")
    return [
        {"case_id": r["case_id"], "replicate_index": 0, "payload_sha256": r["payload_sha256"]}
        for r in sorted(public, key=lambda r: public_case_order(plan_sha256, r["case_id"]))
    ] + [
        {"case_id": cid, "replicate_index": 1, "payload_sha256": by_case[cid]["payload_sha256"]}
        for cid in repeat_ids
    ]


def coverage_report(
    audits: tuple[GroupAudit, ...], selected: list[dict[str, Any]]
) -> dict[str, Any]:
    """Private descriptive coverage, including rejected/inactive attempts; no new gates."""
    report = {}
    for family in ("p1", "sw", "normal_order"):
        groups = [a for a in audits if family_of(a.build.source_input.problem) == family]
        if any(a.status != "agreed" for a in groups):
            raise ValueError("Coverage requires independent agreement")
        reachable: Counter[str] = Counter()
        zero_core = []
        control_tiers: Counter[str] = Counter()
        counts: Counter[str] = Counter()
        for audit in groups:
            build = audit.build
            exact = build.catalogs[0].records[0].annotation
            assert exact is not None and exact.trace is not None
            reachable[",".join(str(t) for t in exact.reachable_ticks)] += 1
            if exact.trace.independent_essential_count == 0:
                zero_core.append(build.source_input.leakage_group_id)
            control_tiers.update(
                c.control_tier_summary.active_tier
                for c in build.catalogs
                if c.catalog_id == "base_control"
            )
            for catalog in build.catalogs:
                for row in catalog.records:
                    counts["attempted"] += row.construction is not None
                    counts["constructed"] += bool(
                        row.construction and row.construction.raw is not None
                    )
                    counts["graded"] += row.admission_state == "graded"
                    counts["format_rejected"] += row.admission_state == "format_rejected"
        equivalents = Counter(
            r["equivalence_subtype"]
            for r in selected
            if r["family"] == family and r["slot"] == "equivalent"
        )
        report[family] = {
            "groups": len(groups),
            "reachable_tick_masks": dict(reachable),
            "zero_core_groups": sorted(zero_core),
            "active_control_tiers": dict(control_tiers),
            "critical_fallback_groups": control_tiers["critical_fallback"],
            "selected_critical_fallback_controls": sum(
                r["family"] == family
                and r["slot"] == "base_control"
                and r["control_tier"] == "critical_fallback"
                for r in selected
            ),
            "selected_algebraic_equivalents": equivalents["algebraic"],
            "selected_serialization_equivalents": equivalents["serialization"],
            "attempt_counts": dict(counts),
        }
    return {"status": "private_descriptive_coverage", "families": report}


def release_summary(
    audits: tuple[GroupAudit, ...],
    selected: list[dict[str, Any]],
    coverage: dict[str, Any],
    sealed_files: dict[str, bytes],
) -> dict[str, Any]:
    """Exact custodian SUMMARY_SCHEMA pre-audit aggregates; no IDs/content released."""
    families = ("p1", "sw", "normal_order")
    slot_quota = (
        "exact",
        "equivalent",
        "critical",
        "base_control",
        "panel_p1_75",
        "panel_sw_25",
        "panel_sw_50",
    )
    masks = ("0,4", "0,3,4", "0,2,3,4", "0,2,4", "0,1,2,4", "0,1,2,3,4")
    if set(sealed_files) != {
        "manifest.json",
        "public_payloads.jsonl",
        "private_annotations.jsonl",
        "payload_schedule.json",
    }:
        raise ValueError("Release file hash allowlist mismatch")
    if any(a.status != "agreed" for a in audits):
        raise ValueError("Successful release requires all independent audits agreed")
    reference_states: Counter[str] = Counter(a.build.reference_check.state for a in audits)
    group_families: Counter[str] = Counter(family_of(a.build.source_input.problem) for a in audits)
    catalogs = Counter(c.state for a in audits for c in a.build.catalogs)
    positions = sum(len(c.records) for a in audits for c in a.build.catalogs)
    counts: Counter[str] = Counter()
    for a in audits:
        for c in a.build.catalogs:
            for r in c.records:
                counts["constructed"] += bool(r.construction and r.construction.raw is not None)
                counts["graded"] += r.admission_state == "graded"
                counts["format_rejected"] += r.admission_state == "format_rejected"
    slots = Counter(r["slot"] for r in selected)
    panel_slots = ("panel_p1_75", "panel_sw_25", "panel_sw_50")
    base = [r for r in selected if r["slot"] in slot_quota[:4]]
    return {
        "schema_version": 1,
        "kind": "fixture_release_summary_v1",
        "role": "judge_acceptance",
        "terminal_status": "complete",
        "export_status": "pending_frozen_judge_spec",
        "groups": len(audits),
        "families": {f: group_families[f] for f in families},
        "reference_states": {
            k: reference_states[k] for k in ("certified", "rejected", "unavailable")
        },
        "catalogs": {
            "complete": catalogs["complete"],
            "unavailable": catalogs["unavailable"],
            "positions": positions,
            **{k: counts[k] for k in ("constructed", "graded", "format_rejected")},
        },
        "r1": {
            "checked": sum(a.checked_rows for a in audits),
            "agreed": sum(a.checked_rows for a in audits),
            "disagreed": 0,
        },
        "selection": {
            "unique_cases": len(selected),
            "repeats": 40,
            "slot_counts": {k: slots[k] for k in slot_quota},
            "binary_correct": sum(r["expected_ticks"] == 4 for r in base),
            "binary_incorrect": sum(r["expected_ticks"] != 4 for r in base),
            "algebraic_equivalents": {
                f: sum(
                    r["family"] == f and r["equivalence_subtype"] == "algebraic" for r in selected
                )
                for f in families
            },
            "serialization_equivalents": {
                f: sum(
                    r["family"] == f and r["equivalence_subtype"] == "serialization"
                    for r in selected
                )
                for f in families
            },
            "control_tiers": {
                f: {
                    t: sum(
                        r["family"] == f and r["slot"] == "base_control" and r["control_tier"] == t
                        for r in selected
                    )
                    for t in ("partial", "noncritical_zero", "critical_fallback")
                }
                for f in families
            },
            "panel_groups": {
                k: len({r["group_id"] for r in selected if r["slot"] == k}) for k in panel_slots
            },
        },
        "coverage": {
            "reachable_masks": {
                f: {m: coverage["families"][f]["reachable_tick_masks"].get(m, 0) for m in masks}
                for f in families
            },
            "zero_core_groups": {
                f: len(coverage["families"][f]["zero_core_groups"]) for f in families
            },
        },
        "sealed_file_sha256": {name: digest(raw) for name, raw in sealed_files.items()},
        "audit": {"result": "NOT_APPLICABLE", "failure_count": 0},
    }


def prepare_acceptance_export(
    inventory_raw: bytes,
    plan_raw: bytes,
    freeze: AcceptanceFreeze,
    items: tuple[CatalogInput, ...],
    evidence: AllocationEvidence,
) -> PayloadBundle:
    """Fresh metadata/catalog/R1 checks and witness verification before projection."""
    verify_dependencies()
    plan, audits, graph = prepare_graph(inventory_raw, plan_raw, freeze, items)
    if evidence.status != "math_feasible" or not check_graph(graph, evidence):
        raise ValueError("Export requires a complete independently checked feasible witness")
    original = {i.build.source_input.leakage_group_id: i for i in items}
    checked = {a.build.source_input.leakage_group_id: a for a in audits}
    public_rows, private_rows = [], []
    for gid, assignment in evidence.selected:
        public, private = encode_export_case(original[gid], checked[gid], assignment)
        public_rows.append(public)
        private_rows.append(private)
    by_case = {r["case_id"]: r for r in public_rows}
    if len(public_rows) != 220 or len(by_case) != 220:
        raise ValueError("220 distinct original cases required")
    slots = Counter(r["slot"] for r in private_rows)
    if slots != Counter(
        exact=50,
        equivalent=50,
        critical=50,
        base_control=50,
        panel_p1_75=10,
        panel_sw_25=5,
        panel_sw_50=5,
    ):
        raise ValueError("Frozen base/panel quotas mismatch")
    for gid in original:
        group = [p for p, q in zip(public_rows, private_rows, strict=True) if q["group_id"] == gid]
        if len({p["payload"]["final_json"] for p in group}) != len(group):
            raise ValueError("Selected finals must differ within the original group")
    pairs = sorted(
        zip(public_rows, private_rows, strict=True),
        key=lambda pair: public_case_order(freeze.plan_sha256, pair[0]["case_id"]),
    )
    public_rows = [p for p, _ in pairs]
    private_rows = [q for _, q in pairs]
    repeats = {g.leakage_group_id for g in plan.body.roles.judge_acceptance.groups if g.repeat_base}
    schedule = payload_schedule(freeze.plan_sha256, public_rows, private_rows, repeats)
    coverage = coverage_report(audits, private_rows)
    inventory_rows = [
        {
            "record_kind": "group_inventory",
            "group_id": a.build.source_input.leakage_group_id,
            "catalogs_and_original_input": a.build.model_dump(mode="json"),
            "independent_annotations": [
                {"catalog_id": cid, "position": pos, "annotation": result.to_json()}
                for cid, pos, result in a.annotations
            ],
        }
        for a in audits
    ]
    public_bytes = _jsonl(public_rows)
    private_bytes = _jsonl(
        [{"record_kind": "coverage_report", "coverage": coverage}]
        + inventory_rows
        + [{"record_kind": "selected_case", **r} for r in private_rows]
    )
    schedule_bytes = canonical(
        {
            "status": "pending_frozen_judge_spec",
            "kind": "payload_schedule_not_observation_plan",
            "observations": schedule,
        }
    )
    manifest = {
        "protocol": "acceptance-payload-export-v1",
        "status": "pending_frozen_judge_spec",
        "role": "judge_acceptance",
        "input_evidence": "acceptance_candidate",
        "content_sha256": freeze.content_sha256,
        "plan_sha256": freeze.plan_sha256,
        "freeze": freeze.model_dump(mode="json"),
        "graph_sha256": graph.sha256,
        "files": {
            "public_payloads.jsonl": digest(public_bytes),
            "private_annotations.jsonl": digest(private_bytes),
            "payload_schedule.json": digest(schedule_bytes),
        },
        "counts": {"groups": 50, "base": 200, "panel": 20, "unique": 220, "repeats": 40},
        "coverage_sha256": domain_hash("acceptance-private-coverage-v1", coverage),
        "case_order": (
            "SHA256 acceptance-public-case-order-v1(plan,role,case_id); originals220 first"
        ),
        "repeat_order": "SHA256 acceptance-repeat-order-v1(plan,role,case_id); repeats40 last",
        "binding_status": "Payload hashes only; no model/runtime/full-request fingerprints.",
        "qualification": "No judge observations, calibration or model qualification.",
    }
    manifest_bytes = canonical(manifest)
    summary_bytes = canonical(
        release_summary(
            audits,
            private_rows,
            coverage,
            {
                "manifest.json": manifest_bytes,
                "public_payloads.jsonl": public_bytes,
                "private_annotations.jsonl": private_bytes,
                "payload_schedule.json": schedule_bytes,
            },
        )
    )
    return PayloadBundle(
        "pending_frozen_judge_spec",
        public_bytes,
        private_bytes,
        schedule_bytes,
        manifest_bytes,
        summary_bytes,
    )
