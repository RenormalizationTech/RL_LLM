"""One known software case exercises projection; no full real-role export runs."""

import json
from dataclasses import replace

import pytest

from cmt_rl.fixture_solver_contracts import Assignment, CandidateRef
from cmt_rl.tuning_fixture_allocation import CatalogInput, audit_catalogs
from cmt_rl.tuning_fixture_export import encode_export_case, prepare_tuning_export
from tests.rlaif.test_tuning_fixture_allocation import metadata_freeze
from tests.rlaif.test_tuning_fixture_allocation import software_item as software_item


def test_exact_original_prompt_and_final_bytes_private_separation(
    software_item: CatalogInput,
) -> None:
    audit = audit_catalogs(software_item)
    assert audit.status == "agreed"
    for pool in software_item.build.catalogs:
        for row in pool.records:
            if not row.active_tier_eligible:
                continue
            assignment = Assignment(
                slot=pool.catalog_id,
                candidate_ref=CandidateRef(
                    catalog_id=pool.catalog_id, position=row.descriptor.position
                ),
            )
            public, private = encode_export_case(software_item, audit, assignment)
            assert set(public["payload"]) == {"public_prompt", "final_json"}
            assert (
                public["payload"]["public_prompt"].encode() == software_item.public_prompt.encode()
            )
            assert row.construction is not None
            assert public["payload"]["final_json"].encode() == row.construction.raw
            assert len(public["case_id"]) == 64 and public["case_id"] == private["case_id"]
            assert "expected_ticks" in private and "constructor_annotation" in private
            assert private["independent_annotation"]["state"] == "graded"
            encoded = json.dumps(public)
            for key in (
                "expected_ticks",
                "truth",
                "masks",
                "reference",
                "binding_sha256",
                "independent_annotation",
                "descriptor_position",
            ):
                assert '"' + key + '"' not in encoded
            assert "request_fingerprint" not in public and "model" not in public


def test_disagreement_or_wrong_original_cannot_be_exported(software_item: CatalogInput) -> None:
    audit = audit_catalogs(software_item)
    assignment = Assignment(
        slot="exact", candidate_ref=CandidateRef(catalog_id="exact", position=0)
    )
    with pytest.raises(ValueError, match="agreement"):
        encode_export_case(software_item, replace(audit, status="disagreement"), assignment)
    changed = software_item.model_copy(update={"public_prompt": "changed original"})
    # The low-level projection checks source equality and original renderer binding too.
    with pytest.raises(ValueError):
        encode_export_case(changed, audit, assignment)


def test_real_export_rejects_software_case_before_any_projection(
    software_item: CatalogInput,
) -> None:
    from cmt_rl.tuning_fixture_allocation import AllocationEvidence

    inventory, plan, freeze = metadata_freeze()
    evidence = AllocationEvidence(
        status="math_feasible", graph_sha256="0" * 64, reason="synthetic-not-a-role-witness"
    )
    with pytest.raises(ValueError, match="Exact50"):
        prepare_tuning_export(inventory, plan, freeze, (software_item,), evidence)


def test_private_coverage_and_explicit_case_metadata(software_item: CatalogInput) -> None:
    from cmt_rl.tuning_fixture_export import coverage_report

    audit = audit_catalogs(software_item)
    equivalent = software_item.build.catalogs[1]
    for subtype in ("algebraic", "serialization"):
        row = next(
            r
            for r in equivalent.records
            if r.active_tier_eligible
            and bool(r.descriptor.admission_gate.algebraic) == (subtype == "algebraic")
        )
        assignment = Assignment(
            slot="equivalent",
            candidate_ref=CandidateRef(catalog_id="equivalent", position=row.descriptor.position),
        )
        _, case = encode_export_case(software_item, audit, assignment)
        assert case["family"] == "p1" and case["calibration_slot"] == "equivalent"
        assert case["equivalence_subtype"] == subtype
        assert case["altered_component_class"] is None  # Diagnostic applies only to criticals.
        coverage = coverage_report((audit,), [case])["families"]["p1"]
        assert coverage["groups"] == 1 and coverage["reachable_tick_masks"] == {"0,3,4": 1}
        assert not coverage["zero_core_groups"]
        assert coverage["selected_" + subtype + "_equivalents"] == 1
        assert coverage["attempt_counts"]["attempted"] == 105
        assert coverage["attempt_counts"]["graded"] == audit.checked_rows
        assert coverage["active_control_tiers"] == {"partial": 1}


def test_hash_ordered_originals_and_repeats_from_abstract_graph() -> None:
    from cmt_rl.fixture_catalog_contracts import digest
    from cmt_rl.tuning_fixture_allocation import allocate_graph
    from cmt_rl.tuning_fixture_export import payload_schedule, public_case_order
    from tests.rlaif.test_tuning_fixture_allocation import abstract_graph

    graph = abstract_graph()
    proof = allocate_graph(graph)
    public, private = [], []
    for gid, a in proof.selected:
        cid = digest((gid + a.slot).encode())
        public.append(
            {"case_id": cid, "payload_sha256": digest(("abstract-payload-" + cid).encode())}
        )
        private.append({"case_id": cid, "group_id": gid, "slot": a.slot})
    repeats = {
        f"abstract-{f}-{i:02}"
        for f, count in (("p1", 4), ("sw", 4), ("normal_order", 2))
        for i in range(count)
    }
    schedule = payload_schedule("1" * 64, public, private, repeats)
    assert len(schedule) == 260
    assert all(r["replicate_index"] == 0 for r in schedule[:220])
    assert all(r["replicate_index"] == 1 for r in schedule[220:])
    expected = sorted(
        (r["case_id"] for r in public), key=lambda cid: public_case_order("1" * 64, cid)
    )
    assert [r["case_id"] for r in schedule[:220]] == expected
    original = {r["case_id"]: r["payload_sha256"] for r in schedule[:220]}
    assert all(original[r["case_id"]] == r["payload_sha256"] for r in schedule[220:])
    assert schedule == payload_schedule(
        "1" * 64, list(reversed(public)), list(reversed(private)), repeats
    )
