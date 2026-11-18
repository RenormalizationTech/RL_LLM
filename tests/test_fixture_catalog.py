"""Catalog authority, complete histories and independent rubric-vector checks."""

import hashlib
import json
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

import cmt_rl.fixture_catalog as api
from cmt_rl.fixture_catalog import build_software_catalog, validate_pool
from cmt_rl.fixture_catalog_construct import construct as construct_nomination
from cmt_rl.fixture_catalog_contracts import (
    CatalogId,
    CatalogIntegrityError,
    CatalogPool,
    CatalogRow,
    SoftwareBinding,
    canonical,
    domain_hash,
)
from cmt_rl.fixture_catalog_spec import SPEC_SHA256, plain, software_bindings
from cmt_rl.private_rubric import grade_private
from cmt_rl.private_rubric_contracts import (
    PROBLEM_ADAPTER,
    Problem,
    RubricAnnotation,
    RubricSpec,
    TruthIdentity,
    VerifiedTruth,
)
from cmt_rl.private_truth_worker import certify_proposed_truth

Authorities = dict[str, tuple[Problem, VerifiedTruth, SoftwareBinding]]
Pools = dict[tuple[str, CatalogId], CatalogPool]


ROOT = Path(__file__).resolve().parents[1]
REFERENCE = json.loads(
    (ROOT / "results/reviews/judge_fixture_s2b_candidate_reference.json").read_bytes()
)


@pytest.fixture(scope="module")
def authorities() -> Authorities:
    result: Authorities = {}
    for entry in software_bindings():
        binding = SoftwareBinding.model_validate_json(canonical(plain(entry["binding"])))
        problem = PROBLEM_ADAPTER.validate_json(entry["problem_json"])
        truth = certify_proposed_truth(
            problem,
            entry["proposed_final_json"].encode(),
            TruthIdentity(case_id=binding.software_case_id, purpose=binding.software_purpose),
        )
        assert isinstance(truth, VerifiedTruth), truth
        result[binding.software_case_id] = (problem, truth, binding)
    return result


@pytest.fixture(scope="module")
def pools(authorities: Authorities) -> Pools:
    result: Pools = {}
    for case in REFERENCE["cases"]:
        problem, truth, binding = authorities[case["case_id"]]
        result[(case["case_id"], case["catalog"])] = build_software_catalog(
            problem, truth, binding, case["catalog"], SPEC_SHA256
        )
    return result


@pytest.mark.parametrize(
    "case", REFERENCE["cases"], ids=lambda c: c["case_id"] + "/" + c["catalog"]
)
def test_all_1183_fresh_s1_grade_records(case: dict[str, Any], pools: Pools) -> None:
    pool = pools[(case["case_id"], case["catalog"])]
    assert pool.state == "complete", pool.abort_reason
    assert pool.control_tier_summary.active_tier == case["active_tier"]
    assert len(pool.records) == len(case["expected"])
    for row, expected in zip(pool.records, case["expected"], strict=True):
        assert row.construction_reason == expected["construction_reason"]
        assert row.locally_eligible == expected["locally_eligible"], row.position
        assert row.active_tier_eligible == expected["active_tier_eligible"], row.position
        assert row.local_rejection_or_null == expected["local_rejection"], row.position
        if row.annotation_or_null is None:
            assert expected["ticks"] is None
            continue
        assert row.annotation_or_null.ticks == expected["ticks"], row.position
        assert bool(row.annotation_or_null.critical_predicates) == expected["critical"], (
            row.position
        )
        assert row.admitted_sha256_or_null == expected.get("admitted_sha256"), row.position
        assert row.raw_sha256_or_null == expected.get("raw_sha256"), row.position
        assert row.annotation_or_null.candidate_sha256 == row.raw_sha256_or_null
    assert CatalogPool.model_validate_json(pool.model_dump_json()) == pool


def _resign(pool: CatalogPool, rows: tuple[CatalogRow, ...]) -> CatalogPool:
    candidate = pool.model_copy(update={"records": rows})
    candidate = candidate.model_copy(
        update={
            "pool_content_sha256": domain_hash(
                "fixture-s2b-pool-v1", candidate.content_projection()
            )
        }
    )
    candidate = candidate.model_copy(
        update={
            "execution_sha256": domain_hash(
                "fixture-s2b-execution-v1", candidate.execution_projection()
            )
        }
    )
    return CatalogPool.model_validate(candidate)


def test_fresh_reconstruction_and_proof_independent_hashes(
    authorities: Authorities, pools: Pools
) -> None:
    case = "pm-nonzero_cubic"
    problem, truth, binding = authorities[case]
    original = pools[(case, "equivalent")]
    assert validate_pool(original, problem, truth, binding, SPEC_SHA256) == original
    fresh = certify_proposed_truth(problem, truth.proposed_json, truth.identity)
    assert isinstance(fresh, VerifiedTruth)
    repeated = build_software_catalog(problem, fresh, binding, "equivalent", SPEC_SHA256)
    assert original.pool_content_sha256 == repeated.pool_content_sha256
    assert original.execution_sha256 != repeated.execution_sha256
    with pytest.raises(CatalogIntegrityError):
        validate_pool(original, problem, fresh, binding, SPEC_SHA256)
    assert validate_pool(repeated, problem, fresh, binding, SPEC_SHA256) == repeated
    semantic = canonical(original.content_projection())
    for excluded in ("certificate_sha256", "nonce", "request_sha256", "execution_sha256"):
        assert excluded.encode() not in semantic


def test_false_rejection_and_tier_forgery_rebuilt(authorities: Authorities, pools: Pools) -> None:
    problem, truth, binding = authorities["pm-nonzero_cubic"]
    original = pools[("pm-nonzero_cubic", "equivalent")]
    rows = list(original.records)
    assert rows[0].locally_eligible
    rows[0] = CatalogRow.model_validate(
        rows[0].model_copy(
            update={
                "local_rejection_or_null": "target_ticks_mismatch",
                "locally_eligible": False,
                "active_tier_eligible": False,
            }
        )
    )
    forged = _resign(original, tuple(rows))
    with pytest.raises(CatalogIntegrityError):
        validate_pool(forged, problem, truth, binding, SPEC_SHA256)
    with pytest.raises(ValidationError):
        CatalogPool.model_validate(original.model_copy(update={"schema_version": True}))
    with pytest.raises(ValidationError):
        CatalogPool.model_validate(original.model_copy(update={"records": original.records[::-1]}))


@pytest.mark.parametrize("attack", ["pin", "binding", "purpose", "copy", "rubric", "foreigntruth"])
def test_foreign_inputs_rejected_before_grader(
    attack: str, authorities: Authorities, monkeypatch: pytest.MonkeyPatch
) -> None:
    problem, truth, binding = authorities["pm-nonzero_cubic"]
    pin = SPEC_SHA256
    rubric = RubricSpec()
    if attack == "pin":
        pin = "0" * 64
    elif attack == "binding":
        binding = binding.model_copy(update={"corpus_case_name": "other"})
    elif attack == "purpose":
        binding = binding.model_copy(update={"software_purpose": "excluded_software"})
    elif attack == "copy":
        binding = binding.model_copy(update={"schema_version": True})
    elif attack == "rubric":
        rubric = rubric.model_copy(update={"version": "other"})
    elif attack == "foreigntruth":
        truth = authorities["pm-diagonal"][1]

    def never(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("Must reject before grading")

    monkeypatch.setattr(api, "grade_private", never)
    with pytest.raises((CatalogIntegrityError, ValidationError)):
        build_software_catalog(problem, truth, binding, "equivalent", pin, rubric=rubric)


@pytest.mark.parametrize("mode", ["exception", "unavailable", "foreignannotation"])
def test_abort_preserves_processed_and_reserved_inventory(
    mode: str, authorities: Authorities, monkeypatch: pytest.MonkeyPatch
) -> None:
    problem, truth, binding = authorities["pm-nonzero_cubic"]
    calls = 0

    def fail_second(*args: Any, **kwargs: Any) -> RubricAnnotation:
        nonlocal calls
        calls += 1
        if calls != 2:
            return grade_private(*args, **kwargs)
        if mode == "exception":
            raise RuntimeError("forced infrastructure error")
        result = grade_private(*args, **kwargs)
        if mode == "foreignannotation":
            return result.model_copy(update={"candidate_sha256": "0" * 64})
        return RubricAnnotation.model_validate(
            result.model_copy(
                update={
                    "state": "unavailable",
                    "judge_eligible": False,
                    "ticks": None,
                    "trace": None,
                    "reasons": ("worker_error",),
                    "critical_predicates": (),
                    "reachable_ticks": (),
                }
            )
        )

    monkeypatch.setattr(api, "grade_private", fail_second)
    pool = build_software_catalog(problem, truth, binding, "equivalent", SPEC_SHA256)
    assert pool.state == "unavailable"
    assert calls == 2 and len(pool.records) == 8
    assert pool.records[0].annotation_or_null is not None
    assert pool.records[1].admission_state == "unavailable"
    assert pool.records[1].raw_json_or_null is not None
    assert all(r.construction_state == "not_evaluated_due_to_abort" for r in pool.records[2:])
    assert CatalogPool.model_validate_json(pool.model_dump_json()) == pool


@pytest.mark.parametrize(
    "scalar",
    [
        "0**0",
        "1_000",
        "0x10",
        "True",
        "1.0",
        "1e0",
        "2**(1+1)",
        "2**3**2",
        "9" * 13,
        "1+" * 40 + "1",
        "-" * 13 + "1",
        "2**256",
    ],
)
def test_grammar_rejections_never_labeled_zero(scalar: str, authorities: Authorities) -> None:
    problem, truth, _ = authorities["pm-nonzero_cubic"]
    raw = json.dumps({"kind": "series", "coefficients": ["0", "1", scalar]}).encode()
    annotation = grade_private(problem, raw, truth)
    assert annotation.state == "format_rejected" and annotation.ticks is None


def test_format_span_uses_original_internal_bytes(authorities: Authorities, pools: Pools) -> None:
    from cmt_verifier.contracts import CompletionInput
    from cmt_verifier.format_contracts import FormatRequest, SeriesAnswerContract
    from cmt_verifier.format_worker import validate_format

    row = pools[("pm-nonzero_cubic", "equivalent")].records[0]
    assert row.raw_json_or_null is not None
    final = b" \r\n" + row.raw_json_or_null + b"\t "
    raw = "αprefix".encode() + b"<final>" + final + b"</final>"
    request = FormatRequest(
        request_id="s2b",
        group_id="b",
        sample_id="s",
        problem_id="pm-nonzero_cubic",
        answer_contract=SeriesAnswerContract(),
    )
    completion = CompletionInput(raw=raw, truncated=False)
    result = validate_format(request, completion)
    assert result.status == "valid"
    assert result.final_json == row.admitted_final_json_or_null
    assert hashlib.sha256(row.raw_json_or_null).hexdigest() == row.raw_sha256_or_null


def test_forged_certificate_and_nested_trace_cannot_validate(
    authorities: Authorities, pools: Pools
) -> None:
    problem, truth, binding = authorities["pm-nonzero_cubic"]
    original = pools[("pm-nonzero_cubic", "exact")]
    row = original.records[0]
    ann = row.annotation_or_null
    assert ann is not None and ann.trace is not None
    rows = (
        CatalogRow.model_validate(
            row.model_copy(
                update={
                    "annotation_or_null": ann.model_copy(update={"certificate_sha256": "0" * 64})
                }
            )
        ),
    )
    forged = _resign(original, rows)
    with pytest.raises(CatalogIntegrityError):
        validate_pool(forged, problem, truth, binding, SPEC_SHA256)
    with pytest.raises(ValidationError):
        CatalogPool.model_validate(
            original.model_copy(
                update={
                    "records": (
                        row.model_copy(
                            update={
                                "annotation_or_null": ann.model_copy(
                                    update={
                                        "trace": ann.trace.model_copy(
                                            update={"independent_essential_count": True}
                                        )
                                    }
                                )
                            }
                        ),
                    )
                }
            )
        )


def test_constructor_internal_abort_reserves_all_positions(
    authorities: Authorities, monkeypatch: pytest.MonkeyPatch
) -> None:
    problem, truth, binding = authorities["pm-nonzero_cubic"]
    calls = 0
    original = construct_nomination

    def fail_second(*args: Any, **kwargs: Any) -> Any:
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("constructor fault")
        return original(*args, **kwargs)

    monkeypatch.setattr(api, "construct", fail_second)
    result = build_software_catalog(problem, truth, binding, "equivalent", SPEC_SHA256)
    assert result.state == "unavailable" and result.abort_reason == "internal_error"
    assert calls == 2 and result.records[0].annotation_or_null is not None
    assert all(r.construction_state == "not_evaluated_due_to_abort" for r in result.records[1:])


def test_tier_forgeries_rejected_without_accepting_false_infeasible(pools: Pools) -> None:
    original = pools[("pm-degenerate_retained_general_vd", "base_control")]
    assert original.control_tier_summary.active_tier == "partial"
    with pytest.raises(ValidationError):
        CatalogPool.model_validate(
            original.model_copy(
                update={
                    "control_tier_summary": original.control_tier_summary.model_copy(
                        update={"active_tier": "critical_fallback"}
                    )
                }
            )
        )
    rows = list(original.records)
    at = next(i for i, r in enumerate(rows) if r.active_tier_eligible)
    rows[at] = rows[at].model_copy(update={"active_tier_eligible": False})
    with pytest.raises(ValidationError):
        _resign(original, tuple(rows))


def test_projection_exact_whitelists(pools: Pools) -> None:
    from cmt_rl.fixture_catalog_spec import normative

    pool = pools[("pm-degenerate_retained_general_vd", "exact")]
    semantic = pool.content_projection()
    spec = normative()
    assert set(semantic) == set(spec["binding_and_hashes"]["pool_content"]["object_fields"])
    row = semantic["records"][0]
    assert set(row) == set(spec["hash_projections"]["semantic_row_fields"])
    assert set(row["annotation_or_null"]) == set(
        spec["row_contract"]["annotation_semantic_whitelist"]
    )
    assert set(row["annotation_or_null"]["trace"]) == set(spec["row_contract"]["trace_whitelist"])
    execution = pool.execution_projection()
    assert set(execution) == set(spec["hash_projections"]["execution_evidence"]["fields"])
    assert set(execution["records"][0]) == set(
        spec["hash_projections"]["execution_evidence"]["record_fields"]
    )


@pytest.mark.parametrize(
    "case_id", ["pm-degenerate_retained_general_vd", "pm-a2_adagger2", "pm-hp_plus", "pm-hp_minus"]
)
def test_all_kind_original_spans_and_worker_contracts(case_id: str, pools: Pools) -> None:
    from cmt_verifier.contracts import CompletionInput, OperatorTask
    from cmt_verifier.format_contracts import (
        AnswerContract,
        FormatRequest,
        MatrixAnswerContract,
        OperatorAnswerContract,
    )
    from cmt_verifier.format_worker import validate_format

    row = pools[(case_id, "exact")].records[0]
    assert row.raw_json_or_null is not None
    contract: AnswerContract
    if case_id == "pm-degenerate_retained_general_vd":
        contract = MatrixAnswerContract()
    else:
        task: OperatorTask = (
            "normal_order"
            if case_id == "pm-a2_adagger2"
            else "hp_plus"
            if case_id == "pm-hp_plus"
            else "hp_minus"
        )
        contract = OperatorAnswerContract(task=task, max_eta=0 if task == "normal_order" else 1)
    request = FormatRequest(
        request_id="s2b-span",
        problem_id=case_id,
        group_id="group",
        sample_id="sample",
        answer_contract=contract,
    )
    raw = "前".encode() + b"<final> \t" + row.raw_json_or_null + b"\r\n</final>"
    result = validate_format(request, CompletionInput(raw=raw, truncated=False))
    assert result.status == "valid"
    assert result.final_json == row.admitted_final_json_or_null
    start = result.receipt.final_json_start
    end = result.receipt.final_json_end
    assert start is not None and end is not None
    assert raw[start:end] == row.admitted_final_json_or_null


@pytest.mark.parametrize("size", [256, 257])
def test_scalar_byte_boundary(size: int, authorities: Authorities) -> None:
    problem, truth, _ = authorities["pm-nonzero_cubic"]
    raw = json.dumps(
        {"kind": "series", "coefficients": ["0", "1", "1" + " " * (size - 1)]}
    ).encode()
    annotation = grade_private(problem, raw, truth)
    assert annotation.state == ("graded" if size == 256 else "format_rejected")
    if size == 257:
        assert annotation.ticks is None


@pytest.mark.parametrize("leaves", [21, 22])
def test_ast_node_boundary(leaves: int, authorities: Authorities) -> None:
    def expression(count: int) -> str:
        if count == 1:
            return "1"
        left = count // 2
        return "(" + expression(left) + "+" + expression(count - left) + ")"

    problem, truth, _ = authorities["pm-nonzero_cubic"]
    raw = json.dumps({"kind": "series", "coefficients": ["0", "1", expression(leaves)]}).encode()
    annotation = grade_private(problem, raw, truth)
    assert annotation.state == ("graded" if leaves == 21 else "format_rejected")


@pytest.mark.parametrize("depth", [10, 11])
def test_ast_depth_boundary(depth: int, authorities: Authorities) -> None:
    problem, truth, _ = authorities["pm-nonzero_cubic"]
    raw = json.dumps({"kind": "series", "coefficients": ["0", "1", "-" * depth + "1"]}).encode()
    annotation = grade_private(problem, raw, truth)
    assert annotation.state == ("graded" if depth == 10 else "format_rejected")


def test_operator_seventh_term_and_wider_intermediate_are_format_failures(
    authorities: Authorities,
) -> None:
    problem, truth, _ = authorities["pm-a2_adagger2"]
    terms = [
        {"eta_power": 0, "p": p, "q": q, "coefficient": "1"}
        for p, q in [(0, 0), (0, 1), (0, 2), (0, 3), (0, 4), (1, 0), (1, 1)]
    ]
    annotation = grade_private(
        problem, json.dumps({"kind": "operator_polynomial", "terms": terms}).encode(), truth
    )
    assert annotation.state == "format_rejected" and annotation.ticks is None
    problem, truth, _ = authorities["pm-nonzero_cubic"]
    raw = b'{"kind":"series","coefficients":["0","1","((((2**4)**4)**4)**4)*0"]}'
    annotation = grade_private(problem, raw, truth)
    assert annotation.state == "format_rejected" and annotation.ticks is None
