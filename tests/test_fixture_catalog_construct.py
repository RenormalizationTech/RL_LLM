"""Pure constructor against independent frozen 1183-position test vectors."""

import ast
import hashlib
import json
from fractions import Fraction
from pathlib import Path
from typing import Any

import pytest

from cmt_rl.fixture_catalog_construct import (
    ConstructionInput,
    ExactValues,
    construct,
    descriptors,
    keys_for,
    ranked_pools,
    serialize_map,
)
from cmt_rl.fixture_catalog_contracts import AddArguments, Number
from cmt_rl.fixture_catalog_spec import software_bindings

ROOT = Path(__file__).resolve().parents[1]
GOLDEN = json.loads(
    (ROOT / "results/reviews/judge_fixture_s2b_candidate_reference.json").read_bytes()
)
assert (
    hashlib.sha256(
        (ROOT / "results/reviews/judge_fixture_s2b_candidate_reference.json").read_bytes()
    ).hexdigest()
    == "03552e24d6c4cf41dfe4f49234b60cf0361a2097e1a4162557bc642513b39cba"
)


def context_for(case_id: str) -> ConstructionInput:
    entry = next(e for e in software_bindings() if e["binding"]["software_case_id"] == case_id)
    exact = next(c for c in GOLDEN["cases"] if c["case_id"] == case_id and c["catalog"] == "exact")
    values = tuple((tuple(k), Fraction(*v)) for k, v in exact["expected"][0]["complete_map"])
    baseline: ExactValues = ()
    if entry["task"] == "normal_order":
        obj = json.loads(entry["problem_json"])
        mapping = dict.fromkeys(keys_for("normal_order"), Fraction(0))
        for term in obj["input_terms"]:
            key = (0, term["word"].count("adag"), term["word"].count("a"))
            mapping[key] += Fraction(
                term["coefficient"]["numerator"], term["coefficient"]["denominator"]
            )
        baseline = tuple(mapping.items())
    return ConstructionInput(
        entry["task"],
        values,
        entry["proposed_final_json"].encode(),
        entry["binding_sha256"],
        baseline,
    )


@pytest.mark.parametrize("case", GOLDEN["cases"], ids=lambda c: c["case_id"] + "/" + c["catalog"])
def test_all_independent_construction_vectors(case: dict[str, Any]) -> None:
    context = context_for(case["case_id"])
    ds = descriptors(case["catalog"])
    assert len(ds) == len(case["expected"])
    for d, expected in zip(ds, case["expected"], strict=True):
        got = construct(context, case["catalog"], d)
        assert got.reason == expected["construction_reason"], (d.position, got)
        assert [list(k) for k in got.resolved_keys] == expected["selected"]
        assert [list(k) for k in got.keep_keys] == expected["keep"]
        assert [list(k) for k in got.changed_keys] == expected["changed"]
        assert {
            name: [list(k) for k in keys]
            for name, keys in ranked_pools(
                context, case["catalog"], d.admission_gate.target_ticks
            ).items()
        } == expected["ranked"]
        if "raw_json" in expected:
            assert got.raw == expected["raw_json"].encode("utf-8")
            assert got.raw is not None
            assert hashlib.sha256(got.raw).hexdigest() == expected["raw_sha256"]
            assert json.loads(json.dumps(got.proposed_map)) == expected["complete_map"]
        else:
            assert got.raw is None


def test_constructor_has_no_grader_or_review_implementation_imports() -> None:
    tree = ast.parse((ROOT / "src/cmt_rl/fixture_catalog_construct.py").read_text())
    imports = [n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)]
    assert not any(
        x and any(w in x for w in ("private_rubric", "truth_worker", "oracle", "reviews"))
        for x in imports
    )
    assert not any(
        isinstance(n, ast.Call)
        and isinstance(n.func, ast.Name)
        and n.func.id in ("open", "eval", "exec")
        for n in ast.walk(tree)
    )


def test_scratch_and_storage_bounds_are_not_grammar_bounds() -> None:
    context = context_for("pm-nonzero_cubic")
    vals = tuple((k, Fraction(2**1023) if k == (0, 0, 0) else v) for k, v in context.values)
    huge = ConstructionInput(context.task, vals, context.source_json, context.binding_sha256)
    descriptor = next(d for d in descriptors("critical") if d.operation == "add_one")
    descriptor = descriptor.model_copy(
        update={
            "arguments": AddArguments(
                pool="mandatory_independent", rank=0, delta=Number(n=2**1023, d=1)
            )
        }
    )
    assert construct(huge, "critical", descriptor).reason == "scratch_bound"
    sw = context_for("pm-hp_plus")
    vals = tuple((k, Fraction(2**1023 - 1, 2**1022 + 1)) for k, _ in sw.values)
    large = ConstructionInput("hp_plus", vals, sw.source_json, sw.binding_sha256)
    got = construct(large, "equivalent", descriptors("equivalent")[0])
    assert got.reason == "raw_nomination_storage_limit"
    assert got.raw is None and got.proposed_map is not None


def test_seven_operator_terms_not_pruned_and_serialization_profiles() -> None:
    context = context_for("pm-a2_adagger2")
    vals = tuple(
        (k, Fraction(1) if i < 7 else Fraction(0)) for i, (k, _) in enumerate(context.values)
    )
    raw = serialize_map("normal_order", vals, descriptors("equivalent")[3])
    assert len(json.loads(raw)["terms"]) == 7
    for d in descriptors("equivalent"):
        got = construct(context, "equivalent", d)
        if got.raw is not None:
            assert not got.raw.endswith(b"\n")


def test_direct_constructor_cannot_accept_boolean_coordinate() -> None:
    context = context_for("pm-nonzero_cubic")
    with pytest.raises(ValueError):
        ConstructionInput(
            "p1",
            (((False, 0, 0), Fraction(0)),) + context.values[1:],
            context.source_json,
            context.binding_sha256,
        )


@pytest.mark.parametrize("size", [8192, 8193])
def test_exact_storage_boundary(size: int, monkeypatch: pytest.MonkeyPatch) -> None:
    import cmt_rl.fixture_catalog_construct as implementation

    context = context_for("pm-nonzero_cubic")
    monkeypatch.setattr(implementation, "serialize_map", lambda *a: b" " * size)
    got = construct(context, "equivalent", descriptors("equivalent")[0])
    if size == 8192:
        assert got.reason is None and got.raw == b" " * size
    else:
        assert got.reason == "raw_nomination_storage_limit" and got.raw is None
        assert got.proposed_map is not None
