"""R1 independent annotator tests: software/manual/excluded anchors only, CPU, no rows."""

import ast
import itertools
import json
import random
from fractions import Fraction
from pathlib import Path

import pytest

from cmt_rl import independent_annotation as ia
from cmt_rl.independent_annotation import annotate, derive_truth
from cmt_verifier.contracts import ContractError, Rational
from cmt_verifier.operator_contracts import OperatorProblem
from cmt_verifier.p1_contracts import P1Problem
from cmt_verifier.sw_contracts import SWProblem

ROOT = Path(__file__).resolve().parents[2]
FIXTURES = ROOT / "data" / "fixtures"
SOURCE = ROOT / "src" / "cmt_rl" / "independent_annotation.py"
FORBIDDEN_PREFIXES = (
    "cmt_rl.private_rubric",
    "cmt_rl.private_truth_worker",
    "cmt_rl._private_truth_worker_entry",
    "cmt_rl.private_fixture_transforms",
    "cmt_rl.fixture_",
    "cmt_verifier.p1_oracle",
    "cmt_verifier.sw_oracle",
    "cmt_verifier.operator_oracle",
    "cmt_verifier.perturbation",
    "cmt_verifier.schrieffer_wolff",
    "cmt_verifier.operators",
)
ALLOWED_IMPORTS = {
    "__future__",
    "itertools",
    "json",
    "dataclasses",
    "fractions",
    "typing",
    "pydantic",
    "cmt_verifier.contracts",
    "cmt_verifier.operator_contracts",
    "cmt_verifier.p1_contracts",
    "cmt_verifier.sw_contracts",
    "cmt_verifier.rational",
}


def q(text: str) -> Rational:
    f = Fraction(text)
    return Rational(numerator=f.numerator, denominator=f.denominator)


def gauss(text: str) -> dict[str, Rational]:
    """Fixture scalars are 'x' or 'x + I' / 'x - I' (unit imaginary part only)."""
    text = text.replace(" ", "")
    if not text.endswith("I"):
        return {"real": q(text), "imag": q("0")}
    return {"real": q(text[:-2]), "imag": q("1" if text[-2] == "+" else "-1")}


def p1(h0: list[str], v: list[list[str]], target: int, pid: str = "t-p1") -> P1Problem:
    return P1Problem(
        problem_id=pid,
        dimension=len(h0),
        basis=tuple(f"b{i}" for i in range(len(h0))),
        h0_diagonal=tuple(q(x) for x in h0),
        v=tuple(tuple(gauss(x) for x in row) for row in v),
        target=target,
    )


def sw(h0: list[str], v: list[list[str]], retained: list[int], pid: str = "t-sw") -> SWProblem:
    return SWProblem(
        problem_id=pid,
        dimension=len(h0),
        basis=tuple(f"b{i}" for i in range(len(h0))),
        h0_diagonal=tuple(q(x) for x in h0),
        v=tuple(tuple(q(x) for x in row) for row in v),
        retained=tuple(retained),
    )


def op(task: str, terms: list[tuple[str, list[str]]] = (), pid: str = "t-op") -> OperatorProblem:
    return OperatorProblem(
        problem_id=pid,
        task=task,
        input_terms=tuple({"coefficient": q(c), "word": tuple(w)} for c, w in terms),
    )


def truth_dict(problem) -> dict:
    return dict(derive_truth(problem))


def series_final(values: list[str]) -> bytes:
    return json.dumps({"kind": "series", "coefficients": values}).encode()


def matrix_final(mats: list[list[list[str]]]) -> bytes:
    return json.dumps({"kind": "matrix_series", "coefficients": mats}).encode()


def operator_final(terms: dict[tuple[int, int, int], str]) -> bytes:
    return json.dumps(
        {
            "kind": "operator_polynomial",
            "terms": [
                {"eta_power": e, "p": p, "q": qq, "coefficient": c}
                for (e, p, qq), c in terms.items()
            ],
        }
    ).encode()


def load_bindings() -> dict[str, tuple[object, dict]]:
    data = json.loads((FIXTURES / "judge_fixture_s2b_software_bindings.json").read_text())
    out = {}
    for row in data["bindings"]:
        family = json.loads(row["problem_json"])["family"]
        cls = {"p1-energy-order2-v1": P1Problem, "sw-real-order2-v1": SWProblem}.get(
            family, OperatorProblem
        )
        out[row["binding"]["software_case_id"]] = (
            cls.model_validate_json(row["problem_json"]),
            row,
        )
    return out


# ---------------------------------------------------------------------------
# Independence boundary
# ---------------------------------------------------------------------------


def test_source_imports_only_shared_disclosed_primitives():
    tree = ast.parse(SOURCE.read_text())
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported |= {alias.name for alias in node.names}
        elif isinstance(node, ast.ImportFrom):
            imported.add(node.module or "")
        elif isinstance(node, ast.Call) and getattr(node.func, "id", None) in (
            "__import__",
            "exec",
            "eval",
        ):
            pytest.fail("dynamic import/eval in annotator")
    assert imported <= ALLOWED_IMPORTS, imported - ALLOWED_IMPORTS
    assert not any(name.startswith(FORBIDDEN_PREFIXES) for name in imported)
    assert "importlib" not in SOURCE.read_text()


# ---------------------------------------------------------------------------
# Independent truth vs accepted manual/excluded anchors
# ---------------------------------------------------------------------------


def test_truth_matches_accepted_manual_binding_finals():
    from cmt_verifier.rational import parse_completion  # noqa: F401  (shared parser)

    for case_id, (problem, row) in load_bindings().items():
        result = annotate(problem, row["proposed_final_json"].encode(), reference_id=case_id)
        assert result.state == "graded" and result.ticks == 4, case_id
        assert result.reasons == ("all_exact",)


def test_truth_matches_excluded_p1_reference_fixtures():
    data = json.loads((FIXTURES / "p1_reference_fixtures.json").read_text())
    assert len(data["fixtures"]) == 8
    for fx in data["fixtures"]:
        problem = p1(fx["h0_diagonal"], fx["v"], fx["target"], pid="x-" + fx["id"])
        got = [truth_dict(problem)[(i, 0, 0)] for i in range(3)]
        assert got == [Fraction(x) for x in fx["expected_coefficients"]], fx["id"]
        for mutation in data["physics_mutation_candidates"]:
            if mutation["fixture_id"] == fx["id"]:
                result = annotate(problem, series_final(mutation["candidate_coefficients"]))
                assert result.state == "graded" and result.ticks != 4


def test_truth_matches_excluded_sw_reference_fixtures():
    data = json.loads((FIXTURES / "sw_reference_fixtures.json").read_text())
    assert len(data["fixtures"]) == 4
    for fx in data["fixtures"]:
        problem = sw(fx["h0_diagonal"], fx["v"], fx["retained"], pid="x-" + fx["id"])
        t = truth_dict(problem)
        expected = fx["expected_coefficients"]
        assert all(
            t[(o, i, j)] == Fraction(expected[o][i][j])
            for o in range(3)
            for i in range(2)
            for j in range(2)
        ), fx["id"]


def test_truth_matches_excluded_boson_reference_fixtures():
    data = json.loads((FIXTURES / "boson_reference_fixtures.json").read_text())
    assert data["points"] == list(ia.FIT_POINTS) and data["cutoff_dimensions"] == list(ia.CUTOFFS)
    for fx in data["fixtures"]:
        if fx["task"] == "normal_order":
            problem = op("normal_order", [(t["coefficient"], t["word"]) for t in fx["input_terms"]])
        else:
            problem = op(fx["id"])
        expected = {
            (t["eta_power"], t["p"], t["q"]): Fraction(t["coefficient"])
            for t in fx["expected_terms"]
        }
        t = truth_dict(problem)
        assert {k: v for k, v in t.items() if v} == expected, fx["id"]
        for mutation in fx.get("mutations", []):
            terms = {
                (m["eta_power"], m["p"], m["q"]): m["coefficient"]
                for m in mutation["candidate_terms"]
            }
            assert annotate(problem, operator_final(terms)).ticks != 4


def test_hand_computed_physics_anchors():
    # P1 complex coupling |1+i|^2 = 2 over gap -2 gives e2 = -1.
    assert truth_dict(p1(["0", "2"], [["1", "1 + I"], ["1 - I", "3"]], 0))[(2, 0, 0)] == -1
    # SW unequal retained energies: closed-form and BCH agree (checked internally) on -5/6.
    t = truth_dict(sw(["0", "1", "3"], [["0", "0", "1"], ["0", "0", "2"], ["1", "2", "0"]], [0, 1]))
    assert t[(2, 0, 1)] == t[(2, 1, 0)] == Fraction(-5, 6)
    # Retained order reversal permutes the P block.
    r = truth_dict(sw(["0", "1", "3"], [["0", "0", "1"], ["0", "0", "2"], ["1", "2", "0"]], [1, 0]))
    assert r[(2, 0, 0)] == t[(2, 1, 1)] and r[(0, 0, 0)] == 1
    # a^3 adag = adag a^3 + 3 a^2.
    t3 = truth_dict(op("normal_order", [("1", ["a", "a", "a", "adag"])]))
    assert {k: v for k, v in t3.items() if v} == {(0, 1, 3): 1, (0, 0, 2): 3}


def test_ladder_truncation_and_cutoff_agreement():
    assert ia._apply_word(("adag",), 12, 13) == {}
    assert ia._apply_word(("adag",), 12, 17) == {13: 1}
    assert ia._apply_word(("a", "adag"), 3, 13) == {3: 4}


# ---------------------------------------------------------------------------
# Full annotation agreement on accepted software candidate vectors
# ---------------------------------------------------------------------------


def candidate_reference_rows():
    bindings = load_bindings()
    data = json.loads((FIXTURES / "judge_fixture_s2b_candidate_reference.json").read_text())
    for case in data["cases"]:
        problem = bindings[case["case_id"]][0]
        for row in case["expected"]:
            if "raw_json" in row:
                yield case["case_id"], problem, row


def test_s2b_candidate_reference_agreement_all_234():
    rows = list(candidate_reference_rows())
    assert len(rows) == 234
    for case_id, problem, row in rows:
        result = annotate(problem, row["raw_json"].encode())
        assert result.state == "graded", (case_id, row["position"])
        assert result.ticks == row["ticks"], (case_id, row["position"])
        assert bool(result.critical_predicates) == row["critical"]
        assert [[list(k), [v.numerator, v.denominator]] for k, v in result.candidate] == row[
            "complete_map"
        ]


def _product_compare(problem, final: bytes) -> None:
    """Tests only: compare against the product pure evaluator; the source never imports it."""
    from cmt_rl.private_rubric import evaluate_components

    mine = annotate(problem, final)
    if mine.state != "graded":
        return
    ticks, trace, reasons, critical, reachable = evaluate_components(
        problem, mine.truth, mine.candidate
    )
    assert (ticks, reasons, critical, reachable) == (
        mine.ticks,
        mine.reasons,
        mine.critical_predicates,
        mine.reachable_ticks,
    ), final
    assert (trace.mandatory, trace.essential, trace.secondary, trace.zero, trace.exact) == (
        mine.mandatory,
        mine.essential,
        mine.secondary,
        mine.zero,
        mine.exact,
    )
    assert trace.independent_essential_count == len(mine.independent_essential)
    assert trace.independent_essential_exact == mine.independent_essential_exact


def test_product_pure_evaluator_agreement_on_software_vectors():
    for _, problem, row in candidate_reference_rows():
        _product_compare(problem, row["raw_json"].encode())


def test_product_agreement_on_bounded_synthetic_perturbations():
    rng = random.Random(20261118)
    palette = [
        Fraction(x) for x in ("0", "1", "-1", "1/2", "-1/2", "2", "-5/6", "3", "1/4", "-1/4")
    ]
    for problem, _ in load_bindings().values():
        truth = dict(derive_truth(problem))
        keys = list(truth)
        for _ in range(150):
            cand = dict(truth)
            for k in rng.sample(keys, rng.randint(1, min(3, len(keys)))):
                cand[k] = rng.choice(palette + [truth[k] * 2, -truth[k], Fraction(0)])
            if isinstance(problem, SWProblem) and rng.random() < 0.7:
                for o in range(3):
                    cand[(o, 1, 0)] = cand[(o, 0, 1)]
            _product_compare(problem, _encode(problem, cand))


def _encode(problem, values: dict) -> bytes:
    s = lambda x: f"{x.numerator}/{x.denominator}"  # noqa: E731
    if isinstance(problem, P1Problem):
        return series_final([s(values[(i, 0, 0)]) for i in range(3)])
    if isinstance(problem, SWProblem):
        return matrix_final(
            [[[s(values[(o, i, j)]) for j in range(2)] for i in range(2)] for o in range(3)]
        )
    nonzero = {k: s(v) for k, v in values.items() if v}
    return operator_final(dict(itertools.islice(nonzero.items(), 6)))


# ---------------------------------------------------------------------------
# Rubric semantics (hand-derived from the PH1 decision order)
# ---------------------------------------------------------------------------

SW3 = (["0", "0", "2"], [["1", "0", "1"], ["0", "-1", "2"], ["1", "2", "3"]], [0, 1])


def test_sw_partial_anchors_and_independent_core():
    problem = sw(*SW3)
    result = annotate(
        problem,
        matrix_final(
            [[["0", "0"], ["0", "0"]], [["1", "0"], ["0", "-1"]], [["-1/2", "0"], ["0", "0"]]]
        ),
    )
    assert result.independent_essential == ((2, 0, 0), (2, 0, 1), (2, 1, 1))
    assert (result.ticks, result.reasons) == (1, ("partial_exact_core",))
    two = annotate(
        problem,
        matrix_final(
            [[["0", "0"], ["0", "0"]], [["1", "0"], ["0", "-1"]], [["-1/2", "-1"], ["-1", "0"]]]
        ),
    )
    assert two.ticks == 2 and two.reachable_ticks == (0, 1, 2, 3, 4)
    asym = annotate(
        problem,
        matrix_final(
            [[["0", "0"], ["0", "0"]], [["1", "0"], ["0", "-1"]], [["-1/2", "-1"], ["0", "-2"]]]
        ),
    )
    assert asym.critical_predicates == ("matrix_asymmetry",) and asym.ticks == 0
    swapped = annotate(
        problem,
        matrix_final(
            [[["0", "0"], ["0", "0"]], [["-1", "0"], ["0", "1"]], [["-2", "-1"], ["-1", "-1/2"]]]
        ),
    )
    assert "differing_public_alternative" in swapped.critical_predicates
    secondary = annotate(
        problem,
        matrix_final(
            [[["0", "0"], ["0", "0"]], [["2", "0"], ["0", "-1"]], [["-1/2", "-1"], ["-1", "-2"]]]
        ),
    )
    assert (secondary.ticks, secondary.reasons) == (3, ("same_sign_secondary_only",))


def test_p1_hp_and_normal_order_rules():
    cubic = p1(["0", "2"], [["1", "1"], ["1", "3"]], 0)
    assert annotate(cubic, series_final(["0", "2", "-1/2"])).ticks == 3
    assert annotate(cubic, series_final(["0", "0", "-1/2"])).reasons == ("ineligible_partial",)
    assert annotate(cubic, series_final(["2", "1", "-1/2"])).critical_predicates == (
        "mandatory_identity",
    )
    assert annotate(cubic, series_final(["0", "1", "1/2"])).critical_predicates == (
        "opposite_sign",
    )
    diagonal = p1(["0", "2"], [["1", "0"], ["0", "3"]], 0)
    zero_core = annotate(diagonal, series_final(["0", "2", "0"]))
    assert zero_core.reasons == ("binary_or_no_core",) and zero_core.reachable_ticks == (0, 4)
    hp = op("hp_plus")
    wrong_order = annotate(
        hp, operator_final({(0, 0, 1): "1", (1, 1, 2): "-1/4", (1, 0, 1): "-1/4"})
    )
    assert wrong_order.critical_predicates == (
        "required_zero_or_spurious",
        "differing_public_alternative",
    )
    assert annotate(hp, operator_final({(0, 0, 1): "1"})).reasons == ("binary_or_no_core",)
    no = op("normal_order", [("1", ["a", "a", "adag", "adag"])])
    baseline = annotate(no, operator_final({(0, 2, 2): "1"}))
    assert baseline.critical_predicates == ("differing_public_alternative",)
    missing = annotate(no, operator_final({(0, 2, 2): "1", (0, 1, 1): "3"}))
    assert missing.reasons == ("no_exact_core",) and not missing.critical_predicates
    assert annotate(no, operator_final({(0, 2, 2): "1", (0, 1, 1): "4"})).ticks == 2
    assert annotate(no, operator_final({(0, 2, 2): "1", (0, 1, 1): "4", (0, 0, 0): "2"})).ticks == 4
    # Exact-first: zero_cancellation truth equals its baseline, so no alternative applies.
    zc = op("normal_order", [("1", ["a", "adag"]), ("-1", ["a", "adag"])])
    assert annotate(zc, operator_final({})).ticks == 4


# ---------------------------------------------------------------------------
# States, precedence, parser cross-checks, serialization
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("final", "reason"),
    [
        (b'{"kind":"series"}', "json"),
        (b'{"kind":"series","coefficients":["0","1","1.5"]}', "scalar_syntax"),
        (b'{"kind":"series","coefficients":["0","1","1/0"]}', "division_by_zero"),
        (b'{"kind":"series","coefficients":["0","1","2"]}</final><final>', "final_tags"),
        (b"\xff", "encoding"),
        (b" " * 4097, "bounds"),
        (b'{"kind":"matrix_series","coefficients":[]}', "json"),
    ],
)
def test_format_invalid_states(final, reason):
    result = annotate(p1(["0", "2"], [["1", "1"], ["1", "3"]], 0), final)
    assert (result.state, result.reason, result.ticks) == ("format_invalid", reason, None)
    assert result.truth is not None and result.candidate is None and not result.reachable_ticks


def test_fixed_literal_parser_cross_checks():
    cubic = p1(["0", "2"], [["1", "1"], ["1", "3"]], 0)
    for literals in (
        ["0", "1", "-1/2"],
        ["0*7", "(1)+0", "-(1/2)"],
        ["0", "2/2", "-2**-1"],
        ["-0", "3/3", "(-1)/(2)"],
    ):
        result = annotate(cubic, series_final(literals))
        assert [v for _, v in result.candidate] == [0, 1, Fraction(-1, 2)], literals
        assert result.ticks == 4


def test_unavailable_precedes_format_and_supplied_truth_checks():
    cubic = p1(["0", "2"], [["1", "1"], ["1", "3"]], 0)
    truth = derive_truth(cubic)
    ok = annotate(cubic, b"bad", expected_truth=truth, reference_id="role-ref-1")
    assert ok.state == "format_invalid" and ok.reference_id == "role-ref-1"
    wrong = tuple((k, v + 1 if k == (2, 0, 0) else v) for k, v in truth)
    mismatch = annotate(cubic, series_final(["0", "1", "-1/2"]), expected_truth=wrong)
    assert (mismatch.state, mismatch.reason) == ("unavailable", "supplied_truth_mismatch")
    assert mismatch.truth == truth and mismatch.supplied_truth == wrong and mismatch.ticks is None
    with pytest.raises(ContractError):
        annotate(cubic, b"bad", expected_truth=tuple((k, float(v)) for k, v in truth))
    with pytest.raises(ContractError):
        annotate(cubic, b"bad", expected_truth=truth[:2])


def test_trusted_input_errors_raise_never_grade():
    with pytest.raises(ContractError):
        annotate(object(), b"{}")  # type: ignore[arg-type]
    good = p1(["0", "2"], [["1", "1"], ["1", "3"]], 0)
    forged = P1Problem.model_construct(
        **{**dict(good), "target": 1, "h0_diagonal": (q("0"), q("0"))}
    )
    with pytest.raises(ContractError):
        annotate(forged, series_final(["0", "1", "-1/2"]))
    with pytest.raises(ContractError):
        derive_truth(forged)
    with pytest.raises(ContractError):
        annotate(good, b"{}", reference_id=7)  # type: ignore[arg-type]


def test_derived_truth_beyond_answer_bounds_is_unavailable(monkeypatch):
    # Corpus problem only; an oversized derived value is injected (no new physics problem).
    cubic = p1(["0", "2"], [["1", "1"], ["1", "3"]], 0)
    huge = Fraction(2**257)
    monkeypatch.setattr(
        ia, "_p1_truth", lambda _: {(0, 0, 0): Fraction(0), (1, 0, 0): Fraction(1), (2, 0, 0): huge}
    )
    result = annotate(cubic, series_final(["0", "0", "0"]))
    assert (result.state, result.reason, result.ticks) == ("unavailable", "answer_bounds", None)


def test_serialization_is_exact_and_deterministic():
    result = annotate(
        sw(*SW3),
        matrix_final(
            [[["0", "0"], ["0", "0"]], [["1", "0"], ["0", "-1"]], [["-1/2", "-1"], ["-1", "0"]]]
        ),
    )
    data = json.loads(result.to_json_bytes())
    assert data["score"] == "1/2" and data["ticks"] == 2
    assert data["truth"][8] == [[2, 0, 0], "-1/2"]
    assert (
        result.to_json_bytes()
        == annotate(
            sw(*SW3),
            matrix_final(
                [[["0", "0"], ["0", "0"]], [["1", "0"], ["0", "-1"]], [["-1/2", "-1"], ["-1", "0"]]]
            ),
        ).to_json_bytes()
    )
    assert set(data) >= {
        "state",
        "reason",
        "truth",
        "candidate",
        "mandatory",
        "essential",
        "secondary",
        "zero",
        "exact",
        "critical_predicates",
        "reachable_ticks",
    }
