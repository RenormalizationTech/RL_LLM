"""Independent installed S1 audit on frozen existing software anchors only."""

import hashlib
import json
import sys
from dataclasses import replace
from fractions import Fraction as F
from pathlib import Path

from audit_component_rubric import Trace, grade, sw_alternatives

from cmt_rl.private_fixture_transforms import enumerate_slot_transforms
from cmt_rl.private_rubric import grade_private
from cmt_rl.private_rubric_contracts import RubricSpec, TruthIdentity, VerifiedTruth
from cmt_rl.private_truth_worker import certify_proposed_truth
from cmt_verifier.contracts import ContractError
from cmt_verifier.operator_contracts import OperatorProblem, WeightedWord
from cmt_verifier.p1_contracts import P1Problem, RationalComplex, exact
from cmt_verifier.rational import parse_completion
from cmt_verifier.sw_contracts import SWProblem


def problem_for(row):
    a = row["anchor"]
    if row["family"] == "operator":
        task = a["task"]
        if task == "hp_order1":
            task = {"Splus/sqrt(2S)": "hp_plus", "Sminus/sqrt(2S)": "hp_minus"}[a["operator"]]
            assert task == a["id"]
        return OperatorProblem(problem_id="pm-" + a["id"], task=task,
            input_terms=tuple(WeightedWord(coefficient=exact(F(t["coefficient"])),
                                          word=tuple(t["word"])) for t in a.get("input_terms", [])))
    common = dict(problem_id="pm-" + a["id"], dimension=len(a["h0_diagonal"]),
                  basis=tuple("b" + str(i) for i in range(len(a["h0_diagonal"]))),
                  h0_diagonal=tuple(exact(F(x)) for x in a["h0_diagonal"]))
    if row["family"] == "p1":
        return P1Problem(**common, target=a["target"],
            v=tuple(tuple(RationalComplex(real=exact(F(x))) for x in line) for line in a["v"]))
    return SWProblem(**common, retained=tuple(a["retained"]),
        v=tuple(tuple(exact(F(x)) for x in line) for line in a["v"]))


def values(problem, raw):
    kind = "series" if isinstance(problem, P1Problem) else (
        "matrix_series" if isinstance(problem, SWProblem) else "operator_polynomial")
    parsed = parse_completion(b"<final>" + raw + b"</final>", False, kind=kind,
        max_eta=0 if isinstance(problem, OperatorProblem) and problem.task == "normal_order" else 1)
    if isinstance(problem, P1Problem):
        return tuple(x.as_fraction() for x in parsed)
    if isinstance(problem, SWProblem):
        return tuple(x.as_fraction() for matrix in parsed for line in matrix for x in line)
    supplied = {t.key: t.coefficient.as_fraction() for t in parsed}
    return tuple(supplied.get((e, p, q), F(0))
        for e in range(1 if problem.task == "normal_order" else 2)
        for p in range(5) for q in range(5-p))


def independent_trace(problem, gold):
    if isinstance(problem, P1Problem):
        return Trace(gold, (2,) if gold[2] else (), (1,) if gold[1] else (), (0,))
    if isinstance(problem, SWProblem):
        return Trace(gold, tuple(i for i in (8, 9, 11) if gold[i]),
                     tuple(i for i in (4, 5, 7) if gold[i]), tuple(range(4)),
                     ((1, 2), (5, 6), (9, 10)), sw_alternatives(gold))
    if problem.task != "normal_order":
        return Trace(gold, binary=True)
    keys = tuple((p, q) for p in range(5) for q in range(5-p))
    baseline = {k: F(0) for k in keys}
    for term in problem.input_terms:
        baseline[(term.word.count("adag"), term.word.count("a"))] += term.coefficient.as_fraction()
    commuting = tuple(baseline[k] for k in keys)
    essential = tuple(i for i, x in enumerate(gold) if x and x != commuting[i])
    secondary = tuple(i for i, x in enumerate(gold) if x and x == commuting[i])
    return Trace(gold, essential, secondary, alternatives=(commuting,) if commuting != gold else ())


def main():
    assert Path(sys.prefix).name == ".venv-judge-fixture-s1-core"
    source = Path("results/reviews/judge_fixture_s1_pm_cases.json")
    fixture = json.loads(source.read_bytes())
    for p, expected in fixture["source_sha256"].items():
        assert hashlib.sha256(Path(p).read_bytes()).hexdigest() == expected, p
    truths, checked, transforms, unavailable = {}, [], [], []
    for row in fixture["cases"]:
        key = (row["family"], row["anchor"]["id"])
        if key not in truths:
            problem = problem_for(row)
            truth = certify_proposed_truth(problem, row["proposed_truth_final"].encode(),
                TruthIdentity(case_id="pm-" + key[1], purpose="manual_software"))
            assert type(truth) is VerifiedTruth, (key, truth)
            truths[key] = problem, truth, independent_trace(problem, values(problem, truth.proposed_json))
        problem, truth, trace = truths[key]
        raw = row["candidate_final"].encode()
        actual = grade_private(problem, raw, truth)
        ticks, _ = grade(trace, values(problem, raw))
        assert actual.state == "graded" and actual.ticks == ticks == row["expected_ticks"], (row, actual, ticks)
        assert actual.trace is not None
        parts = actual.trace.mandatory + actual.trace.essential + actual.trace.secondary + actual.trace.zero
        assert len(parts) == len(set(parts)) == len(trace.gold)
        checked.append(dict(case_id=row["case_id"], ticks=ticks))
    for key, (problem, truth, trace) in truths.items():
        for slot in ("exact", "equivalent", "critical", "partial25", "partial50", "partial75"):
            inventory = enumerate_slot_transforms(problem, truth, slot)
            assert len(inventory.attempts) <= 32
            for attempt in inventory.attempts:
                if attempt.annotation.state == "graded":
                    ticks, _ = grade(trace, values(problem, attempt.candidate_final_json))
                    assert ticks == attempt.annotation.ticks, (key, slot, attempt, ticks)
                    transforms.append(dict(anchor=key, slot=slot, index=attempt.index, ticks=ticks))
            if inventory.state == "selected":
                chosen = inventory.attempts[inventory.selected_index]
                assert chosen.eligible and chosen.annotation.ticks == {
                    "exact": 4, "equivalent": 4, "critical": 0,
                    "partial25": 1, "partial50": 2, "partial75": 3}[slot]
            else:
                assert inventory.selected_index is None and not any(x.eligible for x in inventory.attempts)
                unavailable.append(dict(anchor=key, slot=slot))
        for forged in (RubricSpec().model_copy(update={"version": "foreign"}),
                       RubricSpec().model_copy(update={"max_transform_attempts": 999})):
            try:
                grade_private(problem, truth.proposed_json, truth, forged)
            except (ValueError, ContractError):
                pass
            else:
                raise AssertionError("Forged frozen rubric accepted")
        try:
            copied = replace(truth)
        except TypeError:
            copied = None
        if copied is not None:
            try:
                grade_private(problem, truth.proposed_json, copied)
            except ContractError:
                pass
            else:
                raise AssertionError("Copied truth obtained authority")
    report = dict(status="passed", source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        frozen_cases_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        installed_private_source_sha256={
            name: hashlib.sha256((Path(sys.prefix) / "lib/python3.13/site-packages/cmt_rl" / name).read_bytes()).hexdigest()
            for name in ("private_rubric_contracts.py", "private_truth_worker.py",
                         "_private_truth_worker_entry.py", "private_rubric.py", "private_fixture_transforms.py")},
        certified_existing_anchors=len(truths), literal_cases=checked,
        independently_graded_transforms=transforms, infeasible_slots=unavailable,
        scope="Installed private software only; independent Fraction predicate audit and accepted parser. No production/model/GPU calls or new physics inputs.")
    with Path("results/reviews/judge_fixture_s1_pm_final_audit.json").open("x") as out:
        json.dump(report, out, indent=2)
        out.write("\n")
    print(json.dumps({"status": "passed", "literal_cases": len(checked),
                      "anchors": len(truths), "transforms": len(transforms),
                      "infeasible_slots": len(unavailable)}))


if __name__ == "__main__":
    main()
