"""Offline exact component rubric, independently implemented from frozen rules.

This module neither constructs judge requests nor supplies runtime rewards.
"""

from fractions import Fraction
from pathlib import Path
from typing import Any

from cmt_rl.private_rubric_contracts import (
    ComponentTrace,
    ExactMap,
    Key,
    Problem,
    RubricAnnotation,
    RubricSpec,
    VerifiedTruth,
    canonical,
    digest,
    problem_bytes,
)
from cmt_rl.private_truth_worker import complete_map, parse_final, require_authority
from cmt_verifier.contracts import ContractError
from cmt_verifier.operator_contracts import OperatorProblem
from cmt_verifier.p1_contracts import P1Problem
from cmt_verifier.rational import CandidateInvalid
from cmt_verifier.sw_contracts import SWProblem


def coordinates(problem: Problem) -> tuple[Key, ...]:
    if isinstance(problem, P1Problem):
        return tuple((i, 0, 0) for i in range(3))
    if isinstance(problem, SWProblem):
        return tuple((o, i, j) for o in range(3) for i in range(2) for j in range(2))
    return tuple(
        (e, p, q)
        for e in range(1 if problem.task == "normal_order" else 2)
        for p in range(5)
        for q in range(5 - p)
    )


def _map(problem: Problem, values: ExactMap) -> dict[Key, Fraction]:
    if (
        type(values) is not tuple
        or tuple(k for k, _ in values) != coordinates(problem)
        or any(type(v) is not Fraction for _, v in values)
    ):
        raise ContractError("Pure component evaluator requires complete ordered Fraction maps")
    return dict(values)


def commuting_baseline(problem: OperatorProblem) -> dict[Key, Fraction]:
    baseline = dict.fromkeys(coordinates(problem), Fraction(0))
    for term in problem.input_terms:
        key = (0, term.word.count("adag"), term.word.count("a"))
        baseline[key] += term.coefficient.as_fraction()
    return baseline


def alternative_maps(problem: Problem, truth: dict[Key, Fraction]) -> tuple[ExactMap, ...]:
    alternatives: list[dict[Key, Fraction]] = []
    if isinstance(problem, SWProblem):
        for permutation in ((0, 1), (1, 0)):
            for signs in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
                alternatives.append(
                    {
                        (o, i, j): signs[i] * signs[j] * truth[(o, permutation[i], permutation[j])]
                        for o, i, j in truth
                    }
                )
    elif isinstance(problem, OperatorProblem):
        if problem.task == "normal_order":
            alternatives.append(commuting_baseline(problem))
        else:
            wrong = truth.copy()
            key = (1, 0, 1) if problem.task == "hp_plus" else (1, 1, 0)
            wrong[key] -= Fraction(1, 4)
            alternatives.append(wrong)
    return tuple(
        sorted({tuple((k, a[k]) for k in coordinates(problem)) for a in alternatives if a != truth})
    )


def evaluate_components(
    problem: Problem, true_values: ExactMap, candidate_values: ExactMap
) -> tuple[int, ComponentTrace, tuple[str, ...], tuple[str, ...], tuple[int, ...]]:
    """Pure manual-trace entry. It grants no certification or annotation authority."""
    truth, candidate = _map(problem, true_values), _map(problem, candidate_values)
    keys = coordinates(problem)
    mandatory: set[Key] = set()
    essential: set[Key] = set()
    secondary: set[Key] = set()
    if isinstance(problem, P1Problem):
        mandatory.add((0, 0, 0))
        if truth[(2, 0, 0)]:
            essential.add((2, 0, 0))
        if truth[(1, 0, 0)]:
            secondary.add((1, 0, 0))
    elif isinstance(problem, SWProblem):
        mandatory = {key for key in keys if key[0] == 0}
        essential = {key for key in keys if key[0] == 2 and truth[key]}
        secondary = {key for key in keys if key[0] == 1 and truth[key]}
    elif problem.task == "normal_order":
        baseline = commuting_baseline(problem)
        essential = {key for key in keys if truth[key] and truth[key] != baseline[key]}
        secondary = {key for key in keys if truth[key] and truth[key] == baseline[key]}
    else:
        essential = {key for key in keys if truth[key]}
    zero = set(keys) - mandatory - essential - secondary

    def independent(key: Key) -> bool:
        return not isinstance(problem, SWProblem) or key[1] <= key[2]

    core = sorted(key for key in essential if independent(key))
    exact = {key for key in keys if truth[key] == candidate[key]}
    m, k = len(core), sum(key in exact for key in core)
    trace = ComponentTrace(
        coordinates=keys,
        mandatory=tuple(sorted(mandatory)),
        essential=tuple(sorted(essential)),
        secondary=tuple(sorted(secondary)),
        zero=tuple(sorted(zero)),
        exact=tuple(sorted(exact)),
        independent_essential_count=m,
        independent_essential_exact=k,
    )
    hp = isinstance(problem, OperatorProblem) and problem.task != "normal_order"
    reachable = tuple(
        sorted(
            {0, 4}
            | ({2} if m >= 2 and not hp else set())
            | ({1} if m >= 3 and not hp else set())
            | ({3} if m and secondary and not hp else set())
        )
    )
    if len(exact) == len(keys):
        return 4, trace, ("all_exact",), (), reachable
    critical: list[str] = []
    if not mandatory <= exact:
        critical.append("mandatory_identity")
    if isinstance(problem, SWProblem) and any(
        candidate[(o, 0, 1)] != candidate[(o, 1, 0)] for o in range(3)
    ):
        critical.append("matrix_asymmetry")
    if any(truth[key] * candidate[key] < 0 for key in keys if truth[key]):
        critical.append("opposite_sign")
    if any(candidate[key] for key in zero):
        critical.append("required_zero_or_spurious")
    if candidate_values in alternative_maps(problem, truth):
        critical.append("differing_public_alternative")
    if critical:
        return 0, trace, ("critical_error",), tuple(critical), reachable
    if hp or not m:
        return 0, trace, ("binary_or_no_core",), (), reachable
    if not k:
        return 0, trace, ("no_exact_core",), (), reachable
    if k == m:
        wrong = secondary - exact
        if wrong and all(candidate[key] * truth[key] > 0 for key in wrong):
            return 3, trace, ("same_sign_secondary_only",), (), reachable
    elif secondary <= exact:
        return (1 if 3 * k <= m else 2), trace, ("partial_exact_core",), (), reachable
    return 0, trace, ("ineligible_partial",), (), reachable


def grader_source_digest() -> str:
    root = Path(__file__).parent
    return digest(
        canonical(
            {
                name: digest((root / name).read_bytes())
                for name in ("private_rubric.py", "private_rubric_contracts.py")
            }
        )
    )


def grade_private(
    problem: Problem,
    candidate_final_json: bytes,
    truth: VerifiedTruth,
    frozen_rubric: RubricSpec | None = None,
) -> RubricAnnotation:
    require_authority(problem, truth)
    rubric = RubricSpec.model_validate(frozen_rubric if frozen_rubric is not None else RubricSpec())
    if type(candidate_final_json) is not bytes:
        raise ContractError("Candidate final must be exact bytes")
    common: dict[str, Any] = dict(
        rubric_sha256=digest(rubric.model_dump_json().encode()),
        problem_sha256=digest(problem_bytes(problem)),
        truth_sha256=digest(truth.proposed_json),
        candidate_sha256=digest(candidate_final_json),
        source_sha256=grader_source_digest(),
        certificate_sha256=digest(truth.certificate.model_dump_json().encode()),
    )
    try:
        parsed = complete_map(problem, parse_final(problem, candidate_final_json))
    except CandidateInvalid as exc:
        return RubricAnnotation(
            **common,
            state="format_rejected",
            judge_eligible=False,
            ticks=None,
            trace=None,
            reasons=(str(exc.reason),),
            critical_predicates=(),
            reachable_ticks=(),
        )
    ticks, trace, reasons, critical, reachable = evaluate_components(
        problem, truth.coefficients, parsed
    )
    return RubricAnnotation(
        **common,
        state="graded",
        judge_eligible=True,
        ticks=ticks,
        trace=trace,
        reasons=reasons,
        critical_predicates=critical,
        reachable_ticks=reachable,
    )
