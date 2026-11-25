"""Check the printed numerical traces for the SW and normal-order SFT families."""

from fractions import Fraction

from cmt_verifier.operator_contracts import OperatorProblem, validate_operator_problem
from cmt_verifier.operators import _rewrite, operator_final, operator_reference
from cmt_verifier.schrieffer_wolff import matrix_series_final, sw_reference
from cmt_verifier.sw_contracts import SWProblem, validate_sw_problem


def _series_text(values: dict[tuple[int, int], Fraction]) -> str:
    return (
        " + ".join(f"({value})*adag^{p}*a^{q}" for (p, q), value in sorted(values.items()) if value)
        or "0"
    )


def audit_normal_order_steps(problem: OperatorProblem, worked: str) -> None:
    """Use the established adjacent-pair rewrite to audit each prefix expansion."""
    problem = validate_operator_problem(problem)
    if problem.task != "normal_order":
        raise ValueError("Normal-order audit requires a normal-order problem")
    expected: list[str] = []
    for index, term in enumerate(problem.input_terms, start=1):
        word = term.word
        for size in range(1, len(word) + 1):
            prefix = word[:size]
            normal = {key: Fraction(n) for key, n in _rewrite(prefix, [128]).items()}
            expected.append(
                f"Input term {index}, prefix {'*'.join(prefix)} = {_series_text(normal)}."
            )
        scale = term.coefficient.as_fraction()
        scaled = {key: scale * n for key, n in _rewrite(word, [128]).items()}
        expected.append(f"Apply input coefficient {scale} to term {index}: {_series_text(scaled)}.")
    reference = operator_reference(problem)
    combined = {(v.p, v.q): v.coefficient.as_fraction() for v in reference.terms}
    expected.append(f"Combine like monomials: {_series_text(combined)}.")
    dynamic = ("Input term ", "Apply input coefficient ", "Combine like monomials: ")
    actual = [line for line in worked.splitlines() if line.startswith(dynamic)]
    if actual != expected or worked.splitlines()[-1:] != [operator_final(reference.terms)]:
        raise ValueError("Normal-order trace or final disagrees with independent prefix checks")


def _matrix(values: tuple[Fraction, Fraction, Fraction, Fraction]) -> str:
    a, b, c, d = values
    return f"[[{a}, {b}], [{c}, {d}]]"


def audit_sw_steps(problem: SWProblem, worked: str) -> None:
    """Recompute all displayed SW gaps and contributions from the typed problem."""
    p = validate_sw_problem(problem)
    i, j = p.retained
    energy = tuple(value.as_fraction() for value in p.h0_diagonal)
    v = tuple(tuple(value.as_fraction() for value in row) for row in p.v)
    c0 = _matrix((energy[i], Fraction(0), Fraction(0), energy[j]))
    c1 = _matrix((v[i][i], v[i][j], v[j][i], v[j][j]))
    expected = [
        f"Use retained order ({i}, {j}) ({p.basis[i]}, {p.basis[j]}) for both rows and columns.",
        f"The retained blocks give C0 = (H0)_PP = {c0} and C1 = V_PP = {c1}.",
    ]
    total_diag_i = total_offdiag = total_diag_j = Fraction(0)
    for q in p.eliminated:
        a, b = energy[i] - energy[q], energy[j] - energy[q]
        expected.append(f"For q = {q} ({p.basis[q]}), the signed gaps are")
        expected.extend(
            (
                f"E_{i} - E_{q} = ({energy[i]}) - ({energy[q]}) = {a}.",
                f"E_{j} - E_{q} = ({energy[j]}) - ({energy[q]}) = {b}.",
            )
        )
        diag_i = v[i][q] ** 2 / a
        offdiag = v[i][q] * v[q][j] * (a + b) / (2 * a * b)
        diag_j = v[j][q] ** 2 / b
        for u, w, first, second, value in (
            (i, i, a, a, diag_i),
            (i, j, a, b, offdiag),
            (j, j, b, b, diag_j),
        ):
            expected.append(
                f"C2_q[{u},{w}] = (({v[u][q]})*({v[q][w]})/2)*"
                f"(1/({first}) + 1/({second})) = {value}."
            )
        contribution = _matrix((diag_i, offdiag, offdiag, diag_j))
        expected.append(f"The q = {q} contribution in retained order is {contribution}.")
        total_diag_i += diag_i
        total_offdiag += offdiag
        total_diag_j += diag_j
    total = _matrix((total_diag_i, total_offdiag, total_offdiag, total_diag_j))
    expected.append(f"Sum the eliminated-state contributions to get C2 = {total}.")
    dynamic = (
        "Use retained order ",
        "The retained blocks give ",
        "For q = ",
        "E_",
        "C2_q[",
        "The q = ",
        "Sum the eliminated-state contributions ",
    )
    actual = [line for line in worked.splitlines() if line.startswith(dynamic)]
    if actual != expected or worked.splitlines()[-1:] != [
        matrix_series_final(sw_reference(p).coefficients)
    ]:
        raise ValueError("SW trace or final disagrees with independent displayed-step checks")
