"""BCH-certified worked solutions for trusted fixed-basis SW problems."""

from collections.abc import Sequence
from fractions import Fraction

from cmt_rl.sft_worked_solution import TrainingExample
from cmt_verifier.contracts import ContractError
from cmt_verifier.schrieffer_wolff import matrix_series_final, sw_public_prompt, sw_reference
from cmt_verifier.sw_contracts import SWProblem, validate_sw_problem
from cmt_verifier.sw_oracle import check_sw_series


def _matrix_text(matrix: Sequence[Sequence[Fraction]]) -> str:
    return "[" + ", ".join("[" + ", ".join(map(str, row)) + "]" for row in matrix) + "]"


def render_sw_training_example(problem: SWProblem) -> TrainingExample:
    """Pair the public prompt with the ordered, independently certified SW target."""
    problem = validate_sw_problem(problem)
    reference = sw_reference(problem)
    final = matrix_series_final(reference.coefficients)
    if not check_sw_series(problem, reference.coefficients).accepted:
        raise ContractError("SW worked solution failed independent BCH certification")

    p = problem.retained
    energies = tuple(value.as_fraction() for value in problem.h0_diagonal)
    v = tuple(tuple(value.as_fraction() for value in row) for row in problem.v)
    c0, c1, c2 = (
        tuple(tuple(value.as_fraction() for value in row) for row in matrix)
        for matrix in reference.coefficients
    )
    lines = [
        f"Use retained order ({p[0]}, {p[1]}) ({problem.basis[p[0]]}, {problem.basis[p[1]]}) "
        "for both rows and columns.",
        "Write H_eff = C0 + lambda*C1 + lambda^2*C2 + O(lambda^3).",
        f"The retained blocks give C0 = (H0)_PP = {_matrix_text(c0)} "
        f"and C1 = V_PP = {_matrix_text(c1)}.",
        "Write S = lambda*S1 + lambda^2*S2 and split V into its block-diagonal part V_d "
        "and off-block part V_od. For exp(S)Hexp(-S), first-order off-block cancellation "
        "requires [S1,H0] = -V_od. Thus S1[i,q] = V[i,q]/(E_i - E_q) and "
        "S1[q,i] = -S1[i,q].",
        "At second order [S2,H0] and [S1,V_d] have zero PP blocks in the off-block gauge. "
        "The projected BCH term is C2 = (1/2)[S1,V_od]_PP.",
        "For retained indices i,j and each eliminated q, the contribution is "
        "C2_q[i,j] = (V[i,q]*V[q,j]/2)*(1/(E_i - E_q) + 1/(E_j - E_q)). "
        "Real symmetry gives C2_q[j,i] = C2_q[i,j].",
    ]
    total = [[Fraction(0), Fraction(0)] for _ in p]
    for q in problem.eliminated:
        gaps = tuple(energies[i] - energies[q] for i in p)
        lines.append(f"For q = {q} ({problem.basis[q]}), the signed gaps are")
        lines.extend(
            f"E_{i} - E_{q} = ({energies[i]}) - ({energies[q]}) = {gap}."
            for i, gap in zip(p, gaps, strict=True)
        )
        contribution = [[Fraction(0), Fraction(0)] for _ in p]
        for row, col in ((0, 0), (0, 1), (1, 1)):
            i, j = p[row], p[col]
            left, right = v[i][q], v[q][j]
            gap_i, gap_j = gaps[row], gaps[col]
            term = (left * right / 2) * (1 / gap_i + 1 / gap_j)
            contribution[row][col] = contribution[col][row] = term
            lines.append(
                f"C2_q[{i},{j}] = (({left})*({right})/2)*(1/({gap_i}) + 1/({gap_j})) = {term}."
            )
        lines.append(f"The q = {q} contribution in retained order is {_matrix_text(contribution)}.")
        for row in range(2):
            for col in range(2):
                total[row][col] += contribution[row][col]

    if tuple(tuple(row) for row in total) != c2:
        raise ContractError(
            "SW worked contributions do not sum to the certified second-order block"
        )
    lines.append(f"Sum the eliminated-state contributions to get C2 = {_matrix_text(total)}.")
    return TrainingExample(
        prompt=sw_public_prompt(problem), worked_answer="\n".join([*lines, "", final])
    )
