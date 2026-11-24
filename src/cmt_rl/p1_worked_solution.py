"""Oracle-checked P1 training targets for trusted exact perturbation problems."""

from fractions import Fraction

from cmt_rl.sft_worked_solution import TrainingExample
from cmt_verifier.contracts import ContractError
from cmt_verifier.p1_contracts import P1Problem, validate_problem
from cmt_verifier.p1_oracle import check_energy_series
from cmt_verifier.perturbation import energy_reference, public_prompt, series_final


def render_p1_training_example(problem: P1Problem) -> TrainingExample:
    """Pair the unchanged public prompt with a certified visible derivation and final."""
    problem = validate_problem(problem)
    reference = energy_reference(problem)
    final = series_final(reference.coefficients)
    if not check_energy_series(problem, reference.coefficients).accepted:
        raise ContractError("P1 worked solution failed characteristic-polynomial certification")

    n = problem.target
    e0, e1, e2 = (value.as_fraction() for value in reference.coefficients)
    lines = [
        f"The target n = {n} ({problem.basis[n]}) has unperturbed energy e0 = {e0}.",
        "Write E_n(lambda) = e0 + lambda*e1 + lambda^2*e2 + O(lambda^3).",
        "Use intermediate normalization <n|psi_n(lambda)> = 1.",
        f"At first order, the target projection gives e1 = V[{n},{n}] = {e1}.",
        "For m != n, let gap_m = E_n^(0) - E_m^(0). The first-order amplitude is "
        "c_m^(1) = V[m,n]/gap_m.",
        "The second-order target projection gives e2 = sum_(m != n) V[n,m]*c_m^(1). "
        "Hermiticity gives V[m,n] = conjugate(V[n,m]), so each term is |V[n,m]|^2/gap_m.",
    ]
    terms: list[Fraction] = []
    for m, energy in enumerate(problem.h0_diagonal):
        if m == n:
            continue
        em = energy.as_fraction()
        gap = e0 - em
        coupling = problem.v[n][m]
        real, imag = coupling.real.as_fraction(), coupling.imag.as_fraction()
        norm_squared = real**2 + imag**2
        term = norm_squared / gap
        terms.append(term)
        lines.append(
            f"m = {m} ({problem.basis[m]}): gap_m = ({e0}) - ({em}) = {gap}; "
            f"|V[{n},{m}]|^2 = ({real})^2 + ({imag})^2 = {norm_squared}; "
            f"term = ({norm_squared})/({gap}) = {term}."
        )
    if sum(terms) != e2:
        raise ContractError("P1 worked terms do not sum to the certified second-order coefficient")
    signed_sum = " + ".join(f"({term})" for term in terms)
    lines.append(f"Summing the signed contributions, e2 = {signed_sum} = {e2}.")
    return TrainingExample(
        prompt=public_prompt(problem), worked_answer="\n".join([*lines, "", final])
    )
