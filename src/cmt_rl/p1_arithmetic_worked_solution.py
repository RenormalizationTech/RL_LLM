"""P1 SFT variant with one independently checkable arithmetic line per channel.

Each line starts with `P1_CHANNEL ` followed by a JSON object. The integer
`m` is the zero-based full-basis index. Other fields are canonical rational
strings. Channels follow basis order, skipping the target, with a running sum
initialized to zero.
"""

import json
from fractions import Fraction

from pydantic import ValidationError

from cmt_rl.sft_worked_solution import TrainingExample
from cmt_verifier.contracts import ContractError
from cmt_verifier.p1_contracts import P1Problem, exact, validate_problem
from cmt_verifier.p1_oracle import check_energy_series
from cmt_verifier.perturbation import public_prompt, series_final

CHANNEL_PREFIX = "P1_CHANNEL "


def render_p1_arithmetic_training_example(problem: P1Problem) -> TrainingExample:
    """Render an arithmetic trace and certify the same coefficients used in its final."""
    problem = validate_problem(problem)
    n = problem.target
    e0 = problem.h0_diagonal[n].as_fraction()
    e1 = problem.v[n][n].real
    total = Fraction(0)
    lines = [
        f"Target n = {n}. Start the second-order sum at zero. For each other basis state, "
        "subtract its energy from e0, square and add the real and imaginary coupling "
        "components, then divide the squared norm by the signed gap."
    ]
    for m, energy in enumerate(problem.h0_diagonal):
        if m == n:
            continue
        em = energy.as_fraction()
        coupling = problem.v[n][m]
        real, imag = coupling.real.as_fraction(), coupling.imag.as_fraction()
        gap = e0 - em
        norm_squared = real**2 + imag**2
        contribution = norm_squared / gap
        total += contribution
        channel = {
            "m": m,
            "e0": str(e0),
            "em": str(em),
            "re_v": str(real),
            "im_v": str(imag),
            "gap": str(gap),
            "norm_squared": str(norm_squared),
            "contribution": str(contribution),
            "running_sum": str(total),
        }
        lines.append(CHANNEL_PREFIX + json.dumps(channel, separators=(",", ":")))

    try:
        coefficients = (problem.h0_diagonal[n], e1, exact(total))
    except ValidationError as exc:
        raise ContractError("P1 arithmetic coefficient exceeds the rational bound") from exc
    final = series_final(coefficients)
    if not check_energy_series(problem, coefficients).accepted:
        raise ContractError("P1 arithmetic solution failed characteristic-polynomial certification")
    lines.append(f"The diagonal gives e1 = V[{n},{n}] = {e1.as_fraction()}. The running sum is e2.")
    return TrainingExample(
        prompt=public_prompt(problem), worked_answer="\n".join([*lines, "", final])
    )
