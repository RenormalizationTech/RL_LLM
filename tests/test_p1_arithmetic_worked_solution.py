"""Synthetic wire-format, arithmetic, and oracle checks for the P1 variant."""

import json
from fractions import Fraction

import pytest

from cmt_rl import p1_arithmetic_worked_solution as arithmetic
from cmt_rl.p1_worked_solution import render_p1_training_example
from cmt_verifier import CompletionInput, ContractError, SeriesRequest, verify_series
from cmt_verifier.p1_contracts import P1Problem, RationalComplex, exact
from cmt_verifier.p1_oracle import check_energy_series
from cmt_verifier.perturbation import public_prompt, series_final


def _complex(real: int | Fraction, imag: int | Fraction = 0) -> RationalComplex:
    return RationalComplex(real=exact(real), imag=exact(imag))


def _problem() -> P1Problem:
    zero = _complex(0)
    left = _complex(Fraction(3, 2), Fraction(-1, 2))
    right = _complex(Fraction(1, 2), 1)
    return P1Problem(
        problem_id="p1-arithmetic-synthetic",
        dimension=4,
        basis=("left", "target", "right", "spectator"),
        h0_diagonal=tuple(exact(value) for value in (Fraction(-3, 2), Fraction(1, 2), 2, 3)),
        v=(
            (zero, left.conjugate(), zero, zero),
            (left, _complex(Fraction(-2, 3)), right, zero),
            (zero, right.conjugate(), zero, zero),
            (zero, zero, zero, zero),
        ),
        target=1,
    )


def test_channel_wire_format_and_independent_exact_recalculation() -> None:
    problem = _problem()
    example = arithmetic.render_p1_arithmetic_training_example(problem)
    lines = [line for line in example.worked_answer.splitlines() if line.startswith("P1_CHANNEL ")]
    assert lines[0] == (
        'P1_CHANNEL {"m":0,"e0":"1/2","em":"-3/2","re_v":"3/2","im_v":"-1/2",'
        '"gap":"2","norm_squared":"5/2","contribution":"5/4","running_sum":"5/4"}'
    )
    rows = [json.loads(line.removeprefix("P1_CHANNEL ")) for line in lines]
    assert [row["m"] for row in rows] == [0, 2, 3]
    assert [row["gap"] for row in rows] == ["2", "-3/2", "-5/2"]
    assert [row["contribution"] for row in rows] == ["5/4", "-5/6", "0"]
    assert [row["running_sum"] for row in rows] == ["5/4", "5/12", "5/12"]

    running = Fraction()
    n = problem.target
    for row in rows:
        m = row.pop("m")
        assert type(m) is int
        assert set(row) == {
            "e0",
            "em",
            "re_v",
            "im_v",
            "gap",
            "norm_squared",
            "contribution",
            "running_sum",
        }
        values = {key: Fraction(value) for key, value in row.items()}
        assert row == {key: str(value) for key, value in values.items()}
        assert values["e0"] == problem.h0_diagonal[n].as_fraction()
        assert values["em"] == problem.h0_diagonal[m].as_fraction()
        assert values["re_v"] == problem.v[n][m].real.as_fraction()
        assert values["im_v"] == problem.v[n][m].imag.as_fraction()
        assert values["gap"] == values["e0"] - values["em"]
        assert values["norm_squared"] == values["re_v"] ** 2 + values["im_v"] ** 2
        assert values["contribution"] == values["norm_squared"] / values["gap"]
        running += values["contribution"]
        assert values["running_sum"] == running
    assert running == Fraction(5, 12)


def test_variant_keeps_control_prompt_and_oracle_certified_canonical_final() -> None:
    problem = _problem()
    example = arithmetic.render_p1_arithmetic_training_example(problem)
    control = render_p1_training_example(problem)
    expected = (exact(Fraction(1, 2)), exact(Fraction(-2, 3)), exact(Fraction(5, 12)))
    final = series_final(expected)
    assert example == arithmetic.render_p1_arithmetic_training_example(problem)
    assert example.prompt == control.prompt == public_prompt(problem)
    assert "P1_CHANNEL" not in example.prompt and final not in example.prompt
    assert example.worked_answer != control.worked_answer
    assert example.worked_answer.splitlines()[-1] == control.worked_answer.splitlines()[-1] == final
    assert example.worked_answer.count("<final>") == example.worked_answer.count("</final>") == 1
    assert check_energy_series(problem, expected).accepted
    request = SeriesRequest(
        request_id="p1-arithmetic",
        problem_id=problem.problem_id,
        group_id="synthetic",
        sample_id="synthetic",
        reference=expected,
    )
    result = verify_series(request, CompletionInput(raw=example.worked_answer.encode()))
    assert result.status == "correct" and result.coefficients == expected


def test_rejected_oracle_result_prevents_emitting_target(monkeypatch: pytest.MonkeyPatch) -> None:
    problem = _problem()
    wrong = (exact(Fraction(1, 2)), exact(Fraction(-2, 3)), exact(0))
    rejection = check_energy_series(problem, wrong)
    assert not rejection.accepted
    monkeypatch.setattr(arithmetic, "check_energy_series", lambda *_: rejection)
    with pytest.raises(ContractError, match="characteristic-polynomial certification"):
        arithmetic.render_p1_arithmetic_training_example(problem)
