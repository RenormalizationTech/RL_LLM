from fractions import Fraction

import pytest

from cmt_rl.p1_development import DevelopmentConfig, generate_problem
from cmt_rl.p1_worked_solution import render_p1_training_example
from tools.build_sft_p1_rank import audit_channels


def test_rendered_p1_channel_audit_detects_wrong_gap_and_missing_channel() -> None:
    example = generate_problem(DevelopmentConfig(seed=73456), 0)
    answer = render_p1_training_example(example.problem).worked_answer
    e2 = example.private_reference.coefficients[2].as_fraction()
    audit_channels(example.problem, answer, e2)

    channel = next(line for line in answer.splitlines() if line.startswith("m = "))
    mutated = answer.replace(channel, channel.replace("; |V[", "0; |V[", 1), 1)
    with pytest.raises(ValueError, match="Incorrect displayed P1 arithmetic"):
        audit_channels(example.problem, mutated, e2)
    with pytest.raises(ValueError, match="Incomplete"):
        audit_channels(example.problem, answer.replace(channel + "\n", "", 1), e2)


def test_rendered_p1_channel_audit_rejects_wrong_total() -> None:
    example = generate_problem(DevelopmentConfig(seed=73456), 1)
    answer = render_p1_training_example(example.problem).worked_answer
    final = example.private_reference.coefficients[2].as_fraction()
    with pytest.raises(ValueError, match="Incomplete or inconsistent"):
        audit_channels(example.problem, answer, final + Fraction(1))
