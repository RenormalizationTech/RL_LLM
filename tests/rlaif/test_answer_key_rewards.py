from fractions import Fraction

import pytest

from tools.rlaif.answer_key_rewards import agree, binary_reward, reward_group
from tools.student_rl14b.contracts import PendingUpdate


def test_independent_teacher_agreement_is_numeric() -> None:
    assert agree("steps\n<final>-2/6</final>", "<final>1/-3</final>\n") == Fraction(-1, 3)
    assert agree("<final>1/3</final>", "<final>-1/3</final>") is None
    assert agree("<final>1/3</final>", "An answer without its final block: 1/3") is None
    assert agree(None, "<final>1/3</final>") is None
    assert agree("<final>0/0</final>", "<final>0/0</final>") is None


def test_missing_keys_abstain_and_incomplete_student_responses_score_zero() -> None:
    key = Fraction(2, 3)
    assert binary_reward("<final>4/6</final>", False, key) == 1.0
    assert binary_reward("<final>4/6</final>", True, key) == 0.0
    assert binary_reward("<final>5/6</final>", False, key) == 0.0
    assert binary_reward("<final>2/3", False, key) == 0.0
    with pytest.raises(PendingUpdate, match="key is unavailable"):
        reward_group([], [], None, "unused")
