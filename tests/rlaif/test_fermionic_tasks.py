from collections import Counter
from fractions import Fraction

from tools.rlaif.fermionic_tasks import (
    input_pair_identity,
    make_screen,
    matrix_elements,
    normal_word,
    structural_identity,
)


def test_fermionic_contraction_cross_mode_sign_and_nilpotency() -> None:
    assert dict(normal_word((3, 0))) == {(): 1, (0, 3): -1}
    assert dict(normal_word((4, 0))) == {(0, 4): -1}
    assert dict(normal_word((1, 0))) == {(0, 1): -1}
    assert not normal_word((1, 1))
    assert matrix_elements({(3, 0): Fraction(1)}) == matrix_elements(
        {(): Fraction(1), (0, 3): Fraction(-1)}
    )


def test_frozen_screen_has_three_distinct_difficulty_strata_and_zero_controls() -> None:
    tasks, refs, rank = make_screen()
    assert len({task.prompt for task in tasks}) == len(tasks) == len(refs) == 24
    assert rank == 64
    assert Counter(row["word_length"] for row in refs.values()) == {4: 8, 6: 8, 8: 8}
    assert Counter(row["word_length"] for row in refs.values() if row["answer"] == "0") == {
        4: 2,
        6: 2,
        8: 2,
    }


def test_confirmation_uses_fresh_length_four_problems_and_explicit_last_line() -> None:
    initial, _, _ = make_screen()
    tasks, refs, rank = make_screen(confirmation=True)
    assert len(tasks) == len(refs) == 32
    assert rank == 64 and {row["word_length"] for row in refs.values()} == {4}
    assert sum(row["answer"] == "0" for row in refs.values()) == 8
    initial_problems = {task.prompt.split("has coefficient zero.")[0] for task in initial}
    assert all(
        task.prompt.split("has coefficient zero.")[0] not in initial_problems for task in tasks
    )
    assert all("Stop immediately after the closing tag" in task.prompt for task in tasks)


def test_structural_identity_accounts_for_reordering_signs_and_scaling() -> None:
    original = {(0, 1, 3, 5): Fraction(3), (0, 3): Fraction(2)}
    relabeled_and_scaled = {(0, 1, 4, 5): Fraction(6), (1, 4): Fraction(-4)}
    assert structural_identity(original, (0, 3)) == structural_identity(
        relabeled_and_scaled, (1, 4)
    )


def test_holdout_input_pairs_exclude_relabeling_and_hermitian_conjugates() -> None:
    original = ((0, 4, 1, 3), (4, 0, 1, 3))
    adjoint_reordered_and_relabeled = ((1, 3, 4, 0), (1, 3, 0, 4))
    unrelated = ((0, 4, 2, 3), (4, 0, 1, 3))
    assert input_pair_identity(original) == input_pair_identity(adjoint_reordered_and_relabeled)
    assert input_pair_identity(original) != input_pair_identity(unrelated)
