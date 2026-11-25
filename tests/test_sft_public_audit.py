"""Checks for prompt overlap evidence and transitive grouping before SFT allocation."""

from tools.audit_sft_public import Pair, Prompt, candidate_pair, connected_groups


def test_normalization_can_flag_short_exact_prompt_duplicates() -> None:
    a = Prompt.from_text(1, "Find X².")
    b = Prompt.from_text(2, "find  x2 .")
    assert candidate_pair(a, b) == Pair(1, 2, True, 1, 1.0, 1.0)


def test_a_short_shared_phrase_is_not_a_near_duplicate() -> None:
    a = Prompt.from_text(1, "Solve this system for its energy.")
    b = Prompt.from_text(2, "Solve this system for its partition function.")
    assert candidate_pair(a, b) is None


def test_sensitivity_catches_format_and_integer_variants() -> None:
    a = Prompt.from_text(1, r"Find \left(\dfrac{x}{3}\right)", normalize_latex=True)
    b = Prompt.from_text(2, r"Find (\frac{x}{4})", normalize_latex=True)
    pair = candidate_pair(a, b)
    assert pair is not None and pair.normalized_exact


def test_unlabeled_prompt_can_link_two_labeled_rows_transitively() -> None:
    pairs = [Pair(2, 3, False, 12, 0.25, 0.5), Pair(1, 2, False, 12, 0.25, 0.5)]
    assert connected_groups([1, 2, 3, 4], pairs, {1, 3, 4}) == [[1, 3], [4]]
