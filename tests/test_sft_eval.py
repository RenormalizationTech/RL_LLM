import pytest

from cmt_rl.sft_eval import Judgment, summarize_paired


def test_paired_bounds_retain_malformed_truncated_and_unresolved_items() -> None:
    before = [
        Judgment("a", "x", "correct"),
        Judgment("b", "x", "unresolved"),
        Judgment("c", "y", "truncated"),
        Judgment("d", "z", "incorrect"),
    ]
    after = [
        Judgment("d", "z", "unresolved"),
        Judgment("c", "y", "correct"),
        Judgment("b", "x", "correct"),
        Judgment("a", "x", "malformed"),
    ]
    report = summarize_paired(
        before, after, expected_groups={"a": "x", "b": "x", "c": "y", "d": "z"}
    )
    assert (report.items, report.groups) == (4, 3)
    assert (report.resolved_pairs, report.resolved_gains, report.resolved_losses) == (2, 1, 1)
    assert report.before["truncated"] == report.after["malformed"] == 1
    assert report.accuracy_difference_bounds == (0.0, 0.5)


def test_paired_report_requires_exact_identity_coverage() -> None:
    before = [Judgment("a", "x", "correct")]
    with pytest.raises(ValueError, match="frozen evaluation IDs"):
        summarize_paired(before, [], expected_groups={"a": "x"})
    with pytest.raises(ValueError, match="frozen group IDs"):
        summarize_paired(before, [Judgment("a", "y", "correct")], expected_groups={"a": "x"})
    with pytest.raises(ValueError, match="duplicate"):
        summarize_paired(before, before * 2, expected_groups={"a": "x"})
