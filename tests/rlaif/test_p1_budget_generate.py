"""Check that parallel screening preserves complete groups and global offsets."""

import pytest


def test_budget_shards_match_serial_batches():
    pytest.importorskip("torch")
    from tools.rlaif.p1_budget_generate import blocks

    cases = list(range(7))
    serial = list(blocks(cases, 12, 0, 1))
    assert serial == [(0, [0, 1, 2]), (12, [3, 4, 5]), (24, [6])]
    assert sorted(batch for gpu in range(2) for batch in blocks(cases, 12, gpu, 2)) == serial
