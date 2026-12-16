"""Specific CPU checks for reservation masks, the loss, and fresh metadata selection."""

from dataclasses import replace

import pytest

try:
    import torch
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    pytest.skip("Requires PyTorch", allow_module_level=True)

from tools.student_feasibility import gpu_kernel_14b as kernel
from tools.student_rlvr_reserved import selection
from tools.student_rlvr_reserved.trajectories import MARKERS, ReservedSlot
from tools.student_rollout_screen import pairing


def sample(ids, *, inserted, truncated=True):
    return ReservedSlot(
        "slot",
        "group",
        "p1",
        0,
        "task",
        "request",
        (MARKERS.open_id, 3),
        ids,
        truncated,
        7,
        19,
        inserted,
    )


def test_only_forced_targets_are_masked_and_context_is_exact():
    ids = (3,) * 3840 + MARKERS.close + (MARKERS.close[0],) + (4,) * 253
    slot = sample(ids, inserted=True)
    return_ids, active = slot.training_ids()
    assert return_ids is ids
    assert [i for i, enabled in enumerate(active) if not enabled] == [3840, 3841]
    assert active[3842]
    with pytest.raises(ValueError, match="does not match"):
        replace(slot, inserted_close=False).training_ids()
    with pytest.raises(ValueError, match="exact forced close"):
        replace(slot, completion_ids=(3,) * 4096).training_ids()

    naturally_closed = sample((3, *MARKERS.close) + (4,) * 4093, inserted=False)
    assert all(naturally_closed.training_ids()[1])
    eos = sample((4, pairing.EOS[0]), inserted=False, truncated=False)
    assert all(eos.training_ids()[1])


def test_mask_controls_likelihood_kl_and_loss_normalization():
    ids = (3,) * 3840 + MARKERS.close + (4,) * 254
    tokens, mask = sample(ids, inserted=True).training_ids()
    window = slice(3839, 3844)
    targets = torch.tensor([tokens[window]], dtype=torch.long)
    mask = torch.tensor([mask[window]], dtype=torch.bool)
    # Forced IDs are outside this tiny vocabulary and would fail if scored.
    head = torch.nn.Linear(3, 8, dtype=torch.float64).requires_grad_(False)
    hidden = torch.arange(15, dtype=torch.float64).reshape(1, 5, 3).div(15).requires_grad_(True)
    with torch.no_grad():
        old = kernel.completion_logps(head, hidden, targets, mask)
        ref = kernel.completion_logps(head, hidden * 0.5, targets, mask)
        assert torch.count_nonzero(old[~mask]) == torch.count_nonzero(ref[~mask]) == 0
        expected = kernel.objective(old[mask], old[mask], ref[mask], torch.tensor(0.5)).sum() / 12
    loss, diag = kernel.backward_microbatch(
        hidden, head, targets, mask, old, ref, torch.tensor([0.5], dtype=torch.float64)
    )
    torch.testing.assert_close(loss, expected)
    assert diag["active_tokens"] == 3
    assert torch.count_nonzero(hidden.grad[~mask]) == 0
    assert torch.count_nonzero(hidden.grad[mask]) > 0


def test_fresh_balanced_exact_roles_and_shards():
    def row(family, partition, role, i):
        key = f"{family}-{partition}-{role}-{i}"
        return dict(
            example_id=key,
            leakage_group_id=key,
            family=family,
            partition=partition,
            development_role=role,
            predicate=selection.PREDICATES[family],
        )

    rows = [row(f, "train", None, i) for f in selection.PREDICATES for i in range(34)]
    rows += [
        row(f, "ml_development", "model_selection", i)
        for f in selection.PREDICATES
        for i in range(6)
    ]
    rows += [
        row(f, "ml_development", "calibration", i) for f in selection.PREDICATES for i in range(6)
    ]
    rows += [row(f, "test", None, 0) for f in selection.PREDICATES]
    excluded = {r["leakage_group_id"] for r in rows if r["example_id"].endswith("-0")}
    plan = selection.select(rows, excluded)
    assert plan == selection.select(rows[::-1], excluded)
    train = [g for u in plan["train"] for g in u]
    dev = plan["dev"]
    assert len({g["leakage_group_id"] for g in train + dev}) == 72
    assert all(g["leakage_group_id"] not in excluded for g in train + dev)
    assert all(g["partition"] == "train" and g["development_role"] is None for g in train)
    assert all(
        g["partition"] == "ml_development" and g["development_role"] == "model_selection"
        for g in dev
    )
    for u in plan["train"]:
        assert [(g["family"], g["gpu_index"]) for g in u] == [
            ("p1", 0),
            ("p1", 1),
            ("normal_order", 0),
            ("normal_order", 1),
        ]
    for family in selection.PREDICATES:
        for gpu in range(2):
            assert sum(g["family"] == family and g["gpu_index"] == gpu for g in dev) == 2
    depleted = excluded | {g["leakage_group_id"] for g in dev if g["family"] == "p1"}
    with pytest.raises(ValueError, match="fresh dev/p1 quota shortfall"):
        selection.select(rows, depleted)
