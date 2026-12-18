from dataclasses import replace
from itertools import pairwise

import pytest

pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("peft")

from peft import LoraConfig, get_peft_model  # noqa: E402

from tests.rlaif.test_p1_online import SETTINGS, base  # noqa: E402, F401
from tools.rlaif import p1_controls as campaign  # noqa: E402
from tools.rlaif import p1_controls_train as control  # noqa: E402
from tools.rlaif.p1_online import GATES  # noqa: E402
from tools.rlaif.p1_online_rollout import Rollout, Sample, sample_batch  # noqa: E402
from tools.rlaif.p1_online_train import OnlineTrainer  # noqa: E402
from tools.student_rl14b import state  # noqa: E402


def test_format_only_uses_all_parsed_uncapped_draws_and_skips_uniform_batches():
    usable = [{"usable": True, "exact": False}] * 16
    rewards, permutations = control.control_rewards("format-only", usable, {})
    assert rewards == [1] * 16 and permutations == []
    stats = control.control_stats(usable, [False] * 16, rewards)
    assert stats["skipped_uniform"] and stats["uniform_training_groups"] == 4
    assert stats["changed_labels"] == 16
    usable[0] = {"usable": False, "exact": False}
    rewards, _ = control.control_rewards("format-only", usable, {})
    stats = control.control_stats(usable, [True] + [False] * 15, rewards)
    assert rewards == [0] + [1] * 15
    assert not stats["skipped_uniform"] and stats["mixed_training_groups"] == 1
    assert stats["invalid_positives"] == stats["capped_positives"] == 0


def test_full_shuffle_keeps_the_multiset_and_can_assign_positives_to_invalids():
    grades = [{"usable": i < 2, "exact": i == 0} for i in range(4)] * 4
    caps = [False, False, True, False] * 4
    outcomes = set()
    for seed in range(40):
        slot = {"permutation_seeds": [seed] * 4}
        result, rows = control.control_rewards("fully-shuffled", grades, slot)
        outcomes.add(tuple(result[:4]))
        stats = control.control_stats(grades, caps, result)
        assert all(sum(result[i : i + 4]) == 1 for i in range(0, 16, 4))
        assert all(sorted(r["source_positions"]) == [0, 1, 2, 3] for r in rows)
        assert stats["invalid_positives"] == sum(r["invalid_positives"] for r in rows)
        assert stats["capped_positives"] == sum(r["after"][2] for r in rows)
    assert outcomes == {(1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0), (0, 0, 0, 1)}


def test_full_shuffle_capped_positive_updates_native_actor_and_preserves_masks(base):  # noqa: F811
    model = get_peft_model(base, LoraConfig(r=2, lora_alpha=4, target_modules=["q_proj", "v_proj"]))
    model.eval()
    outputs = sample_batch(model, [(1, 5)] * 16, SETTINGS, 5, 102)
    rows = [
        Rollout(str(i // 4), i % 4, (1, 5), sample, (), Sample((), (), 0), False, "")
        for i, sample in enumerate(outputs)
    ]
    rows[0] = replace(rows[0], capped=True)
    rewards = [1, 0, 1, 0] * 4
    trainer = OnlineTrainer(model, SETTINGS, "grpo", {"lr": 1e-4, "foreach": False})
    initial = state.adapter_hash(model)
    active = sum(v is not None for r in rows for v in r.behavior)
    with pytest.raises(ValueError, match="binary terminal rewards"):
        control.step_for_control(trainer, "format-only", rows, rewards, GATES)
    report = control.step_for_control(trainer, "fully-shuffled", rows, rewards, GATES)
    assert report["stepped"] and report["pre"]["tokens"] == report["post"]["tokens"] == active
    assert rows[0].capped and rewards[0] == 1
    assert state.adapter_hash(model) != initial


def test_exclusions_and_six_policy_admission():
    historic = {f"old-{i}" for i in range(6873)}
    panel = [{"case_id": f"previous-{i}"} for i in range(128)]
    assert len(campaign.combined_exclusions(sorted(historic), panel, historic)) == 7001
    with pytest.raises(ValueError, match="disjoint"):
        campaign.combined_exclusions(
            sorted(historic), panel[:-1] + [{"case_id": "old-0"}], historic
        )
    fit = {"complete": True, "batches": 12, "failures": [], "first_batch_parity": {"passed": True}}
    end = {
        "arms": {arm: dict(fit) for arm in control.ARMS},
        "policies": dict.fromkeys(campaign.OLD_POLICIES | set(control.ARMS)),
    }
    assert campaign.endpoints_ready(end)
    end["arms"]["format-only"]["batches"] = 11
    assert not campaign.endpoints_ready(end)
    assert len(campaign.PRIMARY + campaign.SECONDARY) == 8
    assert all(a != b for a, b in pairwise(campaign.PRIMARY + campaign.SECONDARY))
