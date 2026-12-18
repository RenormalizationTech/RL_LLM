from types import SimpleNamespace

import pytest

pytest.importorskip("torch")
pytest.importorskip("transformers")

from tools.rlaif import p1_replication_train as fit  # noqa: E402
from tools.student_rl14b.contracts import digest  # noqa: E402


@pytest.mark.parametrize("seed", range(20))
def test_shuffled_rewards_preserve_unusable_zero_and_normalization_inputs(seed):
    rewards = [0, 1, 0, 1, 1, 0, 0, 0]
    usable = [False, True, True, True, True, False, False, False]
    shuffled, log = fit.permutation(rewards, usable, [seed, seed + 100])
    assert len(shuffled) == 8
    assert [shuffled[i] for i in (0, 5, 6, 7)] == [0, 0, 0, 0]
    assert sorted(shuffled[:4]) == sorted(rewards[:4])
    assert shuffled[4:] == rewards[4:]
    assert log[0]["eligible_positions"] == [1, 2, 3]
    assert log[0]["has_content_contrast"]
    assert not log[1]["has_content_contrast"]
    assert log[0]["changed"] in (0, 2)
    assert fit.permutation(rewards, usable, [seed, seed + 100]) == (shuffled, log)


def test_all_eligible_permutations_occur_including_identity():
    rewards = [0, 1, 0, 1]
    outcomes = {
        tuple(fit.permutation(rewards, [False, True, True, True], [seed])[0]) for seed in range(50)
    }
    assert outcomes == {(0, 0, 1, 1), (0, 1, 0, 1), (0, 1, 1, 0)}


def test_invalid_rewards_cannot_enter_shuffle():
    with pytest.raises(ValueError, match="invalid rewards"):
        fit.permutation([1, 0, 0, 0], [False, True, True, False], [12])


def test_seed2_independent_and_shuffled_matches_archived_attempts_and_seeds():
    cases = {str(i): (f"private prompt {i}", "") for i in range(96)}
    engine = SimpleNamespace(
        seed=lambda p, attempt, phase, i: int(digest([p["seed"], attempt, phase, i])[:8], 16)
    )
    archived = [
        fit.scheduled_attempt(
            cases, engine, 183993201, i + 3, [str(j) for j in range(4 * i, 4 * i + 4)]
        )
        for i in range(12)
    ]
    parent = dict(schedule=dict(matched=archived), archive_seed_value=183993201)
    schedules = fit.frozen_schedules(cases, engine, parent)
    assert tuple(schedules) == fit.ARMS == ("grpo-seed2", "shuffled")
    second, shuffled = (schedules[name] for name in fit.ARMS)
    assert len(second) == len(shuffled) == 12
    assert [row["attempt"] for row in shuffled] == list(range(3, 15))
    assert len({case for slot in second for case in slot["cases"]}) == 48
    assert [a["cases"] for a in second] != [b["cases"] for b in archived]
    for a, b in zip(archived, shuffled, strict=True):
        assert len(b["permutation_seeds"]) == 4
        assert a == {k: v for k, v in b.items() if k != "permutation_seeds"}
    archived[0]["tail_seeds"][0] += 1
    with pytest.raises(ValueError, match="cannot be reproduced"):
        fit.frozen_schedules(cases, engine, parent)


def test_first_batch_parity_uses_original_rewards_and_actual_generated_values(
    tmp_path, monkeypatch
):
    from tools.student_rl14b.contracts import file_sha

    monkeypatch.setattr(fit.online, "REPO", tmp_path)
    row = {
        "case": "case",
        "prompt": [1],
        "prefix": {"ids": [2]},
        "behavior_logps": [-0.6],
        "reward": 1,
    }
    fit.evidence._save(tmp_path / "rollouts.json", [row])
    expected = file_sha(tmp_path / "rollouts.json")
    fit.evidence._save(tmp_path / "report.json", {"attempt": 3, "rollout_sha256": expected})
    seed1 = {
        "first_attempt": 3,
        "first_report": "report.json",
        "first_report_sha256": file_sha(tmp_path / "report.json"),
        "first_rollout_sha256": expected,
    }
    captured = [{**row, "reward": 0, "exact_reward": 1}]
    assert fit.first_batch_parity(seed1, captured)["passed"]
    captured[0]["behavior_logps"] = [-0.61]
    assert not fit.first_batch_parity(seed1, captured)["passed"]


def test_p1_evaluation_requires_both_complete_fits_and_archived_parity():
    passed = {"complete": True, "batches": 12, "failures": []}
    summary = {
        "grpo-seed2": passed,
        "shuffled": {
            **passed,
            "archived_first_batch_parity": {"passed": True},
        },
    }
    assert fit.all_fits_pass(summary)
    assert not fit.all_fits_pass({"shuffled": summary["shuffled"]})
    assert not fit.all_fits_pass({**summary, "grpo-seed2": {**passed, "batches": 11}})
    assert not fit.all_fits_pass({**summary, "grpo-seed2": {**passed, "failures": ["memory"]}})
    assert not fit.all_fits_pass(
        {
            **summary,
            "shuffled": {
                **passed,
                "archived_first_batch_parity": {"passed": False},
            },
        }
    )


def test_p1_exclusion_union_requires_exact_p0_inputs():
    historical = {f"old-{i}" for i in range(6745)}
    p0 = [{"case_id": f"p0-{i}"} for i in range(128)]
    merged = fit.combine_exclusions(historical, sorted(historical), p0)
    assert len(merged) == 6873
    assert merged - historical == {r["case_id"] for r in p0}
    with pytest.raises(ValueError, match="exclusions"):
        fit.combine_exclusions(historical, sorted(historical)[1:], p0)
    with pytest.raises(ValueError, match="disjoint"):
        fit.combine_exclusions(historical, sorted(historical), p0[:-1] + p0[:1])
    with pytest.raises(ValueError, match="disjoint"):
        fit.combine_exclusions(historical, sorted(historical), p0[:-1] + [{"case_id": "old-0"}])


def test_only_p1_documentation_may_differ_from_the_frozen_p0_contract():
    p0 = "shared requirements\n\n- **P0, checkpoint validation.** Strictly positive."
    marker = "\n- **P1, conditional replication.**"
    frozen = p0 + marker + " Original text."
    revised = p0 + marker + " Amended training controls."
    fit.verify_p0_contract(frozen, revised, digest(frozen))
    with pytest.raises(ValueError, match="P0 protocol"):
        fit.verify_p0_contract(frozen, revised.replace("positive", "nonnegative"), digest(frozen))
    with pytest.raises(ValueError, match="P0 protocol"):
        fit.verify_p0_contract(frozen + "tamper", revised, digest(frozen))
