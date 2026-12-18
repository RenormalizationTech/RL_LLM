import pytest

pytest.importorskip("torch")
pytest.importorskip("transformers")

from tools.rlaif import p1_exploratory as exploratory  # noqa: E402


def test_overlap_counts_the_actual_shared_case_ids():
    schedules = {
        "shuffled": [{"cases": list(range(48))}],
        "grpo-seed2": [{"cases": list(range(24, 72))}],
    }
    result = exploratory.overlap(schedules, 96)
    assert result["shared"] == result["seed1_only"] == result["seed2_only"] == 24
    assert result["union"] == 72 and result["training_pool"] == 96


def test_only_the_frozen_p0_receipt_is_authorized():
    with pytest.raises(ValueError, match="bound to"):
        exploratory.failed_p0(exploratory.P0_PLAN, "0" * 64)


def test_exception_keeps_failed_gate_and_prohibits_pooling(monkeypatch):
    monkeypatch.setattr(exploratory, "protocol", lambda: ("protocol", "authorization"))
    p0 = {"panel": {"excluded_sha256": "excluded", "public_sha256": "public"}}
    score = {"paired": {"exact": {"grpo_minus_base": {"ci95_points": [-1, 12], "points": 4}}}}
    receipt = exploratory.decision(p0, score)
    assert receipt["confirmed"] and not receipt["p0_gate_passed"]
    assert not receipt["pool_p0_and_followup"]
    assert receipt["p0_score_sha256"] == exploratory.P0_SCORE


def test_evaluation_requires_complete_fits_and_the_archived_policy():
    archived = {"adapter_sha256": "archived"}
    plan = {
        "seed1": {"checkpoint": archived},
        "decision_sha256": "decision",
        **dict.fromkeys(
            ("panel", "sampler", "split", "reserve", "devices", "worker_environment", "sources"), {}
        ),
    }
    complete = {"complete": True, "batches": 12, "failures": []}
    endpoints = {
        "plan_sha256": "fit",
        "arms": {
            "grpo-seed2": complete,
            "shuffled": {**complete, "archived_first_batch_parity": {"passed": True}},
        },
        "policies": {
            "grpo-seed1": archived,
            **dict.fromkeys(("base", "grpo-seed2", "shuffled"), {}),
        },
    }
    result = exploratory.evaluation_plan(plan, "fit", endpoints, "endpoints")
    assert result["stage"] == "exploratory"
    assert result["contrasts"] == [
        ["grpo-seed2", "base"],
        ["grpo-seed1", "shuffled"],
        ["grpo-seed1", "base"],
    ]
    endpoints["policies"]["grpo-seed1"] = {}
    with pytest.raises(ValueError, match="audited fits"):
        exploratory.evaluation_plan(plan, "fit", endpoints, "endpoints")
    endpoints["policies"]["grpo-seed1"] = archived
    endpoints["arms"]["shuffled"]["archived_first_batch_parity"]["passed"] = False
    with pytest.raises(ValueError, match="audited fits"):
        exploratory.evaluation_plan(plan, "fit", endpoints, "endpoints")
