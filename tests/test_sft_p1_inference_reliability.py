"""Check grouping and failure denominators for the inference repeatability reducer."""

import json

from tools import sft_p1_inference_reliability as reliability
from tools.eval_sft_p1_rank import _write
from tools.sft_14b_smoke import _digest


def test_reduce_groups_both_draws_and_preserves_failures(tmp_path):
    prompts, references = [], []
    for predicate in reliability.policy.ORDINARY:
        for _ in range(reliability.policy.QUOTA):
            index = len(prompts)
            row = {"item_id": f"item-{index}", "group_id": f"group-{index}"}
            prompts.append({**row, "predicate": predicate})
            references.append(row)
    _write(tmp_path / "prompts.json", prompts)
    _write(tmp_path / "references.json", references)
    protocol = {
        "files_sha256": {
            name: _digest(tmp_path / name) for name in ("prompts.json", "references.json")
        }
    }
    protocol_pin = "test protocol"
    for draw in range(len(reliability.SEEDS)):
        path = tmp_path / f"draw-{draw}"
        path.mkdir()
        hashes = {}
        for arm in reliability.policy.ARMS:
            responses = []
            for index, prompt in enumerate(prompts):
                exact = index == 0 and arm == "reserved"
                capped = index == 0 and arm == "native" and draw == 0
                responses.append(
                    {
                        **prompt,
                        "coefficients_exact": [False, False, exact],
                        "grade": "correct" if exact else "invalid",
                        "truncated": capped,
                    }
                )
            name = f"{arm}.json"
            _write(path / name, responses)
            hashes[name] = _digest(path / name)
        _write(
            path / "report.json",
            {"protocol_sha256": protocol_pin, "draw": draw, "files_sha256": hashes},
        )

    reliability.reduce(tmp_path, protocol, protocol_pin)

    result = json.loads((tmp_path / "aggregate.json").read_bytes())
    assert result["arms"] == {
        "native": {"draws": 16, "exact_e2": 0, "invalid_completed": 15, "truncated": 1},
        "reserved": {"draws": 16, "exact_e2": 2, "invalid_completed": 14, "truncated": 0},
    }
    assert result["groups"][0]["reserved"]["exact_e2"] == 2
    assert result["paired_counts"] == {
        "both_exact": 0,
        "native_only_exact": 0,
        "neither_exact": 14,
        "reserved_only_exact": 2,
    }
    assert result["exact_e2_difference"] == 0.125
    assert result["descriptive_95_percent_stratified_group_bootstrap"] == [0.0, 0.25]
