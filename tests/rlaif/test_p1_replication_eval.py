from types import SimpleNamespace

import pytest

pytest.importorskip("torch")
pytest.importorskip("transformers")

from tools.rlaif import p1_replication_eval as evaluation  # noqa: E402


def test_shards_have_equal_work_and_preserve_prefix_offsets():
    first, second = [set(evaluation.shard_offsets(256, gpu)) for gpu in (0, 1)]
    assert len(first) == len(second) == 16
    assert not first & second
    assert first | second == set(range(0, 256, 8))
    with pytest.raises(ValueError):
        evaluation.shard_offsets(248, 0)


def test_panel_duplicates_or_excluded_fail():
    panel = [{"case_id": "one"}, {"case_id": "two"}]
    oracle = {"one": [1], "two": [2]}
    evaluation.verify_panel(panel, oracle, {"other"}, 2)
    with pytest.raises(ValueError, match="excluded"):
        evaluation.verify_panel(panel, oracle, {"one"}, 2)
    with pytest.raises(ValueError, match="duplicate"):
        evaluation.verify_panel([panel[0], panel[0]], oracle, set(), 2)


def test_bootstrap_uses_problem_pairing_and_excludes_invalid_from_mutual_only():
    info = dict(cases=2, draws=2, bootstrap_seed=12, replicates=10_000)

    def rows(exact, usable):
        return [
            dict(exact=hit, exact_e2=hit, usable=valid)
            for hit, valid in zip(exact, usable, strict=True)
        ]

    a = rows([True, False, True, True], [True, False, True, True])
    b = rows([False, True, False, True], [True] * 4)
    contrasts = [("grpo", "base")]
    by_policy = {"grpo": a, "base": b}
    result = evaluation.pair_intervals(by_policy, contrasts, info)
    evaluation.audit_intervals(by_policy, contrasts, info, result)
    assert result["exact"]["grpo_minus_base"] == {"points": 25, "ci95_points": [0, 50]}
    assert result["mutual_exact"]["grpo_minus_base"]["draws"] == 3
    assert result["mutual_exact"]["grpo_minus_base"]["lhs_exact"] == 3
    assert result["mutual_exact"]["grpo_minus_base"]["rhs_exact"] == 1
    assert not evaluation.gate_passed(result)

    b = rows([False] * 4, [True] * 4)
    result = evaluation.pair_intervals({"grpo": a, "base": b}, contrasts, info)
    assert evaluation.gate_passed(result)


def test_independent_grade_rejects_capped_even_if_text_parses(monkeypatch):
    monkeypatch.setattr(
        evaluation,
        "parse_completion",
        lambda *args: (
            SimpleNamespace(numerator=1, denominator=2),
            SimpleNamespace(numerator=0, denominator=1),
            SimpleNamespace(numerator=-1, denominator=3),
        ),
    )
    expected = tuple(map(evaluation.Fraction, ("1/2", "0", "-1/3")))
    row = {"text": "<final>...</final>", "truncated": True}
    assert evaluation.independent_grade(row, expected) == dict(
        usable=False, exact=False, exact_e2=False
    )
    assert evaluation.independent_grade(dict(row, truncated=False), expected) == dict(
        usable=True, exact=True, exact_e2=True
    )


def test_checkpoint_audit_checks_members_and_tensor_identity(tmp_path):
    import torch

    from tools.rlaif import p1_online
    from tools.student_rl14b import state
    from tools.student_rl14b.contracts import Position, file_sha

    model = torch.nn.Module()
    model.register_parameter("lora_weight", torch.nn.Parameter(torch.tensor([1.0])))
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0001)
    position = Position("grpo", 1)
    saved = state.save(tmp_path / "checkpoint", model, optimizer, position, {"test": "evaluation"})
    checkpoint = {
        "manifest_sha256": file_sha(tmp_path / "checkpoint/manifest.json"),
        "adapter_sha256": saved["adapter_sha256"],
        "optimizer_sha256": saved["optimizer_sha256"],
        "position": saved["position"],
        "critic_sha256": None,
    }
    path = tmp_path / "report.json"
    p1_online.evidence._save(path, {"checkpoint": checkpoint, "failures": [], "updates": 1})
    digest = file_sha(path)
    assert evaluation.checkpoint_record(tmp_path, path, digest, saved["adapter_sha256"]) == {
        "report": "report.json",
        "report_sha256": digest,
        "adapter_sha256": saved["adapter_sha256"],
        "updates": 1,
    }
    with (tmp_path / "checkpoint/adapter.safetensors").open("ab") as stream:
        stream.write(b"altered")
    with pytest.raises(ValueError, match="member changed"):
        evaluation.checkpoint_record(tmp_path, path, digest, saved["adapter_sha256"])


def test_incomplete_capture_cannot_be_scored(tmp_path, monkeypatch):
    monkeypatch.setattr(evaluation, "read_panel", lambda *_: ([{"case_id": "a"}], {}))
    plan = {"panel": {}, "policies": {"base": {}}}
    with pytest.raises(FileNotFoundError):
        evaluation.score(tmp_path, plan, "frozen")
    assert not (tmp_path / "scores.json").exists()
