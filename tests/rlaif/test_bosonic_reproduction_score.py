"""CPU scoring checks using published outcomes and no sealed data."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

pytest.importorskip("torch")

from cmt_rl.judge_contracts import sha256
from tools.rlaif import bosonic_reproduction as campaign
from tools.rlaif import bosonic_reproduction_score as run
from tools.rlaif import bosonic_reproduction_student as student
from tools.student_rl14b.contracts import digest
from tools.student_rlvr_rank import protocol
from tools.student_rlvr_reserved import pipeline
from tools.student_rollout_screen import protocol as runtime_profile


@pytest.fixture
def release(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> student.Release:
    value = student.Release(tmp_path, digest("fixture key release"), {})
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    monkeypatch.setattr(student.Release, "load", lambda root, pin: value)
    return value


def test_missing_or_invalid_capture_never_opens_references(
    release: student.Release, monkeypatch: pytest.MonkeyPatch
) -> None:
    def reject(*args: Any) -> None:
        pytest.fail("Reference loader reached before a verified complete capture")

    monkeypatch.setattr(pipeline, "selected_references", reject)
    monkeypatch.setattr(student, "paired_sequences", reject)
    with pytest.raises(ValueError, match="Complete new rank-8 capture"):
        run.score(release.root)

    capture = release.root / student.CAPTURE_DIR
    capture.mkdir()
    student._save(capture / "complete.json", {})

    def corrupt(*args: Any) -> None:
        raise ValueError("Captured draw hash changed")

    monkeypatch.setattr(student, "paired_sequences", corrupt)
    with pytest.raises(ValueError, match="Captured draw hash changed"):
        run.score(release.root)
    assert not (release.root / run.OUTPUT).exists()


def test_archived_self_comparison_matches_published_inference(
    release: student.Release, monkeypatch: pytest.MonkeyPatch
) -> None:
    spec = student._read(campaign.SOURCE / "protocol.json", campaign.SOURCE_SHA)
    selected = student._read(campaign.SOURCE / "selection.json", spec["selection_sha256"])
    groups = selected["holdout"]
    packets = protocol.packets_for(campaign.SOURCE, spec, groups, "holdout")  # type: ignore[no-untyped-call]
    archived, _ = run._archived_rank8(spec, groups, packets)
    baseline = student._baseline(spec, groups, packets)
    published = student._read(campaign.SOURCE / "score/aggregate.json", run.ARCHIVED_SCORE_SHA256)
    pair = published["paired"]["r8_minus_a56"]
    gains = {
        (row["example_id"], i)
        for row, net in zip(groups, pair["group_deltas"], strict=True)
        for i in range(max(net, 0))
    }
    losses = {
        (row["example_id"], i)
        for row, net in zip(groups, pair["group_deltas"], strict=True)
        for i in range(max(-net, 0))
    }
    stable = set(
        sorted(archived.keys() - gains - losses)[
            : published["arms"][run.BASE]["correct"] - len(losses)
        ]
    )
    correct = {run.BASE: losses | stable, run.ARCHIVED: gains | stable}
    parsed = {}
    for arm, slots in correct.items():
        extra = published["arms"][arm]["parsed"] - len(slots)
        parsed[arm] = slots | set(sorted(archived.keys() - slots)[:extra])

    capture = release.root / student.CAPTURE_DIR
    capture.mkdir()
    student._save(
        capture / "complete.json",
        {
            "plan": {"adapter_sha256": run.ARCHIVED_RANK8_SHA256},
            "decoded": {f"raw-{i:03d}.bin": sha256(b"fixture") for i in range(len(archived))},
        },
    )
    order = []

    def paired(root: Path, pin: str) -> dict[str, run.Arm]:
        assert root == release.root and pin == release.sha256
        order.append("verified")
        return {run.BASE: baseline, run.ARCHIVED: archived}

    def references(rows: Any, public: Any, scope: str) -> dict[str, object]:
        assert order == ["verified"] and rows == groups and public == packets and scope == "train"
        order.append("references")
        return {row["example_id"]: object() for row in rows}

    def grade(
        ref: Any, group: Any, index: int, tokens: Any, arm: str, tok: Any, settings: Any
    ) -> dict[str, Any]:
        assert order == ["verified", "references"] and settings == spec["settings"]
        original = run.ARCHIVED if arm == run.NEW else arm
        key = group["example_id"], index
        return {
            "correct": int(key in correct[original]),
            "parsed": key in parsed[original],
            "completed": True,
            "truncated": False,
            "length": len(tokens),
        }

    monkeypatch.setattr(student, "paired_sequences", paired)
    monkeypatch.setattr(pipeline, "selected_references", references)
    monkeypatch.setattr(run, "grade", grade)
    monkeypatch.setattr(runtime_profile, "parent", lambda: {})
    monkeypatch.setattr(runtime_profile, "interpreter", lambda _: None)
    monkeypatch.setattr(
        runtime_profile, "tokenizer", lambda _: SimpleNamespace(decode=lambda ids, **kw: "fixture")
    )

    result = run.score(release.root, release.sha256)
    primary = result["paired"][run.PRIMARY]
    assert {field: primary[field] for field in pair if field != "holm_p"} == {
        field: value for field, value in pair.items() if field != "holm_p"
    }
    assert primary["holm_p"] == 0.5
    direct = result["paired"][run.REPLICATION]
    assert direct["exact_rate_difference"] == 0 and direct["tied_groups"] == 32
    assert direct["paired_group_ci"] == [0.0, 0.0] and direct["sign_flip_p"] == 1.0
    assert result["archived_rank8_token_agreement"]["identical_tokens"] == 256
    assert result["archived_rank8_against_a56"]["verified_regrade"] is True
    assert student._read(release.root / run.OUTPUT / "report.json") == result
