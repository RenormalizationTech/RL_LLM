"""Focused synthetic CPU checks of reserved draws and the two-shard scoring gate."""

from dataclasses import asdict

import pytest

from tests.rlvr_settings import synthetic_t14_settings
from tools.student_p1_difficulty import protocol, runner
from tools.student_rl14b.contracts import file_sha
from tools.student_rlvr16 import protocol as p
from tools.student_rollout_screen import pairing
from tools.student_rollout_screen.device import GPU_UUIDS

MARKERS = pairing.Markers(151667, (151668, 271))
T14 = synthetic_t14_settings()


@pytest.mark.parametrize("state", ["open", "closed", "eos"])
def test_reserved_only_and_exact_caps(state):
    prompt = (42, MARKERS.open_id)
    prefix = dict(
        open=(42,) * 3840,
        closed=(MARKERS.close[0],) + (42,) * 3839,
        eos=(42, pairing.EOS[0]),
    )[state]
    calls = []

    def draw(context, cap, seed):
        calls.append((context, cap, seed))
        return prefix if cap == 3840 else (43,) * cap

    item = runner.reserved(prompt, 7, 11, MARKERS, draw)
    spec = dict(open_id=MARKERS.open_id, close_ids=list(MARKERS.close), settings=T14)
    combined = runner.sequence(item, prompt, spec)
    assert calls[0] == (prompt, 3840, 7)
    if state == "eos":
        assert len(calls) == 1 and combined == prefix
    else:
        close = MARKERS.close if state == "open" else ()
        assert calls == [(prompt, 3840, 7), (prompt + prefix + close, 256 - len(close), 11)]
        assert len(combined) == 4096 and combined[: 3840 + len(close)] == prefix + close


def fixture_spec():
    train = [
        dict(
            example_id=f"{s}-{i}",
            leakage_group_id=f"g{s}-{i}",
            family="p1",
            predicate=s,
            partition="train",
            development_role=None,
        )
        for s in protocol.STRATA
        for i in range(5)
    ]
    excluded = {f"g{s}-0" for s in protocol.STRATA}
    groups = protocol.select(train, excluded)
    assert groups == protocol.select(train[::-1], excluded)
    assert not {row["leakage_group_id"] for row in groups} & excluded
    for uuid in GPU_UUIDS:
        assert [
            sum(g["predicate"] == s and g["gpu_uuid"] == uuid for g in groups)
            for s in protocol.STRATA
        ] == [2, 2]
    spec = dict(groups=groups, open_id=MARKERS.open_id, close_ids=list(MARKERS.close), settings=T14)
    return spec, {x["example_id"]: {"prompt_ids": [42]} for x in groups}


def test_complete_shards_required_and_tamper_rejected(tmp_path):
    spec, packets = fixture_spec()
    gen, proto = "gen", "proto"
    exitfile = tmp_path / "launcher-exit.json"
    p.save(
        exitfile,
        dict(
            returncodes=dict.fromkeys(GPU_UUIDS, 0),
            hard_timeout=[],
            protocol_sha256=proto,
            generation_grant_sha256=gen,
        ),
    )
    grant = dict(
        protocol_sha256=proto,
        generation_grant_sha256=gen,
        launcher_exit_sha256=file_sha(exitfile),
        shard_completion_sha256={},
    )
    for i, uuid in enumerate(GPU_UUIDS):
        out = tmp_path / f"gpu{i}"
        out.mkdir()
        keys = runner.accepted.keys(spec, uuid)
        assert len(keys) == 16
        for j, key in enumerate(keys):
            p.save(
                out / f"draw-{j:02d}.json",
                dict(key=list(key), draw=asdict(runner.Draw((pairing.EOS[0],)))),
            )
        receipt = out / "complete.json"
        p.save(
            receipt,
            dict(
                protocol_sha256=proto,
                generation_grant_sha256=gen,
                gpu_uuid=uuid,
                optimizer_steps=0,
                backwards=0,
                draws={f.name: file_sha(f) for f in out.glob("draw-*.json")},
            ),
        )
        grant["shard_completion_sha256"][uuid] = file_sha(receipt)
    assert len(runner.merged(tmp_path, spec, grant, packets)) == 32
    bad = tmp_path / "gpu1/draw-15.json"
    bad.write_text("modified")
    with pytest.raises(ValueError, match="pinned input"):
        runner.merged(tmp_path, spec, grant, packets)
    exitfile.unlink()
    with pytest.raises(FileNotFoundError):
        runner.merged(tmp_path, spec, grant, packets)


def test_aggregate_histograms_stay_at_stratum_level():
    rows = [
        (s, f"group-{i}", dict(correct=int(k < wins), parsed=True, completed=True, truncated=False))
        for s in protocol.STRATA
        for i, wins in enumerate((0, 1, 2, 4) if s == protocol.STRATA[0] else (0, 2, 3, 4))
        for k in range(4)
    ]
    result = runner.summarize(rows)
    assert result[protocol.STRATA[0]]["groups_by_successes"] == dict(
        zip("01234", (1, 1, 1, 0, 1), strict=True)
    )
    assert result[protocol.STRATA[1]]["groups_by_successes"] == dict(
        zip("01234", (1, 0, 1, 1, 1), strict=True)
    )
    assert all(
        v["draws"] == v["parsed"] == v["completed"] == 16 and v["mixed_groups"] == 2
        for v in result.values()
    )


def test_inert_grant_refused_by_reused_supervisor(tmp_path):
    candidate = tmp_path / "generate-grant.template.json"
    p.save(candidate, dict(execution_authority=False))
    original_plan = runner.accepted.launch.__globals__["plan"]
    with pytest.raises(ValueError, match="separate reviewed grant"):
        runner.launch(candidate)
    assert runner.accepted.launch.__globals__["plan"] is original_plan
    assert not (tmp_path / "run").exists()
