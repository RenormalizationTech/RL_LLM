"""Focused CPU checks of fixed paired decode, exact shard merge, and scoring."""

from dataclasses import asdict
from types import SimpleNamespace

import pytest

from cmt_verifier.contracts import Rational
from tests.rlvr_settings import synthetic_t14_settings
from tools.student_rl14b.contracts import file_sha
from tools.student_rlvr16 import protocol as p
from tools.student_rollout_screen import pairing, protocol, runner
from tools.student_rollout_screen.device import GPU_UUIDS, require_headroom, require_logical_device

MARKERS = pairing.Markers(151667, (151668, 271))


def test_exact_shared_prefix_budget_and_equal_tail_seeds():
    calls = []
    prompt = (42, MARKERS.open_id)
    prefix = (42,) * pairing.SPLIT

    def draw(context, cap, seed):
        calls.append((context, cap, seed))
        return prefix if cap == pairing.SPLIT else (43,) * cap

    pair = pairing.paired(prompt, 7, 19, MARKERS, draw)
    control, reserved = pairing.tokens(pair, prompt, MARKERS, synthetic_t14_settings())
    assert calls == [
        (prompt, 3840, 7),
        (prompt + prefix, 256, 19),
        (prompt + prefix + MARKERS.close, 254, 19),
    ]
    assert control[:3840] == reserved[:3840] == prefix
    assert reserved[3840:3842] == MARKERS.close and len(control) == len(reserved) == 4096
    with pytest.raises(ValueError, match="eligibility"):
        pairing.tokens(
            pairing.Pair(prefix, pair.native_tail),
            prompt,
            MARKERS,
            synthetic_t14_settings(),
        )


@pytest.mark.parametrize("finished", [True, False])
def test_completed_or_closed_does_not_duplicate_rollout(finished):
    calls = []
    prefix = (pairing.EOS[0],) if finished else (MARKERS.close[0],) + (42,) * 3839

    def draw(context, cap, seed):
        calls.append(cap)
        return prefix if cap == 3840 else (pairing.EOS[0],)

    pair = pairing.paired((MARKERS.open_id,), 7, 19, MARKERS, draw)
    assert calls == ([3840] if finished else [3840, 256])
    a, b = pairing.tokens(pair, (MARKERS.open_id,), MARKERS, synthetic_t14_settings())
    assert a is b


def test_shard_barrier_and_exact_order(tmp_path):
    assignments = [
        dict(
            example_id=f"p{i}",
            leakage_group_id=f"g{i}",
            family=family,
            predicate=predicate,
            partition="train",
            development_role=None,
        )
        for i, (family, predicate) in enumerate(
            [
                ("p1", "p1_d3_interior"),
                ("p1", "p1_d3_interior"),
                ("p1", "p1_d3_extreme"),
                ("sw", "sw_ordinary"),
                ("sw", "sw_ordinary"),
                ("normal_order", "normal_ordinary"),
                ("normal_order", "normal_ordinary"),
            ]
        )
    ]
    groups = protocol.select(assignments, {"g0"})
    assert groups == protocol.select(assignments[::-1], {"g0"})
    assert {g["leakage_group_id"] for g in groups}.isdisjoint({"g0"})
    spec = dict(
        groups=groups,
        open_id=MARKERS.open_id,
        close_ids=list(MARKERS.close),
        settings=synthetic_t14_settings(),
    )
    packets = {g["example_id"]: {"prompt_ids": [42]} for g in groups}
    exit_file = tmp_path / "launcher-exit.json"
    p.save(
        exit_file,
        dict(
            returncodes=dict.fromkeys(GPU_UUIDS, 0),
            hard_timeout=[],
            protocol_sha256="spec",
            generation_grant_sha256="grant",
        ),
    )
    for index, uuid in enumerate(GPU_UUIDS):
        folder = tmp_path / f"gpu{index}"
        folder.mkdir()
        expected = runner.keys(spec, uuid)
        assert len(expected) == 12
        for slot, key in enumerate(expected):
            p.save(
                folder / f"pair-{slot:02d}.json",
                dict(
                    key=list(key),
                    pair=asdict(pairing.Pair((pairing.EOS[0],))),
                ),
            )
        pins = {f.name: file_sha(f) for f in folder.glob("pair-*.json")}
        p.save(
            folder / "complete.json",
            dict(
                protocol_sha256="spec",
                generation_grant_sha256="grant",
                gpu_uuid=uuid,
                pairs=pins,
                optimizer_steps=0,
                backwards=0,
            ),
        )
    assert len(runner.merged(tmp_path, spec, "spec", "grant", packets)) == 24
    record = tmp_path / "gpu1/pair-00.json"
    data = protocol.read(record)
    data["key"][2] += 1
    record.write_text(str(data))
    with pytest.raises(ValueError, match="pinned input"):
        runner.merged(tmp_path, spec, "spec", "grant", packets)
    exit_file.unlink()
    with pytest.raises(FileNotFoundError):
        runner.merged(tmp_path, spec, "spec", "grant", packets)


def test_typed_score_and_aggregate_no_zero_for_missing_receipt():
    reference = SimpleNamespace(
        private=SimpleNamespace(
            reference=SimpleNamespace(coefficients=(Rational(numerator=0),) * 3)
        )
    )
    group = dict(example_id="p0", leakage_group_id="g0", family="p1", seed_pairs=[[1, 2]] * 4)
    tok = SimpleNamespace(
        decode=lambda *_, **__: '<final>{"kind":"series","coefficients":["0","0","0"]}</final>'
    )
    a = runner.grade(
        reference,
        group,
        0,
        (42, pairing.EOS[0]),
        "split_control",
        tok,
        synthetic_t14_settings(),
    )
    assert a == dict(correct=1, parsed=True, truncated=False, completed=True, length=2)
    zero = dict(a, correct=0)
    rows = [
        (family, f"{family}{group_id}", zero, a if sample == 0 else zero)
        for family in ("p1", "sw", "normal_order")
        for group_id in range(2)
        for sample in range(4)
    ]
    panel = runner.summarize(rows)
    assert panel["all"]["wins"] == panel["all"]["reserved"]["mixed_groups"] == 6
    assert panel["p1"]["pairs"] == 8 and panel["all"]["losses"] == 0


def test_device_scope_checks_headroom_without_exclusivity():
    uuid = GPU_UUIDS[0]
    require_headroom(uuid, uuid, f"{uuid}, 47000")
    require_logical_device(uuid, 1, uuid.removeprefix("GPU-"), True)
    with pytest.raises(ValueError, match="40 GiB"):
        require_headroom(uuid, uuid, f"{uuid}, 39000")
    with pytest.raises(ValueError, match="logical"):
        require_logical_device(uuid, 1, GPU_UUIDS[1], True)
