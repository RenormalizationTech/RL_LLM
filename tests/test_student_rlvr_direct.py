"""CPU wiring for both supervised shards and the gated exact score."""

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from cmt_verifier import worker as verifier
from cmt_verifier.contracts import Rational, WorkerLimits, answer_kind
from tests.rlvr_settings import synthetic_t14_settings
from tests.test_student_rlvr_holdout import case, synthetic
from tools.student_rl14b.contracts import file_sha
from tools.student_rlvr16 import protocol as p
from tools.student_rlvr_direct import evaluation, protocol, runner
from tools.student_rlvr_holdout import evaluation as holdout_eval
from tools.student_rlvr_holdout import runner as holdout_runner
from tools.student_rlvr_reserved.trajectories import MARKERS
from tools.student_rollout_screen import pairing


def setup(root, patch):
    synthetic(root, patch)
    patch.setattr(protocol, "PILOT", "pilot")
    patch.setattr(protocol, "final_identity", holdout_runner.protocol.final_identity)
    patch.setattr(protocol, "admit", holdout_runner.protocol.admit)
    patch.setattr(runner, "occupancy", lambda _: {})
    inherited_draw = pairing.hf_draw

    def draw_factory(torch, model, deadline):
        draw = inherited_draw(torch, model, deadline)

        def direct(context, cap, seed):
            assert context[-4:] == protocol.SUFFIX and cap == 3840
            seq = draw(context, cap, seed)
            return (MARKERS.open_id, *seq) if seq[0] == 42 else seq

        return direct

    return draw_factory


def test_final_only_typed_verifier_and_launch(tmp_path, monkeypatch):
    direct_draw = setup(tmp_path, monkeypatch)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    monkeypatch.setattr(holdout_runner.protocol, "HARD", {"main": 90, "diagnostic": 90})
    monkeypatch.setattr(holdout_runner.protocol, "SOFT_MARGIN", 10)
    supervise = runner.pipeline.supervise
    script = str(Path(__file__).resolve())

    def supervised(out, commands, pins, hard_seconds):
        direct = pins["stage"] == "direct"
        assert hard_seconds == (protocol.HARD if direct else 90)
        converted = {}
        for uuid, (argv, env) in commands.items():
            assert env["CUDA_VISIBLE_DEVICES"] == uuid
            assert argv[4:6] == [
                "tools.student_rlvr_direct.runner"
                if direct
                else "tools.student_rlvr_holdout.runner",
                "worker",
            ]
            converted[uuid] = (
                [sys.executable, "-B", "-u", script, str(tmp_path), *argv[6:]],
                dict(env, CUDA_VISIBLE_DEVICES=""),
            )
        return supervise(out, converted, pins, hard_seconds=hard_seconds)

    monkeypatch.setattr(runner.pipeline, "supervise", supervised)
    old_folder = case(tmp_path)
    old_path = old_folder / "main.approved.json"
    p.save(old_path, dict(stage="main"))
    assert holdout_runner.launch("main", old_path) == 0
    old = runner.prior.read(old_folder / "protocol.json")
    old["hard_seconds"] = {"main": 90}
    # Stage pins remain tied to the unmodified stored protocol.
    old_packets = runner.prior.read(old_folder / "public-packets.json")
    old_pins = evaluation.receipt_pins(old_folder, "main")
    new_folder = tmp_path / "direct-screen"
    new_folder.mkdir()
    direct_path = new_folder / "direct.approved.json"
    p.save(direct_path, dict(stage="direct"))
    packets = {
        "ordinary": {
            eid: dict(pack, prompt_ids=pack["prompt_ids"] + list(protocol.SUFFIX))
            for eid, pack in old_packets["ordinary"].items()
        }
    }
    p.save(new_folder / "public-packets.json", packets)
    spec = dict(
        old,
        output_counts={"direct": 128},
        packet_sha256=file_sha(new_folder / "public-packets.json"),
    )
    p.save(new_folder / "protocol.json", spec)
    monkeypatch.setattr(pairing, "hf_draw", direct_draw)
    assert runner.launch(direct_path) == 0
    pins = evaluation.receipt_pins(new_folder, "direct")
    monkeypatch.setattr(protocol, "OLD", old_folder.name)
    monkeypatch.setattr(evaluation, "old_receipts", lambda: old_pins)

    def expected_comparison(n):
        return dict(groups=n, pairs=2 * n, gains=2 * n, losses=0, net=2 * n, group_deltas=[2] * n)

    def expected_arm(arm):
        return dict(
            draws=32,
            correct=32 if arm == "final16" else 0,
            parsed=32,
            completed=32,
            truncated=0,
            forced_close=0,
        )

    accepted = dict(
        arms={
            "main": {
                f: {a: expected_arm(a) for a in evaluation.ARMS} for f in ("p1", "normal_order")
            }
        },
        main={f"{f}_final16_minus_a56": expected_comparison(16) for f in ("p1", "normal")},
    )
    monkeypatch.setattr(protocol, "accepted", lambda: (old, old_packets, accepted))

    # Reuse the real verifier worker input/parse/compare path with an in-memory channel.
    def verify(request, completion):
        assert b"</think>" not in completion.raw
        correct = completion.raw == b"43"
        if answer_kind(request) == "series":
            payload = '{"kind":"series","coefficients":["0","0","' + str(int(not correct)) + '"]}'
        else:
            payload = '{"kind":"operator_polynomial","terms":%s}' % (
                "[]" if correct else '[{"eta_power":0,"p":0,"q":0,"coefficient":"1"}]'
            )
        raw = ("<final>" + payload + "</final>").encode()
        assert b"</think>" not in raw
        receipts = []
        verifier._worker_main(
            SimpleNamespace(send_bytes=receipts.append, close=lambda: None),
            request.model_dump_json(),
            raw,
            completion.truncated,
            WorkerLimits(),
        )
        from cmt_verifier.contracts import VerificationResult

        return VerificationResult.model_validate_json(receipts[0])

    monkeypatch.setattr(verifier, "verify_series", verify)
    monkeypatch.setattr(
        runner.prior,
        "tokenizer",
        lambda *_: SimpleNamespace(
            decode=lambda ids, **_: str(ids[-1]),
        ),
    )
    real_pin = runner.prior.pin
    format_names = {
        f"draw-{i:03d}.json"
        for i, row in enumerate(holdout_eval.keys(old, "main", 0))
        if row[0] == "format"
    }

    def pin(path, sha):
        if old_folder / "main" in path.parents:
            assert path.name not in format_names
        return real_pin(path, sha)

    monkeypatch.setattr(runner.prior, "pin", pin)
    for changed in ("launcher", "completion"):
        bad = pins | {changed: "0" * 64 if changed == "launcher" else {}}
        with pytest.raises(ValueError):
            evaluation.score_verified(
                new_folder,
                spec,
                bad,
                packets,
                lambda: pytest.fail("references accessed before both verified stages"),
                None,
            )
    score = new_folder / "score.approved.json"
    p.save(score, dict(stage="score", direct=pins))
    runner.score(score)
    result = runner.prior.read(new_folder / "score/aggregate.json")
    all_ = result["families"]["all"]
    assert all_["final16_minus_a56"]["direct"] == expected_comparison(32)
    assert all_["final16_minus_a56"]["thinking_on"] == expected_comparison(32)
    assert all_["arms"]["direct"]["a56"]["draws_with_generated_open_think"] == 64
    assert all_["arms"]["direct"]["final16"]["draws_with_generated_open_think"] == 0
    assert all_["arms"]["direct"]["final16"]["parsed"] == 64
    assert all_["arms"]["direct"]["final16"]["generation_seconds"]["min"] > 0
    assert all_["arms"]["thinking_on"]["final16"]["generation_seconds"] is None
    assert all_["direct_minus_thinking_on_uplift"]["net"] == 0
    assert runner.prior.read(new_folder / "score/exit.json")["returncode"] == 0


def test_generated_final_only_reaches_exact_verifier():
    raw = '<final>{"kind":"series","coefficients":["1/3","0","-4"]}</final>'
    generated = (43, pairing.EOS[0])
    group = dict(
        example_id="synthetic-example",
        leakage_group_id="synthetic-group",
        family="p1",
        seed_pairs=[(1, 2)],
    )
    ref = SimpleNamespace(
        private=SimpleNamespace(
            reference=SimpleNamespace(
                coefficients=(
                    Rational(numerator=1, denominator=3),
                    Rational(numerator=0),
                    Rational(numerator=-4),
                )
            )
        )
    )

    def decode(ids, **_):
        assert ids == [43] and "</think>" not in raw
        return raw

    result = evaluation.grade(
        ref,
        group,
        0,
        generated,
        "direct-a56",
        SimpleNamespace(decode=decode),
        synthetic_t14_settings(),
    )
    assert result == dict(correct=1, parsed=True, truncated=False, completed=True, length=2)


def test_open_thinking_can_trigger_exact_reservation():
    prompt = (42, *protocol.SUFFIX)
    calls = []

    def draw(context, budget, seed):
        calls.append((context, budget, seed))
        return (
            (MARKERS.open_id, *(42 for _ in range(budget - 1)))
            if len(calls) == 1
            else (pairing.EOS[0],)
        )

    draw = holdout_eval.generate(prompt, 1, 2, 4096, draw)
    seq, forced = holdout_eval.checked(
        draw,
        prompt,
        4096,
        synthetic_t14_settings(),
    )
    assert forced and seq[3840:3842] == MARKERS.close
    assert calls == [(prompt, 3840, 1), (prompt + draw.prefix + MARKERS.close, 254, 2)]


if __name__ == "__main__":
    root, *args = sys.argv[1:]
    patch = pytest.MonkeyPatch()
    draw_factory = setup(Path(root), patch)
    if args[0] == "main":
        sys.argv = ["stub", "worker", *args]
        raise SystemExit(holdout_runner.main())
    patch.setattr(pairing, "hf_draw", draw_factory)
    sys.argv = ["stub", "worker", *args]
    raise SystemExit(runner.main())
