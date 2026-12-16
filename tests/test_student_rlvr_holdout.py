"""Synthetic CPU tests for exact caps, both supervised shards, and score release."""

import hashlib
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

try:
    import torch
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    pytest.skip("Requires PyTorch", allow_module_level=True)
from safetensors.torch import save_file

from cmt_verifier import worker as verifier
from cmt_verifier.contracts import Rational, answer_kind, make_result
from tests.rlvr_settings import synthetic_t14_settings
from tools.student_rl14b import runtime, state
from tools.student_rl14b.contracts import file_sha
from tools.student_rlvr16 import protocol as p
from tools.student_rlvr_holdout import evaluation, protocol, runner
from tools.student_rlvr_reserved.trajectories import MARKERS
from tools.student_rollout_screen import pairing


@pytest.mark.parametrize("cap", [4096, 8192])
def test_exact_open_split_and_token_budget(cap):
    prompt = (42, MARKERS.open_id)
    prefix = (42,) * (cap - 256)
    calls = []

    def draw(context, limit, seed):
        calls.append((context, limit, seed))
        return prefix if len(calls) == 1 else (43,) * limit

    item = evaluation.generate(prompt, 1, 19, cap, draw)
    sequence, forced = evaluation.checked(item, prompt, cap, synthetic_t14_settings())
    assert forced and len(sequence) == cap
    assert calls == [(prompt, cap - 256, 1), (prompt + prefix + MARKERS.close, 254, 19)]


class Tiny(torch.nn.Module):
    def __init__(self, final=False):
        super().__init__()
        self.lora_A = torch.nn.Parameter(torch.tensor([float(final)]), requires_grad=False)

    def gradient_checkpointing_disable(self):
        pass


def synthetic(root, monkeypatch=None):
    def set_attr(obj, attr, value):
        if monkeypatch is None:
            setattr(obj, attr, value)
        else:
            monkeypatch.setattr(obj, attr, value)

    initial = state.adapter_hash(Tiny())
    final = state.adapter_hash(Tiny(final=True))
    tok = SimpleNamespace(decode=lambda ids, **kw: str(ids[0]))

    def admit(path, stage):
        grant = runner.prior.read(path)
        assert grant["stage"] == stage
        return grant, runner.prior.read(path.parent / "protocol.json")

    def fake_draw(torch_module, model, check):
        def draw(context, limit, seed):
            check()
            token = 43 if state.adapter_hash(model) == final else 42
            if context[0] == 50:
                token = 44
            return (token, pairing.EOS[0])

        return draw

    def refs(groups, packets, scope):
        assert scope == "train"
        return {
            g["example_id"]: SimpleNamespace(
                public=SimpleNamespace(problem=SimpleNamespace(task="normal_order")),
                private=SimpleNamespace(
                    reference=SimpleNamespace(
                        coefficients=(Rational(numerator=0),) * 3,
                        terms=(),
                    )
                ),
            )
            for g in groups
        }

    def verify(request, completion):
        if completion.raw not in (b"43", b"44"):
            return make_result(request, "invalid", "json")
        count = 3 if answer_kind(request) == "series" else 30
        return make_result(
            request, "correct", "verified", coefficients=request.reference, checks=(True,) * count
        )

    set_attr(p, "ROOT", root)
    set_attr(p, "path", lambda name: root / name)
    set_attr(runtime, "INITIAL", initial)
    set_attr(protocol, "PILOT", "pilot")
    set_attr(protocol, "admit", admit)
    set_attr(
        protocol,
        "final_identity",
        lambda: dict(
            adapter_sha256=final,
            files_sha256={
                "adapter.safetensors": file_sha(root / "pilot/train/state-16/adapter.safetensors")
            },
        ),
    )
    set_attr(runner.pilot, "load_runtime", lambda *_: (torch, Tiny(), tok))
    set_attr(runner.pilot.native, "checkpoint", lambda *_: None)
    set_attr(runner, "occupancy", lambda _: {})
    set_attr(pairing, "hf_draw", fake_draw)
    set_attr(runner.prior, "parent", lambda: {})
    set_attr(runner.prior, "tokenizer", lambda *_: tok)
    set_attr(runner.pipeline, "selected_references", refs)
    set_attr(verifier, "verify_series", verify)


def case(root):
    folder = root / "screen"
    folder.mkdir()
    adapter = root / "pilot/train/state-16/adapter.safetensors"
    adapter.parent.mkdir(parents=True)
    save_file(state.adapter_tensors(Tiny(final=True)), str(adapter))
    rows = [
        dict(
            example_id=f"p-{family}-{i}",
            leakage_group_id=f"g-{family}-{i}",
            family=family,
            predicate=predicate,
            partition="train",
            development_role=None,
        )
        for family, predicate in protocol.selection.PREDICATES.items()
        for i in range(17)
    ]
    exclude = {row["leakage_group_id"] for row in rows if row["example_id"].endswith("-0")}
    groups, _ = protocol.picked(rows, exclude)
    assert groups == protocol.picked(rows[::-1], exclude)[0]
    assert not {r["leakage_group_id"] for r in groups} & exclude
    ordinary, control = {}, {}
    for row in groups:
        key = row["example_id"]
        meta = {k: row[k] for k in ("example_id", "leakage_group_id", "family", "partition")}
        ordinary[key] = dict(
            meta,
            public_prompt="stub",
            prompt_ids=[42],
            public_prompt_sha256=hashlib.sha256(b"stub").hexdigest(),
        )
        if row["family"] == "normal_order":
            modified = "stub\n" + protocol.CONTROL
            control[key] = dict(
                meta,
                public_prompt=modified,
                prompt_ids=[50],
                public_prompt_sha256=hashlib.sha256(modified.encode()).hexdigest(),
            )
    packet_file = folder / "public-packets.json"
    p.save(packet_file, dict(ordinary=ordinary, format_only=control))
    p.save(
        folder / "protocol.json",
        dict(
            groups=groups,
            settings=synthetic_t14_settings(),
            snapshot="base",
            initial_adapter_sha256=runtime.INITIAL,
            final_adapter_sha256=state.adapter_hash(Tiny(final=True)),
            output_counts=dict(main=160, diagnostic=32),
            packet_sha256=file_sha(packet_file),
        ),
    )
    return folder


def test_supervised_two_stage_cpu_wiring_and_scoring(tmp_path, monkeypatch):
    synthetic(tmp_path, monkeypatch)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    supervise = runner.pipeline.supervise

    def supervised(out, commands, pins, hard_seconds):
        assert hard_seconds == protocol.HARD[pins["stage"]]
        converted = {}
        for uuid, (argv, env) in commands.items():
            stage, grant, gpu = argv[6], argv[7], argv[9]
            converted[uuid] = (
                [
                    sys.executable,
                    "-B",
                    "-u",
                    str(Path(__file__).resolve()),
                    str(tmp_path),
                    stage,
                    grant,
                    gpu,
                ],
                dict(env, CUDA_VISIBLE_DEVICES=""),
            )
        return supervise(out, converted, pins, hard_seconds=90)

    monkeypatch.setattr(runner.pipeline, "supervise", supervised)
    folder = case(tmp_path)
    pins = {}
    for stage in protocol.CAP:
        grant = folder / f"{stage}.approved.json"
        p.save(grant, dict(stage=stage))
        assert runner.launch(stage, grant) == 0
        out = folder / stage
        pins[stage] = dict(
            grant=file_sha(grant),
            launcher=file_sha(out / "launcher-exit.json"),
            completion={
                uuid: file_sha(out / f"gpu{i}/complete.json")
                for i, uuid in enumerate(runner.prior.GPU_UUIDS)
            },
        )
    score = folder / "score.approved.json"
    p.save(score, dict(stage="score", stages=pins))
    runner.score(score)
    result = runner.prior.read(folder / "score/aggregate.json")
    assert result["main"]["normal_final16_minus_a56"]["net"] == 32
    assert result["main"]["normal_final16_minus_format"]["net"] == 0
    assert result["main"]["p1_final16_minus_a56"]["net"] == 32
    assert result["diagnostic"]["adapter_gap_8192"]["net"] == 16
    assert result["diagnostic"]["final16_8192_minus_4096"]["net"] == 0
    assert result["arms"]["main"]["normal_order"]["format"]["parsed"] == 32
    assert runner.prior.read(folder / "score/exit.json")["returncode"] == 0

    bad = dict(pins, main=dict(pins["main"], launcher="0" * 64))
    with pytest.raises(ValueError, match="pinned input"):
        evaluation.score_verified(
            folder,
            runner.prior.read(folder / "protocol.json"),
            bad,
            runner.prior.read(folder / "public-packets.json"),
            lambda: pytest.fail("references opened before both verified exits"),
            None,
        )


if __name__ == "__main__":
    root, stage, grant, gpu = sys.argv[1:]
    synthetic(Path(root))
    sys.argv = ["stub", "worker", stage, grant, "--gpu", gpu]
    raise SystemExit(runner.main())
