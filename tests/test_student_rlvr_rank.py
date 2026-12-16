"""Synthetic rank campaign with the real supervisor, updater, resume, and score gates."""

import hashlib
import json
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

from cmt_verifier import worker as verifier
from cmt_verifier.contracts import make_result
from tests.rlvr_settings import synthetic_t14_settings
from tools.student_rl14b import state
from tools.student_rl14b.contracts import file_sha
from tools.student_rlvr16 import protocol as p
from tools.student_rlvr_direct.protocol import SUFFIX
from tools.student_rlvr_rank import evaluation, lineage, protocol, runner, runtime, training
from tools.student_rlvr_rank import selection as s
from tools.student_rollout_screen import pairing


class Tiny(torch.nn.Module):
    def __init__(self, rank):
        super().__init__()
        self.lora_A = torch.nn.Parameter(torch.full((1,), rank / 8.0))
        self.lora_B = torch.nn.Parameter(torch.zeros(1))
        self.config = SimpleNamespace(use_cache=False)

    def gradient_checkpointing_disable(self):
        pass

    def gradient_checkpointing_enable(self, **_):
        pass


class Backend:
    def __init__(self, model, memory):
        self.model, self.memory = model, memory

    def backward(self, slot, advantage):
        # A synthetic differentiable loss gives the real accepted optimizer finite gradients.
        loss = (self.model.lora_A + self.model.lora_B).sum() * advantage * (slot.sample + 1)
        loss.backward()
        self.memory()
        return float(loss.detach()), 0.0


def row(i, draws=4):
    return dict(
        example_id=f"problem-{i}",
        leakage_group_id=f"group-{i}",
        family="normal_order",
        partition="train",
        development_role=None,
        predicate="normal_ordinary",
        gpu_index=i % 2,
        seed_pairs=[[i * 100 + j, j + 1000] for j in range(draws)],
    )


def stubs(root, patch):
    tok = SimpleNamespace(decode=lambda ids, **_: str(ids[0]))
    patch.setattr(p, "ROOT", root)
    patch.setattr(p, "path", lambda name: root / name)
    for key, value in dict(
        UPDATES=2,
        EPOCH_UPDATES=1,
        MIDPOINT=1,
        HOLDOUT=2,
        HOLDOUT_DRAWS=2,
        TRAIN_HARD=30,
        TRAIN_SOFT=20,
        EVAL_HARD=30,
        EVAL_SOFT=20,
    ).items():
        patch.setattr(s, key, value)
    import tools.student_rlvr16.deadlines as deadlines

    patch.setattr(deadlines, "MIN_REMAINING", 0.1)
    patch.setattr(runner.io, "parent", lambda: {})
    patch.setattr(runner.io, "tokenizer", lambda _: tok)
    patch.setattr(
        protocol,
        "validate",
        lambda folder: (
            runner.io.read(folder / "protocol.json"),
            runner.io.read(folder / "selection.json"),
        ),
    )
    patch.setattr(training.prior, "ReservedBackend", Backend)

    def load(out, gpu, snapshot, rank, trainable):
        model = Tiny(rank).requires_grad_(trainable)
        sha = state.adapter_hash(model)
        p.save(out / "rank-runtime.json", dict(rank=rank, adapter_sha256=sha, zero_b=True))
        return torch, model, tok, sha

    def memory(torch_module, out, key, points):
        points.append(key)
        if (
            out.parent.name == "a001"
            and out.parent.parent.name == "train-r8"
            and out.name == "gpu0"
        ):
            if key == "rollout-001":
                raise RuntimeError("synthetic interruption")

    def draw_factory(torch_module, model, deadline):
        def draw(context, limit, seed):
            deadline()
            assert context[-4:] == SUFFIX and limit == 3840
            return (42 + seed % 2, pairing.EOS[0])

        return draw

    def refs(groups, packets, scope):
        assert scope == "train"
        return {
            g["example_id"]: SimpleNamespace(
                public=SimpleNamespace(problem=SimpleNamespace(task="normal_order")),
                private=SimpleNamespace(reference=SimpleNamespace(terms=())),
            )
            for g in groups
        }

    def verify(request, completion):
        if completion.raw != b"43":
            return make_result(request, "invalid", "json")
        return make_result(request, "correct", "verified", coefficients=(), checks=(True,) * 30)

    patch.setattr(runtime, "load", load)
    patch.setattr(runner.io.native, "checkpoint", memory)
    patch.setattr(pairing, "hf_draw", draw_factory)
    patch.setattr(runner.pipeline, "selected_references", refs)
    patch.setattr(verifier, "verify_series", verify)


def fixture(root):
    folder = root / "rank"
    folder.mkdir()
    train = [[row(i) for i in range(k, k + 4)] for k in (0, 4)]
    holdout = [row(i, 2) for i in (8, 9)]
    selected = dict(train=train, holdout=holdout)
    p.save(folder / "selection.json", selected)
    hashes = {}
    for scope, groups in [("train", [g for batch in train for g in batch]), ("holdout", holdout)]:
        name = folder / f"{scope}-public.json"
        p.save(
            name,
            {
                g["example_id"]: dict(
                    g,
                    public_prompt="stub",
                    prompt_ids=[41, *SUFFIX],
                    public_prompt_sha256=hashlib.sha256(b"stub").hexdigest(),
                )
                for g in groups
            },
        )
        hashes[scope] = file_sha(name)
    p.save(
        folder / "protocol.json",
        dict(
            snapshot="base",
            settings=synthetic_t14_settings(),
            packets_sha256=hashes,
            initial_adapter_sha256=state.adapter_hash(Tiny(8)),
            gpu_uuids=list(runner.io.GPU_UUIDS),
            selection_sha256=file_sha(folder / "selection.json"),
            inference=dict(bootstrap_seed=10, bootstrap_draws=101, interval=0.95),
        ),
    )
    p.save(
        folder / "source.accepted.json",
        dict(
            decision="ACCEPTED_direct_normal_rank_protocol",
            protocol_sha256=file_sha(folder / "protocol.json"),
        ),
    )
    return folder


def grant(folder, stage, **add):
    payload = protocol.grant_shape(stage, file_sha(folder / "protocol.json"), True)
    payload.update(review_sha256=file_sha(folder / "source.accepted.json"), **add)
    if stage in s.TRAIN_G:
        path = lineage.attempt_grant(folder, stage, payload["attempt"])
    else:
        path = folder / f"{stage}.approved.json"
    p.save(path, payload)
    return path


def test_matched_schedule():
    rows = [row(i) for i in range(131)]
    excluded = {"group-0"}
    chosen = s.choose(rows, excluded)
    assert chosen == s.choose(rows[::-1], excluded)
    assert chosen["epoch_sizes"] == [96] * 5 and chosen["unused"] == 2
    holdout = {g["leakage_group_id"] for g in chosen["holdout"]}
    assert len(holdout) == 32 and all(len(g["seed_pairs"]) == 8 for g in chosen["holdout"])
    previous = None
    for i in range(5):
        groups = [g for batch in chosen["train"][24 * i : 24 * (i + 1)] for g in batch]
        ids = {g["leakage_group_id"] for g in groups}
        assert len(ids) == 96 and not ids & (holdout | excluded)
        assert previous is None or ids == previous
        previous = ids


def test_rank32_seeded_a_and_zero_b():
    import peft
    from transformers import Qwen3Config, Qwen3ForCausalLM

    def model():
        return Qwen3ForCausalLM(
            Qwen3Config(
                hidden_size=32,
                intermediate_size=64,
                num_hidden_layers=1,
                num_attention_heads=2,
                num_key_value_heads=1,
                head_dim=16,
                vocab_size=64,
            )
        )

    first = runtime.attach_rank32(torch, peft, model(), True)
    second = runtime.attach_rank32(torch, peft, model(), False)
    assert runtime.check_adapter(torch, first, 32, True) == runtime.check_adapter(
        torch, second, 32, False
    )
    assert state.adapter_hash(first) == state.adapter_hash(second)
    tokens = torch.tensor([[12, 13]])
    first.eval()
    with torch.no_grad():
        logits = first(tokens).logits
        with first.disable_adapter():
            assert torch.equal(logits, first(tokens).logits)


def test_supervised_resume_and_three_arm_cpu_score(tmp_path, monkeypatch):
    stubs(tmp_path, monkeypatch)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    supervise = runner.pipeline.supervise

    def convert(out, commands, pins, hard_seconds):
        wrapped = {}
        for uuid, (argv, env) in commands.items():
            assert argv[4:6] == ["tools.student_rlvr_rank.runner", "worker"]
            assert env["CUDA_VISIBLE_DEVICES"] == uuid
            wrapped[uuid] = (
                [
                    sys.executable,
                    "-B",
                    "-u",
                    str(Path(__file__).resolve()),
                    str(tmp_path),
                    *argv[6:],
                ],
                env,
            )
        return supervise(out, wrapped, pins, hard_seconds=hard_seconds)

    monkeypatch.setattr(runner.pipeline, "supervise", convert)
    folder = fixture(tmp_path)
    name = "train-r8"
    assert runner.launch(name, grant(folder, name)) == 1
    stopped = lineage.capture(folder, name, 1)
    assert list(stopped["markers"]) == ["complete-update-000.json"] and stopped["report"] is None
    assert runner.launch(name, grant(folder, name, attempt=2, previous_attempts=[stopped])) == 0
    rank8 = [stopped, lineage.capture(folder, name, 2)]
    assert list(rank8[1]["markers"]) == ["complete-update-001.json"]
    spec = runner.io.read(folder / "protocol.json")
    reports, checkpoints, _ = lineage.history(folder, name, rank8, spec, finished=True)
    assert [r["update"] for r in reports] == [0, 1] and sorted(checkpoints) == [1, 2]
    assert all(r["correct"] == 8 and r["mixed_groups"] == 4 for r in reports)
    with pytest.raises(ValueError, match="pinned input"):
        lineage.history(folder, name, [stopped | {"exit": "0" * 64}], spec)
    name = "train-r32"
    assert runner.launch(name, grant(folder, name, rank8_evidence=rank8)) == 0
    record = {"train-r8": rank8, name: [lineage.capture(folder, name, 1)]}
    for stage in s.EVAL_G:
        assert runner.launch(stage, grant(folder, stage, training_evidence=record)) == 0
    pins = {stage: evaluation.capture(folder, stage) for stage in s.EVAL_G}
    path = grant(folder, "score", evaluation_evidence=pins)
    runner.score(path)
    result = runner.io.read(folder / "score/aggregate.json")
    assert all(a["draws"] == 4 and a["correct"] == 2 for a in result["arms"].values())
    assert all(row["net"] == 0 and row["holm_p"] == 1 for row in result["paired"].values())
    assert runner.io.read(folder / "score/exit.json")["returncode"] == 0

    path = folder / "eval-r32/gpu1/draw-001.json"
    path.write_text(json.dumps({"malformed": True}))
    (folder / "score").rename(folder / "score-passed")
    monkeypatch.setattr(
        runner.pipeline,
        "selected_references",
        lambda *_: pytest.fail("reference before complete verified arms"),
    )
    with pytest.raises(ValueError, match="pinned input"):
        runner.score(folder / "score.approved.json")
    assert runner.io.read(folder / "score/exit.json")["returncode"] == 1


if __name__ == "__main__":
    root, *args = sys.argv[1:]
    stubs(Path(root), pytest.MonkeyPatch())
    sys.argv = ["synthetic", "worker", *args]
    raise SystemExit(runner.main())
