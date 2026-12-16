"""Real CPU process supervisor, persistent IPC, optimizer and matched-score wiring."""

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

from cmt_verifier import worker as verifier_worker
from cmt_verifier.contracts import Rational, answer_kind, make_result
from tests.rlvr_settings import synthetic_t14_settings
from tools.student_rl14b import runtime, state
from tools.student_rl14b.contracts import file_sha
from tools.student_rlvr16 import protocol as p
from tools.student_rlvr_reserved import admission, evaluation, pipeline, runner, selection, training
from tools.student_rollout_screen import pairing


class Tiny(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.lora_A = torch.nn.Parameter(torch.tensor([0.25]))
        self.lora_B = torch.nn.Parameter(torch.tensor([0.50]))
        self.config = SimpleNamespace()

    def gradient_checkpointing_disable(self):
        pass

    def gradient_checkpointing_enable(self, **_):
        pass


class TinyBackend:
    def __init__(self, model, checkpoint):
        self.model = model
        self.checkpoint = checkpoint

    def backward(self, slot, advantage):
        loss = (self.model.lora_A.square() + self.model.lora_B.square()).sum() / 16
        loss.backward()
        self.checkpoint()
        return float(loss.detach()), 0.0


def stub(root, stale=False):
    def decode(ids, **_):
        return str(ids[0])

    tokenizer = SimpleNamespace(decode=decode)

    def refs(groups, packets, scope):
        return {
            group["example_id"]: SimpleNamespace(
                public=SimpleNamespace(problem=SimpleNamespace(task="normal_order")),
                private=SimpleNamespace(
                    reference=SimpleNamespace(
                        coefficients=(Rational(numerator=0),) * 3,
                        terms=(),
                    )
                ),
            )
            for group in groups
        }

    def verify(req, completion):
        threshold = 2 if completion.raw == b"43" else 1
        if int(req.sample_id) >= threshold:
            return make_result(req, "invalid", "json")
        count = 3 if answer_kind(req) == "series" else 30
        return make_result(
            req, "correct", "verified", coefficients=req.reference, checks=(True,) * count
        )

    def fake_draw(torch_module, model, check):
        def draw(context, cap, seed):
            check()
            return (42 if state.adapter_hash(model) == runtime.INITIAL else 43, pairing.EOS[0])

        return draw

    def fake_load(out, gpu, snapshot, trainable):
        return torch, Tiny().requires_grad_(trainable), tokenizer

    def fake_admit(path, stage):
        grant = runner.prior.read(path)
        assert grant["stage"] == stage
        spec = runner.prior.read(path.parent / "protocol.json")
        return grant, spec, runner.prior.read(path.parent / "selected.json")

    def path(name):
        return root / name

    p.ROOT = root
    p.path = path
    runtime.INITIAL = state.adapter_hash(Tiny())
    admission.admit = fake_admit
    runner.load_runtime = fake_load
    runner.native.checkpoint = lambda *_: None
    runner.native.generation_settings = synthetic_t14_settings
    runner.prior.tokenizer = lambda *_: tokenizer
    runner.prior.parent = lambda: {}
    pairing.hf_draw = fake_draw
    pipeline.selected_references = refs
    verifier_worker.verify_series = verify
    training.ReservedBackend = TinyBackend
    if stale:
        publish = training.publish_ready

        def corrupt(path, body):
            if path.name == "gpu1.json":
                body = dict(body, policy_sha256="0" * 64)
            publish(path, body)

        training.publish_ready = corrupt


def case(root):
    campaign = root / "campaign"
    campaign.mkdir()
    rows = []
    for family, predicate in selection.PREDICATES.items():
        for i in range(36):
            key = f"{family}-{i}"
            rows.append(
                dict(
                    example_id=key,
                    leakage_group_id=f"g-{key}",
                    family=family,
                    predicate=predicate,
                    partition="train" if i < 32 else "ml_development",
                    development_role=None if i < 32 else "model_selection",
                )
            )
    selected = selection.select(rows, set())
    p.save(campaign / "selected.json", selected)
    packet_sha = {}
    for scope, groups in (
        ("train", [g for batch in selected["train"] for g in batch]),
        ("dev", selected["dev"]),
    ):
        packets = {
            g["example_id"]: dict(
                **{
                    k: g[k]
                    for k in (
                        "example_id",
                        "leakage_group_id",
                        "family",
                        "partition",
                        "development_role",
                    )
                },
                prompt_ids=[42],
                public_prompt="synthetic",
                public_prompt_sha256=hashlib.sha256(b"synthetic").hexdigest(),
            )
            for g in groups
        }
        name = campaign / f"{scope}-public.json"
        p.save(name, packets)
        packet_sha[scope] = file_sha(name)
    p.save(
        campaign / "protocol.json",
        dict(
            selection_sha256="synthetic",
            packet_sha256=packet_sha,
            snapshot="model",
            settings=synthetic_t14_settings(),
            open_id=151667,
            close_ids=[151668, 271],
        ),
    )
    return campaign


def launch_fake(monkeypatch, root, stale=False):
    supervise = pipeline.supervise

    def launch_stubs(out, commands, pins):
        converted = {}
        for uuid, (argv, env) in commands.items():
            stage, grant, gpu = argv[6], argv[7], argv[9]
            converted[uuid] = (
                [
                    sys.executable,
                    "-B",
                    "-u",
                    str(Path(__file__).resolve()),
                    str(root),
                    stage,
                    grant,
                    gpu,
                    str(stale and gpu == "1"),
                ],
                dict(env, CUDA_VISIBLE_DEVICES=""),
            )
        return supervise(out, converted, pins, hard_seconds=90)

    monkeypatch.setattr(pipeline, "supervise", launch_stubs)


def install_parent_stub(monkeypatch, root):
    # Restore process-global test stubs after each test, including failures.
    for obj, attributes in (
        (p, ("ROOT", "path")),
        (runtime, ("INITIAL",)),
        (admission, ("admit",)),
        (runner, ("load_runtime",)),
        (runner.native, ("checkpoint", "generation_settings")),
        (runner.prior, ("tokenizer", "parent")),
        (pairing, ("hf_draw",)),
        (pipeline, ("selected_references",)),
        (verifier_worker, ("verify_series",)),
        (training, ("ReservedBackend",)),
    ):
        for name in attributes:
            monkeypatch.setattr(obj, name, getattr(obj, name))
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    stub(root)


def test_full_cpu_supervisor_train_two_eval_arms_and_score(tmp_path, monkeypatch):
    install_parent_stub(monkeypatch, tmp_path)
    launch_fake(monkeypatch, tmp_path)
    folder = case(tmp_path)
    train_grant = folder / "train.approved.json"
    p.save(train_grant, dict(stage="train", protocol_sha256="synthetic"))
    assert runner.launch("train", train_grant) == 0
    train = folder / "train"
    assert runner.prior.read(train / "report.json")["optimizer_steps"] == 16
    assert runner.prior.read(train / "report.json")["families"]["p1"]["mixed_groups"] > 0
    train_pins = dict(
        grant=file_sha(train_grant),
        launcher=file_sha(train / "launcher-exit.json"),
        report=file_sha(train / "report.json"),
        manifest=file_sha(train / "state-16/manifest.json"),
    )
    arm_pins = {}
    for arm in evaluation.ARMS:
        grant = folder / f"{arm}.approved.json"
        p.save(
            grant, dict(stage=arm, **({"train_evidence": train_pins} if arm == "final16" else {}))
        )
        assert runner.launch(arm, grant) == 0
        out = folder / arm
        arm_pins[arm] = dict(
            grant=file_sha(grant),
            launcher=file_sha(out / "launcher-exit.json"),
            completion={
                uuid: file_sha(out / f"gpu{i}/complete.json")
                for i, uuid in enumerate(runner.prior.GPU_UUIDS)
            },
        )
    grant = folder / "score.approved.json"
    p.save(grant, dict(stage="score", train_evidence=train_pins, eval_evidence=arm_pins))
    runner.score(grant)
    report = runner.prior.read(folder / "score/aggregate.json")
    assert report["verdict"] == "promising_for_replication"
    assert report["all"]["gains"] == 8 and report["all"]["losses"] == 0
    assert report["all"]["a56"]["parsed"] == 8 and report["all"]["final16"]["parsed"] == 16
    assert runner.prior.read(folder / "score/exit.json")["returncode"] == 0


def test_stale_worker_receipt_stops_before_first_commit(tmp_path, monkeypatch):
    install_parent_stub(monkeypatch, tmp_path)
    launch_fake(monkeypatch, tmp_path, stale=True)
    folder = case(tmp_path)
    grant = folder / "train.approved.json"
    p.save(grant, dict(stage="train", protocol_sha256="synthetic"))
    assert runner.launch("train", grant) == 1
    out = folder / "train"
    assert not list(out.glob("complete-update-*.json"))
    failure = runner.prior.read(out / "gpu0/FAILED.json")
    assert "remote receipt freshness" in failure["private_traceback"]
    assert (
        runner.prior.read(out / "launcher-exit.json")["returncodes"][runner.prior.GPU_UUIDS[0]] == 1
    )


def test_expiry_and_dev_roles_fail_closed(monkeypatch):
    monkeypatch.setattr(pipeline.time, "monotonic", lambda: 100.0)
    pipeline.current_request(dict(update=2, expires_at=200.0), 2, 300.0)
    with pytest.raises(ValueError, match="expired or stale"):
        pipeline.current_request(dict(update=2, expires_at=100.0), 2, 300.0)
    group = dict(
        example_id="e",
        leakage_group_id="g",
        family="p1",
        partition="ml_development",
        development_role="model_selection",
    )
    packet = dict(
        group, public_prompt="stub", public_prompt_sha256=hashlib.sha256(b"stub").hexdigest()
    )
    evaluation.check_dev_packet(group, packet)
    for field, value in (
        ("family", "sw"),
        ("leakage_group_id", "other"),
        ("partition", "train"),
        ("development_role", "calibration"),
    ):
        with pytest.raises(ValueError, match="exact dev packet"):
            evaluation.check_dev_packet(group, dict(packet, **{field: value}))


if __name__ == "__main__":
    root, stage, grant, gpu, stale = sys.argv[1:]
    stub(Path(root), stale == "True")
    sys.argv = ["stub", "worker", stage, grant, "--gpu", gpu]
    raise SystemExit(runner.main())
