"""CPU-only scheduler and evidence tests for the isolated adapter runner."""

from __future__ import annotations

import sys
from collections.abc import Iterator
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any, cast

import pytest

from tools.rlaif import fermionic_adapter_run as run
from tools.rlaif.answer_key_campaign import PublicTask
from tools.rlaif.answer_key_rewards import AnswerKeyUpdate
from tools.student_rl14b import runtime
from tools.student_rl14b.contracts import Position, digest, file_sha


def campaign(
    root: Path,
    *,
    keys: int = 12,
    epochs: int = 1,
    cap: int = 2,
    holdout_count: int = 48,
    holdout_draws: int = 8,
    warm: dict[str, Any] | None = None,
) -> Path:
    root.joinpath("training").mkdir()
    root.joinpath("holdout").mkdir()
    train = [{"case_id": f"t{i}", "prompt": f"Train {i}"} for i in range(keys)]
    holdout = [{"case_id": f"h{i}", "prompt": f"Holdout {i}"} for i in range(holdout_count)]
    files = (
        train,
        {x["case_id"]: {"key": "1", "teacher_evidence": "test"} for x in train},
        holdout,
        {x["case_id"]: "1" for x in holdout},
    )
    protocol = dict(
        version=run.VERSION,
        training_order_seed=811623009,
        training_generation_seed=818474102,
        holdout_generation_seed=877601492,
        statistics_seed=299543827,
        max_updates=cap,
        training_epochs=epochs,
        groups_per_update=4,
        rollouts_per_group=4,
        minimum_parseable_per_update=12,
        minimum_correctness_mixed_per_update=1,
        max_post_update_kl=0.1,
        lora_rank=8,
        lora_alpha=16,
        holdout_count=holdout_count,
        holdout_draws=holdout_draws,
    )
    if warm is not None:
        protocol.update(version=run.WARM_VERSION, warm_start=warm, include_original_arm=True)
    for (field, relative), content in zip(run.INPUTS.items(), files, strict=True):
        path = root / relative
        run._write(path, content)
        protocol[field] = file_sha(path)
    run._write(root / "protocol.json", protocol)
    return root


def test_schedule_uses_distinct_tasks_per_epoch_and_logs_remainders(tmp_path: Path) -> None:
    root = campaign(tmp_path, keys=9, epochs=2)
    cfg = run.Campaign.load(root)
    _, keys = run._training_data(cfg)
    schedule, dropped = run._schedule(cfg, keys)
    assert [row["epoch"] for row in schedule] == [0, 0, 1, 1]
    for i in range(2):
        included = [case for row in schedule[2 * i : 2 * i + 2] for case in row["cases"]]
        assert len(set(included)) == 8 and len(dropped[i]) == 1
        assert set(included + dropped[i]) == set(keys)
    assert run._schedule(cfg, dict(reversed(list(keys.items())))) == (schedule, dropped)
    training_seeds = {seed for row in schedule for seed in row["seeds"]}
    assert len(training_seeds) == 16
    holdout_seeds = {run._holdout_seed(cfg, i) for i in range(48)}
    assert len(holdout_seeds) == 48 and not holdout_seeds & training_seeds


@dataclass
class Objective:
    preclip_norm: float = 1.0


class Model:
    def __init__(self) -> None:
        self.policy = runtime.INITIAL
        self.requires_grad = True

    def requires_grad_(self, setting: bool) -> None:
        self.requires_grad = setting

    def named_parameters(self) -> tuple[tuple[str, Any], ...]:
        return ()


class Opt:
    def __init__(self) -> None:
        self.step = 0

    def state_dict(self) -> dict[str, Any]:
        return {
            "state": {0: {"step": SimpleNamespace(item=lambda: self.step)}} if self.step else {},
            "param_groups": [{"params": [0]}],
        }


class Tokenizer:
    def decode(self, ids: tuple[int, ...], **_: Any) -> str:
        return f"<final>{ids[0] - 10}</final>"


class Logits:
    def all(self) -> bool:
        return True

    def contiguous(self) -> Logits:
        return self

    def numpy(self) -> Logits:
        return self

    def tobytes(self) -> bytes:
        return b"deterministic-fp32-output"


@pytest.fixture
def cpu_runtime(monkeypatch: pytest.MonkeyPatch) -> Iterator[SimpleNamespace]:
    import tools.student_rl14b as native

    env = SimpleNamespace(
        calls=[], steps=0, interrupt=False, uniform_seeds=set(), loads=0, rng_seeds=[]
    )
    state = ModuleType("tools.student_rl14b.state")
    update = ModuleType("tools.student_rl14b.update")
    smoke = ModuleType("tools.student_rl14b.smoke")
    sampler = ModuleType("tools.rlaif.answer_key_student")
    adapter = ModuleType("tools.student_rl14b_eval.adapter")

    def save(path: Path, model: Model, opt: Opt, pos: Position, bindings: Any) -> Any:
        path.mkdir()
        for name in run.CHECKPOINT_FILES:
            run._write(path / name, {"fixture": name})
        result = dict(
            version="student14b-minimal-state-v1",
            bindings=bindings,
            position={"branch": pos.branch, "next_update": pos.next_update},
            adapter_sha256=model.policy,
            optimizer_sha256=opt_hash(opt),
            files_sha256={n: file_sha(path / n) for n in run.CHECKPOINT_FILES},
        )
        run._write(path / "manifest.json", result)
        return result

    def load(path: Path, model: Model, opt: Opt, bindings: Any) -> Position:
        body = run._read(path / "manifest.json")
        assert body["bindings"] == bindings
        model.policy = body["adapter_sha256"]
        pos = Position(**body["position"])
        opt.step = pos.next_update
        return pos

    def opt_hash(opt: Opt) -> str:
        return digest(opt.step)

    def apply(
        model: Model,
        opt: Opt,
        batch: run.FermionicRunBatch,
        feedback: AnswerKeyUpdate,
        pos: Position,
        backend: Any,
        *,
        actions: Any,
    ) -> Objective:
        batch.check()
        feedback.check(batch)
        assert pos.next_update == opt.step == batch.update
        assert model.policy == batch.policy_sha256
        before = model.policy
        before_optimizer = opt_hash(opt)
        opt.step += 1
        env.steps += 1
        model.policy = digest(["adapter", opt.step])
        for i, kind in enumerate(run.ACTION_ORDER):
            actions.append(
                {
                    "kind": kind,
                    "update": pos.next_update,
                    "branch": pos.branch,
                    "adapter_sha256": before if i < 4 else model.policy,
                    "optimizer_sha256": before_optimizer if i < 4 else opt_hash(opt),
                }
            )
        if env.interrupt:
            raise ArithmeticError("lost after AdamW")
        pos.next_update += 1
        return Objective()

    def sample(
        torch: Any,
        model: Model,
        tokenizer: Tokenizer,
        task: PublicTask,
        seed: int,
        count: int,
    ) -> Any:
        env.calls.append((task.case_id, seed, count, model.policy))
        answer = 1 if task.case_id.startswith("t") or model.policy != runtime.INITIAL else 2
        values = [answer] * count
        if count == 4 and seed not in env.uniform_seeds:
            values[-1] = 2
        return (50,), [((10 + v, 151645), False, f"<final>{v}</final>") for v in values]

    def load_model(_path: Path) -> Any:
        env.loads += 1
        return (
            SimpleNamespace(
                isfinite=lambda x: x, no_grad=nullcontext, manual_seed=env.rng_seeds.append
            ),
            Model(),
            Tokenizer(),
        )

    def copy_model(model: Model, _path: Path, expected: str) -> None:
        model.policy = expected

    for module, functions in (
        (
            state,
            dict(
                save=save,
                load=load,
                optimizer_hash=opt_hash,
                adapter_hash=lambda m: m.policy,
                tensor_hash=digest,
            ),
        ),
        (
            update,
            dict(
                optimizer=lambda m: Opt(),
                apply_update=apply,
                NativeBackend=lambda m: SimpleNamespace(kernel=object()),
            ),
        ),
        (smoke, dict(base_evidence=lambda m: {"base": 1}, check_base=lambda a, b: a == b)),
        (
            sampler,
            dict(
                sample=sample,
                encode_prompt=lambda tok, task: (50,),
                post_update_kl=lambda *a: 0.01,
                probe=lambda *a: Logits(),
            ),
        ),
        (adapter, dict(copy_frozen_adapter=copy_model)),
    ):
        module.__dict__.update(functions)
        monkeypatch.setitem(sys.modules, module.__name__, module)
        if module in (state, update, smoke):
            monkeypatch.setattr(native, module.__name__.split(".")[-1], module, raising=False)
    monkeypatch.setattr(run, "_load_model", load_model)
    yield env


def test_skip_then_resume_and_never_repeat_claimed_step(
    tmp_path: Path,
    cpu_runtime: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = campaign(tmp_path)
    cfg = run.Campaign.load(root)
    _, keys = run._training_data(cfg)
    schedule, _ = run._schedule(cfg, keys)
    cpu_runtime.uniform_seeds.update(schedule[0]["seeds"])
    opened = []
    original = run.Campaign.frozen

    def frozen(self: run.Campaign, field: str) -> Any:
        opened.append(field)
        return original(self, field)

    monkeypatch.setattr(run.Campaign, "frozen", frozen)
    assert run.train(root, stop_after_updates=1) is None
    output = root / "student-training"
    assert run._read(output / "attempt-001/result.json")["status"] == "skipped"
    assert not (output / "attempt-001/step-claim.json").exists()
    committed = run._read(output / "attempt-002/result.json")
    assert committed["checkpoint"]["updates"] == 1
    assert cpu_runtime.steps == 1
    cpu_runtime.interrupt = True
    with pytest.raises(ArithmeticError, match="lost after AdamW"):
        run.train(root, resume=True)
    assert cpu_runtime.steps == 2
    assert (output / "attempt-003/step-claim.json").is_file()
    with pytest.raises(ValueError, match="Uncommitted optimizer claim"):
        run.train(root, resume=True)
    assert cpu_runtime.steps == 2
    final = run.train(root, resume=True, seal=True)
    assert final is not None
    assert final["checkpoint"] == committed["checkpoint"] and final["optimizer_updates"] == 1
    assert final["optimizer_claims"] == 2 and final["uncommitted_claim_sha256"]
    assert run.train(root, resume=True) == final and cpu_runtime.steps == 2
    assert set(opened) == {"training_public_sha256", "training_keys_sha256"}


def test_batch_capture_uses_shared_seed_and_score_requires_both_arms(
    tmp_path: Path,
    cpu_runtime: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = campaign(tmp_path, keys=4, cap=1)
    opened = []
    original = run.Campaign.frozen

    def frozen(self: run.Campaign, field: str) -> Any:
        opened.append(field)
        return original(self, field)

    monkeypatch.setattr(run.Campaign, "frozen", frozen)
    baseline = run.capture(root, "baseline")
    assert len(baseline["receipts"]) == 48
    assert set(opened) == {"holdout_public_sha256"}
    with pytest.raises(FileNotFoundError):
        run.score(root)
    assert "holdout_reference_sha256" not in opened
    planned_baseline_calls = list(cpu_runtime.calls)
    cfg = run.Campaign.load(root)
    with run._locked(cfg.root / ".student-gpu1"):
        with pytest.raises(ValueError, match="Another invocation"):
            run.train(root)
    assert cpu_runtime.calls == planned_baseline_calls
    final = run.train(root)
    assert final is not None and final["optimizer_updates"] == 1
    cpu_runtime.calls.clear()
    with run._locked(cfg.root / ".student-gpu1"):
        with pytest.raises(ValueError, match="Another invocation"):
            run.capture(root, "adapter")
    assert not cpu_runtime.calls
    run.capture(root, "adapter")
    assert len(planned_baseline_calls) == len(cpu_runtime.calls) == 48
    for i, (a, b) in enumerate(zip(planned_baseline_calls, cpu_runtime.calls, strict=True)):
        assert a[:3] == b[:3] == (f"h{i}", run._holdout_seed(cfg, i), 8)
        p = run._case_path(root / "evaluation/adapter", i)
        assert [(r["seed"], r["sample"]) for r in run._read(p)["draws"]] == [
            (b[1], j) for j in range(8)
        ]
    report = run.score(root)
    stats = report["statistics"]
    assert stats["delta_adapter_minus_baseline"]["accuracy"] == 1.0
    assert stats["improved_tied_worse"] == {"improved": 48, "tied": 0, "worse": 0}
    assert stats["accuracy_delta_cluster_bootstrap"]["percentile_interval"] == [1.0, 1.0]
    assert stats["accuracy_delta_sign_flip"]["replicates"] == 100_000
    assert stats["accuracy_delta_sign_flip"]["seed"] == 299543827
    assert stats["accuracy_delta_sign_flip"]["p_value"] == 1 / 100_001


def sft_receipt(hashes: dict[str, str]) -> dict[str, Any]:
    return {
        "version": run.SFT_EXPORT_VERSION,
        "model_revision": run.MODEL_REVISION,
        "tokenizer_revision": run.MODEL_REVISION,
        "optimizer_updates": 3,
        **{key: digest(key) for key in run.SFT_PROVENANCE_HASHES},
        **hashes,
    }


def sft_binding(directory: Path, hashes: dict[str, str]) -> dict[str, str]:
    receipt = directory / "provenance.json"
    run._write(receipt, sft_receipt(hashes))
    return {"directory": directory.name, **hashes, "provenance_sha256": file_sha(receipt)}


@pytest.fixture
def mock_warm(monkeypatch: pytest.MonkeyPatch, cpu_runtime: SimpleNamespace) -> SimpleNamespace:
    startup = digest("SFT policy")
    cpu_runtime.anchors = []

    def export(campaign: run.Campaign, *, tensors: bool) -> dict[str, Any] | None:
        assert campaign.initial_adapter == startup
        return {"weights": startup} if tensors else None

    def install(_torch: Any, model: Model, tensors: Any, identity: str) -> Any:
        assert tensors["weights"] == identity == startup
        model.policy = startup
        return tensors

    class Anchor:
        def __init__(self, _torch: Any, model: Model, _parameters: Any, identity: str):
            assert model.policy == identity == startup
            self.identity = identity
            self.model = model

        def prepare(self, batch: run.FermionicRunBatch, kernel: Any) -> dict[str, Any]:
            assert batch.policy_sha256 == self.model.policy
            cpu_runtime.anchors.append((batch.update, self.identity, batch.policy_sha256))
            return {slot.slot_id: self.identity for slot in batch.slots}

        def post_update_kl(
            self, batch: run.FermionicRunBatch, kernel: Any, reference: Any
        ) -> float:
            assert batch.policy_sha256 != self.model.policy
            assert set(reference.values()) == {self.identity}
            return 0.02

    monkeypatch.setattr(run, "_warm_export", export)
    monkeypatch.setattr(run, "_install_warm_weights", install)
    monkeypatch.setattr(run, "WarmReference", Anchor)
    cpu_runtime.binding = {
        "directory": "sft",
        **{key: digest(key) for key in run.SFT_FILES},
        "native_adapter_sha256": startup,
    }
    return cpu_runtime


def test_warm_resume_cap_and_three_matched_arms(tmp_path: Path, mock_warm: SimpleNamespace) -> None:
    root = campaign(tmp_path, holdout_count=3, holdout_draws=2, warm=mock_warm.binding)
    initial = mock_warm.binding["native_adapter_sha256"]
    run.capture(root, "original")
    run.capture(root, "baseline")
    assert run.train(root, stop_after_updates=1) is None
    output = root / "student-training"
    first = run._read(output / "attempt-001/result.json")
    assert first["before"] == initial == first["kl_reference"]["adapter_sha256"]
    assert first["post_update_kl"] == 0.02
    final = run.train(root, resume=True)
    assert final is not None and final["reason"] == "update_cap"
    assert final["optimizer_updates"] == final["optimizer_claims"] == 2 == mock_warm.steps
    assert run.train(root, resume=True) == final and mock_warm.steps == 2
    trained = final["checkpoint"]["adapter_sha256"]
    assert mock_warm.anchors == [
        (0, initial, initial),
        (1, initial, first["checkpoint"]["adapter_sha256"]),
    ]
    assert len(mock_warm.rng_seeds) == 2 and len(set(mock_warm.rng_seeds)) == 1
    run.capture(root, "adapter")
    cfg = run.Campaign.load(root)
    calls = [call for call in mock_warm.calls if call[0].startswith("h")]
    assert calls == [
        (f"h{i}", run._holdout_seed(cfg, i), 2, policy)
        for policy in (runtime.INITIAL, initial, trained)
        for i in range(3)
    ]
    primary = run.score(root)
    alt = run.score(root, comparison="original-vs-sft")
    assert primary["policy_sha256"] == {"baseline": initial, "adapter": trained}
    assert primary["statistics"]["delta_adapter_minus_baseline"]["accuracy"] == 0.0
    assert alt["comparison_arms"] == {"baseline": "original", "adapter": "baseline"}
    assert alt["statistics"]["delta_adapter_minus_baseline"]["accuracy"] == 1.0
    assert alt["statistics"]["baseline"]["draws"] == 6
    assert (root / "evaluation/original-vs-sft.json").is_file()


def test_warm_sft_only_scoring_closes_generation(
    tmp_path: Path, mock_warm: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = campaign(tmp_path, holdout_count=2, holdout_draws=1, warm=mock_warm.binding)
    opened = []
    original = run.Campaign.frozen

    def frozen(self: run.Campaign, field: str) -> Any:
        if field == "holdout_reference_sha256":
            assert (root / "evaluation/closed-without-grpo.json").is_file()
        opened.append(field)
        return original(self, field)

    monkeypatch.setattr(run.Campaign, "frozen", frozen)
    run.capture(root, "original")
    run.capture(root, "baseline")
    with pytest.raises(ValueError, match="Finish GRPO capture"):
        run.score(root, comparison="original-vs-sft")
    assert "holdout_reference_sha256" not in opened
    alt = run.score(root, comparison="original-vs-sft", finalize_without_grpo=True)
    assert alt["adapter_checkpoint"] is None and mock_warm.steps == 0
    assert run.score(root, comparison="original-vs-sft") == alt
    with pytest.raises(ValueError, match="was closed"):
        run.train(root)
    with pytest.raises(ValueError, match="was closed"):
        run.score(root)


def test_frozen_failed_signal_gate_disallows_grpo(
    tmp_path: Path, mock_warm: SimpleNamespace
) -> None:
    root = campaign(tmp_path, holdout_count=1, holdout_draws=1, warm=mock_warm.binding)
    path = root / "protocol.json"
    protocol = run._read(path)
    path.unlink()
    run._write(path, {**protocol, "student_signal_passed": False})
    with pytest.raises(ValueError, match="signal gate"):
        run.train(root)
    assert not (root / "student-training").exists() and mock_warm.loads == 0
    run.capture(root, "original")
    run.capture(root, "baseline")
    assert (
        run.score(root, comparison="original-vs-sft", finalize_without_grpo=True)["holdout_cases"]
        == 1
    )


def test_warm_protocol_cannot_schedule_more_than_eight_updates(tmp_path: Path) -> None:
    binding = {
        "directory": "sft",
        **{key: digest(key) for key in run.SFT_FILES},
        "native_adapter_sha256": digest("SFT policy"),
    }
    root = campaign(tmp_path, cap=9, warm=binding)
    with pytest.raises(ValueError, match="max_updates must be between 1 and 8"):
        run.Campaign.load(root)


def test_warm_export_checks_actual_peft_weights_and_provenance(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    torch = pytest.importorskip("torch")
    safe = pytest.importorskip("safetensors.torch")
    from tools.student_rl14b.state import tensor_hash

    sft = tmp_path / "sft"
    sft.mkdir()
    config_path = sft / "adapter_config.json"
    config_path.write_bytes((runtime.INITIAL_DIR / config_path.name).read_bytes())
    model_path = sft / "adapter_model.safetensors"
    saved = safe.load_file(runtime.INITIAL_DIR / model_path.name, device="cpu")
    changed = next(name for name in saved if ".lora_B." in name)
    saved[changed][0, 0] = 0.125
    safe.save_file(saved, model_path)
    hashes = {
        "adapter_config_sha256": file_sha(config_path),
        "adapter_model_sha256": file_sha(model_path),
        "native_adapter_sha256": tensor_hash(
            {name.replace(".weight", ".default.weight"): v for name, v in saved.items()}
        ),
    }
    monkeypatch.chdir(tmp_path)
    assert run._warm_tensor_hashes(Path("sft"))[0] == hashes
    binding = sft_binding(sft, hashes)
    root = campaign(tmp_path, warm=binding)
    cfg = run.Campaign.load(root)
    native = cast(dict[str, Any], run._warm_export(cfg, tensors=True))
    assert tensor_hash(native) == cfg.initial_adapter
    assert torch.equal(native[changed.replace(".weight", ".default.weight")], saved[changed])
    with pytest.raises(ValueError, match="native adapter hash mismatch"):
        run._warm_tensor_hashes(sft, {**binding, "native_adapter_sha256": digest("wrong")})
    (sft / "provenance.json").write_text("{}")
    with pytest.raises(ValueError, match="provenance.json"):
        run._warm_export(cfg, tensors=False)
    (sft / "provenance.json").unlink()
    sft_binding(sft, hashes)
    model_path.write_bytes(b"replacement")
    with pytest.raises(ValueError, match="adapter_model.safetensors"):
        run._warm_export(cfg, tensors=False)


def test_warm_reference_native_objective_and_post_step_use_frozen_logits() -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("safetensors.torch")
    from tools.student_feasibility import gpu_kernel_14b as native
    from tools.student_rl14b import state, update

    model = torch.nn.Module()
    model.register_parameter("lora_test", torch.nn.Parameter(torch.tensor([0.25, 0.5])))
    head = torch.nn.Linear(2, 3, bias=False)
    with torch.no_grad():
        head.weight.copy_(torch.tensor([[1.0, 0.0], [-0.5, 1.0], [0.0, -0.5]]))
    head.requires_grad_(False)
    model.add_module("head", head)
    model.get_output_embeddings = lambda: head
    param = model.lora_test
    identity = state.adapter_hash(model)
    anchor = run.WarmReference(torch, model, {"lora_test": param}, identity)
    opt = update.optimizer(model)
    assert len(opt.param_groups[0]["params"]) == 1 and opt.param_groups[0]["params"][0] is param
    assert not anchor.weights["lora_test"].requires_grad
    slot: Any = SimpleNamespace(
        slot_id="test", prompt_ids=(2,), training_ids=lambda: ((0, 1), (True, True))
    )
    batch = cast(Any, SimpleNamespace(slots=[slot]))
    kernel = SimpleNamespace(
        aligned_hidden=lambda m, ids, attention, prompt: m.lora_test.expand(
            1, ids.shape[1] - prompt, 2
        ),
        completion_logps=native.completion_logps,
        consistency=native.consistency,
        check_consistency=native.check_consistency,
        backward_microbatch=native.backward_microbatch,
    )
    reference = anchor.prepare(batch, kernel)
    initial = run.WarmBackend(anchor, kernel, reference, at_start=True)
    assert initial.backward(slot, torch.tensor(0.5))[1] == pytest.approx(0.0)
    assert param.grad is not None and head.weight.grad is None
    opt.zero_grad(set_to_none=True)
    with torch.no_grad():
        param.add_(torch.tensor([0.3, -0.3]))
    moved = state.adapter_hash(model)
    recomputed = anchor.prepare(batch, kernel)
    assert torch.equal(recomputed["test"], reference["test"])
    assert state.adapter_hash(model) == moved != identity
    measured = anchor.post_update_kl(batch, kernel, reference)
    assert measured > 0
    adapted = run.WarmBackend(anchor, kernel, recomputed, at_start=False)
    assert adapted.backward(slot, torch.tensor(0.5))[1] == pytest.approx(measured / 4)
    assert state.adapter_hash(model) == moved and head.weight.grad is None
