"""Exactly four RLVR updates; no retries, replacement, dev selection, or RLAIF."""

from __future__ import annotations

import argparse
import sys
import traceback
from dataclasses import asdict
from pathlib import Path
from typing import Any, cast

from tools.student_feasibility import runtime_14b_r3 as accepted
from tools.student_rl14b import runtime as core
from tools.student_rl14b import state
from tools.student_rl14b.contracts import Meta, Position, canonical, file_sha
from tools.student_rl14b.smoke import base_evidence, check_base, memory_outcome
from tools.student_rl14b.update import NativeBackend, apply_update, optimizer, parameters
from tools.student_rl14b_live import contracts
from tools.student_rl14b_live.rollouts import (
    Originals,
    grade_originals,
    load_train_references,
    persist_originals,
    write,
)


def run_four(
    output: Path,
    train: tuple[tuple[Meta, ...], ...],
    packets: dict[str, dict[str, Any]],
    driver: Any,
) -> dict[str, Any]:
    """Small testable control flow, not a scheduler/custody/recovery abstraction."""
    if len(train) != 4:
        raise ValueError("exact4 updates")
    position = Position("rlvr")
    anchor = driver.save(output / "state-0", position)
    reports = []
    for index, group in enumerate(train):
        if position.next_update != index:
            raise ValueError("no dropped/repeated update")
        policy = driver.policy_hash()
        original = persist_originals(
            output / f"update-{index}",
            index,
            policy,
            group,
            packets,
            driver.generate,
            driver.decode,
            driver.settings,
        )
        if driver.policy_hash() != policy:
            raise ValueError("rollouts changed policy")
        complete = driver.reward(original, group, packets)
        complete.check(original.batch)  # BEFORE reload/backward/optimizer action.
        position = driver.restore(anchor)
        if position != Position("rlvr", index) or driver.policy_hash() != policy:
            raise ValueError("exact pre-rollout policy/optimizer/data state required")
        report = driver.step(original, complete, position)
        if position.next_update != index + 1:
            raise ValueError("one step/data advance required")
        anchor = driver.save(output / f"state-{index + 1}", position)
        reports.append(report)
    if position.next_update != 4:
        raise ValueError("finalstep4 only")
    return cast(dict[str, Any], driver.finish(anchor, position, reports))


class ProductionDriver:
    def __init__(self, args: Any, grant: dict[str, Any], model: Any, tokenizer: Any, torch: Any):
        self.args, self.grant, self.model, self.tokenizer, self.torch = (
            args,
            grant,
            model,
            tokenizer,
            torch,
        )
        self.settings = accepted.generation_settings("T14")
        self.actions: list[dict[str, Any]] = []
        self.points: list[dict[str, Any]] = []
        self.index = 0
        self.last_saved: tuple[Path, str, str, str, int] | None = None
        self.opt = optimizer(model)
        self.position = Position("rlvr")
        self.base = base_evidence(model)
        self.backend = NativeBackend(
            model, lambda: self.memory("backward")
        )  # head validated once/load
        self.memory("loaded")

    def policy_hash(self) -> str:
        return state.adapter_hash(self.model)

    def action(self, kind: str, **extra: Any) -> None:
        self.actions.append(
            dict(
                kind=kind,
                update=self.index,
                adapter_sha256=self.policy_hash(),
                optimizer_sha256=state.optimizer_hash(self.opt),
                **extra,
            )
        )
        self.flush_actions()

    def flush_actions(self) -> None:
        # One bounded private action log; persist on each action, not a recovery graph.
        (self.args.output / "actions.json").write_bytes(canonical(self.actions))

    def memory(self, name: str) -> None:
        accepted.checkpoint(
            self.torch, self.args.output, f"{len(self.points):03d}-{name}", self.points
        )

    def generate(self, prompt: tuple[int, ...], seed: int) -> list[int]:
        t = self.torch
        m = self.model
        m.eval()
        m.gradient_checkpointing_disable()
        ids = t.tensor([prompt], dtype=t.long, device="cuda:0")
        hook = m.get_output_embeddings().register_forward_hook(accepted.raw_logit_hook(t))
        try:
            with t.no_grad():
                result = accepted.run_generation(t, m, ids, seed, self.settings)
            if result[0, : len(prompt)].tolist() != list(prompt):
                raise ValueError("generation prompt prefix")
            generated: list[int] = result[0, len(prompt) :].tolist()
            del result, ids
        finally:
            hook.remove()
        self.memory("rollout")
        return generated

    def decode(self, ids: list[int], **kw: Any) -> str:
        value: str = self.tokenizer.decode(ids, **kw)
        return value

    def reward(
        self, original: Originals, group: tuple[Meta, ...], packets: dict[str, dict[str, Any]]
    ) -> Any:
        # The only private-reference loader is inside this post-original16 phase.
        return grade_originals(
            original,
            lambda: load_train_references(
                self.args.dataset, self.grant["dataset_content_sha256"], group, packets
            ),
        )

    def save(self, path: Path, position: Position) -> Path:
        self.position = position
        info = state.save(path, self.model, self.opt, position, contracts.bindings())
        self.last_saved = (
            path.resolve(),
            file_sha(path / "manifest.json"),
            info["adapter_sha256"],
            info["optimizer_sha256"],
            position.next_update,
        )
        self.action(
            "save",
            state_manifest_sha256=file_sha(path / "manifest.json"),
            next_update=position.next_update,
            saved_adapter_sha256=info["adapter_sha256"],
        )
        return path

    def restore(self, path: Path) -> Position:
        expected = self.last_saved
        if (
            expected is None
            or path.resolve() != expected[0]
            or file_sha(path / "manifest.json") != expected[1]
        ):
            raise ValueError("only the exact most-recent saved state may be reloaded")
        self.opt = optimizer(self.model)
        self.position = state.load(path, self.model, self.opt, contracts.bindings())
        self.index = self.position.next_update
        if (
            self.policy_hash() != expected[2]
            or state.optimizer_hash(self.opt) != expected[3]
            or self.index != expected[4]
        ):
            raise ValueError("loaded policy/optimizer/data state differs from saved anchor")
        parameters(self.model)
        self.action(
            "load_same_policy_optimizer", state_manifest_sha256=file_sha(path / "manifest.json")
        )
        return self.position

    def step(self, original: Originals, complete: Any, position: Position) -> dict[str, Any]:
        self.index = original.batch.update
        before = state.adapter_tensors(self.model)
        # Restore the exact accepted NativeBackend context after generation eval/cache.
        self.model.train()
        self.model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
        self.model.config.use_cache = False
        actions: list[dict[str, Any]] = []
        try:
            report = apply_update(
                self.model,
                self.opt,
                original.batch,
                complete,
                position,
                self.backend,
                actions=actions,
            )
        finally:
            self.actions.extend(actions)
            self.flush_actions()
        parameters(self.model)
        structure = accepted.adapter_structure(self.torch, self.model, require_grad=True)
        if structure["tensor_count"] != 320 or structure["parameter_count"] != 10485760:
            raise ValueError("exact320 FP32 LoRA optimizer topology")
        health = check_base(self.base, base_evidence(self.model))
        after = state.adapter_tensors(self.model)
        changes = {
            letter: sum(
                not self.torch.equal(before[n], after[n]) for n in before if f"lora_{letter}" in n
            )
            for letter in ("A", "B")
        }
        self.memory("post-update")
        item = dict(
            update=self.index,
            objective=asdict(report),
            base=health,
            changed_tensors=changes,
            adapter_sha256=self.policy_hash(),
            binary_rewards=[list(g.values) for g in complete.groups],
            reward_spread=[max(g.values) - min(g.values) for g in complete.groups],
            note=(
                "zero reward spread/zero adapter movement is reportable; "
                "no replacement or new competence gate"
            ),
        )
        write(original.directory / "update_report.json", canonical(item))
        return item

    def finish(
        self, anchor: Path, position: Position, reports: list[dict[str, Any]]
    ) -> dict[str, Any]:
        self.memory("final-step4")
        decision = memory_outcome(self.points)
        if decision["memory_decision"] != "passed":
            raise ValueError("memory gate cannot pass")
        if position != Position("rlvr", 4) or len(reports) != 4:
            raise ValueError("four steps only")
        steps = sum(a["kind"] == "AdamW_step" for a in self.actions)
        if steps != 4:
            raise ValueError("exact four optimizer steps; no replay")
        self.model.save_pretrained(
            self.args.output / "final_step4_adapter",
            safe_serialization=True,
            save_embedding_layers=False,
        )
        result = dict(
            status="RLVR_four_update_complete",
            updates=4,
            optimizer_steps=steps,
            initial_adapter_sha256=core.INITIAL,
            final_state=str(anchor.resolve()),
            final_adapter_sha256=self.policy_hash(),
            final_step4_only=True,
            rlaif_refused=True,
            framework_gradient_accumulation_steps=1,
            manual_B1_backwards_per_update=16,
            memory_decision=decision["memory_decision"],
            memory=self.points,
            reports=reports,
            qualification_claim=False,
            descriptive_learnability_only=True,
        )
        write(self.args.output / "report.json", canonical(result))
        return result


def run(args: Any) -> None:
    grant, train, packets = contracts.prepare(args.grant, args.output, args.dataset)
    driver = None
    try:
        torch, model, tokenizer = core.load_initial(args)
        driver = ProductionDriver(args, grant, model, tokenizer, torch)
        run_four(args.output, train, packets, driver)
    except Exception as exc:
        status = "incomplete_infrastructure"
        points = driver.points if driver is not None else []
        actions = driver.actions if driver is not None else []
        torch_module: Any = sys.modules.get("torch")
        if torch_module is not None and torch_module.cuda.is_initialized():
            if not (args.output / "memory_failure.json").exists():
                accepted.snapshot_failure(torch_module, args.output)
            snapshot = accepted.read_json(args.output / "memory_failure.json")
            if isinstance(exc, torch_module.cuda.OutOfMemoryError) and "native" in snapshot:
                status = accepted.memory_decision([snapshot["native"]], oom=True)
            elif isinstance(exc, MemoryError):
                status = "failed"
        write(
            args.output / "FAILED.json",
            canonical(
                dict(
                    status=status,
                    error_type=type(exc).__name__,
                    private_traceback=traceback.format_exc(),
                    actual_optimizer_steps=sum(a["kind"] == "AdamW_step" for a in actions),
                    memory=points,
                    automatic_retry=False,
                    automatic_replacement=False,
                )
            ),
        )
        raise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("grant", "output", "dataset", "snapshot"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--adapter", type=Path, default=core.INITIAL_DIR)
    args = parser.parse_args()
    for key in ("grant", "output", "dataset", "snapshot", "adapter"):
        setattr(args, key, getattr(args, key).resolve())
    args.stage = "rlvr_pilot"
    args.config = "T14"
    try:
        run(args)
    except Exception:
        if (args.output / "FAILED.json").exists():
            raise SystemExit(
                "RLVR pilot halted; inspect private FAILED.json; no automatic retry."
            ) from None
        raise


if __name__ == "__main__":
    main()
