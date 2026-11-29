"""Exercise two synthetic optimizer updates and verify checkpoint reload."""

from __future__ import annotations

import argparse
import json
import traceback
from dataclasses import asdict
from typing import Any

from tools.student_rl14b import runtime, state
from tools.student_rl14b.contracts import Position, canonical
from tools.student_rl14b.smoke import base_evidence, check_base, memory_outcome, synthetic
from tools.student_rl14b.update import NativeBackend, apply_update, optimizer, parameters
from tools.student_rlvr16 import l1_contracts as contracts
from tools.student_rlvr16 import protocol as p


def run(args: Any) -> None:
    grant = contracts.prepare(args.grant, args.output)
    actions: list[dict[str, Any]] = []
    try:
        from tools.student_feasibility import runtime_14b_r3 as old

        torch, model, _ = runtime.load_initial(args)
        points: list[dict[str, Any]] = []
        old.checkpoint(torch, args.output, "loaded", points)
        pre = json.loads((runtime.ROOT / grant["train_preflight"]["path"]).read_bytes())
        prompt = pre["prompt_max"]
        if not isinstance(prompt, int) or prompt <= 0:
            raise ValueError("actual TRAIN max")
        opt = optimizer(model)
        position = Position("smoke")
        bind = contracts.bindings(grant)
        initial = state.adapter_tensors(model)
        base = base_evidence(model)
        reports = []
        saved_states = []

        def mark(kind: str) -> None:
            actions.append(
                dict(
                    kind=kind,
                    update=position.next_update,
                    adapter_sha256=state.adapter_hash(model),
                    optimizer_sha256=state.optimizer_hash(opt),
                )
            )

        def checkpoint() -> None:
            old.checkpoint(
                torch,
                args.output,
                f"backward-{sum(a['kind'] == 'backward_memory' for a in actions)}",
                points,
            )
            actions.append(dict(kind="backward_memory", update=position.next_update))

        backend = NativeBackend(model, checkpoint)
        for step in range(2):
            batch, rewards = synthetic(args.output, model, step, prompt)
            before = state.adapter_tensors(model)
            report = apply_update(model, opt, batch, rewards, position, backend, actions=actions)
            after = state.adapter_tensors(model)
            for letter in ("B",) if step == 0 else ("A", "B"):
                if not any(
                    not torch.equal(before[n], after[n]) for n in before if f"lora_{letter}" in n
                ):
                    raise ValueError("required adapter activity missing; infrastructure-incomplete")
            parameters(model)
            report_base = check_base(base, base_evidence(model))
            reports.append(dict(update=step, objective=asdict(report), base=report_base))
            mark("save")
            saved_states.append(
                state.save(args.output / f"step-{step + 1}", model, opt, position, bind)
            )
            old.checkpoint(torch, args.output, f"step-{step + 1}", points)
        for step, saved in enumerate(saved_states, start=1):
            opt = optimizer(model)
            position = state.load(args.output / f"step-{step}", model, opt, bind)
            if position != Position("smoke", step):
                raise ValueError("restored checkpoint position")
            mark("load_fresh_optimizer")
            if actions[-1]["adapter_sha256"] != saved["adapter_sha256"]:
                raise ValueError("restored adapter identity")
            if actions[-1]["optimizer_sha256"] != saved["optimizer_sha256"]:
                raise ValueError("restored optimizer identity")
            old.checkpoint(torch, args.output, f"loaded-step-{step}", points)
        check_base(base, base_evidence(model))
        parameters(model)
        backward_checks = sum(a["kind"] == "backward_memory" for a in actions)
        optimizer_steps = sum(a["kind"] == "AdamW_step" for a in actions)
        if backward_checks != contracts.BACKWARD_CHECKS or optimizer_steps != 2:
            raise ValueError("optimizer smoke update and backward counts")
        (args.output / "report.json").write_bytes(
            canonical(
                dict(
                    **memory_outcome(points),
                    real_updates=2,
                    prompt_max=prompt,
                    sequence_tokens=prompt + 4096,
                    backward_memory_checks=backward_checks,
                    checkpoint_reload_verified=True,
                    total_optimizer_steps=optimizer_steps,
                    initial_adapter_sha256=runtime.INITIAL,
                    initial_hash_matches=state.tensor_hash(initial) == runtime.INITIAL,
                    reports=reports,
                    synthetic_adapter_ineligible_for_pilot_initialization=True,
                )
            )
        )
    except Exception as exc:
        status = "incomplete_infrastructure"
        if "torch" in locals() and torch.cuda.is_initialized():
            old.snapshot_failure(torch, args.output)
            if isinstance(exc, torch.cuda.OutOfMemoryError):
                snapshot = old.read_json(args.output / "memory_failure.json")
                if "native" in snapshot:
                    status = old.memory_decision([snapshot["native"]], oom=True)
            elif isinstance(exc, MemoryError):
                status = "failed"
        (args.output / "FAILED.json").write_bytes(
            canonical(
                dict(
                    status=status,
                    actual_optimizer_steps=sum(a["kind"] == "AdamW_step" for a in actions),
                    reason_type=type(exc).__name__,
                    private_traceback=traceback.format_exc(),
                    automatic_retry=False,
                )
            )
        )
        raise
    finally:
        (args.output / "actions.json").write_bytes(canonical(actions))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("grant", "output", "snapshot"):
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--adapter", default=str(runtime.INITIAL_DIR.relative_to(p.ROOT)))
    args = parser.parse_args()
    for name in ("grant", "output", "snapshot", "adapter"):
        setattr(args, name, p.path(getattr(args, name)))
    args.stage = "L1_optimizer_smoke"
    args.config = "T14"
    try:
        run(args)
    except Exception:
        raise SystemExit("RLVR16 L1 stopped; preserve evidence; no retry") from None


if __name__ == "__main__":
    main()
