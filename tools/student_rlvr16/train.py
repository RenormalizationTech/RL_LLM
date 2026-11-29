"""One finite16-update RLVR process. No resume, judge, alternative arm or checkpoint choice."""

from __future__ import annotations

import argparse
import sys
import traceback
from pathlib import Path
from typing import Any, cast

from tools.student_rl14b import runtime as core
from tools.student_rl14b.contracts import Position, file_sha
from tools.student_rlvr16 import contracts
from tools.student_rlvr16 import protocol as p
from tools.student_rlvr16.batch import TrainMeta
from tools.student_rlvr16.deadlines import Deadline, DeadlineStop
from tools.student_rlvr16.rollouts import persist_originals


def run_sixteen(
    output: Path,
    train: tuple[tuple[TrainMeta, ...], ...],
    packets: dict[str, dict[str, Any]],
    driver: Any,
    deadline: Deadline,
    *,
    root: Path = core.ROOT,
) -> dict[str, Any]:
    p.require(len(train) == 16, "exact16 updates")
    position = Position("rlvr")
    reports = []
    completed = 0
    anchor = driver.save(output / "state-0", position)
    p.save(
        output / "completed.json",
        dict(fully_saved_updates=0, last_saved_state=str(anchor.relative_to(root))),
    )
    for u, group in enumerate(train):
        deadline.begin_update()
        p.require(position.next_update == u, "no dropped/repeated update")
        policy = driver.policy_hash()
        original = persist_originals(
            output / f"update-{u}",
            u,
            policy,
            group,
            packets,
            driver.generate,
            driver.decode,
            driver.settings,
        )
        deadline.check("after-original16-before-verifier")
        p.require(driver.policy_hash() == policy, "rollouts changed adapter")
        complete = driver.reward(original, group, packets)
        complete.check(original.batch)
        deadline.check("before-restore-and-backward")
        position = driver.restore(anchor)
        p.require(
            position == Position("rlvr", u) and driver.policy_hash() == policy,
            "exact pre-rollout state",
        )
        report = driver.step(original, complete, position)
        strata = []
        for k, m in enumerate(group):
            values = complete.groups[k].values
            slots = original.batch.slots[k * 4 : (k + 1) * 4]
            strata.append(
                dict(
                    family=m.family,
                    predicate=m.predicate,
                    groups=1,
                    binary_successes=sum(values),
                    nonconstant_binary_groups=int(len(set(values)) > 1),
                    truncated=sum(slot.truncated for slot in slots),
                    generated_tokens=dict(
                        minimum=min(len(slot.completion_ids) for slot in slots),
                        maximum=max(len(slot.completion_ids) for slot in slots),
                        mean=sum(len(slot.completion_ids) for slot in slots) / 4,
                    ),
                )
            )
        report["strata"] = strata
        report["nonconstant_binary_groups"] = sum(x["nonconstant_binary_groups"] for x in strata)
        report["mixed_interpretation"] = (
            "Any binary0/1 mixture, including format validity; not T7 mixed physics"
        )
        p.require(position.next_update == u + 1, "one step only")
        anchor = driver.save(output / f"state-{u + 1}", position)
        p.require((anchor / "manifest.json").is_file(), "saved complete state")
        p.save(output / f"update-{u}" / "aggregate.json", report)
        reports.append(report)
        completed += 1
        # One exclusive per-update completion marker; a partial state/save never counts.
        p.save(
            output / f"complete-update-{u:02d}.json",
            dict(
                fully_saved_updates=completed,
                state=str(anchor.relative_to(root)),
                state_manifest_sha256=file_sha(anchor / "manifest.json"),
            ),
        )
        deadline.finished_update()
    p.require(completed == 16 and position == Position("rlvr", 16), "final16 only")
    return cast(dict[str, Any], driver.finish(anchor, position, reports))


def run(args: Any) -> None:
    g, train, packets = contracts.prepare(args)
    deadline = Deadline()
    driver = None
    try:
        from tools.student_rlvr16.student import StudentDriver16

        torch, model, tokenizer = core.load_initial(args)
        deadline.check("after-initial-load")
        driver = StudentDriver16(args, g, model, tokenizer, torch, deadline)
        run_sixteen(args.output, train, packets, driver, deadline)
    except Exception as exc:
        status = (
            "incomplete_deadline" if isinstance(exc, DeadlineStop) else "incomplete_infrastructure"
        )
        t: Any = sys.modules.get("torch")
        if t is not None and t.cuda.is_initialized():
            from tools.student_feasibility import runtime_14b_r3 as accepted

            if not (args.output / "memory_failure.json").exists():
                accepted.snapshot_failure(t, args.output)
            snap = accepted.read_json(args.output / "memory_failure.json")
            if isinstance(exc, t.cuda.OutOfMemoryError) and "native" in snap:
                status = accepted.memory_decision([snap["native"]], oom=True)
            elif isinstance(exc, MemoryError):
                status = "failed"
        completed = len(list(args.output.glob("complete-update-*.json")))
        p.save(
            args.output / "FAILED.json",
            dict(
                status=status,
                fully_saved_updates=completed,
                actual_optimizer_steps=sum(
                    a["kind"] == "AdamW_step" for a in ([] if driver is None else driver.actions)
                ),
                error_type=type(exc).__name__,
                private_traceback=traceback.format_exc(),
                deadline_boundary=exc.boundary if isinstance(exc, DeadlineStop) else None,
                partial_updates_accepted=0,
                automatic_retry=False,
                automatic_resume=False,
                final_evaluation_allowed=False,
            ),
        )
        raise


def main() -> None:
    q = argparse.ArgumentParser(description=__doc__)
    for n in ("grant", "output", "snapshot"):
        q.add_argument("--" + n, required=True)
    q.add_argument("--adapter", default=str(core.INITIAL_DIR.relative_to(p.ROOT)))
    a = q.parse_args()
    for n in ("grant", "output", "snapshot", "adapter"):
        setattr(a, n, p.path(getattr(a, n)))
    a.dataset = p.path(p.DATASET)
    a.config = "T14"
    a.stage = "RLVR16_training"
    try:
        run(a)
    except Exception:
        raise SystemExit("RLVR16 training stopped; preserve evidence; no retry") from None


if __name__ == "__main__":
    main()
