"""Staged optimizer port; generation/judge/data orchestration intentionally external.

This is not a live pilot launcher or a ledger implementation. The caller must
first persist every rollout, exit the student, resolve rewards under independent
stage grants, stop the owned judge, and reload the identical saved policy and
optimizer. Four accepted G4 seals are passed separately; no fake judge cache.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from tools.student_rl14b import runtime, state
from tools.student_rl14b.contracts import Batch, Position, canonical
from tools.student_rl14b.rewards import rlaif_rewards, rlvr_rewards
from tools.student_rl14b.update import NativeBackend, apply_update


def update_stage(
    grant_path: Path,
    output: Path,
    model: Any,
    opt: Any,
    position: Position,
    batch: Batch,
    *,
    verifier_results: Any = None,
    vectors: tuple[Any, ...] = (),
    expectations: tuple[Any, ...] = (),
) -> dict[str, Any]:
    """No role loaders, live transport, or automatic rollout/retry is invoked here."""
    runtime.prepare(grant_path, batch.branch + "_update", output)
    if batch.branch == "rlvr":
        if vectors or expectations:
            raise ValueError("RLVR is independent verifier provenance")
        complete = rlvr_rewards(batch, verifier_results or {})
    elif batch.branch == "rlaif":
        if verifier_results is not None:
            raise ValueError("RLAIF reference-free boundary")
        complete = rlaif_rewards(batch, vectors, expectations)
    else:
        raise ValueError("pilot branches only")
    # The complete K4G4 barrier precedes creating a training backend.
    complete.check(batch)
    from dataclasses import asdict

    actions: list[dict[str, Any]] = []
    result = apply_update(
        model, opt, batch, complete, position, NativeBackend(model), actions=actions
    )
    checkpoint = state.save(output / "state", model, opt, position, runtime.bindings(batch.branch))
    actions.append(
        dict(
            kind="save",
            update=batch.update,
            adapter_sha256=checkpoint["adapter_sha256"],
            optimizer_sha256=checkpoint["optimizer_sha256"],
        )
    )
    (output / "actions.json").write_bytes(canonical(actions))
    report = dict(
        status="one_fixed_update_complete",
        branch=batch.branch,
        next_update=position.next_update,
        update=asdict(result),
        state=checkpoint,
    )
    (output / "report.json").write_bytes(canonical(report))
    return report


def main() -> None:
    raise SystemExit(
        "L0 staged API only: no live pilot launcher. "
        "Separate reviewed data/rollout/judge/reload integration and grants are required."
    )


if __name__ == "__main__":
    main()
