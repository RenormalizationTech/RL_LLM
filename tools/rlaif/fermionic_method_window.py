"""Run the paired confirmation and conditional rank-8 work within the authorized window."""

from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from tools.rlaif import fermionic_method_screen as screen
from tools.rlaif.answer_key_campaign import digest_file, read, write
from tools.rlaif.fermionic_method_run import OUTPUT

SCREEN = "tools.rlaif.fermionic_method_screen"
STUDENT = "tools.rlaif.fermionic_adapter_run"
RELEASE = "tools.rlaif.fermionic_method_run"


class Window:
    def __init__(self, root: Path) -> None:
        self.root = root
        self.plan = read(root / "window.json")
        self.end = self.plan["deadline_epoch"]

    def seconds_left(self) -> int:
        return max(0, int(self.end - time.time()))

    def step(self, name: str, args: list[str], *, gpu: bool, limit: int) -> int:
        seconds = min(limit, self.seconds_left() - 20)
        if seconds <= 0:
            return 124
        env = dict(os.environ)
        env["CUDA_VISIBLE_DEVICES"] = self.plan["gpu"] if gpu else ""
        env["PYTHONUNBUFFERED"] = "1"
        print(f"{name} starting with up to {seconds} seconds", flush=True)
        with (self.root / f"{name}.log").open("ab") as log:
            result = subprocess.run(
                [
                    "timeout",
                    "--kill-after=10s",
                    f"{seconds}s",
                    sys.executable,
                    "-B",
                    "-u",
                    "-m",
                    *args,
                ],
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
                check=False,
            )
        print(f"{name} exited {result.returncode}", flush=True)
        return result.returncode

    def screen(self, stage: str, cap: int) -> dict[str, Any] | None:
        folder = self.root / stage
        report = folder / "report.json"
        if not report.is_file():
            args = [SCREEN, "capture", str(self.root), stage]
            if self.step(f"{stage}-capture", args, gpu=True, limit=cap) != 0:
                return None
            args = [SCREEN, "score", str(self.root), stage]
            if self.step(f"{stage}-score", args, gpu=False, limit=300) != 0:
                return None
        result: dict[str, Any] = read(report)
        return result

    def finish(self, result: dict[str, Any]) -> None:
        summary = {
            **result,
            "window_sha256": digest_file(self.root / "window.json"),
            "seconds_left": self.seconds_left(),
        }
        write(self.root / "run-result.json", summary)
        print(summary, flush=True)

    def ready(self) -> bool:
        report = self.root / "triage-two/report.json"
        checked = self.root / "fresh-reviewed.json"
        stop = min(self.end - 3600, self.plan["deadline_epoch"] - 9 * 3600)
        while time.time() < stop:
            if report.is_file() and checked.is_file():
                try:
                    base = read(report)
                    review = read(checked)
                except json.JSONDecodeError:
                    time.sleep(2)
                    continue
                if base["stage"] != "triage-two" or review["ready"] is not True:
                    return False
                return all(
                    digest_file(screen.FRESH / name) == review[field]
                    for name, field in (
                        ("public.json", "public_sha256"),
                        ("reference.json", "reference_sha256"),
                    )
                )
            time.sleep(30)
        return False

    def train_and_evaluate(self) -> dict[str, Any]:
        root = self.root
        early = sorted((root / "confirmation/occupation").glob("[0-9][0-9].json"))
        seconds = max(
            25,
            statistics.median(
                b.stat().st_mtime - a.stat().st_mtime
                for a, b in zip(early[:-1], early[1:], strict=True)
            ),
        )
        evaluation_reserve = max(3600, int(2 * 48 * 1.45 * seconds + 600))
        training_forecast = max(5400, int(28 * 4 * seconds + 1000))
        can_fit = self.seconds_left() >= evaluation_reserve + training_forecast + 600
        smoke_budget = max(1800, int(6 * 4 * seconds + 600))
        if not can_fit and self.seconds_left() < smoke_budget + 120:
            return {"status": "valid_screen_time_insufficient_for_training", "updates": 0}
        if self.step("release", [RELEASE, str(root)], gpu=False, limit=300) != 0:
            return {"status": "training_release_failed", "updates": 0}
        campaign = root / OUTPUT
        args = [STUDENT, "train", str(campaign)]
        smoke_limit = min(
            smoke_budget, self.seconds_left() - (evaluation_reserve if can_fit else 30)
        )
        code = self.step(
            "training-smoke", [*args, "--stop-after-updates", "1"], gpu=True, limit=smoke_limit
        )
        if code != 0:
            return {"status": "training_first_update_failed_or_capped", "returncode": code}

        if can_fit:
            limit = self.seconds_left() - evaluation_reserve
            code = self.step("training-matched", [*args, "--resume"], gpu=True, limit=limit)
        else:
            code = self.step(
                "training-smoke-continue",
                [*args, "--resume", "--stop-after-updates", "3"],
                gpu=True,
                limit=min(smoke_budget, self.seconds_left() - 45),
            )
        final = campaign / "student-training/final.json"
        if not final.is_file():
            self.step("training-seal", [*args, "--resume", "--seal"], gpu=False, limit=120)
        if not final.is_file():
            return {"status": "training_checkpoint_seal_unavailable", "returncode": code}
        trained = read(final)
        steps = trained["optimizer_updates"]
        if steps != self.plan["confirmed_max_updates"]:
            return {"status": "capped_training_only", "updates": steps, "returncode": code}

        for arm in ("baseline", "adapter"):
            code = self.step(
                f"holdout-{arm}",
                [STUDENT, "capture", arm, str(campaign)],
                gpu=True,
                limit=self.seconds_left() - 90,
            )
            if code != 0:
                return {"status": f"holdout_{arm}_incomplete", "updates": steps, "returncode": code}
        code = self.step("holdout-score", [STUDENT, "score", str(campaign)], gpu=False, limit=300)
        return {
            "status": "matched_training_and_evaluation_complete"
            if code == 0
            else "holdout_score_failed",
            "updates": steps,
            "returncode": code,
        }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    run = Window(args.root)
    if not run.ready():
        run.finish({"status": "missing_or_invalid_preflight", "updates": 0})
        return
    fresh = run.screen("confirmation", 4 * 3600)
    if fresh is None:
        run.finish({"status": "confirmation_incomplete", "updates": 0})
        return
    if not fresh["qualified_for_training"]:
        cross = run.screen("triage-three", 2 * 3600) if run.seconds_left() > 2700 else None
        run.finish(
            {
                "status": "confirmation_gate_failed",
                "updates": 0,
                "checks": fresh["checks"],
                "three_summand_diagnostic_complete": cross is not None,
            }
        )
        return
    run.finish(run.train_and_evaluate())


if __name__ == "__main__":
    main()
