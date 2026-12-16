"""Collect new blind preferences, fit matched DPO arms, and audit a sealed holdout."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from tools.rlaif import bosonic_reproduction_student as evidence
from tools.rlaif import linear_rlaif as linear
from tools.rlaif import linear_rlaif_campaign_eval as evaluate
from tools.rlaif import linear_rlaif_dpo_pairs as pairs
from tools.rlaif import totto_qualification as transport
from tools.student_rl14b.contracts import file_sha

GRPO_TRAINER = "tools.rlaif.linear_rlaif_train"
DPO_TRAINER = "tools.rlaif.linear_rlaif_dpo_train"
MIN_SECONDS = 12 * 60 * 60
COHORT = 256
EVAL_SEED = 482611


def command(gpu: int, module: str, *args: str) -> None:
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": transport.GPU_UUIDS[gpu]}
    subprocess.run([sys.executable, "-B", "-u", "-m", module, *args], env=env, check=True)


def _pin(path: Path) -> tuple[str, str]:
    return "--input-sha256", file_sha(path)


def _link(source: Path, target: Path) -> None:
    if not target.exists():
        os.link(source, target)
    if file_sha(source) != file_sha(target):
        raise ValueError(f"Existing linked evidence changed: {target}")


def _cohort(root: Path, release: Path, index: int, public: list[dict]) -> Path:
    if index == 0:
        directory = root
    else:
        directory = root / "campaign" / f"cohort-{index:03}"
        directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        for name in ("data-manifest.json", "student-train.json", "key-train.json"):
            _link(release / name, directory / name)
        _link(root / "dpo-screen-audit.json", directory / "dpo-screen-audit.json")
    evidence._confirm(directory / "pair-student-input.json", public)
    return directory


def _collect(directory: Path) -> None:
    out = directory / "student-train"
    source = directory / "pair-student-input.json"
    with evidence._locked(directory / "collection-lock"):
        if (out / "receipt.json").exists():
            return
        command(
            0,
            GRPO_TRAINER,
            "generate",
            str(source),
            str(out),
            *_pin(source),
            "--gpu",
            "0",
            "--draws",
            "1",
            "--prefill-vector",
        )


def _label(directory: Path, name: str) -> dict:
    if (directory / "dpo-train-audit.json").exists():
        return evidence._read(directory / "dpo-train-audit.json")
    pairs.prepare(directory, "train", directory / "pair-student-input.json")
    kind, strategy = name.split("-", 1)
    linear.capture(
        directory / "dpo-train-requests.json", directory / f"judge-dpo-train-{name}", kind, strategy
    )
    return pairs.audit(directory, "train", name)


def _fit(work: Path, source: Path, arm: str, seed: int, steps: int, gpu: int) -> Path:
    out = work / f"fit-{arm}-{seed}"
    if not (out / "receipt.json").exists():
        command(
            gpu,
            DPO_TRAINER,
            "train",
            str(source),
            str(out),
            *_pin(source),
            "--gpu",
            str(gpu),
            "--arm",
            arm,
            "--seed",
            str(seed),
            "--steps",
            str(steps),
            "--repeat-pairs",
            "--prefill-vector",
        )
    receipt = evidence._read(out / "receipt.json")
    if receipt["status"] != "complete":
        raise ValueError(f"Incomplete DPO fit {out}")
    return out


def _evaluation(work: Path, name: str, fit: Path | None, gpu: int) -> None:
    out = work / f"eval-{name}"
    if (out / "receipt.json").exists():
        return
    source = work / "evaluation-input.json"
    options = ()
    if fit is not None:
        receipt = evidence._read(fit / "receipt.json")
        options = (
            "--checkpoint",
            str(fit / receipt["checkpoint"]),
            "--checkpoint-sha256",
            receipt["checkpoint_manifest_sha256"],
        )
    command(
        gpu,
        DPO_TRAINER,
        "generate",
        str(source),
        str(out),
        *_pin(source),
        "--gpu",
        str(gpu),
        "--seed",
        str(EVAL_SEED),
        "--draws",
        "4",
        "--prefill-vector",
        *options,
    )


def _pipeline(name: str, cohorts: list[Path]) -> list[dict]:
    collected = []
    _collect(cohorts[0])
    with ThreadPoolExecutor(max_workers=1) as background:
        for i, directory in enumerate(cohorts):
            next_collection = (
                background.submit(_collect, cohorts[i + 1]) if i + 1 < len(cohorts) else None
            )
            report = _label(directory, name)
            if report["passed"]:
                released = evidence._read(
                    directory / "train-pairs.json", report["train_pairs_sha256"]
                )
                collected.extend(released)
            print(
                f"Cohort {i + 1}/{len(cohorts)}: {report['released_pairs']} judge pairs, "
                f"passed={report['passed']}, running accepted pool={len(collected)}",
                flush=True,
            )
            if next_collection is not None:
                next_collection.result()
    return collected


def _judge_seconds(root: Path, work: Path, name: str) -> float:
    directories = [root, *sorted(work.glob("cohort-*"))]
    return sum(
        evidence._read(file)["seconds"]
        for directory in directories
        for file in (directory / f"judge-dpo-train-{name}").glob("[0-9]*.json")
    )


def _matched_fit_seconds(fits: list[tuple[Path, Path]]) -> float:
    return sum(
        max(
            (arm / "receipt.json").stat().st_mtime - (arm / "manifest.json").stat().st_mtime
            for arm in pair
        )
        for pair in fits
    )


def run(root: Path, expansion: Path | None) -> None:
    gate = evidence._read(root / "dpo-screen-audit.json")
    if gate["passed"] is not True:
        raise ValueError("The real-student preference audit did not qualify")
    work = root / "campaign"
    with evidence._locked(work):
        evidence._confirm(
            work / "dpo-campaign-plan.json",
            {
                "version": "linear-real-error-dpo-campaign-v1",
                "screen_sha256": file_sha(root / "dpo-screen-audit.json"),
                "root_data_sha256": file_sha(root / "data-manifest.json"),
                "expansion_data_sha256": file_sha(expansion / "data-manifest.json")
                if expansion
                else None,
                "minimum_campaign_seconds": MIN_SECONDS,
                "duration_rule": "Judge calls plus the longer fit in each parallel matched pair",
                "cohort_size": COHORT,
                "prefill_vector": True,
                "evaluation_seed": EVAL_SEED,
                "evaluation_draws": 4,
                "source_sha256": file_sha(Path(__file__)),
                "evaluation_source_sha256": file_sha(Path(evaluate.__file__)),
                "trainer_source_sha256": file_sha(
                    Path(__file__).with_name("linear_rlaif_dpo_train.py")
                ),
                "judge_source_sha256": file_sha(Path(linear.__file__)),
            },
        )
        began = work / "started.json"
        if not began.exists():
            evidence._save(began, {"epoch": time.time()})
        started = evidence._read(began)["epoch"]

        def elapsed() -> float:
            return time.time() - started

        initial = linear.data(root, "student-train.json")
        cohorts = [
            _cohort(root, root, i // COHORT, initial[i : i + COHORT])
            for i in range(0, len(initial), COHORT)
        ]
        release = work / "approved-training-pairs.json"
        if not release.exists():
            pilot = _pipeline(gate["profile_name"], cohorts[:1])
            if len(pilot) >= 96:
                _fit(work, root / "train-pairs.json", "dpo", 91283, 24, 0)
            collected = [*pilot, *_pipeline(gate["profile_name"], cohorts[1:])]
            if len(collected) < 128:
                raise ValueError("Insufficient audited preference pairs for a meaningful DPO fit")
            if expansion is not None:
                extra = linear.data(expansion, "student-train.json")
                for i in range(0, len(extra), COHORT):
                    number = len(cohorts) + i // COHORT
                    if (work / f"cohort-{number:03}").exists() or _judge_seconds(
                        root, work, gate["profile_name"]
                    ) < MIN_SECONDS:
                        directory = _cohort(root, expansion, number, extra[i : i + COHORT])
                        collected.extend(_pipeline(gate["profile_name"], [directory]))
                    else:
                        break
            if len({p["case_id"] for p in collected}) != len(collected):
                raise ValueError("DPO cohorts overlap")
            evidence._save(release, collected)
        collected = evidence._read(release)
        evidence._confirm(work / "evaluation-input.json", linear.data(root, "student-holdout.json"))
        fits = []
        judge_seconds = _judge_seconds(root, work, gate["profile_name"])
        while len(fits) < 2 or judge_seconds + _matched_fit_seconds(fits) < MIN_SECONDS:
            seed = 80051 + len(fits) * 7919
            with ThreadPoolExecutor(max_workers=2) as pool:
                positive = pool.submit(_fit, work, release, "dpo", seed, 240, 0)
                shuffled = pool.submit(_fit, work, release, "shuffled", seed, 240, 1)
                fits.append((positive.result(), shuffled.result()))
            print(
                f"Matched DPO seed {seed} complete at {elapsed() / 3600:.2f} campaign hours",
                flush=True,
            )
        evidence._confirm(
            work / "trained.json",
            {
                "campaign_seconds": elapsed(),
                "training_judge_and_fit_seconds": judge_seconds
                + _matched_fit_seconds(fits),
                "matched_seeds": len(fits),
                "training_pairs": len(collected),
                "training_sha256": file_sha(release),
            },
        )
        with ThreadPoolExecutor(max_workers=2) as pool:

            def evaluate_gpu(gpu: int) -> None:
                if gpu == 0:
                    _evaluation(work, "base", None, 0)
                for i, fit in enumerate(fits, 1):
                    _evaluation(work, f"{'dpo' if gpu == 0 else 'shuffled'}-{i}", fit[gpu], gpu)

            list(pool.map(evaluate_gpu, (0, 1)))
        print(evaluate.compare(root, work), flush=True)


def prefetch(root: Path, limit: int) -> None:
    """Use the otherwise idle student GPU during preference qualification."""
    public = linear.data(root, "student-train.json")
    for index in range(1, limit + 1):
        if (root / "pair-qualification.exit").exists():
            return
        batch = public[index * COHORT : (index + 1) * COHORT]
        if not batch:
            return
        out = root / "campaign" / f"cohort-{index:03}"
        out.mkdir(mode=0o700, parents=True, exist_ok=True)
        evidence._confirm(out / "pair-student-input.json", batch)
        _collect(out)
        print(f"Prefetched student cohort {index}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--expansion", type=Path)
    parser.add_argument("--prefetch", type=int, default=0)
    args = parser.parse_args()
    if args.prefetch:
        prefetch(args.root.resolve(strict=True), args.prefetch)
        return
    run(
        args.root.resolve(strict=True),
        args.expansion.resolve(strict=True) if args.expansion else None,
    )


if __name__ == "__main__":
    main()
