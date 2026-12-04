"""Freeze, collect, and audit a small fermionic answer-key development screen."""

from __future__ import annotations

import argparse
import os
from collections import Counter
from dataclasses import asdict, dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any

from cmt_rl.judge_contracts import sha256
from tools.rlaif.answer_key_campaign import (
    GPU,
    MODEL_DIGESTS,
    OPTIONS,
    PublicTask,
    digest_file,
    observation,
    read,
    teacher_session,
    write,
)
from tools.rlaif.answer_key_rewards import MODEL_NAMES, agree
from tools.rlaif.canonical_tasks import final_answer
from tools.rlaif.fermionic_tasks import (
    CONFIRMATION_COUNT,
    PER_TIER,
    PRELIMINARY_SUBMITTED,
    TIERS,
    make_screen,
)

VERSION = "fermionic-scalar-rlaif-screen-v1"
PRELIMINARY_VERSION = "fermionic-scalar-rlaif-length4-confirmation-v1"
CONFIRMATION_VERSION = "fermionic-scalar-rlaif-length4-confirmation-v2"
DRAWS = 4


@dataclass(frozen=True)
class Screen:
    version: str
    lengths: tuple[int, ...]
    per_length: int
    student_seed: int

    @property
    def count(self) -> int:
        return len(self.lengths) * self.per_length

    def settings(self) -> dict[str, object]:
        settings: dict[str, object] = {
            "count": self.count,
            "word_lengths": list(self.lengths),
            "problems_per_length": self.per_length,
            "zero_targets_per_length": self.per_length // 4,
            "student_draws": DRAWS,
            "student_first_seed": self.student_seed,
            "teacher_models": dict(zip(MODEL_NAMES, MODEL_DIGESTS, strict=True)),
            "teacher_profiles": dict(zip(MODEL_NAMES, ("low", False), strict=True)),
            "teacher_options": OPTIONS,
            "max_shared_wrong": 0,
        }
        if self.version != VERSION:
            settings.update(
                {
                    "min_agreed_keys": 26,
                    "min_agreed_mixed_fraction": "1/4",
                    "min_student_parseable_fraction": "17/20",
                    "student_exact_fraction_range": ["1/10", "3/5"],
                }
            )
        else:
            settings.update(
                {"min_agreed_keys": 18, "min_agreed_problems_with_mixed_student_reward": 3}
            )
        if self.version == CONFIRMATION_VERSION:
            settings.update(
                {
                    "structural_disjointness": "Normal order, modulo mode permutations and scale",
                    "excluded_preliminary_submissions": PRELIMINARY_SUBMITTED,
                }
            )
        return settings


INITIAL_SCREEN = Screen(VERSION, TIERS, PER_TIER, 92342770)
PRELIMINARY = Screen(PRELIMINARY_VERSION, (4,), CONFIRMATION_COUNT, 128698300)
CONFIRMATION = Screen(CONFIRMATION_VERSION, (4,), CONFIRMATION_COUNT, 128891400)
SCREENS = {screen.version: screen for screen in (INITIAL_SCREEN, PRELIMINARY, CONFIRMATION)}


def prepare(root: Path, *, confirmation: bool = False) -> None:
    screen = CONFIRMATION if confirmation else INITIAL_SCREEN
    tasks, reference, rank = make_screen(confirmation=confirmation)
    root.mkdir(mode=0o700)
    vault = root / "offline-audit"
    vault.mkdir(mode=0o700)
    public = root / "public.json"
    private = vault / "references.json"
    write(public, [asdict(task) for task in tasks])
    write(private, reference)
    write(
        root / "protocol.json",
        {
            "version": screen.version,
            "public_sha256": digest_file(public),
            "references_sha256": digest_file(private),
            "three_mode_fock_basis_rank": rank,
            "oracle": "Anticommutator rewrite certified by all exact Fock-matrix entries",
            "student_model": "Qwen3-14B with the original zero-B rank-8 adapter",
            "admission": "Both teachers complete and give the same exact rational answer",
            **screen.settings(),
        },
    )
    print(f"Frozen {len(tasks)} problems with exact Fock-space checks", flush=True)


def public_tasks(root: Path) -> list[PublicTask]:
    protocol = read(root / "protocol.json")
    source = root / "public.json"
    screen = SCREENS.get(protocol["version"])
    if (
        screen is None
        or any(protocol.get(key) != value for key, value in screen.settings().items())
        or digest_file(source) != protocol["public_sha256"]
    ):
        raise ValueError("The frozen experiment or its public prompts have changed")
    tasks = [PublicTask(**row) for row in read(source)]
    if len(tasks) != screen.count or len({task.case_id for task in tasks}) != screen.count:
        raise ValueError("Expected the exact set of unique, frozen physics prompts")
    return tasks


def collect(root: Path) -> None:
    tasks = public_tasks(root)
    for index in range(len(MODEL_NAMES)):
        teacher_session(index, tasks, root / f"teacher-{index}")


def capture_student(root: Path) -> None:
    from tools.rlaif.answer_key_student import SNAPSHOT, sample
    from tools.student_rl14b import runtime, state

    if os.environ.get("CUDA_VISIBLE_DEVICES") != GPU:
        raise ValueError("The student screen must use the designated project GPU")
    tasks = public_tasks(root)
    screen = SCREENS[read(root / "protocol.json")["version"]]
    out = root / "student"
    out.mkdir(mode=0o700)
    args = argparse.Namespace(output=out, adapter=runtime.INITIAL_DIR, snapshot=SNAPSHOT)
    torch, model, tokenizer = runtime.load_initial(args)
    model.requires_grad_(False)
    previous = state.adapter_hash(model)
    receipts = {}
    for i, task in enumerate(tasks):
        seed = screen.student_seed + i
        prompt, rows = sample(torch, model, tokenizer, task, seed, DRAWS)
        path = out / f"{task.case_id}.json"
        write(
            path,
            {
                "case_id": task.case_id,
                "prompt_sha256": sha256(task.prompt.encode()),
                "seed": seed,
                "prompt_ids": list(prompt),
                "rows": [
                    {"sample": j, "completion_ids": list(ids), "truncated": capped, "text": text}
                    for j, (ids, capped, text) in enumerate(rows)
                ],
            },
        )
        receipts[task.case_id] = digest_file(path)
        print(f"Qwen3-14B: sampled {i + 1}/{screen.count} groups", flush=True)
    if previous != runtime.INITIAL or state.adapter_hash(model) != previous:
        raise ValueError("The student policy changed during the inference-only screen")
    write(out / "manifest.json", {"adapter_sha256": previous, "receipts": receipts})


def audit(root: Path, result: Path) -> None:
    from tools.student_rl14b import runtime

    tasks = public_tasks(root)
    contract = read(root / "protocol.json")
    screen = SCREENS[contract["version"]]
    reference_path = root / "offline-audit/references.json"
    if digest_file(reference_path) != contract["references_sha256"]:
        raise ValueError("The independent exact references changed")
    refs = read(reference_path)
    if set(refs) != {task.case_id for task in tasks}:
        raise ValueError("Expected a unique exact reference for each frozen problem")
    student = root / "student"
    manifest = read(student / "manifest.json")
    if manifest["adapter_sha256"] != runtime.INITIAL or set(manifest["receipts"]) != set(refs):
        raise ValueError("Student rollouts do not cover the frozen set under the initial policy")
    cases = []
    teachers = [Counter(scheduled=screen.count) for _ in MODEL_NAMES]
    teachers_by_length: dict[int, list[Counter[str]]] = {
        length: [Counter(scheduled=screen.per_length) for _ in MODEL_NAMES]
        for length in screen.lengths
    }
    totals: Counter[str] = Counter()
    tiers: dict[int, Counter[str]] = {length: Counter() for length in screen.lengths}
    for i, task in enumerate(tasks):
        reference = Fraction(refs[task.case_id]["answer"])
        length = refs[task.case_id]["word_length"]
        row: dict[str, Any] = {"case_id": task.case_id, "word_length": length}
        receipts = []
        replies = []
        teacher_results = []
        for j, counts in enumerate(teachers):
            folder = root / f"teacher-{j}"
            reply, receipt = observation(folder, j, task)
            parsed = final_answer(reply) if reply is not None else None
            reason = (
                read(folder / f"{task.case_id}-response.json").get("done_reason")
                if receipt is not None
                else None
            )
            details = {
                "received": int(receipt is not None),
                "truncated": int(reason == "length"),
                "parseable": int(parsed is not None),
                "exact_correct": int(parsed == reference),
                "parseable_wrong": int(parsed is not None and parsed != reference),
            }
            counts.update(details)
            teachers_by_length[length][j].update(details)
            receipts.append(receipt)
            replies.append(reply)
            teacher_results.append(details)
        key = agree(*replies)
        if key is not None:
            decision = "agree"
        elif any(reply is None or final_answer(reply) is None for reply in replies):
            decision = "unavailable"
        else:
            decision = "disagreement"
        path = student / f"{task.case_id}.json"
        rollout = read(path)
        if (
            digest_file(path) != manifest["receipts"][task.case_id]
            or rollout["case_id"] != task.case_id
            or rollout["prompt_sha256"] != sha256(task.prompt.encode())
            or rollout["seed"] != screen.student_seed + i
            or [item["sample"] for item in rollout["rows"]] != list(range(DRAWS))
        ):
            raise ValueError("Student rollouts are mismatched or incomplete")
        rows = rollout["rows"]
        parsed_draws = [
            None if sample["truncated"] else final_answer(sample["text"]) for sample in rows
        ]
        correct = sum(value == reference for value in parsed_draws)
        key_match = key is not None and key in parsed_draws
        key_miss = key is not None and any(
            value is not None and value != key for value in parsed_draws
        )
        counts = Counter(
            {
                "problems": 1,
                "agreed": int(key is not None),
                "shared_wrong": int(key is not None and key != reference),
                "disagreement": int(decision == "disagreement"),
                "unavailable": int(decision == "unavailable"),
                "student_draws": DRAWS,
                "student_exact": correct,
                "student_parseable": sum(value is not None for value in parsed_draws),
                "student_parseable_wrong": sum(
                    value is not None and value != reference for value in parsed_draws
                ),
                "student_truncated": sum(sample["truncated"] for sample in rows),
                "student_draws_on_agreed": DRAWS if key is not None else 0,
                "student_exact_on_agreed": correct if key is not None else 0,
                "mixed_agreed": int(key_match and key_miss),
                "parse_only_mixed_agreed": int(key_match and not key_miss and None in parsed_draws),
            }
        )
        totals.update(counts)
        tiers[length].update(counts)
        cases.append(
            {
                **row,
                "decision": decision,
                "teacher_response_sha256": receipts,
                "teacher_results": dict(zip(MODEL_NAMES, teacher_results, strict=True)),
                "agreed_key": str(key) if key is not None else None,
                "student_rollout_sha256": manifest["receipts"][task.case_id],
                "student_correct": correct,
                "student_parseable": counts["student_parseable"],
                "student_truncated": counts["student_truncated"],
            }
        )
    checks = {
        "agreement_coverage": totals["agreed"] >= contract["min_agreed_keys"],
        "correct_agreements": totals["shared_wrong"] <= contract["max_shared_wrong"],
    }
    if screen.version != VERSION:
        low, high = map(Fraction, contract["student_exact_fraction_range"])
        checks.update(
            {
                "student_reward_variation": totals["agreed"] > 0
                and Fraction(totals["mixed_agreed"], totals["agreed"])
                >= Fraction(contract["min_agreed_mixed_fraction"]),
                "student_parseability": Fraction(
                    totals["student_parseable"], totals["student_draws"]
                )
                >= Fraction(contract["min_student_parseable_fraction"]),
                "student_accuracy_band": low
                <= Fraction(totals["student_exact"], totals["student_draws"])
                <= high,
            }
        )
    else:
        checks["student_reward_variation"] = (
            totals["mixed_agreed"] >= contract["min_agreed_problems_with_mixed_student_reward"]
        )
    review = {
        "version": screen.version,
        "protocol_sha256": digest_file(root / "protocol.json"),
        "artifact_root": str(root),
        "checks": checks,
        "passed": all(checks.values()),
        "teachers": dict(zip(MODEL_NAMES, map(dict, teachers), strict=True)),
        "teachers_by_word_length": {
            str(length): dict(zip(MODEL_NAMES, map(dict, counts), strict=True))
            for length, counts in teachers_by_length.items()
        },
        "totals": dict(totals),
        "by_word_length": {str(length): dict(counts) for length, counts in tiers.items()},
        "cases": cases,
    }
    write(result, review)
    print({"checks": checks, "totals": dict(totals)}, flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("prepare", "teachers", "student", "audit"))
    parser.add_argument("root", type=Path)
    parser.add_argument("--result", type=Path)
    parser.add_argument(
        "--confirmation", action="store_true", help="prepare the fresh length-4 set"
    )
    args = parser.parse_args()
    if args.phase == "audit":
        if args.result is None:
            parser.error("audit requires a --result path")
        audit(args.root, args.result)
    elif args.phase == "prepare":
        prepare(args.root, confirmation=args.confirmation)
    else:
        {"teachers": collect, "student": capture_student}[args.phase](args.root)


if __name__ == "__main__":
    main()
