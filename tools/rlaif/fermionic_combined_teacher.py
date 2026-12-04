"""Paired development test of Qwen as a verifier for Gemma's physics answers."""

from __future__ import annotations

import argparse
import random
import re
from collections import Counter
from dataclasses import asdict
from fractions import Fraction
from pathlib import Path
from typing import Any

from tools.rlaif.answer_key_campaign import (
    MODEL_DIGESTS,
    OPTIONS,
    REPO,
    PublicTask,
    digest_file,
    observation,
    read,
    teacher_session,
    write,
)
from tools.rlaif.answer_key_rewards import MODEL_NAMES
from tools.rlaif.canonical_tasks import final_answer
from tools.rlaif.fermionic_screen import public_tasks
from tools.student_rl14b.contracts import digest

SOURCE = REPO / "artifacts/rlaif-fermionic-length4-confirmation-v2"
SOURCE_SHA = "f44305e9b980b806222345d0551ec971d76e99511bfc8982dc212253bbce18f7"
VERSION = "fermionic-gemma-draft-qwen-verifier-v1"
PAIRS = 8
DRAWS = 2 * PAIRS
GATES = {"correct_accepts_min": 7, "wrong_rejects_min": 7, "recoveries_min": 2}
FINAL = re.compile(r"(?m)^VERDICT: (ACCEPT|REJECT)[ \t]*$")


def verifier_prompt(task: PublicTask, proposal: Fraction) -> str:
    core, separator, _ = task.prompt.partition("Your last line must be a single <final> block")
    if not separator:
        raise ValueError("Expected the frozen four-operator prompt form")
    return (
        f"{core.strip()}\n\n"
        f"A proposed coefficient is {proposal}. It may be correct or incorrect.\n"
        "Check the proposed coefficient. To get a two-operator term from each four-operator "
        "word, consider every pair Ai ... Ci with the same mode and Ai on the left. Each "
        "possible single contraction deletes that pair and contributes a sign of -1 for each "
        "operator strictly between the pair. For each remaining pair, reorder it into the "
        "stated creation-then-annihilation order and include any additional swap sign. "
        "Keep only contributions to the requested pair, multiply by each word's weight, and "
        "sum them. Check the sign before comparing your result to the proposal.\n"
        "Use exactly one final verdict line: VERDICT: ACCEPT if the proposal equals your "
        "computed coefficient, or VERDICT: REJECT if it does not. Stop after that line."
    )


def verdict(reply: str | None) -> str | None:
    if reply is None:
        return None
    matches = list(FINAL.finditer(reply))
    if len(matches) != 1 or reply[matches[0].end() :].strip():
        return None
    return matches[0][1].lower()


def prepare(root: Path) -> None:
    protocol_path = SOURCE / "protocol.json"
    reference_path = SOURCE / "offline-audit/references.json"
    if digest_file(protocol_path) != SOURCE_SHA:
        raise ValueError("Wrong development source protocol")
    if digest_file(reference_path) != read(protocol_path)["references_sha256"]:
        raise ValueError("Development reference receipt changed")
    references = read(reference_path)
    rows = []
    for task in public_tasks(SOURCE):
        truth = Fraction(references[task.case_id]["answer"])
        qwen, qwen_sha = observation(SOURCE / "teacher-0", 0, task)
        gemma, gemma_sha = observation(SOURCE / "teacher-1", 1, task)
        draft = final_answer(gemma) if gemma is not None else None
        prior_qwen = final_answer(qwen) if qwen is not None else None
        if draft is None or qwen_sha is None or gemma_sha is None:
            raise ValueError("Expected the complete development run with parseable Gemma drafts")
        rows.append((task, truth, draft, prior_qwen, qwen_sha, gemma_sha))
    original_misses = [row for row in rows if row[1] != row[2]]
    recoverable_caps = [row for row in rows if row[1] == row[2] != 0 and row[3] is None]
    recoverable_wrongs = [
        row for row in rows if row[1] == row[2] != 0 and row[3] not in (None, row[1])
    ]
    controls = [row for row in rows if row[1] == row[2] == row[3] != 0]
    selected = (
        [(row, "gemma_wrong") for row in original_misses]
        + [(row, "qwen_unavailable") for row in recoverable_caps[:2]]
        + [(row, "qwen_wrong") for row in recoverable_wrongs[:1]]
        + [(row, "both_correct") for row in controls[:2]]
    )
    if len(original_misses) != 3 or len(selected) != PAIRS:
        raise ValueError("Expected the frozen eight-case diagnostic strata")
    requests = []
    audit_rows = {}
    for (task, truth, draft, prior_qwen, qwen_sha, gemma_sha), stratum in selected:
        control = -truth if truth == draft else truth
        for role, proposal in (("gemma_original", draft), ("paired_control", control)):
            case_id = digest([VERSION, task.case_id, str(proposal)])[:20]
            requests.append(PublicTask(case_id, verifier_prompt(task, proposal)))
            audit_rows[case_id] = {
                "source_case": task.case_id,
                "stratum": stratum,
                "role": role,
                "candidate_correct": proposal == truth,
                "prior_shared_wrong": role == "gemma_original" and prior_qwen == draft != truth,
                "source_receipts": [qwen_sha, gemma_sha],
            }
    random.Random(3813032).shuffle(requests)
    if (
        len(audit_rows) != DRAWS
        or sum(r["prior_shared_wrong"] is True for r in audit_rows.values()) != 1
    ):
        raise ValueError("Unexpected pairing or shared-error count")
    root.mkdir(mode=0o700)
    private = root / "offline-audit"
    private.mkdir(mode=0o700)
    requests_path, labels_path = root / "public.json", private / "candidate-labels.json"
    write(requests_path, [asdict(task) for task in requests])
    write(labels_path, audit_rows)
    write(
        root / "protocol.json",
        {
            "version": VERSION,
            "source_protocol_sha256": SOURCE_SHA,
            "public_sha256": digest_file(requests_path),
            "candidate_labels_sha256": digest_file(labels_path),
            "pairs": PAIRS,
            "requests": DRAWS,
            "verifier": MODEL_NAMES[0],
            "verifier_model_sha256": MODEL_DIGESTS[0],
            "verifier_profile": "low",
            "verifier_options": OPTIONS,
            "gates": GATES,
            "scope": "Development diagnostic using paired candidates on existing physics problems",
        },
    )
    print(f"Frozen {PAIRS} problems and {DRAWS} blinded candidate checks", flush=True)


def load_requests(root: Path) -> list[PublicTask]:
    protocol = read(root / "protocol.json")
    path = root / "public.json"
    if (
        protocol["version"] != VERSION
        or protocol["gates"] != GATES
        or protocol["verifier_options"] != OPTIONS
        or protocol["public_sha256"] != digest_file(path)
    ):
        raise ValueError("The combined-teacher diagnostic freeze changed")
    tasks = [PublicTask(**row) for row in read(path)]
    if len(tasks) != DRAWS or len({task.case_id for task in tasks}) != DRAWS:
        raise ValueError("The expected paired candidate requests are incomplete")
    return tasks


def audit(root: Path, output: Path) -> None:
    tasks = load_requests(root)
    labels_path = root / "offline-audit/candidate-labels.json"
    if read(root / "protocol.json")["candidate_labels_sha256"] != digest_file(labels_path):
        raise ValueError("Private development labels changed")
    labels = read(labels_path)
    totals: Counter[str] = Counter()
    by_category: dict[str, Counter[str]] = {}
    cases: list[dict[str, Any]] = []
    for task in tasks:
        row = labels[task.case_id]
        reply, receipt = observation(root / "verifier", 0, task)
        decision = verdict(reply) or "unavailable"
        label = "correct" if row["candidate_correct"] else "wrong"
        counts = {f"{label}_{decision}": 1}
        totals.update(counts)
        if row["prior_shared_wrong"]:
            totals[f"prior_shared_wrong_{decision}"] += 1
        original = row["role"] == "gemma_original"
        if original and row["stratum"] in ("qwen_unavailable", "qwen_wrong"):
            totals[f"recoverable_original_{decision}"] += 1
        group = "original_gemma" if original else "paired_control"
        by_category.setdefault(group, Counter()).update(counts)
        cases.append(
            {"request": task.case_id, "decision": decision, "response_sha256": receipt, **row}
        )
    checks = {
        "correct_accepts": totals["correct_accept"] >= GATES["correct_accepts_min"],
        "wrong_rejects": totals["wrong_reject"] >= GATES["wrong_rejects_min"],
        "prior_shared_error_rejected": totals["prior_shared_wrong_reject"] == 1,
        "recoverable_gemma_drafts": totals["recoverable_original_accept"]
        >= GATES["recoveries_min"],
    }
    write(
        output,
        {
            "version": VERSION,
            "protocol_sha256": digest_file(root / "protocol.json"),
            "artifact_root": str(root),
            "checks": checks,
            "totals": dict(totals),
            "by_candidate_kind": {key: dict(value) for key, value in by_category.items()},
            "cases": cases,
            "ready_for_fresh_confirmation": all(checks.values()),
        },
    )
    print({"checks": checks, "totals": dict(totals)}, flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "collect", "audit"))
    parser.add_argument("root", type=Path)
    parser.add_argument("--result", type=Path)
    args = parser.parse_args()
    if args.action == "prepare":
        prepare(args.root)
    elif args.action == "collect":
        teacher_session(0, load_requests(args.root), args.root / "verifier")
    else:
        if args.result is None:
            parser.error("audit requires a result path")
        audit(args.root, args.result)


if __name__ == "__main__":
    main()
