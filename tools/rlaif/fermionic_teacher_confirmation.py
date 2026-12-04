"""Compare three teacher rules on one fresh nonzero fermionic coefficient set."""

from __future__ import annotations

import argparse
import random
from collections import Counter
from dataclasses import asdict
from fractions import Fraction
from pathlib import Path
from typing import Any

from tools.rlaif.answer_key_campaign import (
    MODEL_DIGESTS,
    OPTIONS,
    PublicTask,
    digest_file,
    observation,
    read,
    teacher_session,
    write,
)
from tools.rlaif.answer_key_rewards import MODEL_NAMES
from tools.rlaif.canonical_tasks import final_answer
from tools.rlaif.fermionic_combined_teacher import verdict, verifier_prompt
from tools.rlaif.fermionic_tasks import (
    check_basis,
    generate_cases,
    render_problem,
    seen_physics_cases,
    structural_identity,
)
from tools.student_rl14b.contracts import digest

VERSION = "fermionic-three-teacher-rules-confirmation-v1"
COUNT = 32
PROBES = 16
GATES = {"correct_keys_min": 26, "correct_key_gain_min": 3, "probe_rejects_min": 15}
RULES = ("gemma_alone", "independent_agreement", "gemma_plus_qwen_verifier")


def prepare(root: Path) -> None:
    prior = tuple(seen_physics_cases())
    cases = generate_cases(
        (4,), COUNT, 197763001, prior=prior, structural=True, zero_positions=frozenset()
    )
    rank = check_basis()
    known = {structural_identity(case.ordered, case.target) for case in prior}
    new = {structural_identity(case.ordered, case.target) for case in cases}
    if len(new) != COUNT or known.intersection(new) or any(not case.answer for case in cases):
        raise ValueError("Expected a nonzero cohort disjoint under mode relabeling and scaling")
    references = {}
    tasks = []
    for case in cases:
        prompt = render_problem(case.terms, case.target, stop_after_final=True)
        task = PublicTask(digest([VERSION, prompt])[:20], prompt)
        references[task.case_id] = str(case.answer)
        tasks.append(task)
    probes = []
    probe_sources = {}
    for task in sorted(tasks, key=lambda t: digest([VERSION, "probe", t.case_id]))[:PROBES]:
        candidate = -Fraction(references[task.case_id])
        probe = PublicTask(
            digest([VERSION, "probe", task.case_id])[:20], verifier_prompt(task, candidate)
        )
        probes.append(probe)
        probe_sources[probe.case_id] = task.case_id
    root.mkdir(mode=0o700)
    vault = root / "offline-audit"
    vault.mkdir(mode=0o700)
    problem_file = root / "public.json"
    probe_file = root / "probe-public.json"
    reference_file = vault / "references.json"
    write(problem_file, [asdict(task) for task in tasks])
    write(probe_file, [asdict(task) for task in probes])
    write(reference_file, {"truths": references, "probe_sources": probe_sources})
    write(
        root / "protocol.json",
        {
            "version": VERSION,
            "problems": COUNT,
            "nonzero_coefficient_problems": COUNT,
            "sign_flip_probes": PROBES,
            "public_sha256": digest_file(problem_file),
            "probe_public_sha256": digest_file(probe_file),
            "offline_sha256": digest_file(reference_file),
            "prior_submissions_checked": len(prior),
            "fock_basis_rank": rank,
            "model_digests": dict(zip(MODEL_NAMES, MODEL_DIGESTS, strict=True)),
            "profiles": dict(zip(MODEL_NAMES, ("low", False), strict=True)),
            "options": OPTIONS,
            "gates": GATES,
            "require_zero_wrong_accepted": True,
            "require_explicit_rejection_of_all_wrong_drafts": True,
            "rules": list(RULES),
        },
    )
    print(f"Froze {COUNT} fresh problems and {PROBES} blinded sign checks", flush=True)


def load_public(root: Path) -> tuple[list[PublicTask], list[PublicTask]]:
    protocol = read(root / "protocol.json")
    if protocol["version"] != VERSION or protocol["gates"] != GATES:
        raise ValueError("The comparison contract changed")
    tasks: list[PublicTask] = []
    probes: list[PublicTask] = []
    for file, binding, size, target in (
        ("public.json", "public_sha256", COUNT, tasks),
        ("probe-public.json", "probe_public_sha256", PROBES, probes),
    ):
        path = root / file
        if digest_file(path) != protocol[binding]:
            raise ValueError("Public requests changed after freeze")
        target.extend(PublicTask(**row) for row in read(path))
        if len(target) != size or len({task.case_id for task in target}) != size:
            raise ValueError("Incomplete public problem set")
    if {task.case_id for task in tasks}.intersection(probe.case_id for probe in probes):
        raise ValueError("Probe request aliases a natural request")
    return tasks, probes


def proposed_tasks(root: Path, tasks: list[PublicTask]) -> dict[str, PublicTask]:
    proposed = {}
    for task in tasks:
        reply, _ = observation(root / "gemma", 1, task)
        draft = final_answer(reply) if reply is not None else None
        if draft is not None:
            proposed[task.case_id] = PublicTask(task.case_id, verifier_prompt(task, draft))
    return proposed


def collect(root: Path) -> None:
    tasks, probes = load_public(root)
    teacher_session(1, tasks, root / "gemma")
    teacher_session(0, tasks, root / "qwen-independent")
    verifier_requests = [*proposed_tasks(root, tasks).values(), *probes]
    random.Random(773016020).shuffle(verifier_requests)
    write(root / "verifier-request-order.json", [asdict(task) for task in verifier_requests])
    teacher_session(0, verifier_requests, root / "qwen-verifier")


def audit(root: Path, output: Path) -> None:
    tasks, probes = load_public(root)
    protocol_path = root / "protocol.json"
    refs_path = root / "offline-audit" / "references.json"
    if digest_file(refs_path) != read(protocol_path)["offline_sha256"]:
        raise ValueError("Offline audit references changed")
    private = read(refs_path)
    if set(private["truths"]) != {task.case_id for task in tasks} or set(
        private["probe_sources"]
    ) != {probe.case_id for probe in probes}:
        raise ValueError("Offline audit references do not cover the frozen requests")
    draft_checks = proposed_tasks(root, tasks)
    expected = [*draft_checks.values(), *probes]
    random.Random(773016020).shuffle(expected)
    if read(root / "verifier-request-order.json") != [asdict(task) for task in expected]:
        raise ValueError("Live verifier requests differ from the frozen public rule")
    folder = root / "qwen-verifier"
    decisions: dict[str, Counter[str]] = {rule: Counter() for rule in RULES}
    comparisons: Counter[str] = Counter()
    case_rows: list[dict[str, Any]] = []
    for task in tasks:
        truth = Fraction(private["truths"][task.case_id])
        g, gemma_sha = observation(root / "gemma", 1, task)
        q, qwen_sha = observation(root / "qwen-independent", 0, task)
        draft = final_answer(g) if g is not None else None
        independent = final_answer(q) if q is not None else None
        verified, verifier_sha = (None, None)
        if task.case_id in draft_checks:
            verified, verifier_sha = observation(folder, 0, draft_checks[task.case_id])
        response = verdict(verified)
        keys = (
            draft,
            draft if draft == independent else None,
            draft if response == "accept" else None,
        )
        dispositions = []
        for rule, key in zip(RULES, keys, strict=True):
            status = "abstain" if key is None else "correct" if key == truth else "wrong"
            decisions[rule][status] += 1
            dispositions.append(status)
        comparisons["qwen_exact"] += int(independent == truth)
        comparisons["qwen_parseable"] += int(independent is not None)
        comparisons["gemma_received"] += int(gemma_sha is not None)
        comparisons["independent_received"] += int(qwen_sha is not None)
        comparisons["natural_verifier_received"] += int(verifier_sha is not None)
        comparisons["natural_wrong_drafts"] += int(draft is not None and draft != truth)
        if draft is not None and draft != truth:
            comparisons[f"wrong_draft_{response or 'unavailable'}"] += 1
        comparisons["correct_recovered_over_unanimity"] += int(keys[1] is None and keys[2] == truth)
        comparisons["correct_lost_vs_unanimity"] += int(keys[1] == truth and keys[2] is None)
        case_rows.append(
            {
                "case_id": task.case_id,
                "verdict": response,
                "teacher_receipt_sha256": [gemma_sha, qwen_sha, verifier_sha],
                "rule_status": dict(zip(RULES, dispositions, strict=True)),
            }
        )
    probe_results: Counter[str] = Counter()
    probe_receipts = []
    for probe in probes:
        text, receipt = observation(folder, 0, probe)
        response = verdict(text) or "unavailable"
        probe_results[response] += 1
        comparisons["probe_verifier_received"] += int(receipt is not None)
        probe_receipts.append(
            {
                "probe": probe.case_id,
                "case_id": private["probe_sources"][probe.case_id],
                "response_sha256": receipt,
                "verdict": response,
            }
        )
    combined = decisions[RULES[2]]
    gain = combined["correct"] - decisions[RULES[1]]["correct"]
    checks = {
        "complete_response_receipts": comparisons["gemma_received"]
        == comparisons["independent_received"]
        == COUNT
        and comparisons["natural_verifier_received"] == len(draft_checks)
        and comparisons["probe_verifier_received"] == PROBES,
        "minimum_correct_keys": combined["correct"] >= GATES["correct_keys_min"],
        "zero_wrong_keys": combined["wrong"] == 0,
        "correct_key_gain": gain >= GATES["correct_key_gain_min"],
        "sign_probe_rejection": probe_results["reject"] >= GATES["probe_rejects_min"],
        "all_actual_wrong_drafts_rejected": comparisons["wrong_draft_reject"]
        == comparisons["natural_wrong_drafts"],
    }
    write(
        output,
        {
            "version": VERSION,
            "protocol_sha256": digest_file(protocol_path),
            "artifact_root": str(root),
            "scope": "32 fresh nonzero fermionic coefficients and 16 false sign probes",
            "rules": {rule: dict(counts) for rule, counts in decisions.items()},
            "paired_comparisons": dict(comparisons),
            "correct_key_gain": gain,
            "sign_probe_verdicts": dict(probe_results),
            "checks": checks,
            "passed": all(checks.values()),
            "cases": case_rows,
            "probe_receipts": probe_receipts,
        },
    )
    print({"checks": checks, "rules": decisions, "probes": dict(probe_results)}, flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "collect", "audit"))
    parser.add_argument("root", type=Path)
    parser.add_argument("--result", type=Path)
    args = parser.parse_args()
    if args.action == "prepare":
        prepare(args.root)
    elif args.action == "collect":
        collect(args.root)
    else:
        if args.result is None:
            parser.error("audit requires a result path")
        audit(args.root, args.result)


if __name__ == "__main__":
    main()
