"""Validate a Qwen recheck and one Gemma revision on fresh fermion problems."""

from __future__ import annotations

import argparse
import random
from collections import Counter
from dataclasses import asdict, dataclass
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

VERSION = "fermionic-iterative-teacher-v1"
PROBLEMS, PROBES = 32, 24
MIN_KEYS, MIN_REJECTS = 26, 22
STUDENT_DRAWS, STUDENT_SEED = 4, 472659900
POLICY = {
    "minimum_correct_keys": MIN_KEYS,
    "maximum_wrong_keys": 0,
    "minimum_false_probe_rejections": MIN_REJECTS,
    "maximum_false_probe_accepts": 0,
    "gemma_revision_rounds": 1,
    "student_draws": STUDENT_DRAWS,
    "student_seed": STUDENT_SEED,
    "student_mixed_fraction_min": "1/4",
    "student_parseable_fraction_min": "17/20",
    "student_exact_fraction_range": ["1/10", "3/5"],
    "optimizer_updates_max": 1,
    "optimizer_problems": "First four keyed mixed groups in case-ID order. Resample at update.",
}


@dataclass(frozen=True)
class Reply:
    text: str | None
    receipt: str | None


def compact_prompt(first: PublicTask) -> PublicTask:
    start, marker, _ = first.prompt.partition("Check the proposed coefficient.")
    if not marker:
        raise ValueError("Expected an original candidate verifier prompt")
    text = start + (
        "Compute only the requested two-operator coefficient. For each four-operator word, "
        "remove each same-mode Ai ... Ci pair in turn. Keep the remaining pair only if its "
        "modes match the requested pair. Its sign is the product of TWO factors: "
        "(-1) to the number of intervening operators in the removed pair, multiplied by "
        "+1 if the remaining pair is written C then A, or -1 if written A then C. "
        "For A then C, the identity contribution does not enter the requested coefficient. "
        "Multiply by the weight of that word, and add the signed contributions.\n"
        "Use two short lines, W1 and W2. On each line write the two factors for matching "
        "contractions and the total weighted contribution. Compare the sum with the proposed "
        "coefficient. Use one final line, VERDICT: ACCEPT if equal, or VERDICT: REJECT if "
        "different. Stop after the verdict. Keep the calculation brief."
    )
    return PublicTask(first.case_id, text)


def revise_prompt(task: PublicTask, earlier: Fraction | None) -> PublicTask:
    start, marker, format_rule = task.prompt.partition("Your last line must")
    if not marker:
        raise ValueError("Expected the original scalar problem contract")
    candidate = f"Your earlier answer was {earlier}." if earlier is not None else ""
    reminder = (
        f"{candidate} Your earlier response was not confirmed. Recompute the coefficient "
        "independently."
    )
    return PublicTask(task.case_id, f"{start.strip()}\n\n{reminder.strip()}\n{marker}{format_rule}")


def prepare(root: Path) -> None:
    baseline = seen_physics_cases()
    last = generate_cases(
        (4,),
        PROBLEMS,
        197763001,
        prior=tuple(baseline),
        structural=True,
        zero_positions=frozenset(),
    )
    prior = tuple(baseline + last)
    cases = generate_cases(
        (4,), PROBLEMS, 892533501, prior=prior, structural=True, zero_positions=frozenset()
    )
    seen = {structural_identity(c.ordered, c.target) for c in prior}
    identities = {structural_identity(c.ordered, c.target) for c in cases}
    rank = check_basis()
    if len(identities) != PROBLEMS or seen & identities or any(c.answer == 0 for c in cases):
        raise ValueError("Fresh validation requires distinct, nonzero structural cases")
    tasks = []
    truth = {}
    for case in cases:
        prompt = render_problem(case.terms, case.target, stop_after_final=True)
        item = PublicTask(digest([VERSION, prompt])[:20], prompt)
        tasks.append(item)
        truth[item.case_id] = str(case.answer)
    sign_cases = sorted(tasks, key=lambda t: digest([VERSION, "sign-probe", t.case_id]))[:PROBES]
    probe_sources = {}
    probes = []
    for task in sign_cases:
        probe_id = digest([VERSION, "blinded-sign-probe", task.case_id])[:20]
        probes.append(PublicTask(probe_id, verifier_prompt(task, -Fraction(truth[task.case_id]))))
        probe_sources[probe_id] = task.case_id
    root.mkdir(mode=0o700)
    vault = root / "offline-audit"
    vault.mkdir(mode=0o700)
    task_path, probe_path = root / "public.json", root / "probe-public.json"
    ref_path = vault / "references.json"
    write(task_path, [asdict(t) for t in tasks])
    write(probe_path, [asdict(t) for t in probes])
    write(ref_path, {"truth": truth, "probe_sources": probe_sources})
    write(
        root / "protocol.json",
        {
            "version": VERSION,
            "policy": POLICY,
            "public_sha256": digest_file(task_path),
            "probe_public_sha256": digest_file(probe_path),
            "reference_sha256": digest_file(ref_path),
            "prior_submissions_checked": len(prior),
            "fock_basis_rank": rank,
            "model_digests": dict(zip(MODEL_NAMES, MODEL_DIGESTS, strict=True)),
            "options": OPTIONS,
            "profiles": dict(zip(MODEL_NAMES, ("low", False), strict=True)),
            "stages": [
                "Gemma drafts",
                "Qwen original verification",
                "Qwen compact fallback",
                "one blind Gemma revision",
                "Qwen compact verification of changed drafts",
            ],
            "scope": "32 distinct nonzero four-operator problems and 24 false sign controls",
        },
    )
    print(f"Froze {PROBLEMS} fresh problems and {PROBES} false sign controls", flush=True)


def load_public(root: Path) -> tuple[list[PublicTask], list[PublicTask]]:
    protocol = read(root / "protocol.json")
    if protocol["version"] != VERSION or protocol["policy"] != POLICY:
        raise ValueError("The frozen iterative teacher policy changed")
    tasks: list[PublicTask] = []
    probes: list[PublicTask] = []
    for dest, size, file, bound in (
        (tasks, PROBLEMS, "public.json", "public_sha256"),
        (probes, PROBES, "probe-public.json", "probe_public_sha256"),
    ):
        path = root / file
        if digest_file(path) != protocol[bound]:
            raise ValueError("Public data changed")
        dest.extend(PublicTask(**row) for row in read(path))
        if len(dest) != size or len({task.case_id for task in dest}) != size:
            raise ValueError("Incomplete frozen case set")
    if {t.case_id for t in tasks} & {t.case_id for t in probes}:
        raise ValueError("Probe aliases natural prompt")
    return tasks, probes


def observed_wave(
    root: Path, name: str, model: int, requests: list[PublicTask], seed: int, *, execute: bool
) -> tuple[dict[str, Reply], dict[str, int]]:
    ordered = list(requests)
    random.Random(seed).shuffle(ordered)
    expected = [asdict(task) for task in ordered]
    request_path = root / f"{name}-requests.json"
    folder = root / name
    if execute:
        write(request_path, expected)
        print(f"{name}: {len(ordered)} requests", flush=True)
        if ordered:
            teacher_session(model, ordered, folder)
    elif read(request_path) != expected:
        raise ValueError(f"{name} request transcript changed")
    scheduled_ids = {task.case_id for task in ordered}
    for suffix in ("-request.json", "-response.json"):
        saved_ids = {path.name.removesuffix(suffix) for path in folder.glob(f"*{suffix}")}
        if not saved_ids <= scheduled_ids:
            raise ValueError(f"{name} contains an unscheduled receipt")
    replies = {task.case_id: Reply(*observation(folder, model, task)) for task in ordered}
    received = sum(reply.receipt is not None for reply in replies.values())
    capped = sum(
        read(folder / f"{case_id}-response.json")["done_reason"] == "length"
        for case_id, reply in replies.items()
        if reply.receipt is not None
    )
    return replies, {"scheduled": len(ordered), "received": received, "capped": capped}


def replay(root: Path, *, execute: bool) -> dict[str, Any]:
    tasks, probes = load_public(root)
    task_by_id = {t.case_id: t for t in tasks}
    wave_counts: dict[str, dict[str, int]] = {}

    def wave(name: str, model: int, requests: list[PublicTask], seed: int) -> dict[str, Reply]:
        replies, wave_counts[name] = observed_wave(
            root, name, model, requests, seed, execute=execute
        )
        return replies

    original = wave("gemma-draft", 1, tasks, 20001)
    values = {
        key: final_answer(row.text) if row.text is not None else None
        for key, row in original.items()
    }
    initial_verifiers = [
        PublicTask(case_id, verifier_prompt(task_by_id[case_id], value))
        for case_id, value in values.items()
        if value is not None
    ] + probes
    first = wave("qwen-first", 0, initial_verifiers, 20002)
    first_verdict = {key: verdict(row.text) for key, row in first.items()}
    fallback = [
        compact_prompt(item)
        for item in initial_verifiers
        if first_verdict[item.case_id] != "accept"
    ]
    second = wave("qwen-fallback", 0, fallback, 20003)
    second_verdict = {key: verdict(row.text) for key, row in second.items()}
    accepted: dict[str, dict[str, Any]] = {}
    for task in tasks:
        case_id = task.case_id
        for name, result, receipts in (
            ("original", first_verdict, first),
            ("fallback", second_verdict, second),
        ):
            if result.get(case_id) == "accept":
                accepted[case_id] = {
                    "key": str(values[case_id]),
                    "stage": name,
                    "draft_receipt": original[case_id].receipt,
                    "verifier_receipt": receipts[case_id].receipt,
                }
                break
    revisions = wave(
        "gemma-revision",
        1,
        [
            revise_prompt(task, values[task.case_id])
            for task in tasks
            if task.case_id not in accepted
        ],
        20004,
    )
    changed: dict[str, Fraction] = {}
    unchanged = sign_flips = 0
    for case_id, reply in revisions.items():
        revision = final_answer(reply.text) if reply.text is not None else None
        if revision is None:
            continue
        previous = values[case_id]
        if revision == previous:
            unchanged += 1
            continue
        sign_flips += int(previous is not None and revision == -previous)
        changed[case_id] = revision
    revised = wave(
        "qwen-revision",
        0,
        [
            compact_prompt(PublicTask(case_id, verifier_prompt(task_by_id[case_id], value)))
            for case_id, value in changed.items()
        ],
        20005,
    )
    for case_id, reply in revised.items():
        if verdict(reply.text) == "accept":
            accepted[case_id] = {
                "key": str(changed[case_id]),
                "stage": "revision",
                "draft_receipt": revisions[case_id].receipt,
                "verifier_receipt": reply.receipt,
            }
    return {
        "keys": accepted,
        "original_drafts": {
            key: str(value) if value is not None else None for key, value in values.items()
        },
        "probe_verdicts": {
            task.case_id: [first_verdict[task.case_id], second_verdict.get(task.case_id)]
            for task in probes
        },
        "probe_receipts": {
            task.case_id: [
                first[task.case_id].receipt,
                second[task.case_id].receipt if task.case_id in second else None,
            ]
            for task in probes
        },
        "revision_outcomes": {
            "unchanged": unchanged,
            "changed": len(changed),
            "sign_flips": sign_flips,
        },
        "wave_counts": wave_counts,
    }


def audit(root: Path, report_path: Path) -> None:
    protocol = root / "protocol.json"
    references = root / "offline-audit/references.json"
    if digest_file(references) != read(protocol)["reference_sha256"]:
        raise ValueError("Private exact reference changed")
    ref = read(references)
    result = replay(root, execute=False)
    truth = {key: Fraction(value) for key, value in ref["truth"].items()}
    stage_results: dict[str, Counter[str]] = {
        stage: Counter() for stage in ("original", "fallback", "revision")
    }
    for case_id, row in result["keys"].items():
        status = "correct" if Fraction(row["key"]) == truth[case_id] else "wrong"
        stage_results[row["stage"]][status] += 1
    correct = sum(row["correct"] for row in stage_results.values())
    wrong = sum(row["wrong"] for row in stage_results.values())
    probes: Counter[str] = Counter()
    for results in result["probe_verdicts"].values():
        probes[
            "accept" if "accept" in results else "reject" if "reject" in results else "unavailable"
        ] += 1
    checks = {
        "complete_receipts": all(
            row["scheduled"] == row["received"] for row in result["wave_counts"].values()
        ),
        "minimum_correct_keys": correct >= MIN_KEYS,
        "zero_wrong_keys": wrong == 0,
        "zero_wrong_probe_accepts": probes["accept"] == 0,
        "minimum_explicit_probe_rejections": probes["reject"] >= MIN_REJECTS,
    }
    passed = all(checks.values())
    keys_path = root / "teacher-keys.json"
    write(keys_path if passed else root / "unadmitted-keys.json", result["keys"])
    report = {
        "version": VERSION,
        "protocol_sha256": digest_file(protocol),
        "teacher_evidence_sha256": digest(result),
        "artifact_root": str(root),
        "teacher_keys_sha256": digest_file(keys_path) if passed else None,
        "checks": checks,
        "passed": passed,
        "correct": correct,
        "wrong": wrong,
        "abstentions": PROBLEMS - correct - wrong,
        "original_gemma_correct": sum(
            value is not None and Fraction(value) == truth[key]
            for key, value in result["original_drafts"].items()
        ),
        "by_stage": {stage: dict(row) for stage, row in stage_results.items()},
        "probe_outcomes": dict(probes),
        "probe_receipts": {
            case_id: {"verdicts": decisions, "receipt_sha256": result["probe_receipts"][case_id]}
            for case_id, decisions in result["probe_verdicts"].items()
        },
        "revision_outcomes": result["revision_outcomes"],
        "wave_counts": result["wave_counts"],
    }
    write(report_path, report)
    print(report, flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "collect", "audit"))
    parser.add_argument("root", type=Path)
    parser.add_argument("--result", type=Path)
    args = parser.parse_args()
    if args.action == "prepare":
        prepare(args.root)
    elif args.action == "collect":
        replay(args.root, execute=True)
    else:
        if args.result is None:
            parser.error("audit requires a result path")
        audit(args.root, args.result)


if __name__ == "__main__":
    main()
