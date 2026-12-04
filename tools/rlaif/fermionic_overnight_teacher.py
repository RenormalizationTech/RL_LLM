"""Overnight comparison of stricter fermionic teacher rules, with private exact auditing."""

from __future__ import annotations

import argparse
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
    write,
)
from tools.rlaif.answer_key_rewards import MODEL_NAMES
from tools.rlaif.canonical_tasks import final_answer
from tools.rlaif.fermionic_combined_teacher import verdict, verifier_prompt
from tools.rlaif.fermionic_iterative_teacher import (
    MIN_KEYS,
    MIN_REJECTS,
    POLICY,
    PROBES,
    PROBLEMS,
    Reply,
    compact_prompt,
    observed_wave,
    revise_prompt,
)
from tools.rlaif.fermionic_iterative_teacher import (
    load_public as previous_public,
)
from tools.rlaif.fermionic_tasks import (
    FermionicCase,
    check_basis,
    generate_cases,
    render_problem,
    seen_physics_cases,
    structural_identity,
)
from tools.student_rl14b.contracts import digest

VERSION = "fermionic-overnight-teacher-v1"
CONJUNCTIVE = "conjunctive-verification"
BLIND_NUMERIC = "blind-numeric-agreement"
BLIND_AMPLITUDE = "blind-fock-amplitude-agreement"
BLIND_CASCADE = "blind-algebra-fallback-agreement"
BLIND_REVERSE = "blind-fock-first-fallback-agreement"
GEMMA_CHECK = "gemma-fock-recheck-with-qwen"
STACKED_CHECK = "qwen-blind-with-gemma-backstop"
BLIND_METHODS = (BLIND_NUMERIC, BLIND_AMPLITUDE)
CASCADE_RULES = (BLIND_CASCADE, BLIND_REVERSE)
BLIND_RULES = (*BLIND_METHODS, *CASCADE_RULES)
RULES = (CONJUNCTIVE, *BLIND_RULES, GEMMA_CHECK, STACKED_CHECK)
DEV_MIN_KEYS = 27


def numeric_prompt(task: PublicTask) -> PublicTask:
    start, marker, ending = task.prompt.partition("Your last line must")
    if not marker:
        raise ValueError("Expected a frozen scalar task")
    method = (
        "Compute only the requested coefficient. For each four-operator word, check each "
        "same-mode pair Ai ... Ci with Ai on the left. Delete that pair. Use a contraction "
        "sign of (-1) to the number of intervening operators. Keep the resulting pair only "
        "if it matches the target after reordering. Multiply by a second sign: +1 if the "
        "remaining pair is C then A, or -1 if it is A then C. Multiply by the original word "
        "weight and sum the contributions. In two short lines W1 and W2, show both signs and "
        "the weighted contribution for each word.\n"
    )
    return PublicTask(task.case_id, f"{start.strip()}\n\n{method}{marker}{ending}")


def amplitude_prompt(task: PublicTask) -> PublicTask:
    start, marker, ending = task.prompt.partition("Your last line must")
    if not marker:
        raise ValueError("Expected a frozen scalar task")
    method = (
        "Use occupation states and right-to-left operator action. If the target is Ci Aj, "
        "its coefficient is <i|O|j> - delta(i,j)<vac|O|vac>, where |j> has only mode j "
        "occupied, |i> has only mode i occupied, and |vac> is empty. Any normal-ordered "
        "term with two or more annihilators kills both input states. For each input state, "
        "apply each four-operator word from right to left. Creating into an occupied mode "
        "or annihilating an empty mode gives zero. Otherwise toggle that occupation and "
        "multiply by -1 if the number of occupied lower modes before the operation is odd. "
        "Keep a contribution only if the final state is the requested output state. Add its "
        "weighted sign. Compute the vacuum term only when i=j. Use a brief calculation.\n"
    )
    return PublicTask(task.case_id, f"{start.strip()}\n\n{method}{marker}{ending}")


def blind_prompt(task: PublicTask, rule: str) -> PublicTask:
    if rule == BLIND_AMPLITUDE:
        return amplitude_prompt(task)
    if rule == BLIND_NUMERIC:
        return numeric_prompt(task)
    raise ValueError("Undefined candidate-blind method")


def prepare(root: Path, rule: str) -> None:
    prior = tuple(seen_physics_cases())
    for seed in (197763001, 892533501):
        prior += tuple(
            generate_cases(
                (4,), PROBLEMS, seed, prior=prior, structural=True, zero_positions=frozenset()
            )
        )
    cohort = generate_cases(
        (4,), PROBLEMS, 553902921, prior=prior, structural=True, zero_positions=frozenset()
    )
    if rule in (*BLIND_RULES, GEMMA_CHECK, STACKED_CHECK):
        prior += tuple(cohort)
        cohort = generate_cases(
            (4,), PROBLEMS, 166150731, prior=prior, structural=True, zero_positions=frozenset()
        )
    if rule in (BLIND_AMPLITUDE, *CASCADE_RULES, GEMMA_CHECK, STACKED_CHECK):
        prior += tuple(cohort)
        cohort = generate_cases(
            (4,), PROBLEMS, 782912407, prior=prior, structural=True, zero_positions=frozenset()
        )
    if rule in (*CASCADE_RULES, GEMMA_CHECK, STACKED_CHECK):
        prior += tuple(cohort)
        cohort = generate_cases(
            (4,), PROBLEMS, 655819074, prior=prior, structural=True, zero_positions=frozenset()
        )
    if rule in (BLIND_REVERSE, GEMMA_CHECK, STACKED_CHECK):
        prior += tuple(cohort)
        cohort = generate_cases(
            (4,), PROBLEMS, 881663209, prior=prior, structural=True, zero_positions=frozenset()
        )
    if rule in (GEMMA_CHECK, STACKED_CHECK):
        prior += tuple(cohort)
        cohort = generate_cases(
            (4,), PROBLEMS, 996321080, prior=prior, structural=True, zero_positions=frozenset()
        )
    if rule == STACKED_CHECK:
        prior += tuple(cohort)
        cohort = generate_cases(
            (4,), PROBLEMS, 653129741, prior=prior, structural=True, zero_positions=frozenset()
        )
    freeze_cohort(root, rule, cohort, prior=prior)


def freeze_cohort(
    root: Path, rule: str, cohort: list[FermionicCase], *, prior: tuple[FermionicCase, ...]
) -> None:
    prior_shapes = {structural_identity(c.ordered, c.target) for c in prior}
    shapes = {structural_identity(c.ordered, c.target) for c in cohort}
    if len(shapes) != PROBLEMS or shapes & prior_shapes or any(c.answer == 0 for c in cohort):
        raise ValueError("The fresh cohort is not structurally disjoint and nonzero")
    tasks = []
    refs = {}
    for case in cohort:
        prompt = render_problem(case.terms, case.target, stop_after_final=True)
        task = PublicTask(digest([VERSION, rule, prompt])[:20], prompt)
        tasks.append(task)
        refs[task.case_id] = str(case.answer)
    probes = []
    sources = {}
    chosen = sorted(tasks, key=lambda task: digest([VERSION, "probe", task.case_id]))[:PROBES]
    for task in chosen:
        probe_id = digest([VERSION, "sign", task.case_id])[:20]
        probes.append(PublicTask(probe_id, verifier_prompt(task, -Fraction(refs[task.case_id]))))
        sources[probe_id] = task.case_id
    root.mkdir(mode=0o700)
    (root / "offline-audit").mkdir(mode=0o700)
    cases_path = root / "public.json"
    probes_path = root / "probe-public.json"
    reference_path = root / "offline-audit/references.json"
    write(cases_path, [asdict(task) for task in tasks])
    write(probes_path, [asdict(task) for task in probes])
    write(reference_path, {"truth": refs, "probe_sources": sources})
    write(
        root / "protocol.json",
        {
            "version": VERSION,
            "rule": rule,
            "policy": POLICY,
            "public_sha256": digest_file(cases_path),
            "probe_public_sha256": digest_file(probes_path),
            "reference_sha256": digest_file(reference_path),
            "fock_basis_rank": check_basis(),
            "prior_submissions_checked": len(prior),
            "rules_scope": "32 fresh nonzero four-operator problems and 24 false sign candidates",
            "requires": "Both verdicts ACCEPT, including after one Gemma revision"
            if rule == CONJUNCTIVE
            else (
                "Use contractions first, then occupation states only if unparseable; match Gemma"
                if rule == BLIND_CASCADE
                else "Use occupation states first, then contractions if unparseable; match Gemma"
                if rule == BLIND_REVERSE
                else (
                    "Gemma's independent occupation-state number matches its draft and Qwen accepts"
                )
                if rule == GEMMA_CHECK
                else "Candidate-blind Qwen cascade with Gemma and Qwen verification if unparseable"
                if rule == STACKED_CHECK
                else "A fresh candidate-blind Qwen coefficient equals Gemma's"
            ),
            "profiles": dict(zip(MODEL_NAMES, ("low", False), strict=True)),
            "models": dict(zip(MODEL_NAMES, MODEL_DIGESTS, strict=True)),
            "options": OPTIONS,
        },
    )
    print(f"Frozen {rule}: {len(tasks)} cases and {len(probes)} sign controls", flush=True)


def load_public(root: Path) -> tuple[list[PublicTask], list[PublicTask]]:
    protocol = read(root / "protocol.json")
    if (
        protocol["version"] != VERSION
        or protocol["rule"] not in RULES
        or protocol["policy"] != POLICY
        or protocol["options"] != OPTIONS
    ):
        raise ValueError("Overnight contract changed")
    result = []
    for file, binding, count in (
        ("public.json", "public_sha256", PROBLEMS),
        ("probe-public.json", "probe_public_sha256", PROBES),
    ):
        path = root / file
        if digest_file(path) != protocol[binding]:
            raise ValueError("Frozen public prompts changed")
        tasks = [PublicTask(**row) for row in read(path)]
        if len(tasks) != count or len({task.case_id for task in tasks}) != count:
            raise ValueError("Public set has missing or duplicate identities")
        result.append(tasks)
    return result[0], result[1]


def probe_decision(first: str | None, compact: str | None) -> str:
    if first == compact == "accept":
        return "accept"
    return "reject" if "reject" in (first, compact) else "unavailable"


def scalar(reply: Reply) -> Fraction | None:
    return final_answer(reply.text) if reply.text is not None else None


def replay(root: Path, *, execute: bool) -> dict[str, Any]:
    tasks, probes = load_public(root)
    rule = read(root / "protocol.json")["rule"]
    counts = {}

    def wave(name: str, index: int, requests: list[PublicTask], seed: int) -> dict[str, Reply]:
        rows, counts[name] = observed_wave(root, name, index, requests, seed, execute=execute)
        return rows

    by_id = {task.case_id: task for task in tasks}
    original = wave("gemma", 1, tasks, 193821)
    values = {key: scalar(reply) for key, reply in original.items()}
    keys: dict[str, dict[str, Any]] = {}
    revisions: Counter[str] = Counter()
    probe_receipts = {}
    blind = {}
    backstop = {}
    if rule in (*BLIND_RULES, STACKED_CHECK):
        primary = {
            BLIND_CASCADE: BLIND_NUMERIC,
            BLIND_REVERSE: BLIND_AMPLITUDE,
            STACKED_CHECK: BLIND_NUMERIC,
        }.get(rule, rule)
        secondary = BLIND_AMPLITUDE if primary == BLIND_NUMERIC else BLIND_NUMERIC
        numeric = wave("qwen-blind", 0, [blind_prompt(task, primary) for task in tasks], 193822)
        alternate = {}
        if rule in (*CASCADE_RULES, STACKED_CHECK):
            alternate = wave(
                "qwen-blind-fallback",
                0,
                [blind_prompt(t, secondary) for t in tasks if scalar(numeric[t.case_id]) is None],
                193827,
            )
        for case_id, reply in numeric.items():
            chosen = alternate.get(case_id, reply)
            checked = scalar(chosen)
            blind[case_id] = {
                "value": str(checked) if checked is not None else None,
                "receipt": chosen.receipt,
                "method": secondary if case_id in alternate else primary,
            }
            if checked is not None and checked == values[case_id]:
                keys[case_id] = {
                    "key": str(checked),
                    "stage": "draft",
                    "draft_receipt": original[case_id].receipt,
                    "verifier_receipt": chosen.receipt,
                }
        if rule == STACKED_CHECK:
            unresolved = [task for task in tasks if blind[task.case_id]["value"] is None]
            fallback_numeric = wave(
                "gemma-amplitude-backstop", 1, [amplitude_prompt(t) for t in unresolved], 193830
            )
            unresolved_probe_ids = {
                digest([VERSION, "sign", item.case_id])[:20] for item in unresolved
            }
            fallback_tasks = [
                PublicTask(task.case_id, verifier_prompt(task, value))
                for task in unresolved
                if (value := values[task.case_id]) is not None
            ] + [probe for probe in probes if probe.case_id in unresolved_probe_ids]
            fallback_qwen = wave("qwen-verifier-backstop", 0, fallback_tasks, 193831)
            for case_id, reply in fallback_numeric.items():
                checked_value = scalar(reply)
                backstop[case_id] = {
                    "value": str(checked_value) if checked_value is not None else None,
                    "receipt": reply.receipt,
                }
                if (
                    checked_value is not None
                    and checked_value == values[case_id]
                    and verdict(fallback_qwen[case_id].text) == "accept"
                ):
                    keys[case_id] = {
                        "key": str(checked_value),
                        "stage": "backstop",
                        "draft_receipt": original[case_id].receipt,
                        "verifier_receipt": [reply.receipt, fallback_qwen[case_id].receipt],
                    }
            for item in probes:
                if item.case_id in fallback_qwen:
                    reply = fallback_qwen[item.case_id]
                    probe_receipts[item.case_id] = {
                        "verdict": verdict(reply.text),
                        "receipts": [reply.receipt],
                    }
    elif rule == GEMMA_CHECK:
        independent = wave("gemma-amplitude", 1, [amplitude_prompt(t) for t in tasks], 193829)
        requests = [
            PublicTask(case_id, verifier_prompt(by_id[case_id], value))
            for case_id, value in values.items()
            if value is not None
        ] + probes
        qwen_reviews = wave("qwen-original", 0, requests, 193822)
        for case_id, reply in independent.items():
            independent_value = scalar(reply)
            blind[case_id] = {
                "value": str(independent_value) if independent_value is not None else None,
                "receipt": reply.receipt,
            }
            if (
                independent_value is not None
                and independent_value == values[case_id]
                and verdict(qwen_reviews[case_id].text) == "accept"
            ):
                keys[case_id] = {
                    "key": str(independent_value),
                    "stage": "draft",
                    "draft_receipt": original[case_id].receipt,
                    "verifier_receipt": [qwen_reviews[case_id].receipt, reply.receipt],
                }
        for item in probes:
            reply = qwen_reviews[item.case_id]
            probe_receipts[item.case_id] = {
                "verdict": verdict(reply.text),
                "receipts": [reply.receipt],
            }
    else:
        draft_tasks = [
            PublicTask(case_id, verifier_prompt(by_id[case_id], value))
            for case_id, value in values.items()
            if value is not None
        ] + probes
        first = wave("qwen-original", 0, draft_tasks, 193822)
        compact = wave("qwen-compact", 0, [compact_prompt(t) for t in draft_tasks], 193823)
        for item in probes:
            left, right = first[item.case_id], compact[item.case_id]
            probe_receipts[item.case_id] = {
                "decision": probe_decision(verdict(left.text), verdict(right.text)),
                "receipts": [left.receipt, right.receipt],
            }
        for case_id, value in values.items():
            if value is None:
                continue
            left, right = first[case_id], compact[case_id]
            if verdict(left.text) == verdict(right.text) == "accept":
                keys[case_id] = {
                    "key": str(value),
                    "stage": "draft",
                    "draft_receipt": original[case_id].receipt,
                    "verifier_receipt": [left.receipt, right.receipt],
                }
        revise = [
            revise_prompt(task, values[task.case_id]) for task in tasks if task.case_id not in keys
        ]
        later = wave("gemma-revision", 1, revise, 193824)
        altered = {}
        for case_id, reply in later.items():
            value = scalar(reply)
            previous = values[case_id]
            if value is None:
                revisions["unavailable"] += 1
            elif value == previous:
                revisions["unchanged"] += 1
            else:
                revisions["changed"] += 1
                revisions["sign_flip"] += int(previous is not None and value == -previous)
                altered[case_id] = value
        revised_tasks = [
            PublicTask(case_id, verifier_prompt(by_id[case_id], value))
            for case_id, value in altered.items()
        ]
        revised_first = wave("revision-original", 0, revised_tasks, 193825)
        revised_compact = wave(
            "revision-compact", 0, [compact_prompt(t) for t in revised_tasks], 193826
        )
        for case_id, value in altered.items():
            left, right = revised_first[case_id], revised_compact[case_id]
            if verdict(left.text) == verdict(right.text) == "accept":
                keys[case_id] = {
                    "key": str(value),
                    "stage": "revision",
                    "draft_receipt": later[case_id].receipt,
                    "verifier_receipt": [left.receipt, right.receipt],
                }
    return {
        "keys": keys,
        "probe_receipts": probe_receipts,
        "blind": blind,
        "backstop": backstop,
        "counts": counts,
        "revision_outcomes": dict(revisions),
        "drafts": {k: str(v) if v is not None else None for k, v in values.items()},
    }


def score_blind_probe(row: dict[str, Any], reference: Fraction) -> str:
    value = row["value"]
    if value is None:
        return "unavailable"
    observed = Fraction(value)
    if observed == -reference:
        return "accept"
    return "reject" if observed == reference else "unavailable"


def score_gemma_probe(verifier: str | None, check: Fraction | None, truth: Fraction) -> str:
    if verifier == "reject" or check == truth:
        return "reject"
    return "accept" if verifier == "accept" and check == -truth else "unavailable"


def audit(root: Path, output: Path) -> None:
    contract = read(root / "protocol.json")
    reference = root / "offline-audit/references.json"
    if digest_file(reference) != contract["reference_sha256"]:
        raise ValueError("Private Fock reference binding changed")
    truth = read(reference)
    state = replay(root, execute=False)
    evidence_sha = digest(state)
    if contract["rule"] in BLIND_RULES:
        state["probe_receipts"] = {
            probe: {
                "decision": score_blind_probe(state["blind"][case], Fraction(truth["truth"][case])),
                "receipts": [state["blind"][case]["receipt"]],
            }
            for probe, case in truth["probe_sources"].items()
        }
    if contract["rule"] == STACKED_CHECK:
        for probe_id, case_id in truth["probe_sources"].items():
            reference_value = Fraction(truth["truth"][case_id])
            earlier = state["blind"][case_id]
            if earlier["value"] is not None:
                state["probe_receipts"][probe_id] = {
                    "decision": score_blind_probe(earlier, reference_value),
                    "receipts": [earlier["receipt"]],
                }
            else:
                result = state["probe_receipts"][probe_id]
                independent = state["backstop"][case_id]
                value = independent["value"]
                result["decision"] = score_gemma_probe(
                    result["verdict"],
                    Fraction(value) if value is not None else None,
                    reference_value,
                )
                result["receipts"].append(independent["receipt"])
    if contract["rule"] == GEMMA_CHECK:
        for probe_id, case_id in truth["probe_sources"].items():
            result = state["probe_receipts"][probe_id]
            independent = state["blind"][case_id]
            value = independent["value"]
            result["decision"] = score_gemma_probe(
                result["verdict"],
                Fraction(value) if value is not None else None,
                Fraction(truth["truth"][case_id]),
            )
            result["receipts"].append(independent["receipt"])
    accepted: Counter[str] = Counter()
    stages: dict[str, Counter[str]] = {
        name: Counter() for name in ("draft", "revision", "backstop")
    }
    for case_id, record in state["keys"].items():
        quality = (
            "correct" if Fraction(record["key"]) == Fraction(truth["truth"][case_id]) else "wrong"
        )
        accepted[quality] += 1
        stages[record["stage"]][quality] += 1
    probes = Counter(row["decision"] for row in state["probe_receipts"].values())
    checks = {
        "complete_receipts": all(
            row["scheduled"] == row["received"] for row in state["counts"].values()
        ),
        "minimum_correct_keys": accepted["correct"] >= MIN_KEYS,
        "zero_wrong_keys": accepted["wrong"] == 0,
        "zero_wrong_probe_accepts": probes["accept"] == 0,
        "minimum_explicit_probe_rejections": probes["reject"] >= MIN_REJECTS,
    }
    passed = all(checks.values())
    keys_path = root / ("teacher-keys.json" if passed else "unadmitted-keys.json")
    write(keys_path, state["keys"])
    report = {
        "version": VERSION,
        "rule": contract["rule"],
        "artifact_root": str(root),
        "protocol_sha256": digest_file(root / "protocol.json"),
        "teacher_evidence_sha256": evidence_sha,
        "teacher_keys_sha256": digest_file(keys_path) if passed else None,
        "checks": checks,
        "passed": passed,
        "correct": accepted["correct"],
        "wrong": accepted["wrong"],
        "abstentions": PROBLEMS - sum(accepted.values()),
        "probe_outcomes": dict(probes),
        "probe_rejection_definition": "Exact candidate-blind coefficient"
        if contract["rule"] in BLIND_RULES
        else "Explicit Qwen REJECT or exact Gemma occupation-state coefficient"
        if contract["rule"] == GEMMA_CHECK
        else "Exact blind coefficient or explicit backstop rejection"
        if contract["rule"] == STACKED_CHECK
        else "At least one explicit REJECT and no dual ACCEPT",
        "probe_receipts": state["probe_receipts"],
        "wave_counts": state["counts"],
        "stages": {k: dict(v) for k, v in stages.items()},
        "revision_outcomes": state["revision_outcomes"],
    }
    write(output, report)
    print({"checks": checks, "accepted": dict(accepted), "probes": dict(probes)}, flush=True)


def blind_development(source: Path, root: Path, rule: str, *, execute: bool, output: Path) -> None:
    tasks, _ = previous_public(source)
    source_protocol = source / "protocol.json"
    if execute:
        root.mkdir(mode=0o700)
        write(
            root / "protocol.json",
            {
                "version": VERSION,
                "source_sha256": digest_file(source_protocol),
                "rule": rule,
                "development_minimum": DEV_MIN_KEYS,
                "probe_rejection_definition": "Exact candidate-blind coefficient",
            },
        )
    contract = read(root / "protocol.json")
    if contract["source_sha256"] != digest_file(source_protocol) or contract["rule"] != rule:
        raise ValueError("Development source changed")
    numeric, counts = observed_wave(
        root, "qwen-blind", 0, [blind_prompt(t, rule) for t in tasks], 553892, execute=execute
    )
    if execute:
        return
    score_development(source, root, tasks, numeric, counts, output)


def score_development(
    source: Path,
    root: Path,
    tasks: list[PublicTask],
    numeric: dict[str, Reply],
    counts: dict[str, int],
    output: Path,
) -> None:
    source_protocol = source / "protocol.json"
    ref_path = source / "offline-audit/references.json"
    if digest_file(ref_path) != read(source_protocol)["reference_sha256"]:
        raise ValueError("Development references changed")
    truth = read(ref_path)
    accepted: Counter[str] = Counter()
    answers = {case: scalar(reply) for case, reply in numeric.items()}
    trace = {}
    for task in tasks:
        value = answers[task.case_id]
        draft = scalar(Reply(*observation(source / "gemma-draft", 1, task)))
        right = Fraction(truth["truth"][task.case_id])
        result = (
            "abstain"
            if value is None or value != draft
            else "correct"
            if value == right
            else "wrong"
        )
        accepted[result] += 1
        trace[task.case_id] = {
            "outcome": result,
            "qwen_exact": value == right,
            "response_sha256": numeric[task.case_id].receipt,
        }
    probes: Counter[str] = Counter()
    for case_id in truth["probe_sources"].values():
        value = answers[case_id]
        probes[
            score_blind_probe(
                {"value": str(value) if value is not None else None},
                Fraction(truth["truth"][case_id]),
            )
        ] += 1
    checks = {
        "complete_receipts": counts["received"] == PROBLEMS,
        "minimum_correct_keys": accepted["correct"] >= DEV_MIN_KEYS,
        "zero_wrong_keys": accepted["wrong"] == 0,
        "zero_wrong_probe_accepts": probes["accept"] == 0,
        "minimum_explicit_probe_rejections": probes["reject"] >= MIN_REJECTS,
    }
    write(
        output,
        {
            "version": VERSION,
            "scope": "Development only",
            "accepted": dict(accepted),
            "probes": dict(probes),
            "checks": checks,
            "passed": all(checks.values()),
            "cases": trace,
            "counts": counts,
            "artifact_root": str(root),
        },
    )
    print({"checks": checks, "accepted": dict(accepted), "probes": dict(probes)}, flush=True)


def cascade_development(source: Path, root: Path, alternate: Path, rule: str, output: Path) -> None:
    tasks, _ = previous_public(source)
    rows = []
    for path, rule in ((root, BLIND_NUMERIC), (alternate, BLIND_AMPLITUDE)):
        contract = read(path / "protocol.json")
        if (
            contract["source_sha256"] != digest_file(source / "protocol.json")
            or contract["rule"] != rule
        ):
            raise ValueError("Candidate-blind source or method changed")
        rows.append(
            observed_wave(
                path, "qwen-blind", 0, [blind_prompt(t, rule) for t in tasks], 553892, execute=False
            )
        )
    if rule == BLIND_REVERSE:
        rows.reverse()
    (first, first_counts), (second, second_counts) = rows
    selected = {
        case: reply if scalar(reply) is not None else second[case] for case, reply in first.items()
    }
    counts = {
        "scheduled": PROBLEMS,
        "received": min(first_counts["received"], second_counts["received"]),
        "fallback_attempts": sum(scalar(reply) is None for reply in first.values()),
        "fallback_filled": sum(
            scalar(reply) is None and scalar(second[case]) is not None
            for case, reply in first.items()
        ),
    }
    score_development(source, root, tasks, selected, counts, output)


def gemma_development(source: Path, root: Path, *, execute: bool, output: Path) -> None:
    tasks, probes = previous_public(source)
    protocol = source / "protocol.json"
    qwen_requests = source / "qwen-first-requests.json"
    expected = {
        "version": VERSION,
        "rule": GEMMA_CHECK,
        "source_sha256": digest_file(protocol),
        "qwen_requests_sha256": digest_file(qwen_requests),
        "development_minimum": DEV_MIN_KEYS,
    }
    if execute:
        root.mkdir(mode=0o700)
        write(root / "protocol.json", expected)
    elif read(root / "protocol.json") != expected:
        raise ValueError("Development Gemma and Qwen sources changed")
    alternate, counts = observed_wave(
        root, "gemma-amplitude", 1, [amplitude_prompt(t) for t in tasks], 190037, execute=execute
    )
    if execute:
        return
    refs_path = source / "offline-audit/references.json"
    if digest_file(refs_path) != read(protocol)["reference_sha256"]:
        raise ValueError("Exact development references changed")
    refs = read(refs_path)
    qwen_checks = {
        task.case_id: Reply(*observation(source / "qwen-first", 0, task))
        for task in [PublicTask(**row) for row in read(qwen_requests)]
    }
    if set(qwen_checks) != {task.case_id for task in [*tasks, *probes]}:
        raise ValueError("The archived Qwen checks do not cover the same cases")
    accepted: Counter[str] = Counter()
    details = {}
    repeat_wrong = 0
    for task in tasks:
        key = task.case_id
        candidate = scalar(Reply(*observation(source / "gemma-draft", 1, task)))
        independent = scalar(alternate[key])
        truth = Fraction(refs["truth"][key])
        qwen = verdict(qwen_checks[key].text)
        repeat_wrong += int(candidate is not None and independent == candidate != truth)
        disposition = "abstain"
        if candidate is not None and independent == candidate and qwen == "accept":
            disposition = "correct" if candidate == truth else "wrong"
        accepted[disposition] += 1
        details[key] = {
            "original_correct": candidate == truth,
            "fock_exact": independent == truth,
            "repeated_wrong": candidate is not None and independent == candidate != truth,
            "outcome": disposition,
            "fock_receipt": alternate[key].receipt,
        }
    sign_probes: Counter[str] = Counter()
    for probe, case_id in refs["probe_sources"].items():
        sign_probes[
            score_gemma_probe(
                verdict(qwen_checks[probe].text),
                scalar(alternate[case_id]),
                Fraction(refs["truth"][case_id]),
            )
        ] += 1
    checks = {
        "complete_receipts": counts["received"] == PROBLEMS
        and all(r.receipt for r in qwen_checks.values()),
        "minimum_correct_keys": accepted["correct"] >= DEV_MIN_KEYS,
        "zero_wrong_keys": accepted["wrong"] == 0,
        "zero_wrong_probe_accepts": sign_probes["accept"] == 0,
        "minimum_explicit_probe_rejections": sign_probes["reject"] >= MIN_REJECTS,
    }
    write(
        output,
        {
            "version": VERSION,
            "rule": GEMMA_CHECK,
            "scope": "Development only",
            "counts": counts,
            "accepted": dict(accepted),
            "probes": dict(sign_probes),
            "repeated_wrong_gemma_answers": repeat_wrong,
            "checks": checks,
            "cases": details,
            "passed": all(checks.values()),
            "artifact_root": str(root),
        },
    )
    print({"checks": checks, "accepted": dict(accepted), "probes": dict(sign_probes)}, flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "action",
        choices=(
            "prepare",
            "collect",
            "audit",
            "blind-dev",
            "blind-audit",
            "cascade-audit",
            "gemma-dev",
            "gemma-audit",
        ),
    )
    parser.add_argument("root", type=Path)
    parser.add_argument("--rule", choices=RULES, default=CONJUNCTIVE)
    parser.add_argument("--result", type=Path)
    parser.add_argument("--alternate", type=Path)
    parser.add_argument(
        "--source", type=Path, default=Path("artifacts/rlaif-fermionic-iterative-v1")
    )
    args = parser.parse_args()
    if args.action == "prepare":
        prepare(args.root, args.rule)
    elif args.action == "collect":
        replay(args.root, execute=True)
    elif args.action in ("blind-dev", "blind-audit"):
        if args.action == "blind-audit" and args.result is None:
            parser.error("blind-audit needs a result path")
        blind_development(
            args.source,
            args.root,
            args.rule if args.rule in BLIND_METHODS else BLIND_NUMERIC,
            execute=args.action == "blind-dev",
            output=args.result or Path("unused"),
        )
    elif args.action == "cascade-audit":
        if args.result is None or args.alternate is None:
            parser.error("cascade-audit requires --result and --alternate")
        rule = args.rule if args.rule in CASCADE_RULES else BLIND_CASCADE
        cascade_development(args.source, args.root, args.alternate, rule, args.result)
    elif args.action in ("gemma-dev", "gemma-audit"):
        if args.action == "gemma-audit" and args.result is None:
            parser.error("gemma-audit needs a result path")
        gemma_development(
            args.source,
            args.root,
            execute=args.action == "gemma-dev",
            output=args.result or Path("unused"),
        )
    else:
        if args.result is None:
            parser.error("audit requires a result path")
        audit(args.root, args.result)


if __name__ == "__main__":
    main()
