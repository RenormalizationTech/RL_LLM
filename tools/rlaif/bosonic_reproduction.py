"""Qualify independent AI answer keys on the frozen RLVR normal-ordering schedule."""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from typing import Any, Literal, cast

from cmt_rl.judge_contracts import sha256
from cmt_verifier.contracts import OperatorPolynomial
from cmt_verifier.operator_contracts import OperatorProblem
from cmt_verifier.operators import operator_final, operator_reference
from cmt_verifier.rational import RAW_BYTES, CandidateInvalid, parse_completion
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
from tools.student_rl14b.contracts import digest

SOURCE = REPO / "artifacts/student14b-rlvr16/rank-cpu.PVkAbjIQ/frozen"
SOURCE_SHA = "cfc9137c2295aef43d55f784ac93853a2180694b53f3ec5c02a17fa86fb28e01"
VERSION = "rlvr-bosonic-ai-key-reproduction-v1"
MODEL_INDEX = {"gemma": 1, "qwen": 0}
PILOT = 16
RETRY_CONSENSUS = {
    "version": VERSION,
    "criterion": "Exactly one canonical answer appears in both models' independent responses.",
    "inputs": "Use both original and swapped-method answers only for unresolved cases.",
    "missing_receipt": "An incomplete retry cannot release that case.",
    "audit": "Check agreement against the original exact reference only after consensus.",
}
METHODS = {
    "gemma": (
        "Solve independently by applying a adag = adag a + 1 to adjacent inversions. "
        "Keep all contraction terms, then combine like monomials using the exact input weights."
    ),
    "qwen": (
        "Solve independently by enumerating disjoint contractions. An allowed contraction pairs "
        "one a with one adag originally to its right. Count each matching of such positions once, "
        "including the empty matching. Leftover operators give the powers of adag and a. All "
        "bosonic contraction factors are +1. Multiply by each word's exact weight, sum both words "
        "and combine identical monomials."
    ),
}


def source_packets() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    path = SOURCE / "protocol.json"
    if digest_file(path) != SOURCE_SHA:
        raise ValueError("Historical RLVR protocol changed")
    spec: dict[str, Any] = read(path)
    train = SOURCE / "train-public.json"
    selected = SOURCE / "selection.json"
    if (
        digest_file(train) != spec["packets_sha256"]["train"]
        or digest_file(selected) != spec["selection_sha256"]
    ):
        raise ValueError("Historical RLVR public inventory changed")
    packets = read(train)
    schedule = read(selected)
    ids = {row["example_id"] for batch in schedule["train"] for row in batch}
    if (
        len(ids) != 96
        or ids != set(packets)
        or len(schedule["train"]) != 120
        or ids & {row["example_id"] for row in schedule["holdout"]}
        or any(
            row["example_id"] != key or row["predicate"] != "normal_ordinary"
            for key, row in packets.items()
        )
    ):
        raise ValueError("Expected the original 96-problem rank-study training pool")
    return spec, packets, schedule


def teacher_task(key: str, prompt: str, teacher: str) -> PublicTask:
    return PublicTask(
        key,
        f"{prompt}\n\n{METHODS[teacher]} "
        "Return the single requested final block. Omit any visible derivation.",
    )


def prepare(root: Path) -> None:
    spec, packets, _ = source_packets()
    order = sorted(packets, key=lambda key: (digest([VERSION, "pilot-order", key]), key))
    root.mkdir(mode=0o700)
    binds = {}
    for name, ids in (("pilot", order[:PILOT]), ("remaining", order[PILOT:])):
        folder = root / name
        folder.mkdir(mode=0o700)
        for role in MODEL_INDEX:
            requests = folder / f"{role}-requests.json"
            write(
                requests,
                [asdict(teacher_task(key, packets[key]["public_prompt"], role)) for key in ids],
            )
            binds[f"{name}/{requests.name}"] = digest_file(requests)
    write(
        root / "protocol.json",
        {
            "version": VERSION,
            "original_rlvr_protocol_sha256": SOURCE_SHA,
            "original_train_packets_sha256": spec["packets_sha256"]["train"],
            "reserved_holdout_packets_sha256": spec["packets_sha256"]["holdout"],
            "request_files_sha256": binds,
            "models": dict(zip(MODEL_NAMES, MODEL_DIGESTS, strict=True)),
            "profiles": dict(zip(MODEL_NAMES, ("low", False), strict=True)),
            "options": OPTIONS,
            "pilot_ids": order[:PILOT],
            "remaining_ids": order[PILOT:],
            "admission": "Require independently agreeing canonical answers and offline audit.",
        },
    )
    print(
        f"Froze {PILOT} teacher calibration problems "
        f"and {len(order) - PILOT} remaining RLVR training problems."
    )


def tasks(root: Path, phase: str, teacher: str) -> list[PublicTask]:
    config = read(root / "protocol.json")
    request = root / phase / f"{teacher}-requests.json"
    if (
        config["version"] != VERSION
        or config["original_rlvr_protocol_sha256"] != SOURCE_SHA
        or config["options"] != OPTIONS
        or digest_file(request) != config["request_files_sha256"][f"{phase}/{request.name}"]
    ):
        raise ValueError("Teacher requests changed after freezing")
    rows = [PublicTask(**row) for row in read(request)]
    if [row.case_id for row in rows] != config[f"{phase}_ids"]:
        raise ValueError("Teacher case order changed")
    return rows


def collect(root: Path, phase: str, teacher: str) -> None:
    prompts = tasks(root, phase, teacher)
    teacher_session(MODEL_INDEX[teacher], prompts, root / phase / teacher)


def normal_output(text: str | None) -> OperatorPolynomial | None:
    if text is None:
        return None
    return normal_bytes(text.encode())


def normal_bytes(raw: bytes, truncated: bool = False) -> OperatorPolynomial | None:
    if len(raw) > RAW_BYTES or truncated:
        return None
    try:
        return cast(
            OperatorPolynomial,
            parse_completion(raw, False, kind="operator_polynomial", max_eta=0),
        )
    except CandidateInvalid:
        return None


def source_reference(prompt: str) -> OperatorPolynomial:
    lines = prompt.splitlines()
    if len(lines) < 3:
        raise ValueError("Malformed RLVR public problem")
    problem = OperatorProblem.model_validate_json(lines[1])
    if problem.task != "normal_order":
        raise ValueError("Expected a normal-order polynomial")
    return operator_reference(problem).terms


def audit(root: Path, phase: str) -> None:
    _, packets, _ = source_packets()
    responses = {
        role: {
            row.case_id: observation(root / phase / role, index, row)
            for row in tasks(root, phase, role)
        }
        for role, index in MODEL_INDEX.items()
    }
    counts: dict[str, Counter[str]] = {role: Counter() for role in MODEL_INDEX}
    admitted = {}
    rows = {}
    outcomes: Counter[str] = Counter()
    for key in responses["gemma"]:
        exact = source_reference(packets[key]["public_prompt"])
        parsed = {}
        receipts = {}
        for role in MODEL_INDEX:
            text, receipt = responses[role][key]
            answer = normal_output(text)
            parsed[role] = answer
            receipts[role] = receipt
            counts[role]["received"] += receipt is not None
            counts[role]["parseable"] += answer is not None
            counts[role]["correct"] += answer == exact
        left, right = parsed.values()
        if left is None or right is None:
            decision = "unavailable"
        elif left != right:
            decision = "disagreement"
        elif left != exact:
            decision = "agreed_wrong"
        else:
            decision = "agreed_correct"
            admitted[key] = {"answer": operator_final(left), "teacher_receipts": receipts}
        outcomes[decision] += 1
        rows[key] = {"decision": decision, "receipts": receipts}
    size = len(rows)
    complete = all(role["received"] == size for role in counts.values())
    passed = complete and outcomes["agreed_correct"] == size
    folder = root / phase
    output = folder / "teacher-keys.json"
    if passed:
        write(output, admitted)
    report = {
        "phase": phase,
        "size": size,
        "version": VERSION,
        "complete": complete,
        "passed": passed,
        "protocol_sha256": digest_file(root / "protocol.json"),
        "outcomes": dict(outcomes),
        "solvers": {role: dict(counts[role]) for role in counts},
        "key_file_sha256": digest_file(output) if passed else None,
        "rows": rows,
    }
    write(folder / "audit.json", report)
    print(
        {k: report[k] for k in ("phase", "size", "complete", "passed", "outcomes", "solvers")},
        flush=True,
    )


def prepare_retry(root: Path, phase: str) -> None:
    _, packets, _ = source_packets()
    folder = root / phase
    initial = read(folder / "audit.json")
    if (
        initial["passed"] is True
        or initial["complete"] is not True
        or initial["outcomes"].get("agreed_wrong", 0)
        or initial["protocol_sha256"] != digest_file(root / "protocol.json")
    ):
        raise ValueError("Only complete phases with unresolved model disagreements can retry")
    pending = [key for key, row in initial["rows"].items() if row["decision"] != "agreed_correct"]
    if not pending or any(
        initial["rows"][key]["decision"] not in ("unavailable", "disagreement") for key in pending
    ):
        raise ValueError("Unexpected first-pass teacher decision")
    retry = folder / "retry"
    retry.mkdir(mode=0o700)
    for role in MODEL_INDEX:
        other = "qwen" if role == "gemma" else "gemma"
        write(
            retry / f"{role}-requests.json",
            [asdict(teacher_task(key, packets[key]["public_prompt"], other)) for key in pending],
        )
    write(
        retry / "protocol.json",
        {
            "version": VERSION,
            "initial_audit_sha256": digest_file(folder / "audit.json"),
            "retry_ids": pending,
            "requests": {
                role: digest_file(retry / f"{role}-requests.json") for role in MODEL_INDEX
            },
        },
    )


def retry_tasks(root: Path, phase: str, teacher: str) -> list[PublicTask]:
    folder = root / phase
    retry = folder / "retry"
    config = read(retry / "protocol.json")
    path = retry / f"{teacher}-requests.json"
    if (
        config["version"] != VERSION
        or config["initial_audit_sha256"] != digest_file(folder / "audit.json")
        or config["requests"][teacher] != digest_file(path)
    ):
        raise ValueError("Frozen retry request changed")
    rows = [PublicTask(**row) for row in read(path)]
    if [row.case_id for row in rows] != config["retry_ids"]:
        raise ValueError("Frozen retry case order changed")
    return rows


def audit_retry(root: Path, phase: str) -> None:
    _, packets, _ = source_packets()
    folder = root / phase
    initial = read(folder / "audit.json")
    retry = folder / "retry"
    retry_policy = root / "retry-consensus-policy.json"
    if read(retry_policy) != RETRY_CONSENSUS:
        raise ValueError("The blind retry-consensus rule changed")
    initial_rows = {role: {r.case_id: r for r in tasks(root, phase, role)} for role in MODEL_INDEX}
    retry_rows = {
        role: {r.case_id: r for r in retry_tasks(root, phase, role)} for role in MODEL_INDEX
    }
    merged = {}
    outcomes: Counter[str] = Counter()
    for key in initial["rows"]:
        from_retry = key in retry_rows["gemma"]
        candidates: dict[str, dict[str, str]] = {}
        complete = True
        for role, index in MODEL_INDEX.items():
            text, receipt = observation(folder / role, index, initial_rows[role][key])
            if receipt != initial["rows"][key]["receipts"][role]:
                raise ValueError("First-pass receipt changed during recheck")
            observations = [(text, receipt)]
            if from_retry:
                observations.append(observation(retry / role, index, retry_rows[role][key]))
            proposed: dict[str, str] = {}
            for observed, reported in observations:
                complete = complete and reported is not None
                parsed = normal_output(observed)
                if parsed is not None and reported is not None:
                    proposed.setdefault(operator_final(parsed), reported)
            candidates[role] = proposed
        shared = candidates["gemma"].keys() & candidates["qwen"].keys()
        if not complete or any(not values for values in candidates.values()):
            decision = "unavailable"
        elif not shared:
            decision = "disagreement"
        elif len(shared) > 1:
            decision = "ambiguous"
        else:
            (answer,) = shared
            exact = operator_final(source_reference(packets[key]["public_prompt"]))
            decision = "agreed_correct" if answer == exact else "agreed_wrong"
            if decision == "agreed_correct":
                receipts = {role: values[answer] for role, values in candidates.items()}
                merged[key] = {"answer": answer, "teacher_receipts": receipts}
        outcomes[decision] += 1
    approved = len(merged) == initial["size"]
    path = folder / "teacher-keys.json"
    if approved:
        write(path, merged)
    report = {
        "phase": phase,
        "version": VERSION,
        "size": initial["size"],
        "passed": approved,
        "protocol_sha256": digest_file(root / "protocol.json"),
        "initial_audit_sha256": digest_file(folder / "audit.json"),
        "retry_protocol_sha256": digest_file(retry / "protocol.json"),
        "retry_consensus_policy_sha256": digest_file(retry_policy),
        "retry_count": len(retry_rows["gemma"]),
        "outcomes": dict(outcomes),
        "key_file_sha256": digest_file(path) if approved else None,
    }
    write(retry / "audit.json", report)
    print(report, flush=True)


def replay_archived(
    keys: dict[str, OperatorPolynomial], *, rank: Literal[8, 32] = 8
) -> dict[str, Any]:
    """Replay only historical training draws and compare the original per-slot receipts."""
    _, packets, selection = source_packets()
    if not keys or not keys.keys() <= packets.keys():
        raise ValueError("Archived replay requires frozen training case keys")
    source = SOURCE / f"train-r{rank}/a001"
    counts: Counter[str] = Counter()
    examples = []
    for index, group in enumerate(selection["train"]):
        folder = source / f"update-{index:03d}"
        batch = read(folder / "batch.json")
        receipt = read(folder / "originals.json")
        historical = read(folder / "complete_binary_rewards.json")
        if (
            batch["update"] != index
            or receipt["batch_sha256"] != digest_file(folder / "batch.json")
            or historical["batch_sha256"] != receipt["batch_sha256"]
            or historical["originals_sha256"] != digest_file(folder / "originals.json")
            or len(batch["slots"]) != 16
            or [row["problem_id"] for row in batch["slots"]]
            != [item["example_id"] for item in group for _ in range(4)]
        ):
            raise ValueError(f"Original rank-{rank} rollout archive changed")
        evidence = {
            slot: value
            for group_receipt in historical["groups"]
            for slot, value in zip(group_receipt["slot_ids"], group_receipt["values"], strict=True)
        }
        if len(evidence) != 16:
            raise ValueError("Incomplete archived reward vector")
        for row, emitted in zip(batch["slots"], receipt["slots"], strict=True):
            case_id = row["problem_id"]
            if case_id not in keys:
                continue
            if (
                emitted["slot_id"] != row["slot_id"]
                or emitted["generated_ids"] != row["completion_ids"]
                or emitted["truncated"] != row["truncated"]
            ):
                raise ValueError("Original token identity changed")
            raw_path = folder / emitted["raw_file"]
            raw = raw_path.read_bytes()
            graded_path = folder / f"reward-{row['slot_id']}.json"
            if (
                sha256(raw) != emitted["raw_sha256"]
                or digest_file(graded_path) != historical["receipts_sha256"][row["slot_id"]]
            ):
                raise ValueError("Original raw or reward receipt hash changed")
            graded = read(graded_path)
            expected = evidence[row["slot_id"]]
            if graded["state"] != "ready" or graded["score"] != expected or expected not in (0, 1):
                raise ValueError("Original verifier reward is not ready and binary")
            parsed = normal_bytes(raw, row["truncated"])
            binary = float(parsed == keys[case_id])
            counts["checked"] += 1
            counts["historical_positive"] += int(expected == 1)
            counts["replay_positive"] += int(binary == 1)
            if binary != expected:
                counts["mismatches"] += 1
                examples.append(
                    {
                        "update_zero_based": index,
                        "case_id": case_id,
                        "sample": row["sample"],
                        "historical": expected,
                        "replay": binary,
                    }
                )
    if counts["checked"] != len(keys) * 20:
        raise ValueError("Expected four draws per problem across each of five epochs")
    return {
        "scope": f"Archived 120-update rank-{rank} training draws only",
        "keys": len(keys),
        "checked": counts["checked"],
        "historical_positive": counts["historical_positive"],
        "replay_positive": counts["replay_positive"],
        "mismatches": counts["mismatches"],
        "passed": not counts["mismatches"],
        "mismatch_rows": examples,
    }


def release(root: Path) -> None:
    merged: dict[str, Any] = {}
    audits = {}
    for phase in ("pilot", "remaining"):
        folder = root / phase
        audit = folder / "audit.json"
        report = read(audit)
        if report["passed"] is not True:
            audit = folder / "retry/audit.json"
            report = read(audit)
            if (
                report["initial_audit_sha256"] != digest_file(folder / "audit.json")
                or report["retry_protocol_sha256"] != digest_file(folder / "retry/protocol.json")
                or report["retry_consensus_policy_sha256"]
                != digest_file(root / "retry-consensus-policy.json")
            ):
                raise ValueError("The sole AI-only retry evidence changed")
        if (
            report["passed"] is not True
            or report["protocol_sha256"] != digest_file(root / "protocol.json")
            or report["key_file_sha256"] != digest_file(folder / "teacher-keys.json")
        ):
            raise ValueError("A teacher-key phase failed or changed")
        keys = read(folder / "teacher-keys.json")
        if len(keys) != report["size"] or merged.keys() & keys.keys():
            raise ValueError("Teacher release duplicated or omitted keys")
        merged.update(keys)
        audits[phase] = digest_file(audit)
    _, packets, _ = source_packets()
    if merged.keys() != packets.keys():
        raise ValueError("An exact matched reproduction needs 96 AI answer keys")
    parsed = {}
    for key, row in merged.items():
        polynomial = normal_output(row["answer"])
        if polynomial is None:
            raise ValueError("Invalid released polynomial")
        parsed[key] = polynomial
    replay = replay_archived(parsed)
    replay_path = root / "reward-parity.json"
    write(replay_path, replay)
    if replay["passed"] is not True:
        raise ValueError("Historical per-draw reward parity failed")
    key_path = root / "teacher-keys.json"
    write(key_path, merged)
    write(
        root / "release.json",
        {
            "version": VERSION,
            "protocol_sha256": digest_file(root / "protocol.json"),
            "source_protocol_sha256": SOURCE_SHA,
            "phase_audit_sha256": audits,
            "teacher_keys_sha256": digest_file(key_path),
            "reward_parity_sha256": digest_file(replay_path),
            "key_count": len(merged),
            "archived_draw_count": replay["checked"],
            "passed": True,
        },
    )
    print({"keys": len(merged), "archived_draws": replay["checked"], "mismatches": 0}, flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "action",
        choices=(
            "prepare",
            "collect",
            "audit",
            "prepare-retry",
            "collect-retry",
            "audit-retry",
            "release",
        ),
    )
    parser.add_argument("root", type=Path)
    parser.add_argument("--phase", choices=("pilot", "remaining"), default="pilot")
    parser.add_argument("--teacher", choices=MODEL_INDEX)
    args = parser.parse_args()
    if args.action == "prepare":
        prepare(args.root)
    elif args.action == "audit":
        audit(args.root, args.phase)
    elif args.action == "prepare-retry":
        prepare_retry(args.root, args.phase)
    elif args.action == "audit-retry":
        audit_retry(args.root, args.phase)
    elif args.action == "release":
        release(args.root)
    else:
        if args.teacher is None:
            parser.error("collect requires --teacher")
        if args.action == "collect":
            collect(args.root, args.phase, args.teacher)
        else:
            prompts = retry_tasks(args.root, args.phase, args.teacher)
            teacher_session(
                MODEL_INDEX[args.teacher], prompts, args.root / args.phase / "retry" / args.teacher
            )


if __name__ == "__main__":
    main()
