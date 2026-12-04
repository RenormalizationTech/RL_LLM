"""Compose matched RLVR answer keys from independent teacher normal forms."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import asdict
from fractions import Fraction
from pathlib import Path
from typing import Any

from cmt_verifier.contracts import OperatorPolynomial, OperatorTerm
from cmt_verifier.operator_contracts import OperatorProblem, WeightedWord, Word
from cmt_verifier.operators import operator_final, operator_reference
from cmt_verifier.p1_contracts import exact
from tools.rlaif import bosonic_reproduction as campaign
from tools.rlaif.answer_key_campaign import (
    PublicTask,
    digest_file,
    observation,
    read,
    teacher_session,
    write,
)
from tools.student_rl14b.contracts import digest

RULE = "distinct-bosonic-word-independent-keys-v1"
METHODS = {
    "gemma": (
        "For adjacent a adag, expand into the swapped word plus the word with that pair "
        "deleted. Repeat and collect like monomials."
    ),
    "qwen": (
        "Enumerate all disjoint matchings of a with adag strictly to its right in the original "
        "word, including the empty matching. Each matching contributes the normal-ordered "
        "monomial of its unpaired operators with weight +1. Group equal monomials."
    ),
}


def problem(prompt: str) -> OperatorProblem:
    return OperatorProblem.model_validate_json(prompt.splitlines()[1])


def word_id(word: Word) -> str:
    return digest([RULE, list(word)])


def inventories() -> tuple[dict[str, Any], dict[str, OperatorProblem], dict[str, Word]]:
    spec, packets, _ = campaign.source_packets()
    problems = {key: problem(row["public_prompt"]) for key, row in packets.items()}
    words = {word_id(term.word): term.word for p in problems.values() for term in p.input_terms}
    if len(words) != 27:
        raise ValueError("The original schedule should use exactly 27 unit words")
    return spec, problems, words


def task(word: Word, role: str) -> PublicTask:
    expression = " ".join(word) or "identity (empty word)"
    message = (
        f"Normal-order this single unit-weight bosonic word: {expression}. "
        "The only rule is a adag = adag a + 1. Preserve the written order before rewriting. "
        f"{METHODS[role]} "
        "In the result a term (adag)**p * a**q has integer powers p and q. "
        "Return only one <final> block containing a valid JSON object with keys kind and terms. "
        'Set kind to "operator_polynomial". Every entry in terms has eta_power=0, '
        "integer p and q, and coefficient as a string for the exact integer or fraction. "
        "Include every nonzero term, including the identity if it occurs. No repeated monomials. "
        "Close with </final>."
    )
    return PublicTask(word_id(word), message)


def prepare(root: Path) -> None:
    spec, problems, words = inventories()
    order = sorted(problems, key=lambda key: (digest([campaign.VERSION, "pilot-order", key]), key))
    root.mkdir(mode=0o700)
    folder = root / "words"
    folder.mkdir(mode=0o700)
    for role in campaign.MODEL_INDEX:
        requests = [asdict(task(word, role)) for word in words.values()]
        write(folder / f"{role}-requests.json", requests)
    write(
        root / "protocol.json",
        {
            "version": campaign.VERSION,
            "teacher_policy": RULE,
            "original_rlvr_protocol_sha256": campaign.SOURCE_SHA,
            "original_train_packets_sha256": spec["packets_sha256"]["train"],
            "reserved_holdout_packets_sha256": spec["packets_sha256"]["holdout"],
            "pilot_ids": order[: campaign.PILOT],
            "remaining_ids": order[campaign.PILOT :],
            "word_count": len(words),
            "word_order": list(words),
            "requests": {
                role: digest_file(folder / f"{role}-requests.json") for role in campaign.MODEL_INDEX
            },
            "assembly": "Exact linear combination of unit-weight AI-derived normal forms.",
            "retry": "One independent swapped-method response per model on disagreements.",
            "admission": (
                "Require one shared canonical result for every word and exact verification offline."
            ),
        },
    )
    print(f"Froze {len(words)} distinct input words from {len(problems)} original RLVR cases.")


def inputs(root: Path, role: str, *, retry: bool) -> list[PublicTask]:
    config = read(root / "protocol.json")
    words = root / "words"
    if (
        config["version"] != campaign.VERSION
        or config["teacher_policy"] != RULE
        or config["original_rlvr_protocol_sha256"] != campaign.SOURCE_SHA
    ):
        raise ValueError("Incorrect word-qualification campaign")
    if retry:
        words /= "retry"
        config = read(words / "protocol.json")
        if config["initial_report_sha256"] != digest_file(root / "words/audit.json"):
            raise ValueError("Word retry evidence changed")
    path = words / f"{role}-requests.json"
    if digest_file(path) != config["requests"][role]:
        raise ValueError("Frozen word request changed")
    rows = [PublicTask(**row) for row in read(path)]
    if [row.case_id for row in rows] != config["word_order"]:
        raise ValueError("Frozen word order changed")
    return rows


def compose(p: OperatorProblem, answers: dict[str, OperatorPolynomial]) -> OperatorPolynomial:
    combined: dict[tuple[int, int, int], Fraction] = defaultdict(Fraction)
    for term in p.input_terms:
        for produced in answers[word_id(term.word)]:
            combined[produced.key] += (
                term.coefficient.as_fraction() * produced.coefficient.as_fraction()
            )
    return tuple(
        OperatorTerm(eta_power=eta, p=i, q=j, coefficient=exact(value))
        for (eta, i, j), value in sorted(combined.items())
        if value
    )


def audit(root: Path, *, retry: bool) -> None:
    _, problems, words = inventories()
    config = read(root / "protocol.json")
    dependence = Counter(
        key for p in problems.values() for key in {word_id(term.word) for term in p.input_terms}
    )
    ordered = [*config["pilot_ids"], *config["remaining_ids"]]
    if len(ordered) != len(problems) or set(ordered) != problems.keys():
        raise ValueError("Word-composed keys must cover all 96 scheduled cases")
    folder = root / "words"
    rows = {
        role: {t.case_id: t for t in inputs(root, role, retry=False)}
        for role in campaign.MODEL_INDEX
    }
    added = (
        {
            role: {t.case_id: t for t in inputs(root, role, retry=True)}
            for role in campaign.MODEL_INDEX
        }
        if retry
        else {role: {} for role in campaign.MODEL_INDEX}
    )
    answers: dict[str, OperatorPolynomial] = {}
    receipts: dict[str, dict[str, str]] = {}
    summary: Counter[str] = Counter()
    record = {}
    for key, word in words.items():
        opinions: dict[str, dict[str, str]] = {}
        complete = True
        for role, index in campaign.MODEL_INDEX.items():
            stages = [observation(folder / role, index, rows[role][key])]
            if key in added[role]:
                stages.append(observation(folder / "retry" / role, index, added[role][key]))
            found: dict[str, str] = {}
            for text, receipt in stages:
                complete = complete and receipt is not None
                polynomial = campaign.normal_output(text)
                if polynomial is not None and receipt is not None:
                    found.setdefault(operator_final(polynomial), receipt)
            opinions[role] = found
        shared = opinions["gemma"].keys() & opinions["qwen"].keys()
        if not complete or any(not guesses for guesses in opinions.values()):
            result = "unavailable"
        elif len(shared) == 0:
            result = "disagreement"
        elif len(shared) > 1:
            result = "ambiguous"
        else:
            (answer,) = shared
            unit = OperatorProblem(
                problem_id=key,
                task="normal_order",
                input_terms=(WeightedWord(coefficient=exact(Fraction(1)), word=word),),
            )
            exact_answer = operator_reference(unit).terms
            result = "agreed_correct" if answer == operator_final(exact_answer) else "agreed_wrong"
            if result == "agreed_correct":
                parsed = campaign.normal_output(answer)
                assert parsed is not None
                answers[key] = parsed
                receipts[key] = {role: guesses[answer] for role, guesses in opinions.items()}
        summary[result] += 1
        record[key] = {
            "decision": result,
            "complete": complete,
            "dependent_training_cases": dependence[key],
            "distinct_parsed_answers": {role: len(guesses) for role, guesses in opinions.items()},
            "qwen_verified_instead_of_solved": False,
        }
    status = len(answers) == len(words)
    report_path = folder / ("retry/audit.json" if retry else "audit.json")
    write(report_path, {"passed": status, "counts": dict(summary), "rows": record})
    print({"words": len(words), "passed": status, "outcomes": dict(summary)}, flush=True)
    if not status:
        return
    write(
        folder / "qualified.json",
        {
            key: {"answer": operator_final(value), "receipts": receipts[key]}
            for key, value in answers.items()
        },
    )
    for phase in ("pilot", "remaining"):
        dest = root / phase
        dest.mkdir(mode=0o700)
        phase_rows = {}
        phase_keys = {}
        for key in config[f"{phase}_ids"]:
            p = problems[key]
            value = compose(p, answers)
            if value != operator_reference(p).terms:
                raise ArithmeticError("Composed AI key disagrees with the full offline reference")
            evidence = {
                role: digest(
                    [
                        RULE,
                        role,
                        p.digest(),
                        [receipts[word_id(t.word)][role] for t in p.input_terms],
                    ]
                )
                for role in campaign.MODEL_INDEX
            }
            phase_rows[key] = {"decision": "agreed_correct", "receipts": evidence}
            phase_keys[key] = {"answer": operator_final(value), "teacher_receipts": evidence}
        path = dest / "teacher-keys.json"
        write(path, phase_keys)
        write(
            dest / "audit.json",
            {
                "phase": phase,
                "version": campaign.VERSION,
                "size": len(phase_rows),
                "passed": True,
                "complete": True,
                "protocol_sha256": digest_file(root / "protocol.json"),
                "key_file_sha256": digest_file(path),
                "rows": phase_rows,
                "word_audit_sha256": digest_file(report_path),
                "qualified_words_sha256": digest_file(folder / "qualified.json"),
            },
        )
    campaign.release(root)


def prepare_retry(root: Path) -> None:
    initial = root / "words/audit.json"
    report = read(initial)
    if (
        report["passed"]
        or report["counts"].get("agreed_wrong")
        or not all(row["complete"] for row in report["rows"].values())
    ):
        raise ValueError("Retry requires complete responses without an agreed wrong key")
    pending = [key for key, row in report["rows"].items() if row["decision"] != "agreed_correct"]
    _, _, words = inventories()
    folder = root / "words/retry"
    folder.mkdir(mode=0o700)
    for role, opposite in (("gemma", "qwen"), ("qwen", "gemma")):
        write(
            folder / f"{role}-requests.json",
            [asdict(task(words[key], opposite)) for key in pending],
        )
    write(
        folder / "protocol.json",
        {
            "initial_report_sha256": digest_file(initial),
            "word_order": pending,
            "requests": {
                role: digest_file(folder / f"{role}-requests.json") for role in campaign.MODEL_INDEX
            },
        },
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "collect", "audit", "prepare-retry"))
    parser.add_argument("root", type=Path)
    parser.add_argument("--teacher", choices=campaign.MODEL_INDEX)
    parser.add_argument("--retry", action="store_true")
    args = parser.parse_args()
    if args.action == "prepare":
        prepare(args.root)
    elif args.action == "prepare-retry":
        prepare_retry(args.root)
    elif args.action == "audit":
        audit(args.root, retry=args.retry)
    else:
        if args.teacher is None:
            parser.error("collect requires --teacher")
        folder = args.root / ("words/retry" if args.retry else "words")
        teacher_session(
            campaign.MODEL_INDEX[args.teacher],
            inputs(args.root, args.teacher, retry=args.retry),
            folder / args.teacher,
        )


if __name__ == "__main__":
    main()
