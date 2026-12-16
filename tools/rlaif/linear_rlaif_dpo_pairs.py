"""Pair real student errors with public proposals for blind numerical preference labeling."""

from __future__ import annotations

import argparse
import re
from fractions import Fraction
from pathlib import Path

from tools.rlaif import bosonic_reproduction_student as evidence
from tools.rlaif import linear_rlaif as linear
from tools.rlaif.totto_screen import capture_rows
from tools.student_rl14b.contracts import digest, file_sha

VERSION = "linear-located-preferences-v1"
GATES = {
    "availability": 0.98,
    "pair_accuracy": 0.95,
    "min_screen_pairs": 16,
    "min_training_pairs": 96,
}


def proposal_from_public_row(prompt: str) -> str:
    """Propose a repair from one equation, without validating the other three equations."""
    source = re.search(r"proposed answer (\[[^\]]+\]).+Only x([1-4]) is wrong", prompt)
    if source is None:
        raise ValueError("Expected the public located-coordinate repair format")
    vector = linear.parse_vector(source[1])
    if vector is None:
        raise ValueError("Invalid public draft vector")
    col = int(source[2]) - 1
    for line in prompt.rsplit("\n\n", 1)[1].splitlines():
        lhs, rhs = line.replace(" ", "").split("=", 1)
        coeffs = [0] * 4
        for match in re.finditer(r"([+-]?)(\d*)x([1-4])", lhs):
            coeffs[int(match[3]) - 1] = (-1 if match[1] == "-" else 1) * int(match[2] or "1")
        if coeffs[col] == 0:
            continue
        side = sum(
            a * value for i, (a, value) in enumerate(zip(coeffs, vector, strict=True)) if i != col
        )
        repaired = list(vector)
        repaired[col] = (Fraction(rhs) - side) / coeffs[col]
        return linear.vector_text(repaired)
    raise ValueError("Target coordinate never occurs in the public equations")


def prepare(root: Path, split: str, public_path: Path) -> dict:
    public = evidence._read(public_path)
    manifest = evidence._read(root / "data-manifest.json")
    published = linear.data(root, f"student-{split}.json")
    check = {row["case_id"]: row for row in published}
    if len(public) != len({row["case_id"] for row in public}) or any(
        check.get(row["case_id"]) != row for row in public
    ):
        raise ValueError("Candidates must derive from pinned public data")
    if split == "train" and evidence._read(root / "dpo-screen-audit.json")["passed"] is not True:
        raise ValueError("Must demonstrate usable development preferences before labeling train")
    captured = root / f"student-{split}"
    rows = capture_rows(captured, public, public_path)
    items = []
    pairs = []
    for case, row in zip(public, rows, strict=True):
        if case["case_id"] != row["case_id"]:
            raise ValueError("Student capture order changed")
        proposal = proposal_from_public_row(case["prompt"])
        candidates = []
        for draw in row["draws"]:
            if draw["truncated"]:
                continue
            parsed = linear.parse_vector(draw["candidate"])
            if parsed is not None and (text := linear.vector_text(parsed)) != proposal:
                candidates.append(text)
        if not candidates:
            continue
        parts = []
        for c in (proposal, candidates[0]):
            id_ = digest([VERSION, split, case["case_id"], c])
            parts.append(id_)
            items.append({"observation_id": id_, "prompt": case["prompt"], "candidate": c})
        pairs.append({"case_id": case["case_id"], "observation_ids": sorted(parts)})
    items.sort(key=lambda row: row["observation_id"])
    evidence._confirm(
        root / f"dpo-{split}-protocol.json",
        {
            "version": VERSION,
            "gates": GATES,
            "source_sha256": file_sha(Path(__file__)),
            "release_sha256": file_sha(root / "data-manifest.json"),
            "variant": manifest["variant"],
            "public_sha256": file_sha(public_path),
            "student_manifest_sha256": file_sha(captured / "manifest.json"),
            "cases": len(public),
            "candidate_pairs": len(pairs),
        },
    )
    evidence._confirm(root / f"dpo-{split}-inventory.json", pairs)
    evidence._confirm(root / f"dpo-{split}-requests.json", items)
    return {"candidate_pairs": len(pairs), "requests": len(items)}


def audit(root: Path, split: str, name: str) -> dict:
    protocol = evidence._read(root / f"dpo-{split}-protocol.json")
    if protocol["source_sha256"] != file_sha(Path(__file__)) or protocol[
        "release_sha256"
    ] != file_sha(root / "data-manifest.json"):
        raise ValueError("Preference protocol changed")
    source = root / f"dpo-{split}-requests.json"
    requests = evidence._read(source)
    capture = root / f"judge-dpo-{split}-{name}"
    kind, strategy = name.split("-", 1)
    manifest = evidence._read(capture / "manifest.json")
    if manifest["profile"] != linear.profile(kind, strategy):
        raise ValueError("Unexpected model profile for preference audit")
    if (
        split == "train"
        and manifest["profile"] != evidence._read(root / "dpo-screen-audit.json")["profile"]
    ):
        raise ValueError("Training must use the independently screened judge")
    rows = capture_rows(capture, requests, source)
    if [r["observation_id"] for r in rows] != [r["observation_id"] for r in requests]:
        raise ValueError("Judge verdict delivery order changed")
    verdicts = {row["observation_id"]: row["verdict"] for row in rows}
    texts = {row["observation_id"]: row for row in requests}
    selected = []
    inventory = evidence._read(root / f"dpo-{split}-inventory.json")
    for group in inventory:
        a, b = group["observation_ids"]
        if {verdicts[a], verdicts[b]} != {"pass", "fail"}:
            continue
        first, second = (a, b) if verdicts[a] == "pass" else (b, a)
        selected.append(
            {
                "case_id": group["case_id"],
                "prompt": texts[first]["prompt"],
                "chosen": texts[first]["candidate"],
                "rejected": texts[second]["candidate"],
            }
        )
    # Only the independent audit reads private exact solutions. It cannot change the released pairs.
    cases = {row["case_id"]: row for row in linear.data(root, f"key-{split}.json")}
    audited = sum(
        all(linear.rows_satisfied(cases[row["case_id"]], row["chosen"]))
        and not all(linear.rows_satisfied(cases[row["case_id"]], row["rejected"]))
        for row in selected
    )
    available = sum(r is not None for r in verdicts.values()) / max(1, len(rows))
    pair_accuracy = audited / max(1, len(selected))
    passed = (
        available >= GATES["availability"]
        and pair_accuracy >= GATES["pair_accuracy"]
        and len(selected) >= GATES[f"min_{'training' if split == 'train' else 'screen'}_pairs"]
    )
    report = {
        "passed": passed,
        "released_pairs": len(selected),
        "audited_correct": audited,
        "pair_accuracy": pair_accuracy,
        "availability": available,
        "profile_name": name,
        "profile": manifest["profile"],
        "judge_manifest_sha256": file_sha(capture / "manifest.json"),
    }
    if passed and split == "train":
        output = root / "train-pairs.json"
        evidence._confirm(output, selected)
        report["train_pairs_sha256"] = file_sha(output)
    evidence._confirm(root / f"dpo-{split}-audit.json", report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "audit"))
    parser.add_argument("root", type=Path)
    parser.add_argument("split", choices=("screen", "train"))
    parser.add_argument("--public", type=Path)
    parser.add_argument("--profile", default="qwen-substitution")
    args = parser.parse_args()
    root = args.root.resolve(strict=True)
    if args.action == "prepare":
        public = args.public or root / f"student-{args.split}.json"
        result = prepare(root, args.split, public.resolve(strict=True))
    else:
        result = audit(root, args.split, args.profile)
    print(result, flush=True)


if __name__ == "__main__":
    main()
