"""Paired inference with an occupation-state prompt and a frozen development gate."""

from __future__ import annotations

import argparse
import tempfile
from collections import Counter
from fractions import Fraction
from pathlib import Path
from typing import Any

from tools.rlaif.answer_key_campaign import REPO, PublicTask, digest_file, read, write
from tools.rlaif.answer_key_student import LIMIT, SNAPSHOT, sample
from tools.rlaif.canonical_tasks import final_answer
from tools.rlaif.fermionic_student_smoke import load_model
from tools.student_rl14b import runtime
from tools.student_rl14b.contracts import digest
from tools.student_rl14b.state import adapter_hash

ARTIFACTS = REPO / "artifacts"
TWO = ARTIFACTS / "rlaif-fermionic-warmstart-12h-v1/development"
THREE = ARTIFACTS / "rlaif-fermionic-transfer-dev-v1"
FRESH = ARTIFACTS / "rlaif-fermionic-method-confirmation-v1"
STAGES = ("triage-two", "triage-three", "confirmation")
ARMS = ("original", "occupation")
DRAWS = 4
GATE = {"exact": 0.15, "exact_gain": 0.10, "mixed": 0.30, "parsed": 0.85}
METHOD = (
    "Use the one-particle occupation-state method. For the requested coefficient of Ci Aj, "
    "apply each word from right to left to the state with just mode j occupied. At each step, "
    "an invalid creation or annihilation gives zero. Otherwise multiply by (-1) to the power "
    "of the number of occupied modes with index less than the operated mode, then update the "
    "occupation. Keep the amplitude only if the resulting state has just mode i occupied. "
    "If i equals j, also apply the word to the vacuum and subtract its vacuum-to-vacuum "
    "amplitude. Multiply each amplitude difference by the given weight and sum. "
    "For i different from j, sum only the weighted one-particle amplitudes. "
)


def occupation(prompt: str) -> str:
    marker = "Your last line must be a single <final> block"
    stem, found, solution_format = prompt.partition(marker)
    if not found or marker in solution_format or "exact coefficient of [C" not in stem:
        raise ValueError("Expected the original quadratic-target problem and answer format")
    return f"{stem.rstrip()}\n\n{METHOD}\n\n{marker}{solution_format}"


def historical(stage: str) -> tuple[Path, Path, Path, str]:
    if stage == "triage-two":
        return TWO / "public.json", TWO / "keys.json", TWO / "base", "rank8"
    return (
        THREE / "public.json",
        THREE / "reference.json",
        (THREE / "direct-transfer/base-direct"),
        "rank32-zero-b",
    )


def inputs(stage: str) -> tuple[list[dict[str, Any]], dict[str, Any], Path | None, Path]:
    if stage == "confirmation":
        public, reference = FRESH / "public.json", FRESH / "reference.json"
        tasks = read(public)
        if len(tasks) != 32:
            raise ValueError("Require 32 prospective confirmation problems")
        rows = [{**task, "seed": 486593701 + i, "archive": None} for i, task in enumerate(tasks)]
        binding = {"public_sha256": digest_file(public), "base_policy": runtime.INITIAL}
        archived = None
    else:
        public, reference, archived, rank = historical(stage)
        if stage == "triage-two":
            spec = read(TWO / "protocol.json")
            assert digest_file(public) == spec["public_sha256"]
            assert digest_file(reference) == spec["keys_sha256"]
            previous = read(TWO / "targeted-report.json")
            anchor_sha = previous["manifests"]["base"]
        else:
            spec = read(THREE / "protocol.json")
            assert digest_file(public) == spec["files_sha256"]["public.json"]
            assert digest_file(reference) == spec["files_sha256"]["reference.json"]
            previous = read(THREE / "direct-transfer/report.json")
            anchor_sha = previous["manifests"]["base-direct"]
        if digest_file(archived / "manifest.json") != anchor_sha:
            raise ValueError("Historical base-arm evidence changed")
        manifest = read(archived / "manifest.json")
        indexed = list(enumerate(read(public)))
        if stage == "triage-three":
            indexed = [
                entry
                for category in ("diagonal", "off_diagonal")
                for entry in sorted(
                    (entry for entry in indexed if entry[1]["stratum"] == category),
                    key=lambda entry: digest(["occupation-triage-v1", entry[1]["case_id"]]),
                )[:8]
            ]
        rows = []
        for i, task in indexed:
            path = archived / f"{i:02d}.json"
            expected = manifest["receipts"][path.name]
            if digest_file(path) != expected:
                raise ValueError("Historical base response changed")
            original = read(path)
            if original["case_id"] != task["case_id"] or len(original["draws"]) != DRAWS:
                raise ValueError("Historical anchor differs from the frozen task")
            rows.append({**task, "seed": original["seed"], "archive": path.name})
        binding = {
            "public_sha256": digest_file(public),
            "archive_manifest_sha256": anchor_sha,
            "base_policy": manifest.get("profile", manifest)["policy_sha256"],
            "base_geometry": rank,
        }
    if len({row["case_id"] for row in rows}) != len(rows):
        raise ValueError("Duplicate development problems")
    if len({row["seed"] for row in rows}) != len(rows):
        raise ValueError("Duplicate rollout seeds")
    return rows, binding, archived, reference


def frozen(root: Path, stage: str) -> tuple[Path, list[dict[str, Any]], dict[str, Any]]:
    rows, binding, archived, reference = inputs(stage)
    folder = root / stage
    folder.mkdir(mode=0o700, exist_ok=True)
    plan = {
        "version": "fermionic-occupation-prompt-v1",
        "stage": stage,
        "base": binding,
        "scope": "fresh confirmation" if archived is None else "historical diagnostic",
        "source_sha256": digest_file(Path(__file__)),
        "row_schedule": [[row["case_id"], row["seed"], row["archive"]] for row in rows],
        "reference_sha256": digest_file(reference),
        "method": METHOD,
        "draws": DRAWS,
        "cap": LIMIT,
        "gate": GATE,
    }
    path = folder / "plan.json"
    if path.exists():
        if read(path) != plan:
            raise ValueError("Frozen method comparison changed")
    else:
        write(path, plan)
    return folder, rows, plan


def capture(root: Path, stage: str) -> None:
    folder, rows, plan = frozen(root, stage)
    launch = Path(tempfile.mkdtemp(dir=folder, prefix="launch-"))
    if stage == "triage-three":
        from tools.student_rlvr_rank import runtime as rank_runtime

        torch, model, tokenizer, _ = rank_runtime.load(launch, 1, SNAPSHOT, 32, False)
    else:
        torch, model, tokenizer = load_model(launch / "runtime")
    model.eval()
    model.requires_grad_(False)
    policy = adapter_hash(model)
    if policy != plan["base"]["base_policy"]:
        raise ValueError("The evaluation model differs from the paired base policy")
    for arm in ARMS if stage == "confirmation" else ("occupation",):
        out = folder / arm
        out.mkdir(mode=0o700, exist_ok=True)
        hashes = {}
        for i, row in enumerate(rows):
            path = out / f"{i:02d}.json"
            prompt = occupation(row["prompt"]) if arm == "occupation" else row["prompt"]
            if not path.exists():
                ids, sampled = sample(
                    torch, model, tokenizer, PublicTask(row["case_id"], prompt), row["seed"], DRAWS
                )
                write(
                    path,
                    {
                        "case_id": row["case_id"],
                        "seed": row["seed"],
                        "policy_sha256": policy,
                        "prompt_ids": list(ids),
                        "draws": [
                            {"ids": list(tokens), "capped": capped, "text": text}
                            for tokens, capped, text in sampled
                        ],
                    },
                )
            saved = read(path)
            if (saved["case_id"], saved["seed"], saved["policy_sha256"], len(saved["draws"])) != (
                row["case_id"],
                row["seed"],
                policy,
                DRAWS,
            ):
                raise ValueError("Saved draw differs from its frozen identity")
            hashes[path.name] = digest_file(path)
            if (i + 1) % 4 == 0 or i + 1 == len(rows):
                print(f"{stage} {arm}: {i + 1}/{len(rows)}", flush=True)
        if adapter_hash(model) != policy:
            raise ValueError("Inference changed the adapter")
        manifest = {"policy_sha256": policy, "receipts": hashes}
        path = out / "manifest.json"
        if not path.exists():
            write(path, manifest)
        elif read(path) != manifest:
            raise ValueError("Capture manifest changed")


def outcomes(draws: list[dict[str, Any]], key: Fraction) -> tuple[Counter[str], list[bool]]:
    values = [None if r["capped"] else final_answer(r["text"]) for r in draws]
    correct = [value == key for value in values]
    return Counter(
        exact=sum(correct),
        parsed=sum(value is not None for value in values),
        mixed=int(any(correct) and any(v is not None and v != key for v in values)),
        zero=values.count(Fraction(0)),
        capped=sum(r["capped"] for r in draws),
        generated_tokens=sum(len(r["ids"]) for r in draws),
    ), correct


def score(root: Path, stage: str) -> dict[str, Any]:
    folder, rows, plan = frozen(root, stage)
    _, _, archived, references = inputs(stage)
    manifests = {}
    decoded = {}
    for arm in ARMS:
        out = archived if arm == "original" and archived is not None else folder / arm
        manifest = read(out / "manifest.json")
        if manifest.get("profile", manifest)["policy_sha256"] != plan["base"]["base_policy"]:
            raise ValueError("Wrong policy in capture")
        manifests[arm] = digest_file(out / "manifest.json")
        decoded[arm] = []
        for i, task in enumerate(rows):
            name = (
                task["archive"] if arm == "original" and archived is not None else f"{i:02d}.json"
            )
            path = out / name
            if digest_file(path) != manifest["receipts"][name]:
                raise ValueError("Capture receipt changed")
            record = read(path)
            if (record["case_id"], record["seed"], len(record["draws"])) != (
                task["case_id"],
                task["seed"],
                DRAWS,
            ):
                raise ValueError("Paired draw schedule changed")
            if any(not 1 <= len(draw["ids"]) <= LIMIT for draw in record["draws"]):
                raise ValueError("Output token count outside the fixed cap")
            decoded[arm].append(record)
    if digest_file(references) != plan["reference_sha256"]:
        raise ValueError("Exact scoring references changed")
    refs = read(references)
    totals = {arm: Counter() for arm in ARMS}
    detail = []
    for i, row in enumerate(rows):
        item = {}
        for arm in ARMS:
            counter, exact = outcomes(decoded[arm][i]["draws"], Fraction(refs[row["case_id"]]))
            totals[arm].update(counter)
            item[arm] = exact
        detail.append({"case_id": row["case_id"], "stratum": row.get("stratum"), "exact": item})
    baseline, method = (totals[arm] for arm in ARMS)
    count = len(rows) * DRAWS
    rates = {
        "exact": method["exact"] / count,
        "exact_gain": (method["exact"] - baseline["exact"]) / count,
        "mixed": method["mixed"] / len(rows),
        "parsed": method["parsed"] / count,
    }
    checks = {field: rates[field] >= bound for field, bound in GATE.items()}
    result = {
        "stage": stage,
        "cases": len(rows),
        "draws_per_case": DRAWS,
        "plan_sha256": digest_file(folder / "plan.json"),
        "manifests": manifests,
        "counts": {arm: dict(value) for arm, value in totals.items()},
        "rates": rates,
        "checks": checks,
        "qualified_for_training": stage == "confirmation" and all(checks.values()),
        "details": detail,
    }
    write(folder / "report.json", result)
    print({key: value for key, value in result.items() if key != "details"}, flush=True)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("preflight", "capture", "score"))
    parser.add_argument("root", type=Path)
    parser.add_argument("stage", choices=STAGES)
    args = parser.parse_args()
    if args.action == "capture":
        capture(args.root, args.stage)
    elif args.action == "score":
        score(args.root, args.stage)
    else:
        _, rows, plan = frozen(args.root, args.stage)
        print({"cases": len(rows), "base": plan["base"], "gate": plan["gate"]})


if __name__ == "__main__":
    main()
