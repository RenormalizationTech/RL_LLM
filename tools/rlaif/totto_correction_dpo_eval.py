"""Match base, DPO, and shuffled DPO on sealed correction prompts."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

from tools.rlaif import bosonic_reproduction_student as evidence
from tools.rlaif import totto_correction_data as data
from tools.rlaif import totto_correction_dpo_train as trainer
from tools.rlaif import totto_correction_screen as correction
from tools.rlaif.totto_correction_dpo_pairs import DATA_PIN
from tools.rlaif.totto_screen import capture_rows
from tools.student_rl14b.contracts import digest, file_sha

VERSION = "totto-correction-dpo-eval-v1"
ARMS = ("base", "dpo", "shuffled")
SEED = 41039
DRAWS = 2
BOOTSTRAP_SAMPLES = 10_000
CONTRAST_CASES = 24


def prepare(root: Path, parent: Path) -> None:
    public = []
    for split in ("holdout", "canary"):
        public.extend(correction.load_view(parent, DATA_PIN, f"student-{split}.json"))
    holdout = correction.load_view(parent, DATA_PIN, "private/holdout.json")["cases"]
    contrasts = []
    for original in sorted(holdout, key=lambda row: digest([VERSION, "contrast", row["case_id"]])):
        wrong = data._atom(original["edit"]["incorrect"]).value
        good = data._atom(original["edit"]["correct"]).value
        alternative = data._atom(original["wrong_replacement"]).value
        if abs(alternative - wrong) <= abs(good - wrong):
            continue
        _, twin = data._canary_pair(original)
        contrasts.append({"original_case_id": original["case_id"], "twin": twin})
        public.append(data._public(twin))
        if len(contrasts) == CONTRAST_CASES:
            break
    if len(contrasts) != CONTRAST_CASES:
        raise ValueError("Insufficient predeclared counterfactual challenges")
    if len({case["case_id"] for case in public}) != len(public):
        raise ValueError("DPO evaluation cases overlap")
    path = root / "evaluation-input.json"
    private = root / "evaluation-counterfactual-key.json"
    evidence._confirm(path, public)
    evidence._confirm(private, contrasts)
    evidence._confirm(
        root / "evaluation-protocol.json",
        {
            "version": VERSION,
            "evaluation_sha256": file_sha(path),
            "data_sha256": DATA_PIN,
            "counterfactual_key_sha256": file_sha(private),
            "seed": SEED,
            "draws": DRAWS,
            "arms": list(ARMS),
            "bootstrap_samples": BOOTSTRAP_SAMPLES,
            "comparison_unit": "one held-out page",
            "counterfactual_challenge": (
                "Same draft; swap target and alternative cell so the correct value becomes "
                "farther from the draft's wrong value."
            ),
            "correction_source_sha256": file_sha(Path(data.__file__)),
            "evaluator_source_sha256": file_sha(Path(__file__)),
        },
    )


def _probe_score(candidate: str, case: dict[str, Any], truncated: bool) -> str:
    outcome = data.score_answer(candidate, case, truncated=truncated)
    if outcome == "factual_miss" and data._surface(candidate) == data._surface(
        case["source"]["draft"]
    ):
        return "unchanged"
    return outcome


def _difference(left: list[float], right: list[float]) -> dict[str, Any]:
    delta = np.asarray(left) - np.asarray(right)
    indices = np.random.default_rng(SEED).integers(
        0, len(delta), size=(BOOTSTRAP_SAMPLES, len(delta))
    )
    lower, upper = np.quantile(delta[indices].mean(axis=1), [0.025, 0.975])
    return {"difference": float(delta.mean()), "interval_95": [float(lower), float(upper)]}


def score(root: Path, parent: Path) -> dict[str, Any]:
    prepare(root, parent)
    input_path = root / "evaluation-input.json"
    public = evidence._read(input_path)
    captures = {}
    manifests = {}
    settings = []
    for arm in ARMS:
        out = root / f"eval-{arm}"
        manifest_path = out / "manifest.json"
        manifest = evidence._read(manifest_path)
        receipt = evidence._read(out / "receipt.json")
        checkpoint = "base"
        if arm != "base":
            training = evidence._read(root / f"fit-{arm}" / "receipt.json")
            if training["status"] != "complete" or training["arm"] != arm:
                raise ValueError(f"Missing completed {arm} fit")
            checkpoint = training["checkpoint_manifest_sha256"]
            if manifest["adapter_sha256"] != training["adapter_sha256"]:
                raise ValueError(f"Wrong adapter in {arm} generation")
        files = {f"{i:04d}.json" for i in range(len(public))}
        if (
            manifest["checkpoint_sha256"] != checkpoint
            or manifest["eval_seed"] != SEED
            or manifest["draws"] != DRAWS
            or receipt["status"] != "complete"
            or receipt["manifest_sha256"] != file_sha(manifest_path)
            or receipt["cases"] != len(public)
            or receipt["draws_per_case"] != DRAWS
            or set(receipt["files_sha256"]) != files
            or any(file_sha(out / name) != pin for name, pin in receipt["files_sha256"].items())
        ):
            raise ValueError(f"Incomplete or mismatched {arm} generation evidence")
        settings.append(
            {
                key: manifest[key]
                for key in (
                    "cap",
                    "initial_adapter_sha256",
                    "seed_namespace",
                    "sampler",
                    "prompt_template",
                )
            }
        )
        rows = capture_rows(out, public, input_path)
        for row, item in zip(rows, public, strict=True):
            if (row["case_id"], row["band"]) != (item["case_id"], item["band"]) or len(
                row["draws"]
            ) != DRAWS:
                raise ValueError(f"Mismatched {arm} public evaluation capture")
        captures[arm] = rows
        manifests[arm] = file_sha(manifest_path)
    if settings[1:] != [settings[0]] * 2:
        raise ValueError("Holdout arms do not share the frozen parent and generation settings")
    for index in range(len(public)):
        seeds = {tuple(draw["seed"] for draw in captures[arm][index]["draws"]) for arm in ARMS}
        expected = tuple(trainer.draw_seed(SEED, public[index]["case_id"], i) for i in range(DRAWS))
        if seeds != {expected}:
            raise ValueError("Model generation seeds differ across the matched arms")

    # Training and generation have finished before using the key to score model outputs.
    holdout = correction.load_view(parent, DATA_PIN, "private/holdout.json")["cases"]
    canaries = correction.load_view(parent, DATA_PIN, "private/canary.json")["cases"]
    cases = {case["case_id"]: ("holdout", case) for case in holdout}
    cases.update({case["case_id"]: ("canary", case) for case in canaries})
    contrast_key = evidence._read(root / "evaluation-counterfactual-key.json")
    cases.update({entry["twin"]["case_id"]: ("contrast", entry["twin"]) for entry in contrast_key})
    if len({case["group_sha256"] for case in holdout}) != len(holdout):
        raise ValueError("Expected distinct held-out components for the paired comparison")
    rates = {}
    reports = {}
    for arm, rows in captures.items():
        totals = {"holdout": Counter(), "canary": Counter(), "contrast": Counter()}
        exact_rates = []
        pairs: dict[str, list[str]] = {}
        by_case = {}
        for row in rows:
            split, case = cases[row["case_id"]]
            outcomes = [
                _probe_score(draw["candidate"], case, draw["truncated"]) for draw in row["draws"]
            ]
            totals[split].update(outcomes)
            by_case[row["case_id"]] = outcomes
            if split == "holdout":
                exact_rates.append(outcomes.count("exact") / DRAWS)
            elif split == "canary":
                pairs.setdefault(case["pair_id"], []).extend(outcomes)
        if len(exact_rates) != len(holdout):
            raise ValueError("Held-out case coverage changed")
        rates[arm] = exact_rates
        reports[arm] = {
            "holdout": dict(totals["holdout"]),
            "exact_rate": float(np.mean(exact_rates)),
            "canary": dict(totals["canary"]),
            "counterfactual_pairs": len(pairs),
            "counterfactual_pairs_all_correct": sum(
                set(outcomes) == {"exact"} for outcomes in pairs.values()
            ),
            "farther_value_counterfactual": dict(totals["contrast"]),
            "farther_value_paired_draws_correct": sum(
                left == right == "exact"
                for entry in contrast_key
                for left, right in zip(
                    by_case[entry["original_case_id"]],
                    by_case[entry["twin"]["case_id"]],
                    strict=True,
                )
            ),
        }
    report = {
        "arms": reports,
        "generation_manifest_sha256": manifests,
        "evaluation_protocol_sha256": file_sha(root / "evaluation-protocol.json"),
        "held_out_prompts": len(holdout),
        "draws_per_prompt": DRAWS,
        "exact_accuracy_effects": {
            "dpo_minus_base": _difference(rates["dpo"], rates["base"]),
            "dpo_minus_shuffled": _difference(rates["dpo"], rates["shuffled"]),
        },
    }
    evidence._confirm(root / "evaluation-report.json", report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "score"))
    parser.add_argument("root", type=Path)
    parser.add_argument("parent", type=Path)
    args = parser.parse_args()
    operation = prepare if args.action == "prepare" else score
    print(operation(args.root.resolve(strict=True), args.parent.resolve(strict=True)), flush=True)


if __name__ == "__main__":
    main()
