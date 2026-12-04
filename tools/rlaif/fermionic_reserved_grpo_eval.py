"""Final-only paired evaluation of the bounded reserved-thinking GRPO pilot."""

from __future__ import annotations

import argparse
import re
import tempfile
import time
from collections import Counter
from fractions import Fraction
from pathlib import Path
from typing import Any

from tools.rlaif import fermionic_method_thinking as reserved
from tools.rlaif import fermionic_warmstart_reasoning as pilot
from tools.rlaif.answer_key_campaign import REPO, PublicTask, digest_file, read
from tools.rlaif.canonical_tasks import final_answer
from tools.rlaif.fermionic_adapter_run import _locked, _match_or_write, paired_statistics
from tools.rlaif.fermionic_student_smoke import load_model
from tools.rlaif.fermionic_warmstart_screen import SEED as PILOT_SEED
from tools.rlaif.fermionic_warmstart_screen import SOURCE, SOURCE_SHA
from tools.student_rl14b.contracts import digest
from tools.student_rl14b.runtime import INITIAL
from tools.student_rl14b.state import adapter_hash
from tools.student_rl14b_eval.adapter import copy_frozen_adapter

VERSION = "fermionic-reserved-grpo-pilot-eval-v1"
ARMS = ("baseline", "adapter")
QUOTA = {"diagonal": 18, "off_diagonal": 6}
CASES, DRAWS = 24, 4
SEED = 717736931
STATISTICS_SEED = 881420651
TARGET = re.compile(r"exact coefficient of \[C([0-2]) A([0-2])\]")
TRAIN = REPO / "artifacts/rlaif-fermionic-reserved-grpo-v1"


def masked_policy_check(row: dict[str, Any], slot: dict[str, Any], policy: str) -> None:
    if row["policy_sha256"] != policy:
        raise ValueError("Rollout policy differs from the frozen arm")
    # The shared validator pins a56 for its own comparison. Token checks apply unchanged here.
    reserved._check_row({**row, "policy_sha256": INITIAL}, slot, thinking=True)


def plan() -> tuple[list[dict[str, Any]], dict[str, Any]]:
    protocol = SOURCE / "protocol.json"
    if digest_file(protocol) != SOURCE_SHA:
        raise ValueError("Original holdout protocol changed")
    history = read(protocol)
    public = SOURCE / "holdout/public.json"
    if digest_file(public) != history["holdout_public_sha256"]:
        raise ValueError("Frozen original holdout prompts changed")
    rows = read(public)
    if len(rows) != 48:
        raise ValueError("Expected original 48-case holdout")
    classified: dict[str, list[dict[str, str]]] = {name: [] for name in QUOTA}
    for row in rows:
        match = TARGET.search(row["prompt"])
        if match is None:
            raise ValueError("Expected a quadratic target on each holdout problem")
        stratum = "diagonal" if match[1] == match[2] else "off_diagonal"
        classified[stratum].append({**row, "stratum": stratum})
    chosen = [
        row
        for name in QUOTA
        for row in sorted(
            classified[name], key=lambda item: digest([VERSION, "subset", item["case_id"]])
        )[: QUOTA[name]]
    ]
    chosen.sort(key=lambda row: digest([VERSION, "order", row["case_id"]]))
    if len(chosen) != CASES or len({row["case_id"] for row in chosen}) != CASES:
        raise ValueError("Holdout subset does not satisfy its frozen quotas")
    schedule = []
    for i, row in enumerate(chosen):
        seed = SEED + i
        index = seed - PILOT_SEED
        schedule.append(
            {
                "case_id": row["case_id"],
                "seed": seed,
                "index": index,
                "tail_seed": pilot.TAIL_SEED + index,
            }
        )
    return chosen, {
        "version": VERSION,
        "scope": "descriptive reserved-thinking pilot comparison",
        "source_protocol_sha256": SOURCE_SHA,
        "original_holdout_public_sha256": history["holdout_public_sha256"],
        "original_holdout_reference_sha256": history["holdout_reference_sha256"],
        "source_sha256": {
            str(path.relative_to(REPO)): digest_file(path)
            for path in (
                Path(__file__).resolve(),
                REPO / "tools/rlaif/fermionic_warmstart_reasoning.py",
                REPO / "tools/rlaif/fermionic_method_thinking.py",
                REPO / "tools/sft_p1_reserved_policy.py",
            )
        },
        "baseline": INITIAL,
        "generated_cap": pilot.CAP,
        "reserved_answer_tokens": pilot.TAIL,
        "quota": QUOTA,
        "draws_per_case": DRAWS,
        "schedule": schedule,
        "statistics_seed": STATISTICS_SEED,
    }


def prepared(root: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rows, frozen = plan()
    if read(root / "plan.json") != frozen:
        raise ValueError("Paired holdout plan changed")
    return rows, frozen


def relative_file(path: Path) -> str:
    return str(path.resolve(strict=True).relative_to(TRAIN.resolve(strict=True)))


def selection(checkpoint: Path, final: Path) -> dict[str, Any]:
    state_path = checkpoint / "manifest.json"
    state = read(state_path)
    position = state["position"]
    path = checkpoint / "adapter.safetensors"
    steps = position["next_update"]
    if (
        type(steps) is not int
        or not 1 <= steps <= 4
        or not re.fullmatch(r"[a-f0-9]{64}", state["adapter_sha256"])
        or state["files_sha256"]["adapter.safetensors"] != digest_file(path)
    ):
        raise ValueError("Expected a bounded committed adapter checkpoint")
    return {
        "final_training_report": relative_file(final),
        "final_training_report_sha256": digest_file(final),
        "checkpoint_manifest": relative_file(state_path),
        "checkpoint_manifest_sha256": digest_file(state_path),
        "adapter": relative_file(path),
        "adapter_file_sha256": digest_file(path),
        "policy_sha256": state["adapter_sha256"],
        "optimizer_updates": steps,
    }


def arm_policy(root: Path, arm: str) -> tuple[str, Path | None]:
    if arm == "baseline":
        return INITIAL, None
    pin = read(root / "adapter-selection.json")
    final = TRAIN / pin["final_training_report"]
    state = TRAIN / pin["checkpoint_manifest"]
    if pin != selection(state.parent, final):
        raise ValueError("Selected adapter lineage changed")
    return pin["policy_sha256"], TRAIN / pin["adapter"]


def capture(root: Path, arm: str, limit: int) -> None:
    rows, frozen = prepared(root)
    policy, path = arm_policy(root, arm)
    out = root / arm
    with _locked(root / ".gpu1"), _locked(out):
        _match_or_write(
            out / "plan.json",
            {"holdout_plan_sha256": digest_file(root / "plan.json"), "policy_sha256": policy},
        )
        if (out / "manifest.json").exists():
            verify_arm(root, arm, frozen)
            return
        launch = Path(tempfile.mkdtemp(dir=out, prefix="launch-"))
        torch, model, tokenizer = load_model(launch / "runtime")
        if path is not None:
            copy_frozen_adapter(model, path, policy)
        model.requires_grad_(False)
        if adapter_hash(model) != policy:
            raise ValueError("Holdout policy changed")
        receipts = {}
        for i, (task, slot) in enumerate(
            zip(rows[:limit], frozen["schedule"][:limit], strict=True)
        ):
            receipt = out / f"{i:02d}.json"
            if not receipt.exists():
                now = time.monotonic()
                prompt, draws = pilot.sample(
                    torch,
                    model,
                    tokenizer,
                    PublicTask(task["case_id"], task["prompt"]),
                    slot["index"],
                )
                record = {
                    **slot,
                    "policy_sha256": policy,
                    "prompt_ids": prompt,
                    "draws": draws,
                    "seconds": time.monotonic() - now,
                }
                masked_policy_check(record, slot, policy)
                _match_or_write(receipt, record)
            masked_policy_check(read(receipt), slot, policy)
            receipts[receipt.name] = digest_file(receipt)
            print(f"{arm} reserved holdout {i + 1}/{CASES}", flush=True)
        if adapter_hash(model) != policy:
            raise ValueError("Inference changed the adapter")
        if len(receipts) == CASES:
            _match_or_write(
                out / "manifest.json",
                {
                    "plan_sha256": digest_file(out / "plan.json"),
                    "policy_sha256": policy,
                    "receipts": receipts,
                },
            )


def verify_arm(root: Path, arm: str, frozen: dict[str, Any]) -> list[dict[str, Any]]:
    out = root / arm
    manifest = read(out / "manifest.json")
    policy, _ = arm_policy(root, arm)
    if (
        manifest["policy_sha256"] != policy
        or manifest["plan_sha256"] != digest_file(out / "plan.json")
        or read(out / "plan.json")
        != {"holdout_plan_sha256": digest_file(root / "plan.json"), "policy_sha256": policy}
        or set(manifest["receipts"]) != {f"{i:02d}.json" for i in range(CASES)}
    ):
        raise ValueError("Require a complete matched capture of the frozen arm")
    rows = []
    for i, slot in enumerate(frozen["schedule"]):
        name = f"{i:02d}.json"
        if digest_file(out / name) != manifest["receipts"][name]:
            raise ValueError("Holdout draw evidence changed")
        row = read(out / name)
        masked_policy_check(row, slot, policy)
        rows.append(row)
    return rows


def score(root: Path) -> dict[str, Any]:
    tasks, frozen = prepared(root)
    anchors = verify_arm(root, "baseline", frozen)
    adapters = verify_arm(root, "adapter", frozen)
    reference = SOURCE / "holdout/reference.json"
    if digest_file(reference) != frozen["original_holdout_reference_sha256"]:
        raise ValueError("Original holdout references changed")
    keys = read(reference)
    rows, details = [], []
    counts: dict[str, Counter[str]] = {arm: Counter() for arm in ARMS}
    for task, a, b in zip(tasks, anchors, adapters, strict=True):
        if a["prompt_ids"] != b["prompt_ids"]:
            raise ValueError("Paired holdout used different prompt tokens")
        truth = Fraction(keys[task["case_id"]])
        paired: list[int] = []
        for arm, row in zip(ARMS, (a, b), strict=True):
            values = [None if d["capped"] else final_answer(d["text"]) for d in row["draws"]]
            paired.extend((values.count(truth), sum(v is not None for v in values)))
            counts[arm]["mixed_cases"] += truth in values and any(
                v is not None and v != truth for v in values
            )
            counts[arm]["capped"] += sum(d["capped"] for d in row["draws"])
            counts[arm]["tokens"] += sum(len(d["token_ids"]) for d in row["draws"])
        bc, bp, ac, ap = paired
        rows.append((bc, bp, ac, ap))
        details.append({"case_id": task["case_id"], "stratum": task["stratum"], "delta": ac - bc})
    result = {
        "plan_sha256": digest_file(root / "plan.json"),
        "manifests": {arm: digest_file(root / arm / "manifest.json") for arm in ARMS},
        "checkpoint": read(root / "adapter-selection.json"),
        "statistics": paired_statistics(rows, STATISTICS_SEED, DRAWS, version=VERSION),
        "rollout_diagnostics": {arm: dict(value) for arm, value in counts.items()},
        "case_deltas": details,
    }
    _match_or_write(root / "report.json", result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "select", "capture", "score"))
    parser.add_argument("root", type=Path)
    parser.add_argument("--arm", choices=ARMS)
    parser.add_argument("--limit", type=int, default=CASES)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--final", type=Path)
    args = parser.parse_args()
    root: Path = args.root.resolve()
    if args.action == "prepare":
        root.mkdir(mode=0o700, exist_ok=True)
        _, frozen = plan()
        _match_or_write(root / "plan.json", frozen)
        print(f"Froze the {CASES} original holdout problems before training.")
    elif args.action == "select":
        if args.checkpoint is None or args.final is None:
            parser.error("select requires --checkpoint and --final")
        prepared(root)
        pin = selection(args.checkpoint, args.final)
        _match_or_write(root / "adapter-selection.json", pin)
        print(pin)
    elif args.action == "capture":
        if args.arm is None or not 1 <= args.limit <= CASES:
            parser.error("capture requires --arm and a valid case limit")
        capture(root, args.arm, args.limit)
    else:
        print(score(root)["statistics"])


if __name__ == "__main__":
    main()
