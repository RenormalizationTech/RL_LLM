"""Stage the original 24-update schedule after the prospective method gate passes."""

from __future__ import annotations

import argparse
import shutil
import time
from pathlib import Path
from typing import Any

from tools.rlaif import fermionic_adapter_run as runner
from tools.rlaif import fermionic_method_screen as screen
from tools.rlaif.answer_key_campaign import digest_file, read, write
from tools.rlaif.fermionic_warmstart_screen import SOURCE, SOURCE_SHA

OUTPUT = "matched-rank8"


def qualification(root: Path) -> tuple[dict[str, Any], str]:
    folder, rows, plan = screen.frozen(root, "confirmation")
    path = folder / "report.json"
    report = read(path)
    if (
        report["stage"] != "confirmation"
        or not report["cases"] == len(rows) == 32
        or report["draws_per_case"] != screen.DRAWS
        or report["plan_sha256"] != digest_file(folder / "plan.json")
        or plan["gate"] != screen.GATE
        or report["qualified_for_training"] is not True
        or not all(report["rates"][name] >= limit for name, limit in screen.GATE.items())
        or not all(
            digest_file(folder / arm / "manifest.json") == report["manifests"][arm]
            for arm in screen.ARMS
        )
    ):
        raise ValueError("The frozen fresh paired screen did not release training")
    return report, digest_file(path)


def reword(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    return [{"case_id": row["case_id"], "prompt": screen.occupation(row["prompt"])} for row in rows]


def prepare(root: Path) -> Path:
    report, report_sha = qualification(root)
    window_file = root / "window.json"
    window = read(window_file)
    if window["confirmed_max_updates"] != 24 or window["rank"] != 8 or window["alpha"] != 16:
        raise ValueError("Use the authorized 24-update rank-8 budget")
    if time.time() >= window["deadline_epoch"]:
        raise ValueError("The authorized experiment window ended")
    old = SOURCE / "protocol.json"
    if digest_file(old) != SOURCE_SHA:
        raise ValueError("Original campaign protocol changed")
    previous = runner.Campaign.load(SOURCE)
    public = previous.frozen("training_public_sha256")
    keys = previous.frozen("training_keys_sha256")
    holdout = previous.frozen("holdout_public_sha256")
    if len(public) != len(keys) or len(keys) != 86 or len(holdout) != 48:
        raise ValueError("Expected the original audited train and holdout sizes")
    if keys.keys() != {row["case_id"] for row in public}:
        raise ValueError("Original train and key inventory changed")
    holdout_reference = SOURCE / "holdout/reference.json"
    if digest_file(holdout_reference) != previous.protocol["holdout_reference_sha256"]:
        raise ValueError("Original holdout reference binding changed")
    chosen = {row["case_id"] for row in report["details"]}
    if chosen.intersection(keys.keys() | {row["case_id"] for row in holdout}):
        raise ValueError("Confirmation cases must be disjoint from training and evaluation IDs")

    path = root / OUTPUT
    path.mkdir(mode=0o700)
    (path / "training").mkdir(mode=0o700)
    (path / "holdout").mkdir(mode=0o700)
    write(path / "training/public.json", reword(public))
    shutil.copyfile(SOURCE / "training/keys.json", path / "training/keys.json")
    write(path / "holdout/public.json", reword(holdout))
    shutil.copyfile(holdout_reference, path / "holdout/reference.json")
    protocol = {
        **previous.protocol,
        "training_public_sha256": digest_file(path / "training/public.json"),
        "holdout_public_sha256": digest_file(path / "holdout/public.json"),
        "source_schedule_protocol_sha256": previous.protocol_sha256,
        "fresh_method_gate_sha256": report_sha,
        "window_sha256": digest_file(window_file),
        "prompt_intervention": screen.METHOD,
        "evaluation": "Original held-out problems with the matched occupation-state prompt.",
    }
    if any(digest_file(path / item) != protocol[field] for field, item in runner.INPUTS.items()):
        raise ValueError("Matched protocol input hashes changed")
    write(path / "protocol.json", protocol)
    campaign = runner.Campaign.load(path)
    _, copied = runner._training_data(campaign)
    if (
        campaign.protocol["max_updates"] != window["confirmed_max_updates"]
        or runner._schedule(campaign, copied) != runner._schedule(previous, keys)
        or [task.case_id for task in runner._holdout(campaign)]
        != [task.case_id for task in runner._holdout(previous)]
    ):
        raise ValueError("Matched training and evaluation schedule differs")
    print(f"Released {len(keys)} existing AI keys and the matched rank-8 schedule at {path}")
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    prepare(args.root)


if __name__ == "__main__":
    main()
