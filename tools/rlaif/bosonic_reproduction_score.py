"""Score the complete bosonic rank-8 reproduction with the original CPU exact grader."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Any, cast

from cmt_rl.judge_contracts import sha256
from tools.rlaif import bosonic_reproduction as campaign
from tools.rlaif import bosonic_reproduction_student as student
from tools.student_rl14b.contracts import file_sha
from tools.student_rlvr_rank import evaluation, selection
from tools.student_rlvr_rank import protocol as rank_protocol
from tools.student_rlvr_reserved import pipeline
from tools.student_rollout_screen import protocol as runtime_profile
from tools.student_rollout_screen.runner import grade

VERSION = "bosonic-reproduction-r8-score-v1"
OUTPUT = "student-r8-score"
ARCHIVED_GRANT_SHA256 = "d7e21849fc0f2d13f8be7cd10435d6a4890a4ac3d0887495a8c2bfc396bbd014"
ARCHIVED_SCORE_SHA256 = "eb247d14fd674fee470e889bedb9595248a5eef0c823455880b9a48dd95eaef8"
ARCHIVED_RANK8_SHA256 = "e0a3b50998ee8975d5b901cebaa16427ab375b802db52e2a0220a5c337b84e15"
BASE = "eval-a56"
NEW = "eval-r8-reproduction"
ARCHIVED = "eval-r8"
PRIMARY = "reproduction_minus_a56"
REPLICATION = "reproduction_minus_archived_r8"
COUNTS = ("correct", "parsed", "completed", "truncated", "forced_close", "length")
SlotKey = tuple[str, int]
Arm = dict[SlotKey, tuple[tuple[int, ...], bool]]
Grades = dict[SlotKey, dict[str, Any]]


def _archived_rank8(
    spec: dict[str, Any], groups: list[dict[str, Any]], packets: dict[str, Any]
) -> tuple[Arm, dict[str, Any]]:
    source = campaign.SOURCE
    grant = student._read(source / "score.approved.json", ARCHIVED_GRANT_SHA256)
    student._require(
        grant["protocol_sha256"] == campaign.SOURCE_SHA,
        "Archived scoring grant differs from the frozen rank study",
    )
    evidence = grant["evaluation_evidence"][ARCHIVED]
    path = source / f"{ARCHIVED}.approved.json"
    student._read(path, evidence["grant"])
    common = evaluation.pins(path, ARCHIVED, ARCHIVED_RANK8_SHA256)  # type: ignore[no-untyped-call]
    arm = evaluation.verify(source, common, evidence, groups, packets, spec["settings"])  # type: ignore[no-untyped-call]
    return cast(Arm, arm), evidence


def _counts(rows: Grades) -> dict[str, int]:
    return {
        **{field: sum(row[field] for row in rows.values()) for field in COUNTS},
        "draws": len(rows),
    }


def _contrast(
    groups: list[dict[str, Any]], before: Grades, after: Grades, inference: dict[str, Any]
) -> dict[str, Any]:
    changes = [
        [
            after[group["example_id"], i]["correct"] - before[group["example_id"], i]["correct"]
            for i in range(selection.HOLDOUT_DRAWS)
        ]
        for group in groups
    ]
    deltas = [sum(rows) for rows in changes]
    return {
        "group_deltas": deltas,
        "net": sum(deltas),
        "gains": sum(rows.count(1) for rows in changes),
        "losses": sum(rows.count(-1) for rows in changes),
        "exact_rate_difference": sum(deltas) / (len(groups) * selection.HOLDOUT_DRAWS),
        "paired_group_ci": evaluation.bootstrap(deltas, inference),  # type: ignore[no-untyped-call]
        "sign_flip_p": evaluation.sign_flip(deltas),  # type: ignore[no-untyped-call]
        "improved_groups": sum(delta > 0 for delta in deltas),
        "tied_groups": sum(delta == 0 for delta in deltas),
        "worse_groups": sum(delta < 0 for delta in deltas),
    }


def _verify_published(
    historical: dict[str, Any], counts: dict[str, dict[str, int]], contrast: dict[str, Any]
) -> None:
    published = historical["paired"]["r8_minus_a56"]
    student._require(
        all(counts[arm] == historical["arms"][arm] for arm in (BASE, ARCHIVED))
        and all(
            contrast.get(field) == value for field, value in published.items() if field != "holm_p"
        ),
        "The archived a56/rank-8 regrade disagrees with the published exact score",
    )


def score(root: Path, pin: str | None = None) -> dict[str, Any]:
    student._require(
        os.environ.get("CUDA_VISIBLE_DEVICES") == "", "Hide CUDA explicitly for CPU scoring"
    )
    release = student.Release.load(root, pin)
    complete = release.root / student.CAPTURE_DIR / "complete.json"
    student._require(
        complete.resolve() == complete
        and complete.is_file()
        and all(not path.is_symlink() for path in complete.parent.glob("raw-*.bin")),
        "Complete new rank-8 capture is required before opening references",
    )
    capture_sha = file_sha(complete)
    manifest = student._read(complete, capture_sha)
    matched = student.paired_sequences(release.root, release.sha256)

    spec = student._read(campaign.SOURCE / "protocol.json", campaign.SOURCE_SHA)
    selected = student._read(campaign.SOURCE / "selection.json", spec["selection_sha256"])
    groups = selected["holdout"]
    packets = rank_protocol.packets_for(campaign.SOURCE, spec, groups, "holdout")  # type: ignore[no-untyped-call]
    archived, archived_evidence = _archived_rank8(spec, groups, packets)
    arms = {BASE: matched[BASE], NEW: matched[ARCHIVED], ARCHIVED: archived}
    slots = [(eid, i) for eid, i, *_ in student._holdout_slots(groups)]
    student._require(
        len(slots) == len(set(slots)) == selection.HOLDOUT * selection.HOLDOUT_DRAWS
        and all(rows.keys() == set(slots) for rows in arms.values()),
        "Expected all 32 × 8 identical holdout slots in the three captures",
    )
    historical = student._read(campaign.SOURCE / "score/aggregate.json", ARCHIVED_SCORE_SHA256)
    student._require(
        historical["inference"] == spec["inference"], "Published rank study inference changed"
    )
    base = runtime_profile.parent()
    runtime_profile.interpreter(base)
    tokenizer = runtime_profile.tokenizer(base)

    out = release.root / OUTPUT
    with student._locked(out):
        for i, key in enumerate(slots):
            tokens, _ = arms[NEW][key]
            raw = student._raw(tokenizer, tokens, spec)
            student._require(
                sha256(raw) == manifest["decoded"][f"raw-{i:03d}.bin"],
                "New capture raw receipt differs from the frozen tokenizer decode",
            )
        student._require(
            file_sha(complete) == capture_sha, "New capture changed during scoring preflight"
        )

        # This is the first operation that can open the sealed holdout references.
        references = pipeline.selected_references(groups, packets, "train")
        by_case = {group["example_id"]: group for group in groups}
        student._require(
            references.keys() == by_case.keys(), "Exact frozen holdout references required"
        )
        grades: dict[str, Grades] = {}
        for arm, rows in arms.items():
            grades[arm] = {
                (eid, i): {
                    **grade(
                        references[eid], by_case[eid], i, tokens, arm, tokenizer, spec["settings"]
                    ),
                    "forced_close": forced,
                }
                for (eid, i), (tokens, forced) in rows.items()
            }

        inference = spec["inference"]
        counts = {arm: _counts(rows) for arm, rows in grades.items()}
        legacy = _contrast(groups, grades[BASE], grades[ARCHIVED], inference)
        _verify_published(historical, counts, legacy)
        contrasts = {
            PRIMARY: _contrast(groups, grades[BASE], grades[NEW], inference),
            REPLICATION: _contrast(groups, grades[ARCHIVED], grades[NEW], inference),
        }
        lower, upper = sorted(contrasts.values(), key=lambda pair: pair["sign_flip_p"])
        lower["holm_p"] = min(1.0, 2 * lower["sign_flip_p"])
        upper["holm_p"] = max(lower["holm_p"], upper["sign_flip_p"])
        result = {
            "version": VERSION,
            "status": "complete_matched_rank8_reproduction_score",
            "score_source_sha256": file_sha(Path(__file__)),
            "source_protocol_sha256": campaign.SOURCE_SHA,
            "holdout_packets_sha256": spec["packets_sha256"]["holdout"],
            "selection_sha256": spec["selection_sha256"],
            "release_sha256": release.sha256,
            "reproduction_capture_sha256": capture_sha,
            "archived_captures": {BASE: student.BASELINE, ARCHIVED: archived_evidence},
            "policy_sha256": {
                BASE: spec["initial_adapter_sha256"],
                NEW: manifest["plan"]["adapter_sha256"],
                ARCHIVED: ARCHIVED_RANK8_SHA256,
            },
            "groups": len(groups),
            "draws_per_problem": selection.HOLDOUT_DRAWS,
            "group_order": list(by_case),
            "primary_comparison": PRIMARY,
            "arms": {
                arm: {
                    **count,
                    "exact_rate": count["correct"] / count["draws"],
                    "parse_rate": count["parsed"] / count["draws"],
                    "exact_among_parsed": count["correct"] / count["parsed"]
                    if count["parsed"]
                    else None,
                }
                for arm, count in counts.items()
            },
            "paired": contrasts,
            "inference": {**inference, "adjustment": "Holm_two_reproduction_comparisons"},
            "archived_rank8_against_a56": {
                "published_score_sha256": ARCHIVED_SCORE_SHA256,
                "verified_regrade": True,
                "paired": historical["paired"]["r8_minus_a56"],
            },
            "archived_rank8_token_agreement": {
                "identical_tokens": sum(archived[key][0] == arms[NEW][key][0] for key in slots),
                "identical_tokens_and_forced_close": sum(
                    archived[key] == arms[NEW][key] for key in slots
                ),
            },
            "draws": [
                {
                    "example_id": eid,
                    "sample": i,
                    **{arm: rows[eid, i] for arm, rows in grades.items()},
                }
                for eid, i in slots
            ],
        }
        student._require(
            file_sha(complete) == capture_sha, "New capture changed during exact scoring"
        )
        student._confirm(out / "report.json", result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--release-sha256")
    args = parser.parse_args()
    result = score(args.root, args.release_sha256)
    print(result["paired"], flush=True)


if __name__ == "__main__":
    main()
