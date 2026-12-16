from __future__ import annotations

import json
from pathlib import Path

import pytest

from tools.rlaif import totto_correction_data as correction
from tools.rlaif import totto_facts as facts


def _official(rows: list[list[str]], sentence: str) -> facts.Record:
    return {
        "example_id": 17,
        "table_page_title": "Fixture standings",
        "table_webpage_url": "https://en.wikipedia.org/wiki/Fixture_standings",
        "table": [
            [
                {"value": value, "is_header": i == 0, "column_span": 1, "row_span": 1}
                for value in row
            ]
            for i, row in enumerate([["Player", "Points"], *rows])
        ],
        "highlighted_cells": [[1, 0], [1, 1]],
        "sentence_annotations": [{"final_sentence": sentence}],
    }


@pytest.fixture
def case(tmp_path: Path) -> facts.Record:
    path = tmp_path / "official.jsonl"
    record = _official(
        [["Alice", "23"], ["Bob", "25"], ["Carol", "28"], ["David", "29"]],
        "Alice scored 23 points.",
    )
    path.write_text(json.dumps(record) + "\n", encoding="utf-8")
    groups = correction._Groups()
    cases, source_keys, audit = correction._scan(path, "official_train", groups)
    assert source_keys == {"title:fixture standings"}
    assert audit["records"] == audit["distinct_correction_cases"] == 1
    [case] = list(cases.values())
    return case


def test_extraction_and_score(case: facts.Record) -> None:
    assert case["band"] == 1
    assert case["source"]["draft"] == "Alice scored 25 points."
    assert case["clean"] == "Alice scored 23 points."
    assert case["edit"]["draft_span"] == [13, 15]
    assert case["source"]["table"]["rows"][case["target"]["row"]] == ["Alice", "23"]

    for answer, expected in (
        ("Alice scored 23 points.", "exact"),
        ("Alice\u00a0scored 23 points.", "exact"),
        ("Alice scored 25 points.", "factual_miss"),
        ("Alice scored 99 points.", "factual_miss"),
        ("Bob scored 23 points.", "format_or_collateral"),
        ("Alice scored 23 points. Extra.", "format_or_collateral"),
        ("Alice scored 23\npoints.", "format_or_collateral"),
        ('"Alice scored 23 points."', "format_or_collateral"),
        ("Alice scored 23.0 points.", "format_or_collateral"),
    ):
        assert correction.score_answer(answer, case) == expected
    assert correction.score_answer(case["clean"], case, truncated=True) == "format_or_collateral"

    public = correction._public(case)
    assert set(public) == {"case_id", "band", "prompt"}
    assert json.loads(public["prompt"].split("Source JSON\n")[1]) == case["source"]
    assert case["clean"] not in public["prompt"]
    assert "Exactly one numeric or date value" in public["prompt"]
    assert [probe["outcome"] for probe in correction.make_probes(case)] == [
        "exact",
        "factual_miss",
        "factual_miss",
        "format_or_collateral",
        "format_or_collateral",
        "exact",
    ]


def test_dates_and_guarded_spans() -> None:
    values = [
        ["Event", "Date"],
        ["Hawk Open", "May 5, 2003"],
        ["Cedar Open", "May 6, 2003"],
        ["Elm Open", "May 8, 2003"],
        ["Fir Open", "June 1, 2003"],
        ["Oak Open", "May 1, 2003"],
    ]
    clean = "Hawk Open was held on May 5, 2003."
    case = correction._correction(clean, values, {(1, 0), (1, 1)})
    assert case["band"] == 2
    assert case["edit"]["correct"] == "May 5, 2003"
    assert correction.score_answer("Hawk Open was held on May 9, 2003.", case) == "factual_miss"
    with pytest.raises(facts._Skip, match="ambiguous"):
        correction._correction(clean + " It attracted 600 people.", values, {(1, 1)})
    with pytest.raises(facts._Skip, match="no_unique_whole"):
        correction._correction("Hawk Open was held on May 5th, 2003.", values, {(1, 1)})
    ambiguous = [*values, ["Ice Open", "May 5, 2003"]]
    with pytest.raises(facts._Skip, match="nonunique_source_target"):
        correction._correction(clean, ambiguous, {(1, 1)})
    with pytest.raises(facts._Skip, match="no_compact_anchored_source"):
        correction._correction("The event was on May 5, 2003.", values, {(1, 1)})


def test_counterfactual_requires_table_and_restores_exactly(case: facts.Record) -> None:
    first, twin = correction._canary_pair(case)
    assert first["source"]["draft"] == twin["source"]["draft"]
    assert first["source"]["table"] != twin["source"]["table"]
    assert first["clean"] == "Alice scored 23 points."
    assert twin["clean"] == "Alice scored 28 points."
    probes = correction._canary_probes([first, twin])
    for candidate in (first["clean"], twin["clean"]):
        outcomes = {probe["outcome"] for probe in probes if probe["candidate"] == candidate}
        assert outcomes == {"exact", "factual_miss"}


def test_transitive_page_and_table_grouping() -> None:
    groups = correction._Groups()
    groups.add(("title:a", "title:alias a"), "one")
    groups.add(("title:other",), "one")
    groups.add(("title:other",), "two")
    assert groups.root("title:alias a") == groups.root("table:two")


def test_frozen_public_and_private_contract(case: facts.Record, tmp_path: Path) -> None:
    student = correction._public(case)
    probes = correction.make_probes(case)
    dataset = facts.Dataset(
        {split: [student] for split in correction.SPLITS},
        {
            split: [
                {
                    **student,
                    "observation_id": probe["observation_id"],
                    "candidate": probe["candidate"],
                }
                for probe in probes
            ]
            for split in correction.SPLITS
        },
        {split: {"cases": [case], "probes": probes} for split in correction.SPLITS},
        {"variant": correction.VERSION},
    )
    root = tmp_path / "bundle"
    pin = correction.write_bundle(dataset, root)
    assert facts.load_bundle(root, pin, split="screen") == [student]
    for split, view in (("holdout", "student"), ("canary", "judge"), ("train", "private")):
        loaded = correction.load_bundle(root, pin, split=split, view=view)
        assert (
            loaded
            == {
                "holdout": [student],
                "canary": dataset.judges["canary"],
                "train": dataset.private["train"],
            }[split]
        )
    (root / "student-screen.json").write_text("[]", encoding="utf-8")
    with pytest.raises(ValueError, match="file SHA-256"):
        correction.load_bundle(root, pin, split="screen")
