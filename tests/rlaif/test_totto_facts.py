from __future__ import annotations

import json
from collections import Counter
from copy import deepcopy
from pathlib import Path
from typing import Any

import pytest

from tools.rlaif import totto_facts as totto


def _record(page: str, index: int, band: int) -> dict[str, Any]:
    def cell(value: str, header: bool = False) -> dict[str, Any]:
        return {"value": value, "is_header": header, "row_span": 1, "column_span": 1}

    return {
        "example_id": index,
        "table_page_title": page,
        "table_webpage_url": f"https://en.wikipedia.org/wiki/{page.replace(' ', '_')}",
        "table_section_title": "Final standings",
        "sentence_annotations": [{"final_sentence": "ANNOTATION SENTINEL"}],
        "table": [
            [cell("Team", True), cell('Award "type"', True), cell("Points", True)],
            [cell(f"Team {index}"), cell("Gold\\Silver"), cell("55")],
            [cell(f"Other {index}"), cell("Bronze"), cell("44")],
            [cell(f"Third {index}"), cell("Copper"), cell("22")],
        ],
        "highlighted_cells": [[0, 1], *[[1, 1], [2, 1], [1, 2], [2, 2]][:band]],
    }


def _write(path: Path, records: list[dict[str, Any]]) -> Path:
    path.write_text("".join(json.dumps(record) + "\n" for record in records), encoding="utf-8")
    return path


def test_build_and_freeze_official_jsonl_subset(tmp_path: Path) -> None:
    train_records = [_record(f"Train {i}", i, 2 + i % 3) for i in range(72)]
    dev_records = [_record(f"Dev {i}", 100 + i, 2 + i % 3) for i in range(12)]
    # A copied table connects both page aliases and train and dev transitively.
    copy = deepcopy(dev_records[0])
    copy["table_page_title"] = "Bridge"
    copy["table_webpage_url"] = "https://en.wikipedia.org/wiki/Bridge"
    train_records.extend([copy, _record("Bridge", 500, 2)])
    for i, span in enumerate(("row_span", "column_span"), 1000):
        spanned = _record(f"Span {i}", i, 2)
        spanned["table"][1][1][span] = 2
        train_records.append(spanned)
    multiple_headers = _record("Multiple headers", 1100, 2)
    multiple_headers["table"][1][0]["is_header"] = True
    train_records.append(multiple_headers)
    train = _write(tmp_path / "totto_train_data.jsonl", train_records)
    dev = _write(tmp_path / "totto_dev_data.jsonl", dev_records)

    data = totto.build_dataset(train, acceptance_path=dev, per_stratum=2)
    assert totto.build_dataset(train, acceptance_path=dev, per_stratum=2) == data
    assert data.metadata["main_records_reserved_for_acceptance"] == 2
    assert data.metadata["inputs"]["main"]["skipped"] == {
        "non_rectangular_or_spanned": 2,
        "not_single_header": 1,
    }

    seen_pages: set[str] = set()
    seen_tables: set[str] = set()
    for split in totto.SPLITS:
        assert Counter(row["band"] for row in data.students[split]) == {2: 2, 3: 2, 4: 2}
        cases = {case["case_id"]: case for case in data.private[split]["cases"]}
        probes = {probe["observation_id"]: probe for probe in data.private[split]["probes"]}
        assert Counter(probe["family"] for probe in probes.values()) == dict.fromkeys(
            totto.FAMILIES, 6
        )
        assert len(probes) == 36
        for case in cases.values():
            assert seen_pages.isdisjoint(case["page_keys"])
            assert case["table_id"] not in seen_tables
            seen_pages.update(case["page_keys"])
            seen_tables.add(case["table_id"])
        assert {row["case_id"] for row in data.students[split]} == cases.keys()
        student_prompts = {row["case_id"]: row["prompt"] for row in data.students[split]}
        for row in data.judges[split]:
            assert row.keys() == {"case_id", "observation_id", "prompt", "candidate", "band"}
            probe = probes[row["observation_id"]]
            assert row["case_id"] == probe["case_id"]
            assert row["candidate"] == probe["candidate"]
            assert row["prompt"] == student_prompts[row["case_id"]]
            assert "ANNOTATION SENTINEL" not in row["prompt"]
            assert row["candidate"] not in row["prompt"]
            case = cases[row["case_id"]]
            source = case["source"]
            assert f'"page_title":"{source["page_title"]}"' in row["prompt"]
            assert len(case["facts"]) == row["band"]
            family = probe["family"]
            verdict = probe["score"]
            exact = family in {"faithful", "invariant_paraphrase"}
            assert probe["verdict"] == ("pass" if exact else "fail")
            assert verdict == {
                "format_valid": True,
                "correct": row["band"] - int(not exact),
                "missing": int(not exact),
                "extra": int(not exact and family != "omission"),
                "exact": exact,
            }
            if family in {"swap", "wrong_column", "invent"}:
                expected = {totto.Fact(**fact) for fact in case["facts"]}
                parsed = totto._parse_answer(row["candidate"])
                assert parsed is not None
                [wrong] = set(parsed) - expected
                [original] = expected - set(parsed)
                assert wrong.row == original.row
                value_index = source["columns"].index(wrong.column)
                visible = {r["row"]: r["values"][value_index] for r in source["rows"]}
                if family == "swap":
                    assert wrong.column == original.column
                    assert any(
                        value == wrong.value and key != wrong.row for key, value in visible.items()
                    )
                elif family == "wrong_column":
                    assert wrong.column != original.column and wrong.value == original.value
                    assert visible[wrong.row] != wrong.value
                else:
                    assert wrong.column == original.column and wrong.value not in visible.values()

    root = tmp_path / "frozen"
    pin = totto.write_bundle(data, root)
    assert totto.write_bundle(data, tmp_path / "replica") == pin
    for split in totto.SPLITS:
        assert totto.load_bundle(root, pin, split=split) == data.students[split]
        assert totto.load_bundle(root, pin, split=split, view="judge") == data.judges[split]
        assert totto.load_bundle(root, pin, split=split, view="private") == data.private[split]
    with pytest.raises(FileExistsError):
        totto.write_bundle(data, root)
    with pytest.raises(ValueError, match="manifest SHA-256"):
        totto.load_bundle(root, "0" * 64, split="screen")
    (root / "public-screen.json").write_text("[]", encoding="utf-8")
    with pytest.raises(ValueError, match="file SHA-256"):
        totto.load_bundle(root, pin, split="screen", view="judge")
    assert totto.load_bundle(root, pin, split="screen") == data.students["screen"]


def test_independent_grader_checks_relationships_and_format() -> None:
    expected = [totto.Fact("R1", "Place", "Oslo"), totto.Fact("R2", "Place", 'Lyon "East"')]
    good = '"Lyon \\"East\\"" is listed under "Place" for row R2.\nFor row R1, "Place" is "Oslo".'
    assert totto.score_answer(good, expected) == totto.Score(True, 2, 0, 0, True)
    swapped = good.replace("R1", "R3").replace("R2", "R1").replace("R3", "R2")
    assert totto.score_answer(swapped, expected) == totto.Score(True, 0, 2, 2, False)
    repeated = good + '\nFor row R1, "Place" is "Oslo".'
    assert totto.score_answer(repeated, expected) == totto.Score(True, 2, 0, 1, False)
    assert totto.score_answer(good + "\nLyon outranked Oslo.", expected) == totto.Score(
        False, 0, 2, 0, False
    )
