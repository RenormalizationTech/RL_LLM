"""Synthetic coverage of grouped allocation and its metadata-only CLI."""

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

from cmt_rl.sft_split import OVERLAP_REASON, SPLITS, Counts, Manifest, allocate_split, load_manifest


def _item(
    item_id: str,
    *,
    group_id: str | None = None,
    topic: str = "spin",
    answer_type: str = "scalar",
    reasons: tuple[str, ...] = (),
    overlap: bool = False,
) -> dict[str, object]:
    return {
        "benchmark": "cmphysbench",
        "item_id": item_id,
        "group_id": group_id or item_id,
        "topic": topic,
        "answer_type": answer_type,
        "exclusion_reasons": list(reasons),
        "overlaps_cmt_benchmark": overlap,
    }


def _manifest(items: list[dict[str, object]]) -> dict[str, object]:
    return {
        "schema_version": 1,
        "sources": {
            "cmphysbench": {"revision": "a" * 40, "files": {"releases/items.json": "b" * 64}},
            "cmt_benchmark": {"revision": "c" * 40, "files": {"data/eval.json": "d" * 64}},
        },
        "items": items,
    }


def test_deterministic_joint_stratification() -> None:
    items = [
        _item(f"{topic}-{answer}-{i}", topic=topic, answer_type=answer)
        for topic in ("spin", "bands")
        for answer in ("scalar", "expression")
        for i in range(20)
    ]
    result = allocate_split(Manifest.model_validate(_manifest(items)), seed=123)
    reordered = allocate_split(Manifest.model_validate(_manifest(items[::-1])), seed=123)
    other_seed = allocate_split(Manifest.model_validate(_manifest(items)), seed=456)
    assert result == reordered
    assert result.partitions != other_seed.partitions
    assert result.input_counts == result.eligible_counts == Counts(80, 80)
    assert result.excluded_counts == Counts(0, 0)
    assert result.assigned_counts == {
        "train": Counts(48, 48),
        "validation": Counts(12, 12),
        "test": Counts(20, 20),
    }
    assert len(result.strata) == 4
    for stratum in result.strata:
        assert (
            stratum.assigned_items
            == stratum.target_items
            == {
                "train": 12,
                "validation": 3,
                "test": 5,
            }
        )


def test_groups_and_exclusions_reconcile_across_strata() -> None:
    items = [
        _item("a", group_id="related"),
        _item("b", group_id="related", topic="bands", answer_type="expression"),
        _item("c", group_id="external-match", overlap=True),
        _item("d", group_id="external-match", topic="bands", reasons=("unverified",)),
        _item("e", group_id="external-match", reasons=("unverified",)),
        _item("f", reasons=("ineligible",), topic="excluded-only"),
        *[_item(f"single-{i}") for i in range(18)],
    ]
    result = allocate_split(Manifest.model_validate(_manifest(items)), seed=0)
    assert result.input_counts == Counts(24, 21)
    assert result.eligible_counts == Counts(20, 19)
    assert result.excluded_counts == Counts(4, 2)
    assert result.exclusions_by_reason == {
        OVERLAP_REASON: Counts(3, 1),
        "unverified": Counts(3, 1),
        "ineligible": Counts(1, 1),
    }
    assert result.exclusions[0].reasons_by_item == {
        "c": [OVERLAP_REASON],
        "d": ["unverified"],
        "e": ["unverified"],
    }
    groups = [group for split in SPLITS for group in result.partitions[split]]
    assert len({group.group_id for group in groups}) == len(groups) == 19
    assert next(group.item_ids for group in groups if group.group_id == "related") == ["a", "b"]
    assert {item for group in groups for item in group.item_ids} == {
        "a",
        "b",
        *(f"single-{i}" for i in range(18)),
    }
    assert sum(s.input_items for s in result.strata) == 24
    assert sum(s.excluded_items for s in result.strata) == 4
    for split in SPLITS:
        assert sum(s.assigned_items[split] for s in result.strata) == (
            result.assigned_counts[split].items
        )


def test_infeasible_quotas_and_empty_eligible_pool_are_reported() -> None:
    items = [_item(f"item-{i}", group_id="big") for i in range(20)]
    result = allocate_split(Manifest.model_validate(_manifest(items)), seed=0)
    assert result.target_items == {"train": 12, "validation": 3, "test": 5}
    assert result.assigned_counts == {
        "train": Counts(20, 1),
        "validation": Counts(0, 0),
        "test": Counts(0, 0),
    }
    items[0]["overlaps_cmt_benchmark"] = True
    result = allocate_split(Manifest.model_validate(_manifest(items)), seed=0)
    assert result.excluded_counts == Counts(20, 1)
    assert all(not partition for partition in result.partitions.values())
    assert all(not target for target in result.target_items.values())


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("prompt", "synthetic content"),
        ("benchmark", "cmt_benchmark"),
        ("overlaps_cmt_benchmark", "false"),
        ("topic", ""),
        ("exclusion_reasons", "unverified"),
    ],
)
def test_reject_content_external_rows_and_malformed_metadata(field: str, value: object) -> None:
    with pytest.raises(ValueError, match=field):
        Manifest.model_validate(_manifest([{**_item("one"), field: value}]))


def test_requires_audit_markers_and_rejects_duplicate_ids() -> None:
    missing = _item("one")
    del missing["overlaps_cmt_benchmark"]
    with pytest.raises(ValueError, match="overlaps_cmt_benchmark"):
        Manifest.model_validate(_manifest([missing]))
    duplicate = Manifest.model_validate(_manifest([_item("one"), _item("one", group_id="two")]))
    with pytest.raises(ValueError, match="duplicate item ID"):
        allocate_split(duplicate, seed=0)


@pytest.mark.parametrize("version", [True, 1.0, "1", 2])
def test_requires_integer_schema_version_one(version: object) -> None:
    with pytest.raises(ValueError, match="schema_version"):
        Manifest.model_validate({**_manifest([]), "schema_version": version})


@pytest.mark.parametrize(
    "bad_pin",
    [
        {"revision": "main", "files": {"data.json": "a" * 64}},
        {"revision": "a" * 40, "files": {"data.json": "bad"}},
        {"revision": "a" * 40, "files": {}},
        {"revision": "a" * 40, "files": {"../data.json": "a" * 64}},
    ],
)
def test_requires_immutable_source_pins(bad_pin: dict[str, object]) -> None:
    value = _manifest([])
    value["sources"] = {"cmphysbench": bad_pin, "cmt_benchmark": bad_pin}
    with pytest.raises(ValueError, match="sources"):
        Manifest.model_validate(value)


def test_loader_rejects_hash_mismatch_and_duplicate_json_keys() -> None:
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        load_manifest(b"arbitrary bytes", expected_sha256="0" * 64)
    raw = b'{"schema_version":1,"schema_version":1}'
    with pytest.raises(ValueError, match="duplicate JSON key"):
        load_manifest(raw, expected_sha256=hashlib.sha256(raw).hexdigest())


def test_cli_writes_pinned_report_and_refuses_overwrite(tmp_path: Path) -> None:
    value = _manifest([_item("only"), _item("overlap", overlap=True)])
    raw = json.dumps(value).encode()
    source = tmp_path / "metadata.json"
    source.write_bytes(raw)
    destination = tmp_path / "split.json"
    digest = hashlib.sha256(raw).hexdigest()
    args = [
        sys.executable,
        "-m",
        "cmt_rl.sft_split",
        "--input",
        str(source),
        "--input-sha256",
        digest,
        "--seed",
        "19",
        "--output",
        str(destination),
    ]
    subprocess.run(args, check=True, capture_output=True, text=True)
    written = destination.read_bytes()
    report = json.loads(written)
    assert report["input_sha256"] == digest
    assert report["sources"] == value["sources"]
    assert report["partitions"]["train"] == [{"group_id": "only", "item_ids": ["only"]}]
    assert report["exclusions_by_reason"] == {OVERLAP_REASON: {"groups": 1, "items": 1}}
    duplicate = subprocess.run(args, check=False, capture_output=True, text=True)
    assert duplicate.returncode == 2
    assert destination.read_bytes() == written
