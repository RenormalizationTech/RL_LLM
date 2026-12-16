"""Freeze a reference-free, controlled-verbalization subset of official ToTTo.

Use official train as the main input and pass official dev as acceptance_path
to reserve development data for acceptance. With a single input, all three
campaign splits come from that file. No sentence annotation is consumed.

Student JSON arrays use {case_id, prompt, band}. Public judge arrays add
candidate and observation_id. Both views use the same parent case_id.
The observation IDs join to the expected verdicts in the private file.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import unicodedata
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, unquote, urlsplit

VERSION = "totto-facts-v1"
SPLITS = ("train", "screen", "acceptance")
BANDS = (2, 3, 4)
FAMILIES = ("faithful", "omission", "swap", "invent", "invariant_paraphrase", "wrong_column")
Cell = tuple[int, int]
Record = dict[str, Any]

ANSWER_PROTOCOL = """Describe all highlighted cells, one claim per line.
Use either of these sentence forms, with the exact row ID and JSON-quoted column and value:
For row R3, "Medal" is "Gold".
"Gold" is listed under "Medal" for row R3.
Line order is free. Use each highlighted cell once and include no other text."""

_JSON_STRING = r'"(?:[^"\\\x00-\x1f]|\\(?:["\\/bfnrt]|u[0-9a-fA-F]{4}))*"'
_ROW_ID = r"R[1-9][0-9]*"
_DIRECT = re.compile(rf"For row ({_ROW_ID}), ({_JSON_STRING}) is ({_JSON_STRING})\.")
_INVERTED = re.compile(rf"({_JSON_STRING}) is listed under ({_JSON_STRING}) for row ({_ROW_ID})\.")


@dataclass(frozen=True)
class Fact:
    row: str
    column: str
    value: str


@dataclass(frozen=True)
class Score:
    format_valid: bool
    correct: int
    missing: int
    extra: int
    exact: bool


@dataclass(frozen=True)
class Dataset:
    students: dict[str, list[Record]]
    judges: dict[str, list[Record]]
    private: dict[str, Record]
    metadata: Record


@dataclass(frozen=True)
class _Case:
    case_id: str
    pages: tuple[str, ...]
    table_id: str
    source: Record
    facts: tuple[Fact, ...]
    swap: Fact
    invented: Fact
    wrong_column: Fact
    wrong_column_index: int


class _Skip(ValueError):
    pass


def _encode(data: Any) -> bytes:
    payload = json.dumps(data, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return (payload + "\n").encode()


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _identity(*parts: Any) -> str:
    return _sha(_encode(parts))


def _text(value: Any) -> str:
    if not isinstance(value, str):
        raise _Skip("invalid_text")
    return unicodedata.normalize("NFC", " ".join(value.split()))


def _displayable(value: str, limit: int) -> bool:
    return (
        bool(value)
        and len(value) <= limit
        and not any(unicodedata.category(char).startswith("C") for char in value)
    )


def _page_keys(record: Record, page: str) -> tuple[str, ...]:
    title = _text(page.replace("_", " ")).casefold()
    keys = {"title:" + title}
    url = record.get("table_webpage_url")
    if isinstance(url, str):
        try:
            parts = urlsplit(url)
        except ValueError:
            raise _Skip("invalid_page_url") from None
        path = unquote(parts.path)
        if path.startswith("/wiki/"):
            wiki_title = path.removeprefix("/wiki/")
        elif path == "/w/index.php":
            wiki_title = parse_qs(parts.query).get("title", [""])[0]
        else:
            wiki_title = ""
        if wiki_title and parts.hostname in {"en.wikipedia.org", "en.m.wikipedia.org"}:
            keys.add("title:" + _text(wiki_title.replace("_", " ")).casefold())
    return tuple(sorted(keys))


def _answer(facts: Sequence[Fact], *, inverted: bool = False) -> str:
    lines = []
    for fact in facts:
        column = json.dumps(fact.column, ensure_ascii=False)
        value = json.dumps(fact.value, ensure_ascii=False)
        if inverted:
            lines.append(f"{value} is listed under {column} for row {fact.row}.")
        else:
            lines.append(f"For row {fact.row}, {column} is {value}.")
    return "\n".join(lines)


def _parse_answer(answer: str) -> list[Fact] | None:
    if len(answer) > 8192 or not answer.strip():
        return None
    facts = []
    for line in answer.strip().splitlines():
        direct = _DIRECT.fullmatch(line.strip())
        if direct:
            row, column, value = direct.groups()
        else:
            inverted = _INVERTED.fullmatch(line.strip())
            if not inverted:
                return None
            value, column, row = inverted.groups()
        facts.append(Fact(row, json.loads(column), json.loads(value)))
    return facts


def score_answer(answer: str, expected_facts: Sequence[Fact | Mapping[str, str]]) -> Score:
    """Score a candidate independently of the judge and probe construction."""
    expected = {fact if isinstance(fact, Fact) else Fact(**fact) for fact in expected_facts}
    if len(expected) not in BANDS or len(expected) != len(expected_facts):
        raise ValueError("Expected two to four unique target facts")
    if len({(fact.row, fact.column) for fact in expected}) != len(expected):
        raise ValueError("Expected one value per highlighted row and column")
    proposed = _parse_answer(answer)
    if proposed is None:
        return Score(False, 0, len(expected), 0, False)
    correct = len(expected.intersection(proposed))
    missing = len(expected) - correct
    extra = len(proposed) - correct
    return Score(True, correct, missing, extra, missing == extra == 0)


def _invent(value: str, all_values: set[str]) -> str:
    # Keep the surrounding value and alter one digit or letter when possible.
    for index in reversed(range(len(value))):
        char = value[index]
        alphabet = next(
            (
                chars
                for chars in (
                    "0123456789",
                    "abcdefghijklmnopqrstuvwxyz",
                    "ABCDEFGHIJKLMNOPQRSTUVWXYZ",
                )
                if char in chars
            ),
            "",
        )
        if not alphabet:
            continue
        for replacement in alphabet[alphabet.index(char) + 1 :] + alphabet[: alphabet.index(char)]:
            candidate = value[:index] + replacement + value[index + 1 :]
            if candidate.casefold() not in all_values:
                return candidate
    raise _Skip("no_invented_value")


def _highlights(record: Record, table: list[Any]) -> list[Cell]:
    raw = record.get("highlighted_cells")
    if not isinstance(raw, list):
        raise _Skip("invalid_highlights")
    cells = set()
    for cell in raw:
        if (
            not isinstance(cell, list)
            or len(cell) != 2
            or any(type(index) is not int for index in cell)
        ):
            raise _Skip("invalid_highlights")
        row, column = cell
        if (
            not 0 <= row < len(table)
            or not isinstance(table[row], list)
            or not 0 <= column < len(table[row])
        ):
            raise _Skip("invalid_highlights")
        cells.add((row, column))
    # A highlighted column header is already available as context.
    data_cells = sorted((row, column) for row, column in cells if row != 0)
    if len(data_cells) not in BANDS:
        raise _Skip("fact_count")
    return data_cells


def _table_values(table: list[Any]) -> list[list[str]]:
    if not isinstance(table[0], list) or not 2 <= len(table[0]) <= 16:
        raise _Skip("table_size")
    width = len(table[0])
    values = []
    for row_index, row in enumerate(table):
        if not isinstance(row, list) or len(row) != width:
            raise _Skip("non_rectangular_or_spanned")
        row_values = []
        for cell in row:
            if not isinstance(cell, dict):
                raise _Skip("invalid_cell")
            if any(
                type(cell.get(field)) is not int or cell[field] != 1
                for field in ("row_span", "column_span")
            ):
                raise _Skip("non_rectangular_or_spanned")
            if cell.get("is_header") is not (row_index == 0):
                raise _Skip("not_single_header")
            row_values.append(_text(cell.get("value")))
        values.append(row_values)
    return values


def _case(record: Record, seed: str) -> _Case:
    table = record.get("table")
    if not isinstance(table, list) or not 3 <= len(table) <= 100:
        raise _Skip("table_size")
    highlights = _highlights(record, table)
    values = _table_values(table)
    headers = values[0]
    if any(not _displayable(header, 80) for header in headers) or len(
        {header.casefold() for header in headers}
    ) != len(headers):
        raise _Skip("ambiguous_header")

    page = _text(record.get("table_page_title"))
    section = _text(record.get("table_section_title", ""))
    if not _displayable(page, 200) or (section and not _displayable(section, 200)):
        raise _Skip("invalid_context")
    pages = _page_keys(record, page)
    table_id = _identity([[value.casefold() for value in row] for row in values])
    selection_key = (seed, pages, table_id, highlights)
    # Keep the first column for row context plus every highlighted column.
    projected = {0, *(column for _, column in highlights)}
    if len(projected) == 1:
        projected.add(1)
    columns = sorted(projected)
    visible_rows = {
        row
        for row in range(1, len(values))
        if all(_displayable(values[row][column], 120) for column in columns)
    }
    target_rows = {row for row, _ in highlights}
    if not target_rows <= visible_rows:
        raise _Skip("invalid_target_row")

    distractors = {}
    for row, column in highlights:
        target_value = values[row][column].casefold()
        options = [
            other
            for other in visible_rows - target_rows
            if values[other][column].casefold() != target_value
        ]
        if not options:
            raise _Skip("no_same_column_distractor")
        distractors[row, column] = min(
            options, key=lambda other: _identity("distractor", selection_key, row, column, other)
        )

    def row_id(row: int) -> str:
        return f"R{row}"

    shown_rows = sorted(target_rows.union(distractors.values()))
    source = {
        "page_title": page,
        "section_title": section,
        "columns": [headers[column] for column in columns],
        "rows": [
            {"row": row_id(row), "values": [values[row][column] for column in columns]}
            for row in shown_rows
        ],
        "highlighted": [
            {"row": row_id(row), "column": headers[column]} for row, column in highlights
        ],
    }
    if len(_encode(source)) > 4000:
        raise _Skip("source_size")

    facts = tuple(
        Fact(row_id(row), headers[column], values[row][column]) for row, column in highlights
    )
    wrong_options = [
        (index, other)
        for index, (row, column) in enumerate(highlights)
        for other in columns
        if other != column and values[row][other].casefold() != values[row][column].casefold()
    ]
    if not wrong_options:
        raise _Skip("no_wrong_column")
    wrong_index, other_column = min(
        wrong_options, key=lambda option: _identity("wrong-column", selection_key, option)
    )
    wrong_fact = facts[wrong_index]
    wrong_column = Fact(wrong_fact.row, headers[other_column], wrong_fact.value)
    pivot = int(_identity("pivot", selection_key), 16) % len(facts)
    row, column = highlights[pivot]
    swap = Fact(row_id(row), headers[column], values[distractors[row, column]][column])
    all_values = {value.casefold() for table_row in values for value in table_row}
    invented = Fact(row_id(row), headers[column], _invent(values[row][column], all_values))
    # Include complete table identity even when two source projections are equal.
    case_id = _identity(VERSION, pages, table_id, source)
    return _Case(case_id, pages, table_id, source, facts, swap, invented, wrong_column, wrong_index)


def _read_jsonl(path: Path, seed: str) -> tuple[list[_Case], Record]:
    digest = hashlib.sha256()
    skipped: Counter[str] = Counter()
    cases = []
    line_count = 0
    with path.open("rb") as stream:
        for line_count, line in enumerate(stream, 1):
            digest.update(line)
            try:
                record = json.loads(line)
            except (ValueError, RecursionError) as exc:
                raise ValueError(f"{path}:{line_count}: invalid JSONL record") from exc
            if not isinstance(record, dict):
                raise ValueError(f"{path}:{line_count}: expected a JSON object")
            try:
                cases.append(_case(record, seed))
            except _Skip as exc:
                skipped[str(exc)] += 1
    return cases, {
        "file": path.name,
        "sha256": digest.hexdigest(),
        "lines": line_count,
        "eligible": len(cases),
        "skipped": dict(skipped),
    }


def _component_ids(cases: Sequence[_Case]) -> dict[str, str]:
    """Group transitively over page aliases and full-table fingerprints."""
    parents: dict[str, str] = {}

    def root(key: str) -> str:
        parents.setdefault(key, key)
        while parents[key] != key:
            parents[key] = parents[parents[key]]
            key = parents[key]
        return key

    for case in cases:
        keys = (*case.pages, "table:" + case.table_id)
        for key in keys[1:]:
            left, right = sorted((root(keys[0]), root(key)))
            parents[right] = left
    return {case.case_id: root(case.pages[0]) for case in cases}


def _student_prompt(source: Record) -> str:
    return f"{ANSWER_PROTOCOL}\n\nSource JSON\n{_encode(source).decode().rstrip()}"


def judge_input(source: Record, candidate: str, case_id: str, observation_id: str) -> Record:
    """Build the public judge row for a frozen probe or a new student answer."""
    return {
        "case_id": case_id,
        "observation_id": observation_id,
        "prompt": _student_prompt(source),
        "candidate": candidate,
        "band": len(source["highlighted"]),
    }


def _probes(case: _Case, seed: str) -> list[Record]:
    pivot = next(
        index
        for index, fact in enumerate(case.facts)
        if (fact.row, fact.column) == (case.swap.row, case.swap.column)
    )
    before, after = case.facts[:pivot], case.facts[pivot + 1 :]
    wrong = case.wrong_column_index
    # Use the same arrangement for direct claims in all four base conditions.
    candidates = (
        _answer(case.facts),
        _answer(before + after),
        _answer(before + (case.swap,) + after),
        _answer(before + (case.invented,) + after),
        _answer(tuple(reversed(case.facts)), inverted=True),
        _answer(case.facts[:wrong] + (case.wrong_column,) + case.facts[wrong + 1 :]),
    )
    probes = []
    for family, candidate in zip(FAMILIES, candidates, strict=True):
        score = score_answer(candidate, case.facts)
        probes.append(
            {
                "case_id": case.case_id,
                "observation_id": _identity("probe", seed, case.case_id, family),
                "family": family,
                "candidate": candidate,
                "verdict": "pass" if score.exact else "fail",
                "score": asdict(score),
            }
        )
    return probes


def _select(
    pools: dict[int, dict[str, _Case]],
    components: dict[str, str],
    seed: str,
    quota: int | None,
) -> list[_Case]:
    ordered = {
        band: iter(
            sorted(pools[band].values(), key=lambda case: _identity("select", seed, case.case_id))
        )
        for band in BANDS
    }
    rarest_first = sorted(BANDS, key=lambda band: len(pools[band]))
    used: set[str] = set()
    selected = []
    while quota is None or len(selected) < quota * len(BANDS):
        group = []
        for band in rarest_first:
            case = next(
                (case for case in ordered[band] if components[case.case_id] not in used), None
            )
            if case is None:
                return selected
            group.append(case)
            used.add(components[case.case_id])
        selected.extend(group)
    return selected


def build_dataset(
    path: str | Path,
    *,
    acceptance_path: str | Path | None = None,
    seed: str = VERSION,
    per_stratum: int | Mapping[str, int] | None = None,
) -> Dataset:
    """Build balanced splits in memory. A quota applies to each band in its split.

    Each selected case uses a distinct page/table component. With no quota,
    selection continues in balanced rounds. An explicit quota fails closed on
    shortfall and can differ by split.
    """
    if isinstance(per_stratum, int):
        quotas = dict.fromkeys(SPLITS, per_stratum)
    else:
        quotas = dict(per_stratum or {})
    if any(
        split not in SPLITS or type(quota) is not int or quota < 1
        for split, quota in quotas.items()
    ):
        raise ValueError("Quotas must be positive integers keyed by train, screen, or acceptance")

    main, main_stats = _read_jsonl(Path(path), seed)
    acceptance: list[_Case] = []
    inputs = {"main": main_stats}
    if acceptance_path is not None:
        acceptance, inputs["acceptance"] = _read_jsonl(Path(acceptance_path), seed)
    components = _component_ids(main + acceptance)
    reserved = {components[case.case_id] for case in acceptance}
    pools: dict[str, dict[int, dict[str, _Case]]] = {
        split: {band: {} for band in BANDS} for split in SPLITS
    }
    held_out_from_main = 0
    for case in main:
        component = components[case.case_id]
        if component in reserved:
            held_out_from_main += 1
            continue
        bucket = int(_identity("split", seed, component), 16) % 100
        if acceptance_path is None:
            split = "train" if bucket < 60 else "screen" if bucket < 80 else "acceptance"
        else:
            split = "train" if bucket < 75 else "screen"
        pools[split][len(case.facts)][case.case_id] = case
    for case in acceptance:
        pools["acceptance"][len(case.facts)][case.case_id] = case

    available = {split: {str(band): len(pools[split][band]) for band in BANDS} for split in SPLITS}
    students: dict[str, list[Record]] = {}
    judges: dict[str, list[Record]] = {}
    private: dict[str, Record] = {}
    for split in SPLITS:
        quota = quotas.get(split)
        selected = _select(pools[split], components, seed, quota)
        selected_per_band = len(selected) // len(BANDS)
        if selected_per_band < (quota or 1):
            raise ValueError(
                f"{split} selected {selected_per_band} distinct groups per band, "
                f"need {quota or 1}. "
                f"Available cases before group deduplication: {available[split]}"
            )
        students[split] = []
        judges[split] = []
        private[split] = {"cases": [], "probes": []}
        for case in selected:
            students[split].append(
                {
                    "case_id": case.case_id,
                    "prompt": _student_prompt(case.source),
                    "band": len(case.facts),
                }
            )
            private[split]["cases"].append(
                {
                    "case_id": case.case_id,
                    "page_keys": list(case.pages),
                    "table_id": case.table_id,
                    "source": case.source,
                    "source_sha256": _sha(_encode(case.source)),
                    "facts": [asdict(fact) for fact in case.facts],
                }
            )
            for probe in _probes(case, seed):
                judges[split].append(
                    judge_input(
                        case.source, probe["candidate"], case.case_id, probe["observation_id"]
                    )
                )
                private[split]["probes"].append(probe)
        # Opaque ID order keeps pairings and family order out of the judge feed.
        students[split].sort(key=lambda row: row["case_id"])
        judges[split].sort(key=lambda row: row["observation_id"])
        private[split]["cases"].sort(key=lambda row: row["case_id"])
        private[split]["probes"].sort(key=lambda row: row["observation_id"])

    return Dataset(
        students,
        judges,
        private,
        {
            "seed": seed,
            "inputs": inputs,
            "main_records_reserved_for_acceptance": held_out_from_main,
            "available": available,
            "selected": {
                split: dict(Counter(str(row["band"]) for row in students[split]))
                for split in SPLITS
            },
        },
    )


def write_bundle(dataset: Dataset, root: str | Path) -> str:
    """Write a new bundle and return the manifest SHA-256 to pin externally.

    The manifest is the completion marker. Private files live under private/
    with owner-only access. A bundle directory cannot be overwritten.
    """
    directory = Path(root)
    directory.mkdir(parents=True, exist_ok=False)
    (directory / "private").mkdir(mode=0o700)
    hashes = {}
    for split in SPLITS:
        for filename, data in (
            (f"student-{split}.json", dataset.students[split]),
            (f"public-{split}.json", dataset.judges[split]),
            (f"private/{split}.json", dataset.private[split]),
        ):
            payload = _encode(data)
            with (directory / filename).open("xb") as stream:
                stream.write(payload)
            hashes[filename] = _sha(payload)
    manifest = _encode(
        {
            "version": VERSION,
            "module_sha256": _sha(Path(__file__).read_bytes()),
            "metadata": dataset.metadata,
            "files": hashes,
        }
    )
    with (directory / "manifest.json").open("xb") as stream:
        stream.write(manifest)
    return _sha(manifest)


def load_bundle(
    root: str | Path, manifest_sha256: str, *, split: str, view: str = "student"
) -> list[Record] | Record:
    """Verify the pinned manifest and one requested view before decoding it."""
    if split not in SPLITS or view not in {"student", "judge", "private"}:
        raise ValueError("Unknown bundle split or view")
    directory = Path(root)
    manifest_bytes = (directory / "manifest.json").read_bytes()
    if _sha(manifest_bytes) != manifest_sha256:
        raise ValueError("Bundle manifest SHA-256 mismatch")
    manifest = json.loads(manifest_bytes)
    if manifest["version"] != VERSION:
        raise ValueError("Unsupported bundle version")
    if view == "private":
        filename = f"private/{split}.json"
    else:
        prefix = "public" if view == "judge" else "student"
        filename = f"{prefix}-{split}.json"
    payload = (directory / filename).read_bytes()
    if _sha(payload) != manifest["files"][filename]:
        raise ValueError(f"Bundle file SHA-256 mismatch: {filename}")
    return json.loads(payload)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("jsonl", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--acceptance-jsonl", type=Path)
    parser.add_argument("--seed", default=VERSION)
    for split in SPLITS:
        parser.add_argument(f"--{split}-per-stratum", type=int)
    args = parser.parse_args()
    quotas = {
        split: getattr(args, f"{split}_per_stratum")
        for split in SPLITS
        if getattr(args, f"{split}_per_stratum") is not None
    }
    dataset = build_dataset(
        args.jsonl, acceptance_path=args.acceptance_jsonl, seed=args.seed, per_stratum=quotas
    )
    manifest_sha256 = write_bundle(dataset, args.output)
    print(json.dumps({"manifest_sha256": manifest_sha256, **dataset.metadata}, sort_keys=True))


if __name__ == "__main__":
    main()
