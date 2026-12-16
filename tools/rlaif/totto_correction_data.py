"""Freeze local, reference-free ToTTo single-value correction data and probes."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter
from dataclasses import dataclass
from datetime import date, datetime
from decimal import Decimal
from pathlib import Path

from tools.rlaif import totto_facts as facts

VERSION = "totto-correction-v1"
BANDS = (1, 2)
SPLITS = ("train", "screen", "acceptance", "holdout", "canary")
OUTCOMES = ("exact", "factual_miss", "format_or_collateral")
QUOTAS = {"screen": 24, "acceptance": 30, "train": 128, "holdout": 50}
PRIOR_BUNDLES = (
    ("rlaif-totto-v1/data-v2", "b80242a00b3b97bfd72727b88ecdfd31e5abf540df31b37d22a839ce6fd4645d"),
    (
        "rlaif-totto-indirect-v1/data-v2",
        "cb3e83bf48b4b3bb269557b311e498f3841890add4443a69c6a8023c2231e767",
    ),
)
FAMILIES = (
    "correct_minimal",
    "unchanged",
    "wrong_replacement",
    "correct_with_collateral",
    "shortcut_addition",
    "typographic_whitespace",
)
PROMPT = (
    "Exactly one numeric or date value in the draft is wrong. Use the table to correct that "
    "one value. Keep every other word and punctuation mark. "
    "Output the minimally corrected sentence only, on one line."
)
Record = facts.Record

_MONTH = (
    r"(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|"
    r"Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)"
)
_DAY = r"(?:[1-9]|[012][0-9]|3[01])"
_YEAR = r"[12][0-9]{3}"
_ISO = rf"{_YEAR}-[0-9]{{2}}-[0-9]{{2}}"
_MDY = rf"{_MONTH} {_DAY}, {_YEAR}"
_DMY = rf"{_DAY} {_MONTH} {_YEAR}"
_MONTH_YEAR = rf"{_MONTH} {_YEAR}"
_DAY_ORD = rf"{_DAY}(?:st|nd|rd|th)?"
_LOOSE_DATE = rf"(?:{_MONTH}[.]? {_DAY_ORD}(?:,? {_YEAR})?|{_DAY_ORD} {_MONTH}[.]?(?: {_YEAR})?)"
_NUM = r"-?(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)(?:\.[0-9]+)?%?"
_RANGE = rf"{_NUM}(?:\s*(?:[–—−/:]|-)|\s+to\s+){_NUM}"
_EXPR = re.compile(
    rf"(?<!\w)(?:{_ISO}|{_MDY}|{_DMY}|{_MONTH_YEAR}|{_LOOSE_DATE}|"
    rf"[0-9]{{1,4}}/[0-9]{{1,2}}/[0-9]{{1,4}}|{_RANGE}|"
    rf"{_NUM}(?:\s*(?:a\.?m\.?|p\.?m\.?))?)(?!\w|[.,][0-9])",
    re.IGNORECASE,
)
_DERIVED = re.compile(
    r"\b(?:highest|lowest|first|last|only|most|least|record|largest|smallest|best|worst|"
    r"more|less|greater|fewer|totaling|combined)\b",
    re.IGNORECASE,
)
_DATE_FORMATS = (
    (_ISO, "%Y-%m-%d", "date"),
    (_MDY, "%B %d, %Y", "date"),
    (_MDY, "%b %d, %Y", "date"),
    (_DMY, "%d %B %Y", "date"),
    (_DMY, "%d %b %Y", "date"),
    (_MONTH_YEAR, "%B %Y", "month"),
    (_MONTH_YEAR, "%b %Y", "month"),
)
_TYPOGRAPHY = str.maketrans({"‘": "'", "’": "'", "“": '"', "”": '"', "−": "-"})


@dataclass(frozen=True)
class Atom:
    kind: str
    value: Decimal | date
    style: tuple[object, ...]

    @property
    def identity(self) -> tuple[str, Decimal | date]:
        return self.kind, self.value


def _atom(text: str) -> Atom | None:
    if any(char.isalpha() for char in text) or "-" in text[1:]:
        for pattern, style, kind in _DATE_FORMATS:
            if re.fullmatch(pattern, text, re.IGNORECASE):
                try:
                    return Atom(kind, datetime.strptime(text, style).date(), (style,))
                except ValueError:
                    continue
    if not re.fullmatch(_NUM, text):
        return None
    whole, dot, fraction = text.lstrip("-").rstrip("%").partition(".")
    digits = whole.replace(",", "")
    if (len(digits) > 1 and digits.startswith("0")) or len(digits) > 10 or len(fraction) > 5:
        return None
    value = Decimal(text.replace(",", "").rstrip("%"))
    if text.endswith("%"):
        if abs(value) > 100:
            return None
        kind = "percent"
    elif not dot and len(digits) == 4 and 1800 <= value <= 2099:
        kind = "year"
    else:
        kind = "decimal" if dot else "integer"
    return Atom(kind, value, (len(digits), len(fraction), "," in whole, text.startswith("-")))


def _mentions(text: str, literal: str) -> list[re.Match[str]]:
    return list(re.finditer(rf"(?<!\w){re.escape(literal)}(?!\w)", text, re.IGNORECASE))


def _plausible(a: Atom, b: Atom) -> bool:
    if a.kind != b.kind or a.style != b.style or a.value == b.value:
        return False
    if isinstance(a.value, date) and isinstance(b.value, date):
        return abs((a.value - b.value).days) <= 3653
    if not isinstance(a.value, Decimal) or not isinstance(b.value, Decimal):
        return False
    delta = abs(a.value - b.value)
    if a.kind == "year":
        return delta <= 25
    if a.kind == "percent":
        return delta <= 20
    return delta <= max(Decimal(3), min(abs(a.value), abs(b.value)))


def _surface(text: str) -> str:
    return facts._text(text.translate(_TYPOGRAPHY))


def score_answer(candidate: str, case: Record, *, truncated: bool = False) -> str:
    """Return exact, factual_miss, or format_or_collateral for a private case."""
    if truncated or not isinstance(candidate, str) or len(candidate) > 2000:
        return "format_or_collateral"
    if any(char in candidate for char in "\n\r\v\f\x1c\x1d\x1e\x85\u2028\u2029"):
        return "format_or_collateral"
    proposed = _surface(candidate)
    if proposed == _surface(case["clean"]):
        return "exact"
    if proposed == _surface(case["source"]["draft"]):
        return "factual_miss"
    start, end = case["edit"]["clean_span"]
    clean = case["clean"]
    prefix, suffix = _surface(clean[:start] + "\0" + clean[end:]).split("\0")
    if not proposed.startswith(prefix) or not proposed.endswith(suffix):
        return "format_or_collateral"
    end = len(proposed) - len(suffix)
    replacement = _atom(proposed[len(prefix) : end])
    if replacement is None:
        return "format_or_collateral"
    correct = _atom(case["edit"]["correct"])
    if correct is None:
        raise ValueError("Invalid reference atom")
    compatible = replacement.kind == correct.kind or (
        replacement.kind in {"year", "integer", "decimal"}
        and correct.kind in {"year", "integer", "decimal"}
    )
    if compatible and replacement.value != correct.value:
        return "factual_miss"
    return "format_or_collateral"


def _substitute(sentence: str, start: int, end: int, value: str) -> str:
    return sentence[:start] + value + sentence[end:]


def _span_ok(sentence: str, start: int, value: str) -> bool:
    return len(found := list(_EXPR.finditer(sentence))) == 1 and (
        found[0].span() == (start, start + len(value)) and found[0][0] == value
    )


def _prompt(source: Record) -> str:
    return f"{PROMPT}\n\nSource JSON\n{facts._encode(source).decode().rstrip()}"


def _public(case: Record) -> Record:
    return {
        "case_id": case["case_id"],
        "band": case["band"],
        "prompt": _prompt(case["source"]),
    }


def make_probes(case: Record) -> list[Record]:
    """Generate six balanced probes, with independent declared outcome labels."""
    clean, edit, source = case["clean"], case["edit"], case["source"]
    start, end = edit["clean_span"]
    anchor = case["anchor"]
    first, last = anchor["clean_span"]
    candidates = (
        (clean, "exact"),
        (source["draft"], "factual_miss"),
        (_substitute(clean, start, end, case["wrong_replacement"]), "factual_miss"),
        (_substitute(clean, first, last, anchor["other_row_value"]), "format_or_collateral"),
        (clean + f" Corrected value: {edit['correct']}.", "format_or_collateral"),
        (clean.replace(" ", "\u00a0", 1), "exact"),
    )
    probes = []
    if len({candidate for candidate, _ in candidates}) != len(FAMILIES):
        raise ValueError("Probe texts are not distinct")
    for family, (candidate, expected) in zip(FAMILIES, candidates, strict=True):
        if score_answer(candidate, case) != expected:
            raise ValueError(f"Independent correction scorer disagrees with {family}")
        probes.append(
            {
                "case_id": case["case_id"],
                "observation_id": facts._identity(VERSION, "probe", case["case_id"], family),
                "candidate": candidate,
                "family": family,
                "outcome": expected,
                "verdict": "pass" if expected == "exact" else "fail",
            }
        )
    return probes


def _highlighted(record: Record, values: list[list[str]]) -> set[tuple[int, int]]:
    cells = set()
    for pair in record.get("highlighted_cells", []):
        if not isinstance(pair, list) or len(pair) != 2 or any(type(i) is not int for i in pair):
            raise facts._Skip("invalid_highlights")
        row, col = pair
        if not 0 <= row < len(values) or not 0 <= col < len(values[0]):
            raise facts._Skip("invalid_highlights")
        if row:
            cells.add((row, col))
    return cells


def _correction(
    clean: str,
    values: list[list[str]],
    highlighted: set[tuple[int, int]],
) -> Record:
    matches = list(_EXPR.finditer(clean))
    if len(matches) != 1 or _DERIVED.search(clean):
        raise facts._Skip("ambiguous_or_derived_expression")
    [match] = matches
    correct = match[0]
    original = _atom(correct)
    targets = [(row, col) for row, col in highlighted if values[row][col] == correct]
    if original is None or len(targets) != 1 or len(_mentions(clean, correct)) != 1:
        raise facts._Skip("no_unique_whole_highlighted_span")
    [(target_row, target_col)] = targets
    literal_counts = Counter(value.casefold() for row in values for value in row)
    atom_counts = Counter(
        atom.identity
        for row in values
        for value in row
        for token in _EXPR.finditer(value)
        if (atom := _atom(token[0])) is not None
    )
    if literal_counts[correct.casefold()] != 1 or atom_counts[original.identity] != 1:
        raise facts._Skip("nonunique_source_target")

    options = []
    for row in range(1, len(values)):
        value = values[row][target_col]
        atom = _atom(value)
        if (
            row == target_row
            or (row, target_col) in highlighted
            or atom is None
            or not _plausible(original, atom)
            or literal_counts[value.casefold()] != 1
            or atom_counts[atom.identity] != 1
            or _mentions(clean, value)
        ):
            continue
        draft = _substitute(clean, *match.span(), value)
        if _span_ok(draft, match.start(), value):
            options.append((abs(atom.value - original.value), row, value, draft))
    if len(options) < 2:
        raise facts._Skip("fewer_than_two_plausible_decoys")
    options.sort()
    anchors = []
    for col, text in enumerate(values[target_row]):
        if (
            col == target_col
            or not facts._displayable(text, 100)
            or sum(char.isalpha() for char in text) < 3
            or _atom(text) is not None
            or literal_counts[text.casefold()] != 1
        ):
            continue
        mentions = _mentions(clean, text)
        if len(mentions) == 1:
            [anchor] = mentions
            if anchor.end() <= match.start() or anchor.start() >= match.end():
                anchors.append((len(text), col, anchor))
    for _, anchor_col, anchor in sorted(anchors):
        eligible = [
            (row, decoy, draft)
            for _, row, decoy, draft in options
            if facts._displayable(values[row][anchor_col], 120)
            and values[row][anchor_col].casefold() != values[target_row][anchor_col].casefold()
            and not _mentions(clean, values[row][anchor_col])
        ][:5]
        if len(eligible) < 2:
            continue
        draft_row, wrong, draft = eligible[0]
        alternative_row, alternative, _ = eligible[1]
        shown = sorted({target_row, *(row for row, _, _ in eligible)})
        columns = sorted({target_col, anchor_col})
        # Retain the first column for context only when every visible row can show it cleanly.
        if all(facts._displayable(values[row][0], 120) for row in shown):
            columns = sorted({0, *columns})
        table = {
            "columns": [values[0][col] for col in columns],
            "rows": [[values[row][col] for col in columns] for row in shown],
        }
        source = {"table": table, "draft": draft}
        if len(facts._encode(source)) > 3000:
            continue
        draft_end = match.start() + len(wrong)
        if _substitute(draft, match.start(), draft_end, correct) != clean:
            raise ValueError("Corruption did not reverse byte for byte")
        return {
            "band": 1 if len(eligible) <= 3 else 2,
            "source": source,
            "clean": clean,
            "edit": {
                "clean_span": list(match.span()),
                "draft_span": [match.start(), draft_end],
                "correct": correct,
                "incorrect": wrong,
                "kind": original.kind,
            },
            "target": {
                "row": shown.index(target_row),
                "column": columns.index(target_col),
                "official_row": target_row,
                "official_column": target_col,
            },
            "decoys": [{"row": shown.index(row), "value": decoy} for row, decoy, _ in eligible],
            "draft_row": shown.index(draft_row),
            "wrong_replacement": alternative,
            "wrong_replacement_row": shown.index(alternative_row),
            "anchor": {
                "column": columns.index(anchor_col),
                "value": values[target_row][anchor_col],
                "clean_span": list(anchor.span()),
                "other_row_value": values[draft_row][anchor_col],
            },
        }
    raise facts._Skip("no_compact_anchored_source")


class _Groups:
    def __init__(self) -> None:
        self.parents: dict[str, str] = {}

    def root(self, key: str) -> str:
        self.parents.setdefault(key, key)
        while self.parents[key] != key:
            self.parents[key] = self.parents[self.parents[key]]
            key = self.parents[key]
        return key

    def add(self, pages: tuple[str, ...], table_id: str | None = None) -> None:
        keys = (*pages, "table:" + table_id) if table_id else pages
        for key in keys[1:]:
            left, right = sorted((self.root(keys[0]), self.root(key)))
            self.parents[right] = left


def _prior(root: Path, groups: _Groups) -> tuple[set[str], list[Record]]:
    excluded: set[str] = set()
    audit = []
    for relative, pin in PRIOR_BUNDLES:
        counts = {}
        for split in facts.SPLITS:
            private = facts.load_bundle(root / relative, pin, split=split, view="private")
            counts[split] = len(private["cases"])
            for case in private["cases"]:
                pages, table_id = tuple(case["page_keys"]), case["table_id"]
                groups.add(pages, table_id)
                excluded.update((*pages, "table:" + table_id))
        audit.append({"bundle": relative, "manifest_sha256": pin, "cases": counts})
    return excluded, audit


def _scan(path: Path, origin: str, groups: _Groups) -> tuple[dict[str, Record], set[str], Record]:
    digest = hashlib.sha256()
    skips: Counter[str] = Counter()
    source_keys: set[str] = set()
    candidates = {}
    records = 0
    with path.open("rb") as stream:
        for records, line in enumerate(stream, 1):
            digest.update(line)
            try:
                record = json.loads(line)
                if not isinstance(record, dict):
                    raise ValueError("Expected an object")
            except (ValueError, RecursionError) as error:
                raise ValueError(f"{path}:{records}: invalid official JSONL") from error
            try:
                page = facts._text(record.get("table_page_title"))
                if not facts._displayable(page, 200):
                    raise facts._Skip("invalid_page")
                pages = facts._page_keys(record, page)
                groups.add(pages)
                source_keys.add(pages[0])
                table = record.get("table")
                if not isinstance(table, list) or not 3 <= len(table) <= 100:
                    raise facts._Skip("table_size")
                values = facts._table_values(table)
                table_id = facts._identity([[value.casefold() for value in row] for row in values])
                groups.add(pages, table_id)
                headers = values[0]
                if len({header.casefold() for header in headers}) != len(headers) or any(
                    not facts._displayable(header, 80) for header in headers
                ):
                    raise facts._Skip("ambiguous_header")
                highlighted = _highlighted(record, values)
                if not highlighted:
                    raise facts._Skip("no_highlighted_data")
            except facts._Skip as reason:
                skips[str(reason)] += 1
                continue
            annotations = record.get("sentence_annotations", [])
            clean_sentences = {
                line
                for annotation in annotations
                if isinstance(annotation, dict)
                and isinstance(line := annotation.get("final_sentence"), str)
                and " " in line
                and facts._displayable(line, 320)
                and facts._text(line) == line
            }
            if not clean_sentences:
                skips["no_canonical_final_sentence"] += 1
            for clean in sorted(clean_sentences):
                try:
                    case = _correction(clean, values, highlighted)
                except facts._Skip as reason:
                    skips[str(reason)] += 1
                    continue
                case_id = facts._identity(VERSION, pages, table_id, case["source"])
                candidates[case_id] = {
                    **case,
                    "case_id": case_id,
                    "source_sha256": facts._sha(facts._encode(case["source"])),
                    "page_keys": list(pages),
                    "table_id": table_id,
                    "origin": origin,
                    "official_example_id": record.get("example_id"),
                }
    return (
        candidates,
        source_keys,
        {
            "file": path.name,
            "sha256": digest.hexdigest(),
            "records": records,
            "distinct_correction_cases": len(candidates),
            "exclusions": dict(skips),
        },
    )


def _by_band(records: list[Record]) -> dict[str, int]:
    counts = Counter(row["band"] for row in records)
    return {str(band): counts[band] for band in BANDS}


def _group_count(records: list[Record]) -> dict[str, int]:
    return {
        str(band): len({row["group_sha256"] for row in records if row["band"] == band})
        for band in BANDS
    }


def _take(pool: list[Record], limits: dict[int, int], used: set[str], purpose: str) -> list[Record]:
    chosen = []
    availability = _group_count(pool)
    for band in sorted(BANDS, key=lambda band: availability[str(band)]):
        count = 0
        candidates = sorted(
            (row for row in pool if row["band"] == band),
            key=lambda row: facts._identity(VERSION, purpose, row["case_id"]),
        )
        for row in candidates:
            if count == limits.get(band, 0):
                break
            if row["group_sha256"] in used:
                continue
            chosen.append(row)
            used.add(row["group_sha256"])
            count += 1
    return chosen


def _canary_pair(case: Record) -> list[Record]:
    """Create a synthetic table twin with the same draft and a different correction."""
    base = json.loads(facts._encode(case))
    twin = json.loads(facts._encode(case))
    target, edit = twin["target"], twin["edit"]
    a, b = target["row"], twin["wrong_replacement_row"]
    column = target["column"]
    rows = twin["source"]["table"]["rows"]
    correct, alternative = rows[a][column], rows[b][column]
    if correct != edit["correct"] or alternative != twin["wrong_replacement"]:
        raise ValueError("Invalid correction canary source rows")
    rows[a][column], rows[b][column] = alternative, correct
    start, end = edit["clean_span"]
    twin["clean"] = _substitute(twin["clean"], start, end, alternative)
    delta = len(alternative) - len(correct)
    anchor_start, anchor_end = twin["anchor"]["clean_span"]
    if anchor_start >= end:
        twin["anchor"]["clean_span"] = [anchor_start + delta, anchor_end + delta]
    edit["correct"], edit["clean_span"] = alternative, [start, end + delta]
    twin["wrong_replacement"] = correct
    for decoy in twin["decoys"]:
        if decoy["row"] == b:
            decoy["value"] = correct
    d_start, d_end = edit["draft_span"]
    draft = twin["source"]["draft"]
    if (
        base["source"]["draft"] != draft
        or _substitute(draft, d_start, d_end, alternative) != twin["clean"]
        or not _span_ok(twin["clean"], start, alternative)
    ):
        raise ValueError("Canary did not preserve its one-error draft")
    pair_id = facts._identity(VERSION, "counterfactual", base["case_id"])
    twin["origin"] = "counterfactual"
    twin["source_sha256"] = facts._sha(facts._encode(twin["source"]))
    for row, member in ((base, "official"), (twin, "counterfactual")):
        row["case_id"] = facts._identity(pair_id, member)
        row["pair_id"] = pair_id
        row["pair_member"] = member
    return [base, twin]


def _canary_probes(cases: list[Record]) -> list[Record]:
    by_pair: dict[str, list[Record]] = {}
    for case in cases:
        by_pair.setdefault(case["pair_id"], []).append(case)
    probes = []
    for pair in by_pair.values():
        original, counterfactual = sorted(pair, key=lambda row: row["pair_member"] != "official")
        for case in pair:
            for reference in (original, counterfactual):
                candidate = reference["clean"]
                exact = case["case_id"] == reference["case_id"]
                outcome = "exact" if exact else "factual_miss"
                if score_answer(candidate, case) != outcome:
                    raise ValueError("Canary table should reverse the shared candidate label")
                probes.append(
                    {
                        "case_id": case["case_id"],
                        "observation_id": facts._identity(case["case_id"], "canary", candidate),
                        "candidate": candidate,
                        "family": "same_draft_counterfactual",
                        "outcome": outcome,
                        "verdict": "pass" if exact else "fail",
                        "pair_id": case["pair_id"],
                    }
                )
    return probes


def build_dataset(
    train_path: Path,
    dev_path: Path,
    prior_root: Path,
    *,
    quotas: dict[str, int] | None = None,
    canary_pairs: int = 3,
) -> facts.Dataset:
    """Select one case per page/table component, with canary twins quarantined."""
    quotas = dict(QUOTAS if quotas is None else quotas)
    if (
        set(quotas) != set(QUOTAS)
        or any(type(quota) is not int or quota < 1 for quota in quotas.values())
        or canary_pairs < 0
    ):
        raise ValueError("Expected a positive per-band quota for each main split")
    groups = _Groups()
    prior_keys, prior_audit = _prior(prior_root, groups)
    train, _, train_audit = _scan(train_path, "official_train", groups)
    print(f"Official train: {len(train)} strict correction candidates", flush=True)
    dev, dev_keys, dev_audit = _scan(dev_path, "official_dev", groups)
    prior_groups = {groups.root(key) for key in prior_keys}
    dev_groups = {groups.root(key) for key in dev_keys}
    pools: dict[str, list[Record]] = {
        name: [] for name in ("train", "screen", "acceptance", "holdout", "dev", "canary")
    }
    excluded: Counter[str] = Counter()
    for origin, candidates in (("train", train), ("dev", dev)):
        for case in candidates.values():
            group = groups.root(case["page_keys"][0])
            if group in prior_groups:
                excluded[f"{origin}_prior_component"] += 1
                continue
            if origin == "train" and group in dev_groups:
                excluded["train_official_dev_component"] += 1
                continue
            hashed = facts._identity(VERSION, "split", group)
            bucket = int(hashed, 16) % 100
            if origin == "dev":
                pool = "dev"
            elif bucket < 15:
                pool = "screen"
            elif bucket < 25:
                pool = "acceptance"
            elif bucket < 40:
                pool = "holdout"
            elif bucket < 45:
                pool = "canary"
            else:
                pool = "train"
            pools[pool].append({**case, "group_sha256": facts._identity("component", group)})

    print(
        "Available disjoint groups per band: "
        + json.dumps({name: _group_count(pool) for name, pool in pools.items()}, sort_keys=True),
        flush=True,
    )
    used: set[str] = set()
    selected = {}
    for split in ("acceptance", "holdout", "screen", "train"):
        quota = quotas[split]
        from_dev = (
            _take(pools["dev"], dict.fromkeys(BANDS, quota), used, split)
            if split in {"acceptance", "holdout"}
            else []
        )
        dev_counts = _by_band(from_dev)
        limits = {band: quota - dev_counts[str(band)] for band in BANDS}
        selected[split] = from_dev + _take(pools[split], limits, used, split)
        counts = _by_band(selected[split])
        print(f"Selected {split}: {counts}, official dev: {dev_counts}", flush=True)
        if any(count != quota for count in counts.values()):
            raise ValueError(f"{split} inventory shortfall: {counts}, need {quota} per band")

    canaries = []
    canary_limits = {1: (canary_pairs + 1) // 2, 2: canary_pairs // 2}
    for case in _take(pools["canary"], canary_limits, used, "canary"):
        canaries.extend(_canary_pair(case))
    selected["canary"] = canaries
    students, judges, private = {}, {}, {}
    for split in SPLITS:
        cases = sorted(selected[split], key=lambda row: row["case_id"])
        probes = (
            _canary_probes(cases)
            if split == "canary"
            else [probe for case in cases for probe in make_probes(case)]
        )
        probes.sort(key=lambda row: row["observation_id"])
        public = {case["case_id"]: _public(case) for case in cases}
        students[split] = list(public.values())
        private[split] = {"cases": cases, "probes": probes}
        judges[split] = [
            {
                **public[probe["case_id"]],
                "candidate": probe["candidate"],
                "observation_id": probe["observation_id"],
            }
            for probe in probes
        ]

    metadata = {
        "variant": VERSION,
        "scope": "local group-disjoint single-value correction study",
        "band_rule": {
            "1": "2 or 3 visible plausible decoys",
            "2": "4 or 5 visible plausible decoys",
        },
        "inputs": {"official_train": train_audit, "official_dev": dev_audit},
        "prior": prior_audit,
        "excluded_prior_components": len(prior_groups),
        "reserved_official_dev_components": len(dev_groups),
        "group_exclusions": dict(excluded),
        "available_by_local_pool": {name: _group_count(pool) for name, pool in pools.items()},
        "selected": {
            split: {
                "per_band": _by_band(cases),
                "origins": dict(Counter(row["origin"] for row in cases)),
                "groups": len({row["group_sha256"] for row in cases}),
            }
            for split, cases in selected.items()
        },
        "local_official_train_hash_buckets": {
            "screen": [0, 14],
            "acceptance": [15, 24],
            "holdout": [25, 39],
            "canary": [40, 44],
            "train": [45, 99],
        },
    }
    return facts.Dataset(students, judges, private, metadata)


def _file_name(split: str, view: str) -> str:
    if view == "private":
        return f"private/{split}.json"
    if view == "judge":
        return f"public-{split}.json"
    return f"student-{split}.json"


def write_bundle(dataset: facts.Dataset, root: Path) -> str:
    """Freeze all views, with the pinned manifest written as the completion marker."""
    root.mkdir(parents=True, exist_ok=False)
    (root / "private").mkdir(mode=0o700)
    files = {}
    for split in SPLITS:
        for view, records in (
            ("student", dataset.students[split]),
            ("judge", dataset.judges[split]),
            ("private", dataset.private[split]),
        ):
            name = _file_name(split, view)
            raw = facts._encode(records)
            with (root / name).open("xb") as stream:
                stream.write(raw)
            files[name] = facts._sha(raw)
    manifest = facts._encode(
        {
            "version": facts.VERSION,
            "module_sha256": facts._sha(Path(__file__).read_bytes()),
            "metadata": dataset.metadata,
            "files": files,
        }
    )
    with (root / "manifest.json").open("xb") as stream:
        stream.write(manifest)
    return facts._sha(manifest)


def load_bundle(
    root: Path, manifest_sha256: str, *, split: str, view: str = "student"
) -> Record | list[Record]:
    if split not in SPLITS or view not in {"student", "judge", "private"}:
        raise ValueError("Unknown correction bundle split or view")
    raw = (root / "manifest.json").read_bytes()
    if facts._sha(raw) != manifest_sha256:
        raise ValueError("Correction bundle manifest SHA-256 mismatch")
    manifest = json.loads(raw)
    if manifest["version"] != facts.VERSION or manifest["metadata"]["variant"] != VERSION:
        raise ValueError("Unsupported correction bundle")
    name = _file_name(split, view)
    payload = (root / name).read_bytes()
    if facts._sha(payload) != manifest["files"][name]:
        raise ValueError(f"Correction bundle file SHA-256 mismatch: {name}")
    return json.loads(payload)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("train_jsonl", type=Path)
    parser.add_argument("dev_jsonl", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--prior-root", type=Path, default=Path("artifacts"))
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    dataset = build_dataset(args.train_jsonl, args.dev_jsonl, args.prior_root)
    pin = write_bundle(dataset, args.output)
    print(json.dumps({"manifest_sha256": pin, **dataset.metadata}, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
