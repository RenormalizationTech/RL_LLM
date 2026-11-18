"""Compile reviewed software anchors/pilots into portable canonical exclusions."""

import hashlib
import json
import re
from fractions import Fraction
from itertools import product
from pathlib import Path
from typing import cast

from cmt_rl.dataset_keys import Family, canonical_json, leakage_group_id
from cmt_rl.dataset_protocol import ExclusionGroup, ExclusionRegistry, ExclusionSource, Problem
from cmt_rl.operator_development import OperatorDevelopmentExample
from cmt_rl.p1_development import DevelopmentExample
from cmt_rl.sw_development import SWDevelopmentExample
from cmt_verifier.operator_contracts import OperatorProblem, WeightedWord
from cmt_verifier.p1_contracts import P1Problem, RationalComplex, exact
from cmt_verifier.sw_contracts import SWProblem

SOURCES = (
    ("p1-anchors", "results/reviews/p1_reference_fixtures.json", "p1"),
    ("sw-anchors", "results/reviews/sw_reference_fixtures.json", "sw"),
    ("boson-anchors", "results/reviews/boson_reference_fixtures.json", "normal_order"),
    ("accepted-p1-pilot", "artifacts/t3/pilot-v2/private.jsonl", "p1"),
    ("accepted-sw-pilot", "artifacts/t4/pilot/private.jsonl", "sw"),
    ("accepted-operator-pilot", "artifacts/t5/pilot/private.jsonl", "normal_order"),
)


def _complex(text: str) -> RationalComplex:
    match = re.fullmatch(r"(-?[0-9]+) ([+-]) I", text)
    return (
        RationalComplex(real=exact(Fraction(match[1])), imag=exact(1 if match[2] == "+" else -1))
        if match
        else RationalComplex(real=exact(Fraction(text)))
    )


def compile_software_exclusions(root: Path) -> ExclusionRegistry:
    sources = []
    groups: dict[str, Family] = {}
    for name, path, family in SOURCES:
        raw = (
            root / path
        ).read_bytes()  # Missing accepted evidence is an error, never silently skipped.
        problems: list[Problem] = []
        if "pilot" in name:
            for line in raw.decode().splitlines():
                if family == "p1":
                    problems.append(DevelopmentExample.model_validate_json(line).problem)
                elif family == "sw":
                    problems.append(SWDevelopmentExample.model_validate_json(line).problem)
                else:
                    problems.append(OperatorDevelopmentExample.model_validate_json(line).problem)
        else:
            for fixture in json.loads(raw)["fixtures"]:
                if family == "p1":
                    d = len(fixture["h0_diagonal"])
                    problems.append(
                        P1Problem(
                            problem_id=fixture["id"],
                            dimension=d,
                            basis=tuple(f"b{i}" for i in range(d)),
                            h0_diagonal=tuple(exact(Fraction(x)) for x in fixture["h0_diagonal"]),
                            v=tuple(tuple(_complex(x) for x in row) for row in fixture["v"]),
                            target=fixture["target"],
                        )
                    )
                elif family == "sw":
                    d = len(fixture["h0_diagonal"])
                    problems.append(
                        SWProblem(
                            problem_id=fixture["id"],
                            dimension=d,
                            basis=tuple(f"b{i}" for i in range(d)),
                            h0_diagonal=tuple(exact(Fraction(x)) for x in fixture["h0_diagonal"]),
                            v=tuple(tuple(exact(Fraction(x)) for x in row) for row in fixture["v"]),
                            retained=tuple(fixture["retained"]),
                        )
                    )
                else:
                    task = "normal_order" if fixture["task"] == "normal_order" else fixture["id"]
                    problems.append(
                        OperatorProblem.model_validate(
                            {
                                "problem_id": fixture["id"],
                                "task": task,
                                "input_terms": tuple(
                                    WeightedWord.model_validate(
                                        {
                                            "word": tuple(term["word"]),
                                            "coefficient": exact(Fraction(term["coefficient"])),
                                        }
                                    )
                                    for term in fixture.get("input_terms", [])
                                ),
                            }
                        )
                    )
        keys = []
        for problem in problems:
            key = leakage_group_id(problem)
            actual_family: Family = (
                "hp_demo"
                if isinstance(problem, OperatorProblem) and problem.task != "normal_order"
                else cast(Family, family)
            )
            groups[key] = actual_family
            keys.append(key)
        sources.append(
            ExclusionSource(
                name=name, sha256=hashlib.sha256(raw).hexdigest(), groups=tuple(sorted(set(keys)))
            )
        )
    exhaustive = []
    for length in range(5):
        for word in product(("a", "adag"), repeat=length):
            problem = OperatorProblem(
                problem_id="exhaustive",
                task="normal_order",
                input_terms=(WeightedWord.model_validate({"coefficient": exact(1), "word": word}),),
            )
            key = leakage_group_id(problem)
            groups[key] = "normal_order"
            exhaustive.append(key)
    # T5's published zero-cancellation anchor already supplies the zero group.
    sources.append(
        ExclusionSource(
            name="all-31-bounded-single-words",
            sha256=hashlib.sha256(canonical_json(exhaustive).encode()).hexdigest(),
            groups=tuple(sorted(set(exhaustive))),
        )
    )
    inspected_path = root / "results/reviews/t6_advisor_inspected_groups.json"
    inspected_raw = inspected_path.read_bytes()
    inspected = json.loads(inspected_raw)
    keys = []
    for row in inspected["groups"]:
        groups[row["leakage_group_id"]] = row["family"]
        keys.append(row["leakage_group_id"])
    sources.append(
        ExclusionSource(
            name="t6-advisor-inspected-groups",
            sha256=hashlib.sha256(inspected_raw).hexdigest(),
            groups=tuple(sorted(set(keys))),
        )
    )
    return ExclusionRegistry(
        sources=tuple(sources),
        groups=tuple(
            ExclusionGroup(family=groups[key], leakage_group_id=key) for key in sorted(groups)
        ),
    )


def extend_inspection_exclusions(
    registry: ExclusionRegistry, paths: tuple[Path, ...]
) -> ExclusionRegistry:
    """Freeze explicit software inspection inventories/journals as exclusion sources.

    Paths are provided by the operator, never discovered or extended until a quota
    passes. JSON inventories include failed builds; JSONL journals retain test
    inputs even when a test fails before a build can return an inventory.
    """
    from cmt_rl.dataset_protocol import InspectionInventory
    from cmt_rl.p1_development import _reject_config_constant, _unique_config_object

    sources = list(registry.sources)
    groups = {row.leakage_group_id: row.family for row in registry.groups}
    names = {source.name for source in sources}
    for path in paths:
        name = path.as_posix()
        if name in names:
            raise ValueError("Duplicate inspection source")
        raw = path.read_bytes()
        if path.suffix == ".jsonl":
            rows = tuple(
                ExclusionGroup.model_validate(
                    json.loads(
                        line,
                        object_pairs_hook=_unique_config_object,
                        parse_constant=_reject_config_constant,
                    )
                )
                for line in raw.decode().splitlines()
            )
        else:
            inventory = InspectionInventory.from_json(raw.decode())
            if inventory.purpose == "sealed_generation_provenance":
                raise ValueError(
                    "Successful sealed generation is provenance, not a software exclusion"
                )
            if inventory.purpose == "pending_sealed_pool_inspection":
                raise ValueError("Pending sealed pool requires recovery or explicit retirement")
            rows = inventory.groups
        for row in rows:
            previous = groups.get(row.leakage_group_id)
            if previous is not None and previous != row.family:
                raise ValueError("Conflicting inspection group family")
            groups[row.leakage_group_id] = row.family
        sources.append(
            ExclusionSource(
                name=name,
                sha256=hashlib.sha256(raw).hexdigest(),
                groups=tuple(sorted({row.leakage_group_id for row in rows})),
            )
        )
        names.add(name)
    return ExclusionRegistry(
        sources=tuple(sources),
        groups=tuple(
            ExclusionGroup(family=groups[key], leakage_group_id=key) for key in sorted(groups)
        ),
    )
