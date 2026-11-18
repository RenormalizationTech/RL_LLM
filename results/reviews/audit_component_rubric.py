"""Private software trace audit; not an AIF reward backend or truth certifier."""

import hashlib
import itertools
import json
from dataclasses import dataclass
from fractions import Fraction as F
from pathlib import Path


@dataclass(frozen=True)
class Trace:
    gold: tuple[F, ...]
    essential: tuple[int, ...] = ()
    secondary: tuple[int, ...] = ()
    mandatory: tuple[int, ...] = ()
    symmetry: tuple[tuple[int, int], ...] = ()
    alternatives: tuple[tuple[F, ...], ...] = ()
    binary: bool = False

    def __post_init__(self):
        assert 0 < len(self.gold) <= 30
        assert not set(self.essential).intersection(self.secondary)
        assert all(self.gold[i] for i in (*self.essential, *self.secondary))
        assert all(len(value) == len(self.gold) for value in self.alternatives)


def grade(trace: Trace, candidate: tuple[F, ...]) -> tuple[int, str]:
    """Pure exact predicate audit on supplied certified/manual software values."""
    assert len(candidate) == len(trace.gold)
    assert all(type(value) is F for value in candidate)
    if candidate == trace.gold:
        return 4, "entire_final_exact"
    if any(candidate[i] != trace.gold[i] for i in trace.mandatory):
        return 0, "mandatory_identity"
    if any(candidate[a] != candidate[b] for a, b in trace.symmetry):
        return 0, "asymmetric_matrix"
    if any(value * truth < 0 for value, truth in zip(candidate, trace.gold, strict=True)):
        return 0, "opposite_sign"
    if any(value and not truth for value, truth in zip(candidate, trace.gold, strict=True)):
        return 0, "required_zero_or_spurious"
    if candidate in trace.alternatives:
        return 0, "declared_wrong_alternative"
    if trace.binary or not trace.essential:
        return 0, "binary_or_no_informative_core"
    count = sum(candidate[i] == trace.gold[i] for i in trace.essential)
    total = len(trace.essential)
    if count == 0:
        return 0, "no_essential_exact"
    if count == total:
        wrong = [i for i in trace.secondary if candidate[i] != trace.gold[i]]
        if wrong and all(candidate[i] * trace.gold[i] > 0 for i in wrong):
            return 3, "essential_exact_secondary_magnitude"
        return 0, "secondary_omission_or_unsupported_error"
    if any(candidate[i] != trace.gold[i] for i in trace.secondary):
        return 0, "partial_core_secondary_inexact"
    return (
        (1, "partial_core_at_most_third") if 3 * count <= total else (2, "partial_core_over_third")
    )


def sw_alternatives(gold: tuple[F, ...]) -> tuple[tuple[F, ...], ...]:
    values = set()
    for permutation in ((0, 1), (1, 0)):
        for signs in itertools.product((-1, 1), repeat=2):
            value = tuple(
                F(signs[i] * signs[j]) * gold[4 * k + 2 * permutation[i] + permutation[j]]
                for k in range(3)
                for i in range(2)
                for j in range(2)
            )
            if value != gold:
                values.add(value)
    return tuple(sorted(values))


def main() -> None:
    design_path = Path("results/reviews/judge_fixture_software_design.json")
    design = json.loads(design_path.read_text())
    for name, expected in design["source_pins"].items():
        assert hashlib.sha256(Path(name).read_bytes()).hexdigest() == expected
    plan = design["software_anchor_check_plan"]
    rows = []

    def check(name: str, trace: Trace, candidate: tuple[F, ...], expected: int) -> None:
        ticks, reason = grade(trace, candidate)
        assert ticks == expected, (name, ticks, expected, reason)
        rows.append({"case": name, "ticks": ticks, "reason": reason})

    for key, essential in (("P1_nonzero_cubic", (2,)), ("P1_diagonal_zero_e2", ())):
        source = plan[key]
        trace = Trace(tuple(map(F, source["truth"])), essential, (1,), (0,))
        for index, case in enumerate(source["cases"]):
            check(
                f"{key}-{index}",
                trace,
                tuple(map(F, case["candidate"])),
                int(F(str(case["score"])) * 4),
            )
    source = plan["SW_degenerate_retained_general_vd"]
    baseline = tuple(map(F, (0, 0, 0, 0, 1, 0, 0, -1)))
    gold = baseline + tuple(map(F, ("-1/2", "-1", "-1", "-2")))
    trace = Trace(
        gold, (8, 9, 11), (4, 7), (0, 1, 2, 3), ((1, 2), (5, 6), (9, 10)), sw_alternatives(gold)
    )
    for index, case in enumerate(source["cases"]):
        a1 = tuple(F(value) for row in case.get("A1", [["1", "0"], ["0", "-1"]]) for value in row)
        candidate = baseline[:4] + a1 + tuple(F(value) for row in case["A2"] for value in row)
        check(f"SW-{index}", trace, candidate, int(F(str(case["score"])) * 4))
    keys = tuple((p, q) for p in range(5) for q in range(5 - p))
    named = ((2, 2), (1, 1), (0, 0))
    values = dict(zip(named, map(F, plan["normal_a2_adagger2"]["truth"]), strict=True))
    normal_gold = tuple(values.get(key, F(0)) for key in keys)
    commuting = tuple(F(key == (2, 2)) for key in keys)
    normal = Trace(
        normal_gold,
        tuple(keys.index(key) for key in ((1, 1), (0, 0))),
        (keys.index((2, 2)),),
        alternatives=(commuting,),
    )
    for index, case in enumerate(plan["normal_a2_adagger2"]["cases"]):
        values = dict(zip(named, map(F, case["candidate"]), strict=True))
        check(
            f"normal-{index}",
            normal,
            tuple(values.get(key, F(0)) for key in keys),
            int(F(str(case["score"])) * 4),
        )
    empty = Trace(tuple(F(0) for _ in keys))
    check("normal-zero-exact", empty, empty.gold, 4)
    check("normal-zero-spurious", empty, tuple(F(key == (0, 0)) for key in keys), 0)
    # Finite signed-basis alternative that otherwise appears to earn .75.
    symmetric_gold = tuple(map(F, (0, 0, 0, 0, 1, 0, 0, 2, -1, -1, -1, -1)))
    alternative = tuple(map(F, (0, 0, 0, 0, 2, 0, 0, 1, -1, -1, -1, -1)))
    special = Trace(
        symmetric_gold,
        (8, 9, 11),
        (4, 7),
        (0, 1, 2, 3),
        ((1, 2), (5, 6), (9, 10)),
        sw_alternatives(symmetric_gold),
    )
    check("synthetic-coordinate-wrong-basis", special, alternative, 0)
    coincident = Trace(symmetric_gold, alternatives=(symmetric_gold,))
    check("exact-first-overrides-coincident-alternative", coincident, symmetric_gold, 4)
    boson = json.loads(Path("results/reviews/boson_reference_fixtures.json").read_text())
    hpkeys = tuple((eta, p, q) for eta in range(2) for p, q in keys)
    for fixture in boson["fixtures"]:
        if fixture["id"] not in ("hp_plus", "hp_minus"):
            continue

        def vector(terms):
            values = {
                (term["eta_power"], term["p"], term["q"]): F(term["coefficient"]) for term in terms
            }
            return tuple(values.get(key, F(0)) for key in hpkeys)

        hp = Trace(vector(fixture["expected_terms"]), binary=True)
        check(fixture["id"] + "-exact", hp, hp.gold, 4)
        for mutation in fixture["mutations"]:
            check(fixture["id"] + "-wrong-order", hp, vector(mutation["candidate_terms"]), 0)
    record = {
        "status": "passed",
        "cases": rows,
        "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "design_sha256": hashlib.sha256(design_path.read_bytes()).hexdigest(),
        "physics_groups_generated": 0,
        "production_rows_opened": False,
        "model_calls": 0,
        "package_files_changed": False,
        "limits": (
            "Pure Fraction-vector predicate audit only; not arbitrary-expression parsing, "
            "independent truth certification, full fixture builder or runtime AIF reward"
        ),
    }
    Path("results/reviews/component_rubric_trace_audit.json").write_text(
        json.dumps(record, indent=2) + "\n"
    )
    print(json.dumps({"status": "passed", "trace_cases": len(rows)}, indent=2))


if __name__ == "__main__":
    main()
