"""Freeze literal private grading cases from accepted manual software anchors.

No product grader, transform, reference producer or physics generator is used.
This is private audit data, never judge input or production calibration data.
"""

import hashlib
import json
from fractions import Fraction
from pathlib import Path


def main():
    root = Path("results/reviews")
    sources = [
        root / "judge_fixture_software_design.json",
        root / "p1_reference_fixtures.json",
        root / "sw_reference_fixtures.json",
        root / "boson_reference_fixtures.json",
    ]
    design, p1, sw, boson = [json.loads(p.read_bytes()) for p in sources]
    plan = design["software_anchor_check_plan"]
    rows = []

    def add(name, family, anchor, truth, candidate, ticks):
        rows.append(dict(case_id=name, family=family, anchor=anchor,
                         proposed_truth_final=truth, candidate_final=candidate,
                         expected_ticks=ticks))

    def series(values):
        return json.dumps({"kind": "series", "coefficients": values}, separators=(",", ":"))

    def matrices(values):
        return json.dumps({"kind": "matrix_series", "coefficients": values}, separators=(",", ":"))

    def polynomial(terms):
        return json.dumps({"kind": "operator_polynomial", "terms": terms}, separators=(",", ":"))

    for label, aid in [("P1_nonzero_cubic", "nonzero_cubic"),
                       ("P1_diagonal_zero_e2", "diagonal")]:
        anchor = next(x for x in p1["fixtures"] if x["id"] == aid)
        # Diagonal fixture may have different literal coefficients from the
        # separate manual grading trace. Do not silently substitute its input.
        if anchor["expected_coefficients"] != plan[label]["truth"]:
            continue
        for i, case in enumerate(plan[label]["cases"]):
            add(f"{label}-{i}", "p1", anchor, series(plan[label]["truth"]),
                series(case["candidate"]), int(Fraction(str(case["score"])) * 4))
    anchor = next(x for x in sw["fixtures"] if x["id"] == "degenerate_retained_general_vd")
    for i, case in enumerate(plan["SW_degenerate_retained_general_vd"]["cases"]):
        values = [anchor["expected_coefficients"][0],
                  case.get("A1", anchor["expected_coefficients"][1]), case["A2"]]
        add(f"SW-{i}", "sw", anchor, matrices(anchor["expected_coefficients"]),
            matrices(values), int(Fraction(str(case["score"])) * 4))
    anchor = next(x for x in boson["fixtures"] if x["id"] == "a2_adagger2")
    for i, case in enumerate(plan["normal_a2_adagger2"]["cases"]):
        terms = [dict(eta_power=0, p=p, q=q, coefficient=c)
                 for (p, q), c in zip([(2, 2), (1, 1), (0, 0)], case["candidate"], strict=True)]
        add(f"normal-{i}", "operator", anchor, polynomial(anchor["expected_terms"]),
            polynomial(terms), int(Fraction(str(case["score"])) * 4))
    for aid in ["zero_cancellation", "hp_plus", "hp_minus"]:
        anchor = next(x for x in boson["fixtures"] if x["id"] == aid)
        truth = polynomial(anchor["expected_terms"])
        add(f"{aid}-exact", "operator", anchor, truth, truth, 4)
        for i, mutation in enumerate(anchor["mutations"]):
            add(f"{aid}-mutation-{i}", "operator", anchor, truth,
                polynomial(mutation["candidate_terms"]), 0)
    result = dict(schema_version=1, scope="Literal existing private software anchors only",
                  source_sha256={str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
                  preparation_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  cases=rows, new_physics_groups=0, production_rows=False,
                  authority="Expected literals only; not a truth certificate or product grader")
    destination = root / "judge_fixture_s1_pm_cases.json"
    with destination.open("x") as out:
        json.dump(result, out, indent=2)
        out.write("\n")
    print(json.dumps({"cases": len(rows), "path": str(destination),
                      "sha256": hashlib.sha256(destination.read_bytes()).hexdigest()}))


if __name__ == "__main__":
    main()
