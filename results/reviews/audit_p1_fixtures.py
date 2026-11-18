"""Audit trusted development fixtures via determinant substitution, not the product verifier."""

import json
import sys
from pathlib import Path

import sympy as s

E, lam = s.symbols("E lambda")
fixtures = [
    ("lower_branch", [0, 2], [[0, 1], [1, 0]], 0, ["0", "0", "-1/2"]),
    ("upper_branch", [0, 2], [[0, 1], [1, 0]], 1, ["2", "0", "1/2"]),
    ("nonzero_cubic", [0, 2], [[1, 1], [1, 3]], 0, ["0", "1", "-1/2"]),
    ("complex_coupling", [0, 2], [[1, 1 + s.I], [1 - s.I, 3]], 0, ["0", "1", "-1"]),
    ("opposite_signs", [-2, 0, 3], [[0, 2, 0], [2, 1, 3], [0, 3, 0]], 1, ["0", "1", "-1"]),
    ("nontarget_degeneracy", [0, 2, 2], [[0, 1, 2], [1, 0, 0], [2, 0, 0]], 0, ["0", "0", "-5/2"]),
    (
        "four_dimensional",
        [0, 1, 3, 5],
        [[0, 0, 1, 0], [0, 0, 2, 0], [1, 2, -2, 3], [0, 0, 3, 0]],
        2,
        ["3", "-2", "-13/6"],
    ),
    ("diagonal", [0, 2], [[1, 0], [0, 3]], 0, ["0", "1", "0"]),
]
records = []
for name, h0, v, n, expected in fixtures:
    H0 = s.diag(*h0)
    V = s.Matrix(v)
    assert V == V.conjugate().T
    p = (E * s.eye(len(h0)) - H0 - lam * V).det(method="berkowitz").expand()
    derivative = s.diff(p, E).subs({E: h0[n], lam: 0})
    assert derivative != 0
    c = list(map(s.Rational, expected))
    approx = sum(x * lam**k for k, x in enumerate(c))
    residual = s.Poly(p.subs(E, approx).expand(), lam)
    assert c[0] == h0[n]
    assert all(residual.nth(k) == 0 for k in range(3))
    mutation_results = []
    for k in range(3):
        changed = c.copy()
        changed[k] += 1
        bad = sum(x * lam**j for j, x in enumerate(changed))
        r = s.Poly(p.subs(E, bad).expand(), lam)
        rejected = changed[0] != h0[n] or any(r.nth(j) != 0 for j in range(3))
        assert rejected
        mutation_results.append({"coefficient": k, "mutation": "+1", "rejected": bool(rejected)})
    records.append(
        {
            "id": name,
            "h0_diagonal": list(map(str, h0)),
            "v": [[str(x) for x in row] for row in v],
            "target": n,
            "expected_coefficients": expected,
            "target_root_derivative": str(derivative),
            "residual_coefficients": {
                str(k[0]): str(value) for k, value in residual.terms() if value != 0
            },
            "correct_through_order_2": True,
            "mutations": mutation_results,
        }
    )
# A polynomial root check must not accept the wrong branch for a specified target.
p = (E * s.eye(2) - s.diag(0, 2) - lam * s.Matrix([[0, 1], [1, 0]])).det().expand()
wrong = 2 + lam**2 / 2
r = s.Poly(p.subs(E, wrong).expand(), lam)
assert all(r.nth(k) == 0 for k in range(3))
physics_mutations = [
    ("lower_branch", "wrong_denominator_sign", ["0", "0", "1/2"]),
    ("lower_branch", "spurious_half_factor", ["0", "0", "-1/4"]),
    ("complex_coupling", "discarded_imaginary_coupling", ["0", "1", "-1/2"]),
    ("opposite_signs", "omitted_summand", ["0", "1", "2"]),
    ("opposite_signs", "absolute_denominators", ["0", "1", "5"]),
    ("lower_branch", "wrong_target_branch", ["2", "0", "1/2"]),
]
mutation_records = []
for fixture_id, mutation, candidate in physics_mutations:
    fixture = next(item for item in fixtures if item[0] == fixture_id)
    _, h0, v, n, expected = fixture
    assert candidate != expected
    p = (E * s.eye(len(h0)) - s.diag(*h0) - lam * s.Matrix(v)).det().expand()
    coefficients = list(map(s.Rational, candidate))
    approximation = sum(value * lam**k for k, value in enumerate(coefficients))
    residual = s.Poly(p.subs(E, approximation).expand(), lam)
    rejected = coefficients[0] != h0[n] or any(residual.nth(k) != 0 for k in range(3))
    assert rejected
    mutation_records.append(
        {
            "fixture_id": fixture_id,
            "mutation": mutation,
            "candidate_coefficients": candidate,
            "independent_oracle_rejects": bool(rejected),
            "expected_product_status": "incorrect",
        }
    )

record = {
    "schema_version": 1,
    "purpose": (
        "Development acceptance fixtures, not final evaluation data or product verifier results"
    ),
    "oracle_route": (
        "Independent characteristic-polynomial determinant substitution; "
        "does not use perturbation coefficient formula"
    ),
    "audit_environment": {
        "purpose": "Independent specification audit; not product-verifier acceptance",
        "python": sys.version.split()[0],
        "isolated_environment": sys.prefix != sys.base_prefix,
        "sympy": s.__version__,
    },
    "fixtures": records,
    "physics_mutation_candidates": mutation_records,
    "wrong_branch_control": {"polynomial_order_2_passes": True, "target_identity_fails": True},
    "summary": {
        "fixtures": len(records),
        "coefficient_mutations_rejected": 3 * len(records),
        "physics_mutations_rejected": len(mutation_records),
        "all_passed": True,
    },
}
Path("results/reviews/p1_reference_fixtures.json").write_text(json.dumps(record, indent=2) + "\n")
print(json.dumps(record["summary"]))
