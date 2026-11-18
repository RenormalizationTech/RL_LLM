"""Independently audit trusted SW anchors using exact linear solves and BCH."""

import json
from pathlib import Path

import sympy as sp


def commutator(left, right):
    return left * right - right * left


def block(matrix, rows, columns):
    return matrix.extract(rows, columns)


def matrix_strings(matrix):
    return [[str(matrix[i, j]) for j in range(matrix.cols)] for i in range(matrix.rows)]


def solve_generator(h0, retained, eliminated, rhs):
    pairs = [(p, q) for p in retained for q in eliminated]
    variables = sp.symbols(f"s0:{len(pairs)}")
    generator = sp.zeros(h0.rows)
    for variable, (p, q) in zip(variables, pairs, strict=True):
        generator[p, q] = variable
        generator[q, p] = -variable
    residual = commutator(generator, h0) - rhs
    equations = [residual[p, q] for p, q in pairs]
    solutions = list(sp.linsolve(equations, variables))
    assert len(solutions) == 1
    assert not set().union(*(value.free_symbols for value in solutions[0]))
    return generator.subs(dict(zip(variables, solutions[0], strict=True)))


def main():
    fixtures = [
        (
            "degenerate_retained_general_vd",
            [0, 0, 2],
            [[1, 0, 1], [0, -1, 2], [1, 2, 3]],
            [["-1/2", "-1"], ["-1", "-2"]],
        ),
        (
            "unequal_retained_energies",
            [0, 1, 3],
            [[0, 0, 1], [0, 0, 2], [1, 2, 0]],
            [["-1/3", "-5/6"], ["-5/6", "-2"]],
        ),
        (
            "two_eliminated_levels",
            [0, 0, 2, 4],
            [[0, 0, 1, 1], [0, 0, 2, -1], [1, 2, 0, 0], [1, -1, 0, 0]],
            [["-3/4", "-3/4"], ["-3/4", "-9/4"]],
        ),
        (
            "degenerate_eliminated",
            [0, 0, 2, 2],
            [[0, 0, 1, 1], [0, 0, 2, -1], [1, 2, 0, 0], [1, -1, 0, 0]],
            [["-1", "-1/2"], ["-1/2", "-5/2"]],
        ),
    ]
    records = []
    for name, diagonal, values, expected_quadratic in fixtures:
        h0, perturbation = sp.diag(*diagonal), sp.Matrix(values)
        retained, eliminated = [0, 1], list(range(2, len(diagonal)))
        projector = sp.diag(1, 1, *([0] * len(eliminated)))
        complement = sp.eye(h0.rows) - projector
        diagonal_v = projector * perturbation * projector + complement * perturbation * complement
        off_diagonal_v = perturbation - diagonal_v
        s1 = solve_generator(h0, retained, eliminated, -off_diagonal_v)
        s2 = solve_generator(h0, retained, eliminated, -commutator(s1, diagonal_v))
        c1 = perturbation + commutator(s1, h0)
        c2_without_s2 = commutator(s1, perturbation) + sp.Rational(1, 2) * commutator(
            s1, commutator(s1, h0)
        )
        c2 = commutator(s2, h0) + c2_without_s2
        expected = sp.Matrix([[sp.Rational(value) for value in row] for row in expected_quadratic])
        assert block(c2, retained, retained) == expected
        assert block(c2_without_s2, retained, retained) == expected
        assert block(c1, retained, eliminated) == sp.zeros(2, len(eliminated))
        assert block(c2, retained, eliminated) == sp.zeros(2, len(eliminated))
        assert c2 == c2.T and s1 == -s1.T and s2 == -s2.T
        coefficients = [block(h0, retained, retained), block(c1, retained, retained), expected]
        mutants = []
        for label, changed in (("wrong_sign", -expected), ("missing_half", 2 * expected)):
            assert changed != expected
            mutants.append({"mutation": label, "quadratic_candidate": matrix_strings(changed)})
        if name == "unequal_retained_energies":
            changed = expected.copy()
            changed[0, 1] = changed[1, 0] = sp.Rational(-2, 3)
            mutants.append(
                {"mutation": "one_denominator", "quadratic_candidate": matrix_strings(changed)}
            )
        if name == "two_eliminated_levels":
            changed = sp.Matrix([[sp.Rational(-1, 2), -1], [-1, -2]])
            mutants.append(
                {
                    "mutation": "omitted_eliminated_level",
                    "quadratic_candidate": matrix_strings(changed),
                }
            )
        changed = expected.copy()
        changed[0, 1] += 1
        mutants.append(
            {"mutation": "one_asymmetric_cell", "quadratic_candidate": matrix_strings(changed)}
        )
        assert all(item["quadratic_candidate"] != matrix_strings(expected) for item in mutants)
        records.append(
            {
                "id": name,
                "h0_diagonal": list(map(str, diagonal)),
                "v": matrix_strings(perturbation),
                "retained": retained,
                "expected_coefficients": [matrix_strings(m) for m in coefficients],
                "s1": matrix_strings(s1),
                "s2": matrix_strings(s2),
                "s1_only_second_order_off_block": matrix_strings(
                    block(c2_without_s2, retained, eliminated)
                ),
                "full_second_order_off_block_zero": True,
                "mutations": mutants,
            }
        )
    record = {
        "schema_version": 1,
        "purpose": "Independent SW development reference fixtures, not product or model evaluation",
        "route": "Exact off-block linear solves and explicit BCH, no product helper imports",
        "sympy": sp.__version__,
        "fixtures": records,
        "summary": {
            "fixtures": len(records),
            "mutations": sum(len(r["mutations"]) for r in records),
        },
    }
    path = Path(__file__).resolve().parent / "sw_reference_fixtures.json"
    path.write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps(record["summary"]))


if __name__ == "__main__":
    main()
