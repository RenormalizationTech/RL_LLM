"""Audit trusted P3 fixtures by exact state action, without product imports."""

import hashlib
import json
from fractions import Fraction
from pathlib import Path


def cleaned(values):
    return {key: value for key, value in values.items() if value}


def normal_action(terms, n, cutoff):
    assert len(terms) <= 2
    result = {}
    for term in terms:
        word = term["word"]
        assert len(word) <= 4 and all(token in ("a", "adag") for token in word)
        state, amplitude = n, Fraction(term["coefficient"])
        for token in reversed(word):
            if token == "a":
                amplitude *= state
                state -= 1
            else:
                state += 1
            assert 0 <= state < cutoff
        key = (0, state - n)
        result[key] = result.get(key, Fraction(0)) + amplitude
    return cleaned(result)


def monomial_action(terms, n, cutoff, max_eta):
    assert len(terms) <= 6
    result, seen = {}, set()
    for term in terms:
        eta, p, q = (term[key] for key in ("eta_power", "p", "q"))
        assert all(type(value) is int for value in (eta, p, q))
        assert 0 <= eta <= max_eta and p >= 0 and q >= 0 and p + q <= 4
        key = (eta, p, q)
        assert key not in seen
        seen.add(key)
        state, amplitude = n, Fraction(term["coefficient"])
        for _ in range(q):
            amplitude *= state
            state -= 1
            assert 0 <= state < cutoff
        for _ in range(p):
            state += 1
            assert 0 <= state < cutoff
        shifted = (eta, state - n)
        result[shifted] = result.get(shifted, Fraction(0)) + amplitude
    return cleaned(result)


def input_action(fixture, n, cutoff):
    if fixture["task"] == "normal_order":
        return normal_action(fixture["input_terms"], n, cutoff)
    assert fixture["task"] == "hp_order1" and fixture["eta"] == "1/S"
    if fixture["operator"] == "Splus/sqrt(2S)":
        return {(0, -1): Fraction(n), (1, -1): -Fraction(n * (n - 1), 4)}
    assert fixture["operator"] == "Sminus/sqrt(2S)"
    return {(0, 1): Fraction(1), (1, 1): -Fraction(n, 4)}


def main():
    root = Path(__file__).resolve().parents[2]
    path = root / "results/reviews/boson_reference_fixtures.json"
    spec = json.loads(path.read_text())
    reference_checks, mutation_checks = 0, 0
    for fixture in spec["fixtures"]:
        max_eta = 0 if fixture["task"] == "normal_order" else 1
        for cutoff in spec["cutoff_dimensions"]:
            for n in spec["points"]:
                expected = input_action(fixture, n, cutoff)
                observed = monomial_action(fixture["expected_terms"], n, cutoff, max_eta)
                assert expected == observed, (fixture["id"], n, cutoff)
                reference_checks += 1
        for mutation in fixture["mutations"]:
            rejected = any(
                input_action(fixture, n, cutoff)
                != monomial_action(mutation["candidate_terms"], n, cutoff, max_eta)
                for cutoff in spec["cutoff_dimensions"]
                for n in spec["points"]
            )
            assert rejected, (fixture["id"], mutation["id"])
            mutation_checks += 1
    record = {
        "schema_version": 1,
        "scope": "Independent bounded-class P3 reference audit, not product or model evaluation",
        "fixtures": len(spec["fixtures"]),
        "reference_point_checks": reference_checks,
        "nontrivial_mutations_rejected": mutation_checks,
        "points": spec["points"],
        "cutoffs": spec["cutoff_dimensions"],
        "fixed_coefficient_basis_size": 30,
        "proof_scope": spec["proof_scope"],
        "fixture_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }
    (root / "results/reviews/boson_fixture_audit.json").write_text(
        json.dumps(record, indent=2) + "\n"
    )
    print(
        f"Independent P3 reference audit: {reference_checks} point checks, "
        f"{mutation_checks} mutations rejected."
    )


if __name__ == "__main__":
    main()
