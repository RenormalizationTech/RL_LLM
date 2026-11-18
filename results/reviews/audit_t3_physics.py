"""Check product P1 references against independently audited development fixtures."""

import hashlib
import json
from fractions import Fraction
from pathlib import Path

from cmt_verifier import CompletionInput, verify_series
from cmt_verifier.p1_contracts import P1Problem, RationalComplex, exact
from cmt_verifier.p1_oracle import check_energy_series
from cmt_verifier.perturbation import (
    energy_reference,
    grading_request,
    public_prompt,
    series_final,
)


def fixture_complex(value: str) -> RationalComplex:
    """Decode only the known trusted fixture spellings; never parse model text."""
    if value in ("1 + I", "1 - I"):
        return RationalComplex(real=exact(1), imag=exact(1 if value == "1 + I" else -1))
    return RationalComplex(real=exact(Fraction(value)))


def main() -> None:
    root = Path(__file__).resolve().parents[2]
    spec = json.loads((root / "results/reviews/p1_reference_fixtures.json").read_text())
    problems = {}
    checked = []
    coefficient_mutations = 0
    for fixture in spec["fixtures"]:
        dimension = len(fixture["h0_diagonal"])
        problem = P1Problem(
            problem_id="audit-" + fixture["id"],
            dimension=dimension,
            basis=tuple("b" + str(i) for i in range(dimension)),
            h0_diagonal=tuple(exact(Fraction(x)) for x in fixture["h0_diagonal"]),
            v=tuple(tuple(fixture_complex(x) for x in row) for row in fixture["v"]),
            target=fixture["target"],
        )
        problems[fixture["id"]] = problem
        reference = energy_reference(problem)
        expected = list(map(Fraction, fixture["expected_coefficients"]))
        assert [value.as_fraction() for value in reference.coefficients] == expected
        oracle = check_energy_series(problem, reference.coefficients)
        assert oracle.accepted, fixture["id"]
        for key, value in fixture["residual_coefficients"].items():
            assert oracle.residual_coefficients[int(key)].as_fraction() == Fraction(value)
        request = grading_request(
            problem, reference, request_id="audit", group_id="g", sample_id="s"
        )
        result = verify_series(
            request, CompletionInput(raw=series_final(reference.coefficients).encode())
        )
        assert result.status == "correct", result
        prompt_inputs = json.loads(public_prompt(problem).splitlines()[1])
        assert prompt_inputs == problem.model_dump(mode="json")
        for index in range(3):
            changed = list(reference.coefficients)
            changed[index] = exact(expected[index] + 1)
            assert not check_energy_series(problem, tuple(changed)).accepted
            coefficient_mutations += 1
        checked.append(fixture["id"])

    mutations = []
    for mutation in spec["physics_mutation_candidates"]:
        problem = problems[mutation["fixture_id"]]
        candidate = tuple(exact(Fraction(x)) for x in mutation["candidate_coefficients"])
        oracle = check_energy_series(problem, candidate)
        assert not oracle.accepted, mutation
        if mutation["mutation"] == "wrong_target_branch":
            assert oracle.residual_through_order2 and not oracle.target_matches
        reference = energy_reference(problem)
        request = grading_request(
            problem, reference, request_id="audit", group_id="g", sample_id="s"
        )
        result = verify_series(request, CompletionInput(raw=series_final(candidate).encode()))
        assert result.status == "incorrect", mutation
        mutations.append(mutation["mutation"])
    sources = [
        root / "src/cmt_verifier/p1_contracts.py",
        root / "src/cmt_verifier/perturbation.py",
        root / "src/cmt_verifier/p1_oracle.py",
    ]
    record = {
        "schema_version": 1,
        "scope": "Independent P1 development fixtures, not model evaluation",
        "correct_fixture_checks": checked,
        "coefficient_mutations_rejected": coefficient_mutations,
        "physics_mutations_rejected": mutations,
        "end_to_end_service_checks": len(checked) + len(mutations),
        "public_prompts_match_public_inputs_only": True,
        "source_hashes": {
            str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in sources
        },
    }
    (root / "results/reviews/t3_physics_audit.json").write_text(json.dumps(record, indent=2) + "\n")
    print(
        f"P1 audit: {len(checked)} exact fixtures, {coefficient_mutations} coefficient mutations, "
        f"{len(mutations)} physics mutations, "
        f"{len(checked) + len(mutations)} service checks passed."
    )


if __name__ == "__main__":
    main()
