"""Check product SW matrices against independent BCH development fixtures."""

import hashlib
import json
from fractions import Fraction
from pathlib import Path

from cmt_verifier import CompletionInput, verify_series, worker
from cmt_verifier.contracts import MatrixSeriesRequest, Rational, make_result
from cmt_verifier.p1_contracts import exact
from cmt_verifier.schrieffer_wolff import (
    matrix_series_final,
    sw_grading_request,
    sw_public_prompt,
    sw_reference,
)
from cmt_verifier.sw_contracts import SWProblem
from cmt_verifier.sw_oracle import check_sw_series


def matrix_values(matrix):
    return tuple(tuple(exact(Fraction(value)) for value in row) for row in matrix)


def main():
    root = Path(__file__).resolve().parents[2]
    spec = json.loads((root / "results/reviews/sw_reference_fixtures.json").read_text())
    checks = []
    mutations = 0
    for fixture in spec["fixtures"]:
        dimension = len(fixture["h0_diagonal"])
        problem = SWProblem(
            problem_id="audit-" + fixture["id"],
            dimension=dimension,
            basis=tuple(f"b{i}" for i in range(dimension)),
            h0_diagonal=tuple(exact(Fraction(x)) for x in fixture["h0_diagonal"]),
            v=matrix_values(fixture["v"]),
            retained=tuple(fixture["retained"]),
        )
        expected = tuple(matrix_values(matrix) for matrix in fixture["expected_coefficients"])
        reference = sw_reference(problem)
        assert reference.coefficients == expected
        oracle = check_sw_series(problem, expected)
        assert oracle.accepted and len(oracle.coefficient_checks) == 12
        assert oracle.s1 == matrix_values(fixture["s1"])
        assert oracle.s2 == matrix_values(fixture["s2"])
        assert oracle.s1_only_second_order_offblock == matrix_values(
            fixture["s1_only_second_order_off_block"]
        )
        request = sw_grading_request(
            problem, reference, request_id="audit", group_id="g", sample_id="s"
        )
        result = verify_series(request, CompletionInput(raw=matrix_series_final(expected).encode()))
        assert result.status == "correct" and len(result.coefficient_checks) == 12
        assert json.loads(sw_public_prompt(problem).splitlines()[1]) == problem.model_dump(
            mode="json"
        )
        for mutation in fixture["mutations"]:
            candidate = expected[:2] + (matrix_values(mutation["quadratic_candidate"]),)
            assert not check_sw_series(problem, candidate).accepted
            result = verify_series(
                request, CompletionInput(raw=matrix_series_final(candidate).encode())
            )
            assert result.status == "incorrect", mutation
            mutations += 1
        if fixture["id"] == "degenerate_retained_general_vd":
            # Simultaneous row/column permutation preserves spectra, not this requested basis.
            rotated = tuple(
                tuple(tuple(matrix[i][j] for j in (1, 0)) for i in (1, 0)) for matrix in expected
            )
            assert not check_sw_series(problem, rotated).accepted
            result = verify_series(
                request, CompletionInput(raw=matrix_series_final(rotated).encode())
            )
            assert result.status == "incorrect"
            swapped = problem.model_copy(update={"retained": (1, 0)})
            assert sw_reference(swapped).coefficients == rotated
            assert check_sw_series(swapped, rotated).accepted
        checks.append(fixture["id"])

    # Conservative legal-response maximum: negative full-width numerators, full-width
    # denominators, longest identities, incorrect status/reason and twelve false checks.
    maximum = (1 << 256) - 1
    wide = Rational(numerator=-maximum, denominator=maximum - 1)
    zero = Rational(numerator=0)
    zeros = (((zero, zero), (zero, zero)),) * 3
    values = (((wide, wide), (wide, wide)),) * 3
    request = MatrixSeriesRequest(
        request_id="x" * 64,
        problem_id="x" * 64,
        group_id="x" * 64,
        sample_id="x" * 64,
        reference=zeros,
    )
    response = make_result(
        request, "incorrect", "coefficient_mismatch", coefficients=values, checks=(False,) * 12
    )
    payload_bytes = len(response.model_dump_json().encode())
    assert payload_bytes <= worker.MAX_IPC_BYTES
    assert payload_bytes + 4 <= 4096
    sources = [
        root / "src/cmt_verifier/sw_contracts.py",
        root / "src/cmt_verifier/sw_oracle.py",
        root / "src/cmt_verifier/schrieffer_wolff.py",
        root / "src/cmt_verifier/contracts.py",
        root / "src/cmt_verifier/rational.py",
        root / "src/cmt_verifier/worker.py",
    ]
    record = {
        "schema_version": 1,
        "scope": "Independent SW development cases, not model evaluation",
        "exact_fixtures_passed": checks,
        "physics_mutations_rejected": mutations,
        "isospectral_wrong_fixed_basis_rejected": True,
        "ordered_retained_basis_permutation_verified": True,
        "maximum_response_payload_bytes": payload_bytes,
        "maximum_response_framed_bytes": payload_bytes + 4,
        "public_prompts_match_public_inputs_only": True,
        "source_hashes": {
            str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in sources
        },
    }
    (root / "results/reviews/t4_sw_audit.json").write_text(json.dumps(record, indent=2) + "\n")
    print(
        f"SW audit: {len(checks)} fixtures, {mutations} mutations, fixed-basis controls passed; "
        f"maximum framed response {payload_bytes + 4}/4096 bytes."
    )


if __name__ == "__main__":
    main()
