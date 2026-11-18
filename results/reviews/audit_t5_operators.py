"""Check product bosonic/HP paths against independently audited fixtures."""

import hashlib
import json
from fractions import Fraction
from pathlib import Path

from cmt_verifier import CompletionInput, verify_series, worker
from cmt_verifier.contracts import (
    OPERATOR_KEYS,
    OperatorRequest,
    OperatorTerm,
    Rational,
    canonical_operator_terms,
    make_result,
)
from cmt_verifier.operator_contracts import OperatorProblem, WeightedWord
from cmt_verifier.operator_oracle import check_operator_polynomial
from cmt_verifier.operators import (
    operator_final,
    operator_grading_request,
    operator_public_prompt,
    operator_reference,
)
from cmt_verifier.p1_contracts import exact


def trusted_terms(rows):
    return canonical_operator_terms(
        tuple(
            OperatorTerm(
                eta_power=row["eta_power"],
                p=row["p"],
                q=row["q"],
                coefficient=exact(Fraction(row["coefficient"])),
            )
            for row in rows
        )
    )


def main():
    root = Path(__file__).resolve().parents[2]
    spec = json.loads((root / "results/reviews/boson_reference_fixtures.json").read_text())
    fixtures, mutations, service_checks = [], 0, 0
    for fixture in spec["fixtures"]:
        problem = OperatorProblem(
            problem_id="audit-" + fixture["id"],
            task="normal_order" if fixture["task"] == "normal_order" else fixture["id"],
            input_terms=tuple(
                WeightedWord(
                    word=tuple(row["word"]), coefficient=exact(Fraction(row["coefficient"]))
                )
                for row in fixture.get("input_terms", [])
            ),
        )
        expected = trusted_terms(fixture["expected_terms"])
        reference = operator_reference(problem)
        assert reference.terms == expected, fixture["id"]
        oracle = check_operator_polynomial(problem, expected)
        assert oracle.accepted and len(oracle.amplitude_checks) == 180
        request = operator_grading_request(
            problem, reference, request_id="audit", group_id="g", sample_id="s"
        )
        result = verify_series(request, CompletionInput(raw=operator_final(expected).encode()))
        assert result.status == "correct" and result.coefficient_checks == (True,) * 30
        assert json.loads(operator_public_prompt(problem).splitlines()[1]) == problem.model_dump(
            mode="json"
        )
        service_checks += 1
        # Explicit zero terms and arbitrary term order are equivalent valid answers.
        raw_terms = list(reversed(fixture["expected_terms"])) + [
            {"eta_power": 0, "p": 4, "q": 0, "coefficient": "1-1"}
        ]
        raw = (
            "<final>" + json.dumps({"kind": "operator_polynomial", "terms": raw_terms}) + "</final>"
        )
        assert verify_series(request, CompletionInput(raw=raw.encode())).status == "correct"
        service_checks += 1
        for mutation in fixture["mutations"]:
            candidate = trusted_terms(mutation["candidate_terms"])
            assert not check_operator_polynomial(problem, candidate).accepted
            result = verify_series(request, CompletionInput(raw=operator_final(candidate).encode()))
            assert result.status == "incorrect" and len(result.coefficient_checks) == 30
            mutations += 1
            service_checks += 1
        fixtures.append(fixture["id"])

    wide_problem = OperatorProblem(
        problem_id="audit-wide",
        task="normal_order",
        input_terms=(WeightedWord(word=("a",) * 4, coefficient=exact(2**255)),),
    )
    wide_reference = operator_reference(wide_problem)
    wide_oracle = check_operator_polynomial(wide_problem, wide_reference.terms)
    assert wide_oracle.accepted and wide_oracle.max_action_bits > 256

    maximum = (1 << 256) - 1
    value = Rational(numerator=-maximum, denominator=maximum - 1)
    wide_terms = tuple(
        OperatorTerm(eta_power=k, p=p, q=q, coefficient=value) for k, p, q in OPERATOR_KEYS[:6]
    )
    request = OperatorRequest(
        request_id="X" * 64,
        problem_id="X" * 64,
        group_id="X" * 64,
        sample_id="X" * 64,
        task="normal_order",
        reference=(),
    )
    reply = make_result(
        request, "incorrect", "coefficient_mismatch", coefficients=wide_terms, checks=(False,) * 30
    )
    framed_bytes = len(reply.model_dump_json().encode()) + 4
    assert framed_bytes <= worker.MAX_IPC_BYTES + 4 <= 4096
    sources = [
        root / "src/cmt_verifier/operator_contracts.py",
        root / "src/cmt_verifier/operators.py",
        root / "src/cmt_verifier/operator_oracle.py",
        root / "src/cmt_verifier/contracts.py",
        root / "src/cmt_verifier/rational.py",
        root / "src/cmt_verifier/worker.py",
    ]
    record = {
        "schema_version": 1,
        "scope": "Independent bounded P3 development checks, not model evaluation",
        "fixtures_passed": fixtures,
        "mutations_rejected": mutations,
        "end_to_end_service_checks": service_checks,
        "checks_per_grade": 30,
        "action_checks_per_oracle": 180,
        "wide_legal_coefficient_action_bits": wide_oracle.max_action_bits,
        "conservative_maximum_framed_response": framed_bytes,
        "source_hashes": {
            str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in sources
        },
    }
    (root / "results/reviews/t5_operator_audit.json").write_text(
        json.dumps(record, indent=2) + "\n"
    )
    print(
        f"P3 product audit: {len(fixtures)} fixtures, {mutations} mutations, "
        f"{service_checks} service checks; maximum frame {framed_bytes}/4096 bytes."
    )


if __name__ == "__main__":
    main()
