"""Audit stage-B reference encoding/grading without model outputs or answer disclosure."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from cmt_rl.dataset_sealed import audit_stage_b
from cmt_verifier import CompletionInput, verify_series
from cmt_verifier.contracts import OperatorTerm
from cmt_verifier.operator_contracts import OperatorProblem
from cmt_verifier.operators import operator_final, operator_grading_request
from cmt_verifier.p1_contracts import P1Problem, exact
from cmt_verifier.perturbation import grading_request, series_final
from cmt_verifier.schrieffer_wolff import matrix_series_final, sw_grading_request
from cmt_verifier.sw_contracts import SWProblem


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--content-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--purpose", choices=("sealed_ml", "software_validation"), default="sealed_ml"
    )
    args = parser.parse_args()
    dataset = audit_stage_b(
        args.dataset, expected_content_sha256=args.content_sha256, expected_purpose=args.purpose
    )
    correct = Counter()
    mutations = set()
    for index, (public, private) in enumerate(zip(dataset.public, dataset.private, strict=True)):
        identities = {
            "request_id": f"t6-audit-{index}",
            "group_id": "audit-group",
            "sample_id": f"sample-{index}",
        }
        problem, reference = public.problem, private.reference
        if isinstance(problem, P1Problem):
            request = grading_request(problem, reference, **identities)
            raw = series_final(reference.coefficients)
            changed = (
                *reference.coefficients[:2],
                exact(reference.coefficients[2].as_fraction() + 1),
            )
            mutation = series_final(changed)
        elif isinstance(problem, SWProblem):
            request = sw_grading_request(problem, reference, **identities)
            raw = matrix_series_final(reference.coefficients)
            changed = [[list(row) for row in matrix] for matrix in reference.coefficients]
            changed[2][0][0] = exact(changed[2][0][0].as_fraction() + 1)
            mutation = matrix_series_final(
                tuple(tuple(tuple(row) for row in matrix) for matrix in changed)
            )
        else:
            assert isinstance(problem, OperatorProblem)
            request = operator_grading_request(problem, reference, **identities)
            raw = operator_final(reference.terms)
            changed = list(reference.terms)
            if changed:
                changed[0] = changed[0].model_copy(
                    update={"coefficient": exact(changed[0].coefficient.as_fraction() + 1)}
                )
            else:
                changed.append(OperatorTerm(eta_power=0, p=0, q=0, coefficient=exact(1)))
            mutation = operator_final(tuple(changed))
        result = verify_series(request, CompletionInput(raw=raw.encode()))
        assert result.status == "correct", (public.example_id, result.status, result.reason)
        assert (
            len(result.coefficient_checks)
            == {"p1": 3, "sw": 12, "normal_order": 30}[private.assignment.family]
        )
        correct[private.assignment.family] += 1
        if private.assignment.family not in mutations:
            result = verify_series(request, CompletionInput(raw=mutation.encode()))
            assert result.status == "incorrect", (public.example_id, result.status, result.reason)
            mutations.add(private.assignment.family)
    assert set(correct) == mutations == {"p1", "sw", "normal_order"}
    report = {
        "schema_version": 1,
        "scope": "T6 stage-B service round trip; generated references, no model evaluation",
        "content_sha256": args.content_sha256,
        "correct_references_by_family": dict(correct),
        "mutated_answer_rejected_by_family": sorted(mutations),
        "new_physics_groups_created": False,
        "purpose": args.purpose,
        "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    with args.output.open("x") as stream:
        stream.write(json.dumps(report, indent=2) + "\n")
    print(
        f"Bounded service accepted {sum(correct.values())} references and rejected three mutations"
    )


if __name__ == "__main__":
    main()
