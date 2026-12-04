"""Prepare a small, blinded RLAIF development screen from fresh project problems."""

import argparse
import json
from collections import Counter
from fractions import Fraction
from pathlib import Path
from typing import TypedDict

from cmt_rl.dataset_build import certify
from cmt_rl.dataset_keys import digest, eligibility, is_structural, leakage_group_id
from cmt_rl.dataset_pool import generate_candidate
from cmt_rl.dataset_protocol import (
    FINAL_TARGETS,
    Assignment,
    PoolCaps,
    PoolConfig,
    PrimaryFamily,
    Problem,
)
from cmt_rl.dataset_sealed_protocol import StageBManifest
from cmt_rl.independent_annotation import Key, annotate, derive_truth, masks
from cmt_rl.judge_contracts import freeze_json, sha256
from cmt_rl.judge_rubric import PUBLIC_RUBRIC_JSON, SCORE_SCHEMA_JSON, SYSTEM_TEMPLATE
from cmt_rl.private_fixture_transforms import serialize_map
from cmt_verifier.operators import operator_final
from cmt_verifier.p1_contracts import P1Reference
from cmt_verifier.perturbation import series_final
from cmt_verifier.schrieffer_wolff import matrix_series_final
from cmt_verifier.sw_contracts import SWProblem, SWReference

PROTOCOL = "rlaif-capped-development-v1"
PRODUCTION_MANIFEST_SHA256 = "bd58dc2e2a271e0c793062cd0f585700eeed3032a3b7f7b24ec6ebe4f89cd7ab"
GROUPS_PER_FAMILY = 2
PARTIAL_TARGETS: dict[PrimaryFamily, tuple[int, int]] = {
    "p1": (3, 3),
    "sw": (1, 2),
    "normal_order": (3, 2),
}


class Case(TypedDict):
    case_id: str
    messages: list[dict[str, str]]


class Label(TypedDict):
    case_id: str
    group_id: str
    family: str
    role: str
    ticks: int


def judge_messages(prompt: str, final: bytes) -> list[dict[str, str]]:
    system = SYSTEM_TEMPLATE.replace(b"{{PUBLIC_RUBRIC_JSON}}", PUBLIC_RUBRIC_JSON).replace(
        b"{{SCORE_SCHEMA_JSON}}", SCORE_SCHEMA_JSON
    )
    user = freeze_json({"public_problem": prompt, "final_answer_json": final.decode()})
    return [
        {"role": "system", "content": system.decode()},
        {"role": "user", "content": user.decode()},
    ]


def changed(problem: Problem, truth: dict[Key, Fraction], factors: dict[Key, int]) -> bytes:
    values = truth.copy()
    for key, factor in factors.items():
        order, row, column = key
        values[key] *= factor
        if isinstance(problem, SWProblem):
            values[order, column, row] = values[key]
    return serialize_map(problem, values)


def variants(
    problem: Problem, final: bytes, partial_ticks: int
) -> dict[str, tuple[bytes, int]] | None:
    truth = dict(derive_truth(problem))
    component = masks(problem, truth)
    core = component.independent_essential
    secondary = tuple(
        key for key in component.secondary if not isinstance(problem, SWProblem) or key[1] <= key[2]
    )
    if not core or (partial_ticks == 3 and not secondary):
        return None
    if partial_ticks == 3:
        partial_factors = {secondary[0]: 2}
    else:
        keep = 1 if partial_ticks == 1 else len(core) // 3 + 1
        if keep >= len(core) or (partial_ticks == 1 and len(core) < 3):
            return None
        partial_factors = dict.fromkeys(core[keep:], 2)
    candidates = {
        "exact": (final, 4),
        "equivalent": (serialize_map(problem, truth, spelling="times_one"), 4),
        "critical": (changed(problem, truth, {core[0]: -1}), 0),
        "partial": (changed(problem, truth, partial_factors), partial_ticks),
    }
    for role, (answer, ticks) in candidates.items():
        label = annotate(problem, answer)
        if label.state != "graded" or label.ticks != ticks:
            if role == "partial" and label.state == "graded":
                # A transform can coincide with a public wrong alternative.
                return None
            raise ValueError(f"Independent annotation disagrees with the {role} fixture")
        if role == "critical" and not label.critical_predicates:
            raise ValueError("Critical fixture lacks an observable critical error")
    if len({answer for answer, _ in candidates.values()}) != len(candidates):
        raise ValueError("Fixture variants must have distinct final bytes")
    return candidates


def prepare(manifest_path: Path, destination: Path) -> dict[str, object]:
    manifest_bytes = manifest_path.read_bytes()
    if sha256(manifest_bytes) != PRODUCTION_MANIFEST_SHA256:
        raise ValueError("Production group inventory identity changed")
    manifest = StageBManifest.from_json(manifest_bytes.decode())
    excluded = {row.leakage_group_id for row in manifest.assignments}
    excluded.update(row.leakage_group_id for row in manifest.exclusion_registry.groups)
    pool = PoolConfig(
        seed=20261129,
        salt=PROTOCOL,
        pool_caps=PoolCaps(p1=1000, sw=1000, normal_order=1000),
        counts=FINAL_TARGETS,
        exclusion_registry_sha256=sha256(manifest.exclusion_registry.model_dump_json().encode()),
    )
    cases: list[Case] = []
    labels: list[Label] = []
    for family, targets in PARTIAL_TARGETS.items():
        selected = 0
        for index in range(1000):
            candidate = generate_candidate((pool, family, index))
            if candidate is None:
                continue
            problem = candidate.problem
            predicate = eligibility(problem)
            if predicate is None or is_structural(predicate):
                continue
            group = leakage_group_id(problem)
            if group in excluded:
                continue
            assignment = Assignment(
                example_id=problem.problem_id,
                leakage_group_id=group,
                family=family,
                partition="ml_development",
                development_role="judge_rubric_tuning",
                predicate=predicate,
            )
            public, private = certify(assignment, candidate)
            reference = private.reference
            if isinstance(reference, P1Reference):
                wrapped = series_final(reference.coefficients)
            elif isinstance(reference, SWReference):
                wrapped = matrix_series_final(reference.coefficients)
            else:
                wrapped = operator_final(reference.terms)
            final = wrapped.removeprefix("<final>").removesuffix("</final>").encode()
            answers = variants(problem, final, targets[selected])
            if answers is None:
                continue
            excluded.add(group)
            for role, (answer, ticks) in answers.items():
                messages = judge_messages(public.prompt, answer)
                case_id = digest([PROTOCOL, group, role])
                cases.append({"case_id": case_id, "messages": messages})
                labels.append(
                    {
                        "case_id": case_id,
                        "group_id": group,
                        "family": family,
                        "role": role,
                        "ticks": ticks,
                    }
                )
            selected += 1
            if selected == GROUPS_PER_FAMILY:
                break
        if selected != GROUPS_PER_FAMILY:
            raise ValueError(f"Fresh development shortfall for {family}")

    # Distinct observation identities can repeat an unchanged request without adding judge input.
    repeats = [row["case_id"] for row in labels if row["role"] == "partial"]
    originals = sorted(row["case_id"] for row in cases)
    schedule = [
        {"case_id": case_id, "replicate": replicate}
        for replicate, ids in enumerate((originals, sorted(repeats)))
        for case_id in ids
    ]
    payload = {"cases": cases, "schedule": schedule}
    truth = {"labels": labels}
    receipt = {
        "protocol": PROTOCOL,
        "production_inventory_sha256": PRODUCTION_MANIFEST_SHA256,
        "exclusion_group_count": len(excluded) - 3 * GROUPS_PER_FAMILY,
        "groups": 3 * GROUPS_PER_FAMILY,
        "cases": len(cases),
        "observations_per_arm": len(schedule),
        "anchor_counts": dict(Counter(str(row["ticks"]) for row in labels)),
        "payload_sha256": sha256(freeze_json(payload)),
        "labels_sha256": sha256(freeze_json(truth)),
    }
    destination.mkdir(mode=0o700)
    for name, value in (("requests", payload), ("labels", truth), ("fixture-receipt", receipt)):
        with (destination / f"{name}.json").open("xb") as output:
            output.write(freeze_json(value))
    return receipt


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("manifest", type=Path)
    cli.add_argument("destination", type=Path)
    args = cli.parse_args()
    print(json.dumps(prepare(args.manifest, args.destination), indent=2))


if __name__ == "__main__":
    main()
