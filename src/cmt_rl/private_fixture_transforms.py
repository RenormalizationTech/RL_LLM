"""Bounded deterministic software-only final-answer transforms; no generators."""

from fractions import Fraction
from typing import Annotated, Literal, Self

from pydantic import Field, model_validator

from cmt_rl.private_rubric import (
    alternative_maps,
    coordinates,
    grade_private,
)
from cmt_rl.private_rubric_contracts import (
    Hash,
    Key,
    Problem,
    RubricAnnotation,
    RubricSpec,
    VerifiedTruth,
    canonical,
    digest,
)
from cmt_rl.private_truth_worker import require_authority
from cmt_verifier.contracts import StrictRecord, VersionOne
from cmt_verifier.p1_contracts import P1Problem
from cmt_verifier.sw_contracts import SWProblem

Rejection = Literal[
    "format_rejected",
    "duplicate_candidate",
    "target_anchor_not_reached",
    "not_distinct_bytes",
    "not_critical",
]
SlotKind = Literal["exact", "equivalent", "critical", "partial25", "partial50", "partial75"]


def _expected_rejection(
    annotation: RubricAnnotation,
    raw: bytes,
    seen: set[bytes],
    slot_kind: SlotKind,
    truth_sha256: str,
) -> Rejection | None:
    """Exact ordered admission rule, applied to rejected entries as well as winners."""
    if annotation.state == "unavailable":
        raise ValueError("Unavailable annotation cannot support a transform inventory")
    if annotation.state == "format_rejected":
        return "format_rejected"
    if raw in seen:
        return "duplicate_candidate"
    wanted = {
        "exact": 4,
        "equivalent": 4,
        "critical": 0,
        "partial25": 1,
        "partial50": 2,
        "partial75": 3,
    }[slot_kind]
    if annotation.ticks != wanted:
        return "target_anchor_not_reached"
    if slot_kind == "equivalent" and digest(raw) == truth_sha256:
        return "not_distinct_bytes"
    if slot_kind == "critical" and not annotation.critical_predicates:
        return "not_critical"
    return None


class TransformAttempt(StrictRecord):
    index: Annotated[int, Field(ge=0, le=31)]
    algorithm: str
    candidate_final_json: bytes
    candidate_sha256: Hash
    annotation: RubricAnnotation
    eligible: bool
    rejection: Rejection | None
    algebraic_equivalence: bool

    @model_validator(mode="after")
    def bound_candidate(self) -> Self:
        if (
            self.candidate_sha256 != digest(self.candidate_final_json)
            or self.annotation.candidate_sha256 != self.candidate_sha256
        ):
            raise ValueError("Transform candidate bytes/hash/annotation mismatch")
        if self.eligible != (self.rejection is None):
            raise ValueError("Transform eligibility/rejection mismatch")
        if (self.annotation.state == "format_rejected") != (self.rejection == "format_rejected"):
            raise ValueError("Format rejection must retain its actual annotation state")
        if self.eligible and self.annotation.state != "graded":
            raise ValueError("Only graded transforms can be eligible")
        return self


class TransformInventory(StrictRecord):
    schema_version: VersionOne = 1
    protocol: Literal["private-software-transforms-v1"] = "private-software-transforms-v1"
    problem_sha256: Hash
    truth_sha256: Hash
    slot_kind: SlotKind
    max_attempts: Annotated[int, Field(ge=32, le=32)] = 32
    attempts: Annotated[tuple[TransformAttempt, ...], Field(max_length=32)]
    selected_index: Annotated[int, Field(ge=0, le=31)] | None
    state: Literal["selected", "infeasible"]

    @model_validator(mode="after")
    def complete_inventory(self) -> Self:
        if tuple(a.index for a in self.attempts) != tuple(range(len(self.attempts))):
            raise ValueError("Attempt inventory must retain every ordered attempt")
        eligible = []
        seen: set[bytes] = set()
        for attempt in self.attempts:
            annotation = attempt.annotation
            if (
                annotation.problem_sha256 != self.problem_sha256
                or annotation.truth_sha256 != self.truth_sha256
            ):
                raise ValueError("Foreign transform annotation")
            rejection = _expected_rejection(
                annotation, attempt.candidate_final_json, seen, self.slot_kind, self.truth_sha256
            )
            if attempt.rejection != rejection or attempt.eligible != (rejection is None):
                raise ValueError("Rejection/eligibility contradict ordered attempt admission")
            seen.add(attempt.candidate_final_json)
            if rejection is None:
                eligible.append(attempt.index)
        expected = eligible[0] if eligible else None
        if self.selected_index != expected or self.state != (
            "selected" if eligible else "infeasible"
        ):
            raise ValueError("Selected transform/state disagrees with complete inventory")
        return self


def serialize_map(
    problem: Problem, values: dict[Key, Fraction], *, spelling: str = "plain"
) -> bytes:
    def scalar(q: Fraction) -> str:
        text = str(q)
        if spelling == "plus_zero":
            return f"({text})+0"
        if spelling == "times_one":
            return f"({text})*1"
        if spelling == "divide_one":
            return f"({text})/1"
        return text

    if isinstance(problem, P1Problem):
        result: object = {
            "kind": "series",
            "coefficients": [scalar(values[(i, 0, 0)]) for i in range(3)],
        }
    elif isinstance(problem, SWProblem):
        result = {
            "kind": "matrix_series",
            "coefficients": [
                [[scalar(values[(o, i, j)]) for j in range(2)] for i in range(2)] for o in range(3)
            ],
        }
    else:
        result = {
            "kind": "operator_polynomial",
            "terms": [
                {"eta_power": e, "p": p, "q": q, "coefficient": scalar(value)}
                for (e, p, q), value in sorted(values.items())
                if value
            ],
        }
    return canonical(result)


def enumerate_slot_transforms(
    problem: Problem,
    truth: VerifiedTruth,
    slot_kind: SlotKind,
    frozen_rubric: RubricSpec | None = None,
) -> TransformInventory:
    require_authority(problem, truth)
    if slot_kind not in ("exact", "equivalent", "critical", "partial25", "partial50", "partial75"):
        raise ValueError("Unknown software slot kind")
    rubric = RubricSpec.model_validate(frozen_rubric if frozen_rubric is not None else RubricSpec())
    exact = grade_private(problem, truth.proposed_json, truth, rubric)
    assert exact.trace is not None
    values = dict(truth.coefficients)
    seed = canonical(
        [
            "private-software-transforms-v1",
            truth.identity.model_dump(mode="json"),
            exact.problem_sha256,
            slot_kind,
        ]
    )

    def ordering(key: Key) -> tuple[str, Key]:
        return digest(seed + canonical(list(key))), key

    keys = sorted(coordinates(problem), key=ordering)
    core = sorted(
        (
            key
            for key in exact.trace.essential
            if not isinstance(problem, SWProblem) or key[1] <= key[2]
        ),
        key=ordering,
    )
    secondary = sorted(
        (
            key
            for key in exact.trace.secondary
            if not isinstance(problem, SWProblem) or key[1] <= key[2]
        ),
        key=ordering,
    )
    catalog: list[tuple[str, bytes, bool]] = []

    def add(name: str, data: dict[Key, Fraction], spelling: str = "plain") -> None:
        if len(catalog) < 32:
            catalog.append(
                (name, serialize_map(problem, data, spelling=spelling), spelling != "plain")
            )

    def change(data: dict[Key, Fraction], key: Key, value: Fraction) -> None:
        data[key] = value
        if isinstance(problem, SWProblem):
            data[(key[0], key[2], key[1])] = value

    if slot_kind == "exact":
        add("canonical_exact", values)
    elif slot_kind == "equivalent":
        for spelling in ("plus_zero", "times_one", "divide_one"):
            add(spelling, values, spelling)
        # A serialization-only variant remains separately identifiable.
        catalog.append(
            ("outer_json_whitespace", b" " + serialize_map(problem, values) + b" ", False)
        )
    elif slot_kind == "critical":
        for key in keys:
            if values[key]:
                altered = values.copy()
                change(altered, key, -values[key])
                add(f"sign_flip:{key}", altered)
        for key in sorted(exact.trace.mandatory, key=ordering):
            altered = values.copy()
            change(altered, key, values[key] + 1)
            add(f"mandatory_violation:{key}", altered)
        for key in sorted(exact.trace.zero, key=ordering):
            altered = values.copy()
            change(altered, key, Fraction(1))
            add(f"spurious:{key}", altered)
        for index, alternative in enumerate(alternative_maps(problem, values)):
            add(f"public_alternative:{index}", dict(alternative))
    elif slot_kind in ("partial25", "partial50"):
        m = len(core)
        keep = 1 if slot_kind == "partial25" else m // 3 + 1
        if 0 < keep < m and (slot_kind != "partial25" or 3 * keep <= m):
            for factor in (2, 3):
                altered = values.copy()
                for key in core[keep:]:
                    change(altered, key, values[key] * factor)
                add(f"partial_core_factor:{factor}", altered)
    else:
        if core:
            for key in secondary:
                for factor in (2, 3):
                    altered = values.copy()
                    change(altered, key, values[key] * factor)
                    add(f"secondary_factor:{factor}:{key}", altered)
    attempts: list[TransformAttempt] = []
    seen: set[bytes] = set()
    selected = None
    for index, (algorithm, raw, algebraic) in enumerate(catalog):
        annotation = grade_private(problem, raw, truth, rubric)
        rejection = _expected_rejection(annotation, raw, seen, slot_kind, exact.truth_sha256)
        eligible = rejection is None
        if eligible and selected is None:
            selected = index
        attempts.append(
            TransformAttempt(
                index=index,
                algorithm=algorithm,
                candidate_final_json=raw,
                candidate_sha256=digest(raw),
                annotation=annotation,
                eligible=eligible,
                rejection=rejection,
                algebraic_equivalence=algebraic,
            )
        )
        seen.add(raw)
    return TransformInventory(
        problem_sha256=exact.problem_sha256,
        truth_sha256=exact.truth_sha256,
        slot_kind=slot_kind,
        attempts=tuple(attempts),
        selected_index=selected,
        state="selected" if selected is not None else "infeasible",
    )
