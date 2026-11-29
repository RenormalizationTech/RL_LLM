"""Private offline metadata only; no fixture access or evidence minting."""

from collections import Counter
from typing import Annotated, Literal, Self

from pydantic import Field, model_validator

from cmt_rl.judge_contracts import Hash
from cmt_rl.judge_observation_contracts import ObservationPlan, RecordedObservation, Ticks
from cmt_rl.judge_scores import ScoreValidation
from cmt_verifier.contracts import Identity, StrictRecord, VersionOne

Role = Literal["judge_rubric_tuning", "judge_acceptance"]
Family = Literal["p1", "sw", "normal_order"]
Slot = Literal["exact", "equivalent", "critical", "control", "panel"]
FAMILIES: tuple[Family, ...] = ("p1", "sw", "normal_order")
BASE_SLOTS = {"exact", "equivalent", "critical", "control"}


class CalibrationCase(StrictRecord):
    case_id: Identity
    group_id: Identity
    role: Role
    family: Family
    slot: Slot
    expected_ticks: Ticks
    critical: bool
    altered_component_class: (
        Literal[
            "mandatory",
            "secondary",
            "essential",
            "required_zero",
            "alternative",
            "mixed",
            "unspecified",
        ]
        | None
    ) = None
    equivalence: Literal["algebraic", "serialization"] | None = None
    candidate_sha256: Hash

    @model_validator(mode="after")
    def coherent(self) -> Self:
        if (self.slot == "equivalent") != (self.equivalence is not None):
            raise ValueError("Equivalence subtype belongs to equivalent slot only")
        if self.slot in ("exact", "equivalent") and self.expected_ticks != 4:
            raise ValueError("Correct base slots require exact expected score")
        if self.slot in ("critical", "control") and self.expected_ticks == 4:
            raise ValueError("Negative base slots must remain incorrect")
        if self.slot == "critical" and not self.critical:
            raise ValueError("Critical slot requires critical annotation")
        if self.critical and self.expected_ticks != 0:
            raise ValueError("Critical annotation requires expected zero")
        if self.family == "p1" and self.expected_ticks not in (0, 3, 4):
            raise ValueError("P1 has no quarter/half anchor")
        if self.slot == "panel" and (self.family, self.expected_ticks) not in (
            ("p1", 3),
            ("sw", 1),
            ("sw", 2),
        ):
            raise ValueError("Unsupported panel family/anchor")
        return self


class CalibrationOutcome(StrictRecord):
    """Supplied immutable evidence; historical retrieval is not another submission."""

    source: Literal["scheduled_fresh_submission"] = "scheduled_fresh_submission"
    record: RecordedObservation
    score: ScoreValidation

    @model_validator(mode="after")
    def coherent(self) -> Self:
        if (self.record.state == "valid") != (self.score.state == "ready"):
            raise ValueError("Observation/score availability mismatch")
        if self.record.score_ticks != self.score.score_ticks:
            raise ValueError("Observation/raw score ticks mismatch")
        return self


class CalibrationInput(StrictRecord):
    schema_version: VersionOne = 1
    role: Role
    cases: Annotated[tuple[CalibrationCase, ...], Field(min_length=220, max_length=220)]
    plan: ObservationPlan
    outcomes: Annotated[tuple[CalibrationOutcome, ...], Field(max_length=260)] = ()

    @model_validator(mode="after")
    def coherent(self) -> Self:
        cases = {c.case_id: c for c in self.cases}
        if len(cases) != 220 or any(c.role != self.role for c in self.cases):
            raise ValueError("Duplicate case or mixed role")
        groups: dict[str, list[CalibrationCase]] = {}
        for case in self.cases:
            groups.setdefault(case.group_id, []).append(case)
        families: Counter[str] = Counter()
        panels: Counter[tuple[str, int]] = Counter()
        algebraic: Counter[str] = Counter()
        for members in groups.values():
            family = members[0].family
            families[family] += 1
            if any(c.family != family for c in members):
                raise ValueError("Mixed family in group")
            base = [c for c in members if c.slot != "panel"]
            if len(base) != 4 or {c.slot for c in base} != BASE_SLOTS:
                raise ValueError("Every group needs four distinct base slots")
            if len({c.candidate_sha256 for c in members}) != len(members):
                raise ValueError("Final hashes must differ within group")
            anchors = [c.expected_ticks for c in members if c.slot == "panel"]
            if len(anchors) != len(set(anchors)):
                raise ValueError("Panel anchor requires distinct groups")
            panels.update((family, t) for t in anchors)
            algebraic[family] += sum(c.equivalence == "algebraic" for c in base)
        if families != Counter(p1=20, sw=20, normal_order=10):
            raise ValueError("Frozen 20/20/10 group quotas required")
        if panels != Counter({("p1", 3): 10, ("sw", 1): 5, ("sw", 2): 5}):
            raise ValueError("Frozen panel quotas required")
        if any(algebraic[f] < 5 for f in FAMILIES):
            raise ValueError("At least five algebraic equivalents per family required")
        schedule = self.plan.schedule
        if len(schedule) != 260 or self.plan.max_submissions != 260:
            raise ValueError("Frozen 260-observation budget required")
        originals = {s.case_id: s for s in schedule if s.replicate_index == 0}
        repeats = [s for s in schedule if s.replicate_index == 1]
        if len(originals) != 220 or set(originals) != set(cases) or len(repeats) != 40:
            raise ValueError("Schedule must cover 220 originals and 40 repeats")
        if any(s.replicate_index not in (0, 1) for s in schedule):
            raise ValueError("Only original and single repeat allowed")
        repeated: Counter[str] = Counter()
        for s in repeats:
            c = cases.get(s.case_id)
            if c is None or c.slot == "panel":
                raise ValueError("Repeat requires a known base case")
            original = originals[s.case_id]
            if s.request_fingerprint != original.request_fingerprint or s.order <= original.order:
                raise ValueError("Repeat must follow original with identical request")
            repeated[c.group_id] += 1
        if any(n != 4 for n in repeated.values()):
            raise ValueError("Repeat every base slot in selected groups")
        repeated_families = Counter(groups[g][0].family for g in repeated)
        if repeated_families != Counter(p1=4, sw=4, normal_order=2):
            raise ValueError("Frozen 4/4/2 repeat group quotas required")
        allowed = {self.plan.observation_id(s.order) for s in schedule}
        seen: set[str] = set()
        attempts: set[str] = set()
        deliveries: set[str] = set()
        terminal_proofs: set[str] = set()
        for outcome in self.outcomes:
            r = outcome.record
            if r.plan_digest != self.plan.digest or r.observation_id not in allowed:
                raise ValueError("Foreign plan/observation evidence")
            if r.observation_id in seen or r.attempt_id in attempts:
                raise ValueError("Duplicate observation or reused submission attempt")
            if r.delivery_id is not None:
                if r.delivery_id in deliveries:
                    raise ValueError("Reused delivery across distinct scheduled observations")
                deliveries.add(r.delivery_id)
            if r.proof_sha256 in terminal_proofs:
                raise ValueError("Reused terminal proof across distinct scheduled observations")
            terminal_proofs.add(r.proof_sha256)
            seen.add(r.observation_id)
            attempts.add(r.attempt_id)
        return self
