"""Offline private fixture contracts. These types are never runtime reward inputs."""

import hashlib
import json
from dataclasses import dataclass
from fractions import Fraction
from typing import Annotated, Any, Final, Literal, Self, cast

from pydantic import Field, TypeAdapter, model_validator

from cmt_verifier.contracts import Identity, StrictRecord, VersionOne
from cmt_verifier.operator_contracts import OperatorProblem
from cmt_verifier.p1_contracts import P1Problem
from cmt_verifier.sw_contracts import SWProblem

Problem = Annotated[P1Problem | SWProblem | OperatorProblem, Field(discriminator="family")]
PROBLEM_ADAPTER: TypeAdapter[Problem] = TypeAdapter(cast(Any, Problem))
Hash = Annotated[str, Field(pattern=r"^[a-f0-9]{64}$")]
Key = tuple[int, int, int]
ExactMap = tuple[tuple[Key, Fraction], ...]
RUBRIC_VERSION: Final = "private-component-rubric-v1"


def digest(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def canonical(value: object) -> bytes:
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    ).encode("utf-8")


def problem_bytes(problem: Problem) -> bytes:
    # JSON roundtrip revalidates nested instances, including model_copy forgeries.
    validated = PROBLEM_ADAPTER.validate_python(problem)
    return (
        PROBLEM_ADAPTER.validate_json(PROBLEM_ADAPTER.dump_json(validated))
        .model_dump_json()
        .encode()
    )


class TruthIdentity(StrictRecord):
    schema_version: VersionOne = 1
    case_id: Identity
    purpose: Literal["excluded_software", "manual_software"]


class TruthCertificate(StrictRecord):
    schema_version: VersionOne = 1
    protocol: Literal["private-truth-oracle-v1"] = "private-truth-oracle-v1"
    nonce: Hash
    request_sha256: Hash
    problem_sha256: Hash
    proposed_sha256: Hash
    identity_sha256: Hash
    source_sha256: Hash
    method: Literal[
        "characteristic-polynomial-v1", "linear-solve-bch-v1", "unnormalized-ladder-degree4-v1"
    ]
    result_sha256: Hash
    check_count: Annotated[int, Field(ge=1, le=180)]
    checks_passed: Annotated[int, Field(ge=0, le=180)]
    accepted: bool

    @model_validator(mode="after")
    def coherent(self) -> Self:
        count = {
            "characteristic-polynomial-v1": 5,
            "linear-solve-bch-v1": 17,
            "unnormalized-ladder-degree4-v1": 182,
        }[self.method]
        # Operator has 180 amplitude checks plus headroom/cutoff predicates.
        if self.method == "unnormalized-ladder-degree4-v1":
            count = 180
        if self.check_count != count or self.checks_passed > count:
            raise ValueError("Certificate check domain mismatch")
        if self.accepted != (self.check_count == self.checks_passed):
            raise ValueError("Certificate acceptance mismatch")
        return self


@dataclass(frozen=True, slots=True, weakref_slot=True, eq=False, init=False)
class VerifiedTruth:
    """Process-local capability; construction/copy/deserialization is not authority."""

    problem_json: bytes
    proposed_json: bytes
    identity: TruthIdentity
    certificate: TruthCertificate
    coefficients: ExactMap

    def __new__(cls) -> Self:
        raise TypeError("VerifiedTruth can only be minted by fresh certification")


class TruthUnavailable(StrictRecord):
    state: Literal["unavailable"] = "unavailable"
    reason: Literal[
        "bounds", "oracle_rejected", "timeout", "worker_died", "bad_ipc", "worker_error"
    ]
    problem_sha256: Hash
    proposed_sha256: Hash


class RubricSpec(StrictRecord):
    schema_version: VersionOne = 1
    version: Literal["private-component-rubric-v1"] = RUBRIC_VERSION
    max_transform_attempts: Annotated[int, Field(ge=32, le=32)] = 32


class ComponentTrace(StrictRecord):
    coordinates: tuple[Key, ...]
    mandatory: tuple[Key, ...]
    essential: tuple[Key, ...]
    secondary: tuple[Key, ...]
    zero: tuple[Key, ...]
    exact: tuple[Key, ...]
    independent_essential_count: Annotated[int, Field(ge=0, le=30)]
    independent_essential_exact: Annotated[int, Field(ge=0, le=30)]

    @model_validator(mode="after")
    def exhaustive(self) -> Self:
        parts = self.mandatory + self.essential + self.secondary + self.zero
        if (
            len(set(self.coordinates)) != len(self.coordinates)
            or len(set(parts)) != len(parts)
            or set(parts) != set(self.coordinates)
            or len(set(self.exact)) != len(self.exact)
            or not set(self.exact) <= set(self.coordinates)
            or self.independent_essential_exact > self.independent_essential_count
        ):
            raise ValueError("Component masks must be disjoint, exhaustive and exact")
        domains = (
            tuple((o, 0, 0) for o in range(3)),
            tuple((o, i, j) for o in range(3) for i in range(2) for j in range(2)),
            tuple((e, p, q) for e in range(1) for p in range(5) for q in range(5 - p)),
            tuple((e, p, q) for e in range(2) for p in range(5) for q in range(5 - p)),
        )
        if self.coordinates not in domains:
            raise ValueError("Trace must describe a complete supported coordinate domain")
        if any(
            tuple(sorted(part)) != part
            for part in (self.mandatory, self.essential, self.secondary, self.zero, self.exact)
        ):
            raise ValueError("Trace masks must use canonical coordinate order")
        size = len(self.coordinates)
        if size == 3:
            if (
                self.mandatory != ((0, 0, 0),)
                or not set(self.essential) <= {(2, 0, 0)}
                or not set(self.secondary) <= {(1, 0, 0)}
            ):
                raise ValueError("P1 component orders/mandatory identity mismatch")
        elif size == 12:
            if (
                self.mandatory != tuple((0, i, j) for i in range(2) for j in range(2))
                or any(key[0] != 2 for key in self.essential)
                or any(key[0] != 1 for key in self.secondary)
            ):
                raise ValueError("SW component orders/mandatory block mismatch")
        elif self.mandatory or (size == 30 and self.secondary):
            raise ValueError("Operator component masks use no mandatory block; HP is binary")
        if size == 12 and any(
            (order, j, i) not in part
            for part in (self.mandatory, self.essential, self.secondary, self.zero)
            for order, i, j in part
        ):
            raise ValueError("SW truth masks must retain both symmetric cells")
        matrix = size == 12
        core = tuple(key for key in self.essential if not matrix or key[1] <= key[2])
        if self.independent_essential_count != len(core) or self.independent_essential_exact != sum(
            key in self.exact for key in core
        ):
            raise ValueError("Independent component counts do not match complete masks")
        return self


class RubricAnnotation(StrictRecord):
    schema_version: VersionOne = 1
    rubric_sha256: Hash
    problem_sha256: Hash
    truth_sha256: Hash
    candidate_sha256: Hash
    source_sha256: Hash
    certificate_sha256: Hash
    state: Literal["graded", "format_rejected", "unavailable"]
    judge_eligible: bool
    ticks: Annotated[int, Field(ge=0, le=4)] | None
    trace: ComponentTrace | None
    reasons: tuple[str, ...]
    critical_predicates: tuple[str, ...]
    reachable_ticks: tuple[Annotated[int, Field(ge=0, le=4)], ...]

    @model_validator(mode="after")
    def state_fields(self) -> Self:
        graded = self.state == "graded"
        if self.judge_eligible != graded or (self.ticks is not None) != graded:
            raise ValueError("Only graded annotations have ticks and eligibility")
        if (self.trace is not None) != graded:
            raise ValueError("Only graded annotations have complete component trace")
        if not self.reasons or tuple(sorted(set(self.reachable_ticks))) != self.reachable_ticks:
            raise ValueError("Reasons and canonical reachable anchor set are required")
        if not graded:
            if self.critical_predicates or self.reachable_ticks:
                raise ValueError("Ungraded annotations cannot claim scoring predicates/anchors")
            return self
        assert self.trace is not None
        all_exact = len(self.trace.exact) == len(self.trace.coordinates)
        if (self.ticks == 4) != all_exact or self.ticks not in self.reachable_ticks:
            raise ValueError("Ticks contradict exactness or reachable anchors")
        if self.ticks == 4 and (self.reasons != ("all_exact",) or self.critical_predicates):
            raise ValueError("Exact grade must precede all critical alternatives")
        if self.critical_predicates and (self.ticks != 0 or self.reasons != ("critical_error",)):
            raise ValueError("Critical predicates require critical zero grade")
        m, k = self.trace.independent_essential_count, self.trace.independent_essential_exact
        if self.ticks in (1, 2) and not (
            0 < k < m
            and self.ticks == (1 if 3 * k <= m else 2)
            and self.reasons == ("partial_exact_core",)
            and set(self.trace.secondary) <= set(self.trace.exact)
        ):
            raise ValueError("Partial ticks contradict component counts/secondary exactness")
        if self.ticks == 3 and not (
            m > 0
            and k == m
            and set(self.trace.secondary) - set(self.trace.exact)
            and self.reasons == ("same_sign_secondary_only",)
        ):
            raise ValueError("Secondary-only ticks contradict trace")
        if self.ticks in (1, 2, 3) and (
            self.critical_predicates
            or not set(self.trace.mandatory) <= set(self.trace.exact)
            or not set(self.trace.zero) <= set(self.trace.exact)
        ):
            raise ValueError("Partial grade cannot violate identity/zero obligations")
        if len(self.trace.coordinates) == 30 and self.ticks not in (0, 4):
            raise ValueError("HP annotations are binary")
        return self
