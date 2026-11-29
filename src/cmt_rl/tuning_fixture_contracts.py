"""Tuning scientific evidence records; no software capability or custody grant."""

from fractions import Fraction
from pathlib import Path
from typing import Annotated, Literal, Self

from pydantic import Field, model_validator

from cmt_rl.dataset_keys import digest as physical_digest
from cmt_rl.dataset_keys import leakage_group_id
from cmt_rl.fixture_catalog_construct import descriptors
from cmt_rl.fixture_catalog_contracts import (
    CatalogId,
    CompleteMap,
    Construction,
    Descriptor,
    Rejection,
    TierSummary,
    check_map,
    digest,
    domain_hash,
)
from cmt_rl.fixture_catalog_spec import SPEC_SHA256
from cmt_rl.private_rubric_contracts import ComponentTrace, Problem
from cmt_rl.private_truth_worker import complete_map
from cmt_verifier.contracts import StrictRecord, VersionOne
from cmt_verifier.operator_contracts import OperatorProblem, OperatorReference
from cmt_verifier.p1_contracts import P1Problem, P1Reference
from cmt_verifier.sw_contracts import SWProblem, SWReference

Hash = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
Reference = Annotated[P1Reference | SWReference | OperatorReference, Field(discriminator="method")]
# Direct scientific dependencies and their local transitive parser/contract primitives.
REUSED_SOURCE_SHA256: dict[str, str] = {
    "cmt_verifier/schrieffer_wolff.py": (
        "f5a63dca05072b3e39bc5f5956f63de25c6f1a85c9a2c2f35710b180e0fb7840"
    ),
    "cmt_rl/fixture_catalog.py": (
        "38a5fae984664ee2c8c67463015683b97bbcd5db064e7377552daed9871bd7f2"
    ),
    "cmt_rl/dataset_keys.py": ("f4914abc2e70281b4011b9f8bb60262669e542b3d2918c1e202c497af093ce51"),
    "cmt_rl/fixture_catalog_construct.py": (
        "74baa810abff267101a15b0568ca7784b78f0e8fdc88006e039a9b147de3a299"
    ),
    "cmt_rl/fixture_catalog_contracts.py": (
        "4718c4546903389932b38f0cb1324efedba0387a46de382a85c53ac1d982714b"
    ),
    "cmt_rl/fixture_catalog_spec.py": (
        "f99db2a8056d4ab2ce09375db5f920fc65c9a9b14f2864c2f46f00b7954f6008"
    ),
    "cmt_rl/private_rubric.py": (
        "6bf8324235e60715d0848fd33e4c9bbab49b7b16f02f7b8c56f8468f36e3e4e3"
    ),
    "cmt_rl/private_rubric_contracts.py": (
        "6844b2f49460c71bb1865c6965e5f5830d978efb3a0a0ccb225609be3dfdaabc"
    ),
    "cmt_rl/private_truth_worker.py": (
        "98381d4e03cb1879c9d91f93f22a0636ea0681ec8370f4788061661f49698376"
    ),
    "cmt_rl/private_fixture_transforms.py": (
        "be6d2ec519651db277e93889eeff8850f55a4225bd8e4cb4f14ba48108570469"
    ),
    "cmt_verifier/contracts.py": (
        "fb731bc1013395593160407f5d605705bdd9ccc85e1ac6dbdce302fd37a03fa6"
    ),
    "cmt_verifier/rational.py": (
        "3f0ab7e3666a191d185e0853b050de6e3fc3a475fe92a84ab551cc08f74e3dc0"
    ),
    "cmt_verifier/p1_contracts.py": (
        "d7b0b80043adafa3aec00590cd8e90353d29f4b557a58ac6762b28d3e75dc326"
    ),
    "cmt_verifier/sw_contracts.py": (
        "7454690c7d54d611ad2c8e232ad3670d704775d0bcea230a05c5749ee9e8d5d4"
    ),
    "cmt_verifier/operator_contracts.py": (
        "a387287c89855346462f3f20a4e8729e90a6760e881da5d10ed21be4d94dbf29"
    ),
    "cmt_verifier/p1_oracle.py": (
        "7b3702bcfecff417c73de455fcffd158027f8fbf1e5c76bb26dc190204418943"
    ),
    "cmt_verifier/sw_oracle.py": (
        "cc8670a5bde21d41065a0d682dc3e04faa4b6baaf7214858e4017aa1178ead72"
    ),
    "cmt_verifier/operator_oracle.py": (
        "8ec0d7fc9f8d1d60062ff65d7317771070ba4de079fcbd64485b8a9c34a3135c"
    ),
    "cmt_verifier/operators.py": (
        "1c584526fcb4a502a17d82c4eb7a7866454e3b06cb125e37fd5ca9eec3f2abdb"
    ),
    "cmt_verifier/perturbation.py": (
        "48d6d108afa414568a66801cf17b3b3995124a439d7dcfa7948ecf01f17e9f2d"
    ),
}


def source_pins_sha256() -> str:
    return domain_hash("tuning-fixture-scientific-dependencies-v1", REUSED_SOURCE_SHA256)


def verify_source_pins() -> None:
    root = Path(__file__).resolve().parent.parent
    if not REUSED_SOURCE_SHA256:
        raise ValueError("Missing scientific dependency pins")
    for name, expected in REUSED_SOURCE_SHA256.items():
        if digest((root / name).read_bytes()) != expected:
            raise ValueError("Scientific dependency source mismatch: " + name)


def catalogs_for_family(problem: Problem) -> tuple[CatalogId, ...]:
    base: tuple[CatalogId, ...] = ("exact", "equivalent", "critical", "base_control")
    if isinstance(problem, P1Problem):
        return (*base, "panel_p1_75")
    if isinstance(problem, SWProblem):
        return (*base, "panel_sw_25", "panel_sw_50")
    return base


class TuningReferenceInput(StrictRecord):
    schema_version: VersionOne = 1
    role: Literal["judge_rubric_tuning"] = "judge_rubric_tuning"
    partition: Literal["ml_development"] = "ml_development"
    input_evidence: Literal["software_test", "tuning_candidate"]
    # Supplied metadata, not proof of inventory membership or authorization.
    content_sha256: Hash
    plan_sha256: Hash
    example_id: Hash
    leakage_group_id: Hash
    problem: Problem
    reference: Reference

    @model_validator(mode="after")
    def identity(self) -> Self:
        p, r = self.problem, self.reference
        if isinstance(p, OperatorProblem) and p.task != "normal_order":
            raise ValueError("HP is excluded from tuning roles")
        expected_type = (
            P1Reference
            if isinstance(p, P1Problem)
            else (SWReference if isinstance(p, SWProblem) else OperatorReference)
        )
        if type(r) is not expected_type or r.problem_digest != p.digest():
            raise ValueError("Typed reference/family/problem digest mismatch")
        physical = p.model_dump(mode="json", exclude={"problem_id"})
        if p.problem_id != self.example_id or physical_digest(physical) != self.example_id:
            raise ValueError("Public example/problem identity mismatch")
        if leakage_group_id(p) != self.leakage_group_id:
            raise ValueError("Leakage group does not match public physics")
        return self

    @property
    def sha256(self) -> str:
        return domain_hash("tuning-fixture-reference-input-v1", self.model_dump(mode="json"))

    def values(self) -> tuple[tuple[tuple[int, int, int], Fraction], ...]:
        r = self.reference
        parsed = r.terms if isinstance(r, OperatorReference) else r.coefficients
        return complete_map(self.problem, parsed)

    @property
    def binding_sha256(self) -> str:
        return domain_hash(
            "tuning-fixture-construction-binding-v1",
            {
                "input_sha256": self.sha256,
                "role": self.role,
                "source_pins_sha256": source_pins_sha256(),
                "descriptor_spec_sha256": SPEC_SHA256,
            },
        )


class ReferenceCheck(StrictRecord):
    protocol: Literal["tuning-reference-check-v1"] = "tuning-reference-check-v1"
    input_sha256: Hash
    source_pins_sha256: Hash
    state: Literal["certified", "rejected", "unavailable"]
    reason: Literal["checked", "timeout", "worker_error", "bad_ipc", "bounds"]
    method: (
        Literal[
            "characteristic-polynomial-v1", "linear-solve-bch-v1", "unnormalized-ladder-degree4-v1"
        ]
        | None
    ) = None
    checks: Annotated[tuple[bool, ...], Field(max_length=182)] = ()
    oracle_result_sha256: Hash | None = None

    @model_validator(mode="after")
    def coherent(self) -> Self:
        if self.state == "unavailable":
            if self.reason == "checked" or self.method or self.checks or self.oracle_result_sha256:
                raise ValueError("Unavailable reference has no certification")
        else:
            counts = {
                "characteristic-polynomial-v1": 5,
                "linear-solve-bch-v1": 17,
                "unnormalized-ladder-degree4-v1": 182,
            }
            if (
                self.reason != "checked"
                or len(self.checks) != counts.get(self.method or "", -1)
                or self.oracle_result_sha256 is None
                or (self.state == "certified") != all(self.checks)
            ):
                raise ValueError("Reference check predicates/state mismatch")
        return self


class TuningAnnotation(StrictRecord):
    """Supplied-reference component evaluation, requiring independent R1 review."""

    state: Literal["graded", "format_rejected"]
    ticks: Annotated[int, Field(ge=0, le=4)] | None
    trace: ComponentTrace | None
    reasons: tuple[str, ...]
    critical_predicates: tuple[str, ...]
    reachable_ticks: tuple[Annotated[int, Field(ge=0, le=4)], ...]
    candidate_map: CompleteMap | None

    @model_validator(mode="after")
    def coherent(self) -> Self:
        if self.state == "format_rejected":
            if (
                self.ticks is not None
                or self.trace is not None
                or self.candidate_map is not None
                or self.critical_predicates
                or self.reachable_ticks
            ):
                raise ValueError("Format rejection is not a grade")
        else:
            if self.trace is None or self.ticks is None or self.candidate_map is None:
                raise ValueError("Graded annotation needs complete map and masks")
            check_map(self.candidate_map)
            if self.ticks not in self.reachable_ticks or (
                self.critical_predicates and self.ticks != 0
            ):
                raise ValueError("Grade/critical/reachability mismatch")
            if (self.ticks == 4) != (len(self.trace.exact) == len(self.trace.coordinates)):
                raise ValueError("Exact score requires all coordinates exact")
        return self


class TuningCatalogRow(StrictRecord):
    descriptor: Descriptor
    construction: Construction | None
    admission_state: Literal["not_run", "graded", "format_rejected", "unavailable"]
    annotation: TuningAnnotation | None = None
    rejection: Rejection | None = None
    locally_eligible: bool = False
    active_tier_eligible: bool = False

    @model_validator(mode="after")
    def coherent(self) -> Self:
        p, a = self.construction, self.annotation
        if self.admission_state in ("not_run", "unavailable"):
            if (
                a is not None
                or self.rejection
                or self.locally_eligible
                or self.active_tier_eligible
            ):
                raise ValueError("Unevaluated/unavailable rows have no grade")
            if self.admission_state == "not_run" and p is not None and p.raw is not None:
                raise ValueError("Constructed candidate requires an admission disposition")
        else:
            if p is None or p.raw is None or a is None or a.state != self.admission_state:
                raise ValueError("Missing candidate/annotation disposition")
            if self.admission_state == "format_rejected":
                if self.rejection != "format_rejected" or self.locally_eligible:
                    raise ValueError("Format rejection cannot be eligible")
            elif self.locally_eligible != (self.rejection is None):
                raise ValueError("Eligibility/rejection mismatch")
        if self.active_tier_eligible and not self.locally_eligible:
            raise ValueError("Active eligibility requires local eligibility")
        return self


def admission_rejection(
    descriptor: Descriptor,
    annotation: TuningAnnotation,
    admitted: bytes,
    exact: bytes,
    seen: set[bytes],
) -> Rejection | None:
    """Frozen S2b ordering, re-expressed without its software authority types."""
    gate = descriptor.admission_gate
    if admitted in seen:
        return "duplicate_admitted_bytes"
    if annotation.ticks != gate.target_ticks:
        return "target_ticks_mismatch"
    if gate.kind == "equivalent" and admitted == exact:
        return "not_distinct_from_exact"
    if (
        gate.kind in ("critical", "control_critical_fallback")
        and not annotation.critical_predicates
    ):
        return "critical_predicate_required"
    if gate.kind == "control_noncritical_zero" and annotation.critical_predicates:
        return "noncritical_zero_required"
    return None


class TuningCatalog(StrictRecord):
    catalog_id: CatalogId
    records: Annotated[tuple[TuningCatalogRow, ...], Field(min_length=1, max_length=32)]
    control_tier_summary: TierSummary
    state: Literal["complete", "unavailable"]
    abort_reason: Literal["reference_not_certified", "internal_error"] | None = None

    @model_validator(mode="after")
    def inventory(self) -> Self:
        ds = descriptors(self.catalog_id)
        if tuple(r.descriptor for r in self.records) != ds:
            raise ValueError("Complete original descriptor inventory/order required")
        aborted = False
        seen: set[bytes] = set()
        # Exact bytes are supplied by the source-exact catalog; equivalent validation
        # additionally occurs against the reference in build_tuning_catalogs.
        for r in self.records:
            if aborted and (r.admission_state != "not_run" or r.construction is not None):
                raise ValueError("Work after catalog abort")
            aborted |= r.admission_state == "unavailable" or r.construction is None
            if r.admission_state == "graded":
                assert r.construction is not None and r.construction.raw is not None
                admitted = r.construction.raw.strip(b" \t\r\n")
                if admitted in seen and r.rejection != "duplicate_admitted_bytes":
                    raise ValueError("Repeated admitted bytes were not rejected")
                seen.add(admitted)
        if (self.state == "unavailable") != aborted or (self.abort_reason is not None) != aborted:
            raise ValueError("Catalog abort state mismatch")
        tiers = ("partial", "noncritical_zero", "critical_fallback")
        positions = {
            tier: tuple(
                r.descriptor.position
                for r in self.records
                if self.catalog_id == "base_control"
                and r.locally_eligible
                and r.descriptor.admission_gate.kind == "control_" + tier
            )
            for tier in tiers
        }
        active = next((t for t in tiers if positions[t]), "none")
        if self.control_tier_summary.model_dump() != {
            "active_tier": active,
            **{t + "_positions": positions[t] for t in tiers},
        }:
            raise ValueError("Control tier summary mismatch")
        if any(
            r.active_tier_eligible
            != (
                r.locally_eligible
                and (
                    self.catalog_id != "base_control"
                    or r.descriptor.admission_gate.kind == "control_" + active
                )
            )
            for r in self.records
        ):
            raise ValueError("Control active-tier rule mismatch")
        return self


class TuningCatalogBuild(StrictRecord):
    protocol: Literal["tuning-scientific-catalogs-v1"] = "tuning-scientific-catalogs-v1"
    role: Literal["judge_rubric_tuning"] = "judge_rubric_tuning"
    input_evidence: Literal["software_test", "tuning_candidate"]
    input_sha256: Hash
    binding_sha256: Hash
    source_pins_sha256: Hash
    descriptor_spec_sha256: Hash = SPEC_SHA256
    source_input: TuningReferenceInput
    problem_json: Annotated[bytes, Field(max_length=65536)]
    reference_check: ReferenceCheck
    catalogs: Annotated[tuple[TuningCatalog, ...], Field(min_length=4, max_length=6)]
    independent_annotation_status: Literal["pending_R1_cross_check"] = "pending_R1_cross_check"
    allocation_status: Literal["not_implemented_stage1"] = "not_implemented_stage1"
    export_status: Literal["not_implemented_stage1"] = "not_implemented_stage1"

    @model_validator(mode="after")
    def binding(self) -> Self:
        if (
            self.source_input.sha256 != self.input_sha256
            or self.source_input.binding_sha256 != self.binding_sha256
            or self.problem_json != self.source_input.problem.model_dump_json().encode()
            or self.input_evidence != self.source_input.input_evidence
        ):
            raise ValueError("Source input/catalog binding mismatch")
        if (
            self.reference_check.input_sha256 != self.input_sha256
            or self.reference_check.source_pins_sha256 != self.source_pins_sha256
            or self.descriptor_spec_sha256 != SPEC_SHA256
            or self.source_pins_sha256 != source_pins_sha256()
        ):
            raise ValueError("Reference/catalog source binding mismatch")
        if self.reference_check.state != "certified" and any(
            c.abort_reason != "reference_not_certified" for c in self.catalogs
        ):
            raise ValueError("Uncertified reference cannot construct catalogs")
        ids = tuple(c.catalog_id for c in self.catalogs)
        if ids != catalogs_for_family(self.source_input.problem):
            raise ValueError("Exact family catalog set/order required")
        return self
