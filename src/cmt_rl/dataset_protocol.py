"""Strict T6 stage-A protocol. This schema cannot authorize sealed generation."""

import json
import os
from pathlib import Path
from typing import Annotated, Literal, Self

from pydantic import Field, model_validator

from cmt_rl.dataset_identity import SEALED_POOL_SALT, reject_software_seed
from cmt_rl.dataset_keys import Family
from cmt_rl.p1_development import _reject_config_constant, _unique_config_object
from cmt_verifier.contracts import StrictRecord, VersionOne
from cmt_verifier.operator_contracts import OperatorProblem, OperatorReference
from cmt_verifier.operator_oracle import OperatorOracleResult
from cmt_verifier.p1_contracts import P1Problem, P1Reference
from cmt_verifier.p1_oracle import P1OracleResult
from cmt_verifier.sw_contracts import SWProblem, SWReference
from cmt_verifier.sw_oracle import SWOracleResult

Hash = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
PrimaryFamily = Literal["p1", "sw", "normal_order"]
Partition = Literal["train", "ml_development", "parameter_test", "structural_test"]
Role = Literal["model_selection", "judge_rubric_tuning", "judge_acceptance"]
Problem = Annotated[P1Problem | SWProblem | OperatorProblem, Field(discriminator="family")]
Reference = Annotated[P1Reference | SWReference | OperatorReference, Field(discriminator="method")]
Oracle = Annotated[
    P1OracleResult | SWOracleResult | OperatorOracleResult, Field(discriminator="method")
]


class JsonRecord(StrictRecord):
    @classmethod
    def from_json(cls, payload: str) -> Self:
        json.loads(
            payload, object_pairs_hook=_unique_config_object, parse_constant=_reject_config_constant
        )
        return cls.model_validate_json(payload)


class Counts(StrictRecord):
    train: Annotated[int, Field(ge=0, le=5000)]
    ml_development: Annotated[int, Field(ge=0, le=5000)]
    parameter_test: Annotated[int, Field(ge=0, le=5000)]
    structural_test: Annotated[int, Field(ge=0, le=5000)]

    @model_validator(mode="after")
    def roles(self) -> Self:
        if self.ml_development % 4:
            raise ValueError("ML-development counts must allow exact 50/25/25 roles")
        return self


class FamilyCounts(StrictRecord):
    p1: Counts
    sw: Counts
    normal_order: Counts


FINAL_TARGETS = FamilyCounts(
    p1=Counts(train=400, ml_development=80, parameter_test=100, structural_test=80),
    sw=Counts(train=400, ml_development=80, parameter_test=100, structural_test=60),
    normal_order=Counts(train=200, ml_development=40, parameter_test=60, structural_test=40),
)


class PoolCaps(StrictRecord):
    p1: Annotated[int, Field(ge=0, le=1000)]
    sw: Annotated[int, Field(ge=0, le=1000)]
    normal_order: Annotated[int, Field(ge=0, le=1000)]


class PoolConfig(JsonRecord):
    schema_version: VersionOne = 1
    seed: Annotated[int, Field(ge=0, lt=2**32)]
    salt: Annotated[str, Field(min_length=1, max_length=64)]
    pool_caps: PoolCaps
    counts: FamilyCounts
    proposal_attempts: Annotated[int, Field(ge=1, le=128)] = 64
    exclusion_registry_sha256: Hash

    @model_validator(mode="after")
    def reserved_rng(self) -> Self:
        if getattr(self, "stage", None) != "sealed_ml":
            reject_software_seed(self.seed)
            if self.salt == SEALED_POOL_SALT:
                raise ValueError("Salt is reserved for sealed production data")
        return self

    @classmethod
    def load(cls, path: str | Path) -> Self:
        return cls.from_json(Path(path).read_text(encoding="utf-8"))


class BuildConfig(PoolConfig):
    stage: Literal["software_validation"] = "software_validation"
    protocol: Literal["cmt-dataset-stage-a-v1"] = "cmt-dataset-stage-a-v1"

    @model_validator(mode="after")
    def software_only(self) -> Self:
        for family in ("p1", "sw", "normal_order"):
            counts = getattr(self.counts, family)
            if sum(counts.model_dump().values()) > 100:
                raise ValueError("Stage A is capped at 100 software rows per family")
        if any(
            value % 4
            for value in (
                self.counts.p1.train,
                self.counts.p1.ml_development,
                self.counts.p1.parameter_test,
            )
        ):
            raise ValueError("P1 ordinary allocations must balance four predicates")
        if self.counts.p1.structural_test % 2:
            raise ValueError("P1 structural allocation must balance two predicates")
        return self


class ExclusionSource(StrictRecord):
    name: str
    sha256: Hash
    groups: tuple[Hash, ...]


class ExclusionGroup(StrictRecord):
    family: Family
    leakage_group_id: Hash


class ExclusionRegistry(JsonRecord):
    schema_version: VersionOne = 1
    version: Literal["software-exclusions-v1"] = "software-exclusions-v1"
    sources: tuple[ExclusionSource, ...]
    groups: tuple[ExclusionGroup, ...]

    @model_validator(mode="after")
    def unique(self) -> Self:
        ids = [row.leakage_group_id for row in self.groups]
        if len(ids) != len(set(ids)) or set(ids) != {
            key for source in self.sources for key in source.groups
        }:
            raise ValueError("Exclusion source/group accounting mismatch")
        return self


class Candidate(StrictRecord):
    family: PrimaryFamily
    index: Annotated[int, Field(ge=0)]
    problem: Problem


class Assignment(StrictRecord):
    example_id: Hash
    leakage_group_id: Hash
    family: PrimaryFamily
    partition: Partition
    development_role: Role | None = None
    predicate: str

    @model_validator(mode="after")
    def role(self) -> Self:
        if (self.partition == "ml_development") != (self.development_role is not None):
            raise ValueError("Development roles apply exactly to ML-development allocations")
        return self


class PublicRow(JsonRecord):
    example_id: Hash
    problem: Problem
    prompt: str


class PrivateRow(JsonRecord):
    assignment: Assignment
    full_instance_hash: Hash
    reference: Reference
    oracle: Oracle
    candidate_index: Annotated[int, Field(ge=0)]


class FileHash(StrictRecord):
    path: str
    sha256: Hash


class PoolAuditRow(StrictRecord):
    family: PrimaryFamily
    index: int
    full_instance_hash: Hash | None
    leakage_group_id: Hash | None
    predicate: str | None
    excluded: bool
    rejection: str | None = None


class PoolReport(JsonRecord):
    schema_version: VersionOne = 1
    rows: tuple[PoolAuditRow, ...]
    structural_promotions: tuple[Hash, ...]
    available_groups: tuple[tuple[str, str, int], ...]
    raw_structural_patterns: tuple[tuple[str, ...], ...]
    raw_structural_adjoint_classes: int
    shortfalls: tuple[str, ...]
    final_target_shortfalls: tuple[str, ...]


class InspectionInventory(JsonRecord):
    schema_version: VersionOne = 1
    purpose: Literal[
        "software_validation_inspection",
        "pending_sealed_pool_inspection",
        "failed_sealed_pool_inspection",
        "sealed_generation_provenance",
    ] = "software_validation_inspection"
    config_sha256: Hash
    pool_sha256: Hash
    groups: tuple[ExclusionGroup, ...]
    attempted_rows: Annotated[int, Field(ge=0)]
    constructed_rows: Annotated[int, Field(ge=0)]
    construction_failures: tuple[PoolAuditRow, ...]

    @model_validator(mode="after")
    def accounting(self) -> Self:
        if self.constructed_rows + len(self.construction_failures) != self.attempted_rows:
            raise ValueError("Inspected construction accounting mismatch")
        if any(row.full_instance_hash is not None for row in self.construction_failures):
            raise ValueError("Construction failures cannot claim instance hashes")
        return self

    def write_new(self, path: Path) -> None:
        from cmt_rl.dataset_keys import canonical_json

        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as stream:
            stream.write((canonical_json(self.model_dump(mode="json")) + "\n").encode())
            stream.flush()
            os.fsync(stream.fileno())
        descriptor = os.open(path.parent, os.O_DIRECTORY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)


class DescriptorVersions(StrictRecord):
    p1: Literal["p1-leakage-v1"] = "p1-leakage-v1"
    sw: Literal["sw-leakage-v1"] = "sw-leakage-v1"
    normal_order: Literal["normal-leakage-v1"] = "normal-leakage-v1"
    hp_demo: Literal["hp-related-demonstration-v1"] = "hp-related-demonstration-v1"


class ContentManifest(JsonRecord):
    schema_version: VersionOne = 1
    purpose: Literal["software_validation"] = "software_validation"
    config: BuildConfig
    planned_final_targets: FamilyCounts = FINAL_TARGETS
    descriptor_versions: DescriptorVersions = DescriptorVersions()
    source_hashes: tuple[FileHash, ...]
    exclusion_registry: ExclusionRegistry
    pool_sha256: Hash
    files: tuple[FileHash, ...]
    assignments: tuple[Assignment, ...]
    future_ml_exclusions: tuple[ExclusionGroup, ...]


class ExecutionMetadata(JsonRecord):
    schema_version: VersionOne = 1
    workers: Annotated[int, Field(ge=1, le=4)]
    python: str
    recorded_at_utc: str


class CompleteMarker(JsonRecord):
    schema_version: VersionOne = 1
    content_sha256: Hash
    execution_sha256: Hash


class PolicyExample(StrictRecord):
    example_id: Hash
    prompt: str
