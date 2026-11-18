"""Distinct stage-B schemas; production parameters are prespecified and immutable."""

from typing import Literal, Self

from pydantic import model_validator

from cmt_rl.dataset_protocol import (
    FINAL_TARGETS,
    Assignment,
    BuildConfig,
    DescriptorVersions,
    ExclusionRegistry,
    FamilyCounts,
    FileHash,
    Hash,
    JsonRecord,
    PoolCaps,
    PoolConfig,
    PrivateRow,
    PublicRow,
)
from cmt_verifier.contracts import VersionOne

Purpose = Literal["sealed_ml", "software_validation"]
ACCEPTED_STAGE_A_REGISTRY_SHA256 = (
    "341de8956528aad99e30704c9366dc9455cf6bc08b7f5b4b9e72de54ca43469b"
)


class StageBConfig(PoolConfig):
    stage: Purpose
    protocol: Literal["cmt-dataset-stage-b-v1"] = "cmt-dataset-stage-b-v1"
    exclusion_freeze_sha256: Hash | None = None

    @model_validator(mode="after")
    def scope(self) -> Self:
        if self.stage == "sealed_ml":
            if (
                self.seed != 20261122
                or self.salt != "t6-stage-b-sealed-v1"
                or self.pool_caps != PoolCaps(p1=1000, sw=1000, normal_order=1000)
                or self.proposal_attempts != 64
                or self.counts != FINAL_TARGETS
                or self.exclusion_freeze_sha256 is None
            ):
                raise ValueError(
                    "Sealed stage B requires the prespecified production configuration"
                )
        else:
            # Reuse the stage-A small-software quota and balancing checks.
            BuildConfig.model_validate(
                self.model_dump(exclude={"protocol", "stage", "exclusion_freeze_sha256"})
            )
            if self.seed == 20261122 or self.salt == "t6-stage-b-sealed-v1":
                raise ValueError("Software tests cannot use the sealed production RNG identity")
        return self


class ExclusionFreeze(JsonRecord):
    schema_version: VersionOne = 1
    protocol: Literal["cmt-exclusion-freeze-v1"] = "cmt-exclusion-freeze-v1"
    base: FileHash
    journal_roots: tuple[str, ...]
    inspections: tuple[FileHash, ...]
    registry_sha256: Hash

    @model_validator(mode="after")
    def accepted_base(self) -> Self:
        if self.base.sha256 != ACCEPTED_STAGE_A_REGISTRY_SHA256:
            raise ValueError("Stage B must include the accepted cumulative stage-A base")
        paths = [self.base.path, *(row.path for row in self.inspections)]
        if len(paths) != len(set(paths)):
            raise ValueError("Duplicate exclusion freeze source")
        return self


class StageBManifest(JsonRecord):
    schema_version: VersionOne = 1
    protocol: Literal["cmt-dataset-stage-b-manifest-v1"] = "cmt-dataset-stage-b-manifest-v1"
    purpose: Purpose
    config: StageBConfig
    planned_final_targets: FamilyCounts = FINAL_TARGETS
    descriptor_versions: DescriptorVersions = DescriptorVersions()
    source_hashes: tuple[FileHash, ...]
    exclusion_registry: ExclusionRegistry
    exclusion_freeze: ExclusionFreeze | None = None
    pool_sha256: Hash
    files: tuple[FileHash, ...]
    assignments: tuple[Assignment, ...]

    @model_validator(mode="after")
    def purpose_matches(self) -> Self:
        if self.purpose != self.config.stage:
            raise ValueError("Stage-B manifest/config purpose mismatch")
        if self.purpose == "sealed_ml" and self.exclusion_freeze is None:
            raise ValueError("Sealed publication requires the exclusion freeze")
        return self


class ReferenceExample(JsonRecord):
    """Only the explicitly selected public problem and private grading reference."""

    public: PublicRow
    private: PrivateRow
