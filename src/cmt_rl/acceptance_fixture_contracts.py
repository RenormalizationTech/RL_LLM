"""Acceptance scientific evidence records; no software capability or custody grant."""

from fractions import Fraction
from pathlib import Path
from typing import Annotated, Literal, Self

from pydantic import Field, model_validator

from cmt_rl.dataset_keys import digest as physical_digest
from cmt_rl.dataset_keys import leakage_group_id
from cmt_rl.fixture_catalog_contracts import (
    digest,
    domain_hash,
)
from cmt_rl.fixture_catalog_spec import SPEC_SHA256
from cmt_rl.private_rubric_contracts import Problem
from cmt_rl.private_truth_worker import complete_map
from cmt_rl.tuning_fixture_contracts import (
    ReferenceCheck as ReferenceCheck,
)
from cmt_rl.tuning_fixture_contracts import (
    TuningAnnotation as AcceptanceAnnotation,
)
from cmt_rl.tuning_fixture_contracts import (
    TuningCatalog as AcceptanceCatalog,
)
from cmt_rl.tuning_fixture_contracts import (
    TuningCatalogRow as AcceptanceCatalogRow,
)
from cmt_rl.tuning_fixture_contracts import (
    admission_rejection as admission_rejection,
)
from cmt_rl.tuning_fixture_contracts import (
    catalogs_for_family as catalogs_for_family,
)
from cmt_verifier.contracts import StrictRecord, VersionOne
from cmt_verifier.operator_contracts import OperatorProblem, OperatorReference
from cmt_verifier.p1_contracts import P1Problem, P1Reference
from cmt_verifier.sw_contracts import SWProblem, SWReference

__all__ = [
    "AcceptanceAnnotation",
    "AcceptanceCatalogRow",
    "AcceptanceCatalog",
    "ReferenceCheck",
    "admission_rejection",
    "catalogs_for_family",
    "AcceptanceReferenceInput",
    "AcceptanceCatalogBuild",
    "Hash",
    "Reference",
    "source_pins_sha256",
    "verify_source_pins",
]

Hash = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
Reference = Annotated[P1Reference | SWReference | OperatorReference, Field(discriminator="method")]
# Direct scientific dependencies and their local transitive parser/contract primitives.
REUSED_SOURCE_SHA256: dict[str, str] = {
    "cmt_rl/tuning_fixture_contracts.py": (
        "cf64f8c1d4e7232aa6ebdda51f853650e519d37093a4a011abfb74d776e0a266"
    ),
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
    return domain_hash("acceptance-fixture-scientific-dependencies-v1", REUSED_SOURCE_SHA256)


def verify_source_pins() -> None:
    root = Path(__file__).resolve().parent.parent
    if not REUSED_SOURCE_SHA256:
        raise ValueError("Missing scientific dependency pins")
    for name, expected in REUSED_SOURCE_SHA256.items():
        if digest((root / name).read_bytes()) != expected:
            raise ValueError("Scientific dependency source mismatch: " + name)


class AcceptanceReferenceInput(StrictRecord):
    schema_version: VersionOne = 1
    role: Literal["judge_acceptance"] = "judge_acceptance"
    partition: Literal["ml_development"] = "ml_development"
    input_evidence: Literal["software_test", "acceptance_candidate"]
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
            raise ValueError("HP is excluded from acceptance roles")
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
        return domain_hash("acceptance-fixture-reference-input-v1", self.model_dump(mode="json"))

    def values(self) -> tuple[tuple[tuple[int, int, int], Fraction], ...]:
        r = self.reference
        parsed = r.terms if isinstance(r, OperatorReference) else r.coefficients
        return complete_map(self.problem, parsed)

    @property
    def binding_sha256(self) -> str:
        return domain_hash(
            "acceptance-fixture-construction-binding-v1",
            {
                "input_sha256": self.sha256,
                "role": self.role,
                "source_pins_sha256": source_pins_sha256(),
                "descriptor_spec_sha256": SPEC_SHA256,
            },
        )


class AcceptanceCatalogBuild(StrictRecord):
    protocol: Literal["acceptance-scientific-catalogs-v1"] = "acceptance-scientific-catalogs-v1"
    role: Literal["judge_acceptance"] = "judge_acceptance"
    input_evidence: Literal["software_test", "acceptance_candidate"]
    input_sha256: Hash
    binding_sha256: Hash
    source_pins_sha256: Hash
    descriptor_spec_sha256: Hash = SPEC_SHA256
    source_input: AcceptanceReferenceInput
    problem_json: Annotated[bytes, Field(max_length=65536)]
    reference_check: ReferenceCheck
    catalogs: Annotated[tuple[AcceptanceCatalog, ...], Field(min_length=4, max_length=6)]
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
