"""Independent reviewed data pins and closed specification boundaries."""

import hashlib
import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from cmt_rl.fixture_catalog_construct import descriptors
from cmt_rl.fixture_catalog_contracts import Descriptor, SoftwareBinding, canonical
from cmt_rl.fixture_catalog_spec import (
    BINDING_BYTES,
    BINDINGS_SHA256,
    NORMATIVE_BYTES,
    SPEC_SHA256,
    normative,
    plain,
    software_bindings,
)

ROOT = Path(__file__).resolve().parents[1]


def test_exact_reviewed_bytes() -> None:
    assert (
        NORMATIVE_BYTES
        == (ROOT / "artifacts/judge-fixtures/s2/s2b-normative-v2.canonical.json").read_bytes()
    )
    assert (
        BINDING_BYTES
        == (ROOT / "data/fixtures/judge_fixture_s2b_software_bindings.json").read_bytes()
    )
    assert hashlib.sha256(b"fixture-s2b-spec-v1\0" + NORMATIVE_BYTES).hexdigest() == SPEC_SHA256
    assert hashlib.sha256(BINDING_BYTES).hexdigest() == BINDINGS_SHA256
    assert canonical(plain(normative())) == NORMATIVE_BYTES
    assert len(software_bindings()) == 7


def test_spec_is_deeply_immutable_and_owned() -> None:
    with pytest.raises(TypeError):
        normative()["protocol"] = "forged"  # type: ignore[index]
    with pytest.raises(TypeError):
        normative()["tables"]["exact"][0]["arguments"]["hidden"] = 1
    copied = plain(normative())
    copied["tables"]["exact"][0]["position"] = 4
    assert descriptors("exact")[0].position == 0
    for entry in software_bindings():
        b = SoftwareBinding.model_validate_json(canonical(plain(entry["binding"])))
        assert b.sha256 == entry["binding_sha256"]


def test_every_descriptor_exact_projection() -> None:
    total = 0
    for catalog in normative()["catalog_order"]:
        rows = descriptors(catalog)
        assert [d.projection() for d in rows] == plain(normative()["tables"][catalog])
        total += len(rows)
    assert total == 169


@pytest.mark.parametrize(
    "mutation", ["position_bool", "position_float", "arguments", "gate", "unknown", "copy"]
)
def test_strict_descriptor(mutation: str) -> None:
    row = descriptors("equivalent")[0]
    data = row.projection()
    if mutation == "position_bool":
        data["position"] = True
    elif mutation == "position_float":
        data["position"] = 0.0
    elif mutation == "arguments":
        data["arguments"]["rank"] = 0
    elif mutation == "gate":
        data["admission_gate"]["target_ticks"] = 3
    elif mutation == "unknown":
        data["secret"] = 1
    else:
        with pytest.raises(ValidationError):
            Descriptor.model_validate(row.model_copy(update={"position": True}))
        return
    with pytest.raises(ValueError):
        Descriptor.model_validate_json(json.dumps(data))


@pytest.mark.parametrize(
    "raw",
    [
        b'{"schema_version":1,"schema_versi\\u006fn":1}',
        b'{"schema_version":NaN}',
        b'{"schema_version":1.0}',
        b'{"schema_version":true}',
        b"[" * 25 + b"]" * 25,
    ],
)
def test_strict_json(raw: bytes) -> None:
    with pytest.raises(ValueError):
        SoftwareBinding.model_validate_json(raw)


def test_forged_nested_gate_and_arguments_rejected() -> None:
    row = descriptors("equivalent")[0]
    with pytest.raises(ValidationError):
        Descriptor.model_validate(
            row.model_copy(
                update={
                    "admission_gate": row.admission_gate.model_copy(update={"target_ticks": True})
                }
            )
        )
    with pytest.raises(ValidationError):
        Descriptor.model_validate(
            row.model_copy(update={"arguments": row.arguments.model_copy(update={"mode": "other"})})
        )


@pytest.mark.parametrize("version", [True, 1.0, False, 0, 2])
def test_version_on_otherwise_valid_binding(version: object) -> None:
    data = plain(software_bindings()[0]["binding"])
    data["schema_version"] = version
    with pytest.raises(ValueError):
        SoftwareBinding.model_validate_json(json.dumps(data))


def test_closed_relaxation_and_escaped_duplicate_guard() -> None:
    binding = SoftwareBinding.model_validate_json(
        canonical(plain(software_bindings()[0]["binding"]))
    )
    with pytest.raises(ValueError):
        SoftwareBinding.model_validate(binding, strict=False)
    raw = binding.model_dump_json().encode()
    raw = raw[:-1] + b',"software_case_\\u0069d":"forged"}'
    with pytest.raises(ValueError):
        SoftwareBinding.model_validate_json(raw)


def test_pinned_analytic_corpora_and_binding_bytes() -> None:
    for entry in software_bindings():
        # Frozen bindings retain the original review path and content digest.
        name = Path(entry["corpus_path"]).relative_to("results/reviews")
        assert (
            hashlib.sha256((ROOT / "data/fixtures" / name).read_bytes()).hexdigest()
            == entry["binding"]["corpus_file_sha256"]
        )
        assert (
            hashlib.sha256(entry["problem_json"].encode()).hexdigest()
            == entry["binding"]["problem_sha256"]
        )
        assert (
            hashlib.sha256(entry["proposed_final_json"].encode()).hexdigest()
            == entry["binding"]["proposed_final_sha256"]
        )


def test_independent_literal_pool_and_execution_hashes() -> None:
    from cmt_rl.fixture_catalog_contracts import domain_hash

    reference = json.loads(
        (ROOT / "data/fixtures/judge_fixture_s2b_hash_reference.json").read_bytes()
    )
    assert (
        domain_hash("fixture-s2b-pool-v1", reference["semantic_pool_body"])
        == "d5a2d8b949281778fe0be0ef19ddfb686a8434d853019e0590f867b52e7fc940"
    )
    for vector in reference["execution_vectors"]:
        assert domain_hash("fixture-s2b-execution-v1", vector["body"]) == vector["execution_sha256"]
    assert (
        reference["execution_vectors"][0]["execution_sha256"]
        != reference["execution_vectors"][1]["execution_sha256"]
    )
