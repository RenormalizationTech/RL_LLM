"""Literal schemas, strict byte boundaries and no implicit carrier authority."""

import hashlib
import json
from pathlib import Path
from typing import Any, cast

import pytest
from pydantic import ValidationError

from cmt_rl import fixture_adapter_contracts as c
from cmt_rl.private_rubric_contracts import VerifiedTruth

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT / "artifacts/judge-fixtures/s2d/actual-independent-reference-v3"
SPEC_FILE = ROOT / "results/reviews/judge_fixture_s2d_exact_packet_addendum_v4.json"
REFERENCE_SHA = "df79dc4786fe5917ee6614236fbac4c01f321e18b02a2e889ddf44c14e146661"


def test_normative_exact_bytes_and_actual_packet_hashes() -> None:
    proposal = json.loads(SPEC_FILE.read_bytes())
    assert c.SPEC_BYTES == c.canonical(proposal["normative_spec"])
    assert c.domain_hash("fixture-s2d-adapter-spec-v1", proposal["normative_spec"]) == c.SPEC_SHA256
    manifest = json.loads((REFERENCE / "manifest.json").read_bytes())
    assert hashlib.sha256((REFERENCE / "manifest.json").read_bytes()).hexdigest() == REFERENCE_SHA
    for name, ref in manifest["files"].items():
        raw = (REFERENCE / name).read_bytes()
        assert dict(bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest()) == ref
        if name.endswith("--group-commitment.json"):
            c.GroupCommitment.model_validate_json(raw)
        if name.endswith("--public-projection.json"):
            c.SoftwareTaskProjection.model_validate_json(raw)
    assert (
        c.JointPoolCommitment.model_validate_json(
            (REFERENCE / "joint.json").read_bytes()
        ).content_sha256()
        == manifest["joint_sha256"]
    )
    assert (
        c.AdapterPlan.model_validate_json((REFERENCE / "plan.json").read_bytes()).content_sha256()
        == manifest["plan_sha256"]
    )
    owned = c.normative()
    owned["SLOTS"].clear()
    assert len(c.normative()["SLOTS"]) == 7


@pytest.mark.parametrize(
    "raw", [b'{"x":1,"x":2}', b'{"x":1,"\\u0078":2}', b'{"x":NaN}', b'{"x":1.0}', b'{"x":1e2}']
)
def test_lexical_rejections(raw: bytes) -> None:
    with pytest.raises(c.AdapterContractError):
        c.decode(raw)


@pytest.mark.parametrize("version", [True, 1.0, 2, None, "1"])
def test_versions_strict_and_unknown_fields(version: Any) -> None:
    value = json.loads((REFERENCE / "plan.json").read_bytes())
    value["schema_version"] = version
    with pytest.raises((ValueError, c.AdapterContractError)):
        c.AdapterPlan.model_validate_json(c.canonical(value))
    value = json.loads((REFERENCE / "plan.json").read_bytes())
    value["future"] = "x"
    with pytest.raises(ValueError):
        c.AdapterPlan.model_validate_json(c.canonical(value))


@pytest.mark.parametrize(
    "text,valid",
    [
        ("α" * 2048, True),
        ("α" * 2049, False),
        ("a" * 4096, True),
        ("界" * 1365 + "a", True),
        ("界" * 1366, False),
        ("\ud800", False),
    ],
)
def test_utf8_byte_diagnostic_boundaries(text: str, valid: bool) -> None:
    value = dict(reason="internal_error", stage="solver", diagnostic=text)
    if valid:
        assert c.SolveFailure.model_validate_json(c.canonical(value)).diagnostic == text
    else:
        with pytest.raises((ValueError, UnicodeError)):
            c.SolveFailure.model_validate_json(c.canonical(value))


@pytest.mark.parametrize("wall", ["0x1p+999999", "inf", "nan", "-0x1.0p+0", "0x0p0"])
def test_hex_bounds_and_canonical_spelling(wall: str) -> None:
    value: dict[str, Any] = dict(
        state="allocation_unavailable",
        verified_input_sha256=None,
        early_failure_raw_ref=None,
        counters=[],
        wall_seconds_hex=wall,
        hard_CPU_or_AS_isolation_proven=False,
    )
    with pytest.raises((c.AdapterContractError, ValidationError)):
        c.SolverObservation.model_validate_json(c.canonical(value))


def test_owned_carrier_revalidation_before_iterating_foreign_nested_items() -> None:
    # Capability-shaped object is deliberately NOT live authority; this test only
    # probes carrier syntax. Product preparation must still require real authority.
    fake = object.__new__(VerifiedTruth)
    pools = tuple(c.RawCatalogInput(cast(c.CatalogID, s), b"{}") for s in c.normative()["SLOTS"])
    case = c.SoftwareCaseInput(b"{}", b"{}", b"{}", b"{}", fake, pools)

    class Trap:
        def __iter__(self) -> Any:
            raise AssertionError("iterated foreign carrier")

        @property
        def catalog_id(self) -> Any:
            raise AssertionError("foreign property")

    for wrong in [list(pools), Trap(), iter(pools), (Trap(),) + pools[1:]]:
        object.__setattr__(case, "catalogs", wrong)
        with pytest.raises(c.AdapterContractError):
            c.owned_case(case)
    object.__setattr__(case, "catalogs", pools)
    assert c.owned_case(case) == case
    with pytest.raises(c.AdapterContractError):
        c.owned_case(cast(Any, Trap()))


def test_evidence_exact_ownership_and_copy_forgeries() -> None:
    raw = b"original"
    reference = c.PositiveFileRef(bytes=len(raw), sha256=c.sha(raw))
    evidence = c.OwnedEvidenceBundle(((reference, raw),))
    assert evidence.get(reference) == raw
    with pytest.raises(c.AdapterContractError):
        c.OwnedEvidenceBundle(cast(Any, [(reference, raw)]))
    with pytest.raises(c.AdapterContractError):
        c.OwnedEvidenceBundle(((reference, b"changed"),))
    forged = reference.model_copy(update={"bytes": True})
    with pytest.raises(ValueError):
        c.OwnedEvidenceBundle(((forged, raw),))
    with pytest.raises(ValueError):
        forged.raw()
    value = c.AdapterPlan.model_validate_json((REFERENCE / "plan.json").read_bytes())
    forged_plan = value.model_copy(update={"quotas": ()})
    with pytest.raises(ValueError):
        forged_plan.raw()


def test_limits_depth_integer_surrogate_and_relaxed_validation() -> None:
    with pytest.raises(c.AdapterContractError):
        c.decode(b"[" * 17 + b"0" + b"]" * 17)
    with pytest.raises(c.AdapterContractError):
        c.decode(b"1" * 79)
    with pytest.raises(c.AdapterContractError):
        c.decode(b"x" * 20, maximum=19)
    with pytest.raises(c.AdapterContractError):
        c.PositiveFileRef.model_validate_json(b"{}", strict=False)
    with pytest.raises(c.AdapterContractError):
        c.PositiveFileRef.model_validate({"bytes": 1, "sha256": "a" * 64}, extra="ignore")
    with pytest.raises(c.AdapterContractError):
        c.PositiveFileRef.model_validate_json(cast(Any, bytearray(b"{}")))


def test_historical_three_no_call_wire_syntax_vectors() -> None:
    directory = ROOT / "artifacts/judge-fixtures/s2d/call-failure-syntax-reference-v3"
    manifest = json.loads((directory / "manifest.json").read_bytes())
    seen = 0
    for entry in manifest["raw_files"]:
        raw = (directory / entry["path"]).read_bytes()
        assert c.sha(raw) == entry["sha256"]
        try:
            value = c.decode(raw)
        except c.AdapterContractError:
            continue
        if (
            type(value) is dict
            and value.get("protocol") == "fixture-s2d-software-solve-observation-v1"
        ):
            c.SolveObservation.model_validate_json(raw)
            seen += 1
        if type(value) is dict and value.get("protocol") == "fixture-s2d-software-outcome-v1":
            c.AdapterOutcome.model_validate_json(raw)
            seen += 1
    assert seen == 6


@pytest.mark.parametrize("flag", [0, 0.0, "false", None])
def test_hard_isolation_flag_never_coerces_bool(flag: Any) -> None:
    value: dict[str, Any] = dict(
        state="allocation_unavailable",
        verified_input_sha256=None,
        early_failure_raw_ref=None,
        counters=[],
        wall_seconds_hex="0x0.0p+0",
        hard_CPU_or_AS_isolation_proven=flag,
    )
    with pytest.raises(ValueError):
        c.SolverObservation.model_validate_json(c.canonical(value))


@pytest.mark.parametrize("count", [False, True, 0.0, "0"])
def test_algebraic_minimum_strict_integer(count: Any) -> None:
    value = dict(
        family="p1", groups=2, panel_p1_75=1, panel_sw_25=0, panel_sw_50=0, algebraic_minimum=count
    )
    with pytest.raises(ValueError):
        c.Quota.model_validate_json(c.canonical(value))


def test_pin_object_keys_rejected_before_sort_callbacks() -> None:
    calls = []

    class Foreign:
        def __lt__(self, other: Any) -> Any:
            calls.append(True)
            raise AssertionError("foreign comparison")

        def __gt__(self, other: Any) -> Any:
            calls.append(True)
            raise AssertionError("foreign comparison")

    original = c.normative()["accepted_baseline_source_sha256"]
    values: dict[Any, Any] = {
        **original,
        "src/cmt_rl/fixture_adapter.py": "a" * 64,
        "src/cmt_rl/fixture_adapter_contracts.py": "b" * 64,
    }
    values.pop("src/cmt_rl/fixture_adapter.py")
    values[Foreign()] = "a" * 64
    with pytest.raises(c.AdapterContractError):
        c._pin_map(values)
    assert calls == []
