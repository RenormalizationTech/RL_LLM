"""Independent frozen controller carriers and strict admission; no live proof setup."""

import dataclasses
import json
from pathlib import Path
from unittest.mock import Mock, patch

import pytest

from tools.t9_cpu_recovery import controller_contracts_2048 as c
from tools.t9_cpu_recovery.contracts import canonical, sha
from tools.t9_cpu_recovery.transaction_contracts_2048 import ApprovedPublicInput2048

ROOT = Path(__file__).resolve().parents[1]
TEMPLATES = ROOT / "artifacts/t9-cpu-recovery/t1b-semantic-case-templates-v1"


def read_template(case_id):
    return json.loads((TEMPLATES / (case_id + ".json")).read_bytes())


def controller(profile="sampled-K1"):
    base = ROOT / "artifacts/t9-cpu-recovery/t1b-controller-reference-v1"
    wire = (base / profile / "controller-wire.json").read_bytes()
    v = json.loads(wire)
    a = v["approved_public_input"]

    def raw(name):
        return (base / "raw" / (a[name]["sha256"] + ".bin")).read_bytes()

    approved = ApprovedPublicInput2048(
        raw("task_json_ref"),
        raw("prompt_utf8_ref"),
        raw("answer_contract_json_ref"),
        *(a[x] for x in ("example_id", "purpose", "partition", "development_role")),
    )
    source = (
        base / "raw" / (v["external_leakage_claim"]["claim_source_ref"]["sha256"] + ".bin")
    ).read_bytes()
    return c.ControllerInputCarrier(
        c.ApprovedInputCarrier(approved), wire, c.OwnedRaw((len(source), sha(source)), source)
    )


def trap(*args, **kwargs):
    raise AssertionError("forbidden live operation")


def install_live_guards(monkeypatch):
    import sqlite3
    import subprocess

    import cmt_rl.judge_binding as binding
    import cmt_rl.judge_cache as cache
    import cmt_rl.judge_transport as transports
    import cmt_rl.reward_ledger as ledger
    import cmt_verifier.format_worker as client
    from tools.t9_cpu_recovery import g4_readonly_proof_2048 as proof

    monkeypatch.setattr(proof, "_core_origins", lambda _: None)
    hits = []

    def blocked(*args, **kwargs):
        hits.append("forbidden live entrypoint")
        raise AssertionError("forbidden live operation")

    monkeypatch.setattr(sqlite3, "connect", blocked)
    monkeypatch.setattr(subprocess, "Popen", blocked)
    monkeypatch.setattr(transports.ScriptedMockTransport, "send", blocked)
    monkeypatch.setattr(binding, "validate_original_format", blocked)
    monkeypatch.setattr(binding, "validate_format", blocked)
    for method in ("open", "status", "load_original", "resume"):
        monkeypatch.setattr(ledger.RewardLedger, method, blocked)
    for method in (
        "register_parent",
        "_prepare",
        "_reserve",
        "_dispatch",
        "_capture",
        "_commit_delivery",
        "_write_delivery",
        "lookup",
        "lookup_path",
        "resolve",
        "recover",
        "read_attempt",
    ):
        if hasattr(cache.JudgeCache, method):
            monkeypatch.setattr(cache.JudgeCache, method, blocked)
    for name in ("validate_format", "validate_original_format"):
        if hasattr(client, name):
            monkeypatch.setattr(client, name, blocked)
    return hits


@pytest.fixture
def no_live(monkeypatch):
    hits = install_live_guards(monkeypatch)
    yield True
    assert hits == [], "forbidden real entrypoint attempted"


@pytest.mark.parametrize("profile", ["sampled-K1", "sampled-K2", "scripted-K1", "scripted-K2"])
def test_four_frozen_controllers(profile, no_live):
    original = controller(profile)
    owned = c.owned_controller(original)
    assert owned is not original
    assert owned.approved_input is not original.approved_input
    assert owned.controller_wire == original.controller_wire
    assert canonical(owned.record()) == original.controller_wire
    assert c.digest("controller", owned.record()) == next(
        v["controller_sha256"]
        for v in json.loads(
            (ROOT / "results/reviews/t9_cpu_t1b_controller_reference_v1.json").read_bytes()
        )["profiles"]
        if v["profile"] == profile
    )


@pytest.mark.parametrize("value", [True, 1.0, "1"])
def test_raw_count_strict(value):
    with pytest.raises(c.ControllerContractError):
        c.OwnedRaw((value, sha(b"x")), b"x")


@pytest.mark.parametrize("value", [bytearray(b"x"), memoryview(b"x"), b"", object()])
def test_raw_bytes_strict(value):
    with pytest.raises(c.ControllerContractError):
        c.OwnedRaw((1, sha(b"x")), value)


def test_hash_before_decode():
    with patch.object(c, "decode", side_effect=AssertionError("decoder")):
        with pytest.raises(c.ControllerContractError, match="raw_identity"):
            c.OwnedRaw((1, sha(b"x")), b"y")


class Foreign:
    @property
    def name(self):
        raise AssertionError("foreign property")

    def __iter__(self):
        raise AssertionError("foreign iteration")


@pytest.mark.parametrize("rows", [[], iter(()), Foreign(), (Foreign(),)])
def test_runtime_shape_rejects_before_iteration_or_attributes(rows):
    x = object.__new__(c.RuntimeInputCarrier)
    object.__setattr__(x, "runtime_wire", b"{}")
    object.__setattr__(x, "artifacts", rows)
    with pytest.raises(c.ControllerContractError):
        c.owned_runtime(x)


def test_runtime_foreign_item_before_any_value_property():
    x = object.__new__(c.RuntimeInputCarrier)
    object.__setattr__(x, "runtime_wire", b"{}")
    object.__setattr__(x, "artifacts", (Foreign(),) * 87)
    with pytest.raises(c.ControllerContractError, match="carrier_type"):
        c.owned_runtime(x)


def test_caller_approved_mutation_does_not_alias_owned():
    x = controller()
    y = c.owned_controller(x)
    raw = y.approved_input.approved.task_json_utf8
    object.__setattr__(x.approved_input.approved, "task_json_utf8", b"wrong")
    assert y.approved_input.approved.task_json_utf8 == raw
    with pytest.raises(c.ControllerContractError):
        c.owned_controller(x)


def test_frozen_literals_and_code_names_are_not_template_inputs():
    assert len(c.CORE58) == 58 and len(c.TOOL_NAMES) == 17 and len(c.RUNTIME_NAMES) == 87
    with pytest.raises(c.ControllerContractError):
        c.ResolutionView(canonical(read_template("TB00_genesis")["view_template"]))


@pytest.mark.parametrize("bad", [True, 1.0, -1, 0])
def test_file_identity_inode_strict(bad):
    with pytest.raises(c.ControllerContractError):
        c.FileIdentity(0, bad, "regular", 1)


def test_open_argument_binding_uses_python_typeerror():
    from tools.t9_cpu_recovery.transaction_resolver_2048 import Resolver

    with pytest.raises(TypeError):
        Resolver.open(clock=Mock())


def test_independent_api_vectors_pinned():
    v = json.loads((TEMPLATES / "api-handle-custody-negative-templates.json").read_bytes())
    assert len(v["negative_vectors"]) == 57 and len(v["controls"]) == 10
    assert (
        next(x for x in v["negative_vectors"] if x["id"] == "C20")["expected"]["exception_type"]
        == "TypeError"
    )


def test_duplicate_canonical_keys_and_bool_version():
    x = controller()
    for raw in [
        b'{"schema_version":1,"schema_version":1}',
        x.controller_wire.replace(b'"schema_version":1', b'"schema_version":true', 1),
    ]:
        with pytest.raises(c.ControllerContractError):
            dataclasses.replace(x, controller_wire=raw)


@pytest.mark.parametrize("factory", [c.owned_controller, c.owned_runtime, c.owned_custody])
def test_foreign_exact_carrier_never_dereferences(factory):
    with pytest.raises(c.ControllerContractError, match="carrier_type"):
        factory(Foreign())


def test_owned_raw_tuple_bypass_rejected_before_hash():
    x = object.__new__(c.OwnedRaw)
    object.__setattr__(x, "expected_ref", Foreign())
    object.__setattr__(x, "raw", b"x")
    with patch.object(c, "sha", side_effect=AssertionError("hash reached")):
        with pytest.raises(c.ControllerContractError, match="carrier_type"):
            c.owned_raw(x)


def test_json_depth_bigint_nonfinite_and_escaped_duplicates():
    for raw in [
        b'{"x":1,"\\u0078":2}',
        b'{"x":' + b"[" * 17 + b"0" + b"]" * 17 + b"}",
        b'{"x":' + b"1" * 79 + b"}",
        b'{"x":NaN}',
        b'{"x":1e0}',
    ]:
        with pytest.raises(c.ControllerContractError):
            c.decode(raw)


def test_utf8_paths_reject_surrogates_and_lexical_aliases():
    for text in ["/tmp/\ud800", "/tmp/../a", "/tmp//a", "/tmp/./a", "relative", "/tmp/\\name"]:
        with pytest.raises(c.ControllerContractError):
            c.path_text(text)


def test_unsupported_extra_keyword_does_not_enter_admission():
    from tools.t9_cpu_recovery.transaction_resolver_2048 import Resolver

    with patch.object(c, "owned_controller", side_effect=AssertionError("admission")):
        with pytest.raises(TypeError):
            Resolver.open(
                controller_inputs=object(),
                runtime_inputs=object(),
                custody=object(),
                clock=object(),
            )


def test_raw_boolean_count_matches_frozen_C09_error_code():
    with pytest.raises(c.ControllerContractError, match="^carrier_type$"):
        c.OwnedRaw((True, sha(b"x")), b"x")


def test_runtime_aggregate_and_order_fail_before_hash_decode(monkeypatch):
    rows = tuple(
        c.NamedOwnedRaw(name, c.OwnedRaw((1, sha(b"x")), b"x")) for name in c.RUNTIME_NAMES
    )
    with patch.object(c, "decode", side_effect=AssertionError("decode")):
        with pytest.raises(c.ControllerContractError, match="carrier_shape"):
            c.RuntimeInputCarrier(b"{}", tuple(reversed(rows)))
    monkeypatch.setattr(c, "MAX_RAW", 3)
    with patch.object(c, "sha", side_effect=AssertionError("hash")):
        with pytest.raises(c.ControllerContractError, match="resource_bound"):
            c.RuntimeInputCarrier(b"{}", rows)


def test_wire_prelimit_before_decoder():
    x = controller()
    with patch.object(c, "decode", side_effect=AssertionError("decode")):
        with pytest.raises(c.ControllerContractError, match="resource_bound"):
            dataclasses.replace(x, controller_wire=b"x" * (c.MAX_CONTEXT + 1))
