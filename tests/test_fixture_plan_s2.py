"""Pure original100-ID metadata tests; no problem/reference/physics fixtures."""

import copy
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
from pydantic import ValidationError

from cmt_rl import fixture_plan as api
from cmt_rl import fixture_plan_contracts as c

RAW = Path("data/manifests/judge_role_inventory_v1.json").read_bytes()
SOURCE = json.loads(RAW)
REFERENCE = json.loads(
    Path("results/reviews/judge_fixture_s2a_metadata_reference.json").read_bytes()
)
EXPECTED = REFERENCE["expected_plan"]
PIN = "5c308714dc7b78016df325e1db287988d10ce0538e9225396c44ca9d3efd43c7"
ERRORS = (c.MetadataContractError, ValidationError)


def independent_json(value):
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    ).encode()


def independent_hash(domain, value):
    return hashlib.sha256(domain.encode() + b"\0" + independent_json(value)).hexdigest()


@pytest.fixture
def snapshot():
    return api.load_inventory(RAW, expected_file_sha256=PIN)


@pytest.fixture
def sources():
    return c.PlannerSourceClaim.model_validate_json(
        independent_json(EXPECTED["body"]["planner_sources"])
    )


@pytest.fixture
def plan(snapshot, sources):
    return api.plan_from_inventory(snapshot, planner_sources=sources)


def test_exact_independent_full_golden(snapshot, sources, plan):
    raw = api.dump_plan(plan, snapshot, expected_planner_sources=sources)
    assert raw == independent_json(EXPECTED)
    assert len(raw) == 50583
    assert (
        hashlib.sha256(raw).hexdigest()
        == "ef476a2c50164810bdeb126966388fce8d6aeb0812b3c9f57580cfd0e053e238"
    )
    assert plan.plan_sha256 == "acf14fac39ef4616f37ceb5b1b952f6a5e4bec70caf7ff18b02c608b0db00d69"
    body = independent_json(EXPECTED["body"])
    assert len(body) == 50493
    assert (
        hashlib.sha256(body).hexdigest()
        == "99b97d1b0763c3076e3eec537bd016972699233ede4808a3aaeb0c5c80016cef"
    )
    assert independent_hash("fixture-metadata-plan-v1", EXPECTED["body"]) == plan.plan_sha256
    assert (
        api.load_plan(
            raw, snapshot, expected_plan_sha256=plan.plan_sha256, expected_planner_sources=sources
        )
        == plan
    )
    assert (
        api.validate_plan(
            plan, snapshot, expected_plan_sha256=plan.plan_sha256, expected_planner_sources=sources
        )
        == plan
    )


def test_inventory_assignment_vectors_and_source_claim_status(snapshot, plan):
    assert (
        c.domain_hash("fixture-role-inventory-v1", c.payload(snapshot.inventory))
        == "90b1e8afe4e8acb8517fe46f2b3f10625c56d8af299aaf858f0ad494ade7912e"
    )
    row = snapshot.inventory.roles.judge_rubric_tuning.groups[0]
    assert (
        c.assignment_hash(row) == "9e85c608592de42195f73acb529da467c803423dcced371a48570bd0457889dc"
    )
    assert c.canonical(c.source_assignment(row)) == independent_json(
        SOURCE["roles"]["judge_rubric_tuning"]["groups"][0]
    )
    all_ids = set()
    all_groups = set()
    for role in ("judge_rubric_tuning", "judge_acceptance"):
        p = getattr(plan.body.roles, role)
        expected_role = EXPECTED["body"]["roles"][role]
        assert p.assignments_sha256 == expected_role["assignments_sha256"]
        assert len(p.groups) == 50
        assert [g.example_id for g in p.groups] == [
            g["example_id"] for g in SOURCE["roles"][role]["groups"]
        ]
        ids = {g.example_id for g in p.groups}
        groups = {g.leakage_group_id for g in p.groups}
        assert not all_ids & ids and not all_groups & groups
        all_ids |= ids
        all_groups |= groups
        repeats = {g.leakage_group_id for g in p.groups if g.repeat_base}
        assert repeats == set(REFERENCE["repeat_group_ids"][role])
        assert {f: sum(g.repeat_base and g.family == f for g in p.groups) for f in c.FAMILIES} == {
            "p1": 4,
            "sw": 4,
            "normal_order": 2,
        }
        assert sum(len(g.requested_catalogs) for g in p.groups) == 260
        assert p.requirements.raw_nomination_storage_bytes == 8192
        assert p.requirements.admitted_final_json_bytes == 4096
    assert len(all_ids) == len(all_groups) == 100
    assert plan.body.assessment_state == "numerical_feasibility_unassessed"
    assert plan.body.public_case_ids_state == "not_minted"
    assert (
        plan.body.production_access_authorized is False
        and plan.body.calibration_authorized is False
    )
    assert plan.body.planner_sources.attestation == "caller_provided_provenance_not_authorization"


@pytest.mark.parametrize("model,data", [("RoleInventory", SOURCE), ("FixturePlan", EXPECTED)])
@pytest.mark.parametrize(
    "key,value", [("schema_version", True), ("schema_version", 1.0), ("schema_version", "1")]
)
def test_strict_versions(model, data, key, value):
    changed = copy.deepcopy(data)
    target = changed if model == "RoleInventory" else changed["body"]
    target[key] = value
    with pytest.raises(ERRORS):
        getattr(c, model).model_validate_json(independent_json(changed))


@pytest.mark.parametrize("value", [0, 1, "false", "true", None])
def test_fixed_boolean_flags_never_coerce(value):
    inv = copy.deepcopy(SOURCE)
    inv["role_groups_disjoint"] = value
    with pytest.raises(ERRORS):
        c.RoleInventory.model_validate_json(independent_json(inv))
    p = copy.deepcopy(EXPECTED)
    p["body"]["production_access_authorized"] = value
    with pytest.raises(ERRORS):
        c.FixturePlan.model_validate_json(independent_json(p))


@pytest.mark.parametrize("value", [True, 20.0, "20", 19, 21])
def test_counts_are_strict_and_fixed(value):
    with pytest.raises(ERRORS):
        c.InventoryFamilyCounts.model_validate_json(
            independent_json({"p1": value, "sw": 20, "normal_order": 10})
        )


@pytest.mark.parametrize(
    "field",
    ["partition", "development_role", "example_id", "leakage_group_id", "family", "predicate"],
)
def test_alternative_metadata_cannot_preserve_reviewed_identity(field):
    changed = copy.deepcopy(SOURCE)
    row = changed["roles"]["judge_rubric_tuning"]["groups"][0]
    row[field] = {
        "partition": "train",
        "development_role": "judge_acceptance",
        "example_id": "0" * 64,
        "leakage_group_id": "0" * 64,
        "family": "sw",
        "predicate": "p1_d2",
    }[field]
    raw = independent_json(changed)
    with pytest.raises(ERRORS):
        c.RoleInventory.model_validate_json(raw)
    with pytest.raises(c.MetadataContractError):
        api.load_inventory(raw, expected_file_sha256=hashlib.sha256(raw).hexdigest())


@pytest.mark.parametrize(
    "mutation",
    [
        "reverse",
        "drop",
        "duplicate",
        "cross_example",
        "cross_group",
        "foreign_role",
        "extra_root",
        "extra_bucket",
        "extra_group",
        "wrong_predicate",
        "missing_root",
    ],
)
def test_inventory_count_order_disjointness_and_closed_schema(mutation):
    changed = copy.deepcopy(SOURCE)
    a = changed["roles"]["judge_rubric_tuning"]["groups"]
    b = changed["roles"]["judge_acceptance"]["groups"]
    if mutation == "reverse":
        a.reverse()
    elif mutation == "drop":
        a.pop()
    elif mutation == "duplicate":
        a[1] = a[0]
    elif mutation == "cross_example":
        b[0]["example_id"] = a[0]["example_id"]
    elif mutation == "cross_group":
        b[0]["leakage_group_id"] = a[0]["leakage_group_id"]
    elif mutation == "foreign_role":
        changed["roles"]["train"] = changed["roles"].pop("judge_acceptance")
    elif mutation == "extra_root":
        changed["grant"] = "fake"
    elif mutation == "extra_bucket":
        changed["roles"]["judge_rubric_tuning"]["grant"] = "fake"
    elif mutation == "extra_group":
        a[0]["problem"] = "fake"
    elif mutation == "wrong_predicate":
        a[0]["predicate"] = "sw_ordinary"
    else:
        del changed["data_access"]
    with pytest.raises(ERRORS):
        c.RoleInventory.model_validate_json(independent_json(changed))


@pytest.mark.parametrize(
    "payload",
    [
        b'{"schema_version":1,"schema_version":1}',
        b'{"schema_version":1,"schema_versi\\u006fn":1}',
        b'{"x":{"role":1,"r\\u006fle":2}}',
    ],
)
def test_duplicate_and_escaped_duplicate_keys(payload):
    with pytest.raises(c.MetadataContractError, match="duplicate_key"):
        c.RoleInventory.model_validate_json(payload)


@pytest.mark.parametrize(
    "value",
    [b"1.0", b"1e0", b"0.75000000000000000001", b"1e-9999", b"NaN", b"Infinity", b"-Infinity"],
)
def test_no_float_or_nonfinite_lexemes(value):
    with pytest.raises(c.MetadataContractError):
        c.RoleInventory.model_validate_json(b'{"schema_version":' + value + b"}")


def test_json_arrays_remain_tuples_python_lists_do_not(snapshot):
    assert type(snapshot.inventory.roles.judge_rubric_tuning.groups) is tuple
    with pytest.raises(ValidationError):
        c.RoleInventory.model_validate(SOURCE)
    assert c.RoleInventory.model_validate_json(RAW) == snapshot.inventory


@pytest.mark.parametrize(
    "kwargs",
    [{"strict": False}, {"extra": "ignore"}, {"extra": "allow"}, {"context": {"grant": True}}],
)
def test_relaxed_json_validation_cannot_bypass_policy(kwargs):
    with pytest.raises(c.MetadataContractError):
        c.RoleInventory.model_validate_json(RAW, **kwargs)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"strict": False},
        {"extra": "ignore"},
        {"from_attributes": True},
        {"context": {"grant": True}},
    ],
)
def test_relaxed_python_validation_cannot_bypass_policy(snapshot, kwargs):
    with pytest.raises(c.MetadataContractError):
        c.RoleInventory.model_validate(snapshot.inventory, **kwargs)


@pytest.mark.parametrize(
    "field", ["version", "attestation", "fixture_plan_contracts_sha256", "fixture_plan_sha256"]
)
def test_forged_source_claims_revalidated(snapshot, sources, field):
    value = "attested" if field in ("version", "attestation") else True
    with pytest.raises(c.MetadataContractError):
        api.plan_from_inventory(snapshot, planner_sources=sources.model_copy(update={field: value}))


def test_source_provenance_may_vary_but_not_override_expected_sources(snapshot, sources, plan):
    alternate = sources.model_copy(update={"fixture_plan_sha256": "3" * 64})
    changed = api.plan_from_inventory(snapshot, planner_sources=alternate)
    assert changed.plan_sha256 != plan.plan_sha256
    assert changed.body.production_access_authorized is False
    with pytest.raises(c.MetadataContractError):
        api.validate_plan(
            changed,
            snapshot,
            expected_plan_sha256=changed.plan_sha256,
            expected_planner_sources=sources,
        )
    assert (
        api.validate_plan(
            changed,
            snapshot,
            expected_plan_sha256=changed.plan_sha256,
            expected_planner_sources=alternate,
        )
        == changed
    )


@pytest.mark.parametrize(
    "field,value",
    [
        ("file_sha256", "0" * 64),
        ("semantic_sha256", "0" * 64),
        ("raw_json", b"{}"),
        ("raw_json", RAW + b" "),
        ("raw_json", bytearray(RAW)),
    ],
)
def test_snapshot_copy_forgery(snapshot, sources, field, value):
    bad = snapshot.model_copy(update={field: value})
    with pytest.raises(c.MetadataContractError):
        api.plan_from_inventory(bad, planner_sources=sources)


def test_deep_snapshot_copy_forgery(snapshot, sources):
    roles = snapshot.inventory.roles
    bucket = roles.judge_rubric_tuning
    row = bucket.groups[0].model_copy(update={"example_id": "0" * 64})
    inv = snapshot.inventory.model_copy(
        update={
            "roles": roles.model_copy(
                update={
                    "judge_rubric_tuning": bucket.model_copy(
                        update={"groups": (row,) + bucket.groups[1:]}
                    )
                }
            )
        }
    )
    with pytest.raises(c.MetadataContractError):
        api.plan_from_inventory(
            snapshot.model_copy(update={"inventory": inv}), planner_sources=sources
        )
    with pytest.raises(c.MetadataContractError):
        api.plan_from_inventory(c.InventorySnapshot.model_construct(), planner_sources=sources)


@pytest.mark.parametrize(
    "mutation",
    [
        "repeat",
        "catalog",
        "assignment",
        "role_digest",
        "global_digest",
        "requirements",
        "access",
        "caseids",
        "feasibility",
        "unknown",
        "role_order",
        "planid",
    ],
)
def test_plan_forgery_rejected_every_public_path(snapshot, sources, plan, mutation):
    p = copy.deepcopy(EXPECTED)
    body = p["body"]
    role = body["roles"]["judge_rubric_tuning"]
    row = role["groups"][0]
    if mutation == "repeat":
        row["repeat_base"] = not row["repeat_base"]
    elif mutation == "catalog":
        row["requested_catalogs"].reverse()
    elif mutation == "assignment":
        row["assignment_sha256"] = "0" * 64
    elif mutation == "role_digest":
        role["assignments_sha256"] = "0" * 64
    elif mutation == "global_digest":
        body["inventory_assignments_sha256"] = "0" * 64
    elif mutation == "requirements":
        role["requirements"]["admitted_final_json_bytes"] = 8192
    elif mutation == "access":
        body["production_access_authorized"] = True
    elif mutation == "caseids":
        body["public_case_ids_state"] = "minted"
    elif mutation == "feasibility":
        body["assessment_state"] = "feasible"
    elif mutation == "unknown":
        body["expected"] = {"self": p["plan_sha256"]}
    elif mutation == "role_order":
        role["groups"].reverse()
    else:
        p["plan_sha256"] = "0" * 64
    # Repinning a tampered outer digest must not bypass nested semantic validation.
    if mutation != "planid":
        p["plan_sha256"] = independent_hash("fixture-metadata-plan-v1", body)
    with pytest.raises(c.MetadataContractError):
        api.load_plan(
            independent_json(p),
            snapshot,
            expected_plan_sha256=p["plan_sha256"],
            expected_planner_sources=sources,
        )
    forged = plan.model_copy(
        update={"body": plan.body.model_copy(update={"calibration_authorized": True})}
    )
    with pytest.raises(c.MetadataContractError):
        api.dump_plan(forged, snapshot, expected_planner_sources=sources)


def test_every_closed_model_fieldset_and_nested_extra_rejected():
    def objects(value):
        if isinstance(value, dict):
            yield value
            for item in value.values():
                yield from objects(item)
        elif isinstance(value, list):
            for item in value:
                yield from objects(item)

    data = copy.deepcopy(EXPECTED)
    for obj in objects(data):
        obj["foreign"] = "not_a_grant"
        with pytest.raises(ERRORS):
            c.FixturePlan.model_validate_json(independent_json(data))
        del obj["foreign"]


def test_size_prelimits_precede_hash_or_parse(snapshot, sources, plan, monkeypatch):
    monkeypatch.setattr(api, "digest", lambda value: pytest.fail("oversize digest"))
    with pytest.raises(c.MetadataContractError, match="bounds"):
        api.load_inventory(b" " * 131073, expected_file_sha256=PIN)
    with pytest.raises(c.MetadataContractError, match="bounds"):
        api.load_plan(
            b" " * 262145,
            snapshot,
            expected_plan_sha256=plan.plan_sha256,
            expected_planner_sources=sources,
        )
    with pytest.raises(c.MetadataContractError, match="bounds"):
        c.FixturePlan.model_validate_json("\ud800" * 262145)


def test_lexical_boundaries_and_quote_aware_depth():
    c.checked_json(b"[" * 12 + b"0" + b"]" * 12, 262144)
    with pytest.raises(c.MetadataContractError, match="bounds"):
        c.checked_json(b"[" * 13 + b"0" + b"]" * 13, 262144)
    c.checked_json(b'{"x":"[[[[[[[[[[[[[[[[[\\""}', 262144)
    c.checked_json(b'{"n":99999999}', 262144)
    with pytest.raises(c.MetadataContractError, match="bounds"):
        c.checked_json(b'{"n":100000000}', 262144)
    for raw in (b"\xff", "\ud800"):
        with pytest.raises(c.MetadataContractError, match="encoding"):
            c.RoleInventory.model_validate_json(raw)


def test_only_canonical_plan_files(snapshot, sources, plan):
    raw = api.dump_plan(plan, snapshot, expected_planner_sources=sources)
    for changed in (b" " + raw, raw + b"\n", json.dumps(EXPECTED, indent=2).encode()):
        with pytest.raises(c.MetadataContractError, match="digest"):
            api.load_plan(
                changed,
                snapshot,
                expected_plan_sha256=plan.plan_sha256,
                expected_planner_sources=sources,
            )
    with pytest.raises(c.MetadataContractError, match="pin"):
        api.load_plan(
            raw, snapshot, expected_plan_sha256="0" * 64, expected_planner_sources=sources
        )


def test_all_apis_perform_no_io(snapshot, sources, plan, monkeypatch):
    import builtins
    import io
    import socket

    def blocked(*args, **kwargs):
        pytest.fail("metadata API attempted I/O")

    for obj, name in (
        (builtins, "open"),
        (io, "open"),
        (os, "open"),
        (Path, "read_bytes"),
        (Path, "read_text"),
        (Path, "stat"),
        (Path, "open"),
        (socket, "socket"),
        (subprocess, "Popen"),
    ):
        monkeypatch.setattr(obj, name, blocked)
    current = api.load_inventory(RAW, expected_file_sha256=PIN)
    made = api.plan_from_inventory(current, planner_sources=sources)
    raw = api.dump_plan(made, current, expected_planner_sources=sources)
    assert (
        api.load_plan(
            raw, current, expected_plan_sha256=plan.plan_sha256, expected_planner_sources=sources
        )
        == plan
    )


def test_fresh_process_import_and_calls_are_metadata_only():
    script = r"""
import importlib.abc,sys,json,builtins,io,os,socket,subprocess
class Deny(importlib.abc.MetaPathFinder):
 def find_spec(self,fullname,path=None,target=None):
  forbidden=('cmt_verifier','cmt_rl.dataset','cmt_rl.private','cmt_rl.judge',
             'cmt_rl.reward','numpy','sympy','torch','httpx','requests','openai')
  if fullname.startswith(forbidden):
   raise AssertionError('Forbidden import: '+fullname)
sys.meta_path.insert(0,Deny())
from cmt_rl.fixture_plan import load_inventory,plan_from_inventory,dump_plan,load_plan
from cmt_rl.fixture_plan_contracts import PlannerSourceClaim
packet=json.loads(sys.stdin.buffer.read())
raw=packet['inventory'].encode()
claim=PlannerSourceClaim.model_validate_json(json.dumps(packet['sources']))
def blocked(*a,**k):raise AssertionError('I/O')
builtins.open=io.open=os.open=socket.socket=subprocess.Popen=blocked
s=load_inventory(raw,expected_file_sha256=packet['pin'])
p=plan_from_inventory(s,planner_sources=claim)
out=dump_plan(p,s,expected_planner_sources=claim)
assert load_plan(out,s,expected_plan_sha256=packet['expected'],expected_planner_sources=claim)==p
assert not any(n.startswith(('cmt_verifier','sympy','numpy','torch')) for n in sys.modules)
print(json.dumps({'plan':p.plan_sha256,'bytes':len(out),'modules':len(sys.modules)}))
"""
    packet = {
        "inventory": RAW.decode(),
        "sources": EXPECTED["body"]["planner_sources"],
        "pin": PIN,
        "expected": EXPECTED["plan_sha256"],
    }
    result = subprocess.run(
        [sys.executable, "-I", "-c", script],
        input=independent_json(packet),
        capture_output=True,
        timeout=20,
    )
    assert result.returncode == 0, result.stderr.decode()
    assert json.loads(result.stdout)["bytes"] == 50583


def test_baseline58_unchanged():
    baseline = json.loads(
        Path("artifacts/judge-fixtures/s1/implementation/handoff.json").read_bytes()
    )
    assert len(baseline["all_packaged_source_sha256"]) == 58
    for path, value in baseline["all_packaged_source_sha256"].items():
        assert hashlib.sha256(Path(path).read_bytes()).hexdigest() == value


def test_alternate_plan_ids_rejected_even_when_every_digest_is_repinned(snapshot, sources):
    changed = copy.deepcopy(EXPECTED)
    roles = changed["body"]["roles"]
    role = roles["judge_rubric_tuning"]
    row = role["groups"][0]
    row["example_id"] = "0" * 64
    fields = (
        "partition",
        "development_role",
        "example_id",
        "leakage_group_id",
        "family",
        "predicate",
    )

    def source(r):
        return {k: r[k] for k in fields}

    row["assignment_sha256"] = independent_hash("fixture-inventory-assignment-v1", source(row))
    role["assignments_sha256"] = independent_hash(
        "fixture-role-assignments-v1",
        {"role": "judge_rubric_tuning", "groups": [source(r) for r in role["groups"]]},
    )
    allrows = {
        name: {"role": name, "groups": [source(r) for r in roles[name]["groups"]]}
        for name in ("judge_rubric_tuning", "judge_acceptance")
    }
    changed["body"]["inventory_assignments_sha256"] = independent_hash(
        "fixture-all-assignments-v1", allrows
    )
    changed["plan_sha256"] = independent_hash("fixture-metadata-plan-v1", changed["body"])
    with pytest.raises(c.MetadataContractError):
        api.load_plan(
            independent_json(changed),
            snapshot,
            expected_plan_sha256=changed["plan_sha256"],
            expected_planner_sources=sources,
        )


def test_unknown_nested_copy_not_silently_dropped(snapshot, sources, plan):
    role = plan.body.roles.judge_rubric_tuning
    row = role.groups[0].model_copy(update={"grant": "hidden"})
    roles = plan.body.roles.model_copy(
        update={"judge_rubric_tuning": role.model_copy(update={"groups": (row,) + role.groups[1:]})}
    )
    forged = plan.model_copy(update={"body": plan.body.model_copy(update={"roles": roles})})
    with pytest.raises(c.MetadataContractError):
        api.dump_plan(forged, snapshot, expected_planner_sources=sources)


def test_every1397_scalar_binds_in_actual_encoder(plan):
    # Intentionally unvalidated copies exercise the encoder independently of
    # schema rejection. They are never passed as accepted plans or access grants.
    def leaves(value, path=()):
        if isinstance(value, c.MetadataRecord):
            for key in type(value).model_fields:
                yield from leaves(getattr(value, key), path + (key,))
        elif isinstance(value, tuple):
            for index, item in enumerate(value):
                yield from leaves(item, path + (index,))
        else:
            yield path, value

    def replace(value, path, changed):
        if not path:
            return changed
        key, *tail = path
        if isinstance(value, c.MetadataRecord):
            return value.model_copy(update={key: replace(getattr(value, key), tail, changed)})
        entries = list(value)
        entries[key] = replace(entries[key], tail, changed)
        return tuple(entries)

    count = 0
    for path, value in leaves(plan.body):
        if type(value) is bool:
            changed = not value
        elif type(value) is int:
            changed = value + 1
        else:
            changed = value + "x"
        copied = replace(plan.body, path, changed)
        # Independent JSON and hashlib, using the frozen reference body as data.
        expected = copy.deepcopy(EXPECTED["body"])
        target = expected
        for key in path[:-1]:
            target = target[key]
        target[path[-1]] = changed
        actual = c.domain_hash("fixture-metadata-plan-v1", c.payload(copied))
        assert actual == independent_hash("fixture-metadata-plan-v1", expected)
        assert actual != plan.plan_sha256
        count += 1
    assert count == 1397
