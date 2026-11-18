"""Raw/hash/lexical/scope boundaries for abstract graphs only."""

import builtins
import copy
import json
from pathlib import Path
from typing import Any, cast

import pytest

import cmt_rl.fixture_solver as solver
from cmt_rl.fixture_solver import solve_abstract
from cmt_rl.fixture_solver_contracts import INPUT_BYTES, LimitReached, canonical, packet_hash

ROOT = Path(__file__).resolve().parents[1]
ZERO = ROOT / "artifacts/judge-fixtures/s2c/zero-min-reference-v1/input.canonical.json"


def example() -> dict[str, Any]:
    return cast(dict[str, Any], json.loads(ZERO.read_bytes()))


def run(value: dict[str, Any]) -> Any:
    raw = canonical(value)
    return solve_abstract(raw, packet_hash("input", raw))


@pytest.mark.parametrize(
    "purpose,role",
    [
        ("catalog_metadata", "software"),
        ("abstract_software_graph", "judge_rubric_tuning"),
        ("abstract_software_graph", "judge_acceptance"),
        ("catalog_metadata", "judge_acceptance"),
    ],
)
def test_scope_rejected_before_inner_context(
    purpose: str, role: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    value = example()
    value["purpose"] = purpose
    value["role"] = role
    value["groups"][0]["public_problem_json"] = "not JSON"
    value["groups"][0]["candidates"][0]["admitted_final_json"] = "x" * 5000

    def never(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("Unsupported scope interpreted")

    monkeypatch.setattr(solver, "_inner", never)
    result = run(value)
    assert result.state == "input_integrity_error" and result.failure.reason == "invalid_input"
    assert result.failure.stage == "input" and result.failure.verified_input_sha256 is None
    assert result.packets == ()


@pytest.mark.parametrize(
    "attack",
    [
        "version_bool",
        "version_float",
        "unknown",
        "unknown_nested",
        "boolean_coordinate",
        "wrong_spec",
        "mutable_input",
    ],
)
def test_strict_input_contract(attack: str) -> None:
    value = example()
    if attack == "version_bool":
        value["schema_version"] = True
    elif attack == "version_float":
        value["schema_version"] = 1.0
    elif attack == "unknown":
        value["extra"] = False
    elif attack == "unknown_nested":
        value["groups"][0]["candidates"][0]["extra"] = False
    elif attack == "boolean_coordinate":
        value["groups"][0]["truth_map"][0][0][0] = False
    elif attack == "wrong_spec":
        value["solver_spec_sha256"] = "0" * 64
    raw = canonical(value)
    supplied = bytearray(raw) if attack == "mutable_input" else raw
    result = solve_abstract(supplied, packet_hash("input", raw))  # type: ignore[arg-type]
    assert result.state == "input_integrity_error"
    assert result.packets == () and result.failure is not None


@pytest.mark.parametrize("suffix", [b',"role":"software"}', b',"r\\u006fle":"software"}'])
def test_duplicate_escaped_keys(suffix: bytes) -> None:
    raw = ZERO.read_bytes()[:-1] + suffix
    result = solve_abstract(raw, packet_hash("input", raw))
    assert result.state == "input_integrity_error"


def test_hash_and_byte_bound_before_decode(monkeypatch: pytest.MonkeyPatch) -> None:
    raw = ZERO.read_bytes()

    def never(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("Unverified input decoded/hashed")

    monkeypatch.setattr(solver, "_decode", never)
    result = solve_abstract(raw, "0" * 64)
    assert result.state == "input_integrity_error"
    monkeypatch.setattr(solver, "packet_hash", never)
    result = solve_abstract(b"x" * (INPUT_BYTES + 1), "0" * 64)
    assert result.failure is not None
    assert result.state == "allocation_unavailable" and result.failure.reason == "byte_limit"
    assert result.failure.verified_input_sha256 is None and result.failure.summary_sha256 is None


@pytest.mark.parametrize(
    "text,state,reason",
    [
        ("[" * 17 + "]" * 17, "allocation_unavailable", "depth_limit"),
        ('{"x":' + "1" * 79 + "}", "allocation_unavailable", "integer_limit"),
        ('{"x":1e0}', "input_integrity_error", "invalid_input"),
        ('{"x":NaN}', "input_integrity_error", "invalid_input"),
        ('{"x":Infinity}', "input_integrity_error", "invalid_input"),
        ('{"x":1.0}', "input_integrity_error", "invalid_input"),
        ("{} ", "input_integrity_error", "invalid_input"),
        ('{"x":"\\ud800"}', "input_integrity_error", "invalid_input"),
    ],
)
def test_predecode_limits_and_exact_json(text: str, state: str, reason: str) -> None:
    raw = text.encode()
    result = solve_abstract(raw, packet_hash("input", raw))
    assert result.failure is not None
    assert result.state == state and result.failure.reason == reason


@pytest.mark.parametrize(
    "kind",
    ["duplicate", "not_object", "noncanonical", "id_alias", "depth", "digits", "contract_bytes"],
)
def test_each_inner_jsontext_is_strict_and_bounded(kind: str) -> None:
    value = example()
    group = value["groups"][0]
    if kind == "duplicate":
        group["public_problem_json"] = '{"problem_id":"e0","problem_\\u0069d":"e0"}'
    elif kind == "not_object":
        group["public_problem_json"] = "[]"
    elif kind == "noncanonical":
        group["public_problem_json"] = '{ "problem_id":"e0"}'
    elif kind == "id_alias":
        group["public_problem_json"] = '{"problem_id":"different"}'
    elif kind == "depth":
        group["public_problem_json"] = '{"x":' + "[" * 16 + "]" * 16 + "}"
    elif kind == "digits":
        group["public_problem_json"] = '{"x":' + "9" * 79 + "}"
    else:
        group["answer_contract_json"] = '{"x":"' + "é" * 2048 + '"}'
    result = run(value)
    assert result.state == (
        "allocation_unavailable"
        if kind in ("depth", "digits", "contract_bytes")
        else "input_integrity_error"
    )
    assert result.failure is not None and result.failure.verified_input_sha256 is None


def test_admitted_text_is_opaque_not_scalar_or_json_code() -> None:
    value = example()
    group = value["groups"][0]
    for i, c in enumerate(group["candidates"]):
        c["admitted_final_json"] = "opaque" + str(i) + "[NaN,True,0**0,1_000]" + "{" * 20
    result = run(value)
    assert result.state == "software_graph_feasible"


def test_alias_negative_and_same_body_different_conditioning() -> None:
    raw = (
        ROOT / "artifacts/judge-fixtures/s2c/abstract-reference-v2/id-alias-input.canonical.json"
    ).read_bytes()
    result = solve_abstract(raw, packet_hash("input", raw))
    assert result.failure is not None
    assert result.state == "input_integrity_error" and result.failure.reason == "identity_conflict"
    value = example()
    second = copy.deepcopy(value["groups"][0])
    second["group_id"] = "second"
    second["example_id"] = "secondexample"
    problem = json.loads(second["public_problem_json"])
    problem["problem_id"] = second["example_id"]
    second["public_problem_json"] = canonical(problem).decode()
    second["prompt"] += " different conditioning"
    value["groups"].append(second)
    value["groups"].sort(key=lambda g: (g["group_id"], g["example_id"]))
    value["quotas"][0]["groups"] = 2
    assert run(value).state == "software_graph_feasible"


def test_byte_map_functional_constraint_before_matching(monkeypatch: pytest.MonkeyPatch) -> None:
    value = example()
    cs = value["groups"][0]["candidates"]
    cs[1]["admitted_final_json"] = cs[2]["admitted_final_json"]

    def never(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("Conflicting labels reached matcher")

    monkeypatch.setattr(solver, "_local", never)
    assert run(value).state == "input_integrity_error"


def test_shared_container_budget_includes_all_inner_occurrences() -> None:
    value = example()
    base = value["groups"][0]
    groups: list[dict[str, Any]] = []
    quotas = []
    for family, count in [("p1", 20), ("sw", 20), ("normal_order", 10)]:
        quota = copy.deepcopy(value["quotas"][0])
        quota.update(family=family, groups=count)
        quotas.append(quota)
        for i in range(count):
            group = copy.deepcopy(base)
            group.update(
                family=family, group_id=f"{family}-{i:02}", example_id=f"e-{family}-{i:02}"
            )
            group["public_problem_json"] = canonical(
                {
                    "problem_id": group["example_id"],
                    "instance": len(groups),
                    "containers": [[] for _ in range(2000)],
                }
            ).decode()
            groups.append(group)
    value.update(quotas=quotas, groups=groups)
    result = run(value)
    assert result.state == "allocation_unavailable" and result.failure.reason == "container_limit"
    assert result.failure.stage == "json_text"


def test_quote_aware_scan_and_container_boundaries() -> None:
    budget = solver._Budget()
    solver._lex('"' + "9" * 100 + "[" * 30 + '"', budget)
    assert budget.containers == 0
    budget.containers = 99999
    solver._lex("[]", budget)
    assert budget.containers == 100000
    with pytest.raises(LimitReached):
        solver._lex("{}", budget)
    assert budget.containers == 100000


def test_no_product_IO_or_reference_code(monkeypatch: pytest.MonkeyPatch) -> None:
    raw = ZERO.read_bytes()

    def never(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("Product file access")

    monkeypatch.setattr(builtins, "open", never)
    result = solve_abstract(raw, packet_hash("input", raw))
    assert result.state == "software_graph_feasible"
    assert not result.execution.hard_CPU_or_AS_isolation_proven


def test_relaxed_copied_and_direct_json_model_paths_rejected() -> None:
    from cmt_rl.fixture_solver_contracts import Input, InvalidPacket, owned

    value = owned(example())
    parsed = Input.model_validate(value)
    attempts: tuple[dict[str, Any], ...] = (
        {"strict": False},
        {"extra": "ignore"},
        {"from_attributes": True},
        {"context": {}},
    )
    for options in attempts:
        with pytest.raises(InvalidPacket):
            Input.model_validate(value, **options)
    with pytest.raises(ValueError):
        Input.model_validate(parsed.model_copy(update={"schema_version": True}))
    with pytest.raises(InvalidPacket):
        Input.model_validate_json(ZERO.read_bytes())
    with pytest.raises(InvalidPacket):
        Input.model_validate_json(b'{"schema_version":1,"schema_version":true}')
