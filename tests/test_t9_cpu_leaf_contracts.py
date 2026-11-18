"""Prospective layout schemas only; no model or tensor runtime imports."""

import json
from dataclasses import FrozenInstanceError, replace
from pathlib import Path

import pytest

from tools.t9_cpu_recovery.contracts import ContractError
from tools.t9_cpu_recovery.leaf_contracts import (
    FrozenTensorLayout,
    TensorExpectation,
    layout_digest,
    named_layout,
    owned_layout,
)


def synthetic(*tensors, equal_pairs=()):
    return FrozenTensorLayout(
        "t9cpu-tensor-layout-v1",
        "synthetic_parser_test",
        "synthetic",
        tuple(tensors),
        equal_pairs=equal_pairs,
    )


def from_record(record):
    value = dict(record)
    value["tensors"] = tuple(
        TensorExpectation(
            t["name"],
            t["dtype"],
            tuple(t["shape"]),
            t["value_rule"],
            t["exact_step"],
            tuple(tuple(pair) for pair in t["zero_ranges"]),
        )
        for t in record["tensors"]
    )
    value["equal_pairs"] = tuple(tuple(pair) for pair in record["equal_pairs"])
    return FrozenTensorLayout(**value)


def test_named_layouts_match_independently_frozen_schema():
    golden = json.loads(Path("results/reviews/t9_cpu_tensor_reference.json").read_bytes())
    for role, filename in [("base", "base.safetensors"), ("adapter", "adapter.safetensors")]:
        layout = named_layout(role)
        assert {t.name: list(t.shape) for t in layout.tensors} == golden[
            "prospective_named_keys_shapes"
        ][filename]
        assert all(t.dtype == "F32" for t in layout.tensors)
        with pytest.raises(FrozenInstanceError):
            layout.role = "synthetic"
    assert len(named_layout("base").tensors) == 14
    assert len(named_layout("adapter").tensors) == 4
    assert not named_layout("optimizer", logical_step=0).tensors
    post = named_layout("optimizer", logical_step=2)
    assert len(post.tensors) == 12
    assert all(
        t.exact_step == 2 and t.shape == () for t in post.tensors if t.name.startswith("step::")
    )


@pytest.mark.parametrize(
    "args",
    [
        ("x", "F32", (True,)),
        ("x", "F32", (0,)),
        ("x", "F32", (4097,)),
        ("x", "F32", (4096, 4096)),
        ("x", "F32", (1, 1, 1)),
        ("x", "F16", (1,)),
        ("x", "F32", [1]),
        ("__metadata__", "F32", (1,)),
        ("x", "F32", (), "exact_step", None),
        ("x", "F32", (), "exact_step", True),
        ("x", "F32", (), "finite", 1),
        ("x", "I64", (1,), "finite"),
    ],
)
def test_invalid_expectations(args):
    with pytest.raises(ContractError):
        TensorExpectation(*args)


def test_layout_canonical_order_purpose_and_zero_ranges():
    a, b = TensorExpectation("a", "F32", (1,)), TensorExpectation("b", "F32", (1,))
    with pytest.raises(ContractError):
        synthetic(b, a)
    with pytest.raises(ContractError):
        synthetic(a, a)
    with pytest.raises(ContractError):
        replace(synthetic(a), purpose="prospective_tiny")
    with pytest.raises(ContractError):
        replace(named_layout("adapter"), tensors=(a,))
    with pytest.raises(ContractError):
        TensorExpectation("x", "F32", (4,), "log_probability", zero_ranges=((1, 3), (2, 4)))
    with pytest.raises(ContractError):
        TensorExpectation("x", "F32", (4,), "finite", zero_ranges=((1, 2),))
    with pytest.raises(ContractError):
        synthetic(a, b, equal_pairs=(("b", "a"),))


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(B=True, P=2, C=3, generation_mode="scripted"),
        dict(B=4, P=0, C=3, generation_mode="scripted"),
        dict(B=4, P=2, C=9, generation_mode="sampled"),
        dict(B=4, P=2, C=257, generation_mode="scripted"),
    ],
)
def test_token_context_bounds(kwargs):
    with pytest.raises(ContractError):
        named_layout("tokens", **kwargs)


def test_owned_copy_rejects_bypassed_layout_mutation_and_binds_rules():
    good = named_layout("adapter")
    bad = replace(good)
    object.__setattr__(bad, "tensors", (TensorExpectation("foreign", "F32", (1,)),))
    with pytest.raises(ContractError):
        owned_layout(bad)
    finite = synthetic(TensorExpectation("x", "F32", (1,)))
    nonnegative = synthetic(TensorExpectation("x", "F32", (1,), "nonnegative"))
    assert layout_digest(finite) != layout_digest(nonnegative)


def test_forged_oversized_layout_rejected_before_clone(monkeypatch):
    item = TensorExpectation("x", "F32", (1,))
    layout = synthetic(item)
    object.__setattr__(layout, "tensors", (item,) * 65)

    def forbid_clone(*args):
        raise AssertionError("Oversized input cloned before bound check")

    monkeypatch.setattr(TensorExpectation, "__post_init__", forbid_clone)
    with pytest.raises(ContractError):
        owned_layout(layout)
