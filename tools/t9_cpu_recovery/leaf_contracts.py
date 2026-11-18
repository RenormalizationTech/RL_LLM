"""Immutable expected tensor layouts, not model or restoration capabilities."""

from dataclasses import dataclass, field

from tools.t9_cpu_recovery.contracts import canonical, integer, require, sha

MAX_TENSORS = 64
MAX_DIMENSION = 4096
MAX_ELEMENTS = 8388608
MAX_RANGES = 256
BASE = (
    ("model.embed_tokens.weight", (101, 32)),
    ("model.norm.weight", (32,)),
    ("lm_head.weight", (101, 32)),
    ("model.layers.0.self_attn.q_proj.weight", (32, 32)),
    ("model.layers.0.self_attn.k_proj.weight", (16, 32)),
    ("model.layers.0.self_attn.v_proj.weight", (16, 32)),
    ("model.layers.0.self_attn.o_proj.weight", (32, 32)),
    ("model.layers.0.self_attn.q_norm.weight", (8,)),
    ("model.layers.0.self_attn.k_norm.weight", (8,)),
    ("model.layers.0.mlp.gate_proj.weight", (64, 32)),
    ("model.layers.0.mlp.up_proj.weight", (64, 32)),
    ("model.layers.0.mlp.down_proj.weight", (32, 64)),
    ("model.layers.0.input_layernorm.weight", (32,)),
    ("model.layers.0.post_attention_layernorm.weight", (32,)),
)
ADAPTER = tuple(
    ("base_model.model.model.layers.0.self_attn." + name, shape)
    for name, shape in (
        ("q_proj.lora_A.default.weight", (2, 32)),
        ("q_proj.lora_B.default.weight", (32, 2)),
        ("v_proj.lora_A.default.weight", (2, 32)),
        ("v_proj.lora_B.default.weight", (16, 2)),
    )
)
BASE_PAIRS = (("lm_head.weight", "model.embed_tokens.weight"),)


def elements(shape):
    require(type(shape) is tuple and len(shape) <= 2, "Bounded tuple shape required")
    result = 1
    for dimension in shape:
        integer(dimension, 1, MAX_DIMENSION)
        require(result <= MAX_ELEMENTS // dimension, "Element count bound")
        result *= dimension
    return result


@dataclass(frozen=True, slots=True)
class TensorExpectation:
    name: str
    dtype: str
    shape: tuple[int, ...]
    value_rule: str = "finite"
    exact_step: int | None = None
    zero_ranges: tuple[tuple[int, int], ...] = ()

    def __post_init__(self):
        require(
            type(self.name) is str
            and 0 < len(self.name) <= 256
            and self.name.isascii()
            and self.name != "__metadata__",
            "Tensor name required",
        )
        require(type(self.dtype) is str and self.dtype in ("F32", "I64"), "Restricted dtype")
        count = elements(self.shape)
        rules = (
            ("finite", "nonnegative", "exact_step", "log_probability")
            if self.dtype == "F32"
            else ("token_id", "binary_mask")
        )
        require(
            type(self.value_rule) is str and self.value_rule in rules, "Value rule/dtype mismatch"
        )
        if self.value_rule == "exact_step":
            integer(self.exact_step, 0, 3)
        else:
            require(self.exact_step is None, "Unexpected step constraint")
        require(
            type(self.zero_ranges) is tuple and len(self.zero_ranges) <= MAX_RANGES,
            "Zero-range bound",
        )
        require(
            not self.zero_ranges or self.value_rule == "log_probability", "Unexpected zero ranges"
        )
        end = 0
        for pair in self.zero_ranges:
            require(type(pair) is tuple and len(pair) == 2, "Range tuple required")
            integer(pair[0], 0, count)
            integer(pair[1], 1, count)
            require(end <= pair[0] < pair[1], "Ranges must be sorted, disjoint and nonempty")
            end = pair[1]


@dataclass(frozen=True, slots=True)
class FrozenTensorLayout:
    protocol: str
    purpose: str
    role: str
    tensors: tuple[TensorExpectation, ...]
    equal_pairs: tuple[tuple[str, str], ...] = ()
    logical_step: int | None = None
    B: int | None = None
    P: int | None = None
    C: int | None = None
    generation_mode: str | None = None

    def __post_init__(self):
        _check_layout(self)


def _phase(role, step, batch, prompt, completion, generation):
    if role in ("base", "adapter", "synthetic"):
        require(
            all(x is None for x in (step, batch, prompt, completion, generation)),
            "Unexpected phase",
        )
    elif role == "optimizer":
        integer(step, 0, 3)
        require(
            all(x is None for x in (batch, prompt, completion, generation)),
            "Unexpected optimizer phase",
        )
    else:
        require(step is None and type(batch) is int and batch in (4, 8), "Batch context required")
        require(
            type(generation) is str and generation in ("scripted", "sampled"),
            "Generation context required",
        )
        integer(completion, 1, 8 if generation == "sampled" else 256)
        if role == "tokens":
            integer(prompt, 1, 1024)
        else:
            require(prompt is None, "Stats prompt context must be absent")


def _named(role, step, batch, prompt, completion, zero_ranges=()):
    if role in ("base", "adapter"):
        result = [TensorExpectation(n, "F32", s) for n, s in (BASE if role == "base" else ADAPTER)]
    elif role == "optimizer":
        result = []
        if step:
            for name, shape in ADAPTER:
                result += [
                    TensorExpectation("exp_avg::" + name, "F32", shape),
                    TensorExpectation("exp_avg_sq::" + name, "F32", shape, "nonnegative"),
                    TensorExpectation("step::" + name, "F32", (), "exact_step", step),
                ]
    elif role == "tokens":
        result = [
            TensorExpectation(n, "I64", shape, rule)
            for n, shape, rule in (
                ("prompt_ids", (batch, prompt), "token_id"),
                ("prompt_mask", (batch, prompt), "binary_mask"),
                ("completion_ids", (batch, completion), "token_id"),
                ("completion_mask", (batch, completion), "binary_mask"),
            )
        ]
    else:
        result = [
            TensorExpectation(
                n, "F32", (batch, completion), "log_probability", zero_ranges=zero_ranges
            )
            for n in ("old_per_token_logps", "ref_per_token_logps")
        ]
    return tuple(sorted(result, key=lambda t: t.name))


def _check_layout(layout):
    require(
        type(layout.protocol) is str and layout.protocol == "t9cpu-tensor-layout-v1",
        "Layout protocol mismatch",
    )
    require(
        type(layout.role) is str
        and layout.role in ("base", "adapter", "optimizer", "tokens", "stats", "synthetic"),
        "Layout role",
    )
    require(
        type(layout.purpose) is str
        and layout.purpose
        == ("synthetic_parser_test" if layout.role == "synthetic" else "prospective_tiny"),
        "Layout purpose",
    )
    _phase(layout.role, layout.logical_step, layout.B, layout.P, layout.C, layout.generation_mode)
    require(
        type(layout.tensors) is tuple and len(layout.tensors) <= MAX_TENSORS, "Tensor tuple bound"
    )
    for tensor in layout.tensors:
        require(type(tensor) is TensorExpectation, "Exact expectation type required")
        tensor.__post_init__()
    names = tuple(t.name for t in layout.tensors)
    require(names == tuple(sorted(set(names))), "Canonical unique tensor names required")
    require(
        names or (layout.role == "optimizer" and layout.logical_step == 0),
        "Empty layout unsupported",
    )
    require(
        type(layout.equal_pairs) is tuple and len(layout.equal_pairs) <= MAX_TENSORS,
        "Equal-pair bound",
    )
    found = {t.name: t for t in layout.tensors}
    previous = None
    for pair in layout.equal_pairs:
        require(
            type(pair) is tuple and len(pair) == 2 and all(type(n) is str for n in pair),
            "Equal-pair tuple",
        )
        require(
            pair[0] < pair[1] and (previous is None or previous < pair), "Canonical equal pairs"
        )
        require(all(n in found for n in pair), "Unknown equal-pair tensor")
        a, b = (found[n] for n in pair)
        require(a.dtype == b.dtype and a.shape == b.shape, "Equal-pair shape/dtype mismatch")
        previous = pair
    if layout.role != "synthetic":
        zero_ranges = (
            found.get("old_per_token_logps").zero_ranges
            if layout.role == "stats" and "old_per_token_logps" in found
            else ()
        )
        require(
            layout.tensors
            == _named(layout.role, layout.logical_step, layout.B, layout.P, layout.C, zero_ranges),
            "Prospective named layout mismatch",
        )
        require(
            layout.equal_pairs == (BASE_PAIRS if layout.role == "base" else ()),
            "Named equal-pair mismatch",
        )


def named_layout(
    role, *, logical_step=None, B=None, P=None, C=None, generation_mode=None, zero_ranges=()
):
    require(
        type(role) is str and role in ("base", "adapter", "optimizer", "tokens", "stats"),
        "Named role required",
    )
    _phase(role, logical_step, B, P, C, generation_mode)
    require(not zero_ranges or role == "stats", "Unexpected range context")
    return FrozenTensorLayout(
        "t9cpu-tensor-layout-v1",
        "prospective_tiny",
        role,
        _named(role, logical_step, B, P, C, zero_ranges),
        BASE_PAIRS if role == "base" else (),
        logical_step,
        B,
        P,
        C,
        generation_mode,
    )


def owned_layout(layout):
    require(
        type(layout) is FrozenTensorLayout
        and type(layout.tensors) is tuple
        and len(layout.tensors) <= MAX_TENSORS,
        "Exact layout required",
    )
    tensors = []
    for t in layout.tensors:
        require(type(t) is TensorExpectation, "Exact expectation required")
        tensors.append(
            TensorExpectation(t.name, t.dtype, t.shape, t.value_rule, t.exact_step, t.zero_ranges)
        )
    return FrozenTensorLayout(
        layout.protocol,
        layout.purpose,
        layout.role,
        tuple(tensors),
        layout.equal_pairs,
        layout.logical_step,
        layout.B,
        layout.P,
        layout.C,
        layout.generation_mode,
    )


def layout_record(layout):
    return dict(
        protocol=layout.protocol,
        purpose=layout.purpose,
        role=layout.role,
        tensors=[
            dict(
                name=t.name,
                dtype=t.dtype,
                shape=t.shape,
                value_rule=t.value_rule,
                exact_step=t.exact_step,
                zero_ranges=t.zero_ranges,
            )
            for t in layout.tensors
        ],
        equal_pairs=layout.equal_pairs,
        logical_step=layout.logical_step,
        B=layout.B,
        P=layout.P,
        C=layout.C,
        generation_mode=layout.generation_mode,
    )


def layout_digest(layout):
    return sha(b"t9cpu-tensor-layout-v1\0" + canonical(layout_record(owned_layout(layout))))


@dataclass(frozen=True, slots=True)
class TensorDescriptor:
    name: str
    dtype: str
    shape: tuple[int, ...]
    start: int
    end: int
    elements: int
    data_sha256: str


@dataclass(frozen=True, slots=True)
class ValidatedTensorLeaf:
    protocol: str
    layout: FrozenTensorLayout
    layout_sha256: str
    raw: bytes
    file_bytes: int
    file_sha256: str
    descriptors: tuple[TensorDescriptor, ...]
    semantic_sha256: str
    runtime_compatibility_unassessed: bool = field(default=True, init=False)
    restore_authorized: bool = field(default=False, init=False)
    training_authorized: bool = field(default=False, init=False)
    G4_proof_verified: bool = field(default=False, init=False)
