"""New2048 typed token/stat byte evidence, with no native imports or filesystem I/O."""

import struct
from dataclasses import dataclass, field

from tools.t9_cpu_recovery.contracts import (
    canonical,
    file_ref,
    hash_value,
    integer,
    record,
    require,
    sha,
    validate_ref,
)
from tools.t9_cpu_recovery.leaf_contracts import TensorDescriptor, TensorExpectation, elements
from tools.t9_cpu_recovery.profile_2048 import profile_sha256, tokenizer_sha256
from tools.t9_cpu_recovery.safetensors_bytes import _header, _scan

FILE_BYTES = 1048576
ALPHABET = tuple(n for n in (9, 10, 13, *range(32, 127)))
# External source gates verify these mechanics; pure byte APIs do not attest disk/code.
PARSER_REUSE_PINS = (
    (
        "tools/t9_cpu_recovery/leaf_contracts.py",
        "e459c2b7d2077d13272ffa329ee2100ad0d486030c78af937b4a8d96a0f76ff7",
    ),
    (
        "tools/t9_cpu_recovery/safetensors_bytes.py",
        "34e3d70b9087f41c605e27f61dc62a36065ce5c6961f063e2a865c10d0913247",
    ),
    (
        "tools/t9_cpu_recovery/contracts.py",
        "d5de3feffcb97a5d1d67923f9863e0cea84cbcfd61b6f6275934983142e68296",
    ),
)


@dataclass(frozen=True, slots=True)
class FrozenToken2048:
    protocol: str
    purpose: str
    mode: str
    B: int
    P: int
    C: int
    tokenizer_sha256: str
    profile_sha256: str

    def __post_init__(self):
        require(
            type(self.protocol) is str and self.protocol == "t9cpu-token-context2048-v1",
            "Token context version",
        )
        require(
            type(self.purpose) is str and self.purpose == "prospective_cpu_recovery_2048",
            "Token context purpose",
        )
        require(type(self.mode) is str and self.mode in ("scripted", "sampled"), "Token mode")
        require(type(self.B) is int and self.B in (4, 8), "Token batch")
        integer(self.P, 1, 2048)
        integer(self.C, 1, 256 if self.mode == "scripted" else 8)
        hash_value(self.tokenizer_sha256)
        hash_value(self.profile_sha256)
        require(self.tokenizer_sha256 == tokenizer_sha256(), "Tokenizer identity")
        require(self.profile_sha256 == profile_sha256(self.mode, self.B // 4), "Profile identity")


def owned_context(context):
    require(type(context) is FrozenToken2048, "Exact2048 token context")
    return FrozenToken2048(
        context.protocol,
        context.purpose,
        context.mode,
        context.B,
        context.P,
        context.C,
        context.tokenizer_sha256,
        context.profile_sha256,
    )


def context_sha256(context):
    owned = owned_context(context)
    return sha(
        b"t9cpu-token-context2048-v1\0"
        + canonical(
            dict(
                protocol=owned.protocol,
                purpose=owned.purpose,
                mode=owned.mode,
                B=owned.B,
                P=owned.P,
                C=owned.C,
                tokenizer_sha256=owned.tokenizer_sha256,
                profile_sha256=owned.profile_sha256,
            )
        )
    )


@dataclass(frozen=True, slots=True)
class Completion2048:
    rectangular_ids: tuple[int, ...]
    effective_ids: tuple[int, ...]
    completion_mask: tuple[int, ...]
    raw: bytes
    termination: str
    truncated: bool


@dataclass(frozen=True, slots=True)
class ValidatedTokens2048:
    protocol: str
    context: FrozenToken2048
    context_sha256: str
    raw: bytes
    file_sha256: str
    descriptors: tuple[TensorDescriptor, ...]
    semantic_sha256: str
    binding_sha256: str
    completions: tuple[Completion2048, ...]
    runtime_compatibility_unassessed: bool = field(default=True, init=False)
    restore_authorized: bool = field(default=False, init=False)
    training_authorized: bool = field(default=False, init=False)
    G4_proof_verified: bool = field(default=False, init=False)


@dataclass(frozen=True, slots=True)
class ValidatedStats2048:
    protocol: str
    context: FrozenToken2048
    context_sha256: str
    raw: bytes
    file_sha256: str
    descriptors: tuple[TensorDescriptor, ...]
    semantic_sha256: str
    binding_sha256: str
    tokens_file_sha256: str
    runtime_compatibility_unassessed: bool = field(default=True, init=False)
    restore_authorized: bool = field(default=False, init=False)
    training_authorized: bool = field(default=False, init=False)
    G4_proof_verified: bool = field(default=False, init=False)


def _bytes(raw, expected_file_ref):
    require(type(raw) is bytes and 0 < len(raw) <= FILE_BYTES, "Tensor byte bound")
    require(type(expected_file_ref) is dict, "File reference object")
    reference = expected_file_ref.copy()
    validate_ref(reference, limit=FILE_BYTES)
    require(file_ref(raw) == reference, "Tensor raw identity mismatch")
    return reference


def _tensor_bytes(raw, expectations):
    """Own new layout/key/offset/value checks; reuse only header/scalar mechanics."""
    header, begin = _header(raw)
    require(set(header) == {t.name for t in expectations}, "Tensor key set mismatch")
    payload = memoryview(raw)[begin:]
    descriptors = []
    for tensor in expectations:
        item = header[tensor.name]
        record(item, "dtype shape data_offsets")
        require(type(item["dtype"]) is str and item["dtype"] == tensor.dtype, "Tensor dtype")
        shape = item["shape"]
        require(type(shape) is list and len(shape) == 2, "Tensor shape rank")
        for dimension in shape:
            integer(dimension, 1, 4096)
        require(tuple(shape) == tensor.shape, "Tensor shape mismatch")
        count = elements(tuple(shape))
        offsets = item["data_offsets"]
        require(type(offsets) is list and len(offsets) == 2, "Tensor offset pair")
        for offset in offsets:
            integer(offset, 0, len(payload))
        start, end = offsets
        require(
            end > start and end - start == count * (8 if tensor.dtype == "I64" else 4),
            "Tensor payload size",
        )
        descriptors.append(
            TensorDescriptor(
                tensor.name,
                tensor.dtype,
                tensor.shape,
                start,
                end,
                count,
                sha(bytes(payload[start:end])),
            )
        )
    cursor = 0
    for descriptor in sorted(descriptors, key=lambda d: (d.start, d.end, d.name)):
        require(descriptor.start == cursor, "Tensor payload overlap or hole")
        cursor = descriptor.end
    require(cursor == len(payload), "Tensor trailing payload")
    found = {d.name: d for d in descriptors}
    for tensor in expectations:
        d = found[tensor.name]
        _scan(payload[d.start : d.end], tensor)
    ordered = tuple(sorted(descriptors, key=lambda d: d.name))
    semantic = sha(
        b"t9cpu-tensor-semantic-v1\0"
        + canonical(
            [
                dict(name=d.name, dtype=d.dtype, shape=d.shape, data_sha256=d.data_sha256)
                for d in ordered
            ]
        )
    )
    return ordered, semantic, payload


def _binding(role, owned, file_sha, semantic_sha, tokens_sha=None):
    return sha(
        b"t9cpu-tensor-binding2048-v1\0"
        + canonical(
            dict(
                role=role,
                context_sha256=context_sha256(owned),
                file_sha256=file_sha,
                semantic_sha256=semantic_sha,
                tokens_file_sha256=tokens_sha,
            )
        )
    )


def validate_token_bytes2048(raw, expected_file_ref, context):
    reference = _bytes(raw, expected_file_ref)
    owned = owned_context(context)
    expectations = tuple(
        TensorExpectation(name, "I64", shape, rule)
        for name, shape, rule in (
            ("prompt_ids", (owned.B, owned.P), "token_id"),
            ("prompt_mask", (owned.B, owned.P), "binary_mask"),
            ("completion_ids", (owned.B, owned.C), "token_id"),
            ("completion_mask", (owned.B, owned.C), "binary_mask"),
        )
    )
    descriptors, semantic, payload = _tensor_bytes(raw, expectations)
    arrays = {}
    for descriptor in descriptors:
        flat = tuple(
            value
            for (value,) in struct.iter_unpack("<q", payload[descriptor.start : descriptor.end])
        )
        width = descriptor.shape[1]
        arrays[descriptor.name] = tuple(flat[i : i + width] for i in range(0, len(flat), width))
    completions = []
    for index in range(owned.B):
        prompt, mask = arrays["prompt_ids"][index], arrays["prompt_mask"][index]
        require(1 in mask, "All masked prompt")
        first = mask.index(1)
        require(mask == (0,) * first + (1,) * (owned.P - first), "Prompt left padding")
        require(all(token == 0 for token in prompt[:first]), "Prompt padding IDs")
        require(all(token >= 3 for token in prompt[first:]), "Prompt special token")
        ids = arrays["completion_ids"][index]
        if 1 in ids:
            end = ids.index(1) + 1
            require(all(token == 0 for token in ids[end:]), "Post EOS tail")
            termination, truncated = "eos", False
        else:
            require(owned.C == (256 if owned.mode == "scripted" else 8), "Incomplete generation")
            end = owned.C
            termination, truncated = "length", True
        completion_mask = (1,) * end + (0,) * (owned.C - end)
        require(arrays["completion_mask"][index] == completion_mask, "Completion mask")
        # Preserve every original ID, including active generated PAD/UNK. Text is
        # explicitly lossy; no tokenization/append-EOS/normalization authority.
        text = bytes(ALPHABET[token - 3] for token in ids[:end] if token >= 3)
        completions.append(
            Completion2048(ids, ids[:end], completion_mask, text, termination, truncated)
        )
    return ValidatedTokens2048(
        "t9cpu-validated-token-bytes2048-v1",
        owned,
        context_sha256(owned),
        raw,
        reference["sha256"],
        descriptors,
        semantic,
        _binding("tokens", owned, reference["sha256"], semantic),
        tuple(completions),
    )


def validate_stats_bytes2048(raw, expected_file_ref, context, tokens):
    reference = _bytes(raw, expected_file_ref)
    owned = owned_context(context)
    require(type(tokens) is ValidatedTokens2048, "Exact validated2048 tokens required")
    require(
        type(tokens.context_sha256) is str and tokens.context_sha256 == context_sha256(owned),
        "Stats token context mismatch",
    )
    require(
        type(tokens.raw) is bytes and 0 < len(tokens.raw) <= FILE_BYTES, "Original token byte bound"
    )
    hash_value(tokens.file_sha256)
    # Do not trust a forged/replaced result's masks or completions. Revalidate
    # its immutable original bytes under this exact context before any stats scan.
    actual = validate_token_bytes2048(
        tokens.raw, dict(bytes=len(tokens.raw), sha256=tokens.file_sha256), owned
    )
    zeros = []
    for row, completion in enumerate(actual.completions):
        active = len(completion.effective_ids)
        if active < owned.C:
            zeros.append((row * owned.C + active, (row + 1) * owned.C))
    expectations = tuple(
        TensorExpectation(
            name, "F32", (owned.B, owned.C), "log_probability", zero_ranges=tuple(zeros)
        )
        for name in ("old_per_token_logps", "ref_per_token_logps")
    )
    descriptors, semantic, _ = _tensor_bytes(raw, expectations)
    return ValidatedStats2048(
        "t9cpu-validated-stat-bytes2048-v1",
        owned,
        context_sha256(owned),
        raw,
        reference["sha256"],
        descriptors,
        semantic,
        _binding("stats", owned, reference["sha256"], semantic, actual.file_sha256),
        actual.file_sha256,
    )
