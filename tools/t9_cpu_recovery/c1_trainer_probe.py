"""Gated C1 native compatibility source; import-safe token/metadata boundaries.

Importing this module performs no filesystem access or native imports. The token
contract describes generated tokens, including invisible PAD/UNK exposures.
"""

import hashlib
import importlib.metadata
import json
import logging
import math
import os
import stat
import sys
import time
import types
import warnings
from collections.abc import Sequence
from contextlib import ExitStack, closing
from dataclasses import dataclass
from pathlib import Path
from unittest.mock import patch

ALPHABET = tuple(chr(n) for n in (9, 10, 13, *range(32, 127)))
PROMPT_SHA256 = "42abb707c3b60dd5568cddd05a8699f7810ceb51e97d8a6b3bc19e4e731f56b8"


class MetadataError(ValueError):
    """An observation cannot be represented by the frozen C1 contract."""


@dataclass(frozen=True)
class CompletionObservation:
    rectangular_ids: tuple[int, ...]
    effective_ids: tuple[int, ...]
    completion_mask: tuple[int, ...]
    raw: bytes
    termination: str
    truncated: bool


def observe_completion(row: Sequence[int]) -> CompletionObservation:
    """Validate one native completion; never infer IDs by re-encoding text."""
    if type(row) not in (list, tuple):
        raise MetadataError("completion_container")
    ids = tuple(row)
    if len(ids) > 8:
        raise MetadataError("completion_length_bound")
    if any(type(token) is not int or not 0 <= token < 101 for token in ids):
        raise MetadataError("token_type_or_range")
    if not ids:
        raise MetadataError("incomplete_generation")
    if 1 in ids:
        end = ids.index(1) + 1
        if any(token != 0 for token in ids[end:]):
            raise MetadataError("non_padding_after_eos")
        termination = "eos"
    else:
        if len(ids) != 8:
            raise MetadataError("incomplete_generation")
        end = len(ids)
        termination = "length"
    raw = "".join(ALPHABET[token - 3] for token in ids[:end] if token >= 3).encode("ascii")
    return CompletionObservation(
        ids,
        ids[:end],
        tuple(int(i < end) for i in range(len(ids))),
        raw,
        termination,
        termination == "length",
    )


def validate_prompt(prompt: str) -> tuple[int, ...]:
    """Require the unchanged, full public software prompt before tokenization."""
    if type(prompt) is not str:
        raise MetadataError("prompt_type")
    try:
        raw = prompt.encode("ascii")
    except UnicodeEncodeError as exc:
        raise MetadataError("prompt_alphabet") from exc
    if len(raw) != 1618 or hashlib.sha256(raw).hexdigest() != PROMPT_SHA256:
        raise MetadataError("public_prompt_binding")
    if any(special in prompt for special in ("<pad>", "<eos>", "<unk>")):
        raise MetadataError("reserved_special_in_prompt")
    lookup = {char: i + 3 for i, char in enumerate(ALPHABET)}
    try:
        return tuple(lookup[char] for char in prompt)
    except KeyError as exc:
        raise MetadataError("prompt_alphabet") from exc


WORKSPACE = Path("/home/angkunwu/Documents/RL_LLM")
ENVIRONMENT = WORKSPACE / ".venv-t9-cpu-recovery"
OUTPUT = WORKSPACE / "artifacts/t9-cpu-recovery/c1-native-trainer-v4"
EXECUTION_APPROVAL = WORKSPACE / "results/reviews/t9_cpu_c1_execution_approval_v4.json"
IMPLEMENTATION_APPROVAL = WORKSPACE / "results/reviews/t9_cpu_c1_implementation_approval.json"
DESIGN = WORKSPACE / "results/reviews/t9_cpu_c1_trainer_design_v4.json"
AMENDMENT = WORKSPACE / "results/reviews/t9_cpu_c1_implementation_amendment_v4.json"
MIN_LENGTH_REVIEW = WORKSPACE / "results/reviews/t9_cpu_c1_min_length_science_review.json"
CORE_HANDOFF = WORKSPACE / "artifacts/judge-fixtures/s1/implementation/handoff.json"
CORE_HANDOFF_SHA256 = "a5e40985c7c684a4802a7e2a3d5675076b5adfdf78050b26bcb0cb205cf741d3"
SOURCE_FILES = (
    "tools/t9_cpu_recovery/c1_trainer_probe.py",
    "tools/t9_cpu_recovery/run_c1_trainer_probe.py",
    "tests/test_t9_cpu_c1_metadata.py",
    "tests/test_t9_cpu_c1_supervision.py",
)
CPU_ENV = {
    "CUDA_VISIBLE_DEVICES": "-1",
    "ROCR_VISIBLE_DEVICES": "-1",
    "HF_HUB_OFFLINE": "1",
    "TRANSFORMERS_OFFLINE": "1",
    "HF_DATASETS_OFFLINE": "1",
    "HF_HUB_DISABLE_TELEMETRY": "1",
    "TOKENIZERS_PARALLELISM": "false",
    "OMP_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "NUMEXPR_NUM_THREADS": "1",
    "WANDB_DISABLED": "true",
    "DO_NOT_TRACK": "1",
    "PYTHONNOUSERSITE": "1",
    "PYTHONDONTWRITEBYTECODE": "1",
}


def require(condition, reason):
    if not condition:
        raise MetadataError(reason)


def digest(raw):
    require(type(raw) is bytes, "exact_bytes")
    return hashlib.sha256(raw).hexdigest()


def encode(value):
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False
    ).encode("ascii")


def _unique(items):
    result = {}
    for name, value in items:
        require(name not in result, "duplicate_json_key")
        result[name] = value
    return result


def read_record(path, limit=1048576):
    require(type(path) is Path or isinstance(path, Path), "metadata_path")
    with path.open("rb") as handle:
        raw = handle.read(limit + 1)
    require(0 < len(raw) <= limit, "metadata_byte_limit")
    value = json.loads(
        raw.decode("utf-8", "strict"),
        object_pairs_hook=_unique,
        parse_constant=lambda _: (_ for _ in ()).throw(MetadataError("nonfinite_json")),
    )
    require(type(value) is dict, "metadata_object")
    return value, raw


METADATA_PATH_BYTES = 192
MODEL_LABELS = ((0, "LABEL_0"), (1, "LABEL_1"))


def _metadata_error(reason, path, key_kind=None):
    suffix = "" if key_kind is None else "[key:" + key_kind + "]"
    room = METADATA_PATH_BYTES - len(suffix)
    bounded = path if len(path) <= room else path[: room - 3] + "..."
    raise MetadataError(reason + "@" + bounded + suffix)


def _metadata_field(path, key):
    if key.isascii() and key.isidentifier() and len(key) <= 32:
        result = path + "." + key
    else:
        result = path + "[" + json.dumps(key[:32], ensure_ascii=True) + "]"
    return result if len(result) <= METADATA_PATH_BYTES else result[:188] + "..."


def _key_kind(value):
    kind = type(value)
    if kind is str:
        return "str"
    if kind is bool:
        return "bool"
    if kind is int:
        return "int"
    if kind is float:
        return "float"
    return "other"


def _string_metadata_map(value, path):
    if type(value) is not dict:
        _metadata_error("metadata_mapping_type", path)
    if len(value) > 1024:
        _metadata_error("metadata_container_bound", path)
    for key in value:
        if type(key) is not str:
            _metadata_error("metadata_key_type", path, _key_kind(key))
        if len(key) > 256:
            _metadata_error("metadata_key_bound", path)


def _normalize_owned(value, path, depth, budget):
    budget[0] += 1
    if depth > 16 or budget[0] > 8192:
        _metadata_error("metadata_structure_bound", path)
    kind = type(value)
    if value is None or kind is bool or kind is int:
        budget[1] += 8 if kind is not int else max(1, (value.bit_length() + 2) // 3 + 1)
        result = value
    elif kind is str:
        if len(value) > 65536:
            _metadata_error("metadata_string_bound", path)
        budget[1] += len(json.dumps(value, ensure_ascii=True))
        result = value
    elif kind is float:
        if not math.isfinite(value):
            _metadata_error("nonfinite_metadata_float", path)
        budget[1] += 64
        result = {"float_hex": value.hex()}
    elif kind is list or kind is tuple or kind is set:
        if len(value) > 1024:
            _metadata_error("metadata_container_bound", path)
        if kind is set:
            if not all(type(item) is str for item in value):
                _metadata_error("metadata_set_type", path)
            value = sorted(value)
        budget[1] += 2 + len(value)
        result = [
            _normalize_owned(item, (path + "[" + format(index, "d") + "]")[:192], depth + 1, budget)
            for index, item in enumerate(value)
        ]
    elif kind is dict:
        _string_metadata_map(value, path)
        budget[1] += 2 + len(value)
        result = {}
        for key, item in value.items():
            budget[1] += len(json.dumps(key, ensure_ascii=True)) + 2
            result[key] = _normalize_owned(item, _metadata_field(path, key), depth + 1, budget)
    else:
        from enum import Enum

        if not isinstance(value, Enum):
            _metadata_error("unsupported_metadata_type", path)
        # Bypass arbitrary __str__/repr and overridden .value/__getattribute__.
        result = _normalize_owned(
            object.__getattribute__(value, "_value_"), path, depth + 1, budget
        )
    if budget[1] > 1048576:
        _metadata_error("metadata_byte_bound", path)
    return result


def normalize(value):
    """Own supported finite metadata only; generic dictionaries still require str keys."""
    return _normalize_owned(value, "$", 0, [0, 0])


def _checked_model_labels(value, inverse):
    path = "$.model.id2label"
    if type(value) is not dict:
        _metadata_error("metadata_label_map_type", path)
    for key in value:
        if type(key) is not int:
            _metadata_error("metadata_label_key_type", path, _key_kind(key))
    if len(value) != 2 or set(value) != {0, 1}:
        _metadata_error("metadata_label_keys", path)
    for key, expected in MODEL_LABELS:
        if type(value[key]) is not str or value[key] != expected:
            _metadata_error("metadata_label_value", path + "[" + format(key, "d") + "]")
    _string_metadata_map(inverse, "$.model.label2id")
    if len(inverse) != 2 or set(inverse) != {"LABEL_0", "LABEL_1"}:
        _metadata_error("metadata_label_inverse", "$.model.label2id")
    for key, label in MODEL_LABELS:
        if type(inverse[label]) is not int or inverse[label] != key:
            _metadata_error("metadata_label_inverse", "$.model.label2id." + label)


def model_config_observation(value):
    """Lossless known-label diagnostic projection; never mutates native config."""
    _string_metadata_map(value, "$.model")
    if "id2label" not in value or "label2id" not in value:
        _metadata_error("metadata_label_fields", "$.model")
    _checked_model_labels(value["id2label"], value["label2id"])
    projected = dict(value)
    projected["id2label"] = dict(
        encoding="integer-label-entries-v1", entries=[[key, label] for key, label in MODEL_LABELS]
    )
    return _normalize_owned(projected, "$.model", 0, [0, 0])


def decode_model_label_entries(value):
    """Inverse of the diagnostic field only; this is not a native restore API."""
    path = "$.model.id2label"
    _string_metadata_map(value, path)
    if (
        set(value) != {"encoding", "entries"}
        or type(value["encoding"]) is not str
        or value["encoding"] != "integer-label-entries-v1"
    ):
        _metadata_error("metadata_label_encoding", path)
    entries = value["entries"]
    if type(entries) is not list or len(entries) != 2:
        _metadata_error("metadata_label_entries", path)
    result = {}
    for index, (expected_key, expected_label) in enumerate(MODEL_LABELS):
        row = entries[index]
        if (
            type(row) is not list
            or len(row) != 2
            or type(row[0]) is not int
            or row[0] != expected_key
            or type(row[1]) is not str
            or row[1] != expected_label
        ):
            _metadata_error("metadata_label_entries", path + ".entries[" + format(index, "d") + "]")
        result[expected_key] = expected_label
    return result


def actual_config_observation(
    *,
    design_sha256,
    model,
    PEFT,
    GRPO,
    tokenizer,
    generation,
    sorted_parameter_names,
    source_sha256,
    native_runtime_versions,
    never_submitted_judge_spec,
):
    """Shared complete diagnostic factory. Inputs may contain only supported metadata."""
    return normalize(
        dict(
            protocol="t9cpu-c1-observed-profile-v2",
            accepted_1024_profile_qualified=False,
            design_sha256=design_sha256,
            model=model_config_observation(model),
            PEFT=PEFT,
            GRPO=GRPO,
            tokenizer=tokenizer,
            generation=generation,
            actual_optimizer_class="torch.optim.AdamW",
            actual_scheduler_class="torch.optim.lr_scheduler.StepLR",
            sorted_parameter_names=sorted_parameter_names,
            reference_mode="adapters-disabled-pristine-base",
            source_sha256=source_sha256,
            native_runtime_versions=native_runtime_versions,
            never_submitted_judge_spec=never_submitted_judge_spec,
        )
    )


def actual_config_observation_bytes(**components):
    owned = actual_config_observation(**components)
    try:
        return encode(owned)
    except (TypeError, ValueError, RecursionError) as exc:
        raise MetadataError("metadata_canonical_encoding@$") from exc


def check_keys(label, value, expected, diagnostics):
    require(type(value) is dict and len(value) <= 256, "native_record_bound")
    require(all(type(k) is str and len(k) <= 256 for k in value), "native_key_bound")
    diagnostics.append(label, expected_keys=sorted(expected), observed_keys=sorted(value))
    require(set(value) == set(expected), label)


class Diagnostics:
    def __init__(self):
        self.records = []
        self.bytes = 0

    def append(self, label, **fields):
        raw = encode(dict(label=label, **fields))
        require(
            len(raw) <= 4096 and len(self.records) < 64 and self.bytes + len(raw) <= 32768,
            "diagnostic_budget",
        )
        self.records.append(raw.decode("ascii"))
        self.bytes += len(raw)


class OwnedOutput:
    """Flat create-only bounded child files tied to the supervisor-owned directory."""

    def __init__(self, path, identity):
        require(
            type(identity) is tuple
            and len(identity) == 2
            and all(type(x) is int and x >= 0 for x in identity),
            "output_identity",
        )
        self.path = path
        self.identity = identity
        self.fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            require(
                (os.fstat(self.fd).st_dev, os.fstat(self.fd).st_ino) == identity,
                "output_identity_changed",
            )
        except BaseException:
            os.close(self.fd)
            raise
        self.started = time.monotonic()
        self.written = 0
        self.files = {}
        self.closed = False

    def check(self):
        require(not self.closed, "output_closed")
        info = self.path.lstat()
        require(
            stat.S_ISDIR(info.st_mode) and (info.st_dev, info.st_ino) == self.identity,
            "output_identity_changed",
        )
        require(time.monotonic() - self.started < 180, "child_wall_limit")

    def save(self, name, raw):
        self.check()
        require(
            type(name) is str
            and 0 < len(name) <= 160
            and name not in (".", "..")
            and "/" not in name
            and "\\" not in name,
            "flat_artifact_name",
        )
        require(type(raw) is bytes and 0 < len(raw) <= 2 * 1024 * 1024, "child_file_limit")
        require(
            self.written + len(raw) <= 16 * 1024 * 1024 - 1024 * 1024 - 65536 - 65536,
            "child_byte_limit",
        )
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW
        with os.fdopen(os.open(name, flags, 0o600, dir_fd=self.fd), "wb") as handle:
            handle.write(raw)
            handle.flush()
            os.fsync(handle.fileno())
        os.fsync(self.fd)
        self.written += len(raw)
        ref = {"bytes": len(raw), "sha256": digest(raw)}
        self.files[name] = ref
        return dict(ref)

    def json(self, name, value):
        return self.save(name, encode(value))

    def close(self):
        if not self.closed:
            os.close(self.fd)
            self.closed = True


def _validate_pins(pins):
    require(type(pins) is dict and 1 <= len(pins) <= 256, "input_pin_count")
    for name, expected in pins.items():
        require(
            type(name) is str
            and 0 < len(name) <= 512
            and not Path(name).is_absolute()
            and ".." not in Path(name).parts,
            "relative_pin_path",
        )
        require(
            type(expected) is str
            and len(expected) == 64
            and all(ch in "0123456789abcdef" for ch in expected),
            "pin_sha256",
        )


def _merge_pins(*maps):
    """Unify reviewed expectations without replacing any contradictory claim."""
    merged = {}
    for pins in maps:
        _validate_pins(pins)
        for name, expected in pins.items():
            require(name not in merged or merged[name] == expected, "conflicting_pin:" + name)
            merged[name] = expected
    require(len(merged) <= 256, "merged_pin_count")
    return merged


def _pin_files(pins):
    _validate_pins(pins)
    for name, expected in pins.items():
        require(digest((WORKSPACE / name).read_bytes()) == expected, "input_pin_mismatch:" + name)


def launch_preflight():
    """Metadata/hash-only gate shared with supervisor; never constructs a native object."""
    require(__debug__ and not sys.flags.optimize, "nonoptimized_python_required")
    require(Path.cwd() == WORKSPACE, "workspace_binding")
    require(Path(sys.prefix) == ENVIRONMENT, "runtime_prefix")
    require(sys.flags.isolated == 1 and sys.dont_write_bytecode, "isolated_no_bytecode")
    require(all(os.environ.get(k) == v for k, v in CPU_ENV.items()), "CPU_offline_environment")
    require(
        not any(
            k in os.environ for k in ("PYTHONPATH", "PYTHONHOME", "HF_TOKEN", "OPENAI_API_KEY")
        ),
        "unsanitized_environment",
    )
    gate, gate_raw = read_record(EXECUTION_APPROVAL)
    fields = {
        "schema_version",
        "decision",
        "source_sha256",
        "input_sha256",
        "output",
        "attempts",
        "wall_seconds",
        "aggregate_bytes",
        "log_bytes",
        "failure_reserve_bytes",
    }
    require(
        set(gate) == fields and type(gate["schema_version"]) is int and gate["schema_version"] == 1,
        "execution_gate_schema",
    )
    require(
        gate["decision"] == "approve_one_C1_CPU_native_trainer_original", "execution_gate_decision"
    )
    for key, exact in (
        ("attempts", 1),
        ("wall_seconds", 180),
        ("aggregate_bytes", 16 * 1024 * 1024),
        ("log_bytes", 1024 * 1024),
        ("failure_reserve_bytes", 65536),
    ):
        require(type(gate[key]) is int and gate[key] == exact, "execution_gate_limits")
    require(
        type(gate["source_sha256"]) is dict and type(gate["input_sha256"]) is dict,
        "execution_pin_objects",
    )
    require(
        gate["output"] == str(OUTPUT) and set(gate["source_sha256"]) == set(SOURCE_FILES),
        "execution_gate_scope",
    )
    _pin_files(gate["source_sha256"])
    _pin_files(gate["input_sha256"])
    # These accepted validators are not reused to qualify the expanded C1 profile;
    # their actual sources/tests must nevertheless remain frozen prerequisites.
    accepted_pins = []
    for stage in ("s0", "s1a", "s1b", "s1c", "s1d"):
        name = f"results/reviews/t9_cpu_{stage}_acceptance.json"
        receipt, raw = read_record(WORKSPACE / name)
        require(gate["input_sha256"].get(name) == digest(raw), "accepted_receipt_pin")
        pins = receipt.get("source_and_test_sha256", receipt.get("source_sha256"))
        require(
            type(pins) is dict and all(gate["input_sha256"].get(k) == v for k, v in pins.items()),
            "accepted_source_prerequisite_pins",
        )
        _pin_files(pins)
        accepted_pins.extend((pins, {name: digest(raw)}))
    design, design_raw = read_record(DESIGN)
    implementation, _ = read_record(IMPLEMENTATION_APPROVAL)
    amendment, amendment_raw = read_record(AMENDMENT)
    review, review_raw = read_record(MIN_LENGTH_REVIEW)
    require(
        amendment["decision"] == "approve_C1_source_v4_observer_amendment_only"
        and amendment["native_execution_authorized"] is False,
        "source_amendment",
    )
    require(
        review["blockers"] == [] and review["reviewed_design_sha256"] == digest(design_raw),
        "reviewed_v4_design",
    )
    _pin_files(amendment["input_sha256"])
    _pin_files(amendment["additional_runtime_pin"])
    v5_path = WORKSPACE / "results/reviews/t9_cpu_c1_implementation_amendment_v5.json"
    v5, v5_raw = read_record(v5_path)
    require(
        v5["decision"] == "approve_C1_source_only_three_targeted_corrections"
        and v5["native_execution_authorized"] is False,
        "v5_source_amendment",
    )
    protocol_path = (
        WORKSPACE
        / "artifacts/t9-cpu-recovery/c1-worker-implementation/source-publication-protocol-v2.json"
    )
    protocol_sha = "8f09405a92747de4868c6612ef872112b7976dc302e2d8d7efb8578abf5f11c3"
    require(digest(protocol_path.read_bytes()) == protocol_sha, "publication_protocol_pin")
    required_evidence_path = (
        WORKSPACE
        / "artifacts/t9-cpu-recovery/c1-worker-implementation"
        / "source-publication-required-evidence-v1.json"
    )
    required_evidence_sha = "3cba93336408c8dd962a57d175c094e33c1fa75a420d4dec44cf0bc29219bdf5"
    require(
        digest(required_evidence_path.read_bytes()) == required_evidence_sha,
        "required_evidence_pin",
    )
    revision_path = WORKSPACE / "results/reviews/t9_cpu_c1_constructor_revision_approval_v1.json"
    revision, revision_raw = read_record(revision_path)
    require(
        revision["decision"] == "source_only_constructor_correction_no_native_execution"
        and revision["native_execution_authorized"] is False,
        "constructor_revision_approval",
    )
    serializer_path = WORKSPACE / "results/reviews/t9_cpu_c1_serializer_revision_approval_v1.json"
    serializer, serializer_raw = read_record(serializer_path)
    require(
        serializer["decision"] == "approve_C1_serializer_observation_revision_source_only"
        and serializer["native_execution_authorized"] is False,
        "serializer_source_revision",
    )
    serializer_protocol_path = (
        WORKSPACE
        / "artifacts/t9-cpu-recovery/c1-worker-implementation"
        / "observation-serializer-protocol-v2.json"
    )
    serializer_protocol_sha = "f4a54ba08cba10ea0e2d21bfab2b0542053a23f6eec2c37b1a072425b969a585"
    require(
        digest(serializer_protocol_path.read_bytes()) == serializer_protocol_sha,
        "serializer_protocol_pin",
    )
    required = _merge_pins(
        serializer["evidence_sha256"],
        {
            str(serializer_path.relative_to(WORKSPACE)): digest(serializer_raw),
            str(serializer_protocol_path.relative_to(WORKSPACE)): serializer_protocol_sha,
        },
        revision["input_sha256"],
        {str(revision_path.relative_to(WORKSPACE)): digest(revision_raw)},
        {str(required_evidence_path.relative_to(WORKSPACE)): required_evidence_sha},
        v5["input_sha256"],
        {
            str(v5_path.relative_to(WORKSPACE)): digest(v5_raw),
            str(protocol_path.relative_to(WORKSPACE)): protocol_sha,
        },
        design["inputs_sha256"],
        implementation["inputs_sha256"],
        amendment["input_sha256"],
        review["reviewed_sha256"],
        design["pinned_runtime_source_sha256"],
        amendment["additional_runtime_pin"],
        *accepted_pins,
        {
            str(AMENDMENT.relative_to(WORKSPACE)): digest(amendment_raw),
            str(MIN_LENGTH_REVIEW.relative_to(WORKSPACE)): digest(review_raw),
            str(DESIGN.relative_to(WORKSPACE)): digest(design_raw),
            str(IMPLEMENTATION_APPROVAL.relative_to(WORKSPACE)): digest(
                IMPLEMENTATION_APPROVAL.read_bytes()
            ),
            str(CORE_HANDOFF.relative_to(WORKSPACE)): CORE_HANDOFF_SHA256,
        },
    )
    _merge_pins(required, gate["input_sha256"], gate["source_sha256"])
    require(set(required) <= set(gate["input_sha256"]), "missing_accepted_input_pin")
    require(all(gate["input_sha256"][k] == v for k, v in required.items()), "review_pin_binding")
    _pin_files(design["inputs_sha256"])
    _pin_files(implementation["inputs_sha256"])
    require(
        implementation["decision"] == "approve_C1_source_implementation_only"
        and implementation["native_execution_authorized"] is False,
        "source_approval_binding",
    )
    prepared, _ = read_record(WORKSPACE / "results/reviews/t9_cpu_environment_preparation.json")
    require(
        prepared["environment"] == str(ENVIRONMENT) and prepared["installed_core_modules"] == 58,
        "prepared_environment_binding",
    )
    versions = {
        name: importlib.metadata.version(name) for name in prepared["distribution_versions"]
    }
    require(versions == prepared["distribution_versions"], "runtime_distribution_versions")
    site = ENVIRONMENT / "lib/python3.13/site-packages"
    for name, expected in design["pinned_runtime_source_sha256"].items():
        path = WORKSPACE / name
        require(
            site in path.parents and digest(path.read_bytes()) == expected, "runtime_source_pin"
        )
    core, core_raw = read_record(CORE_HANDOFF)
    _merge_pins(required, {str(CORE_HANDOFF.relative_to(WORKSPACE)): digest(core_raw)})
    require(digest(core_raw) == CORE_HANDOFF_SHA256, "accepted_core_handoff_pin")
    require(
        gate["input_sha256"].get(str(CORE_HANDOFF.relative_to(WORKSPACE))) == CORE_HANDOFF_SHA256,
        "missing_core_handoff_pin",
    )
    require(len(core["all_packaged_source_sha256"]) == 58, "accepted_core_source_count")
    actual = [p for package in ("cmt_rl", "cmt_verifier") for p in (site / package).rglob("*.py")]
    require(len(actual) == 58, "installed_core_source_count")
    for path in actual:
        require(
            digest(path.read_bytes())
            == core["all_packaged_source_sha256"]["src/" + str(path.relative_to(site))],
            "installed_core_source_pin",
        )
    contract_preflight = preflight_mock_reward_contracts(core["all_packaged_source_sha256"])
    require("torch" not in sys.modules and "numpy" not in sys.modules, "native_import_before_gate")
    return {
        "gate": gate,
        "gate_sha256": digest(gate_raw),
        "design": design,
        "design_sha256": digest(design_raw),
        "versions": versions,
        "core_source_sha256": core["all_packaged_source_sha256"],
        "contract_preflight": contract_preflight,
    }


def mock_reward_constructor_packet():
    """Fresh import-safe sole source of the unused mock spec/policy metadata."""
    unused = b"c1-unused-judge-no-submissions"
    return dict(
        spec_options=dict(
            transport_kind="mock",
            defaults_resolved=True,
            endpoint="mock://c1-never-submitted",
            model_name="c1-unused-metadata",
            model_digest=digest(unused),
            quantization="not-executed",
            runtime_name="not-executed",
            runtime_version="1",
            runtime_artifact_digest=digest(unused),
            native_template_version="not-executed-v1",
            native_template_utf8=unused,
            native_template_digest=digest(unused),
            options={},
            parameters={"stream": False},
        ),
        retry_options=dict(max_attempts=1),
        policy_options=dict(total_update_submissions=0, cache_namespace="c1-unused-cache"),
    )


def make_mock_reward_contracts():
    """Metadata only; no DB, transport, format worker or native initialization."""
    from cmt_rl.judge_cache_contracts import RetryPolicy
    from cmt_rl.judge_contracts import FrozenJudgeSpec
    from cmt_rl.reward_ledger_contracts import RewardPolicy

    packet = mock_reward_constructor_packet()
    spec = FrozenJudgeSpec.from_options(**packet["spec_options"])
    policy = RewardPolicy(
        spec=spec, retry_policy=RetryPolicy(**packet["retry_options"]), **packet["policy_options"]
    )
    return spec, policy


def preflight_mock_reward_contracts(core_pins):
    """Actual installed contract construction with pinned origins and native traps."""
    import importlib.abc

    forbidden = {
        "torch",
        "numpy",
        "transformers",
        "trl",
        "peft",
        "datasets",
        "safetensors",
        "tokenizers",
    }
    require(
        not any(name.split(".")[0] in forbidden for name in sys.modules),
        "native_import_before_contract_preflight",
    )
    site = ENVIRONMENT / "lib/python3.13/site-packages"

    def verify_origins():
        observed = {}
        for name, module in tuple(sys.modules.items()):
            if name.split(".")[0] in ("cmt_rl", "cmt_verifier"):
                path = Path(module.__file__).resolve()
                require(site in path.parents, "contract_installed_origin")
                key = "src/" + str(path.relative_to(site))
                actual = digest(path.read_bytes())
                require(core_pins.get(key) == actual, "contract_imported_source_pin")
                observed[key] = actual
        return observed

    class NoNative(importlib.abc.MetaPathFinder):
        def find_spec(self, fullname, path=None, target=None):
            if fullname.split(".")[0] in forbidden:
                raise MetadataError("native_import_in_contract_preflight:" + fullname)
            return None

    verify_origins()
    trap = NoNative()
    sys.meta_path.insert(0, trap)
    try:
        spec, policy = make_mock_reward_contracts()
        imported = verify_origins()
        require(
            type(spec.parameters_json) is bytes
            and type(spec.options_json) is bytes
            and spec.parameters_json == b'{"stream":false}'
            and spec.options_json == b"{}",
            "exact_mock_parameter_bytes",
        )
        require(
            policy.total_update_submissions == 0 and type(policy.total_update_submissions) is int,
            "zero_mock_submission_budget",
        )
        require(
            not any(name.split(".")[0] in forbidden for name in sys.modules),
            "native_import_in_contract_preflight",
        )
        return dict(
            protocol="t9cpu-c1-mock-contract-preflight-v1",
            parameters_json=spec.parameters_json.decode("ascii"),
            options_json=spec.options_json.decode("ascii"),
            total_update_submissions=policy.total_update_submissions,
            spec_sha256=digest(spec.model_dump_json().encode()),
            policy_sha256=digest(policy.model_dump_json().encode()),
            imported_source_sha256=imported,
            native_imports=False,
        )
    finally:
        sys.meta_path.remove(trap)


def network_guard(event, args):
    if event in ("socket.connect", "socket.getaddrinfo", "socket.bind"):
        raise MetadataError("network_prohibited")


def main() -> None:
    sys.addaudithook(network_guard)
    # Execution approval is deliberately absent until independent source review.
    context = launch_preflight()
    _native_main(context)


def native_entry_preflight(context):
    """Child reservation/identity checks before any native module import."""
    require(
        os.environ.get("C1_APPROVAL_SHA256") == context["gate_sha256"],
        "supervisor_approval_binding",
    )
    text = os.environ.get("C1_OUTPUT_IDENTITY", "")
    parts = text.split(":")
    require(
        len(parts) == 2 and all(p.isdecimal() and len(p) <= 24 for p in parts),
        "supervisor_output_identity",
    )
    identity = tuple(int(x) for x in parts)
    require(
        os.environ.get("C1_SUPERVISOR_PID", "").isdecimal()
        and int(os.environ["C1_SUPERVISOR_PID"]) == os.getppid(),
        "supervisor_parent",
    )
    writer = OwnedOutput(OUTPUT, identity)
    try:
        names = set(os.listdir(writer.fd))
        require(
            names <= {"attempt.reserved", "child.log", "invocation.json"}
            and "attempt.reserved" in names,
            "fresh_owned_attempt",
        )
        flags = os.O_RDONLY | os.O_NOFOLLOW
        with os.fdopen(os.open("attempt.reserved", flags, dir_fd=writer.fd), "rb") as handle:
            require(handle.read(64) == b"one-original\n", "one_original_reservation")
        return writer
    except BaseException:
        writer.close()
        raise


def same_tensor_bits(torch, left, right):
    if (
        left.dtype != right.dtype
        or left.shape != right.shape
        or left.device.type != right.device.type
    ):
        return False
    a = left.detach().contiguous().reshape(-1).view(torch.uint8)
    b = right.detach().contiguous().reshape(-1).view(torch.uint8)
    return torch.equal(a, b)


def _tensor_semantic(raw):
    """C0 semantic byte projection only, not a C1 S1a/profile qualification."""
    require(type(raw) is bytes and len(raw) >= 8, "native_tensor_framing")
    width = int.from_bytes(raw[:8], "little")
    require(2 <= width <= 65536 and 8 + width <= len(raw), "native_tensor_header")
    header = json.loads(raw[8 : 8 + width], object_pairs_hook=_unique)
    require(
        type(header) is dict and len(header) <= 64 and "__metadata__" not in header,
        "native_tensor_keyset",
    )
    payload = raw[8 + width :]
    records = []
    for name in sorted(header):
        entry = header[name]
        require(set(entry) == {"dtype", "shape", "data_offsets"}, "native_tensor_descriptor")
        start, end = entry["data_offsets"]
        require(
            type(start) is int and type(end) is int and 0 <= start <= end <= len(payload),
            "native_tensor_offsets",
        )
        records.append(
            dict(
                name=name,
                dtype=entry["dtype"],
                shape=entry["shape"],
                data_sha256=digest(payload[start:end]),
            )
        )
    return digest(b"t9cpu-tensor-semantic-v1\0" + encode(records))


def observe_sampler_handles(loader, repeat_class, torch):
    """Inspect only existing on_train_begin handles. Never construct/iterate a sampler."""
    require(loader is not None, "missing_native_dataloader_handle")
    todo = [(loader, 0)]
    seen = set()
    handles = []
    repeats = []
    metadata = []
    while todo:
        value, depth = todo.pop(0)
        if id(value) in seen:
            continue
        require(depth <= 5 and len(seen) < 12, "native_loader_chain_bound")
        seen.add(id(value))
        handles.append(value)
        info = dict(type=type(value).__module__ + "." + type(value).__name__)
        if isinstance(value, repeat_class):
            require(
                value.shuffle is False
                and value.seed == 20261201
                and not hasattr(value, "generator")
                and value.mini_repeat_count == 4
                and value.batch_size == value.repeat_count == value.num_samples == 1,
                "native_repeat_sampler_profile",
            )
            repeats.append(value)
            info.update(
                shuffle=False,
                configured_seed=20261201,
                seed_used_for_shuffle=False,
                generator_present=False,
                sampler_rng_state=None,
            )
        elif hasattr(value, "generator"):
            generator = value.generator
            require(
                generator is None or type(generator) is torch.Generator,
                "native_loader_generator_type",
            )
            info["generator_present"] = generator is not None
            if generator is not None:
                info["generator_device"] = str(generator.device)
                require(generator.device.type == "cpu", "native_loader_generator_device")
        metadata.append(info)
        for attribute in ("base_dataloader", "dataloader", "batch_sampler", "sampler"):
            child = getattr(value, attribute, None)
            if child is not None and child is not value:
                todo.append((child, depth + 1))
    require(len({id(v) for v in repeats}) == 1, "native_repeat_sampler_not_observed")
    return tuple(handles), metadata


def _native_main(context):
    writer = native_entry_preflight(context)
    diagnostics = Diagnostics()
    try:
        with ExitStack() as cleanup:
            _native_work(context, writer, diagnostics, cleanup)
    except BaseException as exc:
        # Preserve bounded metadata only. Never catch Pending and continue training.
        try:
            writer.json(
                "failure.json",
                dict(
                    status="failed_original_preserved",
                    error_type=type(exc).__name__,
                    error_message=str(exc)[-4096:],
                    diagnostics=tuple(diagnostics.records),
                    observed_files=tuple(sorted(writer.files)),
                    recoverable=False,
                    committed_graph=False,
                ),
            )
        except (OSError, MetadataError):
            pass  # Supervisor's independently reserved outcome remains authoritative.
        raise
    finally:
        writer.close()


def _native_work(context, writer, diagnostics, cleanup):
    # All native imports are below BOTH explicit execution and child reservation gates.
    import random

    import numpy as np
    import peft
    import safetensors
    import tokenizers
    import torch
    import transformers
    import trl
    from datasets import Dataset
    from peft import LoraConfig, get_peft_model
    from safetensors.torch import save as native_save
    from tokenizers import Regex, Tokenizer, decoders, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast, Qwen3Config, Qwen3ForCausalLM, TrainerCallback
    from transformers.generation import configuration_utils as generation_config_module
    from transformers.generation import logits_process as logits_module
    from transformers.generation import utils as generation_utils_module
    from transformers.generation.logits_process import LogitsProcessorList, MinLengthLogitsProcessor
    from transformers.generation.stopping_criteria import EosTokenCriteria, MaxLengthCriteria
    from trl import GRPOConfig, GRPOTrainer
    from trl.trainer.utils import RepeatSampler

    import cmt_rl
    import cmt_verifier
    from cmt_rl.public_tasks import load_public_tasks
    from cmt_rl.reward_ledger import RewardLedger
    from cmt_rl.reward_ledger_contracts import (
        ArtifactRef,
        BatchPrimitive,
        CacheLocation,
        CompleteRewardVector,
        DataProvenance,
        IdentityWithoutBatch,
        ParentLineage,
        UpdateHeader,
        UpdateLimits,
        build_snapshot,
    )
    from cmt_verifier.format_contracts import FormatRequest

    require(torch.version.cuda is None and not torch.cuda.is_initialized(), "CPU_torch_build")
    site = ENVIRONMENT / "lib/python3.13/site-packages"
    for module, path in (
        (generation_config_module, "transformers/generation/configuration_utils.py"),
        (generation_utils_module, "transformers/generation/utils.py"),
        (logits_module, "transformers/generation/logits_process.py"),
    ):
        actual = Path(module.__file__).resolve()
        require(actual == site / path, "imported_generation_origin")
        expected = context["design"]["pinned_runtime_source_sha256"].get(
            str(actual.relative_to(WORKSPACE))
        )
        if path.endswith("logits_process.py"):
            expected = "6481506629ff6f021157e893fc64c4e7b5b06a72072771809d679387cb54a4b1"
        require(
            expected is not None and digest(actual.read_bytes()) == expected,
            "imported_generation_pin",
        )
    for package in (cmt_rl, cmt_verifier):
        require(
            Path(package.__file__).resolve().parent == site / package.__name__,
            "installed_core_origin",
        )
    for module in (torch, np, transformers, trl, peft, tokenizers, safetensors):
        require(site in Path(module.__file__).resolve().parents, "native_module_origin")
    require(str(WORKSPACE / "src") not in sys.path, "editable_source_shadow")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.set_default_dtype(torch.float32)
    torch.use_deterministic_algorithms(True)
    require(torch.get_num_threads() == torch.get_num_interop_threads() == 1, "CPU_threads")
    for name, module in (
        ("torch", torch),
        ("numpy", np),
        ("transformers", transformers),
        ("trl", trl),
        ("peft", peft),
        ("tokenizers", tokenizers),
        ("safetensors", safetensors),
    ):
        require(
            str(module.__version__) == context["versions"][name], "loaded_runtime_version:" + name
        )
    design = context["design"]
    writer.json(
        "execution-pins.json",
        dict(
            gate_sha256=context["gate_sha256"],
            design_sha256=context["design_sha256"],
            versions=context["versions"],
            source_sha256=context["gate"]["source_sha256"],
            inputs_sha256=context["gate"]["input_sha256"],
            Python_hash_randomization_observed=sys.flags.hash_randomization,
            PYTHONHASHSEED_honored_claim=False,
            native_seed_sites=2,
            torch_cuda_initialized=False,
        ),
    )

    public = design["public_task"]
    root = WORKSPACE / public["root"]

    def data_guard(event, args):
        if event != "open" or not args or type(args[0]) not in (str, bytes):
            return
        name = os.fsdecode(args[0])
        path = Path(name)
        if not path.is_absolute():
            path = WORKSPACE / path
        if path.parent == root:
            require(
                path.name
                in (
                    "content_manifest.json",
                    "COMPLETE.json",
                    "execution.json",
                    "public_train.jsonl",
                ),
                "private_or_unselected_data_access",
            )
        require(
            not str(path).startswith(str(WORKSPACE / "artifacts/t6b/production")),
            "production_data_access",
        )

    sys.addaudithook(data_guard)
    selected = load_public_tasks(
        root,
        expected_content_sha256=public["expected_content_sha256"],
        partition="train",
        role=None,
        expected_purpose="software_validation",
    )
    matches = [t for t in selected if t.example_id == public["fixed_example_id"]]
    require(len(matches) == 1, "fixed_public_task_missing")
    task = matches[0]
    expected_prompt_ids = validate_prompt(task.prompt)
    require(
        task.prompt == public["prompt_ascii"] and len(expected_prompt_ids) == 1618,
        "unchanged_public_conditioning",
    )
    writer.save("public-task.json", task.model_dump_json().encode())

    vocab = {"<pad>": 0, "<eos>": 1, "<unk>": 2}
    vocab.update({c: i + 3 for i, c in enumerate(ALPHABET)})
    backend = Tokenizer(models.WordLevel(vocab=vocab, unk_token="<unk>"))
    backend.pre_tokenizer = pre_tokenizers.Split(Regex(r"[\s\S]"), behavior="isolated")
    backend.decoder = decoders.Fuse()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend,
        **design["tokenizer_constructor"]["PreTrainedTokenizerFast_kwargs"],
    )
    require(
        tokenizer.get_vocab() == vocab and len(tokenizer) == tokenizer.vocab_size == 101,
        "tokenizer_vocabulary",
    )
    require(
        tokenizer.model_input_names == ["input_ids", "attention_mask"]
        and tokenizer.clean_up_tokenization_spaces is False,
        "tokenizer_output_profile",
    )
    encoded = tokenizer(task.prompt, add_special_tokens=False, truncation=False)
    require(
        set(encoded) == {"input_ids", "attention_mask"}
        and tuple(encoded["input_ids"]) == expected_prompt_ids
        and encoded["attention_mask"] == [1] * 1618,
        "native_full_prompt_encoding",
    )
    require(
        tokenizer.decode(
            encoded["input_ids"], skip_special_tokens=True, clean_up_tokenization_spaces=False
        )
        == task.prompt,
        "input_roundtrip",
    )
    writer.save("tokenizer.json", backend.to_str().encode("utf-8"))
    writer.json("tokenizer-spec.json", design["tokenizer_constructor"])

    # Initial-model seed only. BOTH framework constructor training resets remain unchanged.
    random.seed(20261130)
    np.random.seed(20261130)
    torch.manual_seed(20261130)
    model_options = dict(
        vocab_size=101,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        hidden_act="silu",
        max_position_embeddings=4096,
        initializer_range=0.02,
        rms_norm_eps=1e-6,
        use_cache=True,
        tie_word_embeddings=True,
        rope_theta=10000.0,
        rope_scaling=None,
        attention_bias=False,
        use_sliding_window=False,
        sliding_window=4096,
        max_window_layers=28,
        layer_types=["full_attention"],
        attention_dropout=0.0,
        pad_token_id=0,
        eos_token_id=1,
        bos_token_id=None,
    )
    model_config = Qwen3Config(**model_options)
    model_config._attn_implementation = "eager"
    base = Qwen3ForCausalLM(model_config).to(device="cpu", dtype=torch.float32)
    model = get_peft_model(
        base,
        LoraConfig(
            r=2,
            lora_alpha=4,
            lora_dropout=0.0,
            bias="none",
            target_modules=["q_proj", "v_proj"],
            task_type="CAUSAL_LM",
            init_lora_weights=True,
            use_rslora=False,
            use_dora=False,
            lora_bias=False,
            modules_to_save=None,
        ),
    )
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if "lora_B" in name:
                parameter.fill_(0.15)
    trainable = tuple(sorted((n, p) for n, p in model.named_parameters() if p.requires_grad))
    expected_shapes = {
        "base_model.model.model.layers.0.self_attn.q_proj.lora_A.default.weight": (2, 32),
        "base_model.model.model.layers.0.self_attn.q_proj.lora_B.default.weight": (32, 2),
        "base_model.model.model.layers.0.self_attn.v_proj.lora_A.default.weight": (2, 32),
        "base_model.model.model.layers.0.self_attn.v_proj.lora_B.default.weight": (16, 2),
    }
    require(
        [(n, tuple(p.shape)) for n, p in trainable] == sorted(expected_shapes.items()),
        "four_sorted_adapters",
    )
    require(
        all(p.device.type == "cpu" and p.dtype == torch.float32 for p in model.parameters()),
        "native_model_CPU_float32",
    )
    frozen = tuple(
        (n, p, p.detach().clone()) for n, p in model.named_parameters() if not p.requires_grad
    )
    initial_adapters = tuple((n, p.detach().clone()) for n, p in trainable)
    optimizer = torch.optim.AdamW(
        [p for _, p in trainable],
        lr=0.003,
        betas=(0.9, 0.999),
        eps=1e-8,
        weight_decay=0.0,
        amsgrad=False,
        foreach=False,
        fused=False,
        maximize=False,
        capturable=False,
        differentiable=False,
    )
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1, gamma=0.8, last_epoch=-1)
    judge_spec, policy = make_mock_reward_contracts()
    cache_path = OUTPUT / "forbidden-judge-cache.sqlite"
    require(not cache_path.exists(), "unexpected_judge_cache")
    ledger = cleanup.enter_context(
        closing(
            RewardLedger.create(
                OUTPUT / "g4-ledger.sqlite",
                CacheLocation(namespace="c1-unused-cache", path=cache_path),
            )
        )
    )
    args_options = dict(design["fixed_training"]["GRPOConfig_constructor_proposal"])
    args_options.update(
        output_dir=str(OUTPUT / "trainer-internal"), logging_dir=str(OUTPUT / "trainer-logs")
    )
    args = GRPOConfig(**args_options)
    require(
        args.generation_batch_size == 4
        and args.steps_per_generation == 1
        and args.max_steps == 2
        and not args.auto_find_batch_size,
        "native_two_step_cadence",
    )
    events = []

    def event(name, **values):
        require(len(events) < 96, "observer_event_bound")
        events.append(dict(event=name, **values))

    def cloned(mapping):
        return {name: t.detach().clone().contiguous() for name, t in mapping.items()}

    def export_base():
        result = {}
        for name, value in base.state_dict().items():
            if "lora_" in name:
                continue
            result[name.replace(".base_layer", "")] = value
        require(len(result) == 14, "C0_base_names")
        return cloned(result)

    def tensor_file(name, mapping):
        raw = native_save(cloned(mapping))
        ref = writer.save(name, raw)
        return ref, _tensor_semantic(raw)

    base_raw = native_save(export_base())
    base_semantic = _tensor_semantic(base_raw)
    require(
        base_semantic == "38a022759a30f7f3ce76ebf42b833763e3ffe13ff5a771859f1fe54d3386f6ea",
        "C0_pristine_base",
    )
    writer.save("pristine-base.safetensors", base_raw)

    class Observations:
        def __init__(self):
            self.trainer = None
            self.loader_handles = ()
            self.loader_metadata = None
            self.point_index = 0
            self.rollouts = []
            self.batch = None
            self.parent = None
            self.native_packet = None
            self.pre_optimizer_calls = 0
            self.optimizer_calls = 0
            self.step_end_calls = 0
            self.train_end_calls = 0
            self.config_sha = None
            self.ready_vectors = []

        def rng(self):
            py = random.getstate()
            nr = np.random.get_state()
            tr = torch.get_rng_state()
            require(type(py) is tuple and len(py[1]) == 625 and py[0] == 3, "native_python_rng")
            require(
                nr[0] == "MT19937" and nr[1].dtype == np.uint32 and nr[1].shape == (624,),
                "native_numpy_rng",
            )
            require(tr.dtype == torch.uint8 and tr.device.type == "cpu", "native_Torch_rng")
            loaders = []
            for handle in self.loader_handles:
                generator = getattr(handle, "generator", None)
                if generator is not None:
                    require(
                        type(generator) is torch.Generator and generator.device.type == "cpu",
                        "observed_loader_generator",
                    )
                    state = generator.get_state()
                    require(
                        state.dtype == torch.uint8 and state.device.type == "cpu",
                        "loader_rng_dtype",
                    )
                    loaders.append(
                        dict(
                            type=type(handle).__module__ + "." + type(handle).__name__,
                            state_u8=state.tolist(),
                        )
                    )
            return dict(
                protocol="t9cpu-c1-observed-rng-v1",
                python=dict(
                    version=py[0],
                    mt_state=list(py[1]),
                    gauss_hex_or_null=None if py[2] is None else py[2].hex(),
                ),
                numpy=dict(
                    algorithm=nr[0],
                    keys=nr[1].tolist(),
                    position=nr[2],
                    has_gauss=nr[3],
                    cached_gauss_hex=nr[4].hex(),
                ),
                torch_cpu=dict(dtype="uint8", state_u8=tr.tolist()),
                native_repeat_sampler=dict(
                    observed=self.loader_metadata is not None,
                    shuffle=False,
                    generator_present=False,
                    rng_state=None,
                    configured_seed=20261201,
                    seed_unused_for_shuffle=True,
                ),
                observed_loader_generator_states=loaders,
            )

        def check_frozen(self):
            require(
                all(
                    not p.requires_grad and same_tensor_bits(torch, p, old) for _, p, old in frozen
                ),
                "frozen_base_changed",
            )
            require(
                all(
                    p.device.type == "cpu"
                    and p.dtype == torch.float32
                    and torch.isfinite(p).all().item()
                    for _, p in trainable
                ),
                "adapter_finite_CPU_float32",
            )

        def snapshot(self, label):
            self.check_frozen()
            trainer = self.trainer
            step = 0 if trainer is None else int(trainer.state.global_step)
            require(0 <= step <= 2 and self.point_index < 8, "observed_point_bound")
            prefix = f"point{self.point_index}-{label}"
            self.point_index += 1
            state = optimizer.state_dict()
            check_keys("optimizer_state_dict", state, {"state", "param_groups"}, diagnostics)
            require(
                len(state["param_groups"]) == 1 and len(optimizer.param_groups) == 1,
                "one_optimizer_group",
            )
            group = optimizer.param_groups[0]
            keys = {
                "params",
                "lr",
                "initial_lr",
                "betas",
                "eps",
                "weight_decay",
                "amsgrad",
                "foreach",
                "fused",
                "maximize",
                "capturable",
                "differentiable",
                "decoupled_weight_decay",
            }
            check_keys("optimizer_group", group, keys, diagnostics)
            require(
                len(group["params"]) == 4
                and all(a is b for a, (_, b) in zip(group["params"], trainable, strict=True)),
                "optimizer_parameter_order",
            )
            require(
                group["decoupled_weight_decay"] is True
                and all(
                    group[k] is False
                    for k in (
                        "amsgrad",
                        "foreach",
                        "fused",
                        "maximize",
                        "capturable",
                        "differentiable",
                    )
                ),
                "optimizer_flags",
            )
            lr = 0.003
            for _ in range(step):
                lr *= 0.8
            require(
                group["lr"].hex() == lr.hex()
                and group["initial_lr"] == 0.003
                and group["betas"] == (0.9, 0.999)
                and group["eps"] == 1e-8
                and group["weight_decay"] == 0.0,
                "native_optimizer_hyperparameters",
            )
            moments = {}
            require(
                set(state["state"]) == (set() if step == 0 else set(range(4))),
                "native_optimizer_state_ids",
            )
            for name, parameter in trainable:
                record = optimizer.state.get(parameter, {})
                check_keys(
                    "optimizer_parameter_state",
                    record,
                    set() if step == 0 else {"step", "exp_avg", "exp_avg_sq"},
                    diagnostics,
                )
                for key, tensor in record.items():
                    require(
                        type(tensor) is torch.Tensor
                        and tensor.device.type == "cpu"
                        and tensor.dtype == torch.float32,
                        "optimizer_tensor_dtype",
                    )
                    require(
                        tuple(tensor.shape) == (() if key == "step" else tuple(parameter.shape))
                        and torch.isfinite(tensor).all().item(),
                        "optimizer_tensor_shape_finite",
                    )
                    if key == "step":
                        require(tensor.item() == step, "actual_native_optimizer_steps")
                    if key == "exp_avg_sq":
                        require((tensor >= 0).all().item(), "negative_native_second_moment")
                    moments[key + "::" + name] = tensor
            sched = scheduler.state_dict()
            check_keys(
                "scheduler_state",
                sched,
                {
                    "step_size",
                    "gamma",
                    "base_lrs",
                    "last_epoch",
                    "_step_count",
                    "_is_initial",
                    "_get_lr_called_within_step",
                    "_last_lr",
                },
                diagnostics,
            )
            require(
                sched["last_epoch"] == step
                and sched["_step_count"] == step + 1
                and sched["gamma"] == 0.8
                and sched["step_size"] == 1
                and sched["_last_lr"] == [lr],
                "native_scheduler_steps",
            )
            base_ref, base_fp = tensor_file(prefix + "-base.safetensors", export_base())
            require(base_fp == base_semantic, "reference_base_changed")
            adapter_ref, adapter_fp = tensor_file(prefix + "-adapter.safetensors", dict(trainable))
            optimizer_ref, _ = tensor_file(prefix + "-optimizer.safetensors", moments)
            optimizer_json = writer.json(
                prefix + "-optimizer.json", normalize(state["param_groups"])
            )
            scheduler_ref = writer.json(prefix + "-scheduler.json", normalize(sched))
            rng_ref = writer.json(prefix + "-rng.json", self.rng())
            cursor = dict(
                global_step=step,
                private_step=0 if trainer is None else trainer._step,
                observed_rollout_calls=len(self.rollouts),
                num_input_tokens_seen=0 if trainer is None else trainer.state.num_input_tokens_seen,
                optimizer_steps=step,
                scheduler_steps=step,
                phase=label,
            )
            cursor_ref = writer.json(prefix + "-cursor.json", cursor)
            require(self.config_sha is not None, "actual_C1_config_not_saved")
            policy_sha = digest(
                b"t9cpu-policy-state-v1\0"
                + encode(
                    dict(
                        config_sha256=self.config_sha,
                        base_tensor_sha256=base_fp,
                        adapter_tensor_sha256=adapter_fp,
                    )
                )
            )
            manifest = dict(
                protocol="t9cpu-c1-observed-native-state-v1",
                phase=label,
                config_sha256=self.config_sha,
                policy_snapshot_sha256=policy_sha,
                base_semantic_sha256=base_fp,
                adapter_semantic_sha256=adapter_fp,
                files={
                    "base": base_ref,
                    "adapter": adapter_ref,
                    "optimizer_tensors": optimizer_ref,
                    "optimizer_metadata": optimizer_json,
                    "scheduler": scheduler_ref,
                    "rng": rng_ref,
                    "cursor": cursor_ref,
                },
                observed_counters=cursor,
                recoverable=False,
                committed_graph=False,
                accepted_1024_profile_qualified=False,
                runtime_replay_proven=False,
            )
            manifest_ref = writer.json(prefix + "-observation.json", manifest)
            event(
                "native_observation",
                phase=label,
                step=step,
                manifest_sha256=manifest_ref["sha256"],
                policy_sha256=policy_sha,
            )
            return dict(
                ref=manifest_ref, policy=policy_sha, base=base_fp, adapter=adapter_fp, step=step
            )

        def freeze_native_packet(self, packet, label):
            required = {
                "prompt_ids",
                "prompt_mask",
                "completion_ids",
                "completion_mask",
                "advantages",
                "num_items_in_batch",
                "ref_per_token_logps",
            }
            require(set(packet) == required, "native_scored_packet_keys")
            tensors = {}
            for key, value in packet.items():
                require(
                    type(value) is torch.Tensor and value.device.type == "cpu",
                    "native_packet_tensor",
                )
                if key in ("prompt_ids", "completion_ids"):
                    require(value.dtype == torch.int64, "native_packet_token_dtype")
                elif key in ("prompt_mask", "completion_mask", "num_items_in_batch"):
                    require(
                        value.dtype in (torch.int64, torch.int32, torch.bool),
                        "native_packet_integral_dtype",
                    )
                else:
                    require(
                        value.dtype == torch.float32 and torch.isfinite(value).all().item(),
                        "native_packet_finite_float32",
                    )
                tensors[key] = value.detach().clone().contiguous()
            require(
                tuple(tensors["advantages"].shape) == (4,)
                and (tensors["advantages"] == 0).all().item(),
                "constant_group_native_advantages",
            )
            width = tensors["completion_ids"].shape[1]
            require(
                tuple(tensors["prompt_ids"].shape)
                == tuple(tensors["prompt_mask"].shape)
                == (4, 1618)
                and tensors["prompt_ids"].tolist() == [list(expected_prompt_ids)] * 4
                and (tensors["prompt_mask"] == 1).all().item(),
                "native_packet_full_conditioning",
            )
            require(
                1 <= width <= 8
                and tuple(tensors["completion_mask"].shape) == (4, width)
                and tuple(tensors["ref_per_token_logps"].shape) == (4, width)
                and ((tensors["completion_mask"] == 0) | (tensors["completion_mask"] == 1))
                .all()
                .item()
                and tensors["num_items_in_batch"].numel() == 1
                and tensors["num_items_in_batch"].item() == tensors["completion_mask"].sum().item(),
                "native_packet_mask_and_active_count",
            )
            if label == "native-pre-shuffle":
                originals = self.batch["observations"]
                require(
                    tensors["completion_ids"].tolist()
                    == [list(o.rectangular_ids) for o in originals]
                    and tensors["completion_mask"].tolist()
                    == [list(o.completion_mask) for o in originals],
                    "native_scored_packet_original_binding",
                )
            raw = native_save(tensors)
            writer.save(f"update{self.parent['step'] + 1}-{label}.safetensors", raw)
            return tensors

    observation = Observations()

    class WarningRecorder(logging.Handler):
        def __init__(self):
            super().__init__(logging.WARNING)
            self.messages = []

        def emit(self, record):
            if record.name.startswith("transformers.generation"):
                require(len(self.messages) < 16, "generation_warning_count")
                self.messages.append(record.getMessage()[:1024])

    class ObserverTrainer(GRPOTrainer):
        def _generate_and_score_completions(self, inputs):
            require(
                type(inputs) is list
                and len(inputs) == 4
                and all(type(row) is dict and row.get("prompt") == task.prompt for row in inputs),
                "full_native_B4_inputs",
            )
            require(
                self.state.global_step in (0, 1) and self._step == self.state.global_step,
                "native_generation_cadence",
            )
            observation.parent = observation.snapshot(f"pre-rollout-u{self.state.global_step + 1}")
            event("native_scoring_begin", step=self.state.global_step)
            result = super()._generate_and_score_completions(inputs)
            require(
                observation.batch is not None and observation.batch["ready"],
                "no_native_packet_before_G4_ready",
            )
            observation.native_packet = observation.freeze_native_packet(
                result, "native-pre-shuffle"
            )
            native_clipped = self._metrics["train"]["completions/clipped_ratio"]
            require(len(native_clipped) > 0, "native_completion_metric_missing")
            writer.json(
                f"update{self.state.global_step + 1}-termination-metrics.json",
                dict(
                    observed_native_clipped_ratio_hex=float(native_clipped[-1]).hex(),
                    independent_actual_truncated=[
                        o.truncated for o in observation.batch["observations"]
                    ],
                    independent_termination=[
                        o.termination for o in observation.batch["observations"]
                    ],
                    native_metric_unchanged=True,
                ),
            )
            writer.json(
                f"update{self.state.global_step + 1}-post-native-score-rng.json", observation.rng()
            )
            return result

        def _generate_single_turn(self, prompts, images):
            require(
                images is None and type(prompts) is list and prompts == [task.prompt] * 4,
                "native_plain_prompt_group",
            )
            require(
                self.accelerator.unwrap_model(self.model_wrapped) is model,
                "generation_unwrap_target",
            )
            captured = {}
            native_generate = model.generate
            native_processors = base._get_logits_processor
            native_stopping = base._get_stopping_criteria
            native_process_call = MinLengthLogitsProcessor.__call__
            process_calls = []

            def process_call(processor, input_ids, scores):
                require(
                    processor is captured.get("processor")
                    and input_ids.device.type == "cpu"
                    and input_ids.dtype == torch.int64
                    and input_ids.shape[0] == 4
                    and input_ids.shape[-1] >= 1618,
                    "actual_native_processor_prefix",
                )
                require(
                    scores.device.type == "cpu"
                    and scores.dtype == torch.float32
                    and tuple(scores.shape) == (4, 101),
                    "native_processor_score_profile",
                )
                before = scores.detach().clone()
                result = native_process_call(processor, input_ids, scores)
                require(
                    result.device.type == "cpu"
                    and result.dtype == torch.float32
                    and tuple(result.shape) == tuple(before.shape),
                    "native_processor_output_profile",
                )
                require(len(process_calls) < 8, "native_processor_call_bound")
                score_name = (
                    f"update{self.state.global_step + 1}-native-score{len(process_calls)}"
                    ".safetensors"
                )
                score_ref = writer.save(
                    score_name,
                    native_save(cloned(dict(before=before, after=result))),
                )
                unchanged = same_tensor_bits(torch, before, result) and same_tensor_bits(
                    torch, before, scores
                )
                require(unchanged, "native_min_length_processor_not_inert")
                process_calls.append(
                    dict(
                        input_width=int(input_ids.shape[-1]),
                        score_dtype="float32",
                        score_shape=list(scores.shape),
                        bitwise_unchanged=True,
                        score_ref=score_ref,
                    )
                )
                return result

            def processors(this, *pos, **kwargs):
                result = native_processors(*pos, **kwargs)
                cfg = kwargs.get("generation_config", pos[0] if pos else None)
                expected = dict(design["generation"]["full_ctor_to_dict_fields"])
                expected.update(max_length=1626, min_length=1618, disable_compile=True)
                require(cfg is not None, "native_prepared_generation_config")
                actual = {k: getattr(cfg, k) for k in expected}
                writer.json(
                    f"update{self.state.global_step + 1}-prepared-generation.json",
                    normalize(actual),
                )
                require(
                    encode(normalize(actual)) == encode(normalize(expected)),
                    "native_prepared_generation_options",
                )
                allowed = set(expected) | {
                    "compile_config",
                    "_commit_hash",
                    "_original_object_hash",
                    "_bos_token_tensor",
                    "_eos_token_tensor",
                    "_pad_token_tensor",
                    "_decoder_start_token_tensor",
                }
                require(
                    set(vars(cfg)) <= allowed and cfg.compile_config is None,
                    "unexpected_generation_field",
                )
                require(
                    cfg._bos_token_tensor is None and cfg._decoder_start_token_tensor is None,
                    "native_prepared_special_none",
                )
                require(
                    cfg._eos_token_tensor.dtype == torch.int64
                    and cfg._eos_token_tensor.device.type == "cpu"
                    and cfg._eos_token_tensor.tolist() == [1],
                    "native_prepared_eos",
                )
                require(
                    cfg._pad_token_tensor.dtype == torch.int64
                    and cfg._pad_token_tensor.device.type == "cpu"
                    and cfg._pad_token_tensor.item() == 0,
                    "native_prepared_pad",
                )
                require(
                    type(result) is LogitsProcessorList
                    and len(result) == 1
                    and type(result[0]) is MinLengthLogitsProcessor,
                    "native_processor_list",
                )
                processor = result[0]
                require(
                    type(processor.min_length) is int
                    and processor.min_length == 1618
                    and processor.eos_token_id.dtype == torch.int64
                    and processor.eos_token_id.device.type == "cpu"
                    and processor.eos_token_id.tolist() == [1],
                    "native_min_length_processor_profile",
                )
                captured["processor"] = processor
                return result  # original native object/list, never replaced or appended

            def stopping(this, *pos, **kwargs):
                result = native_stopping(*pos, **kwargs)
                require(
                    len(result) == 2
                    and type(result[0]) is MaxLengthCriteria
                    and type(result[1]) is EosTokenCriteria,
                    "native_stopping_criteria",
                )
                require(
                    result[0].max_length == 1626
                    and result[0].max_position_embeddings == 4096
                    and result[1].eos_token_id.device.type == "cpu"
                    and result[1].eos_token_id.dtype == torch.int64
                    and result[1].eos_token_id.tolist() == [1],
                    "native_stopping_values",
                )
                return result

            def generate(this, *pos, **kwargs):
                require(
                    not pos
                    and set(kwargs)
                    == {"input_ids", "attention_mask", "generation_config", "disable_compile"},
                    "native_generate_call_keys",
                )
                require(
                    kwargs["disable_compile"] is True
                    and kwargs["generation_config"] is self.generation_config,
                    "native_generate_call_options",
                )
                ids, mask = kwargs["input_ids"], kwargs["attention_mask"]
                require(
                    ids.device.type == mask.device.type == "cpu"
                    and ids.dtype == mask.dtype == torch.int64
                    and tuple(ids.shape) == tuple(mask.shape) == (4, 1618)
                    and ids.tolist() == [list(expected_prompt_ids)] * 4
                    and (mask == 1).all().item(),
                    "actual_untruncated_prompt_ids_masks",
                )
                captured["prompt_ids"] = ids.detach().clone()
                captured["prompt_mask"] = mask.detach().clone()
                captured["rng_before"] = observation.rng()
                result = native_generate(**kwargs)  # exactly one original native generation call
                captured["rng_after"] = observation.rng()
                require(
                    type(result) is torch.Tensor
                    and result.device.type == "cpu"
                    and result.dtype == torch.int64
                    and result.shape[0] == 4
                    and 1 <= result.shape[1] - 1618 <= 8
                    and torch.equal(result[:, :1618], ids),
                    "native_rectangular_generation",
                )
                captured["rectangular"] = result.detach().clone()
                update = int(self.state.global_step) + 1
                captured["token_ref"] = writer.save(
                    f"update{update}-original-tokens.safetensors",
                    native_save(
                        dict(
                            prompt_ids=captured["prompt_ids"],
                            prompt_mask=captured["prompt_mask"],
                            rectangular_prompt_completion_ids=captured["rectangular"],
                        )
                    ),
                )
                writer.json(
                    f"update{update}-generation-RNG.json",
                    dict(before=captured["rng_before"], after=captured["rng_after"]),
                )
                return result

            recorder = WarningRecorder()
            generation_logger = logging.getLogger("transformers.generation")
            generation_logger.addHandler(recorder)
            try:
                with ExitStack() as stack, warnings.catch_warnings(record=True) as recorded:
                    stack.enter_context(
                        patch.object(model, "generate", types.MethodType(generate, model))
                    )
                    stack.enter_context(
                        patch.object(
                            base, "_get_logits_processor", types.MethodType(processors, base)
                        )
                    )
                    stack.enter_context(
                        patch.object(
                            base, "_get_stopping_criteria", types.MethodType(stopping, base)
                        )
                    )
                    stack.enter_context(
                        patch.object(MinLengthLogitsProcessor, "__call__", process_call)
                    )
                    native_result = super()._generate_single_turn(prompts, images)
                require(not recorded and not recorder.messages, "unexpected_generation_warning")
            finally:
                generation_logger.removeHandler(recorder)
            require(
                "rectangular" in captured and "processor" in captured,
                "missing_native_generation_observation",
            )
            rows = captured["rectangular"][:, 1618:].tolist()
            require(len(process_calls) == len(rows[0]), "native_processor_delegation_count")
            observations = tuple(observe_completion(row) for row in rows)
            prompt_ids, completion_ids, logprobs, forward_kwargs = native_result
            require(
                prompt_ids == [list(expected_prompt_ids)] * 4
                and completion_ids == [list(o.effective_ids) for o in observations]
                and logprobs is None
                and forward_kwargs == {},
                "native_generation_output_binding",
            )
            update = int(self.state.global_step) + 1
            token_ref = captured["token_ref"]
            raw = dict(
                protocol="t9cpu-c1-originals-v1",
                update=update,
                group_size=4,
                effective_ids=[list(o.effective_ids) for o in observations],
                completion_masks=[list(o.completion_mask) for o in observations],
                raw_projection_ascii=[o.raw.decode("ascii") for o in observations],
                termination=[o.termination for o in observations],
                truncated=[o.truncated for o in observations],
                native_processor_calls=process_calls,
                token_ref=token_ref,
            )
            raw_ref = writer.json(f"update{update}-originals.json", raw)
            observation.rollouts.append(raw)
            observation.batch = dict(
                observations=observations,
                original_ref=raw_ref,
                token_ref=token_ref,
                completion_ids=tuple(tuple(x) for x in completion_ids),
                ready=False,
            )
            event("full_native_B4_generated", update=update, original_sha256=raw_ref["sha256"])
            return native_result

        def _calculate_rewards(self, inputs, prompts, completions, completion_ids_list):
            batch = observation.batch
            require(
                batch is not None
                and len(inputs) == len(prompts) == len(completions) == len(completion_ids_list) == 4
                and prompts == [task.prompt] * 4,
                "full_original_reward_batch",
            )
            require(
                tuple(tuple(row) for row in completion_ids_list) == batch["completion_ids"],
                "original_reward_token_binding",
            )
            require(
                all(
                    type(c) is str and c.encode("ascii") == o.raw
                    for c, o in zip(completions, batch["observations"], strict=True)
                ),
                "native_decoded_raw_binding",
            )
            # Full originals already saved before ANY format validation or G4 call.
            result = super()._calculate_rewards(inputs, prompts, completions, completion_ids_list)
            require(
                batch["ready"]
                and tuple(result.shape) == (4, 1)
                and result.dtype == torch.float32
                and result.device.type == "cpu"
                and torch.isfinite(result).all().item()
                and (result == 0).all().item(),
                "only_complete_G4_reward_tensor",
            )
            return result

        def _prepare_inputs(self, inputs):
            # Delegate native buffering/shuffle, then observe actual tensor rows.
            result = super()._prepare_inputs(inputs)
            actual = observation.freeze_native_packet(result, "native-post-shuffle")
            prior = observation.native_packet
            require(prior is not None, "missing_pre_shuffle_packet")

            def row_keys(packet):
                keys = (
                    "prompt_ids",
                    "prompt_mask",
                    "completion_ids",
                    "completion_mask",
                    "advantages",
                    "ref_per_token_logps",
                )
                return sorted(
                    tuple(
                        (
                            str(packet[k].dtype),
                            tuple(packet[k][i].shape),
                            bytes(
                                packet[k][i]
                                .detach()
                                .contiguous()
                                .reshape(-1)
                                .view(torch.uint8)
                                .tolist()
                            ),
                        )
                        for k in keys
                    )
                    for i in range(4)
                )

            require(row_keys(prior) == row_keys(actual), "native_shuffle_changed_original_multiset")
            writer.json(
                f"update{self.state.global_step + 1}-post-prepare-rng.json", observation.rng()
            )
            event("native_prepared_after_full_G4", step=int(self.state.global_step))
            return result

    def c1_g4_reward(prompts, completions, completion_ids, **kwargs):
        batch = observation.batch
        parent = observation.parent
        require(
            batch is not None and not batch["ready"] and parent is not None,
            "missing_full_original_G4_batch",
        )
        require(len(prompts) == len(completions) == len(completion_ids) == 4, "no_partial_G4_group")
        update = parent["step"] + 1
        primitives = []
        for i, (completion, ids, original) in enumerate(
            zip(completions, completion_ids, batch["observations"], strict=True)
        ):
            require(
                prompts[i] == task.prompt
                and type(completion) is str
                and completion.encode("ascii") == original.raw
                and tuple(ids) == original.effective_ids,
                "original_callback_binding",
            )
            identity = IdentityWithoutBatch(
                update_id=f"c1-update-{update}",
                slot_id=f"c1-u{update}-slot{i}",
                slot_index=i,
                policy_snapshot_sha256=parent["policy"],
                request_id=f"c1-u{update}-req{i}",
                problem_id=task.example_id,
                group_id=f"c1-u{update}-runtime-group",
                sample_id=f"c1-u{update}-sample{i}",
            )
            request = FormatRequest(
                request_id=identity.request_id,
                problem_id=identity.problem_id,
                group_id=identity.group_id,
                sample_id=identity.sample_id,
                answer_contract=task.answer_contract,
            )
            primitives.append(
                BatchPrimitive(
                    identity_without_batch=identity,
                    task=task,
                    format_request=request,
                    raw=completion.encode("ascii"),
                    truncated=original.truncated,
                    dataset_leakage_group_id=public["fixed_dataset_leakage_group_id"],
                )
            )
        rng_name = f"update{update}-before-G4-rng.json"
        rng_ref = writer.json(rng_name, observation.rng())
        lineage = ParentLineage(
            lineage_id="c1-observed-software-lineage",
            parent_checkpoint_sha256=parent["ref"]["sha256"],
            expected_next_step=update,
        )
        header = UpdateHeader(
            update_id=f"c1-update-{update}",
            run_metadata_json=encode(
                dict(
                    mode="C1-actual-Trainer-happy-path",
                    recoverable=False,
                    parent_kind="t9cpu-c1-observed-native-state-v1",
                    graph_unassessed=True,
                    token_ref=batch["token_ref"],
                    originals_ref=batch["original_ref"],
                )
            ),
            base_sha256=parent["base"],
            adapter_sha256=parent["adapter"],
            policy_snapshot_sha256=parent["policy"],
            parent=lineage,
            group_size=4,
            group_count=1,
            conditioning_json=encode(dict(system="", renderer="unchanged-render-public")),
            provenance=DataProvenance.from_task(task),
            reward_policy=policy,
            artifact_refs=(
                ArtifactRef(role="rng", sha256=rng_ref["sha256"], byte_count=rng_ref["bytes"]),
            ),
        )
        snapshot = build_snapshot(
            header, tuple(primitives), UpdateLimits(**design["G4_adapter"]["limits"])
        )
        writer.save(f"update{update}-G4-snapshot.json", snapshot.model_dump_json().encode())
        registration = ledger.register_snapshot(snapshot, artifact_paths={"rng": OUTPUT / rng_name})
        expected = registration.expectation
        vector = ledger.require_complete_rewards(
            expected.update_id,
            expected.policy_snapshot_sha256,
            expected.batch_sha256,
            expected_snapshot_sha256=expected.snapshot_sha256,
            expected_parent=expected.parent,
            transport=None,
        )
        require(type(vector) is CompleteRewardVector, "G4_complete_type")
        vector = CompleteRewardVector.model_validate(vector)
        content = vector.content
        require(
            content.expectation == expected
            and content.slot_count == 4
            and content.group_count == 1
            and content.group_size == 4
            and content.ticks == (0, 0, 0, 0)
            and content.slot_ids == tuple(p.identity_without_batch.slot_id for p in primitives),
            "G4_sealed_original_binding",
        )
        floats = vector.trainer_floats()
        require(
            floats == (0.0, 0.0, 0.0, 0.0)
            and all(type(x) is float and math.isfinite(x) for x in floats),
            "G4_finite_complete_vector",
        )
        require(not cache_path.exists(), "judge_cache_created")
        writer.save(f"update{update}-G4-vector.json", vector.model_dump_json().encode())
        observation.ready_vectors.append(vector.content_sha256)
        batch["ready"] = True
        event(
            "full_G4_ready",
            update=update,
            snapshot_sha256=expected.snapshot_sha256,
            vector_sha256=vector.content_sha256,
        )
        return list(floats)

    class NativeCallbacks(TrainerCallback):
        def on_train_begin(self, args, state, control, **kwargs):
            require(
                observation.trainer is not None and state.global_step == 0, "native_train_begin"
            )
            handles, metadata = observe_sampler_handles(
                kwargs.get("train_dataloader"), RepeatSampler, torch
            )
            observation.loader_handles = handles
            observation.loader_metadata = metadata
            writer.json(
                "actual-loader-handles.json",
                dict(
                    handles=metadata,
                    configured_data_seed=20261202,
                    RepeatSampler_rng_state=None,
                    qualification="C1 observations only, no S1b sampler schema",
                ),
            )
            event("native_train_begin", global_step=state.global_step)

        def on_pre_optimizer_step(self, args, state, control, **kwargs):
            require(
                observation.batch is not None and observation.batch["ready"],
                "backward_before_G4_ready",
            )
            gradients = []
            for name, parameter in trainable:
                grad = parameter.grad
                require(
                    grad is not None
                    and grad.device.type == "cpu"
                    and grad.dtype == torch.float32
                    and tuple(grad.shape) == tuple(parameter.shape)
                    and torch.isfinite(grad).all().item(),
                    "actual_native_adapter_gradients",
                )
                gradients.append(
                    dict(
                        name=name,
                        dtype="float32",
                        shape=list(grad.shape),
                        norm_hex=float(grad.norm().item()).hex(),
                    )
                )
            observation.pre_optimizer_calls += 1
            writer.json(f"update{state.global_step + 1}-gradients.json", gradients)
            event("native_pre_optimizer_step", global_step=int(state.global_step))

        def on_optimizer_step(self, args, state, control, **kwargs):
            observation.optimizer_calls += 1
            event("native_optimizer_step", global_step=int(state.global_step))

        def on_step_end(self, args, state, control, **kwargs):
            require(state.global_step in (1, 2), "native_two_steps_only")
            observation.step_end_calls += 1
            observation.snapshot(f"step-end-{state.global_step}")

        def on_train_end(self, args, state, control, **kwargs):
            require(state.global_step == 2, "native_train_incomplete")
            observation.train_end_calls += 1
            event("native_train_end", global_step=2)

    dataset = Dataset.from_list([dict(prompt=task.prompt, task_example_id=task.example_id)])
    trainer = ObserverTrainer(
        model=model,
        reward_funcs=[c1_g4_reward],
        args=args,
        train_dataset=dataset,
        processing_class=tokenizer,
        callbacks=[NativeCallbacks()],
        optimizers=(optimizer, scheduler),
        peft_config=None,
    )
    observation.trainer = trainer
    for pin_path, expected in design["pinned_runtime_source_sha256"].items():
        actual = WORKSPACE / pin_path
        relative = actual.relative_to(site)
        key = ".".join(relative.with_suffix("").parts)
        if key.endswith(".__init__"):
            key = key[:-9]
        module = sys.modules.get(key)
        require(
            module is not None
            and Path(module.__file__).resolve() == actual
            and digest(actual.read_bytes()) == expected,
            "actual_runtime_module_origin:" + key,
        )
    require(
        trainer.accelerator.num_processes == 1
        and trainer.accelerator.process_index == 0
        and trainer.accelerator.device.type == "cpu"
        and trainer.model_init is None
        and not trainer.is_deepspeed_enabled
        and not trainer.is_fsdp_enabled,
        "native_CPU_one_process_profile",
    )
    require(
        trainer.ref_model is None and trainer.beta == 0.04 and trainer.model is model,
        "native_PEFT_disabled_adapter_reference",
    )
    require(
        encode(normalize(trainer.generation_config.to_dict()))
        == encode(normalize(design["generation"]["full_ctor_to_dict_fields"]))
        and trainer.generation_config.compile_config is None,
        "full67_constructor_generation_guard",
    )
    require(len(trainer.generation_config.to_dict()) == 67, "generation_constructor_field_count")
    writer.json("generation-config.json", normalize(trainer.generation_config.to_dict()))
    config_raw = actual_config_observation_bytes(
        design_sha256=context["design_sha256"],
        model=base.config.to_dict(),
        PEFT={k: v.to_dict() for k, v in model.peft_config.items()},
        GRPO=trainer.args.to_dict(),
        tokenizer=design["tokenizer_constructor"],
        generation=trainer.generation_config.to_dict(),
        sorted_parameter_names=[n for n, _ in trainable],
        source_sha256=context["gate"]["source_sha256"],
        native_runtime_versions=context["versions"],
        never_submitted_judge_spec=json.loads(judge_spec.model_dump_json()),
    )
    config_ref = writer.save("c1-config.json", config_raw)
    observation.config_sha = config_ref["sha256"]
    writer.json("constructor-exit-RNG.json", observation.rng())
    observation.snapshot("initialized")
    try:
        result = trainer.train(resume_from_checkpoint=None)  # the ONLY train invocation
        require(
            trainer.state.global_step == trainer._step == 2
            and len(observation.rollouts) == 2
            and len(observation.ready_vectors)
            == observation.pre_optimizer_calls
            == observation.optimizer_calls
            == observation.step_end_calls
            == 2
            and observation.train_end_calls == 1,
            "actual_two_native_updates",
        )
        require(
            type(result.training_loss) is float and math.isfinite(result.training_loss),
            "finite_native_loss",
        )
        observation.check_frozen()
        final = observation.snapshot("train-complete")
        require(not cache_path.exists(), "judge_submission_or_cache")
        counts = {
            t: ledger.store.execute("SELECT COUNT(*) FROM " + t).fetchone()[0]
            for t in ("updates", "snapshot_slots", "parent_links", "ready_slots", "sealed_vectors")
        }
        require(
            counts
            == dict(updates=2, snapshot_slots=8, parent_links=0, ready_slots=8, sealed_vectors=2),
            "actual_G4_zero_only_counts",
        )
        sources = tuple(
            r[0]
            for r in ledger.store.execute(
                "SELECT source FROM ready_slots ORDER BY update_id,position"
            )
        )
        require(sources == ("shared_format_policy",) * 8, "only_format_policy_zero")
        event("native_complete", global_step=2)
        changed = [
            name
            for (name, parameter), (oldname, old) in zip(trainable, initial_adapters, strict=True)
            if name == oldname and not same_tensor_bits(torch, parameter, old)
        ]
        writer.json("observer-events.json", events)
        writer.json(
            "native-result.json",
            dict(
                status="native_compatibility_passed",
                train_calls=1,
                native_updates=2,
                native_generations=2,
                full_B=4,
                total_originals=8,
                G4_ready_vectors=2,
                G4_format_zero_slots=8,
                judge_calls=0,
                judge_cache_created=False,
                all_adapter_gradients_finite=True,
                observed_adapter_changes=changed,
                loss_hex=result.training_loss.hex(),
                native_metrics=normalize(result.metrics),
                final_observation_ref=final["ref"],
                actual_config_sha256=observation.config_sha,
                G4_counts=counts,
                native_constructor_seed_sites_preserved=2,
                native_repeat_sampler_generator_present=False,
                recoverable=False,
                committed_graph=False,
                accepted_1024_profile_qualified=False,
                RNG_replay_proven=False,
                child_data_files=writer.files,
            ),
        )
    finally:
        # ExitStack owns the ledger across constructor, observation and train failures.
        pass


if __name__ == "__main__":
    main()
