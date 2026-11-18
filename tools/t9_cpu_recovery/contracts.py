"""Stdlib-only closed control manifests for the prospective CPU recovery harness.

Leaf bytes are opaque at this stage. Tensor, RNG, tokenizer and G4 reward proof
validation belong to later, separately reviewed execution code.
"""

import copy
import hashlib
import json
import re

JSON_BYTES = 1048576
TENSOR_BYTES = 33554432
CHECKPOINT_BYTES = 67108864
ROLLOUT_BYTES = 2097152
MAX_STEP = 3

MANIFEST_NAMES = {
    "checkpoint": "checkpoint.json",
    "rollout_core": "rollout-core.json",
    "prepared_update": "prepared-update.json",
    "step_intent": "step-intent.json",
    "commit": "commit.json",
}
DOMAINS = {
    k: ("rl-llm/t9cpu/" + k.replace("_", "-") + "/v2").encode() + b"\0" for k in MANIFEST_NAMES
}
CHECKPOINT_FILES = frozenset(
    {
        "config.json",
        "base.safetensors",
        "adapter.safetensors",
        "optimizer.safetensors",
        "optimizer.json",
        "scheduler.json",
        "rng.json",
        "cursor.json",
    }
)
ROLLOUT_FILES = frozenset(
    {
        "tasks.json",
        "tokens.safetensors",
        "completions.json",
        "stats.safetensors",
        "rng-boundaries.json",
        "sampler-boundaries.json",
    }
)
FIELDS = {
    "checkpoint": (
        "run_id logical_step policy_snapshot_sha256 frozen_base_tensor_sha256 "
        "reference_tensor_sha256 files produced_by"
    ),
    "rollout_core": (
        "run_id update_id parent_checkpoint policy_snapshot_sha256 config_sha256 "
        "tokenizer_sha256 source_sha256 generation_mode K G files"
    ),
    "prepared_update": (
        "run_id update_id parent_checkpoint rollout_core g4_snapshot g4_expectation "
        "batch_sha256 policy_snapshot_sha256 logical_next_step"
    ),
    "step_intent": (
        "run_id update_id parent_checkpoint prepared_update reward_vector logical_next_step"
    ),
    "commit": (
        "run_id update_id parent_checkpoint post_checkpoint rollout_core prepared_update "
        "g4_snapshot_sha256 g4_expectation_sha256 reward_vector step_intent logical_step "
        "committed_cursor_sha256"
    ),
}


class ContractError(ValueError):
    """A bounded control artifact is malformed or inconsistent."""


def require(condition, reason):
    if not condition:
        raise ContractError(reason)


def sha(raw):
    require(type(raw) is bytes, "Exact bytes required")
    return hashlib.sha256(raw).hexdigest()


def canonical(value):
    try:
        return json.dumps(
            value, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False
        ).encode()
    except (TypeError, ValueError, RecursionError) as exc:
        raise ContractError("Unserializable control artifact") from exc


def _unique(items):
    out = {}
    for key, value in items:
        require(key not in out, "Duplicate JSON key")
        out[key] = value
    return out


def _reject_number(_):
    raise ContractError("Floats/nonfinite values forbidden in control manifests")


def parse(raw):
    require(type(raw) is bytes and 0 < len(raw) <= JSON_BYTES, "JSON byte bound")
    try:
        return json.loads(
            raw,
            object_pairs_hook=_unique,
            parse_float=_reject_number,
            parse_constant=_reject_number,
        )
    except (UnicodeError, ValueError, RecursionError) as exc:
        raise ContractError("Invalid bounded JSON") from exc


def record(value, fields):
    require(type(value) is dict and set(value) == set(fields.split()), "Closed record fields")


def hash_value(value):
    require(
        type(value) is str and re.fullmatch(r"[a-f0-9]{64}", value) is not None, "SHA256 required"
    )


def identifier(value):
    require(
        type(value) is str and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}", value) is not None,
        "Bounded ASCII identifier required",
    )


def integer(value, minimum, maximum):
    require(type(value) is int and minimum <= value <= maximum, "Strict bounded integer required")


def file_ref(raw):
    return {"bytes": len(raw), "sha256": sha(raw)}


def validate_ref(value, *, object_ref=False, limit=JSON_BYTES):
    record(value, "bytes sha256 object_id" if object_ref else "bytes sha256")
    integer(value["bytes"], 1, limit)
    hash_value(value["sha256"])
    if object_ref:
        hash_value(value["object_id"])


def object_ref(kind, raw):
    require(type(kind) is str and kind in MANIFEST_NAMES, "Unknown object kind")
    require(type(raw) is bytes and 0 < len(raw) <= JSON_BYTES, "Manifest byte bound")
    return {**file_ref(raw), "object_id": sha(DOMAINS[kind] + raw)}


def validate_manifest(kind, value):
    require(type(kind) is str and kind in MANIFEST_NAMES, "Unknown manifest kind")
    require(type(value) is dict, "Manifest dictionary required")
    try:
        value = copy.deepcopy(value)
    except (RuntimeError, RecursionError, TypeError) as exc:
        raise ContractError("Could not snapshot manifest") from exc
    record(value, "schema_version kind " + FIELDS[kind])
    integer(value["schema_version"], 2, 2)
    require(type(value["kind"]) is str and value["kind"] == kind, "Foreign manifest kind")
    identifier(value["run_id"])
    if "update_id" in value:
        identifier(value["update_id"])
    for key, item in value.items():
        if key.endswith("_sha256"):
            hash_value(item)
    for key in ("logical_step", "logical_next_step"):
        if key in value:
            integer(value[key], 0 if kind == "checkpoint" else 1, MAX_STEP)
    for key in (
        "parent_checkpoint",
        "post_checkpoint",
        "rollout_core",
        "prepared_update",
        "step_intent",
    ):
        if key in value:
            validate_ref(value[key], object_ref=True)
    for key in ("g4_snapshot", "g4_expectation", "reward_vector"):
        if key in value:
            validate_ref(value[key])
    if kind == "checkpoint":
        require(
            (value["produced_by"] is None) == (value["logical_step"] == 0),
            "Genesis/producer mismatch",
        )
        if value["produced_by"] is not None:
            record(value["produced_by"], "prepared_update step_intent reward_vector_sha256")
            validate_ref(value["produced_by"]["prepared_update"], object_ref=True)
            validate_ref(value["produced_by"]["step_intent"], object_ref=True)
            hash_value(value["produced_by"]["reward_vector_sha256"])
    if kind == "rollout_core":
        integer(value["K"], 1, 2)
        integer(value["G"], 4, 4)
        require(
            type(value["generation_mode"]) is str
            and value["generation_mode"] in ("scripted", "sampled"),
            "Generation mode required",
        )
    if kind in ("checkpoint", "rollout_core"):
        expected = CHECKPOINT_FILES if kind == "checkpoint" else ROLLOUT_FILES
        require(
            type(value["files"]) is dict and set(value["files"]) == expected,
            "Exact leaf file set required",
        )
        for name, ref in value["files"].items():
            validate_ref(ref, limit=TENSOR_BYTES if name.endswith(".safetensors") else JSON_BYTES)
    raw = canonical(value)
    require(len(raw) <= JSON_BYTES, "Manifest byte bound")
    leaves = leaf_refs(kind, value)
    bundle_limit = ROLLOUT_BYTES if kind == "rollout_core" else CHECKPOINT_BYTES
    require(
        sum(r["bytes"] for r in leaves.values()) + len(raw) <= bundle_limit, "Bundle byte bound"
    )
    return value


def leaf_refs(kind, value):
    if kind in ("checkpoint", "rollout_core"):
        return value["files"]
    if kind == "prepared_update":
        return {
            "g4-snapshot.json": value["g4_snapshot"],
            "g4-expectation.json": value["g4_expectation"],
        }
    if kind == "step_intent":
        return {"reward-vector.json": value["reward_vector"]}
    return {}


def external_refs(kind, value):
    links = []
    for key, target in [
        ("parent_checkpoint", "checkpoint"),
        ("post_checkpoint", "checkpoint"),
        ("rollout_core", "rollout_core"),
        ("prepared_update", "prepared_update"),
        ("step_intent", "step_intent"),
    ]:
        if key in value:
            links.append((target, value[key]))
    if kind == "checkpoint" and value["produced_by"] is not None:
        links += [
            ("prepared_update", value["produced_by"]["prepared_update"]),
            ("step_intent", value["produced_by"]["step_intent"]),
        ]
    return links
