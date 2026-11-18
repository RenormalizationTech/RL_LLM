"""Validate and copy seven explicit local files. Never publishes or loads models.

Hashes and provenance fields are declarations, not evidence of trained tensors,
quality, licensing or release readiness. Use exclusive custody for real releases;
filesystem checks here do not defeat malicious concurrent directory renames.
"""

import argparse
import hashlib
import json
import os
import re
import stat
from decimal import Decimal
from pathlib import Path

MANIFEST_BYTES = 262144
METADATA_BYTES = 1048576
ADAPTER_BYTES = 2147483648
CHUNK_BYTES = 1048576
FILES = frozenset(
    {
        "adapter_config.json",
        "adapter_model.safetensors",
        "README.md",
        "LICENSE",
        "reproduce.json",
        "evaluation_summary.json",
    }
)
ALL_FILES = FILES | {"release_manifest.json"}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def unique(items):
    result = {}
    for key, value in items:
        require(key not in result, "Duplicate JSON key")
        result[key] = value
    return result


def decode(raw):
    return json.loads(
        raw,
        object_pairs_hook=unique,
        parse_float=Decimal,
        parse_constant=lambda _: (_ for _ in ()).throw(ValueError("Nonfinite JSON")),
    )


def record(value, keys):
    require(type(value) is dict and set(value) == set(keys.split()), "Unexpected record fields")


def token(value, pattern, name):
    require(type(value) is str and re.fullmatch(pattern, value) is not None, name)
    require(value.lower() not in {"todo", "unknown", "placeholder"}, name)


def digest_field(value, length=64):
    token(value, "[0-9a-f]{" + str(length) + "}", "Invalid immutable digest")
    require(value != "0" * length, "Placeholder digest")


def repo(value):
    token(
        value,
        r"[A-Za-z0-9][A-Za-z0-9_.-]{0,95}/[A-Za-z0-9][A-Za-z0-9_.-]{0,95}",
        "Invalid repository",
    )
    require(
        ".." not in value and "--" not in value and not value.endswith("."), "Invalid repository"
    )


def validate_manifest(value):
    record(
        value,
        "schema_version branch repo_id private base_model training tokenizer "
        "data evaluation judge files",
    )
    require(
        type(value["schema_version"]) is int and value["schema_version"] == 1, "Unsupported schema"
    )
    require(value["branch"] in ("rlvr", "rlaif"), "Unsupported branch")
    require(type(value["private"]) is bool, "Explicit boolean visibility required")
    repo(value["repo_id"])
    base = value["base_model"]
    record(base, "repo_id revision")
    repo(base["repo_id"])
    digest_field(base["revision"], 40)
    training = value["training"]
    record(training, "run_id checkpoint code_sha256 config_sha256 initial_adapter_sha256")
    for key in ("run_id", "checkpoint"):
        token(training[key], r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}", "Invalid run/checkpoint identity")
    for key in ("code_sha256", "config_sha256", "initial_adapter_sha256"):
        digest_field(training[key])
    tokenizer = value["tokenizer"]
    record(tokenizer, "revision template_sha256")
    digest_field(tokenizer["revision"], 40)
    digest_field(tokenizer["template_sha256"])
    for key, fields in [
        ("data", "protocol_sha256 content_sha256"),
        ("evaluation", "protocol_sha256 summary_sha256"),
    ]:
        record(value[key], fields)
        for item in value[key].values():
            digest_field(item)
    if value["branch"] == "rlvr":
        require(value["judge"] is None, "RLVR judge declaration must be null")
    else:
        record(value["judge"], "condition_sha256 calibration_acceptance_sha256")
        for item in value["judge"].values():
            digest_field(item)
    require(
        type(value["files"]) is dict and set(value["files"]) == FILES,
        "Exact six-file manifest required",
    )
    for name, expected in value["files"].items():
        record(expected, "bytes sha256")
        limit = ADAPTER_BYTES if name == "adapter_model.safetensors" else METADATA_BYTES
        require(
            type(expected["bytes"]) is int and 0 < expected["bytes"] <= limit,
            "File size outside bounds",
        )
        digest_field(expected["sha256"])
    require(
        value["evaluation"]["summary_sha256"]
        == value["files"]["evaluation_summary.json"]["sha256"],
        "Evaluation digest mismatch",
    )


def safe_path(path):
    """Inspect original components before resolving; missing final path is allowed."""
    path = Path(path).absolute()
    current = Path(path.anchor)
    for part in path.parts[1:]:
        current = current / part
        try:
            mode = current.lstat().st_mode
        except FileNotFoundError:
            continue
        require(not stat.S_ISLNK(mode), "Symlink path component")
    return path.resolve()


def regular_handle(path, *, write=False):
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL if write else os.O_RDONLY
    fd = os.open(path, flags | os.O_NOFOLLOW | os.O_NONBLOCK, 0o600)
    try:
        require(stat.S_ISREG(os.fstat(fd).st_mode), "Regular file required")
        return os.fdopen(fd, "wb" if write else "rb")
    except BaseException:
        os.close(fd)
        raise


def read_bounded(path, limit):
    with regular_handle(path) as stream:
        require(os.fstat(stream.fileno()).st_size <= limit, "Metadata size outside bounds")
        raw = stream.read(limit + 1)
    require(len(raw) <= limit, "Metadata size outside bounds")
    return raw


def fingerprint(path, limit):
    result, size = hashlib.sha256(), 0
    with regular_handle(path) as stream:
        require(0 < os.fstat(stream.fileno()).st_size <= limit, "File size outside bounds")
        while chunk := stream.read(CHUNK_BYTES):
            size += len(chunk)
            require(size <= limit, "File grew beyond size bound")
            result.update(chunk)
    return {"bytes": size, "sha256": result.hexdigest()}


def check_directory(path):
    require(path.is_dir(), "Source directory required")
    require({p.name for p in path.iterdir()} == ALL_FILES, "Unexpected package entries")
    for name in ALL_FILES:
        require(stat.S_ISREG((path / name).lstat().st_mode), "Regular payload files required")


def validate_config(value):
    require(type(value) is dict and value.get("peft_type") == "LORA", "LoRA config required")
    known = set(
        (
            "alora_invocation_tokens alpha_pattern arrow_config auto_mapping "
            "base_model_name_or_path "
            "bias corda_config ensure_weight_tying eva_config exclude_modules fan_in_fan_out "
            "inference_mode init_lora_weights layer_replication layers_pattern layers_to_transform "
            "loftq_config lora_alpha lora_bias lora_dropout megatron_config "
            "megatron_core modules_to_save "
            "peft_type peft_version qalora_group_size r rank_pattern revision target_modules "
            "target_parameters task_type trainable_token_indices use_dora use_qalora use_rslora"
        ).split()
    )
    require(set(value) <= known, "Unreviewed PEFT extension")
    require(type(value.get("inference_mode")) is bool, "Explicit inference_mode required")
    require(type(value.get("r")) is int and 0 < value["r"] <= 256, "Unsupported rank")
    targets = value.get("target_modules")
    require(type(targets) is list and 0 < len(targets) <= 64, "Explicit target modules required")
    for target in targets:
        token(target, r"[A-Za-z_][A-Za-z0-9_.]{0,127}", "Unsupported target module")
    require(len(set(targets)) == len(targets), "Duplicate target modules")
    require(
        value.get("task_type") == "CAUSAL_LM" and value.get("bias") == "none",
        "Unsupported task/bias",
    )
    for key in (
        "use_dora",
        "use_rslora",
        "use_qalora",
        "lora_bias",
        "ensure_weight_tying",
        "fan_in_fan_out",
    ):
        require(key not in value or value[key] is False, "Unsupported PEFT feature: " + key)
    for key in (
        "modules_to_save",
        "trainable_token_indices",
        "target_parameters",
        "layer_replication",
        "layers_to_transform",
        "alora_invocation_tokens",
        "arrow_config",
        "corda_config",
        "eva_config",
        "megatron_config",
        "auto_mapping",
        "exclude_modules",
        "layers_pattern",
    ):
        require(key not in value or value[key] is None, "Unsupported PEFT state: " + key)
    for key in ("rank_pattern", "alpha_pattern", "loftq_config"):
        require(
            key not in value or value[key] is None or (type(value[key]) is dict and not value[key]),
            "Unsupported PEFT pattern: " + key,
        )
    require(
        "init_lora_weights" not in value or value["init_lora_weights"] is True,
        "Unsupported base-altering initialization",
    )


def copy_file(source, destination, expected):
    result, size = hashlib.sha256(), 0
    with regular_handle(source) as src, regular_handle(destination, write=True) as dst:
        while chunk := src.read(CHUNK_BYTES):
            size += len(chunk)
            require(size <= expected["bytes"], "Source changed during copy")
            dst.write(chunk)
            result.update(chunk)
        dst.flush()
        os.fsync(dst.fileno())
    require({"bytes": size, "sha256": result.hexdigest()} == expected, "Source changed during copy")


def stage(source, destination, report):
    source, destination, report = map(safe_path, (source, destination, report))
    require(
        source != destination
        and not source.is_relative_to(destination)
        and not destination.is_relative_to(source),
        "Source/destination overlap",
    )
    require(
        not destination.exists() and destination.parent.is_dir(),
        "Fresh destination with existing parent required",
    )
    require(not report.exists() and report.parent.is_dir(), "Fresh external report required")
    require(
        not report.is_relative_to(source) and not report.is_relative_to(destination),
        "Report must be outside payload",
    )
    check_directory(source)
    source_id = (source.stat().st_dev, source.stat().st_ino)
    for parent in (*destination.parents, *report.parents):
        if parent.exists():
            entry = parent.stat()
            require((entry.st_dev, entry.st_ino) != source_id, "Aliased payload parent")
    raw = read_bounded(source / "release_manifest.json", MANIFEST_BYTES)
    manifest = decode(raw)
    validate_manifest(manifest)
    expected = dict(manifest["files"])
    expected["release_manifest.json"] = {
        "bytes": len(raw),
        "sha256": hashlib.sha256(raw).hexdigest(),
    }
    for name in ALL_FILES:
        require(
            fingerprint(source / name, expected[name]["bytes"]) == expected[name],
            "Payload hash/size mismatch: " + name,
        )
    config = decode(read_bounded(source / "adapter_config.json", METADATA_BYTES))
    validate_config(config)
    for name in ("reproduce.json", "evaluation_summary.json"):
        require(
            type(decode(read_bounded(source / name, METADATA_BYTES))) is dict,
            "JSON metadata object required",
        )
    result = {
        "schema_version": 1,
        "status": "failed_partial_staging",
        "release_ready": False,
        "branch": manifest["branch"],
        "repo_id": manifest["repo_id"],
        "private": manifest["private"],
        "manifest_sha256": expected["release_manifest.json"]["sha256"],
        "files": expected,
        "limitations": (
            "Declarations and file hashes only. No tensor/model/provenance/"
            "scientific/license/Hub validation; exclusive custody and "
            "independent release audit remain required."
        ),
    }
    with regular_handle(report, write=True) as out:
        try:
            destination.mkdir()
            for name in sorted(ALL_FILES):
                copy_file(source / name, destination / name, expected[name])
            check_directory(source)
            check_directory(destination)
            for name in ALL_FILES:
                require(
                    fingerprint(destination / name, expected[name]["bytes"]) == expected[name],
                    "Staged file changed",
                )
                require(
                    fingerprint(source / name, expected[name]["bytes"]) == expected[name],
                    "Source changed during staging",
                )
            require(
                read_bounded(destination / "release_manifest.json", MANIFEST_BYTES) == raw,
                "Manifest bytes changed",
            )
            result["status"] = "local_staging_only"
        except BaseException as exc:
            result["error_type"] = type(exc).__name__
            out.write((json.dumps(result, indent=2) + "\n").encode())
            out.flush()
            os.fsync(out.fileno())
            raise
        out.write((json.dumps(result, indent=2) + "\n").encode())
        out.flush()
        os.fsync(out.fileno())
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True)
    parser.add_argument("--destination", required=True)
    parser.add_argument("--report", required=True)
    args = parser.parse_args()
    result = stage(args.source, args.destination, args.report)
    print(result["status"], "release_ready=False")


if __name__ == "__main__":
    main()
