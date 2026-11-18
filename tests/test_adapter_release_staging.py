"""Synthetic packaging bytes only: no trained adapters or remote operations."""

import copy
import hashlib
import importlib.util
import json
from pathlib import Path

import pytest

TOOL = Path(__file__).resolve().parents[1] / "tools/stage_adapter_release.py"
SPEC = importlib.util.spec_from_file_location("local_adapter_staging", TOOL)
staging = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(staging)


def package(tmp_path, branch="rlvr", config_update=None):
    source = tmp_path / "source"
    source.mkdir()
    config = dict(
        peft_type="LORA",
        inference_mode=True,
        r=8,
        target_modules=["q_proj", "v_proj"],
        task_type="CAUSAL_LM",
        bias="none",
    )
    config.update(config_update or {})
    payload = {
        "adapter_config.json": json.dumps(config).encode(),
        "adapter_model.safetensors": b"DUMMY NOT TRAINED OR VALID SAFETENSORS",
        "README.md": b"Synthetic fixture; never upload.\n",
        "LICENSE": b"Synthetic fixture\n",
        "reproduce.json": b'{"synthetic":true}',
        "evaluation_summary.json": b'{"synthetic":true,"measured_quality":null}',
    }
    for name, raw in payload.items():
        (source / name).write_bytes(raw)
    digest = "abc123" * 10 + "abcd"
    pins = {
        name: dict(bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest())
        for name, raw in payload.items()
    }
    manifest = dict(
        schema_version=1,
        branch=branch,
        repo_id="synthetic/example",
        private=True,
        base_model=dict(repo_id="synthetic/base", revision="abc123" * 6 + "abcd"),
        training=dict(
            run_id="synthetic-run",
            checkpoint="step-2",
            code_sha256=digest,
            config_sha256=digest,
            initial_adapter_sha256=digest,
        ),
        tokenizer=dict(revision="abc123" * 6 + "abcd", template_sha256=digest),
        data=dict(protocol_sha256=digest, content_sha256=digest),
        evaluation=dict(
            protocol_sha256=digest, summary_sha256=pins["evaluation_summary.json"]["sha256"]
        ),
        judge=None
        if branch == "rlvr"
        else dict(condition_sha256=digest, calibration_acceptance_sha256=digest),
        files=pins,
    )
    (source / "release_manifest.json").write_text(json.dumps(manifest))
    return source, manifest


def write_manifest(source, manifest):
    (source / "release_manifest.json").write_text(json.dumps(manifest))


@pytest.mark.parametrize("branch", ["rlvr", "rlaif"])
def test_exact_flat_copy_and_declaration_only_status(tmp_path, branch):
    source, _ = package(tmp_path, branch)
    destination, report = tmp_path / "staged", tmp_path / "report.json"
    result = staging.stage(source, destination, report)
    assert result["status"] == "local_staging_only" and result["release_ready"] is False
    assert set(p.name for p in destination.iterdir()) == staging.ALL_FILES
    for name in staging.ALL_FILES:
        assert (source / name).read_bytes() == (destination / name).read_bytes()
    assert json.loads(report.read_bytes()) == result
    with pytest.raises(ValueError):
        staging.stage(source, destination, report)


@pytest.mark.parametrize(
    "mutation",
    [
        "bool-size",
        "bad-hash",
        "missing-judge",
        "rlvr-judge",
        "revision",
        "extra",
        "nested-name",
        "evaluation",
        "bool-version",
    ],
)
def test_manifest_failures_write_nothing(tmp_path, mutation):
    source, manifest = package(tmp_path)
    if mutation == "bool-size":
        manifest["files"]["README.md"]["bytes"] = True
    elif mutation == "bad-hash":
        manifest["files"]["README.md"]["sha256"] = "f" * 64
    elif mutation == "missing-judge":
        manifest["branch"] = "rlaif"
    elif mutation == "rlvr-judge":
        manifest["judge"] = {}
    elif mutation == "revision":
        manifest["base_model"]["revision"] = "main"
    elif mutation == "extra":
        manifest["unexpected"] = "private-state"
    elif mutation == "nested-name":
        manifest["files"]["../README.md"] = manifest["files"].pop("README.md")
    elif mutation == "evaluation":
        manifest["evaluation"]["summary_sha256"] = "f" * 64
    else:
        manifest["schema_version"] = True
    write_manifest(source, manifest)
    with pytest.raises(ValueError):
        staging.stage(source, tmp_path / "staged", tmp_path / "report.json")
    assert not (tmp_path / "staged").exists() and not (tmp_path / "report.json").exists()


@pytest.mark.parametrize(
    "update",
    [
        {"r": True},
        {"r": 257},
        {"target_modules": "q.*"},
        {"bias": "all"},
        {"bias": "lora_only"},
        {"modules_to_save": ["lm_head"]},
        {"modules_to_save": {}},
        {"use_dora": True},
        {"use_rslora": True},
        {"use_qalora": True},
        {"lora_bias": True},
        {"trainable_token_indices": [0]},
        {"target_parameters": ["w"]},
        {"rank_pattern": {"q_proj": 4}},
        {"layer_replication": [[0, 1]]},
    ],
)
def test_unsupported_peft_state(tmp_path, update):
    source, _ = package(tmp_path, config_update=update)
    with pytest.raises(ValueError):
        staging.stage(source, tmp_path / "staged", tmp_path / "report.json")


@pytest.mark.parametrize(
    "mode",
    [
        "extra-file",
        "extra-dir",
        "file-link",
        "source-link",
        "parent-link",
        "nested-destination",
        "nested-report",
    ],
)
def test_paths_and_exact_allowlist(tmp_path, mode):
    source, _ = package(tmp_path)
    destination, report = tmp_path / "staged", tmp_path / "report.json"
    if mode == "extra-file":
        (source / ".env").write_text("dummy secret")
    elif mode == "extra-dir":
        (source / "optimizer").mkdir()
    elif mode == "file-link":
        (source / "LICENSE").unlink()
        (source / "LICENSE").symlink_to(source / "README.md")
    elif mode == "source-link":
        alias = tmp_path / "alias"
        alias.symlink_to(source, target_is_directory=True)
        source = alias
    elif mode == "parent-link":
        alias = tmp_path / "alias"
        alias.symlink_to(tmp_path, target_is_directory=True)
        destination = alias / "staged"
    elif mode == "nested-destination":
        destination = source / "staged"
    else:
        report = source / "report.json"
    with pytest.raises(ValueError):
        staging.stage(source, destination, report)


def test_duplicate_escaped_json_and_nonfinite_rejected():
    for raw in [b'{"a":1,"\\u0061":2}', b'{"x":NaN}', b'{"x":Infinity}']:
        with pytest.raises(ValueError):
            staging.decode(raw)


def test_numeric_limits_and_one_over():
    assert staging.MANIFEST_BYTES == 262144 and staging.METADATA_BYTES == 1048576
    assert staging.ADAPTER_BYTES == 2147483648 and staging.CHUNK_BYTES == 1048576
    config = dict(
        peft_type="LORA",
        inference_mode=True,
        r=256,
        target_modules=["a" * 128],
        task_type="CAUSAL_LM",
        bias="none",
    )
    staging.validate_config(config)
    for field, value in [
        ("r", 257),
        ("target_modules", ["a" * 129]),
        ("target_modules", ["m" + str(i) for i in range(65)]),
    ]:
        changed = copy.deepcopy(config)
        changed[field] = value
        with pytest.raises(ValueError):
            staging.validate_config(changed)


def test_file_size_declaration_limits(tmp_path):
    _, manifest = package(tmp_path)
    for name, bound in [
        ("adapter_model.safetensors", staging.ADAPTER_BYTES),
        ("README.md", staging.METADATA_BYTES),
    ]:
        valid = copy.deepcopy(manifest)
        valid["files"][name]["bytes"] = bound
        staging.validate_manifest(valid)
        valid["files"][name]["bytes"] += 1
        with pytest.raises(ValueError):
            staging.validate_manifest(valid)


@pytest.mark.parametrize("bound", [staging.MANIFEST_BYTES, staging.METADATA_BYTES])
def test_bounded_metadata_exact_and_one_over(tmp_path, bound):
    p = tmp_path / "data"
    p.write_bytes(b"x" * bound)
    assert len(staging.read_bounded(p, bound)) == bound
    p.write_bytes(b"x" * (bound + 1))
    with pytest.raises(ValueError):
        staging.read_bounded(p, bound)


def test_destination_mutation_cannot_receive_success(tmp_path, monkeypatch):
    source, _ = package(tmp_path)
    original = staging.copy_file

    def changed(src, dst, expected):
        original(src, dst, expected)
        if dst.name == "README.md":
            dst.write_bytes(b"CHANGED AFTER COPY")

    monkeypatch.setattr(staging, "copy_file", changed)
    with pytest.raises(ValueError):
        staging.stage(source, tmp_path / "staged", tmp_path / "report.json")
    assert json.loads((tmp_path / "report.json").read_bytes())["status"] == "failed_partial_staging"


def test_changed_source_retains_failed_partial_evidence(tmp_path, monkeypatch):
    source, _ = package(tmp_path)
    original = staging.copy_file

    def changed(src, dst, expected):
        if src.name == "README.md":
            src.write_bytes(b"MUTATED")
        return original(src, dst, expected)

    monkeypatch.setattr(staging, "copy_file", changed)
    with pytest.raises(ValueError):
        staging.stage(source, tmp_path / "staged", tmp_path / "report.json")
    report = json.loads((tmp_path / "report.json").read_bytes())
    assert report["status"] == "failed_partial_staging" and report["release_ready"] is False
    assert (tmp_path / "staged").is_dir()


@pytest.mark.parametrize(
    "update",
    [
        {"new_state_extension": True},
        {"alora_invocation_tokens": [12]},
        {"arrow_config": {}},
        {"corda_config": {}},
        {"eva_config": {}},
        {"loftq_config": {"loftq_bits": 4}},
        {"ensure_weight_tying": True},
        {"fan_in_fan_out": True},
        {"init_lora_weights": "pissa"},
    ],
)
def test_unreviewed_or_base_altering_extension(tmp_path, update):
    source, _ = package(tmp_path, config_update=update)
    with pytest.raises(ValueError):
        staging.stage(source, tmp_path / "staged", tmp_path / "report.json")
