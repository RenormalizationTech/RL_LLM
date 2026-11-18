"""Import-safe CPU supervision. C1 native launch remains disabled pending review."""

import hashlib
import importlib.util
import json
import math
import os
import selectors
import signal
import stat
import subprocess
import sys
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

WORKSPACE = Path("/home/angkunwu/Documents/RL_LLM")
EXECUTION_APPROVAL = WORKSPACE / "results/reviews/t9_cpu_c1_execution_approval_v4.json"


PUBLICATION_RULE = "provisional_until_external_parent_exit0_whole_wall180_and_exact_refs"
PROTOCOL_PATH = (
    WORKSPACE
    / "artifacts/t9-cpu-recovery/c1-worker-implementation/source-publication-protocol-v2.json"
)
PROTOCOL_SHA256 = "8f09405a92747de4868c6612ef872112b7976dc302e2d8d7efb8578abf5f11c3"
SOURCE_FILES = (
    "tools/t9_cpu_recovery/c1_trainer_probe.py",
    "tools/t9_cpu_recovery/run_c1_trainer_probe.py",
    "tests/test_t9_cpu_c1_metadata.py",
    "tests/test_t9_cpu_c1_supervision.py",
)
INVOCATION_FIELDS = (
    "schema_version",
    "protocol",
    "gate_sha256",
    "source_sha256",
    "output_identity",
    "limits",
)
EVIDENCE_FIELDS = (
    "schema_version",
    "protocol",
    "gate_sha256",
    "invocation_ref",
    "output_identity",
    "status",
    "files",
    "recoverable",
    "committed_graph",
    "accepted_1024_profile_qualified",
    "publication_rule",
)
MARKER_FIELDS = (
    "schema_version",
    "protocol",
    "evidence_ref",
    "invocation_ref",
    "output_identity",
    "recoverable",
    "committed_graph",
    "publication_rule",
)
STATUS_FIELDS = (
    "schema_version",
    "protocol",
    "status",
    "gate_sha256",
    "invocation_ref",
    "output_identity",
    "evidence_ref",
    "marker_ref",
    "total_artifact_bytes",
    "post_publication_elapsed_ns",
    "publication_rule",
    "recoverable",
    "committed_graph",
)
SUPERVISION_FIELDS = (
    "schema_version",
    "child_exit",
    "reason",
    "diagnostic",
    "log_bytes",
    "elapsed_seconds",
    "child_reaped",
    "status",
    "output_device",
    "output_inode",
    "native_checkpoint_or_recovery_authority",
)
NATIVE_FIELDS = (
    "status",
    "train_calls",
    "native_updates",
    "native_generations",
    "full_B",
    "total_originals",
    "G4_ready_vectors",
    "G4_format_zero_slots",
    "judge_calls",
    "judge_cache_created",
    "all_adapter_gradients_finite",
    "observed_adapter_changes",
    "loss_hex",
    "native_metrics",
    "final_observation_ref",
    "actual_config_sha256",
    "G4_counts",
    "native_constructor_seed_sites_preserved",
    "native_repeat_sampler_generator_present",
    "recoverable",
    "committed_graph",
    "accepted_1024_profile_qualified",
    "RNG_replay_proven",
    "child_data_files",
)
REQUIRED_FILES = {
    "attempt.reserved",
    "invocation.json",
    "child.log",
    "supervision.json",
    "native-result.json",
}
REQUIRED_NATIVE_FILES = {
    "c1-config.json",
    "generation-config.json",
    "observer-events.json",
    "g4-ledger.sqlite",
    "public-task.json",
    "tokenizer.json",
    "tokenizer-spec.json",
    "pristine-base.safetensors",
    "constructor-exit-RNG.json",
    *(
        f"update{i}-{kind}.json"
        for i in (1, 2)
        for kind in ("originals", "G4-snapshot", "G4-vector")
    ),
}


def _require(condition, reason):
    if not condition:
        raise ValueError(reason)


def _encode(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("ascii")


def _decode(raw):
    _require(type(raw) is bytes and 0 < len(raw) <= 65536, "record_bound")

    def pairs(items):
        result = {}
        for key, value in items:
            _require(key not in result, "duplicate_key")
            result[key] = value
        return result

    def bad(value):
        raise ValueError("nonfinite_json:" + value)

    # Reject depth before the standard JSON parser can recurse on admitted bytes.
    depth = 0
    quoted = escaped = False
    for char in raw.decode("ascii", "strict"):
        if quoted:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                quoted = False
        elif char == '"':
            quoted = True
        elif char in "[{":
            depth += 1
            _require(depth <= 16, "record_depth")
        elif char in "]}":
            depth -= 1
    value = json.loads(raw, object_pairs_hook=pairs, parse_constant=bad)
    _require(type(value) is dict and _encode(value) == raw, "canonical_record")

    def bounded(item, depth=0):
        _require(depth <= 16, "record_depth")
        if type(item) is dict:
            for child in item.values():
                bounded(child, depth + 1)
        elif type(item) is list:
            for child in item:
                bounded(child, depth + 1)
        elif type(item) is float:
            _require(math.isfinite(item), "nonfinite_json")

    bounded(value)
    return value


def _fields(value, names):
    _require(type(value) is dict and set(value) == set(names), "closed_fields")


def _hash(value):
    _require(
        type(value) is str and len(value) == 64 and all(c in "0123456789abcdef" for c in value),
        "hash_type",
    )


def _ref(raw):
    _require(type(raw) is bytes, "immutable_bytes")
    return dict(bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest())


def _checked_ref(value, *, positive=True):
    _fields(value, ("bytes", "sha256"))
    _require(
        type(value["bytes"]) is int and int(positive) <= value["bytes"] <= 16777216, "ref_bytes"
    )
    _hash(value["sha256"])


def _checked_identity(value):
    _fields(value, ("device", "inode"))
    _require(type(value["device"]) is int and value["device"] >= 0, "device_type")
    _require(type(value["inode"]) is int and value["inode"] > 0, "inode_type")


def _safe_name(name):
    _require(type(name) is str and 0 < len(name) <= 512, "inventory_name")
    _require("\\" not in name and "\0" not in name, "inventory_name")
    parts = name.split("/")
    _require(len(parts) <= 4 and all(p not in ("", ".", "..") for p in parts), "inventory_name")


def _checked_inventory(value):
    _require(type(value) is dict and 0 < len(value) <= 256, "inventory_count")
    for name, reference in value.items():
        _safe_name(name)
        _require(name not in ("native-evidence.json", "COMPLETE"), "future_inventory_entry")
        _checked_ref(reference, positive=name != "child.log")


def _checked_sources(value):
    _fields(value, SOURCE_FILES)
    for expected in value.values():
        _hash(expected)


def _native_limits():
    return dict(
        attempts=1,
        wall_seconds=180,
        aggregate_bytes=16777216,
        log_bytes=1048576,
        failure_reserve_bytes=65536,
    )


def _deadline(started):
    _require(type(started) in (int, float) and math.isfinite(started), "attempt_clock")
    _require(0 <= time.monotonic() - started <= 180, "absolute_wall_limit")


def _validate_native(value, refs):
    _fields(value, NATIVE_FIELDS)
    _require(value["status"] == "native_compatibility_passed", "native_result_status")
    for name, exact in (
        ("train_calls", 1),
        ("native_updates", 2),
        ("native_generations", 2),
        ("full_B", 4),
        ("total_originals", 8),
        ("G4_ready_vectors", 2),
        ("G4_format_zero_slots", 8),
        ("judge_calls", 0),
        ("native_constructor_seed_sites_preserved", 2),
    ):
        _require(type(value[name]) is int and value[name] == exact, "native_result_counts")
    for name in (
        "judge_cache_created",
        "recoverable",
        "committed_graph",
        "accepted_1024_profile_qualified",
        "RNG_replay_proven",
        "native_repeat_sampler_generator_present",
    ):
        _require(value[name] is False, "native_authority_or_judge_claim")
    _require(value["all_adapter_gradients_finite"] is True, "native_finite_gradient_claim")
    changes = value["observed_adapter_changes"]
    _require(type(changes) is list and len(changes) <= 4, "changed_parameters")
    _require(all(type(s) is str and 0 < len(s) <= 512 for s in changes), "changed_parameters")
    _require(len(set(changes)) == len(changes), "changed_parameters")
    _require(type(value["loss_hex"]) is str and len(value["loss_hex"]) <= 64, "loss_hex")
    _require(math.isfinite(float.fromhex(value["loss_hex"])), "loss_finite")
    _require(type(value["native_metrics"]) is dict, "native_metrics")
    counts = dict(updates=2, snapshot_slots=8, parent_links=0, ready_slots=8, sealed_vectors=2)
    _fields(value["G4_counts"], counts)
    _require(
        all(type(v) is int for v in value["G4_counts"].values()) and value["G4_counts"] == counts,
        "native_G4_counts",
    )
    _hash(value["actual_config_sha256"])
    _checked_ref(value["final_observation_ref"])
    declared = value["child_data_files"]
    _checked_inventory(declared)
    _require(
        not (set(declared) & (REQUIRED_FILES | {"native-evidence.json", "COMPLETE"})),
        "native_declared_control_file",
    )
    _require(
        all(refs.get(name) == reference for name, reference in declared.items()),
        "native_declared_file_binding",
    )
    _require(REQUIRED_NATIVE_FILES <= set(refs), "required_native_files")
    _require(
        REQUIRED_NATIVE_FILES - {"g4-ledger.sqlite"} <= set(declared),
        "required_native_declarations",
    )
    _require(
        value["actual_config_sha256"] == refs["c1-config.json"]["sha256"], "actual_config_binding"
    )
    _require(value["final_observation_ref"] in declared.values(), "final_observation_binding")


def _validate_invocation(value, gate_sha256, sources, expected_identity):
    _fields(value, INVOCATION_FIELDS)
    _require(
        type(value["schema_version"]) is int and value["schema_version"] == 1, "invocation_version"
    )
    _require(value["protocol"] == "t9cpu-c1-invocation-v1", "invocation_protocol")
    _hash(gate_sha256)
    _checked_sources(sources)
    _checked_identity(expected_identity)
    _checked_identity(value["output_identity"])
    _checked_sources(value["source_sha256"])
    _hash(value["gate_sha256"])
    _require(
        value["gate_sha256"] == gate_sha256
        and value["source_sha256"] == sources
        and value["output_identity"] == expected_identity,
        "invocation_binding",
    )
    limits = _native_limits()
    _fields(value["limits"], limits)
    _require(
        all(type(v) is int for v in value["limits"].values()) and value["limits"] == limits,
        "invocation_limits",
    )


def validate_completed_publication(
    invocation_raw,
    evidence_raw,
    marker_raw,
    status_raw,
    *,
    parent_exit,
    parent_elapsed_ns,
    expected_gate_sha256,
    expected_source_sha256,
    expected_output_identity,
    artifacts,
):
    """Pure-byte consumer; outer exit/time and reserved identity are independent inputs.

    Local COMPLETE and evidence alone are provisional. The caller must retain the
    actual captured parent's exit/stdout/whole clock and independently settled
    complete owned file bytes. This does not grant checkpoint or graph authority.
    """
    _require(type(parent_exit) is int and parent_exit == 0, "outer_parent_exit")
    _require(
        type(parent_elapsed_ns) is int and 0 <= parent_elapsed_ns <= 180_000_000_000,
        "outer_parent_deadline",
    )
    invocation, evidence, marker, status = map(
        _decode, (invocation_raw, evidence_raw, marker_raw, status_raw)
    )
    _validate_invocation(
        invocation, expected_gate_sha256, expected_source_sha256, expected_output_identity
    )
    for record, fields, protocol in (
        (evidence, EVIDENCE_FIELDS, "t9cpu-c1-native-evidence-v2"),
        (marker, MARKER_FIELDS, "t9cpu-c1-completion-v2"),
        (status, STATUS_FIELDS, "t9cpu-c1-parent-publication-v1"),
    ):
        _fields(record, fields)
        _require(
            type(record["schema_version"]) is int and record["schema_version"] == 1,
            "publication_version",
        )
        _require(
            record["protocol"] == protocol and record["publication_rule"] == PUBLICATION_RULE,
            "publication_protocol",
        )
        _checked_identity(record["output_identity"])
        _require(record["output_identity"] == expected_output_identity, "owned_identity_binding")
        _checked_ref(record["invocation_ref"])
        _require(record["invocation_ref"] == _ref(invocation_raw), "invocation_ref_binding")
        _require(
            record["recoverable"] is False and record["committed_graph"] is False,
            "publication_authority",
        )
    for record in (evidence, status):
        _hash(record["gate_sha256"])
        _require(record["gate_sha256"] == expected_gate_sha256, "publication_gate")
    _require(
        evidence["status"] == "C1_native_compatibility_passed"
        and status["status"] == "passed"
        and evidence["accepted_1024_profile_qualified"] is False,
        "publication_status",
    )
    _checked_ref(marker["evidence_ref"])
    _checked_ref(status["evidence_ref"])
    _checked_ref(status["marker_ref"])
    _require(
        marker["evidence_ref"] == status["evidence_ref"] == _ref(evidence_raw)
        and status["marker_ref"] == _ref(marker_raw),
        "publication_refs",
    )
    post = status["post_publication_elapsed_ns"]
    _require(type(post) is int and 0 <= post <= parent_elapsed_ns, "post_publication_deadline")
    refs = evidence["files"]
    _checked_inventory(refs)
    _require(type(artifacts) is dict and set(artifacts) == set(refs), "inventory_coverage")
    _require(REQUIRED_FILES <= set(refs), "required_inventory")
    total = 0
    for name, raw in artifacts.items():
        _require(type(raw) is bytes and len(raw) <= 16777216, "artifact_bytes")
        total += len(raw)
        _require(total <= 16777216, "artifact_aggregate")
        _require(refs[name] == _ref(raw), "artifact_ref_binding")
    _require(
        artifacts["invocation.json"] == invocation_raw
        and artifacts["attempt.reserved"] == b"one-original\n",
        "reserved_invocation",
    )
    _require(
        not any(name.endswith(("failure.json", "forbidden-judge-cache.sqlite")) for name in refs),
        "failure_inventory",
    )
    _require(len(artifacts["child.log"]) <= 1048576, "child_log_bound")
    supervision = _decode(artifacts["supervision.json"])
    _fields(supervision, SUPERVISION_FIELDS)
    _require(
        type(supervision["schema_version"]) is int and supervision["schema_version"] == 1,
        "supervision_version",
    )
    _require(
        type(supervision["child_exit"]) is int
        and supervision["child_exit"] == 0
        and supervision["child_reaped"] is True
        and supervision["reason"] is None
        and supervision["diagnostic"] is None
        and supervision["status"] == "passed"
        and supervision["native_checkpoint_or_recovery_authority"] is False,
        "supervision_failed",
    )
    _checked_identity(dict(device=supervision["output_device"], inode=supervision["output_inode"]))
    _require(
        (supervision["output_device"], supervision["output_inode"])
        == (expected_output_identity["device"], expected_output_identity["inode"]),
        "supervision_identity",
    )
    _require(
        type(supervision["log_bytes"]) is int
        and supervision["log_bytes"] == len(artifacts["child.log"]),
        "supervision_log",
    )
    elapsed = supervision["elapsed_seconds"]
    _require(
        type(elapsed) in (int, float)
        and math.isfinite(elapsed)
        and 0 <= elapsed <= parent_elapsed_ns / 1e9,
        "supervision_elapsed",
    )
    _validate_native(_decode(artifacts["native-result.json"]), refs)
    total += len(evidence_raw) + len(marker_raw)
    _require(
        len(evidence_raw) + len(marker_raw) <= 65536 and total <= 16777216, "publication_aggregate"
    )
    _require(
        type(status["total_artifact_bytes"]) is int and status["total_artifact_bytes"] == total,
        "publication_total",
    )
    return evidence


@dataclass(frozen=True)
class Limits:
    wall_seconds: float = 180.0
    aggregate_bytes: int = 16 * 1024 * 1024
    log_bytes: int = 1024 * 1024
    failure_reserve_bytes: int = 65536

    def validate(self) -> None:
        if type(self.wall_seconds) not in (int, float) or not 0 < self.wall_seconds <= 180:
            raise ValueError("wall_limit")
        values = (self.aggregate_bytes, self.log_bytes, self.failure_reserve_bytes)
        if any(type(v) is not int or v <= 0 for v in values):
            raise ValueError("byte_limits")
        if self.aggregate_bytes > 16 * 1024 * 1024:
            raise ValueError("aggregate_limit")
        if self.log_bytes + self.failure_reserve_bytes >= self.aggregate_bytes:
            raise ValueError("reserve_limit")


def _identity(info: os.stat_result) -> tuple[int, int]:
    return info.st_dev, info.st_ino


def _directory(path: Path, expected: tuple[int, int] | None = None) -> int:
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    if expected is not None and _identity(os.fstat(fd)) != expected:
        os.close(fd)
        raise ValueError("output_identity_changed")
    return fd


def artifact_bytes(
    root: Path, *, max_entries: int = 256, expected_identity: tuple[int, int] | None = None
) -> int:
    """Count owned regular files without following a directory/file link race."""
    total = entries = 0

    def scan(fd: int) -> None:
        nonlocal total, entries
        with os.scandir(fd) as children:
            for entry in children:
                entries += 1
                if entries > max_entries:
                    raise ValueError("artifact_entry_limit")
                try:
                    info = os.stat(entry.name, dir_fd=fd, follow_symlinks=False)
                except FileNotFoundError:
                    continue  # A SQLite sidecar can disappear after directory listing.
                if stat.S_ISDIR(info.st_mode):
                    child_fd = os.open(
                        entry.name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=fd
                    )
                    try:
                        if _identity(os.fstat(child_fd)) != _identity(info):
                            raise ValueError("artifact_directory_changed")
                        scan(child_fd)
                    finally:
                        os.close(child_fd)
                elif stat.S_ISREG(info.st_mode):
                    total += info.st_size
                else:
                    raise ValueError("artifact_file_type")

    root_fd = _directory(root, expected_identity)
    try:
        scan(root_fd)
        if _identity(root.lstat()) != _identity(os.fstat(root_fd)):
            raise ValueError("output_identity_changed")
    finally:
        os.close(root_fd)
    return total


def _kill_owned_group(pid: int) -> bool:
    try:
        os.killpg(pid, signal.SIGKILL)
    except ProcessLookupError:
        return False
    return True


def supervise(
    command: Sequence[str],
    output: Path,
    limits: Limits,
    *,
    env: dict[str, str] | None = None,
    started: float | None = None,
    binding: dict | None = None,
) -> dict:
    """Fresh attempt, bounded cooperative output and cleanup of its process group.

    Byte polling complements the future child's writer budget; this is not OS
    hard aggregate disk enforcement or protection against same-account attackers.
    Only the directly launched child is wait/reaped; surviving group members are
    killed, with zombie adoption/reaping belonging to their system parent.
    """
    limits.validate()
    if type(command) not in (list, tuple) or not command:
        raise ValueError("command")
    command = tuple(command)
    if any(type(part) is not str or not part for part in command):
        raise ValueError("command")
    started = time.monotonic() if started is None else started
    _deadline(started)
    output.mkdir(exist_ok=False)
    root_fd = _directory(output)
    identity = _identity(os.fstat(root_fd))
    deadline = started + limits.wall_seconds
    process = None
    written = 0
    reason = diagnostic = exit_code = None
    try:
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW
        with os.fdopen(os.open("attempt.reserved", flags, 0o600, dir_fd=root_fd), "wb") as handle:
            handle.write(b"one-original\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.fsync(root_fd)
        parent_fd = _directory(output.parent)
        try:
            os.fsync(parent_fd)
        finally:
            os.close(parent_fd)
        if binding is not None:
            _fields(binding, ("gate_sha256", "source_sha256"))
            invocation = dict(
                schema_version=1,
                protocol="t9cpu-c1-invocation-v1",
                **binding,
                output_identity=dict(device=identity[0], inode=identity[1]),
                limits=_native_limits(),
            )
            _validate_invocation(
                invocation,
                binding["gate_sha256"],
                binding["source_sha256"],
                invocation["output_identity"],
            )
            _deadline(started)
            with os.fdopen(
                os.open("invocation.json", flags, 0o600, dir_fd=root_fd), "wb"
            ) as handle:
                handle.write(_encode(invocation))
                handle.flush()
                os.fsync(handle.fileno())
            os.fsync(root_fd)
        artifact_bytes(output, expected_identity=identity)
        _deadline(started)
        with os.fdopen(os.open("child.log", flags, 0o600, dir_fd=root_fd), "wb") as log:
            child_env = None if env is None else dict(env)
            if child_env is not None:
                child_env["C1_OUTPUT_IDENTITY"] = f"{identity[0]}:{identity[1]}"
                child_env["C1_SUPERVISOR_PID"] = str(os.getpid())
            _deadline(started)
            process = subprocess.Popen(
                list(command),
                env=child_env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            assert process.stdout is not None
            os.set_blocking(process.stdout.fileno(), False)
            with selectors.DefaultSelector() as selector:
                selector.register(process.stdout, selectors.EVENT_READ)
                while selector.get_map() or process.poll() is None:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        reason = "absolute_wall_limit"
                        break
                    if (
                        artifact_bytes(output, expected_identity=identity)
                        > limits.aggregate_bytes - limits.failure_reserve_bytes
                    ):
                        reason = "aggregate_byte_limit"
                        break
                    for key, _ in selector.select(min(0.05, remaining)):
                        chunk = os.read(key.fileobj.fileno(), 8192)
                        if not chunk:
                            selector.unregister(key.fileobj)
                            continue
                        available = limits.log_bytes - written
                        kept = chunk[: max(0, available)]
                        log.write(kept)
                        log.flush()
                        written += len(kept)
                        if len(chunk) > available:
                            reason = "log_byte_limit"
                            break
                    if reason:
                        break
                    if not selector.get_map() and process.poll() is None:
                        time.sleep(min(0.01, max(0, deadline - time.monotonic())))
            if reason:
                _kill_owned_group(process.pid)
            try:
                exit_code = process.wait(timeout=max(0.001, deadline - time.monotonic()))
            except subprocess.TimeoutExpired:
                reason = "absolute_wall_limit"
                _kill_owned_group(process.pid)
                exit_code = process.wait(timeout=5)
            # Leader has been reaped. Any remaining group is unexpected and must
            # be stopped even if it closed all inherited output descriptors.
            if _kill_owned_group(process.pid):
                reason = reason or "owned_descendants_after_leader"
            process.stdout.close()
        if (
            artifact_bytes(output, expected_identity=identity)
            > limits.aggregate_bytes - limits.failure_reserve_bytes
        ):
            reason = reason or "aggregate_byte_limit"
    except (OSError, ValueError) as exc:
        reason = reason or "supervision_integrity_error"
        diagnostic = (type(exc).__name__ + ": " + str(exc))[:512]
    finally:
        if process is not None:
            _kill_owned_group(process.pid)
            if process.poll() is None:
                process.wait(timeout=5)
            exit_code = process.returncode
            if process.stdout is not None:
                process.stdout.close()
        result = {
            "schema_version": 1,
            "child_exit": exit_code,
            "reason": reason,
            "diagnostic": diagnostic,
            "log_bytes": written,
            "elapsed_seconds": time.monotonic() - started,
            "child_reaped": process is not None and process.poll() is not None,
            "status": "passed"
            if exit_code == 0 and reason is None
            else "failed_original_preserved",
            "output_device": identity[0],
            "output_inode": identity[1],
            "native_checkpoint_or_recovery_authority": False,
        }
        try:
            payload = json.dumps(
                result, sort_keys=True, separators=(",", ":"), allow_nan=False
            ).encode("ascii")
            if len(payload) > limits.failure_reserve_bytes:
                raise ValueError("supervision_outcome_bound")
            flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW
            with os.fdopen(
                os.open("supervision.json", flags, 0o600, dir_fd=root_fd), "wb"
            ) as handle:
                handle.write(payload)
                handle.flush()
                os.fsync(handle.fileno())
            os.fsync(root_fd)
            parent_fd = _directory(output.parent)
            try:
                os.fsync(parent_fd)
            finally:
                os.close(parent_fd)
        except (OSError, ValueError) as exc:
            result["status"] = "failed_original_preserved"
            result["reason"] = "supervision_outcome_not_persisted"
            result["diagnostic"] = (type(exc).__name__ + ": " + str(exc))[:512]
        finally:
            os.close(root_fd)
    return result


def _worker_module():
    """Load only the separately pinned sibling source, without workspace sys.path."""
    path = Path(__file__).with_name("c1_trainer_probe.py")
    spec = importlib.util.spec_from_file_location("_c1_source_worker", path)
    if spec is None or spec.loader is None:
        raise RuntimeError("worker_source_loader")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def launch_environment():
    worker = _worker_module()
    # Allowlist excludes inherited Python paths, provider secrets and CUDA settings.
    env = {
        key: os.environ[key] for key in ("PATH", "LANG", "LC_ALL", "TMPDIR") if key in os.environ
    }
    env.update(worker.CPU_ENV)
    return env


def _native_verdict(output, result, gate_sha256, *, started, expected_invocation_raw):
    """Finalize settled byte evidence only; this is not graph/checkpoint authority."""
    _deadline(started)
    identity = (result["output_device"], result["output_inode"])
    root_fd = _directory(output, identity)
    try:
        if result["status"] != "passed":
            raise ValueError("child_supervision_failed")
        flags = os.O_RDONLY | os.O_NOFOLLOW
        with os.fdopen(os.open("native-result.json", flags, dir_fd=root_fd), "rb") as handle:
            raw = handle.read(65537)
        if not 0 < len(raw) <= 65536:
            raise ValueError("native_result_bound")
        value = _decode(raw)
        invocation = _decode(expected_invocation_raw)
        _validate_invocation(
            invocation,
            gate_sha256,
            invocation["source_sha256"],
            dict(device=identity[0], inode=identity[1]),
        )
        if "failure.json" in os.listdir(root_fd) or "forbidden-judge-cache.sqlite" in os.listdir(
            root_fd
        ):
            raise ValueError("native_failure_or_cache_file")
        refs = {}

        def scan(fd, prefix="", depth=0):
            if depth > 3:
                raise ValueError("final_artifact_depth")
            for name in sorted(os.listdir(fd)):
                _deadline(started)
                info = os.stat(name, dir_fd=fd, follow_symlinks=False)
                full = prefix + name
                if stat.S_ISDIR(info.st_mode):
                    child = os.open(name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=fd)
                    try:
                        if _identity(os.fstat(child)) != _identity(info):
                            raise ValueError("final_directory_identity")
                        scan(child, full + "/", depth + 1)
                    finally:
                        os.close(child)
                elif stat.S_ISREG(info.st_mode):
                    if len(refs) >= 256 or info.st_size > 16 * 1024 * 1024:
                        raise ValueError("final_file_bound")
                    digest = hashlib.sha256()
                    count = 0
                    with os.fdopen(os.open(name, flags, dir_fd=fd), "rb") as handle:
                        while chunk := handle.read(65536):
                            _deadline(started)
                            count += len(chunk)
                            if count > 16 * 1024 * 1024:
                                raise ValueError("final_file_changed")
                            digest.update(chunk)
                        if (
                            _identity(os.fstat(handle.fileno())) != _identity(info)
                            or count != info.st_size
                        ):
                            raise ValueError("final_file_identity")
                    refs[full] = {"bytes": count, "sha256": digest.hexdigest()}
                else:
                    raise ValueError("final_artifact_type")

        scan(root_fd)
        _checked_inventory(refs)
        _require(REQUIRED_FILES <= set(refs), "required_inventory")
        _require(
            refs["invocation.json"] == _ref(expected_invocation_raw), "reserved_invocation_binding"
        )
        _validate_native(value, refs)
        body = dict(
            schema_version=1,
            protocol="t9cpu-c1-native-evidence-v2",
            gate_sha256=gate_sha256,
            invocation_ref=_ref(expected_invocation_raw),
            output_identity=invocation["output_identity"],
            status="C1_native_compatibility_passed",
            files=refs,
            recoverable=False,
            committed_graph=False,
            accepted_1024_profile_qualified=False,
            publication_rule=PUBLICATION_RULE,
        )
        payload = _encode(body)
        marker = _encode(
            dict(
                schema_version=1,
                protocol="t9cpu-c1-completion-v2",
                evidence_ref=_ref(payload),
                invocation_ref=_ref(expected_invocation_raw),
                output_identity=invocation["output_identity"],
                recoverable=False,
                committed_graph=False,
                publication_rule=PUBLICATION_RULE,
            )
        )
        if (
            len(payload) + len(marker) > 65536
            or sum(r["bytes"] for r in refs.values()) + len(payload) + len(marker)
            > 16 * 1024 * 1024
        ):
            raise ValueError("final_aggregate_byte_limit")
        _directory_fd = _directory(output, identity)
        os.close(_directory_fd)
        for name, data in (("native-evidence.json", payload), ("COMPLETE", marker)):
            _deadline(started)
            with os.fdopen(
                os.open(
                    name,
                    os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
                    0o600,
                    dir_fd=root_fd,
                ),
                "wb",
            ) as handle:
                handle.write(data)
                handle.flush()
                os.fsync(handle.fileno())
            os.fsync(root_fd)
            checked = _directory(output, identity)
            os.close(checked)
            _deadline(started)
        return dict(
            schema_version=1,
            protocol="t9cpu-c1-parent-publication-v1",
            status="passed",
            gate_sha256=gate_sha256,
            invocation_ref=_ref(expected_invocation_raw),
            output_identity=invocation["output_identity"],
            evidence_ref=_ref(payload),
            marker_ref=_ref(marker),
            total_artifact_bytes=sum(r["bytes"] for r in refs.values())
            + len(payload)
            + len(marker),
            post_publication_elapsed_ns=int((time.monotonic() - started) * 1e9),
            publication_rule=PUBLICATION_RULE,
            recoverable=False,
            committed_graph=False,
        )
    finally:
        os.close(root_fd)


def main() -> None:
    started = time.monotonic()
    # Read source pins before importing even the import-safe sibling. Source and
    # execution approval are independent; absence of the latter creates no output.
    workspace = WORKSPACE
    gate_path = EXECUTION_APPROVAL
    with gate_path.open("rb") as handle:
        raw = handle.read(1048577)
    if not 0 < len(raw) <= 1048576:
        raise ValueError("execution_gate_bound")
    gate = json.loads(raw)
    if gate.get("decision") != "approve_one_C1_CPU_native_trainer_original":
        raise ValueError("execution_gate_decision")
    worker_path = workspace / "tools/t9_cpu_recovery/c1_trainer_probe.py"
    if hashlib.sha256(worker_path.read_bytes()).hexdigest() != gate.get("source_sha256", {}).get(
        str(worker_path.relative_to(workspace))
    ):
        raise ValueError("worker_source_pin_before_import")
    if hashlib.sha256(Path(__file__).read_bytes()).hexdigest() != gate.get("source_sha256", {}).get(
        str(Path(__file__).relative_to(workspace))
    ):
        raise ValueError("supervisor_source_pin")
    worker = _worker_module()
    context = worker.launch_preflight()
    if worker.OUTPUT.exists():
        raise FileExistsError(worker.OUTPUT)
    command = [
        str(worker.ENVIRONMENT / "bin/python"),
        "-I",
        "-B",
        "-u",
        str(worker.WORKSPACE / "tools/t9_cpu_recovery/c1_trainer_probe.py"),
    ]
    env = launch_environment()
    env["C1_APPROVAL_SHA256"] = context["gate_sha256"]
    _deadline(started)
    result = supervise(
        command,
        worker.OUTPUT,
        Limits(),
        env=env,
        started=started,
        binding=dict(
            gate_sha256=context["gate_sha256"], source_sha256=context["gate"]["source_sha256"]
        ),
    )
    if result["status"] != "passed":
        print(json.dumps(result, sort_keys=True, separators=(",", ":")))
        raise SystemExit(1)
    try:
        _deadline(started)
        # The parent owns these captured reservation bytes/identity, not a child assertion.
        fd = _directory(worker.OUTPUT, (result["output_device"], result["output_inode"]))
        try:
            with os.fdopen(
                os.open("invocation.json", os.O_RDONLY | os.O_NOFOLLOW, dir_fd=fd), "rb"
            ) as handle:
                invocation_raw = handle.read(65537)
        finally:
            os.close(fd)
        verdict = _native_verdict(
            worker.OUTPUT,
            result,
            context["gate_sha256"],
            started=started,
            expected_invocation_raw=invocation_raw,
        )
        _deadline(started)
    except (OSError, ValueError, TypeError, KeyError) as exc:
        # Keep the process outcome immutable and record failed native assessment
        # separately. A clean child exit alone never publishes COMPLETE.
        fd = _directory(worker.OUTPUT, (result["output_device"], result["output_inode"]))
        try:
            payload = json.dumps(
                dict(
                    status="failed_original_preserved",
                    stage="native_evidence",
                    error_type=type(exc).__name__,
                    diagnostic=str(exc)[:512],
                    recoverable=False,
                    committed_graph=False,
                ),
                sort_keys=True,
                separators=(",", ":"),
            ).encode("ascii")
            flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW
            with os.fdopen(
                os.open("native-verdict-failure.json", flags, 0o600, dir_fd=fd), "wb"
            ) as handle:
                handle.write(payload)
                handle.flush()
                os.fsync(handle.fileno())
            os.fsync(fd)
        finally:
            os.close(fd)
        raise
    _deadline(started)
    sys.stdout.write(_encode(verdict).decode("ascii"))
    sys.stdout.flush()
    _deadline(started)


if __name__ == "__main__":
    main()
