"""Owned-file CPU supervision. Importing this module never runs the solver."""

import hashlib
import json
import math
import os
import re
import selectors
import signal
import stat
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path("/home/angkunwu/Documents/RL_LLM")
ENV = ROOT / ".venv-judge-fixture-s2c-core-v3"
BASE = ROOT / "artifacts/judge-fixtures/s2c/operational-v1"
EXECUTION = ROOT / "results/reviews/judge_fixture_s2c_operational_execution_approval.json"
IMPLEMENTATION = (
    ROOT / "results/reviews/judge_fixture_s2c_operational_runner_implementation_approval_v5.json"
)
SOURCE_ACCEPTANCE = ROOT / "results/reviews/judge_fixture_s2c_operational_source_acceptance.json"
HANDOFF = ROOT / "artifacts/judge-fixtures/s2c/implementation/handoff-v3.json"
ACCEPTANCE = ROOT / "results/reviews/judge_fixture_s2c_acceptance.json"
LIMITS = dict(
    wall_seconds=180,
    cpu_seconds=120,
    address_space_bytes=536870912,
    file_bytes=16777216,
    input_bytes=4194304,
    proof_bytes=8388608,
    aggregate_bytes=134217728,
    log_bytes=1048576,
    failure_reserve_bytes=65536,
)
SOURCES = (
    "tools/judge_fixture_solver/__init__.py",
    "tools/judge_fixture_solver/run_abstract.py",
    "tools/judge_fixture_solver/child_abstract.py",
    "tests/test_fixture_solver_supervision.py",
)
CASES = ("five_groups_panel", "six_groups_saturation", "zero")
CPU_ENV = dict(
    CUDA_VISIBLE_DEVICES="-1",
    ROCR_VISIBLE_DEVICES="-1",
    HF_HUB_OFFLINE="1",
    TRANSFORMERS_OFFLINE="1",
    HF_DATASETS_OFFLINE="1",
    HF_HUB_DISABLE_TELEMETRY="1",
    OMP_NUM_THREADS="1",
    MKL_NUM_THREADS="1",
    OPENBLAS_NUM_THREADS="1",
    NUMEXPR_NUM_THREADS="1",
    TOKENIZERS_PARALLELISM="false",
    PATH="/usr/bin:/bin",
    LC_ALL="C.UTF-8",
    TZ="UTC",
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def C(value):
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    ).encode("utf-8")


def sha(raw):
    require(type(raw) is bytes, "immutable_bytes")
    return hashlib.sha256(raw).hexdigest()


def ref(raw):
    return {"bytes": len(raw), "sha256": sha(raw)}


def H(kind, raw):
    domain = {
        "input": "fixture-s2c-input-v2",
        "local": "fixture-s2c-local-proof-v2",
        "family": "fixture-s2c-family-proof-v2",
        "summary": "fixture-s2c-summary-v2",
    }[kind]
    return sha(domain.encode("ascii") + b"\0" + raw)


def _pairs(items):
    value = {}
    for key, item in items:
        require(key not in value, "duplicate_key")
        value[key] = item
    return value


def decode(raw, limit=65536, *, canonical=True):
    require(type(raw) is bytes and 0 < len(raw) <= limit, "record_byte_limit")
    text = raw.decode("utf-8", "strict")
    quoted = escaped = False
    depth = 0
    for character in text:
        if quoted:
            if escaped:
                escaped = False
            elif character == "\\":
                escaped = True
            elif character == '"':
                quoted = False
        elif character == '"':
            quoted = True
        elif character in "[{":
            depth += 1
            require(depth <= 16, "record_depth_limit")
        elif character in "]}":
            depth -= 1

    def bad(_):
        raise ValueError("nonfinite_number")

    def integer(token):
        require(len(token.removeprefix("-")) <= 20, "record_integer_limit")
        return int(token)

    def floating(token):
        value = float(token)
        require(math.isfinite(value), "nonfinite_number")
        return value

    value = json.loads(
        text, object_pairs_hook=_pairs, parse_int=integer, parse_float=floating, parse_constant=bad
    )
    require(type(value) is dict and (not canonical or C(value) == raw), "canonical_record")
    return value


def read_bytes(path, limit):
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    try:
        info = os.fstat(fd)
        require(stat.S_ISREG(info.st_mode) and 0 < info.st_size <= limit, "file_type_or_limit")
        with os.fdopen(fd, "rb", closefd=False) as handle:
            raw = handle.read(limit + 1)
        require(0 < len(raw) <= limit and len(raw) == info.st_size, "file_changed_or_limit")
        return raw
    finally:
        os.close(fd)


def identity(info):
    return {"device": info.st_dev, "inode": info.st_ino}


def file_ref_at(directory_fd, name, maximum):
    fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW, dir_fd=directory_fd)
    try:
        info = os.fstat(fd)
        require(
            stat.S_ISREG(info.st_mode) and 0 <= info.st_size <= maximum,
            "artifact_file_type_or_limit",
        )
        hasher = hashlib.sha256()
        total = 0
        while True:
            chunk = os.read(fd, 65536)
            if not chunk:
                break
            total += len(chunk)
            require(total <= maximum, "artifact_byte_limit")
            hasher.update(chunk)
        require(total == info.st_size, "artifact_changed")
        return {"bytes": total, "sha256": hasher.hexdigest()}
    finally:
        os.close(fd)


class Directory:
    """A freshly created owned directory, with no-follow fd-relative operations."""

    def __init__(self, path):
        self.path = Path(path)
        self.path.mkdir(exist_ok=False)
        self.fd = os.open(self.path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        self.identity = identity(os.fstat(self.fd))

    def check(self):
        info = self.path.lstat()
        require(
            stat.S_ISDIR(info.st_mode) and identity(info) == self.identity,
            "output_identity_changed",
        )

    def write(self, name, raw, maximum):
        self.check()
        require(
            type(name) is str
            and name not in ("", ".", "..")
            and "/" not in name
            and "\\" not in name,
            "flat_name",
        )
        require(type(raw) is bytes and 0 < len(raw) <= maximum, "write_byte_limit")
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW
        with os.fdopen(os.open(name, flags, 0o600, dir_fd=self.fd), "wb") as handle:
            handle.write(raw)
            handle.flush()
            os.fsync(handle.fileno())
        os.fsync(self.fd)
        self.check()
        return ref(raw)

    def read(self, name, maximum):
        self.check()
        require("/" not in name and "\\" not in name and name not in ("", ".", ".."), "flat_name")
        fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW, dir_fd=self.fd)
        try:
            info = os.fstat(fd)
            require(stat.S_ISREG(info.st_mode) and 0 < info.st_size <= maximum, "read_file_bound")
            with os.fdopen(fd, "rb", closefd=False) as handle:
                raw = handle.read(maximum + 1)
            require(len(raw) == info.st_size and len(raw) <= maximum, "read_file_changed")
            self.check()
            return raw
        finally:
            os.close(fd)

    @classmethod
    def attach(cls, path, expected):
        keys(expected, ("device", "inode"))
        require(
            type(expected["device"]) is int
            and expected["device"] >= 0
            and type(expected["inode"]) is int
            and expected["inode"] > 0,
            "directory_identity",
        )
        value = object.__new__(cls)
        value.path = Path(path)
        value.fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        value.identity = dict(expected)
        try:
            require(identity(os.fstat(value.fd)) == expected, "directory_identity_changed")
            value.check()
        except BaseException:
            os.close(value.fd)
            raise
        return value

    def inventory(self):
        self.check()
        result = {}
        with os.scandir(self.fd) as entries:
            for entry in entries:
                require(len(result) < 256, "entry_limit")
                info = os.stat(entry.name, dir_fd=self.fd, follow_symlinks=False)
                require(stat.S_ISREG(info.st_mode), "nonregular_artifact")
                require(info.st_size <= LIMITS["aggregate_bytes"], "artifact_byte_limit")
                result[entry.name] = file_ref_at(self.fd, entry.name, LIMITS["aggregate_bytes"])
        self.check()
        return dict(sorted(result.items()))

    def size(self):
        """Monitoring count avoids re-reading active log contents."""
        self.check()
        total = 0
        with os.scandir(self.fd) as entries:
            count = 0
            for entry in entries:
                count += 1
                require(count <= 256, "entry_limit")
                try:
                    info = os.stat(entry.name, dir_fd=self.fd, follow_symlinks=False)
                except FileNotFoundError:
                    continue
                require(stat.S_ISREG(info.st_mode), "nonregular_artifact")
                total += info.st_size
        self.check()
        return total

    def close(self):
        os.close(self.fd)


def kill_group(pid):
    try:
        os.killpg(pid, signal.SIGKILL)
    except ProcessLookupError:
        return False
    return True


def run_command(command, output, control, started, *, wall=180, log_cap=1048576, env=None):
    """Only harmless commands in pre-launch tests; gated main supplies exact child."""
    require(type(wall) in (int, float) and 0 < wall <= 180, "wall_limit")
    require(type(log_cap) is int and 0 < log_cap <= LIMITS["log_bytes"], "log_limit")
    process = None
    reason = None
    diagnostic = None
    log_bytes = 0
    group_cleanup = False
    deadline = started + wall
    try:
        output.check()
        control.check()
        require(time.monotonic() < deadline, "absolute_wall_limit")
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW
        with os.fdopen(os.open("child.log", flags, 0o600, dir_fd=output.fd), "wb") as log:
            try:
                process = subprocess.Popen(
                    command,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    env=env,
                    start_new_session=True,
                )
            except OSError:
                reason = "spawn_failure"
                raise
            require(process.stdout is not None, "missing_stdout")
            os.set_blocking(process.stdout.fileno(), False)
            with selectors.DefaultSelector() as selector:
                selector.register(process.stdout, selectors.EVENT_READ)
                while selector.get_map() or process.poll() is None:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        reason = "absolute_wall_limit"
                        break
                    if output.size() + control.size() > LIMITS["aggregate_bytes"] - 65536:
                        reason = "aggregate_byte_limit"
                        break
                    for key, _ in selector.select(min(0.05, remaining)):
                        chunk = os.read(key.fileobj.fileno(), 8192)
                        if not chunk:
                            selector.unregister(key.fileobj)
                            continue
                        available = log_cap - log_bytes
                        kept = chunk[: max(0, available)]
                        log.write(kept)
                        log.flush()
                        log_bytes += len(kept)
                        if len(chunk) > available:
                            reason = "log_byte_limit"
                            break
                    if reason:
                        break
                    if not selector.get_map() and process.poll() is None:
                        time.sleep(min(0.01, max(0, deadline - time.monotonic())))
            if reason:
                group_cleanup = kill_group(process.pid)
            try:
                process.wait(timeout=max(0.001, deadline - time.monotonic()))
            except subprocess.TimeoutExpired:
                reason = reason or "absolute_wall_limit"
                group_cleanup = kill_group(process.pid) or group_cleanup
                process.wait(timeout=5)
            if kill_group(process.pid):
                group_cleanup = True
                reason = reason or "owned_descendants_after_leader"
            os.fsync(log.fileno())
        output.check()
        control.check()
    except (OSError, ValueError) as exc:
        reason = reason or (
            "absolute_wall_limit"
            if str(exc) == "absolute_wall_limit"
            else "artifact_integrity_error"
        )
        diagnostic = (type(exc).__name__ + ":" + str(exc))[:512]
    finally:
        if process is not None:
            group_cleanup = kill_group(process.pid) or group_cleanup
            if process.poll() is None:
                process.wait(timeout=5)
            if process.stdout is not None:
                process.stdout.close()
    return dict(
        child_pid=None if process is None else process.pid,
        child_exit=None if process is None else process.returncode,
        direct_child_reaped=process is not None and process.poll() is not None,
        owned_group_cleanup=group_cleanup,
        parent_reason=reason,
        diagnostic=diagnostic,
        log_bytes=log_bytes,
    )


def hash_valid(value):
    return type(value) is str and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def keys(value, expected):
    require(type(value) is dict and set(value) == set(expected), "closed_record_fields")


def checked_ref(value, *, maximum=134217728, positive=False):
    keys(value, ("bytes", "sha256"))
    require(
        type(value["bytes"]) is int
        and int(positive) <= value["bytes"] <= maximum
        and hash_valid(value["sha256"]),
        "reference",
    )


def read_record(path):
    return decode(read_bytes(path, 1048576), 1048576, canonical=False)


def pin_files(pins):
    require(type(pins) is dict and 0 < len(pins) <= 256, "pin_count")
    for name, expected in pins.items():
        require(
            type(name) is str
            and len(name) <= 512
            and not Path(name).is_absolute()
            and ".." not in Path(name).parts
            and hash_valid(expected),
            "pin_type",
        )
        require(sha(read_bytes(ROOT / name, 33554432)) == expected, "source_or_input_pin")


def merge_reviewed_pins(target, incoming):
    require(type(target) is dict and type(incoming) is dict, "review_pin_maps")
    for name, expected in incoming.items():
        require(name not in target or target[name] == expected, "conflicting_review_pin")
        target[name] = expected


def case_paths(case):
    require(case in CASES, "case")
    if case == "zero":
        base = ROOT / "artifacts/judge-fixtures/s2c/zero-min-reference-v1"
        return {
            kind: base / (kind + ".canonical.json")
            for kind in ("input", "local", "family", "summary")
        }
    base = ROOT / "artifacts/judge-fixtures/s2c/abstract-reference-v2"
    return {
        kind: base / (case + "-" + kind + ".canonical.json")
        for kind in ("input", "local", "family", "summary")
    }


def preflight(case):
    """No core imports and no output writes before exact source/launch approval."""
    require(
        __debug__
        and not sys.flags.optimize
        and sys.flags.isolated == 1
        and sys.dont_write_bytecode,
        "isolated_nonoptimized_interpreter",
    )
    require(Path.cwd() == ROOT and Path(sys.prefix) == ENV, "workspace_interpreter")
    require(case in CASES, "case")
    gate_raw = read_bytes(EXECUTION, 1048576)
    gate = decode(gate_raw, 1048576, canonical=False)
    keys(gate, ("schema_version", "decision", "source_sha256", "input_sha256", "limits", "cases"))
    require(
        type(gate["schema_version"]) is int
        and gate["schema_version"] == 1
        and gate["decision"] == "approve_S2c_original_operational_cases",
        "execution_approval",
    )
    keys(gate["limits"], LIMITS)
    require(
        all(type(gate["limits"][k]) is int and gate["limits"][k] == v for k, v in LIMITS.items()),
        "frozen_limits",
    )
    keys(gate["source_sha256"], SOURCES)
    keys(gate["cases"], CASES)
    pin_files(gate["source_sha256"])
    pin_files(gate["input_sha256"])
    implementation = read_record(IMPLEMENTATION)
    acceptance = read_record(SOURCE_ACCEPTANCE)
    require(
        implementation["decision"]
        == "approve_tools_only_S2c_operational_runner_source_implementation"
        and implementation["operational_case_launch_authorized"] is False,
        "implementation_approval",
    )
    require(
        acceptance["decision"] == "accept_tools_only_solver_operational_source"
        and acceptance["source_sha256"] == gate["source_sha256"],
        "source_acceptance",
    )
    required = {}
    merge_reviewed_pins(required, implementation["input_sha256"])
    merge_reviewed_pins(required, acceptance["evidence_sha256"])
    for path in (IMPLEMENTATION, SOURCE_ACCEPTANCE, ACCEPTANCE, HANDOFF):
        merge_reviewed_pins(required, {str(path.relative_to(ROOT)): sha(read_bytes(path, 1048576))})
    pin_files(required)
    require(
        all(gate["input_sha256"].get(k) == v for k, v in required.items()),
        "missing_review_or_core_pin",
    )
    handoff = read_record(HANDOFF)
    core_pins = handoff["all_packaged_source_sha256"]
    require(len(core_pins) == 66, "core_count")
    site = ENV / "lib/python3.13/site-packages"
    installed = [
        p for package in ("cmt_rl", "cmt_verifier") for p in (site / package).rglob("*.py")
    ]
    require(len(installed) == 66, "installed_core_count")
    for path in installed:
        name = "src/" + str(path.relative_to(site))
        require(sha(read_bytes(path, 1048576)) == core_pins[name], "installed_core_source")
    wheel = handoff["wheel"]
    require(sha(read_bytes(ROOT / wheel["path"], 33554432)) == wheel["sha256"], "wheel_pin")
    selected = gate["cases"][case]
    keys(selected, ("input_path", "input_domain_sha256", "expected_proofs"))
    paths = case_paths(case)
    require(selected["input_path"] == str(paths["input"].relative_to(ROOT)), "fixed_input_path")
    raw = read_bytes(paths["input"], LIMITS["input_bytes"])
    require(
        hash_valid(selected["input_domain_sha256"])
        and H("input", raw) == selected["input_domain_sha256"],
        "input_domain_pin",
    )
    require(
        type(selected["expected_proofs"]) is list and len(selected["expected_proofs"]) == 3,
        "expected_proof_count",
    )
    for expected, kind in zip(
        selected["expected_proofs"], ("local", "family", "summary"), strict=True
    ):
        keys(expected, ("kind", "bytes", "sha256", "packet_sha256"))
        proof = read_bytes(paths[kind], LIMITS["proof_bytes"])
        require(
            expected == dict(kind=kind, **ref(proof), packet_sha256=H(kind, proof))
            and type(expected["bytes"]) is int,
            "expected_proof_pin",
        )
    summary_raw = read_bytes(paths["summary"], 65536)
    summary = decode(summary_raw)
    keys(
        summary,
        (
            "schema_version",
            "protocol",
            "input_sha256",
            "local_proof_sha256",
            "family_proofs",
            "state",
            "selected_refs",
            "counts",
            "stop",
        ),
    )
    require(
        type(summary["schema_version"]) is int
        and summary["schema_version"] == 1
        and summary["protocol"] == "fixture-s2c-solver-v2"
        and summary["input_sha256"] == selected["input_domain_sha256"]
        and summary["local_proof_sha256"] == selected["expected_proofs"][0]["packet_sha256"]
        and summary["family_proofs"]
        == [dict(family="p1", family_proof_sha256=selected["expected_proofs"][1]["packet_sha256"])]
        and summary["state"] in ("software_graph_feasible", "quota_infeasible"),
        "pinned_summary_identity",
    )
    return dict(
        gate=gate,
        gate_ref=ref(gate_raw),
        raw_input=raw,
        input_ref=ref(raw),
        core_pins=core_pins,
        case=case,
        acceptance_sha256=sha(read_bytes(ACCEPTANCE, 1048576)),
        handoff_sha256=sha(read_bytes(HANDOFF, 1048576)),
        expected_summary=summary,
        expected_summary_raw=summary_raw,
    )


STATES = (
    "software_graph_feasible",
    "quota_infeasible",
    "allocation_unavailable",
    "input_integrity_error",
    None,
)
RESULT_FIELDS = (
    "schema_version",
    "protocol",
    "invocation_ref",
    "solver_state",
    "checker_state",
    "verified_input_sha256",
    "proofs",
    "operational_stop",
    "failure_reason",
    "effective_limits",
    "process",
    "installed_core_sha256",
    "tool_source_sha256",
    "elapsed_ns",
)
INVOCATION_FIELDS = (
    "schema_version",
    "protocol",
    "case",
    "approval_sha256",
    "source_sha256",
    "core_acceptance_sha256",
    "handoff_sha256",
    "input_ref",
    "input_domain_sha256",
    "limits",
    "output_identity",
    "output_path",
    "started_wall_ns",
)


def validate_stop(value):
    if value is None:
        return
    keys(value, ("stage", "reason", "family", "group_id"))
    require(
        value["stage"]
        in ("input", "local_matching", "family_dp", "reconstruct", "proof_serialization"),
        "stop_stage",
    )
    require(
        value["reason"]
        in (
            "operation_limit",
            "wall_limit",
            "memory_limit",
            "byte_limit",
            "incomplete_pool",
            "identity_conflict",
            "terminal_unreachable",
            "invalid_input",
        ),
        "stop_reason",
    )
    require(value["family"] in ("p1", "sw", "normal_order", None), "stop_family")
    require(
        value["group_id"] is None
        or (
            type(value["group_id"]) is str
            and 0 < len(value["group_id"]) <= 128
            and value["group_id"].isascii()
        ),
        "stop_group",
    )


def validate_result(body, context, invocation_ref, observation, output):
    keys(body, RESULT_FIELDS)
    require(
        type(body["schema_version"]) is int
        and body["schema_version"] == 1
        and body["protocol"] == "fixture-s2c-child-result-v1",
        "result_protocol",
    )
    checked_ref(body["invocation_ref"], positive=True)
    require(body["invocation_ref"] == invocation_ref, "result_invocation")
    require(body["solver_state"] in STATES and body["checker_state"] in STATES, "result_states")
    require(
        body["verified_input_sha256"] is None
        or body["verified_input_sha256"]
        == context["gate"]["cases"][context["case"]]["input_domain_sha256"],
        "result_input",
    )
    keys(body["process"], ("pid", "group", "session"))
    require(
        all(type(value) is int and value > 0 for value in body["process"].values()), "process_types"
    )
    require(
        body["process"]
        == dict(
            pid=observation["child_pid"],
            group=observation["child_pid"],
            session=observation["child_pid"],
        ),
        "owned_process",
    )
    require(type(body["elapsed_ns"]) is int and 0 <= body["elapsed_ns"] < 2**63, "elapsed_ns")
    expected_limits = dict(CPU=[120, 120], AS=[536870912, 536870912], FSIZE=[16777216, 16777216])
    keys(body["effective_limits"], expected_limits)
    require(
        body["effective_limits"] == expected_limits
        and all(
            type(v) is list and all(type(n) is int for n in v)
            for v in body["effective_limits"].values()
        ),
        "effective_limits",
    )
    require(
        body["installed_core_sha256"] == context["core_pins"]
        and body["tool_source_sha256"] == context["gate"]["source_sha256"],
        "result_source_pins",
    )
    validate_stop(body["operational_stop"])
    require(
        body["failure_reason"]
        in (
            None,
            "solver_unavailable",
            "input_integrity_error",
            "checker_unavailable",
            "solver_checker_mismatch",
        ),
        "failure_reason",
    )
    require(type(body["proofs"]) is list and len(body["proofs"]) <= 5, "proof_count")
    total = 0
    for index, proof in enumerate(body["proofs"]):
        keys(proof, ("kind", "name", "bytes", "sha256", "packet_sha256"))
        require(
            proof["kind"] in ("local", "family", "summary")
            and proof["name"] == f"proof-{index}.json",
            "proof_name_kind",
        )
        checked_ref(
            {"bytes": proof["bytes"], "sha256": proof["sha256"]},
            maximum=LIMITS["proof_bytes"],
            positive=True,
        )
        raw = output.read(proof["name"], LIMITS["proof_bytes"])
        require(
            ref(raw) == {k: proof[k] for k in ("bytes", "sha256")}
            and H(proof["kind"], raw) == proof["packet_sha256"],
            "proof_binding",
        )
        total += len(raw)
    require(total <= LIMITS["proof_bytes"], "proof_aggregate")
    if (
        body["solver_state"] in ("software_graph_feasible", "quota_infeasible")
        and body["checker_state"] == body["solver_state"]
        and body["operational_stop"] is None
        and body["failure_reason"] is None
    ):
        actual = [
            {k: p[k] for k in ("kind", "bytes", "sha256", "packet_sha256")} for p in body["proofs"]
        ]
        require(
            actual == context["gate"]["cases"][context["case"]]["expected_proofs"],
            "completed_reference_proofs",
        )
        require(
            body["solver_state"] == context["expected_summary"]["state"],
            "reported_state_contradicts_pinned_summary",
        )
        require(
            output.read(body["proofs"][-1]["name"], LIMITS["proof_bytes"])
            == context["expected_summary_raw"],
            "completed_summary_bytes",
        )


def disposition(observation, result):
    reason = observation["parent_reason"]
    if reason is not None:
        return (
            "execution_integrity_error"
            if reason == "artifact_integrity_error"
            else "allocation_unavailable"
        ), reason
    if observation["child_exit"] is None:
        return "allocation_unavailable", "spawn_failure"
    if observation["child_exit"] < 0:
        return "allocation_unavailable", "child_signal_unknown_cause"
    if observation["child_exit"] != 0:
        return "allocation_unavailable", "child_nonzero"
    if result is None:
        return "execution_integrity_error", "child_result_invalid"
    if result["solver_state"] == "input_integrity_error":
        return "execution_integrity_error", "input_integrity_error"
    if result["solver_state"] not in ("software_graph_feasible", "quota_infeasible"):
        return "allocation_unavailable", "solver_unavailable"
    if (
        result["checker_state"] == "allocation_unavailable"
        or result["operational_stop"] is not None
    ):
        return "allocation_unavailable", "checker_unavailable"
    if result["checker_state"] != result["solver_state"] or result["failure_reason"] is not None:
        return "execution_integrity_error", "solver_checker_mismatch"
    return "completed", None


def publish_outcome(
    context,
    invocation_ref,
    observation,
    output,
    control,
    started,
    result=None,
    child_result_ref=None,
):
    """Publish a bounded independent receipt; unsafe output never grants write authority."""
    state, reason = disposition(observation, result)
    inventory = {}
    intact = complete = True
    try:
        for scope, directory in (("output", output), ("control", control)):
            for name, value in directory.inventory().items():
                inventory[scope + "/" + name] = value
    except (OSError, ValueError):
        complete = False
        reason = reason or "artifact_integrity_error"
        state = "execution_integrity_error"
    try:
        output.check()
        control.check()
    except (OSError, ValueError):
        intact = complete = False
        state, reason = "execution_integrity_error", reason or "artifact_integrity_error"
    if time.monotonic() - started >= LIMITS["wall_seconds"]:
        state, reason = "allocation_unavailable", "absolute_wall_limit"
    prior = sum(v["bytes"] for v in inventory.values()) if complete else None
    if prior is not None and prior > LIMITS["aggregate_bytes"] - 65536:
        state, reason = "allocation_unavailable", "aggregate_byte_limit"
    code = observation["child_exit"]
    outcome = dict(
        schema_version=1,
        protocol="fixture-s2c-external-outcome-v2",
        case=context["case"],
        invocation_ref=invocation_ref,
        child_pid=observation["child_pid"],
        child_exit=code,
        signal=-code if code is not None and code < 0 else None,
        parent_reason=reason,
        execution_disposition=state,
        solver_state=None if result is None else result["solver_state"],
        checker_state=None if result is None else result["checker_state"],
        operational_stop=None if result is None else result["operational_stop"],
        direct_child_reaped=observation["direct_child_reaped"],
        owned_group_cleanup=observation["owned_group_cleanup"],
        output_identity=output.identity,
        identity_intact=intact,
        inventory=inventory,
        prior_artifact_bytes=prior,
        elapsed_ns=int((time.monotonic() - started) * 1_000_000_000),
        child_result_ref=child_result_ref,
        core_acceptance_sha256=context["acceptance_sha256"],
        source_sha256=context["gate"]["source_sha256"],
        inventory_complete=complete,
        publication_rule="requires_external_parent_exit0_and_wall_observation",
    )
    raw = C(outcome)
    require(len(raw) <= 65536, "outcome_byte_limit")
    require(
        prior is None or prior + len(raw) <= LIMITS["aggregate_bytes"], "outcome_aggregate_limit"
    )
    published = control.write("outcome.json", raw, 65536)
    # A late fsync cannot be presented to this caller as a timely completed run.
    post_publication_elapsed_ns = int((time.monotonic() - started) * 1_000_000_000)
    if (
        post_publication_elapsed_ns >= LIMITS["wall_seconds"] * 1_000_000_000
        and state == "completed"
    ):
        raise RuntimeError("publication_failure:deadline_elapsed_during_publication")
    return dict(
        outcome=outcome,
        receipt_ref=published,
        total_artifact_bytes=None if prior is None else prior + len(raw),
        post_publication_elapsed_ns=post_publication_elapsed_ns,
    )


def validate_completed_publication(
    outcome_raw,
    status_raw,
    parent_exit,
    parent_elapsed_ns,
    context,
    invocation_ref,
    expected_output_identity,
    independently_verified_inventory,
):
    """Files alone cannot qualify an attempt: require an independent outer observation.

    The actual operational audit must durably retain the owned parent's captured
    exit code, whole-attempt monotonic elapsed time and exact returned stdout.
    A stopped/unknown parent or a completed-body prefix without that observation
    establishes no completed operational outcome. No parent-death or hard-real-time
    filesystem guarantee is implied. The independent inventory describes prior
    files only, excluding control/outcome.json, and comes from a settled file audit.
    """
    require(type(parent_exit) is int and parent_exit == 0, "unsettled_parent_exit")
    require(
        type(parent_elapsed_ns) is int and 0 <= parent_elapsed_ns < 180_000_000_000,
        "outer_parent_deadline",
    )
    body = decode(outcome_raw)
    status = decode(status_raw.removesuffix(b"\n"))
    keys(
        status,
        (
            "schema_version",
            "protocol",
            "receipt_ref",
            "execution_disposition",
            "total_artifact_bytes",
            "post_publication_elapsed_ns",
        ),
    )
    require(
        type(status["schema_version"]) is int
        and status["schema_version"] == 1
        and status["protocol"] == "fixture-s2c-parent-publication-v1",
        "publication_protocol",
    )
    checked_ref(status["receipt_ref"], maximum=65536, positive=True)
    require(status["receipt_ref"] == ref(outcome_raw), "publication_receipt_binding")
    post = status["post_publication_elapsed_ns"]
    require(
        type(post) is int and 0 <= post <= parent_elapsed_ns and post < 180_000_000_000,
        "publication_elapsed",
    )
    approval = read_record(IMPLEMENTATION)
    keys(body, approval["closed_protocol"]["external_outcome"]["fields"])
    require(
        type(body["child_pid"]) is int and 0 < body["child_pid"] < 2**31, "publication_child_pid"
    )
    require(type(body["owned_group_cleanup"]) is bool, "publication_cleanup_type")
    for observed in (body["output_identity"], expected_output_identity):
        keys(observed, ("device", "inode"))
        require(
            type(observed["device"]) is int
            and observed["device"] >= 0
            and type(observed["inode"]) is int
            and observed["inode"] > 0,
            "publication_identity_type",
        )
    require(body["output_identity"] == expected_output_identity, "publication_owned_identity")
    checked_ref(body["child_result_ref"], maximum=65536, positive=True)
    checked_ref(body["invocation_ref"], maximum=65536, positive=True)
    checked_ref(invocation_ref, maximum=65536, positive=True)
    require(hash_valid(body["core_acceptance_sha256"]), "publication_core_hash")
    keys(body["source_sha256"], SOURCES)
    keys(context["gate"]["source_sha256"], SOURCES)
    require(
        all(hash_valid(value) for value in body["source_sha256"].values()),
        "publication_source_hashes",
    )
    require(
        type(body["schema_version"]) is int
        and body["schema_version"] == 1
        and body["protocol"] == "fixture-s2c-external-outcome-v2"
        and body["publication_rule"] == "requires_external_parent_exit0_and_wall_observation",
        "provisional_receipt_protocol",
    )
    require(
        status["execution_disposition"] == body["execution_disposition"] == "completed"
        and body["parent_reason"] is None
        and body["child_exit"] == 0
        and type(body["child_exit"]) is int
        and body["signal"] is None
        and body["direct_child_reaped"] is True
        and body["identity_intact"] is True
        and body["inventory_complete"] is True
        and body["operational_stop"] is None,
        "unsettled_or_failed_outcome",
    )
    require(
        body["case"] == context["case"]
        and body["invocation_ref"] == invocation_ref
        and body["core_acceptance_sha256"] == context["acceptance_sha256"]
        and body["source_sha256"] == context["gate"]["source_sha256"],
        "publication_expected_context",
    )
    require(
        body["solver_state"] == body["checker_state"] == context["expected_summary"]["state"],
        "publication_reference_state",
    )
    require(type(body["elapsed_ns"]) is int and 0 <= body["elapsed_ns"] <= post, "receipt_elapsed")
    require(
        type(body["inventory"]) is dict
        and len(body["inventory"]) <= 256
        and "control/outcome.json" not in body["inventory"],
        "publication_inventory",
    )
    require(type(independently_verified_inventory) is dict, "missing_independent_inventory")
    for inventory in (body["inventory"], independently_verified_inventory):
        require(type(inventory) is dict and len(inventory) <= 256, "inventory_bound")
        for name, value in inventory.items():
            require(
                type(name) is str
                and re.fullmatch(r"(?:output|control)/[A-Za-z0-9][A-Za-z0-9_.-]{0,159}", name),
                "publication_inventory_name",
            )
            checked_ref(value)
    require(
        C(body["inventory"]) == C(independently_verified_inventory),
        "publication_actual_file_inventory",
    )
    required = {
        "control/invocation.json": invocation_ref,
        "output/input.json": context["input_ref"],
        "output/child-result.json": body["child_result_ref"],
    }
    checked_ref(context["input_ref"], maximum=LIMITS["input_bytes"], positive=True)
    for index, proof in enumerate(context["gate"]["cases"][context["case"]]["expected_proofs"]):
        required[f"output/proof-{index}.json"] = {key: proof[key] for key in ("bytes", "sha256")}
    require(
        all(body["inventory"].get(name) == value for name, value in required.items()),
        "publication_required_evidence",
    )
    require("output/child.log" in body["inventory"], "publication_log_missing")
    checked_ref(body["inventory"]["output/child.log"], maximum=LIMITS["log_bytes"])
    prior = sum(value["bytes"] for value in body["inventory"].values())
    require(
        type(body["prior_artifact_bytes"]) is int
        and body["prior_artifact_bytes"] == prior
        and type(status["total_artifact_bytes"]) is int
        and status["total_artifact_bytes"] == prior + len(outcome_raw)
        and status["total_artifact_bytes"] <= LIMITS["aggregate_bytes"],
        "publication_total",
    )
    return body


def run_case(context):
    BASE.mkdir(parents=True, exist_ok=True)
    require(stat.S_ISDIR(BASE.lstat().st_mode), "attempt_base_type")
    case = context["case"]
    output_path, control_path = BASE / case, BASE / (case + "-control")
    require(
        not os.path.lexists(output_path) and not os.path.lexists(control_path), "existing_attempt"
    )
    started = time.monotonic()
    output = Directory(output_path)
    control = None
    try:
        control = Directory(control_path)
        invocation = dict(
            schema_version=1,
            protocol="fixture-s2c-run-invocation-v1",
            case=case,
            approval_sha256=context["gate_ref"]["sha256"],
            source_sha256=context["gate"]["source_sha256"],
            core_acceptance_sha256=context["acceptance_sha256"],
            handoff_sha256=context["handoff_sha256"],
            input_ref=context["input_ref"],
            input_domain_sha256=context["gate"]["cases"][case]["input_domain_sha256"],
            limits=dict(LIMITS),
            output_identity=output.identity,
            output_path=str(output_path.relative_to(ROOT)),
            started_wall_ns=time.time_ns(),
        )
        keys(invocation, INVOCATION_FIELDS)
        invocation_ref = control.write("invocation.json", C(invocation), 65536)
        result = None
        child_result_ref = None
        observation = dict(
            child_pid=None,
            child_exit=None,
            direct_child_reaped=False,
            owned_group_cleanup=False,
            parent_reason="source_or_gate_error",
        )
        try:
            output.write("input.json", context["raw_input"], LIMITS["input_bytes"])
            command = [
                str(ENV / "bin/python"),
                "-I",
                "-B",
                str(ROOT / "tools/judge_fixture_solver/child_abstract.py"),
                "--case",
                case,
            ]
            observation = run_command(command, output, control, started, env=dict(CPU_ENV))
            if observation["child_exit"] == 0 and observation["parent_reason"] is None:
                child_raw = output.read("child-result.json", 65536)
                candidate = decode(child_raw)
                validate_result(candidate, context, invocation_ref, observation, output)
                result, child_result_ref = candidate, ref(child_raw)
                if disposition(observation, result)[0] == "completed":
                    expected = context["gate"]["cases"][case]["expected_proofs"]
                    actual = [
                        {k: p[k] for k in ("kind", "bytes", "sha256", "packet_sha256")}
                        for p in result["proofs"]
                    ]
                    require(actual == expected, "unexpected_frozen_proofs")
                    require(
                        result["verified_input_sha256"] == invocation["input_domain_sha256"],
                        "unverified_completed_input",
                    )
        except (OSError, ValueError, MemoryError):
            result, child_result_ref = None, None
            observation["parent_reason"] = observation["parent_reason"] or "child_result_invalid"
        return publish_outcome(
            context, invocation_ref, observation, output, control, started, result, child_result_ref
        )
    finally:
        if control is not None:
            control.close()
        output.close()


def main():
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--case", choices=CASES, required=True)
    args = parser.parse_args()
    receipt = run_case(preflight(args.case))
    print(
        C(
            {
                "schema_version": 1,
                "protocol": "fixture-s2c-parent-publication-v1",
                "receipt_ref": receipt["receipt_ref"],
                "execution_disposition": receipt["outcome"]["execution_disposition"],
                "total_artifact_bytes": receipt["total_artifact_bytes"],
                "post_publication_elapsed_ns": receipt["post_publication_elapsed_ns"],
            }
        ).decode()
    )
    require(
        receipt["outcome"]["execution_disposition"] == "completed", "operational_original_stopped"
    )


if __name__ == "__main__":
    main()
