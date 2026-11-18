"""Prospective one-original outer audit. No native work at import or without grant."""

import argparse
import ast
import hashlib
import json
import os
import selectors
import signal
import stat
import subprocess
import sys
import time
import types
from pathlib import Path

ROOT = Path("/home/angkunwu/Documents/RL_LLM")
ENV = ROOT / ".venv-t9-cpu-recovery"
GATE = ROOT / "results/reviews/t9_cpu_c1_execution_approval_v4.json"
HANDOFF = ROOT / "artifacts/t9-cpu-recovery/c1-worker-implementation/handoff-v6.json"
HANDOFF_SHA = "18d092c590cab98b80fde100a72e55fa6db93429218171d80db5fa36293b10a6"
SCIENCE = ROOT / "results/reviews/t9_cpu_c1_namespace_source_science_review_v6.json"
SCIENCE_SHA = "63b25971fc67f44cfd7206df2935de14a5fec1503d78e3c2655520703ab495d4"
PROPOSAL = ROOT / "results/reviews/t9_cpu_c1_outer_audit_proposal_v4.json"
OUTPUT = ROOT / "artifacts/t9-cpu-recovery/c1-native-trainer-v4"
AUDIT = ROOT / "artifacts/t9-cpu-recovery/c1-native-original-pm-v4"
SUPERVISOR = ROOT / "tools/t9_cpu_recovery/run_c1_trainer_probe.py"
WORKER = ROOT / "tools/t9_cpu_recovery/c1_trainer_probe.py"
CAP = 16777216
RESERVE = 65536
LOG_CAP = 1048576
STATUS_CAP = 65536
WALL_NS = 180000000000
NATIVE_MODULES = {
    "torch",
    "numpy",
    "transformers",
    "trl",
    "peft",
    "datasets",
    "cmt_rl",
    "cmt_verifier",
}


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def sha(raw):
    require(type(raw) is bytes, "immutable_bytes")
    return hashlib.sha256(raw).hexdigest()


def ref(raw):
    return dict(bytes=len(raw), sha256=sha(raw))


def encode(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("ascii")


def decode(raw, limit=1048576):
    require(type(raw) is bytes and 0 < len(raw) <= limit, "JSON_byte_limit")

    def pairs(items):
        value = {}
        for key, item in items:
            require(key not in value, "duplicate_JSON_key")
            value[key] = item
        return value

    def bad(_):
        raise ValueError("nonfinite_JSON")

    value = json.loads(raw, object_pairs_hook=pairs, parse_constant=bad)
    require(type(value) is dict, "JSON_object")
    return value


def read(path, limit):
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    try:
        return read_fd(fd, limit)
    finally:
        os.close(fd)


def read_fd(fd, limit):
    info = os.fstat(fd)
    require(stat.S_ISREG(info.st_mode) and 0 <= info.st_size <= limit, "regular_file_bound")
    chunks = []
    total = 0
    while chunk := os.read(fd, min(65536, limit + 1 - total)):
        total += len(chunk)
        require(total <= limit, "file_byte_limit")
        chunks.append(chunk)
    after = os.fstat(fd)
    require(
        (info.st_dev, info.st_ino, info.st_size) == (after.st_dev, after.st_ino, total),
        "file_identity_or_size_changed",
    )
    return b"".join(chunks)


def identity(info):
    return dict(device=info.st_dev, inode=info.st_ino)


def require_no_native():
    require(
        not any(name.split(".")[0] in NATIVE_MODULES for name in sys.modules),
        "unexpected_native_or_core_import",
    )


def pin_map(pins):
    require(type(pins) is dict and 0 < len(pins) <= 256, "pin_map")
    for name, expected in pins.items():
        require(
            type(name) is str
            and name
            and not Path(name).is_absolute()
            and ".." not in Path(name).parts
            and len(name) <= 512,
            "pin_path",
        )
        require(
            type(expected) is str
            and len(expected) == 64
            and all(c in "0123456789abcdef" for c in expected),
            "pin_hash",
        )
        require(sha(read(ROOT / name, 33554432)) == expected, "pin_mismatch:" + name)


def preflight():
    """Read/hash only; absence or mismatch creates no audit/native directories."""
    require_no_native()
    require(
        sys.platform == "linux" and __debug__ and not sys.flags.optimize,
        "Linux_nonoptimized_required",
    )
    require(
        sys.flags.isolated == 1
        and sys.dont_write_bytecode
        and Path(sys.prefix) == ENV
        and Path.cwd() == ROOT,
        "isolated_pinned_interpreter",
    )
    gate_raw = read(GATE, 1048576)  # Independent future grant, never written here.
    gate = decode(gate_raw)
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
        "closed_execution_grant",
    )
    require(gate["decision"] == "approve_one_C1_CPU_native_trainer_original", "execution_grant")
    for name, exact in dict(
        attempts=1,
        wall_seconds=180,
        aggregate_bytes=CAP,
        log_bytes=LOG_CAP,
        failure_reserve_bytes=RESERVE,
    ).items():
        require(type(gate[name]) is int and gate[name] == exact, "grant_limits")
    require(gate["output"] == str(OUTPUT), "fixed_native_output")
    require(
        sha(read(HANDOFF, 1048576)) == HANDOFF_SHA and sha(read(SCIENCE, 1048576)) == SCIENCE_SHA,
        "reviewed_source_closure",
    )
    handoff = decode(read(HANDOFF, 1048576))
    closure = decode(read(SCIENCE, 1048576))
    require(
        closure["decision"] == "clear_exact_C1_namespace_source_v6" and closure["blockers"] == [],
        "science_closure",
    )
    require(gate["source_sha256"] == handoff["source_sha256"], "exact_four_source_pins")
    pin_map(gate["source_sha256"])
    pin_map(gate["input_sha256"])
    required = dict(handoff["input_sha256"])
    for path, expected in [
        (HANDOFF, HANDOFF_SHA),
        (SCIENCE, SCIENCE_SHA),
        (Path(__file__), sha(read(Path(__file__), 1048576))),
        (PROPOSAL, sha(read(PROPOSAL, 1048576))),
    ]:
        name = str(path.relative_to(ROOT))
        require(name not in required or required[name] == expected, "conflicting_reviewed_pin")
        required[name] = expected
    require(
        all(gate["input_sha256"].get(name) == expected for name, expected in required.items()),
        "missing_reviewed_audit_or_input_pin",
    )
    proposal = decode(read(PROPOSAL, 1048576))
    require(
        proposal["script_sha256"] == sha(read(Path(__file__), 1048576))
        and proposal["audit_output"] == str(AUDIT),
        "reviewed_audit_proposal",
    )
    require(not os.path.lexists(OUTPUT) and not os.path.lexists(AUDIT), "existing_original_prefix")
    source = read(SUPERVISOR, 1048576)
    module = types.ModuleType("_pinned_c1_publication_consumer")
    module.__file__ = str(SUPERVISOR)
    sys.modules[module.__name__] = module
    exec(compile(source, str(SUPERVISOR), "exec"), module.__dict__)
    # Read a literal only; never import or execute worker/native definitions.
    worker_tree = ast.parse(read(WORKER, 1048576))
    settings = [
        node.value
        for node in worker_tree.body
        if isinstance(node, ast.Assign)
        and any(isinstance(target, ast.Name) and target.id == "CPU_ENV" for target in node.targets)
    ]
    require(len(settings) == 1, "CPU_environment_literal")
    env = {k: os.environ[k] for k in ("PATH", "LANG", "LC_ALL", "TMPDIR") if k in os.environ}
    env.update(ast.literal_eval(settings[0]))
    require("HOME" not in env and "PYTHONHASHSEED" not in env, "environment_scope")
    require_no_native()
    return gate, gate_raw, module, env


class Owned:
    def __init__(self, path, *, create):
        self.path = path
        if create:
            path.mkdir(exist_ok=False)
        self.fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            self.identity = identity(os.fstat(self.fd))
            self.check()
            if create:
                parent = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
                try:
                    os.fsync(parent)
                finally:
                    os.close(parent)
        except BaseException:
            os.close(self.fd)
            raise

    def check(self):
        info = self.path.lstat()
        require(
            stat.S_ISDIR(info.st_mode) and identity(info) == self.identity,
            "owned_directory_changed",
        )

    def create(self, name):
        self.check()
        require(
            type(name) is str
            and name not in ("", ".", "..")
            and "/" not in name
            and "\\" not in name,
            "flat_audit_name",
        )
        return os.open(
            name, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600, dir_fd=self.fd
        )

    def write(self, name, raw):
        require(type(raw) is bytes and 0 < len(raw) <= RESERVE, "audit_record_bound")
        fd = self.create(name)
        with os.fdopen(fd, "wb") as handle:
            handle.write(raw)
            handle.flush()
            os.fsync(handle.fileno())
        os.fsync(self.fd)
        self.check()
        return ref(raw)

    def snapshot(self, *, contents, clock=None):
        """No-follow settled read or transient size count; bounded tree and bytes."""
        self.check()
        files = {}
        total = 0
        entries = 0

        def scan(fd, prefix="", depth=0):
            nonlocal total, entries
            require(depth <= 3, "owned_tree_depth")
            for name in sorted(os.listdir(fd)):
                if clock is not None:
                    clock()
                entries += 1
                require(entries <= 256, "owned_tree_entries")
                try:
                    info = os.stat(name, dir_fd=fd, follow_symlinks=False)
                except FileNotFoundError:
                    require(not contents, "settled_file_disappeared")
                    continue
                if stat.S_ISDIR(info.st_mode):
                    child = os.open(name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=fd)
                    try:
                        require(
                            identity(os.fstat(child)) == identity(info),
                            "owned_subdirectory_changed",
                        )
                        scan(child, prefix + name + "/", depth + 1)
                    finally:
                        os.close(child)
                else:
                    require(
                        stat.S_ISREG(info.st_mode) and info.st_size <= CAP,
                        "owned_file_type_or_size",
                    )
                    total += info.st_size
                    require(total <= CAP, "owned_aggregate_bytes")
                    if contents:
                        child = os.open(name, os.O_RDONLY | os.O_NOFOLLOW, dir_fd=fd)
                        try:
                            require(
                                identity(os.fstat(child)) == identity(info), "owned_file_replaced"
                            )
                            raw = read_fd(child, CAP)
                        finally:
                            os.close(child)
                        require(len(raw) == info.st_size, "settled_file_changed")
                        files[prefix + name] = raw

        scan(self.fd)
        self.check()
        return files if contents else total

    def close(self):
        os.close(self.fd)


def proc_info(pid):
    """Only explicitly owned descendants are read, never process-name selection."""
    raw = Path(f"/proc/{pid}/stat").read_text()
    tail = raw[raw.rindex(")") + 2 :].split()
    return dict(
        pid=pid,
        state=tail[0],
        parent=int(tail[1]),
        group=int(tail[2]),
        session=int(tail[3]),
        start_ticks=int(tail[19]),
    )


def pid_namespace_identity():
    info = os.stat("/proc/self/ns/pid")
    return info.st_dev, info.st_ino


def tracker_accounting():
    return dict(
        namespace=pid_namespace_identity(),
        retired_observed=0,
        retained_peak=0,
        overflow=None,
        self_session_transitions=0,
    )


def refresh_owned(original, current, accounting):
    require(
        current["pid"] == original["pid"] and current["start_ticks"] == original["start_ticks"],
        "owned_PID_reused",
    )
    pending = original.get("inherited_session_to_self", False)
    if (current["group"], current["session"]) != (original["group"], original["session"]):
        require(
            pending and current["group"] == current["session"] == current["pid"],
            "owned_group_identity_changed",
        )
        pending = False
        accounting["self_session_transitions"] += 1
    result = dict(current)
    result["inherited_session_to_self"] = pending
    return result


def reconcile_owned(process, known, accounting):
    require(pid_namespace_identity() == accounting["namespace"], "owned_PID_namespace_changed")
    for pid, original in tuple(known.items()):
        try:
            current = proc_info(pid)
        except (FileNotFoundError, ProcessLookupError):
            if pid != process.pid:
                del known[pid]
                accounting["retired_observed"] += 1
            continue
        known[pid] = refresh_owned(original, current, accounting)


def discover_owned(process, known, accounting):
    reconcile_owned(process, known, accounting)
    # Include already-owned reparented descendants; never infer their exit from
    # absence in the current root-child traversal.
    queue = [process.pid, *[pid for pid in known if pid != process.pid]]
    seen = set()
    while queue:
        pid = queue.pop()
        if pid in seen:
            continue
        seen.add(pid)
        try:
            info = proc_info(pid)
            if pid in known:
                info = refresh_owned(known[pid], info, accounting)
                known[pid] = info
            else:
                require(pid == process.pid, "unknown_process_root")
                require(info["group"] == pid and info["session"] == pid, "owned_parent_session")
                info["inherited_session_to_self"] = False
                known[pid] = info
            children = Path(f"/proc/{pid}/task/{pid}/children").read_text().split()
            for token in children:
                child = proc_info(int(token))
                require(child["parent"] == pid, "descendant_parent_changed")
                if child["pid"] in known:
                    child = refresh_owned(known[child["pid"]], child, accounting)
                else:
                    inherited = (
                        child["group"] == info["group"]
                        and child["session"] == info["session"]
                        and child["group"] != child["pid"]
                    )
                    require(
                        inherited or child["group"] == child["session"] == child["pid"],
                        "unproven_descendant_group",
                    )
                    child["inherited_session_to_self"] = inherited
                    if len(known) >= 32:
                        require(accounting["overflow"] is None, "multiple_overflow_identities")
                        accounting["overflow"] = dict(child)
                        raise ValueError("owned_outstanding_process_count")
                known[child["pid"]] = child
                accounting["retained_peak"] = max(accounting["retained_peak"], len(known))
                queue.append(child["pid"])
        except (FileNotFoundError, ProcessLookupError):
            # A traversal race is not retirement evidence. The next explicit
            # proc_info reconciliation alone may retire a now-gone descendant.
            continue
    require(len(known) <= 32, "owned_outstanding_process_count")
    accounting["retained_peak"] = max(accounting["retained_peak"], len(known))


def cleanup_owned(process, known, accounting):
    """Signal only freshly proven groups, including the one failure overflow."""
    identities = dict(known)
    if accounting["overflow"] is not None:
        child = accounting["overflow"]
        identities[child["pid"]] = child
    groups, live_descendants, identity_errors = set(), [], []
    namespace_ok = pid_namespace_identity() == accounting["namespace"]
    if not namespace_ok:
        identity_errors.append(dict(pid=process.pid, reason="PID_namespace_changed"))
    for pid, original in identities.items():
        if not namespace_ok:
            break
        try:
            current = proc_info(pid)
        except (FileNotFoundError, ProcessLookupError):
            continue
        except (OSError, ValueError, IndexError) as exc:
            identity_errors.append(dict(pid=pid, reason=type(exc).__name__))
            continue
        try:
            current = refresh_owned(original, current, accounting)
        except ValueError:
            identity_errors.append(dict(pid=pid, reason="identity_mismatch", observed=current))
            continue
        groups.add(current["group"])
        if pid != process.pid and current["state"] != "Z":
            live_descendants.append(pid)
    signalled, already_gone = [], []
    for group in sorted(groups):
        try:
            os.killpg(group, signal.SIGKILL)
            signalled.append(group)
        except ProcessLookupError:
            already_gone.append(group)
    if process.poll() is None:
        process.wait(timeout=5)
    if process.stdout is not None:
        process.stdout.close()
    if process.stderr is not None:
        process.stderr.close()
    return dict(
        groups_signalled=signalled,
        groups_already_gone=already_gone,
        live_descendants_before_cleanup=live_descendants,
        direct_parent_reaped=process.poll() is not None,
        identity_errors=identity_errors,
        overflow_identity_in_failure_cleanup=accounting["overflow"],
    )


def tracking_observation(known, accounting):
    return dict(
        captured_owned_processes=[known[pid] for pid in sorted(known)],
        tracking_protocol="t9cpu-outstanding-process-identities-v2",
        normal_retained_limit=32,
        retained_peak=accounting["retained_peak"],
        retired_observed_identities=accounting["retired_observed"],
        observed_inherited_to_self_session_transitions=accounting["self_session_transitions"],
        failure_only_overflow_identity=accounting["overflow"],
        complete_child_launch_history_claimed=False,
        PID_namespace=dict(device=accounting["namespace"][0], inode=accounting["namespace"][1]),
    )


def capture(command, env, audit, native_path, started_ns):
    """One Popen, bounded actual streams, trusted live output FD, owned cleanup."""
    process = native = None
    known = {}
    accounting = tracker_accounting()
    stdout = bytearray()
    stderr = bytearray()
    parent_started_ns = None
    observation = None
    returning = False

    def clock():
        require(0 <= time.monotonic_ns() - started_ns <= WALL_NS, "original_outer_deadline")

    def budget():
        native_bytes = 0 if native is None else native.snapshot(contents=False)
        require(
            audit.snapshot(contents=False) + native_bytes <= CAP - 2 * RESERVE,
            "combined_original_byte_limit",
        )
        if native is not None:
            try:
                info = os.stat("child.log", dir_fd=native.fd, follow_symlinks=False)
                require(
                    stat.S_ISREG(info.st_mode) and info.st_size + len(stderr) <= LOG_CAP,
                    "combined_log_byte_limit",
                )
            except FileNotFoundError:
                pass

    try:
        with (
            os.fdopen(audit.create("parent.stdout"), "wb") as out,
            os.fdopen(audit.create("parent.stderr"), "wb") as err,
        ):
            clock()
            parent_started_ns = time.monotonic_ns()
            process = subprocess.Popen(
                command,
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                start_new_session=True,
                cwd=ROOT,
            )
            discover_owned(process, known, accounting)
            with selectors.DefaultSelector() as selector:
                selector.register(process.stdout, selectors.EVENT_READ, (stdout, out, STATUS_CAP))
                selector.register(process.stderr, selectors.EVENT_READ, (stderr, err, LOG_CAP))
                while selector.get_map() or process.poll() is None:
                    clock()
                    if native is None and os.path.lexists(native_path):
                        native = Owned(native_path, create=False)
                        audit.write(
                            "owned-output.json",
                            encode(
                                dict(
                                    schema_version=1,
                                    protocol="t9cpu-c1-independent-owned-output-v1",
                                    identity=native.identity,
                                    observed_ns_after_original_start=time.monotonic_ns()
                                    - started_ns,
                                )
                            ),
                        )
                    if native is not None:
                        native.check()
                    discover_owned(process, known, accounting)
                    budget()
                    for key, _ in selector.select(0.01):
                        chunk = os.read(key.fileobj.fileno(), 8192)
                        if not chunk:
                            selector.unregister(key.fileobj)
                            continue
                        buffer, handle, cap = key.data
                        kept = chunk[: max(0, cap - len(buffer))]
                        handle.write(kept)
                        handle.flush()
                        buffer.extend(kept)
                        require(len(chunk) == len(kept), "outer_stream_byte_limit")
                    if not selector.get_map() and process.poll() is None:
                        time.sleep(0.001)
            parent_exit = process.wait(timeout=0.001)
            parent_elapsed_ns = time.monotonic_ns() - parent_started_ns
            out.flush()
            err.flush()
            os.fsync(out.fileno())
            os.fsync(err.fileno())
            os.fsync(audit.fd)
            clock()
            require(native is not None, "no_independent_owned_output_observation")
            native.check()
            budget()
            observation = dict(
                schema_version=1,
                protocol="t9cpu-c1-actual-outer-parent-v2",
                parent_pid=process.pid,
                parent_exit=parent_exit,
                parent_elapsed_ns=parent_elapsed_ns,
                stdout_ref=ref(bytes(stdout)),
                stderr_ref=ref(bytes(stderr)),
                owned_output_identity=native.identity,
                **tracking_observation(known, accounting),
                original_elapsed_ns=time.monotonic_ns() - started_ns,
                parent_death_or_escaped_session_containment_proven=False,
            )
            audit.write("outer-observation.json", encode(observation))
            clock()
            returning = True
            return observation, bytes(stdout), native
    finally:
        original_error = sys.exc_info()[1]
        cleanup_error = None
        cleanup = None
        try:
            if process is not None:
                cleanup = cleanup_owned(process, known, accounting)
            # Close/flush happened on context exit, including failure paths.
            for name in ("parent.stdout", "parent.stderr"):
                try:
                    fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW, dir_fd=audit.fd)
                except FileNotFoundError:
                    continue
                try:
                    os.fsync(fd)
                finally:
                    os.close(fd)
            os.fsync(audit.fd)
        except (OSError, ValueError, subprocess.TimeoutExpired) as exc:
            cleanup_error = exc
        try:
            if observation is None:
                observation = dict(
                    schema_version=1,
                    protocol="t9cpu-c1-actual-outer-parent-v2",
                    parent_pid=None if process is None else process.pid,
                    parent_exit=None if process is None else process.poll(),
                    parent_elapsed_ns=None
                    if parent_started_ns is None
                    else time.monotonic_ns() - parent_started_ns,
                    stdout_ref=ref(bytes(stdout)),
                    stderr_ref=ref(bytes(stderr)),
                    owned_output_identity=None if native is None else native.identity,
                    **tracking_observation(known, accounting),
                    original_elapsed_ns=time.monotonic_ns() - started_ns,
                    parent_death_or_escaped_session_containment_proven=False,
                )
                audit.write("outer-observation.json", encode(observation))
            audit.write(
                "outer-cleanup.json",
                encode(
                    dict(
                        schema_version=1,
                        cleanup=cleanup,
                        capture_error=None
                        if original_error is None
                        else type(original_error).__name__ + ":" + str(original_error)[:512],
                        cleanup_error=None
                        if cleanup_error is None
                        else type(cleanup_error).__name__ + ":" + str(cleanup_error)[:512],
                    )
                ),
            )
            if returning:
                require(cleanup_error is None, "outer_cleanup_failed")
                require(not cleanup["identity_errors"], "outer_cleanup_identity_error")
                require(
                    cleanup is not None and not cleanup["live_descendants_before_cleanup"],
                    "unexpected_owned_descendants_after_parent",
                )
                clock()
        except BaseException:
            returning = False
            if original_error is None:
                raise
        finally:
            # A failure never leaks the independently held output FD.
            if native is not None and not returning:
                native.close()


def execute(context):
    gate, gate_raw, consumer, env = context
    require_no_native()
    require(not os.path.lexists(OUTPUT) and not os.path.lexists(AUDIT), "existing_original_prefix")
    started_ns = time.monotonic_ns()
    audit = Owned(AUDIT, create=True)
    native = None
    command = [str(ENV / "bin/python"), "-I", "-B", str(SUPERVISOR)]

    def clock():
        require(0 <= time.monotonic_ns() - started_ns <= WALL_NS, "original_outer_deadline")

    try:
        audit.write(
            "audit-invocation.json",
            encode(
                dict(
                    schema_version=1,
                    protocol="t9cpu-c1-outer-audit-invocation-v1",
                    attempts=1,
                    gate_ref=ref(gate_raw),
                    script_ref=ref(read(Path(__file__), 1048576)),
                    command=command,
                    native_output=str(OUTPUT),
                    audit_output=str(AUDIT),
                    limits=dict(
                        wall_ns=WALL_NS,
                        combined_bytes=CAP,
                        log_bytes=LOG_CAP,
                        status_bytes=STATUS_CAP,
                    ),
                    started_wall_ns=time.time_ns(),
                    checkpoint_or_recovery_authority=False,
                )
            ),
        )
        observation, status_raw, native = capture(command, env, audit, OUTPUT, started_ns)
        require(observation["parent_exit"] == 0, "native_parent_nonzero")
        clock()
        settled = native.snapshot(contents=True, clock=clock)
        require(
            settled.keys() >= {"invocation.json", "native-evidence.json", "COMPLETE", "child.log"},
            "missing_publication_files",
        )
        evidence_raw = settled.pop("native-evidence.json")
        marker_raw = settled.pop("COMPLETE")
        require(
            len(settled["child.log"]) + (AUDIT / "parent.stderr").stat().st_size <= LOG_CAP,
            "combined_log_byte_limit",
        )
        clock()
        consumer.validate_completed_publication(
            settled["invocation.json"],
            evidence_raw,
            marker_raw,
            status_raw,
            parent_exit=observation["parent_exit"],
            parent_elapsed_ns=observation["parent_elapsed_ns"],
            expected_gate_sha256=sha(gate_raw),
            expected_source_sha256=gate["source_sha256"],
            expected_output_identity=native.identity,
            artifacts=settled,
        )
        clock()
        require(
            audit.snapshot(contents=False) + native.snapshot(contents=False) <= CAP - 2 * RESERVE,
            "combined_original_byte_limit",
        )
        outcome = dict(
            schema_version=1,
            protocol="t9cpu-c1-outer-audit-outcome-v1",
            status="consumer_accepted_pending_outer_audit_exit0",
            gate_ref=ref(gate_raw),
            outer_observation_ref=ref(read(AUDIT / "outer-observation.json", RESERVE)),
            invocation_ref=ref(settled["invocation.json"]),
            evidence_ref=ref(evidence_raw),
            marker_ref=ref(marker_raw),
            settled_prepublication_refs={name: ref(raw) for name, raw in sorted(settled.items())},
            trusted_owned_identity=native.identity,
            parent_exit=observation["parent_exit"],
            parent_elapsed_ns=observation["parent_elapsed_ns"],
            original_elapsed_ns=time.monotonic_ns() - started_ns,
            recoverable=False,
            committed_graph=False,
            GPU=False,
        )
        clock()
        outcome_ref = audit.write("audit-outcome.json", encode(outcome))
        clock()
        require_no_native()
        print(
            encode(
                dict(
                    status="audit_completed",
                    outcome_ref=outcome_ref,
                    original_elapsed_ns=time.monotonic_ns() - started_ns,
                )
            ).decode()
        )
        clock()
    except BaseException as exc:
        # Never overwrite intent, logs, observed state, provisional completion or failures.
        try:
            audit.write(
                "audit-failure.json",
                encode(
                    dict(
                        schema_version=1,
                        status="failed_original_preserved",
                        error_type=type(exc).__name__,
                        reason=str(exc)[:1024],
                        original_elapsed_ns=time.monotonic_ns() - started_ns,
                        no_retry=True,
                        recoverable=False,
                        committed_graph=False,
                    )
                ),
            )
        except (OSError, ValueError):
            pass  # Original exception still propagates; no durable-success claim.
        raise
    finally:
        if native is not None:
            native.close()
        audit.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute-original", action="store_true")
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    require(args.execute_original != args.check_only, "choose_explicit_check_or_execute")
    context = preflight()
    if args.check_only:
        print("metadata_gate_checked_no_launch_or_writes")
    else:
        execute(context)


if __name__ == "__main__":
    main()
