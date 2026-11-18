"""Explicitly gated OS-limited child; no import-time resource/core/model work."""

import hashlib
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path("/home/angkunwu/Documents/RL_LLM")


def _bootstrap():
    """Load only owned source bytes matching the explicit execution approval."""
    import types

    path = ROOT / "results/reviews/judge_fixture_s2c_operational_execution_approval.json"
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    try:
        with os.fdopen(fd, "rb", closefd=False) as handle:
            raw = handle.read(1048577)
    finally:
        os.close(fd)
    if not 0 < len(raw) <= 1048576:
        raise ValueError("bootstrap_gate_limit")

    def unique(pairs):
        value = {}
        for key, item in pairs:
            if key in value:
                raise ValueError("bootstrap_duplicate_key")
            value[key] = item
        return value

    gate = json.loads(raw, object_pairs_hook=unique)
    if gate.get("decision") != "approve_S2c_original_operational_cases":
        raise ValueError("bootstrap_execution_approval")
    sources = gate.get("source_sha256")
    if type(sources) is not dict:
        raise ValueError("bootstrap_source_pins")
    parent = ROOT / "tools/judge_fixture_solver/run_abstract.py"
    for candidate in (Path(__file__), parent):
        # The paths are fixed; no arbitrary module path is accepted from the gate.
        candidate_fd = os.open(candidate, os.O_RDONLY | os.O_NOFOLLOW)
        try:
            with os.fdopen(candidate_fd, "rb", closefd=False) as handle:
                source = handle.read(1048577)
        finally:
            os.close(candidate_fd)
        if len(source) > 1048576 or hashlib.sha256(source).hexdigest() != sources.get(
            str(candidate.relative_to(ROOT))
        ):
            raise ValueError("bootstrap_source_pin")
        if candidate == parent:
            parent_source = source
    module = types.ModuleType("_frozen_solver_runner")
    module.__file__ = str(parent)
    sys.modules[module.__name__] = module
    exec(compile(parent_source, str(parent), "exec"), module.__dict__)
    return module


def set_limits():
    import resource

    requested = (
        ("CPU", resource.RLIMIT_CPU, 120),
        ("AS", resource.RLIMIT_AS, 536870912),
        ("FSIZE", resource.RLIMIT_FSIZE, 16777216),
    )
    result = {}
    for name, kind, value in requested:
        _, hard = resource.getrlimit(kind)
        if hard != resource.RLIM_INFINITY and hard < value:
            raise ValueError("insufficient_inherited_hard_limit:" + name)
        resource.setrlimit(kind, (value, value))
        observed = resource.getrlimit(kind)
        if observed != (value, value):
            raise ValueError("rlimit_readback:" + name)
        result[name] = list(observed)
    return result


def network_guard(event, _args):
    if event in ("socket.connect", "socket.bind", "socket.getaddrinfo"):
        raise RuntimeError("Network prohibited in abstract solver child")


def stop_record(value):
    if value is None:
        return None
    return {name: getattr(value, name) for name in ("stage", "reason", "family", "group_id")}


def execution_record(value):
    if value is None:
        return None
    return dict(
        counters=[[name, count] for name, count in value.counters],
        wall_ns=int(value.wall_seconds * 1_000_000_000),
        hard_CPU_or_AS_isolation_proven=value.hard_CPU_or_AS_isolation_proven,
    )


def main():
    import argparse

    started = time.monotonic()
    if sys.platform != "linux" or not __debug__ or sys.flags.optimize:
        raise ValueError("Linux_nonoptimized_child_required")
    if not sys.flags.isolated or not sys.dont_write_bytecode:
        raise ValueError("isolated_no_bytecode_child_required")
    sys.addaudithook(network_guard)
    effective_limits = set_limits()
    lib = _bootstrap()
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", required=True, choices=lib.CASES)
    case = parser.parse_args().case
    lib.require(dict(os.environ) == lib.CPU_ENV, "sanitized_child_environment")
    context = lib.preflight(case)
    output_path, control_path = lib.BASE / case, lib.BASE / (case + "-control")
    control_identity = lib.identity(control_path.lstat())
    control = lib.Directory.attach(control_path, control_identity)
    output = None
    try:
        invocation_raw = control.read("invocation.json", 65536)
        invocation = lib.decode(invocation_raw)
        lib.keys(invocation, lib.INVOCATION_FIELDS)
        lib.require(
            type(invocation["schema_version"]) is int
            and invocation["schema_version"] == 1
            and invocation["protocol"] == "fixture-s2c-run-invocation-v1",
            "invocation_protocol",
        )
        lib.require(
            invocation["case"] == case
            and invocation["approval_sha256"] == context["gate_ref"]["sha256"]
            and invocation["source_sha256"] == context["gate"]["source_sha256"]
            and invocation["core_acceptance_sha256"] == context["acceptance_sha256"]
            and invocation["handoff_sha256"] == context["handoff_sha256"]
            and invocation["input_ref"] == context["input_ref"]
            and invocation["limits"] == lib.LIMITS
            and invocation["output_path"] == str(output_path.relative_to(ROOT)),
            "invocation_bindings",
        )
        lib.require(
            type(invocation["started_wall_ns"]) is int and invocation["started_wall_ns"] >= 0,
            "invocation_clock",
        )
        expected = context["gate"]["cases"][case]["input_domain_sha256"]
        lib.require(invocation["input_domain_sha256"] == expected, "invocation_input_domain")
        output = lib.Directory.attach(output_path, invocation["output_identity"])
        raw = output.read("input.json", lib.LIMITS["input_bytes"])
        lib.require(
            lib.ref(raw) == invocation["input_ref"] and lib.H("input", raw) == expected,
            "staged_input_binding",
        )
        # Limits and source/origin preflight precede all core imports.
        import cmt_rl.fixture_solver as solver

        site = lib.ENV / "lib/python3.13/site-packages"
        for name, module in tuple(sys.modules.items()):
            if (
                name == "cmt_rl"
                or name.startswith("cmt_rl.")
                or name == "cmt_verifier"
                or name.startswith("cmt_verifier.")
            ):
                origin = Path(module.__file__).resolve()
                lib.require(origin.is_relative_to(site), "installed_module_origin")
                relative = "src/" + str(origin.relative_to(site))
                lib.require(
                    lib.sha(lib.read_bytes(origin, 1048576)) == context["core_pins"][relative],
                    "imported_core_source",
                )
        lib.require(
            not any(
                name in sys.modules
                for name in ("torch", "numpy", "transformers", "trl", "peft", "datasets")
            ),
            "unexpected_model_or_array_import",
        )
        solved = solver.solve_abstract(raw, expected)
        checked = None
        if solved.state in ("software_graph_feasible", "quota_infeasible"):
            checked = solver.check_abstract(
                raw,
                expected,
                tuple(p.raw for p in solved.packets),
                tuple(p.ref for p in solved.packets),
            )
        failure_reason = None
        if solved.state == "input_integrity_error":
            failure_reason = "input_integrity_error"
        elif solved.state not in ("software_graph_feasible", "quota_infeasible"):
            failure_reason = "solver_unavailable"
        elif checked.state == "allocation_unavailable" or checked.operational_stop is not None:
            failure_reason = "checker_unavailable"
        elif checked.state != solved.state or checked.failure is not None:
            failure_reason = "solver_checker_mismatch"
        proofs = []
        total = len(raw) + len(invocation_raw)
        proof_bytes = 0
        for index, packet in enumerate(solved.packets):
            lib.require(
                index < 5
                and type(packet.raw) is bytes
                and packet.kind in ("local", "family", "summary"),
                "proof_packet",
            )
            proof_bytes += len(packet.raw)
            total += len(packet.raw)
            lib.require(
                proof_bytes <= lib.LIMITS["proof_bytes"]
                and total + 1048576 + 2 * 65536 < lib.LIMITS["aggregate_bytes"],
                "child_writer_budget",
            )
            name = f"proof-{index}.json"
            saved = output.write(name, packet.raw, lib.LIMITS["proof_bytes"])
            lib.require(
                packet.ref.bytes == saved["bytes"]
                and packet.ref.sha256 == lib.H(packet.kind, packet.raw),
                "core_packet_ref",
            )
            proofs.append(
                dict(kind=packet.kind, name=name, **saved, packet_sha256=packet.ref.sha256)
            )
        # A single bounded diagnostic log record retains the original core failure
        # schema/counters; it is never treated as a mathematical proof or new hash domain.
        observations = dict(
            schema_version=1,
            kind="fixture-s2c-core-observations-v1",
            solver_execution=execution_record(solved.execution),
            solver_failure=None if solved.failure is None else solved.failure.wire(),
            checker_execution=None if checked is None else execution_record(checked.execution),
            checker_failure=None
            if checked is None or checked.failure is None
            else checked.failure.wire(),
        )
        diagnostic = lib.C(observations)
        lib.require(len(diagnostic) <= 65536, "core_observation_limit")
        print(diagnostic.decode(), flush=True)
        result = dict(
            schema_version=1,
            protocol="fixture-s2c-child-result-v1",
            invocation_ref=lib.ref(invocation_raw),
            solver_state=solved.state,
            checker_state=None if checked is None else checked.state,
            verified_input_sha256=solved.input_sha256 if checked is None else checked.input_sha256,
            proofs=proofs,
            operational_stop=None if checked is None else stop_record(checked.operational_stop),
            failure_reason=failure_reason,
            effective_limits=effective_limits,
            process=dict(pid=os.getpid(), group=os.getpgrp(), session=os.getsid(0)),
            installed_core_sha256=context["core_pins"],
            tool_source_sha256=context["gate"]["source_sha256"],
            elapsed_ns=int((time.monotonic() - started) * 1_000_000_000),
        )
        lib.keys(result, lib.RESULT_FIELDS)
        output.write("child-result.json", lib.C(result), 65536)
    finally:
        if output is not None:
            output.close()
        control.close()


if __name__ == "__main__":
    main()
