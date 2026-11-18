"""Prospectively gated software-only S2d child. Importing this file launches nothing."""

import argparse
import hashlib
import importlib.util
import json
import os
import resource
import stat
import sys
import time
from pathlib import Path

ROOT = Path("/home/angkunwu/Documents/RL_LLM")
GATE = ROOT / "results/reviews/judge_fixture_s2d_actual_execution_approval_v2.json"
ENV = ROOT / ".venv-judge-fixture-s2d-core-v3"
OUTPUT = ROOT / "artifacts/judge-fixtures/s2d/actual-integration-v2"
REVIEW = ROOT / "artifacts/judge-fixtures/s2d/implementation-v3/source-review-v3.json"
REFERENCE = ROOT / "artifacts/judge-fixtures/s2d/actual-independent-reference-v3"
BINDINGS = ROOT / "results/reviews/judge_fixture_s2b_software_bindings.json"
HELPER = ROOT / "results/reviews/s2d_outer_mechanism_pm_v1.py"
HELPER_SHA = "71f61794b9a1152f1e462d38005b112050faf042ab504c9eb43aaac03c439a2a"
HARNESS = (
    "tools/judge_fixture_solver/child_software_adapter_v2.py",
    "results/reviews/run_s2d_actual_pm_v4.py",
    "results/reviews/consume_s2d_actual_pm_v3.py",
    "results/reviews/s2d_outer_mechanism_pm_v1.py",
)
CAP = 16777216
RESERVE = 65536
WALL_NS = 180000000000
LIMITS = {
    "CPU": (resource.RLIMIT_CPU, 120),
    "AS": (resource.RLIMIT_AS, 536870912),
    "FSIZE": (resource.RLIMIT_FSIZE, 16777216),
}
EXPECTED_CALLS = dict(
    certifications=7,
    catalog_constructions_construct_phase=49,
    catalog_reconstructions_prepare_phase=49,
    validate_pool=49,
    private_grade=468,
    private_exchange=7,
    prepare=1,
    consume=2,
    actual_solve=1,
    actual_check=1,
)


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def ref(raw):
    return dict(bytes=len(raw), sha256=sha(raw))


def canonical(value):
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    ).encode("utf-8")


def same(left, right):
    if type(left) is not type(right):
        return False
    if type(left) is dict:
        return left.keys() == right.keys() and all(same(left[k], right[k]) for k in left)
    if type(left) is list:
        return len(left) == len(right) and all(same(a, b) for a, b in zip(left, right, strict=True))
    return left == right


def read_regular(path, limit):
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    try:
        before = os.fstat(fd)
        require(stat.S_ISREG(before.st_mode) and 0 < before.st_size <= limit, "regular_input_bound")
        parts = []
        total = 0
        while chunk := os.read(fd, min(65536, limit + 1 - total)):
            total += len(chunk)
            require(total <= limit, "input_byte_bound")
            parts.append(chunk)
        after = os.fstat(fd)
        require(
            (before.st_dev, before.st_ino, before.st_size) == (after.st_dev, after.st_ino, total),
            "input_changed",
        )
        return b"".join(parts)
    finally:
        os.close(fd)


def relative(name):
    require(type(name) is str and name.isascii() and "\0" not in name, "relative_input_name")
    path = Path(name)
    require(
        not path.is_absolute()
        and name == path.as_posix()
        and all(p not in ("", ".", "..") for p in name.split("/")),
        "relative_input_path",
    )
    return path


def clock(started):
    require(0 <= time.monotonic_ns() - started <= WALL_NS, "child_deadline")


def set_limits():
    observed = {}
    for name, (kind, value) in LIMITS.items():
        _, hard = resource.getrlimit(kind)
        require(hard == resource.RLIM_INFINITY or hard >= value, "insufficient_" + name)
        resource.setrlimit(kind, (value, value))
        actual = resource.getrlimit(kind)
        require(
            type(actual) is tuple
            and all(type(v) is int for v in actual)
            and actual == (value, value),
            "readback_" + name,
        )
        observed[name] = list(actual)
    return observed


def network_guard(event, _args):
    if event == "import" and _args and type(_args[0]) is str:
        require(
            _args[0].split(".")[0]
            not in (
                "torch",
                "transformers",
                "trl",
                "peft",
                "datasets",
                "openai",
                "ollama",
                "huggingface_hub",
            ),
            "model_provider_import_forbidden",
        )
    if event in ("socket.__new__", "socket.connect", "socket.bind", "socket.getaddrinfo"):
        raise ValueError("network_forbidden")


def bootstrap(gate_path, started):
    require(type(gate_path) is str and gate_path == str(GATE), "fixed_gate_path")
    require(
        sys.flags.isolated == 1 and sys.flags.optimize == 0 and sys.dont_write_bytecode,
        "isolated_nonoptimized_no_bytecode",
    )
    require(Path(sys.prefix) == ENV, "fixed_environment")
    helper_raw = read_regular(HELPER, CAP)
    require(sha(helper_raw) == HELPER_SHA, "helper_source_pin")
    spec = importlib.util.spec_from_file_location("s2d_child_reviewed_outer", HELPER)
    helper = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(helper)
    gate_raw = read_regular(GATE, RESERVE)
    gate = helper.decode(gate_raw, RESERVE)
    require(
        type(gate.get("status")) is str
        and gate["status"] == "authorized_one_cpu_attempt"
        and type(gate.get("attempts")) is int
        and gate["attempts"] == 1,
        "execution_grant_required",
    )
    require(
        same(gate.get("output_path"), str(OUTPUT)) and same(gate.get("env_path"), str(ENV)),
        "fixed_output_environment",
    )
    sources = gate.get("source_sha256")
    require(type(sources) is dict and set(sources) == set(HARNESS), "harness_source_set")
    for name, expected in sources.items():
        clock(started)
        require(
            type(expected) is str and sha(read_regular(ROOT / relative(name), CAP)) == expected,
            "harness_source_pin",
        )
    fixed = gate.get("fixed_inputs_sha256")
    require(type(fixed) is dict and 0 < len(fixed) <= 512, "fixed_input_set")
    for name, expected in fixed.items():
        clock(started)
        require(
            type(expected) is str and sha(read_regular(ROOT / relative(name), CAP)) == expected,
            "fixed_input_pin",
        )
    require(
        str(REVIEW.relative_to(ROOT)) in fixed and str(BINDINGS.relative_to(ROOT)) in fixed,
        "required_fixed_dependencies",
    )
    review_raw = read_regular(REVIEW, CAP)
    require(same(gate.get("source_review_ref"), ref(review_raw)), "source_review_ref")
    review = helper.decode(review_raw, CAP)
    pins = gate.get("installed_source_sha256")
    require(
        type(pins) is dict and len(pins) == 68 and same(pins, review["all68_source_sha256"]),
        "external68_source_context",
    )
    site = ENV / "lib/python3.13/site-packages"
    for name, expected in pins.items():
        clock(started)
        path = relative(name)
        require(path.parts[0] == "src" and type(expected) is str, "source_relative")
        require(
            sha(read_regular(site / Path(*path.parts[1:]), CAP)) == expected
            and sha(read_regular(ROOT / path, CAP)) == expected,
            "installed_workspace_source_pin",
        )
    require(
        type(gate.get("reference_refs")) is dict
        and set(gate["reference_refs"]) == {"joint", "plan", "input"},
        "reference_set",
    )
    for name, filename in (
        ("joint", "joint.json"),
        ("plan", "plan.json"),
        ("input", "solver-input.json"),
    ):
        path = REFERENCE / filename
        require(str(path.relative_to(ROOT)) in fixed, "required_reference_dependency")
        require(
            same(ref(read_regular(path, CAP)), gate["reference_refs"][name]), "frozen_reference"
        )
    require(
        not any(
            name.split(".")[0] in ("cmt_rl", "cmt_verifier", "numpy", "torch")
            for name in sys.modules
        ),
        "bootstrap_core_import_boundary",
    )
    for key, expected in {
        "CUDA_VISIBLE_DEVICES": "-1",
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "NUMEXPR_NUM_THREADS": "1",
        "TOKENIZERS_PARALLELISM": "false",
    }.items():
        require(os.environ.get(key) == expected, "sanitized_CPU_environment")
    rlimits = set_limits()  # Mandatory BEFORE ANY core/numpy/private-worker import.
    sys.addaudithook(network_guard)
    return helper, gate, gate_raw, site, rlimits


class Writer:
    """Exclusive FD-relative publication with aggregate admission and directory fsync."""

    def __init__(self, helper):
        require(not os.path.lexists(OUTPUT), "fresh_output_required")
        self.helper = helper
        self.owned = helper.Owned(OUTPUT, create=True)
        self.files = {}
        self.total = 0
        os.mkdir("blobs", mode=0o700, dir_fd=self.owned.fd)
        os.fsync(self.owned.fd)
        self.blob_fd = os.open(
            "blobs", os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=self.owned.fd
        )
        self.blob_identity = helper.identity(os.fstat(self.blob_fd))

    def check(self):
        self.owned.check()
        info = os.stat("blobs", dir_fd=self.owned.fd, follow_symlinks=False)
        require(
            stat.S_ISDIR(info.st_mode)
            and self.helper.identity(info) == self.blob_identity
            and self.helper.identity(os.fstat(self.blob_fd)) == self.blob_identity,
            "blob_directory_changed",
        )

    def write(self, name, raw, terminal=False):
        self.check()
        require(type(raw) is bytes and 0 < len(raw) <= CAP, "output_file_bound")
        require(name not in self.files and len(self.files) < 254, "exclusive_file_inventory")
        ceiling = CAP - (2 if terminal else 4) * RESERVE
        require(self.total + len(raw) <= ceiling, "aggregate_evidence_bound")
        if name.startswith("blobs/"):
            leaf = name.removeprefix("blobs/")
            require(leaf == sha(raw) + ".bin", "content_addressed_blob")
            fd = os.open(
                leaf,
                os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
                0o600,
                dir_fd=self.blob_fd,
            )
            directory = self.blob_fd
        else:
            require(
                name
                in (
                    "invocation.json",
                    "joint.json",
                    "plan.json",
                    "execution.json",
                    "input.json",
                    "outcome.json",
                    "result.json",
                    "COMPLETE",
                ),
                "flat_output_name",
            )
            fd = self.owned.create(name)
            directory = self.owned.fd
        with os.fdopen(fd, "wb") as stream:
            stream.write(raw)
            stream.flush()
            os.fsync(stream.fileno())
        os.fsync(directory)
        self.check()
        self.total += len(raw)
        self.files[name] = ref(raw)
        return self.files[name]

    def blob(self, raw):
        self.check()
        require(type(raw) is bytes and 0 < len(raw) <= CAP, "raw_blob_bound")
        name = "blobs/" + sha(raw) + ".bin"
        if name in self.files:
            require(same(self.files[name], ref(raw)), "blob_collision")
            fd = os.open(
                name.removeprefix("blobs/"), os.O_RDONLY | os.O_NOFOLLOW, dir_fd=self.blob_fd
            )
            try:
                require(self.helper.read_fd(fd, CAP) == raw, "blob_full_byte_collision")
            finally:
                os.close(fd)
            return self.files[name]
        return self.write(name, raw)

    def bundle(self, evidence):
        for reference, raw in evidence.items:
            require(same(reference.wire(), ref(raw)), "bundle_reference")
            self.blob(raw)

    def close(self):
        os.close(self.blob_fd)
        self.owned.close()


class Counts:
    def __init__(self, targets, build_code, exchange_code):
        self.calls = dict.fromkeys(EXPECTED_CALLS, 0)
        self.phase = "construct"
        self.targets = targets
        self.build_code = build_code
        self.exchange_code = exchange_code
        self.exchange_bytes = []

    def observe(self, frame, event, arg):
        if event == "call":
            if frame.f_code is self.build_code:
                require(self.phase in ("construct", "prepare"), "unexpected_catalog_phase")
                key = (
                    "catalog_constructions_construct_phase"
                    if self.phase == "construct"
                    else "catalog_reconstructions_prepare_phase"
                )
                self.calls[key] += 1
            elif frame.f_code in self.targets:
                self.calls[self.targets[frame.f_code]] += 1
            if frame.f_code is self.exchange_code:
                raw = frame.f_locals.get("raw")
                require(type(raw) is bytes and 0 < len(raw) <= 65536, "worker_request_capture")
                self.exchange_bytes.append(raw)
        elif (
            event == "return" and frame.f_code is self.exchange_code and type(arg) is bytes and arg
        ):
            require(len(arg) <= 65536, "worker_reply_capture")
            self.exchange_bytes.append(arg)
        require(len(self.exchange_bytes) <= 14, "worker_capture_count")


def run_core(gate, site, writer, started):
    # All imports here occur after effective CPU/AS/FSIZE readback.
    from cmt_rl import fixture_adapter as adapter
    from cmt_rl import fixture_adapter_contracts as contracts
    from cmt_rl import fixture_catalog as catalog
    from cmt_rl import fixture_catalog_spec, private_rubric, private_truth_worker
    from cmt_rl import fixture_solver as solver
    from cmt_rl.fixture_catalog_contracts import SoftwareBinding
    from cmt_rl.private_rubric_contracts import (
        PROBLEM_ADAPTER,
        RubricSpec,
        TruthIdentity,
        VerifiedTruth,
    )

    modules = (adapter, contracts, catalog, solver, private_rubric, private_truth_worker)
    for module in modules:
        require(Path(module.__file__).resolve().is_relative_to(site), "installed_module_origin")
    require(
        adapter.validate_pool is catalog.validate_pool
        and catalog.grade_private is private_rubric.grade_private,
        "unmodified_semantic_aliases",
    )
    functions = (
        (private_truth_worker.certify_proposed_truth, "certifications"),
        (catalog.validate_pool, "validate_pool"),
        (private_rubric.grade_private, "private_grade"),
        (private_truth_worker._exchange, "private_exchange"),
        (adapter.prepare_software_graph, "prepare"),
        (adapter.solve_checked_software, "consume"),
        (solver.solve_abstract, "actual_solve"),
        (solver.check_abstract, "actual_check"),
    )
    for function, _ in functions:
        require(
            Path(function.__code__.co_filename).resolve().is_relative_to(site), "codeobject_origin"
        )
    counts = Counts(
        {fn.__code__: name for fn, name in functions},
        catalog.build_software_catalog.__code__,
        private_truth_worker._exchange.__code__,
    )
    writer.observed_calls = counts.calls
    bindings_raw = read_regular(BINDINGS, CAP)
    require(sha(bindings_raw) == fixture_catalog_spec.BINDINGS_SHA256, "exact_approved_bindings")
    bindings = writer.helper.decode(bindings_raw, CAP)["bindings"]
    require(type(bindings) is list and len(bindings) == 7, "fixed_seven_bindings")
    spec = contracts.normative()
    rubric = RubricSpec()
    require(
        sha(rubric.model_dump_json().encode())
        == "5f8f5b707f669f14fe64175270a718ecf51ffb71bf64b110b58cc22e4c0caa62",
        "rubric_pin",
    )
    cases = []
    require(sys.getprofile() is None, "no_prior_profile")
    sys.setprofile(counts.observe)
    try:
        for approved in bindings:
            clock(started)
            binding = SoftwareBinding.model_validate(approved["binding"])
            problem_raw = approved["problem_json"].encode()
            final_raw = approved["proposed_final_json"].encode()
            binding_raw = canonical(approved["binding"])
            for raw in (binding_raw, problem_raw, final_raw):
                writer.blob(raw)
            problem = PROBLEM_ADAPTER.validate_json(problem_raw)
            truth = private_truth_worker.certify_proposed_truth(
                problem,
                final_raw,
                TruthIdentity(case_id=binding.software_case_id, purpose="manual_software"),
            )
            require(type(truth) is VerifiedTruth, "genuine_live_truth_required")
            certificate_raw = truth.certificate.model_dump_json().encode()
            writer.blob(certificate_raw)
            pools = []
            for slot in spec["SLOTS"]:
                clock(started)
                pool = catalog.build_software_catalog(
                    problem, truth, binding, slot, spec["pins"]["s2b_spec_sha256"], rubric=rubric
                )
                raw = pool.model_dump_json().encode()
                writer.blob(raw)
                require(pool.state == "complete", "complete_catalog_required")
                pools.append(contracts.RawCatalogInput(slot, raw))
            cases.append(
                contracts.SoftwareCaseInput(
                    binding_raw, problem_raw, final_raw, certificate_raw, truth, tuple(pools)
                )
            )
        counts.phase = "prepare"
        prepared = adapter.prepare_software_graph(
            tuple(reversed(cases)),
            expected_s2b_spec_sha256=spec["pins"]["s2b_spec_sha256"],
            expected_s2c_spec_sha256=spec["pins"]["s2c_spec_sha256"],
            expected_adapter_spec_sha256=contracts.SPEC_SHA256,
            expected_source_sha256=tuple(sorted(gate["installed_source_sha256"].items())),
            rubric=rubric,
        )
        if type(prepared) is not adapter.PreparedSoftwareGraph:
            writer.bundle(prepared.evidence)
            writer.blob(prepared.raw())
            raise ValueError("preparation_unavailable_or_integrity")
        flat = {
            "joint.json": prepared.joint_bytes,
            "plan.json": prepared.plan_bytes,
            "execution.json": prepared.execution_bytes,
            "input.json": prepared.input_bytes,
        }
        for name, key in (("joint.json", "joint"), ("plan.json", "plan"), ("input.json", "input")):
            require(
                same(ref(flat[name]), gate["reference_refs"][key]), "canonical_reference_" + key
            )
            require(
                flat[name]
                == read_regular(REFERENCE / ("solver-input.json" if key == "input" else name), CAP),
                "full_reference_" + key,
            )
        for name, raw in flat.items():
            writer.write(name, raw)
        writer.bundle(prepared.evidence)
        execution_pin = prepared.execution_sha256
        counts.phase = "consume"
        outcome = adapter.solve_checked_software(prepared, expected_execution_sha256=execution_pin)
        writer.bundle(outcome.evidence)
        writer.write("outcome.json", outcome.raw())
        before = counts.calls.copy()
        counts.phase = "reuse"
        try:
            adapter.solve_checked_software(prepared, expected_execution_sha256=execution_pin)
        except contracts.AdapterContractError:
            reuse_rejected = True
        else:
            raise ValueError("repeat_consume_accepted")
        require(
            all(counts.calls[k] == v + (1 if k == "consume" else 0) for k, v in before.items()),
            "repeat_added_semantic_work",
        )
        clock(started)
        return counts.calls.copy(), reuse_rejected
    finally:
        sys.setprofile(None)
        for raw in counts.exchange_bytes:
            writer.blob(raw)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gate", required=True)
    args = parser.parse_args()
    started = time.monotonic_ns()
    writer = None
    stage = "bootstrap"
    try:
        helper, gate, gate_raw, site, limits = bootstrap(args.gate, started)
        writer = Writer(helper)
        writer.blob(gate_raw)
        writer.write(
            "invocation.json",
            canonical(
                dict(
                    schema_version=1,
                    protocol="fixture-s2d-actual-invocation-v1",
                    gate_ref=ref(gate_raw),
                    attempts=1,
                    output_identity=writer.owned.identity,
                    env_path=str(ENV),
                    source_review_ref=gate["source_review_ref"],
                )
            ),
        )
        stage = "actual_core"
        calls, reuse_rejected = run_core(gate, site, writer, started)
        # Publication completion is not semantic acceptance: parent consumer decides.
        readback = {name: list(resource.getrlimit(kind)) for name, (kind, _) in LIMITS.items()}
        require(same(readback, limits), "post_core_rlimit_readback")
        artifact_refs = dict(sorted(writer.files.items()))
        stage = "publication"
        result = dict(
            schema_version=1,
            protocol="fixture-s2d-actual-child-v1",
            gate_ref=ref(gate_raw),
            output_identity=writer.owned.identity,
            artifact_refs=artifact_refs,
            source_sha256=gate["installed_source_sha256"],
            calls=calls,
            rlimits=readback,
            reuse_rejected=reuse_rejected,
            elapsed_ns=time.monotonic_ns() - started,
            scope="software_fixture_only_no_training_or_GPU",
        )
        raw = canonical(result)
        require(len(raw) <= RESERVE, "result_record_bound")
        writer.write("result.json", raw, terminal=True)
        marker = canonical(dict(protocol="fixture-s2d-actual-complete-v1", result_ref=ref(raw)))
        clock(started)
        writer.write("COMPLETE", marker, terminal=True)
        os.fsync(writer.owned.fd)
        clock(started)
        sys.stdout.buffer.write(marker + b"\n")
        sys.stdout.buffer.flush()
        return 0
    except BaseException as exc:
        # No cleanup/retry or fabricated missing result; parent preserves prefix/streams.
        if writer is not None:
            try:
                writer.blob(
                    canonical(
                        dict(
                            failure_stage=stage,
                            calls=getattr(writer, "observed_calls", None),
                            error_type=type(exc).__name__,
                            no_retry=True,
                            elapsed_ns=time.monotonic_ns() - started,
                        )
                    )
                )
            except (OSError, ValueError):
                pass
        sys.stderr.write("S2d child failed at " + stage + ": " + type(exc).__name__ + "\n")
        return 1
    finally:
        if writer is not None:
            writer.close()


if __name__ == "__main__":
    sys.exit(main())
