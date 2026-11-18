"""Harmless stdlib children for tools-only solver supervision; no core imports."""

import copy
import json
import os
import signal
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from tools.judge_fixture_solver.run_abstract import (
    SOURCES,
    C,
    Directory,
    H,
    checked_ref,
    decode,
    disposition,
    merge_reviewed_pins,
    publish_outcome,
    ref,
    run_command,
    validate_completed_publication,
    validate_result,
)


class SupervisionTests(unittest.TestCase):
    def result_fixture(self):
        output, control = self.directories()
        root = Path(__file__).resolve().parents[1]
        base = root / "artifacts/judge-fixtures/s2c/zero-min-reference-v1"
        raw = (base / "input.canonical.json").read_bytes()
        output.write("input.json", raw, 4194304)
        log_fd = os.open("child.log", os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600, dir_fd=output.fd)
        os.close(log_fd)
        proofs = []
        for index, kind in enumerate(("local", "family", "summary")):
            data = (base / (kind + ".canonical.json")).read_bytes()
            name = f"proof-{index}.json"
            output.write(name, data, 8388608)
            proofs.append(dict(kind=kind, name=name, **ref(data), packet_sha256=H(kind, data)))
        summary_raw = (base / "summary.canonical.json").read_bytes()
        context = self.context()
        context.update(
            core_pins={},
            expected_summary=json.loads(summary_raw),
            expected_summary_raw=summary_raw,
            input_ref=ref(raw),
        )
        context["gate"]["cases"] = {
            "zero": dict(
                input_domain_sha256=H("input", raw),
                expected_proofs=[
                    {k: p[k] for k in ("kind", "bytes", "sha256", "packet_sha256")} for p in proofs
                ],
            )
        }
        invocation = ref(control.read("invocation.json", 65536))
        observation = dict(
            child_pid=123,
            child_exit=0,
            parent_reason=None,
            direct_child_reaped=True,
            owned_group_cleanup=False,
        )
        body = dict(
            schema_version=1,
            protocol="fixture-s2c-child-result-v1",
            invocation_ref=invocation,
            solver_state="software_graph_feasible",
            checker_state="software_graph_feasible",
            verified_input_sha256=H("input", raw),
            proofs=proofs,
            operational_stop=None,
            failure_reason=None,
            effective_limits=dict(
                CPU=[120, 120], AS=[536870912, 536870912], FSIZE=[16777216, 16777216]
            ),
            process=dict(pid=123, group=123, session=123),
            installed_core_sha256={},
            tool_source_sha256=context["gate"]["source_sha256"],
            elapsed_ns=1,
        )
        return output, control, context, invocation, observation, body

    def context(self):
        return dict(
            case="zero",
            acceptance_sha256="a" * 64,
            gate={"source_sha256": {name: "b" * 64 for name in SOURCES}},
        )

    def settled_inventory(self, output, control):
        return {
            scope + "/" + name: value
            for scope, directory in (("output", output), ("control", control))
            for name, value in directory.inventory().items()
            if scope + "/" + name != "control/outcome.json"
        }

    def directories(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        base = Path(temporary.name)
        output, control = Directory(base / "output"), Directory(base / "control")
        self.addCleanup(output.close)
        self.addCleanup(control.close)
        control.write("invocation.json", b'{"test":"harmless"}', 65536)
        return output, control

    def launch(self, script, **kwargs):
        output, control = self.directories()
        result = run_command(
            [sys.executable, "-I", "-B", "-c", script], output, control, time.monotonic(), **kwargs
        )
        self.assertTrue(result["direct_child_reaped"])
        return result, output, control

    def test_empty_child_log_is_real_zero_byte_file(self):
        result, output, _ = self.launch("pass")
        self.assertEqual(result["child_exit"], 0)
        self.assertIsNone(result["parent_reason"])
        self.assertEqual(output.inventory()["child.log"]["bytes"], 0)

    def test_eof_does_not_end_the_wall_budget(self):
        result, _, _ = self.launch(
            "import os,time;os.close(1);os.close(2);time.sleep(10)", wall=0.2
        )
        self.assertEqual(result["parent_reason"], "absolute_wall_limit")
        self.assertLess(result["child_exit"], 0)

    def test_log_overflow_keeps_bounded_prefix(self):
        result, output, _ = self.launch("import os;os.write(1,b'x'*20000)", log_cap=1024)
        self.assertEqual(result["parent_reason"], "log_byte_limit")
        self.assertEqual(output.inventory()["child.log"]["bytes"], 1024)

    def test_existing_directory_not_reused_or_modified(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            sentinel = root / "old"
            sentinel.write_bytes(b"preserved")
            with self.assertRaises(FileExistsError):
                Directory(root)
            self.assertEqual(list(root.iterdir()), [sentinel])
            self.assertEqual(sentinel.read_bytes(), b"preserved")

    def test_fd_exclusive_write_and_symlink_refusal(self):
        output, _ = self.directories()
        output.write("one", b"original", 100)
        with self.assertRaises(FileExistsError):
            output.write("one", b"replacement", 100)
        (output.path / "alias").symlink_to(output.path / "one")
        with self.assertRaisesRegex(ValueError, "nonregular_artifact"):
            output.inventory()
        self.assertEqual((output.path / "one").read_bytes(), b"original")

    def test_root_replacement_is_failure_and_foreign_root_is_untouched(self):
        output, control = self.directories()
        moved = output.path.with_name("moved")
        script = (
            "import os;from pathlib import Path;"
            f"os.rename({str(output.path)!r},{str(moved)!r});"
            f"Path({str(output.path)!r}).mkdir();"
            f"Path({str(output.path / 'foreign')!r}).write_bytes(b'preserved')"
        )
        result = run_command(
            [sys.executable, "-I", "-B", "-c", script], output, control, time.monotonic()
        )
        self.assertEqual(result["parent_reason"], "artifact_integrity_error")
        self.assertEqual([p.name for p in output.path.iterdir()], ["foreign"])
        self.assertEqual((output.path / "foreign").read_bytes(), b"preserved")
        self.assertTrue((moved / "child.log").is_file())

    def test_owned_descendant_is_stopped_after_leader_exit(self):
        output, control = self.directories()
        metadata = output.path.parent / "owned.pid"
        sleeper = "import time;time.sleep(20)"
        script = (
            "import subprocess,sys,os;from pathlib import Path;"
            f"p=subprocess.Popen([sys.executable,'-I','-B','-c',{sleeper!r}],"
            "stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL);"
            f"Path({str(metadata)!r}).write_text(str(p.pid));os._exit(0)"
        )
        result = run_command(
            [sys.executable, "-I", "-B", "-c", script], output, control, time.monotonic()
        )
        try:
            self.assertEqual(result["parent_reason"], "owned_descendants_after_leader")
            pid = int(metadata.read_text())
            proc = Path(f"/proc/{pid}/stat")
            deadline = time.monotonic() + 1
            while time.monotonic() < deadline:
                try:
                    state = proc.read_text().rsplit(")", 1)[1].split()[0]
                except (FileNotFoundError, ProcessLookupError):
                    break
                if state == "Z":
                    break
                time.sleep(0.01)
            else:
                self.fail("owned descendant still running")
        finally:
            try:
                os.killpg(result["child_pid"], signal.SIGKILL)
            except ProcessLookupError:
                pass

    def test_metadata_duplicates_nonfinite_and_bool_refs_rejected(self):
        deep = b'{"x":' + b"[" * 17 + b"0" + b"]" * 17 + b"}"
        for raw in (
            b'{"x":1,"x":2}',
            b'{"x":NaN}',
            b'{ "x":1}',
            b'{"x":1e9999}',
            deep,
            b'{"x":123456789012345678901}',
        ):
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                decode(raw)
        with self.assertRaises(ValueError):
            checked_ref(dict(bytes=True, sha256="a" * 64))
        checked_ref(ref(b""))
        with self.assertRaises(ValueError):
            checked_ref(ref(b""), positive=True)

    def test_reviewed_pin_conflicts_are_never_overwritten(self):
        pins = {"reviewed": "a" * 64}
        with self.assertRaisesRegex(ValueError, "conflicting_review_pin"):
            merge_reviewed_pins(pins, {"reviewed": "b" * 64})
        self.assertEqual(pins, {"reviewed": "a" * 64})

    def test_equal_reported_states_cannot_contradict_pinned_summary(self):
        output, _, context, invocation, observation, body = self.result_fixture()
        validate_result(body, context, invocation, observation, output)
        body["solver_state"] = body["checker_state"] = "quota_infeasible"
        with self.assertRaisesRegex(ValueError, "reported_state_contradicts_pinned_summary"):
            validate_result(body, context, invocation, observation, output)

    def test_completion_requires_outer_exit_clock_and_matching_postpublication_status(self):
        started = time.monotonic()
        output, control, context, invocation, observation, body = self.result_fixture()
        result_ref = output.write("child-result.json", C(body), 65536)
        receipt = publish_outcome(
            context, invocation, observation, output, control, started, body, result_ref
        )
        raw = control.read("outcome.json", 65536)
        status = C(
            dict(
                schema_version=1,
                protocol="fixture-s2c-parent-publication-v1",
                receipt_ref=receipt["receipt_ref"],
                execution_disposition="completed",
                total_artifact_bytes=receipt["total_artifact_bytes"],
                post_publication_elapsed_ns=receipt["post_publication_elapsed_ns"],
            )
        )
        elapsed = int((time.monotonic() - started) * 1e9) + 1000
        actual_inventory = self.settled_inventory(output, control)
        validate_completed_publication(
            raw, status, 0, elapsed, context, invocation, output.identity, actual_inventory
        )
        for code, clock, report in (
            (1, elapsed, status),
            (0, 181_000_000_000, status),
            (0, elapsed, b""),
        ):
            with self.subTest(code=code, clock=clock), self.assertRaises(ValueError):
                validate_completed_publication(
                    raw, report, code, clock, context, invocation, output.identity, actual_inventory
                )

    def test_late_publication_body_is_provisional_and_cannot_qualify(self):
        output, control, context, invocation, observation, body = self.result_fixture()
        clock = [179.0]
        original = control.write

        def late(name, raw, maximum):
            result = original(name, raw, maximum)
            clock[0] = 181.0
            return result

        with (
            patch(
                "tools.judge_fixture_solver.run_abstract.time.monotonic",
                side_effect=lambda: clock[0],
            ),
            patch.object(control, "write", side_effect=late),
        ):
            with self.assertRaisesRegex(RuntimeError, "deadline_elapsed_during_publication"):
                publish_outcome(context, invocation, observation, output, control, 0.0, body, None)
        raw = control.read("outcome.json", 65536)
        self.assertEqual(
            json.loads(raw)["publication_rule"],
            "requires_external_parent_exit0_and_wall_observation",
        )
        with self.assertRaises(ValueError):
            validate_completed_publication(
                raw,
                b"",
                1,
                181_000_000_000,
                context,
                invocation,
                output.identity,
                self.settled_inventory(output, control),
            )

    def test_consumer_rejects_malformed_nested_fields_after_rehash(self):
        started = time.monotonic()
        output, control, context, invocation, observation, result = self.result_fixture()
        result_ref = output.write("child-result.json", C(result), 65536)
        receipt = publish_outcome(
            context, invocation, observation, output, control, started, result, result_ref
        )
        original = receipt["outcome"]
        inventory = self.settled_inventory(output, control)
        elapsed = int((time.monotonic() - started) * 1e9) + 1000
        variants = {
            "child_pid": (None, True, 0, 1.0, "123"),
            "owned_group_cleanup": (None, 0, "not-a-boolean"),
            "output_identity": (
                None,
                {"device": False, "inode": 1},
                {**output.identity, "inode": output.identity["inode"] + 1},
                {**output.identity, "unknown": 1},
            ),
            "child_result_ref": (
                None,
                dict(bytes=True, sha256="f" * 64),
                dict(bytes=0, sha256="f" * 64),
            ),
            "invocation_ref": (None, dict(bytes=True, sha256="f" * 64)),
            "signal": (9,),
            "source_sha256": ({"unknown": "f" * 64},),
        }
        for field, values in variants.items():
            for value in values:
                body = copy.deepcopy(original)
                body[field] = value
                raw = C(body)
                status = C(
                    dict(
                        schema_version=1,
                        protocol="fixture-s2c-parent-publication-v1",
                        receipt_ref=ref(raw),
                        execution_disposition="completed",
                        total_artifact_bytes=body["prior_artifact_bytes"] + len(raw),
                        post_publication_elapsed_ns=receipt["post_publication_elapsed_ns"],
                    )
                )
                with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                    validate_completed_publication(
                        raw, status, 0, elapsed, context, invocation, output.identity, inventory
                    )

    def test_consumer_requires_all_frozen_evidence_even_with_rehashed_inventory(self):
        started = time.monotonic()
        output, control, context, invocation, observation, result = self.result_fixture()
        result_ref = output.write("child-result.json", C(result), 65536)
        receipt = publish_outcome(
            context, invocation, observation, output, control, started, result, result_ref
        )
        original = receipt["outcome"]
        elapsed = int((time.monotonic() - started) * 1e9) + 1000
        variants = [{}]
        for name in original["inventory"]:
            changed = copy.deepcopy(original["inventory"])
            changed.pop(name)
            variants.append(changed)
        changed = copy.deepcopy(original["inventory"])
        for i in range(3):
            changed[f"output/proof-{i}.json"] = dict(bytes=1, sha256="f" * 64)
        variants.append(changed)
        for name in ("output/../input.json", "unknown/input.json", "output/nested/file"):
            changed = copy.deepcopy(original["inventory"])
            changed[name] = dict(bytes=1, sha256="f" * 64)
            variants.append(changed)
        for index, inventory in enumerate(variants):
            body = copy.deepcopy(original)
            body["inventory"] = inventory
            body["prior_artifact_bytes"] = sum(value["bytes"] for value in inventory.values())
            raw = C(body)
            status = C(
                dict(
                    schema_version=1,
                    protocol="fixture-s2c-parent-publication-v1",
                    receipt_ref=ref(raw),
                    execution_disposition="completed",
                    total_artifact_bytes=body["prior_artifact_bytes"] + len(raw),
                    post_publication_elapsed_ns=receipt["post_publication_elapsed_ns"],
                )
            )
            with self.subTest(variant=index), self.assertRaises(ValueError):
                # Even pretending this changed inventory was externally supplied
                # cannot remove the required frozen input/proof/control evidence.
                validate_completed_publication(
                    raw, status, 0, elapsed, context, invocation, output.identity, inventory
                )

    def test_failure_has_durable_external_receipt(self):
        started = time.monotonic()
        result, output, control = self.launch("raise SystemExit(7)")
        invocation = ref(control.read("invocation.json", 65536))
        published = publish_outcome(self.context(), invocation, result, output, control, started)
        raw = control.read("outcome.json", 65536)
        body = json.loads(raw)
        self.assertEqual(published["receipt_ref"], ref(raw))
        self.assertEqual(body["execution_disposition"], "allocation_unavailable")
        self.assertEqual(body["parent_reason"], "child_nonzero")
        self.assertTrue(body["inventory_complete"])
        self.assertEqual(body["prior_artifact_bytes"] + len(raw), published["total_artifact_bytes"])
        self.assertNotIn("control/outcome.json", body["inventory"])

    def test_replaced_output_still_has_independent_failure_receipt(self):
        output, control = self.directories()
        invocation = ref(control.read("invocation.json", 65536))
        moved = output.path.with_name("moved")
        output.path.rename(moved)
        output.path.mkdir()
        sentinel = output.path / "foreign"
        sentinel.write_bytes(b"not ours")
        observation = dict(
            child_pid=None,
            child_exit=None,
            parent_reason="artifact_integrity_error",
            direct_child_reaped=False,
            owned_group_cleanup=False,
        )
        receipt = publish_outcome(
            self.context(), invocation, observation, output, control, time.monotonic()
        )
        self.assertEqual(receipt["outcome"]["execution_disposition"], "execution_integrity_error")
        self.assertFalse(receipt["outcome"]["inventory_complete"])
        self.assertIsNone(receipt["total_artifact_bytes"])
        self.assertEqual(list(output.path.iterdir()), [sentinel])
        self.assertTrue((control.path / "outcome.json").is_file())

    def test_publication_failure_is_propagated_without_claimed_receipt(self):
        output, control = self.directories()
        invocation = ref(control.read("invocation.json", 65536))
        observation = dict(
            child_pid=None,
            child_exit=None,
            parent_reason="spawn_failure",
            direct_child_reaped=False,
            owned_group_cleanup=False,
        )
        with patch.object(control, "write", side_effect=OSError("injected ENOSPC")):
            with self.assertRaises(OSError):
                publish_outcome(
                    self.context(), invocation, observation, output, control, time.monotonic()
                )
        self.assertEqual([p.name for p in control.path.iterdir()], ["invocation.json"])

    def test_checker_unavailable_and_mismatch_cannot_complete(self):
        observation = dict(parent_reason=None, child_exit=0)
        for checker in ("allocation_unavailable", "quota_infeasible", None):
            body = dict(
                solver_state="software_graph_feasible",
                checker_state=checker,
                operational_stop=None,
                failure_reason=None,
            )
            with self.subTest(checker=checker):
                self.assertNotEqual(disposition(observation, body)[0], "completed")
        signal_case = dict(parent_reason=None, child_exit=-9)
        self.assertEqual(
            disposition(signal_case, None), ("allocation_unavailable", "child_signal_unknown_cause")
        )

    def test_imports_do_not_load_core_models_or_run_main(self):
        import subprocess

        root = Path(__file__).resolve().parents[1]
        script = """
import importlib.abc,runpy,sys
class Block(importlib.abc.MetaPathFinder):
 def find_spec(self,name,path=None,target=None):
  if name.split('.')[0] in {'cmt_rl','cmt_verifier','numpy','torch','trl','transformers','peft'}:
   raise RuntimeError('unexpected core/native import')
sys.meta_path.insert(0,Block())
runpy.run_path(sys.argv[1],run_name='import_only')
"""
        for filename in ("run_abstract.py", "child_abstract.py"):
            path = root / "tools/judge_fixture_solver" / filename
            result = subprocess.run(
                [sys.executable, "-I", "-B", "-c", script, str(path)],
                capture_output=True,
                timeout=5,
            )
            self.assertEqual(result.returncode, 0, result.stderr.decode())

    def test_missing_execution_gate_stops_before_reservation_or_core_import(self):
        import subprocess

        root = Path(__file__).resolve().parents[1]
        runner = root / "tools/judge_fixture_solver/run_abstract.py"
        interpreter = root / ".venv-judge-fixture-s2c-core-v3/bin/python"
        with tempfile.TemporaryDirectory() as temporary:
            missing = Path(temporary) / "no-approval.json"
            script = """
from pathlib import Path
import runpy,sys
namespace=runpy.run_path(sys.argv[1],run_name='guard_test')
f=namespace['preflight'];f.__globals__['EXECUTION']=Path(sys.argv[2])
try:f('zero')
except FileNotFoundError:pass
else:raise RuntimeError('missing gate did not stop')
assert not any(n in sys.modules for n in ('cmt_rl','cmt_verifier','numpy','torch'))
print('blocked_without_core_import')
"""
            result = subprocess.run(
                [str(interpreter), "-I", "-B", "-c", script, str(runner), str(missing)],
                cwd=root,
                capture_output=True,
                timeout=5,
            )
            self.assertEqual(result.returncode, 0, result.stderr.decode())
            self.assertEqual(result.stdout, b"blocked_without_core_import\n")

    def test_positive_preflight_fixture_checks_installed_files_without_importing_core(self):
        import subprocess

        root = Path(__file__).resolve().parents[1]
        interpreter = root / ".venv-judge-fixture-s2c-core-v3/bin/python"
        script = """
import hashlib,json,os,runpy,sys
from pathlib import Path
real=Path(sys.argv[1]);fixture=Path(sys.argv[2])
g=runpy.run_path(str(real/'tools/judge_fixture_solver/run_abstract.py'),run_name='fixture_guard')
f=g['preflight'];g=f.__globals__;encode=g['C'];H=g['H'];R=g['ref']
pins={}
def put(relative,raw):
 p=fixture/relative;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(raw)
 pins[relative]=hashlib.sha256(raw).hexdigest();return p
sources={}
for name in g['SOURCES']:
 raw=(real/name).read_bytes();put(name,raw);sources[name]=hashlib.sha256(raw).hexdigest()
handoff=json.loads(g['HANDOFF'].read_bytes());wheel=handoff['wheel']['path']
put(wheel,(real/wheel).read_bytes())
hp=put('review/handoff.json',encode(handoff))
cp=put('review/core-acceptance.json',encode({'scope':'harmless_metadata_fixture'}))
ip=put('review/implementation.json',encode(dict(
 decision='approve_tools_only_S2c_operational_runner_source_implementation',
 operational_case_launch_authorized=False,input_sha256={})))
sp=put('review/source-acceptance.json',encode(dict(
 decision='accept_tools_only_solver_operational_source',source_sha256=sources,evidence_sha256={})))
cases={}
for case in g['CASES']:
 paths=g['case_paths'](case)
 for path in paths.values():put(str(path.relative_to(real)),path.read_bytes())
 raw=paths['input'].read_bytes()
 proofs=[]
 for kind in ('local','family','summary'):
  proof=paths[kind].read_bytes();proofs.append(dict(kind=kind,**R(proof),packet_sha256=H(kind,proof)))
 cases[case]=dict(input_path=str(paths['input'].relative_to(real)),
                  input_domain_sha256=H('input',raw),expected_proofs=proofs)
gate=fixture/'review/execution.json'
gate.write_bytes(encode(dict(schema_version=1,decision='approve_S2c_original_operational_cases',
 source_sha256=sources,input_sha256=dict(pins),limits=g['LIMITS'],cases=cases)))
g.update(ROOT=fixture,EXECUTION=gate,IMPLEMENTATION=ip,SOURCE_ACCEPTANCE=sp,
         HANDOFF=hp,ACCEPTANCE=cp)
os.chdir(fixture)
context=f('zero')
assert len(context['core_pins'])==66 and context['case']=='zero'
assert not any(n in sys.modules for n in ('cmt_rl','cmt_verifier','numpy','torch','trl'))
assert not (fixture/'artifacts/judge-fixtures/s2c/operational-v1').exists()
reviewed=json.loads(ip.read_bytes())
reviewed['input_sha256']={'review/core-acceptance.json':'f'*64}
ip.write_bytes(encode(reviewed))
gate_body=json.loads(gate.read_bytes())
gate_body['input_sha256']['review/implementation.json']=hashlib.sha256(ip.read_bytes()).hexdigest()
gate.write_bytes(encode(gate_body))
try:f('zero')
except ValueError as error:assert str(error)=='conflicting_review_pin',str(error)
else:raise RuntimeError('contradictory reviewed ancestor was overwritten')
print('metadata_only_preflight_passed')
"""
        with tempfile.TemporaryDirectory() as temporary:
            result = subprocess.run(
                [str(interpreter), "-I", "-B", "-c", script, str(root), temporary],
                capture_output=True,
                timeout=10,
            )
            self.assertEqual(result.returncode, 0, result.stderr.decode())
            self.assertEqual(result.stdout, b"metadata_only_preflight_passed\n")


if __name__ == "__main__":
    unittest.main()
