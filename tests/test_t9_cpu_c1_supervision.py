"""Harmless actual subprocess faults; never construct a model."""

import json
import os
import signal
import sys
import tempfile
import time
import unittest
from pathlib import Path

from tools.t9_cpu_recovery.run_c1_trainer_probe import Limits, artifact_bytes, supervise


class SupervisionTests(unittest.TestCase):
    def run_child(self, script, *, limits=None):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        output = Path(temporary.name) / "attempt"
        result = supervise(
            [sys.executable, "-I", "-B", "-c", script], output, limits or Limits(wall_seconds=2)
        )
        self.assertTrue(result["child_reaped"])
        self.assertTrue((output / "attempt.reserved").is_file())
        return result, output

    def test_normal_child(self):
        result, output = self.run_child("print('observed')")
        self.assertEqual(result["status"], "passed")
        self.assertEqual((output / "child.log").read_bytes(), b"observed\n")

    def test_nonzero_is_preserved(self):
        result, _ = self.run_child("raise SystemExit(7)")
        self.assertEqual(result["child_exit"], 7)
        self.assertEqual(result["status"], "failed_original_preserved")

    def test_eof_does_not_cancel_deadline(self):
        result, _ = self.run_child(
            "import os,time;os.close(1);os.close(2);time.sleep(10)", limits=Limits(wall_seconds=0.2)
        )
        self.assertEqual(result["reason"], "absolute_wall_limit")
        self.assertLess(result["elapsed_seconds"], 2)

    def test_excess_log_is_bounded(self):
        result, output = self.run_child(
            "import os;os.write(1,b'x'*20000)", limits=Limits(log_bytes=1024)
        )
        self.assertEqual(result["reason"], "log_byte_limit")
        self.assertEqual((output / "child.log").stat().st_size, 1024)

    def test_existing_output_is_untouched(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "attempt"
            output.mkdir()
            sentinel = output / "original"
            sentinel.write_bytes(b"old evidence")
            with self.assertRaises(FileExistsError):
                supervise(
                    [sys.executable, "-c", "raise SystemExit('must not run')"], output, Limits()
                )
            self.assertEqual(list(output.iterdir()), [sentinel])
            self.assertEqual(sentinel.read_bytes(), b"old evidence")

    def test_sidecars_and_nested_files_are_counted(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "ledger.sqlite-wal").write_bytes(b"x" * 11)
            (root / "ledger.sqlite-shm").write_bytes(b"x" * 13)
            (root / "nested").mkdir()
            (root / "nested/data").write_bytes(b"x" * 17)
            self.assertEqual(artifact_bytes(root), 41)
            (root / "alias").symlink_to(root / "nested/data")
            with self.assertRaisesRegex(ValueError, "artifact_file_type"):
                artifact_bytes(root)

    def test_aggregate_limit_stops_child(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "attempt"
            script = (
                "from pathlib import Path;import time;"
                f"Path({str(output / 'ledger.sqlite-wal')!r}).write_bytes(b'x'*9000);time.sleep(10)"
            )
            result = supervise(
                [sys.executable, "-I", "-B", "-c", script],
                output,
                Limits(
                    wall_seconds=2,
                    aggregate_bytes=10000,
                    log_bytes=1000,
                    failure_reserve_bytes=2000,
                ),
            )
            self.assertEqual(result["reason"], "aggregate_byte_limit")
            self.assertTrue(result["child_reaped"])

    def test_descendants_stopped_after_leader_and_artifact_fault(self):
        for artifact_fault in (False, True):
            with (
                self.subTest(artifact_fault=artifact_fault),
                tempfile.TemporaryDirectory() as temporary,
            ):
                root = Path(temporary)
                output, meta = root / "attempt", root / "owned-process.json"
                sleeper = "import os,time;os.close(1);os.close(2);time.sleep(20)"
                script = (
                    "import os,subprocess,sys,json;from pathlib import Path;"
                    f"p=subprocess.Popen([sys.executable,'-I','-B','-c',{sleeper!r}],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL);"
                    f"Path({str(meta)!r}).write_text(json.dumps(dict(pid=p.pid,group=os.getpgrp(),leader=os.getpid())));"
                    + (
                        f"Path({str(output / 'alias')!r}).symlink_to({str(meta)!r});"
                        if artifact_fault
                        else ""
                    )
                    + "os._exit(0)"
                )
                try:
                    result = supervise(
                        [sys.executable, "-I", "-B", "-c", script], output, Limits(wall_seconds=2)
                    )
                    self.assertEqual(result["status"], "failed_original_preserved")
                    self.assertTrue(result["child_reaped"])
                    self.assertIn(
                        result["reason"],
                        {"owned_descendants_after_leader", "supervision_integrity_error"},
                    )
                    owned = json.loads(meta.read_bytes())
                    self.assertEqual(owned["leader"], owned["group"])
                    proc = Path(f"/proc/{owned['pid']}/stat")
                    deadline = time.monotonic() + 1
                    state = None
                    while proc.exists() and time.monotonic() < deadline:
                        try:
                            state = proc.read_text().rsplit(")", 1)[1].split()[0]
                        except (FileNotFoundError, ProcessLookupError):
                            break
                        if state == "Z":
                            break
                        time.sleep(0.01)
                    else:
                        state = None if not proc.exists() else "live"
                    self.assertNotEqual(state, "live")
                finally:
                    if meta.exists():
                        owned = json.loads(meta.read_bytes())
                        if owned["leader"] == owned["group"]:
                            try:
                                os.killpg(owned["group"], signal.SIGKILL)
                            except ProcessLookupError:
                                pass

    def test_output_replacement_rejected_without_foreign_writes(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            output, moved = root / "attempt", root / "original"
            script = (
                "import os;from pathlib import Path;"
                f"os.rename({str(output)!r},{str(moved)!r});"
                f"Path({str(output)!r}).mkdir();"
                f"Path({str(output / 'foreign')!r}).write_bytes(b'sentinel')"
            )
            result = supervise(
                [sys.executable, "-I", "-B", "-c", script], output, Limits(wall_seconds=2)
            )
            self.assertEqual(result["status"], "failed_original_preserved")
            self.assertEqual(result["reason"], "supervision_integrity_error")
            self.assertEqual(sorted(p.name for p in output.iterdir()), ["foreign"])
            self.assertEqual((output / "foreign").read_bytes(), b"sentinel")
            self.assertTrue((moved / "attempt.reserved").is_file())

    def test_spawn_failure_keeps_reservation(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "attempt"
            result = supervise([str(Path(temporary) / "missing-executable")], output, Limits())
            self.assertEqual(result["status"], "failed_original_preserved")
            self.assertFalse(result["child_reaped"])
            self.assertTrue((output / "attempt.reserved").is_file())


class FullSupervisionTests(unittest.TestCase):
    def test_missing_execution_approval_stops_before_worker_import(self):
        from unittest.mock import patch

        from tools.t9_cpu_recovery import run_c1_trainer_probe as supervisor

        with tempfile.TemporaryDirectory() as temporary:
            with (
                patch.object(supervisor, "EXECUTION_APPROVAL", Path(temporary) / "missing.json"),
                patch.object(
                    supervisor, "_worker_module", side_effect=AssertionError("worker imported")
                ),
            ):
                with self.assertRaises(FileNotFoundError):
                    supervisor.main()
            self.assertEqual(list(Path(temporary).iterdir()), [])

    def test_supervisor_outcome_is_durable_bounded_process_metadata(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "attempt"
            result = supervise(
                [sys.executable, "-I", "-B", "-c", 'print("observed")'],
                root,
                Limits(wall_seconds=2),
            )
            raw = (root / "supervision.json").read_bytes()
            self.assertLess(len(raw), 65536)
            self.assertEqual(json.loads(raw), result)
            self.assertIs(result["native_checkpoint_or_recovery_authority"], False)
            self.assertFalse((root / "COMPLETE").exists())

    def test_process_success_is_not_native_compatibility_success(self):
        from tools.t9_cpu_recovery.run_c1_trainer_probe import _native_verdict

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "attempt"
            result = supervise(
                [sys.executable, "-I", "-B", "-c", "pass"], root, Limits(wall_seconds=2)
            )
            self.assertEqual(result["status"], "passed")
            with self.assertRaises(FileNotFoundError):
                _native_verdict(
                    root, result, "0" * 64, started=time.monotonic(), expected_invocation_raw=b"{}"
                )
            self.assertFalse((root / "COMPLETE").exists())

    def _native_attempt(self, root):
        from tools.t9_cpu_recovery import run_c1_trainer_probe as supervisor

        started = time.monotonic()
        binding = dict(
            gate_sha256="1" * 64, source_sha256={name: "2" * 64 for name in supervisor.SOURCE_FILES}
        )
        result = supervise(
            [sys.executable, "-I", "-B", "-c", "pass"],
            root,
            Limits(wall_seconds=2),
            started=started,
            binding=binding,
        )
        return result, started, (root / "invocation.json").read_bytes()

    def _metadata_stub(self, root):
        import hashlib

        data = b"pure software metadata stub, not native state"
        (root / "observed.bin").write_bytes(data)
        from tools.t9_cpu_recovery import run_c1_trainer_probe as supervisor

        child_refs = {}
        for name in sorted(
            (supervisor.REQUIRED_NATIVE_FILES - {"g4-ledger.sqlite"}) | {"observed.bin"}
        ):
            raw = data if name == "observed.bin" else b"{}"
            (root / name).write_bytes(raw)
            child_refs[name] = {"bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}
        (root / "g4-ledger.sqlite").write_bytes(b"metadata stub, not an actual database")
        return dict(
            status="native_compatibility_passed",
            train_calls=1,
            native_updates=2,
            native_generations=2,
            full_B=4,
            total_originals=8,
            G4_ready_vectors=2,
            G4_format_zero_slots=8,
            judge_calls=0,
            native_constructor_seed_sites_preserved=2,
            judge_cache_created=False,
            recoverable=False,
            committed_graph=False,
            accepted_1024_profile_qualified=False,
            RNG_replay_proven=False,
            native_repeat_sampler_generator_present=False,
            all_adapter_gradients_finite=True,
            observed_adapter_changes=[],
            loss_hex="0x0.0p+0",
            native_metrics={},
            final_observation_ref=child_refs["observed.bin"],
            actual_config_sha256=child_refs["c1-config.json"]["sha256"],
            G4_counts=dict(
                updates=2, snapshot_slots=8, parent_links=0, ready_slots=8, sealed_vectors=2
            ),
            child_data_files=child_refs,
        )

    def test_final_evidence_metadata_and_completion_marker_byte_binding(self):
        import hashlib

        from tools.t9_cpu_recovery.run_c1_trainer_probe import _native_verdict

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "attempt"
            result, started, invocation = self._native_attempt(root)
            value = self._metadata_stub(root)
            (root / "native-result.json").write_bytes(
                json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
            )
            verdict = _native_verdict(
                root, result, "1" * 64, started=started, expected_invocation_raw=invocation
            )
            evidence = (root / "native-evidence.json").read_bytes()
            marker = json.loads((root / "COMPLETE").read_bytes())
            self.assertEqual(marker["evidence_ref"]["sha256"], hashlib.sha256(evidence).hexdigest())
            self.assertEqual(verdict["status"], "passed")
            self.assertIs(marker["recoverable"], False)
            self.assertIs(marker["committed_graph"], False)
            self.assertEqual(
                json.loads(evidence)["files"]["observed.bin"],
                value["child_data_files"]["observed.bin"],
            )

    def test_tamper_false_authority_and_boolean_counts_do_not_complete(self):
        from tools.t9_cpu_recovery.run_c1_trainer_probe import _native_verdict

        for attack in ("bytes", "recovery", "boolean", "cache", "failure"):
            with self.subTest(attack=attack), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary) / "attempt"
                result, started, invocation = self._native_attempt(root)
                value = self._metadata_stub(root)
                if attack == "bytes":
                    (root / "observed.bin").write_bytes(b"tampered")
                elif attack == "recovery":
                    value["recoverable"] = True
                elif attack == "boolean":
                    value["train_calls"] = True
                elif attack == "cache":
                    (root / "forbidden-judge-cache.sqlite").write_bytes(b"not a DB")
                else:
                    (root / "failure.json").write_text("{}")
                (root / "native-result.json").write_bytes(
                    json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
                )
                with self.assertRaises(ValueError):
                    _native_verdict(
                        root, result, "1" * 64, started=started, expected_invocation_raw=invocation
                    )
                self.assertFalse((root / "COMPLETE").exists())


if __name__ == "__main__":
    unittest.main()


class PublicationBoundaryTests(unittest.TestCase):
    _native_attempt = FullSupervisionTests._native_attempt
    _metadata_stub = FullSupervisionTests._metadata_stub

    def _case(self, root):
        from tools.t9_cpu_recovery import run_c1_trainer_probe as supervisor

        result, started, invocation = self._native_attempt(root)
        (root / "native-result.json").write_bytes(supervisor._encode(self._metadata_stub(root)))
        verdict = supervisor._native_verdict(
            root,
            result,
            "1" * 64,
            started=started,
            expected_invocation_raw=invocation,
        )
        evidence = (root / "native-evidence.json").read_bytes()
        artifacts = {name: (root / name).read_bytes() for name in json.loads(evidence)["files"]}
        return dict(
            invocation_raw=invocation,
            evidence_raw=evidence,
            marker_raw=(root / "COMPLETE").read_bytes(),
            status_raw=supervisor._encode(verdict),
            parent_exit=0,
            parent_elapsed_ns=int((time.monotonic() - started) * 1e9) + 1000000,
            expected_gate_sha256="1" * 64,
            expected_source_sha256={name: "2" * 64 for name in supervisor.SOURCE_FILES},
            expected_output_identity=json.loads(invocation)["output_identity"],
            artifacts=artifacts,
        )

    def test_complete_external_observation_and_exact_inventory(self):
        from tools.t9_cpu_recovery import run_c1_trainer_probe as supervisor

        with tempfile.TemporaryDirectory() as temporary:
            case = self._case(Path(temporary) / "attempt")
            result = supervisor.validate_completed_publication(**case)
            self.assertIs(result["recoverable"], False)
            self.assertEqual(result["status"], "C1_native_compatibility_passed")

    def test_consumer_rejects_foreign_types_missing_inventory_and_rehashed_forgeries(self):
        import copy

        from tools.t9_cpu_recovery import run_c1_trainer_probe as supervisor

        with tempfile.TemporaryDirectory() as temporary:
            original = self._case(Path(temporary) / "attempt")
            mutations = (
                ("parent_exit", True),
                ("parent_exit", 1),
                ("parent_elapsed_ns", 180000000001),
                ("parent_elapsed_ns", True),
                ("expected_output_identity", {"device": 0, "inode": 1}),
                ("expected_output_identity", {"device": True, "inode": 1}),
            )
            for field, value in mutations:
                case = dict(original)
                case[field] = value
                with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                    supervisor.validate_completed_publication(**case)
            attacks = (
                ("output_identity", None),
                ("output_identity", {"device": True, "inode": 1}),
                ("output_identity", {"device": 0, "inode": 1}),
                ("files", {}),
                ("recoverable", 0),
                ("schema_version", True),
                ("invocation_ref", {"bytes": True, "sha256": "f" * 64}),
            )
            for field, value in attacks:
                case = copy.deepcopy(original)
                evidence = json.loads(case["evidence_raw"])
                evidence[field] = value
                case["evidence_raw"] = supervisor._encode(evidence)
                marker = json.loads(case["marker_raw"])
                marker["evidence_ref"] = supervisor._ref(case["evidence_raw"])
                case["marker_raw"] = supervisor._encode(marker)
                status = json.loads(case["status_raw"])
                status["evidence_ref"] = marker["evidence_ref"]
                status["marker_ref"] = supervisor._ref(case["marker_raw"])
                case["status_raw"] = supervisor._encode(status)
                with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                    supervisor.validate_completed_publication(**case)
            for name in (
                "native-result.json",
                "observed.bin",
                "invocation.json",
                "supervision.json",
            ):
                case = copy.deepcopy(original)
                del case["artifacts"][name]
                with self.subTest(missing=name), self.assertRaises(ValueError):
                    supervisor.validate_completed_publication(**case)
            for name in ("../foreign", "/foreign", "a//b", "a\\b"):
                with self.subTest(name=name), self.assertRaises(ValueError):
                    supervisor._checked_inventory({name: {"bytes": 1, "sha256": "1" * 64}})

    def test_finalization_reuses_original_deadline_and_preserves_late_marker(self):
        from unittest.mock import patch

        from tools.t9_cpu_recovery import run_c1_trainer_probe as supervisor

        for during_publication in (False, True):
            with (
                self.subTest(during_publication=during_publication),
                tempfile.TemporaryDirectory() as temporary,
            ):
                root = Path(temporary) / "attempt"
                result, _, invocation = self._native_attempt(root)
                (root / "native-result.json").write_bytes(
                    supervisor._encode(self._metadata_stub(root))
                )
                clock = [179.0 if during_publication else 181.0]
                fsync = supervisor.os.fsync

                def delayed(fd, original=fsync, path=root, state=clock):
                    original(fd)
                    if (path / "COMPLETE").exists():
                        state[0] = 181.0

                with (
                    patch.object(
                        supervisor.time, "monotonic", side_effect=lambda state=clock: state[0]
                    ),
                    patch.object(supervisor.os, "fsync", side_effect=delayed),
                ):
                    with self.assertRaisesRegex(ValueError, "absolute_wall_limit"):
                        supervisor._native_verdict(
                            root, result, "1" * 64, started=0.0, expected_invocation_raw=invocation
                        )
                self.assertEqual((root / "COMPLETE").exists(), during_publication)
                self.assertTrue((root / "supervision.json").is_file())

    def test_declared_protocol_fields_match_source_and_required_evidence(self):
        from tools.t9_cpu_recovery import run_c1_trainer_probe as supervisor

        record = json.loads(supervisor.PROTOCOL_PATH.read_bytes())
        for name, fields in (
            ("invocation", supervisor.INVOCATION_FIELDS),
            ("evidence", supervisor.EVIDENCE_FIELDS),
            ("marker", supervisor.MARKER_FIELDS),
            ("status", supervisor.STATUS_FIELDS),
            ("supervision", supervisor.SUPERVISION_FIELDS),
            ("native_result", supervisor.NATIVE_FIELDS),
        ):
            self.assertEqual(set(record["records"][name]["fields"]), set(fields))
        required = json.loads(
            (
                supervisor.PROTOCOL_PATH.parent / "source-publication-required-evidence-v1.json"
            ).read_bytes()
        )
        self.assertEqual(set(required["required_native_files"]), supervisor.REQUIRED_NATIVE_FILES)

    def test_consumer_rehashed_missing_required_evidence_and_nested_forgery(self):
        import copy

        from tools.t9_cpu_recovery import run_c1_trainer_probe as supervisor

        def rebind(case):
            evidence = json.loads(case["evidence_raw"])
            evidence["files"] = {
                name: supervisor._ref(raw) for name, raw in case["artifacts"].items()
            }
            case["evidence_raw"] = supervisor._encode(evidence)
            marker = json.loads(case["marker_raw"])
            marker["evidence_ref"] = supervisor._ref(case["evidence_raw"])
            case["marker_raw"] = supervisor._encode(marker)
            status = json.loads(case["status_raw"])
            status["evidence_ref"] = marker["evidence_ref"]
            status["marker_ref"] = supervisor._ref(case["marker_raw"])
            status["total_artifact_bytes"] = (
                sum(len(raw) for raw in case["artifacts"].values())
                + len(case["evidence_raw"])
                + len(case["marker_raw"])
            )
            case["status_raw"] = supervisor._encode(status)

        with tempfile.TemporaryDirectory() as temporary:
            original = self._case(Path(temporary) / "attempt")
            for name in ("invocation.json", "update1-originals.json", "update2-G4-vector.json"):
                case = copy.deepcopy(original)
                del case["artifacts"][name]
                native = json.loads(case["artifacts"]["native-result.json"])
                native["child_data_files"].pop(name, None)
                case["artifacts"]["native-result.json"] = supervisor._encode(native)
                rebind(case)
                with self.subTest(missing=name), self.assertRaises(ValueError):
                    supervisor.validate_completed_publication(**case)
            for field, value in (
                ("child_exit", False),
                ("child_reaped", 1),
                ("output_inode", True),
                ("log_bytes", False),
                ("elapsed_seconds", True),
                ("schema_version", 1.0),
            ):
                case = copy.deepcopy(original)
                body = json.loads(case["artifacts"]["supervision.json"])
                body[field] = value
                case["artifacts"]["supervision.json"] = supervisor._encode(body)
                rebind(case)
                with self.subTest(field=field), self.assertRaises(ValueError):
                    supervisor.validate_completed_publication(**case)
            case = copy.deepcopy(original)
            foreign = {"device": 0, "inode": 1}
            invocation = json.loads(case["invocation_raw"])
            invocation["output_identity"] = foreign
            case["invocation_raw"] = supervisor._encode(invocation)
            case["artifacts"]["invocation.json"] = case["invocation_raw"]
            for field in ("evidence_raw", "marker_raw", "status_raw"):
                body = json.loads(case[field])
                body["output_identity"] = foreign
                body["invocation_ref"] = supervisor._ref(case["invocation_raw"])
                case[field] = supervisor._encode(body)
            rebind(case)
            with self.assertRaisesRegex(ValueError, "invocation_binding"):
                supervisor.validate_completed_publication(**case)
