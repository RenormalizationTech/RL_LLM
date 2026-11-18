"""Literal independent C1 token references; no native tokenizer imports."""

import json
import subprocess
import sys
import unittest
from pathlib import Path

from tools.t9_cpu_recovery.c1_trainer_probe import (
    MetadataError,
    observe_completion,
    validate_prompt,
)

ROOT = Path(__file__).resolve().parents[1]


class MetadataTests(unittest.TestCase):
    def test_reviewed_vectors(self):
        reference = json.loads(
            (ROOT / "results/reviews/t9_cpu_c1_token_reference.json").read_bytes()
        )
        for vector in reference["vectors"]:
            with self.subTest(vector["name"]):
                if not vector["expected_accept"]:
                    with self.assertRaisesRegex(
                        MetadataError, "^" + vector["expected_reason"] + "$"
                    ):
                        observe_completion(vector["rectangular_row"])
                    continue
                result = observe_completion(vector["rectangular_row"])
                self.assertEqual(result.effective_ids, tuple(vector["effective_ids"]))
                self.assertEqual(result.completion_mask, tuple(vector["completion_mask"]))
                self.assertEqual(result.raw, vector["raw_ascii"].encode("ascii"))
                self.assertEqual(result.termination, vector["termination"])
                self.assertEqual(result.truncated, vector["truncated"])

    def test_float_and_extra_eos_are_invalid(self):
        for row in ([39.0, 1], [39, 1, 1], "A", None):
            with self.subTest(row=row), self.assertRaises(MetadataError):
                observe_completion(row)

    def test_same_text_preserves_distinct_exposures(self):
        a, b = observe_completion([39, 1]), observe_completion([39, 2, 1])
        self.assertEqual(a.raw, b.raw)
        self.assertNotEqual(a.effective_ids, b.effective_ids)

    def test_mutable_subclass_cannot_change_validated_ids(self):
        class Changing(list):
            calls = 0

            def __iter__(self):
                self.calls += 1
                return iter([39, 1] if self.calls == 1 else [-1, 1])

        with self.assertRaisesRegex(MetadataError, "completion_container"):
            observe_completion(Changing([39, 1]))
        row = [39, 1]
        result = observe_completion(row)
        row[0] = -1
        self.assertEqual(result.effective_ids, (39, 1))

    def test_import_has_no_native_dependency(self):
        script = """
import importlib.abc, importlib.util, sys
class Block(importlib.abc.MetaPathFinder):
 def find_spec(self, fullname, path=None, target=None):
  blocked={'torch','numpy','transformers','trl','peft','datasets','cmt_rl','cmt_verifier'}
  if fullname.split('.')[0] in blocked:
   raise RuntimeError('native import: '+fullname)
sys.meta_path.insert(0, Block())
spec=importlib.util.spec_from_file_location('candidate',sys.argv[1])
m=importlib.util.module_from_spec(spec);sys.modules['candidate']=m;spec.loader.exec_module(m)
"""
        for filename in ("c1_trainer_probe.py", "run_c1_trainer_probe.py"):
            source = ROOT / "tools/t9_cpu_recovery" / filename
            with self.subTest(filename=filename):
                result = subprocess.run(
                    [sys.executable, "-I", "-B", "-c", script, str(source)],
                    capture_output=True,
                    timeout=5,
                )
                self.assertEqual(result.returncode, 0, result.stderr.decode())

    def test_exact_public_prompt_and_untruncated_reference_ids(self):
        design = json.loads(
            (ROOT / "results/reviews/t9_cpu_c1_trainer_design_v3.json").read_bytes()
        )
        prompt = design["public_task"]["prompt_ascii"]
        expected_path = (
            ROOT / "artifacts/t9-cpu-recovery/c1-token-reference-v1/prompt-ids.canonical.json"
        )
        expected = json.loads(expected_path.read_bytes())
        self.assertEqual(validate_prompt(prompt), tuple(expected))
        for changed in (prompt[:1024], prompt[:-1], prompt + " ", prompt.replace("2", "3", 1)):
            with self.subTest(length=len(changed)), self.assertRaises(MetadataError):
                validate_prompt(changed)


class FullSourceMetadataTests(unittest.TestCase):
    def test_typed_canonical_configuration_guards_preserve_nested_types(self):
        from tools.t9_cpu_recovery.c1_trainer_probe import encode, normalize

        for actual, expected in (
            ({"option": True}, {"option": 1}),
            ({"option": {"items": [False]}}, {"option": {"items": [0]}}),
            ({"option": 0.0}, {"option": 0}),
        ):
            self.assertNotEqual(encode(normalize(actual)), encode(normalize(expected)))
        self.assertEqual(
            encode(normalize({"option": [True, 1]})), encode(normalize({"option": [True, 1]}))
        )
        source = Path("tools/t9_cpu_recovery/c1_trainer_probe.py").read_text()
        self.assertIn("encode(normalize(actual)) == encode(normalize(expected))", source)
        self.assertIn("encode(normalize(trainer.generation_config.to_dict()))", source)

    def test_pin_merge_rejects_reviewed_and_computed_conflicts(self):
        from tools.t9_cpu_recovery.c1_trainer_probe import MetadataError, _merge_pins, digest

        reviewed = {"review.json": "1" * 64}
        self.assertEqual(_merge_pins(reviewed, dict(reviewed)), reviewed)
        for contradictory in ("2" * 64, digest(b"actual contradictory bytes")):
            with self.assertRaisesRegex(MetadataError, "conflicting_pin:review.json"):
                _merge_pins(reviewed, {"other.json": "3" * 64}, {"review.json": contradictory})
        self.assertEqual(reviewed, {"review.json": "1" * 64})
        for invalid in ({"../outside": "1" * 64}, {"a": True}, {"a": "g" * 64}):
            with self.assertRaises(MetadataError):
                _merge_pins(reviewed, invalid)

    def test_bitwise_float_observer_including_nan_and_signed_zero(self):
        import struct
        from types import SimpleNamespace

        from tools.t9_cpu_recovery.c1_trainer_probe import same_tensor_bits

        class Tensor:
            def __init__(self, raw, shape=(), dtype="float32", device="cpu"):
                self.raw, self.shape, self.dtype = raw, shape, dtype
                self.device = SimpleNamespace(type=device)

            def detach(self):
                return self

            def contiguous(self):
                return self

            def reshape(self, *shape):
                self_test.assertEqual(shape, (-1,))
                return self

            def view(self, dtype):
                self_test.assertEqual(dtype, "uint8")
                return self.raw

        class Torch:
            uint8 = "uint8"

            @staticmethod
            def equal(a, b):
                self_test.assertIs(type(a), bytes)
                self_test.assertIs(type(b), bytes)
                return a == b

        self_test = self
        nan = struct.pack("<I", 0x7FC01234)
        self.assertTrue(same_tensor_bits(Torch, Tensor(nan), Tensor(nan)))
        self.assertFalse(
            same_tensor_bits(
                Torch, Tensor(struct.pack("<I", 0)), Tensor(struct.pack("<I", 0x80000000))
            )
        )
        self.assertFalse(same_tensor_bits(Torch, Tensor(nan), Tensor(nan, shape=(1,))))
        self.assertFalse(same_tensor_bits(Torch, Tensor(nan), Tensor(nan, dtype="float64")))

    def test_owned_writer_create_only_bounds_close_and_identity(self):
        import hashlib
        import tempfile

        from tools.t9_cpu_recovery.c1_trainer_probe import OwnedOutput

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "owned"
            root.mkdir()
            info = root.stat()
            writer = OwnedOutput(root, (info.st_dev, info.st_ino))
            try:
                ref = writer.save("original.bin", b"actual")
                self.assertEqual(ref, dict(bytes=6, sha256=hashlib.sha256(b"actual").hexdigest()))
                with self.assertRaises(FileExistsError):
                    writer.save("original.bin", b"new")
                for name in ("../foreign", "a/b", "a\\b", "."):
                    with self.subTest(name=name), self.assertRaises(MetadataError):
                        writer.save(name, b"x")
                with self.assertRaises(MetadataError):
                    writer.save("large.bin", b"x" * (2 * 1024 * 1024 + 1))
                self.assertEqual((root / "original.bin").read_bytes(), b"actual")
                backup = root.with_name("old-owned")
                root.rename(backup)
                root.mkdir()
                with self.assertRaisesRegex(MetadataError, "output_identity_changed"):
                    writer.save("new.bin", b"no")
                self.assertEqual(list(root.iterdir()), [])
            finally:
                writer.close()
            with self.assertRaisesRegex(MetadataError, "output_closed"):
                writer.save("closed", b"x")

    def test_wrong_output_identity_closes_setup_fd(self):
        import os
        import tempfile

        from tools.t9_cpu_recovery.c1_trainer_probe import OwnedOutput

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            info = root.stat()
            before = len(os.listdir("/proc/self/fd"))
            with self.assertRaisesRegex(MetadataError, "output_identity_changed"):
                OwnedOutput(root, (info.st_dev, info.st_ino + 1))
            self.assertEqual(len(os.listdir("/proc/self/fd")), before)

    def test_native_metadata_normalization_and_bounded_diagnostics(self):
        from tools.t9_cpu_recovery.c1_trainer_probe import Diagnostics, normalize

        self.assertEqual(
            normalize({"x": -0.0, "set": {"v", "q"}}),
            {"x": {"float_hex": "-0x0.0p+0"}, "set": ["q", "v"]},
        )
        for value in (float("nan"), float("inf"), object()):
            with self.assertRaises(MetadataError):
                normalize(value)
        diagnostics = Diagnostics()
        for _ in range(64):
            diagnostics.append("bounded")
        with self.assertRaises(MetadataError):
            diagnostics.append("overflow")
        self.assertEqual(len(diagnostics.records), 64)

    def test_missing_execution_gate_never_enters_native_code(self):
        import tempfile
        from types import SimpleNamespace
        from unittest.mock import patch

        from tools.t9_cpu_recovery import c1_trainer_probe as worker

        with tempfile.TemporaryDirectory() as temporary:
            with (
                patch.object(worker.sys, "prefix", str(worker.ENVIRONMENT)),
                patch.object(worker.sys, "flags", SimpleNamespace(optimize=0, isolated=1)),
                patch.object(worker.sys, "dont_write_bytecode", True),
                patch.dict(worker.os.environ, worker.CPU_ENV, clear=True),
                patch.object(
                    worker, "EXECUTION_APPROVAL", Path(temporary) / "missing-approval.json"
                ),
                patch.object(worker, "_native_work", side_effect=AssertionError("native called")),
            ):
                with self.assertRaises(FileNotFoundError):
                    worker.launch_preflight()
            self.assertEqual(list(Path(temporary).iterdir()), [])

    def test_sanitized_launch_environment_makes_no_hashseed_claim(self):
        import os
        from unittest.mock import patch

        from tools.t9_cpu_recovery.run_c1_trainer_probe import launch_environment

        with patch.dict(
            os.environ,
            {
                "PATH": "/usr/bin:/bin",
                "HOME": "/original/user/home",
                "PYTHONPATH": "foreign",
                "HF_TOKEN": "secret",
                "OPENAI_API_KEY": "secret",
                "PYTHONHASHSEED": "0",
                "CUDA_VISIBLE_DEVICES": "0",
            },
            clear=True,
        ):
            env = launch_environment()
        self.assertEqual(env["CUDA_VISIBLE_DEVICES"], "-1")
        for name in (
            "HOME",
            "PYTHONPATH",
            "PYTHONHOME",
            "HF_TOKEN",
            "OPENAI_API_KEY",
            "PYTHONHASHSEED",
        ):
            self.assertNotIn(name, env)

    def test_actual_sampler_handles_without_creating_generator_or_iteration(self):
        from types import SimpleNamespace

        from tools.t9_cpu_recovery.c1_trainer_probe import observe_sampler_handles

        class Generator:
            pass

        class Repeat:
            shuffle = False
            seed = 20261201
            mini_repeat_count = 4
            batch_size = 1
            repeat_count = 1
            num_samples = 1

            def __iter__(self):
                raise AssertionError("sampler iterated")

        sampler = Repeat()
        loader = SimpleNamespace(generator=None, batch_sampler=SimpleNamespace(sampler=sampler))
        handles, records = observe_sampler_handles(
            loader, Repeat, SimpleNamespace(Generator=Generator)
        )
        self.assertIn(sampler, handles)
        observed = next(x for x in records if "sampler_rng_state" in x)
        self.assertIsNone(observed["sampler_rng_state"])
        self.assertIs(observed["generator_present"], False)
        sampler.generator = Generator()
        with self.assertRaisesRegex(MetadataError, "native_repeat_sampler_profile"):
            observe_sampler_handles(loader, Repeat, SimpleNamespace(Generator=Generator))

    def test_native_source_keeps_two_framework_seed_sites_no_harness_reseed(self):
        import ast

        design = json.loads(
            (ROOT / "results/reviews/t9_cpu_c1_trainer_design_v4.json").read_bytes()
        )
        site = ROOT / ".venv-t9-cpu-recovery/lib/python3.13/site-packages"
        for filename, needle in [
            ("transformers/trainer.py", "set_seed(self.args.seed)"),
            ("trl/trainer/grpo_trainer.py", "set_seed(args.seed, device_specific=True)"),
        ]:
            self.assertIn(needle, (site / filename).read_text())
        source = (ROOT / "tools/t9_cpu_recovery/c1_trainer_probe.py").read_text()
        tree = ast.parse(source)
        seeds = [
            n
            for n in ast.walk(tree)
            if isinstance(n, ast.Call)
            and isinstance(n.func, ast.Attribute)
            and n.func.attr == "manual_seed"
        ]
        self.assertEqual(len(seeds), 1)
        self.assertEqual(seeds[0].args[0].value, 20261130)
        self.assertFalse(
            any(
                isinstance(n, ast.Call)
                and isinstance(n.func, ast.Attribute)
                and n.func.attr == "Generator"
                for n in ast.walk(tree)
            )
        )
        trains = [
            n
            for n in ast.walk(tree)
            if isinstance(n, ast.Call)
            and isinstance(n.func, ast.Attribute)
            and n.func.attr == "train"
        ]
        self.assertEqual(len(trains), 1)
        self.assertEqual(design["generation"]["full_ctor_to_dict_fields"]["min_new_tokens"], 0)
        self.assertEqual(design["public_task"]["prompt_bytes"], 1618)


if __name__ == "__main__":
    unittest.main()


class InstalledMockContractTests(unittest.TestCase):
    def test_installed58_contract_factory_with_native_import_traps_and_strict_stream(self):
        import hashlib

        worker = ROOT / "tools/t9_cpu_recovery/c1_trainer_probe.py"
        script = r"""
import ast, hashlib, importlib.abc, json, os, sys, types
from pathlib import Path

root = Path(sys.argv[1])
worker = Path(sys.argv[2])
expected = sys.argv[3]
forbidden = {
    "torch",
    "numpy",
    "transformers",
    "trl",
    "peft",
    "datasets",
    "safetensors",
    "tokenizers",
}


class Trap(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] in forbidden:
            raise RuntimeError("forbidden_native_import:" + name)


sys.meta_path.insert(0, Trap())
raw = worker.read_bytes()
assert hashlib.sha256(raw).hexdigest() == expected
module = types.ModuleType("_c1_metadata_factory_under_test")
module.__file__ = str(worker)
sys.modules[module.__name__] = module
exec(compile(raw, str(worker), "exec"), module.__dict__)
assert module.OUTPUT == root / "artifacts/t9-cpu-recovery/c1-native-trainer-v4"
assert module.EXECUTION_APPROVAL == root / "results/reviews/t9_cpu_c1_execution_approval_v4.json"
gate_before = module.EXECUTION_APPROVAL.read_bytes() if module.EXECUTION_APPROVAL.exists() else None
output_before = (
    tuple(sorted(p.name for p in module.OUTPUT.iterdir())) if module.OUTPUT.is_dir() else None
)


def no_effect(event, args):
    if event in {
        "subprocess.Popen",
        "sqlite3.connect",
        "socket.connect",
        "socket.bind",
        "socket.getaddrinfo",
        "os.mkdir",
        "os.rename",
        "os.remove",
        "os.rmdir",
    }:
        raise RuntimeError("forbidden_factory_side_effect:" + event)
    if event == "open" and args[2] & (
        os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND
    ):
        raise RuntimeError("forbidden_factory_write")


sys.addaudithook(no_effect)
site = root / ".venv-t9-cpu-recovery/lib/python3.13/site-packages"
assert Path(sys.prefix) == root / ".venv-t9-cpu-recovery"
handoff = root / "artifacts/judge-fixtures/s1/implementation/handoff.json"
assert hashlib.sha256(handoff.read_bytes()).hexdigest() == module.CORE_HANDOFF_SHA256
core = json.loads(handoff.read_bytes())["all_packaged_source_sha256"]
paths = [p for package in ("cmt_rl", "cmt_verifier") for p in (site / package).rglob("*.py")]
assert len(paths) == 58
for p in paths:
    assert hashlib.sha256(p.read_bytes()).hexdigest() == core["src/" + str(p.relative_to(site))]
for package in ("cmt_rl", "cmt_verifier"):
    assert (site / package / "py.typed").is_file()
receipt = module.preflight_mock_reward_contracts(core)
spec, policy = module.make_mock_reward_contracts()
packet = module.mock_reward_constructor_packet()
assert packet["spec_options"]["parameters"] == {"stream": False}
assert type(packet["spec_options"]["parameters"]["stream"]) is bool
assert spec.parameters_json == b'{"stream":false}' and spec.options_json == b"{}"
for k, v in packet["spec_options"].items():
    if k not in ("parameters", "options"):
        assert type(getattr(spec, k)) is type(v) and getattr(spec, k) == v, (
            k,
            type(getattr(spec, k)),
            type(v),
        )
assert type(policy.total_update_submissions) is int and policy.total_update_submissions == 0
assert policy.retry_policy.max_attempts == 1 and policy.cache_namespace == "c1-unused-cache"
assert policy.spec.model_dump_json() == spec.model_dump_json()
from cmt_rl.judge_contracts import FrozenJudgeSpec
from pydantic import ValidationError

negatives = []
for parameters in ({}, {"stream": 0}, {"stream": True}):
    options = module.mock_reward_constructor_packet()["spec_options"]
    options["parameters"] = parameters
    try:
        FrozenJudgeSpec.from_options(**options)
    except ValidationError:
        negatives.append(parameters)
    else:
        raise AssertionError("invalid_stream_accepted:" + repr(parameters))
assert len(negatives) == 3
packet["spec_options"]["parameters"]["stream"] = True
packet["policy_options"]["total_update_submissions"] = 5
again = module.mock_reward_constructor_packet()
assert again["spec_options"]["parameters"] == {"stream": False}
assert again["policy_options"]["total_update_submissions"] == 0
# A correct-shaped but false expected source map must fail; origins stay installed.
wrong = dict(core)
wrong["src/cmt_rl/judge_contracts.py"] = "f" * 64
try:
    module.preflight_mock_reward_contracts(wrong)
except module.MetadataError as exc:
    assert str(exc) == "contract_imported_source_pin"
else:
    raise AssertionError("incorrect_imported_source_pin_accepted")
import cmt_rl.judge_contracts as contract_module

original_origin = contract_module.__file__
try:
    contract_module.__file__ = str(root / "src/cmt_rl/judge_contracts.py")
    try:
        module.preflight_mock_reward_contracts(core)
    except module.MetadataError as exc:
        assert str(exc) == "contract_installed_origin"
    else:
        raise AssertionError("foreign_origin_accepted")
finally:
    contract_module.__file__ = original_origin
native = next(
    n for n in ast.parse(raw).body if isinstance(n, ast.FunctionDef) and n.name == "_native_work"
)
calls = [n for n in ast.walk(native) if isinstance(n, ast.Call)]
assert (
    sum(isinstance(n.func, ast.Name) and n.func.id == "make_mock_reward_contracts" for n in calls)
    == 1
)
assert not any(
    isinstance(n.func, ast.Name) and n.func.id in ("FrozenJudgeSpec", "RewardPolicy", "RetryPolicy")
    for n in calls
)
assert not any(name.split(".")[0] in forbidden for name in sys.modules)
assert module.make_mock_reward_contracts()[0].parameters_json == b'{"stream":false}'
assert (
    module.EXECUTION_APPROVAL.read_bytes() if module.EXECUTION_APPROVAL.exists() else None
) == gate_before
assert (
    tuple(sorted(p.name for p in module.OUTPUT.iterdir())) if module.OUTPUT.is_dir() else None
) == output_before
print(
    json.dumps(
        dict(
            installed_core_files=58,
            type_markers=2,
            receipt=receipt,
            gate_and_output_unchanged=True,
            side_effect_audit_guard=True,
            negative_streams=negatives,
            packet_copy_isolation=True,
            wrong_import_pin_rejected=True,
            foreign_origin_rejected=True,
            single_native_factory_call=True,
            native_imports=False,
            DB_or_transport_or_format_calls=0,
        ),
        sort_keys=True,
    )
)
"""
        result = subprocess.run(
            [
                str(ROOT / ".venv-t9-cpu-recovery/bin/python"),
                "-I",
                "-B",
                "-c",
                script,
                str(ROOT),
                str(worker),
                hashlib.sha256(worker.read_bytes()).hexdigest(),
            ],
            cwd=ROOT,
            capture_output=True,
            timeout=20,
        )
        self.assertEqual(result.returncode, 0, result.stderr.decode())
        evidence = json.loads(result.stdout)
        self.assertEqual(evidence["installed_core_files"], 58)
        self.assertEqual(evidence["receipt"]["parameters_json"], '{"stream":false}')
        self.assertEqual(evidence["receipt"]["options_json"], "{}")
        self.assertIs(evidence["native_imports"], False)
        self.assertEqual(len(evidence["negative_streams"]), 3)


class SerializerObservationTests(unittest.TestCase):
    """Source-derived literal component shapes, never an observed native dump."""

    def components(self):
        from enum import Enum

        from tools.t9_cpu_recovery.leaf_contracts import ADAPTER

        class FixtureTaskType(Enum):
            CAUSAL_LM = "CAUSAL_LM"

        design = json.loads(
            (ROOT / "results/reviews/t9_cpu_c1_trainer_design_v4.json").read_bytes()
        )
        model = dict(design["fixed_training"]["model"])
        model.update(
            model_type="qwen3",
            id2label={0: "LABEL_0", 1: "LABEL_1"},
            label2id={"LABEL_0": 0, "LABEL_1": 1},
            dtype="float32",
            rope_scaling=None,
            layer_types=["full_attention"],
            architectures=None,
            initializer_range=0.02,
            rms_norm_eps=1e-6,
        )
        peft = {
            "default": dict(
                r=2,
                lora_alpha=4,
                lora_dropout=0.0,
                target_modules={"q_proj", "v_proj"},
                task_type=FixtureTaskType.CAUSAL_LM,
                peft_type="LORA",
                bias="none",
                use_dora=False,
                layers_to_transform=None,
                rank_pattern={},
                alpha_pattern={},
                runtime_config=dict(ephemeral_gpu_offload=False),
            )
        }
        spec = dict(
            schema_version=1,
            fingerprint_version="cmt-judge-fingerprint-v1",
            transport_kind="mock",
            defaults_resolved=True,
            endpoint="mock://c1-never-submitted",
            model_name="c1-unused-metadata",
            model_digest="1" * 64,
            quantization="not-executed",
            runtime_name="not-executed",
            runtime_version="1",
            runtime_artifact_digest="1" * 64,
            native_template_version="not-executed-v1",
            native_template_utf8="literal fixture",
            native_template_digest="1" * 64,
            application_template_version="judge-messages-v1",
            application_template_utf8="literal fixture",
            application_template_digest="1" * 64,
            renderer_version="judge-render-v1",
            response_codec_version="direct-score-v1",
            options_json="{}",
            parameters_json='{"stream":false}',
            runtime_files_json="{}",
            rubric_version="final-only-component-rubric-proposal-v1",
            rubric_proposal_sha256="1" * 64,
            rubric_public_json='{"fixture":true}',
            score_schema_version="judge-score-v1",
            score_schema_json='{"fixture":true}',
        )
        return dict(
            design_sha256="1" * 64,
            model=model,
            PEFT=peft,
            GRPO=design["fixed_training"]["GRPOConfig_constructor_proposal"],
            tokenizer=design["tokenizer_constructor"],
            generation=design["generation"]["full_ctor_to_dict_fields"],
            sorted_parameter_names=[name for name, _ in ADAPTER],
            source_sha256={"fixture-source.py": "1" * 64},
            native_runtime_versions=dict(
                python="3.13.3", torch="2.9.1+cpu", transformers="4.57.6", trl="0.24.0"
            ),
            never_submitted_judge_spec=spec,
        )

    def test_literal_default_map_golden_inverse_and_complete_packet(self):
        from tools.t9_cpu_recovery.c1_trainer_probe import (
            actual_config_observation,
            actual_config_observation_bytes,
            decode_model_label_entries,
            encode,
            model_config_observation,
        )

        source = self.components()
        original_model = source["model"]
        result = actual_config_observation(**source)
        field = result["model"]["id2label"]
        self.assertEqual(
            encode(field),
            b'{"encoding":"integer-label-entries-v1","entries":[[0,"LABEL_0"],[1,"LABEL_1"]]}',
        )
        inverse = decode_model_label_entries(field)
        self.assertEqual(
            tuple((type(k), k, v) for k, v in inverse.items()),
            ((int, 0, "LABEL_0"), (int, 1, "LABEL_1")),
        )
        self.assertEqual(result["protocol"], "t9cpu-c1-observed-profile-v2")
        self.assertIs(result["accepted_1024_profile_qualified"], False)
        declared = json.loads(
            (
                ROOT
                / "artifacts/t9-cpu-recovery/c1-worker-implementation"
                / "observation-serializer-protocol-v2.json"
            ).read_bytes()
        )
        self.assertEqual(set(result), set(declared["actual_profile_fields"]))
        raw = actual_config_observation_bytes(**source)
        self.assertEqual(raw, encode(result))
        self.assertEqual(raw, actual_config_observation_bytes(**source))
        self.assertEqual(result["generation"]["temperature"], {"float_hex": "0x1.0000000000000p+0"})
        self.assertEqual(result["PEFT"]["default"]["target_modules"], ["q_proj", "v_proj"])
        self.assertEqual(result["PEFT"]["default"]["task_type"], "CAUSAL_LM")
        self.assertEqual(original_model["id2label"], {0: "LABEL_0", 1: "LABEL_1"})
        self.assertTrue(all(type(k) is int for k in original_model["id2label"]))
        # Output mutations cannot reach input native-shaped metadata or constants.
        field["entries"][0][1] = "changed"
        result["PEFT"]["default"]["target_modules"][0] = "changed"
        self.assertEqual(original_model["id2label"][0], "LABEL_0")
        self.assertEqual(source["PEFT"]["default"]["target_modules"], {"q_proj", "v_proj"})
        self.assertEqual(
            model_config_observation(original_model)["id2label"]["entries"][0], [0, "LABEL_0"]
        )
        source["GRPO"]["generation_kwargs"]["max_new_tokens"] = 7
        self.assertEqual(json.loads(raw)["GRPO"]["generation_kwargs"]["max_new_tokens"], 8)
        self.assertEqual(inverse, {0: "LABEL_0", 1: "LABEL_1"})

    def test_label_key_value_inverse_and_encoding_negatives(self):
        from tools.t9_cpu_recovery.c1_trainer_probe import (
            decode_model_label_entries,
            model_config_observation,
        )

        cases = (
            {False: "LABEL_0", 1: "LABEL_1"},
            {0.0: "LABEL_0", 1: "LABEL_1"},
            {0: "LABEL_0", "0": "LABEL_0", 1: "LABEL_1"},
            {"0": "LABEL_0", "1": "LABEL_1"},
            {0: "LABEL_0"},
            {0: "LABEL_0", 1: "LABEL_1", 2: "LABEL_2"},
            {0: "wrong", 1: "LABEL_1"},
            {0: False, 1: "LABEL_1"},
        )
        for case in cases:
            source = self.components()["model"]
            source["id2label"] = case
            with self.assertRaises(MetadataError):
                model_config_observation(source)
        for inverse in (
            {"LABEL_0": False, "LABEL_1": 1},
            {"LABEL_0": 0.0, "LABEL_1": 1},
            {"LABEL_0": 1, "LABEL_1": 0},
            {"LABEL_0": 0},
            {"LABEL_0": 0, "LABEL_1": 1, "other": 2},
        ):
            source = self.components()["model"]
            source["label2id"] = inverse
            with self.assertRaises(MetadataError):
                model_config_observation(source)
        for field in (
            {"encoding": "other", "entries": [[0, "LABEL_0"], [1, "LABEL_1"]]},
            {
                "encoding": "integer-label-entries-v1",
                "entries": [[False, "LABEL_0"], [1, "LABEL_1"]],
            },
            {"encoding": "integer-label-entries-v1", "entries": [[0.0, "LABEL_0"], [1, "LABEL_1"]]},
            {"encoding": "integer-label-entries-v1", "entries": [[1, "LABEL_1"], [0, "LABEL_0"]]},
            {"encoding": "integer-label-entries-v1", "entries": [[0, "wrong"], [1, "LABEL_1"]]},
            {
                "encoding": "integer-label-entries-v1",
                "entries": [[0, "LABEL_0"], [1, "LABEL_1"]],
                "extra": 0,
            },
        ):
            with self.assertRaises(MetadataError):
                decode_model_label_entries(field)

    def test_all_component_rejections_have_stable_paths_and_no_callbacks(self):
        from collections import UserDict

        from tools.t9_cpu_recovery.c1_trainer_probe import (
            actual_config_observation_bytes,
            normalize,
        )

        class Poison:
            def __str__(self):
                raise AssertionError("str callback")

            def __repr__(self):
                raise AssertionError("repr callback")

            def __deepcopy__(self, memo):
                raise AssertionError("deepcopy callback")

        components = (
            "model",
            "PEFT",
            "GRPO",
            "tokenizer",
            "generation",
            "source_sha256",
            "native_runtime_versions",
            "never_submitted_judge_spec",
        )
        for component in components:
            source = self.components()
            source[component]["bad"] = {0: "opaque"}
            with self.subTest(component=component), self.assertRaises(MetadataError) as caught:
                actual_config_observation_bytes(**source)
            self.assertEqual(
                str(caught.exception), "metadata_key_type@$." + component + ".bad[key:int]"
            )
            source = self.components()
            source[component]["bad"] = [Poison()]
            with self.assertRaises(MetadataError) as caught:
                actual_config_observation_bytes(**source)
            self.assertEqual(
                str(caught.exception), "unsupported_metadata_type@$." + component + ".bad[0]"
            )
            source = self.components()
            source[component]["bad"] = UserDict({"x": 1})
            with self.assertRaises(MetadataError) as caught:
                actual_config_observation_bytes(**source)
            self.assertEqual(
                str(caught.exception), "unsupported_metadata_type@$." + component + ".bad"
            )
        source = self.components()
        source["design_sha256"] = Poison()
        with self.assertRaises(MetadataError) as caught:
            actual_config_observation_bytes(**source)
        self.assertEqual(str(caught.exception), "unsupported_metadata_type@$.design_sha256")
        source = self.components()
        source["sorted_parameter_names"][0] = Poison()
        with self.assertRaises(MetadataError) as caught:
            actual_config_observation_bytes(**source)
        self.assertEqual(
            str(caught.exception), "unsupported_metadata_type@$.sorted_parameter_names[0]"
        )
        with self.assertRaises(MetadataError) as caught:
            normalize({0: "LABEL_0", 1: "LABEL_1"})
        self.assertEqual(str(caught.exception), "metadata_key_type@$[key:int]")
        with self.assertRaises(MetadataError) as caught:
            normalize({Poison(): "bad"})
        self.assertEqual(str(caught.exception), "metadata_key_type@$[key:other]")

    def test_bounded_path_structure_and_actual_single_bytes_consumer(self):
        import ast

        from tools.t9_cpu_recovery.c1_trainer_probe import (
            actual_config_observation_bytes,
            normalize,
        )

        nested = object()
        for _ in range(30):
            nested = {"x" * 250: [nested]}
        with self.assertRaises(MetadataError) as caught:
            normalize(nested)
        self.assertLessEqual(len(str(caught.exception)), 240)
        self.assertTrue(str(caught.exception).startswith("metadata_structure_bound@"))
        key_error = {0: "bad"}
        for _ in range(8):
            key_error = {"long_field_" * 10: key_error}
        with self.assertRaises(MetadataError) as caught:
            normalize(key_error)
        self.assertTrue(str(caught.exception).endswith("[key:int]"))
        self.assertLessEqual(len(str(caught.exception)), 240)
        with self.assertRaises(MetadataError) as caught:
            normalize({"GRPO": {"value": float("nan")}})
        self.assertEqual(str(caught.exception), "nonfinite_metadata_float@$.GRPO.value")
        source = self.components()
        source["GRPO"]["unsupported"] = b"bytes"
        with self.assertRaises(MetadataError) as caught:
            actual_config_observation_bytes(**source)
        self.assertEqual(str(caught.exception), "unsupported_metadata_type@$.GRPO.unsupported")
        tree = ast.parse((ROOT / "tools/t9_cpu_recovery/c1_trainer_probe.py").read_bytes())
        native = next(
            n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_native_work"
        )
        calls = [n for n in ast.walk(native) if isinstance(n, ast.Call)]
        self.assertEqual(
            sum(
                isinstance(n.func, ast.Name) and n.func.id == "actual_config_observation_bytes"
                for n in calls
            ),
            1,
        )
        saved = next(
            n
            for n in native.body
            if isinstance(n, ast.Assign)
            and any(isinstance(t, ast.Name) and t.id == "config_ref" for t in n.targets)
        )
        self.assertEqual(
            ast.dump(saved.value.args[1]), ast.dump(ast.Name(id="config_raw", ctx=ast.Load()))
        )
        self.assertEqual(saved.value.func.attr, "save")
