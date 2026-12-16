from __future__ import annotations

import json
import unittest
from argparse import Namespace
from contextlib import nullcontext
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

_HAS_TORCH = find_spec("torch") is not None and find_spec("safetensors") is not None
if _HAS_TORCH:
    import torch
    from torch import nn

    from tools.rlaif import linear_rlaif as linear
    from tools.rlaif import linear_rlaif_train as trainer
    from tools.student_rl14b import state, update
    from tools.student_rl14b.contracts import Position, digest, file_sha

    class TinyModel(nn.Module):
        def __init__(self, trainable: bool = True) -> None:
            super().__init__()
            self.lora_weight = nn.Parameter(torch.tensor([0.3]), requires_grad=trainable)

    class TinyBackend:
        def __init__(self, model):
            self.model = model

        def backward(self, slot, advantage):
            ids, mask = slot.training_ids()
            assert ids == slot.completion_ids and all(mask)
            loss = -(self.model.lora_weight.sum() * ids[0]) * advantage
            loss.backward()
            return float(loss.detach()), 0.0

    class Tokenizer:
        def __init__(self, *, invalid: bool = False):
            self.invalid = invalid

        def apply_chat_template(self, messages, **settings):
            assert settings == dict(
                tokenize=True, add_generation_prompt=True, enable_thinking=False
            )
            assert messages[0]["content"]
            return [23, 24]

        def decode(self, tokens, **options):
            assert options == dict(skip_special_tokens=False, clean_up_tokenization_spaces=False)
            assert 151645 not in tokens and 151643 not in tokens
            if self.invalid and tokens[0] != 4:
                return "invalid"
            return f"[{tokens[0]}, 0, 0, 0]"


def _dump(path: Path, value) -> str:
    path.write_text(json.dumps(value), encoding="utf-8")
    return file_sha(path)


def _load(path: Path):
    return json.loads(path.read_bytes())


@unittest.skipUnless(_HAS_TORCH, "PyTorch and safetensors required for the CPU proof")
class LinearRunnerTests(unittest.TestCase):
    @staticmethod
    def rows(prefix: str = "train") -> list[dict]:
        return [
            {"case_id": f"{prefix}-{index}", "band": 1, "prompt": f"Four equations {index}"}
            for index in range(4)
        ]

    @staticmethod
    def draw_factory(_torch, _model, _deadline):
        index = 0

        def draw(prompt, cap, seed):
            nonlocal index
            assert prompt == (23, 24) and cap == 4 and seed >= 0
            tokens = (4 + index % 4, 151645)
            index += 1
            return tokens

        return draw

    def test_approval_and_format_boundary(self) -> None:
        rows = self.rows()
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "train.json"
            source_pin = _dump(source, rows)
            profile_pin = digest(linear.profile("gemma", strategy="checklist"))
            approval = root / "approved-training.json"
            approved = {
                "approved": True,
                "train_input_sha256": source_pin,
                "judge_profile_sha256": profile_pin,
                "chosen_band": 1,
            }
            args = Namespace(
                screen=approval,
                screen_sha256=_dump(approval, approved),
                input_sha256=source_pin,
                judge="gemma",
                strategy="checklist",
                judge_profile_sha256=profile_pin,
                prefill_vector=False,
            )
            untrusted = trainer._public(source, source_pin)
            self.assertEqual(trainer._approval(args, untrusted)[0], rows)
            args.prefill_vector = True
            with self.assertRaisesRegex(ValueError, "did not approve this vector prefill"):
                trainer._approval(args, untrusted)
            args.screen_sha256 = _dump(approval, {**approved, "prefill_vector": True})
            self.assertEqual(trainer._approval(args, untrusted)[0], rows)
            args.prefill_vector = False
            with self.assertRaisesRegex(ValueError, "did not approve this vector prefill"):
                trainer._approval(args, untrusted)
            args.strategy = "binary"
            with self.assertRaisesRegex(ValueError, "profile does not match"):
                trainer._approval(args, untrusted)
            args.strategy = "checklist"
            args.screen_sha256 = _dump(approval, {**approved, "approved": False})
            with self.assertRaisesRegex(ValueError, "did not approve"):
                trainer._approval(args, untrusted)
        self.assertTrue(trainer.format_grade("[1/2, 100, -3, 0]"))
        self.assertFalse(trainer.format_grade("[0, 0, 0]"))
        self.assertFalse(trainer.format_grade("[0, 0, 0, 0]", truncated=True))
        self.assertFalse(trainer.format_grade("[0,\n0, 0, 0]"))

    def test_format_rewards_ignore_teacher(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            rows = self.rows()
            draw = self.draw_factory(torch, None, None)
            batch = trainer._capture(
                root / "originals.json",
                0,
                Position("format"),
                "a" * 64,
                rows,
                Tokenizer(invalid=True),
                draw,
                4,
                13,
            )
            with patch.object(linear, "judge_one", side_effect=AssertionError("teacher was used")):
                rewards, status = trainer._rewards(root / "rewards.json", batch, rows, {})
            self.assertEqual(status, "ready")
            self.assertEqual(len(rewards.groups), 4)
            self.assertEqual(rewards.groups[0].values, (1.0, 0.0, 0.0, 0.0))
            self.assertEqual(rewards.groups[0].source, "format_only")

    def test_prefill_is_context_only_and_written_to_generation_evidence(self) -> None:
        class PrefillTokenizer(Tokenizer):
            def encode(self, text, *, add_special_tokens):
                self_test.assertEqual(text, "[")
                self_test.assertFalse(add_special_tokens)
                return [55]

            def decode(self, tokens, **options):
                return super().decode(tokens, **options)[1:]

        self_test = self
        tokenizer = PrefillTokenizer()

        def draw(prompt, cap, _seed):
            self.assertEqual(prompt, (23, 24, 55))
            self.assertEqual(cap, 4)
            return (4, 151645)

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            rows = self.rows()
            batch = trainer._capture(
                root / "originals.json",
                0,
                Position("rlaif"),
                "a" * 64,
                rows,
                tokenizer,
                draw,
                4,
                13,
                prefill_vector=True,
            )
            slot = batch.slots[0]
            self.assertEqual(slot.prompt_ids, (23, 24, 55))
            self.assertEqual(slot.training_ids(), ((4, 151645), (True, True)))
            self.assertEqual(slot.decoded, "4, 0, 0, 0]")
            self.assertEqual(slot.candidate, "[4, 0, 0, 0]")
            self.assertTrue(trainer.format_grade(slot.candidate))

            source = root / "dev.json"
            output = root / "prefilled"
            args = Namespace(
                input=source,
                input_sha256=_dump(source, rows),
                output=output,
                gpu=0,
                draws=2,
                seed=17,
                cap=4,
                prefill_vector=True,
                checkpoint=None,
                checkpoint_sha256=None,
            )
            model = TinyModel(trainable=False)
            with (
                patch.object(trainer, "_gpu", return_value="cpu fixture"),
                patch.object(trainer.qualification, "reserve_device", lambda gpu: nullcontext()),
                patch.object(
                    trainer,
                    "_runtime",
                    return_value=(torch, model, tokenizer, state.adapter_hash(model)),
                ),
                patch.object(trainer.pairing, "hf_draw", return_value=draw),
            ):
                trainer.generate(args)
            self.assertTrue(_load(output / "manifest.json")["prefill_vector"])
            captured = _load(output / "0000.json")["draws"][0]
            self.assertEqual(captured["tokens"], [4, 151645])
            self.assertEqual(captured["candidate"], slot.candidate)
            self.assertEqual(captured["decoded"], slot.decoded)

    def test_teacher_only_sees_canonical_vectors_and_requires_teacher_contrast(self) -> None:
        class ContractTokenizer(Tokenizer):
            def __init__(self, parsed_negative: bool) -> None:
                self.parsed_negative = parsed_negative

            def decode(self, tokens, **_options):
                return {
                    4: "[ 2 / 4, -0, +2, 03 ]",
                    5: "[1, 0,\n0, 0]",
                    6: "[7, 0, 0, 0]",
                    7: "[3, 0, 0, 0]" if self.parsed_negative else "invalid",
                }[tokens[0]]

        def draw_factory():
            pattern = ((4, 151645), (5, 151645), (6,) * 4, (7, 151645))
            queue = iter(pattern * 4)
            return lambda *_: next(queue)

        def judge(_profile, _prompt, text, _seed):
            self.assertIn(text, {"[1/2, 0, 2, 3]", "[3, 0, 0, 0]"})
            return {"verdict": "pass" if text.startswith("[1/2") else "fail", "error": None}

        rows = self.rows()
        with TemporaryDirectory() as tmp:
            for parsed_negative in (False, True):
                folder = Path(tmp) / str(parsed_negative)
                folder.mkdir()
                batch = trainer._capture(
                    folder / "originals.json",
                    0,
                    Position("rlaif"),
                    "a" * 64,
                    rows,
                    ContractTokenizer(parsed_negative),
                    draw_factory(),
                    4,
                    13,
                )
                rewards_path = folder / "rewards.json"
                with patch.object(linear, "judge_one", side_effect=judge) as calls:
                    rewards, status = trainer._rewards(rewards_path, batch, rows, {})
                evidence = _load(rewards_path)
                self.assertEqual(calls.call_count, 8 if parsed_negative else 4)
                self.assertEqual(evidence["mixed_teacher_groups"], 4 if parsed_negative else 0)
                self.assertEqual(evidence["results"][0]["teacher_candidate"], "[1/2, 0, 2, 3]")
                for index, reason in ((1, "unparseable"), (2, "truncated")):
                    record = evidence["results"][index]
                    self.assertEqual(record["reward"], 0.0)
                    self.assertEqual(record["provenance"], "response_contract_zero")
                    self.assertEqual(record["result"]["reason"], reason)
                    self.assertFalse(record["teacher_called"])
                    self.assertIsNone(record["teacher_candidate"])
                if parsed_negative:
                    self.assertEqual(status, "ready")
                    self.assertEqual(rewards.groups[0].values, (1.0, 0.0, 0.0, 0.0))
                else:
                    self.assertEqual(status, "constant")
                    self.assertIsNone(rewards)

    def test_checkpoint_resume_after_constant_transport_and_interruption(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            rows = self.rows()
            args = Namespace(
                output=root,
                arm="rlaif",
                updates=2,
                max_attempts=5,
                cap=4,
                seed=13,
                prefill_vector=False,
            )
            profile = {"approved": "teacher"}
            model = TinyModel()
            initial = state.adapter_hash(model)
            run_sha = _dump(
                root / "manifest.json",
                {
                    "version": trainer.VERSION,
                    "arm": args.arm,
                    "initial_adapter_sha256": initial,
                    "case_ids": [row["case_id"] for row in rows],
                },
            )
            teacher_calls = CounterByAttempt()

            def judge(selected, prompt, candidate, seed):
                self.assertEqual(selected, profile)
                self.assertTrue(prompt and seed >= 0)
                attempt = max(root.glob("attempt-*"))
                self.assertEqual(len(_load(attempt / "originals.json")["slots"]), 16)
                index = int(attempt.name.split("-")[-1])
                teacher_calls.add(index)
                if index == 2:
                    return {"verdict": None, "error": "transport"}
                verdict = "pass" if index and candidate == "[4, 0, 0, 0]" else "fail"
                return {"verdict": verdict, "error": None}

            with (
                patch.object(linear, "judge_one", judge),
                patch.object(trainer, "format_grade", side_effect=AssertionError("format used")),
                patch.object(trainer.pairing, "hf_draw", self.draw_factory),
                patch.object(update, "NativeBackend", TinyBackend),
            ):
                progress = trainer._history(root, run_sha, initial, args.arm)
                with self.assertRaisesRegex(RuntimeError, "Teacher verdict unavailable"):
                    trainer._run_attempts(
                        args, rows, profile, run_sha, progress, torch, model, Tokenizer(), initial
                    )
                self.assertEqual((progress.attempt, progress.updates), (3, 1))
                self.assertEqual(teacher_calls.counts, {0: 16, 1: 16, 2: 1})
                self.assertFalse((root / "attempt-00000000/checkpoint").exists())
                self.assertFalse((root / "attempt-00000002/checkpoint").exists())
                saved = progress.checkpoint
                payloads = {path.name: file_sha(path) for path in saved.iterdir()}

                interrupted = root / "attempt-00000003"
                interrupted.mkdir()
                trainer.evidence._save(
                    interrupted / "start.json", trainer._start(progress, run_sha)
                )
                trainer.evidence._save(interrupted / "step-claim.json", {"attempted": True})
                (interrupted / "checkpoint").mkdir()
                restored = trainer._history(root, run_sha, initial, args.arm)
                self.assertEqual((restored.attempt, restored.updates), (4, 1))
                self.assertEqual(_load(interrupted / "receipt.json")["status"], "interrupted")
                model = TinyModel()
                trainer._run_attempts(
                    args, rows, profile, run_sha, restored, torch, model, Tokenizer(), initial
                )
                self.assertEqual((restored.attempt, restored.updates), (5, 2))
                self.assertEqual(teacher_calls.counts, {0: 16, 1: 16, 2: 1, 4: 16})
                self.assertEqual(payloads, {path.name: file_sha(path) for path in saved.iterdir()})
                snapshot, _ = trainer._published(restored.checkpoint, restored.checkpoint_sha256)
                inference = TinyModel(trainable=False)
                self.assertNotEqual(state.adapter_hash(inference), snapshot["adapter_sha256"])
                identity = trainer._restore_adapter(restored.checkpoint, snapshot, inference)
                self.assertEqual(identity, state.adapter_hash(model))
                trainer._budget_receipt(root, run_sha, restored, args.updates)
                receipt = _load(root / "receipt.json")
                self.assertEqual(receipt["arm"], "rlaif")
                self.assertEqual(receipt["run_manifest_sha256"], run_sha)
                self.assertEqual(receipt["checkpoint"], "attempt-00000004/checkpoint")
                with self.assertRaisesRegex(ValueError, "optimizer position mismatch"):
                    trainer._history(root, run_sha, initial, "format")

            eval_rows = self.rows("heldout")
            public = root / "heldout.json"
            pin = _dump(public, eval_rows)
            capture = root / "capture"
            generation = Namespace(
                input=public,
                input_sha256=pin,
                output=capture,
                gpu=0,
                draws=2,
                seed=17,
                cap=4,
                prefill_vector=False,
                checkpoint=restored.checkpoint,
                checkpoint_sha256=restored.checkpoint_sha256,
            )
            with (
                patch.object(trainer, "_gpu", return_value="cpu fixture"),
                patch.object(trainer.qualification, "reserve_device", lambda gpu: nullcontext()),
                patch.object(
                    trainer,
                    "_runtime",
                    return_value=(torch, TinyModel(False), Tokenizer(), initial),
                ),
                patch.object(trainer.pairing, "hf_draw", self.draw_factory),
            ):
                trainer.generate(generation)
            self.assertEqual(_load(capture / "manifest.json")["adapter_sha256"], identity)
            oracle = root / "oracle.json"
            oracle_pin = _dump(
                oracle, [{"case_id": row["case_id"], "solution": [4, 0, 0, 0]} for row in eval_rows]
            )
            diagnostic = trainer.diagnose(
                Namespace(
                    input=public,
                    input_sha256=pin,
                    captures=capture,
                    oracle=oracle,
                    oracle_sha256=oracle_pin,
                )
            )
            self.assertEqual(
                (diagnostic["draws"], diagnostic["parseable"], diagnostic["exact"]), (8, 8, 2)
            )


class CounterByAttempt:
    def __init__(self) -> None:
        self.counts: dict[int, int] = {}

    def add(self, index: int) -> None:
        self.counts[index] = self.counts.get(index, 0) + 1


if __name__ == "__main__":
    unittest.main()
