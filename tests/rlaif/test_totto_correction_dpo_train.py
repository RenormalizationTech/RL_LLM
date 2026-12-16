from __future__ import annotations

import json
import sys
import unittest
from contextlib import nullcontext
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

_HAS_TORCH = find_spec("torch") is not None and find_spec("safetensors") is not None
if _HAS_TORCH:
    import torch
    from torch import nn

    from tools.rlaif import totto_correction_dpo_train as dpo
    from tools.student_rl14b import state
    from tools.student_rl14b.contracts import file_sha

    class TinyModel(nn.Module):
        def __init__(self, trainable: bool = True) -> None:
            super().__init__()
            self.lora_gain = nn.Parameter(
                torch.zeros(3, dtype=torch.float32), requires_grad=trainable
            )
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(17)
                self.head = nn.Linear(3, 151646, bias=False)
            self.head.requires_grad_(False)
            self.config = SimpleNamespace(attention_dropout=0, use_cache=True)

        def _backbone(self, input_ids, **kwargs):
            value = (input_ids % 7).float()
            base = torch.stack((value, value / 2, 1 - value / 5), dim=-1)
            hidden = (base + base.square() * self.lora_gain).cumsum(1) / 5
            return SimpleNamespace(last_hidden_state=hidden)

        def get_base_model(self):
            return SimpleNamespace(model=self._backbone)

        def get_output_embeddings(self):
            return self.head

        def gradient_checkpointing_enable(self, **kwargs):
            assert kwargs == {"gradient_checkpointing_kwargs": {"use_reentrant": False}}

    class TinyTokenizer:
        eos_token_id = 151645

        def apply_chat_template(self, messages, **kwargs):
            assert kwargs == {
                "tokenize": True,
                "add_generation_prompt": True,
                "enable_thinking": False,
            }
            return [2, 3, len(messages[0]["content"]) % 20 + 5]

        def encode(self, text, **kwargs):
            assert kwargs == {"add_special_tokens": False}
            return [ord(char) % 20 + 4 for char in text]

        def decode(self, tokens, **kwargs):
            assert kwargs == {
                "skip_special_tokens": False,
                "clean_up_tokenization_spaces": False,
            }
            return " " + ",".join(str(token) for token in tokens) + " "


@unittest.skipUnless(_HAS_TORCH, "PyTorch and safetensors required for the CPU proof")
class DPOTests(unittest.TestCase):
    @staticmethod
    def _write(path: Path, rows: list[dict]) -> str:
        path.write_text(json.dumps(rows), encoding="utf-8")
        return file_sha(path)

    def test_dense_gradient_and_eos(self) -> None:
        pair = dpo.Pair("pair", "case", (2, 3, 11), (4, 5, 151645), (8, 151645))
        model = TinyModel()
        reference, vectors = dpo._reference(model, [pair], state.adapter_hash(model))
        self.assertEqual(len(vectors[pair.pair_id]["chosen_token_logps"]), 3)
        gradient, dense = TinyModel(), TinyModel()
        with torch.no_grad():
            for candidate in (gradient, dense):
                candidate.lora_gain.copy_(torch.tensor([0.12, -0.18, 0.06]))

        def dense_logps(tokens):
            full = torch.tensor([pair.prompt_ids + tokens], dtype=torch.long)
            hidden = dense._backbone(full).last_hidden_state[:, len(pair.prompt_ids) - 1 : -1]
            return (
                dense.head(hidden)
                .log_softmax(-1)[0]
                .gather(1, torch.tensor(tokens)[:, None])
                .squeeze(1)
            )

        with patch.object(dpo, "HEAD_CHUNK", 2):
            scores = dpo._backward_pair(gradient, pair, reference[pair.pair_id], True, 2)
        chosen, rejected = dense_logps(pair.chosen_ids), dense_logps(pair.rejected_ids)
        totals = reference[pair.pair_id]
        margin = chosen.sum() - rejected.sum() - (totals[0] - totals[1])
        loss = torch.nn.functional.softplus(0.1 * margin)
        (loss / 2).backward()
        torch.testing.assert_close(gradient.lora_gain.grad, dense.lora_gain.grad)
        self.assertAlmostEqual(scores["loss"], float(loss.detach()), places=6)
        torch.testing.assert_close(
            torch.tensor(scores["policy_sums"]), torch.stack((chosen.sum(), rejected.sum()))
        )

    def test_pinned_input_and_even_stratified_budget(self) -> None:
        cases = [
            {
                "case_id": f"c{i}",
                "prompt": "prompt",
                "chosen": "a" * (i % 3 + 1),
                "rejected": "bb",
            }
            for i in range(8)
        ]
        with TemporaryDirectory() as tmp:
            source = Path(tmp) / "pairs.json"
            pin = self._write(source, cases)
            rows = dpo._rows(source, pin, train=True)
            pairs, flips = dpo._plan(rows, TinyTokenizer(), 1337, 2, 4)
            self.assertEqual(
                (pairs, flips), dpo._plan(list(reversed(rows)), TinyTokenizer(), 1337, 2, 4)
            )
            self.assertEqual(len(flips), 4)
            self.assertTrue(all(pair.chosen_ids[-1] == 151645 for pair in pairs))
            for stratum in ("shorter", "equal", "longer"):
                group = [pair for pair in pairs if pair.stratum == stratum]
                self.assertLessEqual(
                    abs(2 * sum(pair.pair_id in flips for pair in group) - len(group)), 1
                )
            with self.assertRaisesRegex(ValueError, "even total"):
                dpo._plan(rows, TinyTokenizer(), 1337, 1, 1)
            source.write_text("[]", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Evidence changed"):
                dpo._rows(source, pin, train=True)

    def test_two_cpu_fits_checkpoint_reload_and_three_generation_arms(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            pairs = [
                {
                    "case_id": f"train-{i}",
                    "prompt": f"Fact {i}",
                    "chosen": "Good",
                    "rejected": f"Bad {i}",
                }
                for i in range(4)
            ]
            pair_file = root / "pairs.json"
            pair_pin = self._write(pair_file, pairs)
            public = [
                {"case_id": f"held-out-{i}", "prompt": f"Untouched {i}", "band": 2}
                for i in range(2)
            ]
            eval_file = root / "holdout.json"
            eval_pin = self._write(eval_file, public)
            seen_adapters = []

            def runtime(output, gpu, trainable):
                self.assertEqual(gpu, 0)
                model = TinyModel(trainable)
                return torch, model, TinyTokenizer(), state.adapter_hash(model)

            def fake_draw(_torch, model, _check_deadline):
                seen_adapters.append(state.adapter_hash(model))

                def draw(prompt, cap, seed):
                    self.assertTrue(prompt and seed >= 0)
                    return (4, 151645) if len(seen_adapters) % 2 else (4,) * cap

                return draw

            def run(*args):
                with patch.object(sys, "argv", ["dpo", *map(str, args)]):
                    dpo.main()

            def read(path):
                return json.loads(path.read_bytes())

            gpu_uuid = dpo.qualification.GPU_UUIDS[0]
            head_validator = dpo.kernel.validate_head
            with (
                patch.dict("os.environ", {"CUDA_VISIBLE_DEVICES": gpu_uuid}),
                patch.object(dpo, "_runtime", runtime),
                patch.object(dpo.qualification, "reserve_device", lambda gpu: nullcontext()),
                patch.object(dpo.pairing, "hf_draw", fake_draw),
                patch.object(
                    dpo.kernel,
                    "validate_head",
                    lambda head, **kwargs: head_validator(head, cuda=False),
                ),
            ):
                for arm in dpo.ARMS:
                    run(
                        "train",
                        pair_file,
                        root / arm,
                        "--input-sha256",
                        pair_pin,
                        "--arm",
                        arm,
                        "--steps",
                        2,
                        "--pairs-per-step",
                        2,
                        "--seed",
                        51,
                    )
                left, right = (root / arm for arm in dpo.ARMS)
                for filename in ("plan.json", "reference.json"):
                    self.assertEqual(
                        (left / filename).read_bytes(), (right / filename).read_bytes()
                    )
                expected = {}
                for index, arm in enumerate(dpo.ARMS):
                    directory = root / arm
                    receipt = read(directory / "receipt.json")
                    self.assertEqual(receipt["optimizer_steps"], 2)
                    self.assertEqual(receipt["actual_flips"], 2 if index else 0)
                    self.assertAlmostEqual(
                        read(directory / "step-01.json")["loss"], 0.69314718, places=6
                    )
                    expected[arm] = receipt
                self.assertNotEqual(
                    expected["dpo"]["adapter_sha256"], expected["shuffled"]["adapter_sha256"]
                )

                for arm in ("base", *dpo.ARMS):
                    extra = []
                    if arm != "base":
                        extra = [
                            "--checkpoint",
                            root / arm / "checkpoint",
                            "--checkpoint-sha256",
                            expected[arm]["checkpoint_manifest_sha256"],
                        ]
                    run(
                        "generate",
                        eval_file,
                        root / f"eval-{arm}",
                        "--input-sha256",
                        eval_pin,
                        "--seed",
                        69,
                        "--cap",
                        4,
                        *extra,
                    )

            manifests = [read(root / f"eval-{arm}/manifest.json") for arm in ("base", *dpo.ARMS)]
            for field in (
                "input_sha256",
                "eval_seed",
                "seed_namespace",
                "draws",
                "cap",
                "sampler",
                "prompt_template",
            ):
                self.assertTrue(all(row[field] == manifests[0][field] for row in manifests))
            self.assertEqual(manifests[0]["checkpoint_sha256"], "base")
            self.assertEqual(manifests[0]["sampler"]["temperature"], 0.6)
            self.assertEqual(
                seen_adapters[1:], [expected[arm]["adapter_sha256"] for arm in dpo.ARMS]
            )
            self.assertNotEqual(seen_adapters[0], seen_adapters[1])
            for index, original in enumerate(public):
                receipts = [
                    read(root / f"eval-{arm}/{index:04d}.json") for arm in ("base", *dpo.ARMS)
                ]
                self.assertTrue(all(row["case_id"] == original["case_id"] for row in receipts))
                self.assertTrue(all(row["band"] == original["band"] for row in receipts))
                seeds = [dpo.draw_seed(69, original["case_id"], sample) for sample in range(2)]
                for receipt in receipts:
                    self.assertEqual([draw["seed"] for draw in receipt["draws"]], seeds)
                self.assertTrue(receipts[1]["draws"][0]["truncated"])
                self.assertFalse(receipts[0]["draws"][0]["truncated"])

            inference = TinyModel(trainable=False)
            directory = root / "dpo/checkpoint"
            checkpoint_pin = expected["dpo"]["checkpoint_manifest_sha256"]
            self.assertEqual(
                dpo.load_checkpoint(directory, checkpoint_pin, inference, seen_adapters[0]),
                expected["dpo"]["adapter_sha256"],
            )
            with self.assertRaisesRegex(ValueError, "different initial adapter"):
                dpo.load_checkpoint(directory, checkpoint_pin, inference, "0" * 64)
            artifact = directory / dpo.ADAPTER_FILE
            artifact.write_bytes(artifact.read_bytes() + b"corruption")
            with self.assertRaisesRegex(ValueError, "adapter file SHA-256"):
                dpo.load_checkpoint(directory, checkpoint_pin, inference, seen_adapters[0])


if __name__ == "__main__":
    unittest.main()
