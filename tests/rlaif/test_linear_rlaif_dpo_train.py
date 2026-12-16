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

    from tests.rlaif.test_totto_correction_dpo_train import TinyModel
    from tools.rlaif import linear_rlaif_dpo_train as trainer
    from tools.student_rl14b import state
    from tools.student_rl14b.contracts import file_sha


class Tokenizer:
    eos_token_id = 151645

    def apply_chat_template(self, messages, **settings):
        assert settings == dict(tokenize=True, add_generation_prompt=True, enable_thinking=False)
        return [2, 3, len(messages[0]["content"]) % 11 + 6]

    def encode(self, text, *, add_special_tokens):
        assert not add_special_tokens
        return [ord(char) for char in text]

    def decode(self, tokens, **options):
        assert options == {
            "skip_special_tokens": False,
            "clean_up_tokenization_spaces": False,
        }
        return "".join(map(chr, tokens))


def _rows(count):
    return [
        {
            "case_id": f"p{index}",
            "prompt": f"Linear repair {index}",
            "chosen": f"[{index}, 0, 0, 0]",
            "rejected": f"[{index + 2}, 1, 0, 0]",
        }
        for index in range(count)
    ]


def _json(path, content):
    path.write_text(json.dumps(content), encoding="utf-8")
    return file_sha(path)


def _read(path):
    return json.loads(path.read_bytes())


@unittest.skipUnless(_HAS_TORCH, "PyTorch and safetensors required for the CPU proof")
class LinearDPOTests(unittest.TestCase):
    def test_prefill_and_full_budget_matched_schedule(self) -> None:
        tokenizer = Tokenizer()
        rows = _rows(10)
        plan = trainer.build_plan(rows, tokenizer, steps=240, seed=13, repeat_pairs=True)
        self.assertEqual(len(plan.schedule), 960)
        self.assertEqual(len(plan.pairs), 8)
        self.assertEqual(sum(key in plan.flips for key in plan.schedule), 480)
        self.assertEqual(
            plan, trainer.build_plan(rows[::-1], tokenizer, steps=240, seed=13, repeat_pairs=True)
        )
        for start in range(0, len(plan.schedule), 4):
            self.assertEqual(len(set(plan.schedule[start : start + 4])), 4)
        for pair in plan.pairs:
            self.assertEqual(pair.prompt_ids[-1], 91)
            self.assertNotEqual(pair.chosen_ids[0], 91)
            self.assertNotEqual(pair.rejected_ids[0], 91)
            self.assertEqual(pair.chosen_ids[-1], 151645)
            self.assertEqual(pair.rejected_ids[-1], 151645)

        partial = trainer.build_plan(rows, tokenizer, steps=3, seed=13, repeat_pairs=True)
        self.assertEqual(sum(key in partial.flips for key in partial.schedule[-4:]), 2)
        with self.assertRaisesRegex(ValueError, "Need 12 distinct pairs"):
            trainer.build_plan(rows, tokenizer, steps=3, seed=13)
        with self.assertRaisesRegex(ValueError, "1–240"):
            trainer.build_plan(rows, tokenizer, steps=241, seed=13, repeat_pairs=True)

    def test_cpu_fit_checkpoint_and_matched_prefilled_generation(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            rows = _rows(4)
            pair_path = root / "preferences.json"
            pair_pin = _json(pair_path, rows)
            public_path = root / "eval.json"
            public = [{"case_id": "heldout", "band": 2, "prompt": "Four equations"}]
            public_pin = _json(public_path, public)
            initial = state.adapter_hash(TinyModel())
            receipts = {}
            head = trainer.dpo.kernel.validate_head
            with patch.object(
                trainer.dpo.kernel, "validate_head", lambda layer, **_: head(layer, cuda=False)
            ):
                for arm in trainer.dpo.ARMS:
                    out = root / arm
                    out.mkdir()
                    args = Namespace(
                        arm=arm,
                        gpu=0,
                        output=out,
                        input_sha256=pair_pin,
                        steps=2,
                        seed=17,
                        prefill_vector=True,
                        repeat_pairs=True,
                    )
                    plan = trainer.build_plan(
                        rows, Tokenizer(), steps=args.steps, seed=args.seed, repeat_pairs=True
                    )
                    receipts[arm] = trainer._fit(args, plan, TinyModel(), initial)

            for filename in ("plan.json", "reference.json"):
                self.assertEqual(
                    (root / "dpo" / filename).read_bytes(),
                    (root / "shuffled" / filename).read_bytes(),
                )
            self.assertEqual(receipts["dpo"]["actual_flips"], 0)
            self.assertEqual(receipts["shuffled"]["actual_flips"], 4)
            self.assertEqual(receipts["dpo"]["optimizer_steps"], 2)

            prompt_tokens = []
            seen_adapters = []

            def fake_draw(_torch, model, _deadline):
                seen_adapters.append(state.adapter_hash(model))

                def draw(prompt, _cap, seed):
                    prompt_tokens.append((prompt, seed))
                    return tuple(map(ord, "4, 0, 0, 0]")) + (151645,)

                return draw

            def runtime(path, gpu, trainable):
                self.assertFalse(trainable)
                return torch, TinyModel(False), Tokenizer(), initial

            with (
                patch.object(trainer.linear, "_gpu", return_value="cpu"),
                patch.object(trainer.linear, "_runtime", runtime),
                patch.object(trainer.qualification, "reserve_device", lambda gpu: nullcontext()),
                patch.object(trainer.pairing, "hf_draw", fake_draw),
            ):
                for arm in ("base", *trainer.dpo.ARMS):
                    trainer.generate(
                        Namespace(
                            input=public_path,
                            input_sha256=public_pin,
                            output=root / f"eval-{arm}",
                            gpu=0,
                            seed=41,
                            prefill_vector=True,
                            cap=20,
                            draws=2,
                            checkpoint=root / arm / "checkpoint" if arm != "base" else None,
                            checkpoint_sha256=receipts[arm]["checkpoint_manifest_sha256"]
                            if arm != "base"
                            else None,
                        )
                    )

            self.assertEqual(
                seen_adapters,
                [initial, *(receipts[arm]["adapter_sha256"] for arm in trainer.dpo.ARMS)],
            )
            self.assertEqual(prompt_tokens[:2] * 3, prompt_tokens)
            self.assertEqual(prompt_tokens[0][0][-1], 91)
            for arm in ("base", *trainer.dpo.ARMS):
                out = root / f"eval-{arm}"
                manifest = _read(out / "manifest.json")
                self.assertEqual(manifest["arm"], arm)
                self.assertEqual(manifest["seed_namespace"], trainer.linear.VERSION + ":eval")
                self.assertTrue(manifest["prefill_vector"])
                case = _read(out / "0000.json")
                self.assertEqual(case["draws"][0]["candidate"], "[4, 0, 0, 0]")
                self.assertFalse(case["draws"][0]["truncated"])
                self.assertEqual(
                    case["draws"][0]["seed"], trainer.linear.eval_seed(41, "heldout", 0)
                )


if __name__ == "__main__":
    unittest.main()
