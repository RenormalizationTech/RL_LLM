"""Synthetic CPU regression checks for the two-family evaluator."""

import hashlib
import json
import stat
import sys
from argparse import Namespace
from pathlib import Path
from types import SimpleNamespace

import pytest

from cmt_verifier import CompletionInput, verify_series
from cmt_verifier.contracts import GradingRequest, VerificationResult, make_result
from cmt_verifier.operator_contracts import OperatorProblem, WeightedWord
from cmt_verifier.operators import operator_public_prompt
from cmt_verifier.p1_contracts import exact
from cmt_verifier.schrieffer_wolff import sw_public_prompt
from cmt_verifier.sw_contracts import SWProblem
from tools import sft_multifamily_eval as evaluator

OPEN, CLOSE, NEWLINES = 501, 502, 503
GOLD, WRONG, DECOY = 601, 602, 603
EOS, PAD = evaluator.policy.EOS_IDS
OPERATOR_GOLD = (
    '<final>{"kind":"operator_polynomial","terms":['
    '{"eta_power":0,"p":0,"q":0,"coefficient":"1"},'
    '{"eta_power":0,"p":1,"q":1,"coefficient":"1"}]}</final>'
)
SW_GOLD = (
    '<final>{"kind":"matrix_series","coefficients":'
    '[[["1","0"],["0","0"]],[["0","1"],["1","0"]],'
    '[["-1/2","-5/6"],["-5/6","-4/3"]]]}</final>'
)


def _row(family: str, group: str = "synthetic") -> dict[str, object]:
    if family == "sw":
        problem = SWProblem(
            problem_id="sw-synthetic",
            dimension=3,
            basis=("low", "mid", "high"),
            h0_diagonal=(exact(0), exact(1), exact(3)),
            retained=(1, 0),
            v=tuple(tuple(map(exact, row)) for row in ((0, 1, 2), (1, 0, 1), (2, 1, 0))),
        )
        return {
            "family": family,
            "group_id": group,
            "predicate": "sw_d3",
            "problem": problem.model_dump(mode="json"),
            "prompt": sw_public_prompt(problem),
        }
    operator = OperatorProblem(
        problem_id="normal-synthetic",
        task="normal_order",
        input_terms=(WeightedWord(coefficient=exact(1), word=("a", "adag")),),
    )
    return {
        "family": family,
        "group_id": group,
        "predicate": "normal_inv1",
        "problem": operator.model_dump(mode="json"),
        "prompt": operator_public_prompt(operator),
    }


class Tokenizer:
    eos_token_id = EOS
    pad_token_id = PAD

    def __init__(self, gold: str = OPERATOR_GOLD) -> None:
        self.text = {
            GOLD: gold,
            WRONG: '<final>{"kind":"operator_polynomial","terms":[]}</final>',
            DECOY: "<final>decoy</final>",
            CLOSE: "</think>",
            NEWLINES: "\n\n",
        }
        self.prompts: list[str] = []

    def encode(self, text: str, *, add_special_tokens: bool) -> list[int]:
        assert not add_special_tokens
        return {"<think>": [OPEN], "</think>": [CLOSE], "</think>\n\n": [CLOSE, NEWLINES]}[text]

    def decode(
        self,
        ids: list[int],
        *,
        skip_special_tokens: bool,
        clean_up_tokenization_spaces: bool = False,
    ) -> str:
        assert not skip_special_tokens and not clean_up_tokenization_spaces
        return "".join(self.text[token] for token in ids)

    def apply_chat_template(
        self,
        messages: list[dict[str, str]],
        *,
        tokenize: bool,
        add_generation_prompt: bool,
        enable_thinking: bool,
    ) -> list[int]:
        assert tokenize and add_generation_prompt and enable_thinking
        assert len(messages) == 1 and messages[0]["role"] == "user"
        self.prompts.append(messages[0]["content"])
        return [len(self.prompts)]


@pytest.mark.parametrize(("family", "gold"), [("sw", SW_GOLD), ("normal_order", OPERATOR_GOLD)])
def test_gold_after_thinking_and_hidden_or_capped_gold(family: str, gold: str) -> None:
    row = evaluator.prepare_row(_row(family))
    tokenizer = Tokenizer(gold)
    visible = evaluator.Sample(
        [OPEN, DECOY], "thinking_open", (CLOSE, NEWLINES), (GOLD, EOS, DECOY)
    )
    score, reason = evaluator.grade_completion(
        tokenizer, row, visible, open_id=OPEN, close_id=CLOSE
    )
    assert score == {
        "family": family,
        "group_id": row.group_id,
        "predicate": row.predicate,
        "exact": True,
        "capped": False,
        "status": "correct",
        "injected_close": True,
    }
    assert reason == "verified"

    for sample, capped, expected_reason in (
        (evaluator.Sample([OPEN, GOLD, EOS], "completed"), False, "thinking_unclosed"),
        (
            evaluator.Sample([GOLD, *([DECOY] * (evaluator.policy.CAP - 1))], "thinking_unmarked"),
            True,
            "truncated",
        ),
    ):
        score, reason = evaluator.grade_completion(
            tokenizer, row, sample, open_id=OPEN, close_id=CLOSE
        )
        assert score["status"] == "invalid" and score["exact"] is False
        assert score["capped"] is capped and reason == expected_reason


@pytest.mark.parametrize("family", ["sw", "normal_order"])
def test_requires_the_canonical_public_prompt_and_excludes_reference_fields(family: str) -> None:
    raw = _row(family)
    row = evaluator.prepare_row(raw)
    assert row.prompt == raw["prompt"]
    assert row.request.group_id == raw["group_id"]
    with pytest.raises(ValueError, match="canonical public prompt"):
        evaluator.prepare_row({**raw, "prompt": f"{raw['prompt']}\n{OPERATOR_GOLD}"})
    with pytest.raises(ValueError, match="Unexpected evaluation row fields"):
        evaluator.prepare_row({**raw, "reference": OPERATOR_GOLD})


def test_reserved_batch_seeds_budgets_and_injection(monkeypatch: pytest.MonkeyPatch) -> None:
    split = evaluator.policy.CAP - evaluator.policy.RESERVE
    prompts = [[10], [20], [30], [40, OPEN]]
    prefixes = [[OPEN] + [42] * (split - 1), [EOS], [CLOSE] + [43] * (split - 1), [44] * split]
    calls: list[tuple[list[list[int]], int, int]] = []

    def generate(
        _torch: object, _model: object, contexts: list[list[int]], *, limit: int, seed: int
    ) -> list[list[int]]:
        calls.append((contexts, limit, seed))
        return prefixes if limit == split else [[GOLD, EOS] for _ in contexts]

    monkeypatch.setattr(evaluator.policy, "generate", generate)
    samples = evaluator.generate_batch(
        None, None, prompts, start=8, open_id=OPEN, close=[CLOSE, NEWLINES]
    )
    assert calls == [
        (prompts, split, 325118),
        ([prompts[i] + prefixes[i] + [CLOSE, NEWLINES] for i in (0, 3)], 254, 325818),
        ([prompts[2] + prefixes[2]], 256, 325818),
    ]
    assert [sample.state for sample in samples] == [
        "thinking_open",
        "completed",
        "thinking_closed",
        "thinking_open",
    ]
    assert [sample.inserted for sample in samples] == [(CLOSE, NEWLINES), (), (), (CLOSE, NEWLINES)]
    assert samples[1].tokens() == [EOS]


def test_reporting_preserves_unavailable_statuses_and_group_ids(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    groups = ["gold", "wrong", "invalid", "unknown", "timeout", "error"]
    raw = [_row("normal_order", group) for group in groups]
    document = json.dumps(raw).encode()
    manifest = tmp_path / "manifest.json"
    manifest.write_bytes(document)
    tokenizer = Tokenizer()
    gpu = "GPU-00000000-0000-0000-0000-000000000000"
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", gpu)
    monkeypatch.setitem(
        sys.modules,
        "transformers",
        SimpleNamespace(AutoTokenizer=SimpleNamespace(from_pretrained=lambda *a, **kw: tokenizer)),
    )
    monkeypatch.setattr(evaluator, "_snapshot", lambda path: path)
    monkeypatch.setattr(evaluator.policy, "_check_device", lambda _: None)
    monkeypatch.setattr(evaluator, "_runtime", lambda: (None, {}))
    monkeypatch.setattr(evaluator, "_base", lambda *_: SimpleNamespace(eval=lambda: None))

    def generate(
        _torch: object, _model: object, prompts: list[list[int]], **_kwargs: object
    ) -> list[evaluator.Sample]:
        tokens = [GOLD, WRONG, DECOY, GOLD, GOLD, GOLD]
        return [evaluator.Sample([tokens[prompt[0] - 1], EOS], "completed") for prompt in prompts]

    def verify(request: GradingRequest, completion: CompletionInput) -> VerificationResult:
        if request.group_id == "unknown":
            return make_result(request, "unknown", "unknown")
        if request.group_id == "timeout":
            return make_result(request, "timeout", "timeout")
        if request.group_id == "error":
            return make_result(request, "error", "worker_error")
        return verify_series(request, completion)

    monkeypatch.setattr(evaluator, "generate_batch", generate)
    monkeypatch.setattr(evaluator, "verify_series", verify)
    output = tmp_path / "output"
    evaluator.run(
        Namespace(
            manifest=manifest,
            manifest_sha256=hashlib.sha256(document).hexdigest(),
            snapshot=tmp_path,
            gpu=gpu,
            adapter=None,
            output=output,
        )
    )
    rows = json.loads((output / "rows.json").read_bytes())
    private = output / "token-evidence.json"
    evidence = json.loads(private.read_bytes())
    assert tokenizer.prompts == [row["prompt"] for row in raw]
    assert (
        [row["group_id"] for row in rows] == [row["group_id"] for row in evidence["rows"]] == groups
    )
    assert [row["status"] for row in rows] == [
        "correct",
        "incorrect",
        "invalid",
        "unknown",
        "timeout",
        "error",
    ]
    assert [row["exact"] for row in rows] == [True, False, False, False, False, False]
    assert all(not row["capped"] for row in rows)
    assert [row["reason"] for row in evidence["rows"]][-3:] == [
        "unknown",
        "timeout",
        "worker_error",
    ]
    assert stat.S_IMODE(private.stat().st_mode) == 0o600
