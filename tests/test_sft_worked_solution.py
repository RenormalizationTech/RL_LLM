"""Synthetic coverage of the CMPhysBench SFT prompt and final protocol."""

import pytest

from cmt_rl.sft_tokens import IGNORE_LABEL, tokenize_example
from cmt_rl.sft_worked_solution import (
    FORMAT_VERSION,
    CandidateAnswer,
    Extraction,
    SourceReference,
    extract_candidate,
    render_prompt,
    render_training_example,
)


def test_training_and_inference_share_the_frozen_public_prompt() -> None:
    question = "Find the gap and give its sign.\nThe gap is measured in eV."
    reference = SourceReference("Derivation: subtract the lower level.", ("secret-gap", "+"))
    example = render_training_example(question, reference)
    assert FORMAT_VERSION == "cmphysbench-worked-solution-v1"
    expected_prompt = (
        "Solve the problem below. Write one visible worked derivation, followed by exactly one "
        "final block in this format:\n"
        "<final>\n"
        '["first answer", "second answer if requested"]\n'
        "</final>\n"
        "Use a JSON array of nonempty strings, with one string per requested answer component "
        "in problem order. Use a one-element array for a single answer. Preserve equations and "
        "units as text, escaping backslashes and quotes for JSON. End after the final block.\n\n"
        f"Problem:\n{question}"
    )
    assert example.prompt == render_prompt(question) == expected_prompt
    assert reference.worked_solution not in example.prompt
    assert reference.final_answers[0] not in example.prompt
    assert render_training_example(question, SourceReference("Other work", ("one",))).prompt == (
        example.prompt
    )


def test_round_trip_preserves_order_repeats_and_expression_text() -> None:
    reference = SourceReference(
        "  Substitute in the eigenvalue equation.\nEach term has the stated units.  ",
        (r"\Delta = \frac{2t^2}{U}", 'phase "π"\nwith units', "2 < 3", "2 < 3"),
    )
    example = render_training_example("Find all four quantities.", reference)
    assert extract_candidate(example.worked_answer, truncated=False) == Extraction(
        "parsed",
        CandidateAnswer(reference.worked_solution.strip(), reference.final_answers),
    )


def test_parse_is_independent_of_reference_and_does_not_grade() -> None:
    text = 'Unsubstantiated work.\r\n<final>\r\n["arbitrary expression"]\r\n</final>\r\n'
    assert extract_candidate(text, truncated=False) == Extraction(
        "parsed", CandidateAnswer("Unsubstantiated work.", ("arbitrary expression",))
    )


@pytest.mark.parametrize(
    ("text", "reason"),
    [
        ("", "invalid_text"),
        ('<think>Hidden work</think>\n<final>\n["x"]\n</final>', "invalid_text"),
        ('Work<|im_end|>\n<final>\n["x"]\n</final>', "invalid_text"),
        ('Work\n<final>\n["x"]', "final_block"),
        ('Work\n</final>\n["x"]\n<final>', "final_block"),
        ('Work\n<final>\n["x"]\n</final>\n<final>\n["y"]\n</final>', "final_block"),
        ('Work\n<final>["x"]</final>', "final_block"),
        ('Work\n<final>\n["x"]\n</final>\nResidual text.', "final_block"),
        ('<final>\n["x"]\n</final>', "missing_derivation"),
        ('Work\n<final>\n["x",]\n</final>', "invalid_json"),
        ('Work\n<final>\n["x"] ["y"]\n</final>', "invalid_json"),
        ('Work\n<final>\n{"answer":"x"}\n</final>', "invalid_components"),
        ('Work\n<final>\n[["x"],2]\n</final>', "invalid_components"),
        ('Work\n<final>\n["x"," "]\n</final>', "invalid_components"),
        ("Work\n<final>\n[]\n</final>", "invalid_components"),
        ('Work\n<final>\n["\\ud800"]\n</final>', "invalid_components"),
        ('Work\n<final>\n["\\u003cthink>"]\n</final>', "invalid_components"),
    ],
)
def test_rejects_malformed_completions(text: str, reason: str) -> None:
    result = extract_candidate(text, truncated=False)
    assert result.status == "malformed"
    assert result.reason == reason
    assert result.candidate is None


@pytest.mark.parametrize("text", ['Work\n<final>\n["x', 'Work\n<final>\n["x"]\n</final>'])
def test_observed_truncation_takes_precedence_over_visible_syntax(text: str) -> None:
    assert extract_candidate(text, truncated=True) == Extraction("truncated", reason="token_limit")


@pytest.mark.parametrize(
    ("question", "reference", "field"),
    [
        (" ", SourceReference("Work", ("x",)), "problem"),
        ("Question<|im_start|>", SourceReference("Work", ("x",)), "problem"),
        ("Question", SourceReference("\n", ("x",)), "worked solution"),
        ("Question", SourceReference("Work\n<final>", ("x",)), "worked solution"),
        ("Question", SourceReference("Work", ()), "final answers"),
        ("Question", SourceReference("Work", ("x", " ")), "final answers"),
        ("Question", SourceReference("Work", ("</think>",)), "final answers"),
    ],
)
def test_rejects_invalid_training_inputs(
    question: str, reference: SourceReference, field: str
) -> None:
    with pytest.raises(ValueError, match=field):
        render_training_example(question, reference)


class CharacterTokenizer:
    eos_token_id = 0x110000

    def apply_chat_template(
        self,
        conversation: list[dict[str, str]],
        *,
        tokenize: bool,
        add_generation_prompt: bool,
        enable_thinking: bool,
    ) -> list[int]:
        assert tokenize and not enable_thinking
        assert conversation[0]["role"] == "user"
        prefix = list(map(ord, conversation[0]["content"]))
        if add_generation_prompt:
            assert len(conversation) == 1
            return prefix
        assert len(conversation) == 2 and conversation[1]["role"] == "assistant"
        return prefix + list(map(ord, conversation[1]["content"])) + [self.eos_token_id]

    def decode(self, token_ids: list[int], *, clean_up_tokenization_spaces: bool) -> str:
        assert not clean_up_tokenization_spaces
        return "".join(map(chr, token_ids))


def test_rendered_target_round_trips_through_assistant_only_labels() -> None:
    question = "Give the two eigenvalues."
    reference = SourceReference("Diagonalize H using parity.", ("−t", "+t"))
    example = render_training_example(question, reference)
    tokenizer = CharacterTokenizer()
    tokens = tokenize_example(
        tokenizer, prompt=example.prompt, worked_answer=example.worked_answer, max_tokens=1024
    )
    prefix = tokenizer.apply_chat_template(
        [{"role": "user", "content": render_prompt(question)}],
        tokenize=True,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    assert tokens.input_ids[: len(prefix)] == tuple(prefix)
    assert tokens.labels[: len(prefix)] == (IGNORE_LABEL,) * len(prefix)
    assert tokens.labels[len(prefix) :] == tokens.input_ids[len(prefix) :]
    assert tokens.labels[-1] == tokenizer.eos_token_id
    visible = tokenizer.decode(
        list(tokens.labels[len(prefix) : -1]), clean_up_tokenization_spaces=False
    )
    assert extract_candidate(visible, truncated=False) == Extraction(
        "parsed", CandidateAnswer(reference.worked_solution, reference.final_answers)
    )
    with pytest.raises(ValueError, match="token cap"):
        tokenize_example(
            tokenizer,
            prompt=example.prompt,
            worked_answer=example.worked_answer,
            max_tokens=len(tokens.input_ids) - 1,
        )
