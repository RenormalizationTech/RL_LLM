import pytest

from cmt_rl.sft_tokens import tokenize_example


class StubTokenizer:
    eos_token_id = 99

    def __init__(self, full_ids: list[int]) -> None:
        self.full_ids = full_ids

    def apply_chat_template(
        self,
        conversation: list[dict[str, str]],
        *,
        tokenize: bool,
        add_generation_prompt: bool,
        enable_thinking: bool,
    ) -> list[int]:
        assert tokenize and not enable_thinking
        if add_generation_prompt:
            assert conversation == [{"role": "user", "content": "Add 1 and 1."}]
            return [1, 2, 3]
        assert conversation[-1] == {"role": "assistant", "content": "The sum is 2."}
        return self.full_ids

    def decode(self, token_ids: list[int], *, clean_up_tokenization_spaces: bool) -> str:
        assert not clean_up_tokenization_spaces
        return "The sum is 2." if token_ids == [4, 5] else "Changed target"


def _tokenize(full_ids: list[int], max_tokens: int = 6) -> tuple[tuple[int, ...], tuple[int, ...]]:
    example = tokenize_example(
        StubTokenizer(full_ids),
        prompt="Add 1 and 1.",
        worked_answer="The sum is 2.",
        max_tokens=max_tokens,
    )
    return example.input_ids, example.labels


def test_sft_supervises_visible_answer_and_eos_only() -> None:
    input_ids, labels = _tokenize([1, 2, 3, 4, 5, 99, 10])
    assert input_ids == (1, 2, 3, 4, 5, 99)
    assert labels == (-100, -100, -100, 4, 5, 99)


@pytest.mark.parametrize("full_ids", [[1, 2, 3, 4], [1, 2, 3, 99], [1, 2, 3, 4, 99, 99]])
def test_sft_rejects_invalid_answer_span(full_ids: list[int]) -> None:
    with pytest.raises(ValueError, match="one EOS"):
        _tokenize(full_ids)


def test_sft_rejects_changed_inference_prefix() -> None:
    with pytest.raises(ValueError, match="inference prompt"):
        _tokenize([1, 2, 4, 5, 99])


def test_sft_rejects_examples_over_cap_without_truncation() -> None:
    with pytest.raises(ValueError, match="token cap"):
        _tokenize([1, 2, 3, 4, 5, 99, 10], max_tokens=5)


def test_sft_rejects_template_changes_to_target_text() -> None:
    with pytest.raises(ValueError, match="target changed"):
        _tokenize([1, 2, 3, 4, 6, 99])


def test_sft_rejects_delimiters_that_move_the_target_into_thinking() -> None:
    with pytest.raises(ValueError, match="without thinking tags"):
        tokenize_example(
            StubTokenizer([]), prompt="Add 1 and 1.", worked_answer="Proof.</think>", max_tokens=6
        )
