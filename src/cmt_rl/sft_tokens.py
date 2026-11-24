"""Prepare assistant-only labels for a rendered Qwen3 SFT example."""

from dataclasses import dataclass
from typing import Protocol

IGNORE_LABEL = -100


class ChatTokenizer(Protocol):
    @property
    def eos_token_id(self) -> int: ...

    def apply_chat_template(
        self,
        conversation: list[dict[str, str]],
        *,
        tokenize: bool,
        add_generation_prompt: bool,
        enable_thinking: bool,
    ) -> list[int]: ...

    def decode(self, token_ids: list[int], *, clean_up_tokenization_spaces: bool) -> str: ...


@dataclass(frozen=True)
class SftTokens:
    input_ids: tuple[int, ...]
    labels: tuple[int, ...]


def tokenize_example(
    tokenizer: ChatTokenizer, *, prompt: str, worked_answer: str, max_tokens: int
) -> SftTokens:
    """Train on the visible worked answer and EOS using Qwen3's non-thinking template."""
    if not prompt.strip() or not worked_answer.strip():
        raise ValueError("SFT prompt and worked answer must be nonempty")
    if "<think>" in worked_answer or "</think>" in worked_answer:
        raise ValueError("SFT worked answer must be visible text without thinking tags")
    if max_tokens <= 0:
        raise ValueError("SFT token cap must be positive")

    user_turn = [{"role": "user", "content": prompt}]
    prompt_ids = tokenizer.apply_chat_template(
        user_turn, tokenize=True, add_generation_prompt=True, enable_thinking=False
    )
    full_ids = tokenizer.apply_chat_template(
        [*user_turn, {"role": "assistant", "content": worked_answer}],
        tokenize=True,
        add_generation_prompt=False,
        enable_thinking=False,
    )
    prefix_size = len(prompt_ids)
    if not prompt_ids or full_ids[:prefix_size] != prompt_ids:
        raise ValueError("SFT chat tokens do not start with the inference prompt")

    answer_ids = full_ids[prefix_size:]
    eos_id = tokenizer.eos_token_id
    if answer_ids.count(eos_id) != 1 or answer_ids[0] == eos_id:
        raise ValueError("SFT assistant turn must contain answer tokens followed by one EOS")
    answer_ids = answer_ids[: answer_ids.index(eos_id) + 1]
    if prefix_size + len(answer_ids) > max_tokens:
        raise ValueError("SFT example exceeds its token cap")
    if tokenizer.decode(answer_ids[:-1], clean_up_tokenization_spaces=False) != worked_answer:
        raise ValueError("SFT target changed during chat template rendering or tokenization")

    return SftTokens(
        input_ids=tuple(prompt_ids + answer_ids),
        labels=(IGNORE_LABEL,) * prefix_size + tuple(answer_ids),
    )
