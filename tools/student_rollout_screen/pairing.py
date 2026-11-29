"""Native T14 split/re-prefill control and conditional exact-token reservation."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from tools.sft_multifamily_eval import _thinking_open
from tools.student_feasibility import runtime_14b_r3 as native

CAP = 4096
SPLIT = 3840
RESERVE = CAP - SPLIT
EOS = (151645, 151643)


@dataclass(frozen=True)
class Markers:
    open_id: int
    close: tuple[int, ...]


def markers(tokenizer: Any) -> Markers:
    opening, closing, marker = [
        tokenizer.encode(value, add_special_tokens=False)
        for value in ("<think>", "</think>", "</think>\n\n")
    ]
    if len(opening) != 1 or len(closing) != 1 or len(marker) != 2 or marker[:1] != closing:
        raise ValueError("pinned native thinking markers")
    return Markers(opening[0], tuple(marker))


def checked(ids: tuple[int, ...], cap: int) -> None:
    if (
        not 0 < len(ids) <= cap
        or any(type(t) is not int or not 0 <= t < 151936 for t in ids)
        or any(t in EOS for t in ids[:-1])
        or (len(ids) < cap and ids[-1] not in EOS)
    ):
        raise ValueError("T14 sequence length, token range or EOS")


@dataclass(frozen=True)
class Pair:
    prefix: tuple[int, ...]
    native_tail: tuple[int, ...] = ()
    reserved_tail: tuple[int, ...] | None = None


def open_at_split(prompt: tuple[int, ...], prefix: tuple[int, ...], marker: Markers) -> bool:
    return prefix[-1] not in EOS and _thinking_open(
        list(prompt + prefix), marker.open_id, marker.close[0]
    )


def paired(
    prompt: tuple[int, ...],
    seed: int,
    tail_seed: int,
    marker: Markers,
    draw: Callable[[tuple[int, ...], int, int], tuple[int, ...]],
) -> Pair:
    prefix = draw(prompt, SPLIT, seed)
    checked(prefix, SPLIT)
    if prefix[-1] in EOS:
        return Pair(prefix)
    context = prompt + prefix
    control = draw(context, RESERVE, tail_seed)
    checked(control, RESERVE)
    if not open_at_split(prompt, prefix, marker):
        return Pair(prefix, control)
    tail = draw(context + marker.close, RESERVE - len(marker.close), tail_seed)
    checked(tail, RESERVE - len(marker.close))
    return Pair(prefix, control, tail)


def tokens(
    pair: Pair, prompt: tuple[int, ...], marker: Markers, settings: dict[str, Any]
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    checked(pair.prefix, SPLIT)
    if pair.prefix[-1] in EOS:
        if pair.native_tail or pair.reserved_tail is not None:
            raise ValueError("completed prefix has a tail")
    else:
        checked(pair.native_tail, RESERVE)
    eligible = open_at_split(prompt, pair.prefix, marker)
    if eligible != (pair.reserved_tail is not None):
        raise ValueError("reservation eligibility or missing tail")
    control = pair.prefix + pair.native_tail
    reserved = control
    if pair.reserved_tail is not None:
        checked(pair.reserved_tail, RESERVE - len(marker.close))
        reserved = pair.prefix + marker.close + pair.reserved_tail
    for sequence in (control, reserved):
        native.completion_ids(list(sequence), settings)
    return control, reserved


def hf_draw(torch: Any, model: Any, check_deadline: Callable[[], None]) -> Any:
    from transformers import GenerationConfig, StoppingCriteria, StoppingCriteriaList

    class Deadline(StoppingCriteria):
        def __call__(self, input_ids: Any, scores: Any, **kwargs: Any) -> Any:
            check_deadline()
            return torch.zeros(1, device=input_ids.device, dtype=torch.bool)

    settings = native.generation_settings("T14")

    def draw(context: tuple[int, ...], cap: int, seed: int) -> tuple[int, ...]:
        check_deadline()
        inputs = torch.tensor([context], dtype=torch.long, device="cuda:0")
        config = GenerationConfig.from_dict(dict(settings, max_new_tokens=cap))
        torch.manual_seed(seed)
        with torch.inference_mode():
            out = model.generate(
                input_ids=inputs,
                attention_mask=torch.ones_like(inputs),
                generation_config=config,
                stopping_criteria=StoppingCriteriaList([Deadline()]),
            )
        if out.shape[0] != 1 or tuple(out[0, : len(context)].tolist()) != context:
            raise ValueError("generation prompt prefix changed")
        return tuple(out[0, len(context) :].tolist())

    return draw
