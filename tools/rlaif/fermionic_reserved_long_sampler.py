"""Shared 8,192-token reserved-thinking decoder for train and paired evaluation."""

from typing import Any

from tools.rlaif.answer_key_campaign import PublicTask
from tools.rlaif.answer_key_student import unpad
from tools.rlaif.fermionic_reserved_grpo import _prompt_ids, _require, _visible
from tools.sft_p1_reserved_policy import branch, generate
from tools.student_rlvr_reserved.trajectories import MARKERS
from tools.student_rollout_screen.pairing import EOS

CAP, RESERVE, FIRST_PREFIX, DRAWS = 8192, 256, 3840, 4
THINK_PREFIX = CAP - RESERVE


def stage_seeds(index: int) -> dict[str, int]:
    _require(type(index) is int and 0 <= index < 500_000, "Unrecognized long-decoder seed domain")
    return {
        "prefix_seed": 1_800_110_000 + index,
        "extension_seed": 1_850_110_000 + index,
        "tail_seed": 1_900_110_000 + index,
    }


def _prefix_state(ids: list[int]) -> str:
    return str(branch(ids, MARKERS.open_id, MARKERS.close[0]))  # type: ignore[no-untyped-call]


def validate_draw(draw: dict[str, Any]) -> None:
    ids, capped, forced = draw["token_ids"], draw["capped"], draw["forced_close"]
    _require(
        isinstance(ids, list)
        and 0 < len(ids) <= CAP
        and all(type(i) is int and i >= 0 for i in ids)
        and type(capped) is bool
        and type(forced) is bool
        and isinstance(draw["text"], str)
        and not any(i in EOS for i in ids[:-1])
        and (len(ids) == CAP and ids[-1] not in EOS if capped else ids[-1] in EOS),
        "Unbounded, malformed or misclassified long completion",
    )
    state = _prefix_state(ids[:THINK_PREFIX])
    _require(
        draw["prefix_state"] == state
        and (state == "completed" or len(ids) > THINK_PREFIX)
        and forced == (state == "thinking_open")
        and (
            not forced
            or tuple(ids[THINK_PREFIX : THINK_PREFIX + len(MARKERS.close)]) == MARKERS.close
        ),
        "Long trace does not match the reserved-answer boundary",
    )


def sample(
    torch: Any, model: Any, tokenizer: Any, task: PublicTask, index: int
) -> tuple[list[int], list[dict[str, Any]]]:
    model.eval()
    model.gradient_checkpointing_disable()
    prompt = _prompt_ids(tokenizer, task)
    _require(
        tuple(tokenizer.encode("</think>\n\n", add_special_tokens=False)) == MARKERS.close
        and tokenizer.encode("<think>", add_special_tokens=False) == [MARKERS.open_id]
        and (tokenizer.eos_token_id, tokenizer.pad_token_id) == EOS,
        "Unexpected markers or EOS in the long decoder",
    )
    seeds = stage_seeds(index)
    first = generate(  # type: ignore[no-untyped-call]
        torch, model, [prompt] * DRAWS, limit=FIRST_PREFIX, seed=seeds["prefix_seed"]
    )
    sequences = [list(unpad(ids)[0]) for ids in first]
    pending = [i for i, ids in enumerate(sequences) if _prefix_state(ids) != "completed"]
    if pending:
        _require(
            all(len(sequences[i]) == FIRST_PREFIX for i in pending), "Early first-stage cutoff"
        )
        more = generate(  # type: ignore[no-untyped-call]
            torch,
            model,
            [prompt + sequences[i] for i in pending],
            limit=THINK_PREFIX - FIRST_PREFIX,
            seed=seeds["extension_seed"],
        )
        for i, tokens in zip(pending, more, strict=True):
            sequences[i].extend(unpad(tokens)[0])

    states = [_prefix_state(ids) for ids in sequences]
    for force in (False, True):
        active = [
            i
            for i, state in enumerate(states)
            if state != "completed" and (state == "thinking_open") == force
        ]
        if not active:
            continue
        _require(all(len(sequences[i]) == THINK_PREFIX for i in active), "Early thinking cutoff")
        close = list(MARKERS.close) if force else []
        tail = generate(  # type: ignore[no-untyped-call]
            torch,
            model,
            [prompt + sequences[i] + close for i in active],
            limit=RESERVE - len(close),
            seed=seeds["tail_seed"],
        )
        for i, tokens in zip(active, tail, strict=True):
            sequences[i].extend(close + tokens)
    draws = []
    for sequence, state in zip(sequences, states, strict=True):
        ids, capped = unpad(sequence)
        draw = {
            "token_ids": list(ids),
            "capped": capped,
            "forced_close": state == "thinking_open",
            "prefix_state": state,
            "text": _visible(tokenizer, ids, capped),
        }
        validate_draw(draw)
        draws.append(draw)
    _require(len(draws) == DRAWS, "Expected four draws from the long decoder")
    return prompt, draws
