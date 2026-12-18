"""Capture actual sampled-token probabilities for the fixed3072 P1 decoder."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from typing import Any
from unittest.mock import patch

import torch
from transformers import GenerationConfig, StoppingCriteriaList


@dataclass(frozen=True)
class Sample:
    ids: tuple[int, ...]
    logps: tuple[float, ...]
    same_logits_ratio_error: float


@dataclass(frozen=True)
class Rollout:
    case: str
    draw: int
    prompt: tuple[int, ...]
    prefix: Sample
    inserted: tuple[int, ...]
    tail: Sample
    capped: bool
    text: str

    @property
    def ids(self) -> tuple[int, ...]:
        return self.prefix.ids + self.inserted + self.tail.ids

    @property
    def behavior(self) -> tuple[float | None, ...]:
        return self.prefix.logps + (None,) * len(self.inserted) + self.tail.logps


class _BehaviorCapture:
    """Keep the last processed scores until generation exposes its chosen IDs."""

    def __init__(self) -> None:
        self.pending: torch.Tensor | None = None
        self.logps: list[torch.Tensor] = []
        self.ratio_errors: list[torch.Tensor] = []

    def scores(self, _ids: torch.Tensor, scores: torch.Tensor) -> torch.Tensor:
        if self.pending is not None:
            raise RuntimeError("Generation did not expose its previous sample")
        self.pending = scores
        return scores

    def observe(self, ids: torch.Tensor, _scores: Any, **_kwargs: Any) -> torch.Tensor:
        if self.pending is None:
            raise RuntimeError("Generation did not expose its filtered logits")
        selected = ids[:, -1:]
        scores, self.pending = self.pending, None
        # Match multinomial's FP32 softmax. The independent log-softmax checks
        # the ratio computation when supplied the identical processed logits.
        logp = scores.softmax(-1).gather(-1, selected).squeeze(-1).log()
        replay = scores.log_softmax(-1).gather(-1, selected).squeeze(-1)
        self.logps.append(logp)
        self.ratio_errors.append((replay - logp).exp().sub(1).abs())
        return torch.zeros(ids.shape[0], device=ids.device, dtype=torch.bool)


def sample_batch(model, prompts, settings, limit, seed) -> list[Sample]:
    """Run the archived left-padded HF sampling path with bounded instrumentation."""
    config = GenerationConfig.from_dict(dict(settings, max_new_tokens=limit))
    if not config.do_sample or config.num_beams != 1 or config.num_return_sequences != 1:
        raise ValueError("Behavior capture requires one multinomial draw per prompt")
    width = max(map(len, prompts))
    pad = config.pad_token_id
    device = next(model.parameters()).device
    ids = torch.tensor([[pad] * (width - len(row)) + list(row) for row in prompts], device=device)
    mask = torch.tensor(
        [[0] * (width - len(row)) + [1] * len(row) for row in prompts], device=device
    )
    capture = _BehaviorCapture()
    generator = model.get_base_model() if hasattr(model, "get_base_model") else model
    get_processors = generator._get_logits_processor

    def processors(*args, **kwargs):
        chain = get_processors(*args, **kwargs)
        # HF merges custom processors before its sampling warpers. Append here
        # so this callback sees the distribution after every native processor.
        chain.append(capture.scores)
        return chain

    with patch.object(generator, "_get_logits_processor", processors), torch.inference_mode():
        torch.manual_seed(seed)
        generated = model.generate(
            input_ids=ids,
            attention_mask=mask,
            generation_config=config,
            stopping_criteria=StoppingCriteriaList([capture.observe]),
        )
    if not torch.equal(generated[:, :width], ids):
        raise ValueError("Generation changed its prompt prefix")
    tokens = generated[:, width:]
    if capture.pending is not None or len(capture.logps) != tokens.shape[1]:
        raise ValueError("Missing actual behavior log probabilities")
    eos = config.eos_token_id
    eos = {eos} if isinstance(eos, int) else set(eos)
    samples = []
    for row, logps, errors in zip(
        tokens.tolist(),
        torch.stack(capture.logps, dim=1).tolist(),
        torch.stack(capture.ratio_errors, dim=1).tolist(),
        strict=True,
    ):
        end = next((i + 1 for i, token in enumerate(row) if token in eos), len(row))
        if not end or (end < limit and row[end - 1] not in eos):
            raise ValueError("Sample ended without EOS or token cap")
        if any(not isfinite(p) or p > 0 for p in logps[:end]):
            raise ArithmeticError("Invalid probability for a sampled token")
        ratio_error = max(errors[:end])
        if not isfinite(ratio_error):
            raise ArithmeticError("Nonfinite identical-logit ratio")
        samples.append(Sample(tuple(row[:end]), tuple(logps[:end]), ratio_error))
    return samples


def capture_batch(model, tokenizer, fixed, engine, seed_plan, attempt, cases, keys, settings):
    """Use the fixed3072 grouping, prompt template, seeds, and reserve intervention."""
    marker = fixed.pairing.markers(tokenizer)
    if marker != engine.MARKERS:
        raise ValueError("Native reasoning marker changed")
    model.eval()
    prompts = {case: engine.prompt_ids(tokenizer, keys[case][0]) for case in cases}
    schedule = [(case, draw) for case in cases for draw in range(engine.G)]
    rows = []
    for first in range(0, len(schedule), engine.B):
        group = schedule[first : first + engine.B]
        prefix_seed = engine.seed(seed_plan, attempt, "prefix_batch", first // engine.B)
        prefixes = sample_batch(
            model, [prompts[case] for case, _ in group], settings, fixed.SPLIT, prefix_seed
        )
        for offset, ((case, draw), prefix) in enumerate(zip(group, prefixes, strict=True)):
            prompt = prompts[case]
            fixed.pairing.checked(prefix.ids, fixed.SPLIT)
            tail, inserted = Sample((), (), 0.0), ()
            if prefix.ids[-1] not in fixed.pairing.EOS:
                if fixed.pairing.open_at_split(prompt, prefix.ids, marker):
                    inserted = marker.close
                tail_seed = engine.seed(seed_plan, attempt, "tail", first + offset)
                limit = fixed.RESERVE - len(inserted)
                (tail,) = sample_batch(
                    model, [prompt + prefix.ids + inserted], settings, limit, tail_seed
                )
                fixed.pairing.checked(tail.ids, limit)
            completion = fixed.native_scope().completion_ids(
                list(prefix.ids + inserted + tail.ids), settings
            )
            text = tokenizer.decode(
                completion["ids"], skip_special_tokens=False, clean_up_tokenization_spaces=False
            )
            rows.append(
                Rollout(case, draw, prompt, prefix, inserted, tail, completion["truncated"], text)
            )
    return rows
