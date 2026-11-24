"""Versioned CMPhysBench SFT rendering and syntax-only candidate extraction."""

import json
from dataclasses import dataclass
from typing import Literal

FORMAT_VERSION = "cmphysbench-worked-solution-v1"
FINAL_OPEN = "<final>"
FINAL_CLOSE = "</final>"
_CHAT_MARKERS = ("<think>", "</think>", "<|im_start|>", "<|im_end|>", "<|endoftext|>")
_RESERVED_MARKERS = (*_CHAT_MARKERS, FINAL_OPEN, FINAL_CLOSE)
_PROMPT_PREFIX = (
    "Solve the problem below. Write one visible worked derivation, followed by exactly one "
    "final block in this format:\n"
    f"{FINAL_OPEN}\n"
    '["first answer", "second answer if requested"]\n'
    f"{FINAL_CLOSE}\n"
    "Use a JSON array of nonempty strings, with one string per requested answer component "
    "in problem order. Use a one-element array for a single answer. Preserve equations and "
    "units as text, escaping backslashes and quotes for JSON. End after the final block.\n\n"
    "Problem:\n"
)

MalformedReason = Literal[
    "invalid_text", "final_block", "missing_derivation", "invalid_json", "invalid_components"
]


@dataclass(frozen=True)
class SourceReference:
    """Audited training target passed by the caller from a separate reference source."""

    worked_solution: str
    final_answers: tuple[str, ...]


@dataclass(frozen=True)
class TrainingExample:
    prompt: str
    worked_answer: str


@dataclass(frozen=True)
class CandidateAnswer:
    worked_solution: str
    final_answers: tuple[str, ...]


@dataclass(frozen=True)
class Extraction:
    status: Literal["parsed", "malformed", "truncated"]
    candidate: CandidateAnswer | None = None
    reason: MalformedReason | Literal["token_limit"] | None = None


def _visible_text(text: object, *, reserved: tuple[str, ...]) -> bool:
    if not isinstance(text, str) or not text.strip() or any(marker in text for marker in reserved):
        return False
    try:
        text.encode("utf-8")
    except UnicodeEncodeError:
        return False
    return True


def _valid_components(answers: object) -> bool:
    return (
        isinstance(answers, (tuple, list))
        and bool(answers)
        and all(_visible_text(answer, reserved=_RESERVED_MARKERS) for answer in answers)
    )


def render_prompt(problem: str) -> str:
    """Render the single user turn from public problem text for either run path."""
    if not _visible_text(problem, reserved=_RESERVED_MARKERS):
        raise ValueError("problem must be nonempty UTF-8 text without reserved markers")
    return _PROMPT_PREFIX + problem


def render_training_example(problem: str, reference: SourceReference) -> TrainingExample:
    """Build the shared prompt and visible target for cmt_rl.sft_tokens.tokenize_example."""
    prompt = render_prompt(problem)
    if not _visible_text(reference.worked_solution, reserved=_RESERVED_MARKERS):
        raise ValueError("worked solution must be nonempty UTF-8 text without reserved markers")
    if not _valid_components(reference.final_answers):
        raise ValueError("final answers must be nonempty UTF-8 strings without reserved markers")
    payload = json.dumps(reference.final_answers, ensure_ascii=False)
    worked = reference.worked_solution.strip()
    return TrainingExample(prompt, f"{worked}\n\n{FINAL_OPEN}\n{payload}\n{FINAL_CLOSE}")


def extract_candidate(text: str, *, truncated: bool) -> Extraction:
    """Parse syntax only, using the caller's observed token-limit status."""
    if truncated:
        return Extraction("truncated", reason="token_limit")
    if not _visible_text(text, reserved=_CHAT_MARKERS):
        return Extraction("malformed", reason="invalid_text")
    if text.count(FINAL_OPEN) != 1 or text.count(FINAL_CLOSE) != 1:
        return Extraction("malformed", reason="final_block")

    worked, _, block = text.partition(FINAL_OPEN)
    payload, closing, tail = block.partition(FINAL_CLOSE)
    if (
        not closing
        or tail.strip()
        or (worked and not worked.endswith("\n"))
        or not payload.startswith(("\n", "\r\n"))
        or not payload.endswith("\n")
    ):
        return Extraction("malformed", reason="final_block")
    derivation = worked.strip()
    if not derivation:
        return Extraction("malformed", reason="missing_derivation")
    try:
        answers = json.loads(payload)
    except (ValueError, RecursionError):
        return Extraction("malformed", reason="invalid_json")
    if not isinstance(answers, list) or not _valid_components(answers):
        return Extraction("malformed", reason="invalid_components")
    return Extraction("parsed", CandidateAnswer(derivation, tuple(answers)))
