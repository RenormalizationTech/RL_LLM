import json
from pathlib import Path

import pytest

from cmt_rl.rewards import verifier_reward
from cmt_verifier import CompletionInput, SeriesRequest, verify_series
from cmt_verifier.rational import FINAL_BYTES, RAW_BYTES

ADVISOR = json.loads(
    (Path(__file__).resolve().parents[1] / "results/reviews/t2_adversarial_cases.json").read_text()
)


@pytest.mark.parametrize("case", ADVISOR["final_cases"], ids=lambda case: case["id"])
def test_advisor_final_cases(series_request: SeriesRequest, case: dict[str, object]) -> None:
    assert isinstance(case["raw"], str)
    completion = CompletionInput(
        raw=case["raw"].encode(), truncated=bool(case.get("truncated", False))
    )
    result = verify_series(series_request, completion)
    assert result.status == case["expected_status"]
    assert result.request_id == series_request.request_id
    assert result.group_id == series_request.group_id
    assert result.sample_id == series_request.sample_id
    assert result.request_digest == series_request.digest()
    assert verifier_reward(result).state == "ready"


@pytest.mark.parametrize("suffix", ["<FIN", "</FIN", "<FiNa", "<f", "<final", "</Final"])
def test_partial_tag_suffixes(
    series_request: SeriesRequest,
    good_completion: CompletionInput,
    suffix: str,
) -> None:
    assert (
        verify_series(
            series_request,
            CompletionInput(
                raw=good_completion.raw + suffix.encode(),
            ),
        ).status
        == "invalid"
    )


def test_incorrect_is_distinct_from_invalid(series_request: SeriesRequest) -> None:
    result = verify_series(
        series_request,
        CompletionInput(
            raw=b'<final>{"kind":"series","coefficients":["0","0","1/2"]}</final>',
        ),
    )
    assert result.status == "incorrect"
    assert result.coefficient_checks == (True, True, False)
    assert verifier_reward(result).score == 0.0


def test_correct_binary_reward(
    series_request: SeriesRequest,
    good_completion: CompletionInput,
) -> None:
    assert verifier_reward(verify_series(series_request, good_completion)).score == 1.0


def test_raw_utf8_byte_boundary(
    series_request: SeriesRequest,
    good_completion: CompletionInput,
) -> None:
    remaining = RAW_BYTES - len(good_completion.raw)
    prefix = b"\xc3\xa9" * (remaining // 2) + b" " * (remaining % 2)
    raw = prefix + good_completion.raw
    assert len(raw) == RAW_BYTES and len(raw.decode()) < RAW_BYTES
    assert verify_series(series_request, CompletionInput(raw=raw)).status == "correct"
    over = verify_series(series_request, CompletionInput(raw=raw + b"x"))
    assert over.status == "invalid" and over.reason == "raw_limit"


def test_final_json_byte_boundary(series_request: SeriesRequest) -> None:
    payload = b'{"kind":"series","coefficients":["0","0","-1/2"]}'
    padded = payload + b" " * (FINAL_BYTES - len(payload))
    assert (
        verify_series(
            series_request,
            CompletionInput(
                raw=b"<final>" + padded + b"</final>",
            ),
        ).status
        == "correct"
    )
    result = verify_series(
        series_request,
        CompletionInput(
            raw=b"<final>" + padded + b" </final>",
        ),
    )
    assert result.status == "invalid" and result.reason == "bounds"


@pytest.mark.parametrize(
    "raw",
    [
        b'<final>{"kind":"series","coefficients":["0","0","-1/2","0"]}</final>',
        b'<final>{"kind":"series","coefficients":[null,"0","0"]}</final>',
        b'<final>{"kind":"series","coefficients":["\\ud800","0","0"]}</final>',
        b'<final>{"kind":"series","coefficients":["0","0","0"]} {}</final>',
        b'<final>{"kind":"series","coefficients":["0","0","0"]}</final>\xff',
        b"<final>" + b"[" * 1000 + b"]" * 1000 + b"</final>",
    ],
)
def test_additional_invalid_payloads(series_request: SeriesRequest, raw: bytes) -> None:
    assert verify_series(series_request, CompletionInput(raw=raw)).status == "invalid"
