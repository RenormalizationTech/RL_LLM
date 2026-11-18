"""Pure answer-contract fixtures; no physics problem/reference generation."""

import errno
import json
import os
import subprocess
import sys
from pathlib import Path
from time import monotonic
from typing import cast
from unittest.mock import patch

import pytest
from pydantic import ValidationError

from cmt_verifier import CompletionInput, ContractError, WorkerLimits, format_worker
from cmt_verifier.format_contracts import (
    AnswerContract,
    FormatRequest,
    MatrixAnswerContract,
    OperatorAnswerContract,
    SeriesAnswerContract,
    completion_digest,
    make_receipt,
)
from cmt_verifier.format_worker import validate_format
from cmt_verifier.rational import RAW_BYTES


def request(contract: AnswerContract | None = None) -> FormatRequest:
    return FormatRequest(
        request_id="format-1",
        problem_id="p",
        group_id="runtime-grpo",
        sample_id="s",
        answer_contract=contract if contract is not None else SeriesAnswerContract(),
    )


def raw(value: object) -> bytes:
    return b"<final>" + json.dumps(value, separators=(",", ":")).encode() + b"</final>"


def series(*values: str) -> bytes:
    return raw({"kind": "series", "coefficients": list(values)})


def operator(terms: object) -> bytes:
    return raw({"kind": "operator_polynomial", "terms": terms})


def term(eta: object = 0, p: object = 0, q: object = 1, c: object = "1") -> dict[str, object]:
    return {"eta_power": eta, "p": p, "q": q, "coefficient": c}


@pytest.mark.parametrize(
    "contract",
    [
        SeriesAnswerContract(),
        MatrixAnswerContract(),
        OperatorAnswerContract(task="normal_order", max_eta=0),
        OperatorAnswerContract(task="hp_plus", max_eta=1),
        OperatorAnswerContract(task="hp_minus", max_eta=1),
    ],
)
def test_contract_roundtrip_and_no_reference(contract: AnswerContract) -> None:
    r = request(contract)
    assert FormatRequest.from_json(r.model_dump_json()) == r
    assert not {"reference", "score", "coefficients"} & r.model_dump().keys()
    with pytest.raises(ContractError):
        validate_format(r.model_copy(update={"request_id": True}), CompletionInput(raw=b""))
    with pytest.raises(ValidationError):
        FormatRequest.model_validate(dict(r.model_dump(), reference=(0, 0, 0)))
    for invalid in (True, 1.0):
        data = r.model_dump(mode="json")
        data["schema_version"] = invalid
        with pytest.raises(ValidationError):
            FormatRequest.from_json(json.dumps(data))
    for key in ("contract_version", "grammar_version", "shape"):
        data = r.model_dump(mode="json")
        data["answer_contract"][key] = "future"
        with pytest.raises(ValidationError):
            FormatRequest.from_json(json.dumps(data))
    with pytest.raises(ValueError):
        FormatRequest.from_json(r.model_dump_json()[:-1] + ',"request_id":"duplicate"}')


def test_strict_integer_contract_metadata() -> None:
    for wrong in (True, 1.0, -1, 2):
        with pytest.raises(ValidationError):
            OperatorAnswerContract.model_validate({"task": "normal_order", "max_eta": wrong})
    with pytest.raises(ValidationError):
        OperatorAnswerContract(task="hp_plus", max_eta=0)
    with pytest.raises(ValidationError):
        SeriesAnswerContract(shape=(True,))
    with pytest.raises(ValidationError):
        MatrixAnswerContract.model_validate({"shape": (3, 2.0, 2)})


@pytest.mark.parametrize(
    ("contract", "candidate"),
    [
        (SeriesAnswerContract(), series("999999", "-2**2", "1/2/3")),
        (
            MatrixAnswerContract(),
            raw({"kind": "matrix_series", "coefficients": [[["1", "2"], ["3", "4"]]] * 3}),
        ),
        (OperatorAnswerContract(task="normal_order", max_eta=0), operator([])),
        (
            OperatorAnswerContract(task="normal_order", max_eta=0),
            operator([term(c="0"), term(p=2, q=2, c="-13/7")]),
        ),
        (
            OperatorAnswerContract(task="hp_plus", max_eta=1),
            operator([term(eta=1, p=0, q=0, c="99")]),
        ),
        (
            OperatorAnswerContract(task="hp_minus", max_eta=1),
            operator([term(eta=1, p=4, q=0, c="-3")]),
        ),
    ],
)
def test_wellformed_physically_wrong_is_format_valid(
    contract: AnswerContract, candidate: bytes
) -> None:
    # No numerical reference is present: arbitrary wrong values remain valid format.
    with patch("cmt_rl.dataset_build.certify", side_effect=AssertionError("no reference")):
        result = validate_format(request(contract), CompletionInput(raw=candidate))
    assert result.status == "valid" and result.final_json == candidate[7:-8]
    assert not hasattr(result, "score") and not hasattr(result.receipt, "coefficient_checks")
    assert (
        not {"coefficients", "candidate", "score", "reference", "final_json"}
        & result.receipt.model_dump().keys()
    )
    assert len(result.receipt.model_dump_json().encode()) + 4 <= 4096


def test_unicode_prefix_exact_original_bytes_and_full_binding() -> None:
    value = b'{ "coefficients" : [ "2/4", "(-2)**2", "2**-2" ], "kind" : "series" }'
    prefix = "前缀α🌌\n".encode()
    candidate = prefix + b"<final> \n\t" + value + b"\r\n</final> suffix"
    r = request()
    completion = CompletionInput(raw=candidate)
    result = validate_format(r, completion)
    assert result.status == "valid" and result.final_json == value
    assert result.receipt.final_json_start == len(prefix) + len(b"<final> \n\t")
    assert result.receipt.final_json_end == result.receipt.final_json_start + len(value)
    assert result.receipt.request_digest == r.digest()
    assert result.receipt.completion_digest == completion_digest(completion)
    assert (
        completion_digest(CompletionInput(raw=candidate + b" ")) != result.receipt.completion_digest
    )
    assert (
        completion_digest(CompletionInput(raw=candidate, truncated=True))
        != result.receipt.completion_digest
    )
    assert validate_format(r, CompletionInput(raw=candidate, truncated=True)).reason == "truncated"


@pytest.mark.parametrize(
    "bad",
    [
        "0**0",
        "2**(1+1)",
        "2**3**2",
        "1_000",
        "0x10",
        "0b10",
        "1.0",
        "1e0",
        "True",
        "I",
        "lambda:1",
        "1//2",
        "1%2",
        "1^2",
        "abs(1)",
        "a.x",
        "a[0]",
        "1/0",
        "9999999999999",
        "((999999999999**4)**4)*0",
        "+" * 20 + "1",
    ],
)
def test_scalar_adversarial_worker_parity(bad: str) -> None:
    result = validate_format(request(), CompletionInput(raw=series(bad, "0", "0")))
    assert result.status == "format_invalid" and result.final_json is None


@pytest.mark.parametrize(
    "candidate",
    [
        b"",
        b"<final>",
        b"</final><final>",
        b"<final><final>{}</final></final>",
        series("0", "0", "0") + b"<FIN",
        series("0", "0", "0") + b"</FIN",
        series("0", "0", "0") + b"<FiNa",
        series("0", "0", "0") + series("0", "0", "0"),
        series("0", "0", "0") + b"<final>",
        b'<final>{"kind":"series","k\\u0069nd":"series","coefficients":["0","0","0"]}</final>',
        b'<final>{"kind":"series","coefficients":["0","0","0"]} {}</final>',
        raw({"kind": "series", "coefficients": ["0", "0", "0"], "extra": 0}),
        raw({"kind": "series", "coefficients": [True, "0", "0"]}),
        raw({"kind": "series", "coefficients": ["0", "0"]}),
        raw({"kind": "matrix_series", "coefficients": [[["0", "0"], ["0", "0"]]] * 3}),
        b"\xff" + series("0", "0", "0"),
    ],
)
def test_malformed_finals(candidate: bytes) -> None:
    assert validate_format(request(), CompletionInput(raw=candidate)).status == "format_invalid"


@pytest.mark.parametrize(
    "terms",
    [
        [term(eta=True)],
        [term(p=1.0)],
        [term(q=-1)],
        [term(p=3, q=2)],
        [term(eta=1)],
        [term(c=True)],
        [term(c="0"), term(c="1")],
        [
            term(p=4, q=0),
            term(p=3, q=0),
            term(p=2, q=0),
            term(p=1, q=0),
            term(p=0, q=0),
            term(p=0, q=1),
            term(p=0, q=2),
        ],
        [{"eta_power": 0, "p": 0, "q": 1, "coefficient": "1", "extra": 1}],
    ],
)
def test_operator_metadata_duplicate_and_zero_rules(terms: object) -> None:
    result = validate_format(
        request(OperatorAnswerContract(task="normal_order", max_eta=0)),
        CompletionInput(raw=operator(terms)),
    )
    assert result.status == "format_invalid"


def test_operator_reordering_and_equivalent_scalars_preserve_original() -> None:
    candidate = operator(
        [term(p=2, q=2, c="2/4"), term(p=0, q=0, c="(1-1)"), term(p=1, q=1, c="-2**2")]
    )
    result = validate_format(
        request(OperatorAnswerContract(task="normal_order", max_eta=0)),
        CompletionInput(raw=candidate),
    )
    assert result.final_json == candidate[7:-8]


def test_oversize_prelimit_and_all_admitted_bytes_hashed() -> None:
    with (
        patch.object(
            format_worker, "completion_digest", side_effect=AssertionError("no expensive raw hash")
        ),
        patch.object(subprocess, "Popen", side_effect=AssertionError("no worker")),
    ):
        result = validate_format(request(), CompletionInput(raw=b"X" * (RAW_BYTES + 1)))
    assert result.reason == "raw_limit" and result.receipt.completion_digest is None
    exact = series("0", "0", "0")
    candidate = b" " * (RAW_BYTES - len(exact)) + exact
    assert validate_format(request(), CompletionInput(raw=candidate)).status == "valid"


FAULTS = [
    "timeout",
    "cpu",
    "crash",
    "eof",
    "partial_header",
    "partial_body",
    "negative_frame",
    "oversized_frame",
    "blocked_writer",
    "stalled",
    "held_descendant",
    "internal",
    "overflow_fallback",
    "bad_json",
    "trailing_frame",
    "request_id",
    "problem_id",
    "group_id",
    "sample_id",
    "request_digest",
    "answer_contract_digest",
    "completion_digest",
    "validator_version",
    "contract_version",
    "grammar_version",
    "schema_bool",
    "schema_float",
    "kind",
    "raw_length",
    "truncated",
    "negative_start",
    "bool_start",
    "reversed_span",
    "past_end",
    "wrong_span",
    "character_offsets",
    "invalid_with_span",
    "admitted_raw_limit",
    "false_truncation_reason",
    "score",
    "coefficients",
    "payload",
    "duplicate",
    "escaped_duplicate",
]


@pytest.mark.parametrize("mode", FAULTS)
def test_ipc_fault_unavailable_and_next_request(mode: str, monkeypatch: pytest.MonkeyPatch) -> None:
    def command(fd: int, limits: WorkerLimits) -> list[str]:
        return [
            sys.executable,
            "-I",
            str(Path(__file__).with_name("format_fault_worker.py")),
            mode,
            str(fd),
        ]

    candidate = "前α🌌".encode() + series("0", "0", "0")
    r = request()
    completion = CompletionInput(raw=candidate)
    short = {"timeout", "blocked_writer", "stalled", "held_descendant"}
    with monkeypatch.context() as context:
        context.setattr(format_worker, "_worker_command", command)
        before = monotonic()
        result = validate_format(
            r, completion, limits=WorkerLimits(wall_seconds=0.5 if mode in short else 3.0)
        )
        assert monotonic() - before < 5
    assert result.status == "unavailable" and result.final_json is None
    assert result.receipt.request_id == r.request_id and result.receipt.request_digest == r.digest()
    assert result.receipt.completion_digest == completion_digest(completion)
    assert validate_format(r, completion).status == "valid"


@pytest.mark.parametrize("stage", ["pipe", "start"])
def test_setup_fault_closes_resources(stage: str, monkeypatch: pytest.MonkeyPatch) -> None:
    descriptors: list[int] = []
    old = os.pipe

    def record_pipe() -> tuple[int, int]:
        pair = old()
        descriptors.extend(pair)
        return pair

    def fail(*args: object, **kwargs: object) -> None:
        raise OSError(errno.EMFILE, "injected")

    with monkeypatch.context() as context:
        context.setattr(os, "pipe", fail if stage == "pipe" else record_pipe)
        if stage == "start":
            context.setattr(subprocess, "Popen", fail)
        result = validate_format(request(), CompletionInput(raw=series("0", "0", "0")))
    assert result.status == "unavailable"
    for fd in descriptors:
        with pytest.raises(OSError):
            os.fstat(fd)
    assert validate_format(request(), CompletionInput(raw=series("0", "0", "0"))).status == "valid"


def test_maximum_compact_reply_bound() -> None:
    r = request(OperatorAnswerContract(task="hp_minus", max_eta=1)).model_copy(
        update={key: "x" * 64 for key in ("request_id", "problem_id", "group_id", "sample_id")}
    )
    c = CompletionInput(raw=b" " * RAW_BYTES)
    receipt = make_receipt(
        r, c, completion_digest(c), "valid", "format_valid", span=(RAW_BYTES - 4096, RAW_BYTES)
    )
    encoded = receipt.model_dump_json().encode()
    assert len(encoded) + 4 <= 4096
    assert len(encoded) < 1500


def test_impossible_raw_limit_and_truncation_receipts_rejected() -> None:
    r = request()
    c = CompletionInput(raw=series("0", "0", "0"))
    with pytest.raises(ValidationError):
        make_receipt(r, c, completion_digest(c), "format_invalid", "raw_limit")
    with pytest.raises(ValidationError):
        make_receipt(r, c, completion_digest(c), "format_invalid", "truncated")
    truncated = CompletionInput(raw=c.raw, truncated=True)
    with pytest.raises(ValidationError):
        make_receipt(r, truncated, completion_digest(truncated), "format_invalid", "json")
    with pytest.raises(ValidationError):
        make_receipt(r, c, None, "format_invalid", "json")


def test_legacy_grade_and_reference_free_format_remain_distinct() -> None:
    from cmt_verifier import Rational, SeriesRequest, verify_series

    candidate = series("123", "456", "789")
    grammar = request()
    grade = SeriesRequest(
        request_id="grade",
        problem_id="p",
        group_id="g",
        sample_id="s",
        reference=(Rational(numerator=0),) * 3,
    )
    assert verify_series(grade, CompletionInput(raw=candidate)).status == "incorrect"
    result = validate_format(grammar, CompletionInput(raw=candidate))
    assert result.status == "valid" and not hasattr(result, "score")


def test_clean_format_worker_does_not_reimport_heavy_caller(tmp_path: Path) -> None:
    marker = tmp_path / "parent-imports"
    script = tmp_path / "heavy_parent.py"
    script.write_text("""
import mmap
from pathlib import Path
import sys
import numpy
from cmt_verifier import CompletionInput
from cmt_verifier.format_contracts import FormatRequest,SeriesAnswerContract
from cmt_verifier.format_worker import validate_format
with Path(sys.argv[1]).open('a') as stream:stream.write('parent imported\\n')
mapping=mmap.mmap(-1,1024**3)
r=FormatRequest(request_id='heavy',problem_id='p',group_id='g',sample_id='s',answer_contract=SeriesAnswerContract())
c=CompletionInput(raw=b'<final>{"kind":"series","coefficients":["0","0","0"]}</final>')
assert validate_format(r,c).status=='valid'
mapping.close()
""")
    result = subprocess.run(
        [sys.executable, "-I", str(script), str(marker)], capture_output=True, timeout=10
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert marker.read_text() == "parent imported\n"


def test_maximum_final_json_and_envelope_fit_without_payload_ipc() -> None:
    from cmt_verifier.rational import FINAL_BYTES

    value = json.dumps(
        {"kind": "series", "coefficients": ["0", "0", "0"]}, separators=(",", ":")
    ).encode()
    value = value[:-1] + b" " * (FINAL_BYTES - len(value)) + b"}"
    final = b"<final>" + value + b"</final>"
    candidate = b" " * (RAW_BYTES - len(final)) + final
    r = request().model_copy(
        update={key: "x" * 64 for key in ("request_id", "problem_id", "group_id", "sample_id")}
    )
    result = validate_format(r, CompletionInput(raw=candidate))
    assert result.status == "valid" and result.final_json == value and len(value) == 4096
    assert len(result.receipt.model_dump_json().encode()) < 1500
    assert validate_format(r, CompletionInput(raw=candidate + b" ")).reason == "raw_limit"
    too_long = b"<final>" + value[:-1] + b" }" + b"</final>"
    assert validate_format(r, CompletionInput(raw=too_long)).reason == "bounds"


def test_trusted_bad_completion_or_limits_raise_contract_error() -> None:
    for completion in (
        CompletionInput(raw=b"").model_copy(update={"raw": "not bytes"}),
        CompletionInput(raw=b"").model_copy(update={"truncated": 1}),
    ):
        with pytest.raises(ContractError):
            validate_format(request(), completion)
    for limits in (
        WorkerLimits().model_copy(update={"cpu_seconds": True}),
        WorkerLimits().model_copy(update={"wall_seconds": float("nan")}),
    ):
        with pytest.raises(ContractError):
            validate_format(request(), CompletionInput(raw=b""), limits=limits)


def test_escaped_strings_preserved_in_exact_byte_span() -> None:
    value = b'{"kind":"ser\\u0069es","coefficients":["\\u0031/2","-2**2","0"]}'
    result = validate_format(request(), CompletionInput(raw=b"<final>\t" + value + b" \n</final>"))
    assert result.status == "valid" and result.final_json == value


@pytest.mark.parametrize(
    ("contract", "candidate", "wrong"),
    [
        (SeriesAnswerContract(), series("0", "0", "0"), "matrix_series"),
        (SeriesAnswerContract(), series("0", "0", "0"), "operator_polynomial"),
        (
            MatrixAnswerContract(),
            raw({"kind": "matrix_series", "coefficients": [[["0", "0"], ["0", "0"]]] * 3}),
            "series",
        ),
        (
            MatrixAnswerContract(),
            raw({"kind": "matrix_series", "coefficients": [[["0", "0"], ["0", "0"]]] * 3}),
            "operator_polynomial",
        ),
        (OperatorAnswerContract(task="normal_order", max_eta=0), operator([]), "series"),
        (OperatorAnswerContract(task="hp_plus", max_eta=1), operator([]), "matrix_series"),
    ],
)
def test_crosskind_receipts_fail_with_matching_request_digest(
    contract: AnswerContract, candidate: bytes, wrong: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    def command(fd: int, limits: WorkerLimits) -> list[str]:
        return [
            sys.executable,
            "-I",
            str(Path(__file__).with_name("format_fault_worker.py")),
            "wrong_kind:" + wrong,
            str(fd),
        ]

    r = request(contract)
    with monkeypatch.context() as context:
        context.setattr(format_worker, "_worker_command", command)
        result = validate_format(r, CompletionInput(raw=candidate))
    assert result.status == "unavailable" and result.reason == "bad_ipc"
    assert validate_format(r, CompletionInput(raw=candidate)).status == "valid"


@pytest.mark.parametrize(
    "coefficients",
    [
        [[["0", "0"], ["0", "0"]]] * 2,
        [[["0", "0"]]] * 3,
        [[["0", "0", "0"], ["0", "0", "0"]]] * 3,
        [[["0", True], ["0", "0"]]] * 3,
        [[["0", 1.0], ["0", "0"]]] * 3,
        ["0", "0", "0"],
    ],
)
def test_matrix_shape_and_scalar_types(coefficients: object) -> None:
    result = validate_format(
        request(MatrixAnswerContract()),
        CompletionInput(raw=raw({"kind": "matrix_series", "coefficients": coefficients})),
    )
    assert result.status == "format_invalid"


@pytest.mark.parametrize("task", ["hp_plus", "hp_minus"])
def test_hp_eta_bound_and_escaped_duplicate_metadata(task: str) -> None:
    from cmt_verifier.contracts import OperatorTask

    r = request(OperatorAnswerContract(task=cast(OperatorTask, task), max_eta=1))
    assert (
        validate_format(r, CompletionInput(raw=operator([term(eta=2)]))).status == "format_invalid"
    )
    candidate = (
        b'<final>{"kind":"operator_polynomial","terms":['
        b'{"eta_power":0,"eta_p\\u006fwer":0,"p":0,"q":1,'
        b'"coefficient":"1"}]}</final>'
    )
    assert validate_format(r, CompletionInput(raw=candidate)).status == "format_invalid"
