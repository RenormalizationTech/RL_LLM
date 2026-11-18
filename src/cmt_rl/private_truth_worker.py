"""Fresh isolated private oracle certification and process-local authority.

Persisted certificates are evidence only. No runtime reward module imports this
module, and no reference producer is called here.
"""

import os
import select
import signal
import struct
import subprocess
import sys
from contextlib import suppress
from fractions import Fraction
from pathlib import Path
from secrets import token_hex
from time import monotonic
from typing import Literal, cast
from weakref import WeakKeyDictionary

from pydantic import ValidationError

from cmt_rl.private_rubric_contracts import (
    PROBLEM_ADAPTER,
    ExactMap,
    Problem,
    TruthCertificate,
    TruthIdentity,
    TruthUnavailable,
    VerifiedTruth,
    canonical,
    digest,
    problem_bytes,
)
from cmt_verifier.contracts import (
    ContractError,
    MatrixSeries,
    OperatorPolynomial,
    Series,
    flatten_coefficients,
)
from cmt_verifier.operator_contracts import OperatorProblem
from cmt_verifier.p1_contracts import P1Problem
from cmt_verifier.rational import FINAL_BYTES, CandidateInvalid, parse_completion
from cmt_verifier.sw_contracts import SWProblem

REQUEST_BYTES = 65536
REPLY_BYTES = 4088  # The four-byte frame plus payload is at most 4092 bytes.
_AUTHORITY: WeakKeyDictionary[VerifiedTruth, tuple[int, str]] = WeakKeyDictionary()


Method = Literal[
    "characteristic-polynomial-v1", "linear-solve-bch-v1", "unnormalized-ladder-degree4-v1"
]
Reason = Literal["bounds", "oracle_rejected", "timeout", "worker_died", "bad_ipc", "worker_error"]


def method_for(problem: Problem) -> Method:
    if isinstance(problem, P1Problem):
        return "characteristic-polynomial-v1"
    if isinstance(problem, SWProblem):
        return "linear-solve-bch-v1"
    return "unnormalized-ladder-degree4-v1"


def source_digest(problem: Problem) -> str:
    root = Path(__file__).resolve().parent
    oracle = {
        "characteristic-polynomial-v1": "p1_oracle.py",
        "linear-solve-bch-v1": "sw_oracle.py",
        "unnormalized-ladder-degree4-v1": "operator_oracle.py",
    }[method_for(problem)]
    paths = [
        root / name
        for name in (
            "private_rubric_contracts.py",
            "private_truth_worker.py",
            "_private_truth_worker_entry.py",
        )
    ]
    verifier = root.parent / "cmt_verifier"
    paths += [
        verifier / name
        for name in (
            oracle,
            "contracts.py",
            "rational.py",
            "p1_contracts.py",
            "sw_contracts.py",
            "operator_contracts.py",
        )
    ]
    return digest(
        canonical({str(p.relative_to(root.parent)): digest(p.read_bytes()) for p in paths})
    )


def parse_final(problem: Problem, final: bytes) -> Series | MatrixSeries | OperatorPolynomial:
    if type(final) is not bytes or len(final) > FINAL_BYTES:
        raise CandidateInvalid("bounds")
    kind = (
        "series"
        if isinstance(problem, P1Problem)
        else ("matrix_series" if isinstance(problem, SWProblem) else "operator_polynomial")
    )
    return parse_completion(
        b"<final>" + final + b"</final>",
        False,
        kind=kind,
        max_eta=0 if isinstance(problem, OperatorProblem) and problem.task == "normal_order" else 1,
    )


def complete_map(problem: Problem, parsed: Series | MatrixSeries | OperatorPolynomial) -> ExactMap:
    if isinstance(problem, P1Problem):
        return tuple(((i, 0, 0), q.as_fraction()) for i, q in enumerate(cast(Series, parsed)))
    if isinstance(problem, SWProblem):
        flat = flatten_coefficients(cast(MatrixSeries, parsed))
        return tuple(
            ((o, i, j), q.as_fraction())
            for (o, i, j), q in zip(
                ((o, i, j) for o in range(3) for i in range(2) for j in range(2)), flat, strict=True
            )
        )
    terms = {t.key: t.coefficient.as_fraction() for t in cast(OperatorPolynomial, parsed)}
    return tuple(
        ((eta, p, q), terms.get((eta, p, q), Fraction(0)))
        for eta in range(1 if problem.task == "normal_order" else 2)
        for p in range(5)
        for q in range(5 - p)
    )


def _authority_binding(truth: VerifiedTruth) -> str:
    return digest(
        canonical(
            [
                digest(truth.problem_json),
                digest(truth.proposed_json),
                truth.identity.model_dump(mode="json"),
                truth.certificate.model_dump(mode="json"),
                [[list(k), str(v)] for k, v in truth.coefficients],
            ]
        )
    )


def require_authority(problem: Problem, truth: VerifiedTruth) -> None:
    if type(truth) is not VerifiedTruth:
        raise ContractError("Private truth requires fresh process-local oracle authority")
    try:
        TruthIdentity.model_validate(truth.identity)
        TruthCertificate.model_validate(truth.certificate)
    except (ValidationError, AttributeError) as exc:
        raise ContractError("Malformed private truth authority") from exc
    stored = _AUTHORITY.get(truth)
    if stored is None or stored != (os.getpid(), _authority_binding(truth)):
        raise ContractError("Private truth requires fresh process-local oracle authority")
    if truth.problem_json != problem_bytes(
        problem
    ) or truth.certificate.source_sha256 != source_digest(problem):
        raise ContractError("Private truth problem/source mismatch")


def _unique(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate private protocol key")
        result[key] = value
    return result


def _json(raw: bytes) -> object:
    import json

    def reject(value: str) -> object:
        raise ValueError("Nonfinite private protocol number")

    return json.loads(raw, object_pairs_hook=_unique, parse_constant=reject)


def _child(raw: bytes) -> None:
    """Only the clean entrypoint invokes this; stdout is one bounded frame."""
    import base64

    if len(raw) > REQUEST_BYTES:
        raise ValueError("Private request bound")
    value = _json(raw)
    if not isinstance(value, dict) or set(value) != {
        "problem",
        "proposed",
        "identity",
        "nonce",
        "source",
    }:
        raise ValueError("Private request schema")
    problem = PROBLEM_ADAPTER.validate_json(canonical(value["problem"]))
    identity = TruthIdentity.model_validate_json(canonical(value["identity"]))
    if value["source"] != source_digest(problem):
        raise ValueError("Private worker source mismatch")
    final = base64.b64decode(value["proposed"], validate=True)
    parsed = parse_final(problem, final)
    if isinstance(problem, P1Problem):
        from cmt_verifier.p1_oracle import check_energy_series

        p1_result = check_energy_series(problem, cast(Series, parsed))
        checks = [
            p1_result.target_matches,
            p1_result.simple_root,
            *(q.numerator == 0 for q in p1_result.residual_coefficients[:3]),
        ]
        result_json = p1_result.model_dump_json()
    elif isinstance(problem, SWProblem):
        from cmt_verifier.sw_oracle import check_sw_series

        sw_result = check_sw_series(problem, cast(MatrixSeries, parsed))
        checks = [
            *sw_result.coefficient_checks,
            sw_result.first_order_offblock_zero,
            sw_result.second_order_offblock_zero,
            sw_result.generators_skew_and_offblock,
            sw_result.coefficients_symmetric,
            sw_result.s1_only_projection_matches,
        ]
        result_json = sw_result.model_dump_json()
        # Twelve cell checks plus the five independent BCH/gauge predicates.
    else:
        from cmt_verifier.operator_oracle import check_operator_polynomial

        op_result = check_operator_polynomial(problem, cast(OperatorPolynomial, parsed))
        checks = list(op_result.amplitude_checks)
        if not op_result.headroom_checked or not op_result.cutoff_stable:
            checks = [False] * 180
        result_json = op_result.model_dump_json()
    receipt = TruthCertificate(
        nonce=value["nonce"],
        request_sha256=digest(raw),
        problem_sha256=digest(problem_bytes(problem)),
        proposed_sha256=digest(final),
        identity_sha256=digest(identity.model_dump_json().encode()),
        source_sha256=value["source"],
        method=method_for(problem),
        result_sha256=digest(result_json.encode()),
        check_count=len(checks),
        checks_passed=sum(checks),
        accepted=all(checks),
    )
    payload = receipt.model_dump_json().encode()
    if len(payload) > REPLY_BYTES:
        raise ValueError("Private certificate envelope overflow")
    os.write(1, struct.pack("!I", len(payload)) + payload)


def _command() -> list[str]:
    return [sys.executable, "-I", "-m", "cmt_rl._private_truth_worker_entry"]


def _exchange(raw: bytes) -> bytes:
    """Drain/write concurrently under one deadline; never capture unbounded output."""
    process: subprocess.Popen[bytes] | None = None
    try:
        env = os.environ.copy()
        env.update(
            {
                "CUDA_VISIBLE_DEVICES": "-1",
                "OMP_NUM_THREADS": "1",
                "OPENBLAS_NUM_THREADS": "1",
                "MKL_NUM_THREADS": "1",
                "NUMEXPR_NUM_THREADS": "1",
            }
        )
        deadline = monotonic() + 3
        process = subprocess.Popen(
            _command(),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
            env=env,
        )
        assert process.stdin is not None and process.stdout is not None
        writer, reader = process.stdin.fileno(), process.stdout.fileno()
        os.set_blocking(writer, False)
        os.set_blocking(reader, False)
        sent, captured = 0, bytearray()
        while True:
            remaining = deadline - monotonic()
            if remaining <= 0:
                raise TimeoutError
            ready, writable, _ = select.select(
                [reader], [writer] if sent < len(raw) else [], [], remaining
            )
            if writable:
                sent += os.write(writer, raw[sent:])
                if sent == len(raw):
                    process.stdin.close()
            if ready:
                chunk = os.read(reader, REPLY_BYTES + 5 - len(captured))
                if not chunk:
                    break
                captured.extend(chunk)
                if len(captured) > REPLY_BYTES + 4:
                    raise ValueError("Private reply overflow")
        if process.wait(timeout=max(0.001, deadline - monotonic())) != 0:
            raise ChildProcessError
        if len(captured) < 4 or struct.unpack("!I", captured[:4])[0] != len(captured) - 4:
            raise ValueError("Private frame mismatch")
        return bytes(captured[4:])
    finally:
        if process is not None:
            with suppress(ProcessLookupError):
                os.killpg(process.pid, signal.SIGKILL)
            process.wait()
            if process.stdin is not None:
                process.stdin.close()
            if process.stdout is not None:
                process.stdout.close()


def certify_proposed_truth(
    problem: Problem, exact_proposed_final_json: bytes, identity: TruthIdentity
) -> VerifiedTruth | TruthUnavailable:
    import base64

    public = problem_bytes(problem)
    problem = PROBLEM_ADAPTER.validate_json(public)
    identity = TruthIdentity.model_validate(identity)
    if type(exact_proposed_final_json) is not bytes:
        raise ContractError("Proposed truth must be exact JSON bytes")
    final = exact_proposed_final_json

    def unavailable(reason: Reason) -> TruthUnavailable:
        return TruthUnavailable(
            reason=reason, problem_sha256=digest(public), proposed_sha256=digest(final)
        )

    if len(final) > FINAL_BYTES:
        return unavailable("bounds")
    nonce, source = token_hex(32), source_digest(problem)
    raw = canonical(
        {
            "problem": problem.model_dump(mode="json"),
            "proposed": base64.b64encode(final).decode(),
            "identity": identity.model_dump(mode="json"),
            "nonce": nonce,
            "source": source,
        }
    )
    if len(raw) > REQUEST_BYTES:
        return unavailable("bounds")
    try:
        response = _exchange(raw)
        _json(response)
        receipt = TruthCertificate.model_validate_json(response)
        if (
            receipt.nonce != nonce
            or receipt.request_sha256 != digest(raw)
            or receipt.problem_sha256 != digest(public)
            or receipt.proposed_sha256 != digest(final)
            or receipt.identity_sha256 != digest(identity.model_dump_json().encode())
            or receipt.source_sha256 != source
            or receipt.method != method_for(problem)
        ):
            return unavailable("bad_ipc")
        if not receipt.accepted:
            return unavailable("oracle_rejected")
        coefficients = complete_map(problem, parse_final(problem, final))
    except (TimeoutError, subprocess.TimeoutExpired):
        return unavailable("timeout")
    except ChildProcessError:
        return unavailable("worker_died")
    except (ValidationError, ValueError, CandidateInvalid):
        return unavailable("bad_ipc")
    except OSError:
        return unavailable("worker_error")
    truth = object.__new__(VerifiedTruth)
    for name, value in (
        ("problem_json", public),
        ("proposed_json", final),
        ("identity", identity),
        ("certificate", receipt),
        ("coefficients", coefficients),
    ):
        object.__setattr__(truth, name, value)
    _AUTHORITY[truth] = (os.getpid(), _authority_binding(truth))
    return truth
