"""Bounded fresh acceptance reference checks, separate from closed S1 authority."""

import os
import select
import signal
import struct
import subprocess
import sys
from contextlib import suppress
from time import monotonic
from typing import cast

from cmt_rl.acceptance_fixture_contracts import (
    AcceptanceReferenceInput,
    ReferenceCheck,
    source_pins_sha256,
    verify_source_pins,
)
from cmt_rl.fixture_catalog_contracts import digest
from cmt_rl.private_truth_worker import complete_map, parse_final
from cmt_verifier.contracts import MatrixSeries, Series
from cmt_verifier.operator_contracts import OperatorReference
from cmt_verifier.operators import operator_final
from cmt_verifier.p1_contracts import P1Problem, P1Reference
from cmt_verifier.perturbation import series_final
from cmt_verifier.rational import FINAL_BYTES
from cmt_verifier.schrieffer_wolff import matrix_series_final
from cmt_verifier.sw_contracts import SWProblem, SWReference

REQUEST_BYTES = 65536
REPLY_BYTES = 4088
WALL_SECONDS = 3


def reference_final(value: AcceptanceReferenceInput) -> bytes:
    """Exact proposed final, derived from the supplied typed reference only."""
    value = AcceptanceReferenceInput.model_validate(value)
    reference = value.reference
    if isinstance(reference, P1Reference):
        encoded = series_final(reference.coefficients)
    elif isinstance(reference, SWReference):
        encoded = matrix_series_final(reference.coefficients)
    else:
        encoded = operator_final(reference.terms)
    # Serializers are frozen and emit exactly one canonical final block.
    return encoded.removeprefix("<final>").removesuffix("</final>").encode("utf-8")


def _evaluate(value: AcceptanceReferenceInput) -> ReferenceCheck:
    """Child-only exact check; reuse every accepted oracle predicate."""
    value = AcceptanceReferenceInput.model_validate(value)
    verify_source_pins()
    p, r = value.problem, value.reference
    if isinstance(p, P1Problem):
        from cmt_verifier.p1_oracle import check_energy_series

        assert not isinstance(r, OperatorReference)
        result = check_energy_series(p, cast(Series, r.coefficients))
        checks = (
            result.target_matches,
            result.simple_root,
            *(q.numerator == 0 for q in result.residual_coefficients[:3]),
        )
    elif isinstance(p, SWProblem):
        from cmt_verifier.sw_oracle import check_sw_series

        assert not isinstance(r, OperatorReference)
        result_sw = check_sw_series(p, cast(MatrixSeries, r.coefficients))
        checks = (
            *result_sw.coefficient_checks,
            result_sw.first_order_offblock_zero,
            result_sw.second_order_offblock_zero,
            result_sw.generators_skew_and_offblock,
            result_sw.coefficients_symmetric,
            result_sw.s1_only_projection_matches,
        )
        return ReferenceCheck(
            input_sha256=value.sha256,
            source_pins_sha256=source_pins_sha256(),
            state="certified" if all(checks) else "rejected",
            reason="checked",
            method=result_sw.method,
            checks=checks,
            oracle_result_sha256=digest(result_sw.model_dump_json().encode()),
        )
    else:
        from cmt_verifier.operator_oracle import check_operator_polynomial

        assert isinstance(r, OperatorReference)
        result_op = check_operator_polynomial(p, r.terms)
        checks = (*result_op.amplitude_checks, result_op.headroom_checked, result_op.cutoff_stable)
        return ReferenceCheck(
            input_sha256=value.sha256,
            source_pins_sha256=source_pins_sha256(),
            state="certified" if all(checks) else "rejected",
            reason="checked",
            method=result_op.method,
            checks=checks,
            oracle_result_sha256=digest(result_op.model_dump_json().encode()),
        )
    return ReferenceCheck(
        input_sha256=value.sha256,
        source_pins_sha256=source_pins_sha256(),
        state="certified" if all(checks) else "rejected",
        reason="checked",
        method=result.method,
        checks=checks,
        oracle_result_sha256=digest(result.model_dump_json().encode()),
    )


def _exchange(raw: bytes) -> bytes:
    """One child and bounded concurrent I/O under the existing S1 limits."""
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
    process = subprocess.Popen(
        [sys.executable, "-I", "-m", "cmt_rl._acceptance_fixture_truth_entry"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
        env=env,
    )
    try:
        assert process.stdin is not None and process.stdout is not None
        writer, reader = process.stdin.fileno(), process.stdout.fileno()
        os.set_blocking(writer, False)
        os.set_blocking(reader, False)
        sent, captured = 0, bytearray()
        deadline = monotonic() + WALL_SECONDS
        while True:
            remaining = deadline - monotonic()
            if remaining <= 0:
                raise TimeoutError
            readable, writable, _ = select.select(
                [reader], [writer] if sent < len(raw) else [], [], remaining
            )
            if writable:
                sent += os.write(writer, raw[sent:])
                if sent == len(raw):
                    process.stdin.close()
            if readable:
                chunk = os.read(reader, REPLY_BYTES + 5 - len(captured))
                if not chunk:
                    break
                captured.extend(chunk)
                if len(captured) > REPLY_BYTES + 4:
                    raise ValueError("Reference reply overflow")
        if process.wait(timeout=max(0.001, deadline - monotonic())) != 0:
            raise ChildProcessError
        if len(captured) < 4 or struct.unpack("!I", captured[:4])[0] != len(captured) - 4:
            raise ValueError("Reference reply frame mismatch")
        return bytes(captured[4:])
    finally:
        with suppress(ProcessLookupError):
            os.killpg(process.pid, signal.SIGKILL)
        process.wait()
        if process.stdin is not None:
            process.stdin.close()
        if process.stdout is not None:
            process.stdout.close()


def check_acceptance_reference(value: AcceptanceReferenceInput) -> ReferenceCheck:
    """Every call independently validates IDs/pins and checks the supplied reference.

    Returned evidence is serializable, never a reusable software truth capability.
    Catalog construction calls this itself; it accepts no caller's success receipt.
    """
    value = AcceptanceReferenceInput.model_validate(value)
    verify_source_pins()

    def unavailable(reason: str) -> ReferenceCheck:
        return ReferenceCheck.model_validate(
            {
                "input_sha256": value.sha256,
                "source_pins_sha256": source_pins_sha256(),
                "state": "unavailable",
                "reason": reason,
            }
        )

    raw = value.model_dump_json().encode()
    try:
        final = reference_final(value)
        if (
            len(raw) > REQUEST_BYTES
            or len(final) > FINAL_BYTES
            or complete_map(value.problem, parse_final(value.problem, final)) != value.values()
        ):
            return unavailable("bounds")
    except (ValueError, OverflowError):
        return unavailable("bounds")
    try:
        result = ReferenceCheck.model_validate_json(_exchange(raw))
        expected_method = (
            "characteristic-polynomial-v1"
            if isinstance(value.problem, P1Problem)
            else "linear-solve-bch-v1"
            if isinstance(value.problem, SWProblem)
            else "unnormalized-ladder-degree4-v1"
        )
        if (
            result.input_sha256 != value.sha256
            or result.source_pins_sha256 != source_pins_sha256()
            or result.method != expected_method
            or result.state == "unavailable"
        ):
            return unavailable("bad_ipc")
        return result
    except (TimeoutError, subprocess.TimeoutExpired):
        return unavailable("timeout")
    except (ChildProcessError, OSError):
        return unavailable("worker_error")
    except ValueError:
        return unavailable("bad_ipc")
