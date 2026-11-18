"""CPU-only bounded exact final-answer verification, independent of cmt_rl."""

from cmt_verifier.contracts import (
    CompletionInput,
    ContractError,
    MatrixSeriesRequest,
    OperatorRequest,
    Rational,
    SeriesRequest,
    VerificationResult,
    WorkerLimits,
    validate_request,
)
from cmt_verifier.worker import verify_series

__all__ = [
    "CompletionInput",
    "ContractError",
    "MatrixSeriesRequest",
    "OperatorRequest",
    "Rational",
    "SeriesRequest",
    "VerificationResult",
    "WorkerLimits",
    "validate_request",
    "verify_series",
]
