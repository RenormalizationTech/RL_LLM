"""One-way adapter from verifier outcomes to binary, availability-aware rewards."""

from typing import Annotated, Literal, Self

from pydantic import Field, model_validator

from cmt_verifier.contracts import StrictRecord, VerificationResult


class RewardResult(StrictRecord):
    verification: VerificationResult
    state: Literal["ready", "unavailable"]
    score: Annotated[float, Field(ge=0, le=1, allow_inf_nan=False)] | None

    @model_validator(mode="after")
    def coherent(self) -> Self:
        status = self.verification.status
        expected = 1.0 if status == "correct" else 0.0
        ready = status in ("correct", "incorrect", "invalid")
        if ready:
            if self.state != "ready" or self.score != expected:
                raise ValueError("Resolved verifier outcomes require their binary reward")
        elif self.state != "unavailable" or self.score is not None:
            raise ValueError("Unresolved outcomes cannot produce a numerical reward")
        return self


def verifier_reward(result: VerificationResult) -> RewardResult:
    result = VerificationResult.model_validate(result)
    if result.status in ("correct", "incorrect", "invalid"):
        return RewardResult(
            verification=result, state="ready", score=1.0 if result.status == "correct" else 0.0
        )
    return RewardResult(verification=result, state="unavailable", score=None)
