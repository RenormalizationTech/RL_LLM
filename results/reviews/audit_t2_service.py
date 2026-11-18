"""Independent development checks of the isolated verifier and reward boundary."""

import hashlib
import json
import sys
from fractions import Fraction
from pathlib import Path
from unittest.mock import patch

from cmt_rl.rewards import verifier_reward
from cmt_verifier import worker
from cmt_verifier.contracts import CompletionInput, Rational, SeriesRequest, WorkerLimits


def main() -> None:
    root = Path(__file__).resolve().parents[2]
    spec = json.loads((root / "results/reviews/t2_adversarial_cases.json").read_text())
    values = list(map(Fraction, spec["reference_coefficients"]))
    request = SeriesRequest(
        request_id="pm-request",
        problem_id="pm-problem",
        group_id="pm-group",
        sample_id="pm-sample",
        reference=tuple(Rational(numerator=x.numerator, denominator=x.denominator) for x in values),
    )
    control = CompletionInput(raw=spec["control_final"].encode())
    checks = []

    def check(name: str, completion: CompletionInput, expected: str, **kwargs: object) -> None:
        result = worker.verify_series(request, completion, **kwargs)
        assert result.status == expected, (name, result)
        assert result.request_digest == request.digest(), name
        for field in ("request_id", "problem_id", "group_id", "sample_id"):
            assert getattr(result, field) == getattr(request, field), name
        reward = verifier_reward(result)
        if expected in ("correct", "incorrect", "invalid"):
            assert reward.state == "ready", name
            assert reward.score == (1.0 if expected == "correct" else 0.0), name
        else:
            assert reward.state == "unavailable" and reward.score is None, name
        checks.append({"id": name, "status": result.status, "reason": result.reason})

    for case in spec["final_cases"]:
        completion = CompletionInput(
            raw=case["raw"].encode(), truncated=case.get("truncated", False)
        )
        check(case["id"], completion, case["expected_status"])
    check(
        "wrong_coefficient", CompletionInput(raw=control.raw.replace(b"-1/2", b"1/2")), "incorrect"
    )
    check("forced_deadline", control, "timeout", limits=WorkerLimits(wall_seconds=0.000001))
    check("post_deadline_recovery", control, "correct")

    raw_limit = 32 * 1024
    room = raw_limit - len(control.raw)
    padded = ("é" * (room // 2)).encode() + b" " * (room % 2) + control.raw
    assert len(padded) == raw_limit
    check("raw_exact_utf8_byte_limit", CompletionInput(raw=padded), "correct")
    check("raw_one_over_byte_limit", CompletionInput(raw=padded + b" "), "invalid")
    opening, closing = b"<final>", b"</final>"
    body = control.raw[len(opening) : -len(closing)]
    for extra, expected in ((0, "correct"), (1, "invalid")):
        raw = opening + body + b" " * (4096 - len(body) + extra) + closing
        check(f"final_body_limit_plus_{extra}", CompletionInput(raw=raw), expected)
    for size, expected in ((256, "correct"), (257, "invalid")):
        payload = {"kind": "series", "coefficients": ["0", "0", "-1/2" + " " * (size - 4)]}
        raw = opening + json.dumps(payload).encode() + closing
        check(f"scalar_byte_limit_{size}", CompletionInput(raw=raw), expected)

    original_request = request

    def scalar_check(name: str, expression: str, value: Fraction, status: str) -> None:
        nonlocal request
        request = original_request.model_copy(
            update={
                "reference": (
                    Rational(numerator=value.numerator, denominator=value.denominator),
                    Rational(numerator=0),
                    Rational(numerator=0),
                )
            }
        )
        payload = {"kind": "series", "coefficients": [expression, "0", "0"]}
        check(name, CompletionInput(raw=opening + json.dumps(payload).encode() + closing), status)
        request = original_request

    def balanced(leaves: list[str]) -> str:
        if len(leaves) == 1:
            return leaves[0]
        middle = len(leaves) // 2
        return f"({balanced(leaves[:middle])}+{balanced(leaves[middle:])})"

    scalar_check("literal_twelve_digits", "000000000000", Fraction(0), "correct")
    scalar_check("literal_thirteen_digits", "0000000000000", Fraction(0), "invalid")
    scalar_check("ast_64_nodes", balanced(["-1"] + ["1"] * 20), Fraction(19), "correct")
    scalar_check("ast_65_nodes", balanced(["1"] * 22), Fraction(22), "invalid")
    scalar_check("ast_depth_12", "+" * 10 + "1", Fraction(1), "correct")
    scalar_check("ast_depth_13", "+" * 11 + "1", Fraction(1), "invalid")
    p255 = "(((2**4)**4)**4)**3*((2**4)**3)**4*(2**3)**4*2**3"
    scalar_check("numerator_256_bits", p255, Fraction(2**255), "correct")
    scalar_check("denominator_256_bits", f"1/({p255})", Fraction(1, 2**255), "correct")
    scalar_check("numerator_257_bits", "(((2**4)**4)**4)**4", Fraction(0), "invalid")
    scalar_check(
        "oversized_intermediate_times_zero", "((((2**4)**4)**4)**4)*0", Fraction(0), "invalid"
    )

    for target in ("os.pipe", "Connection", "subprocess.Popen"):
        before = len(list(Path("/proc/self/fd").iterdir()))
        with patch.object(
            worker if target == "Connection" else getattr(worker, target.split(".")[0]),
            target.split(".")[-1],
            side_effect=OSError(24, "audit setup failure"),
        ):
            check("setup_failure_" + target, control, "error")
        after = len(list(Path("/proc/self/fd").iterdir()))
        assert after == before, (target, before, after)
        check("post_setup_recovery_" + target, control, "correct")

    def command(code: str):
        def build(writer_fd: int, limits: WorkerLimits) -> list[str]:
            return [sys.executable, "-I", "-c", code, str(writer_fd)]

        return build

    faults = {
        "abrupt_exit": ("import os; os._exit(7)", "error"),
        "malformed_json": (
            "import sys; from multiprocessing.connection import Connection; "
            "Connection(int(sys.argv[1])).send_bytes(b'not-json')",
            "error",
        ),
        "oversized_ipc": (
            "import sys; from multiprocessing.connection import Connection; "
            "Connection(int(sys.argv[1])).send_bytes(b'x'*2049)",
            "error",
        ),
        "stalled_child": ("import time; time.sleep(30)", "timeout"),
    }
    for name, (code, expected) in faults.items():
        with patch.object(worker, "_worker_command", command(code)):
            check(name, control, expected, limits=WorkerLimits(wall_seconds=0.5))
        check("recovery_" + name, control, "correct")

    sources = [root / "src/cmt_verifier/worker.py", root / "src/cmt_verifier/_worker_entry.py"]
    record = {
        "schema_version": 1,
        "scope": (
            "Independent T2 service and setup/IPC/deadline recovery checks, not physics evidence"
        ),
        "passed": len(checks),
        "checks": checks,
        "source_hashes": {
            str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in sources
        },
    }
    (root / "results/reviews/t2_service_audit.json").write_text(json.dumps(record, indent=2) + "\n")
    print(f"Independent isolated-service audit: {len(checks)} checks passed.")


if __name__ == "__main__":
    main()
