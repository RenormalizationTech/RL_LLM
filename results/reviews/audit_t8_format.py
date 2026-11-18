"""PM audit of the installed reference-free validator; pure contract fixtures only."""

import hashlib
import importlib.resources
import json
import struct
import sys
from pathlib import Path
from time import monotonic
from unittest.mock import patch

from cmt_verifier import CompletionInput, WorkerLimits, format_worker
from cmt_verifier.format_contracts import FormatRequest, MatrixAnswerContract, SeriesAnswerContract


def main() -> None:
    assert Path(sys.prefix).name == ".venv-t8-core"
    handoff = json.loads(Path("artifacts/t8a/handoff.json").read_text())
    for name, expected in handoff["all_packaged_source_sha256"].items():
        package, relative = name.split("/", 1)
        actual = importlib.resources.files(package).joinpath(relative).read_bytes()
        assert hashlib.sha256(actual).hexdigest() == expected
    request = FormatRequest(
        request_id="pm-audit",
        problem_id="contract-only",
        group_id="g",
        sample_id="s",
        answer_contract=SeriesAnswerContract(),
    )
    final = b'{"kind":"series","coefficients":["999","2/4","-2**2"]}'
    raw = "前🌌".encode() + b"<final> \n" + final + b"\t</final>tail"
    completion = CompletionInput(raw=raw)
    result = format_worker.validate_format(request, completion)
    assert result.status == "valid" and result.final_json == final
    assert raw[result.receipt.final_json_start : result.receipt.final_json_end] == final
    assert "score" not in result.receipt.model_dump()
    # A deliberately non-Hermitian matrix must remain format valid.
    matrix = FormatRequest(
        request_id="pm-matrix",
        problem_id="contract-only",
        group_id="g",
        sample_id="s",
        answer_contract=MatrixAnswerContract(),
    )
    payload = json.dumps(
        {"kind": "matrix_series", "coefficients": [[["1", "2"], ["3", "4"]]] * 3}
    ).encode()
    assert (
        format_worker.validate_format(
            matrix, CompletionInput(raw=b"<final>" + payload + b"</final>")
        ).status
        == "valid"
    )
    variants = [
        (CompletionInput(raw=raw, truncated=True), "truncated"),
        (CompletionInput(raw=b"x" * 32769), "raw_limit"),
        (CompletionInput(raw=raw.replace(b"2/4", b"1/0")), "division_by_zero"),
        (CompletionInput(raw=raw + b"<final></final>"), None),
    ]
    for candidate, reason in variants:
        checked = format_worker.validate_format(request, candidate)
        assert checked.status == "format_invalid" and checked.final_json is None
        if reason is not None:
            assert checked.reason == reason
    faults = {}
    for mode in ("digest", "offset", "extra", "partial", "timeout"):
        receipt = result.receipt.model_dump(mode="json")
        if mode == "digest":
            receipt["completion_digest"] = "f" * 64
        elif mode == "offset":
            receipt["final_json_start"] += 1
        elif mode == "extra":
            receipt["score"] = 1
        body = json.dumps(receipt).encode()
        frame = struct.pack("!i", len(body)) + body
        if mode == "partial":
            frame = frame[:7]
        code = "import os,sys,time;sys.stdin.buffer.read();" + (
            "time.sleep(30)" if mode == "timeout" else f"os.write({{fd}}, {frame!r})"
        )

        def command(fd: int, limits: WorkerLimits, source: str = code) -> list[str]:
            return [sys.executable, "-I", "-c", source.replace("{fd}", str(fd))]

        before = monotonic()
        with patch.object(format_worker, "_worker_command", command):
            checked = format_worker.validate_format(
                request, completion, limits=WorkerLimits(wall_seconds=0.5)
            )
        assert monotonic() - before < 3
        assert checked.status == "unavailable" and checked.final_json is None
        assert format_worker.validate_format(request, completion).status == "valid"
        faults[mode] = checked.reason
    record = {
        "status": "passed",
        "installed_source_files_verified": len(handoff["all_packaged_source_sha256"]),
        "unicode_exact_original_bytes": True,
        "physically_wrong_and_nonhermitian_format_valid": True,
        "invalid_candidate_cases": len(variants),
        "independent_transport_faults": faults,
        "every_fault_followed_by_successful_recovery": True,
        "physics_problems_generated": 0,
        "production_views_read": False,
    }
    Path("results/reviews/t8_format_pm_audit.json").write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()
