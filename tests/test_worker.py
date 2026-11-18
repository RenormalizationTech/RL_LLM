import errno
import os
import subprocess
import sys
from pathlib import Path
from time import monotonic

import pytest

from cmt_rl.rewards import verifier_reward
from cmt_verifier import CompletionInput, SeriesRequest, WorkerLimits, verify_series, worker


@pytest.mark.parametrize(
    "mode,expected",
    [
        ("timeout", "timeout"),
        ("cpu", "timeout"),
        ("death", "error"),
        ("bad_json", "error"),
        ("oversize", "error"),
        ("partial_frame", "error"),
        ("stale_id", "error"),
        ("stale_digest", "error"),
        ("incoherent", "error"),
        ("internal", "error"),
    ],
)
def test_worker_fault_and_next_request(
    monkeypatch: pytest.MonkeyPatch,
    series_request: SeriesRequest,
    good_completion: CompletionInput,
    mode: str,
    expected: str,
) -> None:
    def command(descriptor: int, limits: WorkerLimits) -> list[str]:
        return [
            sys.executable,
            "-I",
            str(Path(__file__).with_name("worker_faults.py")),
            mode,
            str(descriptor),
        ]

    with monkeypatch.context() as patch:
        patch.setattr(worker, "_worker_command", command)
        started = monotonic()
        wall = 0.5 if mode == "timeout" else 3.0
        result = verify_series(
            series_request, good_completion, limits=WorkerLimits(wall_seconds=wall)
        )
        assert monotonic() - started < 5.0
    assert result.status == expected
    assert result.request_id == series_request.request_id
    assert result.problem_id == series_request.problem_id
    assert result.group_id == series_request.group_id
    assert result.sample_id == series_request.sample_id
    assert result.request_digest == series_request.digest()
    assert verifier_reward(result).state == "unavailable"
    assert verifier_reward(result).score is None
    if mode in ("bad_json", "oversize", "partial_frame", "stale_id", "stale_digest", "incoherent"):
        assert result.reason == "bad_ipc"
    if mode == "internal":
        assert result.reason == "worker_error"
    assert verify_series(series_request, good_completion).status == "correct"


@pytest.mark.parametrize("stage", ["pipe", "connection", "start"])
def test_setup_failure_and_descriptor_cleanup(
    monkeypatch: pytest.MonkeyPatch,
    series_request: SeriesRequest,
    good_completion: CompletionInput,
    stage: str,
) -> None:
    descriptors: list[int] = []
    original_pipe = os.pipe

    def record_pipe() -> tuple[int, int]:
        pair = original_pipe()
        descriptors.extend(pair)
        return pair

    def fail(*args: object, **kwargs: object) -> None:
        raise OSError(errno.EMFILE, "Synthetic descriptor exhaustion")

    with monkeypatch.context() as patch:
        if stage == "pipe":
            patch.setattr(os, "pipe", fail)
        else:
            patch.setattr(os, "pipe", record_pipe)
            if stage == "connection":
                patch.setattr(worker, "Connection", fail)
            else:
                patch.setattr(subprocess, "Popen", fail)
        result = verify_series(series_request, good_completion)
    assert result.status == "error" and result.request_digest == series_request.digest()
    assert verifier_reward(result).state == "unavailable"
    for descriptor in descriptors:
        with pytest.raises(OSError):
            os.fstat(descriptor)
    assert verify_series(series_request, good_completion).status == "correct"


def test_clean_worker_does_not_reimport_parent(tmp_path: Path) -> None:
    marker = tmp_path / "main-import-count"
    script = tmp_path / "heavy_parent.py"
    script.write_text(
        """
import mmap
from pathlib import Path
import sys
import numpy
from cmt_verifier import CompletionInput, Rational, SeriesRequest, verify_series
marker = Path(sys.argv[1])
with marker.open('a') as stream:
    stream.write('parent imported\\n')
mapping = mmap.mmap(-1, 1024**3)
request = SeriesRequest(request_id='heavy', problem_id='p', group_id='g', sample_id='s',
    reference=(Rational(numerator=0), Rational(numerator=0), Rational(numerator=0)))
raw = b'<final>{"kind":"series","coefficients":["0","0","0"]}</final>'
assert verify_series(request, CompletionInput(raw=raw)).status == 'correct'
mapping.close()
""",
        encoding="utf-8",
    )
    result = subprocess.run(
        [sys.executable, "-I", str(script), str(marker)],
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert marker.read_text() == "parent imported\n"
