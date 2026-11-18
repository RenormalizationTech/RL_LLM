"""Private clean-interpreter entry point; never imports the caller main module."""

import base64
import json
import resource
import sys
from multiprocessing.connection import Connection

from cmt_verifier.contracts import WorkerLimits
from cmt_verifier.worker import _worker_main


def main() -> None:
    writer_fd, cpu_seconds, memory_bytes = (int(value) for value in sys.argv[1:])
    # Set limits before decoding any candidate-bearing envelope.
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    resource.setrlimit(resource.RLIMIT_AS, (memory_bytes, memory_bytes))
    resource.setrlimit(resource.RLIMIT_CPU, (cpu_seconds, cpu_seconds + 1))
    envelope = sys.stdin.buffer.read(64 * 1024 + 1)
    if len(envelope) > 64 * 1024:
        raise ValueError("Oversized trusted worker envelope")
    value = json.loads(envelope)
    channel = Connection(writer_fd, readable=False, writable=True)
    limits = WorkerLimits(cpu_seconds=cpu_seconds, memory_bytes=memory_bytes)
    _worker_main(
        channel,
        value["request"],
        base64.b64decode(value["raw_base64"], validate=True),
        value["truncated"],
        limits,
    )


if __name__ == "__main__":
    main()
