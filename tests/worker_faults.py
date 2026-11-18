"""Fault workers executed as clean scripts, never closures/process monkeypatches."""

import base64
import json
import os
import resource
import sys
import time
from multiprocessing.connection import Connection
from unittest.mock import patch

from cmt_verifier import worker
from cmt_verifier.contracts import SeriesRequest, WorkerLimits, make_result


def main() -> None:
    mode = sys.argv[1]
    descriptor = int(sys.argv[2])
    if mode == "timeout":
        time.sleep(60)
    if mode == "death":
        os._exit(17)
    if mode == "partial_frame":
        os.write(descriptor, b"\x00\x00")
        return
    channel = Connection(descriptor, readable=False, writable=True)
    if mode == "bad_json":
        channel.send_bytes(b"not json")
        return
    if mode == "oversize":
        channel.send_bytes(b"x" * (worker.MAX_IPC_BYTES + 1))
        return
    envelope = json.loads(sys.stdin.buffer.read())
    request = SeriesRequest.model_validate_json(envelope["request"])
    if mode == "internal":
        with patch.object(worker, "parse_completion", side_effect=RuntimeError("Internal failure")):
            worker._worker_main(
                channel,
                envelope["request"],
                base64.b64decode(envelope["raw_base64"]),
                envelope["truncated"],
                WorkerLimits(),
            )
        return
    if mode == "cpu":
        resource.setrlimit(resource.RLIMIT_CPU, (1, 2))
        while True:
            pass
    result = make_result(request, "invalid", "json")
    if mode == "stale_id":
        result = result.model_copy(update={"group_id": "stale-group"})
    elif mode == "stale_digest":
        result = result.model_copy(update={"request_digest": "0" * 64})
    elif mode == "incoherent":
        result = result.model_copy(update={"status": "correct"})
    else:
        raise ValueError("Unknown fault mode")
    channel.send_bytes(result.model_dump_json().encode())


if __name__ == "__main__":
    main()
