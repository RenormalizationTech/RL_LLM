"""Clean -I entrypoint. Apply resource limits before candidate-bearing decoding."""

import resource
import sys


def main() -> None:
    fd, cpu, memory = (int(value) for value in sys.argv[1:])
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    resource.setrlimit(resource.RLIMIT_AS, (memory, memory))
    resource.setrlimit(resource.RLIMIT_CPU, (cpu, cpu + 1))
    import base64
    import json
    from multiprocessing.connection import Connection

    from cmt_verifier.contracts import CompletionInput
    from cmt_verifier.format_contracts import FormatRequest
    from cmt_verifier.format_worker import MAX_ENVELOPE_BYTES, _worker_main

    raw = sys.stdin.buffer.read(MAX_ENVELOPE_BYTES + 1)
    if len(raw) > MAX_ENVELOPE_BYTES:
        raise ValueError("Oversized trusted format envelope")
    value = json.loads(raw)
    request = FormatRequest.from_json(value["request"])
    completion = CompletionInput(
        raw=base64.b64decode(value["raw_base64"], validate=True), truncated=value["truncated"]
    )
    channel = Connection(fd, readable=False, writable=True)
    _worker_main(channel, request, completion)


if __name__ == "__main__":
    main()
