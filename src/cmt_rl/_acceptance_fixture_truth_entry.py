"""Small clean reference-check child, using the existing S1 resource limits."""

import resource
import struct
import sys


def main() -> None:
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    resource.setrlimit(resource.RLIMIT_AS, (512 * 1024**2, 512 * 1024**2))
    resource.setrlimit(resource.RLIMIT_CPU, (2, 2))
    from cmt_rl.acceptance_fixture_contracts import AcceptanceReferenceInput
    from cmt_rl.acceptance_fixture_truth import REPLY_BYTES, REQUEST_BYTES, _evaluate

    raw = sys.stdin.buffer.read(REQUEST_BYTES + 1)
    if not 1 <= len(raw) <= REQUEST_BYTES:
        raise ValueError("Reference request bound")
    result = _evaluate(AcceptanceReferenceInput.model_validate_json(raw))
    payload = result.model_dump_json().encode()
    if len(payload) > REPLY_BYTES:
        raise ValueError("Reference reply bound")
    sys.stdout.buffer.write(struct.pack("!I", len(payload)) + payload)
    sys.stdout.buffer.flush()


if __name__ == "__main__":
    main()
