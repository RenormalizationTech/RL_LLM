"""Clean standalone format-protocol faults, using only pure answer envelopes."""

import base64
import json
import os
import resource
import struct
import sys
import time
from multiprocessing.connection import Connection
from typing import Any
from unittest.mock import patch

from cmt_verifier import format_worker
from cmt_verifier.contracts import CompletionInput
from cmt_verifier.format_contracts import (
    FormatReceipt,
    FormatRequest,
    completion_digest,
    make_receipt,
)
from cmt_verifier.format_parse import parse_format_span


def main() -> None:
    mode, fd = sys.argv[1], int(sys.argv[2])
    if mode == "timeout":
        time.sleep(60)
    if mode == "cpu":
        resource.setrlimit(resource.RLIMIT_CPU, (1, 2))
        while True:
            pass
    if mode == "crash":
        os._exit(17)
    if mode == "eof":
        return
    if mode == "partial_header":
        os.write(fd, b"\x00\x00")
        return
    if mode == "partial_body":
        os.write(fd, struct.pack("!i", 100) + b"x")
        return
    if mode == "negative_frame":
        os.write(fd, struct.pack("!i", -1))
        return
    if mode == "oversized_frame":
        os.write(fd, struct.pack("!i", 4093) + b"x")
        return
    if mode == "blocked_writer":
        while True:
            os.write(fd, b"x" * 4096)
    if mode == "stalled":
        os.write(fd, struct.pack("!i", 100) + b"x")
        time.sleep(60)
    if mode == "held_descendant":
        if os.fork() == 0:
            time.sleep(60)
            os._exit(0)
        os.write(fd, b"\x00\x00")
        return
    channel = Connection(fd, readable=False, writable=True)
    envelope = json.loads(sys.stdin.buffer.read())
    request = FormatRequest.from_json(envelope["request"])
    completion = CompletionInput(
        raw=base64.b64decode(envelope["raw_base64"]), truncated=envelope["truncated"]
    )
    if mode == "internal":
        with patch.object(format_worker, "parse_format_span", side_effect=RuntimeError("injected")):
            format_worker._worker_main(channel, request, completion)
        return
    # Compute a valid span, then mutate only protocol metadata.
    span = parse_format_span(completion.raw, completion.truncated, request.answer_contract)
    receipt = make_receipt(
        request, completion, completion_digest(completion), "valid", "format_valid", span=span
    )
    if mode == "overflow_fallback":
        original = type(receipt).model_dump_json

        def serialize(self: FormatReceipt, *args: Any, **kwargs: Any) -> str:
            return "x" * 4093 if self is receipt else original(self, *args, **kwargs)

        with patch.object(type(receipt), "model_dump_json", serialize):
            format_worker._send(
                channel, request, completion, completion_digest(completion), receipt
            )
        return
    data = receipt.model_dump(mode="json")
    if mode.startswith("wrong_kind:"):
        data["kind"] = mode.split(":", 1)[1]
    elif mode in ("request_id", "problem_id", "group_id", "sample_id"):
        data[mode] = "stale"
    elif mode in ("request_digest", "answer_contract_digest", "completion_digest"):
        data[mode] = "0" * 64
    elif mode in ("validator_version", "contract_version", "grammar_version"):
        data[mode] = "future"
    elif mode == "schema_bool":
        data["schema_version"] = True
    elif mode == "schema_float":
        data["schema_version"] = 1.0
    elif mode == "kind":
        data["kind"] = "matrix_series"
    elif mode == "raw_length":
        data["completion_bytes"] += 1
    elif mode == "truncated":
        data["truncated"] = True
    elif mode == "negative_start":
        data["final_json_start"] = -1
    elif mode == "bool_start":
        data["final_json_start"] = True
    elif mode == "reversed_span":
        data["final_json_start"], data["final_json_end"] = span[1], span[0]
    elif mode == "past_end":
        data["final_json_end"] = len(completion.raw) + 1
    elif mode == "wrong_span":
        data["final_json_start"] += 1
    elif mode == "character_offsets":
        text = completion.raw.decode()
        data["final_json_start"] = text.index("{")
        data["final_json_end"] = text.rindex("}") + 1
    elif mode in ("admitted_raw_limit", "false_truncation_reason"):
        data.update(
            status="format_invalid",
            reason="raw_limit" if mode == "admitted_raw_limit" else "truncated",
            final_json_start=None,
            final_json_end=None,
        )
    elif mode == "invalid_with_span":
        data["status"] = "format_invalid"
        data["reason"] = "json"
    elif mode == "score":
        data["score"] = 1
    elif mode == "coefficients":
        data["coefficients"] = ["0", "0", "0"]
    elif mode == "payload":
        data["candidate"] = completion.raw.decode()
    elif mode in ("duplicate", "escaped_duplicate"):
        raw = json.dumps(data)
        key = "request_id" if mode == "duplicate" else "r\\u0065quest_id"
        channel.send_bytes((raw[:-1] + ',"' + key + '":"stale"}').encode())
        return
    elif mode == "trailing_frame":
        channel.send_bytes(json.dumps(data).encode())
        channel.send_bytes(b"{}")
        return
    elif mode == "bad_json":
        channel.send_bytes(b"not json")
        return
    else:
        raise ValueError("Unknown fault mode")
    channel.send_bytes(json.dumps(data).encode())


if __name__ == "__main__":
    main()
