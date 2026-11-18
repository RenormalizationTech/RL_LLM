"""Worker-only format grammar reuse; discard numerical values after validation."""

import re

from cmt_verifier.format_contracts import AnswerContract, OperatorAnswerContract
from cmt_verifier.rational import parse_completion


def parse_format_span(raw: bytes, truncated: bool, contract: AnswerContract) -> tuple[int, int]:
    # Return the JSON object byte span, excluding only outer ASCII JSON whitespace.
    # Internal whitespace, key/term order and rational spellings remain untouched.
    # The completion digest independently binds all admitted prefix/suffix/raw bytes.
    # The existing bounded parser is authoritative. No reference/oracle is involved.
    parse_completion(
        raw,
        truncated,
        kind=contract.kind,
        max_eta=contract.max_eta if isinstance(contract, OperatorAnswerContract) else 1,
    )
    tags = list(re.finditer(rb"</?final", raw, re.IGNORECASE))
    if len(tags) != 2:
        raise RuntimeError("Validated parser/tag-span inconsistency")
    start, end = tags[0].start() + len(b"<final>"), tags[1].start()
    while start < end and raw[start] in b" \t\r\n":
        start += 1
    while start < end and raw[end - 1] in b" \t\r\n":
        end -= 1
    return start, end
