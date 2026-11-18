"""Internal candidate parser. Production calls run only in the resource worker.

The 256-bit bound applies to the reduced value of EVERY arithmetic AST node,
before any parent operation (including multiplication by zero). Addition may
use provably bounded integer scratch values of at most 513 bits to reduce a
fraction; powers/multiplication are checked before constructing large integers.
No eval, symbolic string parser, names, or arbitrary calls are used.
"""

import ast
import json
import re
from fractions import Fraction
from math import gcd
from typing import cast

from cmt_verifier.contracts import (
    MAX_BITS,
    Coefficients,
    MatrixSeries,
    OperatorTerm,
    Rational,
    Reason,
    Series,
)

RAW_BYTES = 32 * 1024
FINAL_BYTES = 4 * 1024
SCALAR_BYTES = 256
AST_NODES = 64
AST_DEPTH = 12
LITERAL_DIGITS = 12
MAX_INTEGER = (1 << MAX_BITS) - 1


class CandidateInvalid(ValueError):
    def __init__(self, reason: Reason) -> None:
        super().__init__(reason)
        self.reason = reason


def _bounded(value: Fraction) -> Fraction:
    if value.numerator.bit_length() > MAX_BITS or value.denominator.bit_length() > MAX_BITS:
        raise CandidateInvalid("bounds")
    return value


def _integer_product(left: int, right: int) -> int:
    if right and abs(left) > MAX_INTEGER // abs(right):
        raise CandidateInvalid("bounds")
    return left * right


def _multiply(left: Fraction, right: Fraction) -> Fraction:
    g1 = gcd(left.numerator, right.denominator)
    g2 = gcd(right.numerator, left.denominator)
    return Fraction(
        _integer_product(left.numerator // g1, right.numerator // g2),
        _integer_product(left.denominator // g2, right.denominator // g1),
    )


def _evaluate(node: ast.AST) -> Fraction:
    if isinstance(node, ast.Constant) and type(node.value) is int:
        return Fraction(node.value)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        value = _evaluate(node.operand)
        return -value if isinstance(node.op, ast.USub) else value
    if isinstance(node, ast.BinOp):
        left = _evaluate(node.left)
        if isinstance(node.op, ast.Pow):
            exponent_node = node.right
            sign = 1
            if isinstance(exponent_node, ast.UnaryOp) and isinstance(
                exponent_node.op, (ast.UAdd, ast.USub)
            ):
                sign = -1 if isinstance(exponent_node.op, ast.USub) else 1
                exponent_node = exponent_node.operand
            if not isinstance(exponent_node, ast.Constant) or type(exponent_node.value) is not int:
                raise CandidateInvalid("scalar_syntax")
            exponent = sign * exponent_node.value
            if not -4 <= exponent <= 4:
                raise CandidateInvalid("bounds")
            if left == 0 and exponent == 0:
                raise CandidateInvalid("undefined_power")
            if left == 0 and exponent < 0:
                raise CandidateInvalid("division_by_zero")
            if exponent < 0:
                left = Fraction(left.denominator, left.numerator)
            result = Fraction(1)
            for _ in range(abs(exponent)):
                result = _multiply(result, left)
            return result
        right = _evaluate(node.right)
        if isinstance(node.op, ast.Add):
            return _bounded(left + right)
        if isinstance(node.op, ast.Sub):
            return _bounded(left - right)
        if isinstance(node.op, ast.Mult):
            return _multiply(left, right)
        if isinstance(node.op, ast.Div):
            if right == 0:
                raise CandidateInvalid("division_by_zero")
            return _multiply(left, Fraction(right.denominator, right.numerator))
    raise CandidateInvalid("scalar_syntax")


def parse_scalar(text: str) -> Fraction:
    """Parse the fixed rational-v1 grammar; internal worker-only entry point."""
    try:
        encoded = text.encode("ascii")
    except UnicodeEncodeError as exc:
        raise CandidateInvalid("scalar_syntax") from exc
    if len(encoded) > SCALAR_BYTES:
        raise CandidateInvalid("bounds")
    text = text.strip()
    if not text or re.fullmatch(r"[0-9()+*/\- \t\r\n\f]+", text) is None:
        raise CandidateInvalid("scalar_syntax")
    if any(len(token) > LITERAL_DIGITS for token in re.findall(r"[0-9]+", text)):
        raise CandidateInvalid("bounds")
    try:
        tree = ast.parse(text, mode="eval")
    except SyntaxError as exc:
        raise CandidateInvalid("scalar_syntax") from exc
    # Operators and the Expression root count as nodes; root depth is one.
    stack: list[tuple[ast.AST, int]] = [(tree, 1)]
    count = 0
    while stack:
        node, depth = stack.pop()
        count += 1
        if count > AST_NODES or depth > AST_DEPTH:
            raise CandidateInvalid("bounds")
        stack.extend((child, depth + 1) for child in ast.iter_child_nodes(node))
    return _bounded(_evaluate(tree.body))


def _unique_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise CandidateInvalid("json")
        result[key] = value
    return result


def _reject_number(value: str) -> None:
    raise CandidateInvalid("json")


def _metadata_integer(value: str) -> int:
    if re.fullmatch(r"-?[0-4]", value) is None:
        raise CandidateInvalid("json")
    return int(value)


def _check_json_depth(text: str) -> None:
    depth = 0
    quoted = False
    escaped = False
    for char in text:
        if quoted:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                quoted = False
        elif char == '"':
            quoted = True
        elif char in "[{":
            depth += 1
            if depth > 4:
                raise CandidateInvalid("bounds")
        elif char in "]}":
            depth -= 1
            if depth < 0:
                raise CandidateInvalid("json")


def parse_completion(
    raw: bytes, truncated: bool, *, kind: str = "series", max_eta: int = 1
) -> Coefficients:
    if truncated:
        raise CandidateInvalid("truncated")
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise CandidateInvalid("encoding") from exc
    tags = list(re.finditer(r"</?final", text, flags=re.IGNORECASE))
    if len(tags) != 2 or re.search(
        r"</?(?:f|fi|fin|fina|final)\Z", text.rstrip(), flags=re.IGNORECASE
    ):
        raise CandidateInvalid("final_tags")
    start, end = (match.start() for match in tags)
    if not text.startswith("<final>", start) or not text.startswith("</final>", end):
        raise CandidateInvalid("final_tags")
    payload = text[start + len("<final>") : end]
    if len(payload.encode("utf-8")) > FINAL_BYTES:
        raise CandidateInvalid("bounds")
    _check_json_depth(payload)
    try:
        value = json.loads(
            payload,
            object_pairs_hook=_unique_object,
            parse_int=_metadata_integer if kind == "operator_polynomial" else _reject_number,
            parse_float=_reject_number,
            parse_constant=_reject_number,
        )
    except json.JSONDecodeError as exc:
        raise CandidateInvalid("json") from exc
    fields = {"kind", "terms"} if kind == "operator_polynomial" else {"kind", "coefficients"}
    if type(value) is not dict or set(value) != fields:
        raise CandidateInvalid("json")
    if value["kind"] != kind or type(value["kind"]) is not str:
        raise CandidateInvalid("json")
    if kind == "operator_polynomial":
        terms = value["terms"]
        if type(terms) is not list or len(terms) > 6:
            raise CandidateInvalid("json")
        seen: set[tuple[int, int, int]] = set()
        parsed_terms = []
        for term in terms:
            if type(term) is not dict or set(term) != {"eta_power", "p", "q", "coefficient"}:
                raise CandidateInvalid("json")
            if any(type(term[key]) is not int for key in ("eta_power", "p", "q")):
                raise CandidateInvalid("json")
            eta, p, q = term["eta_power"], term["p"], term["q"]
            if not (0 <= eta <= max_eta and 0 <= p <= 4 and 0 <= q <= 4 and p + q <= 4):
                raise CandidateInvalid("bounds")
            key = eta, p, q
            if key in seen or type(term["coefficient"]) is not str:
                raise CandidateInvalid("json")
            seen.add(key)
            coefficient = parse_scalar(term["coefficient"])
            if coefficient:
                parsed_terms.append(
                    OperatorTerm(
                        eta_power=eta,
                        p=p,
                        q=q,
                        coefficient=Rational(
                            numerator=coefficient.numerator, denominator=coefficient.denominator
                        ),
                    )
                )
        return tuple(sorted(parsed_terms, key=lambda term: term.key))
    coefficients = value["coefficients"]
    if type(coefficients) is not list or len(coefficients) != 3:
        raise CandidateInvalid("json")
    if kind == "matrix_series":
        if any(type(matrix) is not list or len(matrix) != 2 for matrix in coefficients):
            raise CandidateInvalid("json")
        if any(type(row) is not list or len(row) != 2 for matrix in coefficients for row in matrix):
            raise CandidateInvalid("json")
        if any(type(cell) is not str for matrix in coefficients for row in matrix for cell in row):
            raise CandidateInvalid("json")
        return cast(
            MatrixSeries,
            tuple(
                tuple(
                    tuple(
                        Rational(
                            numerator=(f := parse_scalar(cell)).numerator, denominator=f.denominator
                        )
                        for cell in row
                    )
                    for row in matrix
                )
                for matrix in coefficients
            ),
        )
    if kind != "series" or any(type(coefficient) is not str for coefficient in coefficients):
        raise CandidateInvalid("json")
    parsed = [parse_scalar(coefficient) for coefficient in coefficients]
    return cast(
        Series,
        tuple(
            Rational(numerator=value.numerator, denominator=value.denominator) for value in parsed
        ),
    )
