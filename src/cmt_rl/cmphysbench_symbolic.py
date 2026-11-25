r"""Bounded formal rational equivalence for single CMPhysBench expression finals.

The grammar admits ASCII integers and finite decimals, single-letter symbols,
common LaTeX Greek names, and simple alphanumeric subscripts such as x_1 or
m_{eff}. It admits parentheses, unary signs, +, -, *, /, \cdot, \times,
\frac{a}{b} and its \dfrac and \tfrac variants, and one integer power per
factor. A bare power is a single unsigned digit. Signed powers use braces.
Numeric coefficients can use juxtaposition (2x, 2(x+1)); a division such as
1/2x needs parentheses or an explicit multiplication sign. All other products
require an operator. An optional single $...$ or \(...\) wrapper is allowed.

Symbols are independent commuting indeterminates over the rationals. Bare e
and i are ambiguous, and \pi, functions, equations, and explicit unit notation
are outside the grammar. Case-sensitive names carry no unit or type information.
A match is equality in the rational function field. It carries no claim about
pointwise equality at excluded points or the intended physical domain.
"""

import re
from dataclasses import dataclass
from functools import reduce
from math import gcd
from typing import Literal

SCORER_VERSION = "cmphysbench-formal-rational-v1"
MAX_CHARS = 1024
MAX_TOKENS = 192
MAX_DEPTH = 16
MAX_DIGITS = 12
MAX_EXPONENT = 8
MAX_SYMBOLS = 12
MAX_TERMS = 128
MAX_DEGREE = 24
MAX_COEFFICIENT_BITS = 256
MAX_WORK = 20_000

Issue = Literal["unsupported", "syntax", "ambiguous", "undefined", "bounds"]
Monomial = tuple[tuple[str, int], ...]
Polynomial = dict[Monomial, int]
# Each tuple describes a polynomial that must be nonzero in the original expression.
Exclusion = tuple[tuple[Monomial, int], ...]
ONE: Polynomial = {(): 1}
_NUMBER = re.compile(r"(?:[0-9]+(?:\.[0-9]+)?|\.[0-9]+)")
_SUBSCRIPT = re.compile(r"[A-Za-z0-9]{1,12}")
_TOKEN = re.compile(
    rf"[ \t\r\n]+|\\[A-Za-z]+|{_NUMBER.pattern}|[A-Za-z][A-Za-z0-9]*|[+*/^()_{{}}-]"
)
_GREEK = frozenset(
    r"""
    \alpha \beta \gamma \delta \epsilon \varepsilon \zeta \eta \theta \vartheta
    \iota \kappa \lambda \mu \nu \xi \rho \sigma \tau \upsilon \phi \varphi
    \chi \psi \omega \Gamma \Delta \Theta \Lambda \Xi \Sigma \Phi \Psi \Omega
""".split()
)
_FRACTIONS = frozenset({r"\frac", r"\dfrac", r"\tfrac"})
_MULTIPLY = frozenset({"*", r"\cdot", r"\times"})


@dataclass(frozen=True)
class ExpressionAudit:
    issue: Issue | None
    symbols: tuple[str, ...] = ()
    exclusions: tuple[Exclusion, ...] = ()

    @property
    def supported(self) -> bool:
        return self.issue is None


@dataclass(frozen=True)
class ExpressionScore:
    outcome: Literal["correct", "incorrect", "unresolved"]
    candidate: ExpressionAudit
    reference: ExpressionAudit
    comparison_issue: Literal["bounds"] | None = None


class _Rejected(ValueError):
    def __init__(self, issue: Issue) -> None:
        super().__init__(issue)
        self.issue = issue


@dataclass(frozen=True)
class _Ratio:
    numerator: Polynomial
    denominator: Polynomial

    def negated(self) -> "_Ratio":
        return _Ratio({term: -value for term, value in self.numerator.items()}, self.denominator)


@dataclass
class _Work:
    remaining: int

    def consume(self, count: int) -> None:
        self.remaining -= count
        if self.remaining < 0:
            raise _Rejected("bounds")


def _put(poly: Polynomial, term: Monomial, value: int) -> None:
    # Operands are already bounded, so even a product uses at most 512 scratch bits.
    if value.bit_length() > MAX_COEFFICIENT_BITS:
        raise _Rejected("bounds")
    if value:
        poly[term] = value
        if len(poly) > MAX_TERMS:
            raise _Rejected("bounds")
    else:
        poly.pop(term, None)


def _monomial_product(left: Monomial, right: Monomial) -> Monomial:
    powers = dict(left)
    for symbol, exponent in right:
        powers[symbol] = powers.get(symbol, 0) + exponent
    if sum(powers.values()) > MAX_DEGREE:
        raise _Rejected("bounds")
    return tuple(sorted(powers.items()))


def _multiply(left: Polynomial, right: Polynomial, work: _Work) -> Polynomial:
    work.consume(len(left) * len(right))
    result: Polynomial = {}
    for a, x in left.items():
        for b, y in right.items():
            term = _monomial_product(a, b)
            _put(result, term, result.get(term, 0) + x * y)
    return result


def _add(left: Polynomial, right: Polynomial, work: _Work) -> Polynomial:
    work.consume(len(left) + len(right))
    result = left.copy()
    for term, value in right.items():
        _put(result, term, result.get(term, 0) + value)
    return result


def _product(left: _Ratio, right: _Ratio, work: _Work) -> _Ratio:
    if not left.numerator or not right.numerator:
        return _Ratio({}, ONE)
    return _Ratio(
        _multiply(left.numerator, right.numerator, work),
        _multiply(left.denominator, right.denominator, work),
    )


def _sum(left: _Ratio, right: _Ratio, work: _Work) -> _Ratio:
    if left.denominator == right.denominator:
        return _Ratio(_add(left.numerator, right.numerator, work), left.denominator)
    return _Ratio(
        _add(
            _multiply(left.numerator, right.denominator, work),
            _multiply(right.numerator, left.denominator, work),
            work,
        ),
        _multiply(left.denominator, right.denominator, work),
    )


def _constant(text: str) -> _Ratio:
    whole, _, fractional = text.partition(".")
    digits = whole + fractional
    if len(digits) > MAX_DIGITS:
        raise _Rejected("bounds")
    value = int(digits)
    scale = 10 ** len(fractional)
    common = gcd(value, scale)
    return _Ratio({(): value // common} if value else {}, {(): scale // common})


def _lex(text: str) -> list[str]:
    if len(text) > MAX_CHARS:
        raise _Rejected("bounds")
    text = text.strip(" \t\r\n")
    if text.startswith("$") and text.endswith("$") and len(text) >= 2:
        text = text[1:-1]
    elif text.startswith(r"\(") and text.endswith(r"\)"):
        text = text[2:-2]
    tokens = []
    position = 0
    while position < len(text):
        match = _TOKEN.match(text, position)
        if match is None:
            raise _Rejected("unsupported")
        token = match.group()
        if token[0] not in " \t\r\n":
            tokens.append(token)
            if len(tokens) > MAX_TOKENS:
                raise _Rejected("bounds")
        position = match.end()
    return tokens


def _is_symbol(token: str) -> bool:
    return token in _GREEK or (len(token) == 1 and token.isascii() and token.isalpha())


class _Parser:
    def __init__(self, tokens: list[str]) -> None:
        self.tokens = tokens
        self.index = 0
        self.work = _Work(MAX_WORK)
        self.symbols: set[str] = set()
        self.exclusions: set[Exclusion] = set()

    def peek(self) -> str:
        return self.tokens[self.index] if self.index < len(self.tokens) else ""

    def take(self) -> str:
        token = self.peek()
        if not token:
            raise _Rejected("syntax")
        self.index += 1
        return token

    def expect(self, token: str) -> None:
        if self.take() != token:
            raise _Rejected("syntax")

    def nonzero(self, polynomial: Polynomial) -> None:
        if not polynomial:
            raise _Rejected("undefined")
        if polynomial.keys() == {()}:
            return
        terms = sorted(polynomial.items())
        common = reduce(gcd, polynomial.values(), 0)
        if terms[0][1] < 0:
            common = -common
        self.exclusions.add(tuple((term, value // common) for term, value in terms))

    def invert(self, value: _Ratio) -> _Ratio:
        self.nonzero(value.numerator)
        return _Ratio(value.denominator, value.numerator)

    def expression(self, depth: int = 0) -> _Ratio:
        if depth > MAX_DEPTH:
            raise _Rejected("bounds")
        value = self.product(depth)
        while self.peek() in {"+", "-"}:
            op = self.take()
            right = self.product(depth)
            value = _sum(value, right if op == "+" else right.negated(), self.work)
        return value

    def product(self, depth: int) -> _Ratio:
        value, numeric = self.factor(depth)
        previous_op = ""
        while True:
            op = self.peek()
            if op in _MULTIPLY or op == "/":
                self.take()
            elif numeric and (_is_symbol(op) or op == "("):
                if previous_op == "/":
                    raise _Rejected("ambiguous")
                op = "*"
            else:
                return value
            right, numeric = self.factor(depth)
            if op == "/":
                right = self.invert(right)
            value = _product(value, right, self.work)
            previous_op = op

    def factor(self, depth: int) -> tuple[_Ratio, bool]:
        negative = False
        while self.peek() in {"+", "-"}:
            negative ^= self.take() == "-"
        atom = self.peek()
        value = self.atom(depth)
        powered = self.peek() == "^"
        if powered:
            self.take()
            exponent = self.exponent()
            if exponent < 0:
                value = self.invert(value)
            elif exponent == 0:
                self.nonzero(value.numerator)
            result = _Ratio(ONE, ONE)
            for _ in range(abs(exponent)):
                result = _product(result, value, self.work)
            value = result
        return (value.negated() if negative else value), (
            not powered and _NUMBER.fullmatch(atom) is not None
        )

    def exponent(self) -> int:
        token = self.take()
        if token == "{":
            token = self.take()
            sign = -1 if token == "-" else 1
            if token in {"+", "-"}:
                token = self.take()
            if re.fullmatch(r"[0-9]+", token) is None:
                raise _Rejected("unsupported")
            self.expect("}")
            if len(token) > MAX_DIGITS or int(token) > MAX_EXPONENT:
                raise _Rejected("bounds")
            return sign * int(token)
        if re.fullmatch(r"[0-9]", token) is None:
            raise _Rejected("unsupported")
        if int(token) > MAX_EXPONENT:
            raise _Rejected("bounds")
        return int(token)

    def atom(self, depth: int) -> _Ratio:
        token = self.take()
        if _NUMBER.fullmatch(token):
            return _constant(token)
        if token == "(":
            value = self.expression(depth + 1)
            self.expect(")")
            return value
        if token in _FRACTIONS:
            self.expect("{")
            numerator = self.expression(depth + 1)
            self.expect("}")
            self.expect("{")
            denominator = self.expression(depth + 1)
            self.expect("}")
            return _product(numerator, self.invert(denominator), self.work)
        if not _is_symbol(token):
            issue: Issue = (
                "syntax" if token in {")", "}", "{", "^", "*", "/", "_"} else "unsupported"
            )
            raise _Rejected(issue)
        symbol = token
        if self.peek() == "_":
            self.take()
            subscript = self.take()
            if subscript == "{":
                subscript = self.take()
                if _SUBSCRIPT.fullmatch(subscript) is None:
                    raise _Rejected("unsupported")
                self.expect("}")
            elif len(subscript) != 1 or _SUBSCRIPT.fullmatch(subscript) is None:
                raise _Rejected("unsupported")
            symbol = f"{symbol}_{{{subscript}}}"
        elif symbol in {"e", "i"}:
            raise _Rejected("ambiguous")
        self.symbols.add(symbol)
        if len(self.symbols) > MAX_SYMBOLS:
            raise _Rejected("bounds")
        return _Ratio({((symbol, 1),): 1}, ONE)


def _analyze(text: str) -> tuple[ExpressionAudit, _Ratio | None]:
    try:
        parser = _Parser(_lex(text))
        value = parser.expression()
        trailing = parser.peek()
        if trailing:
            raise _Rejected("ambiguous" if trailing == "(" else "unsupported")
    except _Rejected as exc:
        return ExpressionAudit(exc.issue), None
    audit = ExpressionAudit(None, tuple(sorted(parser.symbols)), tuple(sorted(parser.exclusions)))
    return audit, value


def audit_expression(text: str) -> ExpressionAudit:
    """Check grammar and resource coverage for one expression without a candidate."""
    audit, _ = _analyze(text)
    return audit


def score_expression(candidate: str, reference: str) -> ExpressionScore:
    """Grade a single extracted final against a separate reference expression."""
    candidate_audit, left = _analyze(candidate)
    reference_audit, right = _analyze(reference)
    if left is None or right is None:
        return ExpressionScore("unresolved", candidate_audit, reference_audit)
    if left == right:
        return ExpressionScore("correct", candidate_audit, reference_audit)
    work = _Work(MAX_WORK)
    try:
        equal = _multiply(left.numerator, right.denominator, work) == _multiply(
            right.numerator, left.denominator, work
        )
    except _Rejected:
        return ExpressionScore("unresolved", candidate_audit, reference_audit, "bounds")
    return ExpressionScore("correct" if equal else "incorrect", candidate_audit, reference_audit)
