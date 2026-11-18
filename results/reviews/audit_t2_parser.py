"""Check independent, bounded development cases against the internal parser.

This audit does not establish subprocess isolation or physics-reference validity.
"""

import hashlib
import json
import random
from fractions import Fraction
from pathlib import Path

from cmt_verifier.rational import CandidateInvalid, parse_completion, parse_scalar


def generated_expression(rng: random.Random, depth: int) -> tuple[str, Fraction]:
    """Build a bounded expression tree and its value without parsing its text."""
    if not depth or rng.random() < 0.25:
        value = rng.randrange(-10, 11)
        return f"({value})", Fraction(value)
    left, a = generated_expression(rng, depth - 1)
    operator = rng.choice(["+", "-", "*", "/", "**"])
    if operator == "**":
        exponent = rng.randrange(-4, 5)
        if a == 0 and exponent <= 0:
            raise ValueError("Undefined power in generated fixture")
        expression = f"({left}**({exponent}))"
        result = a**exponent
    else:
        right, b = generated_expression(rng, depth - 1)
        if operator == "/" and b == 0:
            raise ValueError("Zero divisor in generated fixture")
        expression = f"({left}{operator}{right})"
        operations = {
            "+": lambda: a + b,
            "-": lambda: a - b,
            "*": lambda: a * b,
            "/": lambda: a / b,
        }
        result = operations[operator]()
    if max(result.numerator.bit_length(), result.denominator.bit_length()) > 256:
        raise ValueError("Generated value exceeds declared bounds")
    return expression, result


def main() -> None:
    root = Path(__file__).resolve().parents[2]
    spec_path = root / "results/reviews/t2_adversarial_cases.json"
    spec = json.loads(spec_path.read_text())
    checks = []
    expected = list(map(Fraction, spec["reference_coefficients"]))
    for case in spec["final_cases"]:
        try:
            values = parse_completion(case["raw"].encode(), case.get("truncated", False))
            matches = [value.as_fraction() for value in values] == expected
            status = "correct" if matches else "incorrect"
        except CandidateInvalid:
            status = "invalid"
        assert status == case["expected_status"], (case["id"], status)
        checks.append({"id": case["id"], "passed": True})
    for case in spec["rational_positive"]:
        assert parse_scalar(case["expression"]) == Fraction(case["expected"]), case
        checks.append({"id": case["expression"], "passed": True})
    for expression in spec["rational_invalid"]:
        try:
            parse_scalar(expression)
        except CandidateInvalid:
            pass
        else:
            raise AssertionError(expression)
        checks.append({"id": expression, "passed": True})
    rng = random.Random(8744)
    generated_passed = 0
    for _ in range(1000):
        try:
            expression, value = generated_expression(rng, 3)
        except ValueError:
            continue
        assert parse_scalar(expression) == value, (expression, value)
        generated_passed += 1
    source_paths = [
        root / "src/cmt_verifier/contracts.py",
        root / "src/cmt_verifier/rational.py",
        spec_path,
    ]
    record = {
        "schema_version": 1,
        "scope": "Independent parser cases only; subprocess/reward/physics gates not certified",
        "checks": checks,
        "passed": len(checks),
        "generated_tree_seed": 8744,
        "generated_tree_passed": generated_passed,
        "source_hashes": {
            str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in source_paths
        },
    }
    (root / "results/reviews/t2_parser_audit.json").write_text(json.dumps(record, indent=2) + "\n")
    print(f"Independent parser audit: {len(checks)} cases passed.")


if __name__ == "__main__":
    main()
