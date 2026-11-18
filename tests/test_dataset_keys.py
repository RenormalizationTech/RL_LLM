"""Independent equivalence/structure fixtures; every inspected key is journaled."""

from collections.abc import Callable
from fractions import Fraction
from itertools import product

from cmt_rl.dataset_keys import active_words, eligibility, inversions, leakage_group_id
from cmt_rl.dataset_protocol import InspectionInventory, Problem
from cmt_verifier.operator_contracts import OperatorProblem, WeightedWord
from cmt_verifier.p1_contracts import P1Problem, RationalComplex, exact
from cmt_verifier.perturbation import energy_reference
from cmt_verifier.schrieffer_wolff import sw_reference
from cmt_verifier.sw_contracts import SWProblem

Record = Callable[[Problem | InspectionInventory], None]


def p1(energies: tuple[int, ...], couplings: tuple[int | tuple[int, int], ...]) -> P1Problem:
    zero = RationalComplex(real=exact(0))
    matrix = [[zero for _ in energies] for _ in energies]
    for i, value in enumerate(couplings, 1):
        re, im = (value, 0) if isinstance(value, int) else value
        matrix[0][i] = RationalComplex(real=exact(re), imag=exact(im))
        matrix[i][0] = matrix[0][i].conjugate()
    return P1Problem(
        problem_id="key-test",
        dimension=len(energies),
        basis=tuple(f"b{i}" for i in range(len(energies))),
        h0_diagonal=tuple(exact(e) for e in energies),
        v=tuple(tuple(row) for row in matrix),
        target=0,
    )


def op(*terms: tuple[int | Fraction, tuple[str, ...]]) -> OperatorProblem:
    return OperatorProblem(
        problem_id="key-test",
        task="normal_order",
        input_terms=tuple(
            WeightedWord.model_validate({"coefficient": exact(c), "word": w}) for c, w in terms
        ),
    )


def sw(energies: tuple[int, ...], matrix: tuple[tuple[int, ...], ...]) -> SWProblem:
    return SWProblem(
        problem_id="key-test",
        dimension=len(energies),
        basis=tuple(f"b{i}" for i in range(len(energies))),
        h0_diagonal=tuple(exact(e) for e in energies),
        v=tuple(tuple(exact(v) for v in row) for row in matrix),
        retained=(0, 1),
    )


def test_p1_equivalences_and_nonanswer_key(record_inspection: Record) -> None:
    base = p1((0, 2, 2), ((1, 1), (1, -1)))
    versions = [base, p1((0, 2), (2,)), p1((0, 2, 7), (2, 0)), p1((0, 2, 2), ((-1, 1), (-1, -1)))]
    permutation = (2, 0, 1)
    versions.append(
        base.model_copy(
            update={
                "h0_diagonal": tuple(
                    exact(base.h0_diagonal[i].as_fraction() + 11) for i in permutation
                ),
                "v": tuple(tuple(base.v[i][j] for j in permutation) for i in permutation),
                "target": 1,
            }
        )
    )
    for value in versions:
        record_inspection(value)
    assert len({leakage_group_id(v) for v in versions}) == 1
    # Identical 0,0,-2 coefficients do not make distinct signed-gap channels equivalent.
    other = p1((0, 1), ((1, 1),))
    record_inspection(other)
    assert energy_reference(base).coefficients == energy_reference(other).coefficients
    assert leakage_group_id(base) != leakage_group_id(other)
    diag = base.model_copy(
        update={
            "v": tuple(
                tuple(
                    RationalComplex(
                        real=exact(-3 if i == j == 0 else base.v[i][j].real.as_fraction()),
                        imag=base.v[i][j].imag,
                    )
                    for j in range(3)
                )
                for i in range(3)
            )
        }
    )
    reversed_v = diag.model_copy(
        update={
            "v": tuple(
                tuple(
                    RationalComplex(
                        real=exact(-x.real.as_fraction()), imag=exact(-x.imag.as_fraction())
                    )
                    for x in row
                )
                for row in diag.v
            )
        }
    )
    for value in (diag, reversed_v):
        record_inspection(value)
    assert leakage_group_id(diag) == leakage_group_id(reversed_v)
    assert leakage_group_id(diag) != leakage_group_id(base)


def test_sw_quotients_and_equal_answer_distinction(record_inspection: Record) -> None:
    base = sw((0, 0, 2), ((1, 2, 2), (2, 3, 0), (2, 0, 5)))
    # Split the same Gram over a degenerate Q eigenspace; change ignored VQQ.
    split = sw((0, 0, 2, 2), ((1, 2, 0, 2), (2, 3, 0, 0), (0, 0, 9, 7), (2, 0, 7, -9)))
    spectator = sw((0, 0, 2, 3), ((1, 2, 2, 0), (2, 3, 0, 0), (2, 0, 0, 0), (0, 0, 0, 0)))
    permutation = (3, 1, 0, 2)
    signs = (-1, 1, -1, 1)
    transformed = split.model_copy(
        update={
            "h0_diagonal": tuple(
                exact(split.h0_diagonal[i].as_fraction() + 9) for i in permutation
            ),
            "retained": (1, 2),
            "v": tuple(
                tuple(
                    exact(
                        -signs[i] * signs[j] * split.v[permutation[i]][permutation[j]].as_fraction()
                    )
                    for j in range(4)
                )
                for i in range(4)
            ),
        }
    )
    for value in (base, split, spectator, transformed):
        record_inspection(value)
    assert len({leakage_group_id(v) for v in (base, split, spectator, transformed)}) == 1
    other = sw((0, 0, 1), ((1, 2, 1), (2, 3, 1), (1, 1, 0)))
    same = sw((0, 0, 2), ((1, 2, 1), (2, 3, 1), (1, 1, 0)))
    # Rational couplings 1+1 Gram in degenerate Q doubles numerator as well as gap.
    doubled = sw((0, 0, 2, 2), ((1, 2, 1, 1), (2, 3, 1, 1), (1, 1, 0, 0), (1, 1, 0, 0)))
    for value in (other, same, doubled):
        record_inspection(value)
    assert sw_reference(other).coefficients == sw_reference(doubled).coefficients
    assert leakage_group_id(other) != leakage_group_id(doubled)
    assert leakage_group_id(same) != leakage_group_id(doubled)
    rank2 = sw((0, 0, 2, 2), ((0, 0, 1, 0), (0, 0, 0, 1), (1, 0, 0, 0), (0, 1, 0, 0)))
    record_inspection(rank2)
    assert eligibility(rank2) == "sw_structural"
    assert eligibility(split) is None


def test_normal_scale_adjoint_and_active_structure(record_inspection: Record) -> None:
    a, d = "a", "adag"
    base = op((2, (a, a, d)), (3, (a,)))
    scaled = op((-6, (a, a, d)), (-9, (a,)))
    adjoint = op((2, (a, d, d)), (3, (d,)))
    for value in (base, scaled, adjoint):
        record_inspection(value)
    assert len({leakage_group_id(v) for v in (base, scaled, adjoint)}) == 1
    cancelled = op((1, (a, a, d, d)), (-1, (a, a, d, d)))
    zero = op()
    for value in (cancelled, zero):
        record_inspection(value)
    assert active_words(cancelled) == {}
    assert eligibility(cancelled) == "normal_ordinary"
    assert leakage_group_id(cancelled) == leakage_group_id(zero)
    high = {word for n in range(5) for word in product((a, d), repeat=n) if inversions(word) >= 3}
    assert high == {(a, a, a, d), (a, a, d, d), (a, d, a, d), (a, d, d, d)}
    classes = {min(w, tuple(d if x == a else a for x in reversed(w))) for w in high}
    assert len(classes) == 3
    for task in ("hp_plus", "hp_minus"):
        problem = OperatorProblem(problem_id="hp-key", task=task)
        record_inspection(problem)
        if task == "hp_plus":
            hp_key = leakage_group_id(problem)
        else:
            assert leakage_group_id(problem) == hp_key
