"""Pure finite S2b nomination construction. No grading, truth derivation or I/O."""

import json
from dataclasses import dataclass
from fractions import Fraction
from typing import Any

from cmt_rl.fixture_catalog_contracts import (
    AddArguments,
    AlternativeArguments,
    CatalogId,
    CompleteMap,
    Construction,
    ConstructionReason,
    Coordinate,
    Descriptor,
    PartialArguments,
    RankArguments,
    RewriteArguments,
    ScaleArguments,
    SetArguments,
    Task,
    canonical,
    domain_hash,
)
from cmt_rl.fixture_catalog_spec import PROTOCOL, TABLE_VERSION, normative, plain

ExactValues = tuple[tuple[Coordinate, Fraction], ...]


def keys_for(task: Task) -> tuple[Coordinate, ...]:
    return tuple(tuple(k) for k in normative()["full_keys"][task])


def answer_kind(task: Task) -> str:
    return "series" if task == "p1" else "matrix_series" if task == "sw" else "operator_polynomial"


def pairs(values: ExactValues) -> CompleteMap:
    return tuple((k, (v.numerator, v.denominator)) for k, v in values)


def map_digest(task: Task, values: CompleteMap) -> str:
    return domain_hash("fixture-s2b-complete-map-v1", [answer_kind(task), task, values])


@dataclass(frozen=True, slots=True)
class ConstructionInput:
    """Owned complete maps only; possession conveys no software truth authority."""

    task: Task
    values: ExactValues
    source_json: bytes
    binding_sha256: str
    commuting_values: ExactValues = ()

    def __post_init__(self) -> None:
        keys = keys_for(self.task)
        if (
            type(self.values) is not tuple
            or any(
                type(k) is not tuple or any(type(i) is not int for i in k) for k, _ in self.values
            )
            or tuple(k for k, _ in self.values) != keys
            or any(
                type(v) is not Fraction
                or max(v.numerator.bit_length(), v.denominator.bit_length()) > 1024
                for _, v in self.values
            )
            or type(self.source_json) is not bytes
            or not 1 <= len(self.source_json) <= 4096
            or type(self.binding_sha256) is not str
            or len(self.binding_sha256) != 64
            or any(c not in "0123456789abcdef" for c in self.binding_sha256)
        ):
            raise ValueError("Invalid pure construction input")
        if self.task == "normal_order":
            if (
                type(self.commuting_values) is not tuple
                or any(
                    type(k) is not tuple or any(type(i) is not int for i in k)
                    for k, _ in self.commuting_values
                )
                or tuple(k for k, _ in self.commuting_values) != keys
                or any(
                    type(v) is not Fraction
                    or max(v.numerator.bit_length(), v.denominator.bit_length()) > 1024
                    for _, v in self.commuting_values
                )
            ):
                raise ValueError("Complete commuting baseline required")
        elif self.commuting_values:
            raise ValueError("Baseline only applies to normal ordering")


def descriptors(catalog_id: CatalogId) -> tuple[Descriptor, ...]:
    if catalog_id not in normative()["catalog_order"]:
        raise ValueError("Unknown catalog")
    return tuple(
        Descriptor.model_validate_json(canonical(plain(d)))
        for d in normative()["tables"][catalog_id]
    )


def ranked_pools(
    context: ConstructionInput, catalog_id: CatalogId, target: int
) -> dict[str, tuple[Coordinate, ...]]:
    truth = dict(context.values)
    keys = keys_for(context.task)
    mandatory: set[Coordinate] = set()
    essential: set[Coordinate] = set()
    secondary: set[Coordinate] = set()
    if context.task == "p1":
        mandatory.add((0, 0, 0))
        essential = {k for k in keys if k[0] == 2 and truth[k]}
        secondary = {k for k in keys if k[0] == 1 and truth[k]}
    elif context.task == "sw":
        mandatory = {k for k in keys if k[0] == 0}
        essential = {k for k in keys if k[0] == 2 and truth[k]}
        secondary = {k for k in keys if k[0] == 1 and truth[k]}
    elif context.task == "normal_order":
        baseline = dict(context.commuting_values)
        essential = {k for k in keys if truth[k] and truth[k] != baseline[k]}
        secondary = {k for k in keys if truth[k] and truth[k] == baseline[k]}
    else:
        essential = {k for k in keys if truth[k]}
    groups = {
        "nonzero_independent": {k for k in keys if truth[k]},
        "mandatory_independent": mandatory,
        "essential_independent": essential,
        "secondary_independent": secondary,
        "zero_independent": set(keys) - mandatory - essential - secondary,
    }
    return {
        name: tuple(
            sorted(
                (k for k in group if context.task != "sw" or k[1] <= k[2]),
                key=lambda k: (
                    domain_hash(
                        "fixture-s2b-key-rank-v1",
                        [
                            PROTOCOL,
                            TABLE_VERSION,
                            "software",
                            context.binding_sha256,
                            catalog_id,
                            name,
                            target,
                            k,
                        ],
                    ),
                    k,
                ),
            )
        )
        for name, group in groups.items()
    }


def _number(value: Fraction) -> str:
    return (
        str(value.numerator) if value.denominator == 1 else f"{value.numerator}/{value.denominator}"
    )


def serialize_map(
    task: Task, values: ExactValues, descriptor: Descriptor, selected: tuple[Coordinate, ...] = ()
) -> bytes:
    """Literal finite spelling profiles; never prune zeros/terms to gain admission."""
    descriptor = Descriptor.model_validate(descriptor)
    if (
        type(values) is not tuple
        or tuple(k for k, _ in values) != keys_for(task)
        or any(
            type(k) is not tuple
            or any(type(i) is not int for i in k)
            or type(v) is not Fraction
            or max(v.numerator.bit_length(), v.denominator.bit_length()) > 1024
            for k, v in values
        )
        or type(selected) is not tuple
        or len(set(selected)) != len(selected)
        or not set(selected) <= set(keys_for(task))
    ):
        raise ValueError("Bounded complete map/selector required for serialization")
    mapping = dict(values)
    selected_set = set(selected)
    if task == "sw":
        selected_set |= {(o, j, i) for o, i, j in selected}

    def scalar(key: Coordinate) -> str:
        text = _number(mapping[key])
        if key not in selected_set or descriptor.scalar_profile == "plain":
            return text
        suffix = {"plus_zero": "+0", "times_one": "*1", "divide_one": "/1"}[
            descriptor.scalar_profile
        ]
        return f"({text}){suffix}"

    if task == "p1":
        obj: dict[str, Any] = {"coefficients": [scalar(k) for k, _ in values], "kind": "series"}
    elif task == "sw":
        obj = {
            "coefficients": [
                [[scalar((o, i, j)) for j in range(2)] for i in range(2)] for o in range(3)
            ],
            "kind": "matrix_series",
        }
    else:
        terms = [
            {"coefficient": scalar(k), "eta_power": k[0], "p": k[1], "q": k[2]}
            for k, v in values
            if v
        ]
        if descriptor.operation == "reverse_terms":
            terms.reverse()
        obj = {"kind": "operator_polynomial", "terms": terms}
    profile = descriptor.json_profile
    if profile == "reverse_objects":

        def reverse(value: Any) -> Any:
            if isinstance(value, dict):
                return {k: reverse(value[k]) for k in reversed(sorted(value))}
            if isinstance(value, list):
                return [reverse(v) for v in value]
            return value

        return json.dumps(reverse(obj), ensure_ascii=False, separators=(",", ":")).encode()
    if profile in ("indent_two", "indent_tab"):
        return json.dumps(
            obj, ensure_ascii=False, sort_keys=True, indent=2 if profile == "indent_two" else "\t"
        ).encode()
    return json.dumps(
        obj,
        ensure_ascii=False,
        sort_keys=True,
        separators=(", ", ": ") if profile == "spaced" else (",", ":"),
    ).encode()


def construct(
    context: ConstructionInput, catalog_id: CatalogId, descriptor: Descriptor
) -> Construction:
    """One descriptor, one attempt, no fallback/refill or rubric calls."""
    descriptor = Descriptor.model_validate(descriptor)
    # Recheck dataclass inputs even after object.__setattr__/copy forgery.
    context = ConstructionInput(
        context.task,
        context.values,
        context.source_json,
        context.binding_sha256,
        context.commuting_values,
    )
    truth = dict(context.values)
    candidate = truth.copy()
    selected: tuple[Coordinate, ...] = ()
    keep: tuple[Coordinate, ...] = ()
    pools = ranked_pools(context, catalog_id, descriptor.admission_gate.target_ticks)
    args = descriptor.arguments

    def result(
        reason: ConstructionReason | None, *, raw: bytes | None = None, include_map: bool = False
    ) -> Construction:
        proposed = pairs(tuple(candidate.items())) if include_map else None
        return Construction(
            reason=reason,
            resolved_keys=selected,
            keep_keys=keep,
            changed_keys=tuple(k for k in truth if candidate[k] != truth[k]),
            proposed_map=proposed,
            raw=raw,
        )

    def assign(key: Coordinate, value: Fraction) -> None:
        candidate[key] = value
        if context.task == "sw":
            candidate[(key[0], key[2], key[1])] = value

    if context.task not in descriptor.supported_tasks:
        return result("task_not_supported")
    if isinstance(args, PartialArguments):
        target, index = args.target_ticks, args.index
        core, secondary = pools["essential_independent"], pools["secondary_independent"]
        m = len(core)
        if context.task == "p1" and target in (1, 2):
            return result("partial_target_not_supported")
        if not m:
            return result("no_informative_core")
        if target in (1, 2):
            k = 1 if target == 1 else m // 3 + 1
            if (target == 1 and m < 3) or not 0 < k < m:
                return result("partial_core_count")
            if index >= m:
                return result("selector_absent")
            keep = tuple(core[(index + j) % m] for j in range(k))
            selected = tuple(key for key in core if key not in keep)
        else:
            if index >= len(secondary):
                return result("selector_absent")
            keep = core
            selected = (secondary[index],)
        for key in selected:
            assign(key, truth[key] * Fraction(args.factor.n, args.factor.d))
    elif isinstance(args, ScaleArguments):
        if args.require_no_core and pools["essential_independent"]:
            return result("requires_no_core")
        selected = pools[args.pool]
        if not selected:
            return result("empty_selector")
        for key in selected:
            assign(key, truth[key] * Fraction(args.factor.n, args.factor.d))
    elif isinstance(args, RankArguments):
        pool = pools[args.pool]
        if args.rank >= len(pool):
            return result("selector_absent")
        selected = (pool[args.rank],)
        key = selected[0]
        if isinstance(args, AddArguments):
            value = truth[key] + Fraction(args.delta.n, args.delta.d)
        elif isinstance(args, SetArguments):
            value = Fraction(args.value.n, args.value.d)
        else:
            value = -truth[key]
        assign(key, value)
    elif isinstance(args, RewriteArguments):
        selected = pools[args.pool]
        if not selected:
            return result("empty_selector")
    elif descriptor.operation == "reverse_terms":
        if sum(bool(v) for v in truth.values()) < 2:
            return result("too_few_operator_terms")
    elif isinstance(args, AlternativeArguments):
        table = normative()["alternative_tables"][args.alternative_table]
        alternative = table[args.slot][context.task] if args.slot < len(table) else None
        if alternative is None:
            return result("alternative_slot_unavailable")
        algorithm = alternative["algorithm"]
        if algorithm == "commuting_baseline":
            candidate = dict(context.commuting_values)
        elif algorithm == "hp_wrong_order":
            key = tuple(alternative["key"])
            delta = alternative["delta"]
            candidate[key] += Fraction(delta["n"], delta["d"])
        elif algorithm == "sw_signed_permutation":
            perm, signs = alternative["permutation"], alternative["signs"]
            candidate = {
                (o, i, j): signs[i] * signs[j] * truth[(o, perm[i], perm[j])] for o, i, j in truth
            }
        else:
            raise ValueError("Unsupported frozen alternative")
        if candidate == truth:
            return result("alternative_equals_truth")
    if any(
        max(v.numerator.bit_length(), v.denominator.bit_length()) > 1024 for v in candidate.values()
    ):
        return result("scratch_bound")
    raw = (
        context.source_json
        if descriptor.operation == "source_exact"
        else serialize_map(context.task, tuple(candidate.items()), descriptor, selected)
    )
    if len(raw) > 8192:
        return result("raw_nomination_storage_limit", include_map=True)
    return result(None, raw=raw, include_map=True)
