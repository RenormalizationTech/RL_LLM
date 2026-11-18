"""Finite abstract graph matching/DP and explicit proof checking, without I/O.

No catalog adapter, physics parser, role custody or live truth authority exists here.
Operation/wall bounds are in-process checks, not OS CPU/address-space isolation.
"""

import itertools
import json
import math
import re
import time
from dataclasses import dataclass, field
from typing import Any

from pydantic import ValidationError

from cmt_rl.fixture_solver_contracts import (
    CONTAINERS,
    DEPTH,
    DIGITS,
    FAMILIES,
    INPUT_BYTES,
    PROOF_BYTES,
    PROTOCOL,
    SLOTS,
    TIERS,
    Assignment,
    Candidate,
    CandidateRef,
    CheckResult,
    Counts,
    EarlyFailure,
    ExecutionEvidence,
    Family,
    FamilyProof,
    Group,
    Hall,
    Input,
    InvalidPacket,
    LimitReached,
    LocalGroup,
    LocalProof,
    Map,
    OptionRef,
    PacketRef,
    ProfileProof,
    ProofPacket,
    Quota,
    Selected,
    Slot,
    SlotEdges,
    SolveResult,
    Stop,
    Summary,
    WireRecord,
    canonical,
    domain_hash,
    is_hash,
    owned,
    packet_hash,
    sha,
    utf8,
)

COUNTER_LIMITS = (
    ("candidate_rows_validated", 8450),
    ("graph_edge_preprocessing", 76800),
    ("feasibility_calls", 77200),
    ("matching_edge_visits", 88934400),
    ("DP_transition_tests", 83928),
    ("reconstruct_option_checks", 400),
)


@dataclass(slots=True)
class _Budget:
    started: float = field(default_factory=time.monotonic)
    counters: dict[str, int] = field(default_factory=lambda: dict.fromkeys(dict(COUNTER_LIMITS), 0))
    containers: int = 0
    output_bytes: int = 0
    stage: str = "input"

    def tick(self) -> None:
        if time.monotonic() - self.started > 180:
            raise LimitReached("wall_limit", self.stage)

    def charge(self, name: str) -> None:
        self.tick()
        limit = dict(COUNTER_LIMITS)[name]
        if self.counters[name] >= limit:
            raise LimitReached("operation_limit", self.stage)
        self.counters[name] += 1

    def container(self) -> None:
        if self.containers >= CONTAINERS:
            raise LimitReached("container_limit", self.stage)
        self.containers += 1

    def evidence(self) -> ExecutionEvidence:
        return ExecutionEvidence(
            tuple(self.counters.items())
            + (("containers", self.containers), ("serialized_output_bytes", self.output_bytes)),
            max(0.0, time.monotonic() - self.started),
        )


def _unique(items: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in items:
        if key in result:
            raise InvalidPacket("Duplicate JSON key")
        result[key] = value
    return result


def _no_number(value: str) -> Any:
    raise InvalidPacket("Forbidden noninteger JSON number")


def _integer(value: str) -> int:
    if len(value.removeprefix("-")) > DIGITS:
        raise LimitReached("integer_limit", "input")
    return int(value)


def _lex(text: str, budget: _Budget) -> None:
    quoted = escaped = False
    depth = 0
    i = 0
    while i < len(text):
        if i % 4096 == 0:
            budget.tick()
        ch = text[i]
        if quoted:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                quoted = False
        elif ch == '"':
            quoted = True
        elif ch in "[{":
            depth += 1
            if depth > DEPTH:
                raise LimitReached("depth_limit", budget.stage)
            budget.container()
        elif ch in "]}":
            depth -= 1
        elif ch == "-" or ch in "0123456789":
            start = i
            while i < len(text) and text[i] not in ",]} \t\r\n:":
                i += 1
            token = text[start:i]
            if re.fullmatch(r"-?[0-9]+", token) is None:
                raise InvalidPacket("Invalid integer lexeme")
            if len(token.removeprefix("-")) > DIGITS:
                raise LimitReached("integer_limit", budget.stage)
            continue
        i += 1


def _decode(raw: bytes, budget: _Budget) -> Any:
    text = raw.decode("utf-8", "strict")
    _lex(text, budget)
    value = json.loads(
        text,
        object_pairs_hook=_unique,
        parse_int=_integer,
        parse_float=_no_number,
        parse_constant=_no_number,
    )
    # Also rejects decoded lone surrogate strings and noncanonical escaping/whitespace.
    if canonical(value) != raw:
        raise InvalidPacket("Canonical packet required")
    return value


def _record[RecordT: WireRecord](raw: bytes, cls: type[RecordT], budget: _Budget) -> RecordT:
    value = cls.model_validate(owned(_decode(raw, budget)))
    if canonical(value.wire()) != raw:
        raise InvalidPacket("Closed packet projection mismatch")
    return value


def _inner(text: str, maximum: int, budget: _Budget) -> tuple[dict[str, Any], bytes]:
    raw = utf8(text, maximum)
    value = _decode(raw, budget)
    if type(value) is not dict:
        raise InvalidPacket("Inner JSONText must be an object")
    return value, raw


def _collision(table: dict[str, bytes], key: str, raw: bytes) -> None:
    if key in table and table[key] != raw:
        raise InvalidPacket("Digest collision with unequal full payload")
    table[key] = raw


def _input(raw: bytes, expected: str, budget: _Budget) -> Input:
    if type(raw) is not bytes:
        raise InvalidPacket("Owned immutable input bytes required")
    if not 1 <= len(raw) <= INPUT_BYTES:
        if len(raw) > INPUT_BYTES:
            raise LimitReached("byte_limit", "input")
        raise InvalidPacket("Empty input")
    if not is_hash(expected) or packet_hash("input", raw) != expected:
        raise InvalidPacket("External input domain hash mismatch")
    decoded = _decode(raw, budget)
    if (
        type(decoded) is not dict
        or type(decoded.get("purpose")) is not str
        or type(decoded.get("role")) is not str
        or decoded["purpose"] != "abstract_software_graph"
        or decoded["role"] != "software"
    ):
        raise InvalidPacket("Initial abstract/software scope required")
    value = Input.model_validate(owned(decoded))
    if canonical(value.wire()) != raw:
        raise InvalidPacket("Closed input projection mismatch")
    # Scope was closed/validated above. Only now interpret embedded context or labels.
    budget.stage = "json_text"
    contexts: dict[str, tuple[bytes, bytes, bytes]] = {}
    seen_contexts: set[tuple[bytes, bytes, bytes]] = set()
    for group in value.groups:
        problem, _ = _inner(group.public_problem_json, 65536, budget)
        _, contract = _inner(group.answer_contract_json, 4096, budget)
        if type(problem.get("problem_id")) is not str or problem["problem_id"] != group.example_id:
            raise InvalidPacket("Group/example/inner problem identity mismatch")
        physical = canonical({key: item for key, item in problem.items() if key != "problem_id"})
        prompt = utf8(group.prompt, 32768, nonempty=False)
        key = sha(b"reward-public-task-v1\0" + physical)
        context = (physical, prompt, contract)
        if key in contexts and contexts[key][0] != physical:
            raise InvalidPacket("Physical hash collision")
        contexts[key] = context
        if context in seen_contexts:
            raise InvalidPacket("identity_conflict")
        seen_contexts.add(context)
        truth_keys = tuple(k for k, _ in group.truth_map)
        bytes_maps: dict[bytes, Map] = {}
        hashes: dict[str, bytes] = {}
        for candidate in group.candidates:
            budget.charge("candidate_rows_validated")
            if candidate.state != "graded":
                continue
            assert candidate.candidate_map is not None and candidate.admitted_final_json is not None
            if tuple(k for k, _ in candidate.candidate_map) != truth_keys:
                raise InvalidPacket("Candidate map does not preserve full declared domain")
            if (candidate.ticks == 4) != (candidate.candidate_map == group.truth_map):
                raise InvalidPacket("Grade4/truth map mismatch")
            raw_final = utf8(candidate.admitted_final_json, 4096, nonempty=False)
            if raw_final in bytes_maps and bytes_maps[raw_final] != candidate.candidate_map:
                raise InvalidPacket("Same admitted bytes have conflicting map labels")
            bytes_maps[raw_final] = candidate.candidate_map
            _collision(hashes, sha(raw_final), raw_final)
            map_raw = canonical(candidate.candidate_map)
            _collision(hashes, domain_hash("fixture-s2c-map-v2", candidate.candidate_map), map_raw)
        local_tiers = {
            _tier(c)
            for c in group.candidates
            if c.catalog_id == "base_control" and c.locally_eligible
        }
        active = next((t for t in TIERS[:-1] if t in local_tiers), "none")
        if group.control_tier != active:
            raise InvalidPacket("Control tier is not the highest locally available tier")
        for candidate in group.candidates:
            if candidate.catalog_id == "base_control" and candidate.active_tier_eligible != (
                candidate.locally_eligible and _tier(candidate) == active
            ):
                raise InvalidPacket("Control active flag contradicts frozen tier")
    budget.stage = "input"
    return value


def _tier(candidate: Candidate) -> str:
    if candidate.ticks in (1, 2, 3):
        return "partial"
    if candidate.ticks == 0:
        return "critical_fallback" if candidate.critical_predicates else "noncritical_zero"
    if candidate.locally_eligible:
        raise InvalidPacket("A locally eligible control must be a negative")
    return "none"


def _group_order(value: Input) -> tuple[Group, ...]:
    return tuple(
        sorted(
            value.groups,
            key=lambda g: (
                FAMILIES.index(g.family),
                domain_hash(
                    "fixture-s2c-group-rank-v2",
                    [PROTOCOL, value.plan_sha256, value.role, g.family, g.group_id, g.example_id],
                ),
                g.group_id,
                g.example_id,
            ),
        )
    )


@dataclass(frozen=True, slots=True)
class _Edge:
    row: Candidate
    rank: str
    raw: bytes
    byte_hash: str
    map_hash: str
    map_raw: bytes

    @property
    def ref(self) -> CandidateRef:
        return CandidateRef(catalog_id=self.row.catalog_id, position=self.row.position)

    @property
    def resource(self) -> str:
        return self.byte_hash if self.row.catalog_id in ("exact", "equivalent") else self.map_hash

    @property
    def sort_key(self) -> tuple[Any, ...]:
        return (
            self.rank,
            SLOTS.index(self.row.catalog_id),
            self.row.position,
            self.row.descriptor_sha256,
            self.raw,
            self.map_raw,
        )

    def witness_ref(self) -> dict[str, Any]:
        return {
            "catalog_id": self.row.catalog_id,
            "position": self.row.position,
            "descriptor_sha256": self.row.descriptor_sha256,
            "admitted_sha256": self.byte_hash,
            "map_resource_sha256": self.map_hash,
        }


def _edges(value: Input, group: Group) -> tuple[_Edge, ...]:
    result = []
    for row in group.candidates:
        if row.state != "graded":
            continue
        assert row.admitted_final_json is not None and row.candidate_map is not None
        raw = row.admitted_final_json.encode("utf-8")
        byte_hash, map_hash = sha(raw), domain_hash("fixture-s2c-map-v2", row.candidate_map)
        rank = domain_hash(
            "fixture-s2c-candidate-rank-v2",
            [
                PROTOCOL,
                value.plan_sha256,
                value.role,
                group.group_id,
                group.pool_sha256,
                row.catalog_id,
                row.position,
                row.descriptor_sha256,
                byte_hash,
                map_hash,
            ],
        )
        result.append(_Edge(row, rank, raw, byte_hash, map_hash, canonical(row.candidate_map)))
    return tuple(sorted(result, key=lambda e: e.sort_key))


def _profiles(family: Family) -> tuple[tuple[int, ...], ...]:
    return tuple(itertools.product((0, 1), repeat={"p1": 2, "sw": 3, "normal_order": 1}[family]))


def _graph(
    group: Group, edges: tuple[_Edge, ...], profile: tuple[int, ...], budget: _Budget
) -> dict[Slot, tuple[_Edge, ...]]:
    slots: list[Slot] = ["exact", "equivalent", "critical", "base_control"]
    if group.family == "p1" and profile[0]:
        slots.append("panel_p1_75")
    if group.family == "sw":
        if profile[0]:
            slots.append("panel_sw_25")
        if profile[1]:
            slots.append("panel_sw_50")
    result: dict[Slot, tuple[_Edge, ...]] = {}
    for slot in slots:
        chosen = []
        for e in edges:
            if e.row.catalog_id != slot:
                continue
            budget.charge("graph_edge_preprocessing")
            c = e.row
            if not c.locally_eligible or not c.active_tier_eligible:
                continue
            target = {
                "exact": 4,
                "equivalent": 4,
                "critical": 0,
                "panel_p1_75": 3,
                "panel_sw_25": 1,
                "panel_sw_50": 2,
            }.get(slot)
            if target is not None and c.ticks != target:
                continue
            if slot == "equivalent" and c.algebraic != bool(profile[-1]):
                continue
            if slot == "critical" and not c.critical_predicates:
                continue
            if slot == "base_control" and _tier(c) != group.control_tier:
                continue
            chosen.append(e)
        result[slot] = tuple(chosen)
    if sum(len(v) for v in result.values()) > 192:
        raise InvalidPacket("Profile edge bound")
    return result


def _maximum(
    graph: dict[Slot, tuple[_Edge, ...]],
    slots: tuple[Slot, ...],
    fixed: dict[Slot, _Edge],
    budget: _Budget,
) -> dict[Slot, _Edge]:
    used = {e.resource for slot, e in fixed.items() if slot in slots}
    matches: dict[str, tuple[Slot, _Edge]] = {}

    def augment(slot: Slot, left: set[Slot], right: set[str]) -> bool:
        if slot in left:
            return False
        left.add(slot)
        for edge in graph[slot]:
            budget.charge("matching_edge_visits")
            resource = edge.resource
            if resource in used or resource in right:
                continue
            right.add(resource)
            if resource not in matches or augment(matches[resource][0], left, right):
                matches[resource] = (slot, edge)
                return True
        return False

    for slot in slots:
        if slot not in fixed:
            augment(slot, set(), set())
    return {
        **{slot: edge for slot, edge in fixed.items() if slot in slots},
        **{slot: edge for slot, edge in matches.values()},
    }


def _match(
    graph: dict[Slot, tuple[_Edge, ...]], fixed: dict[Slot, _Edge], budget: _Budget
) -> dict[Slot, _Edge]:
    budget.charge("feasibility_calls")
    positives = tuple(s for s in graph if s in ("exact", "equivalent"))
    negatives = tuple(s for s in graph if s not in positives)
    return {
        **_maximum(graph, positives, fixed, budget),
        **_maximum(graph, negatives, fixed, budget),
    }


def _hall(
    graph: dict[Slot, tuple[_Edge, ...]], matching: dict[Slot, _Edge], budget: _Budget
) -> Hall:
    for positive in (True, False):
        slots = tuple(s for s in graph if (s in ("exact", "equivalent")) == positive)
        missing = tuple(s for s in slots if s not in matching)
        if not missing:
            continue
        owner = {e.resource: slot for slot, e in matching.items() if slot in slots}
        left, right = set(missing), set()
        todo = list(missing)
        while todo:
            slot = todo.pop(0)
            for edge in graph[slot]:
                budget.charge("matching_edge_visits")
                resource = edge.resource
                right.add(resource)
                if resource in owner and owner[resource] not in left:
                    left.add(owner[resource])
                    todo.append(owner[resource])
        return Hall(
            resource_kind="positive_bytes" if positive else "negative_maps",
            slots=tuple(s for s in slots if s in left),
            neighbor_sha256=tuple(sorted(right)),
        )
    raise InvalidPacket("Hall requested for complete matching")


def _assignments(
    graph: dict[Slot, tuple[_Edge, ...]], matching: dict[Slot, _Edge]
) -> tuple[Assignment, ...]:
    return tuple(Assignment(slot=s, candidate_ref=matching[s].ref) for s in graph if s in matching)


def _canonical_matching(
    graph: dict[Slot, tuple[_Edge, ...]], budget: _Budget, initial: dict[Slot, _Edge]
) -> dict[Slot, _Edge]:
    if len(initial) != len(graph):
        raise InvalidPacket("Canonical witness requires feasibility")
    fixed: dict[Slot, _Edge] = {}
    for slot in graph:
        for edge in graph[slot]:
            # The candidate attempt itself is an adjacency item inspection.
            budget.charge("matching_edge_visits")
            if any(
                e.resource == edge.resource
                and (s in ("exact", "equivalent")) == (slot in ("exact", "equivalent"))
                for s, e in fixed.items()
            ):
                continue
            attempt = fixed | {slot: edge}
            if len(_match(graph, attempt, budget)) == len(graph):
                fixed = attempt
                break
        else:
            raise InvalidPacket("Feasible prefix has no canonical completion")
    return fixed


def _local(
    value: Input, input_hash: str, ordered: tuple[Group, ...], budget: _Budget
) -> tuple[LocalProof, dict[str, tuple[_Edge, ...]]]:
    groups = []
    all_edges: dict[str, tuple[_Edge, ...]] = {}
    budget.stage = "local_matching"
    for group in ordered:
        edges = _edges(value, group)
        all_edges[group.group_id] = edges
        proofs = []
        for profile in _profiles(group.family):
            graph = _graph(group, edges, profile, budget)
            matching = _match(graph, {}, budget)
            feasible = len(matching) == len(graph)
            if feasible:
                matching = _canonical_matching(graph, budget, matching)
            assignments = _assignments(graph, matching)
            proofs.append(
                ProfileProof(
                    profile=profile,
                    state="feasible" if feasible else "infeasible",
                    slot_candidates=tuple(
                        SlotEdges(slot=s, candidate_refs=tuple(e.ref for e in es))
                        for s, es in graph.items()
                    ),
                    matching=assignments,
                    chosen_rows=assignments if feasible else (),
                    hall=None if feasible else _hall(graph, matching, budget),
                )
            )
        groups.append(LocalGroup(group_id=group.group_id, profiles=tuple(proofs)))
    return LocalProof(
        schema_version=1, protocol=PROTOCOL, input_sha256=input_hash, groups=tuple(groups)
    ), all_edges


@dataclass(frozen=True, slots=True)
class _Option:
    ref: OptionRef
    witness: tuple[Assignment, ...]
    tie: tuple[tuple[Any, ...], ...]


def _options(
    value: Input, group: Group, local: LocalGroup, edges: tuple[_Edge, ...]
) -> tuple[_Option, ...]:
    indexed = {(e.row.catalog_id, e.row.position): e for e in edges}
    options = []
    for profile in local.profiles:
        if profile.state != "feasible":
            continue
        chosen = tuple(indexed[(a.slot, a.candidate_ref.position)] for a in profile.chosen_rows)
        rank = domain_hash(
            "fixture-s2c-option-rank-v2",
            [
                PROTOCOL,
                value.plan_sha256,
                value.role,
                group.group_id,
                group.family,
                profile.profile,
                [e.witness_ref() for e in chosen],
            ],
        )
        options.append(
            _Option(
                OptionRef(
                    group_id=group.group_id, profile=profile.profile, option_rank_sha256=rank
                ),
                profile.chosen_rows,
                tuple(e.sort_key for e in chosen),
            )
        )
    return tuple(sorted(options, key=lambda o: (o.ref.option_rank_sha256, o.ref.profile, o.tie)))


def _shape(family: Family) -> tuple[int, ...]:
    return {"p1": (11, 6), "sw": (6, 6, 6), "normal_order": (6,)}[family]


def _states(family: Family) -> tuple[tuple[int, ...], ...]:
    return tuple(itertools.product(*(range(n) for n in _shape(family))))


def _target(quota: Quota) -> tuple[int, ...]:
    return (
        (quota.panel_p1_75,)
        if quota.family == "p1"
        else (quota.panel_sw_25, quota.panel_sw_50)
        if quota.family == "sw"
        else ()
    )


def _advance(
    state: tuple[int, ...], profile: tuple[int, ...], quota: Quota
) -> tuple[int, ...] | None:
    panels = tuple(a + b for a, b in zip(state[:-1], profile[:-1], strict=True))
    if any(a > b for a, b in zip(panels, _target(quota), strict=True)):
        return None
    return panels + (min(5, state[-1] + profile[-1]),)


def _layer(previous: bytes, options: tuple[_Option, ...], quota: Quota, budget: _Budget) -> bytes:
    states = _states(quota.family)
    indexes = {state: i for i, state in enumerate(states)}
    result = bytearray(len(states))
    for i, state in enumerate(states):
        for option in options:
            budget.charge("DP_transition_tests")
            if not previous[i]:
                continue
            advanced = _advance(state, option.ref.profile, quota)
            if advanced is not None:
                result[indexes[advanced]] = 1
    return bytes(result)


def _terminal(layer: bytes, quota: Quota) -> bool:
    return any(
        layer[i] and state[:-1] == _target(quota) and state[-1] >= quota.algebraic_minimum
        for i, state in enumerate(_states(quota.family))
    )


def _completes(
    prefix: tuple[int, ...], profile: tuple[int, ...], suffix: bytes, quota: Quota
) -> bool:
    advanced = _advance(prefix, profile, quota)
    if advanced is None:
        return False
    remaining = tuple(t - p for t, p in zip(_target(quota), advanced[:-1], strict=True))
    return any(
        suffix[i]
        and state[:-1] == remaining
        and min(5, advanced[-1] + state[-1]) >= quota.algebraic_minimum
        for i, state in enumerate(_states(quota.family))
    )


def _choose(
    options: tuple[tuple[_Option, ...], ...],
    suffix: tuple[bytes, ...],
    quota: Quota,
    budget: _Budget,
) -> tuple[_Option, ...]:
    budget.stage = "reconstruct"
    prefix = (0,) * len(_shape(quota.family))
    chosen = []
    for i, choices in enumerate(options):
        for option in choices:
            budget.charge("reconstruct_option_checks")
            if _completes(prefix, option.ref.profile, suffix[i + 1], quota):
                chosen.append(option)
                advanced = _advance(prefix, option.ref.profile, quota)
                assert advanced is not None
                prefix = advanced
                break
        else:
            raise InvalidPacket("Reachable terminal has no suffix witness")
    return tuple(chosen)


def _family(
    value: Input,
    input_hash: str,
    local_hash: str,
    quota: Quota,
    ordered: tuple[Group, ...],
    local: LocalProof,
    edges: dict[str, tuple[_Edge, ...]],
    budget: _Budget,
) -> tuple[FamilyProof, tuple[_Option, ...]]:
    budget.stage = "family_dp"
    groups = tuple(g for g in ordered if g.family == quota.family)
    by_id = {g.group_id: g for g in local.groups}
    options = tuple(_options(value, g, by_id[g.group_id], edges[g.group_id]) for g in groups)
    zero = bytes([1]) + bytes(math.prod(_shape(quota.family)) - 1)
    forward = [zero]
    for choices in options:
        forward.append(_layer(forward[-1], choices, quota, budget))
    suffix = [zero] * (len(groups) + 1)
    for i in reversed(range(len(groups))):
        suffix[i] = _layer(suffix[i + 1], options[i], quota, budget)
    feasible = _terminal(forward[-1], quota)
    chosen = _choose(options, tuple(suffix), quota, budget) if feasible else ()
    proof = FamilyProof(
        schema_version=1,
        protocol=PROTOCOL,
        input_sha256=input_hash,
        local_proof_sha256=local_hash,
        family=quota.family,
        group_order=tuple(g.group_id for g in groups),
        quota=quota,
        state_shape=_shape(quota.family),
        forward_layers=tuple(v.hex() for v in forward),
        suffix_layers=tuple(v.hex() for v in suffix),
        state="feasible" if feasible else "infeasible",
        chosen_options=tuple(o.ref for o in chosen),
        actual_algebraic_count=sum(o.ref.profile[-1] for o in chosen) if feasible else None,
    )
    return proof, chosen


def _serialize(record: WireRecord, kind: str, budget: _Budget) -> ProofPacket:
    """Streaming count before allocating final bytes or publishing a packet."""
    budget.stage = "proof_serialization"
    chunks = []
    size = 0
    encoder = json.JSONEncoder(
        sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    )
    for text in encoder.iterencode(record.wire()):
        budget.tick()
        chunk = text.encode("utf-8", "strict")
        if size + len(chunk) > PROOF_BYTES or budget.output_bytes + size + len(chunk) > PROOF_BYTES:
            raise LimitReached("byte_limit", "proof_serialization")
        chunks.append(chunk)
        size += len(chunk)
    raw = b"".join(chunks)
    budget.output_bytes += size
    return ProofPacket(kind, raw, PacketRef(kind, size, packet_hash(kind, raw)))


def _summary(
    value: Input,
    input_hash: str,
    local_hash: str | None,
    families: tuple[FamilyProof, ...],
    refs: tuple[PacketRef, ...],
    chosen: tuple[_Option, ...],
    state: str,
    stop: Stop | None,
) -> Summary:
    selected = (
        tuple(
            Selected(group_id=o.ref.group_id, slot=a.slot, candidate_ref=a.candidate_ref)
            for o in chosen
            for a in o.witness
        )
        if state == "software_graph_feasible"
        else ()
    )
    counts = None
    if state == "software_graph_feasible":
        panel_count = sum(s.slot.startswith("panel_") for s in selected)
        counts = Counts.model_validate(
            dict(
                groups=len(value.groups),
                base_cases=4 * len(value.groups),
                panel_cases=panel_count,
                unique_cases=len(selected),
                algebraic_by_family=tuple(
                    dict(family=f.family, count=f.actual_algebraic_count) for f in families
                ),
                control_tiers=tuple(
                    dict(tier=t, count=sum(g.control_tier == t for g in value.groups))
                    for t in TIERS
                ),
            )
        )
    return Summary.model_validate(
        dict(
            schema_version=1,
            protocol=PROTOCOL,
            input_sha256=input_hash,
            local_proof_sha256=local_hash,
            family_proofs=tuple(
                dict(family=f.family, family_proof_sha256=ref.sha256)
                for f, ref in zip(families, refs, strict=True)
            ),
            state=state,
            selected_refs=selected,
            counts=counts,
            stop=stop,
        )
    )


def _failure(expected: object, reason: str, stage: str, budget: _Budget) -> EarlyFailure:
    # Pre-input/parse metadata is separate from semantic proof packets, never a fake Input identity.
    return EarlyFailure.model_validate(
        dict(
            state="allocation_unavailable"
            if reason.endswith("_limit")
            else "input_integrity_error",
            stage=stage
            if stage in ("input", "json_text", "proof_parse", "proof_serialization")
            else "input",
            reason=reason,
            expected_input_sha256=expected if is_hash(expected) else None,
        )
    )


def solve_abstract(raw_input: bytes, expected_input_sha256: str) -> SolveResult:
    """Owned raw/hash entrypoint. No parsed graph or caller scope bypass exists."""
    budget = _Budget()
    value: Input | None = None
    packets: list[ProofPacket] = []
    families: list[FamilyProof] = []
    family_refs: list[PacketRef] = []
    chosen: list[_Option] = []
    local_hash: str | None = None
    try:
        value = _input(raw_input, expected_input_sha256, budget)
        ordered = _group_order(value)
        local, edges = _local(value, expected_input_sha256, ordered, budget)
        packet = _serialize(local, "local", budget)
        packets.append(packet)
        local_hash = packet.ref.sha256
        state = "software_graph_feasible"
        stop = None
        for quota in value.quotas:
            proof, options = _family(
                value, expected_input_sha256, local_hash, quota, ordered, local, edges, budget
            )
            packet = _serialize(proof, "family", budget)
            packets.append(packet)
            families.append(proof)
            family_refs.append(packet.ref)
            if proof.state == "infeasible":
                state = "quota_infeasible"
                stop = Stop(
                    stage="family_dp",
                    reason="terminal_unreachable",
                    family=quota.family,
                    group_id=None,
                )
                break
            chosen.extend(options)
        summary = _summary(
            value,
            expected_input_sha256,
            local_hash,
            tuple(families),
            tuple(family_refs),
            tuple(chosen),
            state,
            stop,
        )
        packets.append(_serialize(summary, "summary", budget))
        return SolveResult(state, expected_input_sha256, tuple(packets), None, budget.evidence())
    except (LimitReached, MemoryError) as exc:
        reason, stage = (
            (exc.reason, exc.stage)
            if isinstance(exc, LimitReached)
            else ("memory_limit", budget.stage)
        )
        if value is not None:
            # Retain only complete published prefix packets. No partial selected witness.
            try:
                summary = _summary(
                    value,
                    expected_input_sha256,
                    local_hash,
                    tuple(families),
                    tuple(family_refs),
                    (),
                    "allocation_unavailable",
                    Stop.model_validate(
                        dict(
                            stage=stage
                            if stage
                            in ("local_matching", "family_dp", "reconstruct", "proof_serialization")
                            else "input",
                            reason=reason,
                            family=None,
                            group_id=None,
                        )
                    ),
                )
                packets.append(_serialize(summary, "summary", budget))
                return SolveResult(
                    "allocation_unavailable",
                    expected_input_sha256,
                    tuple(packets),
                    None,
                    budget.evidence(),
                )
            except (LimitReached, MemoryError) as secondary:
                reason, stage = (
                    (secondary.reason, secondary.stage)
                    if isinstance(secondary, LimitReached)
                    else ("memory_limit", "proof_serialization")
                )
                # No spare output bytes/time: return separate bounded early failure,
                # not success with a truncated/partially serialized proof inventory.
                pass
        failure = _failure(expected_input_sha256, reason, stage, budget)
        return SolveResult(failure.state, None, (), failure, budget.evidence())
    except (
        InvalidPacket,
        ValidationError,
        ValueError,
        TypeError,
        UnicodeError,
        RecursionError,
        OverflowError,
    ) as exc:
        reason = "identity_conflict" if str(exc) == "identity_conflict" else "invalid_input"
        failure = _failure(expected_input_sha256, reason, budget.stage, budget)
        return SolveResult(failure.state, None, (), failure, budget.evidence())


def _check_local(
    value: Input, proof: LocalProof, ordered: tuple[Group, ...], budget: _Budget
) -> dict[str, tuple[_Edge, ...]]:
    """Verify every graph, maximum cardinality, Hall witness and canonical prefix.

    Shared low-level matcher checks residual feasibility; this checker does not
    claim algorithmic independence and never calls solve_abstract/_local.
    """
    budget.stage = "local_matching"
    if tuple(g.group_id for g in proof.groups) != tuple(g.group_id for g in ordered):
        raise InvalidPacket("Local group order/completeness")
    all_edges = {}
    for group, local in zip(ordered, proof.groups, strict=True):
        if tuple(p.profile for p in local.profiles) != _profiles(group.family):
            raise InvalidPacket("Missing/reordered local profiles")
        edges = _edges(value, group)
        all_edges[group.group_id] = edges
        for p in local.profiles:
            graph = _graph(group, edges, p.profile, budget)
            expected_edges = tuple(
                SlotEdges(slot=s, candidate_refs=tuple(e.ref for e in es))
                for s, es in graph.items()
            )
            if p.slot_candidates != expected_edges:
                raise InvalidPacket("Graph edge omission/order/identity")
            maximum = _match(graph, {}, budget)
            feasible = len(maximum) == len(graph)
            if feasible:
                if p.state != "feasible" or p.hall is not None or p.chosen_rows != p.matching:
                    raise InvalidPacket("Feasible local proof disposition")
                # Verify injective actual candidate witness before canonical minimality.
                if tuple(a.slot for a in p.matching) != tuple(graph):
                    raise InvalidPacket("Incomplete witness slots")
                used: tuple[set[str], set[str]] = (set(), set())
                for assignment in p.matching:
                    candidates = []
                    for e in graph[assignment.slot]:
                        budget.charge("matching_edge_visits")
                        if e.ref == assignment.candidate_ref:
                            candidates.append(e)
                    if len(candidates) != 1:
                        raise InvalidPacket("Witness edge not in complete graph")
                    edge = candidates[0]
                    side = 0 if assignment.slot in ("exact", "equivalent") else 1
                    if edge.resource in used[side]:
                        raise InvalidPacket("Noninjective witness")
                    used[side].add(edge.resource)
                canonical_match = _canonical_matching(graph, budget, maximum)
                if p.matching != _assignments(graph, canonical_match):
                    raise InvalidPacket("Witness is not prefix-minimal")
            else:
                if (
                    p.state != "infeasible"
                    or p.chosen_rows
                    or p.matching != _assignments(graph, maximum)
                    or p.hall is None
                ):
                    raise InvalidPacket("Infeasible proof maximum-matching disposition")
                hall = p.hall
                expected_hall = _hall(graph, maximum, budget)
                neighbor_set = set()
                for slot in hall.slots:
                    for edge in graph[slot]:
                        budget.charge("matching_edge_visits")
                        neighbor_set.add(edge.resource)
                neighbors = sorted(neighbor_set)
                if (
                    hall != expected_hall
                    or hall.neighbor_sha256 != tuple(neighbors)
                    or len(neighbors) >= len(hall.slots)
                ):
                    raise InvalidPacket("Hall proof lacks exact neighbor deficit")
    return all_edges


def _layer_bytes(text: str, width: int) -> bytes:
    if len(text) != width * 2 or re.fullmatch(r"[0-9a-f]+", text) is None:
        raise InvalidPacket("Fixed canonical frontier byte encoding required")
    raw = bytes.fromhex(text)
    if any(b not in (0, 1) for b in raw):
        raise InvalidPacket("Frontier contains nonboolean state")
    return raw


def _check_family(
    value: Input,
    input_hash: str,
    local_hash: str,
    quota: Quota,
    proof: FamilyProof,
    ordered: tuple[Group, ...],
    local: LocalProof,
    edges: dict[str, tuple[_Edge, ...]],
    budget: _Budget,
) -> tuple[_Option, ...]:
    """Check full recurrence layer by layer, then exact-suffix canonical reconstruction."""
    budget.stage = "family_dp"
    groups = tuple(g for g in ordered if g.family == quota.family)
    if (
        proof.family != quota.family
        or proof.quota != quota
        or proof.input_sha256 != input_hash
        or proof.local_proof_sha256 != local_hash
        or proof.state_shape != _shape(quota.family)
        or proof.group_order != tuple(g.group_id for g in groups)
    ):
        raise InvalidPacket("Family input/local/quota/order/shape binding")
    by_id = {g.group_id: g for g in local.groups}
    choices = tuple(_options(value, g, by_id[g.group_id], edges[g.group_id]) for g in groups)
    width = math.prod(proof.state_shape)
    forward = tuple(_layer_bytes(x, width) for x in proof.forward_layers)
    suffix = tuple(_layer_bytes(x, width) for x in proof.suffix_layers)
    zero = bytes([1]) + bytes(width - 1)
    if (
        len(forward) != len(groups) + 1
        or len(suffix) != len(groups) + 1
        or forward[0] != zero
        or suffix[-1] != zero
    ):
        raise InvalidPacket("Complete forward/suffix base layers required")
    for i, options in enumerate(choices):
        if _layer(forward[i], options, quota, budget) != forward[i + 1]:
            raise InvalidPacket("Forward recurrence failure")
    for i in reversed(range(len(groups))):
        if _layer(suffix[i + 1], choices[i], quota, budget) != suffix[i]:
            raise InvalidPacket("Suffix recurrence failure")
    feasible = _terminal(forward[-1], quota)
    if (proof.state == "feasible") != feasible:
        raise InvalidPacket("False feasible/infeasible terminal claim")
    if not feasible:
        if proof.chosen_options or proof.actual_algebraic_count is not None:
            raise InvalidPacket("Infeasible family cannot select")
        return ()
    selected = _choose(choices, suffix, quota, budget)
    if proof.chosen_options != tuple(
        o.ref for o in selected
    ) or proof.actual_algebraic_count != sum(o.ref.profile[-1] for o in selected):
        raise InvalidPacket("Noncanonical options/incorrect unsaturated algebraic count")
    return selected


def _own_proofs(
    raw_packets: tuple[bytes, ...], refs: tuple[PacketRef, ...], budget: _Budget
) -> tuple[tuple[bytes, ...], tuple[PacketRef, ...]]:
    budget.stage = "proof_parse"
    if (
        type(raw_packets) is not tuple
        or type(refs) is not tuple
        or not 1 <= len(raw_packets) <= 5
        or len(raw_packets) != len(refs)
    ):
        raise InvalidPacket("Immutable bounded proof/ref inventory required")
    if any(type(raw) is not bytes for raw in raw_packets):
        raise InvalidPacket("Owned immutable proof bytes required")
    if (
        any(not raw or len(raw) > PROOF_BYTES for raw in raw_packets)
        or sum(len(raw) for raw in raw_packets) > PROOF_BYTES
    ):
        raise LimitReached("byte_limit", "proof_parse")
    copies = []
    for raw, ref in zip(raw_packets, refs, strict=True):
        if (
            type(ref) is not PacketRef
            or type(ref.kind) is not str
            or ref.kind not in ("local", "family", "summary")
            or type(ref.bytes) is not int
            or ref.bytes != len(raw)
            or not is_hash(ref.sha256)
            or packet_hash(ref.kind, raw) != ref.sha256
        ):
            raise InvalidPacket("External proof ref identity mismatch")
        copies.append(PacketRef(ref.kind, ref.bytes, ref.sha256))
    return tuple(raw for raw in raw_packets), tuple(copies)


def _proof_inputs(
    raw_packets: tuple[bytes, ...], expected_refs: tuple[PacketRef, ...], budget: _Budget
) -> tuple[WireRecord, ...]:
    budget.stage = "proof_parse"
    if (
        type(raw_packets) is not tuple
        or type(expected_refs) is not tuple
        or not 1 <= len(raw_packets) <= 5
        or len(raw_packets) != len(expected_refs)
    ):
        raise InvalidPacket("Exact immutable proof/ref packet inventory required")
    if any(type(raw) is not bytes for raw in raw_packets):
        raise InvalidPacket("Immutable proof bytes required")
    if sum(len(raw) for raw in raw_packets) > PROOF_BYTES:
        raise LimitReached("byte_limit", "proof_parse")
    result: list[WireRecord] = []
    for raw, ref in zip(raw_packets, expected_refs, strict=True):
        if not 1 <= len(raw) <= PROOF_BYTES:
            raise LimitReached("byte_limit", "proof_parse")
        if (
            type(ref) is not PacketRef
            or type(ref.kind) is not str
            or ref.kind not in ("local", "family", "summary")
            or type(ref.bytes) is not int
            or ref.bytes != len(raw)
            or not is_hash(ref.sha256)
            or packet_hash(ref.kind, raw) != ref.sha256
        ):
            raise InvalidPacket("Externally pinned proof identity mismatch")
        if ref.kind == "local":
            cls: type[WireRecord] = LocalProof
        elif ref.kind == "family":
            cls = FamilyProof
        else:
            cls = Summary
        result.append(_record(raw, cls, budget))
    if len(result) == 1 and isinstance(result[0], Summary):
        return tuple(result)
    if (
        not isinstance(result[0], LocalProof)
        or not isinstance(result[-1], Summary)
        or any(not isinstance(p, FamilyProof) for p in result[1:-1])
    ):
        raise InvalidPacket("Proof packet kind/order")
    return tuple(result)


def check_abstract(
    raw_input: bytes,
    expected_input_sha256: str,
    raw_packets: tuple[bytes, ...],
    expected_refs: tuple[PacketRef, ...],
) -> CheckResult:
    """Fresh bounded mathematical verification; no solve-and-selfhash shortcut.

    Requires immutable raw packets AND externally expected domain refs. Unavailable
    metadata establishes no feasible/infeasible certificate or operational cause.
    """
    budget = _Budget()
    verified_input_sha256: str | None = None
    try:
        # Cheap immutable input bound/hash before any decode or proof copying.
        if type(raw_input) is not bytes:
            raise InvalidPacket("Owned immutable input bytes required")
        if len(raw_input) > INPUT_BYTES:
            raise LimitReached("byte_limit", "input")
        if (
            not raw_input
            or not is_hash(expected_input_sha256)
            or packet_hash("input", raw_input) != expected_input_sha256
        ):
            raise InvalidPacket("External input identity mismatch")
        raw_packets, expected_refs = _own_proofs(raw_packets, expected_refs, budget)
        budget.stage = "input"
        value = _input(raw_input, expected_input_sha256, budget)
        verified_input_sha256 = expected_input_sha256
        proofs = _proof_inputs(raw_packets, expected_refs, budget)
        if len(proofs) == 1:
            only = proofs[0]
            if (
                not isinstance(only, Summary)
                or only.input_sha256 != expected_input_sha256
                or only.state != "allocation_unavailable"
                or only.local_proof_sha256 is not None
                or only.family_proofs
                or only.stop is None
                or only.stop.reason
                not in (
                    "operation_limit",
                    "wall_limit",
                    "memory_limit",
                    "byte_limit",
                    "incomplete_pool",
                )
            ):
                raise InvalidPacket("Summary-only packet cannot prove allocation")
            return CheckResult(
                "allocation_unavailable",
                expected_input_sha256,
                tuple(expected_refs),
                None,
                budget.evidence(),
            )
        local, summary = proofs[0], proofs[-1]
        assert isinstance(local, LocalProof) and isinstance(summary, Summary)
        if (
            local.input_sha256 != expected_input_sha256
            or summary.input_sha256 != expected_input_sha256
        ):
            raise InvalidPacket("Proof input binding")
        local_hash = expected_refs[0].sha256
        if summary.local_proof_sha256 != local_hash:
            raise InvalidPacket("Summary local binding")
        ordered = _group_order(value)
        edges = _check_local(value, local, ordered, budget)
        families = tuple(p for p in proofs[1:-1] if isinstance(p, FamilyProof))
        if len(families) > len(value.quotas) or len(summary.family_proofs) != len(families):
            raise InvalidPacket("Summary family prefix length")
        chosen: list[_Option] = []
        first_infeasible: FamilyProof | None = None
        for i, family in enumerate(families):
            quota = value.quotas[i]
            ref = expected_refs[i + 1]
            if (
                summary.family_proofs[i].family != quota.family
                or summary.family_proofs[i].family_proof_sha256 != ref.sha256
            ):
                raise InvalidPacket("Summary family proof binding")
            options = _check_family(
                value,
                expected_input_sha256,
                local_hash,
                quota,
                family,
                ordered,
                local,
                edges,
                budget,
            )
            if family.state == "infeasible":
                if first_infeasible is not None or i != len(families) - 1:
                    raise InvalidPacket("Family proofs after terminal infeasibility")
                first_infeasible = family
            chosen.extend(options)
        if summary.state == "allocation_unavailable":
            # This is bounded failure metadata only. It does not prove either
            # mathematical infeasibility or the claimed external runtime cause.
            if summary.stop is None or summary.stop.reason not in (
                "operation_limit",
                "wall_limit",
                "memory_limit",
                "byte_limit",
                "incomplete_pool",
            ):
                raise InvalidPacket("Unavailable metadata lacks operational disposition")
            return CheckResult(
                "allocation_unavailable",
                expected_input_sha256,
                tuple(expected_refs),
                None,
                budget.evidence(),
            )
        state = "quota_infeasible" if first_infeasible else "software_graph_feasible"
        if not first_infeasible and len(families) != len(value.quotas):
            raise InvalidPacket("Complete successful family evidence required")
        stop = (
            None
            if first_infeasible is None
            else Stop(
                stage="family_dp",
                reason="terminal_unreachable",
                family=first_infeasible.family,
                group_id=None,
            )
        )
        expected = _summary(
            value,
            expected_input_sha256,
            local_hash,
            families,
            tuple(expected_refs[1:-1]),
            tuple(chosen),
            state,
            stop,
        )
        if summary != expected:
            raise InvalidPacket("Summary state/selection/counts/stop not proved")
        return CheckResult(
            state, expected_input_sha256, tuple(expected_refs), None, budget.evidence()
        )
    except (LimitReached, MemoryError) as exc:
        reason, stage = (
            (exc.reason, exc.stage)
            if isinstance(exc, LimitReached)
            else ("memory_limit", budget.stage)
        )
        if reason == "operation_limit":
            # Operation exhaustion is a checker runtime observation. EarlyFailure
            # is the frozen pre-input/parse schema and cannot express this cause.
            # Publish neither a summary nor any accepted proof references.
            stop = Stop.model_validate(
                dict(
                    stage=stage
                    if stage in (
                        "local_matching", "family_dp", "reconstruct", "proof_serialization"
                    )
                    else "input",
                    reason="operation_limit",
                    family=None,
                    group_id=None,
                )
            )
            return CheckResult(
                "allocation_unavailable", verified_input_sha256, (), None,
                budget.evidence(), stop,
            )
        failure = _failure(expected_input_sha256, reason, stage, budget)
    except (
        InvalidPacket,
        ValidationError,
        ValueError,
        TypeError,
        UnicodeError,
        RecursionError,
        OverflowError,
    ) as exc:
        failure = _failure(
            expected_input_sha256,
            "identity_conflict" if str(exc) == "identity_conflict" else "invalid_input",
            "proof_parse" if budget.stage != "input" else "input",
            budget,
        )
    return CheckResult(failure.state, None, (), failure, budget.evidence())
