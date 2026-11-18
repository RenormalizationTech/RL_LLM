"""Bounded T1a static byte inspector; no filesystem, core, SQL or native authority."""

import struct
import time
from dataclasses import dataclass, field

from tools.t9_cpu_recovery.checkpoint_bytes_2048 import (
    FrozenCheckpoint2048,
    validate_checkpoint_bytes2048,
)
from tools.t9_cpu_recovery.contracts import (
    JSON_BYTES,
    ContractError,
    canonical,
    external_refs,
    file_ref,
    hash_value,
    identifier,
    integer,
    leaf_refs,
    object_ref,
    record,
    sha,
    validate_manifest,
    validate_ref,
)
from tools.t9_cpu_recovery.profile_2048 import (
    profile_context_sha256,
    profile_sha256,
    tokenizer_sha256,
)
from tools.t9_cpu_recovery.state_bytes_2048 import (
    CURSOR_FIELDS,
    FrozenState2048,
    validate_state_bytes2048,
)
from tools.t9_cpu_recovery.token_bytes_2048 import (
    ALPHABET,
    FrozenToken2048,
    validate_stats_bytes2048,
    validate_token_bytes2048,
)
from tools.t9_cpu_recovery.transaction_contracts_2048 import (
    InspectionContractError,
    StaticBindings2048,
    StaticView2048,
    canonical_record,
    owned_context,
    owned_inventory,
    projection_sha256,
    ref_tuple,
    ref_wire,
)

# Declared byte-profile claim, not installed-code or G4 proof authority.
CORE_HANDOFF_SHA256 = "8c605ee03af675da8f1e58ad3b08228ba597c96a8b214a13a09ecb6c938e7d48"


class _Integrity(Exception):
    def __init__(self, reason):
        self.reason = reason
        super().__init__(reason)


class _Exhausted(Exception):
    pass


@dataclass(slots=True)
class _Budget:
    started: float = field(default_factory=lambda: time.monotonic())
    operations: int = 0

    def tick(self, count=1):
        self.operations += count
        now = time.monotonic()
        if not self.started <= now <= self.started + 10 or self.operations > 1000000:
            raise _Exhausted

    def walk(self, value, depth=0):
        self.tick()
        if depth > 32:
            raise _Exhausted
        if type(value) is dict:
            for item in value.values():
                self.walk(item, depth + 1)
        elif type(value) is list:
            for item in value:
                self.walk(item, depth + 1)


def _assert(condition, reason):
    if not condition:
        raise _Integrity(reason)


def _stage(reason, callback, *args, **kwargs):
    try:
        return callback(*args, **kwargs)
    except ContractError as exc:
        raise _Integrity(reason) from exc


def _decode(raw, budget):
    budget.tick()
    value = _stage("NODE_SCHEMA", canonical_record, raw)
    budget.walk(value)
    return value


def _schema(value, kind, fields, budget):
    budget.tick()
    _stage("NODE_SCHEMA", record, value, "schema_version kind " + fields)
    _assert(
        type(value["schema_version"]) is int
        and value["schema_version"] == 3
        and type(value["kind"]) is str
        and value["kind"] == kind,
        "NODE_SCHEMA",
    )


def _equal(a, b, reason="ORIGINAL_BINDING"):
    if type(a) is bytes or type(b) is bytes:
        _assert(type(a) is bytes and type(b) is bytes and a == b, reason)
    else:
        _assert(canonical(a) == canonical(b), reason)


def _cursor(profile, phase, step, total):
    value = dict.fromkeys(CURSOR_FIELDS, step)
    value.update(schema_version=3, kind="t9cpu_cursor_v3", num_input_tokens_seen=total)
    events = step + int(phase == "rollout_reserved")
    value.update(
        rollout_calls=events, scripted_provider_calls=events if profile.mode == "scripted" else 0
    )
    return value


def _state(profile, phase, step, total):
    return FrozenState2048(
        "t9cpu-state-context2048-v1",
        phase,
        step,
        profile,
        canonical(_cursor(profile, phase, step, total)),
    )


def _sources(profile):
    return sha(
        b"t9cpu-source-claims2048-v1\0"
        + canonical(
            dict(
                source_sha256=dict(profile.source_pins),
                runtime_sha256=dict(profile.runtime_pins),
                core_handoff_sha256=CORE_HANDOFF_SHA256,
            )
        )
    )


def _logical_size(context, inventory):
    total = sum(
        len(v)
        for p in context.approved_public_inputs
        for v in (p.task_json_utf8, p.prompt_utf8, p.answer_contract_json_utf8)
    )
    for n in inventory.published_nodes:
        total += len(n.manifest_raw) + sum(len(raw) for _, raw in n.leaves)
    if inventory.generation_intent is not None:
        total += len(inventory.generation_intent.intent_raw)
        raw = inventory.generation_intent.pre_generation_rng_raw
        total += 0 if raw is None else len(raw)
    return total + sum(len(raw) for _, raw in inventory.partial_artifacts)


class _Inspector:
    def __init__(self, context, inventory, budget):
        self.c, self.i, self.b = context, inventory, budget
        self.nodes = {(n.kind, n.manifest_ref[2]): n for n in inventory.published_nodes}
        self.values = {}
        self.cp_cache, self.core_cache = {}, {}
        self.c = context

    def load(self, kind, ref):
        self.b.tick()
        key = kind, ref["object_id"]
        _assert(key in self.nodes, "GRAPH_MISSING")
        _equal(ref_wire(self.nodes[key].manifest_ref), ref, "GRAPH_LINK")
        return self.values[key]

    def node_for(self, kind, value):
        return self.nodes[kind, object_ref(kind, canonical(value))["object_id"]]

    def raw_leaves(self, kind, value):
        return dict(self.node_for(kind, value).leaves)

    def identities(self):
        # All manifest identities precede any known-manifest parsing.
        for node in self.i.published_nodes:
            self.b.tick()
            _assert(0 < len(node.manifest_raw) <= JSON_BYTES, "NODE_IDENTITY")
            _equal(
                object_ref(node.kind, node.manifest_raw),
                ref_wire(node.manifest_ref),
                "NODE_IDENTITY",
            )
        for key, node in self.nodes.items():
            value = _decode(node.manifest_raw, self.b)
            value = _stage("NODE_SCHEMA", validate_manifest, node.kind, value)
            self.values[key] = value
        # No actual leaf semantics until every declared actual raw identity passed.
        for key, node in self.nodes.items():
            self.b.tick()
            expected = leaf_refs(node.kind, self.values[key])
            actual = dict(node.leaves)
            _assert(set(actual) == set(expected), "LEAF_IDENTITY")
            for name, ref in expected.items():
                self.b.tick()
                _equal(file_ref(actual[name]), ref, "LEAF_IDENTITY")

    def graph(self):
        visited, visiting = set(), set()

        def visit(key, depth):
            self.b.tick()
            if depth > 32:
                raise _Exhausted
            _assert(key not in visiting, "GRAPH_LINK")
            if key in visited:
                return
            visiting.add(key)
            value = self.values[key]
            _equal(value["run_id"], self.c.run_id, "GRAPH_LINK")
            for kind, ref in external_refs(key[0], value):
                self.load(kind, ref)
                visit((kind, ref["object_id"]), depth + 1)
            visiting.remove(key)
            visited.add(key)

        for key in self.nodes:
            visit(key, 0)
        # Same parent/step or same logical original cannot have competing commits.
        commits = [v for (k, _), v in self.values.items() if k == "commit"]
        for j, left in enumerate(commits):
            for right in commits[j + 1 :]:
                self.b.tick()
                _assert(
                    left["update_id"] != right["update_id"]
                    and not (
                        left["parent_checkpoint"] == right["parent_checkpoint"]
                        or left["logical_step"] == right["logical_step"]
                    ),
                    "COMMIT_CONFLICT",
                )
        # Single immutable publication of each original stage; never choose latest.
        for kind in ("rollout_core", "prepared_update", "step_intent"):
            rows = [v for (k, _), v in self.values.items() if k == kind]
            _assert(len({v["update_id"] for v in rows}) == len(rows), "GRAPH_LINK")
        for (kind, _), value in self.values.items():
            self.links(kind, value)

    def links(self, kind, v):
        self.b.tick()
        if kind == "checkpoint" and v["produced_by"] is None:
            return
        if kind == "checkpoint":
            p = v["produced_by"]
            intent = self.load("step_intent", p["step_intent"])
            prep = self.load("prepared_update", p["prepared_update"])
            parent = self.load("checkpoint", intent["parent_checkpoint"])
            _assert(
                intent["prepared_update"] == p["prepared_update"]
                and p["reward_vector_sha256"] == intent["reward_vector"]["sha256"]
                and v["logical_step"] == intent["logical_next_step"] == prep["logical_next_step"],
                "GRAPH_LINK",
            )
            _assert(
                all(
                    v[k] == parent[k]
                    for k in ("frozen_base_tensor_sha256", "reference_tensor_sha256")
                ),
                "GRAPH_LINK",
            )
            _equal(v["files"]["config.json"], parent["files"]["config.json"], "GRAPH_LINK")
            return
        parent = self.load("checkpoint", v["parent_checkpoint"])
        step = parent["logical_step"] + 1
        _assert(step <= 3 and v["update_id"] == self.c.run_id + ".u" + str(step), "GRAPH_LINK")
        if kind == "rollout_core":
            _assert(
                v["policy_snapshot_sha256"] == parent["policy_snapshot_sha256"]
                and v["config_sha256"] == parent["files"]["config.json"]["sha256"],
                "GRAPH_LINK",
            )
            return
        if kind == "prepared_update":
            core = self.load("rollout_core", v["rollout_core"])
            _assert(
                core["parent_checkpoint"] == v["parent_checkpoint"]
                and core["update_id"] == v["update_id"]
                and core["policy_snapshot_sha256"]
                == v["policy_snapshot_sha256"]
                == parent["policy_snapshot_sha256"]
                and v["logical_next_step"] == step,
                "GRAPH_LINK",
            )
            return
        prep = self.load("prepared_update", v["prepared_update"])
        _assert(
            prep["parent_checkpoint"] == v["parent_checkpoint"]
            and prep["update_id"] == v["update_id"],
            "GRAPH_LINK",
        )
        if kind == "step_intent":
            _assert(v["logical_next_step"] == prep["logical_next_step"] == step, "GRAPH_LINK")
            return
        intent = self.load("step_intent", v["step_intent"])
        post = self.load("checkpoint", v["post_checkpoint"])
        _assert(
            intent["prepared_update"] == v["prepared_update"]
            and intent["parent_checkpoint"] == v["parent_checkpoint"]
            and intent["update_id"] == v["update_id"]
            and v["rollout_core"] == prep["rollout_core"]
            and step == v["logical_step"] == post["logical_step"] == intent["logical_next_step"]
            and v["reward_vector"] == intent["reward_vector"]
            and v["g4_snapshot_sha256"] == prep["g4_snapshot"]["sha256"]
            and v["g4_expectation_sha256"] == prep["g4_expectation"]["sha256"]
            and v["committed_cursor_sha256"] == post["files"]["cursor.json"]["sha256"],
            "GRAPH_LINK",
        )
        _equal(
            post["produced_by"],
            dict(
                prepared_update=v["prepared_update"],
                step_intent=v["step_intent"],
                reward_vector_sha256=v["reward_vector"]["sha256"],
            ),
            "GRAPH_LINK",
        )

    def checkpoint(self, ref):
        self.b.tick()
        key = ref["object_id"]
        if key in self.cp_cache:
            return self.cp_cache[key]
        v = self.load("checkpoint", ref)
        total = 0
        if v["logical_step"]:
            intent = self.load("step_intent", v["produced_by"]["step_intent"])
            prep = self.load("prepared_update", intent["prepared_update"])
            delta = self.core(prep["rollout_core"])[0]
            parent = self.checkpoint(intent["parent_checkpoint"])
            total = parent[0] + delta
        else:
            _equal(ref, ref_wire(self.c.expected_genesis_ref), "GRAPH_LINK")
        context = _stage(
            "CHECKPOINT_SEMANTICS",
            FrozenCheckpoint2048,
            "t9cpu-checkpoint-context2048-v1",
            ref_tuple(ref),
            self.c.run_id,
            v["logical_step"],
            self.c.profile_context,
            _state(self.c.profile_context, "stable", v["logical_step"], total),
        )
        node = self.node_for("checkpoint", v)
        checked = _stage(
            "CHECKPOINT_SEMANTICS",
            validate_checkpoint_bytes2048,
            node.manifest_raw,
            dict(node.leaves),
            context,
        )
        self.b.tick()
        self.cp_cache[key] = total, checked
        return self.cp_cache[key]

    def tasks(self, value, update_id):
        _schema(value, "t9cpu_tasks_v3", "slots", self.b)
        B = 4 * self.c.profile_context.K
        _assert(type(value["slots"]) is list and len(value["slots"]) == B, "NODE_SCHEMA")
        approved = self.c.approved_public_inputs[self.c.selection_schedule[int(update_id[-1]) - 1]]
        task = _decode(approved.task_json_utf8, self.b)
        contract = _decode(approved.answer_contract_json_utf8, self.b)
        # Exact trusted canonical bytes, no duplicate physics/schema authority.
        _assert(type(task) is dict, "ORIGINAL_BINDING")
        for key, expected in (
            ("example_id", approved.example_id),
            ("prompt", approved.prompt_utf8.decode("utf-8")),
            ("answer_contract", contract),
            ("purpose", approved.purpose),
            ("partition", approved.partition),
            ("development_role", approved.development_role),
        ):
            _assert(key in task, "ORIGINAL_BINDING")
            _equal(task[key], expected)
        for index, slot in enumerate(value["slots"]):
            self.b.tick()
            _stage(
                "NODE_SCHEMA",
                record,
                slot,
                "slot_index update_id slot_id request_id problem_id group_id sample_id "
                "public_task format_request dataset_leakage_group_id",
            )
            _stage("NODE_SCHEMA", integer, slot["slot_index"], 0, B - 1)
            for name in (
                "update_id",
                "slot_id",
                "request_id",
                "problem_id",
                "group_id",
                "sample_id",
            ):
                _stage("NODE_SCHEMA", identifier, slot[name])
            _stage(
                "NODE_SCHEMA",
                record,
                slot["format_request"],
                "schema_version request_id problem_id group_id sample_id answer_contract",
            )
            _stage("NODE_SCHEMA", integer, slot["format_request"]["schema_version"], 1, 1)
            group = update_id + ".g" + str(index // 4)
            _equal(
                {
                    k: slot[k]
                    for k in (
                        "slot_index",
                        "update_id",
                        "slot_id",
                        "request_id",
                        "problem_id",
                        "group_id",
                        "sample_id",
                    )
                },
                dict(
                    slot_index=index,
                    update_id=update_id,
                    slot_id=update_id + ".p" + str(index),
                    request_id=update_id + ".r" + str(index),
                    problem_id=approved.example_id,
                    group_id=group,
                    sample_id=update_id + ".s" + str(index),
                ),
            )
            _equal(slot["public_task"], task)
            _equal(
                slot["format_request"],
                dict(
                    schema_version=1,
                    request_id=slot["request_id"],
                    problem_id=approved.example_id,
                    group_id=group,
                    sample_id=slot["sample_id"],
                    answer_contract=contract,
                ),
            )
            _stage("NODE_SCHEMA", hash_value, slot["dataset_leakage_group_id"])
            _assert(slot["dataset_leakage_group_id"] != group, "ORIGINAL_BINDING")
        return approved.prompt_utf8

    def core(self, ref):
        self.b.tick()
        key = ref["object_id"]
        if key in self.core_cache:
            return self.core_cache[key]
        v = self.load("rollout_core", ref)
        profile = self.c.profile_context
        _assert(
            v["generation_mode"] == profile.mode
            and v["K"] == profile.K
            and v["G"] == 4
            and v["tokenizer_sha256"] == tokenizer_sha256()
            and v["source_sha256"] == _sources(profile),
            "ORIGINAL_BINDING",
        )
        parent = self.load("checkpoint", v["parent_checkpoint"])
        total, _ = self.checkpoint(v["parent_checkpoint"])
        step = parent["logical_step"]
        leaves = self.raw_leaves("rollout_core", v)
        prompt = self.tasks(_decode(leaves["tasks.json"], self.b), v["update_id"])
        metadata = _decode(leaves["completions.json"], self.b)
        _schema(metadata, "t9cpu_completions_v3", "slots", self.b)
        B = profile.K * 4
        _assert(type(metadata["slots"]) is list and len(metadata["slots"]) == B, "NODE_SCHEMA")
        for slot in metadata["slots"]:
            _stage(
                "NODE_SCHEMA",
                record,
                slot,
                "slot_index raw_ascii truncated termination generated_length",
            )
            _stage("NODE_SCHEMA", integer, slot["slot_index"], 0, B - 1)
            _stage(
                "NODE_SCHEMA",
                integer,
                slot["generated_length"],
                1,
                256 if profile.mode == "scripted" else 8,
            )
            _assert(
                type(slot["raw_ascii"]) is str
                and slot["raw_ascii"].isascii()
                and type(slot["truncated"]) is bool
                and type(slot["termination"]) is str
                and slot["termination"] in ("eos", "length"),
                "NODE_SCHEMA",
            )
        C = max(slot["generated_length"] for slot in metadata["slots"])
        P = len(prompt)
        token_context = _stage(
            "TENSOR_SEMANTICS",
            FrozenToken2048,
            "t9cpu-token-context2048-v1",
            "prospective_cpu_recovery_2048",
            profile.mode,
            B,
            P,
            C,
            tokenizer_sha256(),
            profile_sha256(profile.mode, profile.K),
        )
        tokens = _stage(
            "TENSOR_SEMANTICS",
            validate_token_bytes2048,
            leaves["tokens.safetensors"],
            v["files"]["tokens.safetensors"],
            token_context,
        )
        _stage(
            "TENSOR_SEMANTICS",
            validate_stats_bytes2048,
            leaves["stats.safetensors"],
            v["files"]["stats.safetensors"],
            token_context,
            tokens,
        )
        self.b.tick()
        # B1 proves layout/masks. Bind each actual prompt row to trusted full bytes.
        raw = tokens.raw
        payload = memoryview(raw)[8 + struct.unpack_from("<Q", raw)[0] :]
        alphabet_ids = {ch: index + 3 for index, ch in enumerate(ALPHABET)}
        _assert(all(ch in alphabet_ids for ch in prompt), "ORIGINAL_BINDING")
        expected_prompt = tuple(alphabet_ids[ch] for ch in prompt)
        for desc in tokens.descriptors:
            if desc.name in ("prompt_ids", "prompt_mask"):
                expected = expected_prompt if desc.name == "prompt_ids" else (1,) * P
                for row in range(B):
                    self.b.tick(P)
                    actual = struct.unpack_from("<" + "q" * P, payload, desc.start + row * P * 8)
                    _assert(actual == expected, "ORIGINAL_BINDING")
        for index, completion in enumerate(tokens.completions):
            _equal(
                metadata["slots"][index],
                dict(
                    slot_index=index,
                    raw_ascii=completion.raw.decode("ascii"),
                    truncated=completion.truncated,
                    termination=completion.termination,
                    generated_length=len(completion.effective_ids),
                ),
            )
        delta = B * P + sum(len(c.effective_ids) for c in tokens.completions)
        rng = _decode(leaves["rng-boundaries.json"], self.b)
        selection = _decode(leaves["sampler-boundaries.json"], self.b)
        _schema(rng, "t9cpu_rng_boundaries_v3", "pre_generation post_rollout", self.b)
        _schema(
            selection,
            "t9cpu_selection_boundaries_v3",
            "pre_generation post_rollout reserved_indices next_commit_cursor",
            self.b,
        )
        stable = _state(profile, "stable", step, total)
        reserved = _state(profile, "rollout_reserved", step, total)
        for part, state in (("pre_generation", stable), ("post_rollout", reserved)):
            encoded = canonical(rng[part])
            _stage(
                "ORIGINAL_BINDING",
                validate_state_bytes2048,
                encoded,
                file_ref(encoded),
                "rng",
                state,
            )
            _equal(selection[part], _cursor(profile, state.phase, step, total))
        _equal(canonical(rng["pre_generation"]), self.raw_leaves("checkpoint", parent)["rng.json"])
        _equal(selection["reserved_indices"], [0] * profile.K)
        _equal(selection["next_commit_cursor"], _cursor(profile, "stable", step + 1, total + delta))
        self.b.tick()
        self.core_cache[key] = delta, B, P, C
        return self.core_cache[key]

    def generation(self):
        packet = self.i.generation_intent
        if packet is None:
            _assert(not self.i.partial_artifacts, "ORIGINAL_BINDING")
            return None
        v = _decode(packet.intent_raw, self.b)
        _stage(
            "NODE_SCHEMA",
            record,
            v,
            "schema_version kind run_id update_id parent_checkpoint profile_context_sha256 "
            "config_sha256 policy_snapshot_sha256 tokenizer_sha256 source_sha256 generation_mode "
            "K G reserved_indices pre_generation_rng_ref",
        )
        _assert(
            type(v["schema_version"]) is int
            and v["schema_version"] == 1
            and v["kind"] == "t9cpu_generation_intent_v1",
            "NODE_SCHEMA",
        )
        _stage("NODE_SCHEMA", validate_ref, v["parent_checkpoint"], object_ref=True)
        _stage("NODE_SCHEMA", validate_ref, v["pre_generation_rng_ref"])
        raw = packet.pre_generation_rng_raw
        _assert(raw is not None and len(raw) > 0, "LEAF_IDENTITY")
        _equal(file_ref(raw), v["pre_generation_rng_ref"], "LEAF_IDENTITY")
        parent = self.load("checkpoint", v["parent_checkpoint"])
        total, _ = self.checkpoint(v["parent_checkpoint"])
        profile = self.c.profile_context
        _equal(
            {
                k: v[k]
                for k in (
                    "run_id",
                    "update_id",
                    "profile_context_sha256",
                    "config_sha256",
                    "policy_snapshot_sha256",
                    "tokenizer_sha256",
                    "source_sha256",
                    "generation_mode",
                    "K",
                    "G",
                    "reserved_indices",
                )
            },
            dict(
                run_id=self.c.run_id,
                update_id=self.c.run_id + ".u" + str(parent["logical_step"] + 1),
                profile_context_sha256=profile_context_sha256(profile),
                config_sha256=parent["files"]["config.json"]["sha256"],
                policy_snapshot_sha256=parent["policy_snapshot_sha256"],
                tokenizer_sha256=tokenizer_sha256(),
                source_sha256=_sources(profile),
                generation_mode=profile.mode,
                K=profile.K,
                G=4,
                reserved_indices=[0] * profile.K,
            ),
        )
        _assert(parent["logical_step"] < 3, "ORIGINAL_BINDING")
        _stage(
            "ORIGINAL_BINDING",
            validate_state_bytes2048,
            raw,
            v["pre_generation_rng_ref"],
            "rng",
            _state(profile, "stable", parent["logical_step"], total),
        )
        _equal(raw, self.raw_leaves("checkpoint", parent)["rng.json"])
        return v

    def inspect(self):
        self.identities()
        self.graph()
        genesis = ref_wire(self.c.expected_genesis_ref)
        self.load("checkpoint", genesis)
        for (kind, _), v in self.values.items():
            if kind == "checkpoint":
                self.checkpoint(object_ref(kind, canonical(v)))
            elif kind == "rollout_core":
                self.core(object_ref(kind, canonical(v)))
        generation = self.generation()
        # Walk only unique commits from externally pinned genesis; never newest folder.
        tip, selected = genesis, None
        commits = [v for (k, _), v in self.values.items() if k == "commit"]
        used = []
        for _ in range(3):
            next_commits = [v for v in commits if v["parent_checkpoint"] == tip]
            if not next_commits:
                break
            _assert(len(next_commits) == 1, "COMMIT_CONFLICT")
            selected = next_commits[0]
            used.append(selected)
            tip = selected["post_checkpoint"]
        _assert(len(used) == len(commits), "GRAPH_LINK")
        committed_ids = {
            ref_wire(self.c.expected_genesis_ref)["object_id"],
            *(v["post_checkpoint"]["object_id"] for v in used),
        }
        for (kind, _), v in self.values.items():
            if kind != "checkpoint":
                _assert(v["parent_checkpoint"]["object_id"] in committed_ids, "GRAPH_LINK")
        if generation is not None:
            _assert(generation["parent_checkpoint"]["object_id"] in committed_ids, "GRAPH_LINK")
        tip_value = self.load("checkpoint", tip)
        total = self.checkpoint(tip)[0]
        base = dict(
            tip_logical_step=tip_value["logical_step"],
            tip_committed_tokens=total,
            static_checks_complete=True,
        )
        focus = self.c.focus_update_index
        update = None if focus is None else self.c.run_id + ".u" + str(focus)
        rows = {
            kind: [
                (v, object_ref(kind, canonical(v)))
                for (k, _), v in self.values.items()
                if k == kind and v.get("update_id") == update
            ]
            for kind in ("rollout_core", "prepared_update", "step_intent", "commit")
        }
        core = rows["rollout_core"][0] if rows["rollout_core"] else None
        prep = rows["prepared_update"][0] if rows["prepared_update"] else None
        intent = rows["step_intent"][0] if rows["step_intent"] else None
        commit = rows["commit"][0] if rows["commit"] else None
        if core is None:
            incomplete = generation is not None and generation["update_id"] == update
            _assert(not self.i.partial_artifacts or incomplete, "ORIGINAL_BINDING")
            view = StaticView2048(
                "STOP_INCOMPLETE_GENERATION" if incomplete else "STATIC_TIP",
                "NO_COMPLETE_CORE" if incomplete else "NO_ACTIVE_ORIGINAL",
                ("partial_rollout" if self.i.partial_artifacts else "intent_only")
                if incomplete
                else "none",
                **base,
            )
        else:
            delta, B, P, C = self.core(core[1])
            post = any(
                v["produced_by"] is not None
                and intent is not None
                and v["produced_by"]["step_intent"] == intent[1]
                for (kind, _), v in self.values.items()
                if kind == "checkpoint"
            )
            stage = (
                "committed"
                if commit
                else "uncommitted_post"
                if post
                else "step_intent"
                if intent
                else "prepared"
                if prep
                else "complete_core"
            )
            view = StaticView2048(
                "NEEDS_PROOF_T1B" if prep else "NEEDS_PREPARATION",
                "COMMITTED_CHAIN_UNATTESTED"
                if commit
                else "OPAQUE_G4_UNATTESTED"
                if prep
                else "COMPLETE_CORE_NEEDS_PREPARATION",
                stage,
                B=B,
                P=P,
                C=C,
                focus_token_delta=delta,
                complete_core=True,
                **base,
            )
        refs = dict(
            selected_tip_ref=ref_tuple(tip),
            selected_commit_ref=(
                None if selected is None else ref_tuple(object_ref("commit", canonical(selected)))
            ),
            focus_core_ref=None if core is None else ref_tuple(core[1]),
            focus_prepared_ref=None if prep is None else ref_tuple(prep[1]),
            focus_intent_ref=None if intent is None else ref_tuple(intent[1]),
        )
        return view, refs


def inspect_transaction_bytes2048(context, inventory):
    """Return static view/bindings only; invalid trusted carriers raise a contract error."""
    try:
        context = owned_context(context)
        inventory = owned_inventory(inventory)
    except (AttributeError, TypeError) as exc:
        raise InspectionContractError("Malformed trusted carrier") from exc
    budget = _Budget()
    context_hash = inventory_hash = None
    refs = {}
    visited = ()
    try:
        if len(inventory.published_nodes) > 64 or _logical_size(context, inventory) > 16777216:
            raise _Exhausted
        budget.tick(
            sum(len(n.leaves) + 1 for n in inventory.published_nodes)
            + len(inventory.partial_artifacts)
            + len(context.approved_public_inputs)
        )
        context_hash = projection_sha256("context", context.to_wire())
        inventory_hash = projection_sha256("inventory", inventory.to_wire())
        budget.tick()
        inspector = _Inspector(context, inventory, budget)
        view, refs = inspector.inspect()
        budget.tick()
        visited = tuple((node.kind, node.manifest_ref) for node in inventory.published_nodes)
    except _Integrity as exc:
        refs, visited = {}, ()
        view = StaticView2048("INTEGRITY_ERROR", exc.reason, "corrupt")
    except (_Exhausted, MemoryError):
        refs, visited = {}, ()
        context_hash = inventory_hash = None
        view = StaticView2048("UNAVAILABLE", "BUDGET_EXHAUSTED", "unavailable")
    bindings = StaticBindings2048(
        context_hash, inventory_hash, projection_sha256("view", view.to_wire()), visited, **refs
    )
    return view, bindings
