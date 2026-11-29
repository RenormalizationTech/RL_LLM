"""Two matching direct shards, one reward barrier and a single durable optimizer commit."""

from dataclasses import asdict

from safetensors.torch import save_file

from tools.student_rl14b import state, update
from tools.student_rl14b.contracts import Batch, canonical, digest, file_sha
from tools.student_rl14b_live.rollouts import Originals, grade_originals, write
from tools.student_rlvr16 import protocol as p
from tools.student_rlvr16.deadlines import GuardedBackend
from tools.student_rlvr_holdout import evaluation as reserve
from tools.student_rlvr_reserved import pipeline
from tools.student_rlvr_reserved import training as prior
from tools.student_rlvr_reserved.trajectories import ReservedSlot
from tools.student_rollout_screen import pairing

from . import selection as s


class DirectBatch(Batch):
    def check(self):
        p.require(
            self.branch == "rlvr"
            and self.update in range(s.UPDATES)
            and len(self.slots) == 16
            and len({row.request_id for row in self.slots}) == 16
            and len({row.slot_id for row in self.slots}) == 16,
            "complete K4G4 direct batch",
        )
        rows = [self.slots[i : i + 4] for i in range(0, 16, 4)]
        p.require(len({group[0].group_id for group in rows}) == 4, "distinct K4")
        for group in rows:
            p.require(
                [row.sample for row in group] == list(range(4))
                and len({(row.problem_id, row.group_id, row.prompt_ids) for row in group}) == 1,
                "frozen G4 order",
            )
            for row in group:
                p.require(
                    isinstance(row, ReservedSlot) and row.family == "normal_order",
                    "normal reserved slots",
                )
                row.training_ids()
        p.require(
            self.persisted_sha256 == file_sha(self.persisted)
            and self.persisted.read_bytes()
            == batch_bytes(self.update, self.policy_sha256, self.slots),
            "immutable batch bytes",
        )


def batch_bytes(index, policy, slots):
    return canonical(
        dict(
            update=index, branch="rlvr", policy_sha256=policy, slots=[asdict(row) for row in slots]
        )
    )


def keys(groups, gpu):
    return [
        (g["example_id"], i, *pair)
        for g in groups
        if g["gpu_index"] == gpu
        for i, pair in enumerate(g["seed_pairs"])
    ]


def publish(exchange, index, model, expiry):
    exchange.mkdir(mode=0o700)
    path = exchange / "adapter.safetensors"
    weights = state.adapter_tensors(model)
    save_file(weights, str(path))
    prior.flush(path)
    request = dict(
        update=index,
        policy_sha256=state.tensor_hash(weights),
        snapshot_sha256=file_sha(path),
        expires_at=expiry,
    )
    prior.publish_ready(exchange / "request.json", request)
    return request


def draw_shard(request, gpu, groups, packets, model, draw):
    p.require(state.adapter_hash(model) == request["policy_sha256"], "pre-update adapter")
    model.eval()
    model.gradient_checkpointing_disable()
    draws = []
    for key in keys(groups, gpu):
        eid, _, seed, tail = key
        prompt = tuple(packets[eid]["prompt_ids"])
        value = reserve.generate(prompt, seed, tail, 4096, draw)
        draws.append(dict(key=list(key), draw=asdict(value)))
    p.require(
        len(draws) == 8 and state.adapter_hash(model) == request["policy_sha256"],
        "eight immutable-policy draws per GPU",
    )
    return dict(**request, gpu_index=gpu, draws=draws)


def merge(request, groups, packets, shards, settings):
    table = {}
    p.require(
        [g["gpu_index"] for g in groups] == [0, 1, 0, 1]
        and len(shards) == 2
        and all(
            tuple(g[k] for k in ("partition", "development_role", "family", "predicate"))
            == s.PREDICATE
            for g in groups
        ),
        "exact four TRAIN groups",
    )
    for gpu, shard in enumerate(shards):
        p.require(
            set(shard) == set(request) | {"gpu_index", "draws"}
            and all(shard[k] == v for k, v in request.items())
            and shard["gpu_index"] == gpu
            and [tuple(row["key"]) for row in shard["draws"]] == keys(groups, gpu),
            "exact current policy, expiry, shard order and seeds",
        )
        for row in shard["draws"]:
            p.require(
                set(row) == {"key", "draw"} and set(row["draw"]) == {"prefix", "tail"},
                "exact stored draw schema",
            )
            key = tuple(row["key"])
            p.require(key not in table, "duplicate draw")
            table[key] = reserve.Draw(tuple(row["draw"]["prefix"]), tuple(row["draw"]["tail"]))
    slots = []
    for group in groups:
        eid = group["example_id"]
        packet = packets[eid]
        p.require(
            all(
                packet[k] == group[k]
                for k in (
                    "example_id",
                    "leakage_group_id",
                    "family",
                    "partition",
                    "development_role",
                    "predicate",
                )
            ),
            "slot/public packet identity",
        )
        prompt = tuple(packet["prompt_ids"])
        for i, (seed, tail) in enumerate(group["seed_pairs"]):
            seq, forced = reserve.checked(table[eid, i, seed, tail], prompt, 4096, settings)
            evidence = pairing.native.completion_ids(list(seq), settings)
            gid = group["leakage_group_id"]
            sid = digest([s.VERSION, request["update"], gid, i])
            row = ReservedSlot(
                sid,
                gid,
                "normal_order",
                i,
                eid,
                sid,
                prompt,
                seq,
                evidence["truncated"],
                seed,
                tail,
                forced,
            )
            row.training_ids()
            slots.append(row)
    return tuple(slots)


def originals(directory, request, slots, tokenizer, settings):
    import hashlib

    directory.mkdir(mode=0o700)
    path = directory / "batch.json"
    index, policy = request["update"], request["policy_sha256"]
    write(path, batch_bytes(index, policy, slots))
    batch = DirectBatch(index, "rlvr", policy, slots, path, file_sha(path))
    batch.check()
    records = []
    for i, row in enumerate(slots):
        evidence = pairing.native.completion_ids(list(row.completion_ids), settings)
        raw = tokenizer.decode(
            evidence["ids"], skip_special_tokens=False, clean_up_tokenization_spaces=False
        ).encode()
        name = f"raw-{i:02d}.bin"
        write(directory / name, raw)
        records.append(
            dict(
                slot_id=row.slot_id,
                generated_ids=list(row.completion_ids),
                truncated=row.truncated,
                raw_file=name,
                raw_sha256=hashlib.sha256(raw).hexdigest(),
            )
        )
    manifest = directory / "originals.json"
    write(
        manifest,
        canonical(
            dict(
                batch_sha256=batch.persisted_sha256,
                slots=records,
                generation_settings=settings,
                decode_rule="t7_decode_semantics_addendum_v3",
            )
        ),
    )
    return Originals(batch, directory, file_sha(manifest))


def commit(owner, out, request, groups, packets, shards, tokenizer, settings, load_refs):
    index = owner.position.next_update
    p.require(
        request["update"] == index and state.adapter_hash(owner.model) == request["policy_sha256"],
        "one optimizer step on the exact generating adapter",
    )
    owner.deadline.check("before-original16")
    slots = merge(request, groups, packets, shards, settings)
    directory = out / f"update-{index:03d}"
    original = originals(directory, request, slots, tokenizer, settings)
    owner.deadline.check("before-verifier")
    rewards = grade_originals(original, load_refs)
    owner.deadline.check("before-backward")
    owner.model.train()
    owner.model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False}
    )
    owner.model.config.use_cache = False
    actions = []
    try:
        objective = update.apply_update(
            owner.model,
            owner.optimizer,
            original.batch,
            rewards,
            owner.position,
            GuardedBackend(owner.backend, owner.deadline),
            actions=actions,
        )
    finally:
        p.save(directory / "actions.json", actions)
    p.require(owner.position.next_update == index + 1, "exact committed update")
    checkpoint = out / f"state-{index + 1:03d}"
    manifest = state.save(checkpoint, owner.model, owner.optimizer, owner.position, owner.bindings)
    hist = [sum(sum(group.values) == j for group in rewards.groups) for j in range(5)]
    report = dict(
        update=index,
        objective=asdict(objective),
        correct=sum(j * n for j, n in enumerate(hist)),
        groups_by_successes=hist,
        mixed_groups=sum(hist[1:4]),
        truncated=sum(row.truncated for row in slots),
        inserted_close_count=sum(row.inserted_close for row in slots),
        policy_sha256=request["policy_sha256"],
        adapter_sha256=manifest["adapter_sha256"],
        policy_changed=request["policy_sha256"] != manifest["adapter_sha256"],
        generated_tokens=sum(len(row.completion_ids) for row in slots),
    )
    aggregate = directory / "aggregate.json"
    p.save(aggregate, report)
    for f in checkpoint.iterdir():
        prior.flush(f)
    prior.flush(checkpoint)
    prior.flush(directory)
    marker = out / f"complete-update-{index:03d}.json"
    prior.publish_ready(
        marker,
        dict(
            position=index + 1,
            manifest_sha256=file_sha(checkpoint / "manifest.json"),
            aggregate_sha256=file_sha(aggregate),
            actions_sha256=file_sha(directory / "actions.json"),
        ),
    )
    owner.deadline.update_end = None
    return report


def owner_for(model, deadline, bindings, checkpoint):
    # The accepted owner supplies one AdamW, a fresh position and the exact objective backend.
    return prior.Owner(model, deadline, bindings, checkpoint)


def run_owner(owner, out, schedule, packets, tokenizer, settings, draw_factory, load_refs, memory):
    for index in range(owner.position.next_update, len(schedule)):
        owner.deadline.begin_update()
        exchange = out / f"request-{index:03d}"
        request = publish(
            exchange, index, owner.model, min(owner.deadline.end, owner.deadline.update_end)
        )

        def check(request=request, index=index):
            pipeline.current_request(request, index, owner.deadline.end)
            owner.deadline.check("on-policy-rollout")

        groups = schedule[index]
        local = draw_shard(request, 0, groups, packets, owner.model, draw_factory(check))
        memory(f"rollout-{index:03d}")
        prior.publish_ready(exchange / "gpu0.json", local)
        remote = pipeline.wait_for(exchange / "gpu1.json", check)
        commit(
            owner,
            out,
            request,
            groups,
            packets,
            [local, remote],
            tokenizer,
            settings,
            lambda groups=groups: load_refs(groups),
        )
        print(f"committed {index + 1}/{len(schedule)}", flush=True)


def run_worker(model, out, start, schedule, packets, draw_factory, deadline, memory, initial):
    for index in range(start, len(schedule)):
        exchange = out / f"request-{index:03d}"
        request = pipeline.wait_for(exchange / "request.json", lambda: deadline.check("wait-owner"))

        def check(request=request, index=index):
            pipeline.current_request(request, index, deadline.end)

        check()
        if index == 0:
            p.require(request["policy_sha256"] == initial, "same two-worker zero-B policy")
        prior.receive_policy(exchange, request, index, model)
        shard = draw_shard(request, 1, schedule[index], packets, model, draw_factory(check))
        memory(f"rollout-{index:03d}")
        check()
        prior.publish_ready(exchange / "gpu1.json", shard)
