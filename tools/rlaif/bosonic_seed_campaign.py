"""Matched rank-8 bosonic training with a format-reward control and sealed evaluation."""

from __future__ import annotations

import argparse
import math
import os
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from cmt_rl.dataset_keys import active_words
from cmt_rl.dataset_sealed import _public, _selection, load_reference_examples
from cmt_rl.rewards import verifier_reward
from cmt_verifier.contracts import CompletionInput
from cmt_verifier.worker import verify_series
from tools.rlaif import bosonic_reproduction as source
from tools.rlaif import bosonic_reproduction_student as replay
from tools.student_rl14b.contracts import Position, digest, file_sha
from tools.student_rl14b.rewards import CompleteGroup, CompleteUpdate, rlvr_rewards
from tools.student_rl14b_live.rollouts import request_for
from tools.student_rlvr16 import protocol as paths
from tools.student_rlvr16.deadlines import Deadline
from tools.student_rlvr_direct.protocol import SUFFIX, closed_prompt
from tools.student_rlvr_rank import selection as rank
from tools.student_rlvr_reserved import admission, pipeline
from tools.student_rollout_screen import pairing
from tools.student_rollout_screen import protocol as device_profile
from tools.student_rollout_screen.device import GPU_UUIDS

VERSION = "bosonic-rank8-seeds-format-v1"
RELEASE = source.REPO / "artifacts/rlaif-rlvr-reproduction-word-v1"
DATASET = source.REPO / paths.DATASET
COHORTS = {"ordinary": ("parameter_test", 60), "structural": ("structural_test", 40)}
RUNS = {
    "verifier-a": ("a", "verifier", 0),
    "keys-a": ("a", "keys", 1),
    "keys-b": ("b", "keys", 0),
    "format-b": ("b", "format", 1),
    "keys-c": ("c", "keys", 1),
}
EVAL_GPUS = {"base": 0, "verifier-a": 1, "keys-a": 0, "keys-b": 0, "format-b": 0, "keys-c": 1}
FORMAT_SOURCE = "bosonic_format_only"
require = replay._require
read = replay._read
save = replay._save
confirm = replay._confirm


def seed_pairs(namespace, ordinal, count):
    return [
        [int(digest([VERSION, namespace, ordinal, draw, phase])[:8], 16) for phase in ("prefix", "tail")]
        for draw in range(count)
    ]


def make_schedule(packets, namespace):
    ordered = [
        case
        for epoch in range(5)
        for case in sorted(packets, key=lambda eid: digest([VERSION, namespace, epoch, eid]))
    ]
    groups = [
        {
            **{k: v for k, v in packets[eid].items() if k not in (
                "prompt_ids", "public_prompt", "public_prompt_sha256"
            )},
            "gpu_index": i % 2,
            "seed_pairs": seed_pairs(namespace, i, rank.G),
        }
        for i, eid in enumerate(ordered)
    ]
    return [groups[i : i + rank.K] for i in range(0, len(groups), rank.K)]


def freeze(root):
    require(os.environ.get("CUDA_VISIBLE_DEVICES") == "", "Freeze with CUDA hidden")
    spec, packets, original = source.source_packets()
    release = replay.Release.load(RELEASE, None)
    release.training_keys(spec, packets)
    inherited = replay._source_binding(spec)
    manifest, _ = rank.metadata()
    exclusions = {
        row["leakage_group_id"]
        for group in [*original["train"], original["holdout"]]
        for row in group
    }
    exclusions.update(row.leakage_group_id for row in manifest.exclusion_registry.groups)
    for path, expected in {
        source.SOURCE / "training-exclusion.json": spec["exclusion_sha256"],
        source.REPO / rank.EXCLUSION: rank.EXCLUSION_SHA,
        **{source.REPO / path: sha for path, sha in original["exclusion_inputs_sha256"].items()},
    }.items():
        inventory = read(path, expected)
        exclusions.update(inventory.get("leakage_group_ids", []))
        for name in ("entries", "groups", "dev", "holdout"):
            exclusions.update(g["leakage_group_id"] for g in inventory.get(name, []))
        exclusions.update(g["leakage_group_id"] for batch in inventory.get("train", []) for g in batch)
    # Later mixed SFT and frozen-adapter diagnostic used separately generated groups.
    for name in ("sft-multifamily-v1", "sft-nonthinking-closeout-v1"):
        for path in (source.REPO / "artifacts" / name).glob("*.json"):
            inventory = read(path)
            if isinstance(inventory, list):
                exclusions.update(
                    row["group_id"] for row in inventory if isinstance(row, dict) and "group_id" in row
                )

    base = device_profile.parent()
    device_profile.interpreter(base)
    tokenizer = device_profile.tokenizer(base)
    thinking = read(
        source.REPO / device_profile.THINKING, base["inputs_sha256"][device_profile.THINKING]
    )
    train_public = admission.selected_rows(
        manifest, rank.unique_groups(original["train"]), "train"
    )
    train_words = {word for row in train_public.values() for word in active_words(row.problem)}
    holdout = {}
    for cohort, (partition, count) in COHORTS.items():
        name, assignments = _selection(manifest, partition, None)
        selected = []
        for row, assignment in zip(_public(DATASET, manifest, name, assignments), assignments, strict=True):
            if assignment.family != "normal_order" or assignment.leakage_group_id in exclusions:
                continue
            messages = replay.native.messages_for(row.prompt, thinking)
            options = {"tokenize": True, "add_generation_prompt": True}
            ids = tokenizer.apply_chat_template(messages, enable_thinking=False, **options)
            thinking_ids = tokenizer.apply_chat_template(messages, enable_thinking=True, **options)
            require(ids == thinking_ids + list(SUFFIX) and closed_prompt(ids), "Exact direct prompt suffix")
            novel = sorted(active_words(row.problem).keys() - train_words)
            require(cohort != "structural" or bool(novel), "Structural case must contain an unseen word")
            selected.append(dict(
                **assignment.model_dump(mode="json"), prompt_ids=ids, public_prompt=row.prompt,
                seed_pairs=seed_pairs(partition, len(selected), rank.HOLDOUT_DRAWS),
                unseen_words=[list(word) for word in novel],
            ))
        require(len(selected) == count, f"{cohort} holdout inventory needs review: {len(selected)}/{count}")
        holdout[cohort] = selected

    schedules = {seed: make_schedule(packets, seed) for seed in ("a", "b", "c")}
    fresh_groups = [
        row for schedule in schedules.values() for batch in schedule for row in batch
    ] + [row for rows in holdout.values() for row in rows]
    all_seeds = [seed for g in fresh_groups for pair in g["seed_pairs"] for seed in pair]
    previous = {seed for batch in original["train"] for g in batch for pair in g["seed_pairs"] for seed in pair}
    previous.update(seed for g in original["holdout"] for pair in g["seed_pairs"] for seed in pair)
    require(len(set(all_seeds)) == len(all_seeds) and not previous.intersection(all_seeds), "Distinct seed namespaces")
    require(not exclusions.intersection(g["leakage_group_id"] for rows in holdout.values() for g in rows),
            "Holdout has no prior training or evaluation groups")
    replay._mkdir(root)
    with replay._locked(root):
        confirm(root / "plan.json", {
            "version": VERSION, "source_sha256": file_sha(Path(__file__)),
            "inherited_sha256": inherited, "release_sha256": release.sha256,
            "dataset_sha256": device_profile.DATA_SHA, "runs": {name: list(run) for name, run in RUNS.items()},
            "eval_gpus": EVAL_GPUS, "gpu_uuids": list(GPU_UUIDS), "rank": 8, "updates": rank.UPDATES,
            "initial_adapter_sha256": spec["initial_adapter_sha256"], "schedules": schedules,
            "holdout": holdout, "draws_per_case": rank.HOLDOUT_DRAWS, "cap": spec["cap"],
            "primary": "mean of three audited-key seed adapters versus base on ordinary cases",
            "secondary": ["verifier vs key on seed a", "exact key vs format on seed b", "structural transfer"],
            "bootstrap": {"bootstrap_seed": 663021, "bootstrap_draws": 10000, "interval": .95},
        })
    print(f"Frozen campaign {file_sha(root / 'plan.json')}", flush=True)


def prepared(root):
    plan = read(root / "plan.json")
    spec, packets, _ = source.source_packets()
    require(
        plan["version"] == VERSION and plan["source_sha256"] == file_sha(Path(__file__))
        and plan["inherited_sha256"] == replay._source_binding(spec),
        "Frozen campaign source changed",
    )
    return plan, spec, packets


def verifier_result(slot, raw, ref):
    request = request_for(ref, slot)
    outcome = verify_series(request, CompletionInput(raw=raw, truncated=slot.truncated))
    require(outcome.request_digest == request.digest(), "Verifier request receipt changed")
    return verifier_reward(outcome)


@dataclass(frozen=True)
class FormatRewards(CompleteUpdate):
    def check(self, batch):
        require(self.batch_sha256 == batch.persisted_sha256 and len(self.groups) == 4,
                "Complete four original format groups")
        for index, group in enumerate(self.groups):
            slots = batch.slots[4 * index : 4 * index + 4]
            require(group.source == FORMAT_SOURCE and group.slot_ids == tuple(s.slot_id for s in slots)
                    and len(group.values) == 4 and all(
                        value in (0.0, 1.0) and (not slot.truncated or value == 0.0)
                        for slot, value in zip(slots, group.values, strict=True)
                    ), "Original binary format reward linkage")


def rewards_for(original, method, *, keys=None, release=None, refs=None):
    if method == "keys":
        return replay._rewards(original, keys, release)
    manifest = original.check()
    proofs = []
    results = {}
    for slot, receipt in zip(original.batch.slots, manifest["slots"], strict=True):
        raw = (original.directory / receipt["raw_file"]).read_bytes()
        if method == "verifier":
            result = verifier_result(slot, raw, refs[slot.problem_id])
            results[slot.slot_id] = result
            proof = result.model_dump(mode="json")
            value = 0.0 if slot.truncated else float(result.score)
        else:
            value = float(source.normal_bytes(raw, slot.truncated) is not None)
            proof = {"parsed": bool(value)}
        proofs.append(dict(slot_id=slot.slot_id, case_id=slot.problem_id,
                           raw_sha256=receipt["raw_sha256"], reward=value, proof=proof))
    if method == "verifier":
        rewards = rlvr_rewards(original.batch, results)
    else:
        groups = tuple(
            CompleteGroup(tuple(row["slot_id"] for row in batch),
                          tuple(row["reward"] for row in batch), FORMAT_SOURCE, digest(batch))
            for batch in (proofs[i : i + 4] for i in range(0, 16, 4))
        )
        rewards = FormatRewards(original.batch.persisted_sha256, groups)
    return rewards, {
        "method": method, "batch_sha256": original.batch.persisted_sha256,
        "originals_sha256": original.manifest_sha256, "rows": proofs,
    }


def model_on(out, gpu, spec, *, trainable):
    from tools.student_rlvr_rank import runtime

    require(os.environ.get("CUDA_VISIBLE_DEVICES") == GPU_UUIDS[gpu], "Use the frozen GPU UUID")
    return runtime.load(out, gpu, source.REPO / spec["snapshot"], 8, trainable)


def run_plan(root, arm, plan):
    namespace, reward, gpu = plan["runs"][arm]
    return {
        "campaign_sha256": file_sha(root / "plan.json"), "arm": arm, "seed": namespace,
        "reward": reward, "gpu_uuid": GPU_UUIDS[gpu], "rank": 8, "updates": rank.UPDATES,
        "initial_adapter_sha256": plan["initial_adapter_sha256"],
    }


def train(root, arm, *, smoke):
    from tools.student_rl14b import state
    from tools.student_rlvr_rank import training

    plan, spec, packets = prepared(root)
    namespace, method, gpu = plan["runs"][arm]
    schedule = plan["schedules"][namespace]
    release = replay.Release.load(RELEASE, plan["release_sha256"]) if method == "keys" else None
    keys = release.training_keys(spec, packets) if release else None
    refs = None
    out = root / f"train-{arm}"
    with replay._locked(root / f".gpu-{gpu}"), replay._locked(out):
        pin = run_plan(root, arm, plan)
        confirm(out / "plan.json", pin)
        commits = replay._history(out, pin)
        if len(commits) == rank.UPDATES:
            confirm(out / "final.json", replay._final(out, commits))
            return
        if smoke and commits:
            return
        deadline = Deadline(math.inf)
        launch = Path(tempfile.mkdtemp(prefix="launch-", dir=out))
        torch, model, tokenizer, initial = model_on(launch, gpu, spec, trainable=True)
        require(initial == pin["initial_adapter_sha256"], "Same frozen a56 starting policy")
        owner = training.owner_for(model, deadline, {}, lambda: None)
        expected = initial
        if commits:
            last = commits[-1]
            bindings = replay._bindings(out, last.path.parent)
            replay._checkpoint(last.path, last.manifest_sha256, bindings, last.update, payload=True)
            owner.position = state.load(last.path, model, owner.optimizer, bindings)
            require(owner.position == Position("rlvr", last.update)
                    and state.optimizer_hash(owner.optimizer) == last.optimizer_sha256,
                    "Restored exact adapter and optimizer")
            replay._optimizer_position(owner.optimizer, last.update)
            expected = last.adapter_sha256
        draw = pairing.hf_draw(torch, model, lambda: deadline.check("on-policy generation"))
        for index in range(len(commits), 1 if smoke else rank.UPDATES):
            deadline.begin_update()
            require(state.adapter_hash(model) == expected, "Rollouts must use the committed policy")
            folder = replay._folder(out, index)
            replay._mkdir(folder)
            request = {"update": index, "policy_sha256": expected}
            confirm(folder / "request.json", request)
            model.eval()
            model.gradient_checkpointing_disable()
            original = replay._originals(folder, request, schedule[index], packets, spec, tokenizer, draw)
            if method == "verifier" and refs is None:
                refs = pipeline.selected_references(rank.unique_groups(schedule), packets, "train")
            require(state.adapter_hash(model) == expected, "On-policy generation mutated adapter")
            rewards, proof = rewards_for(original, method, keys=keys, release=release, refs=refs)
            commit = replay._commit(out, folder, owner, original, rewards, proof)
            commits.append(commit)
            expected = commit.adapter_sha256
            deadline.finished_update()
            print(f"{arm}: committed {index + 1}/{rank.UPDATES}", flush=True)
        if not smoke:
            confirm(out / "final.json", replay._final(out, commits))


def checkpoint(root, arm, plan):
    if arm == "base":
        return plan["initial_adapter_sha256"], None
    out = root / f"train-{arm}"
    pin = run_plan(root, arm, plan)
    require(read(out / "plan.json") == pin, "Wrong training run binding")
    commits = replay._history(out, pin)
    require(read(out / "final.json") == replay._final(out, commits), "Wrong final checkpoint")
    last = commits[-1]
    replay._checkpoint(last.path, last.manifest_sha256, replay._bindings(out, last.path.parent),
                       last.update, payload=True)
    return last.adapter_sha256, last.path / "adapter.safetensors"


def eval_slots(plan):
    return [
        (group, (group["example_id"], draw, *pair))
        for groups in plan["holdout"].values()
        for group in groups
        for draw, pair in enumerate(group["seed_pairs"])
    ]


def verify_capture(out, plan, binding, spec):
    receipt = read(out / "complete.json")
    slots = eval_slots(plan)
    names = [f"draw-{index:04d}.json" for index in range(len(slots))]
    require(
        receipt["binding"] == binding
        and set(receipt["draws"]) == set(names) == {p.name for p in out.glob("draw-*.json")},
        "Complete bound holdout inventory required",
    )
    return {
        key[:2]: replay._checked_draw(read(out / name, receipt["draws"][name]),
                                     key, tuple(group["prompt_ids"]), spec)[0]
        for name, (group, key) in zip(names, slots, strict=True)
    }


def capture(root, arm):
    from tools.student_rl14b import state
    from tools.student_rl14b_eval.adapter import copy_frozen_adapter

    plan, spec, _ = prepared(root)
    gpu = plan["eval_gpus"][arm]
    identity, weights = checkpoint(root, arm, plan)
    binding = {"plan_sha256": file_sha(root / "plan.json"), "arm": arm,
               "adapter_sha256": identity, "gpu_uuid": GPU_UUIDS[gpu]}
    out = root / f"eval-{arm}"
    with replay._locked(root / f".gpu-{gpu}"), replay._locked(out):
        confirm(out / "binding.json", binding)
        if (out / "complete.json").exists():
            verify_capture(out, plan, binding, spec)
            return
        launch = Path(tempfile.mkdtemp(prefix="launch-", dir=out))
        torch, model, _, _ = model_on(launch, gpu, spec, trainable=False)
        if weights:
            copy_frozen_adapter(model, weights, identity)
        model.eval()
        model.gradient_checkpointing_disable()
        require(state.adapter_hash(model) == identity, "Wrong capture policy")
        draw = pairing.hf_draw(torch, model, lambda: None)
        hashes = {}
        slots = eval_slots(plan)
        for i, (group, key) in enumerate(slots):
            path = out / f"draw-{i:04d}.json"
            replay._draw(path, key, tuple(group["prompt_ids"]), spec, draw)
            hashes[path.name] = file_sha(path)
            if (i + 1) % rank.HOLDOUT_DRAWS == 0:
                print(f"{arm}: captured {i + 1}/{len(slots)}", flush=True)
        require(state.adapter_hash(model) == identity, "Holdout generation mutated policy")
        confirm(out / "complete.json", {"binding": binding, "draws": hashes})


def training_audit(root, plan, spec, packets, *, smoke=False):
    from tools.student_rlvr_rank.training import DirectBatch
    from tools.student_rlvr_reserved.trajectories import ReservedSlot

    release = replay.Release.load(RELEASE, plan["release_sha256"])
    keys = release.training_keys(spec, packets)
    refs = pipeline.selected_references(rank.unique_groups(plan["schedules"]["a"]), packets, "train")
    results = {}
    for arm in ("verifier-a", "keys-a") if smoke else plan["runs"]:
        namespace, method, _ = plan["runs"][arm]
        out = root / f"train-{arm}"
        pin = run_plan(root, arm, plan)
        require(read(out / "plan.json") == pin, "Wrong run during parity audit")
        commits = replay._history(out, pin)
        require(len(commits) >= (1 if smoke else rank.UPDATES), "Audit requires committed training")
        total = {"draws": 0, "reward_mismatches": 0, "mixed_groups": 0, "kl_sum": 0.0}
        for commit in commits[:1] if smoke else commits:
            folder = commit.path.parent
            request = read(folder / "request.json")
            index = commit.update - 1
            batch_path = folder / "originals/batch.json"
            record = read(batch_path)
            batch = DirectBatch(index, "rlvr", request["policy_sha256"], tuple(
                ReservedSlot(**dict(slot, prompt_ids=tuple(slot["prompt_ids"]),
                                    completion_ids=tuple(slot["completion_ids"])))
                for slot in record["slots"]
            ), batch_path, file_sha(batch_path))
            batch.check()
            proof = read(folder / "reward.json")
            manifest = read(folder / "originals/originals.json")
            require(proof["batch_sha256"] == batch.persisted_sha256
                    and proof["originals_sha256"] == file_sha(folder / "originals/originals.json"),
                    "Reward evidence batch binding")
            for slot, raw_receipt, stored in zip(batch.slots, manifest["slots"], proof["rows"], strict=True):
                raw = (folder / "originals" / raw_receipt["raw_file"]).read_bytes()
                require(stored["slot_id"] == slot.slot_id and stored["raw_sha256"] == raw_receipt["raw_sha256"],
                        "Reward evidence slot binding")
                parsed = source.normal_bytes(raw, slot.truncated)
                key_reward = float(parsed == keys[slot.problem_id])
                exact = verifier_result(slot, raw, refs[slot.problem_id])
                require(exact.state == "ready", "Independent verifier unavailable")
                exact_reward = 0.0 if slot.truncated else float(exact.score)
                expected = {"verifier": exact_reward, "keys": key_reward, "format": float(parsed is not None)}[method]
                require(stored["reward"] == expected, f"{arm}: replayed training reward changed")
                total["reward_mismatches"] += int(key_reward != exact_reward)
                total["draws"] += 1
            objective = read(folder / "objective.json")["native"]
            total["mixed_groups"] += 4 - objective["constant_groups"]
            total["kl_sum"] += objective["kl"]
        results[arm] = total
    if smoke:
        for name in ("batch.json", "originals.json"):
            location = f"update-000/originals/{name}"
            require(file_sha(root / "train-verifier-a" / location)
                    == file_sha(root / "train-keys-a" / location), f"Matched GPU smoke differs: {name}")
        require(all(row["reward_mismatches"] == 0 for row in results.values()), "Live key parity smoke failed")
    return results


def score(root):
    from tools.student_rlvr_rank.evaluation import bootstrap
    from tools.student_rollout_screen.runner import grade

    require(os.environ.get("CUDA_VISIBLE_DEVICES") == "", "CPU-only scoring")
    plan, spec, packets = prepared(root)
    with replay._locked(root / ".score"):
        captures = {}
        identities = {}
        for arm, gpu in plan["eval_gpus"].items():
            identity, _ = checkpoint(root, arm, plan)
            folder = root / f"eval-{arm}"
            binding = {"plan_sha256": file_sha(root / "plan.json"), "arm": arm,
                       "adapter_sha256": identity, "gpu_uuid": GPU_UUIDS[gpu]}
            captures[arm] = verify_capture(folder, plan, binding, spec)
            identities[arm] = file_sha(folder / "complete.json")
        audit = training_audit(root, plan, spec, packets)
        tokenizer = device_profile.tokenizer(device_profile.parent())
        report = {}
        draws = plan["draws_per_case"]
        fields = ("correct", "parsed", "truncated", "length")
        for cohort, (partition, _) in COHORTS.items():
            groups = plan["holdout"][cohort]
            refs = {r.public.example_id: r for r in load_reference_examples(
                DATASET, expected_content_sha256=plan["dataset_sha256"], partition=partition
            )}
            per_case = {}
            for arm, sequences in captures.items():
                counts = []
                for group in groups:
                    eid = group["example_id"]
                    ref = refs[eid]
                    require(ref.public.prompt == group["public_prompt"], "Frozen holdout prompt differs")
                    rows = [grade(ref, group, draw, sequences[eid, draw], arm, tokenizer, spec["settings"])
                            for draw in range(draws)]
                    counts.append({key: sum(row[key] for row in rows) for key in fields})
                per_case[arm] = counts

            def compare(before, after):
                complete = [right - left for left, right in zip(before, after, strict=True)]
                return {"difference": sum(complete) / (len(groups) * draws),
                        "case_bootstrap_95": bootstrap(complete, plan["bootstrap"])}

            exact = {arm: [row["correct"] for row in rows] for arm, rows in per_case.items()}
            keys_mean = [sum(row) / 3 for row in zip(*(exact[arm] for arm in ("keys-a", "keys-b", "keys-c")), strict=True)]
            report[cohort] = {
                "cases": len(groups), "draws_per_arm": len(groups) * draws,
                "arms": {arm: {key: sum(row[key] for row in rows) for key in fields}
                         for arm, rows in per_case.items()},
                "contrasts": {
                    **{f"{arm}-minus-base": compare(exact["base"], values)
                       for arm, values in exact.items() if arm != "base"},
                    "mean-of-key-seeds-minus-base": compare(exact["base"], keys_mean),
                    "keys-a-minus-verifier-a": compare(exact["verifier-a"], exact["keys-a"]),
                    "keys-b-minus-format-b": compare(exact["format-b"], exact["keys-b"]),
                },
            }
        confirm(root / "report.json", {
            "version": VERSION, "plan_sha256": file_sha(root / "plan.json"),
            "capture_manifest_sha256": identities, "training_audit": audit, "cohorts": report,
        })
        print(report, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    for action in ("freeze", "smoke", "train", "parity", "capture", "score"):
        stage = commands.add_parser(action)
        stage.add_argument("root", type=Path)
        if action in ("smoke", "train"):
            stage.add_argument("arm", choices=RUNS)
        if action == "capture":
            stage.add_argument("arm", choices=EVAL_GPUS)
    args = parser.parse_args()
    root = args.root.resolve()
    if args.action == "freeze":
        freeze(root)
    elif args.action in ("smoke", "train"):
        train(root, args.arm, smoke=args.action == "smoke")
    elif args.action == "capture":
        capture(root, args.arm)
    elif args.action == "score":
        score(root)
    else:
        plan, spec, packets = prepared(root)
        result = training_audit(root, plan, spec, packets, smoke=True)
        confirm(root / "smoke-parity.json", result)
        print(result, flush=True)


if __name__ == "__main__":
    main()
