"""Two supervised rollout processes, then separately granted CPU grading."""

from __future__ import annotations

import argparse
import os
import signal
import subprocess
import sys
import time
from collections import Counter
from contextlib import ExitStack
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from tools.student_feasibility import runtime_14b_r3 as native
from tools.student_rl14b import runtime
from tools.student_rl14b.contracts import Slot, digest, file_sha
from tools.student_rlvr16 import protocol as p
from tools.student_rollout_screen import pairing
from tools.student_rollout_screen import protocol as plan
from tools.student_rollout_screen.device import GPU_UUIDS, require_headroom, require_logical_device

PARENT_PID = "RLVR_TRAIN_SCREEN_SUPERVISOR"


def occupancy(uuid: str) -> dict[str, Any]:
    def query(fields: str) -> str:
        return subprocess.check_output(
            ["nvidia-smi", "-i", uuid, fields, "--format=csv,noheader,nounits"],
            text=True,
            timeout=20,
        ).strip()

    return dict(
        gpu=query("--query-gpu=uuid,memory.free"),
        compute=query("--query-compute-apps=pid,used_gpu_memory"),
    )


def seal_marker(spec: dict[str, Any]) -> pairing.Markers:
    return pairing.Markers(spec["open_id"], tuple(spec["close_ids"]))


def keys(spec: dict[str, Any], gpu: str) -> list[tuple[str, int, int, int]]:
    return [
        (row["example_id"], i, seed, tail)
        for row in spec["groups"]
        if row["gpu_uuid"] == gpu
        for i, (seed, tail) in enumerate(row["seed_pairs"])
    ]


def worker(grant_path: Path, index: int) -> None:
    if os.environ.get(PARENT_PID) != str(os.getppid()):
        raise ValueError("use the bounded two-worker supervisor")
    _, spec = plan.admit(grant_path, "generate")
    out = p.path(spec["output"]) / f"gpu{index}"
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    uuid = GPU_UUIDS[index]
    packets = plan.read(
        plan.pin(grant_path.parent / "public-packets.json", spec["public_packets_sha256"])
    )
    out.mkdir(mode=0o700)
    start = time.monotonic()
    seen = occupancy(uuid)
    p.save(out / "launch-occupancy.json", seen)
    require_headroom(uuid, visible, seen["gpu"])
    import torch

    count = torch.cuda.device_count()
    props = torch.cuda.get_device_properties(0) if count == 1 else None
    require_logical_device(
        uuid, count, str(props.uuid) if props else "", torch.cuda.is_bf16_supported()
    )
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = False
    torch.use_deterministic_algorithms(False)
    torch.cuda.reset_peak_memory_stats()
    base = plan.parent()
    snapshot = p.path(spec["snapshot"])
    audit = plan.read(plan.pin(p.path(plan.MODEL_AUDIT), base["inputs_sha256"][plan.MODEL_AUDIT]))
    p.require(
        snapshot == Path(audit["snapshot"]) and snapshot.name == native.REVISION, "exact cache"
    )
    for item in audit["files"]:
        plan.pin(snapshot / item["name"], item["sha256"])
    for file in runtime.input_paths()[-2:]:
        plan.pin(file, base["inputs_sha256"][str(file.relative_to(p.ROOT))])
    args = SimpleNamespace(snapshot=snapshot, adapter=runtime.INITIAL_DIR, output=out)
    _, model, tokenizer = native.load_runtime(args, trainable=False)
    model.eval()
    model.requires_grad_(False)
    p.require(
        native.adapter_state_hash(model) == spec["initial_adapter"]
        and pairing.markers(tokenizer) == seal_marker(spec),
        "exact a56 and native markers",
    )

    def deadline() -> None:
        if time.monotonic() - start >= plan.ACTIVE_SECONDS:
            raise TimeoutError("3h worker safe cap")

    draw = pairing.hf_draw(torch, model, deadline)
    points: list[dict[str, Any]] = []
    native.checkpoint(torch, out, "loaded", points)
    print(f"GPU {index}: pinned runtime loaded", flush=True)
    for slot, (eid, sample, seed, tail) in enumerate(keys(spec, uuid)):
        deadline()
        prompt = tuple(packets[eid]["prompt_ids"])
        pair = pairing.paired(prompt, seed, tail, seal_marker(spec), draw)
        pairing.tokens(pair, prompt, seal_marker(spec), spec["settings"])
        p.save(
            out / f"pair-{slot:02d}.json",
            dict(
                key=[eid, sample, seed, tail],
                pair=asdict(pair),
            ),
        )
        native.checkpoint(torch, out, f"pair-{slot:02d}", points)
        p.save(out / f"occupancy-{slot:02d}.json", occupancy(uuid))
        print(f"GPU {index}: saved {slot + 1}/12 pairs", flush=True)
    deadline()
    p.require(native.adapter_state_hash(model) == runtime.INITIAL, "frozen adapter changed")
    p.save(
        out / "complete.json",
        dict(
            protocol_sha256=file_sha(grant_path.parent / "protocol.json"),
            generation_grant_sha256=file_sha(grant_path),
            gpu_uuid=uuid,
            pairs={f.name: file_sha(f) for f in sorted(out.glob("pair-*.json"))},
            optimizer_steps=0,
            backwards=0,
        ),
    )


def launch(grant_path: Path) -> int:
    _, spec = plan.admit(grant_path, "generate")
    root = p.path(spec["output"])
    root.mkdir(mode=0o700)
    deadline = time.monotonic() + plan.HARD_SECONDS
    processes: dict[str, subprocess.Popen] = {}
    timeouts = []
    with ExitStack() as stack:
        try:
            for idx, uuid in enumerate(GPU_UUIDS):
                env = dict(
                    os.environ,
                    CUDA_VISIBLE_DEVICES=uuid,
                    HF_HUB_OFFLINE="1",
                    TRANSFORMERS_OFFLINE="1",
                    TOKENIZERS_PARALLELISM="false",
                    **{PARENT_PID: str(os.getpid())},
                )
                argv = [
                    sys.executable,
                    "-B",
                    "-u",
                    "-m",
                    __spec__.name,
                    "worker",
                    str(grant_path.relative_to(p.ROOT)),
                    "--gpu",
                    str(idx),
                ]
                log = stack.enter_context((root / f"gpu{idx}.log").open("xb"))
                processes[uuid] = subprocess.Popen(
                    argv,
                    start_new_session=True,
                    env=env,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                )
            for uuid, child in processes.items():
                try:
                    child.wait(timeout=max(0.0, deadline - time.monotonic()))
                except subprocess.TimeoutExpired:
                    timeouts.append(uuid)
        finally:
            for child in processes.values():
                if child.poll() is None:
                    try:
                        os.killpg(child.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    child.wait()
            exits = {uuid: child.returncode for uuid, child in processes.items()}
            p.save(
                root / "launcher-exit.json",
                dict(
                    returncodes=exits,
                    hard_timeout=timeouts,
                    generation_grant_sha256=file_sha(grant_path),
                    protocol_sha256=file_sha(grant_path.parent / "protocol.json"),
                ),
            )
    return 0 if exits == dict.fromkeys(GPU_UUIDS, 0) and not timeouts else 1


def merged(
    out: Path, spec: dict[str, Any], spec_sha: str, gpu_grant_sha: str, packets: dict[str, Any]
) -> list[tuple[tuple[Any, ...], tuple[int, ...], tuple[int, ...], bool]]:
    completion = plan.read(out / "launcher-exit.json")
    p.require(
        completion
        == dict(
            returncodes=dict.fromkeys(GPU_UUIDS, 0),
            hard_timeout=[],
            generation_grant_sha256=gpu_grant_sha,
            protocol_sha256=spec_sha,
        ),
        "both launcher exits must be successful",
    )
    result = []
    for index, uuid in enumerate(GPU_UUIDS):
        shard = out / f"gpu{index}"
        complete = plan.read(shard / "complete.json")
        expected = keys(spec, uuid)
        files = {f"pair-{i:02d}.json" for i in range(len(expected))}
        p.require(
            len(expected) == 12
            and complete
            == dict(
                protocol_sha256=spec_sha,
                generation_grant_sha256=gpu_grant_sha,
                gpu_uuid=uuid,
                pairs=complete["pairs"],
                optimizer_steps=0,
                backwards=0,
            )
            and set(complete["pairs"]) == files
            and {f.name for f in shard.glob("pair-*.json")} == files,
            "exact complete shard",
        )
        for file, key in zip(sorted(files), expected, strict=True):
            row = plan.read(plan.pin(shard / file, complete["pairs"][file]))
            p.require(tuple(row["key"]) == key, "exact shard/slot/seed order")
            pair = row["pair"]
            item = pairing.Pair(
                tuple(pair["prefix"]),
                tuple(pair["native_tail"]),
                None if pair["reserved_tail"] is None else tuple(pair["reserved_tail"]),
            )
            seq = pairing.tokens(
                item, tuple(packets[key[0]]["prompt_ids"]), seal_marker(spec), spec["settings"]
            )
            result.append((key, *seq, item.reserved_tail is not None))
    p.require(len(result) == len({key for key, *_ in result}) == 24, "exact 24-pair merge")
    return result


def grade(
    ref: Any,
    group: dict[str, Any],
    sample: int,
    sequence: tuple[int, ...],
    arm: str,
    tokenizer: Any,
    settings: dict[str, Any],
) -> dict[str, Any]:
    from cmt_rl.rewards import verifier_reward
    from cmt_verifier.contracts import CompletionInput
    from cmt_verifier.worker import verify_series
    from tools.student_rl14b_live.rollouts import request_for

    evidence = native.completion_ids(list(sequence), settings)
    raw = tokenizer.decode(
        evidence["ids"],
        skip_special_tokens=False,
        clean_up_tokenization_spaces=False,
    ).encode()
    sid = digest([plan.VERSION, group["example_id"], sample, arm])
    slot = Slot(
        sid,
        group["leakage_group_id"],
        group["family"],
        sample,
        group["example_id"],
        sid,
        (),
        sequence,
        evidence["truncated"],
        group["seed_pairs"][sample][0],
    )
    request = request_for(ref, slot)
    result = verify_series(request, CompletionInput(raw=raw, truncated=evidence["truncated"]))
    reward = verifier_reward(result)
    p.require(
        result.request_digest == request.digest()
        and reward.state == "ready"
        and (result.request_id, result.problem_id, result.group_id, result.sample_id)
        == (slot.request_id, slot.problem_id, slot.group_id, str(slot.sample)),
        "typed verifier unavailable or identity mismatch",
    )
    return dict(
        correct=int(reward.score == 1.0),
        parsed=result.status in ("correct", "incorrect"),
        truncated=evidence["truncated"],
        completed=evidence["terminated_by_eos"],
        length=len(sequence),
    )


def summarize(rows: list[tuple[str, str, dict[str, Any], dict[str, Any]]]) -> dict[str, Any]:
    p.require(
        len(rows) == 24 and all(n == 4 for n in Counter(g for _, g, *_ in rows).values()),
        "exact 24 scored slots in six G4 groups",
    )
    output = {}
    for family in ("all", "p1", "sw", "normal_order"):
        subset = [row for row in rows if family in ("all", row[0])]
        section = dict(
            pairs=len(subset),
            wins=sum(r["correct"] > n["correct"] for _, _, n, r in subset),
            losses=sum(r["correct"] < n["correct"] for _, _, n, r in subset),
        )
        for arm, i in (("split_control", 2), ("reserved", 3)):
            items = [row[i] for row in subset]
            section[arm] = {
                key: sum(x[key] for x in items)
                for key in ("correct", "parsed", "truncated", "completed")
            }
            section[arm]["mean_tokens"] = sum(x["length"] for x in items) / len(items)
            section[arm]["mixed_groups"] = sum(
                len({row[i]["correct"] for row in subset if row[1] == gid}) > 1
                for gid in {row[1] for row in subset}
            )
        output[family] = section
    return output


def score(grant_path: Path) -> None:
    p.require(os.environ.get("CUDA_VISIBLE_DEVICES") == "", "CPU scoring requires hidden CUDA")
    grant, spec = plan.admit(grant_path, "score")
    run = p.path(spec["output"])
    out = run / "aggregate.json"
    p.require(not out.exists(), "no overwrite or rescore")
    gpu_grant = grant_path.parent / "generate.approved.json"
    plan.pin(gpu_grant, grant["generation_grant_sha256"])
    plan.admit(gpu_grant, "generate")
    plan.pin(run / "launcher-exit.json", grant["launcher_exit_sha256"])
    p.require(
        set(grant["shard_completion_sha256"]) == set(GPU_UUIDS), "exact shard completion pins"
    )
    for index, uuid in enumerate(GPU_UUIDS):
        plan.pin(run / f"gpu{index}/complete.json", grant["shard_completion_sha256"][uuid])
    packets = plan.read(
        plan.pin(grant_path.parent / "public-packets.json", spec["public_packets_sha256"])
    )
    originals = merged(
        run, spec, grant["protocol_sha256"], grant["generation_grant_sha256"], packets
    )
    manifest, groups, _ = plan.metadata()
    p.require(groups == spec["groups"], "exact TRAIN selections before reference access")
    public = plan.selected_rows(manifest, groups)
    tokenizer = plan.tokenizer(plan.parent())
    p.require(pairing.markers(tokenizer) == seal_marker(spec), "pinned scoring markers")
    private = plan.selected_rows(manifest, groups, private=True)

    from cmt_rl.dataset_sealed import _check_reference_identity
    from cmt_rl.dataset_sealed_protocol import ReferenceExample

    group_of = {row["example_id"]: row for row in groups}
    scored = []
    for (eid, sample, *_), control, reserved, _ in originals:
        group = group_of[eid]
        _check_reference_identity(public[eid], private[eid])
        p.require(
            public[eid].prompt == packets[eid]["public_prompt"], "exact public prompt binding"
        )
        ref = ReferenceExample(public=public[eid], private=private[eid])
        a = grade(ref, group, sample, control, "split_control", tokenizer, spec["settings"])
        b = (
            a
            if reserved == control
            else grade(ref, group, sample, reserved, "reserved", tokenizer, spec["settings"])
        )
        scored.append((group["family"], group["leakage_group_id"], a, b))
    p.save(
        out,
        dict(
            status="complete_descriptive_only",
            protocol_sha256=grant["protocol_sha256"],
            score_grant_sha256=file_sha(grant_path),
            statistics=summarize(scored),
            intervened_pairs=sum(injected for *_, injected in originals),
            identical_pairs=sum(a == b for _, a, b, _ in originals),
        ),
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "launch", "worker", "score"))
    parser.add_argument("path")
    parser.add_argument("--gpu", type=int, choices=(0, 1))
    args = parser.parse_args()
    os.umask(0o077)
    loc = p.path(args.path)
    try:
        if args.stage == "freeze":
            plan.freeze(loc)
        elif args.stage == "launch":
            p.require(loc.name == "generate.approved.json", "exact generation grant filename")
            return launch(loc)
        elif args.stage == "worker":
            worker(loc, args.gpu)
        else:
            p.require(loc.name == "score.approved.json", "exact CPU score grant filename")
            score(loc)
    except Exception as error:
        print(f"{args.stage} stopped: {type(error).__name__}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
