"""Generate only reserved T14 draws and reduce after both shards exit cleanly."""

from __future__ import annotations

import argparse
import os
import sys
import time
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from types import FunctionType, SimpleNamespace
from typing import Any

from tools.student_feasibility import runtime_14b_r3 as native
from tools.student_p1_difficulty import protocol as plan
from tools.student_rl14b import runtime
from tools.student_rl14b.contracts import file_sha
from tools.student_rlvr16 import protocol as p
from tools.student_rollout_screen import pairing
from tools.student_rollout_screen import protocol as prior
from tools.student_rollout_screen import runner as accepted
from tools.student_rollout_screen.device import GPU_UUIDS, require_headroom, require_logical_device


@dataclass(frozen=True)
class Draw:
    prefix: tuple[int, ...]
    tail: tuple[int, ...] = ()


def inserted(
    prefix: tuple[int, ...], prompt: tuple[int, ...], marker: pairing.Markers
) -> tuple[int, ...]:
    return marker.close if pairing.open_at_split(prompt, prefix, marker) else ()


def reserved(
    prompt: tuple[int, ...], seed: int, tail_seed: int, marker: pairing.Markers, generate: Any
) -> Draw:
    prefix = generate(prompt, pairing.SPLIT, seed)
    pairing.checked(prefix, pairing.SPLIT)
    if prefix[-1] in pairing.EOS:
        return Draw(prefix)
    close = inserted(prefix, prompt, marker)
    tail = generate(prompt + prefix + close, pairing.RESERVE - len(close), tail_seed)
    pairing.checked(tail, pairing.RESERVE - len(close))
    return Draw(prefix, tail)


def sequence(draw: Draw, prompt: tuple[int, ...], spec: dict[str, Any]) -> tuple[int, ...]:
    pairing.checked(draw.prefix, pairing.SPLIT)
    if draw.prefix[-1] in pairing.EOS:
        p.require(not draw.tail, "early EOS prohibits tail")
        return draw.prefix
    close = inserted(draw.prefix, prompt, accepted.seal_marker(spec))
    pairing.checked(draw.tail, pairing.RESERVE - len(close))
    combined = draw.prefix + close + draw.tail
    native.completion_ids(list(combined), spec["settings"])
    return combined


def launch(grant_path: Path) -> int:
    # Keep the prior hard-cap supervisor intact; only bind the new admission and worker module.
    fn = accepted.launch
    scope = dict(fn.__globals__, plan=plan, __spec__=SimpleNamespace(name=__spec__.name))
    return FunctionType(fn.__code__, scope)(grant_path)


def worker(grant_path: Path, index: int) -> None:
    p.require(os.environ.get(accepted.PARENT_PID) == str(os.getppid()), "use bounded supervisor")
    _, spec = plan.admit(grant_path, "generate")
    out = p.path(spec["output"]) / f"gpu{index}"
    packets = prior.read(
        prior.pin(grant_path.parent / "public-packets.json", spec["public_packets_sha256"])
    )
    uuid = GPU_UUIDS[index]
    out.mkdir(mode=0o700)
    start = time.monotonic()
    seen = accepted.occupancy(uuid)
    p.save(out / "launch-occupancy.json", seen)
    require_headroom(uuid, os.environ.get("CUDA_VISIBLE_DEVICES", ""), seen["gpu"])
    import torch

    count = torch.cuda.device_count()
    p.require(count == 1, "one visible device")
    require_logical_device(
        uuid, count, str(torch.cuda.get_device_properties(0).uuid), torch.cuda.is_bf16_supported()
    )
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = False
    torch.use_deterministic_algorithms(False)
    torch.cuda.reset_peak_memory_stats()
    base = prior.parent()
    snapshot = p.path(spec["snapshot"])
    audit = prior.read(
        prior.pin(p.path(prior.MODEL_AUDIT), base["inputs_sha256"][prior.MODEL_AUDIT])
    )
    p.require(
        snapshot == Path(audit["snapshot"]) and snapshot.name == native.REVISION, "exact cache"
    )
    for item in audit["files"]:
        prior.pin(snapshot / item["name"], item["sha256"])
    for item in runtime.input_paths()[-2:]:
        prior.pin(item, base["inputs_sha256"][str(item.relative_to(p.ROOT))])
    _, model, tok = native.load_runtime(
        SimpleNamespace(snapshot=snapshot, adapter=runtime.INITIAL_DIR, output=out),
        trainable=False,
    )
    model.requires_grad_(False)
    model.eval()
    marker = pairing.markers(tok)
    p.require(
        native.adapter_state_hash(model) == spec["initial_adapter"]
        and marker == accepted.seal_marker(spec),
        "pinned a56 and reservation markers",
    )

    def deadline() -> None:
        if time.monotonic() - start >= plan.ACTIVE_SECONDS:
            raise TimeoutError("3h active GPU ceiling")

    draw = pairing.hf_draw(torch, model, deadline)
    points: list[dict[str, Any]] = []
    native.checkpoint(torch, out, "loaded", points)
    for i, key in enumerate(accepted.keys(spec, uuid)):
        eid, _, seed, tail = key
        prompt = tuple(packets[eid]["prompt_ids"])
        item = reserved(prompt, seed, tail, marker, draw)
        sequence(item, prompt, spec)
        p.save(out / f"draw-{i:02d}.json", dict(key=list(key), draw=asdict(item)))
        native.checkpoint(torch, out, f"draw-{i:02d}", points)
        p.save(out / f"occupancy-{i:02d}.json", accepted.occupancy(uuid))
        print(f"GPU {index}: saved {i + 1}/16", flush=True)
    deadline()
    p.require(native.adapter_state_hash(model) == runtime.INITIAL, "frozen adapter changed")
    p.save(
        out / "complete.json",
        dict(
            protocol_sha256=file_sha(grant_path.parent / "protocol.json"),
            generation_grant_sha256=file_sha(grant_path),
            gpu_uuid=uuid,
            draws={f.name: file_sha(f) for f in sorted(out.glob("draw-*.json"))},
            optimizer_steps=0,
            backwards=0,
        ),
    )


def merged(
    run: Path, spec: dict[str, Any], grant: dict[str, Any], packets: dict[str, Any]
) -> list[tuple[str, int, tuple[int, ...]]]:
    joined = []
    proto, gen = grant["protocol_sha256"], grant["generation_grant_sha256"]
    completion = prior.read(prior.pin(run / "launcher-exit.json", grant["launcher_exit_sha256"]))
    p.require(
        completion
        == dict(
            returncodes=dict.fromkeys(GPU_UUIDS, 0),
            hard_timeout=[],
            generation_grant_sha256=gen,
            protocol_sha256=proto,
        ),
        "both launcher exits must be clean",
    )
    p.require(set(grant["shard_completion_sha256"]) == set(GPU_UUIDS), "exact shard receipt pins")
    for index, uuid in enumerate(GPU_UUIDS):
        shard = run / f"gpu{index}"
        complete = prior.read(
            prior.pin(shard / "complete.json", grant["shard_completion_sha256"][uuid])
        )
        keys = accepted.keys(spec, uuid)
        files = {f"draw-{i:02d}.json" for i in range(16)}
        p.require(
            len(keys) == 16
            and complete
            == dict(
                protocol_sha256=proto,
                generation_grant_sha256=gen,
                gpu_uuid=uuid,
                optimizer_steps=0,
                backwards=0,
                draws=complete["draws"],
            )
            and set(complete["draws"]) == files
            and {f.name for f in shard.glob("draw-*.json")} == files,
            "exact complete GPU shard",
        )
        for name, key in zip(sorted(files), keys, strict=True):
            row = prior.read(prior.pin(shard / name, complete["draws"][name]))
            p.require(tuple(row["key"]) == key, "exact draw order, group and seeds")
            eid, sample, *_ = key
            saved = row["draw"]
            p.require(set(saved) == {"prefix", "tail"}, "reserved-only draw schema")
            item = Draw(tuple(saved["prefix"]), tuple(saved["tail"]))
            joined.append((eid, sample, sequence(item, tuple(packets[eid]["prompt_ids"]), spec)))
    p.require(len(joined) == len({(e, i) for e, i, _ in joined}) == 32, "exact 32 draws")
    return joined


def summarize(rows: list[tuple[str, str, dict[str, Any]]]) -> dict[str, Any]:
    results = {}
    p.require(len(rows) == 32, "exact 32 grades")
    for stratum in plan.STRATA:
        selected = [(group, grade) for key, group, grade in rows if key == stratum]
        draws = Counter(group for group, _ in selected)
        p.require(
            len(selected) == 16 and len(draws) == 4 and set(draws.values()) == {4},
            "exact four G4 groups per stratum",
        )
        successes = [sum(x["correct"] for g, x in selected if g == group) for group in draws]
        results[stratum] = dict(
            draws=16,
            groups=4,
            groups_by_successes={str(n): successes.count(n) for n in range(5)},
            mixed_groups=sum(0 < n < 4 for n in successes),
            **{
                k: sum(x[k] for _, x in selected)
                for k in ("correct", "parsed", "truncated", "completed")
            },
        )
    return results


def score(grant_path: Path) -> None:
    p.require(os.environ.get("CUDA_VISIBLE_DEVICES") == "", "CPU score requires hidden CUDA")
    grant, spec = plan.admit(grant_path, "score")
    run = p.path(spec["output"])
    target = run / "aggregate.json"
    p.require(not target.exists(), "no rescore")
    gen = prior.pin(grant_path.parent / "generate.approved.json", grant["generation_grant_sha256"])
    plan.admit(gen, "generate")
    packets = prior.read(
        prior.pin(grant_path.parent / "public-packets.json", spec["public_packets_sha256"])
    )
    outputs = merged(run, spec, grant, packets)
    manifest, groups, _, _ = plan.inputs()
    p.require(groups == spec["groups"], "exact TRAIN selection before reference access")
    public = prior.selected_rows(manifest, groups)
    tok = prior.tokenizer(prior.parent())
    p.require(pairing.markers(tok) == accepted.seal_marker(spec), "exact scoring markers")
    refs = prior.selected_rows(manifest, groups, private=True)

    from cmt_rl.dataset_sealed import _check_reference_identity
    from cmt_rl.dataset_sealed_protocol import ReferenceExample

    by_id = {g["example_id"]: g for g in groups}
    scored = []
    for eid, sample, ids in outputs:
        group = by_id[eid]
        _check_reference_identity(public[eid], refs[eid])
        p.require(public[eid].prompt == packets[eid]["public_prompt"], "bound public TRAIN prompt")
        reference = ReferenceExample(public=public[eid], private=refs[eid])
        result = accepted.grade(reference, group, sample, ids, "reserved", tok, spec["settings"])
        scored.append((group["predicate"], group["leakage_group_id"], result))
    p.save(
        target,
        dict(
            status="complete_descriptive_only",
            arm="reserved",
            by_stratum=summarize(scored),
            optimizer_steps=0,
            backwards=0,
            protocol_sha256=grant["protocol_sha256"],
            score_grant_sha256=file_sha(grant_path),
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
            p.require(loc.name == "generate.approved.json", "approved generation path")
            return launch(loc)
        elif args.stage == "worker":
            worker(loc, args.gpu)
        else:
            p.require(loc.name == "score.approved.json", "approved scoring path")
            score(loc)
    except Exception as exc:
        print(f"{args.stage} stopped: {type(exc).__name__}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
