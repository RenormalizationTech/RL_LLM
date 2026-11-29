"""Two-worker coordination and selected-reference scoring boundaries."""

from __future__ import annotations

import os
import signal
import subprocess
import time
from collections.abc import Callable
from contextlib import ExitStack
from dataclasses import asdict
from pathlib import Path
from typing import Any

from tools.student_p1_difficulty.runner import reserved, sequence
from tools.student_rl14b import runtime, state
from tools.student_rl14b.contracts import file_sha
from tools.student_rlvr16 import protocol as p
from tools.student_rlvr_reserved import admission, evaluation, selection, training, trajectories
from tools.student_rollout_screen import protocol as prior
from tools.student_rollout_screen.runner import keys


def supervise(
    out: Path,
    commands: dict[str, tuple[list[str], dict[str, str]]],
    pins: dict[str, Any],
    hard_seconds: int = selection.HARD_SECONDS,
) -> int:
    """Wait for owned children; preserve exit evidence even after partial startup."""
    p.require(tuple(commands) == prior.GPU_UUIDS, "exact device-isolated worker inventory")
    p.save(
        out / "launch.json",
        dict(
            **pins,
            hard_seconds=hard_seconds,
            start_ns=time.time_ns(),
            workers={uuid: argv for uuid, (argv, _) in commands.items()},
        ),
    )
    procs: dict[str, subprocess.Popen] = {}
    end = time.monotonic() + hard_seconds
    hard = []
    with ExitStack() as stack:
        try:
            for gpu, (uuid, (argv, env)) in enumerate(commands.items()):
                log = stack.enter_context((out / f"gpu{gpu}.log").open("xb"))
                procs[uuid] = subprocess.Popen(
                    argv,
                    env=env,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
            while True:
                state = {uuid: proc.poll() for uuid, proc in procs.items()}
                if all(code is not None for code in state.values()):
                    break
                if time.monotonic() >= end:
                    hard = [uuid for uuid, code in state.items() if code is None]
                    break
                if any(code not in (None, 0) for code in state.values()):
                    break
                time.sleep(0.2)
        finally:
            for proc in procs.values():
                if proc.poll() is None:
                    try:
                        os.killpg(proc.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                proc.wait()
            codes = {uuid: proc.returncode for uuid, proc in procs.items()}
            p.save(out / "launcher-exit.json", dict(**pins, returncodes=codes, hard_timeout=hard))
    return int(bool(hard) or codes != dict.fromkeys(prior.GPU_UUIDS, 0))


def wait_for(path: Path, check: Callable[[], None]) -> dict[str, Any]:
    while True:
        check()
        if path.is_file():
            p.require(not path.is_symlink(), "owned atomic receipt")
            return prior.read(path)
        time.sleep(0.2)


def current_request(request: dict[str, Any], index: int, soft_end: float) -> None:
    now = time.monotonic()
    expiry = request["expires_at"]
    p.require(
        request["update"] == index
        and type(expiry) is float
        and now < expiry <= min(soft_end, now + selection.UPDATE_SECONDS),
        "expired or stale shared-clock rollout request",
    )


def owner_loop(
    owner: training.Owner,
    out: Path,
    schedule: list[list[dict[str, Any]]],
    packets: dict[str, Any],
    tokenizer: Any,
    settings: dict[str, Any],
    draw_factory: Callable[[Callable[[], None]], Any],
    reference_loader: Callable[..., Any],
    *,
    memory: Callable[[str], None],
) -> list[dict[str, Any]]:
    reports = []
    for index in range(owner.position.next_update, len(schedule)):
        owner.deadline.begin_update()
        expiry = min(owner.deadline.end, owner.deadline.update_end)
        exchange = out / f"request-{index:02d}"
        request = training.publish_policy(exchange, owner.position, owner.model, expiry)

        def check(request=request, index=index):
            current_request(request, index, owner.deadline.end)
            owner.deadline.check("on-policy-rollout")

        local = training.rollout_shard(
            request,
            0,
            schedule[index],
            packets,
            owner.model,
            draw_factory(check),
        )
        memory(f"rollout-{index:02d}")
        training.publish_ready(exchange / "gpu0.json", local)
        remote = wait_for(exchange / "gpu1.json", check)
        p.require(all(remote.get(k) == v for k, v in request.items()), "remote receipt freshness")
        report = owner.commit(
            out,
            request,
            schedule[index],
            packets,
            [local, remote],
            tokenizer,
            settings,
            lambda index=index: reference_loader(schedule[index]),
        )
        reports.append(report)
        memory(f"committed-{index:02d}")
        print(f"GPU 0 optimizer owner committed {index + 1}/{len(schedule)}", flush=True)
    return reports


def rollout_loop(
    model: Any,
    out: Path,
    schedule: list[list[dict[str, Any]]],
    packets: dict[str, Any],
    draw_factory: Callable[[Callable[[], None]], Any],
    soft_end: float,
    *,
    memory: Callable[[str], None],
) -> None:
    def soft():
        if time.monotonic() >= soft_end:
            raise TimeoutError("rollout worker soft deadline")

    for index, groups in enumerate(schedule):
        exchange = out / f"request-{index:02d}"
        request = wait_for(exchange / "request.json", soft)

        def check(request=request, index=index):
            current_request(request, index, soft_end)

        check()
        training.receive_policy(exchange, request, index, model)
        shard = training.rollout_shard(request, 1, groups, packets, model, draw_factory(check))
        memory(f"rollout-{index:02d}")
        check()
        training.publish_ready(exchange / "gpu1.json", shard)
        print(f"GPU 1 published update {index + 1}/{len(schedule)}", flush=True)


def selected_references(groups: list[dict[str, Any]], packets: dict[str, Any], scope: str):
    from cmt_rl.dataset_sealed import _check_reference_identity
    from cmt_rl.dataset_sealed_protocol import ReferenceExample

    manifest = admission.header()
    public = admission.selected_rows(manifest, groups, scope)
    private = admission.selected_rows(manifest, groups, scope, private=True)
    result = {}
    for eid, row in public.items():
        p.require(row.prompt == packets[eid]["public_prompt"], "packet/reference prompt identity")
        _check_reference_identity(row, private[eid])
        result[eid] = ReferenceExample(public=row, private=private[eid])
    return result


def make_eval_shard(
    out: Path,
    pin: dict[str, Any],
    gpu: int,
    groups: list[dict[str, Any]],
    packets: dict[str, Any],
    model: Any,
    generate: Any,
    memory: Callable[[str], None],
    spec: dict[str, Any],
) -> None:
    p.require(state.adapter_hash(model) == pin["adapter_sha256"], "exact evaluation adapter")
    model.eval()
    model.gradient_checkpointing_disable()
    expected = keys(
        {"groups": [dict(g, gpu_uuid=prior.GPU_UUIDS[g["gpu_index"]]) for g in groups]},
        prior.GPU_UUIDS[gpu],
    )
    p.require(len(expected) == 16, "exact evaluation shard")
    by_id = {g["example_id"]: g for g in groups}
    for index, key in enumerate(expected):
        eid, _, seed, tail = key
        evaluation.check_dev_packet(by_id[eid], packets[eid])
        prompt = tuple(packets[eid]["prompt_ids"])
        item = reserved(prompt, seed, tail, trajectories.MARKERS, generate)
        sequence(item, prompt, spec)
        p.save(out / f"draw-{index:02d}.json", dict(key=list(key), draw=asdict(item)))
        memory(f"draw-{index:02d}")
    p.require(state.adapter_hash(model) == pin["adapter_sha256"], "frozen eval adapter")
    p.save(
        out / "complete.json",
        dict(
            **pin,
            gpu_uuid=prior.GPU_UUIDS[gpu],
            draws={f.name: file_sha(f) for f in sorted(out.glob("draw-*.json"))},
            optimizer_steps=0,
            backwards=0,
        ),
    )


def validate_training(
    folder: Path, evidence: dict[str, Any], spec: dict[str, Any]
) -> dict[str, Any]:
    run = folder / "train"
    p.require(
        set(evidence) == {"grant", "launcher", "report", "manifest"}, "training evidence pins"
    )
    grant_path = prior.pin(folder / "train.approved.json", evidence["grant"])
    admission.admit(grant_path, "train")
    receipt = prior.read(prior.pin(run / "launcher-exit.json", evidence["launcher"]))
    p.require(
        receipt
        == dict(
            arm="train",
            adapter_sha256=runtime.INITIAL,
            grant_sha256=evidence["grant"],
            selection_sha256=spec["selection_sha256"],
            returncodes=dict.fromkeys(prior.GPU_UUIDS, 0),
            hard_timeout=[],
        ),
        "clean optimizer-owner and persistent worker exits",
    )
    report = prior.read(prior.pin(run / "report.json", evidence["report"]))
    p.require(
        report["status"] == "complete_16_reserved_updates"
        and report["optimizer_steps"] == 16
        and report["selection_sha256"] == spec["selection_sha256"],
        "exact completed train report",
    )
    output = run / "state-16"
    manifest = prior.read(prior.pin(output / "manifest.json", evidence["manifest"]))
    p.require(
        report["final_manifest_sha256"] == evidence["manifest"]
        and manifest["position"] == {"branch": "rlvr", "next_update": 16}
        and manifest["adapter_sha256"] == report["final_adapter_sha256"],
        "exact final16 checkpoint",
    )
    p.require(
        set(report["marker_sha256"]) == {f"complete-update-{i:02d}.json" for i in range(16)},
        "exact16 committed update markers",
    )
    for i in range(16):
        name = f"complete-update-{i:02d}.json"
        marker = prior.read(prior.pin(run / name, report["marker_sha256"][name]))
        state_dir = run / f"state-{i + 1}"
        p.require(
            marker["fully_saved_updates"] == i + 1
            and marker["state"] == str(state_dir.relative_to(p.ROOT))
            and marker["state_manifest_sha256"] == file_sha(state_dir / "manifest.json"),
            "durable state and marker binding",
        )
    prior.pin(output / "adapter.safetensors", manifest["files_sha256"]["adapter.safetensors"])
    return manifest
