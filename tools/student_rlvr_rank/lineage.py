"""Admission of immutable, contiguous committed prefixes across explicit attempts."""

from tools.student_rl14b.contracts import file_sha
from tools.student_rlvr16 import protocol as p
from tools.student_rollout_screen import protocol as io

from . import selection as s

ACTIONS = [
    "zero_grad_before",
    "16_manual_B1_backwards_complete",
    "outer_gradient_mean_once",
    "clip_after_mean",
    "AdamW_step",
    "zero_grad_after",
]


def attempt_dir(folder, stage, attempt):
    return folder / stage / f"a{attempt:03d}"


def attempt_grant(folder, stage, attempt):
    return folder / f"{stage}.a{attempt:03d}.approved.json"


def pins(path, stage, start, number):
    return dict(
        stage=stage,
        grant_sha256=file_sha(path),
        protocol_sha256=file_sha(path.parent / "protocol.json"),
        start=start,
        attempt=number,
    )


def bindings(folder, stage, spec):
    return dict(
        branch="rlvr",
        stage=stage,
        selection_sha256=spec["selection_sha256"],
        protocol_sha256=file_sha(folder / "protocol.json"),
    )


def commit_files(out, index):
    return (
        out / f"complete-update-{index:03d}.json",
        out / f"state-{index + 1:03d}",
        out / f"update-{index:03d}",
    )


def capture(folder, stage, number):
    out = attempt_dir(folder, stage, number)
    report = out / "report.json"
    return dict(
        grant=file_sha(attempt_grant(folder, stage, number)),
        exit=file_sha(out / "launcher-exit.json"),
        markers={f.name: file_sha(f) for f in sorted(out.glob("complete-update-*.json"))},
        report=file_sha(report) if report.exists() else None,
    )


def check_commits(out, markers, start, fixed, policy, reports, checkpoints):
    expected = {f"complete-update-{i:03d}.json" for i in range(start, start + len(markers))}
    p.require(
        start + len(markers) <= s.UPDATES
        and set(markers) == expected == {f.name for f in out.glob("complete-update-*.json")},
        "latest contiguous durable prefix",
    )
    for i in range(start, start + len(markers)):
        path, checkpoint, directory = commit_files(out, i)
        marker = io.read(io.pin(path, markers[path.name]))
        manifest_path = io.pin(checkpoint / "manifest.json", marker["manifest_sha256"])
        manifest = io.read(manifest_path)
        p.require(
            marker["position"] == i + 1
            and manifest["bindings"] == fixed
            and manifest["position"] == {"branch": "rlvr", "next_update": i + 1},
            "exact rank/state position",
        )
        report = io.read(io.pin(directory / "aggregate.json", marker["aggregate_sha256"]))
        actions = io.read(io.pin(directory / "actions.json", marker["actions_sha256"]))
        p.require(
            report["update"] == i
            and report["policy_sha256"] == policy
            and report["adapter_sha256"] == manifest["adapter_sha256"]
            and [r["kind"] for r in actions] == ACTIONS
            and all(r["update"] == i and r["branch"] == "rlvr" for r in actions)
            and actions[0]["adapter_sha256"] == policy
            and actions[-1]["adapter_sha256"] == manifest["adapter_sha256"]
            and actions[-1]["optimizer_sha256"] == manifest["optimizer_sha256"],
            "one AdamW commit and chained LoRA identity",
        )
        policy = manifest["adapter_sha256"]
        reports.append(report)
        checkpoints[i + 1] = (checkpoint, manifest)
    return policy


def history(folder, stage, evidence, spec, *, finished=False):
    """A reviewed prefix may restart only at its latest durable state, never a partial batch."""
    p.require(type(evidence) is list and len(evidence) <= s.UPDATES, "exact attempt list")
    fixed = bindings(folder, stage, spec)
    reports, checkpoints = [], {}
    initial = None
    policy = None
    for k, receipt in enumerate(evidence):
        n = k + 1
        p.require(set(receipt) == {"grant", "exit", "markers", "report"}, "exact attempt evidence")
        path = io.pin(attempt_grant(folder, stage, n), receipt["grant"])
        old = io.read(path)
        p.require(
            old["stage"] == stage
            and old["attempt"] == n
            and old["protocol_sha256"] == fixed["protocol_sha256"]
            and old["previous_attempts"] == evidence[:k]
            and old["allow_optimizer"] is True
            and old["execution_authority"] is True,
            "immutable predecessor grant chain",
        )
        out = attempt_dir(folder, stage, n)
        expected = pins(path, stage, len(reports), n)
        end = io.read(io.pin(out / "launcher-exit.json", receipt["exit"]))
        p.require(
            set(end) == set(expected) | {"returncodes", "hard_timeout"}
            and all(end[x] == v for x, v in expected.items())
            and set(end["returncodes"]) == set(spec["gpu_uuids"])
            and all(type(c) is int for c in end["returncodes"].values())
            and set(end["hard_timeout"]) <= set(spec["gpu_uuids"]),
            "owned attempt exited",
        )
        clean = not (any(end["returncodes"].values()) or end["hard_timeout"])
        last_completed = finished and k == len(evidence) - 1
        p.require(
            clean == last_completed and (receipt["report"] is not None) == last_completed,
            "only the last complete attempt may exit cleanly",
        )
        if receipt["markers"] or last_completed:
            rank = 8 if stage == "train-r8" else 32
            entries = [io.read(out / f"gpu{gpu}" / "rank-runtime.json") for gpu in (0, 1)]
            p.require(
                entries[0] == entries[1]
                and entries[0]["rank"] == rank
                and entries[0]["zero_b"] is True,
                "identical two-worker initial adapters",
            )
            init = entries[0]["adapter_sha256"]
            if initial is None:
                initial = policy = init
            p.require(
                init == initial and (rank != 8 or init == spec["initial_adapter_sha256"]),
                "stable zero-B initialization",
            )
        policy = check_commits(
            out, receipt["markers"], len(reports), fixed, policy, reports, checkpoints
        )
        if last_completed:
            report = io.read(io.pin(out / "report.json", receipt["report"]))
            remote = io.read(out / "gpu1/worker-report.json")
            p.require(
                len(reports) == s.UPDATES
                and report == summary(spec, reports, checkpoints, initial)
                and remote
                == dict(
                    backwards=0, optimizer_steps=0, rollout_shards=len(reports) - expected["start"]
                ),
                "exact clean completed rank and rollout-only peer",
            )
    p.require(
        (len(reports) == s.UPDATES) if finished else (len(reports) < s.UPDATES),
        "expected committed campaign position",
    )
    return reports, checkpoints, initial


def summary(spec, reports, checkpoints, initial):
    epochs = []
    for i in range(0, len(reports), s.EPOCH_UPDATES):
        rows = reports[i : i + s.EPOCH_UPDATES]
        epochs.append(
            dict(
                first_update=i + 1,
                last_update=i + len(rows),
                **{
                    k: sum(row[k] for row in rows)
                    for k in (
                        "correct",
                        "mixed_groups",
                        "truncated",
                        "inserted_close_count",
                        "policy_changed",
                        "generated_tokens",
                    )
                },
                groups_by_successes=[
                    sum(row["groups_by_successes"][j] for row in rows) for j in range(5)
                ],
                first_policy_sha256=rows[0]["policy_sha256"],
                last_adapter_sha256=rows[-1]["adapter_sha256"],
                mean_kl=sum(row["objective"]["kl"] for row in rows) / len(rows),
            )
        )
    return dict(
        status="complete_matched_rank_training",
        optimizer_steps=len(reports),
        selection_sha256=spec["selection_sha256"],
        initial_adapter_sha256=initial,
        epochs=epochs,
        checkpoints={
            str(i): dict(
                manifest_sha256=file_sha(checkpoints[i][0] / "manifest.json"),
                adapter_sha256=checkpoints[i][1]["adapter_sha256"],
            )
            for i in (s.MIDPOINT, s.UPDATES)
        },
    )


def final(folder, stage, evidence, spec):
    _, checkpoint, _ = history(folder, stage, evidence, spec, finished=True)
    path, manifest = checkpoint[s.UPDATES]
    adapter = io.pin(path / "adapter.safetensors", manifest["files_sha256"]["adapter.safetensors"])
    return adapter, manifest["adapter_sha256"]
