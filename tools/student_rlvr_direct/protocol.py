"""Freeze only a chat-template intervention on the accepted holdout."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from tools.sft_multifamily_eval import _thinking_open
from tools.student_rl14b import runtime
from tools.student_rl14b.contracts import file_sha
from tools.student_rlvr16 import protocol as p
from tools.student_rlvr_holdout import protocol as holdout
from tools.student_rlvr_reserved.trajectories import MARKERS
from tools.student_rollout_screen import pairing
from tools.student_rollout_screen import protocol as prior

VERSION = "student14b-internal-holdout-direct-v1"
OLD = "artifacts/student14b-rlvr16/reserved-holdout-cpu.1Fz5R4Qd/frozen"
ACCEPTED = "results/reviews/student14b_RLVR16_internal_holdout_result_v1.json"
ACCEPTED_SHA = "e1b82575d4f80fdb4c0416b8f81c6bcc188c4601f950e1c4325dc59dc3553681"
PINS = {
    "protocol.json": "498ce3c5d78fb470b33bbb77c693cd57ba827eb3667c4840e6068ab5bf890a54",
    "main.approved.json": "d6358cf0cce22d922154aac2f50f097d8e29716a6b2f3c8630d95de8e36ae214",
    "main/launcher-exit.json": "b9ddf09b38b0fd7643fd92fb6f9c27d5764f0b7c1abf9ffec58e858b107a8c24",
    "main/launch.json": "b10e47e847b742cad4d297292f64e8321d70b6532a6a1e5f6f75dfeb787bfed1",
    "main/gpu0/complete.json": "ef8c33c9a8cf0db0635ecde435f74aeae0c1609498235288a8f93544a7c236a7",
    "main/gpu1/complete.json": "6354b934ae11769995eb37ea6cb1757f590f13cffdb734b6d101d7d1f1b20373",
    "score/aggregate.json": "1da032517bdcc1df883c8518180e47a88d187ded0665c7176867d62e8fbd9af5",
    "score/exit.json": "df61495734008ea6aff5b6b44e986e55075e9c8f3c559083c06f584e31a4df8f",
    "score.approved.json": "e0323a8b5cb36211902ed3119d6378598fed75cf5e31b57a2cfad14c1d8a3eec",
}
PILOT = holdout.PILOT
CAP = {"direct": 4096}
HARD = 6 * 3600
SOFT = HARD - 900
SUFFIX = (151667, 271, 151668, 271)


def accepted() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    folder = p.path(OLD)
    evidence = {name: prior.read(prior.pin(folder / name, sha)) for name, sha in PINS.items()}
    spec = evidence["protocol.json"]
    score = evidence["score.approved.json"]
    result = evidence["score/aggregate.json"]
    review = prior.read(prior.pin(p.path(ACCEPTED), ACCEPTED_SHA))
    p.require(
        review["decision"] == "ACCEPTED_complete_descriptive_internal_holdout"
        and review["scoring"] == result
        and evidence["score/exit.json"]
        == dict(returncode=0, grant_sha256=PINS["score.approved.json"])
        and score["protocol_sha256"] == PINS["protocol.json"]
        and score["stages"]["main"]
        == dict(
            grant=PINS["main.approved.json"],
            launcher=PINS["main/launcher-exit.json"],
            completion={
                uuid: PINS[f"main/gpu{i}/complete.json"] for i, uuid in enumerate(prior.GPU_UUIDS)
            },
        ),
        "exact accepted holdout result and reused receipts",
    )
    packets = prior.read(prior.pin(folder / "public-packets.json", spec["packet_sha256"]))
    return spec, packets, result


def sources(old: dict[str, Any]) -> dict[str, str]:
    p.require(old["source_sha256"] == holdout.sources(), "frozen holdout dependencies")
    return old["source_sha256"] | {
        str(f.relative_to(p.ROOT)): file_sha(f) for f in sorted(Path(__file__).parent.glob("*.py"))
    }


def final_identity() -> dict[str, Any]:
    # The accepted holdout already verified training lineage. Verify its exact final
    # checkpoint without re-entering the retired training admission or corpus header.
    final = p.path(PILOT) / "train/state-16"
    manifest = prior.read(prior.pin(final / "manifest.json", holdout.PILOT_TRAIN["manifest"]))
    p.require(manifest["position"] == {"branch": "rlvr", "next_update": 16}, "exact final state")
    prior.pin(final / "adapter.safetensors", manifest["files_sha256"]["adapter.safetensors"])
    return manifest


def grant_shape(stage: str, sha: str, live: bool) -> dict[str, Any]:
    value = dict(
        version=VERSION,
        stage=stage,
        protocol_sha256=sha,
        review_sha256="PENDING",
        execution_authority=live,
        allow_gpu=live and stage == "direct",
        allow_holdout_train_references=live and stage == "score",
        allow_optimizer=False,
    )
    if stage == "score":
        value["direct"] = "PENDING"
    return value


def closed_prompt(ids: list[int] | tuple[int, ...]) -> bool:
    return tuple(ids[-len(SUFFIX) :]) == SUFFIX and not _thinking_open(
        list(ids), MARKERS.open_id, MARKERS.close[0]
    )


def prepare(out: Path) -> None:
    p.require(os.environ.get("CUDA_VISIBLE_DEVICES") == "", "CPU public packet prep")
    old, packets, _ = accepted()
    base = prior.parent()
    prior.interpreter(base)
    tok = prior.tokenizer(base)
    p.require(pairing.markers(tok) == MARKERS, "exact thinking markers")
    thinking = prior.read(prior.pin(p.path(prior.THINKING), base["inputs_sha256"][prior.THINKING]))
    output = {}
    for group in old["groups"]:
        eid = group["example_id"]
        ordinary = packets["ordinary"][eid]
        messages = prior.native.messages_for(ordinary["public_prompt"], thinking)
        ids = tok.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True, enable_thinking=True
        )
        p.require(ids == ordinary["prompt_ids"], "exact archived thinking-on chat template")
        direct = tok.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True, enable_thinking=False
        )
        p.require(tuple(direct) == tuple(ids) + SUFFIX, "only the native closed thinking suffix")
        output[eid] = dict(ordinary, prompt_ids=direct)
    p.require(len(output) == 32, "all 32 matched public packets")
    out.mkdir(mode=0o700)
    p.save(out / "public-packets.json", {"ordinary": output})
    p.save(
        out / "protocol.json",
        dict(
            version=VERSION,
            groups=old["groups"],
            settings=old["settings"],
            initial_adapter_sha256=old["initial_adapter_sha256"],
            final_adapter_sha256=old["final_adapter_sha256"],
            snapshot=old["snapshot"],
            output_counts={"direct": 128},
            cap=CAP,
            hard_seconds=HARD,
            soft_seconds=SOFT,
            reserve=256,
            enable_thinking=False,
            closed_suffix=list(SUFFIX),
            old_pins=PINS,
            accepted_result_sha256=ACCEPTED_SHA,
            source_sha256=sources(old),
            packet_sha256=file_sha(out / "public-packets.json"),
        ),
    )
    validate(out)
    p.require(
        final_identity()["adapter_sha256"] == old["final_adapter_sha256"],
        "exact final16 manifest and adapter hash",
    )
    for stage in ("direct", "score"):
        p.save(
            out / f"{stage}-grant.template.json",
            grant_shape(stage, file_sha(out / "protocol.json"), False),
        )


def admit(path: Path, stage: str) -> tuple[dict[str, Any], dict[str, Any]]:
    p.require(
        stage in ("direct", "score") and path.name == f"{stage}.approved.json",
        "separate exact stage grant",
    )
    grant = prior.read(path)
    folder = path.parent
    sha = file_sha(folder / "protocol.json")
    expected = grant_shape(stage, sha, True)
    for key, value in list(expected.items()):
        if value == "PENDING":
            p.require(grant.get(key) not in (None, value), "resolved stage pins")
            expected[key] = grant[key]
    p.require(
        grant.keys() == expected.keys()
        and all(type(grant[k]) is type(v) and grant[k] == v for k, v in expected.items()),
        "exact stage permissions",
    )
    review = prior.read(prior.pin(folder / "source.accepted.json", grant["review_sha256"]))
    p.require(
        review.get("decision") == "ACCEPTED_matched_direct_answer_holdout"
        and review.get("protocol_sha256") == sha,
        "exact reviewed protocol",
    )
    return grant, validate(folder)


def validate(folder: Path) -> dict[str, Any]:
    spec = prior.read(folder / "protocol.json")
    old, old_packets, _ = accepted()
    base = prior.parent()
    prior.interpreter(base)
    prior.pin(p.path(prior.PROFILE), base["inputs_sha256"][prior.PROFILE])
    p.require(
        all(
            spec[key] == old[key]
            for key in (
                "groups",
                "settings",
                "snapshot",
                "initial_adapter_sha256",
                "final_adapter_sha256",
            )
        )
        and spec["settings"] == prior.native.generation_settings("T14")
        and spec["snapshot"] == base["snapshot"]
        and spec["initial_adapter_sha256"] == runtime.INITIAL
        and spec["version"] == VERSION
        and spec["source_sha256"] == sources(old)
        and spec["closed_suffix"] == list(SUFFIX)
        and spec["enable_thinking"] is False
        and spec["reserve"] == 256
        and spec["cap"] == CAP
        and spec["output_counts"] == {"direct": 128}
        and spec["old_pins"] == PINS
        and spec["accepted_result_sha256"] == ACCEPTED_SHA
        and (spec["hard_seconds"], spec["soft_seconds"]) == (HARD, SOFT),
        "exact matched direct protocol",
    )
    direct = prior.read(prior.pin(folder / "public-packets.json", spec["packet_sha256"]))
    p.require(
        set(direct) == {"ordinary"} and direct["ordinary"].keys() == old_packets["ordinary"].keys(),
        "same cases only",
    )
    for eid, on in old_packets["ordinary"].items():
        off = direct["ordinary"][eid]
        p.require(
            off == dict(on, prompt_ids=on["prompt_ids"] + list(SUFFIX))
            and closed_prompt(off["prompt_ids"]),
            "exact template-only change",
        )
    return spec
