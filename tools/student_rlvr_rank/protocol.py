"""CPU packet freeze and separate exact stage admission."""

import hashlib
import os
import re
from collections import Counter

from tools.student_rl14b.contracts import file_sha
from tools.student_rlvr16 import protocol as p
from tools.student_rlvr_direct import protocol as direct
from tools.student_rlvr_reserved import admission
from tools.student_rlvr_reserved.trajectories import MARKERS
from tools.student_rollout_screen import pairing
from tools.student_rollout_screen import protocol as prior

from . import selection as s

SHA = re.compile(r"[a-f0-9]{64}")
DIRECT_FREEZE = "artifacts/student14b-rlvr16/direct-answer-cpu.vcn4B4yw/frozen-v3/protocol.json"
DIRECT_SHA = "fd698d0de23428b3b8bb2f25a9dcf4e30c23e515036eb7c23af9196813b45438"


def pins():
    old, _, _ = direct.accepted()
    inherited = direct.sources(old)
    archived = prior.read(prior.pin(p.path(DIRECT_FREEZE), DIRECT_SHA))
    p.require(archived["source_sha256"] == inherited, "accepted direct and inherited sources")
    return inherited | {
        str(f.relative_to(p.ROOT)): file_sha(f)
        for f in sorted((p.ROOT / "tools/student_rlvr_rank").glob("*.py"))
    }


def spec_fields(base):
    return dict(
        version=s.VERSION,
        source_sha256=pins(),
        runtime_sha256=prior.PARENT_SHA,
        snapshot=base["snapshot"],
        direct_protocol_sha256=DIRECT_SHA,
        initial_adapter_sha256=base["initial_adapter_sha256"],
        settings=prior.native.generation_settings("T14"),
        cap=4096,
        reserve=256,
        closed_suffix=list(direct.SUFFIX),
        enable_thinking=False,
        ranks=list(s.RANKS),
        updates=s.UPDATES,
        groups_per_update=s.K,
        draws_per_group=s.G,
        target_modules=list(s.TARGETS),
        alpha_over_rank=2,
        dropout=0.0,
        rank32_seed=s.INIT_SEED,
        objective="accepted_T14_full_vocab_surrogate_without_importance_correction",
        holdout_draws=s.HOLDOUT_DRAWS,
        epoch_updates=s.EPOCH_UPDATES,
        midpoint=s.MIDPOINT,
        inference=dict(
            method="paired_group_bootstrap_and_two_sided_sign_flip",
            bootstrap_draws=10000,
            bootstrap_seed=20261128,
            interval=0.95,
            adjustment="Holm_three",
        ),
        lr=1e-5,
        gpu_uuids=list(prior.GPU_UUIDS),
        update_seconds=s.UPDATE_SECONDS,
        train_soft_seconds=s.TRAIN_SOFT,
        train_hard_seconds=s.TRAIN_HARD,
        eval_soft_seconds=s.EVAL_SOFT,
        eval_hard_seconds=s.EVAL_HARD,
    )


def grant_shape(stage, protocol_sha, live=False):
    train = stage in s.TRAIN_G
    data = dict(
        version=s.VERSION,
        stage=stage,
        review_sha256="PENDING",
        protocol_sha256=protocol_sha,
        execution_authority=live,
        allow_gpu=live and stage != "score",
        allow_optimizer=live and train,
        allow_update_train_references=live and train,
        allow_holdout_train_references=live and stage == "score",
    )
    if train:
        data["attempt"] = 1
        data["previous_attempts"] = []
        if stage == "train-r32":
            data["rank8_evidence"] = "PENDING"
    elif stage != "score":
        data["training_evidence"] = "PENDING"
    else:
        data["evaluation_evidence"] = "PENDING"
    return data


def groups_for(selected, scope):
    return s.unique_groups(selected["train"]) if scope == "train" else selected["holdout"]


def prepare(out):
    p.require(os.environ.get("CUDA_VISIBLE_DEVICES") == "", "CPU-only packet freeze")
    base = prior.parent()
    prior.interpreter(base)
    manifest, selected = s.metadata()
    from tools.student_rl14b.runtime import input_paths

    for path in input_paths()[-2:]:
        prior.pin(path, base["inputs_sha256"][str(path.relative_to(p.ROOT))])
    tokenizer = prior.tokenizer(base)
    p.require(pairing.markers(tokenizer) == MARKERS, "exact native marker")
    thinking = prior.read(prior.pin(p.path(prior.THINKING), base["inputs_sha256"][prior.THINKING]))
    spec = spec_fields(base)
    packets = {}
    for scope in ("train", "holdout"):
        groups = groups_for(selected, scope)
        public = admission.selected_rows(manifest, groups, "train")
        packets[scope] = {}
        for group in groups:
            eid = group["example_id"]
            messages = prior.native.messages_for(public[eid].prompt, thinking)
            args = dict(tokenize=True, add_generation_prompt=True)
            on = tokenizer.apply_chat_template(messages, enable_thinking=True, **args)
            off = tokenizer.apply_chat_template(messages, enable_thinking=False, **args)
            p.require(
                off == on + list(direct.SUFFIX) and direct.closed_prompt(off), "exact native suffix"
            )
            packets[scope][eid] = dict(
                **{
                    k: group[k]
                    for k in (
                        "family",
                        "example_id",
                        "leakage_group_id",
                        "partition",
                        "development_role",
                        "predicate",
                    )
                },
                public_prompt=public[eid].prompt,
                prompt_ids=off,
                public_prompt_sha256=hashlib.sha256(public[eid].prompt.encode()).hexdigest(),
            )
    out.mkdir(mode=0o700)
    p.save(out / "selection.json", selected)
    p.save(
        out / "training-exclusion.json",
        dict(
            version=s.VERSION,
            purpose="internal_holdout",
            dataset_sha256=prior.DATA_SHA,
            eligible_for_future_training=False,
            leakage_group_ids=sorted(g["leakage_group_id"] for g in selected["holdout"]),
        ),
    )
    for scope, rows in packets.items():
        p.save(out / f"{scope}-public.json", rows)
    spec.update(
        selection_sha256=file_sha(out / "selection.json"),
        exclusion_sha256=file_sha(out / "training-exclusion.json"),
        packets_sha256={key: file_sha(out / f"{key}-public.json") for key in packets},
    )
    p.save(out / "protocol.json", spec)
    validate(out)
    for stage in s.STAGES:
        p.save(
            out / f"{stage}-grant.template.json",
            grant_shape(stage, file_sha(out / "protocol.json")),
        )


def packets_for(folder, spec, groups, scope):
    records = prior.read(prior.pin(folder / f"{scope}-public.json", spec["packets_sha256"][scope]))
    p.require(set(records) == {g["example_id"] for g in groups}, "exact selected packet inventory")
    for group in groups:
        row = records[group["example_id"]]
        p.require(
            tuple(row[k] for k in ("partition", "development_role", "family", "predicate"))
            == s.PREDICATE
            and all(row[k] == group[k] for k in ("example_id", "leakage_group_id"))
            and hashlib.sha256(row["public_prompt"].encode()).hexdigest()
            == row["public_prompt_sha256"]
            and direct.closed_prompt(row["prompt_ids"])
            and all(type(t) is int and 0 <= t < 151936 for t in row["prompt_ids"]),
            "exact rank TRAIN packet",
        )
    return records


def validate(folder):
    base = prior.parent()
    prior.interpreter(base)
    frozen = prior.read(folder / "protocol.json")
    meta = spec_fields(base)
    p.require(all(frozen[k] == v for k, v in meta.items()), "frozen runtime/source/science")
    selected = prior.read(prior.pin(folder / "selection.json", frozen["selection_sha256"]))
    _, reselected = s.metadata()
    p.require(selected == reselected, "frozen metadata-only selection")
    excluded = prior.read(prior.pin(folder / "training-exclusion.json", frozen["exclusion_sha256"]))
    p.require(
        excluded["eligible_for_future_training"] is False
        and Counter(excluded["leakage_group_ids"])
        == Counter(g["leakage_group_id"] for g in selected["holdout"]),
        "permanently disjoint holdout",
    )
    for scope in ("train", "holdout"):
        packets_for(folder, frozen, groups_for(selected, scope), scope)
    return frozen, selected


def admit(path, stage):
    p.require(stage in s.STAGES, "exact approved stage")
    folder = path.parent
    grant = prior.read(path)
    protocol_sha = file_sha(folder / "protocol.json")
    expected = grant_shape(stage, protocol_sha, True)
    if stage in s.TRAIN_G:
        attempt = grant["attempt"]
        parents = grant["previous_attempts"]
        p.require(
            type(attempt) is int
            and type(parents) is list
            and attempt == len(parents) + 1
            and 1 <= attempt <= s.UPDATES + 1,
            "explicit sequential attempt",
        )
        expected.update(attempt=attempt, previous_attempts=parents)
        name = f"{stage}.a{attempt:03d}.approved.json"
    else:
        name = f"{stage}.approved.json"
    p.require(path.name == name, "separate exact grant filename")
    for key, value in expected.items():
        if value == "PENDING":
            p.require(grant.get(key) not in (None, "PENDING"), "resolved grant evidence")
            expected[key] = grant[key]
    p.require(
        grant.keys() == expected.keys()
        and all(type(grant[k]) is type(v) and grant[k] == v for k, v in expected.items()),
        "exact stage permissions",
    )
    p.require(
        isinstance(grant["review_sha256"], str) and SHA.fullmatch(grant["review_sha256"]),
        "exact review pin",
    )
    review = prior.read(prior.pin(folder / "source.accepted.json", grant["review_sha256"]))
    p.require(
        review.get("decision") == "ACCEPTED_direct_normal_rank_protocol"
        and review.get("protocol_sha256") == protocol_sha,
        "exact positive review",
    )
    spec, selected = validate(folder)
    return grant, spec, selected
