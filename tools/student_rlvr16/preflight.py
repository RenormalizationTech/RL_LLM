"""Two separate future grants: metadata selection, then selected TRAIN tokenization."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from typing import Any

from tools.student_feasibility import runtime_14b_r3 as accepted
from tools.student_rl14b import runtime as core
from tools.student_rl14b.contracts import canonical, file_sha
from tools.student_rlvr16 import protocol as p
from tools.student_rlvr16.selectors import select, validate_selection


def packet(
    task: Any, meta: dict[str, Any], tokenizer: Any, thinking_protocol: dict[str, Any]
) -> dict[str, Any]:
    require = p.require
    require(task.example_id == meta["example_id"], "public task ID")
    ids = tokenizer.apply_chat_template(
        accepted.messages_for(task.prompt, thinking_protocol),
        tokenize=True,
        add_generation_prompt=True,
        enable_thinking=True,
    )
    require(
        type(ids) is list and len(ids) > 0 and all(type(t) is int and 0 <= t < 151936 for t in ids),
        "untruncated prompt IDs",
    )
    return dict(
        example_id=meta["example_id"],
        leakage_group_id=meta["leakage_group_id"],
        family=meta["family"],
        partition="train",
        public_prompt=task.prompt,
        prompt_ids=ids,
        public_prompt_sha256=hashlib.sha256(task.prompt.encode()).hexdigest(),
    )


def run(args: Any) -> None:
    g = p.prepare(args, args.stage)
    from cmt_rl.dataset_sealed import _header

    root = p.path(g["dataset_root"])
    metadata = _header(root, g["dataset_content_sha256"], "sealed_ml")
    assignments = [r.model_dump(mode="json") for r in metadata.assignments]
    prior = json.loads(p.entry(g, "prior_selection").read_bytes())
    selected = select(
        assignments, prior, g["dataset_content_sha256"], g["prior_selection"]["sha256"]
    )
    if args.stage == "select":
        p.save(args.output / "selection.json", selected)
        p.save(
            args.output / "report.json",
            dict(
                status="RLVR16_metadata_selection_frozen",
                train_groups=64,
                dev_groups=8,
                selection_sha256=file_sha(args.output / "selection.json"),
                semantic_rows_read=0,
                tokenizer_loaded=False,
            ),
        )
        return
    frozen = json.loads(p.entry(g, "selection").read_bytes())
    validate_selection(
        frozen, assignments, prior, g["dataset_content_sha256"], g["prior_selection"]["sha256"]
    )
    sf = json.loads(p.entry(g, "selection_freeze").read_bytes())
    p.require(
        sf.get("stage") == "select"
        and sf["grant"]["prior_selection"] == g["prior_selection"]
        and sf["grant"]["dataset_content_sha256"] == g["dataset_content_sha256"],
        "separate metadata freeze",
    )
    os.environ.update(CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    import importlib

    transformers: Any = importlib.import_module("transformers")

    from cmt_rl.public_tasks import load_public_tasks

    tasks = load_public_tasks(
        root, expected_content_sha256=g["dataset_content_sha256"], partition="train", role=None
    )
    byid = {t.example_id: t for t in tasks}
    audit = json.loads(
        (p.ROOT / "results/reviews/model_cache_audit_qwen3_14b_v1.json").read_bytes()
    )
    snapshot = p.path(g["snapshot"])
    p.require(
        snapshot.resolve() == Path(audit["snapshot"]).resolve()
        and snapshot.name == accepted.REVISION,
        "pinned14B tokenizer snapshot",
    )
    for f in audit["files"]:
        if not f["name"].startswith("model"):
            p.require(file_sha(snapshot / f["name"]) == f["sha256"], "tokenizer byte hash")
    tokenizer = transformers.AutoTokenizer.from_pretrained(
        snapshot, local_files_only=True, trust_remote_code=False
    )
    thinking_protocol = json.loads(
        (p.ROOT / "results/reviews/t7_14b_feasibility_protocol_v1r2.json").read_bytes()
    )
    packets = [
        packet(byid[m["example_id"]], m, tokenizer, thinking_protocol)
        for group in frozen["train"]
        for m in group
    ]
    p.require(len(packets) == 64, "no drop/refill")
    with (args.output / "public_tokens.jsonl").open("xb") as f:
        for row in packets:
            f.write(canonical(row) + b"\n")
        f.flush()
        os.fsync(f.fileno())
    lengths = [len(row["prompt_ids"]) for row in packets]
    p.save(
        args.output / "report.json",
        dict(
            status="complete_RLVR16_train_public_preflight",
            partition="train",
            development_role=None,
            selection_sha256=g["selection"]["sha256"],
            public_tokens_sha256=file_sha(args.output / "public_tokens.jsonl"),
            prompt_min=min(lengths),
            prompt_max=max(lengths),
            max_new_tokens=4096,
            L1_sequence_tokens=max(lengths) + 4096,
            train_groups=64,
            dev_groups=8,
            private_reference_access=False,
            model_loaded=False,
            initial_adapter_sha256=core.INITIAL,
            protocol_adoption_sha256=p.FIXED[p.ADOPTION],
            L1_disposition_required="explicit_reviewed_bridge_if_prompt_max_le1010_and_mechanics_identical_else_fresh_smoke",
        ),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("select", "tokenize"), required=True)
    for n in ("grant", "output"):
        parser.add_argument("--" + n, type=Path, required=True)
    args = parser.parse_args()
    args.grant = p.path(str(args.grant))
    args.output = p.path(str(args.output))
    try:
        run(args)
    except Exception:
        raise SystemExit("RLVR16 preflight stopped; preserve evidence; no retry") from None


if __name__ == "__main__":
    main()
