"""Future separately granted metadata selection + TRAIN public token preflight.

Never loads references. This entrypoint is NOT run during L0 CPU implementation.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from typing import Any

from tools.student_rl14b import runtime
from tools.student_rl14b.contracts import Meta, canonical, file_sha
from tools.student_rl14b.selectors import select_dev, select_train, selection_record


def run(args: Any) -> None:
    grant = runtime.prepare(args.grant, "train_public_preflight", args.output)
    os.environ.update(CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    # _header reads pinned allocation/manifest metadata, not any public/private rows.
    from cmt_rl.dataset_sealed import _header

    manifest = _header(args.dataset, grant["dataset_content_sha256"], "sealed_ml")
    rows = tuple(
        Meta(a.example_id, a.leakage_group_id, a.family, a.partition, a.development_role)
        for a in manifest.assignments
    )
    if str(args.s2_selection.relative_to(runtime.ROOT)) not in grant["inputs_sha256"]:
        raise ValueError("consumed S2 metadata inventory pin")
    s2 = json.loads(args.s2_selection.read_bytes())
    if (
        s2["selection_version"] != "t7-14b-selection-v1"
        or s2["dataset_content_sha256"] != grant["dataset_content_sha256"]
    ):
        raise ValueError("original consumed S2 metadata identity")
    consumed = tuple(
        Meta(
            e["example_id"],
            e["leakage_group_id"],
            e["family"],
            "ml_development",
            "model_selection",
            tuple(e["sampling_seeds"]["T14"]),
        )
        for e in s2["entries"]
    )
    train = select_train(rows)
    dev = select_dev(consumed)
    if {r.leakage_group_id for group in train for r in group} & {r.leakage_group_id for r in dev}:
        raise ValueError("train/dev leakage")
    selection = args.output / "selection.json"
    selection.write_bytes(
        canonical(selection_record(train, dev))
    )  # FREEZE before first public row.
    from transformers import AutoTokenizer

    from cmt_rl.public_tasks import load_public_tasks
    from tools.student_feasibility import runtime_14b_r3 as old

    tasks = load_public_tasks(
        args.dataset,
        expected_content_sha256=grant["dataset_content_sha256"],
        partition="train",
        role=None,
    )
    byid = {t.example_id: t for t in tasks}
    chosen = [r for group in train for r in group]
    # Tokenizer-only stage: cache metadata identity pinned, no weight/model load.
    audit = json.loads(
        (runtime.ROOT / "results/reviews/model_cache_audit_qwen3_14b_v1.json").read_bytes()
    )
    if args.snapshot.resolve() != Path(audit["snapshot"]).resolve():
        raise ValueError("pinned tokenizer snapshot")
    for e in audit["files"]:
        if not e["name"].startswith("model") and file_sha(args.snapshot / e["name"]) != e["sha256"]:
            raise ValueError("tokenizer cache hash")
    tokenizer = AutoTokenizer.from_pretrained(  # type: ignore[no-untyped-call]
        args.snapshot, local_files_only=True, trust_remote_code=False
    )
    protocol = json.loads(
        (runtime.ROOT / "results/reviews/t7_14b_feasibility_protocol_v1r2.json").read_bytes()
    )
    packets = []
    for meta in chosen:
        task = byid[meta.example_id]
        ids = tokenizer.apply_chat_template(
            old.messages_for(task.prompt, protocol),
            tokenize=True,
            add_generation_prompt=True,
            enable_thinking=True,
        )
        packets.append(
            dict(
                example_id=meta.example_id,
                leakage_group_id=meta.leakage_group_id,
                family=meta.family,
                partition="train",
                public_prompt=task.prompt,
                prompt_ids=ids,
                public_prompt_sha256=hashlib.sha256(task.prompt.encode()).hexdigest(),
            )
        )
    (args.output / "public_tokens.jsonl").write_bytes(
        b"".join(canonical(p) + b"\n" for p in packets)
    )
    lengths = [len(p["prompt_ids"]) for p in packets]
    (args.output / "report.json").write_bytes(
        canonical(
            dict(
                status="complete_train_public_preflight",
                partition="train",
                development_role=None,
                selection_sha256=file_sha(selection),
                public_tokens_sha256=file_sha(args.output / "public_tokens.jsonl"),
                prompt_min=min(lengths),
                prompt_max=max(lengths),
                max_new_tokens=4096,
                L1_sequence_tokens=max(lengths) + 4096,
                train_groups=16,
                dev_groups=8,
                private_reference_access=False,
                model_loaded=False,
                initial_adapter_sha256=runtime.INITIAL,
                protocol_sha256=runtime.FIXED[runtime.PROTOCOL],
                clarification_sha256=runtime.FIXED[runtime.CLARIFICATION],
            )
        )
    )


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("grant", "output", "dataset", "s2-selection", "snapshot"):
        p.add_argument("--" + name, required=True, type=Path)
    run(p.parse_args())


if __name__ == "__main__":
    main()
