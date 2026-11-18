"""Offline selected-prompt template/tokenizer preflight; never loads model weights."""

# ruff: noqa: E402
import argparse
import copy
import hashlib
import importlib.metadata as metadata
import json
import os
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

from transformers import AutoTokenizer, GenerationConfig


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--public", type=Path, required=True)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--cache-audit", type=Path, required=True)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--tokens-output", type=Path, required=True)
    parser.add_argument("--record-output", type=Path, required=True)
    args = parser.parse_args()
    assert not args.tokens_output.exists() and not args.record_output.exists()
    selection = json.loads(args.selection.read_text())
    protocol = json.loads(args.protocol.read_text())
    audit = json.loads(args.cache_audit.read_text())
    assert args.snapshot.name == audit["revision"] == protocol["model"]["revision"]
    checked = {}
    for entry in audit["files"]:
        if entry["name"].endswith(".safetensors"):
            continue
        path = args.snapshot / entry["name"]
        assert sha(path.read_bytes()) == entry["sha256"], entry["name"]
        checked[entry["name"]] = entry["sha256"]
    raw = args.public.read_bytes()
    assert sha(raw) == selection["public_rows_sha256"]
    rows = [json.loads(line) for line in raw.decode().splitlines()]
    assert len(rows) == 32
    tokenizer = AutoTokenizer.from_pretrained(
        args.snapshot, local_files_only=True, trust_remote_code=False
    )
    tokenizer.padding_side = "left"
    assert isinstance(tokenizer.chat_template, str)
    base = GenerationConfig.from_pretrained(args.snapshot, local_files_only=True)
    outputs, summary, resolved = [], [], {}
    prompt_ranges = {}
    expected = {row["example_id"]: row for row in selection["entries"]}
    for config in protocol["configurations"]:
        generation = copy.deepcopy(base)
        generation.update(
            **{
                key: value
                for key, value in config.items()
                if key in ("temperature", "top_p", "top_k", "min_p", "max_new_tokens")
            },
            do_sample=True,
            num_beams=1,
            pad_token_id=tokenizer.pad_token_id,
        )
        generation.validate()
        resolved[config["id"]] = generation.to_dict()
        counts = []
        for row in rows:
            assert sha(row["prompt"].encode()) == expected[row["example_id"]]["prompt_sha256"]
            messages = [{"role": "user", "content": row["prompt"]}]
            rendered = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=config["enable_thinking"],
            )
            ids = tokenizer.apply_chat_template(
                messages,
                tokenize=True,
                add_generation_prompt=True,
                enable_thinking=config["enable_thinking"],
            )
            assert ids == tokenizer(rendered, add_special_tokens=False)["input_ids"]
            assert 0 < len(ids) <= protocol["decoding"]["max_prompt_tokens"]
            counts.append(len(ids))
            record = {
                "example_id": row["example_id"],
                "config_id": config["id"],
                "prompt_tokens": len(ids),
                "rendered_prompt_sha256": sha(rendered.encode()),
                "token_ids_sha256": sha(json.dumps(ids, separators=(",", ":")).encode()),
            }
            summary.append(record)
            outputs.append(record | {"input_ids": ids, "rendered_prompt": rendered})
        prompt_ranges[config["id"]] = [min(counts), max(counts)]
    payload = "".join(
        json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n" for row in outputs
    ).encode()
    report = {
        "schema_version": 1,
        "status": "offline tokenizer/template preflight passed; T7 GPU/model feasibility pending",
        "model_id": audit["model_id"],
        "revision": audit["revision"],
        "dataset_content_sha256": selection["dataset_content_sha256"],
        "model_selection_groups": 32,
        "rendered_configurations": len(protocol["configurations"]),
        "chat_template_sha256": sha(tokenizer.chat_template.encode()),
        "checked_small_cache_files": checked,
        "tokenizer_class": type(tokenizer).__name__,
        "padding_side": tokenizer.padding_side,
        "eos_token_id": tokenizer.eos_token_id,
        "pad_token_id": tokenizer.pad_token_id,
        "resolved_generation_settings": resolved,
        "prompt_token_ranges": prompt_ranges,
        "rendered_inputs": summary,
        "tokenized_payload_sha256": sha(payload),
        "runtime": {
            name: metadata.version(name)
            for name in ("transformers", "tokenizers", "huggingface-hub")
        },
        "no_model_weights_loaded": True,
        "no_generation_or_GPU_or_judge": True,
        "sources": {
            str(path): sha(path.read_bytes())
            for path in (Path(__file__), args.selection, args.protocol, args.cache_audit)
        },
    }
    with args.tokens_output.open("xb") as stream:
        stream.write(payload)
    with args.record_output.open("x") as stream:
        stream.write(json.dumps(report, indent=2) + "\n")
    print("Tokenized32 model-selection prompts in both modes; all within4096-token ceiling")


if __name__ == "__main__":
    main()
