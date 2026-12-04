"""Paired development inference for audited fermionic keys and local SFT adapters."""

from __future__ import annotations

import argparse
import tempfile
from collections import Counter
from dataclasses import asdict
from fractions import Fraction
from pathlib import Path
from typing import Any

from tools.rlaif.answer_key_campaign import REPO, PublicTask, digest_file, read, write
from tools.rlaif.canonical_tasks import final_answer
from tools.student_rl14b.contracts import digest

SOURCE = REPO / "artifacts/rlaif-fermionic-adapter-24-v1"
SOURCE_SHA = "e9c03a340af5a7fad3a4fe85e631103c1e9d81b5f2086a11def9dd94d243154d"
SFT = {
    "multifamily": (
        "artifacts/sft-multifamily-v1/training/adapter",
        "results/reviews/student14b_SFT_multifamily_pilot_v1.json",
        "145799b065da9322ff5db1e5e44b23c7c501d757878473331f0bca611244876c",
    ),
    "public": (
        "artifacts/sft-14b-smoke-v1/adapter",
        "results/reviews/student14b_SFT_smoke_acceptance_v1.json",
        "7ed07b5f32f7ceb0479433305472acf8500fe07859bc175f084c3d6866bb59fa",
    ),
}
FILES = ("adapter_config.json", "adapter_model.safetensors")
SIZE, DRAWS, SEED = 24, 4, 681591207
VERSION = "fermionic-sft-warmstart-screen-v1"
THRESHOLDS = {
    "exact": 15,
    "mixed": 10,
    "parseable": 82,
    "extra_exact_over_base": 5,
    "extra_mixed_over_base": 3,
}


def historical_source(arm: str) -> dict[str, Any]:
    folder, report, pin = SFT[arm]
    if digest_file(REPO / report) != pin:
        raise ValueError("Earlier SFT report changed")
    data = read(REPO / report)
    if arm == "multifamily":
        expected = data["training"]["adapter_files"]
    else:
        expected = {name: data["evidence_sha256"][f"{folder}/{name}"] for name in FILES}
    if {name: digest_file(REPO / folder / name) for name in FILES} != expected:
        raise ValueError("Earlier SFT adapter changed")
    return {"adapter_dir": folder, "report": report, "report_sha256": pin, "files": expected}


def prepare(root: Path) -> None:
    protocol = read(SOURCE / "protocol.json")
    if digest_file(SOURCE / "protocol.json") != SOURCE_SHA:
        raise ValueError("Project training-source protocol changed")
    for name in ("public", "keys"):
        if digest_file(SOURCE / f"training/{name}.json") != protocol[f"training_{name}_sha256"]:
            raise ValueError("Audited key pool changed")
    cases = {
        task.case_id: task
        for task in map(lambda row: PublicTask(**row), read(SOURCE / "training/public.json"))
    }
    keys = read(SOURCE / "training/keys.json")
    if len(cases) != 86 or set(cases) != set(keys):
        raise ValueError("Expected the released 86-problem pool")
    ids = sorted(keys, key=lambda item: (digest([VERSION, SEED, item]), item))[:SIZE]
    root.mkdir(mode=0o700)
    write(root / "public.json", [asdict(cases[item]) for item in ids])
    write(root / "keys.json", {item: keys[item]["key"] for item in ids})
    write(
        root / "protocol.json",
        {
            "version": VERSION,
            "problem_count": SIZE,
            "draws": DRAWS,
            "seed": SEED,
            "source_sha256": SOURCE_SHA,
            "public_sha256": digest_file(root / "public.json"),
            "keys_sha256": digest_file(root / "keys.json"),
            "settings": "direct-mode-4096",
            "thresholds": THRESHOLDS,
            "adapters": {arm: historical_source(arm) for arm in SFT},
        },
    )


def load_public(root: Path) -> tuple[dict[str, Any], list[PublicTask]]:
    protocol: dict[str, Any] = read(root / "protocol.json")
    if (
        protocol["version"] != VERSION
        or protocol["draws"] != DRAWS
        or protocol["seed"] != SEED
        or protocol["thresholds"] != THRESHOLDS
        or protocol["public_sha256"] != digest_file(root / "public.json")
    ):
        raise ValueError("Screen protocol changed")
    tasks = [PublicTask(**row) for row in read(root / "public.json")]
    if len(tasks) != SIZE or len({task.case_id for task in tasks}) != SIZE:
        raise ValueError("Incomplete development set")
    return protocol, tasks


def apply_sft(model: Any, source: dict[str, Any]) -> None:
    import torch
    from peft import get_peft_model_state_dict, set_peft_model_state_dict
    from safetensors.torch import load_file

    folder = REPO / source["adapter_dir"]
    if {name: digest_file(folder / name) for name in FILES} != source["files"]:
        raise ValueError("SFT adapter bytes changed")
    config = read(folder / "adapter_config.json")
    if (
        config["r"] != 8
        or config["lora_alpha"] != 16
        or config["lora_dropout"] != 0
        or set(config["target_modules"]) != {"q_proj", "k_proj", "v_proj", "o_proj"}
        or config["use_rslora"]
        or config["use_dora"]
        or config["bias"] != "none"
    ):
        raise ValueError("Incompatible SFT configuration")
    weights = load_file(str(folder / "adapter_model.safetensors"), device="cpu")
    expected = get_peft_model_state_dict(model)
    if set(weights) != set(expected) or any(
        value.shape != expected[name].shape
        or value.dtype != torch.float32
        or not bool(torch.isfinite(value).all())
        for name, value in weights.items()
    ):
        raise ValueError("Incompatible SFT tensors")
    result = set_peft_model_state_dict(model, weights)
    if result.unexpected_keys or any(".lora_" in name for name in result.missing_keys):
        raise ValueError("SFT adapter loading did not consume all expected tensors")
    restored = get_peft_model_state_dict(model)
    if any(
        not torch.equal(value, restored[name].detach().cpu()) for name, value in weights.items()
    ):
        raise ValueError("Loaded SFT tensors differ from the source")


def capture(root: Path, arm: str) -> None:
    from tools.rlaif.answer_key_student import sample
    from tools.rlaif.fermionic_student_smoke import load_model
    from tools.student_rl14b.state import adapter_hash

    protocol, tasks = load_public(root)
    source = None
    if arm in SFT:
        source = historical_source(arm)
        if source != protocol["adapters"][arm]:
            raise ValueError("Historical SFT source changed")
    if arm == "targeted":
        source = read(root.parent / "targeted-source.json")
        if digest_file(REPO / source["report"]) != source["report_sha256"]:
            raise ValueError("Targeted SFT training receipt changed")
    out = root / arm
    out.mkdir(mode=0o700, exist_ok=True)
    if (out / "manifest.json").exists():
        raise ValueError("Screen arm is already complete")
    torch, model, tokenizer = load_model(
        Path(tempfile.mkdtemp(dir=out, prefix="launch-")) / "runtime"
    )
    if source is not None:
        apply_sft(model, source)
    model.requires_grad_(False)
    identity = adapter_hash(model)
    profile = {
        "protocol_sha256": digest_file(root / "protocol.json"),
        "source": source,
        "policy_sha256": identity,
    }
    profile_path = out / "profile.json"
    if profile_path.exists():
        if read(profile_path) != profile:
            raise ValueError("Resumed screen policy changed")
    else:
        write(profile_path, profile)
    receipts = {}
    for i, task in enumerate(tasks):
        seed = SEED + i
        path = out / f"{i:02d}.json"
        if not path.exists():
            prompt, answers = sample(torch, model, tokenizer, task, seed, DRAWS)
            write(
                path,
                {
                    "case_id": task.case_id,
                    "seed": seed,
                    "prompt_ids": list(prompt),
                    "draws": [
                        {"ids": list(ids), "capped": capped, "text": text}
                        for ids, capped, text in answers
                    ],
                },
            )
        receipt = read(path)
        if (
            receipt["case_id"] != task.case_id
            or receipt["seed"] != seed
            or len(receipt["draws"]) != DRAWS
        ):
            raise ValueError("Invalid screen receipt")
        receipts[path.name] = digest_file(path)
        print(f"{arm} development case {i + 1}/{len(tasks)}", flush=True)
    if adapter_hash(model) != identity:
        raise ValueError("Inference changed the SFT adapter")
    write(out / "manifest.json", {"profile": profile, "receipts": receipts})


def score(root: Path, arms: list[str], output: Path) -> None:
    protocol, tasks = load_public(root)
    if digest_file(root / "keys.json") != protocol["keys_sha256"]:
        raise ValueError("Screen AI keys changed")
    keys = read(root / "keys.json")
    counts: dict[str, Any] = {}
    baseline_prompts: dict[str, list[int]] = {}
    for arm in arms:
        out = root / arm
        receipt = read(out / "manifest.json")
        if receipt["profile"]["protocol_sha256"] != digest_file(root / "protocol.json"):
            raise ValueError("Foreign development arm")
        metrics: Counter[str] = Counter()
        for i, task in enumerate(tasks):
            path = out / f"{i:02d}.json"
            if digest_file(path) != receipt["receipts"][path.name]:
                raise ValueError("Development receipt changed")
            row = read(path)
            if (
                row["case_id"] != task.case_id
                or row["seed"] != SEED + i
                or len(row["draws"]) != DRAWS
            ):
                raise ValueError("Development sampling changed")
            if arm == "base":
                baseline_prompts[task.case_id] = row["prompt_ids"]
            elif row["prompt_ids"] != baseline_prompts[task.case_id]:
                raise ValueError("Development comparison did not use identical prompts")
            expected = Fraction(keys[task.case_id])
            values = [None if d["capped"] else final_answer(d["text"]) for d in row["draws"]]
            metrics["exact"] += values.count(expected)
            metrics["parseable"] += sum(value is not None for value in values)
            metrics["mixed"] += expected in values and any(
                value is not None and value != expected for value in values
            )
            metrics["zero"] += values.count(Fraction(0))
            metrics["wrong_sign"] += values.count(-expected)
            metrics["capped"] += sum(d["capped"] for d in row["draws"])
        counts[arm] = dict(metrics)
    base = counts["base"]
    passing = [
        arm
        for arm in arms[1:]
        if counts[arm]["exact"]
        >= max(THRESHOLDS["exact"], base["exact"] + THRESHOLDS["extra_exact_over_base"])
        and counts[arm]["mixed"]
        >= max(THRESHOLDS["mixed"], base["mixed"] + THRESHOLDS["extra_mixed_over_base"])
        and counts[arm]["parseable"] >= THRESHOLDS["parseable"]
    ]
    preferred = max(
        passing, key=lambda arm: (counts[arm]["exact"], counts[arm]["mixed"], arm), default=None
    )
    report = {
        "counts": counts,
        "cases": SIZE,
        "draws_per_case": DRAWS,
        "thresholds": THRESHOLDS,
        "preferred": preferred,
        "passing": passing,
        "protocol_sha256": digest_file(root / "protocol.json"),
        "manifests": {arm: digest_file(root / arm / "manifest.json") for arm in arms},
    }
    write(output, report)
    print(report, flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "capture", "score"))
    parser.add_argument("root", type=Path)
    parser.add_argument("--arm", choices=("base", *SFT, "targeted"))
    parser.add_argument("--targeted", action="store_true")
    args = parser.parse_args()
    if args.action == "prepare":
        prepare(args.root)
    elif args.action == "capture":
        if args.arm is None:
            parser.error("capture needs --arm")
        capture(args.root, args.arm)
    else:
        arms = ["base", "targeted"] if args.targeted else ["base", *SFT]
        score(
            args.root,
            arms,
            args.root / ("targeted-report.json" if args.targeted else "report.json"),
        )


if __name__ == "__main__":
    main()
