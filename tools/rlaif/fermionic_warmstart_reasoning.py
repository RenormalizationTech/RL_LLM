"""Development-only comparison of direct and reserved-thinking warm policies."""

from __future__ import annotations

import argparse
import tempfile
import time
from collections import Counter
from fractions import Fraction
from pathlib import Path
from typing import Any

from tools.rlaif.answer_key_campaign import REPO, PublicTask, digest_file, read, write
from tools.rlaif.canonical_tasks import final_answer
from tools.rlaif.fermionic_warmstart_screen import DRAWS, SEED, THRESHOLDS, apply_sft, load_public

CAP, TAIL = 4096, 256
TAIL_SEED = 841305722
ARMS = ("base", "targeted")


def prepare(root: Path) -> None:
    development = root / "development"
    if read(development / "targeted-report.json")["passing"]:
        raise ValueError("The planned diagnostic follows a failed direct-mode gate")
    output = root / "reasoning-development"
    output.mkdir(mode=0o700)
    write(
        output / "plan.json",
        {
            "version": "fermionic-reserved-thinking-development-v1",
            "development_protocol_sha256": digest_file(development / "protocol.json"),
            "direct_report_sha256": digest_file(development / "targeted-report.json"),
            "targeted_source_sha256": digest_file(root / "targeted-source.json"),
            "arms": ARMS,
            "draws": DRAWS,
            "generated_cap": CAP,
            "answer_reserved_tokens": TAIL,
            "prefix_seed": SEED,
            "tail_seed": TAIL_SEED,
            "gate": THRESHOLDS,
            "scope": "Inference-only diagnostic on the existing development problems",
        },
    )


def plan(root: Path) -> dict[str, Any]:
    config: dict[str, Any] = read(root / "reasoning-development/plan.json")
    for label, path in (
        ("development_protocol_sha256", root / "development/protocol.json"),
        ("direct_report_sha256", root / "development/targeted-report.json"),
        ("targeted_source_sha256", root / "targeted-source.json"),
    ):
        if config[label] != digest_file(path):
            raise ValueError("The reasoning diagnostic no longer matches frozen evidence")
    if (
        config["generated_cap"] != CAP
        or config["answer_reserved_tokens"] != TAIL
        or config["prefix_seed"] != SEED
        or config["tail_seed"] != TAIL_SEED
        or config["draws"] != DRAWS
        or config["gate"] != THRESHOLDS
        or config["arms"] != list(ARMS)
    ):
        raise ValueError("Reasoning profile changed")
    return config


def sample(
    torch: Any, model: Any, tokenizer: Any, task: PublicTask, index: int
) -> tuple[list[int], list[dict[str, Any]]]:
    from tools.rlaif.answer_key_student import unpad
    from tools.sft_p1_reserved_policy import branch, generate
    from tools.sft_p1_thinking_budget import EOS_IDS

    model.eval()
    model.gradient_checkpointing_disable()
    prompt: list[int] = tokenizer.apply_chat_template(
        [{"role": "user", "content": task.prompt}],
        tokenize=True,
        add_generation_prompt=True,
        enable_thinking=True,
    )
    (open_id,) = tokenizer.encode("<think>", add_special_tokens=False)
    (close_id,) = tokenizer.encode("</think>", add_special_tokens=False)
    close = tokenizer.encode("</think>\n\n", add_special_tokens=False)
    if open_id in prompt[-3:] or len(close) != 2 or close[0] != close_id:
        raise ValueError("Unexpected native Qwen thinking prefix")
    if tuple((tokenizer.eos_token_id, tokenizer.pad_token_id)) != EOS_IDS:
        raise ValueError("Unexpected Qwen EOS tokens")
    raw = generate(torch, model, [prompt] * DRAWS, limit=CAP - TAIL, seed=SEED + index)  # type: ignore[no-untyped-call]
    prefixes = [list(unpad(tokens)[0]) for tokens in raw]
    states = [branch(tokens, open_id, close_id) for tokens in prefixes]  # type: ignore[no-untyped-call]
    generated = [list(tokens) for tokens in prefixes]
    for force in (False, True):
        pending = [
            i
            for i, state in enumerate(states)
            if state != "completed" and (state == "thinking_open") == force
        ]
        if not pending:
            continue
        injected = close if force else []
        if any(len(prefixes[i]) != CAP - TAIL for i in pending):
            raise ValueError("Active prefix ended without EOS")
        tail = generate(  # type: ignore[no-untyped-call]
            torch,
            model,
            [prompt + prefixes[i] + injected for i in pending],
            limit=TAIL - len(injected),
            seed=TAIL_SEED + index,
        )
        for i, tokens in zip(pending, tail, strict=True):
            generated[i].extend(injected + tokens)
    replies = []
    for tokens, prefix_state in zip(generated, states, strict=True):
        ids, capped = unpad(tokens)
        if len(ids) > CAP:
            raise ValueError("Reserved-thinking rollout exceeded its fixed budget")
        visible = ids if capped else ids[:-1]
        if close_id in visible:
            final_close = max(i for i, token in enumerate(visible) if token == close_id)
            visible = visible[final_close + 1 :]
        elif open_id in visible:
            visible = ()
        replies.append(
            {
                "token_ids": list(ids),
                "capped": capped,
                "text": tokenizer.decode(
                    visible, skip_special_tokens=True, clean_up_tokenization_spaces=False
                ),
                "prefix_state": prefix_state,
                "forced_close": prefix_state == "thinking_open",
            }
        )
    return prompt, replies


def capture(root: Path, arm: str) -> None:
    from tools.rlaif.fermionic_student_smoke import load_model
    from tools.student_rl14b.state import adapter_hash

    plan(root)
    development = root / "development"
    _, tasks = load_public(development)
    baseline = read(development / arm / "manifest.json")["profile"]["policy_sha256"]
    output = root / "reasoning-development" / arm
    output.mkdir(mode=0o700, exist_ok=True)
    if (output / "manifest.json").exists():
        raise ValueError("Reasoning arm is already complete")
    torch, model, tokenizer = load_model(
        Path(tempfile.mkdtemp(dir=output, prefix="launch-")) / "runtime"
    )
    if arm == "targeted":
        source = read(root / "targeted-source.json")
        if digest_file(REPO / source["report"]) != source["report_sha256"]:
            raise ValueError("Targeted SFT source changed")
        apply_sft(model, source)
    model.requires_grad_(False)
    if adapter_hash(model) != baseline:
        raise ValueError("Reasoning arm must match the corresponding direct-policy weights")
    receipts = {}
    for i, task in enumerate(tasks):
        path = output / f"{i:02d}.json"
        if not path.exists():
            started = time.monotonic()
            prompt, replies = sample(torch, model, tokenizer, task, i)
            write(
                path,
                {
                    "case_id": task.case_id,
                    "seed": SEED + i,
                    "tail_seed": TAIL_SEED + i,
                    "prompt_ids": prompt,
                    "draws": replies,
                    "seconds": time.monotonic() - started,
                },
            )
        receipts[path.name] = digest_file(path)
        print(f"{arm} reserved-thinking development case {i + 1}/{len(tasks)}", flush=True)
    if adapter_hash(model) != baseline:
        raise ValueError("Diagnostic inference changed the policy")
    write(output / "manifest.json", {"policy_sha256": baseline, "receipts": receipts})


def score(root: Path) -> None:
    config = plan(root)
    dev = root / "development"
    output = root / "reasoning-development"
    protocol, tasks = load_public(dev)
    if digest_file(dev / "keys.json") != protocol["keys_sha256"]:
        raise ValueError("Development keys changed")
    keys = read(dev / "keys.json")
    original = read(dev / "targeted-report.json")["counts"]
    counts = {}
    for arm in ARMS:
        folder = output / arm
        manifest = read(folder / "manifest.json")
        direct = read(dev / arm / "manifest.json")["profile"]
        if manifest["policy_sha256"] != direct["policy_sha256"]:
            raise ValueError("Paired mode comparison changed the policy")
        metrics: Counter[str] = Counter()
        seconds = 0.0
        for i, task in enumerate(tasks):
            path = folder / f"{i:02d}.json"
            if digest_file(path) != manifest["receipts"][path.name]:
                raise ValueError("Reasoning receipt changed")
            record = read(path)
            if (
                record["case_id"] != task.case_id
                or record["seed"] != SEED + i
                or record["tail_seed"] != TAIL_SEED + i
                or len(record["draws"]) != DRAWS
            ):
                raise ValueError("Reasoning receipt does not match the frozen schedule")
            replies = record["draws"]
            expected = Fraction(keys[task.case_id])
            values = [None if d["capped"] else final_answer(d["text"]) for d in replies]
            metrics["exact"] += values.count(expected)
            metrics["mixed"] += expected in values and any(
                x is not None and x != expected for x in values
            )
            metrics["parseable"] += sum(x is not None for x in values)
            metrics["zero"] += values.count(Fraction(0))
            metrics["wrong_sign"] += values.count(-expected)
            metrics["capped"] += sum(d["capped"] for d in replies)
            metrics["forced_close"] += sum(d["forced_close"] for d in replies)
            metrics["generated_tokens"] += sum(len(d["token_ids"]) for d in replies)
            seconds += record["seconds"]
        counts[arm] = {**dict(metrics), "gpu_generation_seconds": seconds}

    def passes(candidate: dict[str, Any], baseline: dict[str, Any]) -> bool:
        return bool(
            candidate["exact"]
            >= max(THRESHOLDS["exact"], baseline["exact"] + THRESHOLDS["extra_exact_over_base"])
            and candidate["mixed"]
            >= max(THRESHOLDS["mixed"], baseline["mixed"] + THRESHOLDS["extra_mixed_over_base"])
            and candidate["parseable"] >= THRESHOLDS["parseable"]
        )

    report = {
        "configuration": config,
        "direct": original,
        "reserved_thinking": counts,
        "mode_gate_original_thinking_vs_original_direct": passes(counts["base"], original["base"]),
        "warm_gate_sft_thinking_vs_original_thinking": passes(counts["targeted"], counts["base"]),
        "manifests": {arm: digest_file(output / arm / "manifest.json") for arm in ARMS},
    }
    write(output / "report.json", report)
    print(report, flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "capture", "score"))
    parser.add_argument("root", type=Path)
    parser.add_argument("--arm", choices=ARMS)
    args = parser.parse_args()
    if args.action == "capture":
        if args.arm is None:
            parser.error("capture requires --arm")
        capture(args.root, args.arm)
    else:
        {"prepare": prepare, "score": score}[args.action](args.root)


if __name__ == "__main__":
    main()
