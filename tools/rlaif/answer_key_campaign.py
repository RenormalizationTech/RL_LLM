"""Build and audit independent local teacher keys for the canonical RLAIF smoke."""

from __future__ import annotations

import argparse
import json
import os
import socket
import subprocess
import time
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any

from cmt_rl.judge_contracts import freeze_json, sha256
from cmt_rl.judge_ollama_transport import _exchange_loopback, _ExchangeFailure
from tools.rlaif.answer_key_rewards import MODEL_NAMES, TIER, agree
from tools.rlaif.canonical_tasks import final_answer, make_task
from tools.sft_p1_exposure import _check_device

REPO = Path(__file__).resolve().parents[2]
GPU = "GPU-aa216da4-ec97-3a00-c0e0-1d658433b27e"
PORT = 11446
STORE = REPO / "artifacts/local-judge/models"
PROTOCOL = "canonical-independent-answer-keys-v1"
TRAIN_COUNT, EVAL_COUNT = 22, 6
MAX_UPDATES = 4
MODEL_DIGESTS = (
    "25b843619e944cd0ae6069f94ff4e5e26a16e109ccbc0a66a0f05979ed70098e",
    "6316f0629137b426c9d9b853ffc4c8209589f30ee39aebede6285096c0ff47e7",
)
OPTIONS = {
    "num_ctx": 8192,
    "num_predict": 4096,
    "num_gpu": 999,
    "num_keep": 4,
    "num_batch": 512,
    "num_thread": 4,
    "draft_num_predict": 0,
    "temperature": 0,
    "seed": 20261129,
    "top_k": 64,
    "top_p": 0.95,
    "repeat_penalty": 1,
}


@dataclass(frozen=True)
class PublicTask:
    case_id: str
    prompt: str


def read(path: Path) -> Any:
    return json.loads(path.read_bytes())


def write(path: Path, value: object) -> None:
    with path.open("xb") as stream:
        stream.write(freeze_json(value) + b"\n")
        stream.flush()
        os.fsync(stream.fileno())


def digest_file(path: Path) -> str:
    return sha256(path.read_bytes())


def prepare(root: Path) -> None:
    root.mkdir(mode=0o700, parents=False)
    vault = root / "offline-audit"
    vault.mkdir(mode=0o700)
    rows = [make_task(TIER, "answer-key-smoke", i) for i in range(TRAIN_COUNT + EVAL_COUNT)]
    if len({row.prompt for row in rows}) != len(rows):
        raise ValueError("Repeated task in the frozen campaign")
    for filename, selected in (("train", rows[:TRAIN_COUNT]), ("holdout", rows[TRAIN_COUNT:])):
        write(
            root / f"public-{filename}.json",
            [dict(case_id=row.case_id, prompt=row.prompt) for row in selected],
        )
        write(vault / f"{filename}-reference.json", {row.case_id: row.answer for row in selected})
    write(
        root / "protocol.json",
        {
            "version": PROTOCOL,
            "models": dict(zip(MODEL_NAMES, MODEL_DIGESTS, strict=True)),
            "profiles": dict(zip(MODEL_NAMES, ("low", False), strict=True)),
            "training_public_sha256": digest_file(root / "public-train.json"),
            "holdout_public_sha256": digest_file(root / "public-holdout.json"),
            "updates_max": MAX_UPDATES,
            "groups_per_update": 4,
            "rollouts_per_group": 4,
            "selection": "Select exactly equal rational answers in the frozen public order.",
            "abstention": "No key on missing, malformed, truncated or conflicting teacher solves.",
            "roles": (
                "Teacher requests contain the public problem alone. "
                "Offline audit references never create or replace rewards."
            ),
        },
    )


def load_public(root: Path, split: str) -> list[PublicTask]:
    path = root / f"public-{split}.json"
    contract = read(root / "protocol.json")
    prefix = "training" if split == "train" else "holdout"
    if contract["version"] != PROTOCOL or digest_file(path) != contract[f"{prefix}_public_sha256"]:
        raise ValueError("Public prompt freeze changed")
    return [PublicTask(**row) for row in read(path)]


def request(path: str, payload: object = None, timeout: float = 10) -> Any:
    raw = freeze_json(payload) if payload is not None else None
    response = _exchange_loopback(
        "127.0.0.1",
        PORT,
        "POST" if raw is not None else "GET",
        path,
        raw,
        time.monotonic() + timeout,
    )
    return json.loads(response)


def teacher_request(index: int, task: PublicTask) -> dict[str, object]:
    return {
        "model": MODEL_NAMES[index],
        "think": "low" if index == 0 else False,
        "messages": [{"role": "user", "content": task.prompt}],
        "options": OPTIONS,
        "stream": False,
        "shift": False,
        "truncate": False,
        "keep_alive": "30m",
    }


def teacher_session(index: int, tasks: list[PublicTask], target: Path) -> None:
    _check_device(GPU)  # type: ignore[no-untyped-call]
    with socket.socket() as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind(("127.0.0.1", PORT))
    target.mkdir(mode=0o700)
    env = {name: value for name, value in os.environ.items() if not name.startswith("OLLAMA_")}
    env.update(
        {
            "CUDA_VISIBLE_DEVICES": GPU,
            "OLLAMA_HOST": f"127.0.0.1:{PORT}",
            "OLLAMA_MODELS": str(STORE),
            "OLLAMA_VULKAN": "0",
            "OLLAMA_NO_CLOUD": "1",
            "OLLAMA_NUM_PARALLEL": "1",
            "OLLAMA_MAX_LOADED_MODELS": "1",
        }
    )
    with (target / "runtime.log").open("xb") as logs:
        process = subprocess.Popen(
            ["/usr/local/bin/ollama", "serve"], env=env, stdout=logs, stderr=subprocess.STDOUT
        )
        try:
            for _ in range(60):
                if process.poll() is not None:
                    raise RuntimeError("The isolated teacher server exited")
                try:
                    if request("/api/version", timeout=1)["version"] != "0.34.2":
                        raise ValueError("Unexpected Ollama runtime version")
                    break
                except _ExchangeFailure:
                    time.sleep(0.5)
            else:
                raise TimeoutError("The local teacher server failed to become ready")
            model, digest = MODEL_NAMES[index], MODEL_DIGESTS[index]
            tags = {row["name"]: row["digest"] for row in request("/api/tags")["models"]}
            if tags.get(model) != digest:
                raise ValueError("Teacher manifest digest changed")
            load = request(
                "/api/generate", {"model": model, "options": OPTIONS, "keep_alive": "30m"}, 180
            )
            residents = request("/api/ps")["models"]
            if (
                load.get("done_reason") != "load"
                or len(residents) != 1
                or residents[0]["digest"] != digest
                or residents[0]["size_vram"] < 12_000_000_000
            ):
                raise ValueError("Pinned GPU teacher is not resident")
            write(target / "resident.json", residents[0])
            for number, task in enumerate(tasks, 1):
                payload = teacher_request(index, task)
                write(target / f"{task.case_id}-request.json", payload)
                try:
                    reply = request("/api/chat", payload, 170)
                except _ExchangeFailure as exc:
                    (target / f"{task.case_id}-partial.bin").write_bytes(exc.raw)
                    write(
                        target / "unavailable.json", {"case_id": task.case_id, "reason": exc.reason}
                    )
                    break
                write(target / f"{task.case_id}-response.json", reply)
                print(f"{model}: {number}/{len(tasks)} independent solves", flush=True)
        finally:
            process.terminate()
            try:
                process.wait(timeout=20)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=10)
            write(target / "cleanup.json", {"exit": process.poll()})


def observation(folder: Path, index: int, task: PublicTask) -> tuple[str | None, str | None]:
    response = folder / f"{task.case_id}-response.json"
    if not response.is_file():
        return None, None
    if read(folder / f"{task.case_id}-request.json") != teacher_request(index, task):
        raise ValueError("A response belongs to a different public-only request")
    if read(folder / "resident.json")["digest"] != MODEL_DIGESTS[index]:
        raise ValueError("Teacher model digest changed")
    body = read(response)
    if (
        body.get("model") != MODEL_NAMES[index]
        or body.get("done") is not True
        or type(body.get("eval_count")) is not int
        or not 0 <= body["eval_count"] <= 4096
    ):
        raise ValueError("Unbound teacher result")
    message = body.get("message")
    content = message.get("content") if isinstance(message, dict) else None
    if body.get("done_reason") != "stop" or not isinstance(content, str):
        content = None
    return content, digest_file(response)


def key_rows(root: Path, *, count: int) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for i, task in enumerate(load_public(root, "train")[:count]):
        stage = "smoke" if i < 6 else "expansion"
        qwen, qwen_sha = observation(root / f"{stage}-teacher-0", 0, task)
        gemma, gemma_sha = observation(root / f"{stage}-teacher-1", 1, task)
        key = agree(qwen, gemma)
        reason = (
            "agree"
            if key is not None
            else "unavailable"
            if any(text is None or final_answer(text) is None for text in (qwen, gemma))
            else "disagreement"
        )
        rows.append(
            {
                "case_id": task.case_id,
                "answer": str(key) if key is not None else None,
                "prompt_sha256": sha256(task.prompt.encode()),
                "teacher_receipts": [qwen_sha, gemma_sha],
                "decision": reason,
            }
        )
    return rows


def collect(root: Path, stage: str) -> None:
    tasks = load_public(root, "train")
    tasks = tasks[:6] if stage == "smoke" else tasks[6:]
    for index in range(2):
        teacher_session(index, tasks, root / f"{stage}-teacher-{index}")
    rows = key_rows(root, count=6 if stage == "smoke" else TRAIN_COUNT)
    write(root / f"{stage}-keys.json", rows)
    print(
        f"{stage}: {sum(row['answer'] is not None for row in rows)}/{len(rows)} keys agreed",
        flush=True,
    )


def audit(root: Path, phase: str) -> None:
    keys_name = "smoke" if phase == "smoke" else "expansion"
    keys = read(root / f"{keys_name}-keys.json")
    if keys != key_rows(root, count=6 if keys_name == "smoke" else TRAIN_COUNT):
        raise ValueError("Accepted key bytes differ from independent solver evidence")
    references = read(root / "offline-audit/train-reference.json")
    wrong = [
        row["case_id"]
        for row in keys
        if row["answer"] is not None
        and Fraction(row["answer"]) != Fraction(references[row["case_id"]])
    ]
    write(
        root / "offline-audit" / f"{phase}-audit.json",
        {
            "keys_sha256": digest_file(root / f"{keys_name}-keys.json"),
            "accepted": sum(r["answer"] is not None for r in keys),
            "wrong_agreement": wrong,
            "abstained": sum(r["answer"] is None for r in keys),
            "passed": not wrong,
        },
    )
    print(f"{phase} offline audit: {len(wrong)} incorrect agreed keys", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "collect", "audit"))
    parser.add_argument("root", type=Path)
    parser.add_argument("--phase", choices=("smoke", "expansion"), default="smoke")
    args = parser.parse_args()
    if args.action == "prepare":
        prepare(args.root)
    elif args.action == "collect":
        collect(args.root, args.phase)
    else:
        audit(args.root, args.phase)


if __name__ == "__main__":
    main()
