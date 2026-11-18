"""Prospective CPU-only low-effort Qwen follow-up; explicit two-pass compute accounting on three existing software finals."""

import hashlib
import importlib.util
import json
import os
import re
import sys
import time
from decimal import Decimal
from pathlib import Path

HELPER = Path("results/reviews/probe_local_judge_http900.py")
HELPER_SHA = "83efe18b9020a0a9f6875caf82b47d310614d9673ef4464fd0b4bd3f1da9ec74"
assert hashlib.sha256(HELPER.read_bytes()).hexdigest() == HELPER_SHA
spec = importlib.util.spec_from_file_location("cmt_m1_http_helpers", HELPER)
h = importlib.util.module_from_spec(spec)
spec.loader.exec_module(h)
ROOT = Path("artifacts/local-judge/qwen-low-768-v1")
PROTOCOL = Path("results/reviews/local_qwen_low768_protocol.json")
STORE = Path("artifacts/local-judge/models").resolve()
BASE = "http://127.0.0.1:11435"
LOG = Path("artifacts/local-judge/server-qwen-low768.log")


LOW_INSTRUCTION = 'Reasoning effort is set to low. Keep your thinking brief and focused, moving directly to the conclusion without unnecessary elaboration.'


def capture_backend_evidence(stem: str, start: int, phase: str, api_completed: bool, phase_error: dict | None) -> dict:
    """Retain one sampled byte interval; completeness never means complete execution."""
    cap = 524288
    prefix = bytearray()
    sampled_end = total = None
    read_error = save_error = None
    try:
        sampled_end = LOG.stat().st_size
        if type(start) is not int or start < 0 or sampled_end < start:
            raise ValueError("Backend log offset changed or invalid")
        total = sampled_end - start
        wanted = min(total, cap)
        with LOG.open("rb") as stream:
            stream.seek(start)
            while len(prefix) < wanted:
                part = stream.read(min(4096, wanted - len(prefix)))
                if not part:
                    raise OSError("Short read of sampled backend interval")
                prefix.extend(part)
    except Exception as exc:
        read_error = f"{type(exc).__name__}: {str(exc)[:1024]}"
    raw = bytes(prefix)
    overflow = total is not None and total > cap
    try:
        h.save(ROOT / f"{stem}.log", raw)
    except Exception as exc:
        save_error = f"{type(exc).__name__}: {str(exc)[:1024]}"
    complete = read_error is None and save_error is None and not overflow
    note = {
        "start_offset": start,
        "sampled_end_offset": sampled_end,
        "sampled_interval_bytes": total,
        "captured_bytes": len(raw),
        "capture_cap_bytes": cap,
        "sha256": h.digest(raw),
        "hash_scope": "sampled_complete_interval" if complete else ("sampled_prefix" if raw else "empty_or_unknown"),
        "complete_interval": complete,
        "overflow": overflow,
        "read_error": read_error,
        "prefix_save_error": save_error,
        "phase": phase,
        "api_call_completed": api_completed,
        "phase_error": phase_error,
        "execution_completeness_claim": False,
    }
    h.save(ROOT / f"{stem}.capture.json", h.canonical(note))
    return note


def captured_observation(mid: str, index: int, member: dict, payload: dict) -> tuple[dict, dict]:
    start = LOG.stat().st_size
    phase = "http"
    api_completed = False
    original_error = None
    try:
        response = h.call(ROOT / f"inference-{mid}-{index}", BASE + "/api/chat", payload)
        api_completed = True
        phase = "post_call_placement"
        placement(f"after-inference-{mid}-{index}", member)
    except BaseException as exc:
        original_error = {"type": type(exc).__name__, "message": str(exc)[:1024]}
        raise
    finally:
        try:
            captured = capture_backend_evidence(f"backend-{mid}-{index}", start, phase, api_completed, original_error)
        except Exception as capture_error:
            # Never replace the original HTTP/ownership error with a logging error.
            if original_error is None:
                raise
            print(json.dumps({"backend_capture_storage_error": type(capture_error).__name__, "original_phase_error": original_error}), flush=True)
        else:
            if not captured["complete_interval"] and original_error is None:
                raise RuntimeError("Incomplete backend evidence; halt without retry")
    return response, captured


def pins() -> dict:
    result = json.loads((ROOT / "execution-pins.json").read_bytes())
    assert h.digest(PROTOCOL.read_bytes()) == result["protocol_sha256"]
    assert h.digest(Path(__file__).read_bytes()) == result["runner_sha256"]
    assert h.digest(HELPER.read_bytes()) == result["helper_sha256"]
    for name, expected in result["input_sha256"].items():
        assert h.digest(Path(name).read_bytes()) == expected, name
    for name, expected in result["runtime_files_sha256"].items():
        with Path(name).open("rb") as stream:
            assert hashlib.file_digest(stream, "sha256").hexdigest() == expected, name
    for member in result["models"]:
        path = STORE / member["store_manifest_path"]
        assert h.digest(path.read_bytes()) == member["manifest_sha256"]
        for blob in member["blobs"]:
            link = STORE / "blobs" / blob["digest"].replace(":", "-")
            assert str(link.resolve()) == blob["source"]
            assert link.stat().st_size == blob["size"]
    for item in result["requests"]:
        assert h.digest((ROOT / item["file"]).read_bytes()) == item["sha256"]
    return result


def begin() -> dict:
    result = pins()
    budget = ROOT / "campaign-budget.json"
    if not budget.exists():
        h.save(
            budget,
            h.canonical(
                {
                    "start_utc": h.datetime.now(h.UTC).isoformat(),
                    "start_monotonic": time.monotonic(),
                    "deadline_monotonic": time.monotonic() + 3000,
                    "boot_id": Path("/proc/sys/kernel/random/boot_id").read_text().strip(),
                }
            ),
        )
    saved = json.loads(budget.read_bytes())
    assert saved["boot_id"] == Path("/proc/sys/kernel/random/boot_id").read_text().strip()
    h.OVERALL_DEADLINE = saved["deadline_monotonic"]
    assert time.monotonic() < h.OVERALL_DEADLINE
    return result


def daemon() -> int:
    pid = int(Path("artifacts/local-judge/server-qwen-low768.pid").read_text())
    args = Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\0")
    assert Path(os.fsdecode(args[0])).name == "ollama" and b"serve" in args
    assert Path(f"/proc/{pid}/exe").resolve() == Path("/usr/local/bin/ollama").resolve()
    environ = dict(
        item.split(b"=", 1)
        for item in Path(f"/proc/{pid}/environ").read_bytes().split(b"\0")
        if b"=" in item
    )
    for key, value in {
        "CUDA_VISIBLE_DEVICES": "-1",
        "OLLAMA_NO_CLOUD": "1",
        "OLLAMA_NUM_PARALLEL": "1",
        "OLLAMA_MAX_LOADED_MODELS": "1",
        "OLLAMA_MODELS": str(STORE),
        "OLLAMA_HOST": "127.0.0.1:11435",
    }.items():
        assert environ[key.encode()] == value.encode()
    return pid


def placement(name: str, member: dict | None, *, wait_empty: bool = False) -> dict:
    server_pid = daemon()
    assert h.memory_available() >= 32 * 1024**3
    response = h.call(ROOT / name, BASE + "/api/ps")
    if member is None:
        for poll in range(1, 20):
            if not response["models"] or not wait_empty:
                break
            assert time.monotonic() + 0.25 < h.OVERALL_DEADLINE
            time.sleep(0.25)
            response = h.call(ROOT / f"{name}-poll-{poll}", BASE + "/api/ps")
        assert not response["models"]
        return {}
    assert len(response["models"]) == 1
    resident = response["models"][0]
    assert resident["digest"] == member["manifest_sha256"] and resident["size_vram"] == 0
    command = [
        line for line in LOG.read_text().splitlines() if 'msg="starting llama-server"' in line
    ][-1]
    assert "-ngl 0" in command and "-t 4" in command and "--host 127.0.0.1" in command
    assert "--spec-" not in command
    port = int(re.search(r"--port (\d+)", command)[1])
    expected = next(item for item in member["blobs"] if item["mediaType"].endswith(".model"))
    assert expected["digest"].replace(":", "-") in command
    runners = []
    for proc in Path("/proc").iterdir():
        if not proc.name.isdigit():
            continue
        try:
            args = proc.joinpath("cmdline").read_bytes().split(b"\0")
            if not args or Path(os.fsdecode(args[0])).name != "llama-server":
                continue
            if b"--port" not in args or args[args.index(b"--port") + 1] != str(port).encode():
                continue
            stat = proc.joinpath("stat").read_text().rsplit(")", 1)[1].split()
            assert int(stat[1]) == server_pid
            runners.append(int(proc.name))
        except (OSError, UnicodeError):
            continue
    assert len(runners) == 1
    record = {
        "server_pid": server_pid,
        "runner_pid": runners[0],
        "runner_port": port,
        "runner_command": command,
        "manifest_sha256": member["manifest_sha256"],
        "size_vram": 0,
        "memory_available": h.memory_available(),
    }
    h.save(ROOT / f"{name}.ownership.json", h.canonical(record))
    return record


def control(number: int, member: dict, operation: str) -> None:
    assert 1 <= number <= 3 and operation in ("load", "unload")
    options = json.loads((ROOT / "execution-pins.json").read_bytes())["settings"]["options"]
    placement(f"control-before-{number}", None if operation == "load" else member)
    response = h.call(
        ROOT / f"control-{number}-{operation}",
        BASE + "/api/generate",
        {
            "model": member["request_model"],
            "prompt": "",
            "stream": False,
            "keep_alive": "10m" if operation == "load" else 0,
            "options": options,
            "think": "low",
            "shift": False,
            "truncate": False,
        },
    )
    assert response["done"] is True and response.get("eval_count", 0) == 0
    assert not response.get("response") and not response.get("thinking")
    placement(
        f"control-placement-{number}",
        member if operation == "load" else None,
        wait_empty=operation == "unload",
    )


def prepare() -> None:
    assert Path(sys.prefix).name == ".venv-t8-core"
    protocol = json.loads(PROTOCOL.read_bytes())
    for name, expected in protocol["source_pins"].items():
        assert h.digest(Path(name).read_bytes()) == expected
    old = json.loads(
        Path("artifacts/local-judge/cpu-feasibility-v1/execution-pins.json").read_bytes()
    )
    assert h.memory_available() >= 64 * 1024**3
    daemon()
    ROOT.mkdir(exist_ok=False)
    settings = json.loads(h.canonical(protocol["shared_request_settings"]))
    settings.pop("decoding_policy")
    members, requests = [], []
    for original in protocol["models_in_fixed_order"]:
        member = dict(original)
        manifest = json.loads((STORE / member["store_manifest_path"]).read_bytes())
        blobs = []
        for item in [manifest["config"], *manifest["layers"]]:
            link = STORE / "blobs" / item["digest"].replace(":", "-")
            with link.open("rb") as stream:
                assert (
                    hashlib.file_digest(stream, "sha256").hexdigest()
                    == item["digest"].split(":")[1]
                )
            blobs.append(dict(item, source=str(link.resolve())))
        member["blobs"] = blobs
        members.append(member)
        for case in protocol["cases"]:
            index = case["index"]
            messages = json.loads(Path(case["source_request_path"]).read_bytes())["messages"]
            assert h.digest(h.canonical(messages)) == case["messages_sha256"]
            request = dict(settings, model=member["request_model"], messages=messages)
            filename = f"{member['member_id']}-request-{index}.json"
            raw = h.canonical(request)
            h.save(ROOT / filename, raw)
            requests.append(
                {
                    "member_id": member["member_id"],
                    "index": index,
                    "file": filename,
                    "sha256": h.digest(raw),
                }
            )
    h.save(
        ROOT / "execution-pins.json",
        h.canonical(
            {
                "protocol_sha256": h.digest(PROTOCOL.read_bytes()),
                "runner_sha256": h.digest(Path(__file__).read_bytes()),
                "helper_sha256": HELPER_SHA,
                "runtime_files_sha256": old["runtime_files_sha256"],
                "models": members,
                "requests": requests,
                "settings": settings,
                "input_sha256": {
                    **protocol["source_pins"],
                    "artifacts/local-judge/qwen-thinking-768-v1/service-closed.json": h.digest(
                        Path("artifacts/local-judge/qwen-thinking-768-v1/service-closed.json").read_bytes()
                    ),
                },
                "model_control_calls_max": 3,
                "metadata_calls_max": 256,
                "unload_poll_bound": (
                    "At most20 GET /api/ps per unload;0.25s between pending polls; "
                    "no model-control resend"
                ),
                "model_controls": [
                    "unload Qwen after renders",
                    "load Qwen before inferences",
                    "unload Qwen after inferences",
                ],
                "control_semantics": (
                    "Empty-prompt /api/generate native load/unload only; no generated warmups"
                ),
                "inherited_typical_p": "1.0 from pinned runtime; deprecated option not sent",
            }
        ),
    )
    print("Prepared three immutable requests; every blob fully verified; no inference", flush=True)


def render() -> None:
    frozen = begin()
    evidence = []
    for number, member in enumerate(frozen["models"]):
        mid = member["member_id"]
        for index in range(1, 4):
            request = next(
                r for r in frozen["requests"] if r["member_id"] == mid and r["index"] == index
            )
            payload = json.loads((ROOT / request["file"]).read_bytes())
            placement(f"pre-render-{mid}-{index}", None if index == 1 else member)
            response = h.call(
                ROOT / f"render-{mid}-{index}",
                BASE + "/api/chat",
                dict(payload, _debug_render_only=True),
            )
            assert response.get("eval_count", 0) == 0 and not response["message"]["content"]
            prompt = response["_debug_info"]["rendered_template"]
            old_prompt = Path(f"artifacts/local-judge/multi-m1-v1/rendered-qwen-{index}.txt").read_text()
            assert old_prompt.endswith("<think>\n")
            marker = "<|im_start|>system\n"
            assert old_prompt.startswith(marker)
            expected_prompt = marker + LOW_INSTRUCTION + "\n\n" + old_prompt[len(marker):]
            assert prompt == expected_prompt, "Actual low-effort rendered prompt changed"
            raw = prompt.encode()
            h.save(ROOT / f"rendered-{mid}-{index}.txt", raw)
            assert raw.isascii() and len(raw) <= 2048
            owned = placement(f"post-render-{mid}-{index}", member)
            counts = []
            for special in (False, True):
                result = h.call(
                    ROOT / f"tokens-{mid}-{index}-{special}",
                    f"http://127.0.0.1:{owned['runner_port']}/tokenize",
                    {"content": prompt, "add_special": special, "parse_special": True},
                )
                counts.append(len(result["tokens"]))
                placement(f"post-tokenize-{mid}-{index}-{special}", member)
            assert max(counts) + 1664 <= 4096
            evidence.append(
                {
                    "member_id": mid,
                    "index": index,
                    "request_sha256": request["sha256"],
                    "rendered_sha256": h.digest(raw),
                    "bytes": len(raw),
                    "token_counts": counts,
                    "ownership": owned,
                }
            )
        if number == 0:
            control(1, member, "unload")
    files = [file for file in ROOT.iterdir() if file.is_file()]
    h.save(
        ROOT / "render-gate.json",
        h.canonical(
            {
                "status": "passed",
                "requests": evidence,
                "execution_pins_sha256": h.digest((ROOT / "execution-pins.json").read_bytes()),
                "evidence_sha256": {file.name: h.digest(file.read_bytes()) for file in files},
            }
        ),
    )
    print("Qwen-low actual-render render/tokenizer/CPU/no-draft gates passed; no inference", flush=True)


def infer() -> None:
    frozen = begin()
    gate = json.loads((ROOT / "render-gate.json").read_bytes())
    assert gate["status"] == "passed"
    assert gate["execution_pins_sha256"] == h.digest((ROOT / "execution-pins.json").read_bytes())
    for name, expected in gate["evidence_sha256"].items():
        assert h.digest((ROOT / name).read_bytes()) == expected
    for rendered, original in zip(gate["requests"], frozen["requests"], strict=True):
        assert (rendered["member_id"], rendered["index"]) == (
            original["member_id"],
            original["index"],
        )
        assert rendered["request_sha256"] == original["sha256"]
        assert max(rendered["token_counts"]) + 1664 <= 4096
    records = []
    for number, member in enumerate(frozen["models"]):
        mid = member["member_id"]
        control(2, member, "load")
        for index in range(1, 4):
            item = next(
                r for r in frozen["requests"] if r["member_id"] == mid and r["index"] == index
            )
            assert h.digest((ROOT / item["file"]).read_bytes()) == item["sha256"]
            placement(f"before-inference-{mid}-{index}", member)
            response, backend_capture = captured_observation(
                mid, index, member, json.loads((ROOT / item["file"]).read_bytes())
            )
            # RC-1: one API observation may have two internal completion passes.
            # N=768 is per pass; <=768 is final-score ADMISSION, not total prevention.
            assert type(response.get("eval_count")) is int and 0 <= response["eval_count"] <= 1536
            score, error = None, None
            try:
                assert response["model"] == member["request_model"]
                assert response["done"] is True and response["done_reason"] == "stop"
                assert response["eval_count"] <= 768 and response["prompt_eval_count"] + 1664 <= 4096
                content = response["message"]["content"]
                assert len(content.encode()) <= 4096
                value = json.loads(
                    content,
                    object_pairs_hook=h.unique,
                    parse_int=Decimal,
                    parse_float=Decimal,
                    parse_constant=lambda _: (_ for _ in ()).throw(ValueError("nonfinite")),
                )
                assert isinstance(value, dict) and set(value) == {"score"}
                exact = value["score"]
                assert type(exact) is Decimal and exact.is_finite()
                assert exact in tuple(map(Decimal, ["0", ".25", ".5", ".75", "1"]))
                score = float(exact)
            except Exception as exc:
                error = f"{type(exc).__name__}: {exc}"
            record = {
                "member_id": mid,
                "index": index,
                "status": "unavailable" if error else "scored",
                "score": score,
                "validation_error": error,
                "thinking_bytes": len(response["message"].get("thinking", "").encode()),
                "prompt_eval_count": response.get("prompt_eval_count"),
                "eval_count": response.get("eval_count"),
                "per_backend_prediction_limit": 768,
                "max_internal_completion_passes": 2,
                "aggregate_compute_bound": 1536,
                "aggregate_score_admission_limit": 768,
                "backend_log_sha256": backend_capture["sha256"],
                "total_duration_ns": response.get("total_duration"),
            }
            h.save(ROOT / f"validated-{mid}-{index}.json", h.canonical(record))
            records.append(record)
            print(json.dumps(record), flush=True)
        control(3, member, "unload")
    h.save(ROOT / "observations.json", h.canonical(records))


if __name__ == "__main__":
    {"prepare": prepare, "render": render, "infer": infer}[sys.argv[1]]()
