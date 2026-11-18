"""Prespecified, single-attempt CPU judge feasibility; never reads ML/test data."""

import hashlib
import http.client
import json
import re
import signal
import sys
import time
import urllib.parse
from datetime import UTC, datetime
from pathlib import Path

from cmt_verifier import CompletionInput
from cmt_verifier.format_contracts import FormatRequest, SeriesAnswerContract
from cmt_verifier.format_worker import validate_format

ROOT = Path("artifacts/local-judge/cpu-feasibility-v1")
BASE = "http://127.0.0.1:11435"
PROTOCOL = Path("results/reviews/local_judge_feasibility_protocol.json")
OVERALL_DEADLINE = float("inf")


def canonical(value: object) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode()


def digest(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def save(path: Path, raw: bytes) -> None:
    with path.open("xb") as stream:
        stream.write(raw)


def memory_available() -> int:
    rows = dict(line.split(":", 1) for line in Path("/proc/meminfo").read_text().splitlines())
    return int(rows["MemAvailable"].split()[0]) * 1024


def deadline_expired(signum: int, frame: object) -> None:
    raise TimeoutError("absolute request/probe deadline")


def start_budget() -> None:
    global OVERALL_DEADLINE
    path = ROOT / "probe-budget.json"
    if not path.exists():
        first = json.loads((ROOT / "render-1.attempt.json").read_bytes())["utc"]
        elapsed = (datetime.now(UTC) - datetime.fromisoformat(first)).total_seconds()
        save(
            path,
            canonical(
                {
                    "start_utc": first,
                    "budget_seconds": 2100,
                    "deadline_monotonic": time.monotonic() + 2100 - elapsed,
                }
            ),
        )
    OVERALL_DEADLINE = json.loads(path.read_bytes())["deadline_monotonic"]
    assert time.monotonic() < OVERALL_DEADLINE


def verify_pins() -> dict:
    pins = json.loads((ROOT / "execution-pins.json").read_bytes())
    assert digest(PROTOCOL.read_bytes()) == pins["protocol_sha256"]
    for name, expected in pins["runtime_files_sha256"].items():
        with Path(name).open("rb") as stream:
            assert hashlib.file_digest(stream, "sha256").hexdigest() == expected
    for item in pins["requests"]:
        assert digest((ROOT / f"request-{item['index']}.json").read_bytes()) == item["sha256"]
    store = json.loads(Path("artifacts/local-judge/isolated-store.json").read_bytes())
    manifest = Path(store["store"]) / "manifests/registry.ollama.ai/library/gemma4/31b"
    assert digest(manifest.read_bytes()) == store["manifest_sha256"]
    for blob in store["blobs"]:
        assert Path(blob["link"]).resolve() == Path(blob["source"])
        assert Path(blob["source"]).stat().st_size == blob["bytes"]
    return pins


def call(path: Path, endpoint: str, payload: object | None = None) -> dict:
    assert time.monotonic() < OVERALL_DEADLINE
    # Durable attempt marker prevents an interrupted attempt from being silently repeated.
    save(
        path.with_suffix(".attempt.json"),
        canonical(
            {
                "utc": datetime.now(UTC).isoformat(),
                "endpoint": endpoint,
                "request_sha256": None if payload is None else digest(canonical(payload)),
            }
        ),
    )
    start = time.monotonic()
    url = urllib.parse.urlsplit(endpoint)
    assert url.scheme == "http" and url.hostname == "127.0.0.1"
    connection = http.client.HTTPConnection(url.hostname, url.port, timeout=5)
    raw = bytearray()
    status = None
    error = None
    previous = signal.signal(signal.SIGALRM, deadline_expired)
    signal.setitimer(signal.ITIMER_REAL, min(600, OVERALL_DEADLINE - start))
    try:
        connection.connect()
        connection.sock.settimeout(max(0.001, 600 - (time.monotonic() - start)))
        connection.request(
            "GET" if payload is None else "POST",
            url.path,
            body=None if payload is None else canonical(payload),
            headers={"Content-Type": "application/json"},
        )
        with connection.getresponse() as response:
            status = response.status
            # Whole-body deadline includes loading and response reads. No retry.
            while not response.isclosed():
                remaining = 600 - (time.monotonic() - start)
                if remaining <= 0:
                    raise TimeoutError("whole-response deadline")
                response.fp.raw._sock.settimeout(remaining)
                part = response.read1(min(4096, 65537 - len(raw)))
                if not part:
                    break
                raw.extend(part)
                if len(raw) > 65536:
                    raise ValueError("response body overflow")
            if response.length not in (None, 0):
                raise ValueError("incomplete Content-Length body")
            if status != 200:
                raise ValueError(f"HTTP status {status}")
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
    finally:
        connection.close()
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)
    save(path.with_suffix(".raw.json"), bytes(raw))
    save(
        path.with_suffix(".outcome.json"),
        canonical(
            {
                "http_status": status,
                "wall_seconds": time.monotonic() - start,
                "bytes": len(raw),
                "error": error,
                "uncertain_execution": error is not None,
            }
        ),
    )
    if error is not None:
        raise RuntimeError(error)
    return json.loads(raw)


def placement(path: Path) -> None:
    assert memory_available() >= 32 * 1024**3
    state = call(path, BASE + "/api/ps")
    assert len(state["models"]) == 1
    model = state["models"][0]
    assert model["digest"] == "6316f0629137b426c9d9b853ffc4c8209589f30ee39aebede6285096c0ff47e7"
    assert model["size_vram"] == 0


def prepare() -> None:
    ROOT.mkdir(exist_ok=False)
    protocol = json.loads(PROTOCOL.read_bytes())
    for name, expected in protocol["source_pins"].items():
        assert digest(Path(name).read_bytes()) == expected
    pins = {}
    for file in [Path("/usr/local/bin/ollama"), *Path("/usr/local/lib/ollama").iterdir()]:
        if file.is_file() and not file.is_symlink():
            with file.open("rb") as stream:
                pins[str(file)] = hashlib.file_digest(stream, "sha256").hexdigest()
    settings = protocol["request_settings"]
    settings["keep_alive"] = "10m"
    settings["options"].update(
        {
            "top_k": 64,
            "top_p": 0.95,
            "min_p": 0,
            "repeat_last_n": 64,
            "repeat_penalty": 1,
            "presence_penalty": 0,
            "frequency_penalty": 0,
            "num_keep": 4,
            "num_batch": 512,
            "stop": [],
        }
    )
    requests = []
    for index, fixture in enumerate(protocol["fixtures"]["cases"], 1):
        candidate = fixture["candidate_final_utf8"].encode()
        result = validate_format(
            FormatRequest(
                request_id=f"local-probe-{index}",
                problem_id="excluded-software-p1",
                group_id="feasibility-only",
                sample_id=str(index),
                answer_contract=SeriesAnswerContract(),
            ),
            CompletionInput(raw=b"<final>" + candidate + b"</final>"),
        )
        assert result.status == "valid" and result.final_json == candidate
        messages = fixture["messages"]
        assert digest(canonical(messages)) == fixture["messages_sha256"]
        request = dict(settings, messages=messages)
        raw = canonical(request)
        save(ROOT / f"request-{index}.json", raw)
        requests.append({"index": index, "sha256": digest(raw)})
    save(
        ROOT / "execution-pins.json",
        canonical(
            {
                "protocol_sha256": digest(PROTOCOL.read_bytes()),
                "runtime_files_sha256": pins,
                "settings": settings,
                "requests": requests,
                "inherited_typical_p": "1.0 from pinned DefaultOptions; deprecated option not sent",
                "tokenizer_gate": (
                    "Native debug render + own runner tokenize with parse_special true, "
                    "both add_special variants; max count +256 <=4096"
                ),
                "tokenize_calls_max": 6,
                "inference_calls_max": 3,
                "retries": 0,
                "keep_alive": "10m for own CPU runner; no shared daemon writes",
                "memory_available_before_load": memory_available(),
            }
        ),
    )
    assert memory_available() >= 64 * 1024**3
    print("Prepared three frozen reference-free requests; no inference")


def render() -> None:
    start_budget()
    pins = verify_pins()
    evidence = []
    for index in range(1, 4):
        request = json.loads((ROOT / f"request-{index}.json").read_bytes())
        reused = False
        if index == 1:
            # Explicitly audited complete debug response from the initial client EOF bug.
            approval = json.loads((ROOT / "render-1.reuse-approved.json").read_bytes())
            prior = ROOT / "render-1.raw.json"
            assert digest(prior.read_bytes()) == approval["raw_sha256"]
            attempted = json.loads((ROOT / "render-1.attempt.json").read_bytes())
            assert attempted["request_sha256"] == digest(
                canonical(dict(request, _debug_render_only=True))
            )
            assert attempted["endpoint"] == BASE + "/api/chat"
            result = json.loads(prior.read_bytes())
            reused = True
        else:
            result = call(
                ROOT / f"render-{index}", BASE + "/api/chat", dict(request, _debug_render_only=True)
            )
        assert result.get("eval_count", 0) == 0
        prompt = result["_debug_info"]["rendered_template"]
        raw = prompt.encode()
        save(ROOT / f"rendered-{index}.txt", raw)
        assert raw.isascii() and len(raw) <= 2048
        placement(ROOT / f"render-placement-{index}")
        log = Path("artifacts/local-judge/server-cpu.log").read_text()
        command = [line for line in log.splitlines() if 'msg="starting llama-server"' in line][-1]
        assert "-ngl 0" in command and "-t 4" in command and "--host 127.0.0.1" in command
        port = int(re.search(r"--port (\d+)", command)[1])
        counts = []
        for special in (False, True):
            tokenized = call(
                ROOT / f"tokens-{index}-{special}",
                f"http://127.0.0.1:{port}/tokenize",
                {"content": prompt, "add_special": special, "parse_special": True},
            )
            counts.append(len(tokenized["tokens"]))
        assert max(counts) + 256 <= 4096
        evidence.append(
            {
                "index": index,
                "request_sha256": digest(canonical(request)),
                "rendered_sha256": digest(raw),
                "bytes": len(raw),
                "token_counts": counts,
                "runner_command": command,
                "reused_completed_debug_response": reused,
            }
        )
    files = [p for p in ROOT.iterdir() if p.is_file() and p.name != "render-gate.json"]
    save(
        ROOT / "render-gate.json",
        canonical(
            {
                "status": "passed",
                "requests": evidence,
                "execution_pins_sha256": digest((ROOT / "execution-pins.json").read_bytes()),
                "evidence_sha256": {p.name: digest(p.read_bytes()) for p in files},
                "runtime_files_sha256": pins["runtime_files_sha256"],
            }
        ),
    )
    print("All three native render/tokenizer and CPU-placement gates passed; no inference")


def unique(pairs: list) -> dict:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate response key")
        result[key] = value
    return result


def infer() -> None:
    start_budget()
    pins = verify_pins()
    gate = json.loads((ROOT / "render-gate.json").read_bytes())
    assert gate["status"] == "passed"
    assert gate["execution_pins_sha256"] == digest((ROOT / "execution-pins.json").read_bytes())
    assert gate["runtime_files_sha256"] == pins["runtime_files_sha256"]
    for name, expected in gate["evidence_sha256"].items():
        assert digest((ROOT / name).read_bytes()) == expected
    for rendered, original in zip(gate["requests"], pins["requests"], strict=True):
        assert rendered["index"] == original["index"]
        assert rendered["request_sha256"] == original["sha256"]
        assert max(rendered["token_counts"]) + 256 <= 4096
    outcomes = []
    for item in pins["requests"]:
        index = item["index"]
        raw = (ROOT / f"request-{index}.json").read_bytes()
        assert digest(raw) == item["sha256"]
        placement(ROOT / f"before-inference-{index}")
        result = call(ROOT / f"inference-{index}", BASE + "/api/chat", json.loads(raw))
        placement(ROOT / f"after-inference-{index}")
        error = None
        score = None
        try:
            assert result["done"] is True and result["done_reason"] == "stop"
            assert result["model"] == "gemma4:31b" and result["eval_count"] <= 128
            assert result["prompt_eval_count"] + 256 <= 4096
            assert not result["message"].get("thinking")
            answer = json.loads(
                result["message"]["content"],
                object_pairs_hook=unique,
                parse_constant=lambda _: (_ for _ in ()).throw(ValueError("nonfinite")),
            )
            assert isinstance(answer, dict) and set(answer) == {"score"}
            assert type(answer["score"]) in (int, float)
            assert answer["score"] in (0, 0.25, 0.5, 0.75, 1)
            score = answer["score"]
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
        outcome = {
            "index": index,
            "status": "unavailable" if error else "scored",
            "score": score,
            "validation_error": error,
            "prompt_eval_count": result.get("prompt_eval_count"),
            "eval_count": result.get("eval_count"),
            "total_duration_ns": result.get("total_duration"),
        }
        save(ROOT / f"validated-{index}.json", canonical(outcome))
        outcomes.append(outcome)
        print(json.dumps(outcome), flush=True)
    save(ROOT / "observations.json", canonical(outcomes))


if __name__ == "__main__":
    {"prepare": prepare, "render": render, "infer": infer}[sys.argv[1]]()
