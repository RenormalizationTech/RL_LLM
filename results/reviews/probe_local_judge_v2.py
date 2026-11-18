"""Known-software thinking-mode probe; preserves the failed v1 experiment."""

import importlib.util
import json
import re
import sys
import time
from decimal import Decimal
from pathlib import Path

HELPER = Path("results/reviews/probe_local_judge.py")
HELPER_SHA = "76bd1431fbae7f4c5935d54da1e920ed677aa960e7911b3a7db76ee3aba5cbbb"
spec = importlib.util.spec_from_file_location("cmt_probe_v1_helpers", HELPER)
helper = importlib.util.module_from_spec(spec)
spec.loader.exec_module(helper)
assert helper.digest(HELPER.read_bytes()) == HELPER_SHA
ROOT = Path("artifacts/local-judge/cpu-feasibility-v2-thinking")
PROTOCOL = Path("results/reviews/local_judge_feasibility_v2_protocol.json")
BASE = "http://127.0.0.1:11435"
helper.ROOT, helper.PROTOCOL = ROOT, PROTOCOL


def prepare() -> None:
    assert Path(sys.prefix).name == ".venv-t8-core"
    protocol = json.loads(PROTOCOL.read_bytes())
    for name, expected in protocol["source_pins"].items():
        assert helper.digest(Path(name).read_bytes()) == expected
    prior = json.loads(
        Path("artifacts/local-judge/cpu-feasibility-v1/execution-pins.json").read_bytes()
    )
    for name, expected in prior["runtime_files_sha256"].items():
        with Path(name).open("rb") as stream:
            assert helper.hashlib.file_digest(stream, "sha256").hexdigest() == expected
    assert helper.memory_available() >= 64 * 1024**3
    ROOT.mkdir(exist_ok=False)
    settings = json.loads(helper.canonical(prior["settings"]))
    settings["think"] = True
    settings["options"]["num_predict"] = 512
    requests = []
    for index, fixture in enumerate(protocol["fixtures"]["cases"], 1):
        final = fixture["candidate_final_utf8"].encode()
        request = helper.FormatRequest(
            request_id=f"v2-format-{index}",
            problem_id="excluded-software-p1",
            group_id="software-only",
            sample_id=str(index),
            answer_contract=helper.SeriesAnswerContract(),
        )
        result = helper.validate_format(
            request, helper.CompletionInput(raw=b"<final>" + final + b"</final>")
        )
        assert result.status == "valid" and result.final_json == final
        messages = fixture["messages"]
        assert helper.digest(helper.canonical(messages)) == fixture["messages_sha256"]
        old = json.loads(
            Path(f"artifacts/local-judge/cpu-feasibility-v1/request-{index}.json").read_bytes()
        )
        assert messages == old["messages"]
        payload = dict(settings, messages=messages)
        raw = helper.canonical(payload)
        helper.save(ROOT / f"request-{index}.json", raw)
        requests.append({"index": index, "sha256": helper.digest(raw)})
    helper.save(
        ROOT / "execution-pins.json",
        helper.canonical(
            {
                "protocol_sha256": helper.digest(PROTOCOL.read_bytes()),
                "runtime_files_sha256": prior["runtime_files_sha256"],
                "settings": settings,
                "requests": requests,
                "helper_sha256": HELPER_SHA,
                "runner_sha256": helper.digest(Path(__file__).read_bytes()),
                "tokenizer_gate": "max(native counts)+512 output+128 safety<=4096",
                "memory_available_before_load": helper.memory_available(),
                "inference_calls_max": 3,
                "render_calls_max": 3,
                "tokenize_calls_max": 6,
                "retry_count": 0,
                "scope": "known-software tuning; no acceptance evidence",
            }
        ),
    )
    print("Prepared three frozen v2 requests; no inference", flush=True)


def begin() -> dict:
    pins = helper.verify_pins()
    assert helper.digest(Path(__file__).read_bytes()) == pins["runner_sha256"]
    budget = ROOT / "probe-budget.json"
    if not budget.exists():
        helper.save(
            budget,
            helper.canonical(
                {
                    "start_utc": helper.datetime.now(helper.UTC).isoformat(),
                    "deadline_monotonic": time.monotonic() + 2100,
                    "budget_seconds": 2100,
                }
            ),
        )
    helper.OVERALL_DEADLINE = json.loads(budget.read_bytes())["deadline_monotonic"]
    assert time.monotonic() < helper.OVERALL_DEADLINE
    return pins


def render() -> None:
    pins = begin()
    evidence = []
    for item in pins["requests"]:
        index = item["index"]
        payload = json.loads((ROOT / f"request-{index}.json").read_bytes())
        response = helper.call(
            ROOT / f"render-{index}", BASE + "/api/chat", dict(payload, _debug_render_only=True)
        )
        assert response.get("eval_count", 0) == 0 and not response["message"]["content"]
        prompt = response["_debug_info"]["rendered_template"]
        raw = prompt.encode()
        helper.save(ROOT / f"rendered-{index}.txt", raw)
        assert raw.isascii() and len(raw) <= 2048
        helper.placement(ROOT / f"render-placement-{index}")
        command = [
            line
            for line in Path("artifacts/local-judge/server-cpu.log").read_text().splitlines()
            if 'msg="starting llama-server"' in line
        ][-1]
        assert "-ngl 0" in command and "-t 4" in command and "--host 127.0.0.1" in command
        port = int(re.search(r"--port (\d+)", command)[1])
        counts = []
        for special in (False, True):
            result = helper.call(
                ROOT / f"tokens-{index}-{special}",
                f"http://127.0.0.1:{port}/tokenize",
                {"content": prompt, "add_special": special, "parse_special": True},
            )
            counts.append(len(result["tokens"]))
        assert max(counts) + 640 <= 4096
        evidence.append(
            {
                "index": index,
                "request_sha256": item["sha256"],
                "rendered_sha256": helper.digest(raw),
                "bytes": len(raw),
                "token_counts": counts,
                "native_prompt_suffix": prompt[-200:],
                "runner_command": command,
            }
        )
    files = list(ROOT.iterdir())
    helper.save(
        ROOT / "render-gate.json",
        helper.canonical(
            {
                "status": "passed",
                "requests": evidence,
                "execution_pins_sha256": helper.digest((ROOT / "execution-pins.json").read_bytes()),
                "evidence_sha256": {file.name: helper.digest(file.read_bytes()) for file in files},
            }
        ),
    )
    print("V2 native render/tokenizer/CPU gates passed; no inference", flush=True)


def infer() -> None:
    pins = begin()
    gate = json.loads((ROOT / "render-gate.json").read_bytes())
    assert gate["status"] == "passed"
    assert gate["execution_pins_sha256"] == helper.digest(
        (ROOT / "execution-pins.json").read_bytes()
    )
    for name, expected in gate["evidence_sha256"].items():
        assert helper.digest((ROOT / name).read_bytes()) == expected
    for rendered, request in zip(gate["requests"], pins["requests"], strict=True):
        assert rendered["index"] == request["index"]
        assert rendered["request_sha256"] == request["sha256"]
        assert max(rendered["token_counts"]) + 640 <= 4096
    outcomes = []
    for item in pins["requests"]:
        index = item["index"]
        helper.placement(ROOT / f"before-inference-{index}")
        payload = json.loads((ROOT / f"request-{index}.json").read_bytes())
        response = helper.call(ROOT / f"inference-{index}", BASE + "/api/chat", payload)
        helper.placement(ROOT / f"after-inference-{index}")
        error, score = None, None
        try:
            assert response["done"] is True and response["done_reason"] == "stop"
            assert response["model"] == "gemma4:31b" and response["eval_count"] <= 512
            assert response["prompt_eval_count"] + 640 <= 4096
            content = response["message"]["content"]
            assert len(content.encode()) <= 4096
            value = json.loads(
                content,
                object_pairs_hook=helper.unique,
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
            "index": index,
            "status": "unavailable" if error else "scored",
            "score": score,
            "validation_error": error,
            "thinking_bytes": len(response["message"].get("thinking", "").encode()),
            "prompt_eval_count": response.get("prompt_eval_count"),
            "eval_count": response.get("eval_count"),
            "total_duration_ns": response.get("total_duration"),
        }
        helper.save(ROOT / f"validated-{index}.json", helper.canonical(record))
        outcomes.append(record)
        print(json.dumps(record), flush=True)
    helper.save(ROOT / "observations.json", helper.canonical(outcomes))


if __name__ == "__main__":
    {"prepare": prepare, "render": render, "infer": infer}[sys.argv[1]]()
