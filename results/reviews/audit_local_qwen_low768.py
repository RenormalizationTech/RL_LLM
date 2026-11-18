"""Independent Decimal and observed internal-pass/context audit; no model calls."""

import hashlib
import json
import re
import statistics
from datetime import datetime
from decimal import Decimal
from pathlib import Path

ROOT = Path("artifacts/local-judge/qwen-low-768-v1")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def unique(items):
    result = {}
    for key, value in items:
        if key in result:
            raise ValueError("Duplicate key")
        result[key] = value
    return result


def parse(raw):
    return json.loads(raw, object_pairs_hook=unique, parse_int=Decimal, parse_float=Decimal,
        parse_constant=lambda _: (_ for _ in ()).throw(ValueError("Nonfinite number")))


def main():
    protocol = Path("results/reviews/local_qwen_low768_protocol.json")
    plan = json.loads(protocol.read_bytes())
    pins = json.loads((ROOT / "execution-pins.json").read_bytes())
    assert sha(protocol) == pins["protocol_sha256"]
    assert sha("results/reviews/probe_local_qwen_low768.py") == pins["runner_sha256"]
    assert sha("results/reviews/probe_local_judge_http900.py") == pins["helper_sha256"]
    gate = json.loads((ROOT / "render-gate.json").read_bytes())
    for name, expected in gate["evidence_sha256"].items():
        assert sha(ROOT / name) == expected, name
    for name, count in [("inference-*.attempt.json", 3), ("render-*.attempt.json", 3),
                        ("tokens-*.attempt.json", 6)]:
        assert len(list(ROOT.glob(name))) == count, name
    assert len(list(ROOT.glob("control-*-load.attempt.json"))) + len(list(
        ROOT.glob("control-*-unload.attempt.json"))) == 3
    metadata = len(list(ROOT.glob("*.attempt.json"))) - 15
    assert 0 <= metadata <= 256
    budget = json.loads((ROOT / "campaign-budget.json").read_bytes())
    observations, evidence = [], {}
    for case in plan["cases"]:
        i = case["index"]
        prefix = ROOT / f"inference-qwen-{i}"
        rawfile = prefix.with_suffix(".raw.json")
        outcome = json.loads(prefix.with_suffix(".outcome.json").read_bytes())
        attempt = json.loads(prefix.with_suffix(".attempt.json").read_bytes())
        request = next(r for r in pins["requests"] if r["index"] == i)
        assert attempt["request_sha256"] == request["sha256"] == sha(ROOT / request["file"])
        assert attempt["endpoint"] == "http://127.0.0.1:11435/api/chat"
        started = datetime.fromisoformat(attempt["utc"]).timestamp()
        assert started + outcome["wall_seconds"] <= datetime.fromisoformat(budget["start_utc"]).timestamp() + 3000
        assert outcome["wall_seconds"] <= 900 and outcome["http_status"] == 200
        assert outcome["error"] is None and outcome["uncertain_execution"] is False
        response = parse(rawfile.read_bytes())
        tokens = response["eval_count"]
        assert type(tokens) is Decimal and tokens == tokens.to_integral_value() and 0 <= tokens <= 1536
        content, score, error = response["message"]["content"], None, None
        try:
            assert response["model"] == pins["models"][0]["request_model"]
            assert response["done"] is True and response["done_reason"] == "stop"
            assert tokens <= 768 and response["prompt_eval_count"] + 1664 <= 4096
            assert type(content) is str and len(content.encode()) <= 4096
            value = parse(content)
            assert type(value) is dict and set(value) == {"score"}
            score = value["score"]
            assert type(score) is Decimal and score.is_finite()
            assert score in tuple(map(Decimal, ["0", ".25", ".5", ".75", "1"]))
        except Exception as exc:
            score, error = None, f"{type(exc).__name__}: {exc}"
        recorded = json.loads((ROOT / f"validated-qwen-{i}.json").read_bytes())
        assert recorded["status"] == ("scored" if score is not None else "unavailable")
        assert recorded["score"] == (float(score) if score is not None else None)
        logfile, capturefile = ROOT / f"backend-qwen-{i}.log", ROOT / f"backend-qwen-{i}.capture.json"
        capture = json.loads(capturefile.read_bytes())
        assert capture["complete_interval"] and capture["api_call_completed"] and capture["phase_error"] is None
        assert capture["captured_bytes"] == logfile.stat().st_size == capture["sampled_interval_bytes"] <= 524288
        assert capture["sha256"] == sha(logfile) == recorded["backend_log_sha256"]
        assert capture["hash_scope"] == "sampled_complete_interval"
        log = logfile.read_text()
        passes = log.count('msg="llama-server completion request"')
        contexts = [tuple(map(int, x)) for x in re.findall(
            r"new prompt, n_ctx_slot = (\d+), n_keep = (\d+), task.n_tokens = (\d+)", log)]
        truncated = [int(x) for x in re.findall(r"stop processing: n_tokens = \d+, truncated = (\d+)", log)]
        assert 1 <= passes <= 2 and len(contexts) == len(truncated) == passes
        assert all(ctx == 4096 and keep == 4 and n + 768 <= ctx for ctx, keep, n in contexts)
        assert all(x == 0 for x in truncated)
        assert contexts[0][2] == int(response["prompt_eval_count"])
        assert not re.search(r"truncating|context shift|context full", log, re.I)
        expected = Decimal(str(case["private_expected_score"]))
        observations.append(dict(case=i, status=recorded["status"],
            score=str(score) if score is not None else None, expected=str(expected),
            matches_expected=score == expected if score is not None else None,
            validation_error=error, wall_seconds=outcome["wall_seconds"],
            reported_aggregate_tokens=int(tokens), observed_backend_passes=passes,
            observed_contexts=[dict(context=c, keep=k, prompt_tokens=n) for c, k, n in contexts],
            thinking_bytes=len(response["message"].get("thinking", "").encode()), raw_sha256=sha(rawfile)))
        for p in [rawfile, prefix.with_suffix(".outcome.json"), prefix.with_suffix(".attempt.json"), logfile, capturefile]:
            evidence[str(p)] = sha(p)
    assert json.loads((ROOT / "control-placement-3.raw.json").read_bytes())["models"] == []
    report = dict(schema_version=1, audit_status="passed",
        feasibility="passed" if all(x["matches_expected"] is True for x in observations) else "failed",
        observations=observations, scored=sum(x["status"] == "scored" for x in observations),
        unavailable=sum(x["status"] == "unavailable" for x in observations),
        valid_score_mismatches=sum(x["matches_expected"] is False for x in observations),
        mean_wall_seconds=statistics.mean(x["wall_seconds"] for x in observations),
        calls=dict(inference=3, render=3, tokenize=6, controls=3, metadata=metadata,
                   observed_backend_passes=sum(x["observed_backend_passes"] for x in observations)),
        GPU_calls=0, training_judge_qualified=False,
        limits="Three known variants of one excluded public problem; not untouched calibration or judge qualification. Backend sampled-interval logs show observed pass/context/truncation behavior, not cryptographic source linkage or independent hard cancellation/token prevention.",
        pins={**evidence, **{str(p): sha(p) for p in [protocol, Path(__file__), ROOT / "execution-pins.json",
            ROOT / "render-gate.json", ROOT / "campaign-budget.json", ROOT / "observations.json"]}})
    with Path("results/reviews/local_qwen_low768_results.json").open("x") as out:
        json.dump(report, out, indent=2)
        out.write("\n")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
