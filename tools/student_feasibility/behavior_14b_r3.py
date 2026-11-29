"""T7 starting-policy screen, separate from synthetic memory smoke.

This entrypoint never reads train/test/judge views. Reference access is restricted
at the role-only loader, immediately filtered, and passed only to the verifier.
"""

from __future__ import annotations

import hashlib
import importlib
import json
import os
from collections import Counter
from pathlib import Path
from typing import Any

from tools.student_feasibility import runtime_14b_r3 as common


def validate_packets(
    public_raw: bytes, token_raw: bytes, selection: dict[str, Any], preflight: dict[str, Any]
) -> tuple[dict[str, Any], dict[tuple[str, str], Any]]:
    common.validate_preflight(preflight)
    common.require(
        selection.get("selection_version") == common.SELECTION_VERSION
        and selection.get("sampling_namespace") == common.SAMPLING_NAMESPACE,
        "4B or foreign selection cannot satisfy 14B",
    )
    common.require(
        hashlib.sha256(public_raw).hexdigest() == selection["public_rows_sha256"],
        "selected public payload hash mismatch",
    )
    common.require(
        hashlib.sha256(token_raw).hexdigest() == preflight["tokenized_payload_sha256"],
        "tokenized payload hash mismatch",
    )
    rows = [json.loads(line) for line in public_raw.splitlines()]
    tokens = [json.loads(line) for line in token_raw.splitlines()]
    expected = {e["example_id"]: e for e in selection["entries"]}
    common.require(len(expected) == len(rows) == 32, "selection/public count mismatch")
    common.require(
        len({e["leakage_group_id"] for e in expected.values()}) == 32, "duplicate selection group"
    )
    common.require(
        Counter(e["family"] for e in expected.values()) == {"p1": 12, "sw": 12, "normal_order": 8},
        "selection family quotas",
    )
    by_id = {row["example_id"]: row for row in rows}
    common.require(set(by_id) == set(expected), "selected IDs mismatch")
    for eid, row in by_id.items():
        common.require(
            hashlib.sha256(row["prompt"].encode()).hexdigest() == expected[eid]["prompt_sha256"],
            "public prompt hash mismatch",
        )
    by_token = {(row["example_id"], row["config_id"]): row for row in tokens}
    summaries = {(r["example_id"], r["config_id"]): r for r in preflight["rendered_inputs"]}
    common.require(
        len(tokens) == len(by_token) == 32
        and set(by_token) == set(summaries)
        and set(by_token) == {(eid, "T14") for eid in expected},
        "tokenized packet identity mismatch",
    )
    for key, row in by_token.items():
        summary = summaries[key]
        common.require(
            len(row["input_ids"]) == summary["prompt_tokens"] <= 4096,
            "prompt token length mismatch",
        )
        common.require(
            common.digest(row["input_ids"]) == summary["token_ids_sha256"],
            "prompt token hash mismatch",
        )
        common.require(
            hashlib.sha256(row["rendered_prompt"].encode()).hexdigest()
            == summary["rendered_prompt_sha256"],
            "rendered prompt hash mismatch",
        )
    for entry in expected.values():
        for config in ("T14",):
            common.require(
                entry["sampling_seeds"][config]
                == [common.seed_for(config, entry["leakage_group_id"], i) for i in range(4)],
                "frozen sampling seeds mismatch",
            )
    return by_id, by_token


def selected_references(
    dataset: Path, selection: dict[str, Any], public: dict[str, Any]
) -> dict[str, Any]:
    storage = importlib.import_module("cmt_rl.dataset_sealed")
    rows = storage.load_reference_examples(
        dataset,
        expected_content_sha256=selection["dataset_content_sha256"],
        partition="ml_development",
        role="model_selection",
        expected_purpose="sealed_ml",
    )
    # Do not log, retain or render any non-selected row.
    selected = {r.public.example_id: r for r in rows if r.public.example_id in public}
    del rows
    common.require(set(selected) == set(public), "selected references missing")
    entries = {e["example_id"]: e for e in selection["entries"]}
    for eid, reference in selected.items():
        assignment = reference.private.assignment
        common.require(
            assignment.leakage_group_id == entries[eid]["leakage_group_id"]
            and assignment.family == entries[eid]["family"],
            "reference identity mismatch",
        )
        common.require(
            reference.public.model_dump(mode="json") == public[eid],
            "loaded public row differs from frozen public packet",
        )
    return selected


def verify(reference: Any, entry: dict[str, Any], sample: int, raw: bytes, truncated: bool) -> Any:
    contracts = importlib.import_module("cmt_verifier.contracts")
    private = reference.private.reference
    identity = {
        "request_id": common.digest([entry["example_id"], sample]),
        "problem_id": entry["example_id"],
        "group_id": entry["leakage_group_id"],
        "sample_id": f"t7-14b-{sample}",
    }
    if entry["family"] == "p1":
        request = contracts.SeriesRequest(**identity, reference=private.coefficients)
    elif entry["family"] == "sw":
        request = contracts.MatrixSeriesRequest(**identity, reference=private.coefficients)
    else:
        request = contracts.OperatorRequest(
            **identity, task=reference.public.problem.task, reference=private.terms
        )
    return importlib.import_module("cmt_verifier.worker").verify_series(
        request, contracts.CompletionInput(raw=raw, truncated=truncated)
    )


def check_smoke(report: dict[str, Any], args: Any) -> None:
    common.require(
        report.get("revision") == common.revision_identity(),
        "4B or foreign smoke cannot satisfy 14B",
    )
    common.require(
        report["stage"] == "smoke"
        and report["config_id"] == args.config
        and report["status"] == "passed",
        "successful same-config smoke required",
    )
    common.require(
        report.get("tiny_probe_passed") is True
        and report.get("optimizer_updates") == 0
        and report.get("finite_logits_loss_gradients") is True
        and report.get("zero_B_A_gradients_exact_zero") is True
        and report.get("relative_B_activity", 0) >= 1e-3
        and report.get("adapter_parameter_dtype") == "torch.float32"
        and report.get("adapter_gradient_dtype") == "torch.float32",
        "S1 precision/activity gates missing",
    )
    common.require(args.adapter is not None, "behavior requires frozen initial adapter")
    actual = {str(p.resolve()): common.file_sha(p) for p in args.adapter.rglob("*") if p.is_file()}
    common.require(
        actual == report["adapter_files_sha256"], "smoke/behavior adapter bytes mismatch"
    )


def behavior(args: Any) -> None:
    freeze = common.prepare(args, "behavior")
    smoke = common.read_json(args.smoke)
    check_smoke(smoke, args)
    selection = freeze["selection"]
    public, tokens = validate_packets(
        args.public.read_bytes(), args.tokens.read_bytes(), selection, freeze["tokenizer_preflight"]
    )
    references = selected_references(args.dataset, selection, public)
    common.gpu_preflight(args.output)
    common.initialize_cuda(args)
    torch, model, tokenizer = common.load_runtime(args, trainable=False)
    points: list[dict[str, Any]] = []
    common.checkpoint(torch, args.output, "loaded", points)
    common.require(
        common.adapter_state_hash(model) == smoke["adapter_state_sha256"],
        "loaded adapter differs from smoke",
    )
    settings = common.generation_settings(args.config)
    model.eval()
    # Validate native template/tokenization again before any counted generation.
    for entry in selection["entries"]:
        eid = entry["example_id"]
        messages = common.messages_for(public[eid]["prompt"], freeze["protocol"])
        rendered = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=True
        )
        ids = tokenizer.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True, enable_thinking=True
        )
        packet = tokens[eid, args.config]
        common.require(
            rendered == packet["rendered_prompt"] and ids == packet["input_ids"],
            "native template/tokenization changed",
        )
    common.write_json(
        args.output / "execution_freeze.json",
        {
            "revision": common.revision_identity(),
            "settings": settings,
            "adapter_disabled": True,
            "batch": 1,
            "adapter_state_sha256": smoke["adapter_state_sha256"],
            "smoke_sha256": common.file_sha(args.smoke),
            "sample_order": "frozen entries then indices0..3",
        },
    )
    slots: list[dict[str, Any]] = []
    # Raw output-head logits are checked before sampling filters add legitimate -inf.
    hook = model.get_output_embeddings().register_forward_hook(common.raw_logit_hook(torch))
    try:
        with model.disable_adapter(), torch.no_grad():
            for entry in selection["entries"]:
                eid = entry["example_id"]
                prompt_ids = tokens[eid, args.config]["input_ids"]
                tensor = torch.tensor([prompt_ids], dtype=torch.long, device="cuda:0")
                for sample in range(4):
                    seed = entry["sampling_seeds"][args.config][sample]
                    result = common.run_generation(torch, model, tensor, seed, settings)
                    common.require(
                        result[0, : len(prompt_ids)].tolist() == prompt_ids,
                        "generated result prompt prefix mismatch",
                    )
                    generated_ids = result[0, len(prompt_ids) :].tolist()
                    decoded = common.completion_ids(generated_ids, settings)
                    raw = tokenizer.decode(
                        decoded.pop("ids"),
                        skip_special_tokens=False,
                        clean_up_tokenization_spaces=False,
                    ).encode("utf-8")
                    slot_id = f"{len(slots):03d}"
                    with (args.output / f"slot-{slot_id}.raw").open("xb") as stream:
                        stream.write(raw)
                        stream.flush()
                        os.fsync(stream.fileno())
                    # Preserve uncropped bytes and generation evidence before grading.
                    record = {
                        "example_id": eid,
                        "family": entry["family"],
                        "sample_index": sample,
                        "config_id": args.config,
                        "seed": seed,
                        "revision": common.revision_identity(),
                        "settings": settings,
                        "generated_ids": generated_ids,
                        "raw_bytes": len(raw),
                        "raw_sha256": hashlib.sha256(raw).hexdigest(),
                        **decoded,
                        "termination": "eos" if decoded["terminated_by_eos"] else "budget",
                    }
                    common.write_json(args.output / f"slot-{slot_id}-generation.json", record)
                    common.checkpoint(torch, args.output, f"slot-{slot_id}", points)
                    grade = verify(references[eid], entry, sample, raw, decoded["truncated"])
                    record.update(verifier_status=grade.status, verifier_reason=grade.reason)
                    common.write_json(args.output / f"slot-{slot_id}.json", record)
                    slots.append(record)
                    common.require(
                        grade.status in {"correct", "incorrect", "invalid"},
                        "unresolved verifier failure: stop configuration",
                    )
                    del result
                del tensor
    finally:
        hook.remove()
    common.require(
        common.adapter_state_hash(model) == smoke["adapter_state_sha256"],
        "adapter changed during behavior",
    )
    report = common.reduce_slots(slots, selection)
    memory_status = common.memory_decision(points)
    if memory_status != "passed":
        report["status"] = memory_status
    report.update(
        stage="behavior",
        revision=common.revision_identity(),
        config_id=args.config,
        memory_points=points,
        finite_raw_logits=True,
        optimizer_updates=0,
        memory_ooms=0,
        model_selection_outputs_now_observed=True,
        interpretation="operational feasibility only; no physics improvement claim",
    )
    common.write_json(args.output / "report.json", report)
    print(f"T7 behavior: {report['status']}; accounted {len(slots)}/128", flush=True)


def main() -> int:
    args = common.parser("behavior").parse_args()
    args.stage = "behavior"
    try:
        behavior(args)
    except Exception as exc:
        common.failure(args, exc)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
