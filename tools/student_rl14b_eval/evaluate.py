"""Bounded final4 evaluator. Future exact grants only; no baseline generation path."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import traceback
from pathlib import Path
from typing import Any, cast

from tools.student_feasibility import behavior_14b_r3 as cached
from tools.student_feasibility import runtime_14b_r3 as accepted
from tools.student_rl14b import runtime as core
from tools.student_rl14b.contracts import Slot, canonical, digest, file_sha
from tools.student_rl14b.state import adapter_hash
from tools.student_rl14b_eval import contracts
from tools.student_rl14b_eval.adapter import load_runtime, validate_final_state
from tools.student_rl14b_eval.metrics import reduce_pairs
from tools.student_rl14b_live.rollouts import request_for, write


def selected_references(
    grant: dict[str, Any], dev: tuple[Any, ...], public: dict[str, Any]
) -> dict[str, Any]:
    """Only a separately root-approved selected8 bundle; never full role views.

    Export/provenance source is a prerequisite outside this evaluator. This source
    must not call load_reference_examples(model_selection): it parses pristine rows.
    """
    from cmt_rl.dataset_sealed import _check_reference_identity, _header, _selection

    if grant.get("reference_access") != "approved_dev8_reference_bundle_v1":
        raise ValueError("selected8 private input source must be explicitly adopted")
    approval = json.loads((core.ROOT / grant["reference_approval"]["path"]).read_bytes())
    ids = {m.example_id for m in dev}
    contracts.reference_approval(approval, grant, dev)
    manifest = _header(Path(grant["dataset_root"]), grant["dataset_content_sha256"], "sealed_ml")
    view, assignments = _selection(manifest, "ml_development", "model_selection")
    expected = {a.example_id: a for a in assignments if a.example_id in ids}
    bundle = json.loads((core.ROOT / grant["reference_bundle"]["path"]).read_bytes())
    s2 = json.loads((core.ROOT / grant["s2_selection"]["path"]).read_bytes())
    v1 = json.loads((core.ROOT / grant["consumed_v1_selection"]["path"]).read_bytes())
    v2 = json.loads((core.ROOT / grant["consumed_v2_selection"]["path"]).read_bytes())
    consumed = contracts.consumed_inventory(v1, v2, s2)
    views = {
        r.path: r.sha256
        for r in manifest.files
        if r.path in (view, view.replace("public_", "private_"))
    }
    positions = {a.example_id: i for i, a in enumerate(assignments) if a.example_id in ids}
    contracts.bundle_provenance(
        bundle, grant, dev, positions, {a.leakage_group_id for a in assignments}, consumed, views
    )
    rows = contracts.decode_reference_values(bundle["references"])
    if (
        len(rows) != 8
        or len({r.public.example_id for r in rows}) != 8
        or {r.public.example_id for r in rows} != ids
        or set(expected) != ids
    ):
        raise ValueError("exact8 private rows only")
    for row in rows:
        eid = row.public.example_id
        if (
            row.private.assignment != expected[eid]
            or row.public.model_dump(mode="json") != public[eid]
        ):
            raise ValueError("selected reference/public metadata binding")
        _check_reference_identity(row.public, row.private)
    return {r.public.example_id: r for r in rows}


def run(args: Any) -> None:
    grant = json.loads(args.grant.read_bytes())
    contracts.validate_grant(grant, args.output)
    if (
        Path(grant["dataset_root"]).resolve() != args.dataset.resolve()
        or (core.ROOT / grant["final_manifest"]["path"]).parent.resolve()
        != args.final_state.resolve()
    ):
        raise ValueError("exact granted data/final4 paths")
    if (
        Path(grant["python"]).absolute() != Path(sys.executable).absolute()
        or file_sha(Path(grant["python"])) != grant["python_sha256"]
    ):
        raise ValueError("actual interpreter identity")
    core.verify_import_profile(grant)

    def read(field: str) -> dict[str, Any]:
        return cast(dict[str, Any], json.loads((core.ROOT / grant[field]["path"]).read_bytes()))

    s2 = read("s2_selection")
    selection = read("dev_selection")
    preflight = read("s2_preflight")
    dev = contracts.fixed_dev(s2, selection)
    public, tokens = cached.validate_packets(
        (core.ROOT / grant["s2_public"]["path"]).read_bytes(),
        (core.ROOT / grant["s2_tokens"]["path"]).read_bytes(),
        s2,
        preflight,
    )
    if s2["dataset_content_sha256"] != grant["dataset_content_sha256"]:
        raise ValueError("sealed ML identity")
    settings = accepted.generation_settings("T14")
    s1 = json.loads(
        (core.ROOT / "results/reviews/t7_14b_S1_operational_acceptance_v3.json").read_bytes()
    )
    binding = contracts.baseline_binding(
        read("baseline_execution"), settings, s1["accepted_s1_report_sha256"]
    )
    baccept = read("baseline_acceptance")
    if (
        baccept.get("status") != "accepted_infrastructure_complete_negative_T14_revision_CLOSED"
        or baccept.get("report_sha256") != grant["baseline_report"]["sha256"]
    ):
        raise ValueError("retain accepted negative S2 evidence")
    baseline = contracts.load_baseline(
        core.ROOT,
        read("baseline_index"),
        grant["inputs_sha256"],
        dev,
        settings,
        (core.ROOT / grant["baseline_report"]["path"]).parent,
        {e["example_id"]: i for i, e in enumerate(s2["entries"])},
    )
    body = validate_final_state(
        args.final_state, grant["final_manifest"]["sha256"], read("branch_report")
    )
    args.output.mkdir(parents=True, exist_ok=False, mode=0o700)
    write(
        args.output / "freeze.json",
        canonical(
            dict(
                version=contracts.VERSION,
                grant_sha256=file_sha(args.grant),
                grant=grant,
                baseline_binding=binding,
                initial_adapter=core.INITIAL,
                final_adapter=body["adapter_sha256"],
                partition="ml_development",
                development_role="model_selection",
                optimizer_disabled=True,
            )
        ),
    )
    points: list[dict[str, Any]] = []
    rows = []
    try:
        torch, model, tokenizer = load_runtime(args, body)
        before = adapter_hash(model)
        accepted.checkpoint(torch, args.output, "loaded", points)
        originals: list[tuple[Slot, dict[str, Any]]] = []
        hook = model.get_output_embeddings().register_forward_hook(accepted.raw_logit_hook(torch))
        try:
            with torch.inference_mode():
                for meta in dev:
                    prompt = tokens[meta.example_id, "T14"]["input_ids"]
                    ids = torch.tensor([prompt], dtype=torch.long, device="cuda:0")
                    for sample, seed in enumerate(meta.seeds):
                        generated = accepted.run_generation(torch, model, ids, seed, settings)
                        if generated[0, : len(prompt)].tolist() != prompt:
                            raise ValueError("prompt prefix changed")
                        generated_ids = generated[0, len(prompt) :].tolist()
                        decoded = accepted.completion_ids(generated_ids, settings)
                        raw = tokenizer.decode(
                            decoded["ids"],
                            skip_special_tokens=False,
                            clean_up_tokenization_spaces=False,
                        ).encode("utf-8")
                        index = len(originals)
                        write(args.output / f"raw-{index:02d}.bin", raw)
                        slot = Slot(
                            digest(
                                [
                                    "student14b-final4-dev-v1",
                                    grant["branch"],
                                    meta.example_id,
                                    sample,
                                ]
                            ),
                            meta.leakage_group_id,
                            meta.family,
                            sample,
                            meta.example_id,
                            digest(["student14b-final4-request-v1", meta.example_id, sample]),
                            tuple(prompt),
                            tuple(generated_ids),
                            decoded["truncated"],
                            seed,
                        )
                        row = dict(
                            example_id=meta.example_id,
                            sample_index=sample,
                            family=meta.family,
                            config_id="T14",
                            seed=seed,
                            truncated=slot.truncated,
                            generated_ids=generated_ids,
                            raw_bytes=len(raw),
                            raw_sha256=hashlib.sha256(raw).hexdigest(),
                        )
                        write(args.output / f"original-{index:02d}.json", canonical(row))
                        originals.append((slot, row))
                        del generated
                        accepted.checkpoint(torch, args.output, f"generated-{index:02d}", points)
        finally:
            hook.remove()
        if len(originals) != 32:
            raise ValueError("exact32 new slots")
        # No private reference is loaded until every adapter output is preserved.
        refs = selected_references(grant, dev, public)
        from cmt_verifier.contracts import CompletionInput
        from cmt_verifier.worker import verify_series

        for i, (slot, row) in enumerate(originals):
            request = request_for(refs[slot.problem_id], slot)
            result = verify_series(
                request,
                CompletionInput(
                    raw=(args.output / f"raw-{i:02d}.bin").read_bytes(), truncated=slot.truncated
                ),
            )
            if result.request_digest != request.digest():
                raise ValueError("verifier request binding")
            write(args.output / f"verifier-{i:02d}.json", result.model_dump_json().encode())
            rows.append(dict(row, verifier_status=result.status, verifier_reason=result.reason))
        del refs
        if (
            adapter_hash(model) != before
            or before != body["adapter_sha256"]
            or any(p.requires_grad or p.grad is not None for p in model.parameters())
        ):
            raise ValueError("evaluation must not change parameters/gradients")
        accepted.checkpoint(torch, args.output, "final", points)
        report = reduce_pairs(dev, baseline, rows)
        memory = accepted.memory_decision(points)
        if memory != "passed":
            report["status"] = memory
        write(args.output / "pairs.json", canonical(report.pop("pairs")))
        report.update(
            memory_decision=memory,
            memory=points,
            optimizer_steps=0,
            backwards=0,
            final_adapter_sha256=before,
            final_step=4,
            baseline_binding=binding,
            source_grant_sha256=file_sha(args.grant),
            pairs_sha256=file_sha(args.output / "pairs.json"),
        )
        write(args.output / "report.json", canonical(report))
    except Exception as exc:
        status = "incomplete_infrastructure"
        t: Any = sys.modules.get("torch")
        if t is not None and t.cuda.is_initialized():
            if not (args.output / "memory_failure.json").exists():
                accepted.snapshot_failure(t, args.output)
            snap = accepted.read_json(args.output / "memory_failure.json")
            if isinstance(exc, t.cuda.OutOfMemoryError) and "native" in snap:
                status = accepted.memory_decision([snap["native"]], oom=True)
            elif isinstance(exc, MemoryError):
                status = "failed"
        write(
            args.output / "FAILED.json",
            canonical(
                dict(
                    status=status,
                    error_type=type(exc).__name__,
                    private_traceback=traceback.format_exc(),
                    observed_slots=len(rows),
                    optimizer_steps=0,
                    automatic_retry=False,
                    memory=points,
                )
            ),
        )
        raise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("grant", "output", "dataset", "snapshot", "final-state"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    for name in ("grant", "output", "dataset", "snapshot", "final_state"):
        setattr(args, name, getattr(args, name).resolve())
    try:
        run(args)
    except Exception:
        if (args.output / "FAILED.json").exists():
            raise SystemExit("Evaluation halted; inspect private FAILED.json; no retry.") from None
        raise


if __name__ == "__main__":
    main()
