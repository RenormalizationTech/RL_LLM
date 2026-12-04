"""Freeze disjoint data and certified fermionic demonstrations for the warm-start pilot."""

from __future__ import annotations

import argparse
import shutil
from dataclasses import asdict
from fractions import Fraction
from pathlib import Path
from typing import Any

from tools.rlaif.answer_key_campaign import GPU, REPO, PublicTask, digest_file, read, write
from tools.rlaif.fermionic_adapter_data import input_pairs, old_cases, split, write_or_confirm
from tools.rlaif.fermionic_tasks import (
    MODES,
    FermionicCase,
    Word,
    fock_matrix,
    generate_cases,
    render,
    render_problem,
    structural_identity,
)
from tools.rlaif.fermionic_warmstart_screen import FILES, SOURCE, SOURCE_SHA, historical_source
from tools.student_rl14b import runtime
from tools.student_rl14b.contracts import digest

VERSION = "fermionic-warmstart-12h-v1"
HOLDOUT, SFT_TRAIN, SFT_VAL = 24, 36, 8
SEEDS = (774331805, 371189960, 296071727)


def transition(word: Word, initial: int, final: int) -> tuple[int, str]:
    occupied = [mode for mode in range(MODES) if initial & (1 << mode)]
    sign = 1
    steps = []
    for token in reversed(word):
        mode = token % MODES
        creation = token < MODES
        if creation == (mode in occupied):
            steps.append(f"{render((token,))} kills the state")
            sign = 0
            break
        offset = sum(other < mode for other in occupied)
        factor = (-1) ** offset
        sign *= factor
        if creation:
            occupied.insert(offset, mode)
        else:
            occupied.remove(mode)
        steps.append(f"{render((token,))} gives sign {factor:+d} and occupation {occupied}")
    output = sum(1 << mode for mode in occupied)
    value = sign if output == final else 0
    if fock_matrix(word)[final * (1 << MODES) + initial] != value:
        raise ArithmeticError("Explicit occupation trace disagrees with the exact Fock matrix")
    if sign and output != final:
        steps.append("the resulting state is orthogonal to the requested state")
    return value, ", then ".join(steps)


def worked_solution(case: FermionicCase) -> str:
    create, annihilate = case.target
    if not (0 <= create < MODES <= annihilate):
        raise ValueError("Expected a creation-annihilation target")
    i, j = create, annihilate - MODES
    lines = [
        "Evaluate the operator from right to left on occupation states. "
        "Terms with two normal-ordered annihilators vanish on a one-particle state.",
        f"The coefficient is <{i}|O|{j}>"
        + (" minus the vacuum expectation <vac|O|vac>." if i == j else "."),
    ]
    contributions = []
    for number, (word, weight) in enumerate(case.terms.items(), 1):
        amplitude, trace = transition(word, 1 << j, 1 << i)
        lines.append(f"Word {number} [{render(word)}] on |{j}>: {trace}. Amplitude {amplitude}.")
        vacuum = 0
        if i == j:
            vacuum, trace = transition(word, 0, 0)
            lines.append(f"On the vacuum for word {number}: {trace}. Amplitude {vacuum}.")
        result = weight * (amplitude - vacuum)
        contributions.append(result)
        lines.append(
            f"The weighted contribution is ({weight}) × ({amplitude} − {vacuum}) = {result}."
        )
    exact = sum(contributions, Fraction(0))
    if exact != case.answer:
        raise ArithmeticError("Worked target differs from the verified normal-ordering coefficient")
    lines += [f"Adding the contributions gives {exact}.", f"<final>{exact}</final>"]
    return "\n".join(lines)


def task(case: FermionicCase, split_name: str) -> PublicTask:
    prompt = render_problem(case.terms, case.target, stop_after_final=True)
    return PublicTask(digest([VERSION, split_name, prompt])[:20], prompt)


def prepare(root: Path) -> None:
    prior, prior_test, cohorts = split()
    primary = tuple(case for _, cohort in cohorts for case in cohort)
    spent = prior + prior_test + primary
    evaluator = tuple(
        generate_cases(
            (4,),
            HOLDOUT,
            SEEDS[0],
            prior=spent,
            structural=True,
            zero_positions=frozenset(),
            reserved_input_pairs=input_pairs(primary + old_cases()[1]),
            unique_input_pairs=True,
        )
    )
    spent += evaluator
    used_pairs = input_pairs(evaluator)
    demos: dict[str, tuple[FermionicCase, ...]] = {}
    for role, count, seed in zip(
        ("train", "validation"), (SFT_TRAIN, SFT_VAL), SEEDS[1:], strict=True
    ):
        cases = tuple(
            generate_cases(
                (4,),
                count,
                seed,
                prior=spent,
                structural=True,
                zero_positions=frozenset(),
                reserved_input_pairs=used_pairs,
            )
        )
        if used_pairs & input_pairs(cases):
            raise ValueError("SFT and held-out terms overlap")
        demos[role] = cases
        spent += cases

    holdout = root / "holdout"
    holdout.mkdir(mode=0o700, exist_ok=True)
    held = [(task(case, "holdout"), str(case.answer)) for case in evaluator]
    for case in evaluator:
        worked_solution(case)
    write_or_confirm(holdout / "public.json", [asdict(public) for public, _ in held])
    write_or_confirm(holdout / "reference.json", {public.case_id: value for public, value in held})
    supervised = root / "supervision"
    supervised.mkdir(mode=0o700, exist_ok=True)
    for role, cases in demos.items():
        rows = []
        for case in cases:
            public = task(case, f"sft-{role}")
            terms, target = structural_identity(case.ordered, case.target)
            group = [[list(word), str(value)] for word, value in terms]
            rows.append(
                {
                    **asdict(public),
                    "group_id": digest([group, list(target)]),
                    "worked_answer": worked_solution(case),
                }
            )
        write_or_confirm(supervised / f"{role}.json", rows)
    write_or_confirm(
        root / "data-manifest.json",
        {
            "version": VERSION,
            "rl_key_source_sha256": SOURCE_SHA,
            "development_protocol_sha256": digest_file(root / "development/protocol.json"),
            "holdout_public_sha256": digest_file(holdout / "public.json"),
            "holdout_reference_sha256": digest_file(holdout / "reference.json"),
            "sft_train_sha256": digest_file(supervised / "train.json"),
            "sft_validation_sha256": digest_file(supervised / "validation.json"),
            "holdout_count": HOLDOUT,
            "sft_train_count": SFT_TRAIN,
            "sft_validation_count": SFT_VAL,
        },
    )
    print(
        f"Froze {HOLDOUT} holdout, {SFT_TRAIN} SFT training and {SFT_VAL} SFT validation problems"
    )


def tokenize(root: Path) -> None:
    from transformers import AutoTokenizer

    from cmt_rl.sft_tokens import tokenize_example
    from tools.rlaif.answer_key_student import SNAPSHOT

    contract = read(root / "data-manifest.json")
    tokenizer = AutoTokenizer.from_pretrained(
        SNAPSHOT, local_files_only=True, trust_remote_code=False
    )
    for role in ("train", "validation"):
        source = root / "supervision" / f"{role}.json"
        if digest_file(source) != contract[f"sft_{role}_sha256"]:
            raise ValueError("Certified SFT demonstrations changed")
        examples = []
        for case in read(source):
            tokens = tokenize_example(
                tokenizer,
                prompt=case["prompt"],
                worked_answer=case["worked_answer"],
                max_tokens=1536,
            )
            examples.append(
                {"item_id": case["case_id"], "group_id": case["group_id"], **asdict(tokens)}
            )
        write(
            root / "supervision" / f"tokens-{role}.json",
            {
                "schema_version": 1,
                "partition": role,
                "tokenizer_revision": SNAPSHOT.name,
                "examples": examples,
            },
        )


def targeted(root: Path) -> None:
    import os

    from tools.rlaif.answer_key_student import SNAPSHOT
    from tools.sft_p1_exposure import _check_device
    from tools.sft_p1_rank import _read_manifest, _train

    if os.environ.get("CUDA_VISIBLE_DEVICES") != GPU:
        raise ValueError("Use the designated idle project GPU")
    if read(root / "development/report.json")["preferred"] is not None:
        raise ValueError("The historical adapter passed the gate, so targeted SFT is unnecessary")
    contract = read(root / "schedule.json")["targeted_token_manifest_hashes"]
    _check_device(GPU)  # type: ignore[no-untyped-call]
    train = root / "supervision/tokens-train.json"
    validation = root / "supervision/tokens-validation.json"
    out = root / "targeted-sft"
    result = _train(
        SNAPSHOT,
        out,
        _read_manifest(train, contract["train"], partition="train"),
        _read_manifest(validation, contract["validation"], partition="validation"),
        rank=8,
    )
    if result["updates"] != SFT_TRAIN:
        raise ValueError("Unexpected targeted SFT step count")
    adapter = out / "adapter"
    report = out / "report.json"
    write(
        root / "targeted-source.json",
        {
            "adapter_dir": str(adapter.resolve().relative_to(REPO)),
            "report": str(report.resolve().relative_to(REPO)),
            "report_sha256": digest_file(report),
            "files": {name: digest_file(adapter / name) for name in FILES},
        },
    )


def released_training(root: Path) -> tuple[list[dict[str, str]], dict[str, Any]]:
    contract = read(SOURCE / "protocol.json")
    if digest_file(SOURCE / "protocol.json") != SOURCE_SHA:
        raise ValueError("Original released key source changed")
    for field in ("public", "keys"):
        if digest_file(SOURCE / f"training/{field}.json") != contract[f"training_{field}_sha256"]:
            raise ValueError("Original released key source changed")
    seen = {row["case_id"] for row in read(root / "development/public.json")}
    public = [row for row in read(SOURCE / "training/public.json") if row["case_id"] not in seen]
    keys = {
        case: row for case, row in read(SOURCE / "training/keys.json").items() if case not in seen
    }
    if len(keys) != 62 or set(keys) != {row["case_id"] for row in public}:
        raise ValueError("Expected 62 training problems disjoint from the warm-start screen")
    return public, keys


def release(root: Path) -> None:
    from tools.rlaif.fermionic_adapter_run import (
        MODEL_REVISION,
        SFT_EXPORT_VERSION,
        WARM_VERSION,
        Campaign,
        _warm_tensor_hashes,
    )

    development = root / "development"
    schedule = read(root / "schedule.json")
    if (
        schedule["data_manifest_sha256"] != digest_file(root / "data-manifest.json")
        or schedule["screen_protocol_sha256"] != digest_file(development / "protocol.json")
    ):
        raise ValueError("Prepared evidence no longer matches the scheduled experiment")
    screened = development / "report.json"
    report = read(screened)
    arm = report["preferred"]
    if arm is None:
        screened = development / "targeted-report.json"
        report = read(screened)
        arm = "targeted"
    profile = read(development / arm / "manifest.json")["profile"]
    if digest_file(development / arm / "manifest.json") != report["manifests"][arm] or profile[
        "protocol_sha256"
    ] != digest_file(development / "protocol.json"):
        raise ValueError("Warm-start gate and selected receipt disagree")
    source = read(root / "targeted-source.json") if arm == "targeted" else historical_source(arm)
    if source != profile["source"]:
        raise ValueError("Selected SFT source differs from the measured policy")

    export = root / "warm-sft"
    export.mkdir(mode=0o700, exist_ok=True)
    for name in FILES:
        original = REPO / source["adapter_dir"] / name
        destination = export / name
        if digest_file(original) != source["files"][name]:
            raise ValueError("SFT adapter changed after the development screen")
        if not destination.exists():
            with original.open("rb") as input_stream, destination.open("xb") as output_stream:
                shutil.copyfileobj(input_stream, output_stream)
        if digest_file(destination) != source["files"][name]:
            raise ValueError("SFT release bytes differ")
    hashes, _ = _warm_tensor_hashes(export)
    if hashes["native_adapter_sha256"] != profile["policy_sha256"]:
        raise ValueError("SFT native hash differs from the measured policy")

    record = REPO / source["report"]
    if digest_file(record) != source["report_sha256"]:
        raise ValueError("Selected SFT source report changed")
    if arm == "targeted":
        measured = read(record)
        steps = measured["updates"]
        train_hash = measured["train"]["sha256"]
        trainer_hash = digest_file(REPO / "tools/sft_p1_rank.py")
    elif arm == "multifamily":
        aggregate = read(record)
        measured = read((REPO / source["adapter_dir"]).parent / "report.json")
        if (
            measured["adapter_files"] != source["files"]
            or measured["updates"] != aggregate["training"]["updates"]
        ):
            raise ValueError("Multifamily training report disagrees with acceptance")
        steps = measured["updates"]
        train_hash = measured["train"]["sha256"]
        trainer_hash = aggregate["source_sha256"]["tools/sft_p1_rank.py"]
    else:
        acceptance = read(record)
        steps = acceptance["outcomes"]["updates"]
        paths = acceptance["evidence_sha256"]
        train_hash = paths["artifacts/sft-public-sources-nxus5gh8/smoke-tokens-v1.json"]
        trainer_hash = paths["tools/sft_14b_smoke.py"]
    provenance = export / "provenance.json"
    write_or_confirm(
        provenance,
        {
            "version": SFT_EXPORT_VERSION,
            "model_revision": MODEL_REVISION,
            "tokenizer_revision": MODEL_REVISION,
            "optimizer_updates": steps,
            "training_manifest_sha256": train_hash,
            "trainer_source_sha256": trainer_hash,
            "trainer_report_sha256": source["report_sha256"],
            "selected_arm": arm,
            **hashes,
        },
    )

    training = root / "training"
    training.mkdir(mode=0o700, exist_ok=True)
    public, keys = released_training(root)
    write_or_confirm(training / "public.json", public)
    write_or_confirm(training / "keys.json", keys)
    manifest = read(root / "data-manifest.json")
    holdout = root / "holdout"
    for filename in ("public", "reference"):
        if digest_file(holdout / f"{filename}.json") != manifest[f"holdout_{filename}_sha256"]:
            raise ValueError("Frozen held-out data changed")
    write_or_confirm(
        root / "protocol.json",
        {
            "version": WARM_VERSION,
            "training_public_sha256": digest_file(training / "public.json"),
            "training_keys_sha256": digest_file(training / "keys.json"),
            "holdout_public_sha256": manifest["holdout_public_sha256"],
            "holdout_reference_sha256": manifest["holdout_reference_sha256"],
            "holdout_count": HOLDOUT,
            "holdout_draws": 8,
            "training_epochs": 1,
            "max_updates": 8,
            "minimum_parseable_per_update": 12,
            "minimum_correctness_mixed_per_update": 1,
            "max_post_update_kl": 0.1,
            "lora_rank": 8,
            "lora_alpha": 16,
            "groups_per_update": 4,
            "rollouts_per_group": 4,
            "training_order_seed": 511724276,
            "training_generation_seed": 514936291,
            "holdout_generation_seed": 532604811,
            "statistics_seed": 544108195,
            "include_original_arm": True,
            "warm_start": {
                "directory": "warm-sft",
                "provenance_sha256": digest_file(provenance),
                **hashes,
            },
            "selected_development_arm": arm,
            "development_report_sha256": digest_file(screened),
            "student_signal_passed": arm in report["passing"],
            "initial_original_adapter_sha256": runtime.INITIAL,
            "data_manifest_sha256": digest_file(root / "data-manifest.json"),
        },
    )
    Campaign.load(root)
    print(
        f"Selected {arm} SFT checkpoint. GRPO gate passed: {arm in report['passing']}", flush=True
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "tokenize", "targeted", "release"))
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    {"prepare": prepare, "tokenize": tokenize, "targeted": targeted, "release": release}[
        args.action
    ](args.root)


if __name__ == "__main__":
    main()
