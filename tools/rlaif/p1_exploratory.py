"""Run the separately authorized exploratory P1 follow-up after failed P0."""

from __future__ import annotations

import argparse
from pathlib import Path
from unittest.mock import patch

from tools.rlaif import p1_online as online
from tools.rlaif import p1_replication as campaign
from tools.rlaif import p1_replication_eval as evaluation
from tools.rlaif import p1_replication_train as fit
from tools.student_rl14b.contracts import digest, file_sha

ROOT = online.REPO / "artifacts/p1-exploratory-v1"
P0_ROOT = campaign.ROOT / "p0"
P0_PLAN = "84caeaebf81297e5b0a78f5ebf835c2ccc9e57f1d61592ef85716780fb5e03bc"
P0_SCORE = "b2b3fa71995644bfc12681d5c50fb6b2059de767ad1bec00153401766bcc3649"
evidence = online.evidence
POLICIES = {"base", "grpo-seed1", *fit.ARMS}
CONTRASTS = [*campaign.P1_CONTRASTS, ["grpo-seed1", "base"]]
PARENT_FIELDS = (
    "initial_adapter",
    "sampler",
    "split",
    "reserve",
    "devices",
    "worker_environment",
    "gates",
    "optimizer",
    "rank",
    "alpha",
)


def protocol():
    source = (online.REPO / "docs/rlaif.md").read_text()
    section = source.split("### Replication protocol\n", 1)[1].split("\n## ", 1)[0].strip()
    return section, section.split("\n### Exploratory follow-up\n", 1)[1].strip()


def failed_p0(p0_pin, score_pin):
    if (p0_pin, score_pin) != (P0_PLAN, P0_SCORE):
        raise ValueError("Exploratory authorization is bound to the completed P0 receipt")
    raw = evidence._read(P0_ROOT / "plan.json", p0_pin)
    archived = (P0_ROOT.parent / "P0-PROTOCOL.md").read_text()
    section, _ = protocol()
    old_pin = raw["replication_protocol_sha256"]
    fit.verify_p0_contract(archived, section, old_pin)
    # Reuse the archived reader's source and decoder checks under its frozen
    # documentation hash. The P0 clauses were independently compared above.
    with patch.object(campaign, "protocol_pin", return_value=old_pin):
        plan = campaign.read_plan("p0", p0_pin)
    receipt = evidence._read(P0_ROOT / "scores.json", score_pin)
    if (
        receipt["plan_sha256"] != p0_pin
        or receipt["shards"] != evaluation.shard_pins(P0_ROOT)
        or receipt["audited"] is not True
        or receipt["advance"] is not False
        or evaluation.gate_passed(receipt["paired"])
        or set(receipt["counts"]) != {"base", "grpo", "ppo"}
        or any(row["draws"] != 256 for row in receipt["counts"].values())
    ):
        raise ValueError("Expected complete P0 evidence that failed the advancement gate")
    return plan, receipt


def decision(p0, score):
    section, authorization = protocol()
    return {
        "version": "p1-exploratory-authorization-v1",
        "date": "2026-12-17",
        "decision": "user-authorized exploratory continuation after failed P0",
        "confirmed": True,
        "docs_sha256": digest(section),
        "authorization_text_sha256": digest(authorization),
        "p0_plan_sha256": P0_PLAN,
        "p0_score_sha256": P0_SCORE,
        "p0_excluded_sha256": p0["panel"]["excluded_sha256"],
        "p0_public_sha256": p0["panel"]["public_sha256"],
        "p0_gate_passed": False,
        "p0_grpo_minus_base_full_exact": score["paired"]["exact"]["grpo_minus_base"],
        "pool_p0_and_followup": False,
    }


def inputs():
    p0, score = failed_p0(P0_PLAN, P0_SCORE)
    # The shared input verifier checks the archival lineage and exact
    # exclusion union. Pass it this verified, explicitly failed P0 receipt.
    with patch.object(fit, "verified_p0", return_value=(p0, score)):
        parent, excluded, seed1 = fit.replication_inputs(P0_PLAN, P0_SCORE)
    _, _, native_seed, engine, _, _, keys, _, _ = online.archive()
    schedules = fit.frozen_schedules(keys, engine, parent)
    return parent, excluded, seed1, native_seed, schedules, decision(p0, score)


def overlap(schedules, keys_count):
    first = {case for batch in schedules["shuffled"] for case in batch["cases"]}
    second = {case for batch in schedules["grpo-seed2"] for case in batch["cases"]}
    if len(first) != 48 or len(second) != 48 or keys_count != 96:
        raise ValueError("Expected two 48-problem schedules in the 96-key pool")
    return {
        "training_pool": keys_count,
        "seed1_cases": len(first),
        "seed2_cases": len(second),
        "shared": len(first & second),
        "seed1_only": len(first - second),
        "seed2_only": len(second - first),
        "union": len(first | second),
        "shared_groups_sha256": digest(sorted(first & second)),
    }


def status(message):
    with patch.object(campaign, "ROOT", ROOT):
        campaign.status(message)


def sources():
    return {
        path.name: file_sha(path)
        for path in (
            Path(__file__),
            Path(campaign.__file__),
            Path(evaluation.__file__),
            Path(fit.__file__),
            Path(fit.p1_continue.__file__),
        )
    }


def fit_config(parent, seed1, seed, schedules):
    return {
        **{k: parent[k] for k in PARENT_FIELDS},
        "online_plan_sha256": evaluation.ARCHIVE_PIN,
        "keys_sha256": seed["keys_sha256"],
        "seed1": seed1,
        "schedules": schedules,
        "seed_settings": {
            "grpo-seed2": fit.SEED2,
            "shuffled": {"sample": parent["archive_seed_value"]},
        },
        "placement": fit.PLACEMENT,
        "batches": fit.BATCHES,
        "permutation_seed": fit.PERMUTATION_SEED,
        "training_overlap": overlap(schedules, len(online.archive()[-3])),
    }


def freeze():
    parent, excluded, seed1, seed, schedules, receipt = inputs()
    with evidence._locked(ROOT):
        evidence._confirm(ROOT / "decision.json", receipt)
        decision_pin = file_sha(ROOT / "decision.json")
        with evidence._locked(ROOT / "evaluation"):
            panel = evaluation.make_panel(ROOT / "evaluation", "p1-eval", excluded)
        with evidence._locked(ROOT / "fit"):
            plan = {
                **fit_config(parent, seed1, seed, schedules),
                "version": "p1-exploratory-fit-v1",
                "decision_sha256": decision_pin,
                "panel": panel,
                "contrasts": CONTRASTS,
                "sources": sources(),
            }
            evidence._confirm(ROOT / "fit/plan.json", plan)
            pin = file_sha(ROOT / "fit/plan.json")
    status(
        f"Froze [exception decision](decision.json) `{decision_pin}` "
        f"and [fit plan](fit/plan.json) `{pin}`."
    )
    status(
        f"Seed 2 shares {plan['training_overlap']['shared']} of its 48 cases with archived seed 1."
    )
    return pin


def read_fit(pin):
    plan = evidence._read(ROOT / "fit/plan.json", pin)
    if plan["version"] != "p1-exploratory-fit-v1" or plan["sources"] != sources():
        raise ValueError("Exploratory fit source or protocol changed")
    parent, excluded, seed1, seed, schedules, expected_decision = inputs()
    receipt = evidence._read(ROOT / "decision.json", plan["decision_sha256"])
    config = fit_config(parent, seed1, seed, schedules)
    panel = plan["panel"]
    if (
        receipt != expected_decision
        or any(plan[k] != v for k, v in config.items())
        or plan["contrasts"] != CONTRASTS
        or panel["excluded_count"] != len(excluded)
        or len(excluded) != 6873
        or panel["excluded_sha256"] != digest(sorted(excluded))
        or (panel["cases"], panel["draws"], panel["block"], panel["replicates"])
        != (128, 2, 8, 10_000)
        or (panel["seed"], panel["bootstrap_seed"]) != evaluation.PANELS["p1-eval"]
    ):
        raise ValueError("Exploratory decision, exclusions or fit configuration changed")
    evaluation.read_panel(ROOT / "evaluation", panel)
    return plan


def fit_worker(pin, arm, gpu):
    plan = read_fit(pin)
    with patch.object(fit, "ROOT", ROOT / "fit"):
        fit.train(plan, pin, arm, gpu)


def jobs(plan, folder, commands):
    with patch.object(campaign, "ROOT", ROOT):
        return campaign.jobs(
            plan,
            folder,
            [(name, gpu, "tools.rlaif.p1_exploratory", args) for name, gpu, args in commands],
        )


def evaluation_plan(plan, pin, endpoints, endpoint_pin):
    if (
        endpoints["plan_sha256"] != pin
        or not fit.all_fits_pass(endpoints["arms"])
        or set(endpoints["policies"]) != POLICIES
        or endpoints["policies"]["grpo-seed1"] != plan["seed1"]["checkpoint"]
    ):
        raise ValueError("Both complete audited fits are required for evaluation")
    return {
        "version": "p1-exploratory-evaluation-v1",
        "stage": "exploratory",
        "fit_plan_sha256": pin,
        "endpoints_sha256": endpoint_pin,
        "decision_sha256": plan["decision_sha256"],
        **{
            k: plan[k]
            for k in ("panel", "sampler", "split", "reserve", "devices", "worker_environment")
        },
        "policies": endpoints["policies"],
        "contrasts": CONTRASTS,
        "sources": plan["sources"],
    }


def read_eval(pin):
    path = ROOT / "evaluation/plan.json"
    plan = evidence._read(path, pin)
    fit_pin = plan["fit_plan_sha256"]
    frozen = read_fit(fit_pin)
    endpoints = evidence._read(ROOT / "fit/endpoints.json", plan["endpoints_sha256"])
    if plan != evaluation_plan(frozen, fit_pin, endpoints, plan["endpoints_sha256"]):
        raise ValueError("Exploratory evaluation endpoint bindings changed")
    return plan


def run(pin):
    plan = read_fit(pin)
    work = ROOT / "fit"
    with evidence._locked(work / "controller"):
        codes = jobs(
            plan,
            work,
            [
                (arm, gpu, ["fit-worker", "--sha256", pin, "--arm", arm, "--gpu", str(gpu)])
                for arm, gpu in fit.PLACEMENT.items()
            ],
        )
        if any(codes.values()):
            raise RuntimeError("Fit failed; preserved attempts can be checked before retry")
        with patch.object(fit, "ROOT", work):
            policies, summary = fit.audited_endpoints(plan, pin)
        endpoints = {"plan_sha256": pin, "policies": policies, "arms": summary}
        endpoint_file = work / "endpoints.json"
        evidence._confirm(endpoint_file, endpoints)
        status(f"Published [fit endpoint audit](fit/endpoints.json) `{file_sha(endpoint_file)}`.")
        if not fit.all_fits_pass(summary):
            status("The full exploratory evaluation was withheld under the fit safety rules.")
            return
        folder = ROOT / "evaluation"
        final = evaluation_plan(plan, pin, endpoints, file_sha(endpoint_file))
        evidence._confirm(folder / "plan.json", final)
        eval_pin = file_sha(folder / "plan.json")
    status(f"Froze [four-policy evaluation plan](evaluation/plan.json) `{eval_pin}`.")
    plan = read_eval(eval_pin)
    with evidence._locked(folder / "controller"):
        if not (folder / "scores.json").exists():
            codes = jobs(
                plan,
                folder,
                [
                    (
                        f"evaluation-gpu{gpu}",
                        gpu,
                        ["eval-worker", "--sha256", eval_pin, "--gpu", str(gpu)],
                    )
                    for gpu in (0, 1)
                ],
            )
            if any(codes.values()):
                raise RuntimeError("Both complete evaluation shards are required")
        evaluation.score(folder, plan, eval_pin)
        score_pin = file_sha(folder / "scores.json")
        status(f"Published [audited exploratory scores](evaluation/scores.json) `{score_pin}`.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    modes.add_parser("freeze")
    for mode in ("run", "fit-worker", "eval-worker"):
        cli = modes.add_parser(mode)
        cli.add_argument("--sha256", required=True)
        if mode.endswith("worker"):
            cli.add_argument("--gpu", required=True, type=int, choices=(0, 1))
        if mode == "fit-worker":
            cli.add_argument("--arm", required=True, choices=fit.ARMS)
    args = parser.parse_args()
    if args.mode == "freeze":
        print(freeze())
    elif args.mode == "run":
        run(args.sha256)
    elif args.mode == "fit-worker":
        fit_worker(args.sha256, args.arm, args.gpu)
    else:
        evaluation.capture(ROOT / "evaluation", read_eval(args.sha256), args.sha256, args.gpu)


if __name__ == "__main__":
    main()
