"""Run the authorized P1 reward controls and a separate six-policy evaluation."""

from __future__ import annotations

import argparse
from pathlib import Path
from unittest.mock import patch

from tools.rlaif import p1_controls_train as control
from tools.rlaif import p1_exploratory as exploratory
from tools.rlaif import p1_online as online
from tools.rlaif import p1_replication as campaign
from tools.rlaif import p1_replication_eval as evaluation
from tools.rlaif import p1_replication_train as fit
from tools.student_rl14b.contracts import digest, file_sha

ROOT = online.REPO / "artifacts/p1-controls-v1"
evidence = online.evidence
PRIOR = {
    "fit_plan_sha256": "e86bbe4515d3f5267d0fe60604659be84344c904d601a075c816785f70a4c3bf",
    "endpoints_sha256": "03fd6e5f0c6e9ee5aa83a517eef4d93400af239d0eb495b5fbcc751d447541b1",
    "evaluation_plan_sha256": "bafe008c034d1c8dee3fe8a09c915019ff9d3b2c44f5a394d007b0d4dd0f4273",
    "scores_sha256": "d0b8762c3573a50b894249ae004ff14b2c14c13dfee99aae20ac253e870dbaa0",
}
PANEL_STAGE = "controls-v1"
PANEL_SEEDS = (26121703, 26121713)
OLD_POLICIES = {"base", "grpo-seed1", "grpo-seed2", "within-usable"}
PRIMARY = [["format-only", "base"], ["fully-shuffled", "base"]]
SECONDARY = [
    ["within-usable", "fully-shuffled"],
    ["within-usable", "format-only"],
    ["grpo-seed1", "within-usable"],
    ["grpo-seed1", "format-only"],
    ["grpo-seed1", "base"],
    ["grpo-seed2", "base"],
]


def combined_exclusions(prior, public, expected):
    current = {row["case_id"] for row in public}
    if (
        len(expected) != 6873
        or prior != sorted(expected)
        or len(public) != 128
        or len(current) != 128
        or current & expected
    ):
        raise ValueError("Expected the exact 6,873 prior exclusions and 128 disjoint groups")
    return expected | current


def inputs():
    parent, expected, seed1, seed, _, _ = exploratory.inputs()
    old = exploratory.ROOT
    fitplan = evidence._read(old / "fit/plan.json", PRIOR["fit_plan_sha256"])
    endpoints = evidence._read(old / "fit/endpoints.json", PRIOR["endpoints_sha256"])
    plan = evidence._read(old / "evaluation/plan.json", PRIOR["evaluation_plan_sha256"])
    score = evidence._read(old / "evaluation/scores.json", PRIOR["scores_sha256"])
    public, _ = evaluation.read_panel(old / "evaluation", plan["panel"])
    excluded = evidence._read(
        old / "evaluation/excluded-groups.json", plan["panel"]["excluded_sha256"]
    )
    if (
        fitplan["sources"] != exploratory.sources()
        or fitplan["seed1"] != seed1
        or plan
        != exploratory.evaluation_plan(
            fitplan, PRIOR["fit_plan_sha256"], endpoints, PRIOR["endpoints_sha256"]
        )
        or score["plan_sha256"] != PRIOR["evaluation_plan_sha256"]
        or score["shards"] != evaluation.shard_pins(old / "evaluation")
        or score["audited"] is not True
        or set(score["counts"]) != exploratory.POLICIES
        or any(row["draws"] != 256 for row in score["counts"].values())
    ):
        raise ValueError("Published exploratory inputs or completed endpoints changed")
    _ = evidence._read(old / "decision.json", fitplan["decision_sha256"])
    policies = dict(plan["policies"])
    policies["within-usable"] = policies.pop("shuffled")
    for policy, rec in policies.items():
        if policy == "base":
            if rec != {"adapter_sha256": parent["initial_adapter"], "updates": 0}:
                raise ValueError("Base adapter changed")
        elif rec != evaluation.checkpoint_record(
            online.REPO, online.REPO / rec["report"], rec["report_sha256"], rec["adapter_sha256"]
        ):
            raise ValueError("Prior checkpoint identity changed")
    _, _, _, engine, _, _, keys, _, _ = online.archive()
    schedules = control.schedules(
        parent["schedule"]["matched"], keys, engine, parent["archive_seed_value"]
    )
    return parent, seed1, seed, policies, combined_exclusions(excluded, public, expected), schedules


def decision():
    return {
        "version": "p1-controls-authorization-v1",
        "confirmed_date": "2026-12-17",
        "decision": "user authorized both control fits and the separate six-policy evaluation",
        "prior": PRIOR,
        "p0_plan_sha256": exploratory.P0_PLAN,
        "p0_score_sha256": exploratory.P0_SCORE,
        "pooled": False,
        "p0_gate_changed": False,
        "primary_full_exact": PRIMARY,
        "secondary_full_exact": SECONDARY,
        "training": {
            "archived_attempts": list(range(3, 15)),
            "format_only": "one for parsed uncapped",
            "fully_shuffled": "uniform permutation of exact binary labels across all four draws",
            "skip": "skip AdamW on all-uniform batches and retain twelve rollout batches",
        },
    }


def sources():
    return {
        p.name: file_sha(p)
        for p in (
            Path(__file__),
            Path(control.__file__),
            *(Path(__file__).parent / name for name in exploratory.sources()),
        )
    }


def config(parent, seed1, seed, policies, schedules):
    return {
        **{k: parent[k] for k in exploratory.PARENT_FIELDS},
        "keys_sha256": seed["keys_sha256"],
        "archived_policies": policies,
        "seed1": seed1,
        "schedules": schedules,
        "seed_settings": {arm: {"sample": parent["archive_seed_value"]} for arm in control.ARMS},
        "placement": control.PLACEMENT,
        "batches": 12,
        "permutation_seed": control.PERMUTATION_SEED,
    }


def status(message):
    with patch.object(campaign, "ROOT", ROOT):
        campaign.status(message)


def freeze():
    parent, seed1, seed, policies, excluded, schedules = inputs()
    with evidence._locked(ROOT):
        evidence._confirm(ROOT / "decision.json", decision())
        decision_pin = file_sha(ROOT / "decision.json")
        with evidence._locked(ROOT / "evaluation"):
            with patch.dict(evaluation.PANELS, {PANEL_STAGE: PANEL_SEEDS}):
                panel = evaluation.make_panel(ROOT / "evaluation", PANEL_STAGE, excluded)
        with evidence._locked(ROOT / "fit"):
            plan = {
                **config(parent, seed1, seed, policies, schedules),
                "version": "p1-controls-fit-v1",
                "sources": sources(),
                "decision_sha256": decision_pin,
                "panel": panel,
                "primary": PRIMARY,
                "secondary": SECONDARY,
            }
            evidence._confirm(ROOT / "fit/plan.json", plan)
            pin = file_sha(ROOT / "fit/plan.json")
    status(
        f"Froze [fit plan](fit/plan.json) `{pin}` and [decision](decision.json) `{decision_pin}`."
    )
    return pin


def read_fit(pin):
    if not evidence._digest(pin):
        raise ValueError("Expected a pinned control fit plan")
    plan = evidence._read(ROOT / "fit/plan.json", pin)
    if plan["version"] != "p1-controls-fit-v1" or plan["sources"] != sources():
        raise ValueError("Control source or plan changed")
    parent, seed1, seed, policies, excluded, schedules = inputs()
    receipt = evidence._read(ROOT / "decision.json", plan["decision_sha256"])
    panel = plan["panel"]
    expected = config(parent, seed1, seed, policies, schedules)
    if (
        receipt != decision()
        or any(plan[k] != v for k, v in expected.items())
        or plan["primary"] != PRIMARY
        or plan["secondary"] != SECONDARY
        or (panel["cases"], panel["draws"], panel["block"], panel["replicates"])
        != (128, 2, 8, 10_000)
        or len(excluded) != panel["excluded_count"]
        or len(excluded) != 7001
        or panel["excluded_sha256"] != digest(sorted(excluded))
        or (panel["seed"], panel["bootstrap_seed"]) != PANEL_SEEDS
        or panel["stage"] != f"p1-replication-{PANEL_STAGE}"
    ):
        raise ValueError("Control config, decision or exclusions changed")
    evaluation.read_panel(ROOT / "evaluation", panel)
    return plan


def endpoints_ready(endpoints):
    return (
        set(endpoints["arms"]) == set(control.ARMS)
        and set(endpoints["policies"]) == OLD_POLICIES | set(control.ARMS)
        and all(
            r["complete"]
            and r["batches"] == 12
            and not r["failures"]
            and (r["first_batch_parity"] or {}).get("passed") is True
            for r in endpoints["arms"].values()
        )
    )


def eval_plan(frozen, pin, endpoints, end_pin):
    if (
        endpoints["plan_sha256"] != pin
        or not endpoints_ready(endpoints)
        or any(endpoints["policies"][k] != frozen["archived_policies"][k] for k in OLD_POLICIES)
    ):
        raise ValueError("Six-policy evaluation requires both audited control endpoints")
    return {
        "version": "p1-controls-evaluation-v1",
        "stage": PANEL_STAGE,
        "fit_plan_sha256": pin,
        "endpoints_sha256": end_pin,
        **{
            k: frozen[k]
            for k in (
                "sources",
                "decision_sha256",
                "panel",
                "sampler",
                "split",
                "reserve",
                "devices",
                "worker_environment",
                "primary",
                "secondary",
            )
        },
        "policies": endpoints["policies"],
        "contrasts": PRIMARY + SECONDARY,
    }


def read_eval(pin):
    plan = evidence._read(ROOT / "evaluation/plan.json", pin)
    fit_pin = plan["fit_plan_sha256"]
    frozen = read_fit(fit_pin)
    endpoints = evidence._read(ROOT / "fit/endpoints.json", plan["endpoints_sha256"])
    if plan != eval_plan(frozen, fit_pin, endpoints, plan["endpoints_sha256"]):
        raise ValueError("Six-policy evaluation plan or checkpoint bindings changed")
    return plan


def jobs(plan, folder, mode, pin, pairs):
    with patch.object(campaign, "ROOT", ROOT):
        return campaign.jobs(
            plan,
            folder,
            [
                (
                    name,
                    gpu,
                    "tools.rlaif.p1_controls",
                    [mode, "--sha256", pin, "--gpu", str(gpu), *args],
                )
                for name, gpu, args in pairs
            ],
        )


def run(pin):
    plan = read_fit(pin)
    work = ROOT / "fit"
    with evidence._locked(work / "controller"):
        codes = jobs(
            plan,
            work,
            "fit-worker",
            pin,
            [(arm, gpu, ["--arm", arm]) for arm, gpu in control.PLACEMENT.items()],
        )
        if any(codes.values()):
            raise RuntimeError("Fit worker failed before completing its terminal receipt")
        endpoints = control.audit_endpoints(work, plan, pin)
        end_file = work / "endpoints.json"
        evidence._confirm(end_file, endpoints)
        end_pin = file_sha(end_file)
        status(f"Published [audited fit endpoints](fit/endpoints.json) `{end_pin}`.")
        if not endpoints_ready(endpoints):
            status("Six-policy evaluation withheld because a fit did not pass its full audit.")
            return
        folder = ROOT / "evaluation"
        evidence._confirm(folder / "plan.json", eval_plan(plan, pin, endpoints, end_pin))
        eval_pin = file_sha(folder / "plan.json")
    status(f"Froze [six-policy evaluation plan](evaluation/plan.json) `{eval_pin}`.")
    verified = read_eval(eval_pin)
    with evidence._locked(folder / "controller"):
        if not (folder / "scores.json").exists():
            codes = jobs(
                verified,
                folder,
                "eval-worker",
                eval_pin,
                [(f"evaluation-gpu{gpu}", gpu, []) for gpu in (0, 1)],
            )
            if any(codes.values()):
                raise RuntimeError("All 1,536 captures are required before control scoring")
        evaluation.score(folder, verified, eval_pin)
        score_pin = file_sha(folder / "scores.json")
        status(f"Published [audited scores](evaluation/scores.json) `{score_pin}`.")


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
            cli.add_argument("--arm", required=True, choices=control.ARMS)
    args = parser.parse_args()
    if args.mode == "freeze":
        print(freeze())
    elif args.mode == "run":
        run(args.sha256)
    elif args.mode == "fit-worker":
        plan = read_fit(args.sha256)
        with (
            patch.object(fit, "ROOT", ROOT / "fit"),
            patch.object(fit, "capture_update", control.capture_update),
        ):
            fit.train(plan, args.sha256, args.arm, args.gpu)
    else:
        evaluation.capture(ROOT / "evaluation", read_eval(args.sha256), args.sha256, args.gpu)


if __name__ == "__main__":
    main()
