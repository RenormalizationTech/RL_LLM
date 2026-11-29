"""Independently audit a sealed tuning or acceptance fixture-preparation run.

After the runner writes its private release summary and completion marker, run
`python -m tools.rlaif.custodian_audit --role judge_acceptance --run DIR --plan FILE`.
The audit re-annotates the constructed candidates and compares its aggregate
summary with the runner's summary, except for the audit field. It writes a
receipt with the summary hash and details under the run's private audit path.
Standard output carries the aggregate summary. The frozen tuning role uses
`--role judge_rubric_tuning`.
"""

import argparse
import hashlib
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROLES = {
    "judge_rubric_tuning": {
        "evidence": "tuning_candidate",
        "prefix": "tuning",
        "build": "cmt_rl.tuning_fixture_contracts:TuningCatalogBuild",
    },
    "judge_acceptance": {
        "evidence": "acceptance_candidate",
        "prefix": "acceptance",
        "build": "cmt_rl.acceptance_fixture_contracts:AcceptanceCatalogBuild",
    },
}
FAMILIES = ("p1", "sw", "normal_order")
BASE = ("exact", "equivalent", "critical", "base_control")
SLOT_QUOTA = {
    "exact": 50,
    "equivalent": 50,
    "critical": 50,
    "base_control": 50,
    "panel_p1_75": 10,
    "panel_sw_25": 5,
    "panel_sw_50": 5,
}
NEED_TICKS = {
    "exact": 4,
    "equivalent": 4,
    "critical": 0,
    "panel_p1_75": 3,
    "panel_sw_25": 1,
    "panel_sw_50": 2,
}
RELEASE_FILES = (
    "manifest.json",
    "public_payloads.jsonl",
    "private_annotations.jsonl",
    "payload_schedule.json",
)

# ---- method-selector allowlist: exact keys and value kinds; nothing else may appear ----
COUNT = "count"  # non-negative int


def _fam(kind: object) -> dict:
    return {f: kind for f in FAMILIES}


SUMMARY_SCHEMA: dict = {
    "schema_version": 1,
    "kind": "fixture_release_summary_v1",
    "role": "role",
    "terminal_status": (
        "complete",
        "infeasible",
        "unavailable",
        "blocked_reference_or_R1",
        "blocked_initial_reference_or_catalogs",
        "failed",
    ),
    "export_status": ("pending_frozen_judge_spec", "none"),
    "groups": COUNT,
    "families": _fam(COUNT),
    "reference_states": {"certified": COUNT, "rejected": COUNT, "unavailable": COUNT},
    "catalogs": {
        "complete": COUNT,
        "unavailable": COUNT,
        "positions": COUNT,
        "constructed": COUNT,
        "graded": COUNT,
        "format_rejected": COUNT,
    },
    "r1": {"checked": COUNT, "agreed": COUNT, "disagreed": COUNT},
    "selection": {
        "unique_cases": COUNT,
        "repeats": COUNT,
        "slot_counts": {k: COUNT for k in SLOT_QUOTA},
        "binary_correct": COUNT,
        "binary_incorrect": COUNT,
        "algebraic_equivalents": _fam(COUNT),
        "serialization_equivalents": _fam(COUNT),
        "control_tiers": _fam(
            {"partial": COUNT, "noncritical_zero": COUNT, "critical_fallback": COUNT}
        ),
        "panel_groups": {"panel_p1_75": COUNT, "panel_sw_25": COUNT, "panel_sw_50": COUNT},
    },
    "coverage": {
        "reachable_masks": _fam(
            {m: COUNT for m in ("0,4", "0,3,4", "0,2,3,4", "0,2,4", "0,1,2,4", "0,1,2,3,4")}
        ),
        "zero_core_groups": _fam(COUNT),
    },
    "sealed_file_sha256": {f: "sha256" for f in RELEASE_FILES},
    "audit": {"result": ("PASS", "FAIL", "NOT_APPLICABLE"), "failure_count": COUNT},
}


def validate_summary(value: object, schema: object = SUMMARY_SCHEMA, path: str = "$") -> list[str]:
    """Exact-key allowlist: rejects any extra/missing key, ID, text or per-case value."""
    errs: list[str] = []
    if isinstance(schema, dict):
        if not isinstance(value, dict) or set(value) != set(schema):
            keys = sorted(value) if isinstance(value, dict) else type(value).__name__
            return [f"{path}: keys {keys} != allowlist"]
        for k, s in schema.items():
            errs += validate_summary(value[k], s, f"{path}.{k}")
    elif schema == COUNT:
        if type(value) is not int or value < 0:
            errs.append(f"{path}: not a count")
    elif schema == "sha256":
        if value is not None and (
            type(value) is not str or not re.fullmatch(r"[0-9a-f]{64}", value)
        ):
            errs.append(f"{path}: not sha256/null")
    elif schema == "role":
        if value not in ROLES:
            errs.append(f"{path}: role")
    elif isinstance(schema, tuple):
        if value not in schema:
            errs.append(f"{path}: value not in enumeration")
    elif value != schema:
        errs.append(f"{path}: constant mismatch")
    return errs


def _blank_summary(role: str) -> dict:
    def zero(s: object) -> object:
        if isinstance(s, dict):
            return {k: zero(v) for k, v in s.items()}
        return 0 if s == COUNT else None

    out = zero(SUMMARY_SCHEMA)
    out.update(
        schema_version=1,
        kind="fixture_release_summary_v1",
        role=role,
        terminal_status="failed",
        export_status="none",
    )
    out["audit"] = {"result": "NOT_APPLICABLE", "failure_count": 0}
    return out


def main() -> int:
    """Print CLI usage errors and keep audit exception details in the private run directory."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--role", required=True, choices=sorted(ROLES))
    ap.add_argument("--run", required=True)
    ap.add_argument("--plan", required=True)
    args = ap.parse_args()
    if sys.flags.optimize:
        raise SystemExit("optimization must be 0")
    try:
        return _audit(args)
    except BaseException as exc:  # noqa: BLE001 - operational containment, no content on terminal
        import traceback

        private = Path(args.run) / "private"
        recorded = False
        if private.is_dir():
            audit_dir = private / "audit"
            audit_dir.mkdir(mode=0o700, exist_ok=True)
            n = 0
            while (audit_dir / f"custodian_audit_error_{n}.json").exists():
                n += 1
            with (audit_dir / f"custodian_audit_error_{n}.json").open("x") as stream:
                json.dump(
                    {
                        "result": "FAIL",
                        "exception_type": type(exc).__name__,
                        "detail": str(exc),
                        "traceback": traceback.format_exc(),
                    },
                    stream,
                    indent=1,
                )
            recorded = True
        print(
            json.dumps(
                {
                    "role": args.role,
                    "audit": {"result": "FAIL", "failure_count": None},
                    "operational_error": True,
                    "detail_recorded_privately": recorded,
                },
                sort_keys=True,
            )
        )
        return 1


def _audit(args: argparse.Namespace) -> int:
    sys.path.insert(0, ".")
    import importlib

    from cmt_rl.dataset_build import render_public
    from cmt_rl.dataset_keys import family_of, leakage_group_id
    from cmt_rl.fixture_catalog_contracts import domain_hash
    from cmt_rl.independent_annotation import annotate

    role, cfg = args.role, ROLES[args.role]
    mod, cls = cfg["build"].split(":")
    Build = getattr(importlib.import_module(mod), cls)
    pre = cfg["prefix"]
    run, sha = Path(args.run), (lambda b: hashlib.sha256(b).hexdigest())
    fails: list[str] = []
    check = lambda c, m: None if c else fails.append(m)  # noqa: E731
    S = _blank_summary(role)

    marker = next(
        (m for m in ("COMPLETE.json", "RESULT.json", "FAILED.json") if (run / m).exists()), None
    )
    terminal = json.loads((run / marker).read_bytes()) if marker else {}
    S["terminal_status"] = {
        "COMPLETE.json": "complete",
        None: "failed",
        "FAILED.json": "failed",
    }.get(marker) or terminal.get("status", "failed")
    if S["terminal_status"] == "math_feasible":
        S["terminal_status"] = "complete"
    grant = json.loads((run / "grant.json").read_bytes())
    check(grant["role"] == role, "grant role")
    check(grant["script_sha256"] == sha((run / "private/run_script.py").read_bytes()), "script pin")
    check(
        all(sha(Path(n).read_bytes()) == h for n, h in grant["source_sha256"].items()),
        "source pins changed",
    )
    plan_raw = Path(args.plan).read_bytes()
    check(sha(plan_raw) == grant["plan_file_sha256"], "plan pin")
    groups = json.loads(plan_raw)["body"]["roles"][role]["groups"]
    ids = [g["example_id"] for g in groups]
    by_gid = {g["leakage_group_id"]: g for g in groups}
    repeat_gids = {g["leakage_group_id"] for g in groups if g["repeat_base"]}
    freeze = json.loads((run / "private/prebuild_freeze.json").read_bytes())
    check([b["example_id"] for b in freeze["bindings"]] == ids, "freeze canonical order")
    check(freeze["role"] == role, "freeze role")

    builds = {}
    for p in sorted((run / "private/catalogs").glob("*.json")):
        b = Build.model_validate_json(p.read_bytes())
        builds[b.source_input.example_id] = b
    S["groups"] = len(builds)
    fam = Counter(family_of(b.source_input.problem) for b in builds.values())
    S["families"] = {f: fam[f] for f in FAMILIES}
    bind = {b["example_id"]: b["binding_sha256"] for b in freeze["bindings"]}
    rs = Counter(b.reference_check.state for b in builds.values())
    S["reference_states"] = {k: rs[k] for k in ("certified", "rejected", "unavailable")}
    cs, ccount = Counter(), Counter()
    for eid, b in builds.items():
        s = b.source_input
        g = by_gid.get(s.leakage_group_id)
        check(
            g is not None and g["example_id"] == eid and g["family"] == family_of(s.problem),
            "plan identity",
        )
        check(leakage_group_id(s.problem) == s.leakage_group_id, "leakage id")
        check(s.role == role and s.input_evidence == cfg["evidence"], "role/evidence")
        check(s.binding_sha256 == bind.get(eid) == b.binding_sha256, "binding")
        for c in b.catalogs:
            cs[c.state] += 1
            for row in c.records:
                ccount["positions"] += 1
                ccount["constructed"] += bool(row.construction and row.construction.raw is not None)
                ccount["graded"] += row.admission_state == "graded"
                ccount["format_rejected"] += row.admission_state == "format_rejected"
    S["catalogs"] = {
        "complete": cs["complete"],
        "unavailable": cs["unavailable"],
        **{k: ccount[k] for k in ("positions", "constructed", "graded", "format_rejected")},
    }

    r1map, r1 = {}, Counter()
    masks, zero_core = defaultdict(Counter), Counter()
    for eid, b in builds.items():
        v, f = b.source_input, family_of(b.source_input.problem)
        if b.reference_check.state != "certified":
            continue
        ex = b.catalogs[0].records[0].annotation
        if ex is not None and ex.trace is not None:
            masks[f][",".join(map(str, ex.reachable_ticks))] += 1
            zero_core[f] += ex.trace.independent_essential_count == 0
        for c in b.catalogs:
            for row in c.records:
                pr, a = row.construction, row.annotation
                if pr is None or pr.raw is None or a is None:
                    continue
                mine = annotate(v.problem, pr.raw, expected_truth=v.values())
                r1map[(eid, c.catalog_id, row.descriptor.position)] = mine
                r1["checked"] += 1
                if row.admission_state == "format_rejected":
                    ok = mine.state == "format_invalid" and mine.reasons == a.reasons
                else:
                    t = a.trace
                    ok = (
                        mine.state == "graded"
                        and (
                            mine.ticks,
                            mine.reasons,
                            mine.critical_predicates,
                            mine.reachable_ticks,
                        )
                        == (a.ticks, a.reasons, a.critical_predicates, a.reachable_ticks)
                        and (mine.mandatory, mine.essential, mine.secondary, mine.zero, mine.exact)
                        == (t.mandatory, t.essential, t.secondary, t.zero, t.exact)
                        and len(mine.independent_essential) == t.independent_essential_count
                        and mine.independent_essential_exact == t.independent_essential_exact
                        and tuple((k, (x.numerator, x.denominator)) for k, x in mine.candidate)
                        == tuple((tuple(k), tuple(x)) for k, x in a.candidate_map)
                    )
                r1["agreed" if ok else "disagreed"] += 1
                check(ok, f"R1 {eid}/{c.catalog_id}/{row.descriptor.position}")
    S["r1"] = {k: r1[k] for k in ("checked", "agreed", "disagreed")}
    known = set(SUMMARY_SCHEMA["coverage"]["reachable_masks"]["p1"])
    for f in FAMILIES:
        check(set(masks[f]) <= known, f"unexpected reachable mask {f}")
        S["coverage"]["reachable_masks"][f] = {m: masks[f][m] for m in sorted(known)}
        S["coverage"]["zero_core_groups"][f] = zero_core[f]

    if marker == "COMPLETE.json":
        S["export_status"] = "pending_frozen_judge_spec"
        for name, h in terminal["files"].items():
            if name != "COMPLETE.json":
                check(sha((run / name).read_bytes()) == h, f"hash drift {name}")
        manifest = json.loads((run / "manifest.json").read_bytes())
        check(
            manifest["role"] == role and manifest["status"] == "pending_frozen_judge_spec",
            "manifest role/status",
        )
        for name, h in manifest["files"].items():
            check(sha((run / name).read_bytes()) == h, f"manifest hash {name}")
        S["sealed_file_sha256"] = {f: sha((run / f).read_bytes()) for f in RELEASE_FILES}
        public = [json.loads(x) for x in (run / "public_payloads.jsonl").read_bytes().splitlines()]
        priv = [
            json.loads(x) for x in (run / "private_annotations.jsonl").read_bytes().splitlines()
        ]
        sel = [r for r in priv if r["record_kind"] == "selected_case"]
        by_case = {r["case_id"]: r for r in sel}
        check(
            len(public) == 220 == len(by_case) and {p["case_id"] for p in public} == set(by_case),
            "case sets",
        )
        for p in public:
            check(
                set(p) == {"case_id", "payload_sha256", "payload"}
                and set(p["payload"]) == {"public_prompt", "final_json"},
                "public keys",
            )
            check(
                domain_hash(f"{pre}-public-payload-v1", p["payload"]) == p["payload_sha256"],
                "payload hash",
            )
            s = by_case[p["case_id"]]
            b = builds[s["example_id"]]
            check(
                p["payload"]["public_prompt"] == render_public(b.source_input.problem),
                "prompt identity",
            )
            row = next(c for c in b.catalogs if c.catalog_id == s["slot"]).records[
                s["descriptor_position"]
            ]
            check(p["payload"]["final_json"] == row.construction.raw.decode(), "final identity")
        slots = Counter(s["slot"] for s in sel)
        check(slots == Counter(SLOT_QUOTA), "slot quotas")
        per, binary, alg, ser = defaultdict(dict), Counter(), Counter(), Counter()
        tiers, pgroups = defaultdict(Counter), defaultdict(set)
        for s in sel:
            b = builds[s["example_id"]]
            row = next(c for c in b.catalogs if c.catalog_id == s["slot"]).records[
                s["descriptor_position"]
            ]
            mine = r1map.get((s["example_id"], s["slot"], s["descriptor_position"]))
            check(
                mine is not None and row.locally_eligible and row.active_tier_eligible,
                "selected eligibility",
            )
            if mine is None:
                continue
            check(
                mine.ticks == s["expected_ticks"]
                and bool(mine.critical_predicates) == s["critical"],
                "label != R1",
            )
            if s["slot"] in NEED_TICKS:
                check(mine.ticks == NEED_TICKS[s["slot"]], "slot ticks")
            if s["slot"] == "critical":
                check(bool(mine.critical_predicates), "critical predicate")
            if s["slot"] == "base_control":
                check(mine.ticks != 4, "control correct")
                tiers[s["family"]][s["control_tier"]] += 1
                check(
                    s["control_tier"] != "critical_fallback" or bool(mine.critical_predicates),
                    "fallback not critical",
                )
            if s["slot"] == "equivalent":
                is_alg = bool(row.descriptor.admission_gate.algebraic)
                check(
                    s["equivalence_subtype"] == ("algebraic" if is_alg else "serialization"),
                    "subtype",
                )
                (alg if is_alg else ser)[s["family"]] += 1
            if s["slot"].startswith("panel"):
                pgroups[s["slot"]].add(s["group_id"])
            if s["slot"] in BASE:
                binary["correct" if mine.ticks == 4 else "incorrect"] += 1
            per[s["group_id"]][s["slot"]] = (row.construction.raw.strip(b" \t\r\n"), mine.candidate)
        for ss in per.values():
            check(set(BASE) <= set(ss), "base slots")
            raws = [r for r, _ in ss.values()]
            check(len(set(raws)) == len(raws), "duplicate bytes")
            neg = [m for k, (_, m) in ss.items() if k not in ("exact", "equivalent")]
            check(len(set(neg)) == len(neg), "duplicate negative maps")
        check(binary == Counter(correct=100, incorrect=100), "binary balance")
        check(all(alg[f] >= 5 for f in FAMILIES), "algebraic minimum")
        check(
            {k: len(v) for k, v in pgroups.items()}
            == {"panel_p1_75": 10, "panel_sw_25": 5, "panel_sw_50": 5},
            "panel groups",
        )
        sched = json.loads((run / "payload_schedule.json").read_bytes())
        obs = sched["observations"]
        order = sorted(
            by_case,
            key=lambda c: (
                domain_hash(f"{pre}-public-case-order-v1", [freeze["plan_sha256"], role, c]),
                c,
            ),
        )
        rep = sorted(
            (c for c, s in by_case.items() if s["group_id"] in repeat_gids and s["slot"] in BASE),
            key=lambda c: (
                domain_hash(f"{pre}-repeat-order-v1", [freeze["plan_sha256"], role, c]),
                c,
            ),
        )
        check(
            len(obs) == 260
            and [o["case_id"] for o in obs] == order + rep
            and [p["case_id"] for p in public] == order,
            "order/repeats",
        )
        check([o["replicate_index"] for o in obs] == [0] * 220 + [1] * 40, "replicate blocks")
        pay = {p["case_id"]: p["payload_sha256"] for p in public}
        check(all(o["payload_sha256"] == pay[o["case_id"]] for o in obs), "schedule payloads")
        S["selection"] = {
            "unique_cases": len(by_case),
            "repeats": len(obs) - 220,
            "slot_counts": {k: slots[k] for k in SLOT_QUOTA},
            "binary_correct": binary["correct"],
            "binary_incorrect": binary["incorrect"],
            "algebraic_equivalents": {f: alg[f] for f in FAMILIES},
            "serialization_equivalents": {f: ser[f] for f in FAMILIES},
            "control_tiers": {
                f: {t: tiers[f][t] for t in ("partial", "noncritical_zero", "critical_fallback")}
                for f in FAMILIES
            },
            "panel_groups": {
                k: len(pgroups[k]) for k in ("panel_p1_75", "panel_sw_25", "panel_sw_50")
            },
        }
    pre_audit = dict(S, audit={"result": "NOT_APPLICABLE", "failure_count": 0})
    errs = validate_summary(pre_audit)
    check(not errs, "own summary violates allowlist")
    released = run / "release_summary.json"
    released_sha = None
    if marker == "COMPLETE.json":
        check(
            released.exists() and "release_summary.json" in terminal["files"],
            "release_summary.json missing from COMPLETE inventory",
        )
    if released.exists():
        raw = released.read_bytes()
        released_sha = sha(raw)
        got = json.loads(raw)
        check(not validate_summary(got), "release_summary.json violates allowlist")
        check(got == pre_audit, "release_summary.json != recomputed pre-audit aggregates")
    S["audit"] = {
        "result": "FAIL" if fails else ("PASS" if marker == "COMPLETE.json" else "NOT_APPLICABLE"),
        "failure_count": len(fails),
    }
    audit_dir = run / "private" / "audit"
    audit_dir.mkdir(mode=0o700, exist_ok=True)
    with (audit_dir / "custodian_audit_receipt.json").open("x") as stream:
        json.dump(
            {
                "result": S["audit"]["result"],
                "failure_count": len(fails),
                "failures": fails,
                "summary_errors": errs,
                "release_summary_sha256": released_sha,
                "terminal_marker": marker,
                "audit_script_sha256": sha(Path(__file__).read_bytes()),
            },
            stream,
            indent=1,
        )
    print(json.dumps(S, sort_keys=True))
    return 0 if not fails else 1


if __name__ == "__main__":
    raise SystemExit(main())
