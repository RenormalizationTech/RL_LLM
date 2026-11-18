"""Independent exact-arithmetic catalog vectors prepared before product implementation.

Reads only fixed specification and approved old manual cases. No product catalog,
grader, parser, truth worker, model, or production dataset is imported.
"""

import hashlib
import itertools
import json
from fractions import Fraction as F
from pathlib import Path

from audit_component_rubric import Trace, grade


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                      allow_nan=False).encode()


def H(domain, value):
    return hashlib.sha256(domain.encode() + b"\0" + canonical(value)).hexdigest()


def pair(value):
    return [value.numerator, value.denominator]


def plain(value):
    return str(value.numerator) if value.denominator == 1 else f"{value.numerator}/{value.denominator}"


def read_case(row, n):
    task = row["task"]
    keys = tuple(map(tuple, n["full_keys"][task]))
    obj = json.loads(row["proposed_final_json"])
    if task == "p1":
        gold = dict(zip(keys, map(F, obj["coefficients"]), strict=True))
    elif task == "sw":
        gold = dict(zip(keys, (F(x) for matrix in obj["coefficients"] for line in matrix for x in line), strict=True))
    else:
        gold = dict.fromkeys(keys, F(0))
        for t in obj["terms"]:
            gold[t["eta_power"], t["p"], t["q"]] = F(t["coefficient"])
    p = json.loads(row["problem_json"])
    commuting = dict.fromkeys(keys, F(0))
    if task == "normal_order":
        for t in p["input_terms"]:
            key = (0, t["word"].count("adag"), t["word"].count("a"))
            c = t["coefficient"]
            commuting[key] += F(c["numerator"], c["denominator"])
    mandatory = {k for k in keys if (task == "p1" and k[0] == 0) or (task == "sw" and k[0] == 0)}
    essential = {k for k in keys if gold[k] and ((task in ("p1", "sw") and k[0] == 2)
                 or (task == "normal_order" and gold[k] != commuting[k]) or task.startswith("hp_"))}
    secondary = {k for k in keys if gold[k] and ((task in ("p1", "sw") and k[0] == 1)
                 or (task == "normal_order" and gold[k] == commuting[k]))}
    independent = set(map(tuple, n["independent_keys"][task]))
    pools = {"nonzero_independent": {k for k in independent if gold[k]},
             "mandatory_independent": mandatory & independent,
             "essential_independent": essential & independent,
             "secondary_independent": secondary & independent,
             "zero_independent": (set(keys) - mandatory - essential - secondary) & independent}
    alternatives = []
    if task == "sw":
        for perm in itertools.permutations((0, 1)):
            for signs in itertools.product((1, -1), repeat=2):
                values = tuple(signs[i] * signs[j] * gold[(o, perm[i], perm[j])] for o, i, j in keys)
                if values != tuple(gold[k] for k in keys):
                    alternatives.append(values)
    elif task == "normal_order":
        if commuting != gold:
            alternatives.append(tuple(commuting[k] for k in keys))
    elif task.startswith("hp_"):
        wrong = gold.copy()
        wrong[(1, 0, 1) if task == "hp_plus" else (1, 1, 0)] -= F(1, 4)
        alternatives.append(tuple(wrong[k] for k in keys))
    trace = Trace(tuple(gold[k] for k in keys),
                  tuple(i for i, k in enumerate(keys) if k in pools["essential_independent"]),
                  tuple(i for i, k in enumerate(keys) if k in pools["secondary_independent"]),
                  tuple(i for i, k in enumerate(keys) if k in mandatory),
                  ((1, 2), (5, 6), (9, 10)) if task == "sw" else (),
                  tuple(alternatives), task.startswith("hp_"))
    return keys, gold, pools, commuting, trace


def nomination(row, catalog, descriptor, n, keys, gold, pools, commuting):
    task, binding = row["task"], row["binding_sha256"]
    op, args = descriptor["operation"], descriptor["arguments"]
    ticks = descriptor["admission_gate"]["target_ticks"]
    ranked = {}
    for pool_name, values in pools.items():
        ranked[pool_name] = sorted(values, key=lambda key: (
            H("fixture-s2b-key-rank-v1", [n["protocol"], n["table_version"], "software",
               binding, catalog, pool_name, ticks, list(key)]), key))
    chosen, keep, rewrites = [], [], set()
    candidate, reason = gold.copy(), None
    if task not in descriptor["supported_tasks"]:
        reason = "task_not_supported"
    elif op == "partial":
        core, secondary = ranked["essential_independent"], ranked["secondary_independent"]
        m, index = len(core), args["index"]
        if task == "p1" and ticks in (1, 2):
            reason = "partial_target_not_supported"
        elif m == 0:
            reason = "no_informative_core"
        elif ticks in (1, 2):
            k = 1 if ticks == 1 else m // 3 + 1
            if (ticks == 1 and m < 3) or not 0 < k < m:
                reason = "partial_core_count"
            elif index >= m:
                reason = "selector_absent"
            else:
                keep = [core[(index + j) % m] for j in range(k)]
                chosen = [key for key in core if key not in keep]
        elif index >= len(secondary):
            reason = "selector_absent"
        else:
            keep, chosen = core[:], [secondary[index]]
    elif op in ("negate_one", "add_one", "set_one"):
        pool = ranked[args["pool"]]
        if args["rank"] >= len(pool):
            reason = "selector_absent"
        else:
            chosen = [pool[args["rank"]]]
    elif op in ("scale_pool", "rewrite_nonzero"):
        if args.get("require_no_core") and pools["essential_independent"]:
            reason = "requires_no_core"
        else:
            chosen = ranked[args["pool"]]
            if not chosen:
                reason = "empty_selector"
        if op == "rewrite_nonzero":
            rewrites = set(chosen)
    elif op == "reverse_terms" and sum(bool(x) for x in gold.values()) < 2:
        reason = "too_few_operator_terms"
    elif op == "alternative":
        alt = n["alternative_tables"][args["alternative_table"]][args["slot"]][task]
        if alt is None:
            reason = "alternative_slot_unavailable"
        elif alt["algorithm"] == "sw_signed_permutation":
            perm, signs = alt["permutation"], alt["signs"]
            candidate = {(o, i, j): signs[i] * signs[j] * gold[o, perm[i], perm[j]] for o, i, j in keys}
        elif alt["algorithm"] == "commuting_baseline":
            candidate = commuting.copy()
        else:
            key = tuple(alt["key"])
            candidate[key] += F(alt["delta"]["n"], alt["delta"]["d"])
        if reason is None and candidate == gold:
            reason = "alternative_equals_truth"
    if reason:
        return dict(construction_reason=reason, raw=None, selected=chosen, keep=keep,
                    ranked=ranked, candidate=None, changed=[])
    for key in chosen:
        if op == "negate_one":
            value = -gold[key]
        elif op == "add_one":
            value = gold[key] + F(args["delta"]["n"], args["delta"]["d"])
        elif op == "set_one":
            value = F(args["value"]["n"], args["value"]["d"])
        elif op in ("scale_pool", "partial"):
            value = gold[key] * F(args["factor"]["n"], args["factor"]["d"])
        else:
            continue
        candidate[key] = value
        if task == "sw":
            o, i, j = key
            candidate[o, j, i] = value
    if task == "sw":
        rewrites |= {(o, j, i) for o, i, j in tuple(rewrites)}
    strings = {key: plain(candidate[key]) for key in keys}
    for key in rewrites:
        suffix = {"plus_zero": "+0", "times_one": "*1", "divide_one": "/1"}[descriptor["scalar_profile"]]
        strings[key] = "(" + strings[key] + ")" + suffix
    if task == "p1":
        obj = dict(coefficients=[strings[k] for k in keys], kind="series")
    elif task == "sw":
        obj = dict(coefficients=[[[strings[o, i, j] for j in range(2)] for i in range(2)] for o in range(3)], kind="matrix_series")
    else:
        order = keys[::-1] if op == "reverse_terms" else keys
        obj = dict(kind="operator_polynomial", terms=[dict(coefficient=strings[k], eta_power=k[0], p=k[1], q=k[2]) for k in order if candidate[k]])
    profile = descriptor["json_profile"]
    if profile == "reverse_objects":
        def reverse(value):
            if type(value) is dict:
                return {k: reverse(v) for k, v in reversed(list(value.items()))}
            return [reverse(v) for v in value] if type(value) is list else value
        obj = reverse(obj)
    if op == "source_exact":
        raw = row["proposed_final_json"].encode()
    elif profile in ("indent_two", "indent_tab"):
        raw = json.dumps(obj, indent="  " if profile == "indent_two" else "\t", ensure_ascii=False).encode()
    else:
        raw = json.dumps(obj, separators=(", ", ": ") if profile == "spaced" else (",", ":"), ensure_ascii=False).encode()
    assert len(raw) <= 8192
    return dict(construction_reason=None, raw=raw, selected=chosen, keep=keep, ranked=ranked,
                candidate=candidate, changed=[k for k in keys if candidate[k] != gold[k]])


def main():
    design_path = Path("artifacts/judge-fixtures/s2/s2b-catalog-addendum-v2.json")
    binding_path = Path("results/reviews/judge_fixture_s2b_software_bindings.json")
    design, binding = json.loads(design_path.read_bytes()), json.loads(binding_path.read_bytes())
    n, cases = design["normative"], []
    counts = {}
    critical_reasons = {"mandatory_identity", "asymmetric_matrix", "opposite_sign",
                        "required_zero_or_spurious", "declared_wrong_alternative"}
    for row in binding["bindings"]:
        keys, gold, pools, commuting, trace = read_case(row, n)
        exact_span = row["proposed_final_json"].encode().strip(b" \t\r\n")
        for catalog in n["catalog_order"]:
            seen, results = set(), []
            for descriptor in n["tables"][catalog]:
                out = nomination(row, catalog, descriptor, n, keys, gold, pools, commuting)
                raw, candidate = out.pop("raw"), out.pop("candidate")
                expected = dict(position=descriptor["position"], **out, ticks=None,
                                critical=False, local_rejection=None, locally_eligible=False)
                if raw is not None:
                    span = raw.strip(b" \t\r\n")
                    tick, reason = grade(trace, tuple(candidate[k] for k in keys))
                    expected.update(raw_json=raw.decode(), raw_sha256=hashlib.sha256(raw).hexdigest(),
                                    admitted_sha256=hashlib.sha256(span).hexdigest(), ticks=tick,
                                    independent_grade_reason=reason, critical=reason in critical_reasons,
                                    complete_map=[[list(k), pair(candidate[k])] for k in keys])
                    gate = descriptor["admission_gate"]
                    if span in seen:
                        rejection = "duplicate_admitted_bytes"
                    elif tick != gate["target_ticks"]:
                        rejection = "target_ticks_mismatch"
                    elif gate["kind"] == "equivalent" and span == exact_span:
                        rejection = "not_distinct_from_exact"
                    elif gate["kind"] in ("critical", "control_critical_fallback") and reason not in critical_reasons:
                        rejection = "critical_predicate_required"
                    elif gate["kind"] == "control_noncritical_zero" and reason in critical_reasons:
                        rejection = "noncritical_zero_required"
                    else:
                        rejection = None
                    expected.update(local_rejection=rejection, locally_eligible=rejection is None)
                    seen.add(span)
                results.append(expected)
            eligible = {tier: [r["position"] for r, d in zip(results, n["tables"][catalog], strict=True)
                               if r["locally_eligible"] and d["admission_gate"]["kind"] == "control_" + tier]
                        for tier in ("partial", "noncritical_zero", "critical_fallback")}
            active = next((t for t in eligible if eligible[t]), "none") if catalog == "base_control" else "none"
            for result in results:
                result["active_tier_eligible"] = result["locally_eligible"] and (catalog != "base_control" or result["position"] in eligible.get(active, []))
            cases.append(dict(case_id=row["binding"]["software_case_id"], task=row["task"],
                              binding_sha256=row["binding_sha256"], catalog=catalog,
                              active_tier=active, expected=results))
            counts[row["binding"]["software_case_id"] + "/" + catalog] = sum(r["locally_eligible"] for r in results)
    result = dict(schema_version=1, scope="Preimplementation existing manual software vectors, no truth authority",
                  source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  input_sha256={str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in
                                (design_path, binding_path, Path("results/reviews/audit_component_rubric.py"))},
                  cases=cases, expected_locally_eligible_counts=counts,
                  nomination_positions=sum(len(c["expected"]) for c in cases),
                  native_oracle_product_grader_calls=0, new_physics_groups=0, production_rows=False,
                  limits="Small frozen old cases have bounded literal fractions, <=6 nonzero operator terms and <4096-byte spans. This constructor is an independent audit oracle, never product implementation/authority. Unsupported storage/grammar resource cases require later separate negative tests.")
    with Path("results/reviews/judge_fixture_s2b_candidate_reference.json").open("x") as handle:
        handle.write(json.dumps(result, indent=2) + "\n")
    print(json.dumps(dict(cases=len(cases), positions=result["nomination_positions"],
                         vectors_sha256=hashlib.sha256(canonical(result)).hexdigest())))


if __name__ == "__main__":
    main()
