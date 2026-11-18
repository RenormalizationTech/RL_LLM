"""Independent installed metadata planner audit; no production row access."""

import builtins
import hashlib
import io
import json
import os
import sys
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

from cmt_rl.fixture_plan import (
    dump_plan, load_inventory, load_plan, plan_from_inventory, validate_plan,
)
from cmt_rl.fixture_plan_contracts import PlannerSourceClaim, RoleInventory


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False, allow_nan=False).encode()


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def main():
    assert Path(sys.prefix).name == ".venv-judge-fixture-s2a-core"
    forbidden = [name for name in sys.modules if name.startswith((
        "cmt_verifier", "cmt_rl.private_", "cmt_rl.dataset_", "torch", "sympy"))]
    assert not forbidden, forbidden
    reference_path = Path("results/reviews/judge_fixture_s2a_metadata_reference.json")
    reference = json.loads(reference_path.read_bytes())
    raw_inventory = Path("data/manifests/judge_role_inventory_v1.json").read_bytes()
    expected = reference["expected_plan"]
    sources = PlannerSourceClaim.model_validate_json(canonical(expected["body"]["planner_sources"]))
    source_pins = {name: digest((Path(sys.prefix)/"lib/python3.13/site-packages/cmt_rl"/name).read_bytes())
        for name in ("fixture_plan_contracts.py", "fixture_plan.py")}
    actual_sources_data = {
        "version": expected["body"]["planner_sources"]["version"],
        "attestation": expected["body"]["planner_sources"]["attestation"],
        "fixture_plan_contracts_sha256": source_pins["fixture_plan_contracts.py"],
        "fixture_plan_sha256": source_pins["fixture_plan.py"],
    }
    actual_sources = PlannerSourceClaim.model_validate_json(canonical(actual_sources_data))
    actual_body = json.loads(canonical(expected["body"]))
    actual_body["planner_sources"] = actual_sources_data
    actual_id = digest(b"fixture-metadata-plan-v1\0" + canonical(actual_body))
    checked = []

    def no_io(*args, **kwargs):
        raise AssertionError("Metadata API attempted file I/O")

    def rejects(operation):
        try:
            operation()
        except ValueError:
            return
        raise AssertionError("Invalid metadata accepted")

    with ExitStack() as traps:
        for target, name in [(builtins, "open"), (io, "open"), (os, "open"), (os, "stat"),
                             (Path, "open"), (Path, "read_bytes"), (Path, "stat")]:
            traps.enter_context(patch.object(target, name, no_io))
        inventory = load_inventory(raw_inventory, expected_file_sha256=digest(raw_inventory))
        plan = plan_from_inventory(inventory, planner_sources=sources)
        raw = dump_plan(plan, inventory, expected_planner_sources=sources)
        assert raw == canonical(expected)
        assert len(raw) == reference["canonical_full_plan_bytes"] == 50583
        assert digest(raw) == reference["canonical_full_plan_sha256"]
        assert validate_plan(plan, inventory, expected_plan_sha256=expected["plan_sha256"],
                             expected_planner_sources=sources) == plan
        assert load_plan(raw, inventory, expected_plan_sha256=expected["plan_sha256"],
                         expected_planner_sources=sources) == plan
        checked.append("literal full100ID normalized body/50583bytes/hash and exact reload under file traps")
        actual = plan_from_inventory(inventory, planner_sources=actual_sources)
        assert actual.plan_sha256 == actual_id
        assert json.loads(dump_plan(actual, inventory, expected_planner_sources=actual_sources))["body"] == actual_body
        checked.append("actual installed source declarations included in independently recomputed plan identity")
        forged = plan.model_copy(update={"body": plan.body.model_copy(update={"production_access_authorized": True})})
        rejects(lambda: validate_plan(forged, inventory, expected_plan_sha256=plan.plan_sha256,
                                      expected_planner_sources=sources))
        rejects(lambda: validate_plan(plan, inventory, expected_plan_sha256=plan.plan_sha256,
                                      expected_planner_sources=actual_sources))
        bad_snapshot = inventory.model_copy(update={"raw_json": raw_inventory + b" "})
        rejects(lambda: plan_from_inventory(bad_snapshot, planner_sources=sources))
        changed = raw_inventory.replace(b'"schema_version": 1', b'"schema_version": 1.0', 1)
        if changed == raw_inventory:
            changed = raw_inventory.replace(b'"schema_version":1', b'"schema_version":1.0', 1)
        assert changed != raw_inventory
        rejects(lambda: RoleInventory.model_validate_json(changed, strict=False))
        duplicate = b'{"body":' + canonical(expected["body"]) + b',"\\u0062ody":' + canonical(expected["body"]) + b',"plan_sha256":' + canonical(expected["plan_sha256"]) + b'}'
        rejects(lambda: load_plan(duplicate, inventory, expected_plan_sha256=plan.plan_sha256,
                                  expected_planner_sources=sources))
        rejects(lambda: load_plan(raw + b" ", inventory, expected_plan_sha256=plan.plan_sha256,
                                  expected_planner_sources=sources))
        checked.append("forged authority/source/snapshot, relaxed float parse, escaped duplicate and noncanonical bytes rejected")
    result = dict(status="passed", checks=checked, installed_source_sha256=source_pins,
        plan_sha256=expected["plan_sha256"], actual_source_claim_plan_sha256=actual_id,
        reference_sha256=digest(reference_path.read_bytes()), audit_source_sha256=digest(Path(__file__).read_bytes()),
        scope="In-memory metadata only; no row/oracle/model/GPU; no access or numerical feasibility authority")
    with Path("results/reviews/judge_fixture_s2a_pm_audit.json").open("x") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
