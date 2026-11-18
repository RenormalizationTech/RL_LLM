"""Independent readback of proposed wire schemas/vectors; no product behavior."""
import hashlib
import json
import math
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
proposal_path = ROOT / "results/reviews/judge_fixture_s2d_exact_packet_addendum_v2.json"
proposal = json.loads(proposal_path.read_bytes())
spec = proposal["normative_spec"]
summary_path = ROOT / "results/reviews/judge_fixture_s2d_packet_reference_v1.json"
summary = json.loads(summary_path.read_bytes())
base = ROOT / summary["root"]


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False, allow_nan=False).encode()


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def check(value, kind):
    if kind.endswith("|null"):
        if value is None:
            return
        return check(value, kind[:-5])
    if kind in spec["records"]:
        fields = spec["records"][kind]["exact_fields"]
        assert type(value) is dict and set(value) == set(fields), kind
        for name, child_kind in fields.items():
            check(value[name], child_kind)
        return
    match = re.fullmatch(r"array<(.+)>\[(\d+),(\d+)\]", kind)
    if match:
        assert type(value) is list and int(match[2]) <= len(value) <= int(match[3]), kind
        for child in value:
            check(child, match[1])
        return
    if kind.startswith("literal-int:"):
        assert type(value) is int and value == int(kind.split(":")[1])
    elif kind.startswith("literal-bool:"):
        assert type(value) is bool and value is (kind.endswith("true"))
    elif kind.startswith("literal:"):
        assert type(value) is str and value == kind.split(":", 1)[1]
    elif kind.startswith("enum-int:"):
        assert type(value) is int and value in map(int, kind.split(":")[1].split("|"))
    elif kind.startswith("enum:"):
        assert type(value) is str and value in kind.split(":", 1)[1].split("|")
    elif kind == "bool":
        assert type(value) is bool
    elif kind.startswith("ExactInt["):
        low, high = map(int, kind[9:-1].split(","))
        assert type(value) is int and low <= value <= high
    elif kind.startswith(("ASCII[", "UTF8Text[")):
        low, high = map(int, kind.split("[")[1][:-1].split(","))
        assert type(value) is str
        raw = value.encode("ascii" if kind.startswith("ASCII") else "utf-8")
        assert low <= len(raw) <= high and ("\0" not in value if kind.startswith("ASCII") else True)
    elif kind == "Hash":
        assert type(value) is str and re.fullmatch("[a-f0-9]{64}", value)
    elif kind == "ID":
        assert type(value) is str and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}", value)
    elif kind == "FullMap[task]":
        assert type(value) is list and len(value) in (3, 12, 15, 30)
        coords = []
        for item in value:
            assert type(item) is list and len(item) == 2
            coord, pair = item
            assert type(coord) is list and len(coord) == 3
            assert all(type(v) is int and v >= 0 for v in coord)
            assert type(pair) is list and len(pair) == 2
            n, d = pair
            assert type(n) is int and type(d) is int and d > 0 and math.gcd(abs(n), d) == 1
            coords.append(coord)
        assert coords == sorted(coords) and len({tuple(v) for v in coords}) == len(coords)
    elif kind == "SourcePinMap":
        expected = set(spec["accepted_baseline_source_sha256"]) | {
            "src/cmt_rl/fixture_adapter.py", "src/cmt_rl/fixture_adapter_contracts.py"}
        assert type(value) is dict and set(value) == expected
        for digest in value.values():
            check(digest, "Hash")
    elif kind == "FiniteNonnegativeFloatHex":
        number = float.fromhex(value)
        assert math.isfinite(number) and number >= 0 and number.hex() == value
    else:
        assert kind in spec["type_language"] and type(spec["type_language"][kind]) is list, kind
        assert type(value) is str and value in spec["type_language"][kind]


assert sha(proposal_path.read_bytes()) == summary["proposal_sha256"]
assert sha(spec["domains"]["adapter_spec"].encode() + b"\0" + canonical(spec)) == proposal["adapter_spec_sha256"]
total = 0
for name, ref in summary["files"].items():
    raw = (base / name).read_bytes()
    assert len(raw) == ref["bytes"] and sha(raw) == ref["sha256"], name
    total += len(raw)
assert total == summary["aggregate_bytes"]
manifest = json.loads((base / "manifest.json").read_bytes())
vectors = {}
for item in manifest["vectors"]:
    raw = (base / item["raw_path"]).read_bytes()
    record = json.loads(raw)
    assert canonical(record) == raw
    if item["record_type"] != "syntax-fragment-not-a-record":
        check(record, item["record_type"])
    if item["domain"] is not None:
        assert sha(item["domain"].encode() + b"\0" + raw) == item["domain_sha256"]
    vectors[item["vector_id"]] = record
assert vectors["execution-A"]["joint_pool_sha256"] == vectors["execution-fresh-B"]["joint_pool_sha256"]
assert vectors["execution-A"]["adapter_plan_sha256"] == vectors["execution-fresh-B"]["adapter_plan_sha256"]
assert vectors["execution-A"]["solver_input_ref"] == vectors["execution-fresh-B"]["solver_input_ref"]
assert vectors["execution-A"] != vectors["execution-fresh-B"]
for label in ("pre-capture-null-failure", "authority-null-lineage-failure", "catalog-prefix-unavailable-failure"):
    value = vectors[label]
    assert value["joint_pool_sha256"] is None and value["adapter_plan_sha256"] is None
    assert value["solver_input_ref"] is None
report = {"status": "passed", "vectors": len(vectors), "files": len(summary["files"]),
          "bytes": total, "actual_catalog_projection_or_authority_proven": False,
          "proposal_sha256": sha(proposal_path.read_bytes()),
          "source_sha256": sha(Path(__file__).read_bytes())}
path = ROOT / "results/reviews/judge_fixture_s2d_packet_syntax_pm_readback_v1.json"
with path.open("x") as stream:
    stream.write(json.dumps(report, indent=2) + "\n")
print(json.dumps(report))
