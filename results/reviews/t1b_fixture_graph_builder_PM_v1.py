"""Pure software fixture graph builder; no G4, SQLite, worker or native imports/calls.

The accepted T1a preparer's pinned initialization and Graph definitions are reused.
Nothing is executed on import. No output files are created by this module.
"""

import ast
import base64
import copy
import hashlib
import json
from pathlib import Path

ROOT = Path("/home/angkunwu/Documents/RL_LLM")
BASELINE = ROOT / "results/reviews/prepare_t9_cpu_t1a_independent_reference_v1.py"
BASELINE_SHA = "79c570cc3ac80251a54e547f236228dc985a0ac51f7590b43edb9be7de8a4021"
BASES = {
    "ZERO3_GOOD": ("sampled", 1, 3),
    "ZERO3_FORGED_DECLARED_VECTOR1": ("sampled", 1, 3),
    "JUDGE8_FRESH": ("scripted", 2, 1),
    "JUDGE4_FRESH": ("scripted", 1, 1),
    "UNKNOWN4_MIXED": ("scripted", 1, 1),
    "ZERO8_FORMAT_FAULT": ("sampled", 2, 1),
}


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def canonical(value):
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False
    ).encode("ascii")


def _baseline_definitions():
    raw = BASELINE.read_bytes()
    require(sha(raw) == BASELINE_SHA, "baseline_source_pin")
    tree = ast.parse(raw)
    # Stop before cases=[] and every case-building loop/output operation.
    end = next(
        i
        for i, node in enumerate(tree.body)
        if isinstance(node, ast.Assign)
        and any(isinstance(t, ast.Name) and t.id == "cases" for t in node.targets)
    )
    prefix = ast.Module(body=tree.body[:end], type_ignores=[])
    require(
        isinstance(prefix.body[-1], ast.ClassDef) and prefix.body[-1].name == "Graph",
        "exact_pinned_graph_prefix",
    )
    namespace = {"__name__": "pinned_T1a_fixture_definitions", "__file__": str(BASELINE)}
    exec(compile(prefix, str(BASELINE), "exec"), namespace)
    for part in ("profile", "dummy-config"):
        path = ROOT / (
            "artifacts/t9-cpu-recovery/b1-independent-profile-reference-v1/"
            + "scripted-K2-"
            + part
            + ".json"
        )
        content = path.read_bytes()
        namespace["inputs"][str(path.relative_to(ROOT))] = sha(content)
        if part == "profile":
            namespace["profiles"][("scripted", 2)] = json.loads(content)
        else:
            namespace["configs"][("scripted", 2)] = content
    return namespace


def forged_declared_vector(actual_raw):
    """Deliberate negative: genuine accepted vector remains separately captured."""
    vector = json.loads(actual_raw)
    require(set(vector) == {"content_bytes", "content_sha256", "seal_id"}, "vector_shape")
    body = base64.urlsafe_b64decode(vector["content_bytes"])
    require(sha(body) == vector["content_sha256"], "actual_vector_content")
    require(sha(b"reward-seal-v1\0" + body) == vector["seal_id"], "actual_vector_seal")
    content = json.loads(body)
    require(content["ticks"] and all(t == 0 for t in content["ticks"]), "zero_vector_only")
    content["ticks"][0] = 1
    altered = canonical(content)
    return canonical(
        {
            "content_bytes": base64.urlsafe_b64encode(altered).decode("ascii"),
            "content_sha256": sha(altered),
            "seal_id": sha(b"reward-seal-v1\0" + altered),
        }
    )


class FixtureGraph:
    """Named six-base data recipe. This object is never a recovery authority."""

    def __init__(self, base_id):
        require(type(base_id) is str and base_id in BASES, "closed_base_id")
        self.base_id = base_id
        self.mode, self.K, self.max_updates = BASES[base_id]
        self.ns = _baseline_definitions()
        self.graph = self.ns["Graph"](self.mode, self.K)
        self.actual_vectors = {}

    @property
    def nodes(self):
        return self.graph.nodes

    def core(self, update):
        require(type(update) is int and 1 <= update <= self.max_updates, "update_index")
        self.graph.core(update)
        if self.mode != "scripted":
            return self.nodes[f"R{update}"]
        require(update == 1, "scripted_single_update_only")
        n = self.nodes["R1"]
        task_rows = json.loads(n["leaves"]["tasks.json"])["slots"]
        prior = json.loads(n["leaves"]["completions.json"])["slots"]
        slots = []
        ids = []
        masks = []
        width = 256
        alphabet = self.ns["alphabet"]
        # Preserve active PAD/UNK semantics in the three frozen invalid slots.
        original_rows = [[39, 1], [0, 2, 40, 1], [41, 0, 2, 42, 43, 44, 45, 1], [1]]
        for index in range(self.K * 4):
            valid = self.base_id != "UNKNOWN4_MIXED" or index == 0
            if valid:
                answer = {"kind": "series", "coefficients": ["0", str(index + 1), "0"]}
                raw = b"<final>" + canonical(answer) + b"</final>"
                sequence = [alphabet.index(b) + 3 for b in raw] + [1]
                row = {
                    "slot_index": index,
                    "raw_ascii": raw.decode("ascii"),
                    "truncated": False,
                    "termination": "eos",
                    "generated_length": len(sequence),
                }
            else:
                sequence = original_rows[index].copy()
                row = copy.deepcopy(prior[index])
                require(row["generated_length"] == len(sequence), "frozen_invalid_length")
            require(len(sequence) <= width, "script_cap")
            slots.append(row)
            ids += sequence + [0] * (width - len(sequence))
            masks += [1] * len(sequence) + [0] * (width - len(sequence))
        b = self.K * 4
        tensor = self.ns["tensor"]
        prompt_ids = self.ns["prompt_ids"]
        leaves = n["leaves"].copy()
        leaves["tokens.safetensors"] = tensor(
            [
                ("prompt_ids", "I64", [b, len(prompt_ids)], prompt_ids * b),
                ("prompt_mask", "I64", [b, len(prompt_ids)], [1] * (b * len(prompt_ids))),
                ("completion_ids", "I64", [b, width], ids),
                ("completion_mask", "I64", [b, width], masks),
            ]
        )
        leaves["stats.safetensors"] = tensor(
            [
                ("old_per_token_logps", "F32", [b, width], [-0.25 if m else 0.0 for m in masks]),
                ("ref_per_token_logps", "F32", [b, width], [-0.5 if m else 0.0 for m in masks]),
            ]
        )
        leaves["completions.json"] = canonical(
            {"schema_version": 3, "kind": "t9cpu_completions_v3", "slots": slots}
        )
        boundaries = json.loads(leaves["sampler-boundaries.json"])
        boundaries["next_commit_cursor"] = self.ns["cursor"](
            1, self.mode, b * len(prompt_ids) + sum(masks)
        )
        leaves["sampler-boundaries.json"] = canonical(boundaries)
        body = json.loads(n["raw"])
        body["files"] = {name: self.ns["FR"](raw) for name, raw in leaves.items()}
        self.nodes["R1"] = self.ns["node"]("rollout_core", body, leaves)
        require(len(task_rows) == b, "original_slot_count")
        return self.nodes["R1"]

    def install_prepared(self, update, snapshot_raw, expectation_raw):
        require(
            type(snapshot_raw) is bytes and type(expectation_raw) is bytes,
            "owned_core_serialization",
        )
        # These bytes must come from the separately authorized accepted constructor/capture.
        snapshot = json.loads(snapshot_raw)
        expectation = json.loads(expectation_raw)
        require(snapshot["batch_sha256"] == expectation["batch_sha256"], "batch_binding")
        self.graph.prepared(update)
        n = self.nodes[f"P{update}"]
        body = json.loads(n["raw"])
        leaves = {"g4-snapshot.json": snapshot_raw, "g4-expectation.json": expectation_raw}
        body.update(
            g4_snapshot=self.ns["FR"](snapshot_raw),
            g4_expectation=self.ns["FR"](expectation_raw),
            batch_sha256=snapshot["batch_sha256"],
        )
        self.nodes[f"P{update}"] = self.ns["node"]("prepared_update", body, leaves)
        return self.nodes[f"P{update}"]

    def install_intent(self, update, actual_vector_raw):
        require(type(actual_vector_raw) is bytes and actual_vector_raw, "actual_sealer_bytes")
        self.actual_vectors[update] = actual_vector_raw
        declared = (
            forged_declared_vector(actual_vector_raw)
            if self.base_id == "ZERO3_FORGED_DECLARED_VECTOR1" and update == 1
            else actual_vector_raw
        )
        body = {
            "schema_version": 2,
            "kind": "step_intent",
            "run_id": self.ns["run"],
            "update_id": f"{self.ns['run']}.u{update}",
            "parent_checkpoint": self.nodes[f"C{update - 1}"]["ref"],
            "prepared_update": self.nodes[f"P{update}"]["ref"],
            "reward_vector": self.ns["FR"](declared),
            "logical_next_step": update,
        }
        self.nodes[f"I{update}"] = self.ns["node"](
            "step_intent", body, {"reward-vector.json": declared}
        )
        return self.nodes[f"I{update}"]

    def post_and_commit(self, update):
        self.graph.post(update)
        checkpoint = self.nodes[f"C{update}"]
        boundary = json.loads(self.nodes[f"R{update}"]["leaves"]["sampler-boundaries.json"])
        wanted_cursor = boundary["next_commit_cursor"]
        leaves = checkpoint["leaves"].copy()
        leaves["cursor.json"] = canonical(wanted_cursor)
        body = json.loads(checkpoint["raw"])
        body["files"] = {name: self.ns["FR"](raw) for name, raw in leaves.items()}
        self.nodes[f"C{update}"] = self.ns["node"]("checkpoint", body, leaves)
        self.graph.commit(update)
        return self.nodes[f"C{update}"], self.nodes[f"M{update}"]
