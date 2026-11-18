"""Reconstruct accepted G4 models and check readonly seals; no caller score authority."""

from __future__ import annotations

import os
import stat
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, cast

from tools.t9_cpu_recovery import controller_contracts_2048 as c
from tools.t9_cpu_recovery.contracts import canonical, file_ref, sha
from tools.t9_cpu_recovery.leaf_contracts import named_layout
from tools.t9_cpu_recovery.safetensors_bytes import validate_safetensors_bytes
from tools.t9_cpu_recovery.transaction_contracts_2048 import NodeBytes2048


class ProofProblem(Exception):
    def __init__(self, status: str, reason: str, stage: str = "proof") -> None:
        self.status, self.reason, self.stage = status, reason, stage
        super().__init__(reason)


@dataclass(frozen=True, slots=True)
class Work:
    obligation_raw: bytes
    snapshot: Any
    expectation: Any
    declared_vector: bytes | None

    def obligation(self) -> dict[str, Any]:
        v = c.decode(self.obligation_raw)
        c.validate_obligation(v)
        return v


@dataclass(frozen=True, slots=True)
class PhaseResult:
    observations_raw: bytes
    vectors: tuple[tuple[str, bytes], ...]
    status: str | None = None
    reason: str | None = None


def _node(nodes: tuple[NodeBytes2048, ...], reference: dict[str, Any]) -> NodeBytes2048:
    hits = [n for n in nodes if n.manifest_ref[2] == reference["object_id"]]
    if len(hits) != 1:
        raise ProofProblem("INTEGRITY_ERROR", "STATIC_INTEGRITY", "reconstruction")
    return hits[0]


def reconstruct(
    controller: c.ControllerInputCarrier,
    nodes: tuple[NodeBytes2048, ...],
    prepared: NodeBytes2048,
    committed: bool,
) -> Work:
    """Pure model construction after actual static inspection; builds every original slot."""
    from cmt_rl.public_tasks import PublicTask
    from cmt_rl.reward_ledger_contracts import (
        ArtifactRef,
        BatchPrimitive,
        DataProvenance,
        ExecutionMode,
        IdentityWithoutBatch,
        ParentLineage,
        RewardPolicy,
        SnapshotExpectation,
        UpdateHeader,
        UpdateLimits,
        build_snapshot,
        model_bytes,
    )
    from cmt_verifier.format_contracts import FormatRequest

    try:
        cc = controller.record()
        prep = c.decode(prepared.manifest_raw)
        core = _node(nodes, prep["rollout_core"])
        core_value = c.decode(core.manifest_raw)
        parent = _node(nodes, prep["parent_checkpoint"])
        parent_value = c.decode(parent.manifest_raw)
        pleaves, leaves = dict(parent.leaves), dict(core.leaves)
        tasks = c.decode(leaves["tasks.json"])["slots"]
        completions = c.decode(leaves["completions.json"])["slots"]
        expected_B = 4 * cc["profile_context"]["K"]
        c.check(len(tasks) == len(completions) == expected_B)
        primitives = []
        for index, (task, completion) in enumerate(zip(tasks, completions, strict=True)):
            c.check(task["slot_index"] == completion["slot_index"] == index)
            if (
                task["dataset_leakage_group_id"]
                != cc["external_leakage_claim"]["dataset_leakage_group_id"]
            ):
                raise ProofProblem("INTEGRITY_ERROR", "LEAKAGE_CLAIM_MISMATCH", "reconstruction")
            identity = {
                k: task[k]
                for k in (
                    "slot_index",
                    "update_id",
                    "slot_id",
                    "request_id",
                    "problem_id",
                    "group_id",
                    "sample_id",
                )
            }
            identity.update(
                schema_version=1, policy_snapshot_sha256=core_value["policy_snapshot_sha256"]
            )
            public = PublicTask.model_validate_json(canonical(task["public_task"]))
            c.check(
                canonical(task["public_task"]) == controller.approved_input.approved.task_json_utf8
            )
            primitives.append(
                BatchPrimitive(
                    identity_without_batch=IdentityWithoutBatch(**identity),
                    task=public,
                    format_request=FormatRequest.model_validate_json(
                        canonical(task["format_request"])
                    ),
                    raw=completion["raw_ascii"].encode("ascii"),
                    truncated=completion["truncated"],
                    dataset_leakage_group_id=task["dataset_leakage_group_id"],
                )
            )
        base = validate_safetensors_bytes(
            pleaves["base.safetensors"],
            parent_value["files"]["base.safetensors"],
            named_layout("base"),
        )
        adapter = validate_safetensors_bytes(
            pleaves["adapter.safetensors"],
            parent_value["files"]["adapter.safetensors"],
            named_layout("adapter"),
        )
        metadata = dict(
            config_sha256=core_value["config_sha256"],
            generation_mode=core_value["generation_mode"],
            harness_protocol="t9cpu-g4-reconstruction2048-v1",
            rollout_core_bytes=len(core.manifest_raw),
            rollout_core_file_sha256=sha(core.manifest_raw),
            rollout_core_object_id=core.manifest_ref[2],
            source_sha256=core_value["source_sha256"],
            tokenizer_sha256=core_value["tokenizer_sha256"],
        )
        header = UpdateHeader(
            schema_version=1,
            update_id=prep["update_id"],
            run_metadata_json=canonical(metadata),
            base_sha256=base.semantic_sha256,
            adapter_sha256=adapter.semantic_sha256,
            policy_snapshot_sha256=core_value["policy_snapshot_sha256"],
            parent=ParentLineage(
                lineage_id=cc["run_id"],
                parent_checkpoint_sha256=sha(parent.manifest_raw),
                expected_next_step=prep["logical_next_step"],
            ),
            execution=ExecutionMode(),
            group_size=4,
            group_count=cc["profile_context"]["K"],
            conditioning_json=c.decode_hex(cc["conditioning_hex"], c.MAX_CONTEXT),
            provenance=DataProvenance.from_task(primitives[0].task),
            reward_policy=RewardPolicy.from_json(
                c.decode_hex(cc["reward_policy_hex"], c.MAX_CONTEXT)
            ),
            artifact_refs=tuple(
                ArtifactRef(
                    role=cast(Literal["old_policy_stats", "rng", "sampler"], role),
                    sha256=sha(leaves[name]),
                    byte_count=len(leaves[name]),
                )
                for role, name in (
                    ("old_policy_stats", "stats.safetensors"),
                    ("rng", "rng-boundaries.json"),
                    ("sampler", "sampler-boundaries.json"),
                )
            ),
        )
        snapshot = build_snapshot(
            header,
            tuple(primitives),
            UpdateLimits(max_slot_raw_bytes=32769, max_slots=8, max_snapshot_bytes=1048576),
        )
        expectation = SnapshotExpectation.from_snapshot(snapshot)
        declared = dict(prepared.leaves)
        if (
            model_bytes(snapshot) != declared["g4-snapshot.json"]
            or model_bytes(expectation) != declared["g4-expectation.json"]
        ):
            raise ProofProblem("INTEGRITY_ERROR", "CANONICAL_MISMATCH", "reconstruction")
        intents = [
            n
            for n in nodes
            if n.kind == "step_intent"
            and c.decode(n.manifest_raw)["prepared_update"]["object_id"] == prepared.manifest_ref[2]
        ]
        if len(intents) > 1 or committed and not intents:
            raise ProofProblem("INTEGRITY_ERROR", "STATIC_INTEGRITY", "reconstruction")
        intent = intents[0] if intents else None

        def obj(n: NodeBytes2048) -> dict[str, Any]:
            return dict(zip(("bytes", "sha256", "object_id"), n.manifest_ref, strict=True))

        vector = None if intent is None else dict(intent.leaves)["reward-vector.json"]
        obligation = dict(
            kind="committed" if committed else "current_prepared",
            update_index=prep["logical_next_step"],
            update_id=prep["update_id"],
            parent_checkpoint_ref=obj(parent),
            prepared_update_ref=obj(prepared),
            rollout_core_ref=obj(core),
            snapshot_raw_ref=file_ref(declared["g4-snapshot.json"]),
            expectation_raw_ref=file_ref(declared["g4-expectation.json"]),
            step_intent_ref=None if intent is None else obj(intent),
            declared_vector_raw_ref=None if vector is None else file_ref(vector),
        )
        c.validate_obligation(obligation)
        return Work(canonical(obligation), snapshot, expectation, vector)
    except ProofProblem:
        raise
    except (ValueError, TypeError, KeyError, UnicodeError):
        raise ProofProblem("INTEGRITY_ERROR", "CANONICAL_MISMATCH", "reconstruction") from None


def _core_origins(custody: c.CustodyContext) -> None:
    """Verify newly imported core modules before calling their proof entrypoints."""
    site = Path(custody.runtime_root.absolute_path) / "lib/python3.13/site-packages"
    for name, module in tuple(sys.modules.items()):
        if name.split(".")[0] not in ("cmt_rl", "cmt_verifier") or module is None:
            continue
        origin = getattr(module, "__file__", None)
        if type(origin) is not str or not Path(origin).is_relative_to(site):
            raise ProofProblem("INTEGRITY_ERROR", "SOURCE_RUNTIME_MISMATCH")
        key = "src/" + str(Path(origin).relative_to(site))
        if key not in c.CORE58:
            raise ProofProblem("INTEGRITY_ERROR", "SOURCE_RUNTIME_MISMATCH")
        fd = os.open(origin, os.O_RDONLY | os.O_NOFOLLOW)
        try:
            info = os.fstat(fd)
            if (
                not stat.S_ISREG(info.st_mode)
                or info.st_nlink != 1
                or not 0 < info.st_size <= c.MAX_RAW
            ):
                raise ProofProblem("INTEGRITY_ERROR", "SOURCE_RUNTIME_MISMATCH")
            with os.fdopen(os.dup(fd), "rb") as stream:
                raw = stream.read(info.st_size + 1)
            after = os.fstat(fd)
            if (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns) != (
                after.st_dev,
                after.st_ino,
                len(raw),
                after.st_mtime_ns,
                after.st_ctime_ns,
            ) or sha(raw) != c.CORE58[key]:
                raise ProofProblem("INTEGRITY_ERROR", "SOURCE_RUNTIME_MISMATCH")
        finally:
            os.close(fd)


def check_phase(works: tuple[Work, ...], custody: c.CustodyContext, budget: Any) -> PhaseResult:
    """Only actual accepted read-only APIs can establish an observation; tests mock this IO."""
    from cmt_rl.judge_cache_contracts import (
        CacheDeadlineError,
        CacheIntegrityError,
        CacheStorageError,
    )
    from cmt_rl.reward_ledger import RewardLedger
    from cmt_rl.reward_ledger_contracts import (
        CacheLocation,
        CompleteRewardVector,
        PendingRewards,
        RewardDeadlineError,
        RewardIntegrityError,
        RewardStorageError,
        model_bytes,
    )

    _core_origins(custody)
    ledger = None
    observations: list[dict[str, Any]] = []
    vectors = []
    try:
        budget.tick()
        ledger = RewardLedger.open(
            Path(custody.databases[0].main.absolute_path),
            CacheLocation(
                namespace="t1b-software-cache-v1",
                path=Path(custody.databases[1].main.absolute_path),
            ),
            global_cache_only=True,
        )
        for work in works:
            budget.tick()
            obligation = work.obligation()
            status = ledger.status(work.expectation)
            budget.tick()
            if status.state == "missing":
                return PhaseResult(
                    canonical(observations),
                    (),
                    "NEEDS_G4_PREPARATION"
                    if obligation["kind"] == "current_prepared"
                    else "WAIT_PROOF",
                    "CURRENT_LEDGER_MISSING"
                    if ledger.store is None and obligation["kind"] == "current_prepared"
                    else "CURRENT_UPDATE_MISSING"
                    if obligation["kind"] == "current_prepared"
                    else "ANCESTOR_PROOF_MISSING",
                )
            original = ledger.load_original(work.expectation)
            if model_bytes(original) != model_bytes(work.snapshot):
                raise ProofProblem("INTEGRITY_ERROR", "PROOF_INTEGRITY")
            budget.tick()
            if status.state != "sealed":
                return PhaseResult(canonical(observations), (), "WAIT_PROOF", "READONLY_UNSEALED")
            actual = ledger.resume(work.expectation, transport=None)
            budget.tick()
            if type(actual) is not CompleteRewardVector:
                raise ProofProblem("INTEGRITY_ERROR", "PROOF_INTEGRITY")
            vector_raw = model_bytes(CompleteRewardVector.from_json(model_bytes(actual)))
            if work.declared_vector is not None and vector_raw != work.declared_vector:
                raise ProofProblem("INTEGRITY_ERROR", "PROOF_INTEGRITY")
            observations.append(
                dict(
                    actual_vector_raw_ref=file_ref(vector_raw),
                    obligation=obligation,
                    state="sealed_verified",
                )
            )
            vectors.append((obligation["update_id"], vector_raw))
        return PhaseResult(canonical(observations), tuple(vectors))
    except (RewardIntegrityError, CacheIntegrityError):
        raise ProofProblem("INTEGRITY_ERROR", "PROOF_INTEGRITY") from None
    except (
        PendingRewards,
        RewardStorageError,
        RewardDeadlineError,
        CacheStorageError,
        CacheDeadlineError,
        OSError,
    ):
        raise ProofProblem("WAIT_PROOF", "PROOF_UNAVAILABLE") from None
    finally:
        if ledger is not None:
            primary_error = sys.exc_info()[0]
            try:
                ledger.close()
            except (OSError, RewardStorageError):
                if primary_error is None:
                    raise ProofProblem("WAIT_PROOF", "PROOF_UNAVAILABLE") from None
