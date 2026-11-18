"""Independent installed-cache audit on existing excluded public software tasks."""

import hashlib
import json
import sqlite3
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from cmt_rl.judge_cache import JudgeCache
from cmt_rl.judge_cache_contracts import ParentBinding, RetryPolicy
from cmt_rl.judge_contracts import (
    FrozenJudgeSpec,
    OriginalSlotInput,
    OriginalSlotSnapshot,
    SlotIdentity,
    freeze_json,
    sha256,
)
from cmt_rl.judge_store import JudgeStore
from cmt_rl.judge_transport import MockReply, ScriptedMockTransport
from cmt_rl.public_tasks import load_public_tasks
from cmt_verifier import CompletionInput
from cmt_verifier.format_contracts import FormatRequest


class Clock:
    def __init__(self):
        self.wall = 1_800_000_000_000_000_000
        self.mono = 1_000_000_000

    def time_ns(self):
        return self.wall

    def monotonic_ns(self):
        return self.mono

    def advance(self, value):
        self.wall += value
        self.mono += value


def main():
    assert Path(sys.prefix).name == ".venv-t8a2-g2-core"
    tasks = load_public_tasks(
        Path("artifacts/t6b/software-wheel-reviewed"),
        expected_content_sha256="04a08d2050c04cf787df51a0a2d437efe2ae92a4de0c99489d07a412deb0f69b",
        partition="ml_development",
        role="model_selection",
        expected_purpose="software_validation",
    )
    task = next(value for value in tasks if value.answer_contract.kind == "series")
    spec = FrozenJudgeSpec.from_options(
        options={"temperature": 0},
        parameters={"stream": False},
        transport_kind="mock",
        defaults_resolved=True,
        endpoint="mock://pm-g2/judge",
        model_name="pm-model",
        model_digest="a" * 64,
        quantization="mock",
        runtime_name="pm-runtime",
        runtime_version="1",
        runtime_artifact_digest="b" * 64,
        native_template_version="pm-v1",
        native_template_utf8=b"mock",
        native_template_digest=sha256(b"mock"),
    )

    def original(index, coefficient="17", maximum_raw=False):
        identity = SlotIdentity(
            update_id="u",
            slot_id=f"s{index}",
            slot_index=index,
            policy_snapshot_sha256="c" * 64,
            batch_sha256="d" * 64,
            request_id=f"r{index}",
            problem_id=task.example_id,
            group_id=f"g{index}",
            sample_id=f"n{index}",
        )
        request = FormatRequest(
            request_id=identity.request_id,
            problem_id=identity.problem_id,
            group_id=identity.group_id,
            sample_id=identity.sample_id,
            answer_contract=task.answer_contract,
        )
        final = (
            b'<final>{"kind":"series","coefficients":["'
            + coefficient.encode()
            + b'","1/2","0"]}</final>'
        )
        prefix = b"x" * (32768 - len(final)) if maximum_raw else f"prefix-{index}".encode()
        value = OriginalSlotInput(
            identity=identity,
            task=task,
            format_request=request,
            completion=CompletionInput(raw=prefix + final),
        )
        return value, OriginalSlotSnapshot.capture(value)

    def parent(cache, lineage="pm"):
        return cache.register_parent(
            ParentBinding(
                lineage_id=lineage,
                parent_checkpoint_sha256=sha256(b"cp"),
                expected_next_step=1,
                policy_snapshot_sha256="c" * 64,
                batch_snapshot_sha256="d" * 64,
                execution_config_sha256=sha256(b"cfg"),
            ),
            RetryPolicy(),
            10,
        )

    with TemporaryDirectory() as temp:
        path = Path(temp) / "cache.sqlite"
        clock = Clock()
        store = JudgeStore.create(path, clock=clock)
        cache = JudgeCache(store)
        owner = parent(cache)
        a, sa = original(0)
        zero = ScriptedMockTransport((MockReply(raw_response=b'{"score":0}'),))
        r = cache.resolve(a, sa, spec, owner, mode="execute", transport=zero)
        assert r.state == "ready" and r.score_ticks == 0 and r.trainer_float() == 0.0
        b, sb = original(1)
        empty = ScriptedMockTransport(())
        second = cache.resolve(b, sb, spec, owner, mode="execute", transport=empty)
        assert second.state == "ready" and second.score_ticks == 0 and second.source == "cache"
        assert not empty.calls and store.execute("SELECT count(*) FROM charges").fetchone()[0] == 1
        changed = store.connection.total_changes
        assert (
            cache.resolve(b, sb, spec, owner, mode="cache_only", transport=empty).score_ticks == 0
        )
        assert store.connection.total_changes == changed and not empty.calls
        missing = Path(temp) / "missing.sqlite"
        miss, sm = original(2, "18")
        assert (
            JudgeCache.lookup_path(missing, miss, sm, spec).state == "unavailable"
            and not missing.exists()
        )
        unknown = ScriptedMockTransport(
            (
                MockReply(
                    state="unavailable",
                    reason="unknown_execution",
                    raw_response=b"",
                    execution="uncertain",
                ),
            )
        )
        assert (
            cache.resolve(miss, sm, spec, owner, mode="execute", transport=unknown).state
            == "unavailable"
        )
        count = store.execute("SELECT count(*) FROM charges").fetchone()[0]
        store.close()
        store = JudgeStore.open(path, clock=clock)
        cache = JudgeCache(store)
        assert cache.lookup(a, sa, spec).score_ticks == 0
        owner = parent(cache)
        blocked = cache.resolve(miss, sm, spec, owner, mode="execute", transport=empty)
        assert blocked.state == "unavailable" and blocked.score_ticks is None and not empty.calls
        alternative = parent(cache, "new-run")
        assert (
            cache.resolve(miss, sm, spec, alternative, mode="execute", transport=empty).state
            == "unavailable"
        )
        assert store.execute("SELECT count(*) FROM charges").fetchone()[0] == count
        large, sl = original(3, "19")
        reply = MockReply(usage_json=freeze_json({"padding": "x" * 200000}))
        result = cache.resolve(
            large, sl, spec, owner, mode="execute", transport=ScriptedMockTransport((reply,))
        )
        assert result.state == "unavailable" and result.score_ticks is None
        assert cache.lookup(large, sl, spec).state == "unavailable"
        evidence_sizes = []
        for index, length in enumerate((60000, 65536), 4):
            value, snapshot = original(index, str(20 + index))
            result = cache.resolve(
                value,
                snapshot,
                spec,
                owner,
                mode="execute",
                transport=ScriptedMockTransport((MockReply(raw_response=b"z" * length),)),
            )
            assert result.state == "unavailable" and result.score_ticks is None
            row = store.execute(
                "SELECT * FROM outcomes WHERE attempt_id="
                "(SELECT attempt_id FROM attempts ORDER BY rowid DESC LIMIT 1)"
            ).fetchone()
            evidence = cache.read_attempt(row["attempt_id"])
            decoded = json.loads(evidence.outcomes_json[0])
            assert bytes.fromhex(decoded["raw_bytes"]["hex"]) == b"z" * length
            assert bytes.fromhex(decoded["record_bytes"]["hex"]) == row["record_bytes"]
            evidence_sizes.append(length)
        maximum, smax = original(7, "29", True)
        assert len(maximum.completion.raw) == 32768
        ready = cache.resolve(
            maximum,
            smax,
            spec,
            owner,
            mode="execute",
            transport=ScriptedMockTransport((MockReply(raw_response=b'{"score":0.5}'),)),
        )
        assert ready.state == "ready" and ready.score_ticks == 2
        try:
            store.execute("UPDATE cache_successes SET score_ticks=4")
        except sqlite3.IntegrityError:
            pass
        else:
            raise AssertionError("Immutable success update was allowed")
        store.close()
        store = JudgeStore.open(path, clock=clock)
        cache = JudgeCache(store)
        assert cache.lookup(maximum, smax, spec).score_ticks == 2
        store.close()
    record = {
        "status": "passed",
        "environment": sys.prefix,
        "zero_is_ready_and_reusable": True,
        "duplicate_prefixes_share_one_charge": True,
        "cache_only_no_application_writes": True,
        "missing_cache_no_file_created": True,
        "unknown_blocks_restart_and_new_parent": True,
        "oversized_envelope_never_ready": True,
        "diagnostic_raw_and_record_exact_sizes": evidence_sizes,
        "maximum_admitted_raw_cache_replay": 32768,
        "success_update_rejected": True,
        "production_rows_read": False,
        "new_physics_groups": 0,
        "model_calls": 0,
        "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    Path("results/reviews/t8a2_g2_pm_audit.json").write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()
