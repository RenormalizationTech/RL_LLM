"""Independent installed-wheel fresh-observation audit; excluded public inputs only."""
import hashlib
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from cmt_rl.judge_contracts import FrozenJudgeSpec, OriginalSlotInput, OriginalSlotSnapshot, SlotIdentity, sha256
from cmt_rl.judge_observation_contracts import ObservationInput, ObservationPlan, ScheduledObservation, CacheOnlyOperation
from cmt_rl.judge_observation_store import ObservationStore
from cmt_rl.judge_observations import Observations
from cmt_rl.judge_request import prepare_judge_request
from cmt_rl.judge_transport import MockReply, ScriptedMockTransport
from cmt_rl.public_tasks import load_public_tasks
from cmt_verifier import CompletionInput
from cmt_verifier.format_contracts import FormatRequest

class Clock:
    def __init__(self):self.wall=1_800_000_000_000_000_000;self.mono=1_000_000_000
    def time_ns(self):return self.wall
    def monotonic_ns(self):return self.mono
    def advance(self,n):self.wall+=n;self.mono+=n

def main():
    assert Path(sys.prefix).name=='.venv-t8a2-g3-core'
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

    checks=[]
    def enroll(service,key,n=3,index=0,maximum_raw=False):
        o,e=original(index,maximum_raw=maximum_raw)
        request=prepare_judge_request(o,e,spec)
        definition=ObservationPlan(plan_key=key,schedule=tuple(ScheduledObservation(case_id='pm',replicate_index=i,request_fingerprint=request.fingerprint,order=i) for i in range(n)),max_submissions=n)
        return service.register_plan(definition,tuple(ObservationInput(original=o,expected=e,spec=spec) for _ in range(n))),o,e
    def resolve(service,plan,o,e,mock,i=0,mode='execute'):
        return service.resolve(plan,plan.definition.observation_id(i),o,e,mode=mode,transport=mock)
    with TemporaryDirectory() as temp:
        path=Path(temp)/'observations.db';clock=Clock();service=Observations(ObservationStore.create(path,clock=clock))
        plan,o,e=enroll(service,'fresh')
        mock=ScriptedMockTransport((MockReply(raw_response=b'{"score":0}'),MockReply(raw_response=b'bad'),MockReply(raw_response=b'{"score":0.5}')))
        result=[resolve(service,plan,o,e,mock,i) for i in range(3)]
        assert [v.score_ticks for v in result]==[0,None,2]
        assert [v.state for v in result]==['valid','unavailable','valid'] and len(mock.calls)==3
        assert len({c.attempt.observation_id for c in mock.calls})==3
        assert all(c.attempt.mode=='calibration' for c in mock.calls)
        checks.append('distinct fresh repeated requests; valid zero and malformed middle retained')
        before=service.store.connection.total_changes
        for i in range(3):
            old=resolve(service,plan,o,e,mock,i)
            assert old.provenance=='historical' and old.score_ticks==result[i].score_ticks
        assert len(mock.calls)==3 and service.store.connection.total_changes==before
        checks.append('historical replay zero calls or writes')
        readonly=Observations.open(path,global_cache_only=True)
        try:
            before=readonly.store.connection.total_changes
            assert resolve(readonly,plan,o,e,mock).score_ticks==0
            try:enroll(readonly,'forbidden')
            except CacheOnlyOperation:pass
            else:raise AssertionError('cache-only registration permitted')
            assert readonly.store.connection.total_changes==before and len(mock.calls)==3
        finally:readonly.close()
        absent=Path(temp)/'absent.db';reader=Observations.open(absent,global_cache_only=True)
        try:assert resolve(reader,plan,o,e,mock).reason=='missing'
        finally:reader.close()
        assert not absent.exists() and len(mock.calls)==3
        checks.append('global cache-only override and missing path no creation')
        longplan,lo,le=enroll(service,'max-raw',n=1,index=8,maximum_raw=True)
        assert len(lo.completion.raw)==32768
        assert resolve(service,longplan,lo,le,ScriptedMockTransport((MockReply(),))).score_ticks==4
        checks.append('maximum admitted original raw32768')
        for rawsize in (60000,65536):
            lp,lv,ls=enroll(service,f'raw-{rawsize}',n=1,index=rawsize)
            raw=b'x'*rawsize
            got=resolve(service,lp,lv,ls,ScriptedMockTransport((MockReply(raw_response=raw),)))
            assert got.state=='unavailable' and got.score_ticks is None
            evidence=service.read_observation(lp.plan_digest,lp.definition.observation_id(0))
            row=json.loads(evidence.deliveries_json[0])
            assert bytes.fromhex(row['raw_bytes']['hex'])==raw and row['raw_sha']==sha256(raw)
        checks.append('exact60000/65536 byte unavailable raw evidence retained')
        capped,co,ce=enroll(service,'known-length',n=2,index=50000)
        capped_mock=ScriptedMockTransport((MockReply(raw_response=b'{"score":1}',finish_reason='length',truncated=True),MockReply(raw_response=b'{"score":0}')))
        first=resolve(service,capped,co,ce,capped_mock)
        assert first.state=='unavailable' and first.score_ticks is None
        assert not service.status(capped.plan_digest).stopped
        assert resolve(service,capped,co,ce,capped_mock,1).score_ticks==0 and len(capped_mock.calls)==2
        service.close()
        service=Observations(ObservationStore.open(path,clock=clock))
        assert resolve(service,capped,co,ce,capped_mock).provenance=='historical' and len(capped_mock.calls)==2
        service.close()
        checks.append('completed output-cap response unavailable without plan halt or score salvage; reopen no resend')
        # Durable intent is never reconstructed as a fresh send after restart.
        path2=Path(temp)/'unknown.db';clock2=Clock();uncertain=Observations(ObservationStore.create(path2,clock=clock2))
        up,uo,ue=enroll(uncertain,'unknown',n=2,index=9)
        packet=uncertain._load(up,up.definition.observation_id(0),uo,ue)
        permit=uncertain._reserve(packet,uncertain.store.deadline())
        assert permit.context.attempt_number==1
        uncertain.close();clock2.advance(70_000_000_000)
        resumed=Observations(ObservationStore.open(path2,clock=clock2))
        resumed.recover(up);empty=ScriptedMockTransport(())
        old=resolve(resumed,up,uo,ue,empty)
        assert old.state=='unavailable' and old.score_ticks is None
        assert resolve(resumed,up,uo,ue,empty,1).reason=='plan_stopped' and not empty.calls
        status=resumed.status(up.plan_digest)
        assert status.charged==1 and status.stopped
        resumed.close();checks.append('unknown durable intent restart stops plan without replacement')
        # Before any attempt, a detected wall-clock jump must durably stop the plan.
        path3=Path(temp)/'clock.db';clock3=Clock();halt=Observations(ObservationStore.create(path3,clock=clock3))
        hp,ho,he=enroll(halt,'clock',n=1,index=10);clock3.wall+=3_000_000_000
        assert resolve(halt,hp,ho,he,empty).reason=='plan_stopped'
        assert halt.status(hp.plan_digest).charged==0
        assert halt.store.execute('SELECT count(*) FROM observation_attempts').fetchone()[0]==0
        halt.close();halt=Observations(ObservationStore.open(path3,clock=Clock()))
        assert resolve(halt,hp,ho,he,empty).reason=='plan_stopped' and not empty.calls
        halt.close();checks.append('pre-attempt clock stop persists with zero attempts/charges/calls')
    report={'status':'passed','checks':checks,'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'scope':'Independent installed-wheel CPU mocks on existing excluded public software tasks only. No real judge, production rows, new groups or GPU.'}
    with Path('results/reviews/t8a2_g3_pm_audit.json').open('x') as f:json.dump(report,f,indent=2);f.write('\n')
    print(json.dumps(report),flush=True)
if __name__=='__main__':main()
