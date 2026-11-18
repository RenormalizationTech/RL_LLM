"""Independent installed-wheel full-reward barrier audit on excluded public software."""
import base64, hashlib, json, sys
from pathlib import Path
from tempfile import TemporaryDirectory
from cmt_rl import judge_backend
from cmt_rl.judge_contracts import FrozenJudgeSpec, sha256
from cmt_rl.judge_store import JudgeStore
from cmt_rl.judge_cache_contracts import RetryPolicy
from cmt_rl.judge_transport import MockReply, ScriptedMockTransport
from cmt_rl.public_tasks import PublicTask, load_public_tasks
from cmt_rl.reward_ledger import RewardLedger
from cmt_rl.reward_ledger_store import DDL
from cmt_rl.reward_ledger_contracts import (BatchPrimitive, IdentityWithoutBatch, UpdateHeader, UpdateLimits, ParentLineage, DataProvenance, RewardPolicy, CacheLocation, PendingRewards, RewardIntegrityError, SnapshotExpectation, build_snapshot)
from cmt_verifier.format_contracts import FormatRequest, FormatValidation, make_receipt, completion_digest

def canonical(value):return json.dumps(value,sort_keys=True,separators=(',',':'),ensure_ascii=False,allow_nan=False).encode()

def main():
    assert Path(sys.prefix).name=='.venv-t8a2-g4-core'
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

    limits=UpdateLimits(max_slots=256,max_slot_raw_bytes=65536,max_snapshot_bytes=67108864)
    def header(key,n):
        return UpdateHeader(update_id=key,run_metadata_json=b'{}',base_sha256='a'*64,adapter_sha256='b'*64,policy_snapshot_sha256='c'*64,parent=ParentLineage(lineage_id=key,parent_checkpoint_sha256=sha256(b'checkpoint'),expected_next_step=1),group_size=2,group_count=n//2,conditioning_json=b'{}',provenance=DataProvenance.from_task(task),reward_policy=RewardPolicy(spec=spec,retry_policy=RetryPolicy(),total_update_submissions=10,cache_namespace='pm-g4'))
    def snapshot(key,raws):
        primitives=[]
        for i,raw in enumerate(raws):
            identity=IdentityWithoutBatch(update_id=key,slot_id=f'slot-{i}',slot_index=i,policy_snapshot_sha256='c'*64,request_id=f'request-{i}',problem_id=task.example_id,group_id=f'runtime-group-{i//2}',sample_id=f'sample-{i}')
            req=FormatRequest(request_id=identity.request_id,problem_id=identity.problem_id,group_id=identity.group_id,sample_id=identity.sample_id,answer_contract=task.answer_contract)
            primitives.append(BatchPrimitive(identity_without_batch=identity,task=task,format_request=req,raw=raw,truncated=False))
        return build_snapshot(header(key,len(raws)),tuple(primitives),limits)
    def raw(value,prefix=b'prefix'):
        return prefix+b'<final>{"kind":"series","coefficients":["'+str(value).encode()+b'","1/2","0"]}</final>'
    def require(service,snap,transport=None):
        e=SnapshotExpectation.from_snapshot(snap)
        return service.require_complete_rewards(e.update_id,e.policy_snapshot_sha256,e.batch_sha256,expected_snapshot_sha256=e.snapshot_sha256,expected_parent=e.parent,transport=transport)
    checks=[]
    # Independent expected digest was computed before G4 implementation and before expected packets.
    reference=json.loads(Path('results/reviews/g4_batch_digest_reference.json').read_text())
    primitives=[]
    for entry,encoded in zip(reference['payload']['slots'],reference['raw_base64'],strict=True):
        primitives.append(BatchPrimitive(identity_without_batch=IdentityWithoutBatch.from_json(canonical(entry['identity_without_batch'])),task=PublicTask.model_validate_json(entry['task_json_utf8']),format_request=FormatRequest.from_json(entry['format_request_json_utf8']),raw=base64.b64decode(encoded),truncated=entry['truncated']))
    golden=build_snapshot(header('pm-g4-vector',2),tuple(primitives),limits)
    assert golden.batch_sha256==reference['batch_sha256']
    assert golden.batch_input_json_utf8==reference['canonical_payload_utf8'].encode()
    assert [json.loads(s.expected.model_dump_json()) for s in golden.slots]==reference['expected_packets_created_AFTER_batch_digest']
    checks.append('independent preimplementation literal digest/raw/expected-packet fixture')
    with TemporaryDirectory() as temp:
        root=Path(temp);cache_path=root/'cache.db';JudgeStore.create(cache_path).close()
        config=CacheLocation(namespace='pm-g4',path=cache_path)
        service=RewardLedger.create(root/'ledger.db',config)
        snap=snapshot('four-originals',[raw(17),b'bad JSON',raw(18),raw(19)])
        saved=judge_backend.inspect_original
        def unavailable(slot,**kwargs):
            if slot.original.identity.slot_index==2:
                o=slot.original
                return FormatValidation(receipt=make_receipt(o.format_request,o.completion,completion_digest(o.completion),'unavailable','worker_error'))
            return saved(slot,**kwargs)
        # Registration must not call any candidate format worker before full snapshot commit.
        def forbidden(*args,**kwargs):raise AssertionError('format called before original snapshot commit')
        judge_backend.inspect_original=forbidden
        try:service.register_snapshot(snap)
        finally:judge_backend.inspect_original=saved
        mock=ScriptedMockTransport((MockReply(raw_response=b'{"score":1}'),MockReply(raw_response=b'{"score":0.75}'),MockReply(raw_response=b'{"score":0.5}')))
        judge_backend.inspect_original=unavailable
        try:
            try:require(service,snap,mock)
            except PendingRewards as exc:
                assert exc.diagnostics.ready_count==3 and exc.diagnostics.total_slots==4
                assert exc.__cause__ is None and exc.__context__ is None
                assert 'ticks' not in exc.diagnostics.model_dump_json() and not hasattr(exc,'rewards')
            else:raise AssertionError('partial vector returned')
        finally:judge_backend.inspect_original=saved
        assert len(mock.calls)==2
        result=require(service,snap,mock)
        assert result.trainer_floats()==(1.,0.,.5,.75) and len(mock.calls)==3
        checks.append('complete original4slot barrier, policyzero and transient unavailable resume in exact order')
        assert require(service,snap,mock)==result and len(mock.calls)==3
        readonly=RewardLedger.open(root/'ledger.db',config,global_cache_only=True)
        before=readonly.store.connection.total_changes
        assert require(readonly,snap,mock)==result and readonly.store.connection.total_changes==before and len(mock.calls)==3
        readonly.close();checks.append('sealed repeat/read-only revalidation zero new calls or application writes')
        incomplete=snapshot('unsealed',[raw(17),raw(19)])
        service.register_snapshot(incomplete)
        readonly=RewardLedger.open(root/'ledger.db',config,global_cache_only=True)
        try:
            try:require(readonly,incomplete,mock)
            except PendingRewards:pass
            else:raise AssertionError('read-only completed unsealed snapshot from existing request hits')
            assert readonly.store.connection.total_changes==0 and len(mock.calls)==3
        finally:readonly.close()
        checks.append('unsealed read-only stays pending despite cached visible requests')
        dup=snapshot('duplicates',[raw(32,b'one'),raw(32,b'two')]);service.register_snapshot(dup)
        same=ScriptedMockTransport((MockReply(raw_response=b'{"score":0.75}'),))
        assert require(service,dup,same).trainer_floats()==(.75,.75) and len(same.calls)==1
        checks.append('duplicate visible request shares one judge send but retains both constant-group positions')
        absent=root/'absent'/'ledger.db';reader=RewardLedger.open(absent,config,global_cache_only=True)
        try:
            try:require(reader,snap,mock)
            except PendingRewards:pass
            else:raise AssertionError('absent ledger produced vector')
        finally:reader.close()
        assert not absent.parent.exists() and len(mock.calls)==3
        checks.append('absent read-only ledger creates no file or directory')
        zero_config=CacheLocation(namespace='pm-g4',path=root/'never-cache.db')
        zeros=RewardLedger.create(root/'zeros.db',zero_config)
        zero_snap=snapshot('all-policy-zero',[b'x'*32769,b'\xff'])
        zeros.register_snapshot(zero_snap)
        assert require(zeros,zero_snap).trainer_floats()==(0.,0.)
        zeros.close();assert not zero_config.path.exists()
        checks.append('all-invalid UTF8/raw32769 batch sealed without cache creation or transport')
        # Infrastructure failure must be nonnumeric pending, not raw G2 exception.
        blocked=root/'cache-directory';blocked.mkdir();badconfig=CacheLocation(namespace='pm-g4',path=blocked)
        broken=RewardLedger.open(root/'ledger.db',badconfig,global_cache_only=True)
        try:
            try:require(broken,snap,mock)
            except PendingRewards as exc:assert exc.__cause__ is None and exc.__context__ is None
            else:raise AssertionError('unopenable cache returned vector')
        finally:broken.close()
        checks.append('unopenable cache classified pending without numeric/exception payload')
        # A sealed update cannot legally lose its immutable association.
        service.store.connection.execute('DROP TRIGGER ready_slots_no_delete')
        service.store.connection.execute('DELETE FROM ready_slots WHERE update_id=? AND position=0',(snap.header.update_id,))
        service.store.connection.execute(next(q for q in DDL if q.startswith('CREATE TRIGGER ready_slots_no_delete')))
        try:require(service,snap,mock)
        except RewardIntegrityError:pass
        else:raise AssertionError('sealed missing-association corruption not rejected')
        assert len(mock.calls)==3
        service.close();checks.append('sealed missing-association corruption raises integrity with zero resend')
    report={'status':'passed','checks':checks,'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'scope':'Installed G4 CPU mocks, previously excluded public task and protocol-only completions. No production rows, new physics groups, real model/network/GPU or trainer.'}
    with Path('results/reviews/t8a2_g4_pm_audit.json').open('x') as f:json.dump(report,f,indent=2);f.write('\n')
    print(json.dumps(report),flush=True)
if __name__=='__main__':main()
