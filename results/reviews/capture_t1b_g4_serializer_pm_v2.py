"""Four accepted pure snapshot constructors; no reward execution or storage."""
import hashlib
import json
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
APPROVAL=ROOT/'results/reviews/t9_cpu_t1b_g4_serializer_approval_v2.json'
H=lambda b:hashlib.sha256(b).hexdigest()
F=lambda b:{'bytes':len(b),'sha256':H(b)}

def trap(event,args):
    if event in ('subprocess.Popen','sqlite3.connect','socket.__new__','socket.connect'):
        raise AssertionError('execution forbidden in snapshot serializer capture')

def main():
    assert sys.dont_write_bytecode and Path(sys.prefix).name=='.venv-judge-fixture-s1-core'
    approval=json.loads(APPROVAL.read_bytes())
    assert H(Path(__file__).read_bytes())==approval['script_sha256']
    for name,digest in approval['fixed_inputs_sha256'].items():assert H((ROOT/name).read_bytes())==digest
    handoff=json.loads((ROOT/approval['core_handoff']).read_bytes());pins=handoff['all_packaged_source_sha256'];assert len(pins)==58
    site=Path(sys.prefix)/'lib/python3.13/site-packages'
    def verify():
        for name,digest in pins.items():assert H((site/Path(name).relative_to('src')).read_bytes())==digest
    verify();sys.addaudithook(trap)
    from cmt_rl.reward_ledger_contracts import (UpdateHeader,UpdateLimits,IdentityWithoutBatch,
        BatchPrimitive,build_snapshot,SnapshotExpectation,model_bytes)
    from cmt_rl.public_tasks import PublicTask
    from cmt_verifier.format_contracts import FormatRequest
    reference=ROOT/approval['reference_root'];out=ROOT/approval['output_prefix'];out.mkdir(parents=True,exist_ok=False)
    results=[];calls=0
    for label in ('sampled-K1','sampled-K2','scripted-K1','scripted-K2'):
        p=reference/label;dest=out/label;dest.mkdir()
        header=UpdateHeader.model_validate_json((p/'header-model-bytes.json').read_bytes())
        primitives=[]
        for row in json.loads((p/'primitives-input.json').read_bytes()):
            primitives.append(BatchPrimitive(identity_without_batch=IdentityWithoutBatch.model_validate(row['identity_without_batch']),
                task=PublicTask.model_validate_json(json.dumps(row['task'])),format_request=FormatRequest.from_json(json.dumps(row['format_request'])),
                raw=bytes.fromhex(row['raw_hex']),truncated=row['truncated'],dataset_leakage_group_id=row['dataset_leakage_group_id']))
        limits=UpdateLimits(max_slots=8,max_slot_raw_bytes=32769,max_snapshot_bytes=1048576)
        calls+=1;snapshot=build_snapshot(header,tuple(primitives),limits)
        actual={'header-model-bytes.json':model_bytes(header),'batch-input.json':snapshot.batch_input_json_utf8,
                'snapshot-model-bytes.json':model_bytes(snapshot),
                'expectation-model-bytes.json':model_bytes(SnapshotExpectation.from_snapshot(snapshot))}
        checks={}
        for name,raw in actual.items():
            with (dest/name).open('xb') as f:f.write(raw)
            checks[name]={'actual_ref':F(raw),'expected_ref':F((p/name).read_bytes()),'byte_exact':raw==(p/name).read_bytes()}
        results.append({'profile':label,'B':len(primitives),'checks':checks})
    verify()
    passed=all(c['byte_exact'] for r in results for c in r['checks'].values())
    report={'status':'passed' if passed else 'mismatch_preserved','build_snapshot_calls':calls,'profiles':results,
            'script_sha256':H(Path(__file__).read_bytes()),'approval_sha256':H(APPROVAL.read_bytes()),
            'accepted58_sources_before_and_after':True,'SQL_subprocess_socket_traps':True,
            'reward_format_workers_native_model_GPU_calls':0,'scope':'Serializer interoperability only, not sealed reward proof, custody or training recovery'}
    with (out/'report.json').open('x') as f:json.dump(report,f,indent=2);f.write('\n')
    print(json.dumps(report));assert passed
if __name__=='__main__':main()
