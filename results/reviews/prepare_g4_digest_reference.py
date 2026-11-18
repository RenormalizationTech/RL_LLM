"""Independent whitelisted batch-digest fixture from one existing excluded public task."""
import base64
import hashlib
import json
from pathlib import Path
from cmt_rl.public_tasks import load_public_tasks
from cmt_rl.judge_contracts import OriginalSlotInput, OriginalSlotSnapshot, SlotIdentity
from cmt_verifier import CompletionInput
from cmt_verifier.format_contracts import FormatRequest

def canonical(value):
    return json.dumps(value,sort_keys=True,separators=(',',':'),ensure_ascii=False,allow_nan=False).encode('utf-8',errors='strict')

def main():
    design_path=Path('artifacts/t8a2/g4/design.json');design=json.loads(design_path.read_text())
    protocol=design['batch_digest_protocol'];assert protocol['version']=='reward-batch-input-v1'
    domain=bytes.fromhex(protocol['hash_domain_hex']);assert domain==b'reward-batch-input-v1\0'
    tasks=load_public_tasks(Path('artifacts/t6b/software-wheel-reviewed'),expected_content_sha256='04a08d2050c04cf787df51a0a2d437efe2ae92a4de0c99489d07a412deb0f69b',partition='ml_development',role='model_selection',expected_purpose='software_validation')
    task=next(t for t in tasks if t.answer_contract.kind=='series')
    entries=[];raws=[];requests=[]
    for i in range(2):
        identity={'schema_version':1,'update_id':'pm-g4-vector','slot_id':f'slot-{i}','slot_index':i,'policy_snapshot_sha256':'c'*64,'request_id':f'request-{i}','problem_id':task.example_id,'group_id':'runtime-group-0','sample_id':f'sample-{i}'}
        req=FormatRequest(request_id=identity['request_id'],problem_id=identity['problem_id'],group_id=identity['group_id'],sample_id=identity['sample_id'],answer_contract=task.answer_contract)
        raw=('prefix-π-'+str(i)).encode()+b'<final>{"kind":"series","coefficients":["17","1/2","0"]}</final>'
        entries.append({'identity_without_batch':identity,'task_json_utf8':canonical(task.model_dump(mode='json')).decode(),'format_request_json_utf8':canonical(req.model_dump(mode='json')).decode(),'raw_length':len(raw),'raw_sha256':hashlib.sha256(raw).hexdigest(),'truncated':False})
        raws.append(raw);requests.append(req)
    payload={'schema_version':1,'slots':entries};encoded=canonical(payload);digest=hashlib.sha256(domain+encoded).hexdigest()
    assert set(payload)==set(protocol['top_level_exact_keys'])
    for entry in entries:
        assert set(entry)==set(protocol['entry_exact_keys'])
        assert set(entry['identity_without_batch'])==set(protocol['identity_without_batch_exact_keys'])
        assert 'batch_sha256' not in canonical(entry['identity_without_batch']).decode()
    expected=[]
    for entry,raw,req in zip(entries,raws,requests,strict=True):
        original=OriginalSlotInput(identity=SlotIdentity(**entry['identity_without_batch'],batch_sha256=digest),task=task,format_request=req,completion=CompletionInput(raw=raw))
        expected.append(json.loads(OriginalSlotSnapshot.capture(original).model_dump_json()))
    reverse=canonical({'schema_version':1,'slots':list(reversed(entries))});assert reverse!=encoded
    report={'schema_version':1,'status':'independent reference fixture prepared before G4 implementation','design_sha256':hashlib.sha256(design_path.read_bytes()).hexdigest(),'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'domain_hex':domain.hex(),'payload':payload,'canonical_payload_utf8':encoded.decode(),'canonical_payload_sha256':hashlib.sha256(encoded).hexdigest(),'batch_sha256':digest,'reversed_order_batch_sha256':hashlib.sha256(domain+reverse).hexdigest(),'raw_base64':[base64.b64encode(raw).decode() for raw in raws],'expected_packets_created_AFTER_batch_digest':expected,'scope':'Exactly one previously excluded public software input;2synthetic raw completions, G2/K1. No new Hamiltonian/operator groups, private references, format worker, judge/cache/model/SQLite/GPU calls. Full G4 snapshot implementation not yet accepted.'}
    out=Path('results/reviews/g4_batch_digest_reference.json')
    with out.open('x') as f:json.dump(report,f,indent=2,ensure_ascii=False);f.write('\n')
    print(json.dumps({'batch_sha256':digest,'payload_bytes':len(encoded),'reversed_order_batch_sha256':report['reversed_order_batch_sha256'],'status':'prepared independently'}))
if __name__=='__main__':main()
