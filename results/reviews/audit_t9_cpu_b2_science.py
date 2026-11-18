"""Independent static B2 reference/packet audit. No product/native/core helpers to build goldens."""
import copy
import dataclasses
import hashlib
import importlib.abc
import json
from pathlib import Path
import struct
import sys
from unittest.mock import patch
ROOT=Path.cwd()
class Block(importlib.abc.MetaPathFinder):
    def find_spec(self,name,path=None,target=None):
        if name.split('.')[0] in {'torch','numpy','transformers','trl','peft','datasets','safetensors','tokenizers','cmt_rl','cmt_verifier'}:raise RuntimeError('forbidden import:'+name)
sys.meta_path.insert(0,Block())
from tools.t9_cpu_recovery import state_bytes_2048 as s, checkpoint_bytes_2048 as cp
from tools.t9_cpu_recovery.profile_2048 import FrozenProfile2048
from tools.t9_cpu_recovery.contracts import ContractError
S=lambda raw:hashlib.sha256(raw).hexdigest()
R=lambda raw:dict(bytes=len(raw),sha256=S(raw))
C=lambda v:json.dumps(v,sort_keys=True,separators=(',',':'),ensure_ascii=True,allow_nan=False).encode()
hp=ROOT/'artifacts/t9-cpu-recovery/b2-implementation/handoff.json';h=json.loads(hp.read_bytes());pinchecks={}
for field in ['source_sha256','source_snapshot_sha256','input_sha256','evidence_sha256']:
    bad=[name for name,d in h[field].items() if S((ROOT/name).read_bytes())!=d];assert not bad,(field,bad);pinchecks[field]={'count':len(h[field]),'mismatches':bad}
base=ROOT/'artifacts/t9-cpu-recovery/b2-independent-state-reference-v1';manifest=json.loads((base/'manifest.json').read_bytes());b1=json.loads((ROOT/'results/reviews/t9_cpu_b1_independent_profile_reference_v1.json').read_bytes());C0=ROOT/'artifacts/t9-cpu-recovery/native-layouts-v1';c0=json.loads((C0/'report.json').read_bytes());worker_evidence=json.loads((ROOT/'artifacts/t9-cpu-recovery/b2-implementation/independent-reference-evidence.json').read_bytes())

def profile(v):return FrozenProfile2048(v['protocol'],v['mode'],v['K'],tuple(sorted(v['source_sha256'].items())),tuple(sorted(v['runtime_sha256'].items())))
def state(v):
    fields=dict(v);fields['profile_context']=profile(fields['profile_context']);fields['expected_cursor']=C(fields['expected_cursor']);return s.FrozenState2048(**fields)
def tensor_semantic(raw):
    n=struct.unpack('<Q',raw[:8])[0];header=json.loads(raw[8:8+n]);data=raw[8+n:];records=[]
    for name,item in sorted(header.items()):
        a,b=item['data_offsets'];records.append(dict(name=name,dtype=item['dtype'],shape=item['shape'],data_sha256=S(data[a:b])))
    return S(b't9cpu-tensor-semantic-v1\0'+C(records))

states=[];packets=[];owned_packets=[]
for case in manifest['cases']:
    body=json.loads((base/case['context']['path']).read_bytes());ctx=state(body);assert s.state_context_record(ctx)==body and s.state_context_sha256(ctx)==case['context_sha256']
    for kind,raw in [('cursor',(base/case['expected_cursor']['path']).read_bytes()),('rng',(base/case['rng']['path']).read_bytes()),('optimizer',(C0/f"probe-optimizer-step{case['logical_step']}.json").read_bytes()),('scheduler',(C0/f"probe-scheduler-step{case['logical_step']}.json").read_bytes())]:
        result=s.validate_state_bytes2048(raw,R(raw),kind,ctx)
        assert result.context_sha256==case['context_sha256'] and result.profile_context_sha256==case['profile_context_sha256'] and result.raw==result.canonical_bytes==raw
        assert result.runtime_compatibility_unassessed is result.graph_verification_unassessed is True
        assert result.restore_authorized is result.training_authorized is result.G4_proof_verified is False
    states.append(dict(case=case['case_id'],context_sha256=case['context_sha256']))
    if case['phase']!='stable':
        try:cp.FrozenCheckpoint2048('t9cpu-checkpoint-context2048-v1',(1,'1'*64,'2'*64),'pure-software2048',case['logical_step'],ctx.profile_context,ctx)
        except ContractError:continue
        raise AssertionError('reserved context admitted as checkpoint')
    step=case['logical_step'];config=next(p for p in b1['expected_profiles'] if p['mode']==case['mode'] and p['K']==case['K'])['dummy-config'];configraw=(ROOT/config['path']).read_bytes();assert R(configraw)=={k:config[k] for k in ['bytes','sha256']}
    leaves={'config.json':configraw,'base.safetensors':(C0/'probe-base.safetensors').read_bytes(),'adapter.safetensors':(C0/f'probe-adapter-step{step}.safetensors').read_bytes(),'optimizer.safetensors':(C0/f'probe-optimizer-step{step}.safetensors').read_bytes(),'optimizer.json':(C0/f'probe-optimizer-step{step}.json').read_bytes(),'scheduler.json':(C0/f'probe-scheduler-step{step}.json').read_bytes(),'rng.json':(base/case['rng']['path']).read_bytes(),'cursor.json':ctx.expected_cursor}
    base_sha=tensor_semantic(leaves['base.safetensors']);adapter_sha=tensor_semantic(leaves['adapter.safetensors']);assert base_sha=='38a022759a30f7f3ce76ebf42b833763e3ffe13ff5a771859f1fe54d3386f6ea'
    policy=S(b't9cpu-policy-state-v1\0'+C(dict(config_sha256=S(configraw),base_tensor_sha256=base_sha,adapter_tensor_sha256=adapter_sha)))
    obj=dict(schema_version=2,kind='checkpoint',run_id='pure-software2048',logical_step=step,policy_snapshot_sha256=policy,frozen_base_tensor_sha256=base_sha,reference_tensor_sha256=base_sha,files={k:R(v) for k,v in leaves.items()},produced_by=None if step==0 else dict(prepared_update=dict(bytes=1,sha256='1'*64,object_id='2'*64),step_intent=dict(bytes=1,sha256='3'*64,object_id='4'*64),reward_vector_sha256='5'*64))
    raw=C(obj);objid=S(b'rl-llm/t9cpu/checkpoint/v2\0'+raw);cctx=cp.FrozenCheckpoint2048('t9cpu-checkpoint-context2048-v1',(len(raw),S(raw),objid),'pure-software2048',step,ctx.profile_context,ctx)
    result=cp.validate_checkpoint_bytes2048(raw,leaves,cctx)
    claim=next(p for p in worker_evidence['checkpoints'] if p['case_id']==case['case_id'])
    assert result.manifest_sha256==claim['manifest_sha256']==S(raw) and result.object_id==claim['object_id']==objid and result.policy_snapshot_sha256==claim['policy_snapshot_sha256']==policy
    assert result.state_context_sha256==case['context_sha256']
    assert result.restore_authorized is result.training_authorized is result.G4_proof_verified is False and result.runtime_compatibility_unassessed is result.graph_verification_unassessed is True
    owned_packets.append((raw,leaves,cctx));packets.append(dict(case=case['case_id'],manifest_sha256=S(raw),object_id=objid,policy_sha256=policy))
assert len(states)==28 and len(packets)==16
negatives=[]
for negative in manifest['negatives']:
    raw=(base/negative['body']['path']).read_bytes();body=json.loads(raw)
    try:
        if negative['target']=='state_context':state(body)
        elif negative['target']=='rng':s.validate_state_bytes2048(raw,R(raw),'rng',owned_packets[0][2].state_context)
        else:
            configctx=profile(body['config_profile_context']);statectx=state(body['state_context'])
            cp.FrozenCheckpoint2048('t9cpu-checkpoint-context2048-v1',(1,'1'*64,'2'*64),'pure-software2048',0,configctx,statectx)
    except (ContractError,TypeError) as e:negatives.append(dict(case=negative['case_id'],reason=str(e)));continue
    raise AssertionError('negative admitted:'+negative['case_id'])
assert len(negatives)==13
# All8 hash-first independent probes; first leaf intentionally malformed but bound.
raw,leaves,context=owned_packets[0];guarded=[]
for name in sorted(leaves):
    bad=dict(leaves);bad['config.json']=b'not config';obj=json.loads(raw);obj['files']['config.json']=R(bad['config.json']);bad[name]+=b'changed';newraw=C(obj);ref=(len(newraw),S(newraw),S(b'rl-llm/t9cpu/checkpoint/v2\0'+newraw));newctx=dataclasses.replace(context,expected_manifest_ref=ref)
    with patch.object(cp,'validate_config_bytes2048',side_effect=AssertionError('actual config decoded')),patch.object(cp,'validate_safetensors_bytes',side_effect=AssertionError('actual tensor decoded')),patch.object(cp,'validate_state_bytes2048',side_effect=AssertionError('actual state decoded')):
        try:cp.validate_checkpoint_bytes2048(newraw,bad,newctx)
        except ContractError as e:assert str(e)=='Checkpoint2048 leaf identity';guarded.append(name)
        else:raise AssertionError('bad leaf admitted')
assert len(guarded)==8
assert not any(n.split('.')[0] in {'torch','numpy','transformers','trl','peft','cmt_rl','cmt_verifier'} for n in sys.modules)
report=dict(status='passed',handoff_sha256=S(hp.read_bytes()),pin_checks=pinchecks,contexts=states,independently_rebuilt_static_packets=packets,negatives=negatives,all8_hash_first=guarded,native_or_core_imports=False,restore_or_trajectory_claim=False)
out=ROOT/'artifacts/t9-cpu-recovery/b2-implementation/science-independent-source-probes.json'
with out.open('x') as f:json.dump(report,f,indent=2,sort_keys=True);f.write('\n')
print(json.dumps(dict(status='passed',contexts=len(states),packets=len(packets),negatives=len(negatives),hash_first_leaves=len(guarded),pins=pinchecks),sort_keys=True))
