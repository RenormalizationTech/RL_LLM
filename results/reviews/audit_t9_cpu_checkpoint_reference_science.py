"""Independent static packet/hash reconstruction; stdlib only, no product/preparer imports."""
from pathlib import Path
import hashlib
import json
import math
import struct

ROOT=Path(__file__).resolve().parents[2]
def C(v):return json.dumps(v,sort_keys=True,separators=(',',':'),ensure_ascii=True,allow_nan=False).encode()
def S(b):return hashlib.sha256(b).hexdigest()
def load(p):return json.loads((ROOT/p).read_bytes())
def R(b):return {'bytes':len(b),'sha256':S(b)}
def semantic(raw):
    hlen=struct.unpack('<Q',raw[:8])[0];h=json.loads(raw[8:8+hlen]);data=raw[8+hlen:];parts=[];end=0
    for name,t in sorted(h.items(),key=lambda x:x[1]['data_offsets']):
        a,b=t['data_offsets'];assert a==end and b-a==4*math.prod(t['shape']) and t['dtype']=='F32';end=b
        assert all(math.isfinite(x[0]) for x in struct.iter_unpack('<f',data[a:b]))
    assert end==len(data)
    for name,t in sorted(h.items()):
        a,b=t['data_offsets'];parts.append(dict(name=name,dtype=t['dtype'],shape=t['shape'],data_sha256=S(data[a:b])))
    return S(b't9cpu-tensor-semantic-v1\0'+C(parts))

def main():
    d=load('results/reviews/t9_cpu_s1d_checkpoint_design.json');ref=load('results/reviews/t9_cpu_checkpoint_reference.json')
    for pins in (d['inputs_sha256'],ref['input_sha256']):
        for p,h in pins.items(): assert S((ROOT/p).read_bytes())==h,p
    assert S((ROOT/'results/reviews/prepare_t9_cpu_checkpoint_reference.py').read_bytes())==ref['generator_sha256']
    accepted=load('results/reviews/t9_cpu_s1c_acceptance.json');assert not accepted['blockers']
    for p,h in accepted['source_and_test_sha256'].items():assert S((ROOT/p).read_bytes())==h,p
    config=(ROOT/'artifacts/t9-cpu-recovery/config-reference-v1/config-0.json').read_bytes()
    native=ROOT/'artifacts/t9-cpu-recovery/native-layouts-v1'
    native_report=json.loads((native/'report.json').read_bytes());records={v['file']:v for v in native_report['tensor_files']}
    base_raw=(native/'probe-base.safetensors').read_bytes();base=semantic(base_raw)
    assert base=='38a022759a30f7f3ce76ebf42b833763e3ffe13ff5a771859f1fe54d3386f6ea'
    result=[]
    for v in ref['vectors']:
        step=v['logical_step'];assert type(step)is int and step in (0,3)
        directory=ROOT/v['root'];files={'config.json':config,'base.safetensors':base_raw}
        for kind,ext in [('adapter','safetensors'),('optimizer','safetensors'),('optimizer','json'),('scheduler','json'),('rng','json'),('cursor','json')]:
            files[kind+'.'+ext]=(native/f'probe-{kind}-step{step}.{ext}').read_bytes()
        assert set(p.name for p in directory.iterdir())==set(files)|{'checkpoint.json'}
        for name,raw in files.items():assert (directory/name).read_bytes()==raw and R(raw)==v['file_refs'][name]
        adapter=semantic(files['adapter.safetensors'])
        assert adapter==records[f'probe-adapter-step{step}.safetensors']['semantic_sha256']
        body={'config_sha256':S(config),'base_tensor_sha256':base,'adapter_tensor_sha256':adapter}
        policy=S(b't9cpu-policy-state-v1\0'+C(body));assert body==v['expected_policy_body'] and policy==v['expected_policy_sha256']
        producer=None if not step else {'prepared_update':{'bytes':2,'sha256':'1'*64,'object_id':'2'*64},'step_intent':{'bytes':2,'sha256':'3'*64,'object_id':'4'*64},'reward_vector_sha256':'5'*64}
        expected={'schema_version':2,'kind':'checkpoint','run_id':'cpu-leaf-software','logical_step':step,'policy_snapshot_sha256':policy,'frozen_base_tensor_sha256':base,'reference_tensor_sha256':base,'files':{n:R(b) for n,b in files.items()},'produced_by':producer}
        raw=(directory/'checkpoint.json').read_bytes();assert raw==C(expected)
        assert dict(**R(raw),object_id=S(b'rl-llm/t9cpu/checkpoint/v2\0'+raw))==v['expected_manifest_ref']
        assert v['expected_cursor_ref']==R(files['cursor.json'])
        cursor=json.loads(files['cursor.json']);assert cursor['next_update_index']==cursor['optimizer_steps']==cursor['scheduler_steps']==step
        rng=json.loads(files['rng.json']);assert len(rng['torch_cpu']['state_u8'])==len(rng['sampler_torch_cpu']['state_u8'])==5056
        assert v['native_RNG_lengths']=={'torch_cpu':5056,'sampler_torch_cpu':5056}
        assert v['restoration_or_training_authorized']is False
        result.append({'step':step,'manifest_ref':v['expected_manifest_ref'],'policy_sha256':policy,'leaf_bytes':sum(len(b)for b in files.values()),'leaves':8,'producer_refs_resolved':step==0})
    assert [v['step']for v in result]==[0,3]
    assert result[0]['policy_sha256']!=result[1]['policy_sha256']
    return {'status':'passed','packets':result,'fixed_base_semantic_sha256':base,'untrusted_graph_authority':False,'native_imports':False,'product_or_preparer_imports':False}
if __name__=='__main__':print(json.dumps(main(),indent=2,sort_keys=True))
