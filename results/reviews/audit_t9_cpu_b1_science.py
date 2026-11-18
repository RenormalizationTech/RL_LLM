"""Narrow frozen B1 checks using independent literal bytes; no native/core imports."""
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
        if name.split('.')[0] in {'torch','numpy','transformers','trl','peft','datasets','safetensors','tokenizers','cmt_rl','cmt_verifier'}:
            raise RuntimeError('forbidden import:'+name)
sys.meta_path.insert(0,Block())
from tools.t9_cpu_recovery import profile_2048 as p, token_bytes_2048 as t
from tools.t9_cpu_recovery.contracts import ContractError
sha=lambda raw:hashlib.sha256(raw).hexdigest()
R=lambda raw:dict(bytes=len(raw),sha256=sha(raw))
C=lambda x:json.dumps(x,sort_keys=True,separators=(',',':'),ensure_ascii=True,allow_nan=False).encode()
hpath=ROOT/'artifacts/t9-cpu-recovery/b1-implementation/handoff.json';h=json.loads(hpath.read_bytes());pins={}
for field in ['source_sha256','source_snapshot_sha256','input_sha256','evidence_sha256','runtime_source_sha256']:
    bad=[name for name,s in h[field].items() if sha((ROOT/name).read_bytes())!=s];assert not bad,(field,bad);pins[field]={'count':len(h[field]),'mismatches':bad}
profiles=json.loads((ROOT/'results/reviews/t9_cpu_b1_independent_profile_reference_v1.json').read_bytes());expected={};profile_results=[]
for row in profiles['expected_profiles']:
    mode,K=row['mode'],row['K'];profile=(ROOT/row['profile']['path']).read_bytes();config=(ROOT/row['dummy-config']['path']).read_bytes()
    assert p.profile_bytes(mode,K)==profile
    ctx=p.FrozenProfile2048('t9cpu-profile-context2048-v1',mode,K,(('source.py','1'*64),),(('runtime.py','2'*64),))
    assert p.expected_config_bytes(ctx)==config
    result=p.validate_config_bytes2048(config,R(config),ctx)
    body=dict(protocol='t9cpu-profile-context2048-v1',mode=mode,K=K,source_sha256={'source.py':'1'*64},runtime_sha256={'runtime.py':'2'*64})
    assert result.context_sha256==sha(b't9cpu-profile-context2048-v1\0'+C(body))
    assert result.profile_sha256==sha(profile)
    expected[(mode,K)]=dict(profile_sha=sha(profile),tokenizer_sha=row['tokenizer_sha256'])
    profile_results.append(dict(mode=mode,K=K,profile_sha256=sha(profile),config_sha256=sha(config)))
def context(B,P,Cn,mode='sampled'):
    e=expected[(mode,B//4)]
    return t.FrozenToken2048('t9cpu-token-context2048-v1','prospective_cpu_recovery_2048',mode,B,P,Cn,e['tokenizer_sha'],e['profile_sha'])
base=ROOT/'artifacts/t9-cpu-recovery/b1-independent-token-reference-v1';m=json.loads((base/'manifest.json').read_bytes());results=[]
for row in m['cases']:
    token_raw=(base/row['token_file']['path']).read_bytes();stats_raw=(base/row['stats_file']['path']).read_bytes()
    assert R(token_raw)=={k:row['token_file'][k] for k in ['bytes','sha256']};assert R(stats_raw)=={k:row['stats_file'][k] for k in ['bytes','sha256']}
    try:
        ctx=context(row['B'],row['P'],row['C']);tok=t.validate_token_bytes2048(token_raw,R(token_raw),ctx);stats=t.validate_stats_bytes2048(stats_raw,R(stats_raw),ctx,tok)
    except ContractError as e:
        assert not row['expected']['admitted_under_new2048_context'],(row['case_id'],str(e));results.append(dict(case=row['case_id'],admitted=False,reason=str(e)));continue
    assert row['expected']['admitted_under_new2048_context'],row['case_id']
    assert tok.semantic_sha256==row['token_file']['semantic']['tensor_semantic_sha256'] and stats.semantic_sha256==row['stats_file']['semantic']['tensor_semantic_sha256']
    for i,c in enumerate(tok.completions):
        assert list(c.rectangular_ids)==row['expected']['rectangular_ids'][i] and list(c.effective_ids)==row['expected']['effective_ids'][i]
        assert list(c.completion_mask)==row['expected']['completion_masks'][i] and c.raw.decode('ascii')==row['expected']['raw_ascii'][i]
        assert c.termination==row['expected']['termination'][i] and c.truncated is row['expected']['truncated'][i]
    assert stats.tokens_file_sha256==sha(token_raw) and tok.context is not ctx
    for result in [tok,stats]:assert result.runtime_compatibility_unassessed is True and result.restore_authorized is result.training_authorized is result.G4_proof_verified is False
    results.append(dict(case=row['case_id'],admitted=True))
# Negative hash boundary, replaced-result masks, strict context and independent raw-offset attacks.
valid=m['cases'][0];raw=(base/valid['token_file']['path']).read_bytes();ctx=context(valid['B'],valid['P'],valid['C'])
extra={}
with patch.object(t,'_header',side_effect=AssertionError('parsed before hash')):
    try:t.validate_token_bytes2048(raw+b'x',R(raw),ctx)
    except ContractError:extra['hash_before_parse']=True
    else:raise AssertionError('bad raw hash admitted')
mut=copy.copy(ctx);object.__setattr__(mut,'B',True)
try:t.validate_token_bytes2048(raw,R(raw),mut)
except ContractError:extra['mutated_context']=True
else:raise AssertionError('mutated context admitted')
case=next(x for x in m['cases'] if x['case_id']=='edge-masked_stat');tr=(base/case['token_file']['path']).read_bytes();sr=(base/case['stats_file']['path']).read_bytes();ctx=context(4,16,8);tok=t.validate_token_bytes2048(tr,R(tr),ctx);fake=dataclasses.replace(tok,completions=tuple(dataclasses.replace(c,effective_ids=c.rectangular_ids,completion_mask=(1,)*8) for c in tok.completions))
try:t.validate_stats_bytes2048(sr,R(sr),ctx,fake)
except ContractError:extra['forged_completion_mask_rederived_from_raw']=True
else:raise AssertionError('forged masks bypassed')
length=struct.unpack('<Q',raw[:8])[0];header=json.loads(raw[8:8+length]);payload=raw[8+length:]
for attack in ['bool_dimension','overlap','trailing']:
    head=copy.deepcopy(header);data=payload
    if attack=='bool_dimension':head['prompt_ids']['shape'][0]=True
    elif attack=='overlap':head['completion_mask']['data_offsets']=head['completion_ids']['data_offsets'][:]
    else:data+=b'\0'
    hb=C(head);bad=struct.pack('<Q',len(hb))+hb+data
    try:t.validate_token_bytes2048(bad,R(bad),context(4,1024,8))
    except ContractError:extra[attack]=True
    else:raise AssertionError(attack+' admitted')
assert not any(name.split('.')[0] in {'torch','numpy','cmt_rl','cmt_verifier','transformers','trl'} for name in sys.modules)
report=dict(status='passed',handoff_sha256=sha(hpath.read_bytes()),pin_checks=pins,independent_profile_config_matches=profile_results,independent_raw_cases=results,additional_checks=extra,native_or_core_imports=False,source_edited=False)
out=ROOT/'artifacts/t9-cpu-recovery/b1-implementation/science-independent-source-probes.json'
with out.open('x') as f:json.dump(report,f,indent=2,sort_keys=True);f.write('\n')
print(json.dumps(dict(status='passed',profile_variants=len(profile_results),raw_cases=len(results),admitted=sum(x['admitted'] for x in results),additional_checks=extra,pins=pins),sort_keys=True))
