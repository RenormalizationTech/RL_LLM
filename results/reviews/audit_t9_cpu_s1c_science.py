"""Narrow independent stdlib-only S1c consumption checks and frozen candidate pin audit."""
from pathlib import Path
import copy
import hashlib
import json
import sys
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from tools.t9_cpu_recovery import config_bytes as m
from tools.t9_cpu_recovery.contracts import ContractError,file_ref

def S(b): return hashlib.sha256(b).hexdigest()
def main():
    hand=json.loads((ROOT/'artifacts/t9-cpu-recovery/s1c-handoff-v1.json').read_bytes())
    for p,h in (hand['source_test_sha256']|hand['evidence_sha256']).items(): assert S((ROOT/p).read_bytes())==h,p
    for p,h in hand['source_test_sha256'].items(): assert S((ROOT/hand['snapshot_root']/p).read_bytes())==h,p
    assert S((ROOT/'artifacts/t9-cpu-recovery/s1c-pytest-v1.txt').read_bytes())==hand['test_log_sha256']
    baseline=json.loads((ROOT/'results/reviews/t9_cpu_c0_execution_approval.json').read_bytes())['input_sha256']
    for p,h in baseline.items(): assert S((ROOT/p).read_bytes())==h,p
    ref=json.loads((ROOT/'results/reviews/t9_cpu_config_reference.json').read_bytes())
    assert m.PROFILE==(ROOT/ref['profile_path']).read_bytes() and S(m.PROFILE)==m.PROFILE_SHA256==ref['profile_sha256']
    checks=0
    def fail(fn):
        nonlocal checks
        try: fn()
        except ContractError: checks+=1
        else: raise AssertionError('Expected rejection')
    contexts=[]
    for v in ref['vectors']:
        c=v['context'];ctx=m.FrozenConfigContext(c['protocol'],tuple(sorted(c['source_sha256'].items())),tuple(sorted(c['runtime_sha256'].items())))
        raw=(ROOT/v['path']).read_bytes();out=m.validate_config_bytes(raw,file_ref(raw),ctx)
        assert out.raw==m.expected_config_bytes(ctx)==raw and out.context_sha256==v['context_sha256']
        assert out.runtime_compatibility_unassessed and not any((out.restore_authorized,out.training_authorized,out.G4_proof_verified))
        contexts.append(ctx);checks+=1
    raw=m.expected_config_bytes(contexts[0]);ctx=contexts[0]
    with patch.object(m,'_own_context',side_effect=AssertionError('hash-first violation')):
        fail(lambda:m.validate_config_bytes(raw,{'bytes':len(raw),'sha256':'0'*64},None))
        fail(lambda:m.validate_config_bytes(b'x'*65537,{'bytes':65537,'sha256':'0'*64},None))
    fail(lambda:m.validate_config_bytes(raw,file_ref(raw),contexts[1]))
    for pins in (((True,'0'*64),), (('x','0'*63),), (('é','0'*64),), (('a','0'*64),('a','1'*64)), ((str(i),'0'*64) for i in range(1))):
        fail(lambda p=pins:m.FrozenConfigContext('t9cpu-config-context-v1',p,ctx.runtime_pins))
    class Sub(m.FrozenConfigContext): pass
    fail(lambda:m.expected_config_bytes(Sub(ctx.protocol,ctx.source_pins,ctx.runtime_pins)))
    altered=copy.copy(ctx);object.__setattr__(altered,'protocol',True)
    fail(lambda:m.expected_config_bytes(altered))
    altered=copy.copy(ctx);object.__setattr__(altered,'runtime_pins',(('x','A'*64),))
    fail(lambda:m.expected_config_bytes(altered))
    original=m.json.loads
    with patch.object(m.json,'loads',side_effect=lambda b,*a,**kw: original(b,*a,**kw) if b is m.PROFILE else (_ for _ in ()).throw(AssertionError('untrusted raw decoded'))):
        for bad in (b'{"schema_version":2,"schema_version":2}',b'{"schema_version":true}',b'['*65536,b'\xff',raw+b'\n'):
            fail(lambda b=bad:m.validate_config_bytes(b,file_ref(b),ctx))
    maxpins=tuple((f'{i:02}'+('z'*126),'f'*64) for i in range(32))
    maxctx=m.FrozenConfigContext(ctx.protocol,maxpins,maxpins);maxraw=m.expected_config_bytes(maxctx)
    assert m.validate_config_bytes(maxraw,file_ref(maxraw),maxctx).raw==maxraw
    assert len(maxraw)<65536;checks+=1
    forbidden=('torch','numpy','transformers','safetensors','peft')
    assert not any(k in sys.modules for k in forbidden)
    return {'status':'passed','narrow_independent_checks':checks,'maximum_context_config_bytes':len(maxraw),'baseline_pins_unchanged':len(baseline),'golden_profile_bytes':len(m.PROFILE),'native_imports':False}
if __name__=='__main__': print(json.dumps(main(),indent=2,sort_keys=True))
