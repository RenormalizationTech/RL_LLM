"""Independent narrow static byte checks, no native/model imports or testsuite invocation."""
from pathlib import Path
import hashlib,json,sys,copy
from dataclasses import replace
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from tools.t9_cpu_recovery import checkpoint_bytes as m
from tools.t9_cpu_recovery.config_bytes import FrozenConfigContext
from tools.t9_cpu_recovery.state_bytes import FrozenStateContext
from tools.t9_cpu_recovery.contracts import ContractError,canonical,file_ref,object_ref

def S(b):return hashlib.sha256(b).hexdigest()
def load(p):return json.loads((ROOT/p).read_bytes())
def main():
    h=load('artifacts/t9-cpu-recovery/s1d-handoff-v1.json')
    for p,d in (h['source_test_sha256']|h['evidence_sha256']).items():assert S((ROOT/p).read_bytes())==d,p
    for p,d in h['source_test_sha256'].items():assert S((ROOT/h['snapshot_root']/p).read_bytes())==d,p
    assert S((ROOT/'artifacts/t9-cpu-recovery/s1d-pytest-final.txt').read_bytes())==h['test_log_sha256']
    baseline=load('results/reviews/t9_cpu_c0_execution_approval.json')['input_sha256']|load('results/reviews/t9_cpu_s1c_acceptance.json')['source_and_test_sha256']
    for p,d in baseline.items():assert S((ROOT/p).read_bytes())==d,p
    vectors=load('results/reviews/t9_cpu_checkpoint_reference.json')['vectors'];cases=0
    def fail(fn):
        nonlocal cases
        try:fn()
        except ContractError:cases+=1
        else:raise AssertionError('expected rejection')
    def packet(v):
        directory=ROOT/v['root'];raw=(directory/'checkpoint.json').read_bytes();leaves={n:(directory/n).read_bytes()for n in v['file_refs']}
        cfg=FrozenConfigContext('t9cpu-config-context-v1',(('harness_source','1'*64),),(('dependency_lock','2'*64),))
        st=FrozenStateContext('t9cpu-state-context-v1',v['logical_step'],leaves['cursor.json'],5056,5056)
        ref=v['expected_manifest_ref'];ctx=m.FrozenCheckpointContext('t9cpu-checkpoint-context-v1',(ref['bytes'],ref['sha256'],ref['object_id']),'cpu-leaf-software',v['logical_step'],cfg,st)
        return raw,leaves,ctx
    for v in vectors:
        raw,leaves,ctx=packet(v);out=m.validate_checkpoint_bytes(raw,leaves,ctx)
        assert out.object_id==v['expected_manifest_ref']['object_id'] and out.policy_snapshot_sha256==v['expected_policy_sha256']
        assert out.graph_verification_unassessed and out.runtime_compatibility_unassessed and not(out.restore_authorized or out.training_authorized or out.G4_proof_verified);cases+=1
        with patch.object(m,'parse',side_effect=AssertionError('hash-first violation')):
            fail(lambda:m.validate_checkpoint_bytes(raw+b' ',leaves,ctx))
        # Every possible bad raw leaf must be rejected before ANY actual leaf validator.
        for name in leaves:
            bad=leaves.copy();bad[name]+=b' '
            with patch.object(m,'validate_config_bytes',side_effect=AssertionError('partial leaf decode')),patch.object(m,'validate_state_bytes',side_effect=AssertionError('partial state decode')),patch.object(m,'validate_safetensors_bytes',side_effect=AssertionError('partial tensor decode')):
                fail(lambda:m.validate_checkpoint_bytes(raw,bad,ctx))
    raw,leaves,ctx=packet(vectors[0]);badctx=copy.copy(ctx);object.__setattr__(badctx,'logical_step',True)
    fail(lambda:m.validate_checkpoint_bytes(raw,leaves,badctx))
    badctx=copy.deepcopy(ctx);object.__setattr__(badctx.state_context,'logical_step',3)
    fail(lambda:m.validate_checkpoint_bytes(raw,leaves,badctx))
    class Str(str):pass
    bad=leaves.copy();b=bad.pop('config.json');bad[Str('config.json')]=b
    with patch.object(m,'_own_context',side_effect=AssertionError('unowned mapping reached context')):
        fail(lambda:m.validate_checkpoint_bytes(raw,bad,ctx))
    # Update raw manifest refs for synthetic all-zero RNG; still only static schema evidence.
    changed=json.loads(leaves['rng.json']);changed['torch_cpu']['state_u8']=[0]*5056;leaves['rng.json']=canonical(changed)
    manifest=json.loads(raw);manifest['files']={n:file_ref(b)for n,b in leaves.items()};newraw=canonical(manifest);ref=object_ref('checkpoint',newraw);newctx=replace(ctx,expected_manifest_ref=(ref['bytes'],ref['sha256'],ref['object_id']))
    out=m.validate_checkpoint_bytes(newraw,leaves,newctx);assert out.runtime_compatibility_unassessed and not out.restore_authorized;cases+=1
    # Snapshot isolation even when a leaf validator mutates all externally held contexts.
    raw,leaves,ctx=packet(vectors[1]);original=m.validate_config_bytes
    def mutate(b,r,c):
        leaves.clear();object.__setattr__(ctx,'run_id','changed');object.__setattr__(ctx.state_context,'expected_cursor',b'{}');object.__setattr__(ctx.config_context,'source_pins',())
        return original(b,r,c)
    with patch.object(m,'validate_config_bytes',mutate):out=m.validate_checkpoint_bytes(raw,leaves,ctx)
    assert out.run_id=='cpu-leaf-software' and len(out.leaves)==8;cases+=1
    assert not any(x in sys.modules for x in ('torch','numpy','transformers','safetensors','peft'))
    return dict(status='passed',independent_narrow_checks=cases,baseline_pins_unchanged=len(baseline),all8_leaf_hash_barrier_tested_both_packets=True,native_imports=False)
if __name__=='__main__':print(json.dumps(main(),indent=2,sort_keys=True))
