import json,hashlib
from pathlib import Path
from dataclasses import replace,FrozenInstanceError
from tools.t9_cpu_recovery import state_bytes as s
from tools.t9_cpu_recovery.contracts import ContractError
C=lambda x:json.dumps(x,sort_keys=True,separators=(',',':'),ensure_ascii=True).encode()
F=lambda b:{'bytes':len(b),'sha256':hashlib.sha256(b).hexdigest()}
r=json.loads(Path('results/reviews/t9_cpu_state_reference.json').read_bytes());review=json.loads(Path('results/reviews/t9_cpu_s1b_state_design_science_review.json').read_bytes());checks=[]
def ctx(step=0,a=4,b=4,cursor=None):return s.FrozenStateContext('t9cpu-state-context-v1',step,cursor or Path(f'artifacts/t9-cpu-recovery/state-reference-v1/cursor-step{step}.json').read_bytes(),a,b)
def reject(name,fn):
 try:fn()
 except ContractError:checks.append(name)
 else:raise AssertionError(name)
for v in r['vectors']:
 raw=Path(v['path']).read_bytes();out=s.validate_state_bytes(raw,{'bytes':v['bytes'],'sha256':v['sha256']},v['kind'],ctx(v['step']))
 assert out.raw==out.canonical_bytes==raw and out.runtime_compatibility_unassessed and not out.restore_authorized and not out.training_authorized and not out.G4_proof_verified
 checks.append(v['kind']+str(v['step']))
for eg in review['context_golden_examples']:
 e=eg['context_digest_input'];context=s.FrozenStateContext(e['protocol'],e['logical_step'],C(e['expected_cursor']),e['torch_rng_bytes'],e['sampler_rng_bytes'])
 raw=Path(f"artifacts/t9-cpu-recovery/state-reference-v1/scheduler-step{e['logical_step']}.json").read_bytes()
 assert s.validate_state_bytes(raw,F(raw),'scheduler',context).context_sha256==eg['context_sha256'];checks.append('contextgolden')
raw=Path('artifacts/t9-cpu-recovery/state-reference-v1/rng-synthetic.json').read_bytes();context=ctx();original=s._decode
try:
 def forbid(*a):raise AssertionError('Wronghash reached decoder')
 s._decode=forbid
 reject('hashbefore_any_decode',lambda:s.validate_state_bytes(raw,F(b'wrong'),'rng',context))
finally:s._decode=original
for a,b in [(4,None),(None,4),(None,None)]:
 out=s.validate_state_bytes(raw,F(raw),'rng',ctx(a=a,b=b));assert not out.rng_length_constraints_checked;checks.append('partiallength_false_flag')
reject('individual_length_rejection',lambda:s.validate_state_bytes(raw,F(raw),'rng',ctx(a=None,b=3)))
bad=json.loads(raw);bad['python']['unexpected']=True;br=C(bad)
reject('nested_extra',lambda:s.validate_state_bytes(br,F(br),'rng',context))
bad=json.loads(Path('artifacts/t9-cpu-recovery/state-reference-v1/scheduler-step3.json').read_bytes());bad['_last_lr_hex']=['0x1.92a737110e456p-10'];br=C(bad)
reject('powrounding_not_iterative',lambda:s.validate_state_bytes(br,F(br),'scheduler',ctx(3)))
bad=json.loads(context.expected_cursor);bad['data_cursor']=37;cur=C(bad);newctx=ctx(cursor=cur)
out=s.validate_state_bytes(cur,F(cur),'cursor',newctx);assert out.context_sha256!=s.validate_state_bytes(context.expected_cursor,F(context.expected_cursor),'cursor',context).context_sha256;checks.append('cursor_external_expectation_only')
reject('cursor_drift',lambda:s.validate_state_bytes(cur,F(cur),'cursor',context))
try:out.context_sha256='forged'
except FrozenInstanceError:checks.append('frozen_output')
else:raise AssertionError('outputmutable')
print(json.dumps(dict(status='passed',checks=checks,count=len(checks))))
