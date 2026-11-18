"""Narrow T1a audit: immutable software byte fixtures only, no runtime/core IO."""
import dataclasses,hashlib,json,pathlib,sys
from unittest.mock import patch
R=pathlib.Path('/home/angkunwu/Documents/RL_LLM');B=R/'artifacts/t9-cpu-recovery/t1a-independent-reference-v1'
def C(v):return json.dumps(v,sort_keys=True,separators=(',',':'),ensure_ascii=True,allow_nan=False).encode()
def H(v):return hashlib.sha256(v).hexdigest()
def blob(r):
 raw=(B/r['path']).read_bytes();assert len(raw)==r['bytes'] and H(raw)==r['sha256'];return raw
# All audit input reads precede runtime traps.
raw_cases={}
for cid in ['P00_genesis','P03_complete_core_B4','P10_structural_terminal3','P11_forged_opaque_vector','N00_corrupt_leaf']:
 case=json.loads((B/'cases'/f'{cid}.json').read_bytes());car=case['carrier'];raw_cases[cid]=(json.loads(blob(car['context_wire'])),[(n['kind'],n['manifest_ref'],blob(n['manifest_raw']),tuple((e['name'],blob(e['raw'])) for e in n['leaves'])) for n in car['published_nodes']],None if car['generation_intent'] is None else {k:blob(v) for k,v in car['generation_intent'].items()},tuple((e['name'],blob(e['raw'])) for e in car['partial_artifacts']),tuple(tuple(blob(p[k]) for k in ('task_json_utf8','prompt_utf8','answer_contract_json_utf8')) for p in car['approved_public_raw']),json.loads(blob(case['expected_view'])),json.loads(blob(case['expected_bindings'])))
sys.path.insert(0,str(R))
def forbid_import(event,args):
 if event=='import' and args[0].split('.')[0] in ('cmt_rl','cmt_verifier','torch','numpy','transformers','peft','trl','accelerate','sqlite3','socket','subprocess'):raise AssertionError('Forbidden runtime/core import')
sys.addaudithook(forbid_import)
from tools.t9_cpu_recovery import transaction_contracts_2048 as tc
from tools.t9_cpu_recovery import transaction_inspect_2048 as ti
from tools.t9_cpu_recovery.profile_2048 import FrozenProfile2048

def packet(cid):
 w,ns,ig,partial,approved,view,bind=raw_cases[cid];pc=w['profile_context'];profile=FrozenProfile2048(pc['protocol'],pc['mode'],pc['K'],tuple(sorted(pc['source_sha256'].items())),tuple(sorted(pc['runtime_sha256'].items())))
 pub=tuple(tc.ApprovedPublicInput2048(*raw,w['approved_public_inputs'][i]['example_id'],w['approved_public_inputs'][i]['purpose'],w['approved_public_inputs'][i]['partition'],w['approved_public_inputs'][i]['development_role']) for i,raw in enumerate(approved))
 ctx=tc.FrozenInspectionContext2048(w['protocol'],w['run_id'],tc.ref_tuple(w['expected_genesis_ref']),profile,pub,tuple(w['selection_schedule']),w['focus_update_index'],tuple(sorted(w['limits'].items())))
 inv=tc.InspectionInventory2048(tuple(tc.NodeBytes2048(kind,tc.ref_tuple(ref),raw,leaves) for kind,ref,raw,leaves in ns),None if ig is None else tc.GenerationIntentBytes2048(**ig),partial)
 return ctx,inv,view,bind

def io_guard(event,args):
 if event in ('open','os.listdir','os.scandir','socket.__new__','subprocess.Popen','os.system','os.fork','os.posix_spawn'):raise AssertionError('Runtime IO forbidden')
sys.addaudithook(io_guard)
checks={}
for cid in ['P03_complete_core_B4','P10_structural_terminal3']:
 ctx,inv,view,bind=packet(cid);v,b=ti.inspect_transaction_bytes2048(ctx,inv);assert v.to_wire()==view and b.to_wire()==bind
checks['two_literal_full_outputs_including_three_committed_mask_totals']=True
# Generic trusted-byte failures are context ContractErrors, never ordinary output.
ctx,inv,_,_=packet('P00_genesis');p=ctx.approved_public_inputs[0];fields={f.name:getattr(p,f.name) for f in dataclasses.fields(p)}
mutations=[('task_json_utf8',b'\xff'),('task_json_utf8',b'{'),('task_json_utf8',b'[]'),('task_json_utf8',b'{"a":0,"\\u0061":1}'),('answer_contract_json_utf8',b'1e999'),('answer_contract_json_utf8',b'null'),('prompt_utf8',b'\xff')]
for key,raw in mutations:
 try:tc.ApprovedPublicInput2048(**{**fields,key:raw})
 except tc.InspectionContractError:pass
 else:raise AssertionError((key,'did not reject'))
checks['seven_malformed_trusted_byte_JSON_cases_ContractError']=True
# Consumption must revalidate dataclass bypass.
ctx,inv,_,_=packet('P03_complete_core_B4');object.__setattr__(ctx.approved_public_inputs[0],'task_json_utf8',b'[]')
try:ti.inspect_transaction_bytes2048(ctx,inv)
except tc.InspectionContractError:pass
else:raise AssertionError('bypass accepted')
checks['nested_frozen_object_bypass_rechecked']=True
# Hash failure precedes actual checkpoint/leaf semantics.
ctx,inv,_,_=packet('N00_corrupt_leaf')
with patch.object(ti,'validate_checkpoint_bytes2048',side_effect=AssertionError('decoder before hashes')):
 v,b=ti.inspect_transaction_bytes2048(ctx,inv)
assert v.reason=='LEAF_IDENTITY' and b.visited_object_refs==() and b.selected_tip_ref is None
checks['all_raw_identity_before_checkpoint_decode']=True
# Opaque G4 bytes must not enter any JSON decoder.
ctx,inv,_,_=packet('P11_forged_opaque_vector');opaque={raw for n in inv.published_nodes if n.kind in ('prepared_update','step_intent') for _,raw in n.leaves};real=ti.canonical_record
with patch.object(ti,'canonical_record',side_effect=lambda raw: (_ for _ in ()).throw(AssertionError('opaque G4 decoded')) if raw in opaque else real(raw)):
 v,b=ti.inspect_transaction_bytes2048(ctx,inv)
assert v.status=='NEEDS_PROOF_T1B' and not v.G4_structure_verified and not v.G4_proof_verified and not v.restore_authorized
checks['fake_G4_never_decoded_or_authorized']=True
# Expiry after successful graph resolution must clear all original refs/hashes.
ctx,inv,_,_=packet('P03_complete_core_B4');clock=[0.];original=ti._Inspector.inspect
def expired(self):
 result=original(self);clock[0]=11.;return result
with patch.object(ti.time,'monotonic',side_effect=lambda:clock[0]),patch.object(ti._Inspector,'inspect',expired):v,b=ti.inspect_transaction_bytes2048(ctx,inv)
assert v.status=='UNAVAILABLE' and b.context_sha256 is None and b.inventory_sha256 is None and not b.visited_object_refs
assert all(getattr(b,n) is None for n in ('selected_tip_ref','selected_commit_ref','focus_core_ref','focus_prepared_ref','focus_intent_ref'))
checks['final_expiry_clears_all_selected_refs_and_bindings']=True
# Logical byte budget rejects before any raw hashing/semantics.
ctx,inv,_,_=packet('P00_genesis');inv=tc.InspectionInventory2048(inv.published_nodes,None,(('oversize',b'x'*16777217),))
with patch.object(ti,'projection_sha256',side_effect=lambda kind,value: '0'*64 if kind=='view' else (_ for _ in ()).throw(AssertionError('unbounded input hashed'))):v,b=ti.inspect_transaction_bytes2048(ctx,inv)
assert v.status=='UNAVAILABLE' and b.context_sha256 is None
checks['oversize_before_context_inventory_hash']=True
# Declared leakage tag has syntax only; never a derived dataset registry assertion.
ctx,inv,_,_=packet('P03_complete_core_B4');changed=[]
for n in inv.published_nodes:
 if n.kind!='rollout_core':changed.append(n);continue
 body=json.loads(n.manifest_raw);leaves=dict(n.leaves);tasks=json.loads(leaves['tasks.json'])
 for slot in tasks['slots']:slot['dataset_leakage_group_id']='e'*64
 leaves['tasks.json']=C(tasks);body['files']['tasks.json']=dict(bytes=len(leaves['tasks.json']),sha256=H(leaves['tasks.json']));raw=C(body);ref=(len(raw),H(raw),H(b'rl-llm/t9cpu/rollout-core/v2\0'+raw));changed.append(tc.NodeBytes2048(n.kind,ref,raw,tuple(sorted(leaves.items()))))
new=tc.InspectionInventory2048(tuple(sorted(changed,key=lambda n:(n.kind,n.manifest_ref[2]))),inv.generation_intent,inv.partial_artifacts);v,b=ti.inspect_transaction_bytes2048(ctx,new);assert v.status=='NEEDS_PREPARATION' and not v.G4_proof_verified
checks['leakage_tag_is_declared_syntax_not_registry_provenance']=True
# Return report only after leaving audit hook scope is impossible; use stdout to parent writer.
print(json.dumps(dict(status='passed',checks=checks,product_core_native_SQL_worker_calls=False,runtime_IO_calls=False)))
