"""Independent literal reference readback, stdlib only, no product calls."""
import base64
import hashlib
import json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'artifacts/t9-cpu-recovery/t1b-g4-stage-a-reference-v1'
C=lambda x:json.dumps(x,sort_keys=True,separators=(',',':'),ensure_ascii=False,allow_nan=False).encode()
H=lambda b:hashlib.sha256(b).hexdigest()
F=lambda b:{'bytes':len(b),'sha256':H(b)}
J=lambda p:json.loads(p.read_bytes())

def main():
 review=J(ROOT/'results/reviews/t9_cpu_t1b_g4_stage_a_reference_v1.json');manifest=J(OUT/'manifest.json')
 assert H((OUT/'manifest.json').read_bytes())==review['manifest_sha256']
 actual={str(p.relative_to(OUT)):F(p.read_bytes()) for p in OUT.rglob('*') if p.is_file()}
 assert actual==review['files']
 for path,reference in manifest['input_raw_refs'].items():assert F((ROOT/path).read_bytes())==reference
 for name,reference in manifest['raw_files'].items():assert actual[name]==reference
 results=[]
 for entry in manifest['profiles']:
  profile=entry['profile'];p=OUT/profile
  for name,reference in entry['files'].items():assert F((p/name).read_bytes())==reference
  header=J(p/'header-model-bytes.json');primitives=J(p/'primitives-input.json');snapshot=J(p/'snapshot-model-bytes.json');expectation=J(p/'expectation-model-bytes.json');batch=J(p/'batch-input.json');provenance=J(p/'input-provenance.json')
  K=entry['K'];B=K*4;assert header['group_count']==K and header['group_size']==4 and len(primitives)==len(snapshot['slots'])==B
  assert header['reward_policy']['total_update_submissions']==B
  assert C(snapshot)==(p/'snapshot-model-bytes.json').read_bytes()
  assert snapshot['header']==header and snapshot['batch_input_json_utf8']==base64.urlsafe_b64encode((p/'batch-input.json').read_bytes()).decode()
  batch_digest=H(b'reward-batch-input-v1\0'+C(batch));assert snapshot['batch_sha256']==batch_digest==entry['batch_sha256']
  assert expectation==dict(update_id=header['update_id'],policy_snapshot_sha256=header['policy_snapshot_sha256'],batch_sha256=batch_digest,snapshot_sha256=H(b'reward-snapshot-v1\0'+C(snapshot)),parent=header['parent'])
  core_raw=(OUT/provenance['core_manifest']['path']).read_bytes();core=json.loads(core_raw)
  assert header['parent']['parent_checkpoint_sha256']==provenance['parent_object_ref']['sha256']
  metadata=json.loads(base64.urlsafe_b64decode(header['run_metadata_json']));assert metadata['rollout_core_file_sha256']==H(core_raw)
  assert metadata['rollout_core_object_id']==provenance['core_object_ref']['object_id']
  assert header['policy_snapshot_sha256']==core['policy_snapshot_sha256']
  for role,leaf in [('old_policy_stats','stats.safetensors'),('rng','rng-boundaries.json'),('sampler','sampler-boundaries.json')]:
   raw=(OUT/provenance['core_leaves'][leaf]['path']).read_bytes()
   assert {'role':role,'sha256':H(raw),'byte_count':len(raw)} in header['artifact_refs']
  rebuilt=[]
  for i,(primitive,slot) in enumerate(zip(primitives,snapshot['slots'],strict=True)):
   identity=primitive['identity_without_batch'];raw=bytes.fromhex(primitive['raw_hex']);assert identity['slot_index']==i
   original=slot['original']['snapshot'];assert original==slot['expected']
   assert original['identity']==dict(identity,batch_sha256=batch_digest)
   assert base64.urlsafe_b64decode(original['raw'])==raw and original['truncated']==primitive['truncated']
   assert json.loads(base64.urlsafe_b64decode(original['task_json']))==primitive['task']
   assert json.loads(base64.urlsafe_b64decode(original['request_json']))==primitive['format_request']
   assert slot['dataset_leakage_group_id']==primitive['dataset_leakage_group_id']
   assert base64.urlsafe_b64decode(slot['conditioning']['prompt_bytes'])==primitive['task']['prompt'].encode()
   public=dict(primitive['task']['problem']);public.pop('problem_id');assert slot['conditioning']['public_task_key']==H(b'reward-public-task-v1\0'+C(public))
   rebuilt.append(dict(identity_without_batch=identity,task_json_utf8=C(primitive['task']).decode(),format_request_json_utf8=C(primitive['format_request']).decode(),raw_length=len(raw),raw_sha256=H(raw),truncated=primitive['truncated']))
  assert batch=={'schema_version':1,'slots':rebuilt}
  results.append({'profile':profile,'B':B,'literal_slots_verified':B,'batch_digest':batch_digest,'snapshot_sha256':expectation['snapshot_sha256']})
 result={'status':'passed_independent_literal_reference_readback','reference_manifest_sha256':review['manifest_sha256'],'file_count':len(actual),'profiles':results,'actual_product_calls':0,'scope':'Reference bytes/acyclic identity only; no G4 reward proof, no custody qualification, no real trajectory'}
 path=ROOT/'results/reviews/t9_cpu_t1b_g4_stage_a_PM_readback_v1.json'
 with path.open('x') as f:json.dump(result,f,indent=2);f.write('\n')
 print(json.dumps(result))
if __name__=='__main__':main()
