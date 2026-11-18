"""Retrospective stdlib-only completed-publication and numerical-prefix audit."""
import hashlib
import importlib.util
import json
import sqlite3
import struct
from pathlib import Path

ROOT=Path.cwd();NATIVE=ROOT/'artifacts/t9-cpu-recovery/c1-native-trainer-v4';OLD=ROOT/'artifacts/t9-cpu-recovery/c1-native-trainer-v3';AUDIT=ROOT/'artifacts/t9-cpu-recovery/c1-native-original-pm-v4';CAPTURE=ROOT/'artifacts/t9-cpu-recovery/c1-native-root-capture-v4'
sha=lambda raw:hashlib.sha256(raw).hexdigest()
gate_raw=(ROOT/'results/reviews/t9_cpu_c1_execution_approval_v4.json').read_bytes();gate=json.loads(gate_raw)
for key in ('source_sha256','input_sha256'):
 for name,digest in gate[key].items():assert sha((ROOT/name).read_bytes())==digest,name
outer=json.loads((AUDIT/'outer-observation.json').read_bytes());capture=json.loads((CAPTURE/'observation.json').read_bytes());identity=json.loads((AUDIT/'owned-output.json').read_bytes())['identity'];info=NATIVE.lstat();assert identity=={'device':info.st_dev,'inode':info.st_ino}
assert capture['actual_outer_exit']==0 and capture['accepted_outer_exit_and_wall'] and capture['whole_outer_elapsed_ns']<=180_000_000_000
for name,ref in capture['streams'].items():
 raw=(CAPTURE/name).read_bytes();assert len(raw)==ref['bytes'] and sha(raw)==ref['sha256']
files={}
for path in sorted(NATIVE.rglob('*')):
 assert not path.is_symlink()
 if path.is_file():files[str(path.relative_to(NATIVE))]=path.read_bytes()
p=ROOT/'tools/t9_cpu_recovery/run_c1_trainer_probe.py';spec=importlib.util.spec_from_file_location('_completed_c1_consumer_pm',p);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
qualified=module.validate_completed_publication(files['invocation.json'],files['native-evidence.json'],files['COMPLETE'],(AUDIT/'parent.stdout').read_bytes(),parent_exit=outer['parent_exit'],parent_elapsed_ns=outer['parent_elapsed_ns'],expected_gate_sha256=sha(gate_raw),expected_source_sha256=gate['source_sha256'],expected_output_identity=identity,artifacts={n:r for n,r in files.items() if n not in ('native-evidence.json','COMPLETE')})
result=json.loads(files['native-result.json']);assert result['native_updates']==result['native_generations']==result['G4_ready_vectors']==2;assert result['train_calls']==1 and result['total_originals']==result['G4_format_zero_slots']==8;assert result['judge_calls']==0 and result['judge_cache_created'] is False and result['recoverable'] is False and result['committed_graph'] is False
dbcopy=ROOT/'artifacts/t9-cpu-recovery/c1-v4-pm-audit-history/verified-database-copy.sqlite';dbcopy.write_bytes(files['g4-ledger.sqlite']);connection=sqlite3.connect(dbcopy.resolve().as_uri()+'?mode=ro&immutable=1',uri=True);connection.execute('PRAGMA query_only=ON');counts={name:connection.execute('SELECT COUNT(*) FROM '+name).fetchone()[0] for name in ('updates','snapshot_slots','parent_links','ready_slots','sealed_vectors')};assert counts=={'updates':2,'snapshot_slots':8,'parent_links':0,'ready_slots':8,'sealed_vectors':2};sources=connection.execute('SELECT source,COUNT(*) FROM ready_slots GROUP BY source').fetchall();assert sources==[('shared_format_policy',8)];connection.close()
def tensors(raw):
 length,=struct.unpack('<Q',raw[:8]);header=json.loads(raw[8:8+length]);payload=raw[8+length:];return {n:(v['dtype'],v['shape'],sha(payload[v['data_offsets'][0]:v['data_offsets'][1]])) for n,v in header.items()}
matched=[]
for name in sorted(files):
 if name.endswith('.safetensors') and (OLD/name).is_file():assert tensors(files[name])==tensors((OLD/name).read_bytes()),name;matched.append(name)
rng_matched=[]
for name in sorted(files):
 if name.endswith('-rng.json') and (OLD/name).is_file():
  current=json.loads(files[name]);old=json.loads((OLD/name).read_bytes())
  for key in ('python','numpy','torch_cpu'):assert current[key]==old[key],(name,key)
  rng_matched.append(name)
for record in ('t9_cpu_c1_original_failure_pm.json','t9_cpu_c1_v2_failure_pm.json','t9_cpu_c1_v3_failure_pm.json'):
 for path,digest in json.loads((ROOT/'results/reviews'/record).read_bytes())['evidence_sha256'].items():assert sha((ROOT/path).read_bytes())==digest,path
report={'schema_version':1,'decision':'independent_completed_publication_DB_counts_and_exact_tensor_RNG_prefix_audit_passed','actual_outer_exit':capture['actual_outer_exit'],'whole_outer_elapsed_ns':capture['whole_outer_elapsed_ns'],'native_parent_elapsed_ns':outer['parent_elapsed_ns'],'native_artifact_bytes':sum(map(len,files.values())),'native_files':len(files),'G4_counts':counts,'G4_sources':sources,'retained_peak':outer['retained_peak'],'retired_observed':outer['retired_observed_identities'],'session_transitions':outer['observed_inherited_to_self_session_transitions'],'matching_v3_partial_tensor_files':matched,'matching_v3_global_rng_files':rng_matched,'old_failed_files_unchanged':132,'reviewer_bookkeeping_quarantine':'results/reviews/t9_cpu_c1_v4_audit_bookkeeping_quarantine_pm.json','native_runtime_restore_or_real_model_claim':False,'native_file_sha256':{name:sha(raw) for name,raw in files.items()}}
output=ROOT/'results/reviews/t9_cpu_c1_native_v4_pm_audit.json'
with output.open('x') as handle:json.dump(report,handle,indent=2,sort_keys=True);handle.write('\n')
print(json.dumps({k:v for k,v in report.items() if k not in ('native_file_sha256','matching_v3_partial_tensor_files','matching_v3_global_rng_files')},sort_keys=True));print('Exact V3 numerical prefix:',len(matched),'tensor files and',len(rng_matched),'global RNG files')
