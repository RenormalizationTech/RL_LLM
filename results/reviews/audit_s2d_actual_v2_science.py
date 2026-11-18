"""Read-only final saved-byte qualification. Stdlib only; no semantic or native rerun."""
import hashlib,importlib.util,json,os,stat
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
CHILD=ROOT/'artifacts/judge-fixtures/s2d/actual-integration-v2'
AUDIT=ROOT/'artifacts/judge-fixtures/s2d/actual-integration-pm-v2'
RECEIPT=ROOT/'results/reviews/judge_fixture_s2d_actual_outer_observation_v2.json'
OUT=ROOT/'artifacts/judge-fixtures/s2d/science-actual-v2-readonly'
OUT.mkdir(exist_ok=False)
def H(raw):return hashlib.sha256(raw).hexdigest()
def FR(raw):return dict(bytes=len(raw),sha256=H(raw))
def C(v):return json.dumps(v,sort_keys=True,separators=(',',':'),ensure_ascii=False,allow_nan=False).encode()
def read(path):
 fd=os.open(path,os.O_RDONLY|os.O_NOFOLLOW)
 try:
  st=os.fstat(fd);assert stat.S_ISREG(st.st_mode)and 0<=st.st_size<=16777216
  parts=[];n=0
  while b:=os.read(fd,65536):parts.append(b);n+=len(b);assert n<=16777216
  after=os.fstat(fd);assert (st.st_dev,st.st_ino,st.st_size)==(after.st_dev,after.st_ino,n)
  return b''.join(parts)
 finally:os.close(fd)
def inv(root):
 out={}
 for p in root.iterdir():
  st=p.lstat();assert not stat.S_ISLNK(st.st_mode)
  if stat.S_ISDIR(st.st_mode):
   assert p.name=='blobs'
   for leaf in p.iterdir():assert stat.S_ISREG(leaf.lstat().st_mode);out['blobs/'+leaf.name]=read(leaf)
  else:assert stat.S_ISREG(st.st_mode);out[p.name]=read(p)
 return out
files=inv(CHILD);audit=inv(AUDIT);receipt=read(RECEIPT)
assert len(files)==157 and len(audit)==7
expected_audit={'audit-invocation.json','parent.stdout','parent.stderr','owned-output.json','outer-observation.json','outer-cleanup.json','audit-outcome.json'};assert set(audit)==expected_audit
pins={f'child/{k}':FR(v)for k,v in files.items()}|{f'audit/{k}':FR(v)for k,v in audit.items()}|{'external_receipt':FR(receipt)}
pm_path=ROOT/'results/reviews/judge_fixture_s2d_actual_v2_PM_audit.json';pm=json.loads(read(pm_path))
assert pm['child_files']=={k:FR(v)for k,v in files.items()}and pm['audit_files']=={k:FR(v)for k,v in audit.items()}and pm['external_receipt_ref']==FR(receipt)
gate_raw=read(ROOT/'results/reviews/judge_fixture_s2d_actual_execution_approval_v2.json');gate=json.loads(gate_raw);assert H(gate_raw)=='1c345cc9921224eef93316d982e66ef1675fac6b693c220f26c0dd38ae117fde'
assert gate['status']=='authorized_one_cpu_attempt'and type(gate['attempts'])is int and gate['attempts']==1
assert len(gate['source_sha256'])==4 and len(gate['fixed_inputs_sha256'])==44 and len(gate['installed_source_sha256'])==68
for path,pin in gate['source_sha256'].items():assert H(read(ROOT/path))==pin
for path,pin in gate['fixed_inputs_sha256'].items():assert H(read(ROOT/path))==pin
for path,pin in gate['installed_source_sha256'].items():
 assert H(read(ROOT/path))==pin
 assert H(read(ROOT/'.venv-judge-fixture-s2d-core-v3/lib/python3.13/site-packages'/path.removeprefix('src/')))==pin
assert not any('witness'in key.lower()for key in gate['fixed_inputs_sha256'])
clearance=read(ROOT/'results/reviews/judge_fixture_s2d_fresh_namespace_source_clearance_v2.json');assert FR(clearance)==gate['source_clearance_ref']
child_result=json.loads(files['result.json']);invocation=json.loads(audit['audit-invocation.json']);obs=json.loads(audit['outer-observation.json']);cleanup=json.loads(audit['outer-cleanup.json']);outcome_audit=json.loads(audit['audit-outcome.json']);outer=json.loads(receipt)
st=CHILD.stat();child_identity=dict(device=st.st_dev,inode=st.st_ino);st=AUDIT.stat();audit_identity=dict(device=st.st_dev,inode=st.st_ino)
assert child_identity==child_result['output_identity']==obs['owned_output_identity']==outcome_audit['owned_output_identity']==json.loads(audit['owned-output.json'])['identity']
assert audit_identity==invocation['audit_identity']==outcome_audit['audit_identity']
assert obs['parent_exit']==outcome_audit['actual_child_exit']==0 and outer['actual_parent_exit']==0
assert cleanup['cleanup']['direct_parent_reaped']is True and cleanup['cleanup']['live_descendants_before_cleanup']==[]and cleanup['cleanup']['identity_errors']==[]and cleanup['capture_error']is None and cleanup['cleanup_error']is None
assert FR(gate_raw)==child_result['gate_ref']==outcome_audit['gate_ref']and outer['gate_sha256']==H(gate_raw)
status=json.loads(outer['actual_parent_stdout_utf8']);assert status['status']=='audit_completed'and status['receipt_ref']==FR(audit['audit-outcome.json'])
assert outcome_audit['status']=='accepted_pending_actual_outer_exit0'
assert outcome_audit['file_refs']=={k:FR(v)for k,v in files.items()}
assert pm['actual_outer_command_exit']==pm['actual_parent_exit']==pm['actual_child_exit']==0
assert 0<obs['parent_elapsed_ns']<=outer['observed_parent_whole_elapsed_ns']<=pm['trusted_outer_final_elapsed_ns_observed']<=180000000000
assert H(read(ROOT/gate['outer_capture_source']))==outer['outer_source_sha256']
# Independent consumer is stdlib-only; no product import or semantic proof rerun.
s=importlib.util.spec_from_file_location('science_s2d_consumer_v3',ROOT/'results/reviews/consume_s2d_actual_pm_v3.py');consumer=importlib.util.module_from_spec(s);s.loader.exec_module(consumer)
validation=consumer.validate(files,audit['parent.stdout'],gate,gate_raw,child_identity);assert validation==outcome_audit['validation']==pm['validation']
assert validation['state']=='software_graph_feasible'and validation['resolved_raw_refs']==137
assert child_result['calls']==consumer.EXPECTED_CALLS==pm['counts']
assert child_result['rlimits']==pm['effective_rlimits']=={'CPU':[120,120],'AS':[536870912,536870912],'FSIZE':[16777216,16777216]}
assert child_result['reuse_rejected']is True
original_result=json.loads(files['outcome.json']);assert len(original_result['selection'])==23
# Both source-independent golden equality and cross-original canonical consistency.
for stem,filename in [('joint','joint.json'),('plan','plan.json'),('input','solver-input.json')]:
 assert files[stem+'.json']==read(ROOT/'artifacts/judge-fixtures/s2d/actual-independent-reference-v3'/filename)
 assert files[stem+'.json']==read(ROOT/'artifacts/judge-fixtures/s2d/actual-integration-v1'/(stem+'.json'))
old_outcome=json.loads(read(ROOT/'artifacts/judge-fixtures/s2d/actual-integration-v1/outcome.json'))
assert C(original_result['selection'])==C(old_outcome['selection'])
proofs=[]
for new,old in zip(original_result['proof_refs'],old_outcome['proof_refs'],strict=True):
 newraw=files['blobs/'+new['raw_ref']['sha256']+'.bin'];oldraw=read(ROOT/'artifacts/judge-fixtures/s2d/actual-integration-v1/blobs'/(old['raw_ref']['sha256']+'.bin'));assert newraw==oldraw
 proofs.append(dict(kind=new['kind'],raw_ref=FR(newraw),domain_sha256=new['domain_sha256']))
assert len(proofs)==5 and files['execution.json']!=read(ROOT/'artifacts/judge-fixtures/s2d/actual-integration-v1/execution.json')
entries=len(files)+len(audit)+2;total=sum(r['bytes']for r in pins.values());assert entries==pm['final_tree_entries']==166 and total==pm['final_aggregate_bytes']==2613474 and total<=16777216
# Every V1 saved ref remains intact; never retroactively accept failed surrounding audit.
oldpins=json.loads(read(ROOT/'artifacts/judge-fixtures/s2d/science-actual-v1-readonly/original-inventory.json'));assert len(oldpins)==165
for key,expected in oldpins.items():
 if key.startswith('child/'):path=ROOT/'artifacts/judge-fixtures/s2d/actual-integration-v1'/key.removeprefix('child/')
 elif key.startswith('audit/'):path=ROOT/'artifacts/judge-fixtures/s2d/actual-integration-pm-v1'/key.removeprefix('audit/')
 else:path=ROOT/'results/reviews/judge_fixture_s2d_actual_outer_observation_v1.json'
 assert FR(read(path))==expected
# Recheck V2 exact original file inventory after audit.
after={f'child/{k}':FR(v)for k,v in inv(CHILD).items()}|{f'audit/{k}':FR(v)for k,v in inv(AUDIT).items()}|{'external_receipt':FR(read(RECEIPT))};assert after==pins
(OUT/'original-inventory.json').write_bytes(C(pins))
report=dict(status='passed_scoped_actual_software_adapter_interoperability_readonly_science_audit',gate_ref=FR(gate_raw),validation=validation,child_identity=child_identity,audit_identity=audit_identity,observed_child_exit=obs['parent_exit'],saved_outer_parent_exit=outer['actual_parent_exit'],trusted_outer_command_exit=pm['actual_outer_command_exit'],trusted_outer_final_elapsed_ns=pm['trusted_outer_final_elapsed_ns_observed'],timing_evidence_limit='SCI verifies recorded source/receipt clocks and PM trusted-tool exit observation; SCI did not independently observe or rerun the live process.',final_bytes=total,final_entries=entries,counters=child_result['calls'],effective_rlimits=child_result['rlimits'],cleanup=cleanup,all_current44fixed4source68installed_and_workspace_pins_match=True,original_V1_all165refs_unchanged=True,cross_original=dict(five_proofs=proofs,selected23_identical=True,joint_plan_input_identical=True,fresh_execution_binding_different=True),scope='Existing manual-anchor software interoperability only. Not judge calibration/ML/data generation/native recovery/GPU/provider/HF release. Original V1 surrounding audit remains failed.',actual_new_semantic_calls=0)
(OUT/'report.json').write_bytes(C(report));print(json.dumps({k:report[k]for k in('status','validation','final_bytes','final_entries','trusted_outer_final_elapsed_ns','actual_new_semantic_calls')}))
