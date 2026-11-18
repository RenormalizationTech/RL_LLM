"""Read-only independent settled-byte/source audit; never calls product/solver/checker."""
import ast,copy,hashlib,importlib.util,json,os,stat
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
CHILD=ROOT/'artifacts/judge-fixtures/s2d/actual-integration-v1'
AUDIT=ROOT/'artifacts/judge-fixtures/s2d/actual-integration-pm-v1'
EXT=ROOT/'results/reviews/judge_fixture_s2d_actual_outer_observation_v1.json'
OUT=ROOT/'artifacts/judge-fixtures/s2d/science-actual-v1-readonly'
OUT.mkdir(exist_ok=False)
def H(raw):return hashlib.sha256(raw).hexdigest()
def FR(raw):return {'bytes':len(raw),'sha256':H(raw)}
def C(v):return json.dumps(v,sort_keys=True,separators=(',',':'),ensure_ascii=False,allow_nan=False).encode()
def read(p):
 fd=os.open(p,os.O_RDONLY|os.O_NOFOLLOW)
 try:
  st=os.fstat(fd);assert stat.S_ISREG(st.st_mode)and 0<=st.st_size<=16777216
  chunks=[];n=0
  while b:=os.read(fd,65536):chunks.append(b);n+=len(b);assert n<=16777216
  after=os.fstat(fd);assert (st.st_dev,st.st_ino,st.st_size)==(after.st_dev,after.st_ino,n)
  return b''.join(chunks)
 finally:os.close(fd)
def inventory(root):
 result={}
 for entry in root.iterdir():
  st=entry.lstat();assert not stat.S_ISLNK(st.st_mode)
  if stat.S_ISDIR(st.st_mode):
   assert entry.name=='blobs'
   for file in entry.iterdir():assert stat.S_ISREG(file.lstat().st_mode);result['blobs/'+file.name]=read(file)
  else:assert stat.S_ISREG(st.st_mode);result[entry.name]=read(entry)
 return result
files=inventory(CHILD);audit=inventory(AUDIT);external=read(EXT)
assert len(files)==157 and len(audit)==7
initial={f'child/{k}':FR(v)for k,v in files.items()}|{f'audit/{k}':FR(v)for k,v in audit.items()}|{'external_receipt':FR(external)}
pm=json.loads(read(ROOT/'results/reviews/judge_fixture_s2d_actual_v1_corrected_readonly_PM_audit.json'))
assert pm['child_files']=={k:FR(v)for k,v in files.items()}and pm['audit_files']=={k:FR(v)for k,v in audit.items()}and pm['external_receipt_ref']==FR(external)
result=json.loads(files['result.json']);gate_raw=files['blobs/'+result['gate_ref']['sha256']+'.bin'];assert FR(gate_raw)==result['gate_ref'];gate=json.loads(gate_raw)
st=CHILD.stat();identity=dict(device=st.st_dev,inode=st.st_ino);assert identity==result['output_identity']==json.loads(audit['owned-output.json'])['identity']
obs=json.loads(audit['outer-observation.json']);cleanup=json.loads(audit['outer-cleanup.json']);failure=json.loads(audit['audit-failure.json']);outer=json.loads(external)
assert obs['parent_exit']==0 and cleanup['cleanup']['direct_parent_reaped']is True and cleanup['cleanup']['live_descendants_before_cleanup']==[] and cleanup['cleanup']['identity_errors']==[]
assert outer['actual_parent_exit']==1 and outer['status']=='failed_original_preserved'and failure['reason']=='summary_selected_exact'
assert 'audit-outcome.json'not in audit
assert result['calls']=={'certifications':7,'catalog_constructions_construct_phase':49,'catalog_reconstructions_prepare_phase':49,'validate_pool':49,'private_grade':468,'private_exchange':7,'prepare':1,'actual_solve':1,'actual_check':1,'consume':2}
assert result['rlimits']=={'CPU':[120,120],'AS':[536870912,536870912],'FSIZE':[16777216,16777216]}
assert result['reuse_rejected']is True
for path,pin in gate['installed_source_sha256'].items():
 assert H(read(ROOT/path))==pin
 assert H(read(ROOT/'.venv-judge-fixture-s2d-core-v3/lib/python3.13/site-packages'/path.removeprefix('src/')))==pin
assert not any('witness' in path.lower()for path in gate['fixed_inputs_sha256'])
# Use only import-safe independent stdlib consumers, never allocation code.
def load(path,name):
 s=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
old=load(ROOT/'results/reviews/consume_s2d_actual_pm_v2.py','science_old_reader')
try:old.validate(files,audit['parent.stdout'],gate,gate_raw,identity)
except ValueError as e:assert str(e)=='summary_selected_exact'
else:raise AssertionError('old_consumer_unexpected_accept')
new=load(ROOT/'results/reviews/consume_s2d_actual_pm_v3.py','science_corrected_reader')
validation=new.validate(files,audit['parent.stdout'],gate,gate_raw,identity);assert validation['state']=='software_graph_feasible'and validation['resolved_raw_refs']==137
outcome=json.loads(files['outcome.json']);observe=json.loads(files['blobs/'+outcome['solve_observation_ref']['sha256']+'.bin'])
summary=json.loads(files['blobs/'+outcome['proof_refs'][-1]['raw_ref']['sha256']+'.bin'])
assert len(outcome['selection'])==len(summary['selected_refs'])==23
assert all(set(r['candidate_ref'])=={'catalog_id','position'}for r in summary['selected_refs'])
# Independent direct row assignment checks against frozen input, not PM search.
graph=json.loads(files['input.json']);groups={g['group_id']:g for g in graph['groups']};bygroup={g:[]for g in groups}
for selected in outcome['selection']:
 g=groups[selected['group_id']];rows=[r for r in g['candidates']if r['catalog_id']==selected['slot']and type(r['position'])is int and r['position']==selected['position']];assert len(rows)==1
 row=rows[0];assert row['state']=='graded'and row['locally_eligible']is True and row['active_tier_eligible']is True
 assert C(selected['ticks'])==C(row['ticks'])and C(selected['critical_predicates'])==C(row['critical_predicates'])
 assert selected['admitted_final_ref']==FR(row['admitted_final_json'].encode())
 assert selected['full_map_resource_sha256']==H(b'fixture-s2c-map-v2\0'+C(row['candidate_map']))
 bygroup[g['group_id']].append(selected)
for gid,rows in bygroup.items():
 assert len({r['admitted_final_ref']['sha256']for r in rows})==len(rows)
 neg=[r for r in rows if r['slot']not in('exact','equivalent')];assert len({r['full_map_resource_sha256']for r in neg})==len(neg)
 assert {'exact','equivalent','critical','base_control'}<={r['slot']for r in rows}
for q in graph['quotas']:
 gs=[g for g in groups.values()if g['family']==q['family']];assert len(gs)==q['groups']
 chosen=[r for g in gs for r in bygroup[g['group_id']]]
 for slot in('panel_p1_75','panel_sw_25','panel_sw_50'):assert sum(r['slot']==slot for r in chosen)==q[slot]
# Exact correction AST: restored old CandidateRef extras recover whole prior consumer.
a=ast.parse(read(ROOT/'results/reviews/consume_s2d_actual_pm_v2.py'));b=ast.parse(read(ROOT/'results/reviews/consume_s2d_actual_pm_v3.py'))
def node(t):return next(n for n in ast.walk(t)if isinstance(n,ast.Dict)and [k.value if isinstance(k,ast.Constant)else None for k in n.keys]==['group_id','slot','candidate_ref'])
old_ref=node(a).values[2];node(b).values[2]=copy.deepcopy(old_ref);assert ast.dump(a,include_attributes=False)==ast.dump(b,include_attributes=False)
# Verify original inventory/bytes after read-only work.
after={f'child/{k}':FR(v)for k,v in inventory(CHILD).items()}|{f'audit/{k}':FR(v)for k,v in inventory(AUDIT).items()}|{'external_receipt':FR(read(EXT))};assert after==initial
(OUT/'original-inventory.json').write_bytes(C(initial))
rep={'schema_version':1,'status':'confirm_genuine_V1_child_checked_feasible_saved_bytes_corrected_reader_only_original_parent_outer_stay_failed','validation':validation,'original_child_exit':0,'original_parent_exit':1,'original_outer_exit':'1 as PM observed and forced by saved outer failure branch; not reexecuted','child_elapsed_ns':obs['parent_elapsed_ns'],'outer_recorded_parent_whole_ns':outer['observed_parent_whole_elapsed_ns'],'calls':result['calls'],'effective_limits':result['rlimits'],'cleanup':cleanup,'actual_current_original_child_identity':identity,'actual_original_refs_unchanged_count':len(initial),'original_raw_bytes_total':sum(v['bytes']for v in initial.values()),'canonical_CandidateRef_fields':['catalog_id','position'],'exact_corrected_consumer_AST_delta':'Only three invented summaryCandidateRef keys removed; descriptor/raw/map correlation checks unchanged elsewhere.','science_source_review_miss':'Science also missed the CandidateRef schema mismatch in prior harness source review; earlier clearance is historical and not evidence old consumer worked.','product_current_and_installed68_pins_match':True,'witness_not_execution_input':True,'actual_calls_by_this_review':{'product_solver_checker':0,'certifications_workers':0,'SQL_models_GPU':0},'scope':'Read-only saved software evidence; no mathematical checker rerun, no original source/prefix changes and NEVER retroactive original outer success.'}
(OUT/'report.json').write_bytes(C(rep));print(json.dumps({k:rep[k]for k in('status','validation','original_child_exit','original_parent_exit','actual_original_refs_unchanged_count','original_raw_bytes_total')}))
