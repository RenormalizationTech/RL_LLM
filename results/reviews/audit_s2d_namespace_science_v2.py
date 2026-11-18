"""Exact AST namespace/source-pin review only; no launch or imports of harness/product."""
import ast,copy,hashlib,json,os
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
H=lambda p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest()
pairs=[('tools/judge_fixture_solver/child_software_adapter.py','tools/judge_fixture_solver/child_software_adapter_v2.py',{'GATE','OUTPUT','HARNESS'}),('results/reviews/run_s2d_actual_pm_v3.py','results/reviews/run_s2d_actual_pm_v4.py',{'GATE','CONSUMER','CHILD','OUTPUT','AUDIT'}),('results/reviews/capture_s2d_actual_outer_pm_v3.py','results/reviews/capture_s2d_actual_outer_pm_v4.py',{'GATE','PARENT','RECEIPT'})]
checks=[]
for old,new,allowed in pairs:
 a=ast.parse((ROOT/old).read_bytes());b=ast.parse((ROOT/new).read_bytes())
 def assignment(t):return {n.targets[0].id:n for n in t.body if isinstance(n,ast.Assign)and len(n.targets)==1 and isinstance(n.targets[0],ast.Name)}
 aa=assignment(a);bb=assignment(b);changed={k for k in aa if ast.dump(aa[k],include_attributes=False)!=ast.dump(bb[k],include_attributes=False)}
 assert changed==allowed,(new,changed)
 for i,n in enumerate(b.body):
  if isinstance(n,ast.Assign)and len(n.targets)==1 and isinstance(n.targets[0],ast.Name)and n.targets[0].id in allowed:b.body[i]=copy.deepcopy(aa[n.targets[0].id])
 assert ast.dump(a,include_attributes=False)==ast.dump(b,include_attributes=False)
 checks.append(dict(source=new,sha256=H(new),predecessor=old,predecessor_sha256=H(old),only_changed_globals=sorted(changed),all_function_class_AST_unchanged=True))
candidate='results/reviews/judge_fixture_s2d_actual_execution_gate_candidate_v3.json';gate=json.loads((ROOT/candidate).read_bytes());assert gate['status']=='CANDIDATE_NOT_AUTHORIZED_NO_LAUNCH'and type(gate['attempts'])is int and gate['attempts']==1
assert len(gate['source_sha256'])==4 and len(gate['installed_source_sha256'])==68
for name,pin in gate['source_sha256'].items():assert H(name)==pin
for name,pin in gate['fixed_inputs_sha256'].items():assert H(name)==pin
assert len(gate['fixed_inputs_sha256'])==42
assert not any('witness'in name.lower()for name in gate['fixed_inputs_sha256'])
expectedbounds={'outer_wall_seconds':180,'main_child_cpu_seconds':120,'address_space_bytes':536870912,'FSIZE_bytes':16777216,'combined_final_evidence_bytes':16777216,'tree_entries':256,'tree_depth':3,'certifier_workers_max':7,'catalog_construct_total':98,'grade_private':468,'prepare':1,'consume':2,'semantic_solve':1,'semantic_check':1,'retries':0};assert gate['bounds']==expectedbounds
for p in [gate['output_path'],gate['audit_path'],str(ROOT/'results/reviews/judge_fixture_s2d_actual_outer_observation_v2.json'),str(ROOT/'results/reviews/judge_fixture_s2d_actual_execution_approval_v2.json')]:assert not os.path.lexists(p)
report={'namespace_AST_checks':checks,'candidate_ref':{'path':candidate,'sha256':H(candidate)},'candidate42fixed4source68pins_verified':True,'fresh_paths_absent':True,'witness_excluded':True,'bounds_unchanged':expectedbounds,'launches':0,'product_imports_or_calls':0}
out=ROOT/'artifacts/judge-fixtures/s2d/science-actual-v1-readonly/fresh-namespace-review.json';out.write_text(json.dumps(report,sort_keys=True,indent=2)+'\n');print(json.dumps({'source_hashes':{row['source']:row['sha256']for row in checks},'candidate42fixed4source68pins_verified':True,'fresh_paths_absent':True}))
