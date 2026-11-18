"""Frozen h5 pins/AST only; no native/core imports or diagnostic reruns."""
import ast
import copy
import hashlib
import json
from pathlib import Path
ROOT=Path.cwd();S=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
hp=ROOT/'artifacts/t9-cpu-recovery/c1-worker-implementation/handoff-v5.json';h=json.loads(hp.read_bytes());counts={}
for k in ['source_sha256','source_snapshot_sha256','input_sha256','runtime_source_sha256','additional_inspected_runtime_source_sha256','evidence_sha256']:
    bad=[p for p,s in h[k].items() if S(ROOT/p)!=s];assert not bad,(k,bad);counts[k]={'count':len(h[k]),'mismatches':bad}
pre=ROOT/'artifacts/t9-cpu-recovery/c1-worker-implementation/science-serializer-preliminary-v5';probe=json.loads((pre/'results.json').read_bytes());assert probe['source_sha256']==h['source_sha256']['tools/t9_cpu_recovery/c1_trainer_probe.py']
assert (pre/'literal-expected.json').read_bytes()==(pre/'literal-actual.json').read_bytes()
oldroot=ROOT/'artifacts/t9-cpu-recovery/c1-worker-implementation/source-final-constructor-v1';oldtree=ast.parse((oldroot/'tools/t9_cpu_recovery/c1_trainer_probe.py').read_bytes());newtree=ast.parse((ROOT/'tools/t9_cpu_recovery/c1_trainer_probe.py').read_bytes())
get=lambda tree,name:copy.deepcopy(next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name==name))
a=get(oldtree,'_native_work');b=get(newtree,'_native_work')
def named_assignment(f,name):return next(n for n in f.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id==name for t in n.targets))
oldcall=named_assignment(a,'actual_config').value;newcall=named_assignment(b,'config_raw').value
oldkwargs={k.arg:ast.dump(k.value,include_attributes=False) for k in oldcall.keywords};newkwargs={k.arg:ast.dump(k.value,include_attributes=False) for k in newcall.keywords}
for key in ['protocol','accepted_1024_profile_qualified','actual_optimizer_class','actual_scheduler_class','reference_mode']:oldkwargs.pop(key)
assert oldkwargs==newkwargs
assert isinstance(newcall.func,ast.Name) and newcall.func.id=='actual_config_observation_bytes'
def trim(f,assignment,method):
    out=[]
    for n in f.body:
        if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id==assignment for t in n.targets):continue
        if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='config_ref' for t in n.targets):
            assert isinstance(n.value.func,ast.Attribute) and n.value.func.attr==method and n.value.func.value.id=='writer'
            assert n.value.args[0].value=='c1-config.json'
            n.value=ast.Call(func=ast.Name(id='reviewed_config_byte_publication',ctx=ast.Load()),args=[],keywords=[])
        out.append(n)
    f.body=out;return ast.dump(f,include_attributes=False)
assert trim(a,'actual_config','json')==trim(b,'config_raw','save')
oldsuper=(oldroot/'tools/t9_cpu_recovery/run_c1_trainer_probe.py').read_text().replace('t9_cpu_c1_execution_approval_v2.json','t9_cpu_c1_execution_approval_v3.json');newsuper=(ROOT/'tools/t9_cpu_recovery/run_c1_trainer_probe.py').read_text();assert ast.dump(ast.parse(oldsuper),include_attributes=False)==ast.dump(ast.parse(newsuper),include_attributes=False)
baseline=json.loads((ROOT/'artifacts/t9-cpu-recovery/c1-worker-implementation/serializer-revision-baseline.json').read_bytes());preserved={}
for key in ['B1_source_sha256','immutable_h4_snapshot_sha256','preserved_v2_sha256']:
    assert all(S(ROOT/p)==s for p,s in baseline[key].items());preserved[key]=len(baseline[key])
for name in ['t9_cpu_c1_original_failure_science_review.json','t9_cpu_c1_v2_failure_science_review.json']:
    p=ROOT/'results/reviews'/name;x=json.loads(p.read_bytes());assert all(S(ROOT/f)==ref['sha256'] for f,ref in x['evidence_sha256'].items());preserved[name]=len(x['evidence_sha256'])
result=dict(status='passed',handoff_sha256=S(hp),pin_checks=counts,same_preliminary_source=True,preliminary_negative_cases=len(probe['rejected']),native_constructor_argument_expressions_exact=True,native_AST_only_shared_diagnostic_factory_and_exact_byte_save=True,supervisor_AST_only_v3_grant_literal=True,preservation=preserved,native_or_core_imports=False,behavioral_rerun=False)
p=ROOT/'artifacts/t9-cpu-recovery/c1-worker-implementation/science-serializer-frozen-v5-pins.json'
with p.open('x') as f:json.dump(result,f,indent=2,sort_keys=True);f.write('\n')
print(json.dumps(result,sort_keys=True))
