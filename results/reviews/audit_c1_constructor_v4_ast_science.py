"""Pure stdlib exact AST/pin proof for the narrow constructor revision."""
import ast
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
ROOT=Path.cwd()
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
hp=ROOT/'artifacts/t9-cpu-recovery/c1-worker-implementation/handoff-v4.json';h=json.loads(hp.read_bytes());checks={}
for field in ['input_sha256','source_sha256','source_snapshot_sha256','evidence_sha256','runtime_source_sha256']:
    bad=[p for p,s in h[field].items() if sha(ROOT/p)!=s];assert not bad,(field,bad)
    checks[field]={'count':len(h[field]),'mismatches':bad}
oldroot=ROOT/'artifacts/t9-cpu-recovery/c1-worker-implementation/source-final-v5'
old=ast.parse((oldroot/'tools/t9_cpu_recovery/c1_trainer_probe.py').read_bytes());new=ast.parse((ROOT/'tools/t9_cpu_recovery/c1_trainer_probe.py').read_bytes())
fun=lambda t,n:copy.deepcopy(next(x for x in t.body if isinstance(x,ast.FunctionDef) and x.name==n))
def trim(f):
    out=[]
    for n in f.body:
        if isinstance(n,ast.ImportFrom) and n.module in ('cmt_rl.judge_cache_contracts','cmt_rl.judge_contracts','cmt_rl.reward_ledger_contracts'):
            n.names=[a for a in n.names if a.name not in ('RetryPolicy','FrozenJudgeSpec','RewardPolicy')]
            if not n.names:continue
        if isinstance(n,ast.Assign):
            names=set()
            for t in n.targets:
                if isinstance(t,ast.Name):names.add(t.id)
                elif isinstance(t,ast.Tuple):names.update(v.id for v in t.elts if isinstance(v,ast.Name))
            if names and names<={'unused','judge_spec','policy'}:continue
        out.append(n)
    f.body=out;return ast.dump(f,include_attributes=False)
assert trim(fun(old,'_native_work'))==trim(fun(new,'_native_work'))
# Evaluate only frozen original metadata assignments with inert capturing constructors.
class FakeSpec:
    @staticmethod
    def from_options(**kw):return kw
namespace={'FrozenJudgeSpec':FakeSpec,'digest':lambda b:hashlib.sha256(b).hexdigest(),'RetryPolicy':lambda **kw:kw,'RewardPolicy':lambda **kw:kw}
for n in fun(old,'_native_work').body:
    if isinstance(n,ast.Assign) and len(n.targets)==1 and isinstance(n.targets[0],ast.Name) and n.targets[0].id in ('unused','judge_spec','policy'):
        exec(compile(ast.fix_missing_locations(ast.Module(body=[n],type_ignores=[])),'<metadata-only>','exec'),namespace)
workerpath=ROOT/'tools/t9_cpu_recovery/c1_trainer_probe.py';sp=importlib.util.spec_from_file_location('c1_v4_packet_only',workerpath);w=importlib.util.module_from_spec(sp);sys.modules[sp.name]=w;sp.loader.exec_module(w)
packet=w.mock_reward_constructor_packet();oldspec=namespace['judge_spec'];assert oldspec['parameters']=={};oldspec['parameters']={'stream':False};assert oldspec==packet['spec_options']
oldpolicy=namespace['policy'];assert oldpolicy['retry_policy']==packet['retry_options'];assert {k:v for k,v in oldpolicy.items() if k not in ('spec','retry_policy')}==packet['policy_options']
# Supervisor semantics changed only the prospective grant path literal.
a=(oldroot/'tools/t9_cpu_recovery/run_c1_trainer_probe.py').read_text().replace('t9_cpu_c1_execution_approval.json','t9_cpu_c1_execution_approval_v2.json');b=(ROOT/'tools/t9_cpu_recovery/run_c1_trainer_probe.py').read_text();assert ast.dump(ast.parse(a),include_attributes=False)==ast.dump(ast.parse(b),include_attributes=False)
failed=json.loads((ROOT/'results/reviews/t9_cpu_c1_original_failure_science_review.json').read_bytes())
for p,ref in failed['evidence_sha256'].items():assert sha(ROOT/p)==ref['sha256'] and (ROOT/p).stat().st_size==ref['bytes']
oldhandoff=json.loads((ROOT/'artifacts/t9-cpu-recovery/c1-worker-implementation/handoff-v3.json').read_bytes());assert all(sha(ROOT/p)==s for p,s in oldhandoff['source_snapshot_sha256'].items())
core=json.loads((ROOT/'artifacts/judge-fixtures/s1/implementation/handoff.json').read_bytes());site=ROOT/'.venv-t9-cpu-recovery/lib/python3.13/site-packages';assert all(sha(site/p.removeprefix('src/'))==s for p,s in core['all_packaged_source_sha256'].items())
assert (site/'cmt_rl/py.typed').read_bytes()==(ROOT/'src/cmt_rl/py.typed').read_bytes() and (site/'cmt_verifier/py.typed').read_bytes()==(ROOT/'src/cmt_verifier/py.typed').read_bytes()
assert not any(n.split('.')[0] in {'torch','numpy','transformers','trl','peft','datasets','cmt_rl','cmt_verifier'} for n in sys.modules)
result=dict(status='passed',handoff_sha256=sha(hp),pin_checks=checks,native_work_AST_exact_after_metadata_extraction=True,constructor_spec_diff_only_stream_false=True,policy_retry_and_zero_budget_unchanged=True,supervisor_AST_only_fresh_gate_path=True,old_failure_files_unchanged=len(failed['evidence_sha256']),old_source_snapshots_unchanged=4,installed_core_unchanged=58,typing_markers=2,native_or_core_imports=False)
p=ROOT/'artifacts/t9-cpu-recovery/c1-worker-implementation/science-constructor-v4-ast-pins.json'
with p.open('x') as f:json.dump(result,f,indent=2,sort_keys=True);f.write('\n')
print(json.dumps(result,sort_keys=True))
