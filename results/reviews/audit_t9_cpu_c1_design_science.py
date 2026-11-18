"""Static C1 design/primary-source pin and constructor AST checks. No native imports."""
from pathlib import Path
import ast,hashlib,json
ROOT=Path(__file__).resolve().parents[2]
def S(b):return hashlib.sha256(b).hexdigest()
def load(p):return json.loads((ROOT/p).read_bytes())
def main():
    path='results/reviews/t9_cpu_c1_trainer_design_v2.json';raw=(ROOT/path).read_bytes();assert S(raw)=='9df97821119a20c7564409ac15b472ad85e015565952ddabc129796c7e3fbc93';d=json.loads(raw)
    for pins in (d['inputs_sha256'],d['pinned_runtime_source_sha256']):
        for p,h in pins.items():assert S((ROOT/p).read_bytes())==h,p
    site=ROOT/'.venv-t9-cpu-recovery/lib/python3.13/site-packages'
    old=load('artifacts/judge-fixtures/s1/implementation/handoff.json')['all_packaged_source_sha256'];assert len(old)==58
    for p,h in old.items():assert S((site/p.removeprefix('src/')).read_bytes())==h,p
    allowed=set()
    for path,clsname in [('trl/trainer/grpo_config.py','GRPOConfig'),('transformers/training_args.py','TrainingArguments')]:
        tree=ast.parse((site/path).read_bytes());cls=next(x for x in tree.body if isinstance(x,ast.ClassDef)and x.name==clsname)
        allowed.update(n.target.id for n in cls.body if isinstance(n,ast.AnnAssign)and isinstance(n.target,ast.Name))
    kwargs=d['fixed_training']['GRPOConfig_constructor_proposal'];assert len(kwargs)==57 and set(kwargs)<=allowed
    tree=ast.parse((site/'transformers/generation/configuration_utils.py').read_bytes());cls=next(x for x in tree.body if isinstance(x,ast.ClassDef)and x.name=='GenerationConfig');init=next(x for x in cls.body if isinstance(x,ast.FunctionDef)and x.name=='__init__')
    defaults={}
    for n in ast.walk(init):
        if not(isinstance(n,ast.Assign)and len(n.targets)==1 and isinstance(n.targets[0],ast.Attribute)and isinstance(n.targets[0].value,ast.Name)and n.targets[0].value.id=='self'):continue
        v=n.value
        if isinstance(v,ast.Call)and isinstance(v.func,ast.Attribute)and isinstance(v.func.value,ast.Name)and v.func.value.id=='kwargs'and v.func.attr=='pop'and len(v.args)==2:v=v.args[1]
        try:defaults[n.targets[0].attr]=ast.literal_eval(v)
        except(ValueError,TypeError):pass
    resolved=defaults|kwargs['generation_kwargs']|{'transformers_version':'4.57.6'};expected=d['generation']['full_ctor_to_dict_fields'];assert len(expected)==67
    for k,v in expected.items():assert json.dumps(v,sort_keys=True)==json.dumps(resolved[k],sort_keys=True),(k,v,resolved.get(k))
    public=d['public_task'];assert public['root']=='artifacts/t6b/software-wheel-reviewed'and public['expected_purpose']=='software_validation'
    with(ROOT/public['root']/'public_train.jsonl').open('rb')as f:first=json.loads(f.readline())
    assert first['example_id']==public['fixed_example_id']and first['problem']==public['public_problem']and first['prompt']==public['prompt_ascii']
    prompt=first['prompt'].encode('ascii');assert len(prompt)==public['prompt_bytes']==1618 and S(prompt)==public['prompt_sha256']
    assert kwargs['max_prompt_length']==2048 and len(prompt)+8<4096
    assert kwargs['shuffle_dataset']is False and kwargs['seed']==20261201 and kwargs['data_seed']==20261202
    extras=['accelerate/utils/random.py','accelerate/data_loader.py','torch/utils/data/dataloader.py']
    return dict(status='static_checks_passed_with_separate_seed_protocol_finding',design_sha256=S(raw),input_pins=27,runtime_source_pins=15,installed_accepted_core_sources=58,GRPO_constructor_names=57,GenerationConfig_fields=67,software_public_row_only=0,prompt_ASCII_bytes=1618,additional_read_primary_source_sha256={str((site/p).relative_to(ROOT)):S((site/p).read_bytes())for p in extras},native_imports=False,source_or_model_execution=False)
if __name__=='__main__':print(json.dumps(main(),indent=2,sort_keys=True))
