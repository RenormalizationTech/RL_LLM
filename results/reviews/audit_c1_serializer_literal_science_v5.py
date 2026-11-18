"""Independent literal serializer checks, no native/core imports or actual run."""
import copy
from enum import Enum
import hashlib
import importlib.abc
import importlib.util
import json
from pathlib import Path
import sys
ROOT=Path.cwd()
class Block(importlib.abc.MetaPathFinder):
    def find_spec(self,name,path=None,target=None):
        if name.split('.')[0] in {'torch','numpy','transformers','trl','peft','datasets','safetensors','tokenizers','cmt_rl','cmt_verifier'}:
            raise RuntimeError('forbidden import:'+name)
sys.meta_path.insert(0,Block())
path=ROOT/'tools/t9_cpu_recovery/c1_trainer_probe.py';rawsrc=path.read_bytes();sp=importlib.util.spec_from_file_location('c1_serializer_science_v5',path);w=importlib.util.module_from_spec(sp);sys.modules[sp.name]=w;sp.loader.exec_module(w)
class Task(Enum): CAUSAL_LM='CAUSAL_LM'
design=json.load(open(ROOT/'results/reviews/t9_cpu_c1_trainer_design_v4.json'))
packet=dict(design_sha256='1'*64,model=dict(model_type='qwen3',id2label={0:'LABEL_0',1:'LABEL_1'},label2id={'LABEL_0':0,'LABEL_1':1},initializer_range=.02,rms_norm_eps=1e-6,rope_theta=10000.,pruned_heads={}),PEFT={'default':dict(r=2,lora_alpha=4,lora_dropout=0.,target_modules={'v_proj','q_proj'},task_type=Task.CAUSAL_LM)},GRPO=copy.deepcopy(design['fixed_training']['GRPOConfig_constructor_proposal']),tokenizer=copy.deepcopy(design['tokenizer_constructor']),generation=copy.deepcopy(design['generation']['full_ctor_to_dict_fields']),sorted_parameter_names=['literal-A','literal-B'],source_sha256={'source.py':'2'*64},native_runtime_versions={'torch':'2.9.1+cpu','transformers':'4.57.6'},never_submitted_judge_spec={'transport_kind':'mock','defaults_resolved':True,'parameters_json':'{"stream":false}','options_json':'{}'})
def canonical(v):return json.dumps(v,sort_keys=True,separators=(',',':'),ensure_ascii=True,allow_nan=False).encode()
def norm(v):
    if type(v) is float:return {'float_hex':v.hex()}
    if type(v) is dict:return {k:norm(x) for k,x in v.items()}
    if type(v) in (list,tuple):return [norm(x) for x in v]
    if type(v) is set:return sorted(v)
    if isinstance(v,Enum):return v.value
    return v
expected=copy.deepcopy(packet);expected['model']['id2label']={'encoding':'integer-label-entries-v1','entries':[[0,'LABEL_0'],[1,'LABEL_1']]}
expected.update(protocol='t9cpu-c1-observed-profile-v2',accepted_1024_profile_qualified=False,actual_optimizer_class='torch.optim.AdamW',actual_scheduler_class='torch.optim.lr_scheduler.StepLR',reference_mode='adapters-disabled-pristine-base')
expected_raw=canonical(norm(expected));before=copy.deepcopy(packet)
actual=w.actual_config_observation_bytes(**packet);assert actual==expected_raw and packet==before
observed=json.loads(actual);inverse=w.decode_model_label_entries(observed['model']['id2label']);assert tuple((type(k),k,v) for k,v in inverse.items())==((int,0,'LABEL_0'),(int,1,'LABEL_1'))
observed['model']['id2label']['entries'][0][1]='mutated';packet['generation']['max_new_tokens']=7
assert packet['model']['id2label']=={0:'LABEL_0',1:'LABEL_1'} and json.loads(actual)['generation']['max_new_tokens']==8
results={'complete_literal_packet_bytes':True,'exact_typed_label_inverse':True,'input_output_isolation':True};failures={}
def reject(name,fn,expected_prefix):
    try:fn()
    except w.MetadataError as exc:
        assert str(exc).startswith(expected_prefix),(name,str(exc));assert len(str(exc))<=240;failures[name]=str(exc)
    else:raise AssertionError('accepted negative:'+name)
for name,labels in [('bool-key',{False:'LABEL_0',1:'LABEL_1'}),('float-key',{0.0:'LABEL_0',1:'LABEL_1'}),('mixed-key',{0:'LABEL_0',1:'LABEL_1','0':'LABEL_0'}),('wrong-label',{0:'other',1:'LABEL_1'}),('missing-key',{0:'LABEL_0'})]:
    model=copy.deepcopy(before['model']);model['id2label']=labels;reject(name,lambda model=model:w.model_config_observation(model),'metadata_label_')
for component in ('model','PEFT','GRPO','tokenizer','generation','source_sha256','native_runtime_versions','never_submitted_judge_spec'):
    v=copy.deepcopy(before);v[component]['other']={0:'never stringify'}
    reject('integer-map-'+component,lambda v=v:w.actual_config_observation_bytes(**v),'metadata_key_type@$.'+component+'.other[key:int]')
reject('generic-int-map',lambda:w.normalize({0:'LABEL_0'}),'metadata_key_type@$[key:int]')
reject('nan-path',lambda:w.normalize({'GRPO':{'x':float('nan')}}),'nonfinite_metadata_float@$.GRPO.x')
reject('list-bound',lambda:w.normalize({'x':[0]*1025}),'metadata_container_bound@$.x')
reject('string-bound',lambda:w.normalize({'x':'a'*65537}),'metadata_string_bound@$.x')
v=0
for _ in range(18):v=[v]
reject('depth-bound',lambda:w.normalize(v),'metadata_structure_bound@')
assert not any(n.split('.')[0] in {'torch','numpy','transformers','trl','peft','cmt_rl','cmt_verifier'} for n in sys.modules)
out=ROOT/'artifacts/t9-cpu-recovery/c1-worker-implementation/science-serializer-preliminary-v5';out.mkdir(exist_ok=False)
for name,raw in [('reviewed-worker.py',rawsrc),('literal-expected.json',expected_raw),('literal-actual.json',actual),('probe.py',Path(__file__).read_bytes())]:
    with (out/name).open('xb') as f:f.write(raw)
report=dict(status='preliminary_literal_checks_passed_not_frozen_handoff_clearance',source_sha256=hashlib.sha256(rawsrc).hexdigest(),expected_sha256=hashlib.sha256(expected_raw).hexdigest(),positive=results,rejected=failures,native_or_core_imports=False,activity='No original execution, grant, DB, transport or worker-source edits; fixture components are literal/source-derived, not an observed full native config.')
with (out/'results.json').open('x') as f:json.dump(report,f,indent=2,sort_keys=True);f.write('\n')
print(json.dumps(dict(status=report['status'],source_sha256=report['source_sha256'],negative_cases=len(failures)),sort_keys=True))
