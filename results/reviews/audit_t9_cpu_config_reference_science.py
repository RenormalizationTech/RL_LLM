"""Independent stdlib-only fixed-profile/golden checks; no preparer/product imports."""
from pathlib import Path
import hashlib
import json

ROOT = Path(__file__).resolve().parents[2]
def C(v):
    return json.dumps(v,sort_keys=True,separators=(',',':'),ensure_ascii=True,allow_nan=False).encode()
def S(b): return hashlib.sha256(b).hexdigest()
def load(p): return json.loads((ROOT/p).read_bytes())
def hexes(v):
    if type(v) is float: return v.hex()
    if type(v) is dict: return {k:hexes(x) for k,x in v.items()}
    if type(v) is list: return [hexes(x) for x in v]
    return v

def main():
    design=load('results/reviews/t9_cpu_s1c_config_design.json');ref=load('results/reviews/t9_cpu_config_reference.json')
    for pins in (design['inputs_sha256'],ref['input_sha256']):
        for p,h in pins.items(): assert S((ROOT/p).read_bytes())==h,p
    assert S((ROOT/'results/reviews/prepare_t9_cpu_config_reference.py').read_bytes())==ref['generator_sha256']
    raw=(ROOT/ref['profile_path']).read_bytes();profile=json.loads(raw)
    assert C(profile)==raw and len(raw)==ref['profile_bytes']==4023 and S(raw)==ref['profile_sha256']
    generation=load('results/reviews/t9_cpu_generation_token_authority_addendum.json')['C1_C3_GenerationConfig_exact_overrides']
    model=load('artifacts/t9-cpu-recovery/native-layouts-v1/report.json')['model_config'] | {'attention_implementation':'eager'}
    v2=load('results/reviews/t9a_cpu_compatibility_recovery_design_v2.json')['fixed_model_and_training_proposal']
    for k,v in v2['model'].items(): assert C(hexes(v))==C(profile['model'][k]),k
    expected={
      'schema_version':2,'kind':'t9cpu_config_v2','model':hexes(model),
      'lora':{'r':2,'alpha':4,'dropout':0.0,'target_modules':['q_proj','v_proj'],'bias':'none','task_type':'CAUSAL_LM','init_lora_weights':True,'use_dora':False,'use_rslora':False,'lora_bias':False,'modules_to_save':None,'test_initial_B':.15},
      'optimizer':{'kind':'AdamW','lr':.003,'betas':[.9,.999],'eps':1e-8,'weight_decay':0.0,'amsgrad':False,'foreach':False,'fused':False,'maximize':False,'capturable':False,'differentiable':False,'decoupled_weight_decay':True,'parameter_groups':1,'parameter_order':'sorted_full_trainable_names'},
      'scheduler':{'kind':'StepLR','step_size':1,'gamma':.8,'last_epoch_constructor':-1},
      'grpo':{'G':4,'K_primary':1,'K_barrier':2,'B_max':8,'max_prompt_tokens':1024,'scripted_completion_cap':256,'sampled_completion_cap':8,'train_updates':3,'gradient_accumulation_steps':1,'steps_per_generation':1,'num_iterations':1,'processes':1,'asynchronous_rollouts':False,'vllm':False,'loss_type':'grpo','scale_rewards':'group','epsilon':.2,'importance_sampling_level':'token','temperature':1.0,'beta':.04,'beta_loss_controls':[0.0,.04],'max_grad_norm':1.0,'mask_truncated_completions':False,'generation_config':generation,'generation_call_overrides':{'disable_compile':True}},
      'tokenizer':{'kind':'ascii-wordlevel-v1','normalizer':None,'split_pattern':'[\\s\\S]','split_behavior':'isolated','decoder':'Fuse','postprocessor':None,'special_tokens':{'PAD':{'text':'<pad>','id':0},'EOS':{'text':'<eos>','id':1},'UNK':{'text':'<unk>','id':2}},'alphabet_codepoints':[9,10,13]+list(range(32,127)),'first_character_id':3,'vocab_size':101,'prompt_padding_side':'left','completion_padding_side':'right','decode_skip_special_tokens':True,'clean_up_tokenization_spaces':False,'automatic_BOS_EOS':False},
      'seeds':{'model':20261130,'training':20261201,'sampler':20261202}}
    assert C(hexes(expected))==raw
    assert len(profile['tokenizer']['alphabet_codepoints'])+3==101
    for vector in ref['vectors']:
        context=vector['context'];b=(ROOT/vector['path']).read_bytes()
        assert set(context)=={'protocol','source_sha256','runtime_sha256'}
        assert context['protocol']=='t9cpu-config-context-v1'
        assert S(b)==vector['sha256'] and len(b)==vector['bytes']==4229
        expected_config=profile|{k:context[k] for k in ('source_sha256','runtime_sha256')}
        assert C(expected_config)==b
        assert S(b't9cpu-config-context-v1\0'+C(context))==vector['context_sha256']
    first,second=[json.loads((ROOT/v['path']).read_bytes()) for v in ref['vectors']]
    assert first.keys()==second.keys()
    assert [k for k in first if C(first[k])!=C(second[k])]==['runtime_sha256']
    return {'status':'passed','profile_bytes':len(raw),'profile_sha256':S(raw),'config_vectors':2,'context_vectors':2,'profile_top_fields':sorted(profile),'native_imports':False,'generator_or_product_imports':False}
if __name__=='__main__': print(json.dumps(main(),indent=2,sort_keys=True))
