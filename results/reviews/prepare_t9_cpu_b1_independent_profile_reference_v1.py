"""Independent B1 profiles from frozen old4023/profile and C1 full67 fields.
No product module imports/function outputs are used to derive expected bytes.
"""
import copy
import hashlib
import json
from pathlib import Path
ROOT=Path('/home/angkunwu/Documents/RL_LLM')
OUT=ROOT/'artifacts/t9-cpu-recovery/b1-independent-profile-reference-v1'
OLD=ROOT/'artifacts/t9-cpu-recovery/config-reference-v1/profile.canonical.json'
C1=ROOT/'results/reviews/t9_cpu_c1_trainer_design_v4.json'
DESIGN=ROOT/'results/reviews/t9_cpu_c2_c3_extension_design_v2.json'
CATALOG=ROOT/'artifacts/t9-cpu-recovery/b1-implementation/profile-catalog.json'
def sha(raw):return hashlib.sha256(raw).hexdigest()
def C(x):return json.dumps(x,sort_keys=True,separators=(',',':'),ensure_ascii=True,allow_nan=False).encode()
def hexes(x):
    if type(x) is float:return x.hex()
    if type(x) is dict:return {k:hexes(v) for k,v in x.items()}
    if type(x) is list:return [hexes(v) for v in x]
    return x

def strict_equal(a,b):
    assert type(a) is type(b)
    if type(a) is dict:
        assert set(a)==set(b)
        for k in a:strict_equal(a[k],b[k])
    elif type(a) is list:
        assert len(a)==len(b)
        for x,y in zip(a,b):strict_equal(x,y)
    else:assert a==b

def main():
    assert not OUT.exists();OUT.mkdir()
    old_raw=OLD.read_bytes();old=json.loads(old_raw);assert len(old_raw)==4023
    c1=json.loads(C1.read_bytes());design=json.loads(DESIGN.read_bytes())
    assert design['decisions']['selection'].startswith('Fixed indexed [0,0,0]')
    assert len(c1['generation']['full_ctor_to_dict_fields'])==67
    expectations=[]
    for mode in ('scripted','sampled'):
        for K in (1,2):
            profile=copy.deepcopy(old);B=4*K;cap=256 if mode=='scripted' else 8
            profile.update(schema_version=3,kind='t9cpu_config_v3',protocol='t9cpu-config-profile2048-v1',mode=mode,K=K,B=B)
            profile['rng_roles']=dict(explicit_generators=[],global_streams=['python','numpy','torch_cpu'],schedule=[0,0,0],selection=dict(generator_state=None,mode='fixed_indexed',rng_role='none',seed_consumed=False,shuffle=False))
            profile['seeds']=dict(data_seed_configured_unused=old['seeds']['sampler'],model=old['seeds']['model'],training=old['seeds']['training'])
            g=profile['grpo'];assert (g.pop('K_primary'),g.pop('K_barrier'))==(1,2)
            g.update(B=B,K=K,generation_batch_size=B,per_device_train_batch_size=B,max_prompt_tokens=2048,max_completion_length=cap)
            g['generation_config']=hexes(copy.deepcopy(c1['generation']['full_ctor_to_dict_fields']));g['generation_config']['max_new_tokens']=cap
            config=copy.deepcopy(profile);config.update(source_sha256={'source.py':'1'*64},runtime_sha256={'runtime.py':'2'*64})
            entry=dict(mode=mode,K=K,B=B,cap=cap,tokenizer_sha256=sha(C(profile['tokenizer'])))
            for kind,body in [('profile',profile),('dummy-config',config)]:
                name=f'{mode}-K{K}-{kind}.json';raw=C(body)
                with (OUT/name).open('xb') as f:f.write(raw)
                entry[kind]=dict(path=str((OUT/name).relative_to(ROOT)),bytes=len(raw),sha256=sha(raw))
            expectations.append(entry)
    # Compare only AFTER independent expected bytes are constructed and frozen.
    catalog=json.loads(CATALOG.read_bytes());assert len(catalog['profiles'])==4
    for entry in expectations:
        claim=next(x for x in catalog['profiles'] if (x['mode'],x['K'])==(entry['mode'],entry['K']))
        assert claim['B']==entry['B'] and claim['tokenizer_sha256']==entry['tokenizer_sha256']
        for kind,claimkey in [('profile','normative_profile'),('dummy-config','dummy_config')]:
            expected=(ROOT/entry[kind]['path']).read_bytes();actual=(ROOT/claim[claimkey]['path']).read_bytes()
            strict_equal(json.loads(expected),json.loads(actual));assert expected==actual
            assert dict(bytes=len(actual),sha256=sha(actual))=={k:claim[claimkey][k] for k in ('bytes','sha256')}
    script=Path(__file__).read_bytes()
    with (OUT/'prepare_reference.py').open('xb') as f:f.write(script)
    inputs={str(p.relative_to(ROOT)):sha(p.read_bytes()) for p in [OLD,C1,DESIGN]}
    result=dict(schema_version=1,status='four_independently_reconstructed_profiles_and_configs_match',inputs_sha256=inputs,script_sha256=sha(script),method='copy frozen old4023 normative primitives; replace only declared2048/mode/K/caps/RNG-role/version fields; replace partial old generation with pinned C1full67 fields using finite float.hex; compare target primitive types/bytes/hashes only after freezing expected bytes',expected_profiles=expectations,product_catalog_sha256=sha(CATALOG.read_bytes()),scope='Literal metadata/config bytes only; dummy provenance claims not actual runtime attestation; context-digest/API/source acceptance remains later frozen source review.',native_or_core_imports=False,product_function_calls=False,old1024_qualification=False)
    summary=ROOT/'results/reviews/t9_cpu_b1_independent_profile_reference_v1.json'
    with summary.open('x') as f:json.dump(result,f,indent=2,sort_keys=True);f.write('\n')
    print(json.dumps(dict(status=result['status'],summary=str(summary),summary_sha256=sha(summary.read_bytes()))))
if __name__=='__main__':main()
