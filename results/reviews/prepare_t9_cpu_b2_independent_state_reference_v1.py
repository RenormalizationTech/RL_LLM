"""Independent B2 schema/context literals; stdlib only, not product/restore code."""
import copy
import hashlib
import json
import math
from pathlib import Path
import sys
ROOT=Path('/home/angkunwu/Documents/RL_LLM')
OUT=ROOT/'artifacts/t9-cpu-recovery/b2-independent-state-reference-v1'
SUMMARY=ROOT/'results/reviews/t9_cpu_b2_independent_state_reference_v1.json'
C0=ROOT/'artifacts/t9-cpu-recovery/native-layouts-v1/probe-rng-step0.json'
PROFILE_REF=ROOT/'results/reviews/t9_cpu_b1_independent_profile_reference_v1.json'
PHASE=ROOT/'results/reviews/t9_cpu_b2_state_phase_proposal_v1.json'
REVIEW=ROOT/'results/reviews/t9_cpu_b2_state_phase_science_review_v1.json'
FIELDS=['next_update_index','selection_cursor','rollout_calls','scripted_provider_calls','trainer_global_step','trainer_private_step','num_input_tokens_seen','scheduler_steps','optimizer_steps']
def C(v):return json.dumps(v,sort_keys=True,separators=(',',':'),ensure_ascii=True,allow_nan=False).encode('ascii')
def sha(b):return hashlib.sha256(b).hexdigest()
def ref(b):return dict(bytes=len(b),sha256=sha(b))
def save(name,b):
    assert type(b) is bytes and 0<len(b)<=131072
    with (OUT/name).open('xb') as f:f.write(b)
    return dict(path=name,**ref(b))
def exactint(v,low,high):assert type(v) is int and low<=v<=high

def profile(mode,K,source='1'*64):
    return dict(protocol='t9cpu-profile-context2048-v1',mode=mode,K=K,source_sha256={'source.py':source},runtime_sha256={'runtime.py':'2'*64})
def cursor(mode,K,phase,s):
    calls=s+int(phase=='rollout_reserved')
    return dict(schema_version=3,kind='t9cpu_cursor_v3',next_update_index=s,selection_cursor=s,rollout_calls=calls,scripted_provider_calls=calls if mode=='scripted' else 0,trainer_global_step=s,trainer_private_step=s,num_input_tokens_seen=s*(4*K)*4,scheduler_steps=s,optimizer_steps=s)
def ctx(mode,K,phase,s,cur=None):
    return dict(protocol='t9cpu-state-context2048-v1',phase=phase,logical_step=s,profile_context=profile(mode,K),expected_cursor=cursor(mode,K,phase,s) if cur is None else cur)
def digest(context):return sha(b't9cpu-state-context2048-v1\0'+C(context))

def check_context(c):
    assert set(c)=={'protocol','phase','logical_step','profile_context','expected_cursor'}
    assert c['protocol']=='t9cpu-state-context2048-v1' and type(c['phase']) is str and c['phase'] in ('stable','rollout_reserved')
    phase=c['phase'];s=c['logical_step'];exactint(s,0,3 if phase=='stable' else 2)
    p=c['profile_context'];assert set(p)=={'protocol','mode','K','source_sha256','runtime_sha256'} and p['protocol']=='t9cpu-profile-context2048-v1'
    assert type(p['mode']) is str and p['mode'] in ('scripted','sampled');exactint(p['K'],1,2)
    v=c['expected_cursor'];assert set(v)=={'schema_version','kind',*FIELDS};assert type(v['schema_version']) is int and v['schema_version']==3 and v['kind']=='t9cpu_cursor_v3'
    for k in FIELDS:exactint(v[k],0,100000)
    for k in ('next_update_index','selection_cursor','trainer_global_step','trainer_private_step','optimizer_steps','scheduler_steps'):assert v[k]==s
    n=s+int(phase=='rollout_reserved');assert v['rollout_calls']==n and v['scripted_provider_calls']==(n if p['mode']=='scripted' else 0)
    # This external expected count belongs only to the pure 3prompt+1EOS fixture.
    assert v['num_input_tokens_seen']==s*(4*p['K'])*4

def finitehex(x):assert type(x) is str and len(x)<=64 and math.isfinite(float.fromhex(x)) and float.fromhex(x).hex()==x

def check_rng(v):
    assert set(v)=={'schema_version','kind','python','numpy','torch_cpu','selection','explicit_generators'} and type(v['schema_version']) is int and v['schema_version']==3 and v['kind']=='t9cpu_rng_v3'
    p=v['python'];assert set(p)=={'version','mt_state','gauss_hex_or_null'};exactint(p['version'],3,3);assert type(p['mt_state']) is list and len(p['mt_state'])==625
    for n in p['mt_state'][:624]:exactint(n,0,2**32-1)
    exactint(p['mt_state'][624],0,624)
    if p['gauss_hex_or_null'] is not None:finitehex(p['gauss_hex_or_null'])
    n=v['numpy'];assert set(n)=={'algorithm','keys','position','has_gauss','cached_gauss_hex'} and n['algorithm']=='MT19937' and type(n['keys']) is list and len(n['keys'])==624
    for x in n['keys']:exactint(x,0,2**32-1)
    exactint(n['position'],0,624);exactint(n['has_gauss'],0,1);finitehex(n['cached_gauss_hex'])
    t=v['torch_cpu'];assert type(t) is dict and set(t)=={'device','state_u8'} and t['device']=='cpu' and type(t['state_u8']) is list and len(t['state_u8'])==5056
    for x in t['state_u8']:exactint(x,0,255)
    s=v['selection'];assert type(s) is dict and set(s)=={'generator_state','mode','rng_role','seed_consumed','shuffle'}
    assert s['generator_state'] is None and s['mode']=='fixed_indexed' and s['rng_role']=='none' and s['seed_consumed'] is False and s['shuffle'] is False
    assert type(v['explicit_generators']) is list and v['explicit_generators']==[]

def main():
    assert not OUT.exists() and not SUMMARY.exists()
    assert not any(n.split('.')[0] in {'torch','numpy','transformers','trl','peft','cmt_rl','cmt_verifier'} for n in sys.modules)
    OUT.mkdir();sources={str(p.relative_to(ROOT)):sha(p.read_bytes()) for p in [C0,PROFILE_REF,PHASE,REVIEW]}
    c0=json.loads(C0.read_bytes());rng={k:copy.deepcopy(c0[k]) for k in ['python','numpy','torch_cpu']}
    rng.update(schema_version=3,kind='t9cpu_rng_v3',selection=dict(generator_state=None,mode='fixed_indexed',rng_role='none',seed_consumed=False,shuffle=False),explicit_generators=[]);check_rng(rng)
    rng_file=save('rng-v3.canonical.json',C(rng));profiles=json.loads(PROFILE_REF.read_bytes())
    spec=dict(schema_version=1,protocol='independent-b2-state-reference-contract-v1',JSON='CanonicalASCII sorted keys compact separators no newline allow_nanFalse; exact closed fields/types, no bool/int coercion; byte refs SHA256(raw). New product code must implement independently.',state_context_projection=dict(fields=['protocol','phase','logical_step','profile_context','expected_cursor'],protocol='t9cpu-state-context2048-v1',profile_context_fields=['protocol','mode','K','source_sha256','runtime_sha256'],profile_context_protocol='t9cpu-profile-context2048-v1',expected_cursor='Decoded canonical cursor OBJECT, not byte string, raw hash or self-reference; original expected_cursor bytes must themselves be canonical.',digest='SHA256(ASCII(t9cpu-state-context2048-v1)+literalNUL+canonical(projection))',profile_context_digest='SHA256(ASCII(t9cpu-profile-context2048-v1)+literalNUL+canonical(profile_context object))'),cursor=dict(fields=['schema_version','kind',*FIELDS],schema_version=3,kind='t9cpu_cursor_v3',counter_bounds='exact integers0..100000',stable='s0..3; update/selection/global/private/optimizer/scheduler=s; rollout_calls=s; provider_calls=s scripted,0 sampled',rollout_reserved='s0..2; same parent counters=s; rollout_calls=s+1; provider_calls=s+1 scripted,0 sampled; only COMPLETE retained original batch qualifies',tokens='External literal fixture expects active3prompt+1EOS per slot, so committed total4*B*s. Reserved retains parent total. This is NOT a generic cursor-validation formula: actual runtime totals derive from verified original masks.',terminal='stable3 allowed; reserved3 rejects; no fourth selection'),rng=dict(fields=['schema_version','kind','python','numpy','torch_cpu','selection','explicit_generators'],schema_version=3,kind='t9cpu_rng_v3',python='exact version3,625MT entries/624uint32+cursor0..624,finite canonical hex-or-null gauss',numpy='MT19937,624uint32,cursor0..624,has_gauss exact0|1,finite canonical hex cache',torch_cpu='exact device cpu/list5056uint8',selection=rng['selection'],explicit_generators=[],provenance='Borrow only literal global state arrays from C0step0; omit legacy sampler under NEW fixed-indexed fixture semantics. No claim these phases were executed or that syntactically valid states restore correctly.'),checkpoint='Requires stable phase AND full profile context equality including external source/runtime claims; never normative mode/K hash alone. B2 static acceptance remains graph/native/restore/training unassessed/false.',limits=dict(state_json_bytes=1048576,context_expected_cursor_bytes=4096,depth=12,integer_digits=20,torch_bytes=5056,arrays=16384,object_count=256,string_value_chars=256,fixture_file_bytes=131072,fixture_aggregate_bytes=2097152),authority='No native compatibility, model trajectory, checkpoint graph or restore authority; dummy provenance claims remain dummy.')
    schema_file=save('schema-and-projections.json',C(spec));cases=[]
    for mode in ('scripted','sampled'):
        for K in (1,2):
            pref=next(p for p in profiles['expected_profiles'] if p['mode']==mode and p['K']==K)
            for phase,steps in [('stable',range(4)),('rollout_reserved',range(3))]:
                for s in steps:
                    name=f'{mode}-K{K}-{phase}-s{s}';context=ctx(mode,K,phase,s);check_context(context)
                    cfile=save(name+'.context.json',C(context));vfile=save(name+'.cursor.json',C(context['expected_cursor']))
                    cases.append(dict(case_id=name,mode=mode,K=K,B=4*K,phase=phase,logical_step=s,context=cfile,context_sha256=digest(context),profile_context_sha256=sha(b't9cpu-profile-context2048-v1\0'+C(context['profile_context'])),normative_profile_sha256=pref['profile']['sha256'],expected_cursor=vfile,rng=rng_file,syntax_admitted=True,stable_checkpoint_context_admitted=phase=='stable'))
    assert len(cases)==28 and len({x['context_sha256'] for x in cases})==28
    negatives=[]
    def negative(name,body,target,rule):
        try:(check_context if target=='state_context' else check_rng)(body)
        except (AssertionError,TypeError,KeyError):pass
        else:raise AssertionError('bad literal admitted:'+name)
        negatives.append(dict(case_id=name,target=target,body=save(name+'.json',C(body)),admitted=False,expected_rule=rule))
    negative('reserved-step3',ctx('scripted',1,'rollout_reserved',3),'state_context','reserved step0..2')
    v=ctx('scripted',1,'rollout_reserved',0);v['expected_cursor']['scripted_provider_calls']=0;negative('scripted-provider-count',v,'state_context','provider_calls=s+1')
    v=ctx('sampled',2,'rollout_reserved',1);v['expected_cursor']['scripted_provider_calls']=1;negative('sampled-provider-count',v,'state_context','sampled provider_calls0')
    v=ctx('scripted',1,'stable',1);v['expected_cursor']['rollout_calls']=2;negative('stable-reserved-cursor-conflict',v,'state_context','stable rollout_calls=s')
    v=ctx('sampled',2,'rollout_reserved',1);v['expected_cursor']['selection_cursor']=2;negative('reserved-selection-advanced',v,'state_context','selection stays parent s')
    v=ctx('sampled',1,'stable',0);v['logical_step']=False;negative('boolean-step',v,'state_context','exact integer step')
    v=ctx('sampled',1,'stable',0);v.pop('phase');negative('missing-phase',v,'state_context','closed context phase required')
    for name,key,value in [('selection-null','selection',None),('explicit-generators-null','explicit_generators',None),('torch-null','torch_cpu',None)]:
        v=copy.deepcopy(rng);v[key]=value;negative(name,v,'rng','explicit fixed-indexed closed RNG roles')
    v=copy.deepcopy(rng);v['selection']['generator_state']={};negative('fake-selection-stream',v,'rng','absent stream is null')
    v=copy.deepcopy(rng);v['sampler_torch_cpu']=copy.deepcopy(c0['sampler_torch_cpu']);negative('legacy-sampler-extra',v,'rng','v3 closed fields reject legacy unused sampler')
    trusted=ctx('sampled',1,'stable',0);foreign=copy.deepcopy(trusted);foreign['profile_context']['source_sha256']['source.py']='3'*64;check_context(foreign)
    assert digest(trusted)!=digest(foreign)
    pair=dict(config_profile_context=trusted['profile_context'],state_context=foreign,standalone_state_context_syntax_admitted=True,checkpoint_binding_admitted=False,reason='Full profile claims differ even though mode/K/normative profile are identical; supplied external context alone is not provenance.')
    negatives.append(dict(case_id='foreign-full-profile-context',target='checkpoint_context_binding',body=save('foreign-full-profile-context.json',C(pair)),admitted=False,expected_rule='state.profile_context equals config.profile_context including claims'))
    script=Path(__file__).read_bytes();save('prepare_reference.py',script)
    manifest=dict(schema_version=1,status='independent_B2_state_context_goldens',schema=schema_file,sources_sha256=sources,shared_rng=rng_file,cases=cases,negatives=negatives,scope='Pure bytes only; no native/product imports, actual job prompts, executed phase histories, graph/restore authority. Read-only runtime/profile claims are dummy.')
    manifest_ref=save('manifest.json',C(manifest));files={p.name:ref(p.read_bytes()) for p in sorted(OUT.iterdir())};total=sum(v['bytes'] for v in files.values());assert total<=2097152
    summary=dict(schema_version=1,status='frozen_independent_B2_schema_context_hash_goldens',root=str(OUT.relative_to(ROOT)),script_sha256=sha(script),manifest=manifest_ref,files=files,inputs_sha256=sources,valid_contexts=28,stable_contexts=16,reserved_contexts=12,negative_cases=len(negatives),aggregate_bytes=total,context_projection_schema='schema-and-projections.json',RNG_syntax_only=True,native_compatibility_claim=False,restore_claim=False,source_implementation=False)
    with SUMMARY.open('x') as f:json.dump(summary,f,indent=2,sort_keys=True);f.write('\n')
    print(json.dumps(dict(summary=str(SUMMARY),sha256=sha(SUMMARY.read_bytes()),valid_contexts=28,negative_cases=len(negatives),aggregate_bytes=total)))
if __name__=='__main__':main()
