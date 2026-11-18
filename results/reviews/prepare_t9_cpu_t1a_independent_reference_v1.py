"""Independent literal T1a byte controls. Stdlib only; no product validators or imports."""
import copy
import hashlib
import json
import math
import pathlib
import struct

R=pathlib.Path('/home/angkunwu/Documents/RL_LLM')
OUT=R/'artifacts/t9-cpu-recovery/t1a-independent-reference-v1'
SPEC='results/reviews/t9_cpu_t1a_fixture_schema_proposal_v1.json'
ADD='results/reviews/t9_cpu_t1a_exact_packet_addendum_v2.json'
inputs={}
def H(raw):return hashlib.sha256(raw).hexdigest()
def C(x):return json.dumps(x,sort_keys=True,separators=(',',':'),ensure_ascii=True,allow_nan=False).encode()
def read(name):
    raw=(R/name).read_bytes(); inputs[name]=H(raw);return raw
def J(raw):return json.loads(raw)
def FR(raw):return dict(bytes=len(raw),sha256=H(raw))
def OR(kind,raw):return dict(**FR(raw),object_id=H(('rl-llm/t9cpu/'+kind.replace('_','-')+'/v2').encode()+b'\0'+raw))
spec=J(read(SPEC));add=J(read(ADD))
assert inputs[SPEC]=='c571bee3581236729c9c41e16f57d96c2e0467d0f879fbd7a39410a003a05f1b'
assert inputs[ADD]=='ecac8720584cfc28c0df8b3fa15ca8c9019f4bf828a22c486e30301de6b6db3e'
for n,s in spec['input_sha256'].items():assert H(read(n))==s
assert add['predecessor']['sha256']==inputs[SPEC]
for role,domain in [('context',b't9cpu-t1a-context2048-v1\0'),('inventory',b't9cpu-t1a-inventory2048-v1\0'),('view',b't9cpu-t1a-view2048-v1\0')]:assert bytes.fromhex(add['domains'][role+'_utf8_hex'])==domain

def tensor(items):
    header={};payload=b''
    for name,dt,shape,values in sorted(items):
        assert len(values)==math.prod(shape)
        raw=struct.pack('<'+('q' if dt=='I64' else 'f')*len(values),*values)
        header[name]=dict(dtype=dt,shape=shape,data_offsets=[len(payload),len(payload)+len(raw)])
        payload+=raw
    wire=C(header);wire+=b' '*((-len(wire))%8)
    return struct.pack('<Q',len(wire))+wire+payload

def semantic(raw):
    n=int.from_bytes(raw[:8],'little');hd=J(raw[8:8+n]);data=raw[8+n:];records=[]
    for name,e in sorted(hd.items()):
        a,b=e['data_offsets'];records.append(dict(name=name,dtype=e['dtype'],shape=e['shape'],data_sha256=H(data[a:b])))
    return H(b't9cpu-tensor-semantic-v1\0'+C(records))

run='t1a-fixture-v1'; alphabet=[9,10,13]+list(range(32,127));symbols={v+3:chr(cp) for v,cp in enumerate(alphabet)}
task_source_raw=read('artifacts/t9-cpu-recovery/c1-native-trainer-v4/public-task.json');task=J(task_source_raw);task_raw=C(task)
prompt=task['prompt'].encode('ascii');assert len(prompt)==1618
dataset_group=J(read('results/reviews/t9_cpu_c1_trainer_design_v4.json'))['public_task']['fixed_dataset_leakage_group_id']
contract_raw=C(task['answer_contract']);prompt_ids=[alphabet.index(b)+3 for b in prompt]
public=dict(task_json_ref=FR(task_raw),prompt_utf8_ref=FR(prompt),answer_contract_json_ref=FR(contract_raw),example_id=task['example_id'],purpose=task['purpose'],partition=task['partition'],development_role=task['development_role'])
assert public['purpose']=='software_validation'
rng=read('artifacts/t9-cpu-recovery/b2-independent-state-reference-v1/rng-v3.canonical.json');assert rng==C(J(rng))
base=read('artifacts/t9-cpu-recovery/native-layouts-v1/probe-base.safetensors');base_sha=semantic(base)
assert base_sha=='38a022759a30f7f3ce76ebf42b833763e3ffe13ff5a771859f1fe54d3386f6ea'
adapters=[read(f'artifacts/t9-cpu-recovery/native-layouts-v1/probe-adapter-step{s}.safetensors') for s in range(4)]
opts=[read(f'artifacts/t9-cpu-recovery/native-layouts-v1/probe-optimizer-step{s}.safetensors') for s in range(4)]
opt_template=J(read('artifacts/t9-cpu-recovery/checkpoint-reference-v1/step0/optimizer.json'))
scheduler_template=J(read('artifacts/t9-cpu-recovery/checkpoint-reference-v1/step0/scheduler.json'))
core_handoff_sha=H(read('artifacts/t8a2/g4/handoff.json'))
profiles={};configs={}
for mode,K in [('sampled',1),('sampled',2),('scripted',1)]:
    key=(mode,K);profiles[key]=J(read(f'artifacts/t9-cpu-recovery/b1-independent-profile-reference-v1/{mode}-K{K}-profile.json'))
    configs[key]=read(f'artifacts/t9-cpu-recovery/b1-independent-profile-reference-v1/{mode}-K{K}-dummy-config.json')
    assert all(J(configs[key])[name]==profiles[key][name] for name in profiles[key] if name not in ('protocol','kind','schema_version'))

# Immutable content-addressed raw pool. Fixture paths are transport metadata, not runtime identity.
blobs={}
def blob(raw):
    assert type(raw) is bytes
    dig=H(raw);assert dig not in blobs or blobs[dig]==raw;blobs[dig]=raw
    return {'path':'raw/'+dig+'.bin',**FR(raw)}
def node(kind,body,leaves):
    raw=C(body);return dict(kind=kind,ref=OR(kind,raw),raw=raw,leaves=leaves.copy())
def replaced(n,*,body=None,leaves=None,retain_claim=False):
    result=node(n['kind'],J(n['raw']) if body is None else body,n['leaves'] if leaves is None else leaves)
    if retain_claim:result['ref']=n['ref'].copy()
    return result

def cursor(s,mode,T,reserved=False):
    return dict(schema_version=3,kind='t9cpu_cursor_v3',next_update_index=s,selection_cursor=s,rollout_calls=s+int(reserved),scripted_provider_calls=(s+int(reserved)) if mode=='scripted' else 0,trainer_global_step=s,trainer_private_step=s,num_input_tokens_seen=T,optimizer_steps=s,scheduler_steps=s)

def lr(s):
    value=0.003
    for _ in range(s):value*=0.8
    return value.hex()

def checkpoint(step,mode,K,config,producer=None,adapter_override=None,T=0,bad_cursor=False):
    optimizer=copy.deepcopy(opt_template);optimizer['step_count']=step;optimizer['group']['lr_hex']=lr(step)
    scheduler=copy.deepcopy(scheduler_template);scheduler.update(last_epoch=step,_step_count=step+1,_last_lr_hex=[lr(step)])
    cur=cursor(step,mode,T)
    if bad_cursor:cur['rollout_calls']+=1
    leaves={'config.json':config,'base.safetensors':base,'adapter.safetensors':adapters[step] if adapter_override is None else adapter_override,'optimizer.safetensors':opts[step],'optimizer.json':C(optimizer),'scheduler.json':C(scheduler),'rng.json':rng,'cursor.json':C(cur)}
    policy=H(b't9cpu-policy-state-v1\0'+C(dict(config_sha256=H(config),base_tensor_sha256=base_sha,adapter_tensor_sha256=semantic(leaves['adapter.safetensors']))))
    body=dict(schema_version=2,kind='checkpoint',run_id=run,logical_step=step,policy_snapshot_sha256=policy,frozen_base_tensor_sha256=base_sha,reference_tensor_sha256=base_sha,files={k:FR(v) for k,v in leaves.items()},produced_by=producer)
    return node('checkpoint',body,leaves)

class Graph:
    def __init__(self,mode='sampled',K=1,foreign_config=False):
        self.mode=mode;self.K=K;self.B=4*K;self.nodes={}
        self.config=configs[(mode,K)]
        if foreign_config:
            data=J(self.config);data['source_sha256']['source.py']='3'*64;self.config=C(data)
        c=J(self.config)
        self.profile_context=dict(protocol='t9cpu-profile-context2048-v1',mode=mode,K=K,source_sha256={'source.py':'1'*64},runtime_sha256={'runtime.py':'2'*64})
        self.profile_context_sha=H(b't9cpu-profile-context2048-v1\0'+C(self.profile_context))
        self.source_claim_sha=H(b't9cpu-source-claims2048-v1\0'+C(dict(source_sha256=c['source_sha256'],runtime_sha256=c['runtime_sha256'],core_handoff_sha256=core_handoff_sha)))
        self.tokenizer_sha=H(C(profiles[(mode,K)]['tokenizer']))
        self.nodes['C0']=checkpoint(0,mode,K,self.config);self.intent=None;self.partial={}
    def intent_for(self,u,parent):
        p=J(parent['raw']);body=dict(schema_version=1,kind='t9cpu_generation_intent_v1',run_id=run,update_id=f'{run}.u{u}',parent_checkpoint=parent['ref'],profile_context_sha256=self.profile_context_sha,config_sha256=H(self.config),policy_snapshot_sha256=p['policy_snapshot_sha256'],tokenizer_sha256=self.tokenizer_sha,source_sha256=self.source_claim_sha,generation_mode=self.mode,K=self.K,G=4,reserved_indices=[0]*self.K,pre_generation_rng_ref=FR(rng))
        self.intent={'intent_raw':C(body),'pre_generation_rng_raw':rng}
    def core(self,u,wrong_prompt=False,wrong_completion=False,bad_stats=False):
        parent=self.nodes[f'C{u-1}'];p=J(parent['raw']);uid=f'{run}.u{u}';T=(u-1)*6487*self.K
        self.intent_for(u,parent)
        recipe=[[39,1,0,0,0,0,0,0],[0,2,40,1,0,0,0,0],[41,0,2,42,43,44,45,46],[1,0,0,0,0,0,0,0]]
        if self.mode=='scripted':recipe[2][-1]=1
        completion=recipe*self.K;masks=[];slots=[];tasks=[]
        pp=[prompt_ids.copy() for _ in range(self.B)]
        if wrong_prompt:pp[0][0]=3 if pp[0][0]!=3 else 4
        for i,row in enumerate(completion):
            length=row.index(1)+1 if 1 in row else 8;mask=[1]*length+[0]*(8-length);masks.append(mask)
            slots.append(dict(slot_index=i,raw_ascii=''.join(symbols[x] for x in row[:length] if x>=3),truncated=1 not in row,termination='eos' if 1 in row else 'length',generated_length=length))
            group=f'{uid}.g{i//4}';req=dict(schema_version=1,request_id=f'{uid}.r{i}',problem_id=task['example_id'],group_id=group,sample_id=f'{uid}.s{i}',answer_contract=task['answer_contract'])
            tasks.append(dict(slot_index=i,update_id=uid,slot_id=f'{uid}.p{i}',request_id=f'{uid}.r{i}',problem_id=task['example_id'],group_id=group,sample_id=f'{uid}.s{i}',public_task=task,format_request=req,dataset_leakage_group_id=dataset_group))
        assert sum(sum(m) for m in masks)==15*self.K
        if wrong_completion:slots[0]['raw_ascii']+='!'
        token=tensor([('prompt_ids','I64',[self.B,1618],sum(pp,[])),('prompt_mask','I64',[self.B,1618],[1]*(self.B*1618)),('completion_ids','I64',[self.B,8],sum(completion,[])),('completion_mask','I64',[self.B,8],sum(masks,[]))])
        old=[-.25 if z else 0. for m in masks for z in m];ref=[-.5 if z else 0. for m in masks for z in m]
        if bad_stats:old[2]=-.25
        stats=tensor([('old_per_token_logps','F32',[self.B,8],old),('ref_per_token_logps','F32',[self.B,8],ref)])
        leaves={'tasks.json':C(dict(schema_version=3,kind='t9cpu_tasks_v3',slots=tasks)),'tokens.safetensors':token,'completions.json':C(dict(schema_version=3,kind='t9cpu_completions_v3',slots=slots)),'stats.safetensors':stats,'rng-boundaries.json':C(dict(schema_version=3,kind='t9cpu_rng_boundaries_v3',pre_generation=J(rng),post_rollout=J(rng))),'sampler-boundaries.json':C(dict(schema_version=3,kind='t9cpu_selection_boundaries_v3',pre_generation=cursor(u-1,self.mode,T),post_rollout=cursor(u-1,self.mode,T,True),reserved_indices=[0]*self.K,next_commit_cursor=cursor(u,self.mode,T+6487*self.K)))}
        body=dict(schema_version=2,kind='rollout_core',run_id=run,update_id=uid,parent_checkpoint=parent['ref'],policy_snapshot_sha256=p['policy_snapshot_sha256'],config_sha256=H(self.config),tokenizer_sha256=self.tokenizer_sha,source_sha256=self.source_claim_sha,generation_mode=self.mode,K=self.K,G=4,files={k:FR(v) for k,v in leaves.items()})
        self.nodes[f'R{u}']=node('rollout_core',body,leaves)
    def prepared(self,u):
        parent=self.nodes[f'C{u-1}'];core=self.nodes[f'R{u}'];uid=f'{run}.u{u}'
        # Deliberately NOT accepted G4 JSON. Stage-a may only hash these opaque bytes.
        leaves={'g4-snapshot.json':f'OPAQUE-SNAPSHOT-SOFTWARE-{u}\x00'.encode(),'g4-expectation.json':f'OPAQUE-EXPECTATION-SOFTWARE-{u}\xff'.encode()}
        body=dict(schema_version=2,kind='prepared_update',run_id=run,update_id=uid,parent_checkpoint=parent['ref'],rollout_core=core['ref'],g4_snapshot=FR(leaves['g4-snapshot.json']),g4_expectation=FR(leaves['g4-expectation.json']),batch_sha256=H(f'opaque-unattested-batch-{u}'.encode()),policy_snapshot_sha256=J(parent['raw'])['policy_snapshot_sha256'],logical_next_step=u)
        self.nodes[f'P{u}']=node('prepared_update',body,leaves)
    def step_intent(self,u,forged=False):
        vector=C(dict(score=1,seal='fabricated-unattested-software-only')) if forged else f'OPAQUE-VECTOR-SOFTWARE-{u}\x00'.encode()
        leaves={'reward-vector.json':vector};body=dict(schema_version=2,kind='step_intent',run_id=run,update_id=f'{run}.u{u}',parent_checkpoint=self.nodes[f'C{u-1}']['ref'],prepared_update=self.nodes[f'P{u}']['ref'],reward_vector=FR(vector),logical_next_step=u)
        self.nodes[f'I{u}']=node('step_intent',body,leaves)
    def post(self,u,alternate=False,bad_cursor=False):
        producer=dict(prepared_update=self.nodes[f'P{u}']['ref'],step_intent=self.nodes[f'I{u}']['ref'],reward_vector_sha256=J(self.nodes[f'I{u}']['raw'])['reward_vector']['sha256'])
        self.nodes[f'C{u}'+('b' if alternate else '')]=checkpoint(u,self.mode,self.K,self.config,producer,adapters[2] if alternate else None,6487*self.K*u,bad_cursor)
    def commit(self,u,alternate=False):
        post=self.nodes[f'C{u}'+('b' if alternate else '')];prepared=J(self.nodes[f'P{u}']['raw']);intent=J(self.nodes[f'I{u}']['raw'])
        body=dict(schema_version=2,kind='commit',run_id=run,update_id=f'{run}.u{u}',parent_checkpoint=self.nodes[f'C{u-1}']['ref'],post_checkpoint=post['ref'],rollout_core=self.nodes[f'R{u}']['ref'],prepared_update=self.nodes[f'P{u}']['ref'],g4_snapshot_sha256=prepared['g4_snapshot']['sha256'],g4_expectation_sha256=prepared['g4_expectation']['sha256'],reward_vector=intent['reward_vector'],step_intent=self.nodes[f'I{u}']['ref'],logical_step=u,committed_cursor_sha256=H(post['leaves']['cursor.json']))
        self.nodes[f'M{u}'+('b' if alternate else '')]=node('commit',body,{})
    def full(self,u,stage=5):
        self.core(u)
        if stage>=1:self.prepared(u)
        if stage>=2:self.step_intent(u)
        if stage>=3:self.post(u)
        if stage>=4:self.commit(u)

cases=[]
for prescribed in spec['finite_independent_fixture_plan']['cases']:
    cid=prescribed['case_id'];g=Graph('scripted' if cid=='P05_scripted_short_EOS' else 'sampled',2 if cid=='P04_complete_core_B8' else 1,foreign_config=cid=='N10_foreign_full_profile')
    focus=3 if cid=='P10_structural_terminal3' else (None if cid=='P00_genesis' else 1)
    if cid in ('P01_intent_only','P02_partial_rollout'):g.intent_for(1,g.nodes['C0'])
    elif cid=='P10_structural_terminal3':
        for u in range(1,4):g.full(u)
    elif cid!='P00_genesis':
        if cid.startswith('P'):
            stage={'P06_prepared':1,'P07_step_intent':2,'P08_uncommitted_post':3,'P09_commit_before_ack':4,'P11_forged_opaque_vector':2}.get(cid,0)
            g.full(1,stage)
            if cid=='P11_forged_opaque_vector':g.step_intent(1,True)
        elif cid in ('N05_conflicting_commits','N06_wrong_post_cursor_phase','N04_cycle_like_identity'):
            g.full(1,4 if cid=='N05_conflicting_commits' else 3)
            if cid=='N05_conflicting_commits':g.post(1,True);g.commit(1,True)
            if cid=='N06_wrong_post_cursor_phase':g.post(1,bad_cursor=True)
            if cid=='N04_cycle_like_identity':
                n=g.nodes['R1'];body=J(n['raw']);body['parent_checkpoint']=g.nodes['C1']['ref'];g.nodes['R1']=replaced(n,body=body,retain_claim=True)
        else:
            g.core(1,wrong_prompt=cid=='N07_wrong_prompt_binding',wrong_completion=cid=='N08_wrong_completion_binding',bad_stats=cid=='N11_mask_geometry')
    if cid=='P02_partial_rollout':g.partial={'partial-leaf':b'unpublished partial token prefix'}
    if cid in ('N00_corrupt_leaf','N01_missing_published_leaf'):
        n=g.nodes['R1'];leaves=n['leaves'].copy()
        if cid=='N00_corrupt_leaf':leaves['tokens.safetensors']=leaves['tokens.safetensors'][:-1]+bytes([leaves['tokens.safetensors'][-1]^1])
        else:del leaves['stats.safetensors']
        g.nodes['R1']=dict(n,leaves=leaves)
    if cid=='N02_wrong_link':
        foreign=J(g.nodes['C0']['raw']);foreign['run_id']=run+'.foreign';g.nodes['CF']=node('checkpoint',foreign,g.nodes['C0']['leaves']);body=J(g.nodes['R1']['raw']);body['parent_checkpoint']=g.nodes['CF']['ref'];g.nodes['R1']=replaced(g.nodes['R1'],body=body)
    if cid=='N03_dangling_link':
        body=J(g.nodes['R1']['raw']);body['parent_checkpoint']=OR('checkpoint',b'not supplied manifest');g.nodes['R1']=replaced(g.nodes['R1'],body=body)
    if cid=='N09_future_core_field':
        body=J(g.nodes['R1']['raw']);body['g4_snapshot_sha256']='0'*64;g.nodes['R1']=replaced(g.nodes['R1'],body=body)
    context=dict(protocol=add['context_wire']['protocol'],run_id=run,expected_genesis_ref=g.nodes['C0']['ref'],profile_context=g.profile_context,approved_public_inputs=[public],selection_schedule=[0,0,0],focus_update_index=focus,limits=add['runtime_limits_exact'])
    ordered=sorted(g.nodes.values(),key=lambda n:(n['kind'],n['ref']['object_id']))
    inv=dict(published_nodes=[dict(kind=n['kind'],claimed_manifest_ref=n['ref'],manifest_raw_ref=FR(n['raw']),leaves=[dict(name=k,raw_ref=FR(v)) for k,v in sorted(n['leaves'].items())]) for n in ordered],generation_intent=None if g.intent is None else dict(intent_raw_ref=FR(g.intent['intent_raw']),pre_generation_rng_raw_ref=FR(g.intent['pre_generation_rng_raw'])),partial_artifacts=[dict(name=k,raw_ref=FR(v)) for k,v in sorted(g.partial.items())])
    view=copy.deepcopy(prescribed['expected_view']);aliases=add['case_binding_aliases'][cid]
    bindings=dict(protocol=add['bindings_wire']['protocol'],context_sha256=H(bytes.fromhex(add['domains']['context_utf8_hex'])+C(context)),inventory_sha256=H(bytes.fromhex(add['domains']['inventory_utf8_hex'])+C(inv)),view_sha256=H(bytes.fromhex(add['domains']['view_utf8_hex'])+C(view)),visited_object_refs=[] if cid.startswith('N') else [dict(kind=n['kind'],manifest_ref=n['ref']) for n in ordered])
    for key in ('selected_tip_ref','selected_commit_ref','focus_core_ref','focus_prepared_ref','focus_intent_ref'):
        alias=aliases[key+'_alias'];bindings[key]=None if alias is None else g.nodes[alias]['ref']
    carrier=dict(protocol='t9cpu-t1a-independent-fixture-carrier-v1',context_wire=blob(C(context)),approved_public_raw=[dict(task_json_utf8=blob(task_raw),prompt_utf8=blob(prompt),answer_contract_json_utf8=blob(contract_raw))],published_nodes=[dict(kind=n['kind'],manifest_ref=n['ref'],manifest_raw=blob(n['raw']),leaves=[dict(name=k,raw=blob(v)) for k,v in sorted(n['leaves'].items())]) for n in ordered],generation_intent=None if g.intent is None else {k:blob(v) for k,v in g.intent.items()},partial_artifacts=[dict(name=k,raw=blob(v)) for k,v in sorted(g.partial.items())])
    payload=dict(case_id=cid,construction=prescribed['construction'],carrier=carrier,inventory_wire=blob(C(inv)),expected_view=blob(C(view)),expected_bindings=blob(C(bindings)))
    assert set(view)==set(spec['result_schema']['StaticView2048'])
    assert set(bindings)==set(add['bindings_wire']['exact_keys'])
    assert all(view[k] is False for k in ('G4_structure_verified','G4_proof_verified','restore_authorized','training_authorized'))
    cases.append(payload)

# Complete in-memory reference checks before creating output prefix.
assert len(cases)==24
# Verify all admitted positive fields against literal expected shape/order/count formulas.
for case in cases:
    cid=case['case_id'];car=case['carrier'];inv=J(blobs[case['inventory_wire']['sha256']]);ctx=J(blobs[car['context_wire']['sha256']]);view=J(blobs[case['expected_view']['sha256']]);bind=J(blobs[case['expected_bindings']['sha256']])
    assert len(car['published_nodes'])<=64
    assert bind['context_sha256']==H(bytes.fromhex(add['domains']['context_utf8_hex'])+C(ctx))
    assert bind['inventory_sha256']==H(bytes.fromhex(add['domains']['inventory_utf8_hex'])+C(inv))
    assert bind['view_sha256']==H(bytes.fromhex(add['domains']['view_utf8_hex'])+C(view))
    logical=sum(n['manifest_raw']['bytes']+sum(z['raw']['bytes'] for z in n['leaves']) for n in car['published_nodes'])
    logical+=sum(v['bytes'] for v in (car['generation_intent'] or {}).values())+sum(z['raw']['bytes'] for z in car['partial_artifacts'])
    assert logical<16777216;case['logical_input_bytes']=logical
    if cid.startswith('P'):
        for n in car['published_nodes']:
            raw=blobs[n['manifest_raw']['sha256']];assert OR(n['kind'],raw)==n['manifest_ref'];body=J(raw)
            own={z['name']:blobs[z['raw']['sha256']] for z in n['leaves']}
            if n['kind'] in ('checkpoint','rollout_core'):assert body['files']=={k:FR(v) for k,v in own.items()}
        assert bind['selected_tip_ref'] is not None
    else:assert not bind['visited_object_refs'] and all(bind[k] is None for k in ('selected_tip_ref','selected_commit_ref','focus_core_ref','focus_prepared_ref','focus_intent_ref'))

source_raw=pathlib.Path(__file__).read_bytes()
manifest={'schema_version':1,'protocol':'t9cpu-t1a-independent-reference-v1','proposal_sha256':inputs[SPEC],'addendum_sha256':inputs[ADD],'case_count':24,'source_sha256':H(source_raw),'input_sha256':inputs,'case_files':[dict(case_id=c['case_id'],path='cases/'+c['case_id']+'.json',**FR(C(c))) for c in cases],'raw_files':[{**FR(v),'path':'raw/'+h+'.bin'} for h,v in sorted(blobs.items())],'encoding':'Canonical ASCII sorted compact JSON without newline; raw blobs preserve exact admitted bytes. Case/carrier files are fixture transport only, not new runtime protocols.','syntax_only':'C0 CE state arrays are borrowed syntax bytes, not a claimed ML rollout/update/recovery history. Repeated RNG bytes do not claim no RNG consumption. Opaque snapshot/expectation/vector bytes are deliberately not accepted G4 packets; every authority flag remains false.','source_claims_recipe':{'domain_utf8_hex':b't9cpu-source-claims2048-v1\0'.hex(),'body_keys':['source_sha256','runtime_sha256','core_handoff_sha256'],'core_handoff_sha256':core_handoff_sha,'authority':'Opaque declared claims for T1a header/backlink consistency only; this reference is not core-origin proof.'}}
all_files={'prepare_reference.py':source_raw,'manifest.json':C(manifest),**{'cases/'+c['case_id']+'.json':C(c) for c in cases},**{'raw/'+h+'.bin':v for h,v in blobs.items()}}
assert len(all_files)<=512 and sum(map(len,all_files.values()))<=8388608
OUT.mkdir(exist_ok=False);(OUT/'raw').mkdir();(OUT/'cases').mkdir()
for name,raw in all_files.items():
    with (OUT/name).open('xb') as f:f.write(raw)
summary=dict(schema_version=1,status='frozen_independent_24_raw_fixtures_and_full_literal_views_bindings',root=str(OUT.relative_to(R)),case_count=24,positive_cases=12,negative_cases=12,raw_unique_files=len(blobs),total_files=len(all_files),aggregate_bytes=sum(map(len,all_files.values())),largest_logical_input_bytes=max(c['logical_input_bytes'] for c in cases),source_sha256=H(source_raw),input_sha256=inputs,files={name:FR(raw) for name,raw in sorted(all_files.items())},all_expected_views_and_bindings_materialized=True,product_native_core_SQL_worker_calls=False,production_or_new_physics_groups=False,source_implementation_authorized=False)
p=R/'results/reviews/t9_cpu_t1a_independent_reference_v1.json'
with p.open('x') as f:json.dump(summary,f,sort_keys=True,indent=2);f.write('\n')
print(json.dumps({k:summary[k] for k in ('status','case_count','raw_unique_files','total_files','aggregate_bytes','largest_logical_input_bytes')}))
