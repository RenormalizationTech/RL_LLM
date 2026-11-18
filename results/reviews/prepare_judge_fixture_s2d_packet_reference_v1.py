"""Syntax-only S2d wire/hash controls. No real catalogs, truth, solver or model calls."""
import copy,hashlib,json,pathlib
R=pathlib.Path('/home/angkunwu/Documents/RL_LLM');OUT=R/'artifacts/judge-fixtures/s2d/packet-syntax-reference-v1'
def C(v):return json.dumps(v,sort_keys=True,separators=(',',':'),ensure_ascii=False,allow_nan=False).encode()
def SHA(v):return hashlib.sha256(v).hexdigest()
def H(d,v):return SHA(d.encode()+b'\0'+C(v))
def F(raw):return dict(bytes=len(raw),sha256=SHA(raw))
p=R/'results/reviews/judge_fixture_s2d_exact_packet_addendum_v2.json';proposal=json.loads(p.read_bytes());n=proposal['normative_spec'];specsha=proposal['adapter_spec_sha256'];assert H(n['domains']['adapter_spec'],n)==specsha
raws={};vectors=[]
def store(raw):
 dig=SHA(raw);assert dig not in raws or raws[dig]==raw;raws[dig]=raw;return F(raw)
def record(name,**fields):
 d=n['records'][name]['exact_fields'];base={k:(1 if t=='literal-int:1' else t.split(':',1)[1]) for k,t in d.items() if t.startswith('literal')};result={**base,**fields};assert set(result)==set(d),(name,set(result)^set(d));return result
def vector(name,kind,packet,domain=None):
 raw=C(packet);r=store(raw);vectors.append(dict(vector_id=name,record_type=kind,raw_ref=r,raw_path='raw/'+r['sha256']+'.bin',domain=domain,domain_sha256=None if domain is None else H(domain,packet)));return r
allowed=sorted(n['scope']['allowed_inputs'],key=lambda x:x['binding_sha256']);slots=n['SLOTS'];groups=[];projections={}
for i,case in enumerate(allowed):
 task=case['task'];domain=([(o,0,0) for o in range(3)] if task=='p1' else [(o,a,b) for o in range(3) for a in range(2) for b in range(2)] if task=='sw' else [(eta,a,b) for eta in range(1 if task=='normal_order' else 2) for a in range(5) for b in range(5-a)])
 # This object is deliberately not any accepted Problem. No new physical input is created.
 physical=C(dict(syntax_only=True,label=f'toy-{i}'));example=SHA(physical);public=C(dict(syntax_only=True,label=f'toy-{i}',problem_id=example));prompt=f'WIRE SYNTAX ONLY μ {i}'.encode();contract=C(dict(syntax_only=True))
 projection=record('SoftwareTaskProjection',binding_sha256=case['binding_sha256'],task=task,physical_key=SHA(b'reward-public-task-v1\0'+physical),public_problem_json=public.decode(),example_id=example,prompt=prompt.decode(),answer_contract_json=contract.decode())
 projections[case['binding_sha256']]=projection;store(C(projection))
 group=record('GroupCommitment',binding_sha256=case['binding_sha256'],task=task,physical_key=projection['physical_key'],public_problem_ref=store(public),prompt_ref=store(prompt),answer_contract_ref=store(contract),truth_map=[[list(k),[0,1]] for k in domain],catalogs=[dict(catalog_id=c,pool_content_sha256=SHA(f'SYNTAX-ONLY-SEMANTIC-{i}-{c}'.encode())) for c in slots]);groups.append(group)
assert len(groups)==7 and sum(len(g['catalogs']) for g in groups)==49
joint=record('JointPoolCommitment',adapter_spec_sha256=specsha,**n['pins'],rubric_sha256=SHA(b'SYNTAX-ONLY-RUBRIC'),groups=groups,hp_related_bindings=sorted(c['binding_sha256'] for c in allowed if not c['solver_admitted']))
jointsha=H(n['domains']['joint'],joint)
prim=[]
for c,g in zip(allowed,groups):
 if c['solver_admitted']:
  proj=projections[c['binding_sha256']];prim.append(dict(group_id='swg-'+g['physical_key'],example_id=proj['example_id'],family=c['primary_family'],binding_sha256=c['binding_sha256'],group_pool_sha256=H(n['domains']['group'],g)))
prim.sort(key=lambda g:(n['FAMILIES'].index(g['family']),g['group_id'],g['example_id']))
plan=record('AdapterPlan',adapter_spec_sha256=specsha,joint_pool_sha256=jointsha,primary_groups=prim,quotas=n['quotas']);plansha=H(n['domains']['plan'],plan)
vector('group-p1','GroupCommitment',next(g for g in groups if g['task']=='p1'),n['domains']['group']);vector('joint','JointPoolCommitment',joint,n['domains']['joint']);vector('plan','AdapterPlan',plan,n['domains']['plan']);vector('UTF8-projection','SoftwareTaskProjection',next(iter(projections.values())))
# The raw input below tests a FileRef/domain formula ONLY; not an admitted S2c Input.
input_raw=C(dict(syntax_only=True,not_an_S2c_Input=True));input_ref=store(input_raw);input_domain=SHA(b'fixture-s2c-input-v2\0'+input_raw)
source={**n['accepted_baseline_source_sha256'],'src/cmt_rl/fixture_adapter_contracts.py':'9'*64,'src/cmt_rl/fixture_adapter.py':'a'*64}
def execution(nonce):
 supplied=[];exec_cases=[];entries=[]
 for i,c in enumerate(allowed):
  changed=i==0
  cert=store(C(dict(SYNTAX_ONLY_NOT_TruthCertificate=True,nonce=nonce if changed else 'fixed',case=i)))
  original=store(C(dict(SYNTAX_ONLY_NOT_Problem=True,case=i)));proposed=store(b'SYNTAX-ONLY-NOT-FINAL');binding=store(C(dict(SYNTAX_ONLY_NOT_SoftwareBinding=True,case=i)))
  catalogs=[];ex=[]
  for cat in slots:
   pool=store(C(dict(SYNTAX_ONLY_NOT_CatalogPool=True,case=i,catalog_id=cat,certificate_ref=cert)))
   exsha=H('fixture-s2b-execution-v1',dict(SYNTAX_ONLY=True,pool_raw_ref=pool))
   catalogs.append(dict(catalog_id=cat,pool_raw_ref=pool));ex.append(dict(catalog_id=cat,supplied_pool_raw_ref=pool,supplied_pool_execution_sha256=exsha,checked_pool_execution_sha256=exsha))
   entries.append(dict(binding_sha256=c['binding_sha256'],catalog_id=cat,state='checked',attempted=True,supplied_pool_raw_ref=pool,rebuilt_unavailable_raw_ref=None,diagnostic_ref=None))
  supplied.append(dict(binding_sha256=c['binding_sha256'],binding_raw_ref=binding,original_problem_ref=original,proposed_final_ref=proposed,truth_certificate_ref=cert,catalogs=catalogs))
  exec_cases.append(dict(binding_sha256=c['binding_sha256'],original_problem_ref=original,proposed_final_ref=proposed,public_projection_ref=store(C(projections[c['binding_sha256']])),truth_certificate_ref=cert,catalogs=ex))
 inv=record('SuppliedInventory',adapter_spec_sha256=specsha,cases=supplied);v=record('ValidationSnapshot',entries=entries)
 invref=store(C(inv));valref=store(C(v))
 ex=record('ExecutionBinding',joint_pool_sha256=jointsha,adapter_plan_sha256=plansha,solver_input_ref=input_ref,supplied_inventory_ref=invref,source_sha256=source,validation_ref=valref,cases=exec_cases)
 return ex,inv,v
exA,invA,valA=execution('A');exB,invB,valB=execution('B');assert H(n['domains']['execution'],exA)!=H(n['domains']['execution'],exB)
assert exA['joint_pool_sha256']==exB['joint_pool_sha256']==jointsha and exA['adapter_plan_sha256']==exB['adapter_plan_sha256']==plansha
vector('execution-A','ExecutionBinding',exA,n['domains']['execution']);vector('execution-fresh-B','ExecutionBinding',exB,n['domains']['execution'])
# A normal semantic-field mutation must affect the group, joint and plan chain.
changed=copy.deepcopy(joint);target=next(g for g in changed['groups'] if g['task']=='p1');target['truth_map'][0][1]=[1,2]
changedsha=H(n['domains']['joint'],changed);assert changedsha!=jointsha
changed_plan=copy.deepcopy(plan);changed_plan['joint_pool_sha256']=changedsha
for g in changed_plan['primary_groups']:
 if g['binding_sha256']==target['binding_sha256']:g['group_pool_sha256']=H(n['domains']['group'],target)
assert H(n['domains']['plan'],changed_plan)!=plansha
vector('semantic-map-mutated-group','GroupCommitment',target,n['domains']['group']);vector('semantic-map-mutated-joint','JointPoolCommitment',changed,n['domains']['joint']);vector('semantic-map-mutated-plan','AdapterPlan',changed_plan,n['domains']['plan'])
basefail=dict(state='allocation_unavailable',stage='preflight',reason='byte_limit',supplied_inventory_ref=None,validation_ref=None,joint_pool_sha256=None,adapter_plan_sha256=None,solver_input_ref=None,diagnostic='SYNTAX-ONLY failure template, not an observed execution.')
vector('pre-capture-null-failure','PreparationFailure',record('PreparationFailure',**basefail))
not_checked=copy.deepcopy(valA)
for e in not_checked['entries']:e.update(state='not_checked',attempted=False)
authfail=record('PreparationFailure',**{**basefail,'state':'input_integrity_error','stage':'authority','reason':'authority_invalid','supplied_inventory_ref':store(C(invA)),'validation_ref':store(C(not_checked))})
vector('authority-null-lineage-failure','PreparationFailure',authfail)
partial=copy.deepcopy(not_checked)
for i in range(3):partial['entries'][i]=copy.deepcopy(valA['entries'][i])
partial['entries'][3].update(state='unavailable',attempted=True,rebuilt_unavailable_raw_ref=store(C(dict(SYNTAX_ONLY=True,state='unavailable'))))
vector('catalog-prefix-unavailable-failure','PreparationFailure',record('PreparationFailure',**{**basefail,'stage':'catalog_validation','reason':'catalog_unavailable','supplied_inventory_ref':store(C(invA)),'validation_ref':store(C(partial))}))
latefail=record('PreparationFailure',**{**basefail,'stage':'solver_input_capture','reason':'capture_overflow','supplied_inventory_ref':store(C(invA)),'validation_ref':store(C(valA)),'joint_pool_sha256':jointsha,'adapter_plan_sha256':plansha})
vector('late-null-input-failure','PreparationFailure',latefail)
# Explicit primitive fragments cover exact rational and Unicode serialization, not a physics result.
primitive=C(dict(full_map_fragment=[[[0,0,0],[-1,2]],[[1,0,0],[0,1]]],text='μ',truth_authority=False))
pr=store(primitive);vectors.append(dict(vector_id='primitive-map-Unicode',record_type='syntax-fragment-not-a-record',raw_ref=pr,raw_path='raw/'+pr['sha256']+'.bin',domain=None,domain_sha256=None))
assert len(vectors)==14
manifest=dict(schema_version=1,scope='SYNTAX ONLY. No actual7anchor projection or S2c Input/validation/truth evidence. These vectors cannot be admitted as software graphs.',proposal_sha256=SHA(p.read_bytes()),adapter_spec_sha256=specsha,source_sha256=SHA(pathlib.Path(__file__).read_bytes()),vectors=vectors,raw_files=[dict(path='raw/'+s+'.bin',**F(raw)) for s,raw in sorted(raws.items())],fresh_certificate_mutation=dict(synthetic=True,stable_joint_sha256=jointsha,stable_plan_sha256=plansha,input_raw_ref_unchanged=input_ref,syntax_only_input_domain_sha256=input_domain,execution_A=H(n['domains']['execution'],exA),execution_B=H(n['domains']['execution'],exB),expected_execution_different=True,actual_certification_or_catalog_validation=False),remaining_gate='Independent actual7anchor Group/Joint/Plan and5primary canonical S2c Input reference from captured originals remains mandatory; toy vectors do not replace it.')
OUT.mkdir(parents=True,exist_ok=False);(OUT/'raw').mkdir()
for s,raw in raws.items():
 with (OUT/'raw'/f'{s}.bin').open('xb') as f:f.write(raw)
with (OUT/'manifest.json').open('xb') as f:f.write(C(manifest))
with (OUT/'prepare_reference.py').open('xb') as f:f.write(pathlib.Path(__file__).read_bytes())
files={str(q.relative_to(OUT)):F(q.read_bytes()) for q in OUT.rglob('*') if q.is_file()};assert sum(v['bytes'] for v in files.values())<1048576
summary=dict(schema_version=1,status='proposed_syntax_only_hash_vectors_for_independent_PM_review_NOT_acceptance',root=str(OUT.relative_to(R)),proposal_sha256=SHA(p.read_bytes()),vector_count=len(vectors),file_count=len(files),aggregate_bytes=sum(v['bytes'] for v in files.values()),files=files,actual_7anchor_projection_reference_complete=False,product_core_native_SQL_solver_worker_calls=False,source_authorized=False)
sp=R/'results/reviews/judge_fixture_s2d_packet_reference_v1.json'
with sp.open('x') as f:json.dump(summary,f,sort_keys=True,indent=2);f.write('\n')
print(json.dumps({k:summary[k] for k in ('status','vector_count','file_count','aggregate_bytes')}))
