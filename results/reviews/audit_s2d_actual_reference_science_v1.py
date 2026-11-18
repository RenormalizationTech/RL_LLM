"""Independent readback/projection/Fraction rubric audit. No product/preparer imports."""
import ast,copy,hashlib,json,math,pathlib
from fractions import Fraction as Q
R=pathlib.Path('/home/angkunwu/Documents/RL_LLM');CAP=R/'artifacts/judge-fixtures/s2d/reference-catalog-originals-v1';PUB=R/'artifacts/judge-fixtures/s2d/public-derivations-v1';OUT=R/'artifacts/judge-fixtures/s2d/actual-independent-reference-v3'
def unique(ps):
 d={}
 for k,v in ps:assert k not in d;d[k]=v
 return d
def J(raw):return json.loads(raw,object_pairs_hook=unique,parse_constant=lambda s:(_ for _ in ()).throw(ValueError(s)))
def C(v):return json.dumps(v,sort_keys=True,separators=(',',':'),ensure_ascii=False,allow_nan=False).encode()
def SHA(raw):return hashlib.sha256(raw).hexdigest()
def H(d,v):return SHA(d.encode()+b'\0'+C(v))
def F(raw):return dict(bytes=len(raw),sha256=SHA(raw))
def load(p):return J(p.read_bytes())
proposal=load(R/'results/reviews/judge_fixture_s2d_exact_packet_addendum_v4.json');n=proposal['normative_spec'];assert proposal['adapter_spec_sha256']==H(n['domains']['adapter_spec'],n)
manifest=load(OUT/'manifest.json');capture=load(CAP/'manifest.json');public=load(PUB/'manifest.json')
for b,m in ((OUT,manifest),(CAP,capture),(PUB,public)):
 for name,ref in m['files'].items():assert F((b/name).read_bytes())==ref
 for name,dig in m.get('input_sha256',{}).items():assert SHA((R/name).read_bytes())==dig
bindings=load(CAP/'approved-bindings.json')['bindings'];oldmath=load(R/'results/reviews/judge_fixture_s2b_candidate_reference.json');prior={(v['case_id'],v['catalog']):v for v in oldmath['cases']}
spec=load(CAP/'accepted-s2b-spec.json')['normative'];assert H('fixture-s2b-spec-v1',spec)==n['pins']['s2b_spec_sha256']
slots=n['SLOTS'];full=spec['full_keys'];public_by={c['case_id']:c for c in public['cases']};capture_by={c['case_id']:c for c in capture['cases']}
# Restricted parser only reads known frozen software scalar expressions. No symbolic CAS or product parser.
def scalar(s):
 assert type(s) is str and len(s.encode())<=256
 tree=ast.parse(s,mode='eval');assert sum(1 for _ in ast.walk(tree))<=64
 def ev(t,depth=0):
  assert depth<=12
  if type(t) is ast.Constant:assert type(t.value) is int and len(str(abs(t.value)))<=12;return Q(t.value)
  if type(t) is ast.UnaryOp and type(t.op) in (ast.UAdd,ast.USub):v=ev(t.operand,depth+1);return v if type(t.op) is ast.UAdd else -v
  assert type(t) is ast.BinOp
  a,b=ev(t.left,depth+1),ev(t.right,depth+1)
  if type(t.op) is ast.Add:v=a+b
  elif type(t.op) is ast.Sub:v=a-b
  elif type(t.op) is ast.Mult:v=a*b
  elif type(t.op) is ast.Div:v=a/b
  else:
   assert type(t.op) is ast.Pow and b.denominator==1 and -4<=b<=4 and not(a==0 and b==0);v=a**int(b)
  assert max(v.numerator.bit_length(),v.denominator.bit_length())<=256
  return v
 return ev(tree.body)
def mapping(task,raw):
 v=J(raw);out={tuple(k):Q(0) for k in full[task]}
 if task=='p1':assert v['kind']=='series';out.update({(i,0,0):scalar(s) for i,s in enumerate(v['coefficients'])})
 elif task=='sw':
  assert v['kind']=='matrix_series'
  for o,M in enumerate(v['coefficients']):
   for i,row in enumerate(M):
    for j,s in enumerate(row):out[o,i,j]=scalar(s)
 else:
  assert v['kind']=='operator_polynomial';seen=set()
  for term in v['terms']:
   k=(term['eta_power'],term['p'],term['q']);assert k in out and k not in seen;seen.add(k);out[k]=scalar(term['coefficient'])
 assert list(out)==list(map(tuple,full[task]));return out

def pairs(m):return [[list(k),[v.numerator,v.denominator]] for k,v in m.items()]
def semantic_annotation(a):
 if a is None:return None
 q=spec['hash_projections']['semantic_annotation'];return {k:(None if a[k] is None else {f:a[k][f] for f in q['trace_fields']}) if k=='trace' else a[k] for k in q['fields']}
def semantics(row):
 fields=spec['hash_projections']['semantic_row_fields'];d={}
 for k in fields:
  if k in ('raw_ref_or_null','admitted_ref_or_null'):
   raw=row['raw_json_or_null' if k.startswith('raw_') else 'admitted_final_json_or_null'];d[k]=None if raw is None else F(raw.encode())
  elif k=='annotation_or_null':d[k]=semantic_annotation(row[k])
  else:d[k]=row[k]
 return d

def rubric(task,problem,truth,actual):
 keys=set(truth);nonzero={k for k,v in truth.items() if v};same={k for k in keys if truth[k]==actual[k]}
 if task=='p1':mandatory={(0,0,0)};essential={(2,0,0)}&nonzero;secondary={(1,0,0)}&nonzero
 elif task=='sw':mandatory={k for k in keys if k[0]==0};essential={k for k in nonzero if k[0]==2};secondary={k for k in nonzero if k[0]==1}
 elif task=='normal_order':
  baseline=dict.fromkeys(truth,Q(0))
  for t in problem['input_terms']:baseline[0,t['word'].count('adag'),t['word'].count('a')]+=Q(t['coefficient']['numerator'],t['coefficient']['denominator'])
  mandatory=set();essential={k for k in nonzero if truth[k]!=baseline[k]};secondary=nonzero-essential
 else:mandatory=set();essential=nonzero;secondary=set()
 zero=keys-mandatory-essential-secondary;core=essential if task!='sw' else {k for k in essential if k[1]<=k[2]};m=len(core);exact=len(core&same)
 crit=[]
 if actual!=truth:
  if mandatory-same:crit.append('mandatory_identity')
  if task=='sw' and any(actual[o,0,1]!=actual[o,1,0] for o in range(3)):crit.append('matrix_asymmetry')
  if any(truth[k]*actual[k]<0 for k in nonzero):crit.append('opposite_sign')
  if any(actual[k] for k in zero):crit.append('required_zero_or_spurious')
  alt=False
  if task=='sw':
   for perm in [(0,1),(1,0)]:
    for a,b in [(1,1),(1,-1),(-1,1),(-1,-1)]:
     signs=[a,b];v={(o,i,j):signs[i]*signs[j]*truth[o,perm[i],perm[j]] for o,i,j in truth}
     if v!=truth and actual==v:alt=True
  elif task=='normal_order':alt=baseline!=truth and actual==baseline
  elif task in ('hp_plus','hp_minus'):
   v=truth.copy();v[(1,0,1) if task=='hp_plus' else (1,1,0)]-=Q(1,4);alt=actual==v
  if alt:crit.append('differing_public_alternative')
 if actual==truth:ticks=4
 elif crit or task.startswith('hp_') or not m or not exact:ticks=0
 elif exact==m:ticks=3 if secondary-same and all(actual[k]*truth[k]>0 for k in secondary-same) else 0
 else:ticks=(1 if exact*3<=m else 2) if secondary<=same else 0
 trace=dict(coordinates=[list(k) for k in truth],mandatory=[list(k) for k in sorted(mandatory)],essential=[list(k) for k in sorted(essential)],secondary=[list(k) for k in sorted(secondary)],zero=[list(k) for k in sorted(zero)],exact=[list(k) for k in sorted(same)],independent_essential_count=m,independent_essential_exact=exact)
 return ticks,sorted(crit),trace

joint_groups=[];solver_groups=[];graded=critical=positions=0;checks=[];pool_records=[]
for binding in bindings:
 cid=binding['binding']['software_case_id'];task=binding['task'];problem=J(binding['problem_json']);truth=mapping(task,binding['proposed_final_json']);bh=binding['binding_sha256'];assert H('fixture-s2b-case-binding-v1',binding['binding'])==bh
 # Independent known manual physics anchors only; no new problem constructed.
 if task=='p1':
  rr=lambda d:Q(d['numerator'],d['denominator']);nn=problem['target'];ens=list(map(rr,problem['h0_diagonal']));v=problem['v'];e2=sum((rr(v[nn][i]['real'])**2+rr(v[nn][i]['imag'])**2)/(ens[nn]-ens[i]) for i in range(len(ens)) if i!=nn);assert list(truth.values())==[ens[nn],rr(v[nn][nn]['real']),e2]
 elif task=='sw':assert [truth[2,i,j] for i in range(2) for j in range(2)]==[-Q(1,2),-Q(1),-Q(1),-Q(2)]
 elif task=='normal_order':assert {k:v for k,v in truth.items() if v}==({(0,2,2):Q(1),(0,1,1):Q(4),(0,0,0):Q(2)} if cid=='pm-a2_adagger2' else {})
 else:assert {k:v for k,v in truth.items() if v}==({(0,0,1):Q(1),(1,1,2):-Q(1,4)} if task=='hp_plus' else {(0,1,0):Q(1),(1,2,1):-Q(1,4)})
 pp=public_by[cid];public_problem=J((PUB/pp['public_problem_raw_ref']['path']).read_bytes());physical={k:v for k,v in problem.items() if k!='problem_id'};opaque=SHA(json.dumps(physical,sort_keys=True,separators=(',',':'),ensure_ascii=True,allow_nan=False).encode());assert public_problem=={**physical,'problem_id':opaque} and opaque==pp['example_id']
 prompt=(PUB/pp['prompt_raw_ref']['path']).read_bytes();assert prompt.count(json.dumps(public_problem,sort_keys=True,separators=(',',':')).encode())==1
 contract=J((PUB/pp['answer_contract_raw_ref']['path']).read_bytes());expected_contract=dict(schema_version=1,contract_version='cmt-answer-contract-v1',grammar_version='rational-v1',kind=J(binding['proposed_final_json'])['kind'])
 expected_contract.update(shape=[3] if task=='p1' else [3,2,2]) if task in ('p1','sw') else expected_contract.update(task=task,max_eta=0 if task=='normal_order' else 1,max_degree=4,max_terms=6)
 assert contract==expected_contract
 projection=dict(schema_version=1,protocol='fixture-s2d-software-task-v1',purpose='software_catalog_adapter',role='software',binding_sha256=bh,task=task,physical_key=SHA(b'reward-public-task-v1\0'+C(physical)),public_problem_json=C(public_problem).decode(),example_id=opaque,prompt=prompt.decode(),answer_contract_json=C(contract).decode())
 assert C(projection)==(OUT/(cid+'--public-projection.json')).read_bytes()
 catalogs=[];candidates=[];control=None
 for ce in capture_by[cid]['catalogs']:
  cat=ce['catalog'];pool=load(CAP/ce['raw_ref']['path']);gold=prior[cid,cat];assert pool['state']=='complete';assert len(pool['records'])==len(pool['descriptors'])==len(gold['expected'])
  assert len(pool['records'])==(1 if cat=='exact' else 8 if cat=='equivalent' else 32)
  expected_tiers={'partial':[],'noncritical_zero':[],'critical_fallback':[]};seen=set()
  for d,row,golden in zip(pool['descriptors'],pool['records'],gold['expected']):
   positions+=1;dd=copy.deepcopy(d)
   if dd['admission_gate'].get('algebraic') is None:dd['admission_gate'].pop('algebraic',None)
   assert dd==spec['tables'][cat][row['position']];assert H('fixture-s2b-descriptor-v1',dd)==row['descriptor_sha256']
   for a,b in [('construction_reason','construction_reason'),('resolved_keys','selected'),('keep_keys','keep'),('changed_keys','changed'),('locally_eligible','locally_eligible'),('active_tier_eligible','active_tier_eligible'),('raw_json_or_null','raw_json')]:assert row[a]==golden.get(b),(cid,cat,row['position'],a)
   if row['raw_json_or_null'] is not None:assert SHA(row['raw_json_or_null'].encode())==row['raw_sha256_or_null'] and len(row['raw_json_or_null'].encode())==row['raw_length_or_null']
   if row['admission_state']=='graded':
    graded+=1;admitted=row['admitted_final_json_or_null'];assert admitted==row['raw_json_or_null'].strip(' \t\r\n') and len(admitted.encode())<=4096
    actual=mapping(task,admitted);assert pairs(actual)==row['proposed_complete_map_or_null']==golden['complete_map'];ann=row['annotation_or_null'];ticks,pred,trace=rubric(task,problem,truth,actual);assert ann['ticks']==ticks==golden['ticks'];assert sorted(ann['critical_predicates'])==pred and len(set(ann['critical_predicates']))==len(pred);assert ann['trace']==trace;critical+=bool(pred)
    if pred:assert ticks==0 and ann['reasons']==['critical_error']
    kind=J(binding['proposed_final_json'])['kind'];assert H('fixture-s2b-complete-map-v1',[kind,task,pairs(actual)])==row['candidate_map_sha256_or_null']
    gate=d['admission_gate'];reason=None
    if admitted in seen:reason='duplicate_admitted_bytes'
    elif ticks!=row['resolved_target_ticks']:reason='target_ticks_mismatch'
    elif gate['kind']=='equivalent' and admitted==binding['proposed_final_json'].strip(' \t\r\n'):reason='not_distinct_from_exact'
    elif gate['kind'] in ('critical','control_critical_fallback') and not pred:reason='critical_predicate_required'
    elif gate['kind']=='control_noncritical_zero' and pred:reason='noncritical_zero_required'
    seen.add(admitted);assert row['local_rejection_or_null']==reason==golden['local_rejection'];assert row['locally_eligible'] is (reason is None)
    candidate=dict(catalog_id=cat,position=row['position'],descriptor_sha256=row['descriptor_sha256'],state='graded',admitted_final_json=admitted,candidate_map=pairs(actual),ticks=ticks,critical_predicates=pred,algebraic=cat=='equivalent' and gate.get('algebraic') is True,locally_eligible=row['locally_eligible'],active_tier_eligible=row['active_tier_eligible'],rejection=reason)
   else:
    assert row['construction_state']=='construction_ineligible' and row['annotation_or_null'] is None
    candidate=dict(catalog_id=cat,position=row['position'],descriptor_sha256=row['descriptor_sha256'],state='unadmitted',admitted_final_json=None,candidate_map=None,ticks=None,critical_predicates=[],algebraic=False,locally_eligible=False,active_tier_eligible=False,rejection='construction_ineligible')
   candidates.append(candidate)
   if cat=='base_control' and row['locally_eligible']:
    tier=d['admission_gate']['kind'].removeprefix('control_');expected_tiers[tier].append(row['position'])
  tier=next((t for t in ('partial','noncritical_zero','critical_fallback') if expected_tiers[t]),'none')
  expected_summary=dict(active_tier=tier,partial_positions=expected_tiers['partial'],noncritical_zero_positions=expected_tiers['noncritical_zero'],critical_fallback_positions=expected_tiers['critical_fallback'])
  assert pool['control_tier_summary']==expected_summary
  if cat=='base_control':control=tier
  for d,row in zip(pool['descriptors'],pool['records']):assert row['active_tier_eligible'] is (row['locally_eligible'] and (cat!='base_control' or d['admission_gate']['kind']=='control_'+tier))
  fields=spec['binding_and_hashes']['pool_content']['object_fields'];content={k:([semantics(r) for r in pool['records']] if k=='records' else len(pool['descriptors']) if k=='descriptor_count' else pool[k]) for k in fields};assert H('fixture-s2b-pool-v1',content)==pool['pool_content_sha256']==ce['pool_content_sha256']
  ex=dict(protocol='fixture-s2b-execution-v1',spec_sha256=pool['spec_sha256'],pool_content_sha256=pool['pool_content_sha256'],software_binding_sha256=pool['software_binding_sha256'],records=[dict(position=r['position'],descriptor_sha256=r['descriptor_sha256'],raw_sha256_or_null=r['raw_sha256_or_null'],candidate_map_sha256_or_null=r['candidate_map_sha256_or_null'],full_S1_annotation_or_null=r['annotation_or_null']) for r in pool['records']]);assert H('fixture-s2b-execution-v1',ex)==pool['execution_sha256']
  if cat=='exact':
   changed=copy.deepcopy(pool);changed['records'][0]['annotation_or_null']['certificate_sha256']='0'*64;assert [semantics(r) for r in changed['records']]==content['records'];altered=copy.deepcopy(ex);altered['records'][0]['full_S1_annotation_or_null']['certificate_sha256']='0'*64;assert H('fixture-s2b-execution-v1',altered)!=pool['execution_sha256']
  catalogs.append(dict(catalog_id=cat,pool_content_sha256=pool['pool_content_sha256']));pool_records.append({'case_id':cid,'catalog':cat,'content_sha256':pool['pool_content_sha256']})
 group=dict(schema_version=1,protocol='fixture-s2d-software-group-v1',purpose='software_catalog_adapter',role='software',binding_sha256=bh,task=task,physical_key=projection['physical_key'],public_problem_ref=F(C(public_problem)),prompt_ref=F(prompt),answer_contract_ref=F(C(contract)),truth_map=pairs(truth),catalogs=catalogs)
 assert C(group)==(OUT/(cid+'--group-commitment.json')).read_bytes();joint_groups.append(group)
 if task in ('p1','sw','normal_order'):
  solver_groups.append(dict(group_id='swg-'+group['physical_key'],example_id=opaque,family=task,public_problem_json=projection['public_problem_json'],prompt=projection['prompt'],answer_contract_json=projection['answer_contract_json'],truth_map=pairs(truth),pool_sha256=H(n['domains']['group'],group),control_tier=control,candidates=candidates))
 assert len(candidates)==169
joint_groups.sort(key=lambda g:g['binding_sha256']);solver_groups.sort(key=lambda g:(n['FAMILIES'].index(g['family']),g['group_id'],g['example_id']))
assert len({g['physical_key'] for g in joint_groups})==7
joint=dict(schema_version=1,protocol='fixture-s2d-software-joint-v1',purpose='software_catalog_adapter',role='software',adapter_spec_sha256=proposal['adapter_spec_sha256'],**n['pins'],rubric_sha256=load(OUT/'joint.json')['rubric_sha256'],groups=joint_groups,hp_related_bindings=sorted(g['binding_sha256'] for g in joint_groups if g['task'].startswith('hp_')))
assert C(joint)==(OUT/'joint.json').read_bytes();assert H(n['domains']['joint'],joint)==manifest['joint_sha256']
prim=[dict(group_id=g['group_id'],example_id=g['example_id'],family=g['family'],binding_sha256=next(j['binding_sha256'] for j in joint_groups if H(n['domains']['group'],j)==g['pool_sha256']),group_pool_sha256=g['pool_sha256']) for g in solver_groups]
plan=dict(schema_version=1,protocol='fixture-s2d-software-plan-v1',purpose='software_catalog_adapter',role='software',adapter_spec_sha256=proposal['adapter_spec_sha256'],joint_pool_sha256=H(n['domains']['joint'],joint),primary_groups=prim,quotas=n['quotas']);assert C(plan)==(OUT/'plan.json').read_bytes()
inputv=dict(schema_version=1,protocol='fixture-s2c-solver-v2',purpose='abstract_software_graph',role='software',plan_sha256=H(n['domains']['plan'],plan),solver_spec_sha256=n['pins']['s2c_spec_sha256'],nomination_spec_sha256=n['pins']['s2b_spec_sha256'],quotas=n['quotas'],groups=solver_groups)
assert C(inputv)==(OUT/'solver-input.json').read_bytes();assert H('fixture-s2c-input-v2',inputv)==manifest['solver_input_domain_sha256']
assert positions==1183 and graded==234 and critical==118 and sum(len(g['candidates']) for g in solver_groups)==845
# Historical v3-spec reference to current v4-spec reference: only acyclic identities may change.
OLD=R/'artifacts/judge-fixtures/s2d/actual-independent-reference-v2';oldj=load(OLD/'joint.json');oldp=load(OLD/'plan.json');oldi=load(OLD/'solver-input.json');oldj['adapter_spec_sha256']=proposal['adapter_spec_sha256'];assert oldj==joint;oldp.update(adapter_spec_sha256=proposal['adapter_spec_sha256'],joint_pool_sha256=manifest['joint_sha256']);assert oldp==plan;oldi['plan_sha256']=manifest['plan_sha256'];assert oldi==inputv
for f in manifest['files']:
 if f.endswith(('--group-commitment.json','--public-projection.json')):assert (OUT/f).read_bytes()==(OLD/f).read_bytes()
report=dict(schema_version=1,status='passed_independent_bytes_Fraction_projection_readback_NOT_live_authority_or_allocation',script_sha256=SHA(pathlib.Path(__file__).read_bytes()),proposal_sha256=SHA((R/'results/reviews/judge_fixture_s2d_exact_packet_addendum_v4.json').read_bytes()),reference_manifest_sha256=SHA((OUT/'manifest.json').read_bytes()),positions=positions,graded_maps_and_ticks_independently_parsed=graded,critical_rows_independently_derived=critical,pool_semantic_and_execution_hashes=49,groups=7,primary_groups=5,primary_positions=845,joint_sha256=manifest['joint_sha256'],plan_sha256=manifest['plan_sha256'],input_domain_sha256=manifest['solver_input_domain_sha256'],HP_excluded_from_primary_and_full_joint_bound=True,old_reference_semantics_identical_except_acyclic_spec_rehash=True,product_or_root_preparer_imports=False,certification_solver_checker_worker_native_SQL_calls=False)
p=R/'results/reviews/judge_fixture_s2d_actual_reference_science_readback_v1.json'
with p.open('x') as f:json.dump(report,f,sort_keys=True,indent=2);f.write('\n')
print(json.dumps(report))
