"""Independent stdlib metadata reconstruction from reviewed specification; no row API."""
import hashlib
import json
from pathlib import Path
from collections import Counter

def digest(raw):return hashlib.sha256(raw).hexdigest()
def canon(value):return json.dumps(value,sort_keys=True,ensure_ascii=False,separators=(',',':'),allow_nan=False).encode()
def H(domain,value):return digest(domain.encode()+b'\0'+canon(value))
def read(p):return json.loads(Path(p).read_bytes())
def filehash(p):return digest(Path(p).read_bytes())

def audit():
 specpath='artifacts/judge-fixtures/s2/s2a-addendum.json'; spec=read(specpath)
 invpath='data/manifests/judge_role_inventory_v1.json'; inv=read(invpath)
 refpath='results/reviews/judge_fixture_s2a_metadata_reference.json';ref=read(refpath)
 assert filehash(refpath)=='2a44925bb70f3ee0f0cd07cc9c36c068550a4a83743292150685e5685f5ba374'
 assert ref['spec_sha256']==filehash(specpath)
 assert ref['preparation_source_sha256']==filehash('results/reviews/prepare_s2a_metadata_reference.py')
 assert H('fixture-role-inventory-v1',inv)==spec['frozen_inventory_policy']['semantic_sha256']
 rowkeys=('partition','development_role','example_id','leakage_group_id','family','predicate')
 roles=('judge_rubric_tuning','judge_acceptance'); source={}; plans={}; repeats={}
 common=('exact','equivalent','critical','base_control')
 catalogs={'p1':common+('panel_p1_75',),'sw':common+('panel_sw_25','panel_sw_50'),'normal_order':common}
 requirements=dict(source_groups=50,source_family_counts=dict(p1=20,sw=20,normal_order=10),base_slots_per_group=4,base_cases=200,panel_cases=20,unique_cases=220,panel_group_quotas=dict(p1_ticks3_groups=10,sw_ticks1_groups=5,sw_ticks2_groups=5),minimum_algebraic_equivalents=dict(p1=5,sw=5,normal_order=5),repeat_group_counts=dict(p1=4,sw=4,normal_order=2),repeat_cases=40,scheduled_observations=260,candidate_catalogs=260,max_full_candidate_evaluations=8320,max_candidates_per_catalog=32,raw_nomination_storage_bytes=8192,admitted_final_json_bytes=4096)
 exampleids=set();groupids=set()
 for role in roles:
  rows=inv['roles'][role]['groups'];assert len(rows)==50
  assert [r['example_id'] for r in rows]==sorted(r['example_id'] for r in rows)
  assert Counter(r['family'] for r in rows)==Counter(p1=20,sw=20,normal_order=10)
  for r in rows:
   assert set(r)==set(rowkeys) and r['partition']=='ml_development' and r['development_role']==role
   assert r['example_id'] not in exampleids and r['leakage_group_id'] not in groupids
   exampleids.add(r['example_id']);groupids.add(r['leakage_group_id'])
  rows=[{k:r[k] for k in rowkeys} for r in rows]
  source[role]=dict(role=role,groups=rows)
  selected=set()
  for family,n in [('p1',4),('sw',4),('normal_order',2)]:
   ordered=sorted((r for r in rows if r['family']==family),key=lambda r:(H('fixture-repeat-group-v1',dict(protocol='fixture-metadata-plan-v1',role=role,family=family,leakage_group_id=r['leakage_group_id'])),r['leakage_group_id'],r['example_id']))
   selected.update(r['leakage_group_id'] for r in ordered[:n])
  repeats[role]=sorted(selected)
  plans[role]=dict(role=role,groups=[dict(r,assignment_sha256=H('fixture-inventory-assignment-v1',r),requested_catalogs=list(catalogs[r['family']]),repeat_base=r['leakage_group_id'] in selected) for r in rows],assignments_sha256=H('fixture-role-assignments-v1',source[role]),requirements=requirements)
  assert plans[role]['assignments_sha256']==spec['frozen_inventory_policy']['role_assignment_sha256'][role]
 pins=dict(inventory_file_sha256=filehash(invpath),inventory_semantic_sha256=H('fixture-role-inventory-v1',inv),dataset_content_sha256=inv['dataset_content_sha256'],s1_acceptance_sha256=filehash('results/reviews/judge_fixture_s1_acceptance.json'),s1_handoff_sha256=filehash('artifacts/judge-fixtures/s1/implementation/handoff.json'),blueprint_sha256=filehash('results/reviews/judge_calibration_blueprint.json'),s2_design_sha256=filehash('artifacts/judge-fixtures/s2/design.json'),s2_pm_review_sha256=filehash('results/reviews/judge_fixture_s2_pm_design_review.json'),s2_pm_requirements_sha256=filehash('results/reviews/judge_fixture_s2_pm_requirements.json'),s2a_spec_sha256=filehash(specpath))
 body=dict(schema_version=1,protocol='fixture-metadata-plan-v1',purpose='role_fixture_metadata_plan_v1',visibility='private_planning_metadata',assessment_state='numerical_feasibility_unassessed',production_access_authorized=False,calibration_authorized=False,public_case_ids_state='not_minted',review_pins=pins,planner_sources=dict(version='fixture-metadata-planner-source-v1',attestation='caller_provided_provenance_not_authorization',fixture_plan_contracts_sha256='1'*64,fixture_plan_sha256='2'*64),inventory_assignments_sha256=H('fixture-all-assignments-v1',source),ordering_policy='inventory-example-id-ascending-v1',repeat_policy='sha256-role-family-group-v1',roles=plans)
 assert set(body)==set(spec['hash_protocol']['plan']['body_whitelist'])
 expected=dict(body=body,plan_sha256=H('fixture-metadata-plan-v1',body))
 assert expected==ref['expected_plan'],'full body mismatch'
 assert repeats==ref['repeat_group_ids'],'repeat mismatch'
 assert len(canon(body))==ref['canonical_body_bytes']==50493
 assert digest(canon(body))==ref['canonical_body_sha256']
 assert len(canon(expected))==ref['canonical_full_plan_bytes']==50583
 assert digest(canon(expected))==ref['canonical_full_plan_sha256']
 assert expected['plan_sha256']=='acf14fac39ef4616f37ceb5b1b952f6a5e4bec70caf7ff18b02c608b0db00d69'
 # Every nested object field set follows exact reviewed schema, not an implementation dump.
 schema=spec['closed_schemas']
 def fields(name,obj):assert set(obj)==set(schema[name]['fields']),name
 fields('FixturePlan',expected);fields('FixturePlanBody',body);fields('ReviewPins',pins);fields('PlannerSourceClaim',body['planner_sources']);fields('PlannedRoles',plans)
 for role,p in plans.items():
  fields('RolePlan',p);fields('RoleRequirements',p['requirements'])
  for r in p['groups']:fields('PlannedGroup',r)
  for name,key in [('InventoryFamilyCounts','source_family_counts'),('FamilyPanelQuotas','panel_group_quotas'),('AlgebraicMinima','minimum_algebraic_equivalents'),('RepeatGroupCounts','repeat_group_counts')]:fields(name,p['requirements'][key])
 # Demonstrate content/ordering and source/requirement/repeat fields are actually digest-bound.
 mutations=0
 def leaves(x,path=()):
  if isinstance(x,dict):
   for k,v in x.items():yield from leaves(v,path+(k,))
  elif isinstance(x,list):
   for i,v in enumerate(x):yield from leaves(v,path+(i,))
  else:yield path,x
 for path,value in leaves(body):
  # JSON roundtrip avoids shared dict aliases in independently assembled reference.
  trial=json.loads(canon(body));target=trial
  for key in path[:-1]:target=target[key]
  target[path[-1]]=not value if type(value) is bool else value+1 if type(value) is int else value+'x'
  assert H('fixture-metadata-plan-v1',trial)!=expected['plan_sha256'];mutations+=1
 return dict(status='passed',groups=len(exampleids),distinct_leakage_groups=len(groupids),repeat_groups_per_role={r:len(v) for r,v in repeats.items()},plan_sha256=expected['plan_sha256'],canonical_full_plan_bytes=50583,scalar_hash_mutations=mutations,product_or_preparer_imports=False)
if __name__=='__main__':print(json.dumps(audit()))
