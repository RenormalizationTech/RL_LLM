"""Independent literal hash/projection audit only, no product/refiner/oracle imports."""
import copy,hashlib,json,math
from pathlib import Path

def C(x):return json.dumps(x,sort_keys=True,separators=(',',':'),ensure_ascii=False,allow_nan=False).encode('utf8')
def sha(x):return hashlib.sha256(x).hexdigest()
def H(domain,x):return sha(domain.encode('ascii')+bytes([0])+C(x))
def audit():
 dp=Path('artifacts/judge-fixtures/s2/s2b-catalog-addendum-v2.json');d=json.loads(dp.read_bytes());n=d['normative'];r=json.loads(Path('results/reviews/judge_fixture_s2b_hash_reference.json').read_bytes());hp=n['hash_projections']
 for p,s in d['inputs_sha256'].items():assert sha(Path(p).read_bytes())==s,p
 assert sha(dp.read_bytes())==r['design_sha256']
 assert sha(Path('results/reviews/refine_s2b_hash_contract.py').read_bytes())==r['source_sha256']
 assert set(n)==set(hp['spec_identity']['normative_top_level_whitelist']) and len(set(hp['spec_identity']['normative_top_level_whitelist']))==20
 assert hp['spec_identity']['domain']==r['spec_domain_ascii']=='fixture-s2b-spec-v1' and r['delimiter_hex']=='00'
 assert C(n)==Path(r['canonical_path']).read_bytes() and len(C(n))==r['canonical_bytes']==72123
 assert sha(C(n))==r['canonical_file_sha256']
 spec=H('fixture-s2b-spec-v1',n);assert spec==d['normative_sha256']==r['normative_sha256']=='d1733c145eefb5ff64ca96c17b4f81afbe8dffc70cc8603251f596c7c3c388cd'
 old=json.loads(Path('artifacts/judge-fixtures/s2/s2b-catalog-addendum.json').read_bytes());assert n['tables']==old['normative']['tables'];assert sum(len(v)for v in n['tables'].values())==169
 raw=b'{"kind":"series","coefficients":["0","1","-1/2"]}';rawsha=sha(raw)
 keys=[[i,0,0]for i in range(3)];pairs=[[keys[0],[0,1]],[keys[1],[1,1]],[keys[2],[-1,2]]]
 for k,(a,b) in pairs:assert type(a)is int and type(b)is int and b>0 and math.gcd(abs(a),b)==1 and(a!=0 or b==1)
 mapsha=H('fixture-s2b-complete-map-v1',['series','p1',pairs]);desc=H('fixture-s2b-descriptor-v1',n['tables']['exact'][0])
 trace=dict(coordinates=keys,mandatory=[keys[0]],essential=[keys[2]],secondary=[keys[1]],zero=[],exact=keys,independent_essential_count=1,independent_essential_exact=1)
 annotation=dict(schema_version=1,rubric_sha256='a'*64,problem_sha256='b'*64,truth_sha256=rawsha,candidate_sha256=rawsha,source_sha256='c'*64,state='graded',judge_eligible=True,ticks=4,trace=trace,reasons=['all_exact'],critical_predicates=[],reachable_ticks=[0,3,4])
 assert set(annotation)==set(hp['semantic_annotation']['fields']) and set(trace)==set(hp['semantic_annotation']['trace_fields'])
 bref=dict(bytes=len(raw),sha256=rawsha)
 row=dict(position=0,descriptor_sha256=desc,construction_state='constructed',construction_reason=None,resolved_target_ticks=4,resolved_keys=[],keep_keys=[],changed_keys=[],proposed_complete_map_or_null=pairs,raw_ref_or_null=bref,admission_state='graded',admitted_ref_or_null=bref,candidate_map_sha256_or_null=mapsha,annotation_or_null=annotation,local_rejection_or_null=None,locally_eligible=True,active_tier_eligible=True)
 assert set(row)==set(hp['semantic_row_fields'])
 pool=dict(protocol='fixture-catalog-v2',table_version='s2b-nominations-v1',spec_sha256=spec,software_binding_sha256='d'*64,catalog_id='exact',source_truth_map_sha256=mapsha,exact_final_sha256=rawsha,descriptor_count=1,records=[row],control_tier_summary=dict(active_tier='none',partial_positions=[],noncritical_zero_positions=[],critical_fallback_positions=[]))
 assert set(pool)==set(n['binding_and_hashes']['pool_content']['object_fields']) and pool==r['semantic_pool_body']
 psha=H('fixture-s2b-pool-v1',pool);assert psha==r['expected_pool_sha256']
 execution=[]
 for index,cert in enumerate(['1'*64,'2'*64]):
  full=dict(annotation,certificate_sha256=cert)
  er=dict(position=0,descriptor_sha256=desc,raw_sha256_or_null=rawsha,candidate_map_sha256_or_null=mapsha,full_S1_annotation_or_null=full)
  body=dict(protocol='fixture-s2b-execution-v1',spec_sha256=spec,pool_content_sha256=psha,software_binding_sha256='d'*64,records=[er])
  assert set(body)==set(hp['execution_evidence']['fields']) and set(er)==set(hp['execution_evidence']['record_fields'])
  assert body==r['execution_vectors'][index]['body']
  esha=H('fixture-s2b-execution-v1',body);assert esha==r['execution_vectors'][index]['execution_sha256'];execution.append(esha)
  projected={k:full[k]for k in hp['semantic_annotation']['fields']};assert projected==annotation and 'certificate_sha256'not in projected
  copy_pool=copy.deepcopy(pool);copy_pool['records'][0]['annotation_or_null']=projected;assert H('fixture-s2b-pool-v1',copy_pool)==psha
 assert execution[0]!=execution[1]
 replacements={'resolved_target_ticks':3,'changed_keys':[[1,0,0]],'candidate_map_sha256_or_null':'e'*64}
 for entry in r['stable_field_mutations']:
  changed=copy.deepcopy(pool);changed['records'][0][entry['field']]=replacements[entry['field']]
  assert H('fixture-s2b-pool-v1',changed)==entry['mutated_sha256']!=psha
 # Check every stable leaf binds, without asserting mutated bodies are valid fixtures.
 def leaves(x,path=()):
  if isinstance(x,dict):
   for k,v in x.items():yield from leaves(v,path+(k,))
  elif isinstance(x,list):
   for k,v in enumerate(x):yield from leaves(v,path+(k,))
  else:yield path,x
 count=0
 for path,v in leaves(pool):
  m=copy.deepcopy(pool);target=m
  for k in path[:-1]:target=target[k]
  target[path[-1]]=not v if type(v)is bool else v+1 if type(v)is int else 'changed' if v is None else v+'x'
  assert H('fixture-s2b-pool-v1',m)!=psha;count+=1
 return dict(status='passed',normative_sha256=spec,canonical_normative_bytes=len(C(n)),pool_sha256=psha,execution_sha256=execution,stable_field_vectors=3,all_stable_leaf_hash_mutations=count,descriptor_positions_unchanged=169,product_oracle_refiner_imports=False)
if __name__=='__main__':print(json.dumps(audit()))
