"""Independent stdlib check of approved old bindings and every literal catalog row.

No product, preparer, rubric auditor, worker or oracle imports. Does not mint truth.
"""
import hashlib,json,math
from fractions import Fraction as Q
from pathlib import Path

def C(v):return json.dumps(v,sort_keys=True,separators=(',',':'),ensure_ascii=False,allow_nan=False).encode()
def SHA(b):return hashlib.sha256(b).hexdigest()
def H(domain,v):return SHA(domain.encode()+b'\0'+C(v))
def load(p):return json.loads(Path(p).read_bytes())
def rat(v):
 q=Q(v);return dict(numerator=q.numerator,denominator=q.denominator)
def N(q):return str(q.numerator) if q.denominator==1 else str(q.numerator)+'/'+str(q.denominator)
def pairmap(values,keys):return [[list(k),[values[k].numerator,values[k].denominator]]for k in keys]
def render(obj,profile,level=0):
 if isinstance(obj,dict):
  seq=list(obj.items())
  if profile=='reverse_objects':seq.reverse()
  children=[json.dumps(k,ensure_ascii=False)+(': ' if profile in ['spaced','indent_two','indent_tab'] else ':')+render(v,profile,level+1)for k,v in seq];op,cl='{','}'
 elif isinstance(obj,list):children=[render(v,profile,level+1)for v in obj];op,cl='[',']'
 else:return json.dumps(obj,ensure_ascii=False,separators=(',',':'))
 if not children:return op+cl
 if profile in ['indent_two','indent_tab']:
  unit='  'if profile=='indent_two'else'\t';return op+'\n'+',\n'.join(unit*(level+1)+x for x in children)+'\n'+unit*level+cl
 return op+(', 'if profile=='spaced'else',').join(children)+cl

def main():
 spec=load('artifacts/judge-fixtures/s2/s2b-catalog-addendum-v2.json')['normative'];br=load('results/reviews/judge_fixture_s2b_software_bindings.json');ref=load('results/reviews/judge_fixture_s2b_candidate_reference.json');old=load('results/reviews/judge_fixture_s1_pm_cases.json')
 for report,key in [(br,'inputs_sha256'),(ref,'input_sha256')]:
  for p,s in report[key].items():assert SHA(Path(p).read_bytes())==s,p
 assert SHA(Path('results/reviews/prepare_s2b_software_bindings.py').read_bytes())==br['preparation_source_sha256']
 assert SHA(Path('results/reviews/prepare_s2b_candidate_reference.py').read_bytes())==ref['source_sha256']
 group_index={(x['case_id'],x['catalog']):x for x in ref['cases']};assert len(group_index)==49
 results=[];total=0;fullgrammar=0;eligiblecounts={};seen_case_ids=set()
 for binding_row in br['bindings']:
  b=binding_row['binding'];caseid=b['software_case_id'];task=binding_row['task'];fam=binding_row['family'];name=b['corpus_case_name']
  assert set(b)==set(spec['binding_and_hashes']['software_binding']['object_fields']) and b['schema_version']==1 and b['scope']=='software_fixture_only' and b['software_purpose']=='manual_software'
  assert caseid=='pm-'+name and caseid not in seen_case_ids;seen_case_ids.add(caseid)
  corp=load(binding_row['corpus_path']);anchor=next(a for a in corp['fixtures']if a['id']==name)
  previous=[r for r in old['cases']if r['family']==fam and r['anchor']['id']==name];assert previous and all(r['anchor']==anchor for r in previous)
  assert all(r['proposed_truth_final']==binding_row['proposed_final_json']for r in previous)
  assert SHA(Path(binding_row['corpus_path']).read_bytes())==b['corpus_file_sha256']
  proposed=binding_row['proposed_final_json'].encode();assert SHA(proposed)==b['proposed_final_sha256']
  if fam in ['p1','sw']:
   dim=len(anchor['h0_diagonal']);problem=dict(schema_version=1,family='p1-energy-order2-v1'if fam=='p1'else'sw-real-order2-v1',problem_id=caseid,dimension=dim,basis=['b'+str(i)for i in range(dim)],h0_diagonal=[rat(v)for v in anchor['h0_diagonal']])
   if fam=='p1':problem['v']=[[dict(real=rat(v),imag=rat(0))for v in row]for row in anchor['v']];problem['target']=anchor['target']
   else:problem['v']=[[rat(v)for v in row]for row in anchor['v']];problem['retained']=anchor['retained']
   problem.update(minimum_gap=rat('1/2'),energy_unit='E_unit',expansion_variable='lambda',order=2)
   if fam=='sw':problem['convention']='exp(S)Hexp(-S);offblock-skew-gauge'
  else:
   assert fam=='operator';expectedtask={'Splus/sqrt(2S)':'hp_plus','Sminus/sqrt(2S)':'hp_minus'}.get(anchor.get('operator'),anchor['task']);assert expectedtask==task
   problem=dict(schema_version=1,family='single-mode-degree4-hp1-v1',problem_id=caseid,task=task,input_terms=[dict(coefficient=rat(t['coefficient']),word=t['word'])for t in anchor.get('input_terms',[])],commutator='[a,adag]=1',eta='1/S')
  pb=json.dumps(problem,separators=(',',':'),ensure_ascii=False).encode();assert pb==binding_row['problem_json'].encode() and SHA(pb)==b['problem_sha256']
  assert H('fixture-s2b-case-binding-v1',b)==binding_row['binding_sha256']
  keys=tuple(tuple(k)for k in spec['full_keys'][task]);ind=[tuple(k)for k in spec['independent_keys'][task]];T=dict.fromkeys(keys,Q(0));o=json.loads(proposed)
  if task=='p1':T.update(zip(keys,map(Q,o['coefficients']),strict=True));assert list(map(Q,o['coefficients']))==list(map(Q,anchor['expected_coefficients']))
  elif task=='sw':
   vals=[Q(x)for matrix in o['coefficients']for row in matrix for x in row];T.update(zip(keys,vals,strict=True));assert vals==[Q(x)for matrix in anchor['expected_coefficients']for row in matrix for x in row]
  else:
   assert o['terms']==anchor['expected_terms']
   for t in o['terms']:T[t['eta_power'],t['p'],t['q']]=Q(t['coefficient'])
  B=dict.fromkeys(keys,Q(0))
  if task=='normal_order':
   # Merging identical words first, unlike the reference's unmerged linear sum.
   words={}
   for term in problem['input_terms']:
    w=tuple(term['word']);rr=term['coefficient'];words[w]=words.get(w,Q(0))+Q(rr['numerator'],rr['denominator'])
   for w,v in words.items():
    if v:B[0,w.count('adag'),w.count('a')]+=v
  M={k for k in keys if task in ['p1','sw'] and k[0]==0}
  E={k for k in keys if T[k] and (k[0]==2 if task in ['p1','sw']else T[k]!=B[k]if task=='normal_order'else True)}
  S={k for k in keys if T[k] and (k[0]==1 if task in ['p1','sw']else T[k]==B[k]if task=='normal_order'else False)}
  Z=set(keys)-M-E-S
  pools={'nonzero_independent':[k for k in ind if T[k]],'mandatory_independent':[k for k in ind if k in M],'essential_independent':[k for k in ind if k in E],'secondary_independent':[k for k in ind if k in S],'zero_independent':[k for k in ind if k in Z]}
  alts=[]
  if task=='sw':
   for permutation in [(0,1),(1,0)]:
    for a in [1,-1]:
     for bb in [1,-1]:
      signs=(a,bb);alts.append({(order,i,j):signs[i]*signs[j]*T[order,permutation[i],permutation[j]]for order,i,j in keys})
  elif task=='normal_order':alts.append(B)
  elif task.startswith('hp_'):
   a=T.copy();a[(1,0,1)if task=='hp_plus'else(1,1,0)]-=Q(1,4);alts.append(a)
  def score(V):
   if V==T:return 4,False
   critical=any(V[k]!=T[k]for k in M)or any(T[k]*V[k]<0 for k in keys)or any(V[k]for k in Z)or V in alts
   if task=='sw':critical|=any(V[o,0,1]!=V[o,1,0]for o in range(3))
   if critical:return 0,True
   core=[k for k in ind if k in E];m=len(core);correct=sum(V[k]==T[k]for k in core)
   if task.startswith('hp_')or not m or not correct:return 0,False
   if correct==m:
    wrong=[k for k in S if V[k]!=T[k]];return (3 if wrong and all(T[k]*V[k]>0 for k in wrong)else 0),False
   return ((1 if 3*correct<=m else 2)if all(V[k]==T[k]for k in S)else 0),False
  case_checks=[]
  for catalog in spec['catalog_order']:
   g=group_index[caseid,catalog];assert g['task']==task and g['binding_sha256']==binding_row['binding_sha256'];rows=g['expected'];descriptors=spec['tables'][catalog];assert len(rows)==len(descriptors)
   seen=set();tier={'partial':[],'noncritical_zero':[],'critical_fallback':[]}
   for d,row in zip(descriptors,rows,strict=True):
    position=d['position'];assert row['position']==position;args=d['arguments'];op=d['operation'];target=d['admission_gate']['target_ticks']
    ranked={name:sorted(pool,key=lambda k:(H('fixture-s2b-key-rank-v1',[spec['protocol'],spec['table_version'],'software',binding_row['binding_sha256'],catalog,name,target,list(k)]),k))for name,pool in pools.items()}
    assert {k:[list(x)for x in v]for k,v in ranked.items()}==row['ranked']
    selected=[];keep=[];V=T.copy();reason=None;rewrite=set()
    if task not in d['supported_tasks']:reason='task_not_supported'
    elif op=='partial':
     m=len(ranked['essential_independent']);offset=args['index']
     if task=='p1'and target in [1,2]:reason='partial_target_not_supported'
     elif m==0:reason='no_informative_core'
     elif target==3:
      if offset>=len(ranked['secondary_independent']):reason='selector_absent'
      else:keep=list(ranked['essential_independent']);selected=[ranked['secondary_independent'][offset]]
     else:
      k=1 if target==1 else m//3+1
      if (target==1 and m<3)or not 0<k<m:reason='partial_core_count'
      elif offset>=m:reason='selector_absent'
      else:
       keep=(ranked['essential_independent']*2)[offset:offset+k];selected=[x for x in ranked['essential_independent']if x not in keep]
    elif op in ['negate_one','add_one','set_one']:
     pool=ranked[args['pool']]
     if args['rank']>=len(pool):reason='selector_absent'
     else:selected=[pool[args['rank']]]
    elif op in ['scale_pool','rewrite_nonzero']:
     if args.get('require_no_core')and E:reason='requires_no_core'
     else:
      selected=list(ranked[args['pool']])
      if not selected:reason='empty_selector'
     if op=='rewrite_nonzero':rewrite=set(selected)
    elif op=='reverse_terms'and sum(bool(v)for v in T.values())<2:reason='too_few_operator_terms'
    elif op=='alternative':
     alt=spec['alternative_tables'][args['alternative_table']][args['slot']][task]
     if alt is None:reason='alternative_slot_unavailable'
     else:
      if alt['algorithm']=='sw_signed_permutation':V={(o,i,j):alt['signs'][i]*alt['signs'][j]*T[o,alt['permutation'][i],alt['permutation'][j]]for o,i,j in keys}
      elif alt['algorithm']=='commuting_baseline':V=B.copy()
      else:V[tuple(alt['key'])]+=Q(alt['delta']['n'],alt['delta']['d'])
      if V==T:reason='alternative_equals_truth'
    assert row['construction_reason']==reason,(caseid,catalog,position,'construction',reason,row['construction_reason'])
    assert row['selected']==[list(k)for k in selected] and row['keep']==[list(k)for k in keep]
    total+=1
    if reason:
     assert row['ticks'] is None and not row['critical'] and not row['locally_eligible'] and row['changed']==[] and row['local_rejection']is None
     continue
    for key in selected:
     if op=='negate_one':v=-T[key]
     elif op=='add_one':v=T[key]+Q(args['delta']['n'],args['delta']['d'])
     elif op=='set_one':v=Q(args['value']['n'],args['value']['d'])
     elif op in ['scale_pool','partial']:v=T[key]*Q(args['factor']['n'],args['factor']['d'])
     else:continue
     V[key]=v
     if task=='sw':o,i,j=key;V[o,j,i]=v
    assert row['complete_map']==pairmap(V,keys) and row['changed']==[list(k)for k in keys if V[k]!=T[k]]
    if task=='sw':rewrite|={(o,j,i)for o,i,j in list(rewrite)}
    scalar={k:N(V[k])for k in keys}
    for k in rewrite:scalar[k]='('+scalar[k]+')'+{'plus_zero':'+0','times_one':'*1','divide_one':'/1'}[d['scalar_profile']]
    assert all(len(v.encode())<=256 for v in scalar.values())and all(max(v.numerator.bit_length(),v.denominator.bit_length())<=256 for v in V.values())
    if task=='p1':obj={'coefficients':[scalar[k]for k in keys],'kind':'series'}
    elif task=='sw':obj={'coefficients':[[[scalar[o,i,j]for j in range(2)]for i in range(2)]for o in range(3)],'kind':'matrix_series'}
    else:
     terms=[{'coefficient':scalar[k],'eta_power':k[0],'p':k[1],'q':k[2]}for k in (keys[::-1]if op=='reverse_terms'else keys)if V[k]];assert len(terms)<=6;obj={'kind':'operator_polynomial','terms':terms}
    raw=proposed if op=='source_exact'else render(obj,d['json_profile']).encode()
    assert len(raw)<=4096 and row['raw_json'].encode()==raw and row['raw_sha256']==SHA(raw)
    span=raw.strip(b' \t\r\n');assert row['admitted_sha256']==SHA(span);fullgrammar+=1
    ticks,critical=score(V);assert row['ticks']==ticks and row['critical']==critical,(caseid,catalog,position,'grade',ticks,row['ticks'])
    gate=d['admission_gate']['kind']
    rejection='duplicate_admitted_bytes'if span in seen else'target_ticks_mismatch'if ticks!=target else'not_distinct_from_exact'if gate=='equivalent'and span==proposed.strip(b' \t\r\n')else'critical_predicate_required'if gate in ['critical','control_critical_fallback']and not critical else'noncritical_zero_required'if gate=='control_noncritical_zero'and critical else None
    assert rejection==row['local_rejection']and row['locally_eligible']==(rejection is None),(caseid,catalog,position,'admission')
    seen.add(span)
    if rejection is None and gate.startswith('control_'):tier[gate[len('control_'):]].append(position)
   active=next((k for k,v in tier.items()if v),'none')if catalog=='base_control'else'none';assert active==g['active_tier']
   for row in rows:assert row['active_tier_eligible']==(row['locally_eligible']and(catalog!='base_control'or row['position']in tier.get(active,[])))
   count=sum(r['locally_eligible']for r in rows);assert count==ref['expected_locally_eligible_counts'][caseid+'/'+catalog];eligiblecounts[caseid+'/'+catalog]=count
   case_checks.append(dict(catalog=catalog,positions=len(rows),eligible=count,active_tier=active))
  results.append(dict(case_id=caseid,task=task,catalogs=case_checks))
 assert total==ref['nomination_positions']==1183 and len(results)==7
 return dict(status='passed',bindings=7,catalog_groups=49,positions=total,constructed_format_safe_rows=fullgrammar,cases=results,product_or_preparer_or_grader_or_oracle_imports=False)
if __name__=='__main__':print(json.dumps(main()))
