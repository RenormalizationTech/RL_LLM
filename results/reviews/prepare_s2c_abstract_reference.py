"""Preimplementation literal abstract graph goldens; bounded exhaustive enumeration only.
No product/planner/catalog/grader/oracle imports, physics inputs or role rows.
Do not import this independent test constructor into a future product solver.
"""
from pathlib import Path
from itertools import product, combinations
import copy
import hashlib
import json

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'artifacts/judge-fixtures/s2c/abstract-reference-v2'
P='fixture-s2c-solver-v2'
SLOTS=['exact','equivalent','critical','base_control','panel_p1_75','panel_sw_25','panel_sw_50']
SPEC=ROOT/'results/reviews/judge_fixture_s2c_packet_spec_v2.json'
def C(v):return json.dumps(v,sort_keys=True,separators=(',',':'),ensure_ascii=False,allow_nan=False).encode()
def S(b):return hashlib.sha256(b).hexdigest()
def H(d,v):return S(d.encode('ascii')+b'\0'+C(v))
def M(n):return [[[0,0,0],[n,1]]]
def ref(c):return {'catalog_id':c['catalog_id'],'position':c['position']}
def mapid(c):return H('fixture-s2c-map-v2',c['candidate_map'])
def ckey(i,g,c):
    return (H('fixture-s2c-candidate-rank-v2',[P,i['plan_sha256'],i['role'],g['group_id'],g['pool_sha256'],c['catalog_id'],c['position'],c['descriptor_sha256'],S(c['admitted_final_json'].encode()),mapid(c)]),SLOTS.index(c['catalog_id']),c['position'],c['descriptor_sha256'],c['admitted_final_json'].encode(),C(c['candidate_map']))
def grank(i,g):return (H('fixture-s2c-group-rank-v2',[P,i['plan_sha256'],i['role'],g['family'],g['group_id'],g['example_id']]),g['group_id'],g['example_id'])
def options_rank(i,g,bits,rows):
    candidates={ (c['catalog_id'],c['position']):c for c in g['candidates'] }
    refs=[]
    for x in rows:
        c=candidates[(x['candidate_ref']['catalog_id'],x['candidate_ref']['position'])]
        refs.append(dict(catalog_id=c['catalog_id'],position=c['position'],descriptor_sha256=c['descriptor_sha256'],admitted_sha256=S(c['admitted_final_json'].encode()),map_resource_sha256=mapid(c)))
    return H('fixture-s2c-option-rank-v2',[P,i['plan_sha256'],i['role'],g['group_id'],g['family'],bits,refs])
def group(number,panel):
    name=f'g{number}'; rows=[]
    # These map labels and final strings are ABSTRACT resources, never valid physics finals.
    for slot,pos,label,ticks,critical,alg in [('exact',0,'T',4,False,False),('equivalent',0,'E',4,False,True),('critical',0,'A',0,True,False),('critical',1,'B',0,True,False),('base_control',0,'A',0,True,False)]+([('panel_p1_75',0,'C',3,False,False)] if panel else []):
        rows.append(dict(catalog_id=slot,position=pos,descriptor_sha256=S(f'{name}/{slot}/{pos}'.encode()),state='graded',admitted_final_json=label,candidate_map=M({'T':0,'E':0,'A':1,'B':2,'C':3}[label]),ticks=ticks,critical_predicates=['abstract_critical'] if critical else [],algebraic=alg,locally_eligible=True,active_tier_eligible=True,rejection=None))
    return dict(group_id=name,example_id=f'e{number}',family='p1',public_problem_json=C({'kind':'abstract_only','instance':number,'problem_id':f'e{number}'}).decode(),prompt=f'abstract prompt {number}',answer_contract_json=C({'kind':'abstract_contract'}).decode(),truth_map=M(0),pool_sha256=S(f'abstract-only-pool-{number}'.encode()),control_tier='critical_fallback',candidates=rows)
def input_body(n,panel_target):
    return dict(schema_version=1,protocol=P,purpose='abstract_software_graph',role='software',plan_sha256='a'*64,solver_spec_sha256=S(SPEC.read_bytes()),nomination_spec_sha256='d1733c145eefb5ff64ca96c17b4f81afbe8dffc70cc8603251f596c7c3c388cd',quotas=[dict(family='p1',groups=n,panel_p1_75=panel_target,panel_sw_25=0,panel_sw_50=0,algebraic_minimum=5)],groups=[group(j,j==1 and panel_target>0)for j in range(1,n+1)])
def local_literal_enumeration(i):
    local=dict(schema_version=1,protocol=P,input_sha256=H('fixture-s2c-input-v2',i),groups=[])
    for g in sorted(i['groups'],key=lambda x:grank(i,x)):
        proofs=[]
        for panel,alg in product((0,1),repeat=2):
            slots=SLOTS[:4]+(['panel_p1_75']if panel else [])
            edges=[[c for c in sorted(g['candidates'],key=lambda c:ckey(i,g,c)) if c['catalog_id']==slot and (slot!='equivalent' or int(c['algebraic'])==alg)]for slot in slots]
            # Independent brute force, including omitted vertices, on <=5slots and <=2edges/slot.
            candidates=[]
            for seq in product(*[([None]+x)for x in edges]):
                positive=[];negative=[]
                for slot,c in zip(slots,seq):
                    if c is None:continue
                    if slot in ('exact','equivalent'):positive.append(c['admitted_final_json'])
                    else:negative.append(mapid(c))
                if len(positive)!=len(set(positive))or len(negative)!=len(set(negative)):continue
                key=(-sum(c is not None for c in seq),tuple(('1',)if c is None else ('0',)+ckey(i,g,c)for c in seq))
                candidates.append((key,seq))
            _,best=min(candidates,key=lambda x:x[0]);matching=[dict(slot=s,candidate_ref=ref(c))for s,c in zip(slots,best)if c is not None]
            feasible=len(matching)==len(slots);hall=None
            if not feasible:
                # Literal graphs have singleton deficient sets; enumerate all subsets independently.
                for component,indices in [('positive_bytes',[k for k,s in enumerate(slots)if s in ('exact','equivalent')]),('negative_maps',[k for k,s in enumerate(slots)if s not in ('exact','equivalent')])]:
                    found=[]
                    for size in range(1,len(indices)+1):
                        for subset in combinations(indices,size):
                            neighbors=sorted(set(S(c['admitted_final_json'].encode())if component=='positive_bytes' else mapid(c)for k in subset for c in edges[k]))
                            if len(neighbors)<len(subset):found.append((subset,neighbors))
                        if found:break
                    if found:
                        subset,neighbors=found[0];hall=dict(resource_kind=component,slots=[slots[k]for k in subset],neighbor_sha256=neighbors);break
                assert hall is not None
            proofs.append(dict(profile=[panel,alg],state='feasible'if feasible else 'infeasible',slot_candidates=[dict(slot=s,candidate_refs=[ref(c)for c in es])for s,es in zip(slots,edges)],matching=matching,chosen_rows=matching if feasible else [],hall=hall))
        local['groups'].append(dict(group_id=g['group_id'],profiles=proofs))
    return local

def complete_small_goldens(i):
    assert len(i['groups'])in(5,6) # fixed synthetic cases only, no general solver input
    local=local_literal_enumeration(i);ih=H('fixture-s2c-input-v2',i);lh=H('fixture-s2c-local-proof-v2',local)
    lookup={g['group_id']:g for g in i['groups']};order=[g['group_id']for g in local['groups']];q=i['quotas'][0]
    opts=[]
    for lp in local['groups']:
        g=lookup[lp['group_id']];opts.append(sorted([p for p in lp['profiles']if p['state']=='feasible'],key=lambda p:(options_rank(i,g,p['profile'],p['chosen_rows']),p['profile'])))
    def layer(sets):
        # Exhaustive option products, not the proposed DP recurrence.
        data=bytearray(66)
        for seq in product(*sets):
            panels=sum(x['profile'][0]for x in seq);algebraic=sum(x['profile'][1]for x in seq)
            if panels<=q['panel_p1_75']:data[panels*6+min(5,algebraic)]=1
        return data.hex()
    forward=[layer(opts[:j])for j in range(len(opts)+1)];suffix=[layer(opts[j:])for j in range(len(opts)+1)]
    allsolutions=[seq for seq in product(*opts)if sum(x['profile'][0]for x in seq)==q['panel_p1_75'] and sum(x['profile'][1]for x in seq)>=5]
    assert allsolutions
    # In these literal cases feasible sequence is unique, independent of rank tie ordering.
    assert len(allsolutions)==1
    seq=allsolutions[0];chosen=[];selected=[]
    for gid,p in zip(order,seq):
        chosen.append(dict(group_id=gid,profile=p['profile'],option_rank_sha256=options_rank(i,lookup[gid],p['profile'],p['chosen_rows'])))
        selected.extend(dict(group_id=gid,**x)for x in p['chosen_rows'])
    fam=dict(schema_version=1,protocol=P,input_sha256=ih,local_proof_sha256=lh,family='p1',group_order=order,quota=q,state_shape=[11,6],forward_layers=forward,suffix_layers=suffix,state='feasible',chosen_options=chosen,actual_algebraic_count=len(opts))
    summary=dict(schema_version=1,protocol=P,input_sha256=ih,local_proof_sha256=lh,family_proofs=[dict(family='p1',family_proof_sha256=H('fixture-s2c-family-proof-v2',fam))],state='software_graph_feasible',selected_refs=selected,counts=dict(groups=len(opts),base_cases=4*len(opts),panel_cases=q['panel_p1_75'],unique_cases=len(selected),algebraic_by_family=[dict(family='p1',count=len(opts))],control_tiers=[dict(tier=t,count=len(opts)if t=='critical_fallback'else 0)for t in ['partial','noncritical_zero','critical_fallback','none']]),stop=None)
    return {'input':i,'local':local,'family':fam,'summary':summary}
def main():
    assert not OUT.exists();OUT.mkdir(parents=True)
    cases=[]
    for name,n,panel in [('five_groups_panel',5,1),('six_groups_saturation',6,0)]:
        packets=complete_small_goldens(input_body(n,panel));files={}
        for kind,body in packets.items():
            raw=C(body);p=OUT/f'{name}-{kind}.canonical.json';p.write_bytes(raw)
            domain={'input':'fixture-s2c-input-v2','local':'fixture-s2c-local-proof-v2','family':'fixture-s2c-family-proof-v2','summary':'fixture-s2c-summary-v2'}[kind]
            files[kind]=dict(path=str(p.relative_to(ROOT)),bytes=len(raw),raw_sha256=S(raw),domain=domain,packet_sha256=H(domain,body))
        cases.append(dict(name=name,purpose='abstract_software_graph_not_physics',files=files,expected_state='software_graph_feasible',expected_counts=packets['summary']['counts'],expected_group_order=packets['family']['group_order'],frontier_note='Full66-state01byte layers retained, computed by small Cartesian enumeration, never product DP. Sixth algebraic group reports actual6 while stored terminal count saturates5.'))
    alias=input_body(5,1)
    first=alias['groups'][0];second=alias['groups'][1]
    changed=json.loads(first['public_problem_json']);changed['problem_id']=second['example_id'];second['public_problem_json']=C(changed).decode();second['prompt']=first['prompt'];second['answer_contract_json']=first['answer_contract_json']
    pa=json.loads(first['public_problem_json']);pb=json.loads(second['public_problem_json']);assert pa!=pb;pa.pop('problem_id');pb.pop('problem_id');assert C(pa)==C(pb)
    raw=C(alias);p=OUT/'id-alias-input.canonical.json';p.write_bytes(raw)
    alias_case=dict(path=str(p.relative_to(ROOT)),raw_sha256=S(raw),packet_sha256=H('fixture-s2c-input-v2',alias),expected_state='input_integrity_error',expected_stop=dict(stage='input',reason='identity_conflict',family='p1',group_id='g2'),alias_full_problem_bytes_differ=True,identical_public_task_key=S(b'reward-public-task-v1\0'+C(pa)),identical_prompt_contract=True)
    suffix_cases=[]
    for pref,option,suff,want in [(5,0,0,True),(4,1,0,True),(4,0,2,True),(4,0,0,False),(0,0,5,True),(3,1,0,False)]:
        actual=min(5,pref+option+suff)==5;assert actual==want
        suffix_cases.append(dict(prefix_alg=pref,option_alg=option,suffix_alg=suff,qualifies=want))
    elementary=[
      dict(name='greedy_trap',slots=['critical','base_control'],edges=[['A','B'],['A']],expected_assignment=['B','A'],expected_feasible=True),
      dict(name='same_map_different_bytes',slots=['critical','base_control'],edges=[['A'],['A']],bytes=[['a1'],['a2']],expected_assignment=None,expected_feasible=False,hall_slots=['critical','base_control'],hall_neighbors=['A']),
      dict(name='positive_bytes',slots=['exact','equivalent'],edges=[['t0'],['t0','t1']],expected_assignment=['t0','t1'],expected_feasible=True),
      dict(name='control_no_downgrade',slots=['critical','base_control'],edges=[['A'],['A']],inactive_control_edges=['B'],expected_assignment=None,expected_feasible=False),
      dict(name='SW_four_map_hall',slots=['critical','base_control','panel_sw_25','panel_sw_50'],edges=[['A','B'],['A'],['B','C'],['C','D']],expected_assignment=['B','A','C','D'],expected_feasible=True),
      dict(name='SW_four_map_deficit',slots=['critical','base_control','panel_sw_25','panel_sw_50'],edges=[['A','B'],['A'],['B','C'],['C']],expected_assignment=None,expected_feasible=False)]
    for g in elementary:
        assignments=[list(x)for x in product(*g['edges'])if len(x)==len(set(x))]
        assert bool(assignments)==g['expected_feasible']
        if assignments:assert min(assignments)==g['expected_assignment']
    report=dict(schema_version=1,scope='preimplementation literal ABSTRACT graph/hash/witness/frontier goldens, not scientific fixtures or actual role feasibility',source_sha256=S(Path(__file__).read_bytes()),solver_spec_sha256=S(SPEC.read_bytes()),cases=cases,alias_negative=alias_case,suffix_predicate_goldens=suffix_cases,matching_goldens=elementary,ordered_DP_greedy_negative=dict(purpose='internal ordered-option recurrence unit case, literal ranks not claiming actual hash ranks',groups=[dict(id='a',ranked_profiles=[[0,0],[1,1]]),dict(id='b',ranked_profiles=[[0,1]]),dict(id='c',ranked_profiles=[[0,1]]),dict(id='d',ranked_profiles=[[0,1]]),dict(id='e',ranked_profiles=[[0,1]])],target_panel=1,target_algebraic=5,expected_profiles=[[1,1],[0,1],[0,1],[0,1],[0,1]],greedy_first_fails=True),hash_graph='Spec has no golden/design/output hash. Each input includes rawspecSHA; local->input, family->input/local, summary->input/local/family. No packet includes own hash.',production_rows=False,new_physics_groups=False,product_solver=False,native_calls=False)
    p=ROOT/'results/reviews/judge_fixture_s2c_abstract_reference.json';assert not p.exists();p.write_text(json.dumps(report,indent=2)+'\n');print(p,S(p.read_bytes()))
if __name__=='__main__':main()
