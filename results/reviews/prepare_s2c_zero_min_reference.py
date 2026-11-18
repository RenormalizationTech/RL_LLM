"""Independent one-group ABSTRACT zero-minimum literal; no product solver/physics calls.
The equivalent is an abstract serialization-only byte resource (algebraic=False),
not a claim that the synthetic strings are actual verifier-admitted physics JSON.
"""
from pathlib import Path
from itertools import product
import copy
import hashlib
import json

ROOT=Path(__file__).resolve().parents[2]
P='fixture-s2c-solver-v2'
SLOTS=['exact','equivalent','critical','base_control','panel_p1_75','panel_sw_25','panel_sw_50']
OLD='artifacts/judge-fixtures/s2c/abstract-reference-v2/five_groups_panel-input.canonical.json'
ADD='results/reviews/judge_fixture_s2c_source_boundary_addendum_v1.json'
OUT=ROOT/'artifacts/judge-fixtures/s2c/zero-min-reference-v1'

def C(v):return json.dumps(v,sort_keys=True,separators=(',',':'),ensure_ascii=False,allow_nan=False).encode()
def S(b):return hashlib.sha256(b).hexdigest()
def H(d,v):return S(d.encode()+b'\0'+C(v))
def M(c):return H('fixture-s2c-map-v2',c['candidate_map'])
def ref(c):return dict(catalog_id=c['catalog_id'],position=c['position'])
def main():
    immutable=['results/reviews/judge_fixture_s2c_solver_design_v2.json','results/reviews/judge_fixture_s2c_packet_spec_v2.json','results/reviews/judge_fixture_s2c_abstract_reference.json']
    pins={p:S((ROOT/p).read_bytes())for p in immutable}
    oldbytes=(ROOT/OLD).read_bytes();input_body=json.loads(oldbytes)
    g=copy.deepcopy(input_body['groups'][0]);assert g['group_id']=='g1'
    g['candidates']=[c for c in g['candidates']if c['catalog_id'] in SLOTS[:4]]
    for c in g['candidates']:
        if c['catalog_id']=='equivalent':
            c['algebraic']=False
            c['descriptor_sha256']=S(b'literal-abstract-serialization-only-equivalent-v1')
    input_body['groups']=[g]
    input_body['quotas']=[dict(family='p1',groups=1,panel_p1_75=0,panel_sw_25=0,panel_sw_50=0,algebraic_minimum=0)]
    def rank(c):
        return (H('fixture-s2c-candidate-rank-v2',[P,input_body['plan_sha256'],input_body['role'],g['group_id'],g['pool_sha256'],c['catalog_id'],c['position'],c['descriptor_sha256'],S(c['admitted_final_json'].encode()),M(c)]),SLOTS.index(c['catalog_id']),c['position'],c['descriptor_sha256'],c['admitted_final_json'].encode(),C(c['candidate_map']))
    profiles=[]
    for panel,alg in product((0,1),repeat=2):
        slots=SLOTS[:4]+(['panel_p1_75']if panel else [])
        edges=[[c for c in sorted(g['candidates'],key=rank) if c['catalog_id']==slot and (slot!='equivalent' or int(c['algebraic'])==alg)]for slot in slots]
        candidates=[]
        # Exhaustive finite matching enumeration, NOT the proposed augmenting path implementation.
        for seq in product(*[[None]+es for es in edges]):
            pos=[c['admitted_final_json']for slot,c in zip(slots,seq)if c is not None and slot in SLOTS[:2]]
            neg=[M(c)for slot,c in zip(slots,seq)if c is not None and slot not in SLOTS[:2]]
            if len(pos)!=len(set(pos))or len(neg)!=len(set(neg)):continue
            key=(-sum(c is not None for c in seq),tuple(('1',)if c is None else ('0',)+rank(c)for c in seq));candidates.append((key,seq))
        _,seq=min(candidates,key=lambda x:x[0])
        matching=[dict(slot=s,candidate_ref=ref(c))for s,c in zip(slots,seq)if c is not None]
        feasible=len(matching)==len(slots)
        hall=None if feasible else dict(resource_kind='positive_bytes'if alg else 'negative_maps',slots=['equivalent']if alg else ['panel_p1_75'],neighbor_sha256=[])
        profiles.append(dict(profile=[panel,alg],state='feasible'if feasible else 'infeasible',slot_candidates=[dict(slot=s,candidate_refs=[ref(c)for c in es])for s,es in zip(slots,edges)],matching=matching,chosen_rows=matching if feasible else [],hall=hall))
    assert [p['profile']for p in profiles if p['state']=='feasible']==[[0,0]]
    ih=H('fixture-s2c-input-v2',input_body)
    local=dict(schema_version=1,protocol=P,input_sha256=ih,groups=[dict(group_id='g1',profiles=profiles)])
    lh=H('fixture-s2c-local-proof-v2',local)
    chosen=profiles[0]['chosen_rows']
    assert [(r['slot'],r['candidate_ref']['position'])for r in chosen]==[('exact',0),('equivalent',0),('critical',1),('base_control',0)]
    full=[]
    for row in chosen:
        c=next(c for c in g['candidates']if ref(c)==row['candidate_ref'])
        full.append(dict(catalog_id=c['catalog_id'],position=c['position'],descriptor_sha256=c['descriptor_sha256'],admitted_sha256=S(c['admitted_final_json'].encode()),map_resource_sha256=M(c)))
    option_rank=H('fixture-s2c-option-rank-v2',[P,input_body['plan_sha256'],input_body['role'],'g1','p1',[0,0],full])
    # Literal independently known full frontiers: zero panels / zero algebraic only.
    zero_only='01'+'00'*65
    family=dict(schema_version=1,protocol=P,input_sha256=ih,local_proof_sha256=lh,family='p1',group_order=['g1'],quota=input_body['quotas'][0],state_shape=[11,6],forward_layers=[zero_only,zero_only],suffix_layers=[zero_only,zero_only],state='feasible',chosen_options=[dict(group_id='g1',profile=[0,0],option_rank_sha256=option_rank)],actual_algebraic_count=0)
    assert bytes.fromhex(zero_only)[0]==1 and not any(bytes.fromhex(zero_only)[1:])
    selected=[dict(group_id='g1',**row)for row in chosen]
    summary=dict(schema_version=1,protocol=P,input_sha256=ih,local_proof_sha256=lh,family_proofs=[dict(family='p1',family_proof_sha256=H('fixture-s2c-family-proof-v2',family))],state='software_graph_feasible',selected_refs=selected,counts=dict(groups=1,base_cases=4,panel_cases=0,unique_cases=4,algebraic_by_family=[dict(family='p1',count=0)],control_tiers=[dict(tier=t,count=1 if t=='critical_fallback'else 0)for t in ['partial','noncritical_zero','critical_fallback','none']]),stop=None)
    assert not OUT.exists();OUT.mkdir()
    spec=json.loads((ROOT/'results/reviews/judge_fixture_s2c_packet_spec_v2.json').read_bytes())
    files={}
    for kind,body in dict(input=input_body,local=local,family=family,summary=summary).items():
        name={'input':'Input','local':'LocalProof','family':'FamilyProof','summary':'Summary'}[kind]
        assert set(body)==set(spec['schemas'][name])
        raw=C(body);p=OUT/f'{kind}.canonical.json';p.write_bytes(raw)
        domain=spec['hash_domains'][kind]
        files[kind]=dict(path=str(p.relative_to(ROOT)),bytes=len(raw),raw_sha256=S(raw),domain=domain,packet_sha256=H(domain,body))
    assert pins=={p:S((ROOT/p).read_bytes())for p in immutable}
    report=dict(schema_version=1,scope='NEW independent one-group ABSTRACT minimum0 reference; v2files untouched; no role/physics/corpus authority',source_sha256=S(Path(__file__).read_bytes()),source_boundary_addendum_sha256=S((ROOT/ADD).read_bytes()),old_input_raw_sha256=S(oldbytes),unchanged_v2_sha256=pins,files=files,expected_state='software_graph_feasible',expected_profiles=[[0,0]],expected_counts=summary['counts'],expected_option_rank_sha256=option_rank,frontier_note='All4forward/suffixlayers contain only state[panels0,alg0]. No reachableALG5. Min0 mustacceptALG0; hardcodedterminalALG5 incorrectlyreportsinfeasible.',expected_chosen_rows=selected,pool_label_is_uninterpreted_synthetic=True,equivalent='Abstract serialization-only bytevariant, algebraicFalse; stringsT/E are abstract resources, NOT certified physics finals.',new_physics_groups=False,production_rows=False,product_implementation=False,native_calls=False)
    path=ROOT/'results/reviews/judge_fixture_s2c_zero_min_reference.json';assert not path.exists();path.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(dict(path=str(path.relative_to(ROOT)),sha256=S(path.read_bytes()),packets=4,profiles=4,frontiers=4,actual_algebraic_count=0),indent=2))
if __name__=='__main__':main()
