"""Independent bounded finite witness search on frozen software input; no product imports."""
import hashlib
import json
import time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
INPUT=ROOT/'artifacts/judge-fixtures/s2d/actual-independent-reference-v3/solver-input.json'

def canonical(x):
    return json.dumps(x,sort_keys=True,separators=(',',':'),ensure_ascii=False,allow_nan=False).encode()
def sha(b):return hashlib.sha256(b).hexdigest()

def main():
    started=time.monotonic_ns();raw=INPUT.read_bytes();assert sha(raw)=='1793caca0856a2b2f73548d153ac10db2ad8b66b727cc8c65c44cdd0e8d9c415'
    value=json.loads(raw);visits=0;solutions=[]
    # Exactly one P1 panel: try the two actual P1 groups in frozen order. No changed quota.
    p1=[g['group_id'] for g in value['groups'] if g['family']=='p1'];assert len(p1)==2
    for panel_group in p1:
        attempt=[]
        for group in value['groups']:
            slots=['exact','equivalent','critical','base_control']
            if group['group_id']==panel_group:slots+=['panel_p1_75']
            if group['family']=='sw':slots+=['panel_sw_25','panel_sw_50']
            eligible={slot:[r for r in group['candidates'] if r['catalog_id']==slot and r['state']=='graded' and r['locally_eligible'] is True and r['active_tier_eligible'] is True] for slot in slots}
            order=sorted(slots,key=lambda slot:(len(eligible[slot]),slots.index(slot)))
            def search(i,chosen,used_bytes,used_maps):
                nonlocal visits
                visits+=1;assert visits<=1000000 and time.monotonic_ns()-started<10000000000
                if i==len(order):return dict(chosen)
                slot=order[i]
                for row in eligible[slot]:
                    byte_key=sha(row['admitted_final_json'].encode())
                    map_key=sha(b'fixture-s2c-map-v2\0'+canonical(row['candidate_map']))
                    negative=slot not in ('exact','equivalent')
                    if byte_key in used_bytes or negative and map_key in used_maps:continue
                    found=search(i+1,chosen+[(slot,row)],used_bytes|{byte_key},used_maps|({map_key} if negative else set()))
                    if found is not None:return found
                return None
            found=search(0,[],set(),set())
            if found is None:break
            for slot in slots:
                row=found[slot]
                attempt.append({'group_id':group['group_id'],'slot':slot,'position':row['position'],
                    'admitted_sha256':sha(row['admitted_final_json'].encode()),
                    'map_resource_sha256':sha(b'fixture-s2c-map-v2\0'+canonical(row['candidate_map']))})
        else:
            solutions=attempt;break
    assert len(solutions)==23
    assert sum(r['slot']=='panel_p1_75' for r in solutions)==1
    assert sum(r['slot']=='panel_sw_25' for r in solutions)==sum(r['slot']=='panel_sw_50' for r in solutions)==1
    report={'status':'independent_feasible_witness_found','input_raw_sha256':sha(raw),'witness':solutions,
        'node_visits':visits,'elapsed_ns':time.monotonic_ns()-started,'product_solver_checker_calls':0,
        'scope':'One valid software-only witness; no canonical-optimum claim. Never supplied to actual product solver; frozen existing quotas/candidates only.'}
    p=ROOT/'results/reviews/judge_fixture_s2d_PM_independent_feasible_witness_v1.json'
    with p.open('x') as f:json.dump(report,f,indent=2);f.write('\n')
    print(json.dumps({k:report[k] for k in ('status','node_visits','elapsed_ns','product_solver_checker_calls')}))
if __name__=='__main__':main()
