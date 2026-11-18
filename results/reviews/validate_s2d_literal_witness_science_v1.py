"""Independent straight-line literal witness validation; no search or product imports."""
import hashlib,json
from collections import Counter
from fractions import Fraction
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
INPUT=ROOT/'artifacts/judge-fixtures/s2d/actual-independent-reference-v3/solver-input.json'
WITNESS=ROOT/'results/reviews/judge_fixture_s2d_PM_independent_feasible_witness_v1.json'
def H(raw):return hashlib.sha256(raw).hexdigest()
def C(v):return json.dumps(v,sort_keys=True,separators=(',',':'),ensure_ascii=False,allow_nan=False).encode()
raw=INPUT.read_bytes();assert H(raw)=='1793caca0856a2b2f73548d153ac10db2ad8b66b727cc8c65c44cdd0e8d9c415'
graph=json.loads(raw);report=json.loads(WITNESS.read_bytes());witness=report['witness'];assert report['input_raw_sha256']==H(raw)
assert type(witness)is list and len(witness)==23
assert len({(r['group_id'],r['slot'])for r in witness})==23
bygroup={g['group_id']:g for g in graph['groups']};assert len(bygroup)==5
assert set(r['group_id']for r in witness)==set(bygroup)
selected=[];group_checks=[]
for item in witness:
 assert set(item)=={'group_id','slot','position','admitted_sha256','map_resource_sha256'}
 assert type(item['position'])is int
 group=bygroup[item['group_id']]
 matches=[r for r in group['candidates']if r['catalog_id']==item['slot']and type(r['position'])is int and r['position']==item['position']]
 assert len(matches)==1
 row=matches[0]
 assert row['state']=='graded'and row['locally_eligible']is True and row['active_tier_eligible']is True and row['rejection']is None
 data=row['admitted_final_json'].encode();assert H(data)==item['admitted_sha256']
 assert H(b'fixture-s2c-map-v2\0'+C(row['candidate_map']))==item['map_resource_sha256']
 full=row['candidate_map'];keys=[tuple(k)for k,pair in full];assert keys==sorted(set(keys))
 for key,(n,d)in full:assert type(n)is int and type(d)is int and d>0 and Fraction(n,d).numerator==n and Fraction(n,d).denominator==d
 assert (row['ticks']==4)==(full==group['truth_map'])
 target={'exact':4,'equivalent':4,'critical':0,'panel_p1_75':3,'panel_sw_25':1,'panel_sw_50':2}.get(item['slot'])
 if target is not None:assert row['ticks']==target
 if item['slot']=='critical':assert row['critical_predicates']
 if item['slot']=='base_control':assert row['ticks']<4
 selected.append((group,item,row))

def tier(row):
 if row['ticks']in(1,2,3):return 'partial'
 assert row['ticks']==0
 return 'critical_fallback'if row['critical_predicates']else'noncritical_zero'
for gid,group in bygroup.items():
 chosen=[(i,r)for g,i,r in selected if g['group_id']==gid];slots={i['slot']for i,r in chosen}
 base={'exact','equivalent','critical','base_control'};allowed=base.copy()
 if group['family']=='p1':allowed.add('panel_p1_75')
 if group['family']=='sw':base.update(('panel_sw_25','panel_sw_50'));allowed.update(('panel_sw_25','panel_sw_50'))
 assert base<=slots<=allowed
 assert len({i['admitted_sha256']for i,r in chosen})==len(chosen)
 negative=[i for i,r in chosen if i['slot']not in('exact','equivalent')]
 assert len({i['map_resource_sha256']for i in negative})==len(negative)
 eligible_control=[r for r in group['candidates']if r['catalog_id']=='base_control'and r['locally_eligible']is True]
 present={tier(r)for r in eligible_control};active=next(t for t in ['partial','noncritical_zero','critical_fallback']if t in present)
 assert active==group['control_tier']
 control=next(r for i,r in chosen if i['slot']=='base_control');assert tier(control)==active
 group_checks.append(dict(group_id=gid,family=group['family'],rows=len(chosen),active_control_tier=active,unique_all_bytes=True,unique_negative_maps=True))
family_checks=[]
for q in graph['quotas']:
 family=q['family'];gs=[g for g in bygroup.values()if g['family']==family]
 rows=[(i,r)for g,i,r in selected if g['family']==family]
 assert len(gs)==q['groups']
 for panel in('panel_p1_75','panel_sw_25','panel_sw_50'):assert sum(i['slot']==panel for i,r in rows)==q[panel]
 algebraic=sum(i['slot']=='equivalent'and r['algebraic']is True for i,r in rows)
 assert min(5,algebraic)>=q['algebraic_minimum']
 family_checks.append(dict(family=family,groups=len(gs),algebraic_equivalences=algebraic,required_algebraic_minimum=q['algebraic_minimum'],rows=len(rows)))
assert Counter(r['slot']for r in witness)==Counter(exact=5,equivalent=5,critical=5,base_control=5,panel_p1_75=1,panel_sw_25=1,panel_sw_50=1)
out=ROOT/'results/reviews/judge_fixture_s2d_independent_witness_science_review_v1.json';assert not out.exists()
result={'schema_version':1,'decision':'confirm_literal_23_row_feasible_witness_for_exact_frozen_input','blockers':[],'input_raw_sha256':H(raw),'input_domain_sha256':H(b'fixture-s2c-input-v2\0'+raw),'witness_raw_sha256':H(WITNESS.read_bytes()),'validator_sha256':H(Path(__file__).read_bytes()),'group_checks':group_checks,'family_checks':family_checks,'slot_counts':dict(Counter(r['slot']for r in witness)),'scope':'Straight-line stdlib validation of supplied literal rows only. No search, product/solver/checker imports or calls, no new data/certification and no canonical-optimum assertion. PM search node/time counters not independently measured.','consequence':'For this exact immutable input/quota/domain, a future product checked quota_infeasible contradicts a directly validated feasible assignment. Preserve outcome and investigate solver/checker/adapter or witness provenance; do NOT accept as mathematically consistent integration, refill, seed solver, alter quotas or retry silently. No feasibility requirement generalized to other inputs.','custody':'Keep witness/this review outside actual solver input and source-grant fixed execution inputs. Do not seed canonical search, bypass actual solver/checker, or inject witness into child. Freeze all prior protocol/history; this is independent evaluation evidence, not a replacement proof or execution grant.'}
out.write_text(json.dumps(result,sort_keys=True,indent=2)+'\n');print(str(out.relative_to(ROOT)),H(out.read_bytes()))
if __name__=='__main__':pass
