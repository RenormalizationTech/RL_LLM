"""Candidate3 exact pin/delta and original checker-cap closure. No native/role calls."""
from pathlib import Path
import ast,hashlib,json,sys,zipfile
from unittest.mock import patch
import cmt_rl.fixture_solver as api
from cmt_rl.fixture_solver_contracts import PacketRef,packet_hash
ROOT=Path(__file__).resolve().parents[2]
def S(b):return hashlib.sha256(b).hexdigest()
def load(p):return json.loads((ROOT/p).read_bytes())
def main():
    hp='artifacts/judge-fixtures/s2c/implementation/handoff-v3.json';h=load(hp);assert S((ROOT/hp).read_bytes())=='8a4b021379289571c65531bb380f9cbbf6cb28ad93acc0f84331c11e8cafe4dd'
    declared={}
    for key in ('inputs_sha256','new_source_files_sha256','all_packaged_source_sha256','new_test_files_sha256','evidence_sha256'):declared.update(h[key])
    declared.update(h['wheel']['build_metadata_sha256']);declared[h['wheel']['path']]=h['wheel']['sha256'];declared[h['wheel']['sdist']]=h['wheel']['sdist_sha256']
    for p,d in declared.items():assert S((ROOT/p).read_bytes())==d,p
    site=ROOT/h['wheel']['environment']/'lib/python3.13/site-packages';assert str(api.__file__).startswith(str(site))
    with zipfile.ZipFile(ROOT/h['wheel']['path'])as z:
        assert len(z.namelist())==73
        for p,d in h['all_packaged_source_sha256'].items():
            rel=p.removeprefix('src/');assert S(z.read(rel))==S((site/rel).read_bytes())==S((ROOT/h['wheel']['build_source']/p).read_bytes())==d,p
        assert sum(n.endswith('py.typed')for n in z.namelist())==2
    old=load(h['predecessor']['path']);assert S((ROOT/h['predecessor']['path']).read_bytes())==h['predecessor']['sha256']
    assert S((ROOT/old['wheel']['path']).read_bytes())==old['wheel']['sha256']
    oldsite=ROOT/old['wheel']['environment']/'lib/python3.13/site-packages'
    with zipfile.ZipFile(ROOT/old['wheel']['path'])as z:
        for p,d in old['all_packaged_source_sha256'].items():assert S((oldsite/p.removeprefix('src/')).read_bytes())==S(z.read(p.removeprefix('src/')))==d,p
        oldtree=ast.parse(z.read('cmt_rl/fixture_solver_contracts.py'))
    newtree=ast.parse((site/'cmt_rl/fixture_solver_contracts.py').read_bytes());unchanged=[]
    for name in ('Input','LocalProof','FamilyProof','Summary','EarlyFailure'):
        a=next(x for x in oldtree.body if isinstance(x,ast.ClassDef)and x.name==name);b=next(x for x in newtree.body if isinstance(x,ast.ClassDef)and x.name==name)
        assert ast.dump(a,include_attributes=False)==ast.dump(b,include_attributes=False),name;unchanged.append(name)
    old64=load('artifacts/judge-fixtures/s2b/implementation/handoff.json')['all_packaged_source_sha256'];assert all(h['all_packaged_source_sha256'][p]==d for p,d in old64.items())
    refsources=[c['files']for c in load('results/reviews/judge_fixture_s2c_abstract_reference.json')['cases']]+[load('results/reviews/judge_fixture_s2c_zero_min_reference.json')['files']]
    saved=[]
    for files in refsources:
        raw=(ROOT/files['input']['path']).read_bytes();expected=files['input']['packet_sha256'];packets=tuple((ROOT/files[k]['path']).read_bytes()for k in('local','family','summary'));refs=tuple(PacketRef(k,len(b),packet_hash(k,b))for k,b in zip(('local','family','summary'),packets))
        solved=api.solve_abstract(raw,expected);assert solved.state=='software_graph_feasible'and tuple(p.raw for p in solved.packets)==packets
        checked=api.check_abstract(raw,expected,packets,refs);assert checked.state=='software_graph_feasible'and checked.operational_stop is None
        saved.append((raw,expected,packets,refs))
    raw,expected,packets,refs=saved[-1];original=api._Budget;faults=[]
    # Original actual checker cap fault, plus verified-input guard on prevalidation cap.
    for counter,stage,verified in [('matching_edge_visits','local_matching',True),('candidate_rows_validated','input',False)]:
        cap=dict(api.COUNTER_LIMITS)[counter]
        def atcap():
            b=original();b.counters[counter]=cap;return b
        with patch.object(api,'_Budget',atcap):result=api.check_abstract(raw,expected,packets,refs)
        assert result.state=='allocation_unavailable'and result.packet_refs==()and result.failure is None
        assert result.input_sha256==(expected if verified else None)
        assert result.operational_stop is not None and result.operational_stop.reason=='operation_limit'and result.operational_stop.stage==stage
        assert result.operational_stop.family is None and result.operational_stop.group_id is None
        assert dict(result.execution.counters)[counter]==cap and not result.execution.hard_CPU_or_AS_isolation_proven
        faults.append(dict(counter=counter,cap=cap,stage=stage,verified_input=verified,state=result.state,proof_refs=0,failure=None))
    for p in ['results/reviews/judge_fixture_s2c_pm_pin_audit_v3.json','results/reviews/judge_fixture_s2c_installed_pm_audit_v3.json']:
        assert load(p)['handoff_sha256']==S((ROOT/hp).read_bytes())
    assert load('results/reviews/judge_fixture_s2c_checker_stop_pm_v3.json')['status']=='passed'
    assert not any(m in sys.modules for m in('torch','numpy','transformers','trl','peft','datasets'))
    return dict(status='passed',declared_path_pins=len(declared),source_build_wheel_installed=66,wheel_entries=73,typing_markers=2,old64_unchanged=True,candidate2_wheel_and66installed_sources_unchanged=True,unchanged_AST_wire_classes=unchanged,literal_cases=3,exact_output_proof_packets=9,successful_checker_stop=None,resource_faults=faults,native_imports=False)
if __name__=='__main__':
    result=main();p=ROOT/'artifacts/judge-fixtures/s2c/implementation/science-closure-v3.json';assert not p.exists();p.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
