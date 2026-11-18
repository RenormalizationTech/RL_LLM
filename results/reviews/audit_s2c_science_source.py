"""Final installed abstract solver source/pins, literal proofs and one resource boundary.
No product source mutation, physics/role/native/model calls or broad suite.
"""
from pathlib import Path
import hashlib,json,sys,zipfile
from unittest.mock import patch
import cmt_rl.fixture_solver as api
from cmt_rl.fixture_solver_contracts import PacketRef,packet_hash
ROOT=Path(__file__).resolve().parents[2]
def S(b):return hashlib.sha256(b).hexdigest()
def load(p):return json.loads((ROOT/p).read_bytes())
def main():
    hp='artifacts/judge-fixtures/s2c/implementation/handoff.json';h=load(hp)
    assert S((ROOT/hp).read_bytes())=='a3673dfa675df4b299e610639837351988caca08cda5351ac5418033c090bb43'
    site=ROOT/h['wheel']['environment']/'lib/python3.13/site-packages'
    assert str(api.__file__).startswith(str(site))
    paths=set()
    for key in ('inputs_sha256','new_source_files_sha256','all_packaged_source_sha256','new_test_files_sha256','evidence_sha256'):
        for p,d in h[key].items():assert S((ROOT/p).read_bytes())==d,p;paths.add(p)
    wheel=ROOT/h['wheel']['path'];assert S(wheel.read_bytes())==h['wheel']['sha256']
    with zipfile.ZipFile(wheel)as z:
        assert len(z.namelist())==73
        for p,d in h['all_packaged_source_sha256'].items():
            rel=p.removeprefix('src/')
            assert S(z.read(rel))==S((site/rel).read_bytes())==S((ROOT/h['wheel']['build_source']/p).read_bytes())==d,p
        assert len([p for p in z.namelist()if p.endswith('py.typed')])==2
    old=load('artifacts/judge-fixtures/s2b/implementation/handoff.json')['all_packaged_source_sha256'];assert len(old)==64
    assert all(h['all_packaged_source_sha256'][p]==d for p,d in old.items())
    groups=load('results/reviews/judge_fixture_s2c_abstract_reference.json')['cases']
    zero=load('results/reviews/judge_fixture_s2c_zero_min_reference.json')
    literals=[g['files']for g in groups]+[zero['files']];saved=[]
    for files in literals:
        raw=(ROOT/files['input']['path']).read_bytes();pin=files['input']['packet_sha256']
        expected=tuple((ROOT/files[k]['path']).read_bytes()for k in ('local','family','summary'))
        refs=tuple(PacketRef(k,len(b),packet_hash(k,b))for k,b in zip(('local','family','summary'),expected))
        result=api.solve_abstract(raw,pin)
        assert result.state=='software_graph_feasible'and tuple(p.raw for p in result.packets)==expected
        checked=api.check_abstract(raw,pin,expected,refs);assert checked.state=='software_graph_feasible'
        saved.append((raw,pin,expected,refs))
    raw,pin,packets,refs=saved[-1]
    original=api._Budget
    def at_matching_cap():
        b=original();b.counters['matching_edge_visits']=dict(api.COUNTER_LIMITS)['matching_edge_visits'];return b
    with patch.object(api,'_Budget',at_matching_cap):
        solve=api.solve_abstract(raw,pin)
        assert solve.state=='allocation_unavailable'and json.loads(solve.packets[-1].raw)['stop']['reason']=='operation_limit'
        try:
            check=api.check_abstract(raw,pin,packets,refs)
        except Exception as exc:
            fault={'exception_type':type(exc).__name__,'text':str(exc)[:1600]}
        else:fault={'returned_state':check.state,'failure_reason':None if check.failure is None else check.failure.reason}
    assert fault.get('exception_type')=='ValidationError'and 'operation_limit'in fault['text']
    assert not any(m in sys.modules for m in ('torch','numpy','transformers','trl','peft','datasets'))
    return dict(status='blocker_reproduced',handoff_sha256=S((ROOT/hp).read_bytes()),declared_paths_checked=len(paths),source_build_wheel_installed=66,wheel_entries=73,old_sources_unchanged=64,literal_cases=3,exact_output_packets=9,checker_resource_fault=fault,solver_control='returns allocation_unavailable with stop.reason operation_limit',harness='Exact fixedcounter cap injected into a fresh budget; constants/worker source unchanged. Only one defined bound exhausted.',native_imports=False)
if __name__=='__main__':
    result=main();p=ROOT/'artifacts/judge-fixtures/s2c/implementation/science-source-boundary-v1.json';assert not p.exists();p.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
