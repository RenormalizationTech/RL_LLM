"""Pure-metadata operational-runner counterexamples; no core import or case launch."""
from pathlib import Path
import copy,hashlib,importlib.util,json,os,sys,tempfile
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[2]
HP=ROOT/'artifacts/judge-fixtures/s2c/operational-source-v1/handoff.json'
hand=json.loads(HP.read_bytes());snapshot=ROOT/hand['snapshot']
for p,h in hand['source_test_sha256'].items():assert hashlib.sha256((snapshot/p).read_bytes()).hexdigest()==h,p
spec=importlib.util.spec_from_file_location('frozen_operational_runner_v1',snapshot/'tools/judge_fixture_solver/run_abstract.py');lib=importlib.util.module_from_spec(spec);sys.modules[spec.name]=lib;spec.loader.exec_module(lib)
def S(b):return hashlib.sha256(b).hexdigest()

def metadata_fixture(root):
    output=lib.Directory(root/'output');control=lib.Directory(root/'control')
    invocation=control.write('invocation.json',lib.C({'fixture':'metadata_only_no_child'}),65536)
    h=json.loads((ROOT/'artifacts/judge-fixtures/s2c/implementation/handoff-v3.json').read_bytes())
    files=json.loads((ROOT/'results/reviews/judge_fixture_s2c_zero_min_reference.json').read_bytes())['files'];proofs=[];expected=[]
    for index,kind in enumerate(('local','family','summary')):
        raw=(ROOT/files[kind]['path']).read_bytes();saved=output.write(f'proof-{index}.json',raw,8388608)
        p=dict(kind=kind,name=f'proof-{index}.json',**saved,packet_sha256=lib.H(kind,raw));proofs.append(p);expected.append({k:p[k]for k in('kind','bytes','sha256','packet_sha256')})
    inp=(ROOT/files['input']['path']).read_bytes();domain=lib.H('input',inp)
    context=dict(case='zero',acceptance_sha256=S((ROOT/'results/reviews/judge_fixture_s2c_acceptance.json').read_bytes()),core_pins=h['all_packaged_source_sha256'],gate=dict(source_sha256=hand['source_test_sha256'],cases=dict(zero=dict(input_domain_sha256=domain,expected_proofs=expected))))
    obs=dict(child_pid=123,child_exit=0,parent_reason=None,direct_child_reaped=True,owned_group_cleanup=False)
    body=dict(schema_version=1,protocol='fixture-s2c-child-result-v1',invocation_ref=invocation,solver_state='software_graph_feasible',checker_state='software_graph_feasible',verified_input_sha256=domain,proofs=proofs,operational_stop=None,failure_reason=None,effective_limits=dict(CPU=[120,120],AS=[536870912,536870912],FSIZE=[16777216,16777216]),process=dict(pid=123,group=123,session=123),installed_core_sha256=context['core_pins'],tool_source_sha256=hand['source_test_sha256'],elapsed_ns=1)
    return output,control,invocation,context,obs,body

def main():
    results={}
    with tempfile.TemporaryDirectory(prefix='solver-state-science-')as tmp:
        output,control,inv,ctx,obs,body=metadata_fixture(Path(tmp))
        try:
            body['solver_state']=body['checker_state']='quota_infeasible'
            lib.validate_result(body,ctx,inv,obs,output)
            actual=[{k:p[k]for k in('kind','bytes','sha256','packet_sha256')}for p in body['proofs']]
            assert actual==ctx['gate']['cases']['zero']['expected_proofs']and body['verified_input_sha256']==ctx['gate']['cases']['zero']['input_domain_sha256']
            assert lib.disposition(obs,body)==('completed',None)
            cr=output.write('child-result.json',lib.C(body),65536)
            published=lib.publish_outcome(ctx,inv,obs,output,control,lib.time.monotonic(),body,cr)
            assert published['outcome']['execution_disposition']=='completed'and published['outcome']['solver_state']=='quota_infeasible'
            summary=json.loads(output.read('proof-2.json',8388608));assert summary['state']=='software_graph_feasible'
            results['reported_state_vs_pinned_proof']=dict(parent_disposition='completed',reported_solver_checker_state='quota_infeasible',actual_pinned_summary_state=summary['state'],all_parent_run_case_extra_pin_checks_passed=True)
        finally:output.close();control.close()
    with tempfile.TemporaryDirectory(prefix='solver-deadline-science-')as tmp:
        output,control,inv,ctx,obs,body=metadata_fixture(Path(tmp));clock=[179.0];original=control.write
        def finish_late(name,raw,maximum):
            value=original(name,raw,maximum);clock[0]=181.0;return value
        try:
            with patch.object(lib.time,'monotonic',side_effect=lambda:clock[0]),patch.object(control,'write',side_effect=finish_late):
                try:lib.publish_outcome(ctx,inv,obs,output,control,0.0,body,None)
                except RuntimeError as e:error=str(e)
                else:raise AssertionError('late publication not noticed')
            durable=json.loads(control.read('outcome.json',65536))
            assert durable['execution_disposition']=='completed'and 'deadline_elapsed'in error
            results['late_receipt_publication']=dict(caller_exception=error,post_fsync_elapsed_seconds=181,durable_receipt_disposition=durable['execution_disposition'],durable_receipt_elapsed_ns=durable['elapsed_ns'],clock_injection_only=True)
        finally:output.close();control.close()
    # Metadata-only positive preflight fixture, with a contradictory reviewed ancestor pin.
    # Uses genuine installed66 files by hash, but never imports any core package.
    with tempfile.TemporaryDirectory(prefix='solver-pins-science-')as tmp:
        fixture=Path(tmp);pins={}
        def put(relative,raw):
            p=fixture/relative;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(raw);pins[relative]=S(raw);return p
        sources={}
        for name in lib.SOURCES:
            raw=(snapshot/name).read_bytes();put(name,raw);sources[name]=S(raw)
        h=json.loads((ROOT/'artifacts/judge-fixtures/s2c/implementation/handoff-v3.json').read_bytes());put(h['wheel']['path'],(ROOT/h['wheel']['path']).read_bytes())
        hp=put('review/handoff.json',lib.C(h));cp=put('review/core-acceptance.json',lib.C({'scope':'harmless_metadata_fixture'}))
        actual_core=S(cp.read_bytes());conflicting='f'*64;assert actual_core!=conflicting
        ip=put('review/implementation.json',lib.C(dict(decision='approve_tools_only_S2c_operational_runner_source_implementation',operational_case_launch_authorized=False,input_sha256={'review/core-acceptance.json':conflicting})))
        sp=put('review/source-acceptance.json',lib.C(dict(decision='accept_tools_only_solver_operational_source',source_sha256=sources,evidence_sha256={})))
        cases={}
        for case in lib.CASES:
            paths=lib.case_paths(case)
            for p in paths.values():put(str(p.relative_to(ROOT)),p.read_bytes())
            raw=paths['input'].read_bytes();proofs=[]
            for kind in('local','family','summary'):
                b=paths[kind].read_bytes();proofs.append(dict(kind=kind,**lib.ref(b),packet_sha256=lib.H(kind,b)))
            cases[case]=dict(input_path=str(paths['input'].relative_to(ROOT)),input_domain_sha256=lib.H('input',raw),expected_proofs=proofs)
        gp=fixture/'review/execution.json';gp.write_bytes(lib.C(dict(schema_version=1,decision='approve_S2c_original_operational_cases',source_sha256=sources,input_sha256=pins,limits=lib.LIMITS,cases=cases)))
        previous=Path.cwd()
        try:
            os.chdir(fixture)
            with patch.multiple(lib,ROOT=fixture,EXECUTION=gp,IMPLEMENTATION=ip,SOURCE_ACCEPTANCE=sp,HANDOFF=hp,ACCEPTANCE=cp):context=lib.preflight('zero')
            assert len(context['core_pins'])==66
            results['overwritten_reviewed_ancestor_pin']=dict(preflight_accepted=True,reviewed_implementation_expected_core_acceptance_sha256=conflicting,actual_core_acceptance_sha256=actual_core,execution_gate_pinned_actual_instead_of_reviewed=True,core_imported=False)
        finally:os.chdir(previous)
    assert not any(n in sys.modules for n in('cmt_rl','cmt_verifier','torch','numpy','transformers','trl','peft','datasets'))
    return dict(status='three_metadata_boundary_findings_reproduced',handoff_sha256=S(HP.read_bytes()),source_test_sha256=hand['source_test_sha256'],cases=results,actual_solver_child_launched=False,core_imported=False,source_edited=False)
if __name__=='__main__':
    result=main();out=ROOT/'artifacts/judge-fixtures/s2c/operational-source-science-v1-reproductions.json';assert not out.exists();out.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
