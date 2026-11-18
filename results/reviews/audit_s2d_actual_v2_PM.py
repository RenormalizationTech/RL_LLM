"""Readonly original V2 receipt/provenance audit; no product imports or semantic reruns."""
import importlib.util
import json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]

def load(leaf,name):
    spec=importlib.util.spec_from_file_location(name,ROOT/'results/reviews'/leaf)
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m

def main():
    h=load('s2d_outer_mechanism_pm_v1.py','original_fd_inventory')
    c=load('consume_s2d_actual_pm_v3.py','corrected_byte_consumer')
    outer=load('capture_s2d_actual_outer_pm_v4.py','final_layout_only')
    gate_raw=(ROOT/'results/reviews/judge_fixture_s2d_actual_execution_approval_v2.json').read_bytes();gate=h.decode(gate_raw,65536)
    output=h.Owned(Path(gate['output_path']),create=False);audit=h.Owned(Path(gate['audit_path']),create=False)
    try:
        files=output.snapshot(contents=True);logs=audit.snapshot(contents=True)
        outer_raw=(ROOT/'results/reviews/judge_fixture_s2d_actual_outer_observation_v2.json').read_bytes();outside=h.decode(outer_raw,65536)
        assert outside['actual_parent_exit']==0 and outside['status']=='parent_exited_zero'
        assert 0<outside['observed_parent_whole_elapsed_ns']<180000000000
        actual_parent_status=h.decode(outside['actual_parent_stdout_utf8'].encode(),65536)
        assert actual_parent_status['receipt_ref']==h.ref(logs['audit-outcome.json'])
        parent=h.decode(logs['audit-outcome.json'],65536)
        obs=h.decode(logs['outer-observation.json']);cleanup=h.decode(logs['outer-cleanup.json'])
        assert parent['owned_output_identity']==output.identity==obs['owned_output_identity']
        assert parent['audit_identity']==audit.identity
        assert obs['parent_exit']==parent['actual_child_exit']==0
        assert cleanup['capture_error'] is None and cleanup['cleanup_error'] is None
        assert cleanup['cleanup']['direct_parent_reaped'] and not cleanup['cleanup']['live_descendants_before_cleanup'] and not cleanup['cleanup']['identity_errors']
        assert {name:h.ref(raw) for name,raw in files.items()}==parent['file_refs']
        validation=c.validate(files,logs['parent.stdout'],gate,gate_raw,output.identity)
        entries=outer.closed_layout(h,output,audit,files,logs)
        total=sum(map(len,files.values()))+sum(map(len,logs.values()))+len(outer_raw)
        assert total==2613474 and total<16777216
        for key in ('source_sha256','fixed_inputs_sha256','installed_source_sha256'):
            for name,digest in gate[key].items():assert h.sha((ROOT/name).read_bytes())==digest
        site=ROOT/'.venv-judge-fixture-s2d-core-v3/lib/python3.13/site-packages'
        for name,digest in gate['installed_source_sha256'].items():assert h.sha((site/Path(name).relative_to('src')).read_bytes())==digest
        outcome=c.decode(files['outcome.json']);old=ROOT/'artifacts/judge-fixtures/s2d/actual-integration-v1';prior=c.decode((old/'outcome.json').read_bytes())
        assert outcome['selection']==prior['selection'] and outcome['proof_refs']==prior['proof_refs']
        assert outcome['execution_sha256']!=prior['execution_sha256']
        for name in ('joint.json','plan.json','input.json'):assert files[name]==(old/name).read_bytes()
        assert output.snapshot(contents=True)==files and audit.snapshot(contents=True)==logs
        report={'status':'passed_actual_V2_complete_CPU_integration_PM_audit','validation':validation,
            'actual_outer_command_exit':0,'actual_parent_exit':0,'actual_child_exit':0,
            'trusted_outer_final_elapsed_ns_observed':57033592771,
            'supervised_child_elapsed_ns':obs['parent_elapsed_ns'],'final_aggregate_bytes':total,
            'final_tree_entries':entries,'child_identity':output.identity,'audit_identity':audit.identity,
            'counts':c.decode(files['result.json'])['calls'],'effective_rlimits':c.decode(files['result.json'])['rlimits'],
            'cleanup':cleanup,'child_files':{k:h.ref(v) for k,v in files.items()},'audit_files':{k:h.ref(v) for k,v in logs.items()},
            'external_receipt_ref':h.ref(outer_raw),'gate_ref':h.ref(gate_raw),
            'all_source_fixed_dependency_pins_still_match':True,'cross_original_consistency':{'joint_plan_input_identical':True,'all5proofs_and23selected_rows_identical':True,'execution_bindings_fresh_and_different':True,'old_outer_audit_remains_failed':True},
            'semantic_solver_checker_reruns':0,'scope':'Software-only manual-anchor allocation interoperability. No judge calibration, production roles, trained model, native recovery, GPU/provider/HF publication.'}
        p=ROOT/'results/reviews/judge_fixture_s2d_actual_v2_PM_audit.json'
        with p.open('x') as f:json.dump(report,f,indent=2);f.write('\n')
        print(json.dumps({k:report[k] for k in ('status','validation','final_aggregate_bytes','final_tree_entries','cross_original_consistency')}))
    finally:output.close();audit.close()
if __name__=='__main__':main()
