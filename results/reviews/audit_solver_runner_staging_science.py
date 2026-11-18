"""Only a partial staging write fault; run_command is trapped, no child/core launch."""
from pathlib import Path
import importlib.util,json,sys,tempfile
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[2]
p=ROOT/'results/reviews/audit_solver_operational_source_v1_science.py';spec=importlib.util.spec_from_file_location('runner_review_metadata_helpers',p);helper=importlib.util.module_from_spec(spec);sys.modules[spec.name]=helper;spec.loader.exec_module(helper);lib=helper.lib
with tempfile.TemporaryDirectory(prefix='solver-staging-review-')as tmp:
    root=Path(tmp);builder=root/'builder';builder.mkdir();output,control,inv,context,obs,body=helper.metadata_fixture(builder)
    output.close();control.close()
    files=json.loads((ROOT/'results/reviews/judge_fixture_s2c_zero_min_reference.json').read_bytes())['files'];raw=(ROOT/files['input']['path']).read_bytes()
    context.update(raw_input=raw,input_ref=lib.ref(raw),gate_ref=lib.ref(b'unit_execution_metadata'),handoff_sha256='a'*64)
    original=lib.Directory.write
    def fail_stage(self,name,body,maximum):
        if name=='input.json':
            original(self,name,b'x',maximum);raise OSError('injected staging ENOSPC')
        return original(self,name,body,maximum)
    with patch.multiple(lib,ROOT=root,BASE=root/'attempts'),patch.object(lib.Directory,'write',fail_stage),patch.object(lib,'run_command',side_effect=AssertionError('staging fault launched child')):
        result=lib.run_case(context)
    out=result['outcome'];assert out['execution_disposition']=='allocation_unavailable'and out['parent_reason']=='source_or_gate_error'
    assert out['child_pid']is None and out['child_exit']is None and out['solver_state']is None and out['checker_state']is None
    assert out['inventory_complete']is True and out['inventory']['output/input.json']==lib.ref(b'x')
    assert out['prior_artifact_bytes']==sum(v['bytes']for v in out['inventory'].values())
    receipt=(root/'attempts/zero-control/outcome.json').read_bytes();assert result['total_artifact_bytes']==out['prior_artifact_bytes']+len(receipt)
    record=dict(status='honest_unavailable_staging_failure',parent_reason=out['parent_reason'],child_launched=False,partial_input_ref=out['inventory']['output/input.json'],inventory_complete=True,inventory_semantics='Complete filesystem enumeration of actual retained bytes, NOT validity of staged input or execution success',prior_artifact_bytes=out['prior_artifact_bytes'],total_bytes_includes_actual_receipt=True,core_imported=any(n in sys.modules for n in('cmt_rl','cmt_verifier')))
    assert not record['core_imported']
    target=ROOT/'artifacts/judge-fixtures/s2c/operational-source-staging-science-v1.json';assert not target.exists();target.write_text(json.dumps(record,indent=2)+'\n');print(json.dumps(record,indent=2))
