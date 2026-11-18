"""Independent installed S2b source/pin and pure-construction checks, no native/oracle calls."""
from pathlib import Path
from fractions import Fraction
import hashlib,json,sys,zipfile
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[2]
from cmt_rl import fixture_catalog as api
from cmt_rl.fixture_catalog_construct import ConstructionInput,construct,descriptors,ranked_pools
from cmt_rl.fixture_catalog_contracts import SoftwareBinding,CatalogIntegrityError,Descriptor,canonical
from cmt_rl.fixture_catalog_spec import NORMATIVE_BYTES,BINDING_BYTES,SPEC_SHA256,plain,normative,software_bindings
from cmt_rl.private_rubric_contracts import PROBLEM_ADAPTER,VerifiedTruth

def S(b):return hashlib.sha256(b).hexdigest()
def load(p):return json.loads((ROOT/p).read_bytes())
def main():
    hand=load('artifacts/judge-fixtures/s2b/implementation/handoff.json');pm=load('results/reviews/judge_fixture_s2b_pm_audit.json')
    assert pm['status']=='passed' and pm['handoff_sha256']==S((ROOT/'artifacts/judge-fixtures/s2b/implementation/handoff.json').read_bytes())
    assert pm['installed_source_sha256']==hand['new_source_files_sha256']
    assert S((ROOT/'results/reviews/audit_judge_fixture_s2b_pm.py').read_bytes())==pm['source_sha256']
    for p,h in pm['inputs_sha256'].items(): assert S((ROOT/p).read_bytes())==h,p
    checked=set()
    for key in ('inputs_sha256','new_source_files_sha256','all_packaged_source_sha256','new_test_files_sha256','evidence_sha256'):
        for p,h in hand[key].items(): assert S((ROOT/p).read_bytes())==h,p;checked.add(p)
    site=ROOT/'.venv-judge-fixture-s2b-core/lib/python3.13/site-packages';wheel=ROOT/hand['wheel']['path']
    assert S(wheel.read_bytes())==hand['wheel']['sha256']
    with zipfile.ZipFile(wheel)as z:
        assert len(z.namelist())==71
        for p,h in hand['all_packaged_source_sha256'].items():
            rel=p.removeprefix('src/');assert S(z.read(rel))==S((site/rel).read_bytes())==S((ROOT/'artifacts/judge-fixtures/s2b/implementation/build-source'/p).read_bytes())==h,p
        assert len([n for n in z.namelist()if n.endswith('py.typed')])==2
    assert str(api.__file__).startswith(str(site))
    old=load('artifacts/judge-fixtures/s2a/handoff.json')['all_packaged_source_sha256'];assert len(old)==60
    assert all(hand['all_packaged_source_sha256'][p]==h for p,h in old.items())
    spec=load('artifacts/judge-fixtures/s2/s2b-catalog-addendum-v2.json')['normative']
    assert NORMATIVE_BYTES==canonical(spec) and S(b'fixture-s2b-spec-v1\0'+NORMATIVE_BYTES)==SPEC_SHA256
    assert BINDING_BYTES==(ROOT/'results/reviews/judge_fixture_s2b_software_bindings.json').read_bytes()
    assert plain(normative())==spec and len(software_bindings())==7
    golden=load('results/reviews/judge_fixture_s2b_candidate_reference.json');entries={e['binding']['software_case_id']:e for e in software_bindings()};contexts={}
    for case_id,entry in entries.items():
        t=next(c for c in golden['cases']if c['case_id']==case_id and c['catalog']=='exact')['expected'][0]['complete_map']
        values=tuple((tuple(k),Fraction(*q))for k,q in t);baseline=()
        if entry['task']=='normal_order':
            zeros={k:Fraction(0)for k,_ in values};public=json.loads(entry['problem_json'])
            for term in public['input_terms']:
                w=term['word'];c=term['coefficient'];zeros[(0,w.count('adag'),w.count('a'))]+=Fraction(c['numerator'],c['denominator'])
            baseline=tuple(zeros.items())
        contexts[case_id]=ConstructionInput(entry['task'],values,entry['proposed_final_json'].encode(),entry['binding_sha256'],baseline)
    positions=raw_count=0
    for c in golden['cases']:
        ctx=contexts[c['case_id']];ds=descriptors(c['catalog'])
        assert [d.projection()for d in ds]==spec['tables'][c['catalog']]
        for d,e in zip(ds,c['expected'],strict=True):
            got=construct(ctx,c['catalog'],d);positions+=1
            assert got.reason==e['construction_reason']
            assert [list(x)for x in got.resolved_keys]==e['selected']
            assert [list(x)for x in got.keep_keys]==e['keep']
            assert [list(x)for x in got.changed_keys]==e['changed']
            assert {k:[list(q)for q in v]for k,v in ranked_pools(ctx,c['catalog'],d.admission_gate.target_ticks).items()}==e['ranked']
            if 'raw_json'in e:
                raw_count+=1;assert got.raw==e['raw_json'].encode() and S(got.raw)==e['raw_sha256'];assert json.loads(json.dumps(got.proposed_map))==e['complete_map']
            else:assert got.raw is None
    # No live authority is fabricated: an unregistered incomplete clone MUST stop before grader.
    entry=entries['pm-nonzero_cubic'];binding=SoftwareBinding.model_validate_json(canonical(plain(entry['binding'])));problem=PROBLEM_ADAPTER.validate_json(entry['problem_json'])
    with patch.object(api,'grade_private',side_effect=AssertionError('foreign truth reached grader')):
        try:api.build_software_catalog(problem,object.__new__(VerifiedTruth),binding,'exact',SPEC_SHA256)
        except CatalogIntegrityError:pass
        else:raise AssertionError('unregistered authority accepted')
    # Internal control-flow mock only; bypass authorization explicitly, do not claim real certification.
    ctx=contexts['pm-nonzero_cubic']
    with patch.object(api,'_authorize',return_value=(binding,ctx)),patch.object(api,'grade_private',side_effect=RuntimeError('injected offline mock fault')):
        aborted=api.build_software_catalog(problem,object.__new__(VerifiedTruth),binding,'equivalent',SPEC_SHA256)
    assert aborted.state=='unavailable'and aborted.abort_reason=='internal_error'
    assert aborted.records[0].raw_json_or_null is not None and aborted.records[0].admission_state=='unavailable'
    assert all(x.construction_state=='not_evaluated_due_to_abort'for x in aborted.records[1:])
    assert not any(x.locally_eligible for x in aborted.records)
    assert not any(x in sys.modules for x in ('torch','numpy','transformers','peft','safetensors'))
    return dict(status='passed',declared_paths_checked=len(checked),source_wheel_build_installed_modules=64,wheel_entries=71,typing_markers=2,old_modules_unchanged=60,pure_constructor_positions=positions,raw_and_map_comparisons=raw_count,foreign_authority_before_grade=True,mock_internal_abort_prefix_passed=True,new_oracle_calls=0,native_imports=False,PM_behavioral_audit='actual_passed_bound_to_current_handoff_and_4installed_sources')
if __name__=='__main__':print(json.dumps(main(),indent=2,sort_keys=True))
