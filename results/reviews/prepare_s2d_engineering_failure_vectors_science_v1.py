"""Literal mock-return expectations. Does NOT invoke product solver/checker/constructors."""
import copy,hashlib,json,pathlib
R=pathlib.Path('/home/angkunwu/Documents/RL_LLM');OUT=R/'artifacts/judge-fixtures/s2d/engineering-failure-vectors-v1'
def C(x):return json.dumps(x,sort_keys=True,separators=(',',':'),ensure_ascii=False,allow_nan=False).encode()
def SHA(x):return hashlib.sha256(x).hexdigest()
def H(d,x):return SHA(d.encode()+b'\0'+C(x))
def F(x):return dict(bytes=len(x),sha256=SHA(x))
p=R/'results/reviews/judge_fixture_s2d_exact_packet_addendum_v4.json';proposal=json.loads(p.read_bytes());n=proposal['normative_spec'];actual=R/'artifacts/judge-fixtures/s2d/actual-independent-reference-v3';am=json.loads((actual/'manifest.json').read_bytes());input_sha=am['solver_input_domain_sha256']
raws={}
def store(x):raws[SHA(x)]=x;return F(x)
ctr_names=['candidate_rows_validated','graph_edge_preprocessing','feasibility_calls','matching_edge_visits','DP_transition_tests','reconstruct_option_checks']
execution=dict(counters=[[name,0] for name in sorted(ctr_names)],wall_seconds_hex='0x0.0p+0',hard_CPU_or_AS_isolation_proven=False)
def early(state,reason):return dict(schema_version=1,protocol='fixture-s2c-software-failure-v1',state=state,stage='input',reason=reason,expected_input_sha256=input_sha,verified_input_sha256=None,summary_sha256=None,selected_refs=[],counts=None)
def result(state,packets=(),failure=None,verified=None):return dict(mock_type='SolveResult',state=state,input_sha256=verified,packets=list(packets),failure=failure,execution=copy.deepcopy(execution))
def checker(state,stop=None,failure=None,verified=None):return dict(mock_type='CheckResult',state=state,input_sha256=verified,packet_refs=[],failure=failure,operational_stop=stop,execution=copy.deepcopy(execution))
def expectation(state,stage,reason,solver_present,checker_started=False,checker_present=False,proof_count=None,complete=False,checker_state=None):
 return dict(outcome_state=state,failure_stage=stage,failure_reason=reason,solver_call_started=True,checker_call_started=checker_started,solver_observation_present=solver_present,checker_observation_present=checker_present,observed_delivery_count=proof_count,proof_capture_complete=complete,retained_proof_refs_count=0 if proof_count is None else proof_count,checker_state=checker_state,selection=None,solve_invocations=1,check_invocations=int(checker_started),additional_solve_or_check_invocations=0,handle_after='CONSUMED_FAILURE',retry=False)
summary=dict(schema_version=1,protocol='fixture-s2c-solver-v2',input_sha256=input_sha,local_proof_sha256=None,family_proofs=[],state='allocation_unavailable',selected_refs=[],counts=None,stop=dict(stage='local_matching',reason='operation_limit',family=None,group_id=None))
raw=C(summary);packet=dict(kind='summary',raw_ref=store(raw),ref=dict(kind='summary',bytes=len(raw),sha256=H('fixture-s2c-summary-v2',summary)))
vec=[]
def add(name,solver,checked,expected):vec.append(dict(case_id=name,role='literal_mock_result_expectation_only',assumptions='If a legitimate prepared handle with these independently bound input bytes is consumed. No such handle is minted by this fixture.',mock_solver_return=solver,mock_checker_return=checked,expected=expected))
add('typed_empty_operational_EarlyFailure',result('allocation_unavailable',failure=early('allocation_unavailable','byte_limit')),None,expectation('allocation_unavailable','solver','byte_limit',True,proof_count=0,complete=True))
add('typed_empty_integrity_EarlyFailure',result('input_integrity_error',failure=early('input_integrity_error','invalid_input')),None,expectation('input_integrity_error','solver','invalid_proof',True,proof_count=0,complete=True))
for claim in ['software_graph_feasible','quota_infeasible']:
 add('empty_claimed_'+claim,result(claim,verified=input_sha),None,expectation('input_integrity_error','proof_capture','invalid_proof',False))
stop=dict(stage='family_dp',reason='operation_limit',family='p1',group_id=None)
add('nonempty_operational_summary',result('allocation_unavailable',[packet],verified=input_sha),checker('allocation_unavailable',verified=input_sha,stop=stop),expectation('allocation_unavailable','checker','operation_limit',True,True,True,1,True,'allocation_unavailable'))
# Deliberately feasible-declared summary is a MOCK identity/ref-consistent packet,
# not a real feasibility proof. No checker is run: its returned stop is supplied.
claimed=copy.deepcopy(summary);claimed['state']='software_graph_feasible';claimed['stop']=None;claimed['counts']={'SYNTAX_ONLY_NOT_COUNTS':True};rr=C(claimed);fakepacket=dict(kind='summary',raw_ref=store(rr),ref=dict(kind='summary',bytes=len(rr),sha256=H('fixture-s2c-summary-v2',claimed)))
add('checker_operational_stop',result('software_graph_feasible',[fakepacket],verified=input_sha),checker('allocation_unavailable',verified=input_sha,stop=stop),expectation('allocation_unavailable','checker','operation_limit',True,True,True,1,True,'allocation_unavailable'))
rejection=early('input_integrity_error','invalid_input');rejection['stage']='proof_parse'
add('checker_explicit_rejection',result('allocation_unavailable',[packet],verified=input_sha),checker('input_integrity_error',failure=rejection),expectation('input_integrity_error','checker','invalid_proof',True,True,True,1,True,'input_integrity_error'))
wrong=copy.deepcopy(packet);wrong['ref']['sha256']='0'*64
add('wrong_domain_ref_dominates_operational_metadata',result('allocation_unavailable',[wrong],verified=input_sha),None,expectation('input_integrity_error','proof_capture','invalid_proof',False))
# Source pins are trusted DECLARATIONS only: these new-two hashes are toy values,
# not actual source pins and never authorize a prepare call.
source=sorted({**n['accepted_baseline_source_sha256'],'src/cmt_rl/fixture_adapter_contracts.py':'9'*64,'src/cmt_rl/fixture_adapter.py':'a'*64}.items());assert len(source)==68
pinvec=[]
variants={
 'missing_one_source_pin':dict(carrier='tuple',pairs=[list(x) for x in source[:-1]]),
 'contradictory_baseline_source_pin':dict(carrier='tuple',pairs=[[k,'0'*64 if k=='src/cmt_rl/__init__.py' else v] for k,v in source]),
 'mapping_not_immutable_tuple':dict(carrier='dict',pairs=[list(x) for x in source]),
 'unsorted_source_tuple':dict(carrier='tuple',pairs=[list(x) for x in reversed(source)]),
}
for name,carrier in variants.items():
 pinvec.append(dict(case_id=name,expected_source_sha256_fixture_carrier=carrier,expected=dict(result_type='PreparationFailure',state='input_integrity_error',stage='preflight',reason='invalid_source_pin',supplied_inventory_ref=None,validation_ref=None,joint_pool_sha256=None,adapter_plan_sha256=None,solver_input_ref=None,validate_pool_calls=0,solve_calls=0,check_calls=0)))
pinvec.append(dict(case_id='missing_required_source_keyword',call_shape={'omit_keyword':'expected_source_sha256'},expected={'exception':'TypeError','function_entered':False,'validate_pool_calls':0,'solve_calls':0,'check_calls':0}))
assert len(vec)==8 and len(pinvec)==5
for v in vec:
 e=v['expected'];assert e['selection'] is None and not e['retry']
 if v['case_id'].startswith('typed_empty'):assert e['check_invocations']==0 and e['observed_delivery_count']==0
 if v['case_id'].startswith('empty_claimed'):assert e['outcome_state']=='input_integrity_error' and e['check_invocations']==0
 if e['checker_state']=='input_integrity_error':assert e['outcome_state']=='input_integrity_error'
manifest=dict(schema_version=1,status='proposed_literal_mock_expectations_for_independent_PM_review_no_execution',proposal_sha256=SHA(p.read_bytes()),adapter_spec_sha256=proposal['adapter_spec_sha256'],actual_input_reference=dict(path=str((actual/'solver-input.json').relative_to(R)),**F((actual/'solver-input.json').read_bytes()),domain_sha256=input_sha),mock_result_cases=vec,source_pin_cases=pinvec,raw_refs=[dict(path='raw/'+h+'.bin',**F(v)) for h,v in sorted(raws.items())],normalization_notes={'mock_field_encoding':'Mock type tags and float hex encode literal dataclass fields; future tests may construct those exact mocks only under their approved test scope. No actual solver/checker is invoked by this reference.', 'invalid_return_admission':'For empty claimed feasible/infeasible or wrong proof-domain ref, no accepted SolverObservation is retained: call_started true, solver observation null, countnull/capturefalse. The raw invalid mock remains explicit evidence, never valid execution. PM must independently review this admission choice before source grant.','nonempty_cases':'Mock records are not accepted proof certificates. These vectors test adapter classification/routing against stipulated trusted-entrypoint mock returns, not actual proof semantics. Checker still independently owns semantic rejection in real execution.','failure_reason_projection':'Operational stop reasons byte_limit/operation_limit retained; integrity rejection uses invalid_proof; actual typed EarlyFailure remains preserved in raw evidence.','authority':'Actual input bytes/domain supply identity only. No live truth, issued handle, calls, counters or wall measurements are claimed. New source hash values are syntax-only declarations.'},frozen_case_count=13,solver_checker_certification_worker_product_calls=False)
OUT.mkdir(parents=True,exist_ok=False);(OUT/'raw').mkdir()
for h,raw in raws.items():
 with (OUT/'raw'/f'{h}.bin').open('xb') as f:f.write(raw)
with (OUT/'manifest.json').open('xb') as f:f.write(C(manifest))
with (OUT/'prepare_reference.py').open('xb') as f:f.write(pathlib.Path(__file__).read_bytes())
files={str(q.relative_to(OUT)):F(q.read_bytes()) for q in OUT.rglob('*') if q.is_file()}
report=dict(schema_version=1,status=manifest['status'],root=str(OUT.relative_to(R)),proposal_sha256=SHA(p.read_bytes()),mock_result_cases=8,external_source_pin_cases=5,files=files,aggregate_bytes=sum(f['bytes'] for f in files.values()),source_gate=False,independent_PM_review_required=True)
p=R/'results/reviews/judge_fixture_s2d_engineering_failure_vectors_science_v1.json'
with p.open('x') as f:json.dump(report,f,sort_keys=True,indent=2);f.write('\n')
print(json.dumps(dict(path=str(p.relative_to(R)),sha256=SHA(p.read_bytes()),cases=13,files=len(files),aggregate_bytes=report['aggregate_bytes'])))
