"""Three syntax-only no-call/exception examples; never executed solver observations."""
import copy,hashlib,json,pathlib
R=pathlib.Path('/home/angkunwu/Documents/RL_LLM');B=R/'artifacts/judge-fixtures/s2d/packet-syntax-reference-v1';OUT=R/'artifacts/judge-fixtures/s2d/call-failure-syntax-reference-v3'
def C(v):return json.dumps(v,sort_keys=True,separators=(',',':'),ensure_ascii=False,allow_nan=False).encode()
def SHA(v):return hashlib.sha256(v).hexdigest()
def H(d,v):return SHA(d.encode()+b'\0'+C(v))
def F(v):return dict(bytes=len(v),sha256=SHA(v))
p=R/'results/reviews/judge_fixture_s2d_exact_packet_addendum_v3.json';proposal=json.loads(p.read_bytes());n=proposal['normative_spec'];manifest=json.loads((B/'manifest.json').read_bytes());oldraw={r['sha256']:(B/r['path']).read_bytes() for r in manifest['raw_files']};raws={}
def store(raw):raws[SHA(raw)]=raw;return F(raw)
def previous(name):
 e=next(v for v in manifest['vectors'] if v['vector_id']==name);return json.loads(oldraw[e['raw_ref']['sha256']])
def rec(name,**fields):
 types=n['records'][name]['exact_fields'];out={k:(1 if t=='literal-int:1' else t.split(':',1)[1]) for k,t in types.items() if t.startswith('literal')};out.update(fields);assert set(out)==set(types);return out
joint=previous('joint');joint['adapter_spec_sha256']=proposal['adapter_spec_sha256'];jsha=H(n['domains']['joint'],joint);store(C(joint))
plan=previous('plan');plan.update(adapter_spec_sha256=proposal['adapter_spec_sha256'],joint_pool_sha256=jsha);psha=H(n['domains']['plan'],plan);store(C(plan))
execution=previous('execution-A');inv=json.loads(oldraw[execution['supplied_inventory_ref']['sha256']]);inv['adapter_spec_sha256']=proposal['adapter_spec_sha256'];execution.update(joint_pool_sha256=jsha,adapter_plan_sha256=psha,supplied_inventory_ref=store(C(inv)));esha=H(n['domains']['execution'],execution);store(C(execution))
input_ref=execution['solver_input_ref'];input_raw=oldraw[input_ref['sha256']];store(input_raw);input_domain=SHA(b'fixture-s2c-input-v2\0'+input_raw)
proofs=[]
for i,kind in enumerate(['local','family','family','family','summary']):
 raw=C(dict(SYNTAX_ONLY_NOT_A_PROOF=True,position=i));proofs.append(dict(kind=kind,raw_ref=store(raw),domain_sha256=SHA(('fixture-s2c-'+('local-proof' if kind=='local' else 'family-proof' if kind=='family' else 'summary')+'-v2').encode()+b'\0'+raw)))
vectors=[]
for name,stage,solver_started,solver_result,checker_started in [('no_solver_authority_failure','authority_recheck',False,None,False),('solver_exception_no_result','solver',True,None,False),('checker_exception_no_result','checker',True,dict(state='software_graph_feasible',verified_input_sha256=input_domain,early_failure_raw_ref=None,counters=[],wall_seconds_hex='0x0.0p+0',hard_CPU_or_AS_isolation_proven=False),True)]:
 delivery=proofs if checker_started else []
 obs=rec('SolveObservation',input_ref=input_ref,expected_input_domain_sha256=input_domain,solver_call_started=solver_started,checker_call_started=checker_started,solver=solver_result,checker=None,delivered_proofs=delivery,proof_capture_complete=checker_started,observed_delivery_count=len(delivery) if checker_started else None)
 obsref=store(C(obs));outcome=rec('AdapterOutcome',state='input_integrity_error' if stage=='authority_recheck' else 'allocation_unavailable',joint_pool_sha256=jsha,adapter_plan_sha256=psha,execution_sha256=esha,solver_input_ref=input_ref,solve_observation_ref=obsref,proof_refs=delivery,checker_state=None,selection=None,failure=dict(stage=stage,reason='authority_invalid' if stage=='authority_recheck' else 'internal_error',diagnostic='SYNTAX ONLY: synthetic failure; no solver/checker call occurred.'))
 for kind,value in [('SolveObservation',obs),('AdapterOutcome',outcome)]:
  raw=C(value);r=store(raw);vectors.append(dict(vector_id=name+'-'+kind,record_type=kind,raw_ref=r,raw_path='raw/'+r['sha256']+'.bin',domain=n['domains']['outcome'] if kind=='AdapterOutcome' else None,domain_sha256=H(n['domains']['outcome'],value) if kind=='AdapterOutcome' else None))
 assert outcome['checker_state'] is None and outcome['selection'] is None
 assert (not solver_started and solver_result is None) or solver_started
 assert not checker_started or solver_result is not None
metadata=dict(schema_version=1,status='syntax_only_design_vectors_for_independent_PM_review_NOT_acceptance',proposal_sha256=SHA(p.read_bytes()),adapter_spec_sha256=proposal['adapter_spec_sha256'],vectors=vectors,external_dependency_manifest={'path':str((B/'manifest.json').relative_to(R)),'sha256':SHA((B/'manifest.json').read_bytes())},raw_files=[dict(path='raw/'+s+'.bin',**F(raw)) for s,raw in sorted(raws.items())],clarification='All returned states/counters/timing fields here are fabricated literal syntax examples, not observations. Payloads intentionally fail actual Problem/TruthCertificate/CatalogPool/Input/Proof validation. No actual7anchor golden is replaced.',source_sha256=SHA(pathlib.Path(__file__).read_bytes()),actual_7anchor_reference_complete=False,product_native_core_SQL_solver_worker_calls=False)
OUT.mkdir(parents=True,exist_ok=False);(OUT/'raw').mkdir()
for s,raw in raws.items():
 with (OUT/'raw'/f'{s}.bin').open('xb') as f:f.write(raw)
with (OUT/'manifest.json').open('xb') as f:f.write(C(metadata))
with (OUT/'prepare_reference.py').open('xb') as f:f.write(pathlib.Path(__file__).read_bytes())
files={str(q.relative_to(OUT)):F(q.read_bytes()) for q in OUT.rglob('*') if q.is_file()}
summary=dict(schema_version=1,status=metadata['status'],root=str(OUT.relative_to(R)),proposal_sha256=SHA(p.read_bytes()),vector_count=6,scenarios=3,files=files,aggregate_bytes=sum(r['bytes'] for r in files.values()),actual_7anchor_reference_complete=False,source_gate=False)
s=R/'results/reviews/judge_fixture_s2d_call_failure_reference_v3.json'
with s.open('x') as f:json.dump(summary,f,sort_keys=True,indent=2);f.write('\n')
print(json.dumps(dict(reference=str(s.relative_to(R)),sha256=SHA(s.read_bytes()),files=len(files),aggregate_bytes=summary['aggregate_bytes'])))
