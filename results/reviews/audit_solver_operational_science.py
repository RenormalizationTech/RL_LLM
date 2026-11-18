"""Independent settled-byte audit only. Never imports/launches solver or runner."""
import hashlib
import json
from pathlib import Path
import stat
ROOT=Path.cwd();BASE=ROOT/'artifacts/judge-fixtures/s2c/operational-v1';AUDIT=ROOT/'artifacts/judge-fixtures/s2c/operational-audit-v1'
def C(x):return json.dumps(x,sort_keys=True,separators=(',',':'),ensure_ascii=False,allow_nan=False).encode()
def H(raw):return hashlib.sha256(raw).hexdigest()
def R(raw):return dict(bytes=len(raw),sha256=H(raw))
def unique(pairs):
    x={}
    for k,v in pairs:assert k not in x;x[k]=v
    return x
inventory={}
def read(p):
    p=Path(p);assert stat.S_ISREG(p.lstat().st_mode)
    raw=p.read_bytes();inventory[str(p.relative_to(ROOT))]=R(raw);return raw

def J(p):
    raw=read(p);x=json.loads(raw,object_pairs_hook=unique,parse_constant=lambda x:(_ for _ in ()).throw(ValueError(x)));
    if BASE in Path(p).parents or AUDIT in Path(p).parents: assert C(x)==raw
    return x

def domain(kind,raw):return H(('fixture-s2c-'+ {'input':'input','local':'local-proof','family':'family-proof','summary':'summary'}[kind]+'-v2').encode()+b'\0'+raw)
gp=ROOT/'results/reviews/judge_fixture_s2c_operational_execution_approval.json';g=J(gp);assert H(read(gp))=='3d3a5cab73a909f3b692e4d2a582653d09fcee121702ee3a0fd38e8012eff34a'
assert g['decision']=='approve_S2c_original_operational_cases'
for pins in (g['source_sha256'],g['input_sha256']):
    for p,s in pins.items():assert H(read(ROOT/p))==s,p
sa=J(ROOT/'results/reviews/judge_fixture_s2c_operational_source_acceptance.json');assert sa['source_sha256']==g['source_sha256']
core=J(ROOT/'artifacts/judge-fixtures/s2c/implementation/handoff-v3.json');corepins=core['all_packaged_source_sha256'];assert len(corepins)==66
for p,s in corepins.items():assert H(read(ROOT/'.venv-judge-fixture-s2c-core-v3/lib/python3.13/site-packages'/p.removeprefix('src/')))==s
campaign=J(AUDIT/'campaign.json');assert campaign['status']=='passed' and type(campaign['attempts_per_case']) is int and campaign['attempts_per_case']==1
cases=['five_groups_panel','six_groups_saturation','zero'];assert [x['case'] for x in campaign['cases']]==cases
assert set(p.name for p in BASE.iterdir())==set(cases+[c+'-control' for c in cases])
reports=[]
for c,entry in zip(cases,campaign['cases']):
    out=BASE/c;ctl=BASE/(c+'-control');intent=J(AUDIT/(c+'-intent.json'));obs=J(AUDIT/(c+'-parent-observation.json'));q=J(AUDIT/(c+'-qualified.json'))
    inv=J(ctl/'invocation.json');res=J(out/'child-result.json');body=J(ctl/'outcome.json')
    stdout=read(AUDIT/(c+'-stdout.log'));stderr=read(AUDIT/(c+'-stderr.log'));status=json.loads(stdout,object_pairs_hook=unique);assert C(status)+b'\n'==stdout
    assert entry['qualified_ref']==R(read(AUDIT/(c+'-qualified.json')))
    assert intent['case']==obs['case']==q['case']==inv['case']==body['case']==c
    assert type(intent['attempts']) is int and intent['attempts']==1 and intent['execution_gate_sha256']==H(read(gp))
    assert obs['intent_ref']==R(read(AUDIT/(c+'-intent.json')))
    assert type(obs['parent_exit']) is int and obs['parent_exit']==0 and obs['actual_parent_reaped'] is True and obs['parent_timed_out'] is False
    elapsed=obs['parent_elapsed_ns'];assert type(elapsed) is int and 0<elapsed<180_000_000_000
    assert type(obs['parent_pid']) is int and obs['parent_pid']>0
    assert obs['stdout_ref']==R(stdout) and obs['stderr_ref']==R(stderr) and stderr==b''
    assert q['parent_observation_ref']==R(read(AUDIT/(c+'-parent-observation.json'))) and q['outcome_ref']==R(read(ctl/'outcome.json'))
    assert inv['approval_sha256']==H(read(gp)) and inv['source_sha256']==g['source_sha256'] and intent['source_sha256']==g['source_sha256']
    assert inv['limits']==g['limits'] and inv['output_path']==str(out.relative_to(ROOT))
    actual_identity=dict(device=out.lstat().st_dev,inode=out.lstat().st_ino);assert inv['output_identity']==body['output_identity']==actual_identity
    assert body['invocation_ref']==res['invocation_ref']==R(read(ctl/'invocation.json'))
    assert body['source_sha256']==res['tool_source_sha256']==g['source_sha256']
    assert res['installed_core_sha256']==corepins
    assert inv['core_acceptance_sha256']==body['core_acceptance_sha256']==H(read(ROOT/'results/reviews/judge_fixture_s2c_acceptance.json'))
    assert inv['handoff_sha256']==H(read(ROOT/'artifacts/judge-fixtures/s2c/implementation/handoff-v3.json'))
    assert body['execution_disposition']==status['execution_disposition']=='completed' and body['parent_reason'] is None and body['signal'] is None
    assert type(body['child_exit']) is int and body['child_exit']==0 and body['direct_child_reaped'] is True and body['owned_group_cleanup'] is False
    assert body['identity_intact'] is True and body['inventory_complete'] is True
    assert res['process']==dict(pid=body['child_pid'],group=body['child_pid'],session=body['child_pid']) and type(body['child_pid']) is int and body['child_pid']>0
    assert res['effective_limits']==dict(CPU=[120,120],AS=[536870912]*2,FSIZE=[16777216]*2)
    assert body['operational_stop'] is res['operational_stop'] is res['failure_reason'] is None
    actual={}
    for scope,directory in [('output',out),('control',ctl)]:
        for p in directory.iterdir():
            raw=read(p)
            if scope+'/'+p.name!='control/outcome.json':actual[scope+'/'+p.name]=R(raw)
    assert body['inventory']==actual and body['child_result_ref']==R(read(out/'child-result.json'))
    assert body['prior_artifact_bytes']==sum(x['bytes'] for x in actual.values())
    assert status['receipt_ref']==R(read(ctl/'outcome.json'))
    assert status['total_artifact_bytes']==body['prior_artifact_bytes']+len(read(ctl/'outcome.json'))<=134217728
    assert 0<=res['elapsed_ns']<=body['elapsed_ns']<=status['post_publication_elapsed_ns']<=elapsed
    inp=read(out/'input.json');assert inp==read(ROOT/g['cases'][c]['input_path'])
    assert inv['input_ref']==R(inp) and inv['input_domain_sha256']==res['verified_input_sha256']==g['cases'][c]['input_domain_sha256']==domain('input',inp)
    assert set(p.name for p in out.iterdir())=={'input.json','child-result.json','child.log','proof-0.json','proof-1.json','proof-2.json'}
    assert set(p.name for p in ctl.iterdir())=={'invocation.json','outcome.json'}
    assert len(res['proofs'])==3
    for i,(kind,expected) in enumerate(zip(['local','family','summary'],g['cases'][c]['expected_proofs'])):
        raw=read(out/f'proof-{i}.json');gold=(ROOT/'artifacts/judge-fixtures/s2c/zero-min-reference-v1'/(kind+'.canonical.json') if c=='zero' else ROOT/'artifacts/judge-fixtures/s2c/abstract-reference-v2'/(c+'-'+kind+'.canonical.json'))
        assert raw==read(gold)
        assert expected==dict(kind=kind,**R(raw),packet_sha256=domain(kind,raw))
        assert res['proofs'][i]==dict(name=f'proof-{i}.json',**expected)
    summary=J(out/'proof-2.json');assert summary['input_sha256']==domain('input',inp)
    assert q['classification']==body['solver_state']==body['checker_state']==res['solver_state']==res['checker_state']==summary['state']=='software_graph_feasible'
    log=read(out/'child.log');assert len(log)<=1048576
    lines=log.splitlines();assert len(lines)==1;detail=json.loads(lines[0]);assert detail['solver_failure'] is detail['checker_failure'] is None
    assert detail['solver_execution']['hard_CPU_or_AS_isolation_proven'] is False and detail['checker_execution']['hard_CPU_or_AS_isolation_proven'] is False
    reports.append(dict(case=c,attempts=1,parent_elapsed_ns=elapsed,parent_exit=0,child_process=res['process'],effective_limits=res['effective_limits'],classification=summary['state'],proofs_exact=3,actual_output_identity=actual_identity,artifact_bytes=status['total_artifact_bytes'],outcome_ref=R(read(ctl/'outcome.json'))))
result=dict(schema_version=1,status='passed',cases=reports,pin_maps_verified=dict(source=4,execution_inputs=len(g['input_sha256']),installed_core=66),verified_file_refs=inventory,activity=dict(core_imports=False,child_reruns=False,native_imports=False))
p=ROOT/'artifacts/judge-fixtures/s2c/operational-audit-v1/science-settled-byte-audit.json'
with p.open('x') as f:json.dump(result,f,indent=2,sort_keys=True);f.write('\n')
print(json.dumps(dict(status='passed',cases=reports,files_pinned=len(inventory)),sort_keys=True))
