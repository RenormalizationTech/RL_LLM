"""Routing-only white-box mocks; no certification, constructors or real solve/check."""
import hashlib
import json
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from cmt_rl import fixture_adapter as a
from cmt_rl import fixture_adapter_contracts as c
from cmt_rl import fixture_solver_contracts as sc

ROOT=Path.cwd()
REF=ROOT/'artifacts/judge-fixtures/s2d/actual-independent-reference-v3'
raw=(REF/'solver-input.json').read_bytes()
domain=sc.packet_hash('input',raw)

def reference(b):
    return c.PositiveFileRef(bytes=len(b),sha256=hashlib.sha256(b).hexdigest())

def mint_mock_registry_state():
    # Private state stub is deliberately NOT a genuine issued authority. It isolates
    # downstream routing after authority recheck, which is mocked/logged below.
    fixed=SimpleNamespace(content_sha256=lambda:'a'*64)
    execution=SimpleNamespace(content_sha256=lambda:'b'*64,solver_input_ref=reference(raw))
    state=a._Prepared(os.getpid(),tuple(range(7)),c.OwnedEvidenceBundle(((reference(raw),raw),)),fixed,fixed,execution,raw,domain)
    handle=object.__new__(a.PreparedSoftwareGraph)
    with a._LOCK:
        a._REGISTRY[handle]=state
    return handle

def run(name,returned,checked=None):
    h=mint_mock_registry_state()
    with patch.object(a,'_check_original') as authority, patch.object(a.solver,'solve_abstract',return_value=returned) as solve, patch.object(a.solver,'check_abstract',return_value=checked) as check:
        value=a.solve_checked_software(h,expected_execution_sha256='b'*64)
    obs=c.SolveObservation.model_validate_json(value.evidence.get(value.solve_observation_ref))
    return dict(case=name,state=value.state,failure=value.failure.wire() if value.failure else None,observation=obs.wire(),authority_rechecks=authority.call_count,mock_solver_calls=solve.call_count,mock_checker_calls=check.call_count)

execution=sc.ExecutionEvidence((),0.0)
badraw=b'bounded raw with explicit wrong domain reference'
bad=sc.ProofPacket('summary',badraw,sc.PacketRef('summary',len(badraw),'0'*64))
goodraw=b'{}'
good=sc.ProofPacket('summary',goodraw,sc.PacketRef('summary',len(goodraw),sc.packet_hash('summary',goodraw)))
rows=[
 run('bounded_wrong_ref',sc.SolveResult('allocation_unavailable',domain,(bad,),None,execution)),
 run('overcount_with_same_bounded_wrong_ref',sc.SolveResult('allocation_unavailable',domain,(bad,)*6,None,execution)),
 run('checker_foreign_input_is_not_validated',sc.SolveResult('allocation_unavailable',domain,(good,),None,execution),sc.CheckResult('allocation_unavailable','f'*64,(),None,execution)),
]
# Normative bytes/closed record fieldsets independently compared to v4 source spec.
p=json.loads((ROOT/'results/reviews/judge_fixture_s2d_exact_packet_addendum_v4.json').read_bytes())
# Locate exact normative object by its frozen content rather than trusting helpers.
expected=c.normative()
assert any(isinstance(v,dict) and v==expected for v in p.values()) or expected==p
field_results={}
for name,definition in expected['records'].items():
    cls=getattr(c,name)
    assert set(cls.model_fields)==set(definition['exact_fields']),name
    field_results[name]=len(cls.model_fields)
report=dict(scope='white-box routing mocks only; no genuine authority minted; no actual solve/check/certifier/catalog/worker calls',pins={str(x):hashlib.sha256(x.read_bytes()).hexdigest() for x in [Path('src/cmt_rl/fixture_adapter.py'),Path('src/cmt_rl/fixture_adapter_contracts.py')]},routing=rows,record_fieldsets=field_results)
print(json.dumps(report,sort_keys=True,indent=2))
