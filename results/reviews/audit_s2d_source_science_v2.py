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
# V2 routing-only closure; no genuine authorities, no actual solver/checker.
def make_good(data):
    return sc.ProofPacket('summary',data,sc.PacketRef('summary',len(data),sc.packet_hash('summary',data)))
def SR(packets):
    return sc.SolveResult('allocation_unavailable',domain,packets,None,execution)
rows=[]
rows.append(run('P1_bad_ref_count',SR((bad,)*6)))
rows.append(run('P1_bad_ref_aggregate',SR((bad,make_good(b'x'*8388608)))))
rows.append(run('P1_valid_overcount',SR((good,)*6)))
rows.append(run('P2_foreign_input',SR((good,)),sc.CheckResult('allocation_unavailable','f'*64,(),None,execution)))
early=sc.EarlyFailure(state='allocation_unavailable',stage='input',reason='byte_limit',expected_input_sha256='f'*64)
rows.append(run('P2_foreign_early_failure',SR((good,)),sc.CheckResult('allocation_unavailable',None,(),early,execution)))
rows.append(run('P2_foreign_ref',SR((good,)),sc.CheckResult('allocation_unavailable',domain,(sc.PacketRef('summary',2,'0'*64),),None,execution)))
rows.append(run('P2_valid_integrity_checker',SR((good,)),sc.CheckResult('input_integrity_error',domain,(),None,execution)))
rows.append(run('checker_oversized_integer_diagnostic',SR((good,)),sc.CheckResult('allocation_unavailable',domain,(sc.PacketRef('summary',10**5000,'0'*64),),None,execution)))
for row in rows:
    assert row['authority_rechecks']==7 and row['mock_solver_calls']==1
for row in rows[:2]:
    assert row['state']=='input_integrity_error' and row['observation']['solver'] is None and row['mock_checker_calls']==0
assert rows[2]['state']=='allocation_unavailable' and rows[2]['observation']['solver'] is not None
for row in rows[3:6]:
    assert row['state']=='input_integrity_error' and row['observation']['checker'] is None
assert rows[6]['state']=='input_integrity_error' and rows[6]['observation']['checker'] is not None
report={'scope':'private white-box routing mocks only; no genuine authority minted or actual certification/catalog/solver/checker/worker calls','reviewed_source_sha256':{str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in [Path('src/cmt_rl/fixture_adapter.py'),Path('src/cmt_rl/fixture_adapter_contracts.py')]},'routing':rows}
print(json.dumps(report,sort_keys=True,indent=2))
