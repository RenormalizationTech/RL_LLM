"""Routing-only white-box mocks; no certification, constructors or real solve/check."""
import hashlib
import json
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import importlib.util
import sys
V3=Path('artifacts/judge-fixtures/s2d/implementation-v3/source-review-v3/src/cmt_rl/fixture_adapter.py').resolve()
assert hashlib.sha256(V3.read_bytes()).hexdigest()=='8910210bef1f00a2d7be11d78103e865c9b482ddea86b56be5513b529acde8bb'
spec=importlib.util.spec_from_file_location('cmt_rl.fixture_adapter',V3)
a=importlib.util.module_from_spec(spec)
sys.modules['cmt_rl.fixture_adapter']=a
spec.loader.exec_module(a)
assert Path(a.__file__)==V3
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

returned=sc.SolveResult('allocation_unavailable',domain,(good,),None,execution)
checked=sc.CheckResult('allocation_unavailable','f'*64,(sc.PacketRef('summary',10**5000,'0'*64),),None,execution)
row=run('foreign_checker_input_plus_oversized_diagnostic_integer',returned,checked)
assert row['state']=='input_integrity_error' and row['failure']['reason']=='invalid_proof'
assert row['observation']['checker'] is None and row['observation']['checker_call_started']
controls=[]
for number,retained in [(0,True),(1,True),(-1,True),(10**78-1,True),(-(10**78-1),True),(10**78,False),(-(10**78),False)]:
    result=sc.CheckResult('allocation_unavailable',domain,(sc.PacketRef('summary',number,'0'*64),),None,execution)
    cap=a._Capture();meta=a._metadata(result,cap);a._capture_checker_return(result,meta,cap)
    raw=cap.bundle().items[0][1];snap=json.loads(raw)
    assert (snap['returned_packet_refs'] is not None)==retained
    controls.append(dict(number=str(number),retained=retained))
print(json.dumps(dict(combined=row,controls=controls,adapter_import_origin=str(a.__file__),adapter_sha256=hashlib.sha256(V3.read_bytes()).hexdigest()),sort_keys=True,indent=2))
