"""Targeted stdlib-only C1 closure; no native execution or gate creation."""
import hashlib
import importlib.abc
import io
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch
ROOT=Path.cwd()
class Block(importlib.abc.MetaPathFinder):
    def find_spec(self,fullname,path=None,target=None):
        if fullname.split('.')[0] in {'torch','numpy','trl','transformers','peft','datasets','safetensors','tokenizers','cmt_rl','cmt_verifier'}:
            raise RuntimeError('forbidden import:'+fullname)
sys.meta_path.insert(0,Block())
from tools.t9_cpu_recovery import c1_trainer_probe as w, run_c1_trainer_probe as r
from tests.test_t9_cpu_c1_metadata import FullSourceMetadataTests
from tests.test_t9_cpu_c1_supervision import PublicationBoundaryTests
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
hp=ROOT/'artifacts/t9-cpu-recovery/c1-worker-implementation/handoff-v3.json';h=json.loads(hp.read_bytes());pinchecks={}
for key in ['source_sha256','source_snapshot_sha256','input_sha256','runtime_source_sha256','evidence_sha256','protocol_sha256']:
    pins=h[key];bad=[p for p,s in pins.items() if sha(ROOT/p)!=s];assert not bad
    pinchecks[key]={'count':len(pins),'mismatches':bad}
bp=ROOT/h['baseline_verification']['path'];assert sha(bp)==h['baseline_verification']['sha256'];b=json.loads(bp.read_bytes());pins={}
for item in b.values():
    if type(item) is dict:
        for p,s in item.items():
            if type(s) is str and len(s)==64 and (ROOT/p).is_file():
                assert p not in pins or pins[p]==s;pins[p]=s
assert all(sha(ROOT/p)==s for p,s in pins.items());pinchecks['baseline_existing_file_pins']={'count':len(pins),'mismatches':[]}
with patch.dict(r.os.environ,{'HOME':'/original/user','CODEX_HOME':'/original/codex','PATH':'/usr/bin:/bin'},clear=True):
    env=r.launch_environment()
assert 'HOME' not in env and 'CODEX_HOME' not in env
assert w.encode(w.normalize({'nested':[False,1]}))!=w.encode(w.normalize({'nested':[0,True]}))
expired=False
with patch.object(r.time,'monotonic',return_value=181.0):
    try:r._native_verdict(ROOT/'not-opened',{},'1'*64,started=0.0,expected_invocation_raw=b'{}')
    except ValueError as exc:expired=str(exc)=='absolute_wall_limit'
assert expired
names=[(FullSourceMetadataTests,'test_typed_canonical_configuration_guards_preserve_nested_types'),(FullSourceMetadataTests,'test_sanitized_launch_environment_makes_no_hashseed_claim'),(PublicationBoundaryTests,'test_complete_external_observation_and_exact_inventory'),(PublicationBoundaryTests,'test_consumer_rejects_foreign_types_missing_inventory_and_rehashed_forgeries'),(PublicationBoundaryTests,'test_finalization_reuses_original_deadline_and_preserves_late_marker'),(PublicationBoundaryTests,'test_consumer_rehashed_missing_required_evidence_and_nested_forgery')]
stream=io.StringIO();res=unittest.TextTestRunner(stream=stream,verbosity=2).run(unittest.TestSuite(cls(name) for cls,name in names))
log=ROOT/'artifacts/t9-cpu-recovery/c1-worker-implementation/science-closure-v3-targeted.txt'
with log.open('x') as f:f.write(stream.getvalue())
assert res.wasSuccessful(),stream.getvalue()
out=dict(handoff_sha256=sha(hp),pins=pinchecks,targeted_tests=res.testsRun,failures=len(res.failures),errors=len(res.errors),direct_probes=dict(HOME_and_CODEX_HOME_not_repurposed=True,nested_bool_int_distinguished=True,expired_original_deadline_rejected_before_output_access=expired),native_imports=False,native_execution=False,log_sha256=sha(log))
p=ROOT/'artifacts/t9-cpu-recovery/c1-worker-implementation/science-closure-v3-probes.json'
with p.open('x') as f:json.dump(out,f,indent=2,sort_keys=True);f.write('\n')
print(json.dumps(out,sort_keys=True))
