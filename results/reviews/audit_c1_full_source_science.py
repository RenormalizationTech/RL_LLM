"""Narrow stdlib-only source/pin and finalization probes; never execute native work."""
import hashlib
import importlib.abc
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch

ROOT = Path('/home/angkunwu/Documents/RL_LLM')
class Block(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'torch','numpy','trl','transformers','peft','datasets','safetensors','tokenizers','cmt_rl','cmt_verifier'}:
            raise RuntimeError('forbidden audit import: '+fullname)
sys.meta_path.insert(0, Block())
def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()
def load(name, filename):
    spec=importlib.util.spec_from_file_location(name, ROOT/filename)
    m=importlib.util.module_from_spec(spec);sys.modules[name]=m;spec.loader.exec_module(m);return m
worker=load('science_c1_worker','tools/t9_cpu_recovery/c1_trainer_probe.py')
supervisor=load('science_c1_supervisor','tools/t9_cpu_recovery/run_c1_trainer_probe.py')
hp=ROOT/'artifacts/t9-cpu-recovery/c1-worker-implementation/handoff-v2.json'
h=json.loads(hp.read_bytes())
checks={}
for key in ['source_sha256','source_snapshot_sha256','input_sha256','runtime_source_sha256','evidence_sha256']:
    bad=[p for p,s in h[key].items() if sha(ROOT/p)!=s]
    checks[key]={'count':len(h[key]),'mismatches':bad};assert not bad
baseline_path=ROOT/h['baseline_verification']['path']
assert sha(baseline_path)==h['baseline_verification']['sha256']
baseline=json.loads(baseline_path.read_bytes()); pins={}
for value in baseline.values():
    if type(value) is dict:
        for p,s in value.items():
            if type(s) is str and len(s)==64 and (ROOT/p).is_file():
                assert p not in pins or pins[p]==s
                pins[p]=s
bad=[p for p,s in pins.items() if sha(ROOT/p)!=s]; assert not bad
checks['baseline_existing_file_pins']={'count':len(pins),'mismatches':bad}
a={'pad_token_id':False,'nested':{'x':True}}
b={'pad_token_id':0,'nested':{'x':1}}
normal_equal=worker.normalize(a)==worker.normalize(b)
encoded_equal=worker.encode(worker.normalize(a))==worker.encode(worker.normalize(b))
assert normal_equal and not encoded_equal
counts=dict(train_calls=1,native_updates=2,native_generations=2,full_B=4,total_originals=8,G4_ready_vectors=2,G4_format_zero_slots=8,judge_calls=0,native_constructor_seed_sites_preserved=2)
flags={k:False for k in ['judge_cache_created','recoverable','committed_graph','accepted_1024_profile_qualified','RNG_replay_proven','native_repeat_sampler_generator_present']}
with tempfile.TemporaryDirectory(prefix='c1-science-finalizer-') as tmp:
    root=Path(tmp); info=root.stat()
    result=dict(status='passed',output_device=info.st_dev,output_inode=info.st_ino,elapsed_seconds=179.9)
    native=dict(status='native_compatibility_passed',all_adapter_gradients_finite=True,child_data_files={},**counts,**flags)
    (root/'native-result.json').write_text(json.dumps(native))
    with patch.object(supervisor.time,'monotonic',return_value=181.0) as clock:
        verdict=supervisor._native_verdict(root,result,'1'*64)
    deadline_probe=dict(supervised_elapsed_seconds=179.9,current_clock=181.0,clock_reads=clock.call_count,verdict=verdict['status'],COMPLETE_exists=(root/'COMPLETE').is_file())
    assert deadline_probe['verdict']=='passed' and deadline_probe['COMPLETE_exists'] and clock.call_count==0
out=dict(schema_version=1,handoff_sha256=sha(hp),source_sha256=h['source_sha256'],pin_checks=checks,typed_guard_probe=dict(normalized_python_equality=normal_equal,canonical_encoded_equality=encoded_equal),post_supervision_deadline_probe=deadline_probe,native_imports=False,native_execution=False,source_edited=False)
dest=ROOT/'artifacts/t9-cpu-recovery/c1-worker-implementation/science-full-source-v2-probes.json'
with dest.open('x') as f: json.dump(out,f,indent=2,sort_keys=True);f.write('\n')
print(json.dumps(out,sort_keys=True))
