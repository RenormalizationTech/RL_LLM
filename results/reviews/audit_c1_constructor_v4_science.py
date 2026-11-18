"""Independent installed58 contract-only probe; never launches native work."""
import hashlib
import importlib.abc
import importlib.util
import json
from pathlib import Path
import sys
ROOT=Path('/home/angkunwu/Documents/RL_LLM')
class Block(importlib.abc.MetaPathFinder):
    def find_spec(self,fullname,path=None,target=None):
        if fullname.split('.')[0] in {'torch','numpy','trl','transformers','peft','datasets','safetensors','tokenizers'}:
            raise RuntimeError('forbidden native import:'+fullname)
sys.meta_path.insert(0,Block())
def guard(event,args):
    if event in ('subprocess.Popen','os.system','sqlite3.connect','socket.connect','socket.bind','socket.getaddrinfo','os.mkdir','os.remove','os.rename'):
        raise RuntimeError('forbidden side effect:'+event)
    if event=='open':
        mode=args[1];flags=args[2]
        if (isinstance(mode,str) and any(c in mode for c in 'wax+')) or (isinstance(flags,int) and flags & (1|2|64|512|1024)):
            raise RuntimeError('forbidden file write')
sys.addaudithook(guard)
h=json.loads((ROOT/'artifacts/t9-cpu-recovery/c1-worker-implementation/handoff-v4.json').read_bytes())
path=ROOT/'tools/t9_cpu_recovery/c1_trainer_probe.py';assert hashlib.sha256(path.read_bytes()).hexdigest()==h['source_sha256'][str(path.relative_to(ROOT))]
spec=importlib.util.spec_from_file_location('c1_science_v4',path);m=importlib.util.module_from_spec(spec);sys.modules[spec.name]=m;spec.loader.exec_module(m)
core=json.loads((ROOT/'artifacts/judge-fixtures/s1/implementation/handoff.json').read_bytes());receipt=m.preflight_mock_reward_contracts(core['all_packaged_source_sha256'])
a,b=m.mock_reward_constructor_packet(),m.mock_reward_constructor_packet();assert a==b and a is not b
a['spec_options']['parameters']['stream']=True;assert b['spec_options']['parameters']=={'stream':False}
from cmt_rl.judge_contracts import FrozenJudgeSpec
negatives=[]
for params in [{},{'stream':0},{'stream':True}]:
    packet=m.mock_reward_constructor_packet();packet['spec_options']['parameters']=params
    try:FrozenJudgeSpec.from_options(**packet['spec_options'])
    except ValueError as exc:
        assert 'Explicit non-streaming request required' in str(exc);negatives.append(params)
    else:raise AssertionError('invalid stream admitted')
assert not any(n.split('.')[0] in {'torch','numpy','trl','transformers','peft','datasets','safetensors','tokenizers'} for n in sys.modules)
print(json.dumps(dict(status='passed',receipt=receipt,negative_streams=negatives,fresh_packet_isolation=True,side_effect_guard=True,native_imports=False),sort_keys=True))
