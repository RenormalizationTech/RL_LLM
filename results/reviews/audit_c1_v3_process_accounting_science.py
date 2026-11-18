"""Pure simulated /proc source probe. No child launch, signal or real /proc query."""
import hashlib
import importlib.abc
import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch
ROOT=Path.cwd();path=ROOT/'results/reviews/audit_c1_native_original_pm_v3.py'
class Block(importlib.abc.MetaPathFinder):
    def find_spec(self,name,path=None,target=None):
        if name.split('.')[0] in {'torch','numpy','transformers','trl','peft','cmt_rl','cmt_verifier'}:raise RuntimeError('forbidden import:'+name)
sys.meta_path.insert(0,Block())
sp=importlib.util.spec_from_file_location('science_v3_accounting',path);m=importlib.util.module_from_spec(sp);sp.loader.exec_module(m)
known={};current=[None];verified=[]
def info(pid):
    if pid==85:return dict(pid=85,parent=84,group=85,session=85,start_ticks=1,state='S')
    if pid==86:return dict(pid=86,parent=85,group=86,session=86,start_ticks=2,state='S')
    if pid==current[0]:
        verified.append(pid);return dict(pid=pid,parent=86,group=pid,session=pid,start_ticks=pid*10,state='R')
    raise FileNotFoundError(pid)
class SimPath:
    def __init__(self,text):self.text=text
    def read_text(self):
        if self.text=='/proc/85/task/85/children':return '86'
        if self.text=='/proc/86/task/86/children':return str(current[0])
        return ''
stop=None
with patch.object(m,'proc_info',side_effect=info),patch.object(m,'Path',SimPath):
    for i in range(31):
        current[0]=100+i
        try:m.discover_owned(SimpleNamespace(pid=85),known)
        except ValueError as exc:
            assert str(exc)=='owned_process_count';stop=dict(format_child_number=i+1,known_entries=len(known),currently_existing_simulated_processes=3,new_verified_pid=current[0],new_verified_pid_retained=current[0] in known);break
assert stop==dict(format_child_number=31,known_entries=32,currently_existing_simulated_processes=3,new_verified_pid=130,new_verified_pid_retained=False)
assert 130 in verified
out=dict(status='reproduced_cumulative_retention_limit_with_only_three_simultaneous_processes',wrapper_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),stop=stop,signal_calls=0,child_launches=0,real_proc_reads=0,native_or_core_imports=False)
p=ROOT/'artifacts/t9-cpu-recovery/c1-v3-process-accounting-science.json'
with p.open('x') as f:json.dump(out,f,indent=2,sort_keys=True);f.write('\n')
print(json.dumps(out,sort_keys=True))
