"""Independent mock-/proc mechanism checks; no real child, signal or native import."""
import copy
import hashlib
import importlib.abc
import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch
ROOT=Path.cwd();P=ROOT/'results/reviews/audit_c1_native_original_pm_v4.py'
class Block(importlib.abc.MetaPathFinder):
    def find_spec(self,name,path=None,target=None):
        if name.split('.')[0] in {'torch','numpy','transformers','trl','peft','cmt_rl','cmt_verifier'}:raise RuntimeError('forbidden import:'+name)
sys.meta_path.insert(0,Block());sp=importlib.util.spec_from_file_location('tracker_science_v4',P);a=importlib.util.module_from_spec(sp);sp.loader.exec_module(a)
def info(pid,parent,group=None,session=None,state='S'):
    return dict(pid=pid,parent=parent,group=pid if group is None else group,session=pid if session is None else session,start_ticks=pid*10,state=state)
def acct():return dict(namespace=(1,2),retired_observed=0,retained_peak=0,overflow=None,self_session_transitions=0)
process=SimpleNamespace(pid=100,poll=lambda:0,stdout=None,stderr=None)
current={100:info(100,90),101:info(101,100,100,100)};children={100:'101',101:''}
def read_info(pid):
    if pid not in current:raise FileNotFoundError(pid)
    if isinstance(current[pid],Exception):raise current[pid]
    return copy.deepcopy(current[pid])
class ProcPath:
    def __init__(self,text):self.text=text
    def read_text(self):return children.get(int(self.text.split('/')[2]),'')
results={};known={};account=acct()
with patch.object(a,'pid_namespace_identity',return_value=(1,2)),patch.object(a,'proc_info',side_effect=read_info),patch.object(a,'Path',ProcPath):
    a.discover_owned(process,known,account)
    assert known[101]['inherited_session_to_self'] is True and known[100]['inherited_session_to_self'] is False
    current[101]=info(101,100)
    a.reconcile_owned(process,known,account);a.reconcile_owned(process,known,account)
    assert account['self_session_transitions']==1 and known[101]['inherited_session_to_self'] is False
    current[101]['parent']=1;current[101]['state']='Z';a.reconcile_owned(process,known,account)
    assert 101 in known and known[101]['parent']==1 and account['retired_observed']==0
    del current[101];a.reconcile_owned(process,known,account)
    assert 101 not in known and account['retired_observed']==1
results['admission_transition_reparent_zombie_retire']=True
for field in ['start_ticks','group','session']:
    account=acct();known={100:dict(info(100,90),inherited_session_to_self=False),101:dict(info(101,100),inherited_session_to_self=False)};current={100:info(100,90),101:info(101,100)};current[101][field]+=1;calls=[]
    with patch.object(a,'pid_namespace_identity',return_value=(1,2)),patch.object(a,'proc_info',side_effect=read_info),patch.object(a.os,'killpg',side_effect=lambda p,s:calls.append(p)):
        try:a.reconcile_owned(process,known,account)
        except ValueError:pass
        else:raise AssertionError(field+' accepted')
        result=a.cleanup_owned(process,known,account)
    assert calls==[100] and result['identity_errors'] and 101 in known and account['retired_observed']==0
results['observed_replacement_or_PG_SID_mismatch_not_signalled']=True
# Missing root has no blind group signal; a pending owned overflow may complete
# its allowed own-session transition during cleanup and is then freshly signalled.
account=acct();known={100:dict(info(100,90),inherited_session_to_self=False)};current={};calls=[]
with patch.object(a,'pid_namespace_identity',return_value=(1,2)),patch.object(a,'proc_info',side_effect=read_info),patch.object(a.os,'killpg',side_effect=lambda p,s:calls.append(p)):
    result=a.cleanup_owned(process,known,account)
assert calls==[]
account['overflow']=dict(info(102,100,100,100),inherited_session_to_self=True);current={102:info(102,1)}
with patch.object(a,'pid_namespace_identity',return_value=(1,2)),patch.object(a,'proc_info',side_effect=read_info),patch.object(a.os,'killpg',side_effect=lambda p,s:calls.append(p)):
    result=a.cleanup_owned(process,known,account)
assert calls==[102] and not result['identity_errors'] and account['self_session_transitions']==1
results['no_blind_root_and_fresh_overflow_transition_cleanup']=True
for failure in [PermissionError('denied'),ValueError('bad stat')]:
    account=acct();known={101:dict(info(101,100),inherited_session_to_self=False)};current={101:failure}
    with patch.object(a,'pid_namespace_identity',return_value=(1,2)),patch.object(a,'proc_info',side_effect=read_info):
        try:a.reconcile_owned(process,known,account)
        except type(failure):pass
        else:raise AssertionError('unavailable treated as exit')
    assert 101 in known and account['retired_observed']==0
results['permission_parse_not_retired']=True
account=acct();known={100:dict(info(100,90),inherited_session_to_self=False)};calls=[]
with patch.object(a,'pid_namespace_identity',return_value=(7,8)),patch.object(a.os,'killpg',side_effect=lambda p,s:calls.append(p)):
    try:a.reconcile_owned(process,known,account)
    except ValueError:pass
    else:raise AssertionError('namespace mismatch accepted')
    cleanup=a.cleanup_owned(process,known,account)
assert calls==[] and len(known)==1 and cleanup['identity_errors']
results['namespace_mismatch_no_signal_or_retirement']=True
proposal=json.load(open(ROOT/'results/reviews/t9_cpu_c1_tracker_mechanism_proposal_v4.json'));sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest();assert sha(P)==proposal['script_sha256'];assert len(proposal['evidence_sha256'])==77
assert all(sha(ROOT/p)==s for p,s in proposal['evidence_sha256'].items())
record=dict(status='passed',script_sha256=sha(P),evidence_pins_verified=77,checks=results,native_or_core_imports=False,real_children_launched=0,signals_sent=0,real_proc_queries=0)
out=ROOT/'artifacts/t9-cpu-recovery/c1-outer-audit-source-v4/science-mechanism-probes.json'
with out.open('x') as f:json.dump(record,f,indent=2,sort_keys=True);f.write('\n')
print(json.dumps(record,sort_keys=True))
