"""Settled C1-v4 evidence audit: stdlib bytes/SQLite only; no native execution."""
import base64
import hashlib
import importlib.util
import json
import math
import os
import pathlib
import sqlite3
import stat
import struct
import sys

R = pathlib.Path('/home/angkunwu/Documents/RL_LLM')
N = R/'artifacts/t9-cpu-recovery/c1-native-trainer-v4'
O = R/'artifacts/t9-cpu-recovery/c1-native-original-pm-v4'
C = R/'artifacts/t9-cpu-recovery/c1-native-root-capture-v4'
V3 = R/'artifacts/t9-cpu-recovery/c1-native-trainer-v3'

def unique(pairs):
    out = {}
    for k,v in pairs:
        assert k not in out
        out[k]=v
    return out

def decode(raw):
    return json.loads(raw, object_pairs_hook=unique, parse_constant=lambda s: (_ for _ in ()).throw(ValueError(s)))
def load(p):return decode(p.read_bytes())
def enc(x):return json.dumps(x,sort_keys=True,separators=(',',':'),ensure_ascii=True,allow_nan=False).encode()
def sha(raw):return hashlib.sha256(raw).hexdigest()
def ref(raw):return dict(bytes=len(raw),sha256=sha(raw))
def inventory(root):
    out={}
    assert not root.is_symlink()
    for p in sorted(root.rglob('*')):
        s=p.lstat()
        assert stat.S_ISREG(s.st_mode) or stat.S_ISDIR(s.st_mode)
        if p.is_file():out[str(p.relative_to(root))]=p.read_bytes()
    return out

def tensors(raw):
    size=struct.unpack('<Q',raw[:8])[0]
    assert 2<=size<=65536
    header=decode(raw[8:8+size]); data=raw[8+size:]; out={}; offset=0
    assert '__metadata__' not in header
    for name,e in sorted(header.items(),key=lambda kv:kv[1]['data_offsets'][0]):
        assert set(e)=={'dtype','shape','data_offsets'}
        dt=e['dtype']; shape=e['shape']; assert dt in ('F32','I64')
        assert all(type(d) is int and d>0 for d in shape)
        start,end=e['data_offsets']; width=4 if dt=='F32' else 8
        assert start==offset and end-start==math.prod(shape)*width and end<=len(data)
        payload=data[start:end]; values=struct.unpack('<'+('f' if dt=='F32' else 'q')*(len(payload)//width),payload)
        if dt=='F32':assert all(math.isfinite(v) for v in values)
        out[name]=(dt,shape,payload,values); offset=end
    assert offset==len(data)
    return out

def tensor_semantic(t):
    return sha(b't9cpu-tensor-semantic-v1\0'+enc([dict(name=k,dtype=v[0],shape=v[1],data_sha256=sha(v[2])) for k,v in sorted(t.items())]))
def tensor_payload(t):return {k:(v[0],v[1],v[2]) for k,v in t.items()}

def rows(t,key):
    _,shape,_,v=t[key]; assert len(shape)==2
    return [list(v[i*shape[1]:(i+1)*shape[1]]) for i in range(shape[0])]

current_ni,oi,ci=map(inventory,(N,O,C))
# Retain reviewer-created sidecars; reconstruct HISTORICAL settled file set only.
sidecar_names={'g4-ledger.sqlite-wal','g4-ledger.sqlite-shm'}
ni={k:v for k,v in current_ni.items() if k not in sidecar_names}
all_before={str(root.relative_to(R))+'/'+k:ref(v) for root,inv in ((N,current_ni),(O,oi),(C,ci)) for k,v in inv.items()}
gp=R/'results/reviews/t9_cpu_c1_execution_approval_v4.json'; gate=load(gp); gsha=sha(gp.read_bytes())
assert gsha=='4236d656f54b3530dbfe584230cbf2597b0dc96984e358fd1a95a65cc1471d72'
for section in ('input_sha256','source_sha256'):
    for p,s in gate[section].items():assert sha((R/p).read_bytes())==s,(section,p)
assert gate['attempts']==1 and gate['wall_seconds']==180
capture=decode(ci['observation.json']); outer=decode(oi['outer-observation.json']); cleanup=decode(oi['outer-cleanup.json']); outcome=decode(oi['audit-outcome.json'])
assert capture['actual_outer_exit']==0 and capture['accepted_outer_exit_and_wall'] is True
assert capture['whole_outer_elapsed_ns']==47352740495 and capture['whole_outer_elapsed_ns']<180_000_000_000
assert capture['attempts']==1 and capture['retry'] is False
for name,r in capture['streams'].items():assert ref(ci[name])==r
assert ci['outer.stderr']==b'' and len(ci['outer.stdout'])==169
assert outer['parent_exit']==0 and 0<outer['parent_elapsed_ns']<=outcome['original_elapsed_ns']<=capture['whole_outer_elapsed_ns']
for name,key in [('parent.stdout','stdout_ref'),('parent.stderr','stderr_ref')]:assert ref(oi[name])==outer[key]
assert cleanup['capture_error'] is None and cleanup['cleanup_error'] is None
cl=cleanup['cleanup'];assert cl['direct_parent_reaped'] and not cl['identity_errors'] and not cl['live_descendants_before_cleanup'] and not cl['groups_signalled']
assert outer['normal_retained_limit']==32 and outer['retained_peak']<=32 and outer['failure_only_overflow_identity'] is None
assert outer['complete_child_launch_history_claimed'] is False
identity=decode(oi['owned-output.json'])['identity']; st=N.stat()
assert identity=={'device':st.st_dev,'inode':st.st_ino}==outer['owned_output_identity']==outcome['trusted_owned_identity']
assert outcome['parent_exit']==0 and outcome['gate_ref']==ref(gp.read_bytes())
assert outcome['settled_prepublication_refs']=={k:ref(v) for k,v in ni.items() if k not in ('COMPLETE','native-evidence.json')}
for key,name in [('evidence_ref','native-evidence.json'),('invocation_ref','invocation.json'),('marker_ref','COMPLETE')]:assert outcome[key]==ref(ni[name])
assert outcome['outer_observation_ref']==ref(oi['outer-observation.json'])
for name in ('invocation.json','native-evidence.json'):
    x=decode(ni[name]);assert x['gate_sha256']==gsha
pins=decode(ni['execution-pins.json']); assert pins['inputs_sha256']==gate['input_sha256'] and pins['source_sha256']==gate['source_sha256']
assert pins['torch_cuda_initialized'] is False and pins['native_seed_sites']==2 and pins['PYTHONHASHSEED_honored_claim'] is False
result=decode(ni['native-result.json']); events=decode(ni['observer-events.json']);cfg=decode(ni['c1-config.json'])
for k,v in result['child_data_files'].items():assert ref(ni[k])==v
assert result['native_updates']==result['native_generations']==2 and result['train_calls']==1 and result['full_B']==4 and result['total_originals']==8
assert result['judge_calls']==0 and result['judge_cache_created'] is False
for flag in ('recoverable','committed_graph','RNG_replay_proven','accepted_1024_profile_qualified'):assert result[flag] is False
assert cfg['reference_mode']=='adapters-disabled-pristine-base' and cfg['GRPO']['beta']=={'float_hex':(0.04).hex()}
assert cfg['GRPO']['gradient_accumulation_steps']==1 and cfg['GRPO']['use_cpu'] is True
assert cfg['tokenizer']['PreTrainedTokenizerFast_kwargs']['model_input_names']==['input_ids','attention_mask']
assert cfg['model']['id2label']=={'encoding':'integer-label-entries-v1','entries':[[0,'LABEL_0'],[1,'LABEL_1']]}
assert cfg['model']['label2id']=={'LABEL_0':0,'LABEL_1':1}
# Independent framing, complete partition, finite scans and typed payload identities.
ts={k:tensors(v) for k,v in ni.items() if k.endswith('.safetensors')}
base_sem=tensor_semantic(ts['pristine-base.safetensors']);assert base_sem=='38a022759a30f7f3ce76ebf42b833763e3ffe13ff5a771859f1fe54d3386f6ea'
points=['point0-initialized','point1-pre-rollout-u1','point2-step-end-1','point3-pre-rollout-u2','point4-step-end-2','point5-train-complete']
for prefix in points:
    obs=decode(ni[prefix+'-observation.json'])
    assert tensor_semantic(ts[prefix+'-base.safetensors'])==base_sem==obs['base_semantic_sha256']
    assert tensor_semantic(ts[prefix+'-adapter.safetensors'])==obs['adapter_semantic_sha256']
    for label,ext in [('base','base.safetensors'),('adapter','adapter.safetensors'),('rng','rng.json'),('cursor','cursor.json'),('optimizer_metadata','optimizer.json'),('optimizer_tensors','optimizer.safetensors'),('scheduler','scheduler.json')]:assert obs['files'][label]==ref(ni[prefix+'-'+ext])
    assert obs['recoverable'] is False and obs['committed_graph'] is False
assert tensor_payload(ts[points[0]+'-adapter.safetensors'])!=tensor_payload(ts[points[2]+'-adapter.safetensors'])!=tensor_payload(ts[points[4]+'-adapter.safetensors'])
assert tensor_payload(ts[points[4]+'-adapter.safetensors'])==tensor_payload(ts[points[5]+'-adapter.safetensors'])
for step,prefix in ((1,points[2]),(2,points[4])):
    opt=ts[prefix+'-optimizer.safetensors']; assert len(opt)==12
    assert all(v[3]==(float(step),) for k,v in opt.items() if k.startswith('step::'))
    assert all(x>=0 for k,v in opt.items() if k.startswith('exp_avg_sq::') for x in v[3])
    sch=decode(ni[prefix+'-scheduler.json']); lr=0.003
    for _ in range(step):lr*=0.8
    assert sch['last_epoch']==step and sch['_step_count']==step+1 and sch['_last_lr']==[{'float_hex':lr.hex()}]
    assert decode(ni[prefix+'-optimizer.json'])[0]['lr']=={'float_hex':lr.hex()}
assert len(ts[points[0]+'-optimizer.safetensors'])==0
# Exact emitted prompt and original token semantics; never inverse-retokenize sampled text.
alphabet=[9,10,13]+list(range(32,127)); char={i+3:chr(c) for i,c in enumerate(alphabet)}
task=decode(ni['public-task.json']);prompt=task['prompt'];assert len(prompt)==1618
expected_prompt=[alphabet.index(ord(ch))+3 for ch in prompt]
updates=[]; committed_tokens=0
for u in (1,2):
    original=decode(ni[f'update{u}-originals.json']); t=ts[f'update{u}-original-tokens.safetensors']
    assert rows(t,'prompt_ids')==[expected_prompt]*4 and rows(t,'prompt_mask')==[[1]*1618]*4
    rectangle=rows(t,'rectangular_prompt_completion_ids'); lengths=[]
    assert all(row[:1618]==expected_prompt for row in rectangle)
    for i,row in enumerate(rectangle):
        ids=row[1618:]; assert len(ids)==8 and all(0<=x<101 for x in ids)
        length=ids.index(1)+1 if 1 in ids else 8; eos=1 in ids
        assert all(x==0 for x in ids[length:])
        effective=ids[:length];mask=[1]*length+[0]*(8-length)
        text=''.join(char[x] for x in effective if x>=3)
        assert original['effective_ids'][i]==effective and original['completion_masks'][i]==mask
        assert original['raw_projection_ascii'][i]==text and original['termination'][i]==('eos' if eos else 'length')
        assert original['truncated'][i] is (not eos);lengths.append(length)
    pre=ts[f'update{u}-native-pre-shuffle.safetensors']; assert all(v==0 for v in pre['advantages'][3])
    assert rows(pre,'completion_mask')==original['completion_masks']
    assert all(math.isfinite(v) for v in pre['ref_per_token_logps'][3])
    assert decode(ni[f'update{u}-before-G4-rng.json'])==decode(ni[f'update{u}-post-native-score-rng.json'])
    assert decode(ni[f'update{u}-post-prepare-rng.json'])==decode(ni[points[2 if u==1 else 4]+'-rng.json'])
    gen=decode(ni[f'update{u}-generation-RNG.json']); assert gen['before']['torch_cpu']!=gen['after']['torch_cpu']
    committed_tokens+=4*1618+sum(lengths)
    assert decode(ni[points[2 if u==1 else 4]+'-cursor.json'])['num_input_tokens_seen']==committed_tokens
    generation=decode(ni[f'update{u}-prepared-generation.json']);expected=decode(ni['generation-config.json']); assert len(generation)==len(expected)==67
    expected.update(min_length=1618,max_length=1626,disable_compile=True);assert enc(generation)==enc(expected)
    assert all(p['bitwise_unchanged'] and p['input_width']==1618+i for i,p in enumerate(original['native_processor_calls']))
    for e in (e for e in events if e['event']=='native_observation'):
        assert any(ref(v)['sha256']==e['manifest_sha256'] for name,v in ni.items() if name.endswith('-observation.json'))
    kinds=[e['event'] for e in events]; ready=[i for i,e in enumerate(events) if e['event']=='full_G4_ready' and e['update']==u][0]
    prepare=[i for i,e in enumerate(events) if e['event']=='native_prepared_after_full_G4' and e['step']==u-1][0]
    optimizer=[i for i,e in enumerate(events) if e['event']=='native_optimizer_step' and e['global_step']==u-1][0]
    assert ready<prepare<optimizer
    vector=decode(ni[f'update{u}-G4-vector.json']); content=base64.b64decode(vector['content_bytes'],validate=True)
    assert sha(content)==vector['content_sha256'] and decode(content)['ticks']==[0]*4
    updates.append({'update':u,'active_lengths':lengths,'termination':original['termination'],'committed_tokens':committed_tokens,'vector_sha256':vector['content_sha256']})
assert committed_tokens==13001
# Settled SQLite data only: no G4/core calls or format revalidation/transport.
dbsha=sha(ni['g4-ledger.sqlite']); dbcopy=R/'artifacts/t9-cpu-recovery/c1-v4-science-audit-history/verified-main-database-copy.sqlite'
if not dbcopy.exists():
    with dbcopy.open('xb') as f:f.write(ni['g4-ledger.sqlite'])
assert sha(dbcopy.read_bytes())==dbsha
conn=sqlite3.connect('file:'+str(dbcopy)+'?mode=ro',uri=True);conn.row_factory=sqlite3.Row
assert conn.execute('pragma quick_check').fetchone()[0]=='ok'
counts={name:conn.execute('select count(*) from '+name).fetchone()[0] for name in ('updates','snapshot_slots','ready_slots','sealed_vectors','parent_links','slot_events')}
assert counts=={'updates':2,'snapshot_slots':8,'ready_slots':8,'sealed_vectors':2,'parent_links':0,'slot_events':0}
for u in (1,2):
    uid=f'c1-update-{u}'; snapshot=decode(ni[f'update{u}-G4-snapshot.json']); dbu=conn.execute('select * from updates where update_id=?',(uid,)).fetchone();assert dbu['snapshot_bytes']==enc(snapshot)
    assert sha(b'reward-snapshot-v1\0'+enc(snapshot))==dbu['snapshot_sha']
    for row in conn.execute('select * from ready_slots where update_id=? order by position',(uid,)):
        assert row['source']=='shared_format_policy' and row['score_ticks']==0 and row['current_request_fp'] is None and row['judge_success_pointer'] is None
        assert sha(row['format_receipt_bytes'])==row['format_receipt_sha'] and sha(b'reward-association-v1\0'+row['association_bytes'])==row['association_sha']
        receipt=decode(row['format_receipt_bytes']);o=decode(ni[f'update{u}-originals.json']);i=row['position'];raw=o['raw_projection_ascii'][i].encode()
        assert receipt['status']=='format_invalid' and receipt['completion_digest']==sha(b'cmt-format-completion-v1\0'+(b'\x01' if o['truncated'][i] else b'\x00')+len(raw).to_bytes(8,'big')+raw) and receipt['completion_bytes']==len(raw) and receipt['truncated'] is o['truncated'][i]
        assert receipt['request_id']==f'c1-u{u}-req{i}'
        sr=conn.execute('select * from snapshot_slots where update_id=? and position=?',(uid,i)).fetchone();assert sr['raw_sha']==sha(raw) and sr['raw_length']==len(raw) and bool(sr['truncated']) is o['truncated'][i]
    sealed=conn.execute('select * from sealed_vectors where update_id=?',(uid,)).fetchone();v=decode(ni[f'update{u}-G4-vector.json']);assert base64.b64decode(v['content_bytes'])==sealed['content_bytes'] and v['content_sha256']==sealed['content_sha'] and v['seal_id']==sealed['seal_id']
conn.close();assert sha((N/'g4-ledger.sqlite').read_bytes())==dbsha
# Pure-byte accepted publication consumer only. No child launch or native/core import.
def block_native(event,args):
    if event=='import' and args[0].split('.')[0] in ('torch','numpy','transformers','peft','trl','accelerate','cmt_rl','cmt_verifier'):raise AssertionError('native/core import forbidden')
sys.addaudithook(block_native)
path=R/'tools/t9_cpu_recovery/run_c1_trainer_probe.py';spec=importlib.util.spec_from_file_location('_science_c1_pure_consumer_v4',path);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
module.validate_completed_publication(ni['invocation.json'],ni['native-evidence.json'],ni['COMPLETE'],oi['parent.stdout'],parent_exit=outer['parent_exit'],parent_elapsed_ns=outer['parent_elapsed_ns'],expected_gate_sha256=gsha,expected_source_sha256=gate['source_sha256'],expected_output_identity=identity,artifacts={k:v for k,v in ni.items() if k not in ('COMPLETE','native-evidence.json')})
# Compare every common tensor by typed payload; JSON RNG streams, not config/run hashes.
v3i=inventory(V3); common_tensors=sorted(set(ts)&set(v3i)); tensor_matches=[]
for name in common_tensors:
    assert tensor_payload(ts[name])==tensor_payload(tensors(v3i[name])),name
    tensor_matches.append(name)
json_matches=[]
for name in sorted(set(ni)&set(v3i)):
    if name.endswith('.json') and ('rng' in name.lower() or name.endswith(('-optimizer.json','-scheduler.json','-cursor.json')) or name in ('update1-originals.json','update2-originals.json')):
        assert decode(ni[name])==decode(v3i[name]),name
        json_matches.append(name)
assert 'point2-step-end-1-adapter.safetensors' in tensor_matches and 'point2-step-end-1-optimizer.safetensors' in tensor_matches
assert all(f'update{u}-originals.json' in json_matches for u in (1,2))
preservation=load(R/'artifacts/t9-cpu-recovery/c1-worker-implementation/namespace-v6-preservation.json')
failed={p:s for p,s in preservation['preserved_sha256'].items() if any(v in p for v in ('c1-native-original-pm-v','c1-native-trainer-v','c1-native-root-capture-v'))};assert len(failed)==132
for p,s in failed.items():assert sha((R/p).read_bytes())==s,p
all_after={str(root.relative_to(R))+'/'+k:ref(v) for root,inv in ((N,inventory(N)),(O,inventory(O)),(C,inventory(C))) for k,v in inv.items()}
assert all_before==all_after
report={'status':'passed','audit_source_sha256':sha(pathlib.Path(__file__).read_bytes()),'gate_sha256':gsha,'gate_input_count':len(gate['input_sha256']),'gate_source_count':len(gate['source_sha256']),'owned_native_file_count':len(ni),'owned_outer_file_count':len(oi),'owned_root_capture_file_count':len(ci),'total_bytes':sum(v['bytes'] for v in all_before.values()),'output_identity':identity,'actual_wrapper_exit':capture['actual_outer_exit'],'whole_wrapper_elapsed_ns':capture['whole_outer_elapsed_ns'],'native_supervisor_elapsed_ns':outer['parent_elapsed_ns'],'tracker':{k:outer[k] for k in ('retained_peak','retired_observed_identities','observed_inherited_to_self_session_transitions','complete_child_launch_history_claimed')},'historical_frozen_byte_publication_consumer_replay':'passed; not current-directory inventory qualification','reviewer_induced_sidecars_preserved':True,'current_directory_exact_inventory_qualification':False,'hygiene_incident_ref':'results/reviews/t9_cpu_c1_v4_science_SQLite_hygiene_incident.json','all_safetensors_partition_finite_and_semantic_scan_count':len(ts),'base_semantic_sha256':base_sem,'G4_SQLite_counts':counts,'updates':updates,'v3_v4_comparison':{'common_typed_tensor_payload_matches':tensor_matches,'common_exact_RNG_originals_optimizer_scheduler_cursor_matches':json_matches,'scope':'Same observed phases only; not recovery replay or post-failure completion.'},'original_failed_files_preserved':len(failed),'settled_evidence_refs_unchanged':all_before,'native_or_core_imports_or_rerun':False}
out=R/'artifacts/t9-cpu-recovery/c1-native-v4-science-byte-audit.json'
with out.open('x') as f:json.dump(report,f,sort_keys=True,indent=2);f.write('\n')
print(json.dumps({k:report[k] for k in ('status','owned_native_file_count','all_safetensors_partition_finite_and_semantic_scan_count','updates','G4_SQLite_counts','original_failed_files_preserved')}))
