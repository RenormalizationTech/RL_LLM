"""Independent stdlib wire expectations. No product imports, serializer or worker calls."""
import base64
import copy
import hashlib
import json
import math
import struct
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
FROZEN=ROOT/'artifacts/t9-cpu-recovery/t1a-independent-reference-v1'
OUT=ROOT/'artifacts/t9-cpu-recovery/t1b-g4-stage-a-reference-v1'

def H(raw):return hashlib.sha256(raw).hexdigest()
def C(value):return json.dumps(value,sort_keys=True,separators=(',',':'),ensure_ascii=False,allow_nan=False).encode()
def O(value):return json.dumps(value,sort_keys=False,separators=(',',':'),ensure_ascii=False,allow_nan=False).encode()
def J(raw):return json.loads(raw)
def FR(raw):return dict(bytes=len(raw),sha256=H(raw))
def OR(kind,raw):return dict(**FR(raw),object_id=H(('rl-llm/t9cpu/'+kind.replace('_','-')+'/v2').encode()+b'\0'+raw))
def B64(raw):return base64.urlsafe_b64encode(raw).decode('ascii')
inputs={}
def read(path):
 raw=(ROOT/path).read_bytes(); inputs[str(path)]=FR(raw);return raw
blobs={}
def blob(raw):
 h=H(raw);assert h not in blobs or blobs[h]==raw;blobs[h]=raw
 return dict(path='raw/'+h+'.bin',**FR(raw))
def load_fixture_ref(r):
 raw=read(str((FROZEN/r['path']).relative_to(ROOT)));assert FR(raw)=={k:r[k]for k in ('bytes','sha256')};return raw

def frozen_case(case_id):
 data=J(read(str((FROZEN/'cases'/f'{case_id}.json').relative_to(ROOT))))
 carrier=data['carrier'];ctx=J(load_fixture_ref(carrier['context_wire']))
 nodes={}
 for n in carrier['published_nodes']:
  raw=load_fixture_ref(n['manifest_raw']);assert OR(n['kind'],raw)==n['manifest_ref']
  leaves={row['name']:load_fixture_ref(row['raw'])for row in n['leaves']}
  manifest=J(raw);assert manifest['files']=={k:FR(v)for k,v in leaves.items()}
  nodes[n['kind']]=dict(kind=n['kind'],raw=raw,ref=n['manifest_ref'],manifest=manifest,leaves=leaves)
 return data,ctx,nodes

def read_tensor(raw):
 n=struct.unpack('<Q',raw[:8])[0]; header=J(raw[8:8+n]);payload=raw[8+n:];out={};offset=0
 for name,record in sorted(header.items(),key=lambda row:row[1]['data_offsets'][0]):
  a,b=record['data_offsets'];assert a==offset;offset=b
  code={'I64':'q','F32':'f'}[record['dtype']];width=struct.calcsize('<'+code);assert b-a==math.prod(record['shape'])*width
  out[name]=(record['dtype'],record['shape'],payload[a:b])
 assert offset==len(payload)
 return out

def tensor(records):
 head={};payload=b''
 for name,(dtype,shape,raw)in sorted(records.items()):
  assert len(raw)==math.prod(shape)*{'I64':8,'F32':4}[dtype]
  head[name]=dict(dtype=dtype,shape=shape,data_offsets=[len(payload),len(payload)+len(raw)]);payload+=raw
 header=C(head);header+=b' '*(-len(header)%8)
 return struct.pack('<Q',len(header))+header+payload

def semantic(raw):
 rows=[]
 for name,(dtype,shape,data)in sorted(read_tensor(raw).items()):rows.append(dict(name=name,dtype=dtype,shape=shape,data_sha256=H(data)))
 return H(b't9cpu-tensor-semantic-v1\0'+C(rows))

def ordered(value,fields):
 assert set(value)==set(fields),(set(value)^set(fields));return {name:value[name]for name in fields}

def rational(value):return ordered(value,('numerator','denominator'))
def complex_scalar(value):return dict(real=rational(value['real']),imag=rational(value['imag']))
def problem_model_order(value):
 result=ordered(value,('schema_version','family','problem_id','dimension','basis','h0_diagonal','v','target','minimum_gap','energy_unit','expansion_variable','order'))
 result['h0_diagonal']=[rational(v)for v in result['h0_diagonal']];result['v']=[[complex_scalar(v)for v in row]for row in result['v']];result['minimum_gap']=rational(result['minimum_gap']);return result

def contract_model_order(value):return ordered(value,('schema_version','contract_version','grammar_version','kind','shape'))
def task_model_order(value):
 result=ordered(value,('example_id','prompt','problem','answer_contract','content_sha256','purpose','partition','development_role'))
 result['problem']=problem_model_order(result['problem']);result['answer_contract']=contract_model_order(result['answer_contract']);return result

def request_model_order(value):
 result=ordered(value,('schema_version','request_id','problem_id','group_id','sample_id','answer_contract'));result['answer_contract']=contract_model_order(result['answer_contract']);return result

OUT.mkdir(parents=True,exist_ok=False)
manifest=J(read(str((FROZEN/'manifest.json').relative_to(ROOT))))
assert len(manifest['case_files'])==24
for key in ['results/reviews/t9_cpu_t1b_exact_packet_proposal_v1.json','results/reviews/t9_cpu_t1b_exact_packet_correction_v2.json','results/reviews/t9_cpu_t1b_policy_serializer_science_readback_v1.json','results/reviews/t9_cpu_b1_independent_profile_reference_v1.json']:
 read(key)
proposal=J(read('results/reviews/t9_cpu_t1b_exact_packet_proposal_v1.json'))
assert proposal['G4_header_and_primitives']['field_mapping']['group_size']==4
fixtures={}
for label,cid in [('sampled-K1','P03_complete_core_B4'),('sampled-K2','P04_complete_core_B8'),('scripted-K1','P05_scripted_short_EOS')]:
 case,ctx,nodes=frozen_case(cid);fixtures[label]=(case,ctx,nodes)

# FOURTH PROFILE: explicit source-independent syntax extension, no new physical input.
case,ctx,nodes=fixtures['scripted-K1'];nodes=copy.deepcopy(nodes);ctx=copy.deepcopy(ctx)
ctx['profile_context']['K']=2
config=read('artifacts/t9-cpu-recovery/b1-independent-profile-reference-v1/scripted-K2-dummy-config.json')
config_record=J(config);assert config_record['K']==2 and config_record['B']==8 and config_record['mode']=='scripted'
assert config_record['source_sha256']==ctx['profile_context']['source_sha256'] and config_record['runtime_sha256']==ctx['profile_context']['runtime_sha256']
cp=nodes['checkpoint'];cp['leaves']['config.json']=config
base_sha=semantic(cp['leaves']['base.safetensors']);adapter_sha=semantic(cp['leaves']['adapter.safetensors'])
assert base_sha=='38a022759a30f7f3ce76ebf42b833763e3ffe13ff5a771859f1fe54d3386f6ea'
policy=H(b't9cpu-policy-state-v1\0'+C(dict(config_sha256=H(config),base_tensor_sha256=base_sha,adapter_tensor_sha256=adapter_sha)))
cp['manifest']['policy_snapshot_sha256']=policy;cp['manifest']['files']={name:FR(raw)for name,raw in cp['leaves'].items()};cp['raw']=C(cp['manifest']);cp['ref']=OR('checkpoint',cp['raw'])
core=nodes['rollout_core'];uid=core['manifest']['update_id'];tasks=J(core['leaves']['tasks.json']);completion=J(core['leaves']['completions.json'])
for i in range(4):
 item=copy.deepcopy(tasks['slots'][i]);index=i+4;item.update(slot_index=index,slot_id=f'{uid}.p{index}',request_id=f'{uid}.r{index}',group_id=f'{uid}.g1',sample_id=f'{uid}.s{index}')
 item['format_request'].update(request_id=item['request_id'],group_id=item['group_id'],sample_id=item['sample_id']);tasks['slots'].append(item)
 row=copy.deepcopy(completion['slots'][i]);row['slot_index']=index;completion['slots'].append(row)
core['leaves']['tasks.json']=C(tasks);core['leaves']['completions.json']=C(completion)
for filename in ('tokens.safetensors','stats.safetensors'):
 tensors=read_tensor(core['leaves'][filename]);new={}
 for name,(dtype,shape,data)in tensors.items():assert shape[0]==4;new[name]=(dtype,[8]+shape[1:],data+data)
 core['leaves'][filename]=tensor(new)
mask=read_tensor(core['leaves']['tokens.safetensors']);count=0
for name in ('prompt_mask','completion_mask'):
 data=mask[name][2];count+=sum(struct.unpack('<'+'q'*(len(data)//8),data))
assert count==12974
selection=J(core['leaves']['sampler-boundaries.json']);selection['reserved_indices']=[0,0];selection['next_commit_cursor']['num_input_tokens_seen']=count
core['leaves']['sampler-boundaries.json']=C(selection)
core['manifest'].update(parent_checkpoint=cp['ref'],policy_snapshot_sha256=policy,config_sha256=H(config),K=2,files={name:FR(raw)for name,raw in core['leaves'].items()})
core['raw']=C(core['manifest']);core['ref']=OR('rollout_core',core['raw'])
fixtures['scripted-K2']=({'case_id':'extension_of_P05_scripted_short_EOS'},ctx,nodes)
# Freeze exact extension input refs BEFORE any expected G4 snapshot construction.
extension={'schema_version':1,'status':'syntax_only_scripted_K2_extension_NOT_existing_24th_case_or_ML_trajectory','source_case':'P05_scripted_short_EOS','config_source':inputs['artifacts/t9-cpu-recovery/b1-independent-profile-reference-v1/scripted-K2-dummy-config.json'],'physical_task_unchanged':True,'generation_calls':0,'claims':'C0 tensors/RNG copied as syntax controls; repeated same RNG bytes are not evidence generation consumed or restored RNG. No new physics group.','profile_context':ctx['profile_context'],'parent_manifest':blob(cp['raw']),'parent_object_ref':cp['ref'],'parent_leaves':{name:blob(raw)for name,raw in sorted(cp['leaves'].items())},'core_manifest':blob(core['raw']),'core_object_ref':core['ref'],'core_leaves':{name:blob(raw)for name,raw in sorted(core['leaves'].items())},'token_delta':count,'exact_transforms':['K1->K2/B4->B8 config from frozen independent B1 scriptedK2; new parent config rawRef, parent policy/domain manifest refs.','Repeat each of four completion/prompt/stat rows once, retaining original active PAD/UNK/EOS/postEOS padding values; update shapes/offsets/raw/domain refs.','Slots4..7 get exact derived p/r/s IDs and second contiguous runtime group; same exact public task/contract/leakage tag.','reserved_indices=[0,0], planned committed-token delta12974; all other stable/reserved counter and RNG syntax unchanged.','Repin core parent/config/policy/K/files/raw/domain identities. No prepared/G4 fields in core.']}
(OUT/'scripted-K2-extension.json').write_bytes(C(extension))

results=[];limits=dict(max_slots=8,max_slot_raw_bytes=32769,max_snapshot_bytes=1048576)
for label in ('sampled-K1','sampled-K2','scripted-K1','scripted-K2'):
 case,ctx,nodes=fixtures[label];cp=nodes['checkpoint'];core=nodes['rollout_core'];cm=core['manifest'];K=cm['K'];B=4*K
 # Independently validate profile/config/core source-domain projection and tensor identity.
 config=J(cp['leaves']['config.json']);expected_source=H(b't9cpu-source-claims2048-v1\0'+C(dict(source_sha256=config['source_sha256'],runtime_sha256=config['runtime_sha256'],core_handoff_sha256=H(read('artifacts/t8a2/g4/handoff.json')))))
 assert cm['source_sha256']==expected_source
 assert H(C(config['tokenizer']))==cm['tokenizer_sha256']
 assert cm['config_sha256']==H(cp['leaves']['config.json'])
 base_sha=semantic(cp['leaves']['base.safetensors']);adapter_sha=semantic(cp['leaves']['adapter.safetensors'])
 assert cp['manifest']['policy_snapshot_sha256']==cm['policy_snapshot_sha256']==H(b't9cpu-policy-state-v1\0'+C(dict(config_sha256=cm['config_sha256'],base_tensor_sha256=base_sha,adapter_tensor_sha256=adapter_sha)))
 assert cp['ref']==cm['parent_checkpoint']
 policy=J(read(f'artifacts/t9-cpu-recovery/t1b-policy-reference-v1/reward-policy-K{K}.json'))
 tasks=J(core['leaves']['tasks.json'])['slots'];completions=J(core['leaves']['completions.json'])['slots'];assert len(tasks)==len(completions)==B
 run_metadata=dict(harness_protocol='t9cpu-g4-reconstruction2048-v1',generation_mode=cm['generation_mode'],rollout_core_object_id=core['ref']['object_id'],rollout_core_file_sha256=core['ref']['sha256'],rollout_core_bytes=core['ref']['bytes'],config_sha256=cm['config_sha256'],tokenizer_sha256=cm['tokenizer_sha256'],source_sha256=cm['source_sha256'])
 conditioning=C(dict(system='',renderer='unchanged-render-public'))
 task=tasks[0]['public_task'];assert task['purpose']=='software_validation'
 provenance={k:task[k]for k in ('content_sha256','purpose','partition','development_role')}
 header=dict(schema_version=1,update_id=cm['update_id'],run_metadata_json=B64(C(run_metadata)),base_sha256=base_sha,adapter_sha256=adapter_sha,policy_snapshot_sha256=cm['policy_snapshot_sha256'],parent=dict(lineage_id=cm['run_id'],parent_checkpoint_sha256=cp['ref']['sha256'],expected_next_step=1),execution=dict(processes=1,gradient_accumulation_steps=1,steps_per_generation=1,num_iterations=1,asynchronous_generation=False,vllm=False),group_size=4,group_count=K,conditioning_json=B64(conditioning),provenance=provenance,reward_policy=policy,artifact_refs=[dict(role=role,sha256=H(core['leaves'][file]),byte_count=len(core['leaves'][file]))for role,file in [('old_policy_stats','stats.safetensors'),('rng','rng-boundaries.json'),('sampler','sampler-boundaries.json')]])
 primitives=[];entries=[];slot_inputs=[]
 for index,(t,row)in enumerate(zip(tasks,completions,strict=True)):
  assert t['slot_index']==row['slot_index']==index
  assert t['public_task']==task and t['dataset_leakage_group_id']=='4f3e65ce0854f652a0e589f075d772c3893cfe087d4a983d5578d545800bcc54'
  identity=dict(schema_version=1,**{k:t[k]for k in ('update_id','slot_id','slot_index')},policy_snapshot_sha256=cm['policy_snapshot_sha256'],**{k:t[k]for k in ('request_id','problem_id','group_id','sample_id')})
  assert identity['update_id']==cm['update_id'];assert identity['slot_id']==f'{cm["update_id"]}.p{index}'
  req=t['format_request'];assert req['request_id']==identity['request_id'] and req['sample_id']==identity['sample_id'] and req['group_id']==identity['group_id']
  raw=row['raw_ascii'].encode('ascii');truncated=row['truncated'];assert type(truncated)is bool
  primitive=dict(identity_without_batch=identity,task=task,format_request=req,raw_hex=raw.hex(),truncated=truncated,dataset_leakage_group_id=t['dataset_leakage_group_id'])
  primitives.append(primitive)
  entries.append(dict(identity_without_batch=identity,task_json_utf8=C(task).decode(),format_request_json_utf8=C(req).decode(),raw_length=len(raw),raw_sha256=H(raw),truncated=truncated))
  slot_inputs.append((identity,req,raw,truncated,t['dataset_leakage_group_id']))
 batch_raw=C(dict(schema_version=1,slots=entries));batch=H(b'reward-batch-input-v1\0'+batch_raw)
 slots=[]
 physical=copy.deepcopy(task['problem']);physical.pop('problem_id');physical_key=H(b'reward-public-task-v1\0'+C(physical))
 for identity,req,raw,truncated,leakage in slot_inputs:
  original_snapshot=dict(identity=dict(identity,batch_sha256=batch),task_json=B64(O(task_model_order(task))),request_json=B64(O(request_model_order(req))),raw=B64(raw),truncated=truncated)
  slots.append(dict(original=dict(encoding='g1-original-snapshot-v1',snapshot=original_snapshot),expected=copy.deepcopy(original_snapshot),conditioning=dict(public_task_key=physical_key,prompt_bytes=B64(task['prompt'].encode()),answer_contract_bytes=B64(C(task['answer_contract']))),dataset_leakage_group_id=leakage))
 snapshot=dict(schema_version=1,header=header,limits=limits,batch_input_json_utf8=B64(batch_raw),batch_sha256=batch,slots=slots)
 snapshot_raw=C(snapshot);snapshot_sha=H(b'reward-snapshot-v1\0'+snapshot_raw)
 expectation=dict(update_id=cm['update_id'],policy_snapshot_sha256=cm['policy_snapshot_sha256'],batch_sha256=batch,snapshot_sha256=snapshot_sha,parent=header['parent'])
 expectation_raw=C(expectation)
 assert len(snapshot_raw)<=1048576 and len(batch_raw)<=1048576
 pdir=OUT/label;pdir.mkdir()
 files={}
 for name,raw in [('header-model-bytes.json',C(header)),('header-decoded-metadata.json',C(dict(run_metadata=run_metadata,conditioning=J(conditioning)))),('primitives-input.json',C(primitives)),('batch-input.json',batch_raw),('snapshot-model-bytes.json',snapshot_raw),('expectation-model-bytes.json',expectation_raw)]:
  (pdir/name).write_bytes(raw);files[name]=FR(raw)
 provenance_ref={'source_case':case['case_id'],'profile_context':ctx['profile_context'],'parent_manifest':blob(cp['raw']),'parent_object_ref':cp['ref'],'parent_leaves':{name:blob(raw)for name,raw in sorted(cp['leaves'].items())},'core_manifest':blob(core['raw']),'core_object_ref':core['ref'],'core_leaves':{name:blob(raw)for name,raw in sorted(core['leaves'].items())}}
 (pdir/'input-provenance.json').write_bytes(C(provenance_ref));files['input-provenance.json']=FR(C(provenance_ref))
 results.append(dict(profile=label,mode=cm['generation_mode'],K=K,B=B,P=1618,C=8,source_case=case['case_id'],files=files,batch_sha256=batch,snapshot_domain_sha256=snapshot_sha,parent_checkpoint_raw_sha256=cp['ref']['sha256'],input_domain_ref=core['ref'],raw_lengths=[len(bytes.fromhex(p['raw_hex']))for p in primitives],truncated=[p['truncated']for p in primitives],expected_policy_submissions=4*K))

rawdir=OUT/'raw';rawdir.mkdir()
for sha,raw in sorted(blobs.items()):(rawdir/(sha+'.bin')).write_bytes(raw)
# Source order declarations are fixed independently, never learned from product output.
source_orders={'PublicTask':['example_id','prompt','problem','answer_contract','content_sha256','purpose','partition','development_role'],'P1Problem':['schema_version','family','problem_id','dimension','basis','h0_diagonal','v','target','minimum_gap','energy_unit','expansion_variable','order'],'RationalComplex':['real','imag'],'Rational':['numerator','denominator'],'SeriesAnswerContract':['schema_version','contract_version','grammar_version','kind','shape'],'FormatRequest':['schema_version','request_id','problem_id','group_id','sample_id','answer_contract']}
(OUT/'independent-model-json-orders.json').write_bytes(C(source_orders))
for path in ['src/cmt_rl/reward_ledger_contracts.py','src/cmt_rl/judge_contracts.py','src/cmt_rl/public_tasks.py','src/cmt_rl/dataset_protocol.py','src/cmt_verifier/p1_contracts.py','src/cmt_verifier/format_contracts.py','src/cmt_verifier/contracts.py']:
 read(path)
metadata={'schema_version':1,'status':'stage_A_source_independent_G4_wire_expectations_NOT_actual_serializer_or_reward_proof','profiles':results,'scripted_K2_extension_ref':{'path':'scripted-K2-extension.json',**FR((OUT/'scripted-K2-extension.json').read_bytes())},'model_json_orders_ref':{'path':'independent-model-json-orders.json',**FR((OUT/'independent-model-json-orders.json').read_bytes())},'script_sha256':H(Path(__file__).read_bytes()),'input_raw_refs':inputs,'raw_files':{f'raw/{h}.bin':FR(raw)for h,raw in sorted(blobs.items())},'exact_policy_source':'artifacts/t9-cpu-recovery/t1b-policy-reference-v1 (four captured policy bytes already verified separately)','limitations':['All original fixture states are software syntax controls; no actual generation/optimizer/restore trajectory or RNG consumption claim.','Expected snapshot does not claim format-valid candidates or actual sealed rewards. No DB, verifier/format worker, solver, core model or serializer call.','Header metadata contains old T1a semantic source claims, not proposed new3tool runtime hashes. StageA bytes stay independent of later wrapper source freeze.','Original T1a opaque prepared/intent/vector cases unchanged; new expected G4 packets are in this new reference only.','No new physical problem; scriptedK2 extends same frozen approved task. SG3 custody and SG4 source-derived setup counts/campaign remain open.','Actual accepted serializer-only capture requires new explicit grant; compare these exact bytes, preserve mismatch, never rewrite expectations from wrapper output.'],'actual_calls':{'product_imports':0,'accepted_build_snapshot':0,'accepted_serializers':0,'SQL':0,'workers':0,'native_models':0,'providers':0}}
(OUT/'manifest.json').write_bytes(C(metadata))
allfiles={str(p.relative_to(OUT)):FR(p.read_bytes())for p in sorted(OUT.rglob('*'))if p.is_file()}
summary={'schema_version':1,'status':metadata['status'],'reference_root':str(OUT.relative_to(ROOT)),'manifest_sha256':H((OUT/'manifest.json').read_bytes()),'script_sha256':metadata['script_sha256'],'profiles':results,'files':allfiles,'file_count':len(allfiles),'aggregate_bytes':sum(r['bytes']for r in allfiles.values()),'all_actual_product_calls':0,'remaining_gate':'Independent PM reference review then explicit bounded actual serializer-only capture grant. No SG3/4/source/integration authorization.'}
out=ROOT/'results/reviews/t9_cpu_t1b_g4_stage_a_reference_v1.json';assert not out.exists();out.write_text(json.dumps(summary,sort_keys=True,indent=2)+'\n');print(json.dumps({k:summary[k]for k in ('manifest_sha256','file_count','aggregate_bytes','all_actual_product_calls')}))
