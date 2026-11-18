"""Stdlib-only unbound controller/raw-carrier literals; no runtime/custody enrollment."""
import json,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'artifacts/t9-cpu-recovery/t1b-controller-reference-v1'
def C(v):return json.dumps(v,sort_keys=True,separators=(',',':'),ensure_ascii=False,allow_nan=False).encode()
def H(b):return hashlib.sha256(b).hexdigest()
def FR(b):return {'bytes':len(b),'sha256':H(b)}
refs={};blobs={}
def read(path):
 raw=(ROOT/path).read_bytes();refs[path]=FR(raw);return raw

def putblob(raw):
 h=H(raw);assert h not in blobs or blobs[h]==raw;blobs[h]=raw;return dict(path='raw/'+h+'.bin',**FR(raw))
proposal=json.loads(read('results/reviews/t9_cpu_t1b_exact_packet_proposal_v1.json'))
correction=json.loads(read('results/reviews/t9_cpu_t1b_exact_packet_correction_v2.json'))
source=read('results/reviews/t9_cpu_c1_trainer_design_v4.json');assert H(source)=='5c115ed8d7bd22e59199836afcc4c401a528138a688fe5a7751dc2dcc69a5ded'
claim_source=putblob(source)
stage='artifacts/t9-cpu-recovery/t1b-g4-stage-a-reference-v1';manifest=json.loads(read(stage+'/manifest.json'))
OUT.mkdir(exist_ok=False,parents=True);rows=[]
for item in manifest['profiles']:
 label=item['profile'];K=item['K'];directory=OUT/label;directory.mkdir()
 inp=json.loads(read(stage+'/'+label+'/input-provenance.json'))
 parent=read(stage+'/'+inp['parent_manifest']['path']);assert FR(parent)=={k:inp['parent_manifest'][k]for k in ('bytes','sha256')};p=json.loads(parent)
 raw=json.loads(read(stage+'/'+label+'/primitives-input.json'));task=raw[0]['task'];taskraw=C(task);promptraw=task['prompt'].encode();contractraw=C(task['answer_contract'])
 approved=dict(task_json_ref=FR(taskraw),prompt_utf8_ref=FR(promptraw),answer_contract_json_ref=FR(contractraw),**{k:task[k]for k in ('example_id','purpose','partition','development_role')})
 external=dict(schema_version=1,protocol=proposal['protocol_literals']['ExternalLeakageClaim'],example_id=task['example_id'],content_sha256=task['content_sha256'],dataset_leakage_group_id='4f3e65ce0854f652a0e589f075d772c3893cfe087d4a983d5578d545800bcc54',purpose='software_validation',partition='train',development_role=None,claim_source_ref=FR(source))
 policy=read(f'artifacts/t9-cpu-recovery/t1b-policy-reference-v1/reward-policy-K{K}.json')
 controller=dict(schema_version=1,protocol=proposal['protocol_literals']['ControllerContext'],run_id=p['run_id'],expected_genesis_ref=inp['parent_object_ref'],profile_context=inp['profile_context'],approved_public_input=approved,selection_schedule=[0,0,0],external_leakage_claim=external,reward_policy_hex=policy.hex(),conditioning_hex=C(dict(system='',renderer='unchanged-render-public')).hex(),limits=proposal['FIXED_LIMITS'])
 controllerraw=C(controller);domain=bytes.fromhex(correction['PM2_domains']['controller']['prefix_plus_separator_hex']);digest=H(domain+controllerraw)
 (directory/'controller-wire.json').write_bytes(controllerraw)
 carrier=dict(schema_version=1,protocol='t9cpu-t1b-independent-controller-carrier-ref-v1',classification='reference_loader_descriptor_NOT_live_ControllerInputCarrier_or_capability',controller_wire={'path':label+'/controller-wire.json',**FR(controllerraw)},approved_input={'task_json_utf8':putblob(taskraw),'prompt_utf8':putblob(promptraw),'answer_contract_json_utf8':putblob(contractraw)},leakage_claim_source=claim_source)
 (directory/'controller-carrier-ref.json').write_bytes(C(carrier))
 rows.append(dict(profile=label,controller_sha256=digest,controller_raw_ref={'path':label+'/controller-wire.json',**FR(controllerraw)},carrier_descriptor_ref={'path':label+'/controller-carrier-ref.json',**FR(C(carrier))},runtime_sha256_binding='NOT_BOUND_before_new3sourcefreeze_no_valid_runtime_packet_or_full_receipt_golden'))
(OUT/'raw').mkdir()
for h,raw in sorted(blobs.items()):(OUT/'raw'/f'{h}.bin').write_bytes(raw)
d={'schema_version':1,'status':'precode_source_independent_controller_literals_and_owned_raw_carrier_references_only','profiles':rows,'source_pins':refs,'raw_files':{f'raw/{h}.bin':FR(raw)for h,raw in sorted(blobs.items())},'script_sha256':H(Path(__file__).read_bytes()),'limits':['Copied source bytes/profile dummy claims do not attest actually executing runtime. No actual physical custody/inode facts supplied.','Carrier descriptors are recipe/ref transport, not valid API objects or private permits. Future loader copies actual immutable bytes and exact accepted T1a ApprovedPublicInput only after owned hash checks.','New3tool/runtime hash binding and full dependent view/receipt/plan goldens occur only after source freeze. No fake runtime pin placeholders were serialized as valid contexts.','ScriptedK2 uses StageA explicit extension parent/context and same approved task. No new physics or ML trajectory. SG3/SG4 not implementation or execution grants.'],'actual_product_core_SQL_worker_model_calls':0}
(OUT/'manifest.json').write_bytes(C(d))
summary={'schema_version':1,'root':str(OUT.relative_to(ROOT)),'manifest_sha256':H((OUT/'manifest.json').read_bytes()),'profiles':rows,'files':{str(p.relative_to(OUT)):FR(p.read_bytes())for p in sorted(OUT.rglob('*'))if p.is_file()},'actual_product_calls':0}
out=ROOT/'results/reviews/t9_cpu_t1b_controller_reference_v1.json';assert not out.exists();out.write_text(json.dumps(summary,sort_keys=True,indent=2)+'\n');print(out.relative_to(ROOT),H(out.read_bytes()))
