"""Stdlib-only exact finite template IR; NEVER valid runtime packets or capabilities."""
import copy,hashlib,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'artifacts/t9-cpu-recovery/t1b-semantic-case-templates-v1'
def C(v):return json.dumps(v,sort_keys=True,separators=(',',':'),ensure_ascii=False,allow_nan=False).encode()
def H(raw):return hashlib.sha256(raw).hexdigest()
def pin(path):raw=(ROOT/path).read_bytes();return dict(path=path,bytes=len(raw),sha256=H(raw))
def F(base,role):return dict(type='FixtureRef',base_id=base,artifact_role=role)
def runtime():return dict(type='StageBinding',stage='B_runtime_after_source_freeze',role='runtime_context_sha256')
def packet(name):return dict(type='PacketDigestRef',packet_id=name,stage='D_pure_binding')
sg4=json.loads((ROOT/'results/reviews/t9_cpu_t1b_SG4_fixedcase_count_checkpoint_v1.json').read_bytes())
controllers=json.loads((ROOT/'results/reviews/t9_cpu_t1b_controller_reference_v1.json').read_bytes())
proto=json.loads((ROOT/'results/reviews/t9_cpu_t1b_exact_packet_proposal_v1.json').read_bytes())
profiles={row['profile']:row for row in controllers['profiles']}
BASES=['ZERO3_GOOD','ZERO3_FORGED_DECLARED_VECTOR1','JUDGE8_FRESH','JUDGE4_FRESH','UNKNOWN4_MIXED','ZERO8_FORMAT_FAULT']
ROLES=['checkpoint.C0.object_ref','checkpoint.C0.leaf_bytes','checkpoint.C1.object_ref','checkpoint.C1.leaf_bytes','checkpoint.C2.object_ref','checkpoint.C2.leaf_bytes','checkpoint.C3.object_ref','checkpoint.C3.leaf_bytes']
for i in range(1,4):ROLES += [f'commit.M{i}.object_ref',f'core.R{i}.object_ref',f'core.R{i}.leaf_bytes',f'prepared.P{i}.object_ref',f'intent.I{i}.object_ref',f'snapshot.{i}.raw_ref',f'expectation.{i}.raw_ref',f'vector.actual.{i}.raw_ref',f'vector.actual.{i}.raw_bytes',f'vector.declared.{i}.raw_ref']
coreleaves=['completions.json','rng-boundaries.json','sampler-boundaries.json','stats.safetensors','tasks.json','tokens.safetensors']
checkpointleaves=['adapter.safetensors','base.safetensors','config.json','cursor.json','optimizer.json','optimizer.safetensors','rng.json','scheduler.json']
# Complete literal acyclic patch vocabulary: no executable expression/callback field.
recipes={
 'genesis':{'select_nodes':['C0'],'active_intent':None,'partials':[]},
 'intent_only':{'select_nodes':['C0'],'active_intent':{'update_index':1,'parent':'C0','reserved_indices':[0]},'partials':[]},
 'partial_after_commit1':{'select_nodes':['C0','R1','P1','I1','C1','M1'],'active_intent':{'update_index':2,'parent':'C1','reserved_indices':[0]},'partials':[{'name':'completions.json','source':'frozen_P02_partial_raw'}]},
 'complete_core':{'select_nodes':['C0','R1'],'active_intent':{'update_index':1,'parent':'C0'},'partials':[]},
 'opaque_prepared':{'select_nodes':['C0','R1','P1'],'P1_patch':'Use exact frozen P06 opaque g4-snapshot/expectation bytes+declared refs; DO NOT replace with real StageA snapshot.','active_intent':{'update_index':1,'parent':'C0'},'partials':[]},
 'prepared':{'select_nodes':['C0','R1','P1'],'active_intent':{'update_index':1,'parent':'C0'},'partials':[]},
 'step_intent':{'select_nodes':['C0','R1','P1','I1'],'active_intent':{'update_index':1,'parent':'C0'},'partials':[]},
 'committed1':{'select_nodes':['C0','R1','P1','I1','C1','M1'],'active_intent':None,'partials':[]},
 'uncommitted_post':{'select_nodes':['C0','R1','P1','I1','C1'],'active_intent':{'update_index':1,'parent':'C0'},'partials':[]},
 'committed3':{'select_nodes':['C0']+[f'{kind}{i}'for i in range(1,4)for kind in('R','P','I','C','M')],'active_intent':None,'partials':[]}}
# id/profile/base/recipe/status/reason/decisionstage/tip/current/intent/receipt(obligations)/failure
rows=[
 ('TB00_genesis','sampled-K1','ZERO3_GOOD','genesis','RESTORE_COMMITTED','GENESIS_ONLY','recheck',0,None,False,[],None),
 ('TB01_intent_only','sampled-K1','ZERO3_GOOD','intent_only','STOP_INCOMPLETE_GENERATION','NO_COMPLETE_CORE','static',0,1,False,[],None),
 ('TB02_partial_after_commit','sampled-K1','ZERO3_GOOD','partial_after_commit1','STOP_INCOMPLETE_GENERATION','NO_COMPLETE_CORE','static',1,2,False,[],None),
 ('TB03_core_without_preparation','sampled-K1','ZERO3_GOOD','complete_core','NEEDS_G4_PREPARATION','CURRENT_PREPARATION_MISSING','static',0,1,False,[],None),
 ('TB04_forged_opaque_preparation','sampled-K1','ZERO3_GOOD','opaque_prepared','INTEGRITY_ERROR','CANONICAL_MISMATCH','reconstruction',0,1,False,[],('reconstruction','CANONICAL_MISMATCH')),
 ('TB05_absent_managed_ledger','sampled-K1','ZERO3_GOOD','prepared','NEEDS_G4_PREPARATION','CURRENT_LEDGER_MISSING','proof',0,1,False,[1],None),
 ('TB06_absent_update_existing_ledger','sampled-K1','ZERO3_GOOD','prepared','NEEDS_G4_PREPARATION','CURRENT_UPDATE_MISSING','proof',0,1,False,[1],None),
 ('TB07_unsealed_current','sampled-K1','ZERO3_GOOD','prepared','WAIT_PROOF','READONLY_UNSEALED','proof',0,1,False,[1],None),
 ('TB08_sealed_format_zeros','sampled-K1','ZERO3_GOOD','step_intent','REPLAY_SAVED_ORIGINALS','ALL_REQUIRED_PROOFS','recheck',0,1,True,[1],None),
 ('TB09_sealed_scripted_cache_K2','scripted-K2','JUDGE8_FRESH','step_intent','REPLAY_SAVED_ORIGINALS','ALL_REQUIRED_PROOFS','recheck',0,1,True,[1],None),
 ('TB10_all3_ancestral_seals','sampled-K1','ZERO3_GOOD','committed3','TERMINAL','ALL_REQUIRED_PROOFS','recheck',3,None,False,[1,2,3],None),
 ('TB11_forged_earlier_vector_valid_final','sampled-K1','ZERO3_FORGED_DECLARED_VECTOR1','committed3','INTEGRITY_ERROR','PROOF_INTEGRITY','proof',3,None,False,[1,2,3],('proof','PROOF_INTEGRITY')),
 ('TB12_corrupt_sealed_cardinality','sampled-K1','ZERO3_GOOD','step_intent','INTEGRITY_ERROR','PROOF_INTEGRITY','proof',0,1,True,[1],('proof','PROOF_INTEGRITY')),
 ('TB13_last_slot_format_unavailable_K2','sampled-K2','ZERO8_FORMAT_FAULT','step_intent','WAIT_PROOF','PROOF_UNAVAILABLE','proof',0,1,True,[1],None),
 ('TB14_corrupt_cached_winning_proof','scripted-K1','JUDGE4_FRESH','step_intent','INTEGRITY_ERROR','PROOF_INTEGRITY','proof',0,1,True,[1],('proof','PROOF_INTEGRITY')),
 ('TB15_uncertain_unsealed_no_retry','scripted-K1','UNKNOWN4_MIXED','prepared','WAIT_PROOF','READONLY_UNSEALED','proof',0,1,False,[1],None),
 ('TS00_TB08_without_step_intent','sampled-K1','ZERO3_GOOD','prepared','NEEDS_STEP_INTENT','STEP_INTENT_MISSING','recheck',0,1,False,[1],None),
 ('TS01_TB08_stable1_no_active','sampled-K1','ZERO3_GOOD','committed1','RESTORE_COMMITTED','ALL_REQUIRED_PROOFS','recheck',1,None,False,[1],None),
 ('TS02_TB08_uncommitted_post','sampled-K1','ZERO3_GOOD','uncommitted_post','REPLAY_SAVED_ORIGINALS','ALL_REQUIRED_PROOFS','recheck',0,1,True,[1],None)]
limits={c['case_id']:c for c in sg4['main_cases']}
for cid,rf,cf in [('TS00_TB08_without_step_intent',4,0),('TS01_TB08_stable1_no_active',4,4),('TS02_TB08_uncommitted_post',4,4)]:limits[cid]=dict(status_calls_max=1,load_calls_max=1,resume_calls_max=1,format_validations_max=rf,consume_validations_max=cf,consume_calls_max=1 if cf else 0)
ledger_states={
 'TB00_genesis':('absent','absent','not_accessed'),'TB01_intent_only':('absent','absent','not_accessed'),'TB02_partial_after_commit':('absent','absent','not_accessed'),'TB03_core_without_preparation':('absent','absent','not_accessed'),'TB04_forged_opaque_preparation':('absent','absent','not_accessed'),
 'TB05_absent_managed_ledger':('absent','absent','missing'),'TB06_absent_update_existing_ledger':('present','absent','missing'),'TB07_unsealed_current':('present','absent','pending'),
 'TB08_sealed_format_zeros':('present','absent','sealed'),'TB09_sealed_scripted_cache_K2':('present','present','sealed'),'TB10_all3_ancestral_seals':('present','absent','sealed'),
 'TB11_forged_earlier_vector_valid_final':('present','absent','sealed'),'TB12_corrupt_sealed_cardinality':('present','absent','sealed_corrupt_cardinality'),'TB13_last_slot_format_unavailable_K2':('present','absent','sealed_unavailable_format'),'TB14_corrupt_cached_winning_proof':('present','present','sealed_corrupt_winner'),'TB15_uncertain_unsealed_no_retry':('present','present','pending_uncertain_hidden'),
 'TS00_TB08_without_step_intent':('present','absent','sealed'),'TS01_TB08_stable1_no_active':('present','absent','sealed'),'TS02_TB08_uncommitted_post':('present','absent','sealed')}
viewkeys=set(proto['record_schemas']['ResolutionView']['exact_fields']);OUT.mkdir(exist_ok=False,parents=True)
compiled=[]
for cid,profile,base,recipe,status,reason,stage,tip,current,has_intent,obidx,fail in rows:
 K=2 if profile.endswith('K2')else 1;controller=profiles[profile];B=4*K
 ROLES.append('inventory.'+cid+'.sha256')
 def selector(role):return F(base,role)
 def obligation(i):
  committed=i<=tip
  intent=committed or(i==current and has_intent)
  return dict(update_index=i,kind='committed'if committed else'current_prepared',update_id='t1a-fixture-v1.u'+str(i),parent_checkpoint_ref=selector(f'checkpoint.C{i-1}.object_ref'),rollout_core_ref=selector(f'core.R{i}.object_ref'),prepared_update_ref=selector(f'prepared.P{i}.object_ref'),step_intent_ref=selector(f'intent.I{i}.object_ref')if intent else None,snapshot_raw_ref=selector(f'snapshot.{i}.raw_ref'),expectation_raw_ref=selector(f'expectation.{i}.raw_ref'),declared_vector_raw_ref=selector(f'vector.declared.{i}.raw_ref')if intent else None)
 obligations=[obligation(i)for i in obidx]
 allverified=status in('RESTORE_COMMITTED','REPLAY_SAVED_ORIGINALS','TERMINAL','NEEDS_STEP_INTENT')
 actionable=status in('RESTORE_COMMITTED','REPLAY_SAVED_ORIGINALS')
 failure=None if fail is None else dict(schema_version=1,protocol=proto['protocol_literals']['ResolutionFailure'],stage=fail[0],reason=fail[1],controller_sha256=controller['controller_sha256'],runtime_sha256=runtime(),retryable=False)
 # Strong uniform redaction for actual integrity failures: clear ALL selected metadata.
 bad=fail is not None
 view=dict(schema_version=1,protocol=proto['protocol_literals']['ResolutionView'],run_id='t1a-fixture-v1',controller_sha256=controller['controller_sha256'],runtime_sha256=runtime(),status=status,reason=reason,tip_logical_step=None if bad else tip,tip_checkpoint_ref=None if bad else selector(f'checkpoint.C{tip}.object_ref'),tip_commit_ref=None if bad or tip==0 else selector(f'commit.M{tip}.object_ref'),current_update_index=None if bad else current,current_core_ref=None,prepared_ref=None,step_intent_ref=None,proof_receipt_sha256=packet(cid+'.resolve_receipt')if allverified else None,byte_plan_available=actionable,native_restore_authorized=False,training_authorized=False,failure=failure)
 if not bad and current is not None and recipe not in('intent_only','partial_after_commit1'):
  view['current_core_ref']=selector(f'core.R{current}.object_ref')
  if recipe not in('complete_core',):view['prepared_ref']=selector(f'prepared.P{current}.object_ref')
  if has_intent:view['step_intent_ref']=selector(f'intent.I{current}.object_ref')
 assert set(view)==viewkeys
 def receipt(phase):return dict(schema_version=1,protocol=proto['protocol_literals']['ProofReceipt'],controller_sha256=controller['controller_sha256'],runtime_sha256=runtime(),inventory_sha256=selector('inventory.'+cid+'.sha256'),obligations_total=len(obligations),observations=[dict(obligation=o,state='sealed_verified',actual_vector_raw_ref=selector(f'vector.actual.{o["update_index"]}.raw_ref'))for o in obligations],observation_phase=phase,all_required_verified=True,native_restore_authorized=False,training_authorized=False)
 receipt_expected=receipt('resolve')if allverified else None
 selected=None
 if actionable:
  replay=status=='REPLAY_SAVED_ORIGINALS';parent=tip
  selected=dict(action=status,checkpoint_ref=selector(f'checkpoint.C{parent}.object_ref'),checkpoint_leaf_bytes=selector(f'checkpoint.C{parent}.leaf_bytes'),checkpoint_exact_leaf_names=checkpointleaves,rollout_core_ref=selector(f'core.R{current}.object_ref')if replay else None,prepared_update_ref=selector(f'prepared.P{current}.object_ref')if replay else None,step_intent_ref=selector(f'intent.I{current}.object_ref')if replay else None,original_leaf_bytes=selector(f'core.R{current}.leaf_bytes')if replay else None,original_exact_leaf_names=coreleaves if replay else[],reward_vector_raw_ref=selector(f'vector.actual.{current}.raw_ref')if replay else None,reward_vector_raw_bytes=selector(f'vector.actual.{current}.raw_bytes')if replay else None,consume_receipt=receipt('consume'))
 count=limits[cid]
 resolve=dict(build_snapshot_max=len(obligations),ledger_open_max=1 if obidx else 0,status_max=count['status_calls_max'],load_original_max=count['load_calls_max'],resume_max=count['resume_calls_max'],format_validation_max=count['format_validations_max'],actual_worker_launch_max=count['format_validations_max'],proof_phase_max=1 if obidx else 0,application_write=0,provider_send=0)
 consume=dict(calls_max=1 if actionable else 0,build_snapshot_max=len(obligations)if actionable else 0,ledger_open_max=1 if actionable and obidx else 0,status_max=len(obligations)if actionable else 0,load_original_max=len(obligations)if actionable else 0,resume_max=len(obligations)if actionable else 0,format_validation_max=count['consume_validations_max'],actual_worker_launch_max=count['consume_validations_max'],proof_phase_max=1 if actionable and obidx else 0,application_write=0,provider_send=0)
 if cid=='TB13_last_slot_format_unavailable_K2':resolve['actual_worker_launch_max']=7
 if cid=='TB11_forged_earlier_vector_valid_final':verified_prefix=0;reached=[1]
 elif allverified:verified_prefix=len(obligations);reached=obidx
 else:verified_prefix=0;reached=obidx[:1]
 recipe_body=copy.deepcopy(recipes[recipe]);recipe_body['node_sources']='Named nodes from selected base; exact patch vocabulary/role schemas below. New G4snapshot/expectation refs bind accepted setup observations, not old opaque source except TB04.'
 lm,cm,state=ledger_states[cid]
 record=dict(schema_version=1,template_kind='T1bSemanticCaseTemplate_NOT_runtime_packet',case_id=cid,profile=profile,K=K,B=B,base_id=base,controller_reference=controller['controller_raw_ref'],controller_sha256=controller['controller_sha256'],source_recipe=dict(frozen_profile_source={'sampled-K1':'P03_complete_core_B4','sampled-K2':'P04_complete_core_B8','scripted-K1':'P05_scripted_short_EOS','scripted-K2':'StageA_scripted_K2_extension'}[profile],source_input_reference=pin('artifacts/t9-cpu-recovery/t1b-g4-stage-a-reference-v1/'+profile+'/input-provenance.json'),DAG=recipe_body,attempt_role_basename_map={'generation_intent':'generation-intent.json','pre_generation_rng':'pre-generation-rng.json','partials':[{ 'partial_name':p['name'],'basename':'partial-'+p['name']}for p in recipe_body['partials']]}),declared_committed_steps=tip,expected_decision_stage=stage,view_template=view,ordered_required_obligations=obligations,resolve_verified_obligation_prefix_count=verified_prefix,resolve_reached_obligation_indexes=reached,resolve_receipt_template=receipt_expected,permit_expected=actionable,selected_private_byte_plan_template=selected,consume_returns='PrivateBytePlan'if actionable else'not_called_no_permit',handle_lifecycle='RESOLVED->CONSUMING(burn)->CONSUMED'if actionable else'RESOLVED_no_permit; no consume',managed_fixture_expectations=dict(ledger_main=lm,cache_main=cm,status=state,namespace_label='t1b-software-cache-v1',physical_identities='NOT_ENROLLED_template_only'),resolve_ceilings=resolve,consume_ceilings=consume)
 if cid=='TB04_forged_opaque_preparation':record['source_recipe']['opaque_bytes_source']=pin('artifacts/t9-cpu-recovery/t1a-independent-reference-v1/cases/P06_prepared.json')
 if cid=='TB02_partial_after_commit':record['source_recipe']['partial_bytes_source']=pin('artifacts/t9-cpu-recovery/t1a-independent-reference-v1/cases/P02_partial_rollout.json')
 (OUT/(cid+'.json')).write_bytes(C(record));compiled.append(record)

api_path='results/reviews/t9_cpu_t1b_api_lifecycle_negative_vectors_proposal_v2.json';api=json.loads((ROOT/api_path).read_bytes());old=json.loads((ROOT/'results/reviews/t9_cpu_t1b_api_lifecycle_negative_vectors_proposal_v1.json').read_bytes())
assert len(api['negative_vectors'])==57 and len(api['controls'])==10
assert api['controls']==old['controls']
assert [v for v in api['negative_vectors']if v['id']!='C20']==[v for v in old['negative_vectors']if v['id']!='C20']
assert next(v for v in api['negative_vectors']if v['id']=='C20')['expected']['exception_type']=='TypeError'
assert all(v['expected']['private_bytes']is False for v in api['negative_vectors'])
# Copy exact reviewed worker vectors into template-only corpus, not implementation.
negative=dict(template_kind='T1bNegativeSemanticSuite_NOT_live_identities',source=pin(api_path),negative_vectors=api['negative_vectors'],controls=api['controls'],merge_rules=['Normal Python missing/extra arguments TypeError beforeentry; no variadic argument_shape wrapper.','Only exact registered valid handle burns. Foreign/wrongclass/unregistered does not retire or burn legitimate handle.','Cached expiry retires without consume burn; consume failure terminal. close_busy resolver_busy nonblocking/no cancellation.','Per-resolver exactlyone-ever-issued handle identity; bounded0..1retired identity marker distinguishes retired from foreign without unbounded lifetime history.','Q01/Q03 are aliases of existingTB08 resolve/consume, not extra live phases. Other57neg+remainingcontrols are source-unit/mock-only0actualDB/workers/proofs and are NOT independent genuine ready authorities.','All negative fields refer to exact packet reason/stage/nullability; no vector type accepts caller receipt/ticks as authority. Full runtime hash binding after source freeze only.'])
(OUT/'api-handle-custody-negative-templates.json').write_bytes(C(negative))
# Exact base descriptions for future accepted-core enrollment, no UUID fabrication.
baseplans=[]
for row in json.loads((ROOT/'results/reviews/t9_cpu_t1b_SG4_fixedcase_count_checkpoint_v1.json').read_bytes())['bases']:
 b=dict(row);b['node_order']=['C0']+[f'{n}{i}'for i in range(1,4)for n in('R','P','I','C','M')]if row['base'].startswith('ZERO3_')else['C0','R1','P1']+([]if row['base']=='UNKNOWN4_MIXED'else['I1'])
 b['actual_vector_capture_rule']='Capture exact accepted sealer-returned raw vector on initial writer resume only; no additional resume/lookup/validation to populate observations. UNKNOWN4 has no vector.'
 baseplans.append(b)
# Checklist is normative template design only, not authority to execute recipes.
manifest=dict(schema_version=1,status='PRECODE_FINITE_SEMANTIC_TEMPLATES_ONLY_NOT_FULL_RUNTIME_GOLDENS_OR_SOURCE_GRANT',template_count=len(compiled),main_count=16,suffix_count=3,base_ids=BASES,FixtureRef_schema=dict(exact_fields={'type':'ExactString(FixtureRef)','base_id':'one of six base_ids','artifact_role':'finite role registry below'},semantics='Named selectors in TEMPLATE-ONLY fields. These dicts intentionally fail actualHash/ObjectRef/ResolutionView schemas. Never pass to resolver as runtime packet; no fakehexHash/UUID/inode.'),StageBinding_schema=dict(exact_fields={'type':'ExactString(StageBinding)','stage':'ExactString(B_runtime_after_source_freeze)','role':'ExactString(runtime_context_sha256)'}),PacketDigestRef_schema=dict(exact_fields={'type':'ExactString(PacketDigestRef)','packet_id':'exact case_id+.resolve_receipt','stage':'ExactString(D_pure_binding)'}),artifact_role_registry=sorted(set(ROLES)),baseplans=baseplans,acyclic_node_field_recipes={
 'C0':'Exact StageAprofile parent checkpoint8leaves/ref; no producer. Config/profile sourceclaims and seeds remain syntax-only accepted B1/B2 inputs, not native execution attestation.',
 'Ri':'Raw originals+tasks/tokens/stats/RNG/selection from frozen existing physicaltask recipe; parent=C(i-1), config/policy/source/tokenizer claims unchangedB1/T1a. NoG4fields inside core. JUDGE8/4 literal finals below; unknown mixed firstvalid+threefrozeninvalid.',
 'Pi':'Exact accepted snapshot+expectation for Ri, matching parent/source/primitive/ref whitelists; independent canonical source projections confirmed by StageA4profiles. Pi records raw refs afterbuild, never part ofbatch digest input.',
 'Ii':'Reference Pi+parent and declared vector raw. Normally actual returned immutableVector from accepted setup. BAD_DECLARATION step1 uses independently re-encoded syntactically coherent vector content with firsttick1 and recomputed contentSHA/sealID; actualDBseal remains correctzero. No raw hash guessed.',
 'Ci':'Use frozen P10post-step i8leaf syntax payloads (postCEtensors are SOFTWAREcontrols, not claimed GRPOupdate), independently derive stable cursor/cumulative masks; producer backlinks=Pi,Ii,declared vector rawSHA. Repin raw/domain manifest after Ii; config/source base identities unchanged.',
 'Mi':'Commit binds C(i-1),Ri,Pi,Ii,Ci, all exactG4 snapshot/expectation/declaredvector refs+stable cursor rawSHA. Repin after Ci. No self/future/parentcycle.',
 'BAD_DECLARATION_descendants':'After forged declared vector1 repin I1->C1->M1->R2->P2/actualV2->I2->C2->M2->R3->P3/actualV3->I3->C3->M3. Separate managedDB base; immutable old u2/u3 snapshots must never be overwritten.'},
 fixed_judged_finals=dict(encoding='UTF8 <final> + sorted compact JSON {kind:series,coefficients:["0",str(i+1),"0"]} + </final>, i0..7 forJUDGE8 and0..3 forJUDGE4; script ASCII token IDs plusEOS, remaining paddedright to exactmaxwidth, cap256. B1masks/stats/RNG/cursor are same known software syntax controls.',mock_ticks_JUDGE8=[0,1,2,3,4,0,1,2],mock_ticks_JUDGE4=[0,1,2,3],quality_claim=False,zero_cached_winner_first=True),
 staged_binding=[
 {'stage':'A_now_before_new3source','artifact':'19exact semantic templates,57neg+10controls, exact references to existing4controller/StageA/24rawcase sources. No full valid runtimeView/Receipt/Permit packet. Freeze templateIR bytes/hash only.'},
 {'stage':'B_after_new3sourcefreeze','artifact':'Independent stdlib actual17tool+58core+8dependency+executable/wheel/handoff/lock metadata binder owns87artifacts and fills real runtime context/digest. No newresolver-as-oracle.'},
 {'stage':'C_separately_approved_accepted_core_fixture_enrollment','artifact':'Freeze source+grant for sixbase setup323format/13Mock, exact returned snapshots/expectations/vectors and backing managedDB/custody observations. G2 realUUID/lease/proofSHA/association-set/vector refs captured as actually returned; NEVER fabricated or precomputed. Binder purebytes adds no resume/cachevalidation. All input/newsource/laterphysical liveidentities bound externally.'},
 {'stage':'D_independent_pure_binder_before_livecases','artifact':'Resolve finite selectors to genuine enrolled rawrefs/ownedbytes, compile acyclic manifests/currentinventory/view/receipt/privateplan expected packet bytes with actual runtime digest; compare source-independent semantic fields unchanged. Newwrapper may not generate expected output. Full golden matrices frozen before443campaign. No permit rehydration from these bytes.'}],
 source_unit_policy='57negative and10control semantics reviewed/mocked only; zeroactualDB/workers/proofs. Livepositive Q01/Q03 reuse TB08 phases, never add uncounted livecases. Other controls do not create genuine proof authority.',
 nullability_clarifications=['Actual INTEGRITY_ERROR view clears ALL selected metadata: tip/current indexes andrefs/receipt null; controller/run/runtime identity stays. This fixes one exact choice within v1allowed redaction, no extra score data.','WAIT/NEEDS/STOP publicview.failure=None; decision_stage in TEMPLATE metadata specifies observed branch without adding field to actualResolutionView. Resolve integrity includes exact ResolutionFailure.','RESTORE/REPLAY/TERMINAL/NEEDS_STEP_INTENT get all-required-verified receipt; genesis zero-obligation receipt vacuous. TERMINAL neverhandle; NEEDS_STEP_INTENT neverhandle.','Consumption returns PrivateBytePlan or ResolutionFailure only per approved API; never newpublic ResolutionView. Equivalent classifications in negativevectors are audit metadata only.'],
 expected_source_scope=proto['module_test_scope']if 'module_test_scope'in proto else {'modules':proto.get('scope')},
 review_links=[pin(api_path),pin('results/reviews/t9_cpu_t1b_api_lifecycle_PM_closure_v2.json'),pin('results/reviews/t9_cpu_t1b_worker_engineering_review_v1.json'),pin('results/reviews/t9_cpu_t1b_exact_packet_proposal_v1.json'),pin('results/reviews/t9_cpu_t1b_exact_packet_correction_v2.json'),pin('results/reviews/t9_cpu_t1b_controller_reference_v1.json'),pin('results/reviews/t9_cpu_t1b_SG4_fixedcase_count_checkpoint_v1.json')],
 remaining_exact_gaps=['PM/engineering review of this finiteIR including profile choices, allfield redaction/nullability, oldP10poststates as syntax and typed accepted-fixture observation schema. No new mathematical/API blocker is asserted.','Freeze actual setup/copy/backup/corruption script and complete observation fieldsets before StageCgrant;323/13 and443 remain prospective ceilings, not actual observed guarantees.','Independent StageB runtime and StageC livecustody+G2random observation enrollment, then literal full packetgoldens StageD. This dependency is explicit, not impossible precomputation disguised by fakehashes.'],
 actual_calls=dict(SQL=0,core_proofs=0,workers=0,models=0,native=0,providers=0))
# Guard finite expected schema coverage and original accepted323/443 accounting.
assert len(compiled)==19 and len({r['case_id']for r in compiled})==19
assert sum(r['resolve_ceilings']['format_validation_max']for r in compiled[:16])==64
assert sum(r['consume_ceilings']['format_validation_max']for r in compiled[:16])==36
assert sum(r['resolve_ceilings']['format_validation_max']+r['consume_ceilings']['format_validation_max']for r in compiled[16:])==20
assert sum(b['setup_formats']for b in baseplans)==323 and sum(b['Mock_sends']for b in baseplans)==13
assert all(set(r['view_template'])==viewkeys for r in compiled)
(OUT/'manifest.json').write_bytes(C(manifest))
files={str(p.relative_to(OUT)):dict(bytes=len(p.read_bytes()),sha256=H(p.read_bytes()))for p in sorted(OUT.iterdir())if p.is_file()}
summary=dict(schema_version=1,status=manifest['status'],reference_root=str(OUT.relative_to(ROOT)),manifest_sha256=H((OUT/'manifest.json').read_bytes()),template_count=19,negative_count=57,control_count=10,files=files,script_sha256=H(Path(__file__).read_bytes()),actual_product_SQL_worker_calls=0,remaining_exact_gaps=manifest['remaining_exact_gaps'])
out=ROOT/'results/reviews/t9_cpu_t1b_finite_semantic_templates_v1.json';assert not out.exists();out.write_text(json.dumps(summary,sort_keys=True,indent=2)+'\n');print(out.relative_to(ROOT),H(out.read_bytes()))
