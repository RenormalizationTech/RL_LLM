"""Independent byte readback of finite T1a reference controls; stdlib only."""
import hashlib,json,pathlib,struct
R=pathlib.Path('/home/angkunwu/Documents/RL_LLM');B=R/'artifacts/t9-cpu-recovery/t1a-independent-reference-v1'
def C(x):return json.dumps(x,sort_keys=True,separators=(',',':'),ensure_ascii=True,allow_nan=False).encode()
def H(x):return hashlib.sha256(x).hexdigest()
def F(x):return {'bytes':len(x),'sha256':H(x)}
def J(x):return json.loads(x)
def blob(ref):
    raw=(B/ref['path']).read_bytes();assert F(raw)=={k:ref[k] for k in ('bytes','sha256')};return raw
def tensor(raw):
    n=int.from_bytes(raw[:8],'little');h=J(raw[8:8+n]);p=raw[8+n:];out={};end=0
    for name,d in sorted(h.items(),key=lambda x:x[1]['data_offsets'][0]):
        a,b=d['data_offsets'];assert a==end;end=b;dt=d['dtype'];width=8 if dt=='I64' else 4
        v=struct.unpack('<'+('q' if dt=='I64' else 'f')*((b-a)//width),p[a:b]);out[name]=(d['shape'],v)
    assert end==len(p);return out
summary=J((R/'results/reviews/t9_cpu_t1a_independent_reference_v1.json').read_bytes())
for name,r in summary['files'].items():assert F((B/name).read_bytes())==r
for name,s in summary['input_sha256'].items():assert H((R/name).read_bytes())==s
spec=J((R/'results/reviews/t9_cpu_t1a_fixture_schema_proposal_v1.json').read_bytes());add=J((R/'results/reviews/t9_cpu_t1a_exact_packet_addendum_v2.json').read_bytes());manifest=J((B/'manifest.json').read_bytes());cases={}
for entry in manifest['case_files']:
    case=J((B/entry['path']).read_bytes());cid=case['case_id'];car=case['carrier'];view=J(blob(case['expected_view']));bind=J(blob(case['expected_bindings']));context=J(blob(car['context_wire']));inv=J(blob(case['inventory_wire']))
    assert view==next(v['expected_view'] for v in spec['finite_independent_fixture_plan']['cases'] if v['case_id']==cid)
    for role,value in [('context',context),('inventory',inv),('view',view)]:assert bind[role+'_sha256']==H(bytes.fromhex(add['domains'][role+'_utf8_hex'])+C(value))
    ns=[]
    for n in car['published_nodes']:
        raw=blob(n['manifest_raw']);own={e['name']:blob(e['raw']) for e in n['leaves']};body=J(raw);ns.append((n,body,own,raw))
    assert inv['published_nodes']==[dict(kind=n['kind'],claimed_manifest_ref=n['manifest_ref'],manifest_raw_ref=F(raw),leaves=[dict(name=k,raw_ref=F(v)) for k,v in sorted(own.items())]) for n,body,own,raw in ns]
    assert [(n['kind'],n['manifest_ref']['object_id']) for n,_,_,_ in ns]==sorted((n['kind'],n['manifest_ref']['object_id']) for n,_,_,_ in ns)
    if car['generation_intent']:
        intent=J(blob(car['generation_intent']['intent_raw']));rr=blob(car['generation_intent']['pre_generation_rng_raw']);assert intent['pre_generation_rng_ref']==F(rr)
        assert inv['generation_intent']==dict(intent_raw_ref=F(blob(car['generation_intent']['intent_raw'])),pre_generation_rng_raw_ref=F(rr))
    if cid.startswith('P'):
        assert all({**F(raw),'object_id':H(('rl-llm/t9cpu/'+n['kind'].replace('_','-')+'/v2').encode()+b'\0'+raw)}==n['manifest_ref'] for n,_,_,raw in ns)
        assert all(body['files']=={k:F(v) for k,v in own.items()} for n,body,own,_ in ns if n['kind'] in ('checkpoint','rollout_core'))
        assert bind['visited_object_refs']==[dict(kind=n['kind'],manifest_ref=n['manifest_ref']) for n,_,_,_ in ns]
        prompt=blob(car['approved_public_raw'][0]['prompt_utf8']);alphabet=[9,10,13]+list(range(32,127));promptids=tuple(alphabet.index(x)+3 for x in prompt)
        for n,body,own,_ in ns:
            if n['kind']!='rollout_core':continue
            t=tensor(own['tokens.safetensors']);Bsize,P=t['prompt_ids'][0];_,Csize=t['completion_ids'][0];com=J(own['completions.json'])['slots'];delta=0
            assert P==1618 and Csize==8
            for i in range(Bsize):
                assert t['prompt_ids'][1][i*P:(i+1)*P]==promptids
                ids=t['completion_ids'][1][i*Csize:(i+1)*Csize];length=ids.index(1)+1 if 1 in ids else Csize;mask=(1,)*length+(0,)*(Csize-length)
                assert t['completion_mask'][1][i*Csize:(i+1)*Csize]==mask
                assert com[i]['generated_length']==length and com[i]['raw_ascii']==''.join(chr(alphabet[z-3]) for z in ids[:length] if z>=3)
                assert com[i]['truncated'] is (1 not in ids)
                delta+=P+length
            assert delta==6487*(Bsize//4)
            assert J(own['sampler-boundaries.json'])['next_commit_cursor']['num_input_tokens_seen']==int(body['update_id'][-1])*delta
    cases[cid]=(car,view,bind,context,ns)
# Check each negative has its literal declared fault. These are not a general inspector.
ns=cases['N00_corrupt_leaf'][4];assert any(body['files']!={k:F(v) for k,v in own.items()} for n,body,own,_ in ns if n['kind']=='rollout_core')
ns=cases['N01_missing_published_leaf'][4];assert any(set(body['files'])-set(own)=={'stats.safetensors'} for n,body,own,_ in ns if n['kind']=='rollout_core')
ns=cases['N02_wrong_link'][4];byid={n['manifest_ref']['object_id']:body for n,body,_,_ in ns};r=next(body for n,body,_,_ in ns if n['kind']=='rollout_core');assert byid[r['parent_checkpoint']['object_id']]['run_id']!=r['run_id']
ns=cases['N03_dangling_link'][4];known={n['manifest_ref']['object_id'] for n,_,_,_ in ns};assert next(body for n,body,_,_ in ns if n['kind']=='rollout_core')['parent_checkpoint']['object_id'] not in known
ns=cases['N04_cycle_like_identity'][4];assert any(F(raw)['sha256']!=n['manifest_ref']['sha256'] for n,_,_,raw in ns)
ns=cases['N05_conflicting_commits'][4];commits=[body for n,body,_,_ in ns if n['kind']=='commit'];assert len(commits)==2 and commits[0]['parent_checkpoint']==commits[1]['parent_checkpoint'] and commits[0]['post_checkpoint']!=commits[1]['post_checkpoint']
ns=cases['N06_wrong_post_cursor_phase'][4];assert any(J(own['cursor.json'])['rollout_calls']!=body['logical_step'] for n,body,own,_ in ns if n['kind']=='checkpoint')
car,_,_,_,ns=cases['N07_wrong_prompt_binding'];prompt=blob(car['approved_public_raw'][0]['prompt_utf8']);alphabet=[9,10,13]+list(range(32,127));assert any(tensor(own['tokens.safetensors'])['prompt_ids'][1][0]!=alphabet.index(prompt[0])+3 for n,body,own,_ in ns if n['kind']=='rollout_core')
ns=cases['N08_wrong_completion_binding'][4];own=next(own for n,_,own,_ in ns if n['kind']=='rollout_core');assert J(own['completions.json'])['slots'][0]['raw_ascii']=='A!'
assert any('g4_snapshot_sha256' in body for n,body,_,_ in cases['N09_future_core_field'][4] if n['kind']=='rollout_core')
_,_,_,ctx,ns=cases['N10_foreign_full_profile'];assert any(J(own['config.json'])['source_sha256']!=ctx['profile_context']['source_sha256'] for n,_,own,_ in ns if n['kind']=='checkpoint')
ns=cases['N11_mask_geometry'][4];own=next(own for n,_,own,_ in ns if n['kind']=='rollout_core');assert tensor(own['tokens.safetensors'])['completion_mask'][1][2]==0 and tensor(own['stats.safetensors'])['old_per_token_logps'][1][2]!=0
assert len(cases['P01_intent_only'][0]['partial_artifacts'])==0 and len(cases['P02_partial_rollout'][0]['partial_artifacts'])==1
assert cases['P11_forged_opaque_vector'][1]['G4_proof_verified'] is False and cases['P11_forged_opaque_vector'][1]['status']=='NEEDS_PROOF_T1B'
report=dict(status='passed',case_count=24,all_raw_refs_context_inventory_view_hashes_checked=True,prescribed_faults_checked=12,product_code_imported=False,native_core_SQL_worker_calls=False,script_sha256=H(pathlib.Path(__file__).read_bytes()))
out=R/'results/reviews/t9_cpu_t1a_reference_science_readback_v1.json'
with out.open('x') as f:json.dump(report,f,sort_keys=True,indent=2);f.write('\n')
print(json.dumps(report))
