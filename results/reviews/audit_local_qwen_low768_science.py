import hashlib,json,re
from decimal import Decimal
from pathlib import Path
from datetime import datetime
R=Path('artifacts/local-judge/qwen-low-768-v1')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def unique(pairs):
 d={}
 for k,v in pairs:
  if k in d:raise ValueError('duplicate key')
  d[k]=v
 return d
def load(p):return json.loads(Path(p).read_bytes(),object_pairs_hook=unique)
def exact(s):return json.loads(s,object_pairs_hook=unique,parse_int=Decimal,parse_float=Decimal,parse_constant=lambda s:(_ for _ in ()).throw(ValueError(s)))
pins=load(R/'execution-pins.json'); gate=load(R/'render-gate.json'); budget=load(R/'campaign-budget.json'); pm=load('results/reviews/local_qwen_low768_results.json')
for p,s in pm['pins'].items():assert sha(p)==s,p
assert sha('results/reviews/probe_local_qwen_low768.py')==pins['runner_sha256']
assert sha('results/reviews/probe_local_judge_http900.py')==pins['helper_sha256']
for p,s in pins['input_sha256'].items():assert sha(p)==s,p
for p,s in gate['evidence_sha256'].items():assert sha(R/p)==s,p
assert gate['execution_pins_sha256']==sha(R/'execution-pins.json')
assert budget['deadline_monotonic']-budget['start_monotonic']<3000.001
start=datetime.fromisoformat(budget['start_utc']).timestamp()
observed=[]; last_end=start
for i,want in enumerate((Decimal(1),Decimal(0),Decimal('.75')),1):
 request=next(x for x in pins['requests'] if x['index']==i)
 assert sha(R/request['file'])==request['sha256']
 req=load(R/request['file']); assert req['think']=='low' and req['options']['num_gpu']==0 and req['options']['num_thread']==4 and req['options']['num_predict']==768
 attempt=load(R/f'inference-qwen-{i}.attempt.json');out=load(R/f'inference-qwen-{i}.outcome.json'); raw=load(R/f'inference-qwen-{i}.raw.json')
 assert attempt['request_sha256']==request['sha256'];assert out['http_status']==200 and out['error'] is None and out['uncertain_execution'] is False
 st=datetime.fromisoformat(attempt['utc']).timestamp(); assert st>=last_end-.02
 last_end=st+out['wall_seconds'];assert last_end<=start+3000 and out['wall_seconds']<=900
 assert raw['done'] is True and raw['done_reason']=='stop' and raw['model']==pins['models'][0]['request_model']
 score=exact(raw['message']['content']);assert set(score)=={'score'} and type(score['score']) is Decimal and score['score']==want
 assert type(raw['eval_count']) is int and 0<=raw['eval_count']<=768
 assert raw['prompt_eval_count']+1664<=4096
 capture=load(R/f'backend-qwen-{i}.capture.json'); logpath=R/f'backend-qwen-{i}.log';log=logpath.read_text()
 assert capture['complete_interval'] and capture['api_call_completed'] and capture['execution_completeness_claim'] is False
 assert all(capture[k] is None for k in ['read_error','prefix_save_error','phase_error']) and not capture['overflow']
 assert capture['sha256']==sha(logpath) and capture['hash_scope']=='sampled_complete_interval'
 assert capture['captured_bytes']==capture['sampled_end_offset']-capture['start_offset']==logpath.stat().st_size==capture['sampled_interval_bytes']<=524288
 contexts=[tuple(map(int,x)) for x in re.findall(r'new prompt, n_ctx_slot = (\d+), n_keep = (\d+), task.n_tokens = (\d+)',log)]
 passes=log.count('msg="llama-server completion request"');trunc=re.findall(r'stop processing: n_tokens = \d+, truncated = (\d+)',log)
 assert passes==2==len(contexts)==len(trunc) and all(x=='0' for x in trunc)
 assert all(c==4096 and n+768<=c for c,keep,n in contexts);assert contexts[0][2]==raw['prompt_eval_count']
 assert not re.search('context shift|truncating|context full',log,re.I)
 for phase in ['before','after']:
  own=load(R/f'{phase}-inference-qwen-{i}.ownership.json')
  assert own['server_pid']==3399743 and own['size_vram']==0 and own['manifest_sha256']=='25b843619e944cd0ae6069f94ff4e5e26a16e109ccbc0a66a0f05979ed70098e'
  cmd=own['runner_command'];assert '-ngl 0 ' in cmd and '-t 4' in cmd and '--host 127.0.0.1' in cmd
  assert not re.search(r'--(?:spec|draft)',cmd)
 observed.append(dict(case=i,score=str(score['score']),aggregate_tokens=raw['eval_count'],wall_seconds=out['wall_seconds'],internal_passes=passes,contexts=[n for c,k,n in contexts]))
counts={k:len(list(R.glob(v))) for k,v in {'inferences':'inference-*.attempt.json','renders':'render-*.attempt.json','tokenizers':'tokens-*.attempt.json','controls':'control-*-load.attempt.json'}.items()}
counts['controls']+=len(list(R.glob('control-*-unload.attempt.json')))
assert counts==dict(inferences=3,renders=3,tokenizers=6,controls=3)
counts['metadata']=len(list(R.glob('*.attempt.json')))-15;assert counts['metadata']==24
for i,mode in [(1,'unload'),(2,'load'),(3,'unload')]:
 raw=load(R/f'control-{i}-{mode}.raw.json');assert raw['done_reason']==mode and raw['done'] is True and raw['response']=='' and not raw.get('thinking') and not raw.get('eval_count',0)
assert load(R/'control-placement-3.raw.json')['models']==[]
closed=load(R/'service-closed.json');assert closed['owned_pid']==3399743 and closed['owned_start_ticks']=='304499904' and closed['unloaded_models']==[] and closed['campaign_elapsed_seconds']<3000
assert closed['control3_raw_sha256']==sha(R/'control-placement-3.raw.json')
print(json.dumps(dict(observations=observed,counts=counts,render_pins_verified=len(gate['evidence_sha256']),result_pins_verified=len(pm['pins']),cleanup=closed)))
