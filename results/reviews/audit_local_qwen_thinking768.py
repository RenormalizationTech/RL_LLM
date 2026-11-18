"""Independent outcome audit of the three original CPU thinking768 observations."""
from decimal import Decimal
from pathlib import Path
import hashlib
import json
import statistics
import time

ROOT = Path('artifacts/local-judge/qwen-thinking-768-v1')

def unique(items):
    result = {}
    for key,value in items:
        if key in result:raise ValueError('duplicate key')
        result[key]=value
    return result

def parse(raw):
    return json.loads(raw,object_pairs_hook=unique,parse_int=Decimal,parse_float=Decimal,
                      parse_constant=lambda _: (_ for _ in ()).throw(ValueError('nonfinite')))

def main():
    protocol=Path('results/reviews/local_qwen_thinking768_protocol.json')
    p=json.loads(protocol.read_text());pins=json.loads((ROOT/'execution-pins.json').read_text())
    assert hashlib.sha256(protocol.read_bytes()).hexdigest()==pins['protocol_sha256']
    assert hashlib.sha256(Path('results/reviews/probe_local_qwen_thinking768.py').read_bytes()).hexdigest()==pins['runner_sha256']
    gate=json.loads((ROOT/'render-gate.json').read_text())
    for name,sha in gate['evidence_sha256'].items():assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==sha,name
    assert len(list(ROOT.glob('inference-*.attempt.json')))==3
    assert len(list(ROOT.glob('render-*.attempt.json')))==3
    assert len(list(ROOT.glob('tokens-*.attempt.json')))==6
    assert len(list(ROOT.glob('control-*-load.attempt.json')))+len(list(ROOT.glob('control-*-unload.attempt.json')))==3
    metadata_calls=len(list(ROOT.glob('*.attempt.json')))-15
    assert 0<=metadata_calls<=256
    observations=[]
    for case in p['cases']:
        i=case['index'];prefix=ROOT/f'inference-qwen-{i}'
        raw=prefix.with_suffix('.raw.json').read_bytes();out=json.loads(prefix.with_suffix('.outcome.json').read_text())
        response=parse(raw);expected=Decimal(str(case['private_expected_score']))
        score=None;error=None
        try:
            assert out['http_status']==200 and out['error'] is None and out['uncertain_execution'] is False
            assert response['model']==p['models_in_fixed_order'][0]['request_model']
            assert response['done'] is True and response['done_reason']=='stop'
            assert response['eval_count']<=768 and response['prompt_eval_count']+896<=4096
            content=response['message']['content'];assert len(content.encode())<=4096
            v=parse(content);assert type(v) is dict and set(v)=={'score'}
            score=v['score'];assert type(score) is Decimal and score.is_finite()
            assert score in tuple(map(Decimal,['0','.25','.5','.75','1']))
        except Exception as exc:
            error=f'{type(exc).__name__}: {exc}';score=None
        recorded=json.loads((ROOT/f'validated-qwen-{i}.json').read_text())
        assert recorded['status']==('scored' if score is not None else 'unavailable')
        assert recorded['score']==(float(score) if score is not None else None)
        observations.append({'case':i,'status':recorded['status'],'score':str(score) if score is not None else None,'expected':str(expected),'matches_expected':score==expected if score is not None else None,'validation_error':error,'wall_seconds':out['wall_seconds'],'output_tokens':int(response['eval_count']),'thinking_bytes':len(response['message'].get('thinking','').encode()),'raw_sha256':hashlib.sha256(raw).hexdigest()})
    assert json.loads((ROOT/'control-placement-3.raw.json').read_text())['models']==[]
    budget=json.loads((ROOT/'campaign-budget.json').read_text());elapsed=time.monotonic()-budget['start_monotonic']
    assert time.monotonic()<budget['deadline_monotonic']
    report={'schema_version':1,'audit_status':'passed','feasibility':'passed' if all(o['matches_expected'] is True for o in observations) else 'failed','observations':observations,'scored':sum(o['status']=='scored' for o in observations),'unavailable':sum(o['status']=='unavailable' for o in observations),'valid_score_mismatches':sum(o['matches_expected'] is False for o in observations),'mean_wall_seconds':statistics.mean(o['wall_seconds'] for o in observations),'campaign_elapsed_at_audit_seconds':elapsed,'calls':{'inference':3,'render':3,'tokenize':6,'controls':3,'metadata':metadata_calls},'GPU_calls':0,'training_judge_qualified':False,'limits':'Three known variants of one excluded software problem. A feasibility pass is not calibration, untouched acceptance, accuracy or training readiness. No replacements or thought salvage.','pins':{str(path):hashlib.sha256(path.read_bytes()).hexdigest() for path in [protocol,Path(__file__),ROOT/'execution-pins.json',ROOT/'render-gate.json',ROOT/'observations.json']}}
    with Path('results/reviews/local_qwen_thinking768_results.json').open('x') as f:json.dump(report,f,indent=2);f.write('\n')
    print(json.dumps(report),flush=True)
if __name__=='__main__':main()
