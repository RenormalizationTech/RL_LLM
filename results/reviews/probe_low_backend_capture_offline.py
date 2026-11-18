"""Pure offline failure-evidence checks; no HTTP/model/process-placement calls."""
import importlib.util
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

SOURCE=Path('results/reviews/probe_local_qwen_low768.py')

def main():
    spec=importlib.util.spec_from_file_location('low_capture_offline_target',SOURCE)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    outcomes=[]
    for kind in ('http_failure','placement_failure','overflow','log_disappears','partial_read','prefix_save_failure'):
        with TemporaryDirectory() as temp:
            root=Path(temp);log=root/'server.log';log.write_bytes(b'header')
            module.ROOT=root;module.LOG=log
            saved_call=module.h.call;saved_save=module.h.save;saved_placement=module.placement
            def call(*args,**kwargs):
                if kind=='log_disappears':log.unlink()
                else:
                    content=b'Z'*524289 if kind=='overflow' else (b'X'*8192 if kind=='partial_read' else b'http-evidence')
                    with log.open('ab') as f:f.write(content)
                if kind in ('http_failure','prefix_save_failure'):raise RuntimeError('original-http-error')
                return {'eval_count':6}
            def placement(*args,**kwargs):
                if kind=='placement_failure':
                    with log.open('ab') as f:f.write(b'placement-evidence')
                    raise ValueError('original-placement-error')
            class BrokenRead:
                def __init__(self,f):self.f=f;self.first=True
                def __enter__(self):return self
                def __exit__(self,*args):self.f.close()
                def seek(self,*args):return self.f.seek(*args)
                def read(self,n):
                    if not self.first:raise OSError('injected-read-failure')
                    self.first=False;return self.f.read(n)
            class ReadProxy:
                def stat(self):return log.stat()
                def open(self,*args):return BrokenRead(log.open(*args))
            def save(path,raw):
                if kind=='prefix_save_failure' and path.suffix=='.log':raise OSError('injected-prefix-save-failure')
                return saved_save(path,raw)
            module.h.call=call;module.placement=placement;module.h.save=save
            if kind=='partial_read':module.LOG=ReadProxy()
            caught=None
            try:
                module.captured_observation('test',1,{}, {})
            except Exception as exc:caught=exc
            finally:module.h.call=saved_call;module.placement=saved_placement;module.h.save=saved_save
            assert caught is not None,kind
            note=json.loads((root/'backend-test-1.capture.json').read_text())
            stored=root/'backend-test-1.log'
            if kind=='prefix_save_failure':
                assert not stored.exists() and note['prefix_save_error'] and not note['complete_interval']
            else:
                raw=stored.read_bytes();assert len(raw)<=524288 and hashlib.sha256(raw).hexdigest()==note['sha256']
            assert note['execution_completeness_claim'] is False
            if kind in ('http_failure','prefix_save_failure'):
                assert type(caught) is RuntimeError and str(caught)=='original-http-error'
                assert not note['api_call_completed'] and note['phase']=='http' and note['phase_error']['type']=='RuntimeError'
            elif kind=='placement_failure':
                assert type(caught) is ValueError and str(caught)=='original-placement-error'
                assert note['api_call_completed'] and note['phase']=='post_call_placement'
            else:
                assert type(caught) is RuntimeError and str(caught)=='Incomplete backend evidence; halt without retry'
                assert note['phase_error'] is None and not note['complete_interval']
            if kind=='overflow':assert note['overflow'] and note['sampled_interval_bytes']==524289 and note['captured_bytes']==524288 and note['hash_scope']=='sampled_prefix'
            if kind=='partial_read':assert note['read_error'] and note['captured_bytes']==4096 and note['hash_scope']=='sampled_prefix'
            if kind=='log_disappears':assert note['read_error'] and note['sampled_interval_bytes'] is None and note['captured_bytes']==0 and note['hash_scope']=='empty_or_unknown'
            outcomes.append({'case':kind,'status':'passed','raised_type':type(caught).__name__,'capture':note})
    report={'status':'passed','source_sha256':hashlib.sha256(SOURCE.read_bytes()).hexdigest(),'audit_source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'cases':outcomes,'actual_HTTP_model_or_placement_calls':0}
    with Path('results/reviews/local_qwen_low768_failure_capture_smoke.json').open('x') as f:json.dump(report,f,indent=2);f.write('\n')
    print(json.dumps({'status':'passed','cases':len(outcomes),'model_or_HTTP_calls':0}),flush=True)
if __name__=='__main__':main()
