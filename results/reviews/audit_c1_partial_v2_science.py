"""Recheck only frozen partial C1v2 boundaries; current worker files are not imported."""
from pathlib import Path
import hashlib,importlib.util,json,os,signal,sys,tempfile,time
ROOT=Path(__file__).resolve().parents[2]
def load(name,p):
    spec=importlib.util.spec_from_file_location(name,p);module=importlib.util.module_from_spec(spec);sys.modules[name]=module;spec.loader.exec_module(module);return module
def S(b):return hashlib.sha256(b).hexdigest()
def running(pid):
    try:return Path(f'/proc/{pid}/stat').read_text().rsplit(')',1)[1].split()[0]not in('Z','X')
    except FileNotFoundError:return False

def main():
    receipt=json.loads((ROOT/'results/reviews/t9_cpu_c1_partial_source_v2.json').read_bytes());snapshot=ROOT/receipt['snapshot']
    for name,h in receipt['source_sha256'].items():assert S((snapshot/Path(name).name).read_bytes())==h,name
    token=load('c1_partial_snapshot_v2_metadata',snapshot/'c1_trainer_probe.py');supervisor=load('c1_partial_snapshot_v2_supervisor',snapshot/'run_c1_trainer_probe.py')
    class Changes(list):
        calls=0
        def __iter__(self):self.calls+=1;return iter([39,1]if self.calls==1 else[-1,1])
    try:token.observe_completion(Changes([39,1]))
    except token.MetadataError as exc:assert str(exc)=='completion_container'
    else:raise AssertionError('subclass not rejected')
    rows=json.loads((ROOT/'results/reviews/t9_cpu_c1_token_reference.json').read_bytes())['vectors']
    for v in rows:
        try:out=token.observe_completion(v['rectangular_row'])
        except token.MetadataError as e:assert not v['expected_accept']and str(e)==v['expected_reason']
        else:
            assert v['expected_accept']and out.effective_ids==tuple(v['effective_ids'])and out.completion_mask==tuple(v['completion_mask'])and out.raw==v['raw_ascii'].encode()
    results={'token_subclass':'rejected','original_token_vectors':14}
    for symlink in(False,True):
        key='symlink_exception_descendant'if symlink else'normal_exit_descendant'
        with tempfile.TemporaryDirectory(prefix='c1-partial-v2-review-')as tmp:
            root=Path(tmp);out=root/'attempt';meta_path=root/'owned-child.json';target=root/'target';target.write_text('own temp target')
            child='import os,time;os.close(1);os.close(2);time.sleep(30)'
            script=("import subprocess,sys,os,json;from pathlib import Path;"+f"p=subprocess.Popen([sys.executable,'-I','-B','-c',{child!r}],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL);Path({str(meta_path)!r}).write_text(json.dumps(dict(pid=p.pid,pgid=os.getpgrp(),sid=os.getsid(0),leader=os.getpid())));"+(f"Path({str(out/'alias')!r}).symlink_to({str(target)!r});"if symlink else'')+'os._exit(0)')
            try:
                result=supervisor.supervise([sys.executable,'-I','-B','-c',script],out,supervisor.Limits(wall_seconds=2));assert result['status']=='failed_original_preserved'and result['child_reaped']
                assert result['reason'] in (('supervision_integrity_error','owned_descendants_after_leader')if symlink else('owned_descendants_after_leader',)),result
                if symlink:assert 'artifact_file_type'in result['diagnostic']
                meta=json.loads(meta_path.read_bytes());until=time.monotonic()+2
                while running(meta['pid'])and time.monotonic()<until:time.sleep(.01)
                assert not running(meta['pid']);results[key]=dict(result=result,owned_descendant_not_running=True,descendant_reaping_claim=False)
            finally:
                if meta_path.exists():
                    meta=json.loads(meta_path.read_bytes())
                    if running(meta['pid']):
                        assert os.getpgid(meta['pid'])==meta['pgid']==meta['leader']and os.getsid(meta['pid'])==meta['sid']==meta['leader']and meta['pgid']!=os.getpgrp();os.killpg(meta['pgid'],signal.SIGKILL)
    with tempfile.TemporaryDirectory(prefix='c1-root-v2-review-')as tmp:
        out=Path(tmp)/'attempt';moved=Path(tmp)/'moved-owned'
        script='import os;from pathlib import Path;'+f"os.rename({str(out)!r},{str(moved)!r});Path({str(out)!r}).mkdir();Path({str(out/'replacement')!r}).write_text('different inode')"
        result=supervisor.supervise([sys.executable,'-I','-B','-c',script],out,supervisor.Limits(wall_seconds=2))
        assert result['status']=='failed_original_preserved'and result['reason']=='supervision_integrity_error'and 'output_identity_changed'in result['diagnostic']
        assert sorted(p.name for p in out.iterdir())==['replacement']and(moved/'attempt.reserved').read_bytes()==b'one-original\n'
        results['output_replacement']=dict(result=result,replacement_root_not_appended_to=True,original_reservation_retained=True)
    assert not any(m in sys.modules for m in('torch','numpy','transformers','trl','peft','cmt_rl'))
    return dict(status='all_three_original_fix_checks_passed',snapshot=str(snapshot.relative_to(ROOT)),results=results,model_or_native_imports=False,current_worker_source_imported=False)
if __name__=='__main__':
    result=main();p=ROOT/'artifacts/t9-cpu-recovery/c1-partial-science-v2-reproductions.json';assert not p.exists();p.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
