"""Only three partial-C1 boundary reproductions; harmless stdlib children, no native imports."""
from pathlib import Path
from dataclasses import asdict
import hashlib,json,os,signal,sys,tempfile,time
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from tools.t9_cpu_recovery.c1_trainer_probe import observe_completion
from tools.t9_cpu_recovery.run_c1_trainer_probe import supervise,Limits

def S(b):return hashlib.sha256(b).hexdigest()
def running(pid):
    try:return Path(f'/proc/{pid}/stat').read_text().rsplit(')',1)[1].split()[0]not in('Z','X')
    except FileNotFoundError:return False

def cleanup(meta):
    if not running(meta['pid']):return {'already_not_running':True}
    assert os.getpgid(meta['pid'])==meta['pgid']==meta['leader']
    assert os.getsid(meta['pid'])==meta['sid']==meta['leader'] and meta['pgid']!=os.getpgrp()
    os.killpg(meta['pgid'],signal.SIGKILL)
    until=time.monotonic()+2
    while running(meta['pid'])and time.monotonic()<until:time.sleep(.01)
    assert not running(meta['pid'])
    return {'owned_group_SIGKILL':True,'descendant_not_running':True,'descendant_reap_claim':False}

def main():
    class ChangesOnRead(list):
        calls=0
        def __iter__(self):
            self.calls+=1
            return iter([39,1]if self.calls==1 else [-1,1])
    bad=observe_completion(ChangesOnRead([39,1]));assert bad.effective_ids==(-1,1)
    results={'token_subclass':{'accepted_effective_ids':list(bad.effective_ids),'raw_hex':bad.raw.hex(),'violation':'negative ID accepted after validation/copy mismatch'}}
    for symlink in (False,True):
        with tempfile.TemporaryDirectory(prefix='c1-partial-review-')as tmp:
            root=Path(tmp);out=root/'attempt';meta_path=root/'owned-child.json';target=root/'target';target.write_text('safe own temp target')
            child="import os,time;os.close(1);os.close(2);time.sleep(30)"
            script=("import subprocess,sys,os,json;from pathlib import Path;"
                    f"p=subprocess.Popen([sys.executable,'-I','-B','-c',{child!r}],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL);"
                    f"Path({str(meta_path)!r}).write_text(json.dumps(dict(pid=p.pid,pgid=os.getpgrp(),sid=os.getsid(0),leader=os.getpid())));"
                    +(f"Path({str(out/'alias')!r}).symlink_to({str(target)!r});"if symlink else '')+"os._exit(0)")
            result=None;error=None
            try:
                try:result=supervise([sys.executable,'-I','-B','-c',script],out,Limits(wall_seconds=2))
                except Exception as e:error={'type':type(e).__name__,'message':str(e)}
                meta=json.loads(meta_path.read_bytes());alive=running(meta['pid'])
                assert alive
                if symlink:assert error=={'type':'ValueError','message':'artifact_file_type'}
                else:assert result['status']=='passed'and result['child_reaped']
                results['symlink_exception_descendant'if symlink else'normal_exit_descendant']={'supervisor_result':result,'exception':error,'owned_descendant_running_after_return':alive,'ownership':meta}
            finally:
                if meta_path.exists():
                    meta=json.loads(meta_path.read_bytes());c=cleanup(meta)
                    if 'symlink_exception_descendant'if symlink else'normal_exit_descendant' in results:
                        results['symlink_exception_descendant'if symlink else'normal_exit_descendant']['probe_cleanup']=c
    with tempfile.TemporaryDirectory(prefix='c1-root-review-')as tmp:
        out=Path(tmp)/'attempt';moved=Path(tmp)/'moved-owned'
        script=("import os;from pathlib import Path;"+f"os.rename({str(out)!r},{str(moved)!r});Path({str(out)!r}).mkdir();Path({str(out/'replacement')!r}).write_text('different inode')")
        result=supervise([sys.executable,'-I','-B','-c',script],out,Limits(wall_seconds=2))
        assert result['status']=='passed'and not(out/'attempt.reserved').exists()and(moved/'attempt.reserved').exists()
        results['output_replacement']={'supervisor_result':result,'returned_output_has_original_reservation':False,'moved_output_has_original_reservation':True,'different_root_inodes':out.stat().st_ino!=moved.stat().st_ino}
    assert not any(k in sys.modules for k in ('torch','numpy','transformers','trl','peft','cmt_rl'))
    return dict(status='three_findings_reproduced',cases=results,native_imports=False,owned_descendants_stopped=True)
if __name__=='__main__':
    result=main();p=ROOT/'artifacts/t9-cpu-recovery/c1-partial-science-v1-reproductions.json';assert not p.exists();p.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
