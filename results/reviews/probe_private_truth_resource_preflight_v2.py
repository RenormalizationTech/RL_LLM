"""One-shot fixed six-case resource preflight; software anchors only, no retry."""
from pathlib import Path
import hashlib,json,os,resource,subprocess,sys,time
from datetime import datetime,timezone

def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(path,value):
 with path.open('x') as stream:json.dump(value,stream,indent=2);stream.write('\n')
def limits():
 resource.setrlimit(resource.RLIMIT_CPU,(2,2));resource.setrlimit(resource.RLIMIT_AS,(512*1024**2,512*1024**2));resource.setrlimit(resource.RLIMIT_CORE,(0,0));resource.setrlimit(resource.RLIMIT_FSIZE,(1024**2,1024**2))
def main():
 root=Path('artifacts/t6b/software-wheel-reviewed');evidence=Path('results/reviews/private_truth_resource_preflight_evidence_v2');evidence.mkdir(exist_ok=False)
 approval=Path('results/reviews/private_truth_resource_preflight_approval.json');worker=Path('results/reviews/probe_private_truth_resource_preflight_worker_v2.py').resolve();python=Path('.venv-t8a2-g3-core/bin/python').resolve();environment=Path('.venv-t8a2-g3-core/bin/python').absolute()
 manifest=json.loads((root/'content_manifest.json').read_bytes());assert manifest['purpose']=='software_validation';content=hashlib.sha256((root/'content_manifest.json').read_bytes()).hexdigest();assert content=='04a08d2050c04cf787df51a0a2d437efe2ae92a4de0c99489d07a412deb0f69b'
 names=['public_ml_model_selection.jsonl','private_ml_model_selection.jsonl'];mh={x['path']:x['sha256'] for x in manifest['files']}
 for name in names:assert digest(root/name)==mh[name]
 public=[json.loads(x) for x in (root/names[0]).read_text().splitlines()];private=[json.loads(x) for x in (root/names[1]).read_text().splitlines()];assert len(public)==len(private)==6
 byid={x['assignment']['example_id']:x for x in private}
 env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES='-1',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1',VECLIB_MAXIMUM_THREADS='1',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
 installed=Path('.venv-t8a2-g3-core/lib/python3.13/site-packages');handoff=json.loads(Path('artifacts/t8a2/g3/handoff.json').read_bytes())
 for name,h in handoff['all_packaged_source_sha256'].items():assert digest(name)==digest(installed/name.removeprefix('src/'))==h
 requests=[]
 for row in public:
  p=byid[row['example_id']];assert row['problem']['problem_id']==row['example_id']
  requests.append({'example_id':row['example_id'],'family':p['assignment']['family'],'problem':row['problem'],'reference':p['reference']})
 files=[approval,Path(__file__),worker,root/'content_manifest.json',root/'COMPLETE.json',*[root/n for n in names],Path('artifacts/t8a2/g3/handoff.json'),Path('artifacts/t8a2/g3/core-freeze.txt'),Path('requirements/core.lock'),python]
 pins={str(p):digest(p) for p in files}
 for i,request in enumerate(requests):save(evidence/f'case-{i+1}.input.json',request)
 save(evidence/'prespecified_run.json',{'utc':datetime.now(timezone.utc).isoformat(),'case_order':[x['example_id'] for x in requests],'input_hashes':{f'case-{i+1}.input.json':digest(evidence/f'case-{i+1}.input.json') for i in range(6)},'pins':pins,'command':[str(environment),'-B','-I',str(worker)],'limits':{'cpu_seconds':2,'wall_seconds':3,'address_bytes':512*1024**2,'threads':1},'installed_source_pins':handoff['all_packaged_source_sha256'],'retries':0})
 results=[]
 for i,request in enumerate(requests):
  prefix=evidence/f'case-{i+1}';raw=(evidence/f'case-{i+1}.input.json').read_bytes();assert len(raw)<=65536
  before=resource.getrusage(resource.RUSAGE_CHILDREN);start=time.monotonic();timed_out=False
  with prefix.with_suffix('.stdout').open('xb') as stdout,prefix.with_suffix('.stderr').open('xb') as stderr:
   process=subprocess.Popen([str(environment),'-B','-I',str(worker)],stdin=subprocess.PIPE,stdout=stdout,stderr=stderr,env=env,preexec_fn=limits,start_new_session=True)
   try:process.communicate(input=raw,timeout=max(.001,3-(time.monotonic()-start)))
   except subprocess.TimeoutExpired:
    timed_out=True;process.kill();process.communicate()
  wall=time.monotonic()-start;after=resource.getrusage(resource.RUSAGE_CHILDREN);cpu=(after.ru_utime+after.ru_stime)-(before.ru_utime+before.ru_stime)
  out=prefix.with_suffix('.stdout').read_bytes();err=prefix.with_suffix('.stderr').read_bytes();record={'case_index':i+1,'example_id':request['example_id'],'family':request['family'],'input_sha256':hashlib.sha256(raw).hexdigest(),'pid':process.pid,'exit_code':process.returncode,'wall_timeout':timed_out,'parent_measured_fresh_process_wall_seconds':wall,'parent_measured_fresh_process_cpu_seconds':cpu,'stdout_bytes':len(out),'stdout_sha256':hashlib.sha256(out).hexdigest(),'stderr_bytes':len(err),'stderr_sha256':hashlib.sha256(err).hexdigest(),'stdout_file':str(prefix.with_suffix('.stdout')),'stderr_file':str(prefix.with_suffix('.stderr'))}
  try:
   assert process.returncode==0 and not timed_out
   result=json.loads(out);assert result['pid']==process.pid;record['result']=result
   record['full_certificate_within4092']=result['certificate_bytes']<=4092;record['four_byte_framed_within4092']=result['four_byte_framed_certificate_bytes']<=4092
   source='src/'+str(Path(result['oracle_path']).relative_to(installed.resolve()));assert result['oracle_sha256']==handoff['all_packaged_source_sha256'][source]
   assert result['accepted'] is True and not result['cuda_or_training_imports'];assert result['limits']['cpu']==[2,2] and result['limits']['address']==[512*1024**2]*2
   certificate=result['certificate_json'].encode();assert len(certificate)==result['certificate_bytes'] and hashlib.sha256(certificate).hexdigest()==result['certificate_sha256']
   assert json.loads(certificate)==byid[request['example_id']]['oracle']
   record['certificate_matches_preexisting_stored_oracle']=True;record['status']='passed' if record['four_byte_framed_within4092'] else 'certificate_oversize'
  except Exception as exc:record['status']='failed';record['failure']=f'{type(exc).__name__}: {exc}'
  save(prefix.with_suffix('.outcome.json'),record);results.append(record)
 report={'schema_version':1,'scope':'Existing accepted oracle resource/certificate-size preflight only; no S1 certifier/authority/transforms or production data.','decision':'all_six_existing_anchors_passed_fixed_resource_and_full_certificate_bounds' if all(x['status']=='passed' for x in results) else 'failures_retained_fixed_limits_no_retry','content_sha256':content,'limits':{'fresh_process_each_case':True,'CPU_seconds':2,'wall_seconds':3,'address_bytes':512*1024**2,'one_thread_environment':True,'CUDA_VISIBLE_DEVICES':'-1','retries':0,'relaxations':0},'cases':results,'pins':pins,'runtime':{'interpreter_executable':str(environment),'resolved_binary':str(python),'core_environment_freeze':Path('artifacts/t8a2/g3/core-freeze.txt').read_text(),'oracle_source_and_installed_pins':handoff['all_packaged_source_sha256']},'limitations':['Exactly2P1,2SW,2normal-order existing software references, not HP or full admitted coefficient/domain coverage.','Parent elapsed includes fresh interpreter/import/compute/serialization/shutdown; child phase measures imports/compute after initial time import; total CPU measured from waited child usage.','Certificate JSON and four-byte frame sizes measured without truncating or admitting a new S1 IPC summary/authority. A future request/nonce/method/source wrapper may add bytes and must have its own checked bound.','No accepted source/environment modified or test/data generator/model/GPU/API run. No silent retry or limit relaxation; every case output retained.'], 'activity':{'production_rows':False,'new_physics_groups':0,'model_HTTP_GPU':False,'accepted_source_edits':False}}
 save(Path('results/reviews/private_truth_resource_preflight.json'),report)
 print(json.dumps({'decision':report['decision'],'cases':[{'case':x['case_index'],'family':x['family'],'status':x['status'],'wall':x['parent_measured_fresh_process_wall_seconds'],'cpu':x['parent_measured_fresh_process_cpu_seconds'],'certificate_bytes':x.get('result',{}).get('certificate_bytes'),'failure':x.get('failure')} for x in results]}))
if __name__=='__main__':main()
