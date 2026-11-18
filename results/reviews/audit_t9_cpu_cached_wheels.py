import hashlib,json,zipfile
from pathlib import Path
from urllib.parse import unquote
req=Path('results/reviews/cpu_probe_wheels.txt'); wanted={}
for line in req.read_text().splitlines():
 if line and not line.startswith('#'):
  u,s=line.split();name=unquote(u.rsplit('/',1)[1]);wanted[name]=dict(url=u,sha256=s.split(':',1)[1],paths=[])
cache=Path('/home/angkunwu/.cache/pip');candidates={}
for p in cache.rglob('*'):
 if not p.is_file() or not(p.name.endswith('.body') or p.name.endswith('.whl')):continue
 try:
  with p.open('rb') as f:
   if f.read(4)!=b'PK\x03\x04':continue
  with zipfile.ZipFile(p) as z:
   metadata=[n for n in z.namelist() if n.endswith('.dist-info/WHEEL')]
   if len(metadata)!=1:continue
   dist=metadata[0].split('/')[0].removesuffix('.dist-info')
  for name in wanted:
   if name.startswith(dist+'-'):candidates.setdefault(name,[]).append(p)
 except (OSError,zipfile.BadZipFile):continue
for name,item in wanted.items():
 for p in candidates.get(name,[]):
  with p.open('rb') as f:actual=hashlib.file_digest(f,'sha256').hexdigest()
  if actual==item['sha256']:item['paths'].append(dict(path=str(p),bytes=p.stat().st_size,sha256=actual))
missing=[n for n,x in wanted.items() if not x['paths']]
report=dict(schema_version=1,status='passed' if not missing else 'incomplete',requirements_sha256=hashlib.sha256(req.read_bytes()).hexdigest(),expected_count=len(wanted),verified_count=len(wanted)-len(missing),missing=missing,wheels=wanted,scope='Read-only wheel ZIP metadata and full file SHA256; no installs/network/model/tensor loading. Filename/platform compatibility remains install preflight in new env.')
with Path('results/reviews/t9_cpu_cached_wheel_audit.json').open('x') as f:json.dump(report,f,indent=2);f.write('\n')
print(json.dumps({k:report[k] for k in ['status','expected_count','verified_count','missing']}))
