"""Harmless nofollow directory controls only; no integration launcher calls."""
import importlib.util
import json
import tempfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]

def load(leaf,name):
    spec=importlib.util.spec_from_file_location(name,ROOT/'results/reviews'/leaf)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module

def main():
    h=load('s2d_outer_mechanism_pm_v1.py','owned_helper');m=load('capture_s2d_actual_outer_pm_v3.py','layout_only')
    results=[]
    for name,location,number in [('normal',None,0),('empty_blobs',None,0),('240_extra_empty_dirs','root',240),('extra_blob_dir','blobs',1),('extra_audit_dir','audit',1)]:
        with tempfile.TemporaryDirectory(prefix='s2d-closed-layout-') as path:
            base=Path(path);output=h.Owned(base/'out',create=True);audit=h.Owned(base/'audit',create=True)
            try:
                for file in ('invocation.json','joint.json','plan.json','execution.json','input.json','outcome.json','result.json','COMPLETE'):(base/'out'/file).write_bytes(b'x')
                (base/'out'/'blobs').mkdir()
                if name!='empty_blobs':(base/'out'/'blobs'/'a.bin').write_bytes(b'x')
                for i in range(7):(base/'audit'/str(i)).write_bytes(b'x')
                target={'root':base/'out','blobs':base/'out'/'blobs','audit':base/'audit'}.get(location)
                if target is not None:
                    for i in range(number):(target/('extra'+str(i))).mkdir()
                out_files=output.snapshot(contents=True);audit_files=audit.snapshot(contents=True)
                try:entries=m.closed_layout(h,output,audit,out_files,audit_files)
                except ValueError as exc:
                    assert location is not None
                    results.append({'control':name,'rejected':True,'reason':str(exc)})
                else:
                    assert location is None
                    results.append({'control':name,'accepted':True,'entries':entries})
            finally:output.close();audit.close()
    report={'status':'passed_2_normal_3_empty_directory_controls','controls':results,'actual_launches':0,'product_imports':0}
    p=ROOT/'results/reviews/judge_fixture_s2d_closed_layout_PM_controls_v3.json'
    with p.open('x') as f:json.dump(report,f,indent=2);f.write('\n')
    print(json.dumps(report))
if __name__=='__main__':main()
