"""Harmless stdlib layout controls and inverse AST proof. No launcher invocation."""
import ast,copy,importlib.util,json,tempfile
from pathlib import Path

def load(path,name):
 s=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
h=load(Path('results/reviews/s2d_outer_mechanism_pm_v1.py'),'s2d_science_h')
m=load(Path('results/reviews/capture_s2d_actual_outer_pm_v3.py'),'s2d_science_outer_v3')
rows=[]
for fault in ['normal','empty_blobs','empty_root_dirs240','blob_subdir','audit_empty_dir']:
 with tempfile.TemporaryDirectory(prefix='s2d-science-layout-',dir='/tmp')as tmp:
  p=Path(tmp);output=h.Owned(p/'output',create=True);audit=h.Owned(p/'audit',create=True)
  try:
   for name in ['invocation.json','joint.json','plan.json','execution.json','input.json','outcome.json','result.json','COMPLETE']:(p/'output'/name).write_bytes(b'x')
   (p/'output'/'blobs').mkdir()
   if fault!='empty_blobs':(p/'output'/'blobs'/'blob.bin').write_bytes(b'x')
   for i in range(7):(p/'audit'/str(i)).write_bytes(b'x')
   if fault=='empty_root_dirs240':
    for i in range(240):(p/'output'/f'extra{i}').mkdir()
   if fault=='blob_subdir':(p/'output'/'blobs'/'extra').mkdir()
   if fault=='audit_empty_dir':(p/'audit'/'extra').mkdir()
   of=output.snapshot(contents=True);af=audit.snapshot(contents=True)
   try:count=m.closed_layout(h,output,audit,of,af)
   except ValueError as e:
    assert fault not in ('normal','empty_blobs');rows.append(dict(case=fault,rejected=True,reason=str(e)))
   else:
    assert fault in('normal','empty_blobs');assert count==len(list((p/'output').rglob('*')))+len(list((p/'audit').rglob('*')))+1;rows.append(dict(case=fault,entries=count,accepted=True))
  finally:output.close();audit.close()
a=ast.parse(Path('results/reviews/capture_s2d_actual_outer_pm_v2.py').read_bytes());b=ast.parse(Path('results/reviews/capture_s2d_actual_outer_pm_v3.py').read_bytes());b.body=[n for n in b.body if not(isinstance(n,ast.FunctionDef)and n.name=='closed_layout')]
original=next(n for n in ast.walk(a)if isinstance(n,ast.Expr)and isinstance(n.value,ast.Call)and len(n.value.args)>1 and isinstance(n.value.args[1],ast.Constant)and n.value.args[1].value=='combined_final_tree_entries')
class Undo(ast.NodeTransformer):
 count=0
 def visit_Expr(self,node):
  if isinstance(node.value,ast.Call)and isinstance(node.value.func,ast.Name)and node.value.func.id=='closed_layout':self.count+=1;return copy.deepcopy(original)
  return self.generic_visit(node)
u=Undo();normalized=u.visit(b);assert u.count==1 and ast.dump(normalized,include_attributes=False)==ast.dump(a,include_attributes=False)
print(json.dumps({'controls':rows,'outer_inverse_AST_exact':True,'actual_launches':0,'product_imports_calls':0},sort_keys=True,indent=2))
