"""Stdlib-only v2 guard probes and exact inverse AST delta check; no launch."""
import ast,copy,hashlib,importlib.util,json
from pathlib import Path
p=Path('results/reviews/consume_s2d_actual_pm_v2.py')
assert hashlib.sha256(p.read_bytes()).hexdigest()=='56bce064201ac8df04d3f3e1b32a8d621b7225301b07d469645ba8e5639f4601'
spec=importlib.util.spec_from_file_location('s2d_science_consumer_v2',p);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
required=['invocation.json','joint.json','plan.json','execution.json','input.json','outcome.json','result.json','COMPLETE']
record=dict(schema_version=1,protocol='fixture-s2d-actual-child-v1',gate_ref={},output_identity={},artifact_refs={},source_sha256={},calls={},rlimits={},reuse_rejected=True,elapsed_ns=1,scope='software_fixture_only_no_training_or_GPU')
rows=[]
for version in [2,True,1.0,1]:
 record['schema_version']=version;files={name:b'{}'for name in required};files['result.json']=json.dumps(record).encode()
 try:m.validate(files,b'{}',{},b'{}',{})
 except ValueError as e:rows.append(dict(version=version,first_failure=str(e)))
assert [row['first_failure']for row in rows]==['result_protocol']*3+['gate_ref']
aliases=[({'calls':{'actual_solve':True}},{'calls':{'actual_solve':1}}),({'ref':{'bytes':True}},{'ref':{'bytes':1}}),({'slots':[{'position':False}]},{'slots':[{'position':0}]}),({'ticks':False},{'ticks':0}),({'limits':[1.0]},{'limits':[1]}),({'schema_version':True},{'schema_version':1})]
assert all(left==right and not m.same(left,right)for left,right in aliases)
positive={'x':[{'count':1,'flag':False,'none':None,'text':'ok'}]};assert m.same(positive,copy.deepcopy(positive))
old=ast.parse(Path('results/reviews/consume_s2d_actual_pm_v1.py').read_bytes());new=ast.parse(p.read_bytes())
new.body=[n for n in new.body if not(isinstance(n,ast.FunctionDef)and n.name=='same')]
class Undo(ast.NodeTransformer):
 count=0
 def visit_Call(self,node):
  node=self.generic_visit(node)
  if isinstance(node.func,ast.Name)and node.func.id=='same':
   assert len(node.args)==2 and not node.keywords
   self.count+=1;return ast.Compare(left=node.args[0],ops=[ast.Eq()],comparators=[node.args[1]])
  return node
undo=Undo();normalized=undo.visit(new);assert ast.dump(normalized,include_attributes=False)==ast.dump(old,include_attributes=False)
oldp=ast.parse(Path('results/reviews/run_s2d_actual_pm_v1.py').read_bytes());newp=ast.parse(Path('results/reviews/run_s2d_actual_pm_v2.py').read_bytes())
guard=ast.parse('type(gate["attempts"]) is int and gate["attempts"] == 1',mode='eval').body
class UndoParent(ast.NodeTransformer):
 changes=0
 def visit_Constant(self,node):
  if node.value=='results/reviews/consume_s2d_actual_pm_v2.py':self.changes+=1;return ast.Constant(value='results/reviews/consume_s2d_actual_pm_v1.py')
  return node
 def visit_BoolOp(self,node):
  if ast.dump(node,include_attributes=False)==ast.dump(guard,include_attributes=False):self.changes+=1;return copy.deepcopy(node.values[1])
  return self.generic_visit(node)
u=UndoParent();np=u.visit(newp);assert u.changes==2 and ast.dump(np,include_attributes=False)==ast.dump(oldp,include_attributes=False)
print(json.dumps({'prefix_controls':rows,'six_nested_aliases_rejected':True,'positive_deep_owned_record_equal':True,'consumer_reverse_normalized_AST_identical':True,'comparison_calls_reversed':undo.count,'parent_only_two_declared_AST_changes':True,'actual_launches_or_product_semantic_calls':0},sort_keys=True,indent=2))
