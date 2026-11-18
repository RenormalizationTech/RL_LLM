"""Static v3 delta/pin closure; does not import product code."""
import ast,copy,json,hashlib,datetime
from pathlib import Path
H=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
p=Path('artifacts/judge-fixtures/s2d/implementation-v3/source-review-v3.json');snap=json.loads(p.read_bytes())
for k,pin in snap['new_source_and_test_sha256'].items():assert H(k)==pin
for k,pin in snap['evidence_sha256'].items():assert H(k)==pin
v2=Path('artifacts/judge-fixtures/s2d/implementation-v3/source-before-p3/src/cmt_rl/fixture_adapter.py');v3=Path('artifacts/judge-fixtures/s2d/implementation-v3/source-review-v3/src/cmt_rl/fixture_adapter.py')
a=ast.parse(v2.read_bytes());b=ast.parse(v3.read_bytes())
old_expression=ast.parse('len(str(abs(reference.bytes))) <= 78',mode='eval').body
new_expression=ast.parse('-(10**78) < reference.bytes < 10**78',mode='eval').body
class Back(ast.NodeTransformer):
 count=0
 def visit_Compare(self,node):
  if ast.dump(node,include_attributes=False)==ast.dump(new_expression,include_attributes=False):self.count+=1;return copy.deepcopy(old_expression)
  return self.generic_visit(node)
x=Back();normalized=x.visit(copy.deepcopy(b));assert x.count==1 and ast.dump(a,include_attributes=False)==ast.dump(normalized,include_attributes=False)
v2snap=json.loads(Path('artifacts/judge-fixtures/s2d/implementation-v2/source-review-v2.json').read_bytes()); pins=v2snap['all68_source_sha256'];unchanged67={}
for name,pin in pins.items():
 if name=='src/cmt_rl/fixture_adapter.py':continue
 installed=Path('.venv-judge-fixture-s2d-core-v2/lib/python3.13/site-packages')/name.removeprefix('src/');assert H(name)==H(installed)==pin;unchanged67[name]=pin
assert len(unchanged67)==67
probes=Path('artifacts/judge-fixtures/s2d/science-source-audit-v3/probes.json');p3=Path('artifacts/judge-fixtures/s2d/science-source-audit-v3/p3-targeted.json')
history=Path('artifacts/judge-fixtures/s2d/science-source-audit-v3/AST-harness-history.json');assert not history.exists();history.write_text(json.dumps({'scope':'reviewer harness only, no product failure','first_check':'AST unparse text expected -(10 ** 78), actual Python normalizes unary power expression to -10 ** 78. Exact string matching produced zero matches and assertion failure.','correction':'Compare AST structures of parsed expressions instead of unparse formatting; exactly one comparison node differs, reverse-normalized module AST equal.','behavioral_probes_unaffected':True},sort_keys=True,indent=2)+'\n')
d={'schema_version':1,'decision':'clear_exact_S2d_v3_source_correction_only','blockers':[],'created_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'reviewed_snapshot':{'path':str(p),'sha256':H(p)},'reviewed_source_and_tests_sha256':snap['new_source_and_test_sha256'],'delta_AST_check':'Exactly1 compare expression replaced; reverse-normalized full module AST equals frozen before-P3 source. Contracts unchanged.','pin_evidence':'All declared v3 evidence hashes and current4source/tests match. Remaining67 installed/source modules identical to v2 frozen pins; baseline66 unchanged. V2installed adapter NOT treated as v3.','mock_source_origin':'Explicit importlib load from frozen v3/source-review-v3/src/cmt_rl/fixture_adapter.py with SHA8910210bef1f00a2d7be11d78103e865c9b482ddea86b56be5513b529acde8bb; dependency imports from hash-verified unchanged67 in v2env. No V3 installed/wheel acceptance implied.','resolved':{'P3':'Combined foreign checker input +10**5000 byte count now input_integrity_error/invalid_proof, checker=null, no selection. Seven numeric diagnostic boundary controls retained/null exactly; no huge integer string conversion.','P1_P2':'Eight routing controls preserve wrong-ref/count+aggregate integrity, invalid solver observation null, malformed checker observation null, valid integrity checker observation admitted, ordinary resource overcap unavailable.'},'probe_refs':{str(q):H(q)for q in [Path('results/reviews/audit_s2d_source_science_v3.py'),Path('results/reviews/audit_s2d_p3_diagnostic_science_v3.py'),Path(__file__),probes,p3,history]},'probe_scope':'Private injected registry state and seven mocked authority positions, solver/checker fully mocked. No fixture rebuild/live authority mint/certification/actual semantic solve/check/formatworkers/SQL/native/model/GPU/provider calls.','verification_evidence':snap['verification'],'history':'V1/V2 sources/snapshots/wheels/env/logs and failed P3 evidence remain historical. No normative v4/schema/math/quotas/golden changes.','remaining':'Packaging/wheel/installed provenance and final handoff separate pending; actual semantic integration requires exact reviewed child/parent/consumer sources and separate execution grant.'}
out=Path('results/reviews/judge_fixture_s2d_science_source_closure_v3.json');assert not out.exists();out.write_text(json.dumps(d,sort_keys=True,indent=2)+'\n');print(out,H(out))
