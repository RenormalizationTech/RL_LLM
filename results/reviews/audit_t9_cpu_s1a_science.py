import hashlib,json,struct
from dataclasses import replace
from pathlib import Path
from tools.t9_cpu_recovery.leaf_contracts import TensorExpectation,FrozenTensorLayout
from tools.t9_cpu_recovery.safetensors_bytes import validate_safetensors_bytes
from tools.t9_cpu_recovery.contracts import ContractError
H=lambda b:hashlib.sha256(b).hexdigest()
ref=json.loads(Path('results/reviews/t9_cpu_tensor_reference.json').read_bytes())
outputs={};results=[]
def layout(row):
 r=dict(row);r['tensors']=tuple(TensorExpectation(**dict(t,shape=tuple(t['shape']),zero_ranges=tuple(tuple(x) for x in t['zero_ranges']))) for t in r['tensors']);r['equal_pairs']=tuple(tuple(x) for x in r['equal_pairs']);return FrozenTensorLayout(**r)
for v in ref['vectors']:
 raw=Path(v['path']).read_bytes();expected={'bytes':v['bytes'],'sha256':v['sha256']}
 try:out=validate_safetensors_bytes(raw,expected,layout(v['expected_layout']))
 except ContractError:
  assert v['expected_accept'] is False;results.append(v['name']+':rejected')
 else:
  assert v['expected_accept'] is True and out.semantic_sha256==v['expected_semantic_sha256'];outputs[v['name']]=out;results.append(v['name']+':accepted')
a=outputs['same_values_order_a'];b=outputs['same_values_order_b'];assert a.semantic_sha256==b.semantic_sha256 and a.file_sha256!=b.file_sha256
# Same valid wire/content under a stronger rule binds a different validation layout.
modified=replace(a.layout,tensors=(replace(a.layout.tensors[0],value_rule='nonnegative'),a.layout.tensors[1]))
out=validate_safetensors_bytes(a.raw,{'bytes':a.file_bytes,'sha256':a.file_sha256},modified)
assert out.semantic_sha256==a.semantic_sha256 and out.layout_sha256!=a.layout_sha256;results.append('rule_identity_distinct_from_content')
# Independent header respelling/order/padding change must not change named data identity.
n=int.from_bytes(a.raw[:8],'little');head=json.loads(a.raw[8:8+n]);payload=a.raw[8+n:]
head['__metadata__']={};hb=json.dumps(head,ensure_ascii=True,sort_keys=True).encode()+b' '*7
wire=struct.pack('<Q',len(hb))+hb+payload
out=validate_safetensors_bytes(wire,{'bytes':len(wire),'sha256':H(wire)},a.layout)
assert out.semantic_sha256==a.semantic_sha256 and out.file_sha256!=a.file_sha256;results.append('empty_metadata_padding_wire_only')
# A padded-statistics obligation must fail even if the byte/content hash is valid.
x=TensorExpectation('x','F32',(1,),'log_probability',zero_ranges=((0,1),));l=FrozenTensorLayout('t9cpu-tensor-layout-v1','synthetic_parser_test','synthetic',(x,))
hb=b'{"x":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}';raw=struct.pack('<Q',len(hb))+hb+struct.pack('<f',-1.)
try:validate_safetensors_bytes(raw,{'bytes':len(raw),'sha256':H(raw)},l)
except ContractError:results.append('valid_wire_nonzero_masked_stat_rejected')
else:raise AssertionError('zero constraint bypass')
assert not out.restore_authorized and not out.training_authorized and not out.G4_proof_verified
print(json.dumps({'status':'passed','checks':results,'count':len(results)}))
