"""Eight fixed synthetic byte vectors only; no product/native/parser/preparer imports."""
import hashlib,json,math,struct
from pathlib import Path

def sha(raw):return hashlib.sha256(raw).hexdigest()
def C(x):return json.dumps(x,sort_keys=True,separators=(',',':'),ensure_ascii=True).encode()
def main():
 path=Path('results/reviews/t9_cpu_tensor_reference.json');r=json.loads(path.read_bytes())
 assert sha(path.read_bytes())=='86fbc22b950598f4c15005af1d4dedbe5ae1f4302335075c1624417247e04f70'
 assert sha(Path('results/reviews/prepare_t9_cpu_tensor_reference.py').read_bytes())==r['preparation_source_sha256']
 assert sha(Path('results/reviews/t9_cpu_s1a_tensor_parser_addendum.json').read_bytes())==r['parser_design_sha256']
 parent=json.loads(Path('results/reviews/t9_cpu_leaf_validation_stage_design.json').read_bytes())
 assert sha(Path('results/reviews/t9_cpu_leaf_validation_stage_design.json').read_bytes())==r['parent_design_sha256']
 layouts={k:parent['tensor_roles'][k]['keys_shapes'] for k in ['base.safetensors','adapter.safetensors']}
 assert layouts==r['prospective_named_keys_shapes']
 assert len(layouts['base.safetensors'])==14 and len(layouts['adapter.safetensors'])==4
 assert sha(C(layouts))==r['named_layouts_sha256']
 results=[];semantics={}; wires={}
 expected_fail={'nan_value':'nonfinite_value','invalid_binary_mask':'value_range','bool_dimension':'strict_header_type','hole_in_payload':'payload_partition'}
 for v in r['vectors']:
  raw=Path(v['path']).read_bytes();assert len(raw)==v['bytes'] and sha(raw)==v['sha256'];wires[v['name']]=raw
  n=int.from_bytes(raw[:8],'little');assert 2<=n<=65536 and 8+n<=len(raw)
  header=json.loads(raw[8:8+n]);payload=raw[8+n:];entries=[];segments=[];error=None
  if v['name']=='empty_genesis_optimizer':
   assert header=={} and payload==b'' and v['expected_layout']['role']=='optimizer' and v['expected_layout']['logical_step']==0
  for key,d in header.items():
   assert set(d)=={'dtype','shape','data_offsets'}
   if any(type(x) is not int for x in d['shape']):error='strict_header_type';break
   assert d['dtype'] in ['F32','I64'];size={'F32':4,'I64':8}[d['dtype']];a,b=d['data_offsets'];count=math.prod(d['shape'])
   assert 0<=a<=b<=len(payload) and b-a==count*size
   segments.append((a,b));data=payload[a:b]
   vals=struct.unpack('<'+('f' if d['dtype']=='F32' else 'q')*count,data)
   if d['dtype']=='F32' and not all(math.isfinite(x) for x in vals):error='nonfinite_value';break
   if key=='mask' and not all(x in [0,1] for x in vals):error='value_range';break
   if key=='step':assert d['shape']==[] and vals==(2.0,)
   if key=='alpha':assert vals[0]==1.0 and vals[1]==0.0 and math.copysign(1,vals[1])==-1
   entries.append(dict(name=key,dtype=d['dtype'],shape=d['shape'],data_sha256=sha(data)))
  if error is None:
   cursor=0
   for a,b in sorted(segments):
    if a!=cursor:error='payload_partition';break
    cursor=b
   if cursor!=len(payload):error='payload_partition'
  if v['name'] in expected_fail:
   assert error==expected_fail[v['name']]==v['rejection_class'] and v['expected_accept'] is False and v['expected_semantic_sha256'] is None
  else:
   assert error is None and v['expected_accept'] is True
   entries.sort(key=lambda e:e['name']);sem=sha(b't9cpu-tensor-semantic-v1\0'+C(entries));assert sem==v['expected_semantic_sha256'];semantics[v['name']]=sem
   if v['name'].startswith('same_values'):assert entries==r['semantic_order_a_and_b']
  # Exact supplied schema expectations for every fixed example, independent of header deductions.
  layout=v['expected_layout'];assert set(layout)=={'protocol','purpose','role','tensors','equal_pairs','logical_step','B','P','C','generation_mode'}
  for e in layout['tensors']:
   assert set(e)=={'name','dtype','shape','value_rule','exact_step','zero_ranges'} and e['zero_ranges']==[]
   assert e['shape']==({'step':[],'alpha':[2],'mask':[2]}[e['name']])
   assert e['value_rule']=={'step':'exact_step','alpha':'finite','mask':'binary_mask'}[e['name']]
   assert e['exact_step']==(2 if e['name']=='step' else None)
  results.append(dict(name=v['name'],accepted=error is None,rejection=error))
 assert wires['same_values_order_a']!=wires['same_values_order_b']
 assert semantics['same_values_order_a']==semantics['same_values_order_b']=='dad47cf586937d72e8a1bd0758e47cba8d4edf7fd7d7d3e4b27711d529240e65'
 return dict(status='passed',fixed_vectors=results,semantic_digests=semantics,prospective_base_keys=14,prospective_adapter_keys=4,model_compatibility=False,product_native_or_preparer_imports=False)
if __name__=='__main__':print(json.dumps(main()))
