"""Independent fixed-state JSON audit; no native state/product/preparer execution."""
import hashlib,json
from decimal import Decimal,localcontext
from pathlib import Path

def H(b):return hashlib.sha256(b).hexdigest()
def C(x):return json.dumps(x,ensure_ascii=True,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
def audit():
 design=json.loads(Path('results/reviews/t9_cpu_s1b_state_design.json').read_bytes())
 for p,s in design['input_sha256'].items():assert H(Path(p).read_bytes())==s,p
 ref=json.loads(Path('results/reviews/t9_cpu_state_reference.json').read_bytes());assert H(Path('results/reviews/prepare_t9_cpu_state_reference.py').read_bytes())==ref['generator_sha256']
 names=sorted('base_model.model.model.layers.0.self_attn.'+m+'.lora_'+a+'.default.weight' for m in ['q_proj','v_proj'] for a in ['A','B'])
 # Different arithmetic route: exact binary-input product via Decimal, rounded to binary64 each step.
 rates=[0.003]
 with localcontext() as ctx:
  ctx.prec=100
  for _ in range(3):rates.append(float(Decimal.from_float(rates[-1])*Decimal.from_float(0.8)))
 assert [x.hex() for x in rates]==ref['learning_rates_hex']
 assert rates[2].hex()=='0x1.f75104d551d6ap-10' and rates[3].hex()=='0x1.92a737110e455p-10'
 assert (0.003*0.8**3).hex()!=rates[3].hex()
 checked=[]
 for v in ref['vectors']:
  raw=Path(v['path']).read_bytes();assert len(raw)==v['bytes'] and H(raw)==v['sha256'];value=json.loads(raw);step=v['step'];kind=v['kind']
  if kind=='optimizer':
   expected=dict(schema_version=2,kind='t9cpu_optimizer_v2',param_names=names,step_count=step,group=dict(lr_hex=rates[step].hex(),initial_lr_hex='0x1.89374bc6a7efap-9',betas_hex=['0x1.ccccccccccccdp-1','0x1.ff7ced916872bp-1'],eps_hex='0x1.5798ee2308c3ap-27',weight_decay_hex='0x0.0p+0',amsgrad=False,foreach=False,fused=False,maximize=False,capturable=False,differentiable=False,decoupled_weight_decay=True))
  elif kind=='scheduler':
   expected=dict(schema_version=2,kind='t9cpu_scheduler_v2',step_size=1,gamma_hex='0x1.999999999999ap-1',base_lrs_hex=['0x1.89374bc6a7efap-9'],last_epoch=step,_step_count=step+1,_is_initial=False,_get_lr_called_within_step=False,_last_lr_hex=[rates[step].hex()])
  elif kind=='cursor':
   # Literal vectors happen to use this trajectory. Design correctly does not prescribe it universally.
   expected=dict(schema_version=2,kind='t9cpu_cursor_v2',next_update_index=step,data_cursor=step,sampler_cursor=step,rollout_calls=0,scripted_provider_calls=step,trainer_global_step=step,trainer_private_step=step,num_input_tokens_seen=0,scheduler_steps=step,optimizer_steps=step)
  else:
   assert kind=='rng' and step==0
   expected=dict(schema_version=2,kind='t9cpu_rng_v2',python=dict(version=3,mt_state=[0]*624+[624],gauss_hex_or_null=None),numpy=dict(algorithm='MT19937',keys=[0]*624,position=624,has_gauss=0,cached_gauss_hex='0x0.0p+0'),torch_cpu=dict(device='cpu',state_u8=[0,255,1,127]),sampler_torch_cpu=dict(device='cpu',state_u8=[255,0,127,1]))
  assert expected==value and C(expected)==raw,v['path']
  checked.append(v['path'])
 assert len(checked)==10 and ref['native_RNG_or_optimizer_compatibility'] is False
 return dict(status='passed',literal_files=len(checked),step2_lr_hex=rates[2].hex(),step3_lr_hex=rates[3].hex(),closed_form_step3_hex=(0.003*0.8**3).hex(),product_native_preparer_imports=False,native_compatibility=False)
if __name__=='__main__':print(json.dumps(audit()))
