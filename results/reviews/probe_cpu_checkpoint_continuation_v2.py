"""CPU-only toy LoRA adapter/AdamW/scheduler/torch-RNG checkpoint continuation probe."""
import os
os.environ['CUDA_VISIBLE_DEVICES']='-1'
os.environ['HF_HUB_OFFLINE']='1'
os.environ['TRANSFORMERS_OFFLINE']='1'
import argparse, copy, hashlib, json
from pathlib import Path
import torch
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import Qwen3Config, Qwen3ForCausalLM

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    root=parser.parse_args().output;root.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True);torch.manual_seed(20261126)
    cfg=Qwen3Config(vocab_size=32,hidden_size=32,intermediate_size=64,num_hidden_layers=1,num_attention_heads=4,num_key_value_heads=2,head_dim=8,max_position_embeddings=64,pad_token_id=0,eos_token_id=1,attention_dropout=0.0,tie_word_embeddings=True)
    base=Qwen3ForCausalLM(cfg)
    pristine=copy.deepcopy(base.state_dict())
    model=get_peft_model(base,LoraConfig(r=2,lora_alpha=4,lora_dropout=0.2,target_modules=['q_proj','v_proj'],task_type='CAUSAL_LM'))
    with torch.no_grad():
        for name,p in model.named_parameters():
            if 'lora_B' in name:p.fill_(0.15)
    initial_frozen={n:p.detach().clone() for n,p in model.named_parameters() if not p.requires_grad}
    ids=torch.tensor([[3,4,5,6,7],[3,4,8,9,0],[10,11,12,13,14],[10,11,15,0,0]])
    attention=(ids!=0).long();completion=ids[:,2:];mask=attention[:,2:]
    advantages=torch.tensor([1.,-1.,-1.,1.])
    def logps(m):
        logits=m(input_ids=ids,attention_mask=attention,use_cache=False).logits[:,:-1,:][:,-3:,:]
        return logits.log_softmax(-1).gather(-1,completion.unsqueeze(-1)).squeeze(-1)
    model.eval()
    with torch.no_grad():old=logps(model).clone();reference=old-0.1
    def setup(m):
        opt=torch.optim.AdamW([p for p in m.parameters() if p.requires_grad],lr=0.003,weight_decay=0.01)
        sched=torch.optim.lr_scheduler.StepLR(opt,step_size=1,gamma=0.8)
        return opt,sched
    def step(m,opt,sched):
        m.train();opt.zero_grad(set_to_none=True);selected=logps(m)
        ratio=(selected-old).exp();delta=reference-selected
        loss=((-torch.minimum(ratio*advantages[:,None],ratio.clamp(.8,1.2)*advantages[:,None])+.04*(delta.exp()-delta-1))*mask).sum(-1).div(mask.sum(-1)).mean()
        loss.backward();opt.step();sched.step();return loss.detach().item()
    def params(m):return {n:p.detach().clone() for n,p in m.named_parameters() if p.requires_grad}
    def frozen(m):
        assert all(torch.equal(p,initial_frozen[n]) for n,p in m.named_parameters() if not p.requires_grad)
    opt,sched=setup(model);first=step(model,opt,sched);frozen(model)
    saved_params=params(model);model.save_pretrained(root/'adapter',safe_serialization=True)
    torch.save({'optimizer':opt.state_dict(),'scheduler':sched.state_dict(),'torch_rng':torch.get_rng_state(),'completed_steps':1},root/'state.pt')
    checkpoint=torch.load(root/'state.pt',map_location='cpu',weights_only=True)
    uninterrupted=[step(model,opt,sched),step(model,opt,sched)];expected=params(model);frozen(model)
    checkpoint_guard=copy.deepcopy(checkpoint)
    def identical(a,b):
        if isinstance(a,torch.Tensor):return isinstance(b,torch.Tensor) and torch.equal(a,b)
        if isinstance(a,dict):return isinstance(b,dict) and set(a)==set(b) and all(identical(a[k],b[k]) for k in a)
        if isinstance(a,(tuple,list)):return type(a) is type(b) and len(a)==len(b) and all(identical(x,y) for x,y in zip(a,b,strict=True))
        return a==b
    results={}
    for kind in ('restored','missing_optimizer_negative','missing_rng_negative'):
        torch.manual_seed(999)
        newbase=Qwen3ForCausalLM(cfg);newbase.load_state_dict(pristine)
        resumed=PeftModel.from_pretrained(newbase,str(root/'adapter'),is_trainable=True,local_files_only=True)
        assert all(torch.equal(p,saved_params[n]) for n,p in resumed.named_parameters() if p.requires_grad)
        ro,rs=setup(resumed)
        if kind!='missing_optimizer_negative':ro.load_state_dict(copy.deepcopy(checkpoint['optimizer']))
        rs.load_state_dict(copy.deepcopy(checkpoint['scheduler']))
        if kind!='missing_rng_negative':torch.set_rng_state(checkpoint['torch_rng'])
        losses=[step(resumed,ro,rs),step(resumed,ro,rs)];actual=params(resumed);frozen(resumed)
        error=max((actual[n]-expected[n]).abs().max().item() for n in expected)
        exact=all(torch.equal(actual[n],expected[n]) for n in expected)
        if kind=='restored':
            assert exact and losses==uninterrupted
            assert ro.param_groups[0]['lr']==opt.param_groups[0]['lr']
            for name,parameter in resumed.named_parameters():
                if parameter.requires_grad:
                    original=dict(model.named_parameters())[name]
                    assert all(torch.equal(v,opt.state[original][k]) if isinstance(v,torch.Tensor) else v==opt.state[original][k] for k,v in ro.state[parameter].items())
        else:assert error>0 and not exact
        assert identical(checkpoint,checkpoint_guard), 'Saved checkpoint mutated by a continuation branch'
        results[kind]={'losses':losses,'maximum_adapter_error':error,'bitwise_equal':exact}
    assert not torch.cuda.is_initialized()
    result={'status':'passed','source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'device':'cpu','threads':torch.get_num_threads(),'GPU_context_initialized':torch.cuda.is_initialized(),'first_loss':first,'uninterrupted_next_losses':uninterrupted,'continuations':results,'base_unchanged_all_branches':True,'saved_checkpoint_unchanged_all_branches':True,'files':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (root/'adapter').iterdir() if p.is_file()},'limits':['Random tiny Qwen3, synthetic fixed GRPO-style loss, no real policy/data/judge or generation.','Tests PEFT adapter and AdamW/scheduler/torch-RNG continuation only; not TRL Trainer resume, durable rollout journal, atomic optimizer publication or exactly-once update recovery.','Local trusted checkpoint only; no loading untrusted pickle, network, Hub upload or GPU.']}
    (root/'report.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result),flush=True)
if __name__=='__main__':main()
