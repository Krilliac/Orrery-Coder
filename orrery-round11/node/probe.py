"""Actual enlarged last transformer-block training on inherited activations."""
def run(model,batch,delta_class,steps=3):
 import copy,time,torch
 from torch import nn
 from torch.nn import functional as F
 data={};handle=model.model.trunk[19].register_forward_pre_hook(lambda mod,args,kw:data.update(args=args,kwargs=kw),with_kwargs=True)
 with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):model.model(input_ids=batch['input_ids'],attention_mask=batch['attention_mask'],use_cache=False)
 handle.remove()
 args=tuple(value.detach().float() if isinstance(value,torch.Tensor) and value.is_floating_point() else value.detach() if isinstance(value,torch.Tensor) else value for value in data['args'])
 kw={key:value.detach().float() if isinstance(value,torch.Tensor) and value.is_floating_point() else value.detach() if isinstance(value,torch.Tensor) else value for key,value in data['kwargs'].items()}
 kw['cache']=None;kw['use_cache']=False
 small=copy.deepcopy(model.model.trunk[19]);grown=copy.deepcopy(small)
 old=grown.ffn.ffn;index=torch.arange(9216,device='cuda')%4096;copy_index=torch.arange(9216,device='cuda')//4096
 scale=torch.where(index<1024,torch.where(copy_index==0,.5,torch.where(copy_index==1,.375,.125)),torch.where(copy_index==0,.75,.25))
 def linear(weight):
  layer=nn.Linear(weight.shape[1],weight.shape[0],bias=False,device='cuda',dtype=torch.float32);layer.weight=nn.Parameter(weight.detach().clone(),requires_grad=False);return layer
 old.gate_proj=linear(old.gate_proj.weight[index]);old.up_proj=linear(old.up_proj.weight[index])
 down=old.down_proj;base=down.base
 base_weight=base.weight.float()+base.lora_B.float()@base.lora_A.float()
 class SuffixDown(nn.Module):
  def __init__(self):
   super().__init__();self.weight=nn.Parameter((base_weight[:,index]*scale).detach(),requires_grad=False)
   self.lora_A=nn.Parameter(down.lora_A.detach().clone());self.lora_B=nn.Parameter(down.lora_B.detach().clone())
  def forward(self,value):
   return F.linear(value,self.weight)+F.linear(F.linear(value[...,4096:8192],self.lora_A.to(value.dtype)),self.lora_B.to(value.dtype))
 old.down_proj=SuffixDown();small.eval();grown.eval()
 with torch.no_grad():
  small_out=small(*args,**kw)[0].float();wide_out=grown(*args,**kw)[0].float()
  diff=(small_out-wide_out).abs();maximum=float(diff.max());rms=float((diff.square().mean()).sqrt())
 if maximum>2e-3:raise RuntimeError('F32 physical growth equivalence exceeded tolerance '+str(maximum))
 parameters=[old.down_proj.lora_A,old.down_proj.lora_B];initial=[p.detach().clone() for p in parameters]
 opt=torch.optim.AdamW(parameters,lr=1e-4,betas=(.9,.95),weight_decay=0.,foreach=False);losses=[];grad_norms=[];tic=time.monotonic()
 grown.train()
 for _ in range(steps):
  opt.zero_grad(set_to_none=True)
  with torch.autocast('cuda',dtype=torch.bfloat16):
   output=grown(*args,**kw)[0];hidden=model.model.norm(output);logits=model.lm_head(hidden);logits=30*torch.tanh(logits/30)
   loss=F.cross_entropy(logits[:,:-1].float().reshape(-1,logits.shape[-1]),batch['labels'][:,1:].reshape(-1),ignore_index=-100)
  loss.backward();norm=torch.nn.utils.clip_grad_norm_(parameters,1.,error_if_nonfinite=True);opt.step();torch.cuda.synchronize()
  losses.append(float(loss.detach()));grad_norms.append(float(norm))
 if not all(torch.isfinite(p).all() for p in parameters):raise RuntimeError('Non-finite physical block update')
 change=float(sum((p.detach()-value).square().sum() for p,value in zip(parameters,initial)).sqrt())
 if change==0:raise RuntimeError('Physical enlarged block did not update')
 candidate={'lora_A':parameters[0].detach().clone(),'lora_B':parameters[1].detach().clone()}
 receipt={'physical_full_transformer_blocks':1,'block_index':19,'hidden_size':1536,'old_ffn':4096,'actual_ffn':9216,'copy_mapping':'j%4096',
  'down_replication_scales':{'first1024':[.5,.375,.125],'others':[.75,.25]},'learned_support_columns':[4096,8192],
  'input':'actual inherited block18 output plus actual rotary/mask tensors captured from this trained model and train-only example',
  'f32_forward_max_abs_difference':maximum,'f32_forward_rmse':rms,'optimizer_steps':steps,'losses':losses,'gradient_norms':grad_norms,'parameter_l2_change':change,
  'physical_optimizer_seconds':time.monotonic()-tic,'objective':'native next-token CE through complete physical 9216-wide last transformer block plus frozen norm/head'}
 del small,grown
 return candidate,receipt
