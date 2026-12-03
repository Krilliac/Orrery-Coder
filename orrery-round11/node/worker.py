"""Real RX optimizer updates with a precisely mapped new-suffix contribution."""
from pathlib import Path
import argparse,hashlib,importlib,json,math,os,random,time
from datetime import datetime,timezone
os.environ.update(HIP_VISIBLE_DEVICES='1',HF_HUB_OFFLINE='1',TOKENIZERS_PARALLELISM='false',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
BASE_SHA='45a30f84a1ca9146c81aa566f9f41b0435487a283234157b8b8c5ddc51646d84'
PARENT_SHA='4bf0a6efe9880401d3958306efb839a88c6256c60f65de23f1832dd9d08f9d4a'
def sha(path):
 with Path(path).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()
def save(path,value):path.write_text(json.dumps(value,indent=2)+'\n',encoding='utf8')
def utc():return datetime.now(timezone.utc).isoformat()
def main():
 p=argparse.ArgumentParser();p.add_argument('--model',type=Path,required=True);p.add_argument('--manifest',type=Path,required=True);p.add_argument('--parent',type=Path,required=True);p.add_argument('--data',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--resume',type=Path);p.add_argument('--steps',type=int,default=128);p.add_argument('--limit-seconds',type=int,default=900);a=p.parse_args()
 start=time.monotonic();begin=utc();a.out.mkdir(exist_ok=False)
 import torch
 from torch import nn
 from torch.nn import functional as F
 from safetensors.torch import load_file,save_file
 from transformers import AutoModelForCausalLM
 torch.set_num_threads(1);torch.manual_seed(110318)
 if '9060 XT' not in torch.cuda.get_device_name(0):raise RuntimeError('Wrong GPU selected')
 free,total=torch.cuda.mem_get_info()
 if free<12*1024**3:raise RuntimeError('GPU memory indicates another workload; refusing overlap')
 manifest=json.loads(a.manifest.read_text(encoding='utf8'))
 for name,info in manifest['files'].items():
  if sha(a.model/name)!=info['sha256']:raise ValueError('Resident package changed: '+name)
 if manifest['files']['model.safetensors']['sha256']!=BASE_SHA or sha(a.parent)!=PARENT_SHA:raise ValueError('Exact parent identity differs')
 data=json.loads(a.data.read_text(encoding='utf8'));assert data['schema']=='orrery-r11-node-ce-v1'
 groups=[{row['group'] for row in data[name]} for name in ['train','dev','confirm']]
 assert all(not groups[i]&groups[j] for i in range(3) for j in range(i))
 model=AutoModelForCausalLM.from_pretrained(a.model,local_files_only=True,trust_remote_code=True,dtype=torch.float32).to('cuda').eval();model.tie_weights();model.requires_grad_(False)
 assert model.config.hidden_size==1536 and model.config.intermediate_size==4096 and len(model.model.trunk)==20
 weights=load_file(str(a.parent));targets=sorted({key.rsplit('.',1)[0] for key in weights});assert len(targets)==80 and len(weights)==160
 class FrozenProjection(nn.Module):
  def __init__(self,base,aa,bb):
   super().__init__();self.weight,self.bias=base.weight,base.bias;self.in_features,self.out_features=base.in_features,base.out_features
   self.lora_A=nn.Parameter(aa.to('cuda'),requires_grad=False);self.lora_B=nn.Parameter(bb.to('cuda'),requires_grad=False)
  def forward(self,value):return F.linear(value,self.weight,self.bias)+F.linear(F.linear(value,self.lora_A.to(value.dtype)),self.lora_B.to(value.dtype))
 for name in targets:
  owner,leaf=name.rsplit('.',1);layer=model.get_submodule(name);aa,bb=weights[name+'.lora_A'],weights[name+'.lora_B'];assert aa.shape==(8,layer.in_features) and bb.shape==(layer.out_features,8)
  setattr(model.get_submodule(owner),leaf,FrozenProjection(layer,aa,bb))
 model.requires_grad_(False)
 class DeltaDown(nn.Module):
  def __init__(self,base):
   super().__init__();self.base=base;self.lora_A=nn.Parameter(torch.empty(8,4096,device='cuda',dtype=torch.float32));self.lora_B=nn.Parameter(torch.zeros(1536,8,device='cuda',dtype=torch.float32));nn.init.kaiming_uniform_(self.lora_A,a=math.sqrt(5))
  def forward(self,value):return self.base(value)+F.linear(F.linear(value,self.lora_A.to(value.dtype)),self.lora_B.to(value.dtype))
 modules={}
 for index in [18,19]:
  name=f'model.trunk.{index}.ffn.ffn.down_proj';old=model.get_submodule(name);new=DeltaDown(old);setattr(model.model.trunk[index].ffn.ffn,'down_proj',new);modules[name]=new
 params={name+'.'+key:value for name,module in modules.items() for key,value in [('lora_A',module.lora_A),('lora_B',module.lora_B)]};assert sum(p.numel() for p in params.values())==90112
 if a.resume:
  resumed=load_file(str(a.resume));assert resumed.keys()==params.keys()
  with torch.no_grad():
   for name,param in params.items():assert resumed[name].shape==param.shape;param.copy_(resumed[name])
 runtime=importlib.import_module(model.__class__.__module__);attention_blocks=runtime.set_attention_backend(model,'auto')
 def snapshot():return {name:p.detach().cpu().contiguous().clone() for name,p in params.items()}
 def restore(state):
  with torch.no_grad():
   for name,p in params.items():p.copy_(state[name])
 def batch(row):
  ids=torch.tensor([row['input_ids']],device='cuda',dtype=torch.long)
  return {'input_ids':ids,'labels':torch.tensor([row['labels']],device='cuda',dtype=torch.long),'attention_mask':torch.ones_like(ids)}
 def loss(row):return model(**batch(row),use_cache=False,return_pure_ce=True).loss
 @torch.no_grad()
 def evaluate(rows):
  model.eval();total_loss=0.;targets=0
  with torch.autocast('cuda',dtype=torch.bfloat16):
   for row in rows:
    n=sum(label!=-100 for label in row['labels'][1:]);value=float(loss(row));assert math.isfinite(value);total_loss+=value*n;targets+=n
  return {'target_ce':total_loss/targets,'targets':targets,'examples':len(rows)}
 initial=snapshot();baseline_dev=evaluate(data['dev']);best=baseline_dev['target_ce'];best_state=initial;best_step=0;history=[]
 print(json.dumps({'stage':'loaded','device':torch.cuda.get_device_name(0),'trainable':90112,'baseline_dev':baseline_dev,'data_sha256':sha(a.data)}),flush=True)
 optimizer=torch.optim.AdamW(params.values(),lr=2e-4,betas=(.9,.95),eps=1e-8,weight_decay=0.,foreach=False)
 rng=random.Random(data['seed']);order=[];steps=[];training_inputs=training_targets=0;torch.cuda.reset_peak_memory_stats();load_seconds=time.monotonic()-start
 for step in range(1,a.steps+1):
  if time.monotonic()-start>a.limit_seconds-150:break
  if not order:order=list(range(len(data['train'])));rng.shuffle(order)
  row=data['train'][order.pop()];model.train();optimizer.zero_grad(set_to_none=True);optimizer.param_groups[0]['lr']=2e-4*min(1.,step/8)
  torch.cuda.synchronize();tick=time.perf_counter()
  with torch.autocast('cuda',dtype=torch.bfloat16):value=loss(row)
  value.backward();norm=torch.nn.utils.clip_grad_norm_(params.values(),1.,error_if_nonfinite=True)
  if not torch.isfinite(value):raise RuntimeError('Non-finite training loss')
  optimizer.step();torch.cuda.synchronize();seconds=time.perf_counter()-tick
  n=sum(label!=-100 for label in row['labels'][1:]);training_inputs+=len(row['input_ids']);training_targets+=n;steps.append({'step':step,'loss':float(value.detach()),'gradient_norm':float(norm),'seconds':seconds})
  if step%16==0:print(json.dumps({'stage':'train','step':step,'loss':steps[-1]['loss'],'seconds':sum(r['seconds'] for r in steps)}),flush=True)
  if step%32==0 or step==a.steps:
   dev=evaluate(data['dev']);history.append({'step':step,**dev});print(json.dumps({'stage':'selection-dev',**history[-1]}),flush=True)
   if dev['target_ce']<best-1e-8:best=dev['target_ce'];best_state=snapshot();best_step=step
 restore(best_state)
 # Real enlarged-block backward is an independent candidate, selected only by dev.
 import sys
 sys.path.insert(0,str(Path(__file__).resolve().parent))
 from probe import run as physical_probe
 physical_batch=batch(data['train'][0]);candidate,physical=physical_probe(model,physical_batch,DeltaDown)
 previous=snapshot();tail=modules['model.trunk.19.ffn.ffn.down_proj']
 with torch.no_grad():tail.lora_A.copy_(candidate['lora_A']);tail.lora_B.copy_(candidate['lora_B'])
 physical_dev=evaluate(data['dev']);physical['selection_dev']=physical_dev;physical['selected']=physical_dev['target_ce']<best-1e-8
 if physical['selected']:best=physical_dev['target_ce'];best_state=snapshot();best_step='physical-after-'+str(best_step)
 else:restore(previous)
 restore(best_state);physical['patch_includes_physical_optimizer_steps']=physical['selected'];save(a.out/'physical-block.json',physical)
 # Freeze before opening confirmation loss. Zero only the new delta for baseline.
 selected=snapshot();delta_path=a.out/'delta.safetensors';save_file(selected,str(delta_path));frozen_sha=sha(delta_path)
 with torch.no_grad():
  for module in modules.values():module.lora_B.zero_()
 parent_confirm=evaluate(data['confirm']);restore(selected);updated_confirm=evaluate(data['confirm'])
 delta_norm=float(sum(value.square().sum() for name,value in selected.items() if name.endswith('lora_B')).sqrt())
 approved=best<baseline_dev['target_ce']-1e-8 and delta_norm>0
 mapping={'schema':'orrery-net2wider-suffix-delta-v1','base_sha256':BASE_SHA,'source_adapter_sha256':PARENT_SHA,'delta_sha256':frozen_sha,'scale':1.,'old_intermediate':4096,'grown_intermediate':9216,'blocks':[18,19],
  'apply':'For each block: grown_down_weight[:,4096:8192] += lora_B @ lora_A; all other columns unchanged by this additive patch.',
  'new_support_columns_half_open':[4096,8192],'replication_index':'j %4096','root_down_scales_first1024':[.5,.375,.125],'root_down_scales_other':[.75,.25],
  'selection_dev_improved':approved,'role':'checked initialization candidate; not global heldout promotion','train_data_sha256':sha(a.data),'resume_sha256':sha(a.resume) if a.resume else None}
 save(a.out/'manifest.json',mapping)
 optimizer_seconds=sum(row['seconds'] for row in steps)
 receipt={'completed':True,'base_sha256':BASE_SHA,'parent_adapter_sha256':PARENT_SHA,'delta_sha256':frozen_sha,'data_sha256':sha(a.data),'trainable_parameters':90112,'actual_mapped_parent_optimizer_steps':len(steps),
  'physical_enlarged_block_optimizer_steps':physical['optimizer_steps'],'physical_steps_in_selected_patch':physical['selected'],'selected_step':best_step,'baseline_selection_dev':baseline_dev,'selected_selection_dev':{'target_ce':best},
  'confirmation_parent_R08':parent_confirm,'confirmation_selected':updated_confirm,'confirmation_target_ce_change':updated_confirm['target_ce']-parent_confirm['target_ce'],'history':history,'train_records':steps,
  'selectable_by_development':approved,'withhold_if_false':True,'device':torch.cuda.get_device_name(0),'torch':torch.__version__,'hip':torch.version.hip,'attention_backend':'native auto ROCm-compatible','attention_blocks':attention_blocks,
  'compute_dtype':'BF16 autocast, FP32 parameter masters','delta_B_l2_norm':delta_norm,'finite_parameters':all(bool(torch.isfinite(p).all()) for p in params.values()),
  'input_positions':training_inputs,'supervised_targets':training_targets,'optimizer_seconds':optimizer_seconds,'input_tokens_per_second':training_inputs/optimizer_seconds,'target_tokens_per_second':training_targets/optimizer_seconds,
  'peak_allocated_bytes':torch.cuda.max_memory_allocated(),'peak_reserved_bytes':torch.cuda.max_memory_reserved(),'initial_free_bytes':free,'gpu_total_bytes':total,'load_and_initial_dev_seconds':load_seconds,
  'worker_seconds':time.monotonic()-start,'started_utc':begin,'ended_utc':utc(),'worker_sha256':sha(Path(__file__)),'physical_code_sha256':sha(Path(__file__).with_name('probe.py')),
  'limits':'Mapped 538M parent training plus one physically widened 9216-FFN block; not a complete physical 1B forward training run. Confirmation is lane-local group-disjoint CE, not global final capability.'}
 save(a.out/'receipt.json',receipt);print(json.dumps({key:value for key,value in receipt.items() if key not in ['history','train_records']}),flush=True)
if __name__=='__main__':main()
