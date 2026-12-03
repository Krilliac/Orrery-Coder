"""Full 1.01B physical RX forward training of independent new FFN channels."""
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
def sha_text(value):return hashlib.sha256(value.encode()).hexdigest()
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
 # Merge the source R08 factors into all 80 dense parent projections first.
 with torch.no_grad():
  for name in targets:
   layer=model.get_submodule(name);aa,bb=weights[name+'.lora_A'].to('cuda'),weights[name+'.lora_B'].to('cuda')
   assert aa.shape==(8,layer.in_features) and bb.shape==(layer.out_features,8)
   layer.weight.add_(bb@aa)
 index=torch.arange(9216,device='cuda')%4096;copy_index=torch.arange(9216,device='cuda')//4096
 fractions=torch.where(index<1024,torch.where(copy_index==0,.5,torch.where(copy_index==1,.375,.125)),torch.where(copy_index==0,.75,.25))
 def dense(weight):
  layer=nn.Linear(weight.shape[1],weight.shape[0],bias=False,device='meta');layer.weight=nn.Parameter(weight.detach(),requires_grad=False);return layer
 with torch.no_grad():
  for block in model.model.trunk:
   mlp=block.ffn.ffn
   mlp.gate_proj=dense(mlp.gate_proj.weight[index].contiguous());mlp.up_proj=dense(mlp.up_proj.weight[index].contiguous())
   mlp.down_proj=dense((mlp.down_proj.weight[:,index]*fractions).contiguous())
 model.config.intermediate_size=9216;dense_parameters=sum(value.numel() for value in model.parameters());assert dense_parameters==1009856512,dense_parameters
 model.requires_grad_(False)

 class SliceDelta(nn.Module):
  def __init__(self,base,axis,rank):
   super().__init__();self.base=base;self.axis=axis
   ins,outs=(4096,1536) if axis=='input' else (1536,4096)
   self.lora_A=nn.Parameter(torch.empty(rank,ins,device='cuda',dtype=torch.float32));self.lora_B=nn.Parameter(torch.zeros(outs,rank,device='cuda',dtype=torch.float32));nn.init.kaiming_uniform_(self.lora_A,a=math.sqrt(5))
  def forward(self,value):
   source=value[...,4096:8192] if self.axis=='input' else value
   delta=F.linear(F.linear(source,self.lora_A.to(value.dtype)),self.lora_B.to(value.dtype))
   if self.axis=='output':delta=F.pad(delta,(4096,1024))
   return self.base(value)+delta
 modules={};branches={}
 for index in [18,19]:
  for leaf,axis,rank in [('down_proj','input',8),('gate_proj','output',4),('up_proj','output',4)]:
   name=f'model.trunk.{index}.ffn.ffn.{leaf}';old=model.get_submodule(name);new=SliceDelta(old,axis,rank);setattr(model.model.trunk[index].ffn.ffn,leaf,new);modules[name]=new;branches[name]={'axis':axis,'start':4096,'stop':8192}
 params={name+'.'+key:value for name,module in modules.items() for key,value in [('lora_A',module.lora_A),('lora_B',module.lora_B)]};assert sum(p.numel() for p in params.values())==180224
 if not a.resume:raise ValueError('Physical candidate must continue the sealed pilot update')
 resumed=load_file(str(a.resume));assert set(resumed)<set(params) and len(resumed)==4
 with torch.no_grad():
  for name,value in resumed.items():assert value.shape==params[name].shape;params[name].copy_(value)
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
 print(json.dumps({'stage':'loaded','device':torch.cuda.get_device_name(0),'trainable':180224,'dense_parameters':dense_parameters,'physical_ffn_widths':[9216]*20,'baseline_dev':baseline_dev,'data_sha256':sha(a.data)}),flush=True)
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
 # Every training/dev forward above physically executed all 20 widened layers.
 physical={'full_physical_model':True,'dense_parameters':dense_parameters,'all_ffn_widths':[9216]*20,'trainable_subset':180224,'optimizer_steps':len(steps),'selected':best_step!=0,'patch_includes_physical_optimizer_steps':best_step!=0}
 save(a.out/'physical-block.json',physical)
 # Freeze before opening confirmation/working guard loss; baseline is the pilot.
 selected=snapshot();delta_path=a.out/'delta.safetensors';save_file(selected,str(delta_path));frozen_sha=sha(delta_path)
 restore(initial);parent_confirm=evaluate(data['confirm']);parent_guards=evaluate(data['guards']);restore(selected);updated_confirm=evaluate(data['confirm']);updated_guards=evaluate(data['guards'])
 @torch.no_grad()
 def domains(rows):
  result={}
  for code in [False,True]:
   subset=[row for row in rows if (row['stage'] in ['code','working'] or 'coding' in row['stage'] or 'repair' in row['stage'])==code]
   if subset:result['code' if code else 'QA']=evaluate(subset)
  return result
 restore(initial);pilot_domains=domains(data['confirm']);restore(selected);selected_domains=domains(data['confirm'])
 # Fixed post-freeze greedy working/domain guards; these never select a checkpoint.
 from transformers import PreTrainedTokenizerFast
 tokenizer=PreTrainedTokenizerFast.from_pretrained(a.model,local_files_only=True)
 unique_guard=[];seen=set()
 for row in sorted(data['guards'],key=lambda r:(r['stage']!='working',sha_text(r['id']))):
  if row['group'] not in seen:unique_guard.append(row);seen.add(row['group'])
 unique_domain=[];seen=set()
 for code in [True,False]:
  added=0
  for row in sorted(data['confirm'],key=lambda r:sha_text(r['id'])):
   is_code=row['stage'] in ['code','working'] or 'coding' in row['stage'] or 'repair' in row['stage']
   if is_code==code and row['group'] not in seen and added<2:unique_domain.append(row);seen.add(row['group']);added+=1
 fixed_guard_rows=unique_guard[:4]+unique_domain[:4]
 @torch.no_grad()
 def actions(rows):
  results=[];model.eval()
  for row in rows:
   first=next(i for i,label in enumerate(row['labels']) if label!=-100);prompt=row['input_ids'][:first];values=torch.tensor([prompt],device='cuda');cache=None;generated=[]
   for _ in range(96):
    if time.monotonic()-start>a.limit_seconds-15:break
    with torch.autocast('cuda',dtype=torch.bfloat16):result=model(input_ids=values,past_key_values=cache,use_cache=True)
    token=int(result.logits[0,-1].argmax());generated.append(token);cache=result.past_key_values
    if token==tokenizer.eos_token_id:break
    values=torch.tensor([[token]],device='cuda')
   text=tokenizer.decode(generated,skip_special_tokens=True).strip();gold=tokenizer.decode([label for label in row['labels'] if label!=-100],skip_special_tokens=True).strip()
   try:action=json.loads(text);valid=True
   except (ValueError,TypeError):action={};valid=False
   try:exact=valid and action==json.loads(gold)
   except ValueError:exact=False
   args=action.get('args',{}) if isinstance(action,dict) else {};tool=action.get('tool') if isinstance(action,dict) else None
   results.append({'id':row['id'],'group':row['group'],'working_guard':row in unique_guard,'valid_json':valid,'exact_target_action':exact,'tool':tool,'changed_edit_proposed':tool=='edit' and isinstance(args,dict) and args.get('old')!=args.get('new'),'generated_tokens':len(generated),'response':text})
  return results
 restore(initial);pilot_actions=actions(fixed_guard_rows);restore(selected);selected_actions=actions(fixed_guard_rows)
 save(a.out/'guard-actions.json',{'checkpoint_frozen_sha256':frozen_sha,'selection_uses_these':False,'limit':96,'pilot':pilot_actions,'selected':selected_actions})
 delta_norm=float(sum(value.square().sum() for name,value in selected.items() if name.endswith('lora_B')).sqrt())
 gate_up_change=float(sum(value.square().sum() for name,value in selected.items() if ('gate_proj' in name or 'up_proj' in name) and name.endswith('lora_B')).sqrt())
 selected_l2_change=float(sum((selected[name]-initial[name]).square().sum() for name in selected).sqrt())
 approved=best<baseline_dev['target_ce']-1e-8 and gate_up_change>0 and selected_l2_change>0
 mapping={'schema':'orrery-net2wider-suffix-delta-v1','base_sha256':BASE_SHA,'source_adapter_sha256':PARENT_SHA,'delta_sha256':frozen_sha,'scale':1.,'old_intermediate':4096,'grown_intermediate':9216,'blocks':[18,19],
  'file':'delta.safetensors','sha256':frozen_sha,'branches':branches,'supersedes_pilot_down':sha(a.resume),'apply':'Use instead of pilot01 down patch. For input axis add B@A to weight[:,start:stop]; output axis add B@A to weight[start:stop,:]. Do not add pilot down factors twice.',
  'new_support_columns_half_open':[4096,8192],'replication_index':'j %4096','root_down_scales_first1024':[.5,.375,.125],'root_down_scales_other':[.75,.25],
  'selection_dev_improved':approved,'role':'checked initialization candidate; not global heldout promotion','train_data_sha256':sha(a.data),'resume_sha256':sha(a.resume) if a.resume else None}
 save(a.out/'manifest.json',mapping);save(a.out/'root-update.json',mapping)
 optimizer_seconds=sum(row['seconds'] for row in steps)
 receipt={'completed':True,'base_sha256':BASE_SHA,'parent_adapter_sha256':PARENT_SHA,'delta_sha256':frozen_sha,'data_sha256':sha(a.data),'trainable_parameters':180224,'actual_full_physical_1b_optimizer_steps':len(steps),'dense_parameters':dense_parameters,'full_physical_ffn_widths':[9216]*20,
  'physical_enlarged_block_optimizer_steps':physical['optimizer_steps'],'physical_steps_in_selected_patch':physical['selected'],'selected_step':best_step,'baseline_selection_dev':baseline_dev,'selected_selection_dev':{'target_ce':best},
  'confirmation_pilot':parent_confirm,'working_guards_pilot':parent_guards,'working_guards_selected':updated_guards,'confirmation_selected':updated_confirm,'confirmation_target_ce_change':updated_confirm['target_ce']-parent_confirm['target_ce'],'confirmation_domains_pilot':pilot_domains,'confirmation_domains_selected':selected_domains,'history':history,'train_records':steps,
  'fixed_greedy_guards':{'examples':len(fixed_guard_rows),'pilot_exact':sum(row['exact_target_action'] for row in pilot_actions),'selected_exact':sum(row['exact_target_action'] for row in selected_actions),'pilot_working_changed_edit_proposals':sum(row['working_guard'] and row['changed_edit_proposed'] for row in pilot_actions),'selected_working_changed_edit_proposals':sum(row['working_guard'] and row['changed_edit_proposed'] for row in selected_actions),'scope':'one-turn post-freeze action comparisons; actual code harm not executed'},
  'selectable_by_development':approved,'withhold_if_false':True,'device':torch.cuda.get_device_name(0),'torch':torch.__version__,'hip':torch.version.hip,'attention_backend':'native auto ROCm-compatible','attention_blocks':attention_blocks,
  'compute_dtype':'BF16 autocast, FP32 parameter masters','delta_B_l2_norm':delta_norm,'gate_up_new_row_B_l2_norm':gate_up_change,'selected_parameter_change_from_pilot':selected_l2_change,'finite_parameters':all(bool(torch.isfinite(p).all()) for p in params.values()),
  'input_positions':training_inputs,'supervised_targets':training_targets,'optimizer_seconds':optimizer_seconds,'input_tokens_per_second':training_inputs/optimizer_seconds,'target_tokens_per_second':training_targets/optimizer_seconds,
  'peak_allocated_bytes':torch.cuda.max_memory_allocated(),'peak_reserved_bytes':torch.cuda.max_memory_reserved(),'initial_free_bytes':free,'gpu_total_bytes':total,'load_and_initial_dev_seconds':load_seconds,
  'worker_seconds':time.monotonic()-start,'started_utc':begin,'ended_utc':utc(),'worker_sha256':sha(Path(__file__)),
  'limits':'All 20 physical 9216-wide FFNs forward; 1,009,856,512 frozen dense parameters plus180,224 trainable new-slice branch parameters. This is partial-parameter full-1B-forward training, not full-parameter pretraining. Confirmation/working guards are lane-local, not global final capability.'}
 save(a.out/'receipt.json',receipt);print(json.dumps({key:value for key,value in receipt.items() if key not in ['history','train_records']}),flush=True)
if __name__=='__main__':main()
