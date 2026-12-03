"""ONE bounded full-weight continuation and FP16 delta export from exact joint init."""
from pathlib import Path
import argparse,hashlib,importlib,json,os,sys,time,traceback
from datetime import datetime,timezone
os.environ.update(HIP_VISIBLE_DEVICES='1',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',HF_HUB_OFFLINE='1',TOKENIZERS_PARALLELISM='false')
HERE=Path(__file__).resolve().parent
def sha(path):
 with Path(path).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()
def save(path,value):path.write_text(json.dumps(value,indent=2,default=str)+'\n',encoding='utf8')
def main():
 parser=argparse.ArgumentParser();parser.add_argument('--model',type=Path,required=True);parser.add_argument('--manifest',type=Path,required=True);parser.add_argument('--adapter',type=Path,required=True);parser.add_argument('--partial',type=Path,required=True);parser.add_argument('--out',type=Path,required=True);a=parser.parse_args()
 if a.out.exists():raise FileExistsError(a.out)
 a.out.mkdir();begin=time.monotonic();started=datetime.now(timezone.utc).isoformat();summary={'completed':False,'started_utc':started,'one_optimization_only':True,'optimizer_exported':False,'role':'fixed20percent Node candidate; no automatic promotion'}
 try:
  import shutil
  if shutil.disk_usage(a.out).free<3*1024**3:raise RuntimeError('Insufficient private artifact disk headroom')
  import numpy as np,torch
  from torch import nn
  from safetensors.numpy import load_file,save_file
  from transformers import AutoModelForCausalLM
  torch.set_num_threads(2);torch.manual_seed(111019)
  if '9060 XT' not in torch.cuda.get_device_name(0):raise RuntimeError('Wrong GPU')
  free,total=torch.cuda.mem_get_info()
  if free<12*1024**3:raise RuntimeError('GPU busy')
  data=json.loads((HERE/'continuation-data.json').read_text(encoding='utf8'));fingerprints=json.loads((HERE/'continuation-initial.json').read_text(encoding='utf8'));growth=data['growth']
  package=json.loads(a.manifest.read_text(encoding='utf8'))
  for name,info in package['files'].items():
   if sha(a.model/name)!=info['sha256']:raise ValueError('Resident package changed')
  assert package['files']['model.safetensors']['sha256']==growth['base_sha256'] and sha(a.adapter)==growth['adapter_sha256']
  partial=json.loads(a.partial.read_text(encoding='utf8'));delta_file=a.partial.parent/partial['file'];assert sha(delta_file)==partial['sha256']=='61415c44674b551069a9231846dc372b18d79bd7015a946e4889f1992fe57f33'
  assert len(growth['partial_updates'])==1 and growth['partial_updates'][0]['factors_sha256']==partial['sha256']
  model=AutoModelForCausalLM.from_pretrained(a.model,local_files_only=True,trust_remote_code=True,dtype=torch.float32).cpu();model.tie_weights()
  adapter=load_file(str(a.adapter));patch=load_file(str(delta_file));mapping=np.arange(9216)%4096;copy_index=np.arange(9216)//4096;triples=mapping<1024
  fractions=np.where(copy_index==0,np.where(triples,.5,.75),np.where(copy_index==1,np.where(triples,.375,.25),.125)).astype(np.float32)
  consumed=set();applied=set()
  for name in fingerprints['tensors']:
   weight=model.get_parameter(name).detach().numpy();prefix=name.removesuffix('.weight');aa,bb=prefix+'.lora_A',prefix+'.lora_B';changed=False
   if aa in adapter:weight=weight+adapter[bb]@adapter[aa];consumed.update([aa,bb]);changed=True
   if name.endswith(('.ffn.ffn.gate_proj.weight','.ffn.ffn.up_proj.weight')):weight=np.take(weight,mapping,axis=0);changed=True
   elif name.endswith('.ffn.ffn.down_proj.weight'):weight=np.take(weight,mapping,axis=1)*fractions;changed=True
   if prefix in partial['branches']:
    location=partial['branches'][prefix];first,last=location['start'],location['stop'];learned=patch[bb]@patch[aa]
    if location['axis']=='input':assert learned.shape==weight[:,first:last].shape;weight[:,first:last]+=learned
    else:assert location['axis']=='output' and learned.shape==weight[first:last,:].shape;weight[first:last,:]+=learned
    applied.add(prefix);changed=True
   if changed:
    owner,leaf=name.rsplit('.',1);module=model.get_submodule(owner);setattr(module,leaf,nn.Parameter(torch.from_numpy(np.ascontiguousarray(weight))))
    if isinstance(module,nn.Linear):module.out_features,module.in_features=weight.shape
  assert consumed==set(adapter) and applied==set(partial['branches'])
  model.config.intermediate_size=model.config.shared_expert_intermediate_size=9216;model.tie_weights()
  initial={};initial_hashes={}
  for name,expected in fingerprints['tensors'].items():
   value=model.get_parameter(name).detach().contiguous();array=value.numpy();assert list(value.shape)==expected['shape'] and value.dtype==torch.float32
   actual=hashlib.sha256(memoryview(array).cast('B')).hexdigest()
   if actual!=expected['sha256']:raise ValueError('Initial tensor not bitwise equal to root joint checkpoint: '+name)
   initial_hashes[name]=actual;initial[name]=value.clone()
  assert len(initial)==224 and sum(value.numel() for value in model.parameters())==1009856512
  save(a.out/'initial-identity.json',{'matches':'224/224 bitwise','growth_sha256':data['growth_sha256'],'initial_tensors':initial_hashes})
  model=model.to('cuda');model.requires_grad_(True).train();model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
  runtime=importlib.import_module(model.__class__.__module__);runtime.set_attention_backend(model,'auto')
  optimizer=torch.optim.Adafactor(model.parameters(),lr=data['lr'],foreach=False)
  sys.path.insert(0,str(HERE));from fullgrad_math import sequence_logprobs
  def batch(row):
   ids=torch.tensor([row['input_ids']],device='cuda',dtype=torch.long)
   return {'input_ids':ids,'labels':torch.tensor([row['labels']],device='cuda',dtype=torch.long),'attention_mask':torch.ones_like(ids)}
  def objective(row):return -sequence_logprobs(model,batch(row),64).sum()/row['target_tokens']
  @torch.no_grad()
  def evaluate(rows):
   model.eval();result={}
   for working in [True,False]:
    subset=[row for row in rows if row['working']==working];total_loss=targets=0
    with torch.autocast('cuda',dtype=torch.bfloat16,cache_enabled=False):
     for row in subset:
      value=float(objective(row));assert np.isfinite(value);total_loss+=value*row['target_tokens'];targets+=row['target_tokens']
    result['working' if working else 'repair']={'examples':len(subset),'targets':targets,'target_ce':total_loss/targets}
   return result
  baseline=evaluate(data['heldout']);torch.cuda.reset_peak_memory_stats();records=[];inputs=targets=0;train_begin=time.monotonic();torch.cuda.synchronize()
  print(json.dumps({'stage':'exact-init','initial_tensor_matches':224,'physical_parameters':1009856512,'baseline':baseline}),flush=True)
  for step in range(data['steps_cap']):
   if time.monotonic()-train_begin>=data['train_seconds_cap'] or datetime.now(timezone.utc).isoformat()>='2026-12-03T01:11:30':break
   row=data['train'][step%len(data['train'])];assert len(row['input_ids'])<=1024;model.train();optimizer.zero_grad(set_to_none=True);optimizer.param_groups[0]['lr']=data['lr']*min(1.,(step+1)/8)
   torch.cuda.synchronize();tick=time.perf_counter()
   with torch.autocast('cuda',dtype=torch.bfloat16,cache_enabled=False):loss=objective(row)
   loss.backward();gradient_count=sum(parameter.numel() for parameter in model.parameters() if parameter.grad is not None)
   if gradient_count!=1009856512:raise RuntimeError('Missing full-weight gradient tensors')
   norm=float(torch.nn.utils.clip_grad_norm_(model.parameters(),1.,foreach=False,error_if_nonfinite=True));optimizer.step();torch.cuda.synchronize();elapsed=time.perf_counter()-tick
   if not torch.isfinite(loss):raise RuntimeError('Non-finite loss')
   inputs+=len(row['input_ids']);targets+=row['target_tokens'];record={'step':step+1,'id':row['id'],'working':row['working'],'loss':float(loss.detach()),'gradient_norm':norm,'seconds':elapsed,'input_tokens':len(row['input_ids']),'target_tokens':row['target_tokens']};records.append(record)
   if step<2 or (step+1)%16==0:print(json.dumps({'stage':'train','record':record,'peak_allocated':torch.cuda.max_memory_allocated()}),flush=True)
   if step==1:save(a.out/'throughput-preflight.json',{'actual_steps':2,'records':records,'peak_allocated_bytes':torch.cuda.max_memory_allocated(),'free_total':torch.cuda.mem_get_info(),'full_gradient_parameters':gradient_count})
  if not records:raise RuntimeError('No optimizer step fit the fixed deadline')
  optimizer.zero_grad(set_to_none=True);terminal=evaluate(data['heldout']);optimizer_seconds=sum(row['seconds'] for row in records)
  save(a.out/'training-receipt.json',{'fixed_terminal_snapshot':True,'steps':len(records),'baseline_heldout':baseline,'terminal_heldout':terminal,'training_records':records,'input_tokens':inputs,'supervised_tokens':targets,'optimizer_seconds':optimizer_seconds,'input_tokens_per_second':inputs/optimizer_seconds,'target_tokens_per_second':targets/optimizer_seconds,'peak_allocated_bytes':torch.cuda.max_memory_allocated(),'peak_reserved_bytes':torch.cuda.max_memory_reserved()})
  names=sorted(initial);groups=[[n for n in names if not n.startswith('model.trunk.')]]+[[n for n in names if n.startswith(f'model.trunk.{index}.')] for index in range(20)]
  shards={};weight_map={};statistics={};fp32_changed=fp16_nonzero=0;max_rounding=0.;export_begin=time.monotonic()
  for index,group in enumerate(groups):
   values={}
   for name in group:
    trained=model.get_parameter(name).detach().cpu().numpy();original=initial[name].numpy();difference=trained-original;delta=difference.astype(np.float16)
    if not np.isfinite(difference).all() or not np.isfinite(delta).all():raise RuntimeError('Non-finite delta')
    changed=int(np.count_nonzero(difference));nonzero=int(np.count_nonzero(delta));rounding=float(np.max(np.abs(difference-delta.astype(np.float32))))
    fp32_changed+=changed;fp16_nonzero+=nonzero;max_rounding=max(max_rounding,rounding);statistics[name]={'shape':list(delta.shape),'fp32_changed':changed,'fp16_nonzero':nonzero,'delta_max_abs':float(np.abs(difference).max()),'fp16_max_abs_error':rounding};values[name]=np.ascontiguousarray(delta)
   filename=f'delta-{index+1:05d}-of-{len(groups):05d}.safetensors';file=a.out/filename;save_file(values,str(file),metadata={'format':'pt'});shards[filename]=sha(file);weight_map.update({name:filename for name in group});print(json.dumps({'stage':'export','shard':filename,'bytes':file.stat().st_size}),flush=True)
  assert len(weight_map)==224 and fp32_changed>0 and fp16_nonzero>0
  transfer={'base_sha256':growth['base_sha256'],'quality_adapter_sha256':growth['adapter_sha256'],'physical01_sha256':partial['sha256'],'initial_growth_sha256':data['growth_sha256'],'initial_tensors':initial_hashes,'shards':shards,'weight_map':weight_map,'delta_dtype':'F16','steps':len(records),'input_tokens':inputs,'supervised_tokens':targets,'fp32_entries_changed':fp32_changed,'fp16_entries_nonzero':fp16_nonzero,'fp16_delta_max_abs_rounding_error':max_rounding,'tensor_statistics':statistics,'initial_parameters':1009856512,'encoded_data_sha256':sha(HERE/'continuation-data.json'),'tensor_count':224,'file_bytes':sum((a.out/name).stat().st_size for name in shards),'delta_rule':'delta_F16 = FP16(trained_FP32 - exact_initial_FP32); reconstruct Node = exact_initial_FP32 + delta_F16.float()','mix_rule':'fixed candidate0.8*main_trained +0.2*(exact_initial +Node_delta); do not merely add0.2*Node_delta to full main update','role':'one fixed continuation, root dev-only80/20 evaluation; no automatic promotion','optimizer_exported':False}
  save(a.out/'transfer.json',transfer);save(a.out/'manifest.json',transfer)
  summary.update(completed=True,steps=len(records),physical_parameters=1009856512,full_gradient_parameters=gradient_count,parameter_dtype='FP32',gradient_dtype='FP32',autocast='BF16/cacheFalse',checkpointing='all20blocks and target-only head, nonreentrant',optimizer='Adafactor',lr=data['lr'],throughput=inputs/optimizer_seconds,optimizer_seconds=optimizer_seconds,peak_allocated_bytes=torch.cuda.max_memory_allocated(),peak_reserved_bytes=torch.cuda.max_memory_reserved(),baseline_heldout=baseline,terminal_heldout=terminal,delta_bytes=transfer['file_bytes'],fp32_entries_changed=fp32_changed,fp16_entries_nonzero=fp16_nonzero,transfer_sha256=sha(a.out/'transfer.json'),export_seconds=time.monotonic()-export_begin,device=torch.cuda.get_device_name(0),torch=torch.__version__,hip=torch.version.hip)
 except Exception as error:
  summary.update(error_type=type(error).__name__,error=str(error),traceback=traceback.format_exc()[-5000:]);print(traceback.format_exc(),flush=True)
 finally:
  summary.update(worker_seconds=time.monotonic()-begin,ended_utc=datetime.now(timezone.utc).isoformat(),worker_sha256=sha(Path(__file__)));save(a.out/'receipt.json',summary);print(json.dumps(summary,default=str),flush=True)
if __name__=='__main__':main()
