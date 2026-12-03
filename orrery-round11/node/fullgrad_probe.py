"""Disposable full-gradient 1.01B Adafactor scaling probe; no weight export."""
from pathlib import Path
import argparse,hashlib,importlib,json,os,sys,time,traceback
from datetime import datetime,timezone
os.environ.update(HIP_VISIBLE_DEVICES='1',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',HF_HUB_OFFLINE='1',TOKENIZERS_PARALLELISM='false')
HERE=Path(__file__).resolve().parent
def sha(path):
 with Path(path).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()
def save(path,value):path.write_text(json.dumps(value,indent=2,default=str)+'\n',encoding='utf8')
def main():
 p=argparse.ArgumentParser();p.add_argument('--model',type=Path,required=True);p.add_argument('--manifest',type=Path,required=True);p.add_argument('--adapter',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
 if a.out.exists():raise FileExistsError(a.out)
 started=time.monotonic();receipt={'completed':False,'started_utc':datetime.now(timezone.utc).isoformat(),'persisted_weights':False,'selected_patch_untouched':True}
 try:
  import numpy as np,torch
  from torch import nn
  from safetensors.numpy import load_file
  from transformers import AutoModelForCausalLM
  torch.set_num_threads(2);torch.manual_seed(110319)
  if '9060 XT' not in torch.cuda.get_device_name(0):raise RuntimeError('Wrong GPU')
  free,total=torch.cuda.mem_get_info()
  if free<12*1024**3:raise RuntimeError('GPU busy')
  data=json.loads((HERE/'fullgrad-input.json').read_text(encoding='utf8'));fingerprints=json.loads((HERE/'fullgrad-baseline-fingerprints.json').read_text(encoding='utf8'))
  package=json.loads(a.manifest.read_text(encoding='utf8'))
  for name,info in package['files'].items():
   if sha(a.model/name)!=info['sha256']:raise ValueError('Resident model changed')
  growth=data['growth'];assert growth['partial_updates']==[] and growth['new_parameters']==1009856512
  assert sha(a.adapter)==growth['adapter_sha256'] and package['files']['model.safetensors']['sha256']==growth['base_sha256']
  receipt.update(base_sha256=growth['base_sha256'],R08_sha256=growth['adapter_sha256'],root_growth_sha256=data['root_growth_sha256'],root_probe_sha256=data['root_probe_sha256'],input_sha256=sha(HERE/'fullgrad-input.json'))
  net=AutoModelForCausalLM.from_pretrained(a.model,local_files_only=True,trust_remote_code=True,dtype=torch.float32).cpu();net.tie_weights()
  adapter=load_file(str(a.adapter));mapping=np.arange(9216)%4096;copy_index=np.arange(9216)//4096;triples=mapping<1024
  fractions=np.where(copy_index==0,np.where(triples,.5,.75),np.where(copy_index==1,np.where(triples,.375,.25),.125)).astype(np.float32)
  consumed=set()
  for name in fingerprints['tensors']:
   parameter=net.get_parameter(name);weight=parameter.detach().numpy();prefix=name.removesuffix('.weight');aa,bb=prefix+'.lora_A',prefix+'.lora_B';changed=False
   if aa in adapter:weight=weight+adapter[bb]@adapter[aa];consumed.update([aa,bb]);changed=True
   if name.endswith(('.ffn.ffn.gate_proj.weight','.ffn.ffn.up_proj.weight')):weight=np.take(weight,mapping,axis=0);changed=True
   elif name.endswith('.ffn.ffn.down_proj.weight'):weight=np.take(weight,mapping,axis=1)*fractions;changed=True
   if changed:
    owner,leaf=name.rsplit('.',1);module=net.get_submodule(owner);setattr(module,leaf,nn.Parameter(torch.from_numpy(np.ascontiguousarray(weight))))
    if isinstance(module,nn.Linear):module.out_features,module.in_features=weight.shape
  assert consumed==set(adapter)
  net.config.intermediate_size=9216;net.config.shared_expert_intermediate_size=9216;net.tie_weights()
  matches=0;max_sample_delta=0.;mismatched=[]
  for name,expected in fingerprints['tensors'].items():
   values=net.get_parameter(name).detach().contiguous().numpy();assert list(values.shape)==expected['shape'] and values.dtype==np.float32
   actual=hashlib.sha256(memoryview(values).cast('B')).hexdigest()
   if actual==expected['sha256']:matches+=1
   else:mismatched.append(name)
   for position,value in zip(expected['sample_positions'],expected['sample_values']):max_sample_delta=max(max_sample_delta,abs(float(values.reshape(-1)[position])-value))
  if max_sample_delta>1e-5:raise ValueError('Baseline reconstruction drift exceeds1e-5')
  receipt.update(root_checkpoint_tensor_matches=matches,root_checkpoint_tensor_count=len(fingerprints['tensors']),root_checkpoint_sample_max_abs_delta=max_sample_delta,nonmatching_tensors=mismatched,checkpoint_identity='Exact component identities and root NumPy growth recipe; tensor fingerprints report bitwise match or numeric drift')
  count=sum(parameter.numel() for parameter in net.parameters());assert count==1009856512
  net=net.to('cuda');net.requires_grad_(True).train();net.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
  module=importlib.import_module(net.__class__.__module__);module.set_attention_backend(net,'auto')
  optimizer=torch.optim.Adafactor(net.parameters(),lr=.00035,foreach=False)
  batch={key:torch.tensor([data[key]],device='cuda',dtype=torch.long) for key in ['input_ids','labels']};batch['attention_mask']=torch.ones_like(batch['input_ids'])
  assert len(data['input_ids'])==264 and data['target_tokens']==30
  sys.path.insert(0,str(HERE));from fullgrad_math import sequence_logprobs
  probe=net.model.trunk[19].ffn.ffn.gate_proj.weight;positions=torch.linspace(0,probe.numel()-1,32,device='cuda',dtype=torch.long);original=probe.detach().reshape(-1)[positions].clone()
  torch.cuda.synchronize();load_seconds=time.monotonic()-started;torch.cuda.reset_peak_memory_stats();records=[]
  for step in range(4):
   if time.monotonic()-started>240:raise RuntimeError('Bounded probe time exhausted')
   optimizer.zero_grad(set_to_none=True);torch.cuda.synchronize();tic=time.perf_counter()
   with torch.autocast('cuda',dtype=torch.bfloat16,cache_enabled=False):loss=-sequence_logprobs(net,batch,64).sum()/data['target_tokens']
   loss.backward();gradient_count=sum(parameter.numel() for parameter in net.parameters() if parameter.grad is not None)
   if gradient_count!=count:raise RuntimeError('Some dense parameters have no gradient tensor')
   if any(parameter.grad.dtype!=torch.float32 for parameter in net.parameters() if parameter.grad is not None):raise RuntimeError('Gradient dtype not FP32')
   norm=float(torch.nn.utils.clip_grad_norm_(net.parameters(),1.,foreach=False,error_if_nonfinite=True));optimizer.step();torch.cuda.synchronize()
   if not torch.isfinite(loss):raise RuntimeError('Non-finite loss')
   record={'step':step+1,'warmup':step==0,'loss':float(loss.detach()),'gradient_norm':norm,'parameters_with_grad':gradient_count,'seconds':time.perf_counter()-tic};records.append(record);print(json.dumps(record),flush=True)
  change=float((probe.detach().reshape(-1)[positions]-original).norm())
  if change==0:raise RuntimeError('Optimizer left sampled weights unchanged')
  receipt.update(completed=True,device=torch.cuda.get_device_name(0),torch=torch.__version__,hip=torch.version.hip,physical_parameters=count,parameters_with_grad=gradient_count,parameter_dtype='FP32',gradient_dtype='FP32',autocast='BF16, cache_enabled=False',gradient_checkpointing='nonreentrant across all20blocks and target-only head',optimizer='torch.optim.Adafactor',optimizer_defaults=optimizer.defaults,attention_backend='native auto; no experimental ROCm flag',input_tokens=264,supervised_tokens=30,warmup_steps=1,measured_steps=3,records=records,mean_measured_step_seconds=sum(row['seconds'] for row in records[1:])/3,sampled_gate_weight_l2_change=change,peak_allocated_bytes=torch.cuda.max_memory_allocated(),peak_reserved_bytes=torch.cuda.max_memory_reserved(),load_and_reconstruction_seconds=load_seconds,initial_free_bytes=free,total_gpu_bytes=total)
 except Exception as error:
  receipt.update(error_type=type(error).__name__,error=str(error),traceback=traceback.format_exc()[-5000:],stop_reason='One bounded probe failed; no reset or repeat is authorized for OOM/unsupported full-gradient capacity')
 finally:
  receipt.update(worker_seconds=time.monotonic()-started,ended_utc=datetime.now(timezone.utc).isoformat(),worker_sha256=sha(Path(__file__)))
  save(a.out,receipt);print(json.dumps(receipt,default=str),flush=True)
if __name__=='__main__':main()
