"""Exact-checkpoint proposals on the private Node1 GPU; no execution scoring."""
from pathlib import Path
from datetime import datetime,timezone
import argparse,hashlib,json,os,sys,time,importlib
START=time.monotonic()
os.environ.update(HF_HUB_OFFLINE='1',HF_HUB_DISABLE_PROGRESS_BARS='1',TOKENIZERS_PARALLELISM='false',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
HERE=Path(__file__).resolve().parent
def sha(p):
 with p.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def utc():return datetime.now(timezone.utc).isoformat()
def main():
 p=argparse.ArgumentParser();p.add_argument('--tag',choices=['dryrun','eval','concurrent','latency'],required=True);p.add_argument('--public',default='prepared-public.json');p.add_argument('--limit',type=int,default=0);p.add_argument('--out',type=Path,required=True);p.add_argument('--samples',type=int,choices=[1,3]);args=p.parse_args()
 out=args.out;out.mkdir(parents=True,exist_ok=False)
 public=HERE/args.public;rows=json.loads(public.read_text(encoding='utf8'))
 if args.tag in ('eval','latency'):
  protocol=json.loads((HERE/'eval/protocol.json').read_text(encoding='utf8'))
  if sha(public)!=protocol['prepared_public_sha256']:raise ValueError('Prepared public input differs from the sealed protocol')
 if args.tag=='latency':
  rows=[row for row in rows if not row.get('family','').startswith('control')][:6]
 elif args.limit:rows=rows[:args.limit]
 samples=args.samples or (1 if args.tag=='latency'else 3)
 begin_utc=utc();loadstart=time.monotonic()
 import torch
 from transformers import AutoModelForCausalLM,PreTrainedTokenizerFast
 torch.set_num_threads(1)
 assert torch.cuda.is_available()
 mpath=Path(os.environ['ORRERY_MODEL']);expected=json.loads((HERE/'model-manifest.json').read_text())
 for name,identity in expected['files'].items():
  f=mpath/name
  if f.stat().st_size!=identity['bytes']or sha(f)!=identity['sha256']:raise ValueError('Model bytes changed '+name)
 model=AutoModelForCausalLM.from_pretrained(mpath,local_files_only=True,trust_remote_code=True,dtype=torch.float32).to('cuda').eval();model.tie_weights()
 token=PreTrainedTokenizerFast.from_pretrained(mpath,local_files_only=True)
 assert token.chat_template and all(x in token.get_vocab()for x in ['<|im_start|>','<|im_end|>','<|tool|>'])
 module=importlib.import_module(model.__class__.__module__)
 backend_blocks=module.set_attention_backend(model,'auto')
 parameters=sum(v.numel()for v in model.parameters());assert parameters==537997312
 load_seconds=time.monotonic()-loadstart;eos=[token.eos_token_id,token.convert_tokens_to_ids('<|im_end|>')]
 generation_start=time.monotonic();task_times=[]
 def sample(ids,n,temp,seed):
  torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
  batch=torch.tensor([ids]*n,dtype=torch.long,device='cuda');mask=torch.ones_like(batch)
  opts=dict(max_new_tokens=160,do_sample=temp>0,eos_token_id=eos,pad_token_id=token.pad_token_id,use_cache=True)
  if temp:opts.update(temperature=temp,top_p=.95)
  torch.cuda.synchronize();start=time.perf_counter()
  with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):out=model.generate(input_ids=batch,attention_mask=mask,**opts)
  torch.cuda.synchronize();duration=time.perf_counter()-start;answers=[]
  for seq in out[:,len(ids):].cpu().tolist():
   end=next((i+1 for i,k in enumerate(seq)if k in eos),len(seq));seq=seq[:end]
   answers.append(dict(text=token.decode(seq,skip_special_tokens=True).strip(),tokens=len(seq),token_ids=seq))
  return answers,duration
 with(out/'candidates.jsonl').open('x',encoding='utf8')as stream:
  for index,row in enumerate(rows):
   if time.monotonic()-generation_start>1000:raise TimeoutError('Bounded generation interval')
   ids=token.apply_chat_template(row['messages'],tokenize=True,add_generation_prompt=True,return_dict=False)
   if len(ids)+160>2048:raise ValueError('Prompt exceeds native context')
   task_utc=utc();t=time.monotonic();a,tg=sample(ids,1,0.,57091+index*7);b,ts=sample(ids,samples,.8,77091+index*7);candidates=a+b
   rankstart=time.monotonic()
   for candidate in candidates:
    tail=candidate['token_ids'];full=ids+tail
    with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
     z=model(input_ids=torch.tensor([full],device='cuda'),use_cache=False).logits[0,len(ids)-1:-1].float()
     likelihood=z.log_softmax(-1).gather(-1,torch.tensor(tail,device='cuda').unsqueeze(-1)).mean()
    candidate['mean_log_likelihood']=float(likelihood.cpu())
   torch.cuda.synchronize();elapsed=time.monotonic()-t;task_times.append(elapsed)
   record={'id':row['id'],'family':row['family'],'prompt_tokens':len(ids),'prompt_token_sha256':hashlib.sha256(json.dumps(ids).encode()).hexdigest(),'candidates':candidates,
           'greedy_seconds':tg,'samples_batch_seconds':ts,'likelihood_seconds':time.monotonic()-rankstart,'task_seconds':elapsed,'task_start_utc':task_utc,'task_end_utc':utc(),'generation_elapsed_seconds':time.monotonic()-generation_start}
   stream.write(json.dumps(record,ensure_ascii=False)+'\n');stream.flush();print('TASK',index+1,row['id'],round(elapsed,2),flush=True)
 receipt={'complete':True,'tasks':len(rows),'checkpoint':'round04 sft-new-clean/best','weights_sha256':expected['files']['model.safetensors']['sha256'],'script_sha256':sha(Path(__file__)),
          'prepared_public_sha256':sha(public),'candidates_sha256':sha(out/'candidates.jsonl'),'start_utc':begin_utc,'end_utc':utc(),'load_verify_seconds':load_seconds,
          'generation_seconds':time.monotonic()-generation_start,'process_seconds':time.monotonic()-START,'model_master_dtype':str(next(model.parameters()).dtype),
          'autocast_dtype':'bfloat16','torch':torch.__version__,'hip':torch.version.hip,'device':torch.cuda.get_device_name(0),'attention':'auto','attention_blocks':backend_blocks,
          'parameters':parameters,'peak_allocated_bytes':torch.cuda.max_memory_allocated(),'greedy_seed':57091,'sampling_seed':77091,'seed_stride':7,'samples':samples,'candidates':samples+1,'temperature':.8,'top_p':.95,'max_new_tokens':160}
 (out/'generation.json').write_text(json.dumps(receipt,indent=2)+'\n',encoding='utf8');print('COMPLETE',len(rows),receipt['generation_seconds'],flush=True)
if __name__=='__main__':main()
