import os
"""Full-depth output projection control on fixed local Node1 probes."""
from pathlib import Path
import os,sys,time,json,statistics,hashlib,inspect
os.environ.update(HIP_VISIBLE_DEVICES='1',HF_HUB_OFFLINE='1',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',TOKENIZERS_PARALLELISM='false')
sys.path.insert(0,os.environ['ORRERY_SOURCE_ROOT'])
import torch
from orrery.eval_downstream import load_model
HERE=Path(__file__).resolve().parent
def main():
 torch.set_num_threads(2)
 if'9060'not in torch.cuda.get_device_name(0):raise RuntimeError('WrongGPU')
 dest=HERE/'head-only.json'
 if dest.exists():raise FileExistsError(dest)
 started=time.monotonic();deadline=started+240
 state=Path(os.environ['ORRERY_STATE']);freeze=json.loads((HERE/'freeze.json').read_text())
 with state.open('rb')as f:assert hashlib.file_digest(f,'sha256').hexdigest()==freeze['model_state_sha256']
 m,_=load_model(None,state,None);m=m.to('cuda',torch.bfloat16).eval()
 count=sum(p.numel()for p in m.parameters());assert count==213953536
 rows=[json.loads(l)for name in ['dev.jsonl','confirmation.jsonl']for l in(HERE/name).read_text().splitlines()if l]
 cap=float(m.config.logit_softcap)
 native_keep='logits_to_keep'in inspect.signature(m.forward).parameters
 def batch(rr):
  width=max(len(r['input_ids'])for r in rr);ids=torch.zeros((len(rr),width),dtype=torch.long,device='cuda');mask=torch.zeros_like(ids)
  for i,r in enumerate(rr):v=torch.tensor(r['input_ids'],device='cuda');ids[i,-len(v):]=v;mask[i,-len(v):]=1
  return ids,mask
 def forward(ids,mask,last):
  if last and native_keep:return m(input_ids=ids,attention_mask=mask,use_cache=False,logits_to_keep=1).logits
  if not last:return m(input_ids=ids,attention_mask=mask,use_cache=False).logits
  h=m.model(input_ids=ids,attention_mask=mask,use_cache=False).last_hidden_state[:,-1:]
  q=m.lm_head(h)
  return cap*torch.tanh(q/cap)if cap>0 else q
 parity=[];timings=[]
 with torch.inference_mode():
  for start in range(0,len(rows),8):
   if time.monotonic()>deadline:raise TimeoutError('boundedheadcontrol')
   rr=rows[start:start+8];ids,mask=batch(rr);a=forward(ids,mask,False)[:,-1];b=forward(ids,mask,True)[:,-1]
   top=a.argmax(-1);other=b.argmax(-1);av=a.gather(-1,top[:,None]).squeeze(-1);bv=b.gather(-1,other[:,None]).squeeze(-1)
   aa=a.topk(2,-1).values;bb=b.topk(2,-1).values
   for i,r in enumerate(rr):parity.append({'id':r['id'],'width':ids.shape[-1],'max_delta':float((a[i]-b[i]).abs().max()),'native_top1':int(top[i]),'last_top1':int(other[i]),'top1_equal':bool(top[i]==other[i]),'native_top_ties':int((a[i]==av[i]).sum()),'last_top_ties':int((b[i]==bv[i]).sum()),'native_margin':float(aa[i,0]-aa[i,1]),'last_margin':float(bb[i,0]-bb[i,1])})
  ordered=sorted(rows,key=lambda r:len(r['input_ids']))
  for label,rr in [('short',ordered[:8]),('long',ordered[-8:])]:
   ids,mask=batch(rr)
   for _ in range(5):forward(ids,mask,False);forward(ids,mask,True)
   records=[]
   for block in range(5):
    for last in ([False,True]if block%2==0 else[True,False]):
     torch.cuda.synchronize();t=time.perf_counter()
     for _ in range(10):forward(ids,mask,last)
     torch.cuda.synchronize();seconds=(time.perf_counter()-t)/10
     records.append({'block':block,'method':'last_only'if last else'native_all_positions','seconds':seconds})
   values={k:[r['seconds']for r in records if r['method']==k]for k in ['native_all_positions','last_only']}
   a=forward(ids,mask,False);b=forward(ids,mask,True)
   timings.append({'label':label,'batch':len(rr),'width':ids.shape[-1],'input_ids_sha256':hashlib.sha256(ids.cpu().numpy().tobytes()).hexdigest(),
                   'native_shape':list(a.shape),'last_shape':list(b.shape),'dtype':str(a.dtype),'last_dtype':str(b.dtype),'records':records,
                   'native_median_seconds':statistics.median(values['native_all_positions']),'last_median_seconds':statistics.median(values['last_only']),
                   'speedup':statistics.median(values['native_all_positions'])/statistics.median(values['last_only'])})
 result={'complete':True,'parameters':count,'device':torch.cuda.get_device_name(0),'torch':torch.__version__,'hip':torch.version.hip,
         'implementation':'native logits_to_keep=1'if native_keep else'model.model plus native lm_head/softcap, final position only',
         'native_logits_to_keep_supported':native_keep,'softcap':cap,'all_layers_preserved':True,'parity_cases':len(parity),'argmax_equal':sum(p['top1_equal']for p in parity),
         'max_logit_delta':max(p['max_delta']for p in parity),'native_tied_cases':sum(p['native_top_ties']>1 for p in parity),'last_tied_cases':sum(p['last_top_ties']>1 for p in parity),
         'changed_cases':[p for p in parity if not p['top1_equal']],'timings':timings,'parity':parity,'wall_seconds':time.monotonic()-started,
         'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'no_training_or_gpu_setting_changes':True}
 dest.write_text(json.dumps(result,indent=2)+'\n',encoding='utf8');print(json.dumps({k:v for k,v in result.items()if k not in ['parity','changed_cases']}))
if __name__=='__main__':main()
