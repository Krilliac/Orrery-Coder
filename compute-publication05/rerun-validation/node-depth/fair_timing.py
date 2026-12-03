import os
"""Measurement-only correction with identical last-token output heads."""
from pathlib import Path
import os,sys,time,json,statistics,hashlib
os.environ.update(HIP_VISIBLE_DEVICES='1',HF_HUB_OFFLINE='1',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',TOKENIZERS_PARALLELISM='false')
sys.path.insert(0,os.environ['ORRERY_SOURCE_ROOT'])
import torch
from orrery.eval_downstream import load_model
HERE=Path(__file__).resolve().parent
class EarlyExit(Exception):pass
def main():
 torch.set_num_threads(2)
 assert '9060' in torch.cuda.get_device_name(0)
 output=HERE/'fair-timing.json'
 if output.exists():raise FileExistsError(output)
 fixed=json.loads((HERE/'freeze.json').read_text());assert(fixed['selected_depth'],fixed['alpha'])==(9,1.0)
 state=Path(os.environ['ORRERY_STATE'])
 with state.open('rb')as f:assert hashlib.file_digest(f,'sha256').hexdigest()==fixed['model_state_sha256']
 model,_=load_model(None,state,None);model=model.to('cuda',torch.bfloat16).eval()
 rows=[json.loads(s)for s in(HERE/'confirmation.jsonl').read_text().splitlines()if s][:8]
 width=max(len(r['input_ids'])for r in rows)
 ids=torch.zeros((8,width),dtype=torch.long,device='cuda');mask=torch.zeros_like(ids)
 for i,row in enumerate(rows):t=torch.tensor(row['input_ids'],device='cuda');ids[i,-len(t):]=t;mask[i,-len(t):]=1
 cap=float(model.config.logit_softcap)
 def head(h):
  logits=model.lm_head(h)
  return cap*torch.tanh(logits/cap)if cap>0 else logits
 cache={};active=False
 def previous(mod,args,out):
  if active:cache[7]=(out[0]if isinstance(out,tuple)else out)[:,-1]
 def stop(mod,args,out):
  if active:cache[9]=(out[0]if isinstance(out,tuple)else out)[:,-1];raise EarlyExit()
 hooks=[model.model.trunk[6].register_forward_hook(previous),model.model.trunk[8].register_forward_hook(stop)]
 def forward(truncate):
  nonlocal active
  active=truncate
  if truncate:
   try:model.model(input_ids=ids,attention_mask=mask,use_cache=False)
   except EarlyExit:pass
   return head(model.model.norm(cache[9]+cache[9]-cache[7]))
  return head(model.model(input_ids=ids,attention_mask=mask,use_cache=False).last_hidden_state[:,-1])
 records=[]
 with torch.inference_mode():
  a=forward(False);active=False;native=model(input_ids=ids,attention_mask=mask,use_cache=False).logits[:,-1]
  parity={'max_delta':float((a-native).abs().max()),'argmax_equal':bool(torch.equal(a.argmax(-1),native.argmax(-1))),'dtype':str(a.dtype),'native_dtype':str(native.dtype)}
  assert parity['argmax_equal'] and parity['max_delta']<.13
  fast=forward(True);fast_ids=fast.argmax(-1).tolist()
  old=json.loads((HERE/'results.json').read_text())
  assert fast_ids==[p['pred']for p in old['confirmation_predictions']['9/1.0'][:8]]
  for _ in range(5):forward(False);forward(True)
  torch.cuda.synchronize()
  for block in range(5):
   order=[False,True]if block%2==0 else[True,False]
   for truncate in order:
    gpu_start=torch.cuda.Event(enable_timing=True);gpu_end=torch.cuda.Event(enable_timing=True)
    torch.cuda.synchronize();started=time.perf_counter();gpu_start.record()
    for _ in range(10):forward(truncate)
    gpu_end.record();torch.cuda.synchronize();wall=(time.perf_counter()-started)/10
    records.append({'block':block,'method':'truncated9_alpha1'if truncate else'full16_last_head','wall_seconds':wall,'gpu_seconds':gpu_start.elapsed_time(gpu_end)/10000})
 for h in hooks:h.remove()
 full=[r['wall_seconds']for r in records if r['method']=='full16_last_head'];fast=[r['wall_seconds']for r in records if r['method']=='truncated9_alpha1']
 result={'complete':True,'measurement_only':True,'parameters':sum(p.numel()for p in model.parameters()),'device':torch.cuda.get_device_name(0),'torch':torch.__version__,
         'both_project_final_position_only':True,'output_head_dtype':str(a.dtype),'softcap':cap,'batch_size':8,'prefix_width':width,'warmups_per_method':5,'blocks':5,'calls_per_block':10,
         'records':records,'full_wall_median_seconds':statistics.median(full),'truncated_wall_median_seconds':statistics.median(fast),'fair_speedup':statistics.median(full)/statistics.median(fast),
         'full_head_vs_native':parity,'truncated_matches_previous_policy':True,'original_timing_preserved':True,'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
 output.write_text(json.dumps(result,indent=2)+'\n',encoding='utf8');print(json.dumps(result))
if __name__=='__main__':main()
