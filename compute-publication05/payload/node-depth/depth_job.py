import os
"""Bounded frozen-weight intermediate-depth inference on existing Node1 Orrery."""
from pathlib import Path
import os,time,json,hashlib,sys
os.environ.update(HIP_VISIBLE_DEVICES='1',TOKENIZERS_PARALLELISM='false',HF_HUB_OFFLINE='1',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2')
HERE=Path(__file__).resolve().parent
sys.path.insert(0,os.environ['ORRERY_SOURCE_ROOT'])
import torch
from orrery.eval_downstream import load_model
from transformers import PreTrainedTokenizerFast
START=time.monotonic();LIMIT=START+350
def check():
 if time.monotonic()>LIMIT:raise TimeoutError('Research time limit')
def sha(p):
 with p.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def put(n,j):
 with(HERE/n).open('x',encoding='utf8')as f:json.dump(j,f,indent=2);f.write('\n')
def rows(name):return[json.loads(l)for l in(HERE/name).read_text(encoding='utf8').splitlines()if l]
class EarlyExit(Exception):pass
def main():
 torch.set_num_threads(2)
 if'9060'not in torch.cuda.get_device_name(0):raise RuntimeError('Expected9060')
 seal=json.loads((HERE/'SEALED.json').read_text())
 for key,name in [('dev','dev.jsonl'),('confirmation','confirmation.jsonl')]:assert sha(HERE/name)==seal['splits'][key]['sha256']
 state=Path(os.environ['ORRERY_STATE']);m,metadata=load_model(None,state,None)
 m=m.to('cuda',dtype=torch.bfloat16).eval()
 count=sum(p.numel()for p in m.parameters());blocks=m.model.trunk;n=len(blocks)
 assert n==16 and count==213953536,(n,count)
 tok=PreTrainedTokenizerFast.from_pretrained(os.environ['ORRERY_TOKENIZER'],local_files_only=True)
 assert sha((Path(os.environ['ORRERY_TOKENIZER'])/'tokenizer.json'))==seal['tokenizer_sha256']
 layers={};hooks=[]
 for i,block in enumerate(blocks):
  def capture(mod,args,out,index=i):layers[index]=out[0][:,-1].detach()if isinstance(out,tuple)else out[:,-1].detach()
  hooks.append(block.register_forward_hook(capture))
 settings=[(k,0.0)for k in range(1,n+1)]+[(k,a)for k in range(3,n+1)for a in(.5,1.,2.)]
 def key(s):return str(s[0])+'/'+str(s[1])
 def project(h):
  logits=m.lm_head(m.model.norm(h)).float();cap=float(getattr(m.config,'logit_softcap',0))
  return cap*torch.tanh(logits/cap)if cap>0 else logits
 def batch(rr):
  width=max(len(r['input_ids'])for r in rr)
  ids=torch.full((len(rr),width),tok.pad_token_id or 0,dtype=torch.long,device='cuda');mask=torch.zeros_like(ids)
  for i,r in enumerate(rr):q=torch.tensor(r['input_ids'],dtype=torch.long,device='cuda');ids[i,-len(q):]=q;mask[i,-len(q):]=1
  return ids,mask
 def evaluate(rr,policies,prove=False):
  predictions={key(s):[]for s in policies};parity=[];elapsed=time.monotonic()
  with torch.inference_mode():
   for start in range(0,len(rr),8):
    check();part=rr[start:start+8];ids,mask=batch(part);layers.clear()
    raw=m(input_ids=ids,attention_mask=mask,use_cache=False).logits[:,-1].float()
    final=project(layers[n-1]);delta=(final-raw).abs().max().item()
    if prove:parity.append({'max_delta':delta,'top1_equal':bool(torch.equal(final.argmax(-1),raw.argmax(-1)))})
    assert delta<.13 and torch.equal(final.argmax(-1),raw.argmax(-1)),delta
    for k,a in policies:
     h=layers[k-1]if a==0 else layers[k-1]+a*(layers[k-1]-layers[k-3])
     p=project(h);alltop=p.argmax(-1).tolist()
     for j,r in enumerate(part):
      cand=r['candidate_token_ids'];restricted=cand[int(p[j,cand].argmax())]
      predictions[key((k,a))].append({'id':r['id'],'pred':alltop[j],'restricted':restricted})
  torch.cuda.synchronize()
  scores={}
  for s in policies:
   correct=[p['pred']in r['target_token_ids']for p,r in zip(predictions[key(s)],rr)]
   restricted=[p['restricted']in r['target_token_ids']for p,r in zip(predictions[key(s)],rr)]
   scores[key(s)]={'full_vocab_correct':sum(correct),'restricted_correct':sum(restricted),'tasks':len(rr),'correct':correct,
                   'by_category':{c:{'correct':sum(v for v,r in zip(correct,rr)if r['category']==c),'total':sum(r['category']==c for r in rr)}for c in sorted({r['category']for r in rr})}}
  return scores,predictions,parity,time.monotonic()-elapsed
 dev=rows('dev.jsonl');scores,preds,parity,seconds=evaluate(dev,settings,True)
 selected=max(settings,key=lambda s:(scores[key(s)]['full_vocab_correct'],-s[0],-s[1]))
 put('freeze.json',{'selected_depth':selected[0],'alpha':selected[1],'criterion':'maximum dev full-vocabulary accuracy, ties fewer blocks then smaller alpha','dev_sha256':sha(HERE/'dev.jsonl'),
                    'selection_before_confirmation':True,'baseline_depth':n,'dev_scores':scores,'model_state_sha256':sha(state),'script_sha256':sha(Path(__file__))})
 print('FROZEN',selected,'dev',scores[key(selected)]['full_vocab_correct'],'baseline',scores[key((n,0.0))]['full_vocab_correct'],flush=True)
 confirm=rows('confirmation.jsonl');cs,cp,_,ct=evaluate(confirm,list(dict.fromkeys([(n,0.0),selected])))
 for h in hooks:h.remove()
 k,alpha=selected;last={}
 def stop(mod,args,out):
  if isinstance(out,tuple):out=out[0]
  last[k-1]=out[:,-1]
  if k<n:raise EarlyExit()
 extra=None
 if alpha:
  def previous(mod,args,out):last[k-3]=(out[0]if isinstance(out,tuple)else out)[:,-1]
  extra=blocks[k-3].register_forward_hook(previous)
 handle=blocks[k-1].register_forward_hook(stop)
 ids,mask=batch(confirm[:8])
 def truncated():
  try:m(input_ids=ids,attention_mask=mask,use_cache=False)
  except EarlyExit:pass
  h=last[k-1]if alpha==0 else last[k-1]+alpha*(last[k-1]-last[k-3]);return project(h)
 with torch.inference_mode():
  q=truncated().argmax(-1).tolist();expected=[p['pred']for p in cp[key(selected)][:8]];assert q==expected,(q,expected)
  for _ in range(2):truncated()
  torch.cuda.synchronize();t=time.monotonic()
  for _ in range(10):check();truncated()
  torch.cuda.synchronize();fast=(time.monotonic()-t)/10
 handle.remove()
 if extra:extra.remove()
 with torch.inference_mode():
  for _ in range(2):m(input_ids=ids,attention_mask=mask,use_cache=False)
  torch.cuda.synchronize();t=time.monotonic()
  for _ in range(10):check();m(input_ids=ids,attention_mask=mask,use_cache=False)
  torch.cuda.synchronize();native=(time.monotonic()-t)/10
 put('results.json',{'complete':True,'hardware':torch.cuda.get_device_name(0),'torch':torch.__version__,'hip':torch.version.hip,'parameters':count,'model_metadata':metadata,
                     'selected':{'depth':k,'alpha':alpha},'dev':scores,'confirmation':cs,'confirmation_predictions':cp,'final_layer_native_equivalence':parity,
                     'dev_collection_seconds':seconds,'confirmation_seconds':ct,'runtime':{'batch':8,'prefix_width':ids.shape[-1],'iterations':10,'selected_seconds':fast,'native_seconds':native,'speedup':native/fast,'truncated_top1_equal_on_runtime_batch':True},
                     'wall_seconds':time.monotonic()-START,'peak_vram_bytes':torch.cuda.max_memory_allocated(),'scope':'Single raw next-token probe; no text generation or coding success claim.'})
 print('DONE',k,alpha,cs[key(selected)]['full_vocab_correct'],'baseline',cs[key((n,0.0))]['full_vocab_correct'],'speedup',native/fast,flush=True)
if __name__=='__main__':main()
