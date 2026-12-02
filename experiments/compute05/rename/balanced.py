import os
"""Independent posthoc positional-balance check, fixed before loading model."""
from pathlib import Path
import ast,json,random,re,sys,time
from probe import make,HERE,MODEL,ROOT
sys.path.insert(0,os.environ.get('ORRERY_SOURCE_ROOT',str(Path(__file__).resolve().parents[3])))

def transform(c,names,candidate=None):
 p,target=make(c['family'],names,c['variant'])
 if c['reverse_declaration']:
  p=p.replace('('+', '.join(names)+')','('+', '.join(reversed(names))+')',1)
 if candidate is None:return p,target
 suffix=''
 if c['family']in ['larger','smaller','fallback','first_truthy']:suffix='\n  return '+names[1]
 return p+' '+candidate+suffix+'\n'
def main():
 cases=[dict(c)for c in json.loads((HERE/'cases.json').read_text())if c['split']=='confirmation']
 for c in cases:c['reverse_declaration']=int(c['id'].rsplit('-',1)[-1])%2==0
 correctpos=[int(c['target_role'])^(int(c['reverse_declaration']))for c in cases]
 assert sum(correctpos)==40
 for c in cases:
  source,target=make(c['family'],c['names'],1)
  suffix='\n  return '+c['names'][1]if c['family']in ['larger','smaller','fallback','first_truthy']else''
  base={};exec(source+' '+target+suffix,{'__builtins__':{}},base)
  inputs=[(2,5),(7,3),(-4,2)]
  if c['family']=='fallback':inputs.append((5,None))
  hits=[]
  for candidate in c['names']:
   child={};exec(transform(c,c['names'],candidate),{'__builtins__':{}},child)
   if all(child['resolve'](*(reversed(x)if c['reverse_declaration']else x))==base['resolve'](*x)for x in inputs):hits.append(candidate)
  assert hits==[target]
 protocol={'posthoc':True,'why':'Initial confirmation targets favored declaration position0 in60/80; this check flips declarations on half each family. Same recipes and spellings, further diagnostic only.','target_declaration_position_counts':[40,40],'cases':80,'methods':['plain fullvocab','plain candidate','fiveview arithmetic fullvocab','fiveview candidate'],'no_tuning':True}
 (HERE/'balanced-protocol.json').write_text(json.dumps(protocol,indent=2),encoding='utf8')
 import torch
 from transformers import PreTrainedTokenizerFast
 from orrery.modeling_orrery import OrreryForCausalLM,set_attention_backend
 torch.set_num_threads(1);t=PreTrainedTokenizerFast.from_pretrained(MODEL,local_files_only=True)
 m=OrreryForCausalLM.from_pretrained(MODEL,local_files_only=True,dtype=torch.bfloat16).cuda().eval();set_attention_backend(m,'cudnn')
 rows=[];started=time.perf_counter()
 for c in cases:
  original=[t.encode(' '+n,add_special_tokens=False)[0]for n in c['names']];probs=[]
  for v,names in enumerate(c['views']):
   prefix,target=transform(c,names);ids=[t.bos_token_id]+t.encode(prefix,add_special_tokens=False)
   with torch.inference_mode():p=m(torch.tensor([ids],device='cuda'),use_cache=False).logits[0,-1].float().softmax(-1)
   actual=[t.encode(' '+n,add_special_tokens=False)[0]for n in names];mapped=p.clone()
   if v:
    for a,b in zip(original,actual):mapped[a]=p[b];mapped[b]=p[a]
   probs.append(mapped)
  mean=torch.stack(probs).mean(0);target=original[c['target_role']]
  rows.append({'id':c['id'],'family':c['family'],'reverse_declaration':c['reverse_declaration'],'plain':int(probs[0].argmax())==target,'scope_plain':int(probs[0][original].argmax())==c['target_role'],'ensemble_full':int(mean.argmax())==target,'ensemble_scope':int(mean[original].argmax())==c['target_role']})
 torch.cuda.synchronize()
 summary={'cases':80,'posthoc':True,'seconds':time.perf_counter()-started,**{k:sum(r[k]for r in rows)for k in ['plain','scope_plain','ensemble_full','ensemble_scope']},'first_parameter_heuristic':40}
 (HERE/'balanced-results.jsonl').write_text(''.join(json.dumps(r)+'\n'for r in rows),encoding='utf8');(HERE/'balanced-summary.json').write_text(json.dumps(summary,indent=2),encoding='utf8');print(json.dumps(summary),flush=True)
if __name__=='__main__':main()
