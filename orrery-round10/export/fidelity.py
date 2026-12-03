"""Fresh sealed prefixes: native FP32 Torch CPU versus actual pinned GGUF CPU DLL."""
from pathlib import Path
import gc,hashlib,importlib.util,json,os,sys,time
os.environ.update(OMP_NUM_THREADS='2',MKL_NUM_THREADS='2')
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent.parent
def sha(path):
 with Path(path).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()
def save(name,value):(HERE/name).write_text(json.dumps(value,indent=2,ensure_ascii=False)+'\n',encoding='utf8')

def main():
 print('STAGE import',flush=True)
 import numpy as np
 import torch
 from transformers import PreTrainedTokenizerFast
 print('STAGE dependencies',flush=True)
 from export_model import SOURCE,BASE,ADAPTER,BASE_SHA,ADAPTER_SHA
 torch.set_num_threads(2);torch.set_num_interop_threads(1);torch.manual_seed(100921)
 sys.path.insert(0,str(SOURCE))
 from orrery.modeling_orrery import OrreryForCausalLM,set_attention_backend
 from orrery.posttrain_code import configure_chat_tokenizer,conversation_token_ids
 print('STAGE model-source',flush=True)
 spec=importlib.util.spec_from_file_location('r06',ROOT/'repair-round06/experiment.py');old=importlib.util.module_from_spec(spec);spec.loader.exec_module(old)
 tok=configure_chat_tokenizer(PreTrainedTokenizerFast.from_pretrained(BASE,local_files_only=True),True)
 print('STAGE tokenizer',flush=True)
 prefixes=[
  '<bos>def successor(value):\n    return value +',
  '<bos>def clamp(x, lo, hi):\n    return max(lo, min(x,',
  '<bos>from collections import Counter\ncounts = Counter(["pear", "pear", "plum"])\ncounts[',
  '<bos>def only_even(values):\n    return [item for item in values if item % 2 ==',
  '<bos>def safe_divide(top, bottom):\n    if bottom == 0:\n        return None\n    return',
  '<bos>const total = values.reduce((acc, value) => acc + value,',
  '<bos>SELECT category, COUNT(*) FROM inventory GROUP BY',
  '<bos>$items = @(3, 7, 9)\n$items | Where-Object { $_ -gt',
  '<bos>def greet(person):\n    """Return a friendly greeting."""\n    return f"Hello, {',
  '<bos># Unicode names and literals remain byte-level BPE\nlabel = "café λ"\nprint(',
  '<bos>def sorted_unique(items):\n    seen = set()\n    answer = []\n    for item in sorted(items):\n        if item not in seen:\n            seen.add(item)\n            answer.append(item)\n    return',
  '<bos>if ready and not cancelled:\n\tresult = worker.run()\nelse:\n\tresult =',
 ]
 chats=[
  [{'role':'system','content':'You are Orrery, a careful coding assistant.'},{'role':'user','content':'Write a Python function that doubles an integer.'}],
  [{'role':'user','content':'Inspect the helper before changing its boundary check.'},{'role':'assistant','content':'{"tool":"read","path":"helper.py"}'},{'role':'tool','content':'{"tool":"read","ok":true,"stdout":"def active(age):\\n    return age > 18\\n"}'}],
  [{'role':'user','content':'Explain how Python bisect_right treats duplicate values.'}],
  [{'role':'user','content':'Return only a JSON object with a boolean field named ready.'}],
 ]
 prefixes += [tok.apply_chat_template(m,tokenize=False,add_generation_prompt=True) for m in chats]
 ids=[tok.encode(text,add_special_tokens=False) for text in prefixes]
 assert all(0<len(x)<512 and x[0]==tok.bos_token_id for x in ids)
 dataset={'schema':'orrery-gguf-fresh-prefixes-v1','seed':100921,'no_model_scores_used_for_construction':True,
   'records':[{'id':f'fresh-{i:02d}','text':text,'token_ids':tokens} for i,(text,tokens) in enumerate(zip(prefixes,ids))]}
 seal=HERE/'fresh-prefixes.json'
 if seal.exists():assert json.loads(seal.read_text(encoding='utf8'))==dataset
 else:save('fresh-prefixes.json',dataset)
 assert sha(BASE/'model.safetensors')==BASE_SHA and sha(ADAPTER)==ADAPTER_SHA
 print('STAGE sealed-prefixes',flush=True)
 timings={};tic=time.monotonic()
 model=OrreryForCausalLM.from_pretrained(BASE,dtype=torch.float32,local_files_only=True).cpu().eval();model.tie_weights();set_attention_backend(model,'math');old.apply_adapter(model,ADAPTER)
 timings['torch_load_seconds']=time.monotonic()-tic
 print('STAGE torch-loaded',flush=True)
 @torch.inference_mode()
 def logits(tokens):return model(torch.tensor([tokens]),use_cache=False,logits_to_keep=1).logits[0,-1].float().numpy().copy()
 @torch.inference_mode()
 def greedy(tokens,count=12):
  values=torch.tensor([tokens]);cache=None;out=[]
  for _ in range(count):
   result=model(values,past_key_values=cache,use_cache=True,logits_to_keep=1);token=int(result.logits[0,-1].argmax());out.append(token)
   cache=result.past_key_values;values=torch.tensor([[token]])
  return out
 tic=time.monotonic();native=np.stack([logits(x) for x in ids]);native_greedy={str(i):greedy(ids[i]) for i in [0,4,12,13]};timings['native_torch_seconds']=time.monotonic()-tic
 print('STAGE native-scored',flush=True)
 # Retain the native output head; this merge touches only the trained projections.
 count=0
 with torch.no_grad():
  for name,layer in list(model.named_modules()):
   if not(hasattr(layer,'lora_A') and hasattr(layer,'lora_B')):continue
   owner,leaf=name.rsplit('.',1);merged=torch.nn.Linear(layer.in_features,layer.out_features,bias=layer.bias is not None,dtype=torch.float32)
   merged.weight.copy_(layer.weight+layer.scale*(layer.lora_B@layer.lora_A))
   if layer.bias is not None:merged.bias.copy_(layer.bias)
   setattr(model.get_submodule(owner),leaf,merged);count+=1
 assert count==80
 merged_logits=np.stack([logits(x) for x in ids]);merged_greedy={str(i):greedy(ids[i]) for i in [0,4,12,13]}
 # Independent raw reference is captured directly from final native norm/head.
 with torch.inference_mode():
  raw=np.stack([model.lm_head(model.model(torch.tensor([x]),use_cache=False).last_hidden_state[:,-1])[0].numpy().copy() for x in ids])
 np.savez_compressed(HERE/'torch-reference.npz',native=native,merged=merged_logits,raw=raw)
 print('STAGE merged-scored',flush=True)
 del model;gc.collect()
 from llama_cpu import LlamaCPU,RUNTIME,softcap
 tic=time.monotonic()
 with LlamaCPU(HERE/'orrery-538m-r08-line-f16.gguf') as loader:
  timings['gguf_load_seconds']=time.monotonic()-tic
  token_checks=[loader.tokenize(text)==tokens for text,tokens in zip(prefixes,ids)]
  assert all(token_checks),'Actual loader tokenizer differs'
  tic=time.monotonic();actual=np.stack([loader.logits(x,correct=False) for x in ids]);timings['gguf_prefill_seconds']=time.monotonic()-tic
  corrected=softcap(actual)
  actual_greedy={str(i):loader.greedy(ids[i],correct=True) for i in [0,4,12,13]}
  raw_greedy={str(i):loader.greedy(ids[i],correct=False) for i in [0,4,12,13]}
  (HERE/'actual-loader.log').write_text(''.join(loader.logs),encoding='utf8');cpu_backend=loader.cpu_backend
 np.savez_compressed(HERE/'gguf-reference.npz',raw=actual,corrected=corrected)
 def stats(a,b):
  a=np.asarray(a,dtype=np.float64);b=np.asarray(b,dtype=np.float64);difference=a-b
  def lp(x):
   shifted=x-x.max(1,keepdims=True);return shifted-np.log(np.exp(shifted).sum(1,keepdims=True))
  la,lb=lp(a),lp(b);p=np.exp(la);q=np.exp(lb)
  return {'cases':len(a),'top1_same':int((a.argmax(1)==b.argmax(1)).sum()),'max_abs_logit_error':float(abs(difference).max()),'rmse_logits':float(np.sqrt(np.mean(difference**2))),
   'mean_KL_nats':float((p*(la-lb)).sum(1).mean()),'max_probability_error':float(abs(p-q).max()),
   'top1_tied_rows_left':int(sum((row==row.max()).sum()>1 for row in a)),'top1_tied_rows_right':int(sum((row==row.max()).sum()>1 for row in b))}
 receipt={'completed':True,'device':'CPU','threads':2,'torch_dtype':'float32','gguf_weights':'F16; norms F32; loop affine folded; separate preserved output head',
  'kv_cache':'F32 in llama, F32 in Torch','prefixes_sha256':sha(seal),'artifact_sha256':sha(HERE/'orrery-538m-r08-line-f16.gguf'),
  'runtime':'Prism b12128/d7b289683','runtime_dll_sha256':sha(RUNTIME/'llama.dll'),'runtime_header_sha256':sha(HERE/'llama-release.h'),'cpu_backend':cpu_backend,
  'native_vs_merged_torch':stats(native,merged_logits),'raw_loader_vs_uncapped_merged_torch':stats(raw,actual),
  'raw_loader_vs_native_softcapped_torch':stats(native,actual),'corrected_loader_vs_native_torch':stats(native,corrected),
  'tokenizer_exact_cases':sum(token_checks),'greedy':{'prefix_indices':[0,4,12,13],'new_tokens_each':12,'native':native_greedy,'merged':merged_greedy,'gguf_corrected':actual_greedy,'gguf_raw':raw_greedy,
  'native_equals_merged':native_greedy==merged_greedy,'native_equals_corrected_gguf':native_greedy==actual_greedy,'raw_equals_corrected_gguf':raw_greedy==actual_greedy},
  'timings':timings,'runtime_exact_single_file':False,'corrected_runtime_mathematics':'float32 30*tanh(raw_logits/30), before all sampling/probability operations; remaining measured F16/numerical approximation'}
 save('fidelity-receipt.json',receipt);print(json.dumps(receipt))
if __name__=='__main__':main()
