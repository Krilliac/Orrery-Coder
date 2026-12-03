"""Evaluation-only B: native Torch+B versus the separately exported actual GGUF."""
from pathlib import Path
import hashlib,importlib.util,inspect,json,os,sys,time
os.environ.update(OMP_NUM_THREADS='2',MKL_NUM_THREADS='2')
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent.parent
BASE_SHA='45a30f84a1ca9146c81aa566f9f41b0435487a283234157b8b8c5ddc51646d84'
ADAPTER_SHA='37b77eb3496f3c5b5fd7ad0984e88bd4bc35c21e2b280e14781f5df3ad168779'
def sha(path):
 with Path(path).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()
def save(name,value):(HERE/name).write_text(json.dumps(value,indent=2,ensure_ascii=False)+'\n',encoding='utf8')
def stats(a,b):
 import numpy as np
 a=a.astype(np.float64);b=b.astype(np.float64)
 def lp(v):
  x=v-v.max(1,keepdims=True);return x-np.log(np.exp(x).sum(1,keepdims=True))
 la,lb=lp(a),lp(b)
 return {'cases':len(a),'top1_same':int((a.argmax(1)==b.argmax(1)).sum()),'max_abs_logit_error':float(abs(a-b).max()),'rmse_logits':float(np.sqrt(np.mean((a-b)**2))),
  'mean_KL_nats':float((np.exp(la)*(la-lb)).sum(1).mean()),'max_probability_error':float(abs(np.exp(la)-np.exp(lb)).max()),
  'top1_tied_rows_native':sum(int((row==row.max()).sum()>1) for row in a),'top1_tied_rows_actual':sum(int((row==row.max()).sum()>1) for row in b)}
def main():
 print('STAGE dependencies',flush=True)
 import numpy as np,torch
 from safetensors.torch import load_file
 from transformers import PreTrainedTokenizerFast
 torch.set_num_threads(2);torch.set_num_interop_threads(1);torch.manual_seed(101037)
 source=ROOT/'compute-publication05/checkout';base=ROOT/'repair-round06/base-release';adapter=ROOT/'orrery-round10/learning/runs-retry1/B/repair-adapter.safetensors'
 sys.path.insert(0,str(source))
 from orrery.modeling_orrery import OrreryForCausalLM,set_attention_backend
 from orrery.posttrain_code import configure_chat_tokenizer,conversation_token_ids
 from orrery.coder_references import ReferenceLibrary
 from orrery.tool_protocol import TOOL_SYSTEM,observation_content,wire
 print('STAGE source-imported',flush=True)
 import bisect,statistics,heapq
 functions=[('bisect.bisect_left',bisect,bisect.bisect_left,'How does bisect_left choose the boundary when equal items already exist?'),
  ('statistics.fmean',statistics,statistics.fmean,'Use the documentation to explain the return type and supported input for fmean.'),
  ('heapq.merge',heapq,heapq.merge,'Consult docs and explain whether heapq.merge materializes all inputs at once.')]
 tok=configure_chat_tokenizer(PreTrainedTokenizerFast.from_pretrained(base,local_files_only=True),True)
 cases=[];attestations=[]
 for query,module,function,request in functions:
  doc=inspect.getdoc(function);assert doc
  attestation={'query':query,'python':sys.version.split()[0],'doc_sha256':hashlib.sha256(doc.encode()).hexdigest(),'module_content_sha256':sha(module.__file__)}
  attestations.append(attestation)
  library=ReferenceLibrary({query:{'text':doc[:700],'source':'installed-stdlib:'+query+' doc_sha256='+attestation['doc_sha256']}})
  receipt=library.lookup({'query':query});assert receipt['ok']
  history=[{'role':'system','content':TOOL_SYSTEM},{'role':'user','content':request}]
  for phase,messages in [('before-docs',history),('after-docs',history+[{'role':'assistant','content':wire({'tool':'docs','args':{'query':query}})},{'role':'tool','content':observation_content(receipt)}])]:
   ids=conversation_token_ids(tok,messages,True);assert len(ids)+8<=2048
   cases.append({'id':query+'::'+phase,'messages':messages,'text':tok.apply_chat_template(messages,tokenize=False,add_generation_prompt=True),'token_ids':ids})
 dataset={'schema':'orrery-b-fresh-doc-prefixes-v1','seed':101037,'role':'B evaluation only; no qualification inferred','source_attestations':attestations,'no_model_scores_used_for_construction':True,'records':cases}
 seal=HERE/'b-fresh-doc-prefixes.json'
 if seal.exists():assert json.loads(seal.read_text(encoding='utf8'))==dataset
 else:save(seal.name,dataset)
 assert sha(base/'model.safetensors')==BASE_SHA and sha(adapter)==ADAPTER_SHA
 print('STAGE fresh-prefixes-sealed',flush=True);timings={};tic=time.monotonic()
 model=OrreryForCausalLM.from_pretrained(base,dtype=torch.float32,local_files_only=True).cpu().eval();model.tie_weights();set_attention_backend(model,'math')
 spec=importlib.util.spec_from_file_location('r06',ROOT/'repair-round06/experiment.py');previous=importlib.util.module_from_spec(spec);spec.loader.exec_module(previous)
 params=previous.setup_adapter(model);weights=load_file(str(adapter));assert params.keys()==weights.keys()
 with torch.no_grad():
  for name,value in params.items():assert value.shape==weights[name].shape;value.copy_(weights[name])
 model.requires_grad_(False).eval();timings['torch_load_seconds']=time.monotonic()-tic
 print('STAGE native-B-loaded',flush=True)
 @torch.inference_mode()
 def logits(ids):return model(torch.tensor([ids]),use_cache=False,logits_to_keep=1).logits[0,-1].numpy().copy()
 @torch.inference_mode()
 def greedy(ids,count=8):
  values=torch.tensor([ids]);cache=None;result=[]
  for _ in range(count):
   out=model(values,past_key_values=cache,use_cache=True,logits_to_keep=1);token=int(out.logits[0,-1].argmax());result.append(token);values=torch.tensor([[token]]);cache=out.past_key_values
  return result
 tic=time.monotonic();native=np.stack([logits(row['token_ids']) for row in cases]);native_greedy={str(i):greedy(cases[i]['token_ids']) for i in [1,3,5]};timings['native_forward_and_greedy_seconds']=time.monotonic()-tic
 np.savez_compressed(HERE/'b-torch-reference.npz',native=native)
 del model,params,weights;gc=__import__('gc');gc.collect();print('STAGE native-B-scored',flush=True)
 from llama_cpu import LlamaCPU,softcap
 path=HERE/'orrery-538m-r10-b-f16.gguf';export=json.loads(path.with_name(path.stem+'.export.json').read_text(encoding='utf8'))
 assert export['adapter_sha256']==ADAPTER_SHA and export['base_sha256']==BASE_SHA and sha(path)==export['artifact_sha256']
 tic=time.monotonic()
 with LlamaCPU(path,n_ctx=2048) as loader:
  assert loader.metadata['orrery.base_sha256']==BASE_SHA and loader.metadata['orrery.adapter_sha256']==ADAPTER_SHA
  tokenizer=[loader.chat_tokens(row['messages'])==row['token_ids'] for row in cases];assert all(tokenizer)
  raw=np.stack([loader.logits(row['token_ids'],correct=False) for row in cases]);corrected=softcap(raw)
  actual_greedy={str(i):loader.greedy(cases[i]['token_ids'],8) for i in [1,3,5]}
  (HERE/'b-loader.log').write_text(''.join(loader.logs),encoding='utf8')
 timings['gguf_load_forward_and_greedy_seconds']=time.monotonic()-tic
 np.savez_compressed(HERE/'b-gguf-reference.npz',raw=raw,corrected=corrected)
 receipt={'completed':True,'role':'B specialist evaluation only; no promotion','reference':'Torch CPU exact 538M base + B adapter; NOT R08 adapter output',
  'base_sha256':BASE_SHA,'adapter_sha256':ADAPTER_SHA,'artifact_sha256':export['artifact_sha256'],'prefixes_sha256':sha(seal),'device':'CPU','threads':2,'torch_dtype':'FP32','gguf_weights':'F16/normsF32','kv_cache':'F32',
  'tokenizer_exact_cases':sum(tokenizer),'raw_vs_native_torch_B':stats(native,raw),'corrected_vs_native_torch_B':stats(native,corrected),
  'greedy':{'case_indices':[1,3,5],'tokens_per_case':8,'native':native_greedy,'actual_corrected':actual_greedy,'exact_cases':sum(native_greedy[k]==actual_greedy[k] for k in native_greedy),
   'matching_tokens':sum(a==b for key in native_greedy for a,b in zip(native_greedy[key],actual_greedy[key]))},'timings':timings,'softcap_exact_operation_restored':True,'remaining_F16_numerical_approximation':True}
 save('b-fidelity-receipt.json',receipt);print(json.dumps(receipt))
if __name__=='__main__':main()
