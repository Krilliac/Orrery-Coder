"""Pinned b12128/d7b289683 CPU DLL adapter; final-softcap correction is explicit.

ABI layout is transcribed from the exact release's vendored llama-release.h,
not from the newer installed source tree. No server or production DLL is changed.
"""
from pathlib import Path
import ctypes as c
import hashlib,json,os
import numpy as np

HERE=Path(__file__).resolve().parent
RUNTIME=Path(os.environ.get('ORRERY_LLAMA_RUNTIME','D:/ollama/runtimes/PrismML-Eng/releases/prism-b12128-d7b2896/win-cuda-12.4-x64'))
DLL_SHA256='13c76ca5b3ad29281feaa19917b1e47224c0a07cfc1f08caba346b9d9c560520'
HEADER_SHA256='7c68c52f676651b8590d9af3436b88d1de644d2d10f92a60bcda79af4a17a2a8'
DEPENDENCY_PINS={'ggml.dll':'3459fe4844be325c794326ca1241065616f7d542712d4bb38fab32a4e4a64103',
 'ggml-base.dll':'e250a17fda3026f15968c78d45c7113be6c089cccfef1aad937abb7d3cb24209',
 'ggml-cpu-haswell.dll':'965b11f6e897a3e14ab3afc411d4a3f9c339b5f274b1cc566164dc4290a5b44a',
 'ggml-cpu-x64.dll':'919414c3cc75775d9f870fee0f09b4bd865130da6a4f4dab477a00439e929f49'}
P=c.c_void_p;I=c.c_int32;U=c.c_uint32;F=c.c_float;B=c.c_bool

class ModelParams(c.Structure):
 _fields_=[('dspark_head_source',P),('devices',P),('tensor_buft_overrides',P),('n_gpu_layers',I),('split_mode',I),('load_mode',I),('lazy_mode',I),('main_gpu',I),('tensor_split',P),('progress_callback',P),('progress_callback_user_data',P),('kv_overrides',P),('vocab_only',B),('check_tensors',B),('use_extra_bufts',B),('no_host',B),('no_alloc',B),('load_mtp',B)]
class ContextParams(c.Structure):
 _fields_=[(name,U) for name in ['n_ctx','n_batch','n_ubatch','n_seq_max','n_rs_seq','n_outputs_max','n_outputs_max_per_seq']]+[(name,I) for name in ['n_threads','n_threads_batch','ctx_type','rope_scaling_type','pooling_type','attention_type','flash_attn_type']]+[(name,F) for name in ['rope_freq_base','rope_freq_scale','yarn_ext_factor','yarn_attn_factor','yarn_beta_fast','yarn_beta_slow']]+[('yarn_orig_ctx',U),('defrag_thold',F),('cb_eval',P),('cb_eval_user_data',P),('type_k',I),('type_v',I),('path_kv_mean_center',P),('moe_cache_size',c.c_size_t),('abort_callback',P),('abort_callback_data',P)]+[(name,B) for name in ['embeddings','offload_kqv','no_perf','op_offload','swa_full','kv_unified']]+[('samplers',P),('n_samplers',c.c_size_t),('ctx_other',P)]
class Batch(c.Structure):
 _fields_=[('n_tokens',I),('token',c.POINTER(I)),('embd',P),('pos',P),('n_seq_id',P),('seq_id',P),('logits',P)]

def render_chat(messages,add_generation_prompt=True):
 """Exact selected TOOL_CHAT_TEMPLATE expansion; includes one literal BOS.

 Tokenize this with add_special=False. This helper neither adds nor truncates
 tool evidence. Its result is checked against the native training template.
 """
 if not isinstance(messages,list) or not 1<=len(messages)<=32:raise ValueError('Bounded nonempty chat messages required')
 result=['<bos>']
 markers=['<bos>','<eos>','<|im_start|>','<|im_end|>','<|system|>','<|user|>','<|assistant|>','<|tool|>']
 for item in messages:
  role=item.get('role');text=item.get('content')
  if role not in ['system','user','assistant','tool'] or not isinstance(text,str) or len(text)>16384:raise ValueError('Bounded text-only tool chat required')
  if any(marker in text for marker in markers):raise ValueError('Reserved chat marker in message content')
  result.append('<|im_start|><|'+role+'|>\n'+text+'<|im_end|>'+('<eos>' if role=='assistant' else '')+'\n')
 if add_generation_prompt:result.append('<|im_start|><|assistant|>\n')
 value=''.join(result)
 if len(value)>65536:raise ValueError('Bounded chat exceeded65536 characters')
 return value

def softcap(raw,cap=30.):
 """Apply BEFORE temperature/top-p/penalties/log-probabilities, once only."""
 value=np.asarray(raw,dtype=np.float32)
 if not np.isfinite(value).all():raise ValueError('Non-finite raw logits')
 if not np.isfinite(cap) or cap<=0:raise ValueError('Positive finite softcap required')
 return np.float32(cap)*np.tanh(value/np.float32(cap))

class LlamaCPU:
 def __init__(self,model,threads=2,n_ctx=512):
  checks=[(RUNTIME/'llama.dll',DLL_SHA256),(HERE/'llama-release.h',HEADER_SHA256)]
  checks += [(RUNTIME/name,value) for name,value in DEPENDENCY_PINS.items() if not name.startswith('ggml-cpu-') or (RUNTIME/name).exists()]
  for path,expected in checks:
   with path.open('rb') as stream:actual=hashlib.file_digest(stream,'sha256').hexdigest()
   if actual!=expected:raise ValueError('Pinned runtime ABI fingerprint mismatch: '+str(path))
  if not 1<=threads<=4 or not 64<=n_ctx<=2048:raise ValueError('Bounded CPU context/threads required')
  self.model=self.ctx=None;self.logs=[];self.directory=os.add_dll_directory(str(RUNTIME))
  self.ggml=c.CDLL(str(RUNTIME/'ggml.dll'));self.lib=c.CDLL(str(RUNTIME/'llama.dll'))
  def fn(name,restype,args):
   f=getattr(self.lib,name);f.restype=restype;f.argtypes=args;return f
  self.log_callback=c.CFUNCTYPE(None,I,c.c_char_p,P)(lambda level,text,user:self.logs.append(text.decode('utf8',errors='replace')))
  fn('llama_log_set',None,[P,P])(c.cast(self.log_callback,P),None)
  self.ggml.ggml_backend_load.argtypes=[c.c_char_p];self.ggml.ggml_backend_load.restype=P
  self.cpu_backend=None
  for backend in ['ggml-cpu-haswell.dll','ggml-cpu-x64.dll']:
   if self.ggml.ggml_backend_load(str(RUNTIME/backend).encode()):self.cpu_backend=backend;break
  assert self.cpu_backend,'CPU backend load failed'
  fn('llama_backend_init',None,[])()
  fn('llama_model_default_params',ModelParams,[]);fn('llama_context_default_params',ContextParams,[])
  fn('llama_model_load_from_file',P,[c.c_char_p,ModelParams]);fn('llama_init_from_model',P,[P,ContextParams])
  fn('llama_model_get_vocab',P,[P]);fn('llama_vocab_n_tokens',I,[P]);fn('llama_tokenize',I,[P,c.c_char_p,I,c.POINTER(I),I,B,B])
  fn('llama_detokenize',I,[P,c.POINTER(I),I,c.c_char_p,I,B,B]);fn('llama_vocab_is_eog',B,[P,I])
  fn('llama_model_meta_val_str',I,[P,c.c_char_p,c.c_char_p,c.c_size_t])
  fn('llama_batch_get_one',Batch,[c.POINTER(I),I]);fn('llama_decode',I,[P,Batch]);fn('llama_get_logits_ith',c.POINTER(F),[P,I])
  fn('llama_get_memory',P,[P]);fn('llama_memory_clear',None,[P,B]);fn('llama_free',None,[P]);fn('llama_model_free',None,[P])
  params=self.lib.llama_model_default_params();params.n_gpu_layers=0;params.split_mode=0
  self.empty_devices=(P*1)(None);params.devices=c.cast(self.empty_devices,P)
  self.model=self.lib.llama_model_load_from_file(str(Path(model).resolve()).encode(),params)
  if not self.model:raise RuntimeError('GGUF model load failed: '+''.join(self.logs)[-2000:])
  self.metadata={}
  for key in ['general.architecture','orrery.required_final_logit_softcap','orrery.base_sha256','orrery.adapter_sha256']:
   buffer=c.create_string_buffer(4096);size=self.lib.llama_model_meta_val_str(self.model,key.encode(),buffer,len(buffer))
   if size<0 or size>=len(buffer):self.close();raise ValueError('Missing/bounded Orrery runtime contract: '+key)
   self.metadata[key]=buffer.value.decode('utf8')
  if self.metadata['general.architecture']!='qwen3' or float(self.metadata['orrery.required_final_logit_softcap'])!=30.:
   self.close();raise ValueError('Wrapper requires this Qwen3/Orrery softcap30 contract')
  ctx=self.lib.llama_context_default_params();ctx.n_ctx=n_ctx;ctx.n_batch=n_ctx;ctx.n_ubatch=min(n_ctx,128);ctx.n_seq_max=1
  ctx.n_threads=ctx.n_threads_batch=threads;ctx.offload_kqv=False;ctx.op_offload=False;ctx.flash_attn_type=0;ctx.type_k=0;ctx.type_v=0
  self.ctx=self.lib.llama_init_from_model(self.model,ctx)
  if not self.ctx:raise RuntimeError('GGUF context load failed: '+''.join(self.logs)[-2000:])
  self.vocab=self.lib.llama_model_get_vocab(self.model);self.n_vocab=self.lib.llama_vocab_n_tokens(self.vocab)
  assert self.n_vocab==32768
 def tokenize(self,text,add_special=False):
  raw=text.encode();tokens=(I*(len(raw)+32))();n=self.lib.llama_tokenize(self.vocab,raw,len(raw),tokens,len(tokens),add_special,True)
  if n<0:raise ValueError('Token buffer too short')
  return list(tokens[:n])
 def chat_tokens(self,messages):return self.tokenize(render_chat(messages),add_special=False)
 def detokenize(self,tokens,special=False):
  values=(I*len(tokens))(*tokens);buffer=c.create_string_buffer(max(64,len(tokens)*32))
  n=self.lib.llama_detokenize(self.vocab,values,len(tokens),buffer,len(buffer),False,special)
  if n<0:
   buffer=c.create_string_buffer(-n);n=self.lib.llama_detokenize(self.vocab,values,len(tokens),buffer,len(buffer),False,special)
  if n<0:raise ValueError('Detokenization failed')
  return buffer.raw[:n].decode('utf8',errors='replace')
 def is_eog(self,token):return bool(self.lib.llama_vocab_is_eog(self.vocab,int(token)))
 def clear(self):self.lib.llama_memory_clear(self.lib.llama_get_memory(self.ctx),True)
 def logits(self,tokens,reset=True,correct=True):
  if not tokens:raise ValueError('Nonempty token IDs required')
  if reset:self.clear()
  values=(I*len(tokens))(*tokens);batch=self.lib.llama_batch_get_one(values,len(tokens));rc=self.lib.llama_decode(self.ctx,batch)
  if rc:raise RuntimeError('llama_decode rc='+str(rc))
  raw=np.ctypeslib.as_array(self.lib.llama_get_logits_ith(self.ctx,-1),shape=(self.n_vocab,)).copy()
  if not np.isfinite(raw).all():raise RuntimeError('Non-finite loader output')
  return softcap(raw) if correct else raw
 def greedy(self,tokens,count=12,correct=True):
  out=[];logits=self.logits(tokens,correct=correct)
  for index in range(count):
   token=int(logits.argmax());out.append(token)
   if index+1<count:logits=self.logits([token],reset=False,correct=correct)
  return out
 def close(self):
  if self.ctx:self.lib.llama_free(self.ctx);self.ctx=None
  if self.model:self.lib.llama_model_free(self.model);self.model=None
 def __enter__(self):return self
 def __exit__(self,*args):self.close()

if __name__=='__main__':
 import argparse
 p=argparse.ArgumentParser();p.add_argument('--model',type=Path,default=HERE/'orrery-538m-r08-line-f16.gguf');p.add_argument('--prompt',default='<bos>def successor(value):\n    return value +');p.add_argument('--new-tokens',type=int,default=12);a=p.parse_args()
 if not 1<=a.new_tokens<=64:raise ValueError('Bounded CLI token count1..64')
 with LlamaCPU(a.model) as loader:
  tokens=loader.tokenize(a.prompt);result={'token_ids':tokens,'new_token_ids':loader.greedy(tokens,a.new_tokens),'softcap':30.,'device':'CPU','threads':2}
  print(json.dumps(result))
