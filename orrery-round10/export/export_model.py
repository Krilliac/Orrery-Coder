"""Stream a verified R08 adapter merge into GGUF; no production checkpoint edits."""
from pathlib import Path
import argparse,hashlib,importlib.util,json,os,re,sys,time
os.environ.update(OMP_NUM_THREADS='2',MKL_NUM_THREADS='2')
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent.parent
SOURCE=ROOT/'compute-publication05/checkout';BASE=ROOT/'repair-round06/base-release'
ADAPTER=ROOT/'training-round08/rtx/anchor-pair/line/trained/ordinary-512/repair-adapter.safetensors'
BASE_SHA='45a30f84a1ca9146c81aa566f9f41b0435487a283234157b8b8c5ddc51646d84'
ADAPTER_SHA='4bf0a6efe9880401d3958306efb839a88c6256c60f65de23f1832dd9d08f9d4a'
def sha(path):
 with Path(path).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()
def save(path,value):path.write_text(json.dumps(value,indent=2,ensure_ascii=False)+'\n',encoding='utf8')
def main():
 parser=argparse.ArgumentParser(description=__doc__)
 parser.add_argument('--adapter',type=Path);parser.add_argument('--adapter-sha256');parser.add_argument('--out',type=Path)
 parser.add_argument('--outtype',choices=['f16','f32'],default='f16');parser.add_argument('--role',default='research candidate; qualification not asserted')
 args=parser.parse_args()
 adapter=args.adapter.resolve() if args.adapter else ADAPTER
 expected=args.adapter_sha256 if args.adapter else ADAPTER_SHA
 if not args.adapter and args.adapter_sha256 and args.adapter_sha256!=ADAPTER_SHA:parser.error('Default R08 reference requires its exact trusted SHA; provide --adapter for another input')
 if args.adapter and (not args.out or not expected):parser.error('A new adapter requires explicit trusted --adapter-sha256 and a unique --out')
 if not isinstance(expected,str) or not re.fullmatch('[0-9a-f]{64}',expected):parser.error('Trusted lowercase SHA256 required')
 path=args.out.resolve() if args.out else HERE/'orrery-538m-r08-line-f16.gguf'
 if not path.is_relative_to(HERE) or path.suffix!='.gguf' or path.exists():parser.error('Use a new GGUF filename below this export directory; existing artifacts are immutable')
 role=args.role if args.adapter else 'frozen R08 line reference'
 import torch
 from safetensors.torch import load_file
 torch.set_num_threads(2);torch.set_num_interop_threads(1);sys.path.insert(0,str(SOURCE))
 from orrery import export_gguf as export
 from orrery.posttrain_code import TOOL_CHAT_TEMPLATE
 start=time.monotonic();assert sha(BASE/'model.safetensors')==BASE_SHA;assert sha(adapter)==expected
 metadata=adapter.parent/'training.json'
 if metadata.exists():
  info=json.loads(metadata.read_text(encoding='utf8'))
  assert info.get('parent_sha256',BASE_SHA)==BASE_SHA and info.get('adapter_sha256',expected)==expected
 state=load_file(str(adapter));pairs={key.removesuffix('.lora_A') for key in state if key.endswith('.lora_A')}
 assert len(pairs)==80 and len(state)==160
 original=export._CheckpointTensorStore;merged=set()
 validation_store=original(BASE)
 try:
  for prefix in pairs:
   if not prefix.startswith('model.trunk.') or prefix.rsplit('.',1)[-1] not in ['q_proj','v_proj','o_proj','down_proj']:raise ValueError('Unsupported trainable projection '+prefix)
   rows,cols=validation_store.shape(prefix+'.weight');a=state[prefix+'.lora_A'];b=state[prefix+'.lora_B']
   if a.ndim!=2 or b.shape!=(rows,a.shape[0]) or a.shape[1]!=cols or not 1<=a.shape[0]<=64:raise ValueError('Adapter shape differs from verified parent')
   if not torch.isfinite(a).all() or not torch.isfinite(b).all():raise ValueError('Non-finite adapter rejected')
 finally:validation_store.close()
 class MergedStore(original):
  def get(self,key):
   value=super().get(key);prefix=key.removesuffix('.weight')
   if key.endswith('.weight') and prefix in pairs:
    merged.add(prefix)
    return value.float()+state[prefix+'.lora_B'].float()@state[prefix+'.lora_A'].float()
   return value
 export._CheckpointTensorStore=MergedStore
 original_tokens=export._load_tokenizer_payload
 def tokens(*args,**kwargs):
  payload=original_tokens(*args,**kwargs)
  # The original base-release tokenizer config predates tool SFT. Preserve the
  # actual selected adapter's training template, with exactly one BOS overall.
  template=TOOL_CHAT_TEMPLATE
  if payload['add_bos_token']:template=template.replace('{{ bos_token }}','',1)
  payload['chat_template']=template;return payload
 export._load_tokenizer_payload=tokens
 original_writer=export.GGUFWriter
 class ContractWriter(original_writer):
  def __init__(self,*args,**kwargs):
   super().__init__(*args,**kwargs)
   self.add_float32('orrery.required_final_logit_softcap',30.)
   self.add_string('orrery.base_sha256',BASE_SHA);self.add_string('orrery.adapter_sha256',expected);self.add_string('orrery.artifact_role',role)
   self.add_string('orrery.runtime_contract','Apply float32 30*tanh(raw_logits/30) before sampling, temperature, penalties or log probabilities. Stock qwen3 ignores this metadata.')
 export.GGUFWriter=ContractWriter
 result=export.export_orrery_to_gguf(BASE,path,outtype=args.outtype,model_name='Orrery-538M-'+path.stem,allow_softcap_drop=True)
 assert len(merged)==80
 header=export.read_gguf_header(path)
 meta=header.get('metadata',header.get('kv',{}))
 receipt={'completed':True,'base_sha256':BASE_SHA,'adapter_sha256':expected,'adapter_path':str(adapter),'role':role,'adapter_scale':1.,'merged_projections':len(merged),
  'merge_arithmetic':'float32 W + B@A, then one output-format cast','threads':2,'gpu_calls':0,'result':result,
  'artifact':str(path),'artifact_sha256':sha(path),'artifact_bytes':path.stat().st_size,'elapsed_seconds':time.monotonic()-start,
  'runtime_exact_single_file':False,'raw_stock_loader':'qwen3, final softcap missing','required_runtime_correction':'30*tanh(raw_logits/30) in float32 before all probability/sampling operations',
  'tool_template':'training posttrain_code.TOOL_CHAT_TEMPLATE with BOS removed only when tokenizer auto-adds BOS',
  'source_exporter_sha256':sha(SOURCE/'orrery/export_gguf.py'),'source_model_sha256':sha(SOURCE/'orrery/modeling_orrery.py')}
 receipt_path=path.with_name(path.stem+'.export.json') if args.out else HERE/'export-receipt.json'
 header_path=path.with_name(path.stem+'.header.json') if args.out else HERE/'header.json'
 save(receipt_path,receipt);save(header_path,{key:value for key,value in header.items() if key not in ['tensors']})
 print(json.dumps(receipt))
if __name__=='__main__':main()
