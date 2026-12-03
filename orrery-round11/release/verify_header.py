"""Lightweight finalized GGUF identity audit; deliberately no numerical parity claim."""
from pathlib import Path
import hashlib,json,struct
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def main():
 file=HERE/'orrery-1b-f16.gguf';export=json.loads(file.with_suffix('.json').read_text(encoding='utf8'));selection=json.loads((ROOT/'orrery-round11/FINAL-SELECTION.json').read_text(encoding='utf8'))
 assert export['source']==selection['selected'];model=Path(selection['selected'])
 proof=model/'continued-training.json';assert sha(proof)==selection['selected_receipt_sha256']
 dense=json.loads(proof.read_text(encoding='utf8'))['shards'];digest=hashlib.sha256(json.dumps(dense,sort_keys=True,separators=(',',':')).encode()).hexdigest()
 assert digest==export['dense_checkpoint_manifest_sha256'] and file.stat().st_size==export['export']['file_size_bytes']
 formats={0:'<B',1:'<b',2:'<H',3:'<h',4:'<I',5:'<i',6:'<f',7:'<?',10:'<Q',11:'<q',12:'<d'}
 with file.open('rb') as stream:
  assert stream.read(4)==b'GGUF';version,tensors,keys=struct.unpack('<IQQ',stream.read(20));assert version==3
  def string():
   n=struct.unpack('<Q',stream.read(8))[0];return stream.read(n).decode('utf8')
  def value(kind,keep=True):
   if kind==8:return string()
   if kind==9:
    element,count=struct.unpack('<IQ',stream.read(12))
    if element in formats:stream.seek(struct.calcsize(formats[element])*count,1)
    else:
     for _ in range(count):value(element,False)
    return {'array_count':count}
   fmt=formats[kind];return struct.unpack(fmt,stream.read(struct.calcsize(fmt)))[0]
  metadata={}
  for _ in range(keys):
   key=string();kind=struct.unpack('<I',stream.read(4))[0];metadata[key]=value(kind)
 assert metadata['general.architecture']=='qwen3' and metadata['qwen3.feed_forward_length']==9216 and metadata['qwen3.block_count']==20
 assert metadata['orrery.required_final_logit_softcap']==30 and metadata['orrery.checkpoint_manifest_sha256']==digest
 result={'status':'header_source_identity_verified_numeric_parity_not_measured','gguf_sha256':export['sha256'],'artifact_bytes':file.stat().st_size,'parameters':1009856512,'source':export['source'],
  'selected_receipt_sha256':selection['selected_receipt_sha256'],'selection_sha256':sha(ROOT/'orrery-round11/FINAL-SELECTION.json'),'dense_checkpoint_manifest_sha256':digest,
  'header':{k:metadata[k] for k in ['general.architecture','qwen3.feed_forward_length','qwen3.block_count','qwen3.embedding_length','qwen3.context_length','orrery.required_final_logit_softcap','orrery.base_sha256','orrery.adapter_sha256']},
  'tensor_count':tensors,'native_vs_gguf_logits_measured':False,'greedy_parity_measured':False,'runtime_tokenizer_agreement_measured':False,
  'scope':'Finalized artifact and selected source/header identities verified; full native-vs-GGUF numerical parity NOT measured this wave.',
  'reason':'Controller prioritized finalized artifact and isolated real Sonder smoke before the overall ceiling; no second CPU model or RTX confirmation interruption.',
  'runtime_contract':'Corrected runtime must apply FP32 30*tanh(raw_logits/30) before sampling; F16 weights remain a numerical approximation.',
  'export_restart_note':'Original healthy partial writer was mistakenly interrupted after a monitoring suffix error; its frozen partial is unused. CPU-only retry finalized this exact artifact. No partial is served.'}
 (HERE/'FIDELITY.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf8');print(json.dumps(result))
if __name__=='__main__':main()
