"""Isolate mapping/runtime error from F16 rounding, using the sealed same model."""
from pathlib import Path
import argparse,hashlib,json,re,time
import numpy as np
from llama_cpu import LlamaCPU,softcap
HERE=Path(__file__).resolve().parent
def sha(path):
 with Path(path).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()
def main():
 parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--model',type=Path,default=HERE/'orrery-538m-r08-line-f32-control.gguf');parser.add_argument('--label',default='f32');args=parser.parse_args()
 if not re.fullmatch('[a-z0-9_-]{1,32}',args.label):raise ValueError('Bounded local output label required')
 refs=np.load(HERE/'torch-reference.npz');cases=json.loads((HERE/'fresh-prefixes.json').read_text(encoding='utf8'))['records']
 original=json.loads((HERE/'fidelity-receipt.json').read_text(encoding='utf8'));path=args.model;tic=time.monotonic()
 with LlamaCPU(path) as loader:
  assert loader.metadata['orrery.adapter_sha256']=='4bf0a6efe9880401d3958306efb839a88c6256c60f65de23f1832dd9d08f9d4a','Reference belongs to frozen R08 adapter only'
  assert all(loader.tokenize(row['text'])==row['token_ids'] for row in cases)
  actual=np.stack([loader.logits(row['token_ids'],correct=False) for row in cases])
  corrected=softcap(actual);greedy={str(i):loader.greedy(cases[i]['token_ids'],12) for i in [0,4,12,13]}
 np.savez_compressed(HERE/('gguf-'+args.label+'-reference.npz'),raw=actual,corrected=corrected)
 def stats(a,b):
  a=a.astype(np.float64);b=b.astype(np.float64)
  def lp(v):
   shifted=v-v.max(1,keepdims=True);return shifted-np.log(np.exp(shifted).sum(1,keepdims=True))
  la,lb=lp(a),lp(b)
  return {'top1_same':int((a.argmax(1)==b.argmax(1)).sum()),'max_abs_logit_error':float(abs(a-b).max()),'rmse_logits':float(np.sqrt(np.mean((a-b)**2))),
   'mean_KL_nats':float((np.exp(la)*(la-lb)).sum(1).mean()),'max_probability_error':float(abs(np.exp(la)-np.exp(lb)).max())}
 receipt={'completed':True,'device':'CPU','threads':2,'cases':len(cases),'label':args.label,'artifact':str(path.resolve()),'artifact_sha256':sha(path),'artifact_bytes':path.stat().st_size,
  'prefixes_sha256':sha(HERE/'fresh-prefixes.json'),'raw_vs_uncapped_torch':stats(refs['raw'],actual),'corrected_vs_native_torch':stats(refs['native'],corrected),
  'native_greedy_equals_gguf':greedy==original['greedy']['native'],'new_tokens_per_case':12,'greedy_cases':4,'greedy':greedy,
  'greedy_matching_tokens':sum(a==b for key in greedy for a,b in zip(greedy[key],original['greedy']['native'][key])),
  'greedy_exact_cases':sum(greedy[key]==original['greedy']['native'][key] for key in greedy),'elapsed_seconds':time.monotonic()-tic,
  'interpretation':'Frozen same-model/prefix comparison; exact softcap operation is external. Format/reduction/affine-fold differences remain; no stock single-file exact-softcap claim.'}
 (HERE/(args.label+'-fidelity-receipt.json')).write_text(json.dumps(receipt,indent=2)+'\n',encoding='utf8');print(json.dumps(receipt))
if __name__=='__main__':main()
