"""One frozen balanced code-only continuation; exact joint-start byte fingerprints."""
from pathlib import Path
import hashlib,json,math,struct,sys
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
def sha(path):
 with Path(path).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()
def main():
 sys.path.insert(0,str(ROOT/'compute-publication05/checkout'))
 from transformers import PreTrainedTokenizerFast
 from orrery.posttrain_code import configure_chat_tokenizer,encode_conversation
 corpus=ROOT/'orrery-round11/refinement/corpus';joint=ROOT/'orrery-round11/joint-1b'
 assert sha(corpus/'train.jsonl')=='b66f6b0028738ca5460edb496305be364d5bba3ca0c0d539134e34b7f7f46a9c'
 assert sha(corpus/'dev.jsonl')=='2f5a141a50c0e9a4130594ecf35e8efcb1b0c6b9e8961785d1ed2b3289cf2440'
 assert sha(joint/'growth.json')=='d73fbd1ca59084882053fc48c1181623fe8ae9310984d715d24c42b32ce6def4'
 growth=json.loads((joint/'growth.json').read_text(encoding='utf8'));assert growth['adapter_sha256']=='e0d2c200f26f4cd7f756d98511d2dcb35c262936bf6a672c2e282b6663189a50'
 token=configure_chat_tokenizer(PreTrainedTokenizerFast.from_pretrained(joint,local_files_only=True),True)
 def encode(path):
  encoded=[];skipped=0
  for line in path.read_text(encoding='utf8').splitlines():
   row=json.loads(line);example=encode_conversation(token,row['messages'],row['response'],1024,tool_mode=True)
   if example is None:skipped+=1;continue
   assert row['actual_reference_passed'];working=row['kind']=='working';assert bool(row['actual_before_passed'])==working
   encoded.append({'id':row['id'],'family':row['family'],'working':working,'input_ids':example['input_ids'],'labels':example['labels'],'target_tokens':example['target_tokens']})
  return encoded,skipped
 train,train_skipped=encode(corpus/'train.jsonl');dev,dev_skipped=encode(corpus/'dev.jsonl')
 assert not {r['family'] for r in train}&{r['family'] for r in dev}
 bins={flag:sorted([r for r in train if r['working']==flag],key=lambda r:hashlib.sha256(('node-fullweights-v1:'+r['id']).encode()).hexdigest()) for flag in [False,True]}
 n=min(128,len(bins[False]),len(bins[True]));assert n>=64
 chosen=[r for pair in zip(bins[True][:n],bins[False][:n]) for r in pair]
 families=sorted({r['family'] for r in dev},key=lambda f:hashlib.sha256(('node-fullweights-heldout-v1:'+f).encode()).hexdigest())[:8]
 heldout=[r for r in dev if r['family'] in families]
 data={'schema':'orrery-node-fullweights-v1','seed':111019,'train_source_sha256':sha(corpus/'train.jsonl'),'heldout_source_sha256':sha(corpus/'dev.jsonl'),'train':chosen,'heldout':heldout,
  'skipped_over1024':{'train':train_skipped,'dev':dev_skipped},'max_tokens':1024,'lr':.0002,'steps_cap':256,'train_seconds_cap':420,'ordering':'alternating working/repair; each bin sorted by predeclared row hash','snapshot':'single terminal snapshot; heldout never used for checkpoint selection','growth':growth,'growth_sha256':sha(joint/'growth.json')}
 (HERE/'continuation-data.json').write_text(json.dumps(data,indent=2)+'\n',encoding='utf8')
 fingerprints={}
 for filename,expected in growth['shards'].items():
  file=joint/filename;assert sha(file)==expected
  with file.open('rb') as stream:
   size=struct.unpack('<Q',stream.read(8))[0];header=json.loads(stream.read(size));offset=8+size
   for name,description in header.items():
    if name=='__metadata__':continue
    first,last=description['data_offsets'];stream.seek(offset+first);digest=hashlib.sha256();remaining=last-first
    while remaining:
     block=stream.read(min(1<<20,remaining));assert block;digest.update(block);remaining-=len(block)
    fingerprints[name]={'dtype':description['dtype'],'shape':description['shape'],'sha256':digest.hexdigest()}
 out={'growth_sha256':sha(joint/'growth.json'),'tensors':fingerprints,'tensor_count':len(fingerprints),'checkpoint_shards':growth['shards']}
 (HERE/'continuation-initial.json').write_text(json.dumps(out,indent=2)+'\n',encoding='utf8')
 print(json.dumps({'train_rows':len(chosen),'working':n,'repair':n,'heldout_rows':len(heldout),'heldout_families':len(families),'data_sha256':sha(HERE/'continuation-data.json'),'initial_tensors':len(fingerprints),'initial_sha256':sha(HERE/'continuation-initial.json')}))
if __name__=='__main__':main()
