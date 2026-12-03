"""Freeze family/source-disjoint native CE examples; never truncate a target."""
from pathlib import Path
import argparse,hashlib,json,random,sys
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def rows(path):return [json.loads(line) for line in Path(path).read_text(encoding='utf8').splitlines() if line]
def group(row):return row.get('family') or row.get('group_id') or row.get('source_identity') or row.get('scope') or row['id'].split('/')[0]
def main():
 p=argparse.ArgumentParser();p.add_argument('--tag',default='physical01');p.add_argument('--train',type=Path,default=ROOT/'orrery-round11/quality/admitted/train.jsonl');p.add_argument('--dev',type=Path,default=ROOT/'orrery-round11/quality/admitted/dev-sft.jsonl');a=p.parse_args()
 if not a.tag.replace('-','').isalnum():raise ValueError('Safe fixed tag required')
 sys.dont_write_bytecode=True;sys.path.insert(0,str(ROOT/'compute-publication05/checkout'))
 from transformers import PreTrainedTokenizerFast
 from orrery.posttrain_code import configure_chat_tokenizer,encode_conversation
 token=configure_chat_tokenizer(PreTrainedTokenizerFast.from_pretrained(ROOT/'repair-round06/base-release',local_files_only=True),True)
 source=rows(a.train);buckets={};skipped=0
 for row in source:
  encoded=encode_conversation(token,row['messages'],row['response'],1024,tool_mode=True)
  if encoded is None:skipped+=1;continue
  item={'id':row['id'],'group':group(row),'stage':row.get('stage','coding'),'kind':row.get('kind'),'input_ids':encoded['input_ids'],'labels':encoded['labels']}
  buckets.setdefault(item['group'],[]).append(item)
 ordered=sorted(buckets,key=lambda key:hashlib.sha256(('r11-node-frozen-v1:'+key).encode()).hexdigest())
 if a.dev:
  train=[item for key in ordered for item in buckets[key]];validation=[]
  for row in rows(a.dev):
   enc=encode_conversation(token,row['messages'],row['response'],1024,tool_mode=True)
   if enc is not None:validation.append({'id':row['id'],'group':group(row),'stage':row.get('stage','coding'),'kind':row.get('kind'),'input_ids':enc['input_ids'],'labels':enc['labels']})
  guard_groups={r['group'] for r in validation if r.get('kind')=='working_control' or r['stage']=='working'}
  guards=[r for r in validation if r['group'] in guard_groups];validation=[r for r in validation if r['group'] not in guard_groups]
  vg=sorted({row['group'] for row in validation},key=lambda key:hashlib.sha256(('r11-node-holdout:'+key).encode()).hexdigest())
  assert not set(vg)&set(ordered) and not guard_groups&set(ordered)
  dev=[];confirm=[]
  for code in [False,True]:
   gg=[key for key in vg if any((r['stage'] in ['code','working'] or r['stage'] in ['code','working'] or 'coding' in r['stage'] or 'repair' in r['stage'])==code for r in validation if r['group']==key)]
   dev += [r for r in validation if r['group'] in set(gg[::2])];confirm += [r for r in validation if r['group'] in set(gg[1::2])]
 else:
  dev=[item for key in ordered[:6] for item in buckets[key]];confirm=[item for key in ordered[6:12] for item in buckets[key]];train=[item for key in ordered[12:] for item in buckets[key]]
 def finite_sample(items,count):
  items=sorted(items,key=lambda row:hashlib.sha256(('node-case-v1:'+row['id']).encode()).hexdigest())
  code=[r for r in items if r['stage'] in ['code','working'] or 'coding' in r['stage'] or 'repair' in r['stage']];other=[r for r in items if r not in code]
  chosen=code[:count//2]+other[:count//2]
  if len(chosen)<count:chosen += [r for r in items if r not in chosen][:count-len(chosen)]
  return chosen
 train=finite_sample(train,512);dev=finite_sample(dev,24);confirm=finite_sample(confirm,24)
 assert train and dev and confirm and guards
 pilot=json.loads((HERE/'pilot01-data.json').read_text(encoding='utf8'));prior={r['group'] for k in ['train','dev','confirm'] for r in pilot[k]};assert not prior&{r['group'] for r in dev+confirm+guards}
 sets=[{r['group'] for r in split} for split in [train,dev,confirm]];assert all(not sets[i]&sets[j] for i in range(3) for j in range(i))
 out={'schema':'orrery-r11-node-ce-v1','guard_policy':'Working controls never select checkpoints; compare pilot vs selected after freeze; domain code/QA confirmation is source-disjoint.','seed':110318,'source_train':str(a.train),'source_train_sha256':sha(a.train),'source_dev_sha256':sha(a.dev) if a.dev else None,
  'scope':'lane-local train/selection/confirmation; never global final kit','max_tokens':1024,'overbudget_rows_skipped':skipped,'train':train,'dev':dev,'confirm':confirm,'guards':guards,
  'selection':'minimum selection-dev target-weighted CE, ties earlier; confirmation only after final freeze','groups':{name:sorted(values) for name,values in zip(['train','dev','confirm'],sets)}}
 path=HERE/(a.tag+'-data.json')
 with path.open('x',encoding='utf8') as stream:json.dump(out,stream,ensure_ascii=False)
 print(json.dumps({'file':str(path),'sha256':sha(path),'counts':{k:len(out[k]) for k in ['train','dev','confirm','guards']},'skipped':skipped}))
if __name__=='__main__':main()
