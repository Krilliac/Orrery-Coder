"""Publish positive targets while retaining actual mistaken-action histories for recovery."""
from pathlib import Path
from collections import Counter
import hashlib,json

import argparse
_args=argparse.ArgumentParser(description=__doc__)
_args.add_argument('--out',type=Path,required=True,help='The generated, independently verified curriculum directory')
ROOT=_args.parse_args().out.resolve()
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text(encoding='utf8'))
def main():
 verified=read(ROOT/'verification.json');assert verified['passed'] and verified['workspaces_replayed']==150
 outcomes={r['scenario']:r for l in (ROOT/'outcomes.jsonl').read_text(encoding='utf8').splitlines() if (r:=json.loads(l))}
 result={'ready':True,'train':{},'dev':{},'method':'Retain every executed action in prefix histories. Omit deliberately rejected edit actions as supervised positive targets; retain the successful recovery decisions and complete traces.','validator':'Native WorkspaceTools and native workspace_test_runner CPython WASI','training_script_example':'python -m orrery.posttrain_code --tool-dialogues --train <sft-train.jsonl> --validation <sft-dev.jsonl> --max-length 1792','model_quality_claim':False}
 for split in ('train','dev'):
  eligible=[];removed=[];lengths=Counter();actions=Counter()
  for line in (ROOT/(split+'.jsonl')).read_text(encoding='utf8').splitlines():
   row=json.loads(line);ev=outcomes[row['source']['scenario']]['events'][row['source']['step']]
   if ev['action']['tool']=='edit' and not ev['observation']['ok']:
    removed.append({'scenario':row['source']['scenario'],'step':row['source']['step'],'reason':'intentionally invalid literal match, actual runtime rejection'});continue
   row['source']['supervision']='successful action or objectively supported final'
   eligible.append(row);actions[ev['action']['tool']]+=1
   for cap in (768,1024,1536,1792,2048):lengths[str(cap)]+=int(row['context_tokens_with_target']<=cap)
  path=ROOT/('sft-'+split+'.jsonl')
  with path.open('x',encoding='utf8',newline='\n')as out:
   for row in eligible:out.write(json.dumps(row,ensure_ascii=False,sort_keys=True,separators=(',',':'))+'\n')
  result[split]={'path':path.name,'records':len(eligible),'sha256':sha(path),'bytes':path.stat().st_size,'positive_actions':dict(actions),'context_eligible_by_max_length':dict(lengths),'intentional_bad_targets_omitted':removed}
 result['files']={name:sha(ROOT/name) for name in ['manifest.json','verification.json','outcomes.jsonl','train.jsonl','dev.jsonl','sft-train.jsonl','sft-dev.jsonl']}
 (ROOT/'READY.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf8')
 print({s:result[s]['records'] for s in ('train','dev')})
if __name__=='__main__':main()
