"""Independently replay the published round-four workspace demonstrations."""
from pathlib import Path
from collections import Counter
import ast,hashlib,json,os,sys,tempfile,time

import argparse
_args = argparse.ArgumentParser(description=__doc__)
_args.add_argument('--repo',type=Path,default=Path.cwd(),help='Checkout containing orrery/')
_args.add_argument('--assets',type=Path,required=True,help='Local eval assets containing wasm/runtime')
_args.add_argument('--tokenizer',type=Path,required=True,help='Original native 32768-token tokenizer directory')
_args.add_argument('--out',type=Path,required=True,help='Fresh working output directory')
_cfg = _args.parse_args()
ROOT=_cfg.out.resolve()
REPO=_cfg.repo.resolve()
ASSETS=_cfg.assets.resolve()
TOKENIZER=_cfg.tokenizer.resolve()
sys.path.insert(0,str(REPO))
sys.path.append(str(ASSETS/'wasm/runtime-env/Lib/site-packages'))
os.environ.update(CUDA_VISIBLE_DEVICES='-1',HF_HUB_OFFLINE='1',OMP_NUM_THREADS='1')
def canonical(x):return json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(',',':'))
def sha(x):return hashlib.sha256(x).hexdigest()
def digest(x):return sha(canonical(x).encode())

def main():
 from orrery.tool_protocol import TOOL_SYSTEM,parse_action,observation_content,wire
 from orrery.tool_agent import open_judge
 from orrery.workspace_tools import WorkspaceTools
 from orrery.coder_workspace_session import workspace_test_runner
 from orrery.posttrain_code import configure_chat_tokenizer,encode_conversation
 from transformers import PreTrainedTokenizerFast
 began=time.monotonic();manifest=json.loads((ROOT/'manifest.json').read_text(encoding='utf8'))
 assert manifest['complete'] and manifest['native_system_sha256']==sha(TOOL_SYSTEM.encode())
 original=[json.loads(l) for l in (ROOT/'outcomes.jsonl').read_text(encoding='utf8').splitlines()]
 rows={split:[json.loads(l) for l in (ROOT/(split+'.jsonl')).read_text(encoding='utf8').splitlines()] for split in ('train','dev')}
 assert sha((ROOT/'outcomes.jsonl').read_bytes())==manifest['outcomes_sha256']
 tokenizer=configure_chat_tokenizer(PreTrainedTokenizerFast.from_pretrained(TOKENIZER,local_files_only=True),tool_mode=True)
 byid={o['scenario']:o for o in original};seen=set();samples=Counter();context=Counter();actions=Counter();replayed=[]
 for split,items in rows.items():
  assert sha((ROOT/(split+'.jsonl')).read_bytes())==manifest['splits'][split]['sha256']
  for r in items:
   src=r['source'];scenario=byid[src['scenario']];i=src['step'];a=parse_action(r['response']);key=(src['scenario'],i)
   assert key not in seen;seen.add(key)
   assert src['split']==split==scenario['split'] and src['outcome_sha256']==scenario['outcome_sha256']
   assert src['group_id']==scenario['group_id'] and src['fixture_sha256']==digest(scenario['fixture_files'])
   assert a==scenario['events'][i]['action'] and r['messages'][0]=={'role':'system','content':TOOL_SYSTEM}
   encoded=encode_conversation(tokenizer,r['messages'],r['response'],2048,tool_mode=True)
   assert encoded and len(encoded['input_ids'])==r['context_tokens_with_target']
   samples[split]+=1;context[r['dropped_complete_pairs']]+=1;actions[a['tool']]+=1
 groups={s:{r['source']['group_id'] for r in records} for s,records in rows.items()};assert not groups['train']&groups['dev']
 judge=open_judge(ASSETS)
 try:
  for o in original:
   payload=dict(o);sealed=payload.pop('outcome_sha256');assert digest(payload)==sealed
   with tempfile.TemporaryDirectory(dir=ROOT,prefix='replay-') as scratch:
    base=Path(scratch)
    for name,code in o['fixture_files'].items():
     p=base/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_text(code,encoding='utf8',newline='\n')
    tool=WorkspaceTools(base,allowed_files=o['fixture_files'],test_runner=workspace_test_runner(o['entry'],o['tests'],list(o['fixture_files']),judge))
    codes=[];rejected=0
    for ev in o['events']:
     if ev['action']['tool']=='final':
      assert codes==[1,0] and ev['action']['args']['status']=='complete';continue
     result=tool.run(ev['action']);prior=ev['observation']
     assert result['tool']==prior['tool'] and result['ok']==prior['ok'] and result['returncode']==prior['returncode']
     if ev['action']['tool']=='tests':codes.append(result['returncode'])
     if ev['action']['tool']=='edit' and not result['ok']:rejected+=1
    assert (base/next(e['action']['args']['path'] for e in o['events'] if e['action']['tool']=='edit')).read_text(encoding='utf8')==o['reference']
    replayed.append({'scenario':o['scenario'],'test_returncodes':codes,'rejected_edits':rejected})
   if len(replayed)%30==0:print('REPLAYED',len(replayed),flush=True)
 finally:judge.close()
 assert len(replayed)==150
 out={'passed':True,'workspaces_replayed':len(replayed),'native_tool_actions':dict(actions),'samples':dict(samples),'context_dropped_pairs_distribution':dict(context),'wasi_checks_replayed':300,'failed_before_passed_after':150,'family_disjoint':True,'group_counts':{k:len(v) for k,v in groups.items()},'actual_rejected_edit_recoveries':sum(r['rejected_edits'] for r in replayed),'file_sha256':{name:sha((ROOT/name).read_bytes()) for name in ['train.jsonl','dev.jsonl','outcomes.jsonl','manifest.json']},'seconds':round(time.monotonic()-began,3),'replays':replayed}
 (ROOT/'verification.json').write_text(json.dumps(out,indent=2)+'\n',encoding='utf8');print(json.dumps({k:v for k,v in out.items() if k not in ('replays','file_sha256')}))

if __name__=='__main__':main()
