"""Build native-context, action-balanced SFT mixtures without reading confirmation fixtures."""
from collections import Counter,defaultdict
from pathlib import Path
import argparse
import hashlib
import json
import random
import sys

_parser=argparse.ArgumentParser(description=__doc__)
_parser.add_argument('phase',choices=['repair','new','new-clean'])
_parser.add_argument('--run-root',type=Path,required=True,help='Prior run root containing runs/foundation-03/sft-data')
_parser.add_argument('--model',type=Path,required=True,help='Native dense parent tokenizer/model directory')
_parser.add_argument('--repo',type=Path,default=Path.cwd())
_parser.add_argument('--out-root',type=Path,required=True,help='Fresh parent for mix-<phase> output')
_parser.add_argument('--extra',nargs=2,action='append',default=[])
_cfg=_parser.parse_args()
HERE=_cfg.out_root.resolve()
RUN=_cfg.run_root.resolve()
REPO=_cfg.repo.resolve()
sys.path.insert(0,str(REPO))
from orrery.tool_protocol import TOOL_SYSTEM,parse_action
from orrery.posttrain_code import conversation_token_ids,configure_chat_tokenizer,encode_conversation,_prompt_key,_conversation_key
from transformers import PreTrainedTokenizerFast
BASE=_cfg.model.resolve()

def digest(path):
    with path.open('rb') as inp:return hashlib.file_digest(inp,'sha256').hexdigest()

def load(path):
    with path.open(encoding='utf8') as inp:
        for line in inp:
            if line.strip():yield json.loads(line)

def splitpath(label,folder,split):
    if label=='curriculum':
        path=folder/('sft-'+split+'.jsonl')
        receipt=json.loads((folder/'READY.json').read_text())
        if digest(path)!=receipt[split]['sha256']:raise ValueError('Curriculum digest mismatch')
    elif label=='mutations':
        path=folder/('validation.jsonl' if split=='dev' else 'train.jsonl')
        receipt=json.loads((folder/'manifest.json').read_text())
        expected={'train.jsonl':'c5515c505d578d8bca317077785ba26bafa109c7d8caef52d377b1cddd669553','validation.jsonl':'a34a03912206350e70ff549dce48a5946af64363d343538ece9365c444e76de7'}
        if digest(path)!=expected[path.name]:raise ValueError('Mutation digest mismatch')
    else:raise ValueError('Unknown training input')
    return path

def identities(meta):
    ids=set()
    if not isinstance(meta,dict):return ids
    for source in [meta,meta.get('upstream') or {}]:
        if not isinstance(source,dict):continue
        for k in ('group_id','fixture_sha256','problem_sha256','code_sha256','source_row_sha256','episode_id'):
            if source.get(k):ids.add((k,str(source[k])))
        if source.get('repo') and source.get('row_id') is not None:
            ids.add(('upstream',str(source['repo'])+'/'+str(source['row_id'])))
        if source.get('kind')=='original-executed-workspace-round04' and source.get('family'):
            ids.add(('family04',source['family']))
    return ids

def build(phase,extras):
    out=HERE/('mix-'+phase)
    out.mkdir(exist_ok=True)
    if (out/'manifest.json').is_file():raise FileExistsError('A sealed mixture already exists')
    tok=configure_chat_tokenizer(PreTrainedTokenizerFast.from_pretrained(BASE,local_files_only=True))
    report={'phase':phase,'runtime_system_sha256':hashlib.sha256(TOOL_SYSTEM.encode()).hexdigest(),'inputs':{}}
    dev_users=set();dev_prefix=set();dev_groups=set()
    for split in ['dev','train']:
        rng=random.Random(43229 if split=='train' else 38937)
        old=RUN/f'runs/foundation-03/sft-data/{split}.jsonl'
        paths=[('replay',old)]+[(k,splitpath(k,Path(v),split)) for k,v in extras]
        buckets=defaultdict(list);counts=Counter();seen=set();retained=Counter();hist=Counter()
        for label,path in paths:
            report['inputs'][str(path)]=digest(path)
            for row in load(path):
                if split=='train' and dev_groups.intersection(identities(row.get('source',{}))):
                    counts['overlapping development source group']+=1;continue
                if split=='dev' and label!='replay':dev_groups.update(identities(row.get('source',{})))
                fmt=row.get('target_format','tool' if row.get('messages') else 'chat')
                msgs=row.get('messages')
                ans=row['response']
                if fmt=='tool':
                    action=parse_action(ans);kind=action['tool']
                    if not msgs or msgs[0]['role']!='system':raise ValueError('Missing system prompt')
                    msgs=[{'role':'system','content':TOOL_SYSTEM},*msgs[1:]]
                    if kind=='edit':
                        fields=action['args']
                        if not isinstance(fields.get('old'),str) or fields['old']==fields.get('new'):
                            counts['discarded identical or nonliteral edit']+=1;continue
                    if kind=='tests' and any(m['role']=='assistant' and '"edit"' in m['content'] for m in msgs):kind='retest'
                    hist[label+'/available/'+kind]+=1
                else:
                    kind='code';msgs=msgs or [{'role':'user','content':row['prompt']}]
                key=_prompt_key(next(m['content'] for m in msgs if m['role']=='user'))
                if split=='train' and key in dev_users:counts['prompt cross split']+=1;continue
                cleaned={'messages':msgs,'response':ans,'target_format':fmt,'source':row.get('source',{})}
                buckets[label,kind].append((key,cleaned))
        rows=[]
        replay_caps={'edit':1100,'retest':470,'tests':260,'final':430,'read':180,'shell':120,'docs':30,'code':720}
        for (label,kind),options in buckets.items():
            rng.shuffle(options)
            if label=='replay':
                cap=replay_caps.get(kind,100)
                if phase in ('new','new-clean'):cap=max(40,cap//2) if kind!='code' else 650
                if split=='dev':cap=min(20,max(4,cap//15))
            else:cap=len(options)
            take=0
            for user,row in options:
                if take>=cap:break
                msgs=row['messages'];tool=row['target_format']=='tool'
                if tool:
                    if len(tok.encode(row['response'],add_special_tokens=False))+2>192:
                        counts['action exceeds generation budget']+=1;continue
                    prefix=conversation_token_ids(tok,msgs,True)
                    pairs=0
                    while len(prefix)+192>2048 and len(msgs)>=6 and [m['role'] for m in msgs[2:4]]==['assistant','tool']:
                        msgs=msgs[:2]+msgs[4:];prefix=conversation_token_ids(tok,msgs,True);pairs+=1
                    if len(prefix)+192>2048:counts['runtime context exceeds budget']+=1;continue
                    if pairs:counts['prefixes cropped as runtime']+=1
                    row['messages']=msgs
                item=encode_conversation(tok,msgs,row['response'],2048,tool_mode=tool)
                if item is None:counts['over context limit']+=1;continue
                pkey=_conversation_key(msgs)
                if pkey in seen or (split=='train' and pkey in dev_prefix):counts['duplicate prefix']+=1;continue
                seen.add(pkey)
                if split=='dev':
                    dev_prefix.add(pkey);dev_users.add(user)
                    dev_groups.update(identities(row.get('source',{})))
                rows.append(row);take+=1;retained[label+'/'+kind]+=1
        rng.shuffle(rows)
        path=out/(split+'.jsonl')
        temporary=path.with_suffix('.pending')
        with temporary.open('w',encoding='utf8',newline='\n') as stream:
            for row in rows:stream.write(json.dumps(row,ensure_ascii=False,separators=(',',':'))+'\n')
        temporary.replace(path)
        report[split]={'rows':len(rows),'retained':dict(retained),'drops':dict(counts),'source_action_counts':dict(hist),'sha256':digest(path)}
    (out/'manifest.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf8')
    print('READY',phase,report['train']['rows'],report['dev']['rows'],report['train']['retained'],flush=True)

if __name__=='__main__':
    build(_cfg.phase,_cfg.extra)
