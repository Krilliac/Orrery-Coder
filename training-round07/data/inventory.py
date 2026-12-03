"""Compact read-only inventory of approved local training corpora, excluding evaluation."""
from pathlib import Path
from collections import Counter
import json
import hashlib

H=Path(__file__).resolve().parent
W=H.parents[1]
ROOT=Path('D:/CodexScratch/orrery-coder-20261201/data')
TARGETS=[W/'model-round04'/name for name in ('curriculum','mutations','mix-new','mix-new-clean','mix-repair')]
TARGETS += [ROOT/name for name in ('verified-functions-02','workspace-repairs-v1','tool-dialogues','tool-repair-combined','instructions-final','instructions-frozen-r1','instructions-screened','sft-v3','tool-learning','tool-mix-workspace-repair')]


def main():
    out=[]
    for root in TARGETS:
        if not root.exists():continue
        for p in root.rglob('*'):
            if not p.is_file() or len(p.relative_to(root).parts)>2 or p.suffix not in {'.jsonl','.json','.md','.py'}:continue
            if any(x in p.name.lower() for x in ('eval','held','final-test','private')):continue
            record={'path':str(p),'bytes':p.stat().st_size}
            if p.suffix=='.jsonl':
                count=0;origins=Counter();families=Counter();first=None
                with p.open(encoding='utf-8-sig') as source:
                    for line in source:
                        if not line.strip():continue
                        row=json.loads(line);count+=1
                        if first is None:first=row
                        if isinstance(row,dict):
                            origins[str(row.get('source',row.get('origin','unknown')))[:100]]+=1
                            families[str(row.get('family','unknown'))]+=1
                record.update(rows=count,keys=list(first or {}),origins=origins.most_common(8),families=families.most_common(12))
                if isinstance(first,dict):record['sample']={k:v for k,v in first.items() if k not in {'messages','prompt','response','tests','private','reference','source_code','source'}}
                if isinstance(first,dict) and 'messages'in first:record['message_roles']=[m.get('role')for m in first['messages']];record['response_prefix']=str(first.get('response',''))[:150]
            elif p.suffix=='.json' and p.stat().st_size<15000:
                record['metadata']=json.loads(p.read_text(encoding='utf-8-sig'))
            out.append(record)
    (H/'inventory.json').write_text(json.dumps(out,indent=2,default=list)+'\n',encoding='utf8')
    print(json.dumps([{'path':r['path'],'bytes':r['bytes'],'rows':r.get('rows'),'keys':r.get('keys')}for r in out]))


if __name__=='__main__':main()
