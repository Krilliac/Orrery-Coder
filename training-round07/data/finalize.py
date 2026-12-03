"""Preserve complete upstream problem statements and drop whole oversized function families before freeze."""
from pathlib import Path
import argparse
from collections import Counter
import hashlib
import json
from tokenizers import Tokenizer

H=Path(__file__).resolve().parent
W=H.parents[1]
UPSTREAM=Path('D:/CodexScratch/orrery-coder-20261201/data/instruct-03')


def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def read_rows(p):
    with p.open(encoding='utf8')as stream:
        return [json.loads(line)for line in stream if line.strip()]


def dump_rows(p,rows):
    temporary=p.with_suffix(p.suffix+'.pending')
    with temporary.open('x',encoding='utf8',newline='\n')as sink:
        for row in rows:sink.write(json.dumps(row,ensure_ascii=False)+'\n')
    temporary.replace(p)


def main():
    p=argparse.ArgumentParser();p.add_argument('slice',type=Path);args=p.parse_args();root=args.slice
    if (root/'AUDIT.json').exists():raise ValueError('Preserve independently audited frozen slice')
    manifest=json.loads((root/'manifest.json').read_text())
    statements={}
    for split in ('train','dev'):
        for row in read_rows(UPSTREAM/(split+'.jsonl')):statements[row['source']['row_id']]=row['prompt'].split('Expected interface:')[0].strip()
    proofs=read_rows(root/'proof.jsonl');proof_by_id={r['source_identity']:r for r in proofs}
    tokenizer_path=W/'repair-round06/base-release/tokenizer.json';tokenizer=Tokenizer.from_file(str(tokenizer_path))
    rows={s:read_rows(root/(s+'.jsonl'))for s in ('train','dev')};bad=set();before=sum(map(len,rows.values()));expanded=0
    for samples in rows.values():
        for row in samples:
            checks='\n'.join(proof_by_id[row['source_identity']]['visible_tests'])
            prefix=('Inspect solution.py against its contract. If it already passes the supplied checks, leave the file unchanged and report completion. 'if row['origin']=='fresh_verified_correct_final'else 'Inspect and repair solution.py, using the complete function contract and visible regression checks. ')
            previous=row['messages'][1]['content'];row['messages'][1]['content']=prefix+statements[row['source_identity']]+'\nVisible checks:\n'+checks
            expanded+=len(row['messages'][1]['content'])>len(previous)
            row['prompt_policy']='complete upstream natural problem statement; exact literal tool target'
            serialized='<bos>'+''.join('<|im_start|><|'+m['role']+'|>\n'+m['content']+'<|im_end|>'+('<eos>'if m['role']=='assistant'else '')+'\n'for m in row['messages'])+'<|im_start|><|assistant|>\n'
            n=len(tokenizer.encode(serialized,add_special_tokens=False).ids)+len(tokenizer.encode(row['response'],add_special_tokens=False).ids)+2
            row['context_tokens_with_target']=n
            if n>2048:bad.add(row['family'])
            row['identity_sha256']=hashlib.sha256(json.dumps([row['messages'],row['response']],sort_keys=True).encode()).hexdigest()
    for split in rows:
        rows[split]=[r for r in rows[split]if r['family']not in bad]
        dump_rows(root/(split+'.jsonl'),rows[split])
    proofs=[r for r in proofs if r['family']not in bad];dump_rows(root/'proof.jsonl',proofs)
    families={k:v for k,v in json.loads((root/'families.json').read_text()).items()if k not in bad}
    (root/'families.json').write_text(json.dumps(families,indent=2)+'\n',encoding='utf8',newline='\n')
    manifest['functions']={s:len({r['family']for r in samples})for s,samples in rows.items()}
    manifest['episodes']={s:len({r['episode_id']for r in samples})for s,samples in rows.items()}
    manifest['rows']={s:len(samples)for s,samples in rows.items()}
    manifest['counts_by_origin']={s:dict(Counter(r['origin']for r in samples))for s,samples in rows.items()}
    manifest['counts_by_action']={s:dict(Counter(r['action']for r in samples))for s,samples in rows.items()}
    manifest['prompt_finalization']={'complete_problem_statements':True,'expanded_rows':expanded,'whole_oversized_families_removed':len(bad),'rows_before':before,'rows_after':sum(map(len,rows.values())),'max_context_tokens_with_target':max(r['context_tokens_with_target']for samples in rows.values()for r in samples),'tokenizer_sha256':digest(tokenizer_path),'script_sha256':digest(Path(__file__))}
    manifest['files']={name:digest(root/name)for name in manifest['files']}
    (root/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n',encoding='utf8',newline='\n')
    print(json.dumps({'rows':manifest['rows'],'functions':manifest['functions'],'finalization':manifest['prompt_finalization']}),flush=True)


if __name__=='__main__':main()
