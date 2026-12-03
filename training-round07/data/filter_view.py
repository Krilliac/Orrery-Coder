"""Create an immutable subset view when independent evaluation reserves an adjacent family."""
from pathlib import Path
import argparse
from collections import Counter
import hashlib
import json
import shutil

EXCLUDE={'4896613fe186f9e9a9d08b205fe292c7953ef7c026a2312548868363032a5df1'}


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    parser=argparse.ArgumentParser();parser.add_argument('source',type=Path);parser.add_argument('output',type=Path);args=parser.parse_args()
    audit=json.loads((args.source/'AUDIT.json').read_text());assert audit['passed']and audit['independent_wasi_scope']=='all'
    args.output.mkdir(parents=True,exist_ok=False);manifest=json.loads((args.source/'manifest.json').read_text())
    retained={};source_proof={}
    for name in ('train.jsonl','dev.jsonl','proof.jsonl'):
        assert sha(args.source/name)==manifest['files'][name]
        count=0;kept=[]
        with (args.source/name).open(encoding='utf8')as stream,(args.output/name).open('x',encoding='utf8',newline='\n')as sink:
            for line in stream:
                row=json.loads(line)
                if row['family']in EXCLUDE:count+=1;continue
                sink.write(line);kept.append(row)
        retained[name]=kept;source_proof[name]={'removed':count,'source_sha256':sha(args.source/name)}
    families={k:v for k,v in json.loads((args.source/'families.json').read_text()).items()if k not in EXCLUDE}
    (args.output/'families.json').write_text(json.dumps(families,indent=2)+'\n',encoding='utf8')
    shutil.copyfile(args.source/'exclusions.json',args.output/'exclusions.json')
    for split in ('train','dev'):
        rows=retained[split+'.jsonl'];manifest['rows'][split]=len(rows);manifest['functions'][split]=len({r['family']for r in rows});manifest['episodes'][split]=len({r['episode_id']for r in rows})
        manifest['counts_by_origin'][split]=dict(Counter(r['origin']for r in rows));manifest['counts_by_action'][split]=dict(Counter(r['action']for r in rows))
    manifest['tag']=args.output.name
    manifest['immutable_subset']={'parent_manifest_sha256':sha(args.source/'manifest.json'),'parent_full_audit_sha256':sha(args.source/'AUDIT.json'),'excluded_families':sorted(EXCLUDE),'reason':'Independent evaluator requested excluding all recursive max-depth neighbors of nested_list_depth. No evaluation fixture content used.','selection':'Byte-for-byte retention of all other supervised rows; no new examples or labels.'}
    manifest['files']={name:sha(args.output/name)for name in manifest['files']}
    manifest['prompt_finalization']['rows_after']=manifest['rows']['train']+manifest['rows']['dev']
    (args.output/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n',encoding='utf8')
    report={'passed':True,'derived_from_full_independent_wasi_audit':sha(args.source/'AUDIT.json'),'fresh_execution_repeated':False,'labels':'All retained references/mutations were independently replayed in the parent audit; this is only a subset.','excluded_families':sorted(EXCLUDE),'row_counts':manifest['rows'],'functions':manifest['functions'],'source_proof':source_proof,'files':{name:sha(args.output/name)for name in ('train.jsonl','dev.jsonl','proof.jsonl','manifest.json')}}
    (args.output/'AUDIT.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf8')
    print(json.dumps(report))


if __name__=='__main__':main()
