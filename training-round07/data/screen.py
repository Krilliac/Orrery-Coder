"""Consolidated metadata-only screen for existing synthesis and derived repair slices."""
from pathlib import Path
import argparse
from collections import Counter
import hashlib
import json
import re
import shutil
import build

H=Path(__file__).resolve().parent
SOURCE=build.SOURCE
EXTRA=re.compile(r'depth|height',re.I)


def sha(p):
    with p.open('rb')as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def write(p,obj):p.write_text(json.dumps(obj,indent=2,ensure_ascii=False)+'\n',encoding='utf8',newline='\n')


def rows(p):
    with p.open(encoding='utf8')as stream:
        for line in stream:
            if line.strip():yield json.loads(line),line


def build_screen():
    native=json.loads((SOURCE/'manifest.json').read_text());metadata={};initial={};bad_groups=set();bad_problems=set()
    for split in ('train','dev'):
        assert sha(SOURCE/(split+'.jsonl'))==native['files'][split+'.jsonl']['sha256']
        for row,line in rows(SOURCE/(split+'.jsonl')):
            source=row['source'];identity=source['row_id'];text=row['prompt']+'\n'+row['response']
            assert source['split']==split
            metadata[identity]={'split':split,'group':source['group_id'],'problem':source['problem_sha256'],'source_identity':identity}
            extra=EXTRA.search(text);domain=build.DOMAIN_BLOCK.search(text)
            if extra or domain:
                reason='reserved-depth-height-neighbor'if extra else 'reserved-or-prior-domain:'+domain.group(0).lower()
                initial[identity]=reason;bad_groups.add(source['group_id']);bad_problems.add(source['problem_sha256'])
    removed=[]
    for identity,meta in metadata.items():
        if identity in initial or meta['group']in bad_groups or meta['problem']in bad_problems:
            removed.append({**meta,'domain':initial.get(identity,'same-source-group-or-problem-as-flagged-example')})
    result={'complete':True,'policy':'One consolidated conservative screen; full original question/code metadata only, no hidden fixture access. Known depth and height synonyms reserved. Propagate within original AST source groups and problem identities. Retained raw-source lines remain byte-identical.','source_revision':'8f3ba5bafe4d6e8db46082cf7ae6741bc370604d','source_files':{name:sha(SOURCE/name)for name in ('train.jsonl','dev.jsonl','manifest.json')},'reserved_families':build.EXCLUSIONS,'base_pattern':build.DOMAIN_BLOCK.pattern,'additional_pattern':EXTRA.pattern,'removed':removed,'removed_rows':dict(Counter(r['split']for r in removed)),'removed_group_counts':{split:len({r['group']for r in removed if r['split']==split})for split in ('train','dev')},'reason_counts':dict(Counter(r['domain']for r in removed)),'screen_sha256':sha(Path(__file__))}
    write(H/'SOURCE_SCREEN.json',result)
    return result


def raw_view(screen,out):
    blocked={r['source_identity']for r in screen['removed']};out.mkdir(parents=True,exist_ok=False);counts={};seen={};removed_ids={}
    for split in ('train','dev'):
        kept=0;groups=set();removed_ids[split]=[]
        with (out/(split+'.jsonl')).open('x',encoding='utf8',newline='\n')as sink:
            for row,line in rows(SOURCE/(split+'.jsonl')):
                identity=row['source']['row_id']
                if identity in blocked:removed_ids[split].append(identity);continue
                sink.write(line);kept+=1;groups.add(row['source']['group_id'])
        counts[split]=kept;seen[split]=groups
    assert seen['train'].isdisjoint(seen['dev'])
    write(out/'removed.json',removed_ids)
    result={'sealed':True,'format':'Original prompt,response,source,language JSONL; response remains raw complete Python code','rows':counts,'groups':{k:len(v)for k,v in seen.items()},'source_screen_sha256':sha(H/'SOURCE_SCREEN.json'),'original_rows':{'train':8564,'dev':436},'removed_rows':screen['removed_rows'],'removed_groups':screen['removed_group_counts'],'files':{name:sha(out/name)for name in ('train.jsonl','dev.jsonl','removed.json')},'verification':'Retained source bytes untouched. Original all-provider-tests WASI verification inherited; no source execution or new correctness claim. Original train/dev source-group separation preserved.'}
    write(out/'manifest.json',result);print('BROAD_SEALED',json.dumps(result),flush=True)


def sft_view(screen,source,out,in_place=False):
    if in_place and (source/'AUDIT.json').exists():raise ValueError('Never mutate an audited frozen slice')
    manifest=json.loads((source/'manifest.json').read_text());before={name:sha(source/name)for name in ('train.jsonl','dev.jsonl','proof.jsonl','manifest.json')}
    blocked={r['source_identity']:r['domain']for r in screen['removed']}
    kept={};removed=[];bad_families=set()
    for name in ('train.jsonl','dev.jsonl','proof.jsonl'):
        kept[name]=[]
        for row,line in rows(source/name):
            if row['source_identity']in blocked:
                bad_families.add(row['family'])
                if name=='proof.jsonl':removed.append({'source_identity':row['source_identity'],'family':row['family'],'episode_id':row['episode_id'],'domain':blocked[row['source_identity']]})
            else:kept[name].append((row,line))
    if not in_place:out.mkdir(parents=True,exist_ok=False)
    for name,records in kept.items():
        temporary=out/(name+'.pending')
        with temporary.open('x',encoding='utf8',newline='\n')as sink:
            for row,line in records:sink.write(line)
        temporary.replace(out/name)
    families={k:v for k,v in json.loads((source/'families.json').read_text()).items()if k not in bad_families}
    write(out/'families.json',families)
    if not in_place:shutil.copyfile(source/'exclusions.json',out/'exclusions.json')
    write(out/'removed.json',removed)
    for split in ('train','dev'):
        records=[r for r,_ in kept[split+'.jsonl']]
        manifest['rows'][split]=len(records);manifest['functions'][split]=len({r['family']for r in records});manifest['episodes'][split]=len({r['episode_id']for r in records})
        manifest['counts_by_origin'][split]=dict(Counter(r['origin']for r in records));manifest['counts_by_action'][split]=dict(Counter(r['action']for r in records))
    manifest['tag']=out.name
    manifest['consolidated_screen']={'source_screen_sha256':sha(H/'SOURCE_SCREEN.json'),'parent_files_sha256':before,'removed_functions':len(removed),'removed_families':sorted(bad_families),'removed_ids_file':'removed.json','row_policy':'Retained rows are byte-identical; no source semantics or labels changed.'}
    manifest['files']={name:sha(out/name)for name in manifest['files']};manifest['files']['removed.json']=sha(out/'removed.json')
    if 'prompt_finalization'in manifest:manifest['prompt_finalization']['rows_after']=sum(manifest['rows'].values())
    write(out/'manifest.json',manifest)
    if not in_place:
        audit=json.loads((source/'AUDIT.json').read_text());assert audit['passed']and audit.get('independent_wasi_scope')=='all'
        write(out/'AUDIT.json',{'passed':True,'derived_from_full_independent_wasi_audit':sha(source/'AUDIT.json'),'fresh_execution_repeated':False,'scope':'Byte-identical subset of fully audited parent. All retained reference/mutant labels were independently replayed there.','source_screen_sha256':sha(H/'SOURCE_SCREEN.json'),'rows':manifest['rows'],'functions':manifest['functions'],'removed_functions':len(removed),'files':{name:sha(out/name)for name in ('train.jsonl','dev.jsonl','proof.jsonl','manifest.json','removed.json')}})
    print('REPAIR_SCREENED',json.dumps({'path':str(out),'rows':manifest['rows'],'functions':manifest['functions'],'removed_functions':len(removed),'files':{name:sha(out/name)for name in ('train.jsonl','dev.jsonl')}}),flush=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('--initialize',action='store_true');p.add_argument('--sft',type=Path);p.add_argument('--out',type=Path);p.add_argument('--in-place',action='store_true');args=p.parse_args()
    if args.initialize:
        if (H/'SOURCE_SCREEN.json').exists():raise FileExistsError('Preserve consolidated source-screen version')
        screen=build_screen();raw_view(screen,H/'broad-screened');sft_view(screen,H/'v1',H/'v1-safe');return
    screen=json.loads((H/'SOURCE_SCREEN.json').read_text())
    if not args.sft:p.error('Specify --sft for application of the frozen consolidated screen')
    if args.in_place:out=args.sft
    elif args.out:out=args.out
    else:p.error('Specify --out or --in-place')
    sft_view(screen,args.sft,out,args.in_place)


if __name__=='__main__':main()
