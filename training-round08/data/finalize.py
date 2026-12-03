"""Expose all development oracle misses and root compact-tool paths before final audit."""
from pathlib import Path
import hashlib
import importlib.util
import json
import shutil

H=Path(__file__).resolve().parent;ROUND=H.parent


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def rows(p):return [json.loads(line)for line in p.read_text(encoding='utf8').splitlines()if line.strip()]


def main():
    out=H/'v1'
    if (out/'AUDIT.json').exists():raise ValueError('Keep audited slice immutable')
    spec=importlib.util.spec_from_file_location('frozen_r08_proposals',ROUND/'proposals.py');module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    manifest=json.loads((out/'manifest.json').read_text());assert sha(ROUND/'proposals.py')==manifest['generator_sha256']
    eligible={r['id']:r for r in rows(out/'ranker-dev.jsonl')};proof={r['id']:r for r in rows(out/'proof.jsonl')};all_groups=[]
    for case in rows(out/'cases-dev.jsonl'):
        if case['id']in eligible:
            group={**eligible[case['id']],'ranker_pairwise_loss_eligible':True}
        else:
            proposed={r['source_sha256']:r for r in module.propose(case['source'],12)}
            labels=proof[case['id']]['labelled_candidates'];candidates=[]
            for label in labels:
                assert label['origin']=='generic_source_only'and label['source_sha256']in proposed
                candidates.append({**proposed[label['source_sha256']],**label})
            candidates.sort(key=lambda c:hashlib.sha256(('ranker-candidate-order'+case['id']+c['source_sha256']).encode()).hexdigest())
            group={k:v for k,v in case.items()if k not in {'reference','extra_tests'}}
            group.update(candidates=candidates,ranker_pairwise_loss_eligible=any(c['correct']for c in candidates)and any(not c['correct']for c in candidates))
        all_groups.append(group)
    path=out/'ranker-dev-all.jsonl'
    with path.open('x',encoding='utf8',newline='\n')as sink:
        for group in all_groups:sink.write(json.dumps(group,ensure_ascii=False)+'\n')
    manifest['files'][path.name]=sha(path)
    manifest['ranker_dev_coverage']={'all_cases':len(all_groups),'positive_and_negative_groups':len(eligible),'groups_with_any_correct_candidate':sum(any(c['correct']for c in g['candidates'])for g in all_groups),'gold_insertion':False,'checkpoint_selection':'Use ranker-dev-all: all groups count in top1; all-negative/empty groups are misses. Pairwise loss only where both label classes exist.'}
    for split in ('train','dev'):
        source=out/('tool-'+split+'.jsonl');target=H/(split+'.jsonl')
        if target.exists():raise FileExistsError('Preserve root compact split')
        shutil.copyfile(source,target);assert sha(source)==sha(target)
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n',encoding='utf8',newline='\n')
    print(json.dumps({'dev_coverage':manifest['ranker_dev_coverage'],'ranker_dev_all_sha256':sha(path),'root_tool_train_sha256':sha(H/'train.jsonl'),'root_tool_dev_sha256':sha(H/'dev.jsonl')}),flush=True)


if __name__=='__main__':main()
