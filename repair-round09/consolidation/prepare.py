"""Create current-export docs-action/grounded-answer SFT and fixed unseen-fact tests."""
from pathlib import Path
from collections import Counter
import json
import shutil
import argparse
from common import H,W,KNOWLEDGE,ROOT,sha,read,rows,write,library,memory_module


def subject(question):
    if question.startswith('What is the '):return question[len('What is the '):].rstrip('?')
    if question.startswith('What does '):return question[len('What does '):].removesuffix(' return?')
    return question.rstrip('?')


def prompt(row,variant):
    query=row['question'];topic=subject(query)
    forms=[query,'Please check the current approved documentation for '+topic+'.','Look up the source-backed result for '+topic+'.',
        'I need a verified current answer about '+topic+'. What does the source say?']
    return 'Project scope: '+row['scope']+'. '+forms[variant]+' Use docs before answering an unfamiliar project fact. After evidence, return final with only the short value.'


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--out',type=Path,default=H/'prepared');args=parser.parse_args()
    out=args.out;out.mkdir(parents=True,exist_ok=False)
    memory=memory_module()
    from orrery.tool_protocol import TOOL_SYSTEM,wire,observation_content
    facts=[];bindings={str(KNOWLEDGE/'memory.py'):sha(KNOWLEDGE/'memory.py')};receipts={};status=[]
    for scope,label in (('demo-alpha','alpha'),('demo-beta','beta')):
        export=KNOWLEDGE/'demo'/(label+'-verified-v1.jsonl');bindings[str(export)]=sha(export)
        catalog=KNOWLEDGE/'demo'/scope/'catalog.json';bindings[str(catalog)]=sha(catalog)
        registration=read(catalog)
        for source in registration['sources']:
            assert source['trusted']is True
            path=catalog.parent/source['path'];assert path.resolve().is_relative_to(catalog.parent.resolve())
            bindings[str(path)]=sha(path)
        with library(scope,H/'runtime-memory')as lib:
            selected=rows(export)
            for row in selected:
                assert row['approved']is True and row['status']=='verified'and row['schema']=='orrery-verified-knowledge-row-v1'
                valid=lib.validate_record(row);assert valid.get('valid')and valid.get('approved')
                receipt=lib.lookup({'query':row['question']});assert receipt['ok']and receipt['knowledge']['fact_id']==row['fact_id']
                assert receipt['knowledge']['evidence_digest']==row['evidence_digest']and receipt['knowledge']['source_sha256']==row['source_sha256']
                facts.append(row);receipts[row['fact_id']]=receipt
            status.append(lib.status())
    subjects={row['question']:row['tag']for row in facts}
    held_questions=set()
    for tag in sorted(set(subjects.values())):
        eligible=sorted((q for q,t in subjects.items()if t==tag),key=lambda q:sha('r09-consolidation-held-subject-v1'+q))
        held_questions.add(eligible[0])
    train=[];tests=[];seen_test_questions=set()
    for row in facts:
        is_unseen=row['question']in held_questions
        if not is_unseen:
            for variant in range(3):
                request=prompt(row,variant);messages=[{'role':'system','content':TOOL_SYSTEM},{'role':'user','content':request}]
                action=wire({'tool':'docs','args':{'query':row['question']}})
                meta={'fact_id':row['fact_id'],'scope':row['scope'],'source_id':row['source_id'],'source_sha256':row['source_sha256'],'evidence_digest':row['evidence_digest'],'tag':row['tag']}
                train.append({**meta,'id':row['fact_id']+'/lookup/'+str(variant),'messages':messages,'response':action,'target_format':'tool','stage':'docs_request'})
                answer=wire({'tool':'final','args':{'answer':row['answer'],'confidence':'high','status':'complete'}})
                contextual=messages+[{'role':'assistant','content':action},{'role':'tool','content':observation_content(receipts[row['fact_id']])}]
                train.append({**meta,'id':row['fact_id']+'/answer/'+str(variant),'messages':contextual,'response':answer,'target_format':'tool','stage':'actual_observation_to_final','observation_origin':'actual_persistent_library_lookup_host_scheduled'})
        # Each scope: both genuinely unseen subjects +one seen subject per tag.
        key=(row['scope'],row['tag'])
        if is_unseen or key not in seen_test_questions:
            tests.append({'id':'memory-test-'+sha(row['fact_id'])[:14],'fact_id':row['fact_id'],'scope':row['scope'],'request':prompt(row,3),
                'canonical_query':row['question'],'expected_answer':row['answer'],'unseen_fact':is_unseen,'tag':row['tag'],'actual_receipt':receipts[row['fact_id']]})
            if not is_unseen:seen_test_questions.add(key)
    # Build a small historical TRAIN-only coding guard, never R09 held-out data.
    guard=[];families=set();fixtures={r['id']:r for r in rows(W/'repair-round06/data/fixtures.jsonl')}
    for row in rows(W/'repair-round06/data/train.jsonl'):
        if row['family']in families:continue
        families.add(row['family']);case=fixtures[row['group_id']]
        guard.append({'id':row['id'],'family':row['family'],'messages':row['messages'],'response':row['chosen'],'path':case['path'],
            'source':case['source'],'tests':case['tests']+case['private'],'origin':'historical_approved_R06_TRAIN_guard_only'})
        if len(guard)==4:break
    for name,items in (('facts.jsonl',facts),('train.jsonl',train),('eval.jsonl',tests),('guard.jsonl',guard)):
        with (out/name).open('x',encoding='utf8',newline='\n')as stream:
            for row in items:stream.write(json.dumps(row,ensure_ascii=False)+'\n')
    write(out/'actual-retrievals.json',receipts)
    write(out/'manifest.json',{'sealed':True,'fact_rows':len(facts),'training_rows':len(train),'training_fact_ids':sorted({r['fact_id']for r in train}),
        'withheld_subject_questions':sorted(held_questions),'evaluation_cases':len(tests),'unseen_fact_cases':sum(r['unseen_fact']for r in tests),'guard_cases':len(guard),
        'counts_by_tag':dict(Counter(r['tag']for r in facts)),'bindings':bindings,'files':{name:sha(out/name)for name in ('facts.jsonl','train.jsonl','eval.jsonl','guard.jsonl','actual-retrievals.json')},
        'live_memory_status':status,'facts':'Four explicitly synthetic current demo-project settings and three real Python API behaviors per scope. No production-project capability claim.',
        'discovery':'SFT targets/observation prefixes host-scheduled from actual approved lookups. Raw model-selected docs episodes evaluated separately. No model event fabricated.',
        'split':'One subject per tag held out across both scopes, fixed hash before model run. Variant3 wording held out for every evaluated subject. Training only variants0..2 and remaining factIDs.',
        'ownership':'Actual persistent-memory API with isolated consolidation-owned audit DBs and live approved catalogs/sources; original knowledge DB untouched.'})
    print(json.dumps({'bundle':str(out),'facts':len(facts),'train':len(train),'eval':len(tests),'unseen':sum(r['unseen_fact']for r in tests),'manifest_sha256':sha(out/'manifest.json')}),flush=True)


if __name__=='__main__':main()
