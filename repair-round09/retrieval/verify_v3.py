"""Frozen-query CPU verification; no outcome-driven retrieval-rule changes."""
import argparse
from collections import Counter
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time
from query import HERE,MEMORY,digest,query


def save(path,value):
    with path.open('x',encoding='utf8',newline='\n')as stream:stream.write(json.dumps(value,indent=2,ensure_ascii=False)+'\n')


def prepare():
    rule=json.loads((HERE/'RULE-FROZEN-v3.json').read_text());assert digest(HERE/'query.py')==rule['query_code_sha256']
    prompts=[('workers','Find the worker count for me.'),('batch','What batch size should we use?'),
             ('suffix','Please tell me the artifact suffix.'),('cache','Which cache mode is configured?'),
             ('sorted','What does the reference say about sorted([3, 1, 2])?'),('slice',"Please check the result of 'abc'[1:]."),
             ('get',"Get the current answer for {'x':0}.get('x',9).")]
    expected={'demo-alpha':dict(workers='3',batch='8',suffix='.alpha',cache='read-only',sorted='[1,2,3]',slice='bc',get='0'),
              'demo-beta':dict(workers='5',batch='16',suffix='.beta',cache='memory',sorted='[1,2,3]',slice='bc',get='0')}
    cases=[{'id':scope+'/'+name,'scope':scope,'question':question,'expected_answer':expected[scope][name],'expected_ok':True,'kind':'fresh_paraphrase'}for scope in expected for name,question in prompts]
    cases.extend([{'id':'alpha/absent','scope':'demo-alpha','question':'What is the configured retry limit?','expected_ok':False,'kind':'absent'},
                  {'id':'beta/ambiguous','scope':'demo-beta','question':'Please show the worker count and batch size.','expected_ok':False,'kind':'ambiguous'},
                  {'id':'alpha/underspecified','scope':'demo-alpha','question':'What is the configured setting?','expected_ok':False,'kind':'ambiguous'},
                  {'id':'alpha/altered-literal','scope':'demo-alpha','question':'What does sorted([3,2,1]) return?','expected_ok':False,'kind':'changed_expression'},
                  {'id':'beta/altered-sign','scope':'demo-beta','question':"What does 'abc'[-1:] return?",'expected_ok':False,'kind':'changed_expression'},
                  {'id':'beta/negated','scope':'demo-beta','question':'What is not the configured worker count?','expected_ok':False,'kind':'negation'}])
    cases.extend([{'id':'alpha/slice-boundary','scope':'demo-alpha','question':"What does 'abc'[:1] return?",'expected_ok':False,'kind':'static_safety_regression'},
                  {'id':'beta/method','scope':'demo-beta','question':"What does {'x':0}.clear('x',9) return?",'expected_ok':False,'kind':'static_safety_regression'},
                  {'id':'alpha/additional-transform','scope':'demo-alpha','question':'Tell me twice the configured worker count.','expected_ok':False,'kind':'static_safety_regression'}])
    save(HERE/'fresh-queries-v3.json',{'created_after_rule_freeze':True,'rule_sha256':rule['query_code_sha256'],'outcome_tuning_allowed':False,'note':'14new phrasing cases created after v3 freeze; six prior abstention controls retained as regression checks; three static safety regressions.','cases':cases})
    print({'prepared_queries':len(cases),'fresh_queries_sha256':digest(HERE/'fresh-queries-v3.json')},flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--prepare',action='store_true');p.add_argument('--run',action='store_true');args=p.parse_args()
    if args.prepare:prepare()
    if not args.run:return
    started=time.monotonic();rule=json.loads((HERE/'RULE-FROZEN-v3.json').read_text());plan=json.loads((HERE/'fresh-queries-v3.json').read_text())
    assert digest(HERE/'query.py')==rule['query_code_sha256']==plan['rule_sha256']
    output=HERE/'verification-v3';output.mkdir(exist_ok=False);results=[]
    for case in plan['cases']:
        receipt=query(case['question'],db_path=output/'scoped.sqlite',catalog_path=HERE.parent/'knowledge/demo'/case['scope']/'catalog.json',scope=case['scope'])
        passed=receipt['ok']==case['expected_ok']and(not case['expected_ok']or receipt['verified_answer']==case['expected_answer'])
        results.append({'id':case['id'],'kind':case['kind'],'passed':passed,'expected_ok':case['expected_ok'],'expected_answer':case.get('expected_answer'),'receipt':receipt})
        print({'id':case['id'],'passed':passed,'ok':receipt['ok'],'answer':receipt.get('verified_answer'),'reason':receipt['retrieval'].get('reason')},flush=True)
    # Restart a real Python process against the persistent, same-scope DB.
    restart_case=plan['cases'][0]
    command=[sys.executable,'-B',str(HERE/'query.py'),'--catalog',str(HERE.parent/'knowledge/demo/demo-alpha/catalog.json'),'--scope','demo-alpha','--question',restart_case['question'],'--db',str(output/'scoped.sqlite')]
    restarted=subprocess.run(command,capture_output=True,text=True,timeout=90)
    receipt=json.loads(restarted.stdout)if restarted.returncode==0 else None
    restart={'passed':bool(receipt and receipt['ok']and receipt['verified_answer']=='3'),'returncode':restarted.returncode,'receipt':receipt,'stderr':restarted.stderr[:400]}
    # Isolated source fixtures; original demo source/catalog files are immutable.
    fixture=output/'revision-fixture';fixture.mkdir();original=HERE.parent/'knowledge/demo/demo-alpha'
    for name in('catalog.json','settings.json','python-notes.json'):shutil.copyfile(original/name,fixture/name)
    source_original=digest(original/'settings.json');catalog_original=digest(original/'catalog.json')
    before=query(restart_case['question'],db_path=output/'fixture.sqlite',catalog_path=fixture/'catalog.json',scope='demo-alpha')
    settings=json.loads((fixture/'settings.json').read_text());settings['worker_count']=13
    (fixture/'settings.json').write_text(json.dumps(settings)+'\n',encoding='utf8')
    catalog=json.loads((fixture/'catalog.json').read_text());catalog['sources'][0]['revision']='fixture-v2'
    (fixture/'catalog.json').write_text(json.dumps(catalog)+'\n',encoding='utf8')
    revised=query(restart_case['question'],db_path=output/'fixture.sqlite',catalog_path=fixture/'catalog.json',scope='demo-alpha')
    (fixture/'settings.json').unlink()
    deleted=query(restart_case['question'],db_path=output/'fixture.sqlite',catalog_path=fixture/'catalog.json',scope='demo-alpha')
    changes={'passed':before['ok']and before['verified_answer']=='3'and revised['ok']and revised['verified_answer']=='13'and revised['source']['revision']=='fixture-v2'and not deleted['ok'],
             'before':before,'revised':revised,'deleted':deleted,'originals_unchanged':digest(original/'settings.json')==source_original and digest(original/'catalog.json')==catalog_original}
    conflict=output/'conflict-fixture';conflict.mkdir()
    for name in('catalog.json','settings.json','python-notes.json'):shutil.copyfile(original/name,conflict/name)
    (conflict/'other.json').write_text('{"worker_count":99}\n',encoding='utf8')
    catalog=json.loads((conflict/'catalog.json').read_text());catalog['sources'].append({'id':'other-settings','path':'other.json','kind':'json_settings','trusted':True,'revision':'conflict-fixture','tag':'synthetic_project_settings','facts':[{'id':'other-workers','question':'What is the configured worker count?','pointer':['worker_count']}]})
    (conflict/'catalog.json').write_text(json.dumps(catalog)+'\n',encoding='utf8')
    conflict_receipt=query(restart_case['question'],db_path=output/'conflict.sqlite',catalog_path=conflict/'catalog.json',scope='demo-alpha')
    conflict_result={'passed':not conflict_receipt['ok'],'receipt':conflict_receipt}
    report={'CPU_only':True,'model_loaded':False,'GPU_used':False,'rule_frozen_sha256':rule['query_code_sha256'],'fresh_queries_sha256':digest(HERE/'fresh-queries-v3.json'),
            'memory_core_sha256':digest(MEMORY),'test_results':results,'test_cases':len(results),'tests_passed':sum(r['passed']for r in results),
            'fresh_paraphrases':sum(r['kind']=='fresh_paraphrase'for r in results),'fresh_paraphrases_correct':sum(r['kind']=='fresh_paraphrase'and r['passed']for r in results),
            'false_positive_answers':sum(not r['expected_ok']and r['receipt']['ok']for r in results),'restart':restart,'source_revision_and_deletion':changes,'conflicting_records':conflict_result,
            'all_passed':all(r['passed']for r in results)and restart['passed']and changes['passed']and changes['originals_unchanged']and conflict_result['passed'],
            'elapsed_seconds':time.monotonic()-started,'claims':'Host retrieval of current verified records only, no model-authored answers, no training or rule tuning after frozen query results.'}
    save(output/'RESULT.json',report)
    print({k:v for k,v in report.items()if k not in('test_results','restart','source_revision_and_deletion','conflicting_records')},flush=True)


if __name__=='__main__':main()
