"""Known earlier retrieval misses, reported separately from fresh frozen tests."""
import json
from query import HERE,query,digest


def main():
    prior=HERE.parent/'consolidation/policy-v1/cases.json'
    cases=json.loads(prior.read_text());rule=json.loads((HERE/'RULE-FROZEN-v2.json').read_text())
    assert digest(HERE/'query.py')==rule['query_code_sha256']
    expected={'demo-alpha/workers':'3','demo-beta/workers':'5','demo-alpha/sorted':'[1,2,3]','demo-beta/sorted':'[1,2,3]','demo-alpha/slice':'bc','demo-beta/slice':'bc'}
    results=[]
    for case in cases:
        receipt=query(case['question'],db_path=HERE/'diagnostic.sqlite',catalog_path=HERE.parent/'knowledge/demo'/case['scope']/'catalog.json',scope=case['scope'])
        value=expected.get(case['id']);passed=receipt['ok']and receipt['verified_answer']==value if value is not None else not receipt['ok']
        results.append({'id':case['id'],'question':case['question'],'expected_answer':value,'passed':passed,'receipt':receipt})
    report={'diagnostic_only':True,'fresh_test':False,'known_prior_queries_sha256':digest(prior),'rule_frozen_sha256':rule['query_code_sha256'],
            'cases':len(results),'passed':sum(r['passed']for r in results),'supported_questions_answered':sum(r['receipt']['ok']for r in results),'results':results,
            'claim':'Known prior verbose-query misses only. No additional rule tuning or model scoring; answers are host-retrieved current source values.'}
    with(HERE/'DIAGNOSTIC.json').open('x',encoding='utf8')as stream:json.dump(report,stream,ensure_ascii=False,indent=2);stream.write('\n')
    print({k:v for k,v in report.items()if k!='results'})


if __name__=='__main__':main()
