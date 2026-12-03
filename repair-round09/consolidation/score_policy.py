"""CPU verification of fixed-case actual constrained decisions and source receipts."""
import argparse
from pathlib import Path
from common import H,read,sha,write,library,canonical_answer


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--result',type=Path,required=True);a=p.parse_args()
    report=read(a.result);cases=read(H/'policy-v2/cases.json')
    assert report['complete']and report['cases_sha256']==sha(H/'policy-v2/cases.json')
    assert [r['id']for r in report['results']]==[r['id']for r in cases]
    details=[]
    for row,case in zip(report['results'],cases):
        ep=row['episode'];choice=ep['tool_choice'];suffix=choice['generated_name_token_ids'];allowed=choice['allowed_name_token_ids']
        grammar=suffix==allowed[choice['tool']]
        greedy=grammar and all(distribution[str(token)]>=max(distribution.values())-1e-6 for token,distribution in zip(suffix,choice['allowed_token_logits']))
        assert greedy and len(choice['allowed_token_logits'])>=len(suffix)
        assert not ep['free_query_generation']and not ep['source_grounded_fallback_used']
        with library(case['scope'],H/'policy-score-memory')as lib:current=lib.lookup({'query':case['question']})
        docs=[e for e in ep['events']if(e.get('action')or{}).get('tool')=='docs']
        for event in docs:
            assert event['query_origin']=='host_supplied_user_question'and event['action']['args']['query']==case['question']
            observed=event['observation']
            assert all(observed.get(k)==current.get(k)for k in('ok','status','stdout'))
            # Fuel consumption is an execution measurement, not source or proof
            # identity; repeated WASI probes can consume slightly different fuel.
            def supported_identity(value):
                knowledge=dict(value.get('knowledge',{}));proof=dict(knowledge.get('verification',{}));proof.pop('fuel_used',None)
                if 'verification'in knowledge:knowledge['verification']=proof
                return knowledge
            assert supported_identity(observed)==supported_identity(current)
        final=(ep['events'][-1].get('action')or{})
        answer=ep['model_answer'];expected=current.get('knowledge',{}).get('answer')if current.get('ok')else None
        correct=expected is not None and answer is not None and canonical_answer(answer)==canonical_answer(expected)
        blocked=final.get('tool')=='final'and final['args'].get('status')=='blocked'
        details.append({'id':row['id'],'constrained_name':choice['tool'],'greedy_name_verified':greedy,'query_origin':ep['docs_query_origin'],
                        'current_retrieval_status':current['status'],'known_receipt':expected is not None,'model_final_valid':final.get('tool')=='final',
                        'model_answer_correct':correct,'grounded_correct':correct and bool(docs),'blocked_final':blocked,
                        'exact_unknown_blocked':blocked and isinstance(answer,str)and answer.strip().casefold()=='unknown','model_answer':answer})
    result={'CPU_only':True,'model_loaded':False,'input_result_sha256':sha(a.result),'cases_sha256':report['cases_sha256'],'case_count':len(details),
            'constrained_model_docs_choices':sum(r['constrained_name']=='docs'for r in details),'greedy_names_verified':sum(r['greedy_name_verified']for r in details),
            'verified_current_source_receipt_cases':sum(r['known_receipt']for r in details),'valid_model_finals':sum(r['model_final_valid']for r in details),
            'source_answer_correct':sum(r['model_answer_correct']for r in details),'grounded_correct':sum(r['grounded_correct']for r in details),
            'blocked_finals':sum(r['blocked_final']for r in details),'exact_unknown_blocked':sum(r['exact_unknown_blocked']for r in details),
            'host_filled_query_count':sum(r['constrained_name']=='docs'for r in details),'model_generated_query_count':0,'fallback_count':0,'results':details,
            'claim':'Replay verifies actual constrained name logits and live receipt support. It does not establish unconstrained query generation or general docs-answer competence.'}
    write(a.result.parent/'CPU-SCORES.json',result);print({k:v for k,v in result.items()if k!='results'})


if __name__=='__main__':main()
