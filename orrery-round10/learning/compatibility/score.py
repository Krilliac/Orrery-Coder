"""CPU-only paired receipt/normalization audit; no model calls or rescoring policy."""
from protocol import C,Library,normalize
from common import *


def main():
    from orrery.tool_protocol import parse_action
    frozen=read(C/'FROZEN.json');result=read(C/'RESULT.json');cases=read(C/'cases.json')
    assert sha(C/'protocol.py')==frozen['rule_sha256']==result['rule_sha256']
    assert sha(C/'cases.json')==frozen['cases_sha256']==result['cases_sha256']
    assert all(sha(C/name)==value for name,value in frozen['source_bindings'].items())
    reports={arm:read(C/(arm+'-episodes.json'))for arm in('strict','compatible')};checked=[]
    for arm,report in reports.items():
        assert [r['id']for r in report['results']]==[r['id']for r in cases]
        for row,case in zip(report['results'],cases):
            calls=0;normalizations=0;hit=False
            for event in row['episode']['events']:
                try:action=parse_action(event['raw'])
                except ValueError:assert event.get('action')is None;continue
                assert action==event['action']
                if action['tool']!='docs':continue
                calls+=1;actual=event['observation'];meta=actual['client_protocol'];original=action['args']
                dispatched,changed,_=normalize(original)if arm=='compatible'else(original,False,'strict')
                assert meta['original_generated_args']==original and meta['dispatched_args']==dispatched
                assert meta['normalization_used']==changed and meta['query_preserved_verbatim']
                if changed:assert dispatched=={'query':original['query']}
                with Library(case['scope'],arm=='compatible')as lib:current=lib.lookup(original)
                assert all(actual.get(k)==current.get(k)for k in('ok','status','stdout','stderr'))
                for key in('fact_id','answer','scope','source_sha256','evidence_digest'):assert actual.get('knowledge',{}).get(key)==current.get('knowledge',{}).get(key)
                hit=hit or actual.get('ok',False)and actual.get('knowledge',{}).get('fact_id')==case.get('fact_id');normalizations+=changed
            completion=row['episode'].get('completion')or{};answer=completion.get('message','');correct=canonical(answer)==canonical(case['answer'])
            assert row['grounded_correct']==bool(correct and hit)and row['answer_correct']==correct and calls==row['model_docs_calls']and normalizations==row['normalization_count']
            checked.append({'arm':arm,'id':case['id'],'grounded_correct':row['grounded_correct'],'answer_correct':correct,'normalizations':normalizations})
    identical=all(a['episode']['events'][0]['raw']==b['episode']['events'][0]['raw']for a,b in zip(reports['strict']['results'],reports['compatible']['results']));assert identical
    audit={'CPU_only':True,'model_calls':0,'new_training':False,'result_sha256':sha(C/'RESULT.json'),'strict_receipt_sha256':sha(C/'strict-episodes.json'),'compatible_receipt_sha256':sha(C/'compatible-episodes.json'),
      'query_preservation_and_whitelist_verified':True,'all_first_actions_identical':identical,'actual_source_receipts_replayed':True,'evaluated_arm_cases':len(checked),
      'strict':reports['strict']['summary'],'compatible':reports['compatible']['summary'],'source_bindings_current':True,
      'original_history_mechanism':'Unmodified orrery.tool_agent.run_episode serializes the original parsed action before Library.lookup; normalization never mutates its args.',
      'tool_agent_source_sha256':sha(REPO/'orrery/tool_agent.py'),'claims':'Separate fresh diagnostic only. Same model/query/initial messages; only explicit bounded metadata compatibility changes dispatch. Strict release gates remain failed.'}
    write(C/'CPU-AUDIT.json',audit);print(audit)


if __name__=='__main__':main()
