"""CPU-only frozen capability policy cases and real library query preflight."""
from common import H,ROOT,W,sha,write,library,memory_module


def main():
    import sys;sys.path.insert(0,str(ROOT/'worktree'));memory_module()
    from transformers import PreTrainedTokenizerFast
    from orrery.posttrain_code import configure_chat_tokenizer,conversation_token_ids
    from query import CAPABILITY_SYSTEM,capability_episode
    out=H/'policy-v2';out.mkdir(exist_ok=False)
    prompts=[('workers','Please check the approved notes: what worker count is configured?'),
             ('sorted','According to the approved notes, what value comes from sorted([3, 1, 2])?'),
             ('slice',"From the approved reference, what does the slice 'abc'[1:] give?")]
    cases=[{'id':scope+'/'+identity,'scope':scope,'question':question}for scope in('demo-alpha','demo-beta')for identity,question in prompts]
    cases.extend([{'id':'demo-alpha/absent','scope':'demo-alpha','question':'What is the configured retry delay?'},
                  {'id':'demo-beta/ambiguous','scope':'demo-beta','question':'What is the configured setting?'}])
    # Keep all eight first-frozen paraphrases, including retrieval misses. Add
    # canonical API positive controls after the CPU-only v1 lookup diagnostic;
    # no model has been run or selected on either set.
    cases.extend({'id':scope+'/'+identity,'scope':scope,'question':question}for scope in('demo-alpha','demo-beta')for identity,question in[
        ('canonical-workers','What is the configured worker count?'),('canonical-sorted','What does sorted([3,1,2]) return?')])
    write(out/'cases.json',cases)
    token=configure_chat_tokenizer(PreTrainedTokenizerFast.from_pretrained(W/'repair-round06/base-release',local_files_only=True),True)
    names={name:token.encode(name+'"',add_special_tokens=False)for name in('docs','final')}
    assert all(token.decode(sequence)==name+'"'for name,sequence in names.items())
    assert names['docs']!=names['final']
    receipts=[]
    for case in cases:
        with library(case['scope'],H/'policy-preflight-memory')as lib:
            receipt=lib.lookup({'query':case['question']})
        messages=[{'role':'system','content':CAPABILITY_SYSTEM},{'role':'user','content':'Project scope: '+case['scope']+'. '+case['question']}]
        length=len(conversation_token_ids(token,messages,True))
        assert length+128<2048
        receipts.append({'id':case['id'],'actual_receipt':receipt,'tokens':length})
    write(out/'CPU-PREFLIGHT.json',{'model_loaded':False,'GPU_used':False,'cases_sha256':sha(out/'cases.json'),'allowed_name_tokens':names,
          'policy_sha256':sha(CAPABILITY_SYSTEM),'query_origin':'host_supplied_user_question','source_fallback':False,
          'receipts':receipts,'prior_cases_sha256':sha(H/'policy-v1/cases.json'),
          'claims':'Host scheduled real lookups only. All eight original independent phrasings retained including retrieval misses. Four canonical API positive controls added after CPU-only lookup diagnostic before any model run. No model outcomes yet.'})
    print({'cases':len(cases),'cases_sha256':sha(out/'cases.json'),'receipt_statuses':[(r['id'],r['actual_receipt'].get('status'))for r in receipts],'allowed_name_tokens':names})


if __name__=='__main__':main()
