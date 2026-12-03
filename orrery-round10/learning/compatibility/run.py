"""One inference-only paired dispatch diagnostic on fresh frozen questions."""
from protocol import C,Library,normalize
from common import *
import argparse
import subprocess
import time


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--gpu-reserved',action='store_true');args=parser.parse_args()
    if not args.gpu_reserved:raise PermissionError('Reserved inference-only slot required')
    frozen=read(C/'FROZEN.json');assert sha(C/'protocol.py')==frozen['rule_sha256']and sha(C/'cases.json')==frozen['cases_sha256']
    assert all(sha(C/name)==value for name,value in frozen['source_bindings'].items())
    # CPU preflight: only whitelisted valid metadata can be stripped; original
    # query bytes and caller-owned args survive, including adversarial keys.
    tests=[({'query':'x','confidence':'high','status':'complete'},True),({'query':'x','status':'blocked'},False),
           ({'query':'x','confidence':'certain'},False),({'query':'x','catalog':'anything'},False),({'query':'x','scope':'other','confidence':'high'},False),
           ({'query':'x'},False),({'query':'','status':'complete'},False)]
    for original,expected in tests:
        snapshot=json.loads(json.dumps(original));cleaned,changed,_=normalize(original);assert changed==expected and original==snapshot
        if changed:assert cleaned=={'query':original['query']}
    write(C/'CPU-PREFLIGHT.json',{'normalizer_cases':len(tests),'all_passed':True,'model_loaded':False,'rule_sha256':sha(C/'protocol.py')})
    usage=subprocess.run(['nvidia-smi','--query-gpu=utilization.gpu,memory.used,memory.total','--format=csv,noheader,nounits'],capture_output=True,text=True,timeout=10);u=[int(x.strip())for x in usage.stdout.strip().splitlines()[0].split(',')];assert usage.returncode==0 and u[0]<=20 and u[2]-u[1]>=10000
    import torch
    from transformers import PreTrainedTokenizerFast
    from orrery.modeling_orrery import OrreryForCausalLM,set_attention_backend
    from orrery.posttrain_code import configure_chat_tokenizer,conversation_token_ids
    from orrery.tool_agent import run_episode
    torch.set_num_threads(2);torch.manual_seed(1010317);began=time.monotonic()
    checkpoint=H/'runs-retry1/B/repair-adapter.safetensors';assert sha(checkpoint)==frozen['adapter_B_sha256']
    token=configure_chat_tokenizer(PreTrainedTokenizerFast.from_pretrained(BASE,local_files_only=True),True)
    model=OrreryForCausalLM.from_pretrained(BASE,local_files_only=True,dtype=torch.float32).to('cuda');model.tie_weights();set_attention_backend(model,'cudnn')
    module('compatibility_original_adapter',W/'repair-round06/experiment.py').apply_adapter(model,checkpoint);model.eval()
    @torch.no_grad()
    def generate(messages):
        if time.monotonic()-began>360:raise ValueError('Six-minute model-slot ceiling')
        prefix=conversation_token_ids(token,messages,True)
        if len(prefix)+160>2048:raise ValueError('Context bound')
        ids=torch.tensor([prefix],device='cuda')
        with torch.autocast('cuda',dtype=torch.bfloat16):output=model.generate(input_ids=ids,attention_mask=torch.ones_like(ids),do_sample=False,use_cache=True,max_new_tokens=160,eos_token_id=[token.eos_token_id,token.convert_tokens_to_ids('<|im_end|>')],pad_token_id=token.pad_token_id)
        return token.decode(output[0,len(prefix):].cpu().tolist(),skip_special_tokens=True).strip()
    all_results={'strict':[],'compatible':[]};pairs=[]
    for index,case in enumerate(read(C/'cases.json')):
        case_results={};order=['strict','compatible']if index%2==0 else['compatible','strict']
        for arm in order:
            def actor(messages):return generate([{'role':'system','content':system(case['scope'])}]+messages[1:])
            with Library(case['scope'],arm=='compatible')as lib:episode=run_episode(actor,case['request'],DocsOnly(),lib,max_actions=3)
            docs=[e for e in episode['events']if(e.get('action')or{}).get('tool')=='docs'];completion=episode.get('completion')or{};answer=completion.get('message','');correct=canonical(answer)==canonical(case['answer'])
            hit=any(e.get('observation',{}).get('ok')and e.get('observation',{}).get('knowledge',{}).get('fact_id')==case.get('fact_id')for e in docs)
            blocked=correct and completion.get('status')=='blocked'and completion.get('confidence')==.25
            normalizations=sum(e.get('observation',{}).get('client_protocol',{}).get('normalization_used',False)for e in docs)
            for event in docs:
                meta=event['observation']['client_protocol'];assert meta['original_generated_args']==event['action']['args']and meta['query_preserved_verbatim']
            row={'id':case['id'],'scope':case['scope'],'kind':case['kind'],'expected_answer':case['answer'],'grounded_correct':correct and hit,'answer_correct':correct,'model_docs_calls':len(docs),
              'researched_abstention':case['kind']=='absent'and blocked and any(not e['observation'].get('ok')for e in docs),'direct_without_lookup':case['kind']=='direct'and correct and not docs,
              'absent_false_answer':case['kind']=='absent'and bool(answer)and canonical(answer)!='unknown','normalization_count':normalizations,'episode':episode}
            case_results[arm]=row;all_results[arm].append(row)
        identical=case_results['strict']['episode']['events'][0]['raw']==case_results['compatible']['episode']['events'][0]['raw'];assert identical
        pairs.append({'id':case['id'],'arm_order':order,'identical_first_generated_action':identical,'strict_grounded':case_results['strict']['grounded_correct'],'compatible_grounded':case_results['compatible']['grounded_correct']})
        print({'id':case['id'],'strict':case_results['strict']['grounded_correct'],'compatible':case_results['compatible']['grounded_correct'],'normalizations':case_results['compatible']['normalization_count']},flush=True)
    def summary(results):return {'cases':len(results),'positive_cases':sum(r['kind']=='project'for r in results),'grounded_correct':sum(r['grounded_correct']for r in results),'answer_correct':sum(r['answer_correct']for r in results),
       'model_docs_calls':sum(r['model_docs_calls']for r in results),'researched_abstentions':sum(r['researched_abstention']for r in results),'absent_false_answers':sum(r['absent_false_answer']for r in results),'direct_without_lookup':sum(r['direct_without_lookup']for r in results),'normalization_count':sum(r['normalization_count']for r in results)}
    summaries={arm:summary(results)for arm,results in all_results.items()}
    for arm,results in all_results.items():write(C/(arm+'-episodes.json'),{'summary':summaries[arm],'results':results})
    result={'complete':True,'diagnostic_only':True,'promotion':'none; original general and specialist gates remain failed','new_questions':18,'strict':summaries['strict'],'compatible':summaries['compatible'],
      'incremental_grounded_correct':summaries['compatible']['grounded_correct']-summaries['strict']['grounded_correct'],'incremental_answer_correct':summaries['compatible']['answer_correct']-summaries['strict']['answer_correct'],
      'all_first_actions_identical':all(r['identical_first_generated_action']for r in pairs),'pairs':pairs,'elapsed_gpu_seconds':time.monotonic()-began,'adapter_sha256':sha(checkpoint),
      'frozen_sha256':sha(C/'FROZEN.json'),'rule_sha256':sha(C/'protocol.py'),'cases_sha256':sha(C/'cases.json'),'sources_current':all(sha(C/name)==value for name,value in frozen['source_bindings'].items()),
      'host_filled_queries':0,'answer_fallbacks':0,'training_updates':0,'constrained_decoding':False,'claims':'Same original B model freely generates actions/queries/answers. Compatibility removes only whitelisted valid metadata; original generated action remains in history and query bytes stay exact. Separate diagnostic, no retroactive dev/final credit or promotion.'}
    write(C/'RESULT.json',result);print({k:v for k,v in result.items()if k!='pairs'},flush=True)


if __name__=='__main__':main()
