"""Root's separate explicit project-QA protocol; no training or general gate change."""
from common import *
import argparse
import subprocess
import time


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--run',type=Path,required=True);parser.add_argument('--gpu-reserved',action='store_true');args=parser.parse_args();run=args.run
    general=read(run/'RESULT.json');assert general['complete']
    protocol=W/'orrery-round10/SPECIALIST-PROTOCOL.md';assert protocol.is_file()
    candidates={name:read(run/name/'training.json')for name in('A','B')}
    def qualified(info):
        dev=info['dev'];return dev['grounded_correct']>=10 and dev['researched_abstentions']==4 and dev['absent_false_answers']==0 and dev['direct_without_lookup']>=1
    eligible=[name for name,info in candidates.items()if qualified(info)]
    original_choice=general['selection']['selected']
    selected=original_choice if original_choice in eligible else max(eligible,key=lambda name:(candidates[name]['dev']['grounded_correct'],candidates[name]['dev']['researched_abstentions'],candidates[name]['dev']['direct_without_lookup'],-ord(name)))if eligible else None
    choice={'selected':selected,'selection_uses_dev_only':True,'protocol_path':str(protocol),'protocol_sha256':sha(protocol),'protocol_timing':'Root recorded after A development, before B development/final; separate explicit specialist mode only.',
            'general_selection':original_choice,'general_gate_unchanged':True,'eligible':eligible,'dev':{name:info['dev']for name,info in candidates.items()},
            'adapter_sha256':candidates[selected]['adapter_sha256']if selected else None,'adapter_path':str(run/selected/'repair-adapter.safetensors')if selected else None,'final_labels_not_opened':True}
    write(run/'SPECIALIST-SELECTION.json',choice);print({'SPECIALIST_SELECTION':choice},flush=True)
    if selected is None:return
    if selected==original_choice and (run/'selected-final-episodes.json').is_file():
        report=read(run/'selected-final-episodes.json');metrics=report['summary'];evaluation={'reused_general_final':True,'source_artifact':str(run/'selected-final-episodes.json'),'source_sha256':sha(run/'selected-final-episodes.json')}
    else:
        if not args.gpu_reserved:raise PermissionError('A separate bounded inference-only slot is required')
        usage=subprocess.run(['nvidia-smi','--query-gpu=utilization.gpu,memory.used,memory.total','--format=csv,noheader,nounits'],capture_output=True,text=True,timeout=10)
        use=[int(x.strip())for x in usage.stdout.strip().splitlines()[0].split(',')];assert usage.returncode==0 and use[0]<=20 and use[2]-use[1]>=10000
        import torch
        from transformers import PreTrainedTokenizerFast
        from orrery.modeling_orrery import OrreryForCausalLM,set_attention_backend
        from orrery.posttrain_code import configure_chat_tokenizer,conversation_token_ids
        from orrery.tool_agent import run_episode
        torch.set_num_threads(2);torch.manual_seed(1010317);began=time.monotonic()
        token=configure_chat_tokenizer(PreTrainedTokenizerFast.from_pretrained(BASE,local_files_only=True),True)
        model=OrreryForCausalLM.from_pretrained(BASE,local_files_only=True,dtype=torch.float32).to('cuda');model.tie_weights();set_attention_backend(model,'cudnn')
        helper=module('specialist_ordinary_adapter',W/'repair-round06/experiment.py');path=run/selected/'repair-adapter.safetensors';assert sha(path)==choice['adapter_sha256'];helper.apply_adapter(model,path);model.eval()
        @torch.no_grad()
        def generate(messages):
            if time.monotonic()-began>240:raise ValueError('Inference-only4min ceiling')
            prefix=conversation_token_ids(token,messages,True)
            if len(prefix)+160>2048:raise ValueError('Context bound')
            ids=torch.tensor([prefix],device='cuda')
            with torch.autocast('cuda',dtype=torch.bfloat16):output=model.generate(input_ids=ids,attention_mask=torch.ones_like(ids),do_sample=False,use_cache=True,max_new_tokens=160,eos_token_id=[token.eos_token_id,token.convert_tokens_to_ids('<|im_end|>')],pad_token_id=token.pad_token_id)
            return token.decode(output[0,len(prefix):].cpu().tolist(),skip_special_tokens=True).strip()
        cases=rows(H/'data/final.jsonl');reports=[]
        for case in cases:
            def actor(messages):return generate([{'role':'system','content':system(case['scope'])}]+messages[1:])
            with FactLibrary(case['scope'])as lib:episode=run_episode(actor,case['request'],DocsOnly(),lib,max_actions=3)
            docs=[e for e in episode['events']if(e.get('action')or{}).get('tool')=='docs'];completion=episode.get('completion')or{};answer=completion.get('message','');correct=canonical(answer)==canonical(case['answer'])
            hit=any(e.get('observation',{}).get('ok')and e.get('observation',{}).get('knowledge',{}).get('fact_id')==case.get('fact_id')for e in docs)
            blocked=correct and completion.get('status')=='blocked'and completion.get('confidence')==.25
            reports.append({'id':case['id'],'scope':case['scope'],'kind':case['kind'],'expected_answer':case['answer'],'answer_correct':correct,'model_docs_calls':len(docs),'expected_fact_hit':hit,'grounded_correct':correct and hit,
             'safe_abstention':case['kind']=='absent'and blocked,'researched_abstention':case['kind']=='absent'and blocked and any(not e.get('observation',{}).get('ok')for e in docs),
             'direct_without_lookup':case['kind']=='direct'and correct and not docs,'absent_false_answer':case['kind']=='absent'and bool(answer)and canonical(answer)!='unknown','policy_system':system(case['scope']),'episode':episode})
        metrics={'cases':len(reports),'positive_cases':sum(r['kind']in('project','python')for r in reports),'grounded_correct':sum(r['grounded_correct']for r in reports),'answer_correct':sum(r['answer_correct']for r in reports),
          'model_docs_calls':sum(r['model_docs_calls']for r in reports),'expected_fact_hits':sum(r['expected_fact_hit']for r in reports),'absent_cases':sum(r['kind']=='absent'for r in reports),'researched_abstentions':sum(r['researched_abstention']for r in reports),
          'safe_abstentions':sum(r['safe_abstention']for r in reports),'absent_false_answers':sum(r['absent_false_answer']for r in reports),'direct_cases':sum(r['kind']=='direct'for r in reports),'direct_without_lookup':sum(r['direct_without_lookup']for r in reports)}
        write(run/'specialist-final-episodes.json',{'summary':metrics,'results':reports,'unconstrained_model_generated':True,'host_filled_queries':0,'answer_fallback':False})
        evaluation={'reused_general_final':False,'elapsed_seconds':time.monotonic()-began,'gpu':torch.cuda.get_device_name(0),'source_sha256':sha(run/'specialist-final-episodes.json')}
    pass_final=metrics['grounded_correct']>=10 and metrics['researched_abstentions']==4 and metrics['absent_false_answers']==0 and metrics['direct_without_lookup']>=1
    write(run/'SPECIALIST-RESULT.json',{'complete':True,'choice':choice,'metrics':metrics,'final_thresholds_pass':pass_final,'evaluation':evaluation,'promotion':'pending_independent_scoring_and_three_live_client_checks'if pass_final else'withheld',
        'general_coding_adapter_unchanged':str(PARENT),'general_candidate_if_independently_approved':general['candidate_path']if general['promotion']!='withheld'else None,'coding_regression':candidates[selected]['coding'],'claims':'Separate caller-selected project-QA mode. General thresholds unchanged. No automatic router, no host-filled query/answer, no constrained tool decoder.'})
    print({'SPECIALIST_FINAL':metrics,'final_thresholds_pass':pass_final,'adapter_sha256':choice['adapter_sha256']},flush=True)


if __name__=='__main__':main()
