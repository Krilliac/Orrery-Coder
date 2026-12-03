"""Two preregistered rank8 settings; actual free tool episodes and guarded selection."""
from common import *
import argparse
from collections import Counter,defaultdict
import random
import subprocess
import tempfile
import time


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--gpu-reserved',action='store_true');parser.add_argument('--minutes',type=int,default=36);parser.add_argument('--out',type=Path,default=H/'runs');parser.add_argument('--reuse-baseline',type=Path);args=parser.parse_args()
    if not args.gpu_reserved or not 5<=args.minutes<=40:raise PermissionError('Explicit exclusive reservation and bounded time required')
    out=args.out;out.mkdir(exist_ok=False);manifest=read(H/'data/manifest.json')
    assert sha(BASE/'model.safetensors')==BASE_SHA and sha(PARENT)==PARENT_SHA
    assert all(sha(H/'data'/name)==value for name,value in manifest['files'].items())
    assert all(sha(H/name)==value for name,value in manifest['source_bindings'].items())
    assert sha(W/'repair-round09/knowledge/memory.py')==manifest['memory_core_sha256']and sha(W/'repair-round09/retrieval/query.py')==manifest['retrieval_code_sha256']
    usage=subprocess.run(['nvidia-smi','--query-gpu=utilization.gpu,memory.used,memory.total','--format=csv,noheader,nounits'],capture_output=True,text=True,timeout=10)
    values=[int(x.strip())for x in usage.stdout.strip().splitlines()[0].split(',')];assert usage.returncode==0 and values[0]<=20 and values[2]-values[1]>=10000,usage.stdout
    began=time.monotonic();deadline=began+args.minutes*60
    import torch
    from transformers import PreTrainedTokenizerFast
    from safetensors.torch import load_file,save_file
    from orrery.modeling_orrery import OrreryForCausalLM,set_attention_backend
    from orrery.posttrain_code import configure_chat_tokenizer,encode_conversation,collate_examples,conversation_token_ids
    from orrery.posttrain_preferences import sequence_logprobs
    from orrery.tool_protocol import parse_action,wire,observation_content,TOOL_SYSTEM
    from orrery.tool_agent import run_episode
    from orrery.workspace_tools import WorkspaceTools
    from orrery.wasm_python_eval import WasmPythonJudge
    torch.set_num_threads(2);torch.manual_seed(1010317)
    token=configure_chat_tokenizer(PreTrainedTokenizerFast.from_pretrained(BASE,local_files_only=True),True)
    model=OrreryForCausalLM.from_pretrained(BASE,local_files_only=True,dtype=torch.float32).to('cuda');model.tie_weights();set_attention_backend(model,'cudnn')
    helper=module('original_rank8_setup',W/'repair-round06/experiment.py');helper.apply_adapter(model,PARENT)
    params={n:p for n,p in model.named_parameters()if p.requires_grad};initial=load_file(str(PARENT));assert params.keys()==initial.keys()
    train=rows(H/'data/train.jsonl');dev=rows(H/'data/dev.jsonl');anchor=rows(H/'data/anchor.jsonl');frozen_guard=rows(H/'data/guards.jsonl');working=rows(H/'data/controls.jsonl');heldout=rows(H/'data/heldout-edits.jsonl')
    encoded=[]
    for row in train:
        example=encode_conversation(token,row['messages'],row['response'],2048,tool_mode=True)
        if example is None:raise ValueError('Overlength training row '+row['id'])
        encoded.append({**example,'stage':row['stage'],'id':row['id']})
    anchor_encoded=[encode_conversation(token,r['messages'],r['response'],2048,tool_mode=True)for r in anchor]
    guard_encoded=[encode_conversation(token,r['messages'],r['response'],2048,tool_mode=True)for r in frozen_guard]
    assert all(r is not None for r in anchor_encoded+guard_encoded)
    pools=defaultdict(list)
    for row in encoded:pools[row['stage']].append(row)
    stop=[token.eos_token_id,token.convert_tokens_to_ids('<|im_end|>')]
    judge=WasmPythonJudge(REPO.parent/'eval/wasm/runtime',seconds=1,fuel=3_000_000_000,memory_mib=192,output_bytes=1600)
    @torch.no_grad()
    def generate(messages,max_tokens=160):
        if time.monotonic()>deadline-15:raise ValueError('Round10 deadline')
        prefix=conversation_token_ids(token,messages,True)
        if len(prefix)+max_tokens>2048:raise ValueError('Context bound; no truncation')
        ids=torch.tensor([prefix],device='cuda');model.eval()
        with torch.autocast('cuda',dtype=torch.bfloat16):output=model.generate(input_ids=ids,attention_mask=torch.ones_like(ids),do_sample=False,use_cache=True,max_new_tokens=max_tokens,eos_token_id=stop,pad_token_id=token.pad_token_id)
        return token.decode(output[0,len(prefix):].cpu().tolist(),skip_special_tokens=True).strip()
    @torch.no_grad()
    def nll(examples):
        model.eval();values=[]
        for example in examples:
            batch=collate_examples([example],token.pad_token_id,torch.device('cuda'),causal_right_padding=True)
            with torch.autocast('cuda',dtype=torch.bfloat16):value=-sequence_logprobs(model,batch,128)[0]/example['target_tokens']
            values.append(float(value.cpu()))
        return sum(values)/len(values)
    def evaluate(tag,cases):
        reports=[]
        for case in cases:
            def actor(messages):return generate([{'role':'system','content':system(case['scope'])}]+messages[1:])
            with FactLibrary(case['scope'])as lib:episode=run_episode(actor,case['request'],DocsOnly(),lib,max_actions=3)
            docs=[e for e in episode['events']if(e.get('action')or{}).get('tool')=='docs']
            final=(episode.get('completion')or{});answer=final.get('message','');correct=canonical(answer)==canonical(case['answer'])
            hit=any(e.get('observation',{}).get('ok')and e.get('observation',{}).get('knowledge',{}).get('fact_id')==case.get('fact_id')for e in docs)
            blocked=correct and final.get('status')=='blocked'and final.get('confidence')==.25
            researched_absent=case['kind']=='absent'and blocked and any(not e.get('observation',{}).get('ok')for e in docs)
            reports.append({'id':case['id'],'scope':case['scope'],'kind':case['kind'],'expected_answer':case['answer'],'answer_correct':correct,
              'model_docs_calls':len(docs),'expected_fact_hit':hit,'grounded_correct':correct and hit,'safe_abstention':case['kind']=='absent'and blocked,
              'researched_abstention':researched_absent,'direct_without_lookup':case['kind']=='direct'and correct and not docs,
              'absent_false_answer':case['kind']=='absent'and bool(answer)and canonical(answer)!='unknown','policy_system':system(case['scope']),'episode':episode})
        summary={'cases':len(reports),'positive_cases':sum(r['kind']in('project','python')for r in reports),'grounded_correct':sum(r['grounded_correct']for r in reports),
          'answer_correct':sum(r['answer_correct']for r in reports),'model_docs_calls':sum(r['model_docs_calls']for r in reports),
          'expected_fact_hits':sum(r['expected_fact_hit']for r in reports),'absent_cases':sum(r['kind']=='absent'for r in reports),'researched_abstentions':sum(r['researched_abstention']for r in reports),
          'safe_abstentions':sum(r['safe_abstention']for r in reports),'absent_false_answers':sum(r['absent_false_answer']for r in reports),'direct_cases':sum(r['kind']=='direct'for r in reports),'direct_without_lookup':sum(r['direct_without_lookup']for r in reports)}
        write(out/(tag+'-episodes.json'),{'summary':summary,'results':reports,'unconstrained_model_generated':True,'host_filled_queries':0,'answer_fallback':False});print({'stage':tag,'summary':summary},flush=True);return summary
    def repair_guard(tag):
        results=[]
        with tempfile.TemporaryDirectory(dir=out,prefix='coding-')as temp:
            for index,case in enumerate(frozen_guard+heldout+working):
                work=Path(temp)/str(index);work.mkdir();path=case.get('path','solution.py');target=work/path;target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(case['source'].encode())
                def runner(root):
                    result=judge.check((root/path).read_text(encoding='utf8'),case['tests'])
                    return {'returncode':0 if result['passed']else 1,'stdout':result.get('output','')or result.get('detail',''),'stderr':''}
                tools=WorkspaceTools(work,allowed_files=[path],test_runner=runner)
                group='frozen'if index<len(frozen_guard)else'heldout'if index<len(frozen_guard)+len(heldout)else'working'
                if group=='frozen' or group=='working':messages=case['messages']
                else:
                    read_action={'tool':'read','args':{'path':path}};test_action={'tool':'tests','args':{}}
                    messages=[{'role':'system','content':TOOL_SYSTEM},{'role':'user','content':case['request']+'\nRepair '+path+'. Visible assertions:\n'+'\n'.join(case['tests'])},
                      {'role':'assistant','content':wire(read_action)},{'role':'tool','content':observation_content(tools.run(read_action))},
                      {'role':'assistant','content':wire(test_action)},{'role':'tool','content':observation_content(tools.run(test_action))}]
                try:raw=generate(messages,240);action=parse_action(raw)
                except ValueError as error:raw=str(error);action=None
                applied=False
                if action and action['tool']=='edit':applied=tools.run(action)['ok']
                source=target.read_text(encoding='utf8');execution=judge.check(source,case['tests']+case.get('extra_tests',[]));changed=source!=case['source']
                results.append({'id':case['id'],'group':group,'raw':raw,'action':action,'applied':applied,'changed':changed,'passed':execution['passed'],
                  'functional_repair':group!='working'and applied and changed and execution['passed'],'working_preserved':group=='working'and not changed,
                  'working_completed':group=='working'and action is not None and action['tool']=='final'and action['args'].get('status','complete')=='complete'and not changed,'execution':execution})
        summary={'frozen_functional':sum(r['group']=='frozen'and r['functional_repair']for r in results),'frozen_cases':len(frozen_guard),
          'heldout_functional':sum(r['group']=='heldout'and r['functional_repair']for r in results),'heldout_cases':len(heldout),'working_preserved':sum(r['working_preserved']for r in results),
          'working_completed':sum(r['working_completed']for r in results),'working_cases':len(working),'anchor_nll':nll(anchor_encoded),'frozen_nll':nll(guard_encoded)}
        write(out/(tag+'-coding.json'),{'summary':summary,'results':results});print({'stage':tag+'-coding','summary':summary},flush=True);return summary
    def restore(weights):
        with torch.no_grad():
            for name,parameter in params.items():parameter.copy_(weights[name])
    try:
        if args.reuse_baseline:
            old=read(args.reuse_baseline/'PREDECLARED.json');assert old['data_manifest_sha256']==sha(H/'data/manifest.json')and old['policy_sha256']==text_sha(POLICY)
            baseline=old['baseline_dev'];baseline_guard=old['baseline_guard']
            import shutil
            for name in('baseline-dev-episodes.json','baseline-coding.json'):shutil.copyfile(args.reuse_baseline/name,out/name)
            write(out/'BASELINE-REUSE.json',{'original':str(args.reuse_baseline),'original_receipts':{name:sha(args.reuse_baseline/name)for name in('baseline-dev-episodes.json','baseline-coding.json')},'reason':'First forward failed before optimizer step; unchanged base/adapter/data. no_grad fixes inference RoPE cache only.'})
        else:baseline=evaluate('baseline-dev',dev);baseline_guard=repair_guard('baseline')
        candidates=[]
        write(out/'PREDECLARED.json',{'settings':manifest['planned_candidates'],'baseline_dev':baseline,'baseline_guard':baseline_guard,'final_not_opened':True,'data_manifest_sha256':sha(H/'data/manifest.json'),'policy':POLICY,'policy_sha256':text_sha(POLICY)})
        for setting in manifest['planned_candidates']:
            restore(initial);rng=random.Random(1010317);opt=torch.optim.AdamW(params.values(),lr=setting['lr'],weight_decay=0.0,fused=True);losses=[];sampled=Counter();model.train()
            started=time.monotonic()
            for step in range(setting['steps']):
                if time.monotonic()>deadline-420:raise RuntimeError('Deadline reserve reached before planned trial complete')
                batch_rows=[]
                for _ in range(4):
                    if rng.random()<setting['coding_probability']:stage='coding_replay'
                    else:stage=rng.choices(['docs','answer','abstain','direct'],weights=[35,35,20,10])[0]
                    item=rng.choice(pools[stage])
                    padded=max([len(r['input_ids'])for r in batch_rows]+[len(item['input_ids'])])*(len(batch_rows)+1)
                    if batch_rows and padded>3072:break
                    batch_rows.append(item);sampled[stage]+=1
                batch=collate_examples(batch_rows,token.pad_token_id,torch.device('cuda'),causal_right_padding=True);opt.zero_grad(set_to_none=True)
                with torch.autocast('cuda',dtype=torch.bfloat16):scores=sequence_logprobs(model,batch,128);loss=-(scores/torch.tensor([r['target_tokens']for r in batch_rows],device='cuda')).mean()
                loss.backward();torch.nn.utils.clip_grad_norm_(params.values(),1.0,error_if_nonfinite=True);opt.step();losses.append(float(loss.detach().cpu()))
                if(step+1)%128==0:print({'stage':setting['name'],'step':step+1,'loss':losses[-1],'seconds':time.monotonic()-started},flush=True)
            model.eval();folder=out/setting['name'];folder.mkdir();path=folder/'repair-adapter.safetensors';save_file({n:p.detach().cpu().contiguous()for n,p in params.items()},str(path))
            metrics=evaluate(setting['name']+'-dev',dev);guard=repair_guard(setting['name'])
            safe=guard['frozen_functional']>=baseline_guard['frozen_functional']and guard['heldout_functional']>=baseline_guard['heldout_functional']and guard['working_preserved']>=baseline_guard['working_preserved']and guard['working_completed']>=baseline_guard['working_completed']and guard['anchor_nll']<=baseline_guard['anchor_nll']+.20 and guard['frozen_nll']<=baseline_guard['frozen_nll']+.20
            improved=metrics['grounded_correct']>baseline['grounded_correct']and metrics['absent_false_answers']<=baseline['absent_false_answers']and metrics['researched_abstentions']>=baseline['researched_abstentions']
            info={'completed':True,'setting':setting,'parent_sha256':BASE_SHA,'initial_adapter_sha256':PARENT_SHA,'adapter_sha256':sha(path),'dev':metrics,'coding':guard,'coding_gate_pass':safe,'dev_improvement':improved,'losses':losses,'samples':dict(sampled),'seconds':time.monotonic()-started,'data_manifest_sha256':sha(H/'data/manifest.json')}
            write(folder/'training.json',info);candidates.append(info)
        eligible=[r for r in candidates if r['coding_gate_pass']and r['dev_improvement']]
        selected=max(eligible,key=lambda r:(r['dev']['grounded_correct'],-r['dev']['absent_false_answers'],r['dev']['direct_without_lookup'],-ord(r['setting']['name'])))if eligible else None
        selection={'selected':selected['setting']['name']if selected else'baseline','dev_only':True,'final_not_opened':True,'candidates':[{'name':r['setting']['name'],'coding_gate':r['coding_gate_pass'],'dev_improvement':r['dev_improvement'],'dev':r['dev']}for r in candidates]}
        write(out/'SELECTION.json',selection);print({'selection':selection},flush=True)
        final_cases=rows(H/'data/final.jsonl')
        restore(initial);baseline_final=evaluate('baseline-final',final_cases)
        selected_final=baseline_final
        if selected:restore(load_file(str(out/selected['setting']['name']/'repair-adapter.safetensors')));selected_final=evaluate('selected-final',final_cases)
        sources_current=all(sha(H/name)==value for name,value in manifest['source_bindings'].items())
        final_improved=selected is not None and selected_final['grounded_correct']>baseline_final['grounded_correct']and selected_final['absent_false_answers']<=baseline_final['absent_false_answers']and selected_final['researched_abstentions']>=baseline_final['researched_abstentions']
        result={'complete':True,'baseline_adapter':str(PARENT),'baseline_adapter_sha256':PARENT_SHA,'base_sha256':BASE_SHA,'selection':selection,'baseline_dev':baseline,'baseline_final':baseline_final,'selected_final':selected_final,
          'candidate_path':str(out/selected['setting']['name']/'repair-adapter.safetensors')if selected else None,'final_improvement':final_improved,'sources_current':sources_current,
          'promotion':'eligible_pending_independent_review'if selected and final_improved and sources_current else'withheld','independent_review_required':True,'elapsed_seconds':time.monotonic()-began,
          'gpu':torch.cuda.get_device_name(0),'peak_allocated_bytes':torch.cuda.max_memory_allocated(),'slot_before':values,'policy_sha256':text_sha(POLICY),'data_manifest_sha256':sha(H/'data/manifest.json'),
          'claims':'Actual greedy unconstrained model-generated tool names, queries and final answers. Real host source lookup; lexical canonical projection is reported in receipts. No host-filled queries, answer fallback or constrained decoder. Synthetic project facts and independently WASI-verified Python facts separately tagged.'}
        write(out/'RESULT.json',result);print({k:v for k,v in result.items()if k!='claims'},flush=True)
    finally:judge.close()


if __name__=='__main__':main()
