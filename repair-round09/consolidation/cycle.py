"""One real <=5-minute RTX consolidation fork, gated behind primary-job completion."""
from pathlib import Path
import argparse
from collections import Counter
import json
import os
import random
import shutil
import subprocess
import sys
import tempfile
import time
from common import H,W,ROOT,sha,read,rows,write,library,validate_bundle,load_module,canonical_answer


class DocsOnlyTools:
    def run(self,action):
        return {'tool':action['tool'],'ok':False,'status':'rejected','returncode':1,'stdout':'','stderr':'This fact-retrieval experiment enables docs only; host commands and workspace mutation are disabled.','changes':[],'truncated':False}


def wait_for_slot(path):
    began=time.monotonic();reported=False
    while time.monotonic()-began<180:
        complete=path.is_file()and read(path).get('complete',False)
        result=subprocess.run(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits'],capture_output=True,text=True,timeout=10)
        if result.returncode:raise RuntimeError('GPU occupancy query failed; no model loaded')
        pids=[line.strip()for line in result.stdout.splitlines()if line.strip().isdigit()]
        usage=subprocess.run(['nvidia-smi','--query-gpu=utilization.gpu,memory.used,memory.total','--format=csv,noheader,nounits'],capture_output=True,text=True,timeout=10)
        if usage.returncode:raise RuntimeError('GPU headroom query failed')
        utilization,used,total=[int(value.strip())for value in usage.stdout.strip().splitlines()[0].split(',')]
        # Root explicitly reserved this session slot after the primary worker
        # exited. WDDM lists desktop apps as compute PIDs; headroom/utilization
        # are checked in addition to the immutable completion receipt.
        if complete and utilization<=15 and total-used>=10000:return {'waited_seconds':time.monotonic()-began,'repair_completion_sha256':sha(path),'compute_pids_before_load':pids,'utilization_percent':utilization,'used_mib':used,'total_mib':total,'exclusive_session_slot':'root confirmed prior worker exited and no next RTX worker started'}
        if not reported:print('WAITING_FOR_EXCLUSIVE_REPAIR_SLOT',str(path),flush=True);reported=True
        time.sleep(1)
    raise RuntimeError('Primary completion/GPU-free gate not satisfied within180s')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('model','starting-adapter','bundle','out','wait-for'):parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--steps',type=int,default=64);parser.add_argument('--seconds',type=int,default=280)
    parser.add_argument('--gpu-slot-approved',action='store_true');args=parser.parse_args()
    if not args.gpu_slot_approved:raise PermissionError('An explicit root-approved exclusive GPU slot is required')
    if not 1<=args.steps<=96 or not 30<=args.seconds<=280:raise ValueError('One bounded candidate only')
    args.out.mkdir(parents=True,exist_ok=False)
    freshness=validate_bundle(args.bundle);assert freshness['valid'],freshness
    expected='45a30f84a1ca9146c81aa566f9f41b0435487a283234157b8b8c5ddc51646d84'
    assert sha(args.model/'model.safetensors')==expected
    assert sha(args.starting_adapter)=='21bfc956b3872c50f634a9d43c82f6a592ffe6d58a4c298a4d9cf8d2776dd1ba'
    slot=wait_for_slot(args.wait_for);started=time.monotonic();deadline=started+args.seconds
    os.environ.update(HF_HUB_OFFLINE='1',HF_HUB_DISABLE_PROGRESS_BARS='1',TOKENIZERS_PARALLELISM='false')
    sys.path.insert(0,str(ROOT/'worktree'));sys.path.append(str(ROOT/'eval/wasm/runtime-env/Lib/site-packages'))
    import torch
    from transformers import PreTrainedTokenizerFast
    from safetensors.torch import save_file
    from orrery.modeling_orrery import OrreryForCausalLM,set_attention_backend
    from orrery.posttrain_code import configure_chat_tokenizer,encode_conversation,collate_examples,conversation_token_ids
    from orrery.posttrain_preferences import sequence_logprobs
    from orrery.tool_protocol import parse_action,wire,observation_content,TOOL_SYSTEM
    from orrery.tool_agent import run_episode
    from orrery.workspace_tools import WorkspaceTools
    from orrery.wasm_python_eval import WasmPythonJudge
    adapter=load_module('actual_r06_adapter',W/'repair-round06/experiment.py')
    torch.set_num_threads(2);torch.manual_seed(909901);rng=random.Random(909901)
    token=configure_chat_tokenizer(PreTrainedTokenizerFast.from_pretrained(args.model,local_files_only=True),True)
    model=OrreryForCausalLM.from_pretrained(args.model,local_files_only=True,dtype=torch.float32).to('cuda')
    model.tie_weights();set_attention_backend(model,'cudnn');adapter.apply_adapter(model,args.starting_adapter)
    parameters={n:p for n,p in model.named_parameters()if p.requires_grad};assert sum(p.numel()for p in parameters.values())==2170880
    examples=rows(args.bundle/'train.jsonl');tests=rows(args.bundle/'eval.jsonl');guards=rows(args.bundle/'guard.jsonl')
    encoded=[encode_conversation(token,r['messages'],r['response'],2048,tool_mode=True)for r in examples]
    assert all(r is not None for r in encoded)
    guard_encoded=[encode_conversation(token,r['messages'],r['response'],2048,tool_mode=True)for r in guards]
    assert all(r is not None for r in guard_encoded)
    stop=[token.eos_token_id,token.convert_tokens_to_ids('<|im_end|>')]
    libs={scope:library(scope,H/'runtime-memory')for scope in sorted({r['scope']for r in tests})}
    @torch.inference_mode()
    def generate(messages,max_tokens=96):
        if time.monotonic()>deadline-8:raise ValueError('GPU slot deadline reached')
        prefix=conversation_token_ids(token,messages,True)
        if len(prefix)+max_tokens>2048:raise ValueError('Context bound')
        ids=torch.tensor([prefix],device='cuda');model.eval()
        with torch.autocast('cuda',dtype=torch.bfloat16):result=model.generate(input_ids=ids,attention_mask=torch.ones_like(ids),do_sample=False,use_cache=True,max_new_tokens=max_tokens,eos_token_id=stop,pad_token_id=token.pad_token_id)
        return token.decode(result[0,len(prefix):].cpu().tolist(),skip_special_tokens=True).strip()
    @torch.no_grad()
    def nll(items):
        model.eval();values=[]
        for item in items:
            batch=collate_examples([item],token.pad_token_id,torch.device('cuda'),causal_right_padding=True)
            with torch.autocast('cuda',dtype=torch.bfloat16):value=-sequence_logprobs(model,batch,128)[0]/item['target_tokens']
            values.append(float(value.cpu()))
        return sum(values)/len(values)
    def evaluation(tag):
        model.eval();details=[]
        for case in tests:
            lib=libs[case['scope']]
            episode=run_episode(generate,case['request'],DocsOnlyTools(),lib,max_actions=2)
            chosen=[e for e in episode['events']if e.get('action',{}).get('tool')=='docs']
            hit=any(e.get('observation',{}).get('knowledge',{}).get('fact_id')==case['fact_id']and e['observation'].get('ok')for e in chosen)
            answer=(episode.get('completion')or{}).get('message','')
            correct=canonical_answer(answer)==canonical_answer(case['expected_answer'])
            # Separate host-scheduled evidence-to-answer measure. The docs call
            # is actual, but explicitly is not a model-selected discovery.
            receipt=lib.lookup({'query':case['canonical_query']});assert receipt['ok']
            action={'tool':'docs','args':{'query':case['canonical_query']}}
            messages=[{'role':'system','content':TOOL_SYSTEM},{'role':'user','content':case['request']},{'role':'assistant','content':wire(action)},{'role':'tool','content':observation_content(receipt)}]
            raw=generate(messages)
            try:parsed=parse_action(raw);context_answer=parsed['args']['answer']if parsed['tool']=='final'else''
            except ValueError:context_answer=''
            contextual_correct=canonical_answer(context_answer)==canonical_answer(case['expected_answer'])
            details.append({'id':case['id'],'scope':case['scope'],'fact_id':case['fact_id'],'unseen_fact':case['unseen_fact'],'tag':case['tag'],
                'expected_answer':case['expected_answer'],'free_answer_correct':correct,'model_chosen_docs_calls':len(chosen),'model_docs_hit_expected':hit,
                'grounded_end_to_end_correct':correct and hit,'raw_episode':episode,'host_scheduled_observation':receipt,'observation_to_final_raw':raw,
                'observation_to_final_correct':contextual_correct,'host_scheduled_discovery':True})
        summary={'cases':len(details),'free_answer_correct':sum(r['free_answer_correct']for r in details),'true_model_chosen_docs_calls':sum(r['model_chosen_docs_calls']for r in details),
            'model_docs_hit_expected':sum(r['model_docs_hit_expected']for r in details),'grounded_end_to_end_correct':sum(r['grounded_end_to_end_correct']for r in details),
            'host_scheduled_observation_to_final_correct':sum(r['observation_to_final_correct']for r in details),
            'unseen_fact_cases':sum(r['unseen_fact']for r in details),'unseen_grounded_correct':sum(r['unseen_fact']and r['grounded_end_to_end_correct']for r in details)}
        write(args.out/(tag+'-episodes.json'),{'summary':summary,'results':details});return summary
    def guard(tag):
        judge=WasmPythonJudge(ROOT/'eval/wasm/runtime',seconds=1.0,fuel=3_000_000_000,memory_mib=192,output_bytes=1200)
        results=[]
        try:
            with tempfile.TemporaryDirectory(dir=args.out,prefix='guard-')as temporary:
                for i,case in enumerate(guards):
                    raw=generate(case['messages'],144);appropriate=False;applied=False
                    work=Path(temporary)/str(i);file=work/case['path'];assert file.resolve().is_relative_to(work.resolve());file.parent.mkdir(parents=True);file.write_bytes(case['source'].encode())
                    try:
                        action=parse_action(raw);appropriate=action['tool']=='edit'
                        if appropriate:applied=WorkspaceTools(work,allowed_files=[case['path']]).run(action)['ok']
                    except ValueError:pass
                    result=judge.check(file.read_bytes().decode(),case['tests'])
                    results.append({'id':case['id'],'raw':raw,'appropriate_edit_action':appropriate,'applied':applied,'functional_pass':applied and result['passed'],'execution':result})
        finally:judge.close()
        report={'cases':len(results),'appropriate_edit_actions':sum(r['appropriate_edit_action']for r in results),'functional_passes':sum(r['functional_pass']for r in results),'teacher_target_nll':nll(guard_encoded),'results':results}
        write(args.out/(tag+'-guard.json'),report);return {k:v for k,v in report.items()if k!='results'}
    try:
        before=evaluation('before');before_guard=guard('before');print(json.dumps({'stage':'before','metrics':before,'guard':before_guard}),flush=True)
        opt=torch.optim.AdamW(parameters.values(),lr=6e-5,weight_decay=0.0,fused=True);losses=[];model.train()
        for step in range(args.steps):
            if time.monotonic()>deadline-115:break
            batch_rows=[encoded[rng.randrange(len(encoded))]for _ in range(4)]
            batch=collate_examples(batch_rows,token.pad_token_id,torch.device('cuda'),causal_right_padding=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.bfloat16):loss=-sequence_logprobs(model,batch,128).mean()/sum(r['target_tokens']for r in batch_rows)*4
            loss.backward();torch.nn.utils.clip_grad_norm_(parameters.values(),1.0,error_if_nonfinite=True);opt.step();losses.append(float(loss.detach().cpu()))
            if(step+1)%16==0:print(json.dumps({'stage':'train','step':step+1,'loss':losses[-1]}),flush=True)
        model.eval();after=evaluation('after');after_guard=guard('after')
        path=args.out/'memory-adapter.safetensors';save_file({n:p.detach().cpu().contiguous()for n,p in parameters.items()},str(path))
        current=validate_bundle(args.bundle)
        guard_pass=after_guard['appropriate_edit_actions']>=before_guard['appropriate_edit_actions']and after_guard['functional_passes']>=before_guard['functional_passes']and after_guard['teacher_target_nll']<=before_guard['teacher_target_nll']+.20
        preliminary_improvement=after['grounded_end_to_end_correct']>before['grounded_end_to_end_correct']and after['host_scheduled_observation_to_final_correct']>=before['host_scheduled_observation_to_final_correct']and after['unseen_grounded_correct']>=before['unseen_grounded_correct']
        result={'complete':True,'before':before,'after':after,'before_guard':before_guard,'after_guard':after_guard,'guard_pass':guard_pass,'preliminary_improvement':preliminary_improvement,
            'steps_completed':len(losses),'losses':losses,'parent_weights_sha256':expected,'starting_adapter_sha256':sha(args.starting_adapter),'candidate_adapter_sha256':sha(path),
            'bundle_manifest_sha256':sha(args.bundle/'manifest.json'),'freshness_before':freshness,'freshness_after':current,'slot':slot,'elapsed_gpu_slot_seconds':time.monotonic()-started,
            'peak_allocated_bytes':torch.cuda.max_memory_allocated(),'gpu':torch.cuda.get_device_name(0),'independent_scoring_required':True,'promotion':'withheld_pending_independent_scoring',
            'claims':'Actual model-generated greedy actions/answers. Host-scheduled docs-answer measures separate. Demo synthetic settings vs real Python behaviors tagged. No broad capability claim.'}
        write(args.out/'RESULT.json',result);print(json.dumps({k:result[k]for k in ('complete','before','after','guard_pass','steps_completed','elapsed_gpu_slot_seconds','candidate_adapter_sha256')}),flush=True)
    finally:
        for lib in libs.values():lib.close()


if __name__=='__main__':main()
