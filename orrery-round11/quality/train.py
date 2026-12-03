"""Three frozen round11 settings, own dev selection, then independent final evaluation."""
from common import *
import argparse
from collections import defaultdict,Counter
import random
import subprocess
import tempfile
import time


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--data',type=Path,required=True);p.add_argument('--gpu-reserved',action='store_true');p.add_argument('--minutes',type=int,default=34);p.add_argument('--out',type=Path,default=H/'runs');p.add_argument('--reuse-baseline',type=Path);args=p.parse_args()
    if not args.gpu_reserved or not 10<=args.minutes<=40:raise PermissionError('Exclusive reserved bounded GPU slot required')
    data=args.data;manifest=read(data/'manifest.json');out=args.out;out.mkdir(exist_ok=False)
    assert sha(BASE/'model.safetensors')==BASE_SHA and sha(PARENT)==PARENT_SHA and sha(QA_PARENT)==QA_PARENT_SHA
    assert all(sha(data/name)==value for name,value in manifest['files'].items())
    assert all(sha(H/name)==value for name,value in manifest['source_bindings'].items())
    usage=subprocess.run(['nvidia-smi','--query-gpu=utilization.gpu,memory.used,memory.total','--format=csv,noheader,nounits'],capture_output=True,text=True,timeout=10);u=[int(x.strip())for x in usage.stdout.strip().splitlines()[0].split(',')];assert usage.returncode==0 and u[0]<=20 and u[2]-u[1]>=10000
    began=time.monotonic();deadline=began+args.minutes*60
    import torch
    import torch.nn.functional as F
    from torch.utils.checkpoint import checkpoint
    from transformers import PreTrainedTokenizerFast
    from safetensors.torch import load_file,save_file
    from orrery.modeling_orrery import OrreryForCausalLM,set_attention_backend
    from orrery.posttrain_code import configure_chat_tokenizer,encode_conversation,collate_examples,conversation_token_ids
    from orrery.tool_protocol import parse_action,wire,observation_content,TOOL_SYSTEM
    from orrery.tool_agent import run_episode
    from orrery.workspace_tools import WorkspaceTools
    from orrery.wasm_python_eval import WasmPythonJudge
    torch.set_num_threads(2);torch.manual_seed(1110319)
    token=configure_chat_tokenizer(PreTrainedTokenizerFast.from_pretrained(BASE,local_files_only=True),True)
    model=OrreryForCausalLM.from_pretrained(BASE,local_files_only=True,dtype=torch.float32).to('cuda');model.tie_weights();set_attention_backend(model,'cudnn')
    module('ordinary_rank8_setup',W/'repair-round06/experiment.py').apply_adapter(model,PARENT)
    parameters={name:value for name,value in model.named_parameters()if value.requires_grad};r08=load_file(str(PARENT));r10=load_file(str(QA_PARENT));assert parameters.keys()==r08.keys()==r10.keys()
    examples=[];skipped=[]
    import difflib
    for row in rows(data/'train.jsonl'):
        enc=encode_conversation(token,row['messages'],row['response'],2048,tool_mode=True)
        if enc is None:skipped.append(row['id']);continue
        answer=token(row['response'],add_special_tokens=False,return_offsets_mapping=True);weights=[1.0]*len(answer['input_ids'])
        if row['stage']=='code':
            action=parse_action(row['response']);new=wire(action['args']['new']);old=wire(action['args']['old']);start=row['response'].index('"new":')+len('"new":')
            changed=[(a,b)for tag,_,_,a,b in difflib.SequenceMatcher(a=old,b=new,autojunk=False).get_opcodes()if tag!='equal']
            for index,(a,b)in enumerate(answer['offset_mapping']):
                if a<start+len(new)and b>start:
                    weights[index]=1.5
                    if any(a<start+max(end,begin+1)and b>start+max(0,begin-1)for begin,end in changed):weights[index]=5.0
        elif row['stage']in('answer','direct'):
            action=parse_action(row['response']);literal=wire(action['args']['answer']);start=row['response'].index('"answer":')+len('"answer":')
            for index,(a,b)in enumerate(answer['offset_mapping']):
                if a<start+len(literal)and b>start:weights[index]=2.0
        prefix=len(enc['input_ids'])-enc['target_tokens'];enc.update(weights=[0.0]*prefix+weights+[1.0,1.0],stage=row['stage'],id=row['id']);assert len(enc['weights'])==len(enc['input_ids']);examples.append(enc)
    write(out/'ENCODING.json',{'encoded':len(examples),'skipped':skipped,'new_edit_token_weight':5,'other_new_value_weight':1.5,'answer_literal_weight':2,'padded_batch_tokens':3072,'max_rows':4})
    pools=defaultdict(list)
    for row in examples:pools[row['stage']].append(row)
    stop=[token.eos_token_id,token.convert_tokens_to_ids('<|im_end|>')]
    @torch.no_grad()
    def actor(messages):
        if time.monotonic()>deadline-10:raise ValueError('Round11 GPU deadline')
        prefix=conversation_token_ids(token,messages,True)
        if len(prefix)+240>2048:raise ValueError('Context bound; no truncation')
        ids=torch.tensor([prefix],device='cuda');model.eval()
        with torch.autocast('cuda',dtype=torch.bfloat16):result=model.generate(input_ids=ids,attention_mask=torch.ones_like(ids),do_sample=False,use_cache=True,max_new_tokens=240,eos_token_id=stop,pad_token_id=token.pad_token_id)
        return token.decode(result[0,len(prefix):].cpu().tolist(),skip_special_tokens=True).strip()
    def restore(state):
        with torch.no_grad():
            for name,parameter in parameters.items():parameter.copy_(state[name])
    def qa_eval(tag,cases):
        results=[]
        for case in cases:
            def scoped(messages):return actor([{'role':'system','content':system(case['scope'])}]+messages[1:])
            with FactLibrary(case['scope'])as lib:episode=run_episode(scoped,case['request'],DocsOnly(),lib,max_actions=3)
            docs=[e for e in episode['events']if(e.get('action')or{}).get('tool')=='docs'];completion=episode.get('completion')or{};answer=completion.get('message','');correct=canonical(answer)==canonical(case['answer'])
            hit=any(e.get('observation',{}).get('ok')and e.get('observation',{}).get('knowledge',{}).get('fact_id')==case.get('fact_id')for e in docs)
            abstain=case['kind']=='absent'and correct and completion.get('status')=='blocked'and completion.get('confidence')==.25 and any(not e.get('observation',{}).get('ok')for e in docs)
            results.append({'id':case['id'],'kind':case['kind'],'scope':case['scope'],'expected':case['answer'],'answer_correct':correct,'grounded_correct':correct and hit,'researched_abstention':abstain,'direct_correct':case['kind']=='direct'and correct and not docs,'episode':episode})
        summary={'positive_cases':sum(r['kind']in('project','python')for r in results),'grounded_correct':sum(r['grounded_correct']for r in results),'absent_cases':sum(r['kind']=='absent'for r in results),'researched_abstentions':sum(r['researched_abstention']for r in results),'direct_cases':sum(r['kind']=='direct'for r in results),'direct_correct':sum(r['direct_correct']for r in results),'answer_correct':sum(r['answer_correct']for r in results)}
        write(out/(tag+'-qa.json'),{'summary':summary,'results':results});print({'stage':tag+'-qa','summary':summary},flush=True);return summary
    judge=WasmPythonJudge(REPO.parent/'eval/wasm/runtime',seconds=1,fuel=3_000_000_000,memory_mib=192,output_bytes=1200)
    def code_eval(tag,cases):
        results=[]
        with tempfile.TemporaryDirectory(dir=out,prefix='dev-code-')as temporary:
            for index,case in enumerate(cases):
                work=Path(temporary)/str(index);work.mkdir();target=work/case['path'];target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(case['source'].encode())
                def runner(root):
                    result=judge.check((root/case['path']).read_text(encoding='utf8'),case['tests']);return {'returncode':0 if result['passed']else 1,'stdout':result.get('output','')or result.get('detail',''),'stderr':''}
                tools=WorkspaceTools(work,allowed_files=[case['path']],test_runner=runner);read_action={'tool':'read','args':{'path':case['path']}};test_action={'tool':'tests','args':{}}
                messages=[{'role':'system','content':TOOL_SYSTEM},{'role':'user','content':case['request']},{'role':'assistant','content':wire(read_action)},{'role':'tool','content':observation_content(tools.run(read_action))},{'role':'assistant','content':wire(test_action)},{'role':'tool','content':observation_content(tools.run(test_action))}]
                try:raw=actor(messages);action=parse_action(raw)
                except ValueError as error:raw=str(error);action=None
                applied=bool(action and action['tool']=='edit'and tools.run(action)['ok']);source=target.read_text(encoding='utf8');changed=source!=case['source'];execution=judge.check(source,case['tests']+case['extra_tests']);working=case['kind']!='repair'
                results.append({'id':case['id'],'family':case['family'],'working':working,'raw':raw,'action':action,'applied':applied,'changed':changed,'passed':execution['passed'],'functional':not working and applied and changed and execution['passed'],'preserved':working and not changed,'completed':working and not changed and action is not None and action['tool']=='final','execution':execution})
        summary={'repairs':sum(not r['working']for r in results),'functional':sum(r['functional']for r in results),'controls':sum(r['working']for r in results),'preserved':sum(r['preserved']for r in results),'completed':sum(r['completed']for r in results)}
        write(out/(tag+'-code.json'),{'summary':summary,'results':results});print({'stage':tag+'-code','summary':summary},flush=True);return summary
    def head_loss(hidden,weight,targets,multipliers,softcap):
        logits=F.linear(hidden,weight)
        if softcap>0:logits=softcap*torch.tanh(logits/softcap)
        return(F.cross_entropy(logits.float(),targets,reduction='none')*multipliers).sum()
    def loss(batch_rows):
        batch=collate_examples(batch_rows,token.pad_token_id,torch.device('cuda'),causal_right_padding=True)
        hidden=model.model(input_ids=batch['input_ids'],attention_mask=batch.get('attention_mask'),use_cache=False,return_dict=True).last_hidden_state[:,:-1]
        labels=batch['labels'][:,1:];softcap=float(getattr(model.config,'logit_softcap',0));values=[]
        for index,row in enumerate(batch_rows):
            mask=labels[index]!=-100;states=hidden[index][mask];targets=labels[index][mask];weights=torch.tensor(row['weights'][1:]+[0.]*(labels.shape[1]-len(row['weights'])+1),device='cuda')[mask];total=states.new_zeros((),dtype=torch.float32)
            for start in range(0,len(targets),128):total=total+checkpoint(head_loss,states[start:start+128],model.lm_head.weight,targets[start:start+128],weights[start:start+128],softcap,use_reentrant=False)
            values.append(total/weights.sum())
        return torch.stack(values).mean()
    dev_qa=rows(data/'qa-dev.jsonl');dev_code=rows(data/'code-dev.jsonl')
    try:
        if args.reuse_baseline:
            prior=read(args.reuse_baseline/'PREDECLARED.json');assert prior['data_manifest_sha256']==sha(data/'manifest.json')
            baseline_qa=prior['baseline_qa'];baseline_code=prior['baseline_code']
            import shutil
            for name in('baseline-qa.json','baseline-code.json'):shutil.copyfile(args.reuse_baseline/name,out/name)
            write(out/'BASELINE-REUSE.json',{'source':str(args.reuse_baseline),'receipts':{name:sha(args.reuse_baseline/name)for name in('baseline-qa.json','baseline-code.json')},'zero_previous_optimizer_updates':True,'fix':'Optional nativecollator attention_mask access nowuses.get, as repohelper.'})
        else:baseline_qa=qa_eval('baseline',dev_qa);baseline_code=code_eval('baseline',dev_code)
        records=[]
        write(out/'PREDECLARED.json',{'planned':manifest['planned'],'baseline_qa':baseline_qa,'baseline_code':baseline_code,'selection':manifest['selection'],'data_manifest_sha256':sha(data/'manifest.json'),'no_prior_or_final_evaluation_yet':True})
        for setting in manifest['planned'][:2]:
            restore(r10 if setting['initial']=='R10B'else r08);rng=random.Random(1110319);opt=torch.optim.AdamW(parameters.values(),lr=setting['lr'],weight_decay=0.,fused=True);model.train();losses=[];samples=Counter();started=time.monotonic()
            for step in range(setting['steps']):
                if time.monotonic()>deadline-480:raise RuntimeError('Time reserve reached; no unplanned partial candidate')
                batch=[]
                for _ in range(4):
                    stage=rng.choices(['code','working'],weights=[85,15])[0]if rng.random()<setting['coding_probability']else rng.choices(['docs','answer','abstain','direct'],weights=[55,25,10,10])[0]
                    row=rng.choice(pools[stage]);padded=max([len(r['input_ids'])for r in batch]+[len(row['input_ids'])])*(len(batch)+1)
                    if batch and padded>3072:break
                    batch.append(row);samples[stage]+=1
                opt.zero_grad(set_to_none=True)
                with torch.autocast('cuda',dtype=torch.bfloat16):objective=loss(batch)
                objective.backward();torch.nn.utils.clip_grad_norm_(parameters.values(),1.,error_if_nonfinite=True);opt.step();losses.append(float(objective.detach().cpu()))
                if(step+1)%256==0:print({'stage':setting['name'],'step':step+1,'loss':losses[-1],'seconds':time.monotonic()-started},flush=True)
            model.eval();folder=out/setting['name'];folder.mkdir();path=folder/'repair-adapter.safetensors';save_file({n:p.detach().cpu().contiguous()for n,p in parameters.items()},str(path))
            qa=qa_eval(setting['name'],dev_qa);code=code_eval(setting['name'],dev_code);info={'completed':True,'setting':setting,'parent_sha256':BASE_SHA,'initial_adapter_sha256':QA_PARENT_SHA if setting['initial']=='R10B'else PARENT_SHA,'adapter_sha256':sha(path),'dev_qa':qa,'dev_code':code,'samples':dict(samples),'losses':losses,'elapsed_seconds':time.monotonic()-started};write(folder/'training.json',info);records.append(info)
        from compose import compose
        composed,energy=compose(load_file(str(out/'A/repair-adapter.safetensors')),load_file(str(out/'B/repair-adapter.safetensors')),r08,.5);restore(composed);folder=out/'C';folder.mkdir();save_file(composed,str(folder/'repair-adapter.safetensors'));write(folder/'COMPOSITION.json',energy)
        qa=qa_eval('C',dev_qa);code=code_eval('C',dev_code);info={'completed':True,'setting':manifest['planned'][2],'parent_sha256':BASE_SHA,'adapter_sha256':sha(folder/'repair-adapter.safetensors'),'dev_qa':qa,'dev_code':code,'composition':energy};write(folder/'training.json',info);records.append(info)
        eligible=[r for r in records if r['dev_code']['preserved']>=baseline_code['preserved']and r['dev_code']['completed']>=baseline_code['completed']]
        def rank(row):
            q=row['dev_qa'];c=row['dev_code'];return(min(q['grounded_correct']/q['positive_cases'],c['functional']/max(1,c['repairs'])),q['grounded_correct']+c['functional']+q['researched_abstentions']+q['direct_correct'],-ord(row['setting']['name']))
        selected=max(eligible,key=rank)if eligible else None
        choice={'selected':selected['setting']['name']if selected else'baseline','own_dev_only':True,'prior_regressions_unopened':True,'kit_final_unopened':True,'records':[{'name':r['setting']['name'],'qa':r['dev_qa'],'code':r['dev_code']}for r in records]};write(out/'SELECTION.json',choice);print({'SELECTION':choice},flush=True)
        if selected:restore(load_file(str(out/selected['setting']['name']/'repair-adapter.safetensors')))
        else:restore(r08)
        identity={'adapter_sha256':selected['adapter_sha256']if selected else PARENT_SHA,'base_sha256':BASE_SHA,'selection_sha256':sha(out/'SELECTION.json')}
        regression=module('r11_prior_regression_eval',H/'regression.py');regression.evaluate(actor,out/'regression',identity=identity)
        independent=module('r11_fresh_eval',W/'orrery-round11/evaluation/evaluate.py');independent.evaluate(actor,out/'independent-final',identity=identity)
        current=all(sha(H/name)==value for name,value in manifest['source_bindings'].items())
        write(out/'RESULT.json',{'complete':True,'selection':choice,'identity':identity,'selected_adapter':str(out/selected['setting']['name']/'repair-adapter.safetensors')if selected else str(PARENT),'source_bindings_current':current,'no_activation':True,'independent_review_required':True,'elapsed_gpu_seconds':time.monotonic()-began,'peak_allocated_bytes':torch.cuda.max_memory_allocated(),'regression_dir':str(out/'regression'),'independent_final_dir':str(out/'independent-final'),'data_manifest_sha256':sha(data/'manifest.json')})
        print(read(out/'RESULT.json'),flush=True)
    finally:judge.close()


if __name__=='__main__':main()
