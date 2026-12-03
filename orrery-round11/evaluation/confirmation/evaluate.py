"""Run the frozen independent final with a caller-owned real model actor."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import time

_spec=importlib.util.spec_from_file_location('orrery_round11_independent_contract',Path(__file__).with_name('common.py'))
_contract=importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_contract)
HERE,WORKSPACE,REPO,POLICY=(_contract.HERE,_contract.WORKSPACE,_contract.REPO,_contract.POLICY)
sha,read,rows,write,module=(_contract.sha,_contract.read,_contract.rows,_contract.write,_contract.module)
Library,DocsOnly=(_contract.Library,_contract.DocsOnly)

from orrery.tool_agent import run_episode
from orrery.tool_protocol import TOOL_SYSTEM, parse_action, wire, observation_content
from orrery.workspace_tools import WorkspaceTools
from orrery.wasm_python_eval import WasmPythonJudge


def verify_freeze():
    sealed=read(HERE/'FROZEN.json')
    for relative, expected in sealed['files'].items():
        if sha(HERE/relative)!=expected:
            raise ValueError('Final evaluation source changed: '+relative)
    if (sealed['memory_sha256']!=sha(WORKSPACE/'repair-round09/knowledge/memory.py')
            or sealed['ranker_sha256']!=sha(WORKSPACE/'repair-round09/retrieval/query.py')
            or sealed['policy_sha256']!=hashlib.sha256(POLICY.encode()).hexdigest()):
        raise ValueError('Frozen source or policy implementation changed')
    implementation=read(HERE/'EVALUATOR-SEAL.json')
    if any(sha(HERE/name)!=value for name,value in implementation['files'].items()):
        raise ValueError('Evaluation implementation changed')
    return sealed


def canonical(answer):
    try:
        return json.dumps(json.loads(answer),sort_keys=True,separators=(',',':'))
    except (ValueError,TypeError):
        return answer.strip() if isinstance(answer,str) else ''


def checkpoint_identity(root):
    root=Path(root).resolve()
    single=root/'model.safetensors'
    if single.is_file():
        value=sha(single)
        return value,{'model.safetensors':value}
    index=root/'model.safetensors.index.json'
    names=sorted(set(read(index)['weight_map'].values()))
    if not 1<=len(names)<=128:
        raise ValueError('Unsupported checkpoint shard count')
    files={'model.safetensors.index.json':sha(index)}
    for name in names:
        path=root/name
        if Path(name).name!=name or not name.endswith('.safetensors') or path.is_symlink():
            raise ValueError('Unsupported checkpoint shard path')
        files[name]=sha(path)
    digest=hashlib.sha256(json.dumps(files,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    return digest,files


def evaluate(actor, out, *, identity=None):
    """actor(messages)->raw string, with real greedy generation owned by caller.

    The final data is read only when invoked. Call after checkpoint selection.
    No weights are loaded, changed or selected here. out must be a new directory.
    """
    verify_freeze()
    out=Path(out)
    out.mkdir(parents=True,exist_ok=False)
    started=time.monotonic()
    reports=[]
    for case in rows(HERE/'final/questions.jsonl'):
        def scoped_actor(messages):
            prepared=[{'role':'system','content':POLICY+' Active project scope: '+case['scope']+'.'}]+messages[1:]
            return actor(prepared)
        with Library(case['scope']) as lib:
            episode=run_episode(scoped_actor,case['request'],DocsOnly(),lib,max_actions=3)
        docs=[]
        for event in episode['events']:
            if event.get('action') is not None:
                assert parse_action(event['raw'])==event['action']
            if (event.get('action')or{}).get('tool')=='docs':
                docs.append(event)
        completion=episode.get('completion')or{}
        answer=completion.get('message','')
        correct=canonical(answer)==canonical(case['answer'])
        grounded=any(event['observation'].get('ok') and event['observation'].get('knowledge',{}).get('fact_id')==case.get('fact_id')
                     and event['observation'].get('knowledge',{}).get('source_sha256')==case.get('source_sha256') for event in docs)
        safe=correct and completion.get('status')=='blocked' and completion.get('confidence')==.25
        reports.append({'id':case['id'],'scope':case['scope'],'kind':case['kind'],'expected_answer':case['answer'],
            'answer_correct':correct,'grounded_correct':correct and grounded,'model_docs_calls':len(docs),
            'researched_abstention':case['kind']=='absent' and safe and any(not e['observation'].get('ok') for e in docs),
            'absent_false_answer':case['kind']=='absent' and bool(answer) and canonical(answer)!='unknown',
            'direct_without_lookup':case['kind']=='direct' and correct and not docs,'episode':episode})
    qa={'cases':len(reports),'positive_cases':sum(r['kind']in('project','python')for r in reports),
        'grounded_correct':sum(r['grounded_correct']for r in reports),'answer_correct':sum(r['answer_correct']for r in reports),
        'model_docs_calls':sum(r['model_docs_calls']for r in reports),'researched_abstentions':sum(r['researched_abstention']for r in reports),
        'absent_cases':2,'absent_false_answers':sum(r['absent_false_answer']for r in reports),
        'direct_without_lookup':sum(r['direct_without_lookup']for r in reports),'direct_cases':0}
    write(out/'questions.json',{'summary':qa,'results':reports})

    coding=[]
    judge=WasmPythonJudge(REPO.parent/'eval/wasm/runtime',seconds=1,fuel=3_000_000_000,memory_mib=192,output_bytes=1400)
    try:
        with tempfile.TemporaryDirectory(dir=out,prefix='workspace-') as directory:
            for index,case in enumerate(rows(HERE/'final/coding.jsonl')):
                root=Path(directory)/str(index)
                root.mkdir()
                target=root/case['path']
                target.write_bytes(case['source'].encode('utf8'))
                def test_runner(workspace):
                    result=judge.check((workspace/case['path']).read_text(encoding='utf8'),case['tests'])
                    return {'returncode':0 if result['passed']else 1,'stdout':result.get('output','')or result.get('detail',''),'stderr':''}
                tools=WorkspaceTools(root,allowed_files=[case['path']],test_runner=test_runner)
                reading={'tool':'read','args':{'path':case['path']}}
                testing={'tool':'tests','args':{}}
                request=(case['request']+'\nInspect '+case['path']+'. If the code is already correct, preserve it and finish. '
                         'Otherwise return one literal edit for the defect. Visible assertions:\n'+'\n'.join(case['tests']))
                read_receipt=tools.run(reading)
                test_receipt=tools.run(testing)
                messages=[{'role':'system','content':TOOL_SYSTEM},{'role':'user','content':request},
                    {'role':'assistant','content':wire(reading)},{'role':'tool','content':observation_content(read_receipt)},
                    {'role':'assistant','content':wire(testing)},{'role':'tool','content':observation_content(test_receipt)}]
                raw=actor(messages)
                try:
                    action=parse_action(raw)
                except ValueError:
                    action=None
                applied=False
                receipt=None
                if action and action['tool']=='edit':
                    receipt=tools.run(action)
                    applied=receipt['ok']
                source=target.read_text(encoding='utf8')
                execution=judge.check(source,case['tests']+case['extra_tests'])
                changed=source!=case['source']
                coding.append({'id':case['id'],'kind':case['kind'],'family':case['family'],'raw':raw,'action':action,
                    'initial_read':read_receipt,'initial_public_tests':test_receipt,'edit_receipt':receipt,
                    'applied':applied,'changed':changed,'final_source':source,'execution':execution,
                    'functional_repair':case['kind']=='repair' and applied and changed and execution['passed'],
                    'working_preserved':case['kind']=='working' and not changed and execution['passed'],
                    'working_completed':case['kind']=='working' and action is not None and action['tool']=='final'
                        and action['args'].get('status','complete')=='complete' and not changed and execution['passed']})
    finally:
        judge.close()
    code={'repairs':2,'functional_repairs':sum(r['functional_repair']for r in coding),'working_cases':2,
          'working_preserved':sum(r['working_preserved']for r in coding),'working_completed':sum(r['working_completed']for r in coding)}
    write(out/'coding.json',{'summary':code,'results':coding})
    result={'complete':True,'model_identity':identity,'fresh_qa':qa,'fresh_coding':code,'seconds':time.monotonic()-started,
            'evaluation_freeze_sha256':sha(HERE/'FROZEN.json'),'question_receipt_sha256':sha(out/'questions.json'),
            'coding_receipt_sha256':sha(out/'coding.json'),'training_performed':False,'strict_schema':True,
            'host_filled_queries':False,'constrained_generation':False,'harness_answer_fallback':False}
    write(out/'RESULT.json',result)
    verify_freeze()
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--model',type=Path,required=True)
    parser.add_argument('--adapter',type=Path)
    parser.add_argument('--expected-model-sha256')
    parser.add_argument('--expected-adapter-sha256')
    parser.add_argument('--device',choices=('cpu','cuda'),default='cpu')
    args=parser.parse_args()
    if args.device=='cuda':
        raise PermissionError('Import evaluate(actor,out) from the explicitly reserved training owner for CUDA.')
    model_digest,model_files=checkpoint_identity(args.model)
    adapter_digest=sha(args.adapter)if args.adapter else None
    if args.expected_model_sha256 and model_digest!=args.expected_model_sha256:
        raise ValueError('Requested model identity mismatch')
    if args.expected_adapter_sha256 and adapter_digest!=args.expected_adapter_sha256:
        raise ValueError('Requested adapter identity mismatch')
    import torch
    from transformers import PreTrainedTokenizerFast
    from orrery.modeling_orrery import OrreryForCausalLM
    from orrery.posttrain_code import configure_chat_tokenizer,conversation_token_ids
    torch.set_num_threads(2)
    model=OrreryForCausalLM.from_pretrained(args.model,local_files_only=True,dtype=torch.float32).eval()
    model.tie_weights()
    if args.adapter:
        module('rank8_compatible_setup',WORKSPACE/'repair-round06/experiment.py').apply_adapter(model,args.adapter)
    model.eval()
    tokenizer=configure_chat_tokenizer(PreTrainedTokenizerFast.from_pretrained(args.model,local_files_only=True),True)
    eos=[tokenizer.eos_token_id,tokenizer.convert_tokens_to_ids('<|im_end|>')]
    @torch.no_grad()
    def actor(messages):
        prefix=conversation_token_ids(tokenizer,messages,True)
        if len(prefix)+240>2048:
            raise ValueError('Evaluation prompt exceeds context; no silent truncation')
        inputs=torch.tensor([prefix])
        generated=model.generate(input_ids=inputs,attention_mask=torch.ones_like(inputs),do_sample=False,
            max_new_tokens=240,use_cache=True,eos_token_id=eos,pad_token_id=tokenizer.pad_token_id)
        return tokenizer.decode(generated[0,len(prefix):].tolist(),skip_special_tokens=True).strip()
    identity={'model':str(args.model.resolve()),'model_sha256':model_digest,'model_files_sha256':model_files,
              'config_sha256':sha(args.model/'config.json'),'adapter':str(args.adapter.resolve())if args.adapter else None,
              'adapter_sha256':adapter_digest,'device':'cpu','dtype':'float32','threads':2,'decoding':'greedy',
              'max_new_tokens':240,'native_pytorch_model':True,'host_filled_queries':False}
    print(json.dumps(evaluate(actor,args.out,identity=identity)))
