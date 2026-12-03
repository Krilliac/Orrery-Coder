"""Autonomous DEVELOPMENT control on the same 37 conditional repair cases."""
from __future__ import annotations
import argparse, collections, hashlib, json, os, sys, tempfile, time
from pathlib import Path

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import evaluate as conditional
from orrery.coder_references import ReferenceLibrary
from orrery.tool_agent import make_actor,run_episode
from orrery.tool_protocol import TOOL_SYSTEM,wire
from orrery.workspace_tools import WorkspaceTools

def sha_text(value):return hashlib.sha256(value.encode()).hexdigest()

def visible_runner(case,judge):
    def run(root):
        source=(root/'solution.py').read_text(encoding='utf8')
        result=judge.check(source,case['visible_tests'])
        if result['passed']:
            stdout='PASS 2 visible assertions in CPython WASI.'
        else:
            failed=None
            for test in case['visible_tests']:
                check=judge.check(source,[test])
                if not check['passed']:failed=test;break
            stdout='FAIL visible assertion: '+(failed or '(combined checks)')+'\n'+result.get('output','')[-600:]
        return {'returncode':0 if result['passed']else 1,'stdout':stdout,'stderr':''}
    return run

def grade(case,episode,root,judge):
    """Grade end-state behavior and separately record model completion/verification."""
    final=(root/'solution.py').read_text(encoding='utf8')
    full=judge.check(final,case['all_provider_tests'])
    visible=judge.check(final,case['visible_tests'])
    verified=False;last_edit=-1;last_pass=-1
    for i,event in enumerate(episode['events']):
        action=event.get('action',{});receipt=event.get('observation',{})
        if action.get('tool')=='edit' and receipt.get('ok') and action.get('args',{}).get('old')!=action.get('args',{}).get('new'):
            last_edit=i;verified=False
        if action.get('tool')=='tests' and receipt.get('ok') and receipt.get('returncode')==0:
            last_pass=i;verified=True
    completion=episode.get('completion')or{}
    declared=completion.get('status')=='complete'
    objective=bool(full['passed'])
    return {'id':case['id'],'group':case['group'],'source_changed':final!=case['mutant'],
            'exact_reference_source':final==case['teacher'],'visible_passed':bool(visible['passed']),
            'all_provider_passed':objective,'model_declared_complete':declared,'model_declared_status':completion.get('status'),
            'model_ran_passing_visible_tests_after_last_edit':verified and last_pass>last_edit,
            'declared_complete_verified':declared and objective and verified and last_pass>last_edit,
            'provider_result':full,'visible_result':visible,'result_source_sha256':sha_text(final),
            'stop':episode['stop'],'actions':len(episode['events']),
            'valid_actions':sum('action'in e for e in episode['events']),
            'invalid_actions':sum('error'in e for e in episode['events']),
            'edit_proposals':sum(e.get('action',{}).get('tool')=='edit'for e in episode['events']),
            'additional_provider_test_count':case['additional_provider_test_count'],
            'completion_truth_scope':'Completion verification means actual post-edit visible-test success and final all-provider success. Natural-language assertions are retained for review, not semantically certified.'}

def run(args):
    args.model=args.model.resolve(strict=True);args.out=args.out.resolve();args.freeze=args.freeze.resolve(strict=True)
    conditional.check_freeze(args.freeze,args.label,args.model)
    items=conditional.cases()
    history_results=None;conditional_generation=None
    if args.conditional:
        args.conditional=args.conditional.resolve(strict=True)
        summary=conditional.read(args.conditional/'summary.json')
        if summary['label']!=args.label or summary['validation_sha256']!=conditional.sha(conditional.DATA/'validation.jsonl'):
            raise ValueError('Conditional counterpart differs')
        if summary['freeze_sha256']!=conditional.sha(args.freeze):raise ValueError('Conditional counterpart freeze differs')
        history_results={r['id']:r for r in conditional.lines(args.conditional/'results.jsonl')}
        if set(history_results)!={c['id']for c in items}:raise ValueError('Conditional case set differs')
        conditional_generation=conditional.read(args.conditional/'generation.json')
    args.out.mkdir(parents=True,exist_ok=False)
    os.environ.update(HF_HUB_OFFLINE='1',HF_HUB_DISABLE_TELEMETRY='1',TOKENIZERS_PARALLELISM='false',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2')
    from transformers import PreTrainedTokenizerFast
    from orrery.posttrain_code import configure_chat_tokenizer,conversation_token_ids
    from orrery.tool_learning import local_model_identity
    sys.path.append(str(conditional.BASE/'eval/wasm/runtime-env/Lib/site-packages'))
    from orrery.wasm_python_eval import WasmPythonJudge
    began=time.monotonic();deadline=began+args.max_seconds
    identity=local_model_identity(args.model,args.label)
    if conditional_generation and conditional_generation['model']['identity_sha256']!=identity['identity_sha256']:
        raise ValueError('Conditional counterpart model bytes differ')
    tokenizer=configure_chat_tokenizer(PreTrainedTokenizerFast.from_pretrained(args.model,local_files_only=True),True)
    native_actor=make_actor(args.model,args.device,192)
    def actor(messages):
        if time.monotonic()>=deadline:raise ValueError('Autonomous development time ceiling reached before generation')
        return native_actor(messages)
    judge=WasmPythonJudge(conditional.BASE/'eval/wasm/runtime',seconds=1.5,fuel=3000000000,memory_mib=192,output_bytes=1800)
    results=[];pending=[];stops=collections.Counter()
    try:
        with tempfile.TemporaryDirectory(prefix='workspaces-',dir=args.out)as tmp:
            for pos,case in enumerate(items):
                if time.monotonic()>=deadline:
                    pending=[c['id']for c in items[pos:]];break
                root=Path(tmp)/case['id'];root.mkdir();(root/'solution.py').write_text(case['mutant'],encoding='utf8',newline='\n')
                same_actor=None
                if args.same_actor_conditional:
                    raw=native_actor(case['messages'])
                    same_actor=conditional.score_one(case,raw,judge,Path(tmp)/(case['id']+'-conditional'))
                tools=WorkspaceTools(root,allowed_files=['solution.py'],test_runner=visible_runner(case,judge),max_output_bytes=1800)
                request=case['messages'][1]['content']
                start=[{'role':'system','content':TOOL_SYSTEM},{'role':'user','content':request}]
                initial=conversation_token_ids(tokenizer,start,True)
                history=conversation_token_ids(tokenizer,case['messages'],True)
                episode=run_episode(actor,request,tools,ReferenceLibrary.for_workspace(root,['solution.py']),max_actions=12)
                result=grade(case,episode,root,judge);stops[result['stop']]+=1
                result.update(initial_prompt_token_sha256=sha_text(json.dumps(initial)),initial_prompt_tokens=len(initial),
                              conditional_history_prompt_tokens=len(history),teacher_history_removed_tokens=len(history)-len(initial),
                              conditional_history_prompt_token_sha256=sha_text(json.dumps(history)))
                if history_results:
                    paired=history_results[case['id']]
                    if paired['prompt_token_sha256']!=result['conditional_history_prompt_token_sha256']:
                        raise ValueError('Conditional counterpart prompt token identity differs')
                    result['conditional_counterpart']={k:paired[k]for k in ['valid_json','edit_proposed','source_changed','visible_passed','all_provider_passed']}
                if same_actor is not None:
                    result['same_actor_conditional']={k:same_actor[k]for k in ['valid_json','edit_proposed','source_changed','visible_passed','all_provider_passed']}
                conditional.put(args.out/(case['id']+'.json'),{'scope':'autonomous development control on previously used source functions',
                    'actor_initial_messages':start,'no_teacher_actions_or_observations_prefed':True,
                    'source':case['source'],'episode':episode,'grade':result,'same_actor_conditional_raw_and_grade':same_actor})
                results.append(result)
                with(args.out/'results.jsonl').open('a',encoding='utf8')as out:out.write(json.dumps(result,ensure_ascii=False)+'\n')
                print('PROGRESS',len(results),'/37','behavior',sum(r['all_provider_passed']for r in results),
                      'declared_verified',sum(r['declared_complete_verified']for r in results),'seconds',round(time.monotonic()-began,1),flush=True)
    finally:judge.close()
    fields=('source_changed','visible_passed','all_provider_passed','model_declared_complete','declared_complete_verified','model_ran_passing_visible_tests_after_last_edit','exact_reference_source')
    summary={'complete':not pending,'label':args.label,'tasks':len(items),'graded_tasks':len(results),'unrun_case_ids':pending,
             **{k:sum(bool(r[k])for r in results)for k in fields},'stop_counts':dict(stops),'seconds':time.monotonic()-began,
             'max_seconds':args.max_seconds,'max_actions':12,'max_new_tokens':192,'greedy':True,'model':identity,
             'freeze_sha256':conditional.sha(args.freeze),'validation_sha256':conditional.sha(conditional.DATA/'validation.jsonl'),
             'source_sha256':conditional.sha(Path(__file__)),'results_sha256':conditional.sha(args.out/'results.jsonl'),
             'scope':'Autonomous DEVELOPMENT on exactly37 mutation-validation tasks. Original user task only, native system and real source workspace/tools. Underlying functions were seen in earlier model training. Additional provider assertions withheld from actor. A diagnostic after freeze, not a new candidate-selection gate.'}
    if args.same_actor_conditional:
        summary['same_actor_conditional']={
            'tasks':len(results),'provider_passes':sum(r['same_actor_conditional']['all_provider_passed']for r in results),
            'valid_json':sum(r['same_actor_conditional']['valid_json']for r in results),
            'conditional_only_provider_passes':sum(r['same_actor_conditional']['all_provider_passed']and not r['all_provider_passed']for r in results),
            'autonomous_only_provider_passes':sum(r['all_provider_passed']and not r['same_actor_conditional']['all_provider_passed']for r in results),
            'conditions':'Exactly same native make_actor instance, batch1, greedy192, same model/template/placement/backend; separate fresh workspace for grading. Teacher history changes only the supplied message history.'}
    if history_results:
        summary['conditional_counterpart']={
            'graded_conditional_provider_passes':sum(history_results[r['id']]['all_provider_passed']for r in results),
            'conditional_only_provider_passes':sum(history_results[r['id']]['all_provider_passed']and not r['all_provider_passed']for r in results),
            'autonomous_only_provider_passes':sum(r['all_provider_passed']and not history_results[r['id']]['all_provider_passed']for r in results)}
    conditional.put(args.out/'summary.json',summary);print(json.dumps(summary))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--model',type=Path,required=True);p.add_argument('--label',required=True)
    p.add_argument('--freeze',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--conditional',type=Path)
    p.add_argument('--device',choices=['cpu','cuda'],default='cuda');p.add_argument('--max-seconds',type=int,default=550)
    p.add_argument('--same-actor-conditional',action='store_true',help='Generate and score the supplied-history action with the same native actor before each autonomous episode')
    a=p.parse_args()
    if not 60<=a.max_seconds<=550:p.error('--max-seconds must be60..550')
    run(a)
