"""Historical regression callable for adapter or plain merged actors; no model loading."""
from pathlib import Path
import importlib.util
import tempfile


def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path);result=importlib.util.module_from_spec(spec);spec.loader.exec_module(result);return result


assets=load('r11_regression_local_assets',Path(__file__).resolve().parent/'common.py')


def evaluate(actor,out,identity=None):
    """actor(messages)->raw JSON, using240tokens; old20QA+4repairs+4controls+8harder."""
    old=load('r10_regression_original_assets',assets.W/'orrery-round10/learning/common.py')
    from orrery.tool_agent import run_episode
    from orrery.tool_protocol import TOOL_SYSTEM,wire,parse_action,observation_content
    from orrery.workspace_tools import WorkspaceTools
    from orrery.wasm_python_eval import WasmPythonJudge
    out=Path(out);out.mkdir(parents=True,exist_ok=False);qa_results=[]
    for case in old.rows(old.H/'data/final.jsonl'):
        def scoped(messages):return actor([{'role':'system','content':old.system(case['scope'])}]+messages[1:])
        with old.FactLibrary(case['scope'])as lib:episode=run_episode(scoped,case['request'],old.DocsOnly(),lib,max_actions=3)
        docs=[event for event in episode['events']if(event.get('action')or{}).get('tool')=='docs'];completion=episode.get('completion')or{};answer=completion.get('message','');correct=old.canonical(answer)==old.canonical(case['answer'])
        hit=any(event.get('observation',{}).get('ok')and event.get('observation',{}).get('knowledge',{}).get('fact_id')==case.get('fact_id')for event in docs)
        blocked=correct and completion.get('status')=='blocked'and completion.get('confidence')==.25
        qa_results.append({'id':case['id'],'kind':case['kind'],'scope':case['scope'],'expected_answer':case['answer'],'answer_correct':correct,'grounded_correct':correct and hit,
          'researched_abstention':case['kind']=='absent'and blocked and any(not event['observation'].get('ok')for event in docs),'direct_correct':case['kind']=='direct'and correct and not docs,'episode':episode})
    frozen=old.rows(old.H/'data/guards.jsonl');working=old.rows(old.H/'data/controls.jsonl');harder=sorted(old.rows(assets.W/'training-round08/data/fit-v1/cases-dev.jsonl'),key=lambda row:row['source_identity'])[:8]
    judge=WasmPythonJudge(assets.REPO.parent/'eval/wasm/runtime',seconds=1,fuel=3_000_000_000,memory_mib=192,output_bytes=1400);coding=[]
    try:
        with tempfile.TemporaryDirectory(dir=out,prefix='wasi-regression-')as temporary:
            for index,case in enumerate(frozen+working+harder):
                group='frozen'if index<len(frozen)else'working'if index<len(frozen)+len(working)else'harder_diagnostic'
                root=Path(temporary)/str(index);root.mkdir();file=root/case['path'];file.parent.mkdir(parents=True,exist_ok=True);file.write_bytes(case['source'].encode())
                def runner(directory):
                    result=judge.check((directory/case['path']).read_text(encoding='utf8'),case['tests']);return {'returncode':0 if result['passed']else 1,'stdout':result.get('output','')or result.get('detail',''),'stderr':''}
                tools=WorkspaceTools(root,allowed_files=[case['path']],test_runner=runner)
                if group!='harder_diagnostic':messages=case['messages']
                else:
                    read_action={'tool':'read','args':{'path':case['path']}};test_action={'tool':'tests','args':{}}
                    messages=[{'role':'system','content':TOOL_SYSTEM},{'role':'user','content':case['request']+'\nRepair '+case['path']+'. Visible assertions:\n'+'\n'.join(case['tests'])},
                      {'role':'assistant','content':wire(read_action)},{'role':'tool','content':observation_content(tools.run(read_action))},{'role':'assistant','content':wire(test_action)},{'role':'tool','content':observation_content(tools.run(test_action))}]
                try:raw=actor(messages);action=parse_action(raw)
                except ValueError as error:raw=str(error);action=None
                applied=bool(action and action['tool']=='edit'and tools.run(action)['ok']);source=file.read_text(encoding='utf8');changed=source!=case['source'];execution=judge.check(source,case['tests']+case.get('extra_tests',[]))
                coding.append({'id':case['id'],'group':group,'raw':raw,'action':action,'applied':applied,'changed':changed,'passed':execution['passed'],'functional':group!='working'and applied and changed and execution['passed'],
                  'working_preserved':group=='working'and not changed,'working_completed':group=='working'and not changed and action is not None and action['tool']=='final'and action['args'].get('status','complete')=='complete','execution':execution})
    finally:judge.close()
    summary={'grounded_facts':sum(row['grounded_correct']for row in qa_results),'fact_cases':14,'researched_abstentions':sum(row['researched_abstention']for row in qa_results),'absent_cases':4,
      'direct_correct':sum(row['direct_correct']for row in qa_results),'direct_cases':2,'frozen_repairs':sum(row['group']=='frozen'and row['functional']for row in coding),'frozen_cases':4,
      'working_preserved':sum(row['working_preserved']for row in coding),'working_completed':sum(row['working_completed']for row in coding),'working_cases':4,'harder_repairs':sum(row['group']=='harder_diagnostic'and row['functional']for row in coding),'harder_cases':8}
    result={'complete':True,'identity':identity or{},'summary':summary,'qa_results':qa_results,'coding_results':coding,'selection_eligible':False,'claims':'Historical regressions only after candidate selection; no patch/answer training, normalization, constrained decoder or host-filled query. Harder cases diagnostic only.'}
    assets.write(out/'RESULT.json',result);print({'historical_regression':summary},flush=True);return result
