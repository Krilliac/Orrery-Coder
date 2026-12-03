"""Selection-only teacher view with actual source and public WASI receipts."""
from common import *
from prepare import patch


def main():
    from orrery.tool_protocol import TOOL_SYSTEM,wire,observation_content
    from orrery.wasm_python_eval import WasmPythonJudge
    out=H/'admitted';sft=[]
    for case in rows(out/'qa-dev.jsonl'):
        group=case['scope'];meta={key:value for key,value in case.items()if key not in('request','answer')};meta.update(group_id=group,family=group,source_identity=case.get('fact_id',text_sha(case['request'])))
        messages=[{'role':'system','content':system(case['scope'])},{'role':'user','content':case['request']}]
        if case['kind']=='direct':sft.append({**meta,'messages':messages,'stage':'direct','response':wire({'tool':'final','args':{'answer':case['answer'],'confidence':'high','status':'complete'}})});continue
        with FactLibrary(case['scope'])as lib:receipt=lib.lookup({'query':case['request']})
        assert receipt['ok']==(case['kind']!='absent');action=wire({'tool':'docs','args':{'query':case['request']}})
        sft.extend([{**meta,'id':case['id']+'/docs','messages':messages,'stage':'docs','response':action},
          {**meta,'id':case['id']+'/answer','messages':messages+[{'role':'assistant','content':action},{'role':'tool','content':observation_content(receipt)}],'stage':'answer'if receipt['ok']else'abstain','response':wire({'tool':'final','args':{'answer':case['answer'],'confidence':'high'if receipt['ok']else'low','status':'complete'if receipt['ok']else'blocked'}})}])
    judge=WasmPythonJudge(REPO.parent/'eval/wasm/runtime',seconds=1,fuel=3_000_000_000,memory_mib=192,output_bytes=1400)
    try:
        for case in rows(out/'code-dev.jsonl'):
            result=judge.check(case['source'],case['tests']);working=case['kind']!='repair';assert result['passed']==working
            old,new=patch(case['source'],case['reference'])if not working else('','')
            action={'tool':'final','args':{'answer':'Already correct.','confidence':'high','status':'complete'}}if working else{'tool':'edit','args':{'path':case['path'],'old':old,'new':new}}
            read_action={'tool':'read','args':{'path':case['path']}};test_action={'tool':'tests','args':{}}
            messages=[{'role':'system','content':TOOL_SYSTEM},{'role':'user','content':case['request']},
              {'role':'assistant','content':wire(read_action)},{'role':'tool','content':observation_content({'tool':'read','ok':True,'status':'ok','returncode':0,'stdout':case['source'],'stderr':'','changes':[],'truncated':False})},
              {'role':'assistant','content':wire(test_action)},{'role':'tool','content':observation_content({'tool':'tests','ok':result['passed'],'status':'passed'if result['passed']else'failed','returncode':0 if result['passed']else 1,'stdout':result.get('output','')or result.get('detail',''),'stderr':'','changes':[],'truncated':False})}]
            sft.append({'id':case['id'],'family':case['family'],'group_id':case['family'],'source_identity':case['source_identity'],'kind':case['kind'],'stage':'working'if working else'code','messages':messages,'response':wire(action)})
    finally:judge.close()
    jsonl(out/'dev-sft.jsonl',sft);write(out/'DEV-SFT-MANIFEST.json',{'rows':len(sft),'groups':len({r['group_id']for r in sft}),'file_sha256':sha(out/'dev-sft.jsonl'),'groups':'QAbyprojectscope,codebynormalizedfamily; keepwholegroupstogether','training_allowed':False,'selection_or_independent_confirmation_only':True,'source_manifest_sha256':sha(out/'manifest.json')})
    print(read(out/'DEV-SFT-MANIFEST.json'),flush=True)


if __name__=='__main__':main()
