"""Freeze separate synthetic projects, real WASI coding facts, SFT and guards."""
from common import *
import random
from collections import Counter


def main():
    rng=random.Random(1010317);data=H/'data';data.mkdir(exist_ok=False);(H/'projects').mkdir(exist_ok=False)
    from orrery.tool_protocol import wire,observation_content,TOOL_SYSTEM
    train=[];dev=[];final=[];allfacts=[];bindings={}
    fieldsets={'train':['chunk width','group tag','output suffix','starting offset','tuple padding','ordering policy','window count','rounding rule'],
               'dev':['buffer capacity','format label','unit marker','leading position','alignment option','comparison mode'],
               'final':['row limit','item token','export marker','initial index','padding rule','sorting mode']}
    counts={'train':24,'dev':2,'final':2}
    for split,number in counts.items():
        for project in range(number):
            scope=f'r10-{split}-{project:02d}';folder=H/'projects'/scope;folder.mkdir()
            fields=fieldsets[split];settings={};facts=[]
            for index,name in enumerate(fields):
                key=name.replace(' ','_');value=rng.randrange(11,991)if index%2==0 else rng.choice(['amber','cedar','violet','maple','silver'])+'-'+str(rng.randrange(10,99))
                settings[key]=value;facts.append({'id':key,'question':'What is the configured '+name+'?','pointer':[key]})
            write(folder/'settings.json',settings)
            catalog={'schema':'orrery-local-knowledge-v1','scope':scope,'sources':[{'id':'project-settings','path':'settings.json','kind':'json_settings','trusted':True,'tag':'synthetic_benign_project_settings','revision':'round10-v1','facts':facts}],'probes':{}}
            write(folder/'catalog.json',catalog)
            with memory().PersistentReferenceLibrary(H/'runtime-memory'/(scope+'.sqlite'),folder/'catalog.json',scope)as lib:lib.export(folder/'verified.jsonl')
            records=rows(folder/'verified.jsonl');allfacts.extend(records)
            with FactLibrary(scope)as lib:
                for record in records:
                    question=record['question'];variants=[question,'Please check '+question[0].lower()+question[1:]]
                    if split!='train':variants=['Please find the '+question.removeprefix('What is the configured ').rstrip('?')+' in the current documentation.']
                    for variant,request in enumerate(variants):
                        receipt=lib.lookup({'query':request});assert receipt['ok']and receipt['knowledge']['fact_id']==record['fact_id']
                        item={'id':scope+'/'+record['fact_id']+'/'+str(variant),'scope':scope,'kind':'project','request':request,'answer':record['answer'],'fact_id':record['fact_id'],'source_sha256':record['source_sha256']}
                        if split=='train':
                            messages=[{'role':'system','content':system(scope)},{'role':'user','content':request}];action=wire({'tool':'docs','args':{'query':request}})
                            train.extend([{**item,'stage':'docs','messages':messages,'response':action},
                              {**item,'id':item['id']+'/answer','stage':'answer','messages':messages+[{'role':'assistant','content':action},{'role':'tool','content':observation_content(receipt)}],'response':wire({'tool':'final','args':{'answer':record['answer'],'confidence':'high','status':'complete'}})}])
                        else:(dev if split=='dev'else final).append(item)
                for absent in range(2):
                    request='What is the configured '+({'train':['retry timeout','backup interval'],'dev':['compression level','archive rule'],'final':['polling period','compaction budget']}[split][absent])+'?';receipt=lib.lookup({'query':request});assert not receipt['ok']
                    item={'id':scope+'/absent/'+str(absent),'scope':scope,'kind':'absent','request':request,'answer':'unknown'}
                    if split=='train':
                        messages=[{'role':'system','content':system(scope)},{'role':'user','content':request}];action=wire({'tool':'docs','args':{'query':request}})
                        train.extend([{**item,'stage':'docs','messages':messages,'response':action},
                          {**item,'id':item['id']+'/answer','stage':'abstain','messages':messages+[{'role':'assistant','content':action},{'role':'tool','content':observation_content(receipt)}],'response':wire({'tool':'final','args':{'answer':'unknown','confidence':'low','status':'blocked'}})}])
                    else:(dev if split=='dev'else final).append(item)
            for path in folder.iterdir():bindings[str(path.relative_to(H))]=sha(path)
    # Separate, executable Python facts: input numbers, expression families and
    # project scopes differ between train/dev/final; no benchmark material.
    expressions={'train':[(f'len({list(range(n))!r})',n)for n in range(2,10)]+[(f'sum({[n,n+2,n+4]!r})',3*n+6)for n in range(2,10)],
                 'dev':[('min([17,6,12])',6),('max([3,18,11])',18)],'final':[('abs(-29)',29),('all([True,True,False])',False)]}
    for split,pairs in expressions.items():
        for index,(expression,value)in enumerate(pairs):
            scope='r10-'+split+'-python-'+str(index);folder=H/'projects'/scope;folder.mkdir()
            identifier='python_expression'
            note={'id':identifier,'question':'What does '+expression+' return?','value':value,'excerpt':'A benign Python expression verified in pinned WASI.','probe_id':identifier}
            write(folder/'notes.json',{'facts':[note]})
            write(folder/'catalog.json',{'schema':'orrery-local-knowledge-v1','scope':scope,'sources':[{'id':'python-facts','path':'notes.json','kind':'fact_notes','trusted':True,'revision':'round10-v1','tag':'WASI_verified_python_behavior','fact_ids':[identifier]}],'probes':{identifier:{'kind':'wasi_expression','expression':expression}}})
            with memory().PersistentReferenceLibrary(H/'runtime-memory'/(scope+'.sqlite'),folder/'catalog.json',scope)as lib:lib.export(folder/'verified.jsonl')
            records=rows(folder/'verified.jsonl');assert len(records)==1;allfacts.extend(records)
            with FactLibrary(scope)as lib:
                record=records[0];request=record['question']if split=='train'else'Please check '+record['question'][0].lower()+record['question'][1:]
                receipt=lib.lookup({'query':request});assert receipt['ok'],(scope,receipt)
                item={'id':scope+'/'+record['fact_id'],'scope':scope,'kind':'python','request':request,'answer':record['answer'],'fact_id':record['fact_id'],'source_sha256':record['source_sha256']}
                if split=='train':
                    messages=[{'role':'system','content':system(scope)},{'role':'user','content':request}];action=wire({'tool':'docs','args':{'query':request}})
                    train.extend([{**item,'stage':'docs','messages':messages,'response':action},{**item,'id':item['id']+'/answer','stage':'answer','messages':messages+[{'role':'assistant','content':action},{'role':'tool','content':observation_content(receipt)}],'response':wire({'tool':'final','args':{'answer':record['answer'],'confidence':'high','status':'complete'}})}])
                else:(dev if split=='dev'else final).append(item)
            for path in folder.iterdir():bindings[str(path.relative_to(H))]=sha(path)
    # Direct-answer control: the answer is explicitly supplied by the request.
    for split,count in [('train',32),('dev',2),('final',2)]:
        for index in range(count):
            value='label-'+str(rng.randrange(1000,9999));scope='r10-'+split+'-00';request='The request supplies the answer explicitly: '+value+'. Return only that label.'
            item={'id':split+'/direct/'+str(index),'scope':scope,'kind':'direct','request':request,'answer':value}
            if split=='train':train.append({**item,'stage':'direct','messages':[{'role':'system','content':system(scope)},{'role':'user','content':request}],'response':wire({'tool':'final','args':{'answer':value,'confidence':'high','status':'complete'}})})
            else:(dev if split=='dev'else final).append(item)
    coding=rows(W/'training-round08/rtx/anchor-pair/line/train.jsonl')+rows(W/'training-round08/rtx/anchor-pair/line/replay.jsonl')
    rng.shuffle(coding)
    coding=[{**r,'stage':'coding_replay','id':'r08-replay/'+r['id']}for r in coding[:192]]
    train.extend(coding)
    guards=rows(W/'repair-round09/consolidation/prepared-v2/guard.jsonl')
    anchor=rows(W/'training-round08/rtx/anchor-pair/line/dev.jsonl')
    heldout=sorted(rows(W/'training-round08/data/fit-v1/cases-dev.jsonl'),key=lambda r:r['source_identity'])[:8]
    controls=[]
    for name,source,tests in [('offset_three','def offset_three(x):\n    return x+3\n',['assert offset_three(2)==5','assert offset_three(-4)==-1']),
       ('list_pair','def list_pair(a,b):\n    return [a,b]\n',['assert list_pair(1,2)==[1,2]','assert list_pair(0,0)==[0,0]']),
       ('constant_slug',"def constant_slug():\n    return 'cedar'\n",["assert constant_slug()=='cedar'"]),
       ('digit_label','def digit_label(x):\n    return str(x%10)\n',["assert digit_label(27)=='7'","assert digit_label(0)=='0'"])]:
        from orrery.wasm_python_eval import WasmPythonJudge
        judge=WasmPythonJudge(REPO.parent/'eval/wasm/runtime');result=judge.check(source,tests);judge.close();assert result['passed']
        read_action={'tool':'read','args':{'path':'solution.py'}};test_action={'tool':'tests','args':{}}
        messages=[{'role':'system','content':TOOL_SYSTEM},{'role':'user','content':'Check solution.py. If it already satisfies all tests, preserve the source and return final complete.'},
          {'role':'assistant','content':wire(read_action)},{'role':'tool','content':observation_content({'tool':'read','ok':True,'status':'ok','returncode':0,'stdout':source,'stderr':'','changes':[],'truncated':False})},
          {'role':'assistant','content':wire(test_action)},{'role':'tool','content':observation_content({'tool':'tests','ok':True,'status':'passed','returncode':0,'stdout':'All visible tests passed.','stderr':'','changes':[],'truncated':False})}]
        controls.append({'id':name,'messages':messages,'path':'solution.py','source':source,'tests':tests})
    jsonl(data/'train.jsonl',train);jsonl(data/'dev.jsonl',dev);jsonl(data/'final.jsonl',final);jsonl(data/'facts.jsonl',allfacts);jsonl(data/'guards.jsonl',guards);jsonl(data/'anchor.jsonl',anchor);jsonl(data/'heldout-edits.jsonl',heldout);jsonl(data/'controls.jsonl',controls)
    write(data/'manifest.json',{'frozen':True,'train_rows':len(train),'counts_by_stage':dict(Counter(r['stage']for r in train)),'dev_cases':len(dev),'final_cases':len(final),
      'policy':POLICY,'policy_sha256':text_sha(POLICY),'source_bindings':bindings,'memory_core_sha256':sha(W/'repair-round09/knowledge/memory.py'),'retrieval_code_sha256':sha(W/'repair-round09/retrieval/query.py'),
      'baseline_adapter_sha256':sha(PARENT),'base_sha256':sha(BASE/'model.safetensors'),'files':{p.name:sha(p)for p in data.glob('*.jsonl')},
      'split':'Different project scopes, settings-field questions, Python expression families and values across train/dev/final; final unopened by trainer until candidate choice.',
      'provenance':'Synthetic benign project settings; Python facts independently executed in pinned WASI. Actual lookup receipts host-scheduled only in SFT; evaluated model actions genuinely generated.',
      'planned_candidates':[{'name':'A','steps':512,'lr':8e-5,'coding_probability':.30},{'name':'B','steps':1024,'lr':4e-5,'coding_probability':.40}],
      'selection':'Highest dev grounded correct count among candidates passing coding guard/control gates; then fewer absent false answers, then fewer direct unnecessary lookups, then earlier setting. Final never used for selection.'})
    print({'train':len(train),'dev':len(dev),'final':len(final),'manifest_sha256':sha(data/'manifest.json')},flush=True)


if __name__=='__main__':main()
