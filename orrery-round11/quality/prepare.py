"""Broad source-bound strict QA plus screened genuine executable Python repair SFT."""
from common import *
import ast
import difflib
import random
from collections import Counter

BANNED=('flatten','dedup','duplicate','interval','pairwise','pair-wise','consecutive','adjacent','run length','run-length','run_length','compress','chunk','rotate','rotation','last wins','last-wins','last occurrence')


def allowed(case):
    text=(case['request']+'\n'+case['source']+'\n'+case['reference']).casefold()
    return not any(word in text for word in BANNED)


def patch(source,reference):
    left=source.splitlines(True);right=reference.splitlines(True);changes=[x for x in difflib.SequenceMatcher(a=left,b=right,autojunk=False).get_opcodes()if x[0]!='equal']
    if not changes:return None
    a=min(x[1]for x in changes);b=max(x[2]for x in changes);c=min(x[3]for x in changes);d=max(x[4]for x in changes)
    while True:
        old=''.join(left[a:b]);new=''.join(right[c:d])
        if old and source.count(old)==1 and source.replace(old,new,1)==reference:return old,new
        if a>0 and c>0:a-=1;c-=1
        elif b<len(left)and d<len(right):b+=1;d+=1
        else:return None


def value(rng,index):
    mode=index%8
    if mode==0:return rng.randrange(-9999,99999)
    if mode==1:return rng.choice(['opal','wren','lunar','copper','ember','birch'])+'-'+str(rng.randrange(1,99999))
    if mode==2:return bool(rng.randrange(2))
    if mode==3:return [rng.randrange(-20,40)for _ in range(rng.randrange(1,6))]
    if mode==4:return ''.join(rng.choice('abcdefghjkmnpqrstuvwxyABCDEFGHJKMNPQRSTUVWXY23456789_-')for _ in range(rng.randrange(4,18)))
    if mode==5:return {'left':rng.randrange(30),'right':rng.randrange(30)}
    if mode==6:return rng.randrange(-400,400)/4
    return rng.choice(['yes','no','enabled','disabled','auto','strict','false','true'])


def main():
    from orrery.tool_protocol import TOOL_SYSTEM,wire,observation_content
    from orrery.wasm_python_eval import WasmPythonJudge
    from transformers import PreTrainedTokenizerFast
    from orrery.posttrain_code import configure_chat_tokenizer,encode_conversation
    token=configure_chat_tokenizer(PreTrainedTokenizerFast.from_pretrained(BASE,local_files_only=True),True)
    rng=random.Random(1110319);data=H/'data';data.mkdir(exist_ok=False);(H/'projects').mkdir(exist_ok=False)
    nouns='display render numeric stream batch vector matrix record segment payload sample buffer panel column branch channel stripe lattice cursor shard bucket frame cluster cell tensor index fragment packet page ribbon module canvas layer glyph signal'.split()
    attrs='width count limit stride label mode quota offset flag symbol marker scale depth span ceiling floor token size order step weight option policy seed'.split()
    old_questions={r['question']for r in rows(W/'orrery-round10/learning/data/facts.jsonl')}
    fields=sorted({a+' '+b for a in nouns for b in attrs if 'What is the configured '+a+' '+b+'?'not in old_questions},key=lambda x:text_sha('r11-independent-field-family'+x))
    train_fields=fields[:256];dev_fields=fields[256:280]
    write(data/'FIELD-METADATA.json',{'train':train_fields,'selection_dev':dev_fields,'no_evaluation_values':True})
    train=[];dev=[];bindings={};facts=[];statistics=Counter()
    def add_training(item,scope,request,receipt,answer,positive):
        messages=[{'role':'system','content':system(scope)},{'role':'user','content':request}];good=wire({'tool':'docs','args':{'query':request}})
        final=wire({'tool':'final','args':{'answer':answer,'confidence':'high'if positive else'low','status':'complete'if positive else'blocked'}})
        train.extend([{**item,'stage':'docs','messages':messages,'response':good},
          {**item,'id':item['id']+'/answer','stage':'answer'if positive else'abstain','messages':messages+[{'role':'assistant','content':good},{'role':'tool','content':observation_content(receipt)}],'response':final}])
        return messages,good,final
    for split,projects in [('train',32),('dev',2)]:
        for project in range(projects):
            scope=f'r11-{split}-{project:02d}';folder=H/'projects'/scope;folder.mkdir();chosen=rng.sample(train_fields,12)if split=='train'else dev_fields[project*6:project*6+6]
            settings={};descriptions=[]
            for index,name in enumerate(chosen):
                key=name.replace(' ','_');settings[key]=value(rng,project*12+index);descriptions.append({'id':key,'question':'What is the configured '+name+'?','pointer':[key]})
            write(folder/'settings.json',settings);write(folder/'catalog.json',{'schema':'orrery-local-knowledge-v1','scope':scope,'sources':[{'id':'settings','path':'settings.json','kind':'json_settings','trusted':True,'revision':'round11-v1','tag':'synthetic_benign_settings','facts':descriptions}],'probes':{}})
            with memory().PersistentReferenceLibrary(H/'runtime-memory'/(scope+'.sqlite'),folder/'catalog.json',scope)as lib:lib.export(folder/'verified.jsonl')
            records=rows(folder/'verified.jsonl');assert len(records)==len(chosen);facts.extend(records)
            with FactLibrary(scope)as lib:
                for index,record in enumerate(records):
                    name=record['question'].removeprefix('What is the configured ').rstrip('?')
                    requests=[record['question'],'Please find the '+name+' in the current documentation.']if split=='train'else['Please check the current '+name+'.']
                    for variant,request in enumerate(requests):
                        receipt=lib.lookup({'query':request});assert receipt['ok'],(scope,request,receipt)
                        item={'id':scope+'/'+record['fact_id']+'/'+str(variant),'scope':scope,'kind':'project','request':request,'answer':record['answer'],'fact_id':record['fact_id'],'source_sha256':record['source_sha256']}
                        if split=='train':
                            messages,good,final=add_training(item,scope,request,receipt,record['answer'],True)
                            # Actual strict rejected args from unrelated training
                            # facts teach retrying the same query without metadata.
                            if variant==0:
                                bad={'tool':'docs','args':{'query':request,'confidence':rng.choice(['low','medium','high']),'status':'complete'}}
                                rejected=lib.lookup(bad['args']);assert not rejected['ok']and rejected['status']=='rejected'
                                recovery=messages+[{'role':'assistant','content':wire(bad)},{'role':'tool','content':observation_content(rejected)}]
                                train.extend([{**item,'id':item['id']+'/schema-retry','stage':'docs','messages':recovery,'response':good},
                                  {**item,'id':item['id']+'/recovered-answer','stage':'answer','messages':recovery+[{'role':'assistant','content':good},{'role':'tool','content':observation_content(receipt)}],'response':final}])
                        else:dev.append(item)
                absent_fields=rng.sample([name for name in train_fields+dev_fields if name not in chosen],4 if split=='train'else 2)
                for index,name in enumerate(absent_fields):
                    request='What is the configured '+name+'?';receipt=lib.lookup({'query':request});assert not receipt['ok']
                    item={'id':scope+'/absent/'+str(index),'scope':scope,'kind':'absent','request':request,'answer':'unknown'}
                    if split=='train':add_training(item,scope,request,receipt,'unknown',False)
                    else:dev.append(item)
            for path in folder.iterdir():bindings[str(path.relative_to(H))]=sha(path)
    # Varied explicit answers have unrelated prefixes, lengths and JSON types.
    for split,count in [('train',192),('dev',4)]:
        for index in range(count):
            answer=memory().short_answer(value(rng,index));scope='r11-'+split+'-00'
            templates=['The request explicitly supplies the answer: '+answer+'. Return only that value.',
              'Provided answer (verbatim):\n'+answer+'\nReturn only the provided answer.',
              'The request supplies the answer explicitly: '+answer+'. Return only that label.']
            request=templates[index%3];item={'id':split+'/direct/'+str(index),'scope':scope,'kind':'direct','request':request,'answer':answer}
            if split=='train':train.append({**item,'stage':'direct','messages':[{'role':'system','content':system(scope)},{'role':'user','content':request}],'response':wire({'tool':'final','args':{'answer':answer,'confidence':'high','status':'complete'}})})
            else:dev.append(item)
    expressions=[]
    for n in range(4,12):
        expressions.extend([(f'bool([{n}])',True),(f'bool([])',False),(f"str({n}).zfill(4)",str(n).zfill(4)),(f"'-'.join(['p{n}','q{n}'])",f'p{n}-q{n}')])
    expressions=[(expr,val)for expr,val in {expr:(expr,val)for expr,val in expressions}.values()]
    for split,pairs in [('train',expressions),('dev',[('round(4.25,1)',4.2),('list(divmod(23,5))',[4,3])])]:
        for index,(expression,result)in enumerate(pairs):
            scope=f'r11-{split}-python-{index:02d}';folder=H/'projects'/scope;folder.mkdir();identifier='expression'
            write(folder/'notes.json',{'facts':[{'id':identifier,'question':'What does '+expression+' return?','value':result,'excerpt':'Ordinary Python API behavior verified in pinned WASI.','probe_id':identifier}]})
            write(folder/'catalog.json',{'schema':'orrery-local-knowledge-v1','scope':scope,'sources':[{'id':'python','path':'notes.json','kind':'fact_notes','trusted':True,'revision':'round11-v1','tag':'WASI_verified_python','fact_ids':[identifier]}],'probes':{identifier:{'kind':'wasi_expression','expression':expression}}})
            with memory().PersistentReferenceLibrary(H/'runtime-memory'/(scope+'.sqlite'),folder/'catalog.json',scope)as lib:lib.export(folder/'verified.jsonl')
            record=rows(folder/'verified.jsonl')[0];facts.append(record)
            with FactLibrary(scope)as lib:
                request=record['question'];receipt=lib.lookup({'query':request});assert receipt['ok']
                item={'id':scope+'/'+record['fact_id'],'scope':scope,'kind':'python','request':request,'answer':record['answer'],'fact_id':record['fact_id'],'source_sha256':record['source_sha256']}
                if split=='train':add_training(item,scope,request,receipt,record['answer'],True)
                else:dev.append(item)
            for path in folder.iterdir():bindings[str(path.relative_to(H))]=sha(path)
    # Approved public code corpus, not guard patches or authored-final examples.
    original_train=rows(W/'repair-round09/data/v1/train.jsonl')+rows(W/'repair-round09/data/v2/train.jsonl')
    original_dev=rows(W/'repair-round09/data/v1/dev.jsonl')
    judge=WasmPythonJudge(REPO.parent/'eval/wasm/runtime',seconds=1,fuel=3_000_000_000,memory_mib=192,output_bytes=1400)
    selected_dev=sorted([r for r in original_dev if allowed(r)and r['kind']=='repair'],key=lambda r:text_sha('r11-selection-function'+r['family']))[:12]
    selected_dev+=sorted([r for r in original_dev if allowed(r)and r['kind']!='repair'],key=lambda r:r['id'])[:4]
    accepted=[];code_train=[]
    try:
        for case in original_train:
            if not allowed(case):statistics['excluded_domain']+=1;continue
            repair=case['kind']=='repair';literal=patch(case['source'],case['reference'])if repair else None
            if repair and literal is None:statistics['ambiguous_literal']+=1;continue
            action={'tool':'edit','args':{'path':case['path'],'old':literal[0],'new':literal[1]}}if repair else{'tool':'final','args':{'answer':'Already correct.','confidence':'high','status':'complete'}}
            observed=judge.check(case['source'],case['tests']);reference=judge.check(case['reference'],case['tests']+case['extra_tests'])
            if not reference['passed']or repair and observed['passed']or not repair and not observed['passed']:statistics['failed_verification']+=1;continue
            request=case['request'];read_action={'tool':'read','args':{'path':case['path']}};test_action={'tool':'tests','args':{}}
            messages=[{'role':'system','content':TOOL_SYSTEM},{'role':'user','content':request},
              {'role':'assistant','content':wire(read_action)},{'role':'tool','content':observation_content({'tool':'read','ok':True,'status':'ok','returncode':0,'stdout':case['source'],'stderr':'','changes':[],'truncated':False})},
              {'role':'assistant','content':wire(test_action)},{'role':'tool','content':observation_content({'tool':'tests','ok':observed['passed'],'status':'passed'if observed['passed']else'failed','returncode':0 if observed['passed']else 1,'stdout':observed.get('output','')or observed.get('detail',''),'stderr':'','changes':[],'truncated':False})}]
            response=wire(action);encoded=encode_conversation(token,messages,response,2048,tool_mode=True)
            if encoded is None or encoded['target_tokens']>224:statistics['too_long']+=1;continue
            code_train.append({'id':case['id'],'family':case['family'],'source_identity':case['source_identity'],'stage':'code'if repair else'working','messages':messages,'response':response,'source_provenance':case['source_provenance'],'fault_kind':case['fault_kind']})
            accepted.append(case);statistics[case['fault_kind']]+=1
    finally:judge.close()
    train.extend(code_train)
    jsonl(data/'train.jsonl',train);jsonl(data/'qa-dev.jsonl',dev);jsonl(data/'code-dev.jsonl',selected_dev);jsonl(data/'code-train-cases.jsonl',accepted);jsonl(data/'facts.jsonl',facts)
    assert not {r['family']for r in accepted}&{r['family']for r in selected_dev}
    write(data/'manifest.json',{'sealed':True,'source_bindings':bindings,'train_rows':len(train),'stages':dict(Counter(r['stage']for r in train)),'genuine_source_functions':len({r['source_identity']for r in accepted}),'code_statistics':dict(statistics),
      'qa_dev_cases':len(dev),'code_dev_cases':len(selected_dev),'train_exclusions':BANNED,'policy_sha256':text_sha(POLICY),'base_sha256':BASE_SHA,'R08_sha256':PARENT_SHA,'R10B_sha256':QA_PARENT_SHA,
      'files':{p.name:sha(p)for p in data.glob('*.jsonl')},'no_guard_or_final_training':True,'final_kit_not_opened':True,'memory_core_sha256':sha(W/'repair-round09/knowledge/memory.py'),'retrieval_sha256':sha(W/'repair-round09/retrieval/query.py'),
      'planned':[{'name':'A','initial':'R10B','steps':2048,'lr':2e-5,'coding_probability':.50},{'name':'B','initial':'R08','steps':2048,'lr':2e-5,'coding_probability':.85},{'name':'C','kind':'effective-matrix A+0.5*(B-R08), best rank8 QR/SVD','training_steps':0}],
      'selection':'Only own frozen newQA/provider-dev. Maximize min(QAgrounded/14,codingpass/repaircount) among workingpreservation nonregression; then totalQA+code+abstentions+direct, then earlier candidate. Prior regression and kit final only after choice.'})
    print({'train_rows':len(train),'stages':dict(Counter(r['stage']for r in train)),'genuine_functions':len({r['source_identity']for r in accepted}),'qa_dev':len(dev),'code_dev':len(selected_dev),'manifest_sha256':sha(data/'manifest.json')},flush=True)


if __name__=='__main__':main()
