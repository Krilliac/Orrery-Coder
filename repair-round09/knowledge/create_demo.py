"""Create explicitly tagged benign project settings and actual Python-behavior notes."""
import argparse
import json
from pathlib import Path
from memory import HERE, packed

QUESTIONS = [
 ('workers','What is the configured worker count?',['worker_count']),
 ('batch','What is the configured batch size?',['batch_size']),
 ('suffix','What is the configured artifact suffix?',['artifact_suffix']),
 ('cache','What is the configured cache mode?',['cache_mode']),
]
PYTHON_FACTS = [
 {'id':'python_dict_get','question':"What does {'x': 0}.get('x', 9) return?",'value':0,'excerpt':'Python dict.get returns the present value,including zero,instead of the default.','probe_id':'dict_get'},
 {'id':'python_sorted','question':'What does sorted([3, 1, 2]) return?','value':[1,2,3],'excerpt':'Python sorted returns a new ascending list for these integers.','probe_id':'sorted'},
 {'id':'python_slice','question':"What does 'abc'[1:] return?",'value':'bc','excerpt':'A Python string slice from index1retains the suffix bc.','probe_id':'slice'},
]

def save(path,value):
    with path.open('x',encoding='utf-8') as stream:json.dump(value,stream,indent=2);stream.write('\n')

def create(root):
    root.mkdir(parents=True,exist_ok=False)
    prompts=[]
    for scope,values in (
        ('demo-alpha',{'worker_count':3,'batch_size':8,'artifact_suffix':'.alpha','cache_mode':'read-only'}),
        ('demo-beta',{'worker_count':5,'batch_size':16,'artifact_suffix':'.beta','cache_mode':'memory'})):
        directory=root/scope;directory.mkdir()
        save(directory/'settings.json',values)
        save(directory/'python-notes.json',{'provenance':'Hand-authored local notes;underlying Python behavior is checked by registered CPythonWASI probes. Not copied official documentation.','facts':PYTHON_FACTS})
        catalog={'schema':'orrery-local-knowledge-v1','scope':scope,'sources':[
            {'id':'project-settings','path':'settings.json','kind':'json_settings','trusted':True,'tag':'synthetic_project_settings','revision':'demo-v1',
                'facts':[{'id':key,'question':question,'pointer':pointer} for key,question,pointer in QUESTIONS]},
            {'id':'python-notes','path':'python-notes.json','kind':'fact_notes','trusted':True,'tag':'real_python_behavior_handwritten_notes','revision':'python-demo-v1','fact_ids':[f['id'] for f in PYTHON_FACTS]}],
            'probes':{'dict_get':{'kind':'wasi_expression','expression':"{'x':0}.get('x',9)"},'sorted':{'kind':'wasi_expression','expression':'sorted([3,1,2])'},'slice':{'kind':'wasi_expression','expression':"'abc'[1:]"}}}
        save(directory/'catalog.json',catalog)
        prompts.extend({'scope':scope,'question':question,'source_id':'project-settings','tag':'synthetic_project_settings'} for _,question,_ in QUESTIONS)
        prompts.extend({'scope':scope,'question':fact['question'],'source_id':'python-notes','tag':'real_python_behavior_handwritten_notes'} for fact in PYTHON_FACTS)
    save(root/'public-questions.json',prompts)
    return {'project_scopes':2,'facts_per_scope':7,'questions':len(prompts),'root':str(root)}

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--out',type=Path,default=HERE/'demo')
    print(json.dumps(create(parser.parse_args().out)))
