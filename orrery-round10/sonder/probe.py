"""Actual localhost SI generation,model-only versus explicit scoped source evidence."""
from datetime import datetime,timezone
import importlib.util
import json
from pathlib import Path
import sys
import time
import urllib.request

sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parent
WORK=HERE.parents[1]

def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module
def write(path,value):
    with Path(path).open('x',encoding='utf-8') as stream:json.dump(value,stream,indent=2,ensure_ascii=False);stream.write('\n')
def call(url,payload=None,timeout=90):
    body=json.dumps(payload).encode() if payload is not None else None
    request=urllib.request.Request(url,data=body,headers={'Content-Type':'application/json'} if body else {},method='POST' if body else 'GET')
    opener=urllib.request.build_opener(urllib.request.ProxyHandler({}))
    started=time.monotonic()
    with opener.open(request,timeout=timeout) as response:
        raw=response.read(2*1024*1024+1)
        if len(raw)>2*1024*1024:raise ValueError('Response exceeds2MiB')
        return {'status':response.status,'elapsed_seconds':time.monotonic()-started,'headers':dict(response.headers),'body':json.loads(raw)}

def main():
    state=json.loads((HERE/'state.json').read_text());base=state['si_url']
    if state['status']!='ready':raise ValueError('Isolated test instance not ready')
    scope='orrery-local-experience'
    catalog=WORK/'repair-round09/portable-memory/restored-orrery/catalog.json'
    memory=load('round10_supported_memory',WORK/'repair-round09/knowledge/memory.py')
    bridge=load('round10_portable_bridge',WORK/'repair-round09/portable-memory/portable.py')
    query='How many development functions had the correct line ranked first?'
    payload={'model':'orrery-cpu-r08','temperature':0,'top_p':1,'seed':90291,'max_tokens':64,'stream':False,
        'messages':[{'role':'system','content':'Answer the project question using available source evidence. If a project fact is unknown,say UNKNOWN. Return only the short value.'},
            {'role':'user','content':'Project scope: '+scope+'. '+query}]}
    with memory.PersistentReferenceLibrary(HERE/'evidence-memory.sqlite',catalog,scope) as library:
        enriched,proof=bridge.augment_payload(payload,library,query,scope)
    write(HERE/'actual-evidence-receipt.json',proof['lookup_receipt'])
    write(HERE/'model-only-request.json',payload);write(HERE/'enriched-request.json',enriched)
    inventory={path:call(base+path,timeout=5) for path in ('/v1/sonder/health','/v1/models','/v1/sonder/identity')}
    write(HERE/'live-inventory.json',inventory)
    results=[]
    for name,request in (('model-only',payload),('enriched',enriched)):
        response=call(base+'/v1/chat/completions',request)
        write(HERE/(name+'-response.json'),response)
        message=response['body']['choices'][0]['message']
        answer=message.get('content','')
        expected=proof['lookup_receipt']['knowledge']['answer']
        results.append({'case':name,'actual_http_status':response['status'],'content':answer,'expected_source_value':expected,
            'exact_short_answer':answer.strip()==expected,'response_id':response['body'].get('id'),'served_model':response['body'].get('model'),
            'sonder':response['body'].get('sonder'),'usage':response['body'].get('usage'),'elapsed_seconds':response['elapsed_seconds']})
        print(json.dumps(results[-1]),flush=True)
    summary={'completed_utc':datetime.now(timezone.utc).isoformat(),'actual_generation':True,'cpu_only_launch':True,'model_weights':state['gguf_sha256'],
        'fidelity':state['fidelity'],'temperature':0,'seed':90291,'probability_fidelity_claim':False,
        'evidence_scope':scope,'evidence_fact_id':proof['fact_id'],'source_receipt_id':proof['lookup_receipt']['knowledge']['evidence_digest'],
        'evidence_host_supplied_not_model_chosen':True,'results':results,'production_changed':False}
    write(HERE/'GENERATION_PROOF.json',summary)
    print(json.dumps({'complete':True,'actual_generation':True,'url':base,'results':[{k:r[k] for k in ('case','exact_short_answer','elapsed_seconds')} for r in results]}),flush=True)

if __name__=='__main__':main()
