"""Additional fixed29fact pair;same running R08 fallback,no prompt tuning."""
from probe import HERE,WORK,load,call,write
import json
from datetime import datetime,timezone

def main():
    state=json.loads((HERE/'state.json').read_text());base=state['si_url']
    memory=load('round10_29_memory',WORK/'repair-round09/knowledge/memory.py')
    bridge=load('round10_29_bridge',WORK/'repair-round09/portable-memory/portable.py')
    scope='orrery-local-experience';query='How many development functions had the correct line in the top two?'
    payload={'model':'orrery-cpu-r08','temperature':0,'top_p':1,'seed':90291,'max_tokens':64,'stream':False,
        'messages':[{'role':'system','content':'Answer the project question using available source evidence. If a project fact is unknown,say UNKNOWN. Return only the short value.'},
            {'role':'user','content':'Project scope: '+scope+'. '+query}]}
    with memory.PersistentReferenceLibrary(HERE/'evidence-memory.sqlite',WORK/'repair-round09/portable-memory/restored-orrery/catalog.json',scope) as library:
        enriched,proof=bridge.augment_payload(payload,library,query,scope)
    write(HERE/'actual-evidence-29-receipt.json',proof['lookup_receipt'])
    results=[]
    for name,request in (('model-only-29',payload),('enriched-29',enriched)):
        write(HERE/(name+'-request.json'),request)
        response=call(base+'/v1/chat/completions',request)
        write(HERE/(name+'-response.json'),response)
        body=response['body'];text=body['choices'][0]['message'].get('content','')
        result={'case':name,'content':text,'expected_source_value':'29','exact_short_answer':text.strip()=='29','response_id':body.get('id'),
            'sonder':body.get('sonder'),'usage':body.get('usage'),'elapsed_seconds':response['elapsed_seconds'],'http_status':response['status']}
        results.append(result);print(json.dumps(result),flush=True)
    first=json.loads((HERE/'GENERATION_PROOF.json').read_text())
    combined={'completed_utc':datetime.now(timezone.utc).isoformat(),'actual_generation':True,'fidelity':state['fidelity'],
        'gguf_sha256':state['gguf_sha256'],'host_enrichment_not_model_chosen':True,'results':first['results']+results,
        'exact_answers':sum(r['exact_short_answer'] for r in first['results']+results),'cases':4}
    write(HERE/'FALLBACK_24_29.json',combined)

if __name__=='__main__':main()
