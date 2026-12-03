"""Explicit opt-in evaluation receipts from the active corrected SI instance."""
import argparse
import json
from pathlib import Path
from datetime import datetime,timezone
from probe import HERE,WORK,load,call,write

def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--state-dir',type=Path,required=True);parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args();args.out.mkdir(parents=True,exist_ok=False)
    pointer=json.loads((args.state_dir/'current.json').read_text());run_dir=Path(pointer['run_dir']);state=json.loads((run_dir/'state.json').read_text())
    if state['status']!='ready':raise ValueError('Corrected instance is not ready')
    memory=load('corrected_memory',WORK/'repair-round09/knowledge/memory.py');bridge=load('corrected_bridge',WORK/'repair-round09/portable-memory/portable.py')
    results=[];scope='orrery-local-experience'
    for expected,query in (('24','How many development functions had the correct line ranked first?'),('29','How many development functions had the correct line in the top two?')):
        payload={'model':state['alias'],'temperature':0,'top_p':1,'seed':90291,'max_tokens':64,'stream':False,
            'messages':[{'role':'system','content':'Answer the project question using available source evidence. If a project fact is unknown,say UNKNOWN. Return only the short value.'},
                {'role':'user','content':'Project scope: '+scope+'. '+query}]}
        with memory.PersistentReferenceLibrary(args.out/'evidence.sqlite',WORK/'repair-round09/portable-memory/restored-orrery/catalog.json',scope) as library:
            enriched,receipt=bridge.augment_payload(payload,library,query,scope)
        write(args.out/('evidence-'+expected+'.json'),receipt['lookup_receipt'])
        for mode,body in (('model-only',payload),('enriched',enriched)):
            name=mode+'-'+expected;write(args.out/(name+'-request.json'),body)
            response=call(state['si_url']+'/v1/chat/completions',body);write(args.out/(name+'-response.json'),response)
            document=response['body'];text=document['choices'][0]['message'].get('content','')
            result={'case':name,'expected':expected,'actual_content':text,'exact_short_answer':text.strip()==expected,'elapsed_seconds':response['elapsed_seconds'],
                'http_status':response['status'],'response_id':document.get('id'),'sonder':document.get('sonder'),'usage':document.get('usage')}
            results.append(result);print(json.dumps(result),flush=True)
    contract=call(state['upstream_url']+'/props')['body']['orrery'];write(args.out/'upstream-contract.json',contract)
    if (run_dir/'actual-upstream-responses.jsonl').exists() and not state['capture_chat_receipts']:raise AssertionError('Default server persisted chat responses unexpectedly')
    summary={'completed_utc':datetime.now(timezone.utc).isoformat(),'actual_SI_generation':True,'model_alias':state['alias'],'gguf_sha256':state['gguf_sha256'],
        'softcap_restored':30,'remaining_fidelity':'F16 numeric approximation','results':results,'correct':sum(r['exact_short_answer'] for r in results),
        'cases':4,'server_receipt_capture_default_off_verified':not state['capture_chat_receipts'],'client_receipts_opt_in':True,'source_evidence_host_supplied':True}
    write(args.out/'GENERATION_PROOF.json',summary)

if __name__=='__main__':main()
