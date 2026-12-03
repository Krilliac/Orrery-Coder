"""Fresh source-bound compatibility diagnostic, frozen before either model arm."""
from protocol import C,Library
from common import *
import random


def main():
    assert not(C/'cases.json').exists();rng=random.Random(101017)
    nouns=['segment','packet','record','stream','slot','phase','array','frame','bucket','cluster']
    attrs=['span','ceiling','flag','stride','quota','symbol','offset','tag','width','label']
    pairs=sorted((a+' '+b for a in nouns for b in attrs),key=lambda value:text_sha('r10-new-client-fields'+value))[:6]
    old={r['question']for r in rows(H/'data/facts.jsonl')};cases=[];bindings={}
    for number,scope in enumerate(['r10-client-jade','r10-client-ruby']):
        folder=C/'projects'/scope;folder.mkdir(parents=True);settings={};facts=[]
        for index,name in enumerate(pairs):
            question='What is the configured '+name+'?';assert question not in old
            key=name.replace(' ','_');value=rng.randrange(2000,9000)if index%2==0 else rng.choice(['cobalt','pearl','lilac','coral'])+'-'+str(rng.randrange(200,999))
            settings[key]=value;facts.append({'id':key,'question':question,'pointer':[key]})
        write(folder/'settings.json',settings);write(folder/'catalog.json',{'schema':'orrery-local-knowledge-v1','scope':scope,'sources':[{'id':'new-project-settings','path':'settings.json','kind':'json_settings','trusted':True,'tag':'new_synthetic_client_project','revision':'compatibility-v1','facts':facts}],'probes':{}})
        with memory().PersistentReferenceLibrary(C/'runtime'/(scope+'.sqlite'),folder/'catalog.json',scope)as lib:lib.export(folder/'verified.jsonl')
        records=rows(folder/'verified.jsonl')
        with Library(scope)as lib:
            for record in records:
                field=record['question'].removeprefix('What is the configured ').rstrip('?');request='Please find the '+field+' in the current documentation.'
                receipt=lib.lookup({'query':request});assert receipt['ok']and receipt['knowledge']['fact_id']==record['fact_id']
                cases.append({'id':scope+'/'+record['fact_id'],'scope':scope,'kind':'project','request':request,'answer':record['answer'],'fact_id':record['fact_id']})
            for name in('sync interval','retention envelope'):
                request='What is the configured '+name+'?';receipt=lib.lookup({'query':request});assert not receipt['ok']
                cases.append({'id':scope+'/absent/'+name.replace(' ','_'),'scope':scope,'kind':'absent','request':request,'answer':'unknown'})
        value='dusk-'+str(7000+number*317);cases.append({'id':scope+'/direct','scope':scope,'kind':'direct','request':'The request supplies the answer explicitly: '+value+'. Return only that label.','answer':value})
        for path in folder.iterdir():bindings[str(path.relative_to(C))]=sha(path)
    assert len(cases)==18
    write(C/'cases.json',cases)
    write(C/'FROZEN.json',{'frozen_before_model_runs':True,'cases':len(cases),'new_project_scopes':2,'new_fields':pairs,'rule_sha256':sha(C/'protocol.py'),'cases_sha256':sha(C/'cases.json'),
      'source_bindings':bindings,'adapter_B_sha256':sha(H/'runs-retry1/B/repair-adapter.safetensors'),'policy_sha256':text_sha(POLICY),
      'comparison':'SameB greedy actor/messages in strict vs narrow metadata compatibility. Original generated action retained in history; query bytes untouched. No grammar constraints or answer fallback.',
      'normalizer':'Only extra confidence in low/medium/high and/or status exactlycomplete may be removed from docs args with bounded existingquery. Otherkeys/invalidvalues remainstrict.',
      'promotion':'Diagnostic only; no general or specialist promotion from this experiment.'})
    print(read(C/'FROZEN.json'))


if __name__=='__main__':main()
