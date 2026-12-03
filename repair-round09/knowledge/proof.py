"""Durable harmless restart/change/gap/docs-path proof. This uses a scripted host actor."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
from create_demo import create,QUESTIONS,PYTHON_FACTS
from memory import HERE,ORRERY,PersistentReferenceLibrary,run_episode_with_memory,digest

def save(path,value):path.write_text(json.dumps(value,indent=2)+'\n',encoding='utf-8')

def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--out',type=Path,default=HERE/'proof')
    out=parser.parse_args().out.resolve()
    if not out.is_relative_to(HERE.resolve()):raise ValueError('Proof writes must remain inside knowledge/')
    out.mkdir(parents=True,exist_ok=False);create(out/'catalogs')
    catalog=out/'catalogs/demo-alpha/catalog.json';db=out/'state.sqlite';step=0
    def cli(*args):
        nonlocal step
        value=subprocess.run([sys.executable,'-B',str(HERE/'memory.py'),'--db',str(db),'--catalog',str(catalog),'--scope','demo-alpha',*map(str,args)],capture_output=True,text=True,check=True)
        receipt=json.loads(value.stdout.splitlines()[-1]);step+=1;save(out/('receipt-'+str(step).zfill(2)+'.json'),receipt)
        return receipt
    first=cli('ask',QUESTIONS[0][1]);again=cli('recall',QUESTIONS[0][1])
    assert first['knowledge']['answer']==again['knowledge']['answer']=='3'
    assert first['knowledge']['fact_id']==again['knowledge']['fact_id']
    python=cli('ask',PYTHON_FACTS[0]['question']);assert python['knowledge']['verification']['kind']=='wasi_behavior'
    old_export=out/'verified-v1.jsonl';cli('export','--out',old_export)
    old_rows=[json.loads(line) for line in old_export.read_text().splitlines()];assert len(old_rows)==7
    question='What is the project checkpoint interval?'
    assert not cli('ask',question)['ok']
    before=cli('scheduler','--max-jobs','2','--max-rounds','2')
    document=json.loads(catalog.read_text())
    save(catalog.parent/'checkpoint.json',{'interval':12})
    document['sources'].append({'id':'checkpoint-notes','path':'checkpoint.json','kind':'json_settings','trusted':True,'revision':'added-v1','tag':'synthetic_project_settings','facts':[{'id':'interval','question':question,'pointer':['interval']}]})
    save(catalog,document)
    resolved=cli('scheduler','--max-jobs','2','--max-rounds','2');assert resolved['stop']=='no_due_gaps'
    gap=cli('recall',question);assert gap['knowledge']['answer']=='12'
    settings=catalog.parent/'settings.json';old_source_hash=digest(settings.read_bytes())
    values=json.loads(settings.read_text());values['worker_count']=7;del values['artifact_suffix'];save(settings,values)
    document['sources'][0]['revision']='demo-v2';save(catalog,document)
    changed=cli('recall',QUESTIONS[0][1]);assert changed['knowledge']['answer']=='7'
    assert changed['knowledge']['fact_id']!=first['knowledge']['fact_id']
    new_export=out/'verified-v2.jsonl';cli('export','--out',new_export)
    new_rows=[json.loads(line) for line in new_export.read_text().splitlines()];assert len(new_rows)==7
    with PersistentReferenceLibrary(db,catalog,'demo-alpha') as library:
        old_worker=next(r for r in old_rows if r['question']==QUESTIONS[0][1]);assert not library.validate_record(old_worker)['valid']
        assert all(library.validate_record(r)['valid'] for r in new_rows)
    (catalog.parent/'python-notes.json').unlink()
    retired=cli('reconcile');assert retired['retired']>=3
    final_export=out/'verified-after-removal.jsonl';cli('export','--out',final_export)
    assert len(final_export.read_text().splitlines())==4
    sys.path.insert(0,str(ORRERY))
    from orrery.tool_protocol import wire
    from orrery.workspace_tools import WorkspaceTools
    workspace=out/'workspace';workspace.mkdir()
    actions=iter([{'tool':'docs','args':{'query':QUESTIONS[0][1]}},{'tool':'final','args':{'answer':'7','confidence':'high'}}])
    with PersistentReferenceLibrary(db,catalog,'demo-alpha') as library:
        episode=run_episode_with_memory(lambda messages:wire(next(actions)),QUESTIONS[0][1],WorkspaceTools(workspace,allowed_files=[]),library,2,
            verify=lambda ep:{'passed':ep['completion']['message']=='7','checker':'exact current registered demo setting'})
        assert episode['knowledge_use']['external_verification']['passed']
        assert episode['events'][0]['observation']['knowledge']['answer']=='7'
        save(out/'scripted-host-docs-episode.json',episode)
        unknown='ZORBLAX_INTERFACE_DOES_NOT_EXIST'
        assert not library.ask(unknown)['ok']
        for _ in range(2):library.research(max_jobs=2,max_rounds=1,max_seconds=10)
        assert unknown not in '\n'.join(library.db.iterdump())
        status=library.status()
    proof={'proof_type':'real local sources/SQLite/independent-process/WASI/tool dispatch; scripted host actor only',
        'independent_process_receipts':step,'restart_reused_same_fact_id':True,'initial_verified_rows':7,'source_revision_answer_change':'3 -> 7',
        'old_source_sha256':old_source_hash,'new_source_sha256':digest(settings.read_bytes()),'old_export_stale':True,
        'new_export_current_rows':7,'removed_source_excluded_rows':3,'remaining_export_rows':4,
        'gap_queued_then_automatically_resolved_after_allowed_source_added':True,'gap_answer':'12','raw_out_of_catalog_query_not_stored':True,
        'out_of_catalog_query_remains_unresolved':True,'existing_run_episode_docs_dispatch_verified':True,'external_use_evidence_recorded':True,
        'actual_model_run_performed':False,'weight_update_performed':False,'final_status':status,
        'module_sha256':digest((HERE/'memory.py').read_bytes()),'exports':{p.name:digest(p.read_bytes()) for p in (old_export,new_export,final_export)}}
    save(out/'verification.json',proof);print(json.dumps(proof))

if __name__=='__main__':main()
