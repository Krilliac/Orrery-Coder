"""Explicit five-pointer projection of approved actual Orrery experiment observations."""
from datetime import datetime,timezone
import json
from pathlib import Path
import re
from portable import HERE,read,write,sha,snapshot,restore,api

APPROVED={'strict_hits','two_hits','locator_head','repair_lesson','case_id'}

def main():
    original=HERE.parent/'project-memory'
    catalog_path=original/'catalog.json';source_path=original/'observations.json'
    original_catalog_hash=sha(catalog_path);original_source_hash=sha(source_path)
    catalog=read(catalog_path);document=read(source_path)
    sources=catalog['sources']
    if len(sources)!=1 or sources[0]['path']!='observations.json' or sources[0]['kind']!='json_settings' or sources[0].get('trusted') is not True:raise ValueError('Unexpected approved project registry')
    descriptors=sources[0]['facts']
    if {f['id'] for f in descriptors}!=APPROVED or len(descriptors)!=5:raise ValueError('Only the five approved fact pointers are allowed')
    selected={}
    for fact in descriptors:
        pointer=fact['pointer']
        if len(pointer)!=1 or not isinstance(pointer[0],str):raise ValueError('Explicit approved flat pointers required')
        selected[pointer[0]]=document[pointer[0]]
    if selected['strict_hits']!=24:raise ValueError('Current requested observation differs;owner refresh required')
    def fingerprints(value,prefix=()):
        if isinstance(value,dict):
            for key,child in value.items():yield from fingerprints(child,prefix+(key,))
        elif isinstance(value,str) and re.fullmatch(r'[0-9a-f]{64}',value) and any('sha' in str(p).lower() or 'hash' in str(p).lower() for p in prefix):
            yield '.'.join(map(str,prefix)),value
    lineage={'scope':catalog['scope'],'snapshot_utc':datetime.now(timezone.utc).isoformat(),
        'original_catalog':'repair-round09/project-memory/catalog.json','original_catalog_sha256':original_catalog_hash,
        'original_observations':'repair-round09/project-memory/observations.json','original_observations_sha256':original_source_hash,
        'approved_question_pointers':{f['id']:f['pointer'] for f in descriptors},'original_receipt_source_fingerprints':dict(fingerprints(document)),
        'claim':'Bounded current source observation snapshot,not automatic knowledge learned into model weights. No unselected values copied.'}
    projection=HERE/'project-selected-source';projection.mkdir(exist_ok=False)
    write(projection/'observations-selected.json',selected)
    projected={**catalog,'sources':[{**sources[0],'path':'observations-selected.json','tag':'actual_project_selected_receipts_snapshot',
        'revision':'observations-sha256:'+original_source_hash}]}
    write(projection/'catalog.json',projected)
    write(HERE/'project-projection-provenance.json',lineage)
    if sha(catalog_path)!=original_catalog_hash or sha(source_path)!=original_source_hash:raise ValueError('Original source changed during projection')
    bundle=snapshot(projection/'catalog.json',catalog['scope'],HERE/'bundle-orrery')
    result=restore(HERE/'bundle-orrery',catalog['scope'],HERE/'restored-orrery')
    module=api()
    with module.PersistentReferenceLibrary(HERE/'restored-orrery/state.sqlite',HERE/'restored-orrery/catalog.json',catalog['scope']) as library:
        hits=library.lookup({'query':next(f['question'] for f in descriptors if f['id']=='strict_hits')})
        lesson=library.lookup({'query':next(f['question'] for f in descriptors if f['id']=='repair_lesson')})
        if hits['knowledge']['answer']!='24' or json.loads(lesson['knowledge']['answer'])!=selected['repair_lesson']:raise ValueError('Actual project lookups differ after restoration')
    proof={**result,'strict_hits_answer':'24','literal_repair_example':selected['repair_lesson'],'project_fact_rows':5,
        'source_scope':catalog['scope'],'bounded_snapshot_not_weight_learning':True,
        'original_sources_unchanged':sha(catalog_path)==original_catalog_hash and sha(source_path)==original_source_hash,
        'projection_provenance_sha256':sha(HERE/'project-projection-provenance.json'),
        'bundle_manifest_sha256':sha(HERE/'bundle-orrery/manifest.json')}
    write(HERE/'orrery-roundtrip-verification.json',proof)
    print(json.dumps(proof))

if __name__=='__main__':main()
