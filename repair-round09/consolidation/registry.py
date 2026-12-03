"""Atomic project-local candidate admission; stale provenance always falls back."""
import argparse
from datetime import datetime,timezone
from pathlib import Path
from common import H,W,read,write,sha,validate_bundle

BASE=W/'repair-round06/base-release/model.safetensors'
PARENT=W/'repair-round06/trained/repair-adapter.safetensors'
REGISTRY=H/'registry.json'


def decision(run,bundle,independent):
    result=read(run/'RESULT.json');proof=read(independent)
    freshness=validate_bundle(bundle)
    bound=proof.get('result_sha256')==sha(run/'RESULT.json')
    for name in ('before-episodes.json','after-episodes.json','before-guard.json','after-guard.json'):
        bound=bound and proof.get('artifacts',{}).get(name)==sha(run/name)
    candidate=run/'memory-adapter.safetensors'
    weights_valid=sha(BASE)==result['parent_weights_sha256']and sha(PARENT)==result['starting_adapter_sha256']and sha(candidate)==result['candidate_adapter_sha256']
    approved=bool(result['complete']and result['guard_pass']and result['preliminary_improvement']and freshness['valid']and weights_valid and bound
                  and proof.get('independently_scored')is True and proof.get('improved')is True and proof.get('guard_pass')is True)
    previous=read(REGISTRY)if REGISTRY.is_file()else None
    record={'schema':'orrery-project-consolidation-registry-v1','updated':datetime.now(timezone.utc).isoformat(),
            'status':'promoted'if approved else'withheld','active_adapter':str(candidate.resolve()if approved else PARENT),
            'fallback_adapter':str(PARENT),'candidate_adapter':str(candidate.resolve()),'candidate_sha256':sha(candidate),
            'parent_weights_sha256':result['parent_weights_sha256'],'starting_adapter_sha256':result['starting_adapter_sha256'],
            'result':str((run/'RESULT.json').resolve()),'result_sha256':sha(run/'RESULT.json'),'independent_receipt':str(independent.resolve()),
            'independent_receipt_sha256':sha(independent),'bundle':str(bundle.resolve()),'bundle_manifest_sha256':sha(bundle/'manifest.json'),
            'freshness':freshness,'independent_proof_bound':bound,'weights_valid':weights_valid,'previous':previous}
    # Exclusive lock prevents lost updates. Weight files are immutable and the
    # pointer switches atomically; all previous registry records remain nested.
    lock=H/'registry.lock'
    with lock.open('x'):pass
    try:write(REGISTRY,record)
    finally:lock.unlink()
    return record


def resolve():
    try:return _resolve()
    except (OSError,ValueError,KeyError,TypeError)as error:
        return {'adapter':str(PARENT),'candidate_current':False,'reason':'invalid or missing provenance: fallback','detail':str(error)[:160]}


def _resolve():
    if not REGISTRY.is_file():return {'adapter':str(PARENT),'reason':'no candidate admitted'}
    entry=read(REGISTRY)
    if not isinstance(entry,dict):raise ValueError('Registry must be an object')
    fresh=validate_bundle(Path(entry['bundle']))
    valid=fresh['valid']and sha(BASE)==entry['parent_weights_sha256']and sha(PARENT)==entry['starting_adapter_sha256']
    valid=valid and sha(Path(entry['candidate_adapter']))==entry['candidate_sha256']and sha(Path(entry['result']))==entry['result_sha256']
    valid=valid and sha(Path(entry['independent_receipt']))==entry['independent_receipt_sha256']and sha(Path(entry['bundle'])/'manifest.json')==entry['bundle_manifest_sha256']
    return {'adapter':entry['candidate_adapter']if valid and entry['status']=='promoted'else str(PARENT),'candidate_current':valid,
            'reason':entry['status']if valid else'stale provenance: fallback to recoverable parent','freshness':fresh}


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=['decide','resolve']);p.add_argument('--run',type=Path);p.add_argument('--bundle',type=Path);p.add_argument('--independent',type=Path);a=p.parse_args()
    print(decision(a.run,a.bundle,a.independent)if a.action=='decide'else resolve())


if __name__=='__main__':main()
