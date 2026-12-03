"""Source-bound consolidation helpers; no model loading or GPU work."""
from pathlib import Path
import hashlib
import importlib.util
import json
import os

H=Path(__file__).resolve().parent;W=H.parents[1];KNOWLEDGE=H.parent/'knowledge'
ROOT=Path('D:/CodexScratch/orrery-coder-20261201')
os.environ.update(PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',RAYON_NUM_THREADS='1',TOKENIZERS_PARALLELISM='false')


def sha(value):
    if isinstance(value,Path):
        with value.open('rb')as stream:return hashlib.file_digest(stream,'sha256').hexdigest()
    return hashlib.sha256(value.encode()).hexdigest()


def read(path):return json.loads(path.read_text(encoding='utf8'))
def rows(path):return [json.loads(line)for line in path.read_text(encoding='utf8').splitlines()if line.strip()]
def write(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_suffix(path.suffix+'.pending')
    with temporary.open('x',encoding='utf8',newline='\n')as stream:stream.write(json.dumps(obj,indent=2,ensure_ascii=False)+'\n')
    temporary.replace(path)


def load_module(name,path):
    spec=importlib.util.spec_from_file_location(name,path);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module


def memory_module():
    import sys,sysconfig
    if not os.environ.get('PROCESSOR_ARCHITECTURE')and sysconfig.get_platform()=='win-amd64':os.environ['PROCESSOR_ARCHITECTURE']='AMD64'
    sys.path.insert(0,str(ROOT/'worktree'));sys.path.append(str(ROOT/'eval/wasm/runtime-env/Lib/site-packages'))
    return load_module('source_bound_persistent_memory',KNOWLEDGE/'memory.py')


def library(scope,db_root):
    # The real library and live approved catalog/sources are used. Counters and
    # queues live in an isolated project-local audit DB owned by this lane.
    return memory_module().PersistentReferenceLibrary(db_root/(scope+'.sqlite'),KNOWLEDGE/'demo'/scope/'catalog.json',scope)


def canonical_answer(value):
    value=value.strip()
    try:return json.dumps(json.loads(value),ensure_ascii=False,separators=(',',':'),sort_keys=True)
    except (ValueError,TypeError):return value


def validate_bundle(bundle):
    manifest=read(bundle/'manifest.json');issues=[]
    for name,value in manifest['files'].items():
        path=bundle/name
        if not path.is_file()or sha(path)!=value:issues.append('bundle:'+name)
    for name,value in manifest['bindings'].items():
        path=Path(name)
        if not path.is_file()or sha(path)!=value:issues.append('source_or_export:'+name)
    if issues:return {'valid':False,'issues':issues}
    checked=0
    facts=rows(bundle/'facts.jsonl')
    for scope in sorted({r['scope']for r in facts}):
        with library(scope,H/'runtime-memory')as lib:
            for row in facts:
                if row['scope']!=scope:continue
                result=lib.validate_record(row)
                if not result.get('valid')or not result.get('approved'):issues.append('fact:'+row['fact_id'])
                checked+=1
    return {'valid':not issues,'issues':issues,'current_approved_records_checked':checked,'manifest_sha256':sha(bundle/'manifest.json')}
