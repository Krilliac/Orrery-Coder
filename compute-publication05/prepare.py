"""Build an explicit source-only research package from local compute05 evidence."""
from pathlib import Path
import ast,hashlib,json,re,shutil

HERE=Path(__file__).resolve().parent
SOURCE=HERE.parent/'compute-lab05'
DEST=HERE/'payload'
RUN='D:/CodexScratch/orrery-coder-20261201'
CHECK=RUN+'/runs/coding-round-04/sft-new-clean/best'
SCRIPTS={
 'depth-data':['build.py','verify.py'],
 'depth':['experiment.py','audit_native.py'],
 'rename':['probe.py','balanced.py','audit.py'],
 'search':['build_suite.py','run.py','audit.py','report.py'],
 'repair-prior':['build.py','run.py'],
 'node-depth':['depth_job.py','fair_timing.py'],
 'head-only':['experiment.py'],
 'hybrid-confirm':['build.py','run.py','report.py'],
 'node-depth/head-only':['head_only.py'],
}
EVIDENCE={
 'depth-data':['dev.jsonl','confirmation.jsonl','proof.jsonl','SEALED.json','VERIFIED.json','README.md'],
 'depth':['freeze.json','results.json','native-audit.json'],
 'rename':['protocol.json','summary.json','audit.json','balanced-protocol.json','balanced-summary.json','REPORT.md'],
 'search':['protocol.json','RESULTS.json','AUDIT.json','verification.json','RESULTS.md'],
 'repair-prior':['protocol.json','fresh-selection.json','RESULTS.md','RESULTS.json','AUDIT.json','combined-results.json'],
 'node-depth':['freeze.json','results.json','fair-timing.json','FAIR-TIMING.md','RESULTS.md'],
 'head-only':['results.json','patched-results.json'],
 'hybrid-confirm':['protocol.json','RESULTS.json','AUDIT.json','RESULTS.md','summary.json','run/summary.json'],
 'node-depth/head-only':['head-only.json'],
 'prefill-patch':['manifest.json'],
}
PRUNE={'synthetic_dev_rows','synthetic_confirmation_rows','confirmation_predictions','results','QA','proof','candidates','source','request','public','private','hidden','response','prompt','input_ids','target_token_ids'}
def digest(b):return hashlib.sha256(b).hexdigest()
def clean(value):
 if isinstance(value,dict):return{k:clean(v)for k,v in value.items()if k not in PRUNE}
 if isinstance(value,list):return[clean(v)for v in value]
 if isinstance(value,str):
  if re.match(r'^[A-Za-z]:[\\/]',value):return '<local input path omitted>'
  value=value.replace(CHECK,'<ORRERY_MODEL>').replace(RUN,'<ORRERY_RUN_DIR>')
 return value
def portable(text):
 text='import os\n'+text
 text=text.replace("Path('"+CHECK+"')", "Path(os.environ['ORRERY_MODEL'])")
 text=text.replace("Path(r'"+CHECK+"')", "Path(os.environ['ORRERY_MODEL'])")
 text=text.replace("Path('"+RUN+"')", "Path(os.environ['ORRERY_RUN_DIR'])")
 text=text.replace("Path(r'"+RUN+"')", "Path(os.environ['ORRERY_RUN_DIR'])")
 text=text.replace("CK=ROOT/'runs/coding-round-04/sft-new-clean/best'", "CK=Path(os.environ['ORRERY_MODEL'])")
 text=text.replace("MODEL=ROOT/'runs/coding-round-04/sft-new-clean/best'", "MODEL=Path(os.environ['ORRERY_MODEL'])")
 text=text.replace("str(ROOT/'worktree')", "os.environ.get('ORRERY_SOURCE_ROOT',str(Path(__file__).resolve().parents[3]))")
 text=text.replace("REPO=ROOT/'worktree'", "REPO=Path(os.environ.get('ORRERY_SOURCE_ROOT',str(Path(__file__).resolve().parents[3])))")
 text=text.replace("'model':'"+CHECK+"'", "'model':os.environ['ORRERY_MODEL']")
 text=text.replace("sys.path.insert(0,r'C:\\orrery\\code')", "sys.path.insert(0,os.environ['ORRERY_SOURCE_ROOT'])")
 text=text.replace("Path(r'C:\\orrery\\states\\gate_step6000.pt')", "Path(os.environ['ORRERY_STATE'])")
 text=text.replace("r'C:\\orrery\\data\\tok32k_v1'", "os.environ['ORRERY_TOKENIZER']")
 text=text.replace("Path(r'C:\\orrery\\data\\tok32k_v1\\tokenizer.json')", "(Path(os.environ['ORRERY_TOKENIZER'])/'tokenizer.json')")
 return text
def main():
 DEST.mkdir(exist_ok=True)
 records={};omitted=[]
 def add(rel,b,original,kind,changes):
  path=DEST/rel;path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(b)
  records[rel]={'bytes':len(b),'sha256':digest(b),'original_source_sha256':digest(original),'kind':kind,'adaptations':changes}
 for folder,names in SCRIPTS.items():
  for name in names:
   src=SOURCE/folder/name;raw=src.read_bytes();text=portable(raw.decode('utf8'));ast.parse(text)
   add(folder+'/'+name,text.encode(),raw,'portable source','Input paths supplied by documented environment variables; original algorithm preserved.')
 for folder,names in EVIDENCE.items():
  for name in names:
   src=SOURCE/folder/name
   if not src.is_file():omitted.append(str(src.relative_to(SOURCE)));continue
   raw=src.read_bytes()
   if folder=='depth-data':b=raw;changes='Exact generated fixtures/proof/seal, no original repository inputs.'
   elif name.endswith('.json'):
    value=json.loads(raw);value=clean(value);b=(json.dumps(value,indent=2)+'\n').encode();changes='Host paths and individual program/traces omitted; aggregate metrics retained.'
   else:
    try:text=raw.decode('utf8')
    except UnicodeDecodeError:
     if folder!='hybrid-confirm' or name!='RESULTS.md':raise
     text=raw.decode('cp1252')
    text=text.replace(CHECK,'<ORRERY_MODEL>').replace(RUN,'<ORRERY_RUN_DIR>')
    text=text.replace(r'C:\NewBuild\workspaces\orrery-depth-r05','<Node1 experiment directory>')
    if folder=='node-depth' and name=='RESULTS.md':
     text='> **Timing correction.** The original 2.13× speed ratio below used different output-head work on the two paths. Use FAIR-TIMING.md and fair-timing.json for the corrected equal-head measurement. This document preserves the original experiment history.\n\n'+text
    b=text.encode();changes='Research report preserved; workstation path placeholders substituted.'
   add(folder+'/'+name,b,raw,'historical aggregate evidence' if folder!='depth-data' else 'synthetic fixture evidence',changes)
 for name in ('README.md','fresh.py'):
  f=DEST/name
  if not f.is_file():raise FileNotFoundError(f)
  raw=f.read_bytes();records[name]={'bytes':len(raw),'sha256':digest(raw),'original_source_sha256':digest(raw),'kind':'package setup','adaptations':'Authored package documentation and fresh-output helper.'}
 index={'scope':'research source and aggregate evidence; explicit allowlist','files':records,'missing_optional_inputs':omitted,
        'excluded':['hardware administration and diagnostic files','model weights','natural-source excerpts and prompts','per-case model generations and traces','private full repair fixtures; generators recreate synthetic fixtures locally'],
        'adaptation_note':'Exact source hashes identify executed programs. Portable copies change input location resolution. Historical JSON hashes continue to identify original files, not adapted copies.'}
 (DEST/'PACKAGE.json').write_text(json.dumps(index,indent=2)+'\n',encoding='utf8')
 for p in DEST.rglob('*'):
  if p.is_file()and p.suffix not in {'.py','.md','.json','.jsonl'}:raise ValueError(p)
 print('PREPARED',len(records),'files',sum(x['bytes']for x in records.values()),'bytes')
if __name__=='__main__':main()
