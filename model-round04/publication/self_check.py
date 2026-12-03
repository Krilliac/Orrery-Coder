"""Validate the source-only publication candidate without executing training."""
from pathlib import Path
import ast,hashlib,json,os,re,subprocess,sys

ROOT=Path(__file__).resolve().parent
SOURCE=ROOT.parent
RUN=Path(r'D:/CodexScratch/orrery-coder-20261201')
FILES=['README.md','ATTRIBUTION.md','PROTOCOL.md','AUDIT-ADDENDUM.md','FINGERPRINTS.json','curriculum_build.py','curriculum_verify.py','curriculum_seal.py','mutation_build.py','mixture_build.py','train.py']
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text(encoding='utf8'))
def ast_fn(path,name):return ast.dump(next(n for n in ast.parse(path.read_text(encoding='utf8')).body if isinstance(n,(ast.FunctionDef,ast.AsyncFunctionDef)) and n.name==name),include_attributes=False)
def main():
 results=[];env={**os.environ,'PYTHONDONTWRITEBYTECODE':'1','CUDA_VISIBLE_DEVICES':'-1'}
 forbidden=re.compile(rb'(?i)(?:[CD]:[\\/](?:Users|CodexScratch)|-----BEGIN [A-Z ]*PRIVATE KEY-----|\bgh[pousr]_[A-Za-z0-9]{30,}|\bhf_[A-Za-z0-9]{32,})')
 for name in FILES:
  p=ROOT/name;b=p.read_bytes();assert p.is_file() and len(b)<120000 and not forbidden.search(b),name
  if p.suffix=='.py':
   ast.parse(b)
   cp=subprocess.run([sys.executable,'-B',str(p),'--help'],capture_output=True,text=True,env=env,timeout=25)
   assert cp.returncode==0,(name,cp.stderr[-500:]);results.append({'check':'standalone help','file':name,'passed':True})
  if p.suffix=='.md':
   for dest in re.findall(r'\]\(([^)]+)\)',b.decode()):
    if not dest.startswith(('https://','../../')):assert (ROOT/dest).is_file(),(name,dest)
 assert ast_fn(ROOT/'curriculum_build.py','fixture')==ast_fn(SOURCE/'curriculum/build.py','fixture')
 assert ast_fn(ROOT/'mixture_build.py','build')==ast_fn(SOURCE/'mix.py','build')
 for fn in ('compact','group','variants'):
  assert ast_fn(ROOT/'mutation_build.py',fn)==ast_fn(SOURCE/'mutations/build.py',fn)
 results.append({'check':'fixture, mixture, compacting/grouping/mutation AST identities','passed':True})
 fingerprints=read(ROOT/'FINGERPRINTS.json')
 for stage in ('repair','new-clean'):
  for split in ('train','dev'):
   assert sha(SOURCE/('mix-'+stage)/(split+'.jsonl'))==fingerprints['mixtures'][stage][split]['sha256']
 results.append({'check':'both stage train/dev hashes match actual inputs','passed':True})
 parent=Path(read(RUN/'runs/coding-round-04/protocol.json')['base'])
 cp=subprocess.run([sys.executable,'-B',str(ROOT/'train.py'),'repair','--repo',str(RUN/'worktree'),'--model',str(parent),'--mixture',str(SOURCE/'mix-repair'),'--out',str(ROOT/'dryrun-unused-output'),'--dry-run'],capture_output=True,text=True,env=env,timeout=60)
 assert cp.returncode==0,cp.stderr[-800:]
 command=json.loads(cp.stdout)['command'];actual=read(RUN/'runs/coding-round-04/sft-repair.command.json')['command']
 def flags(v):
  skip={'--model','--train','--validation','--out','--device'}
  record={};i=0
  while i<len(v):
   x=v[i]
   if x.startswith('--'):
    if i+1<len(v) and not v[i+1].startswith('--'):y=v[i+1];i+=1
    else:y=True
    if x not in skip:record[x]=y
   i+=1
  return record
 assert flags(command)==flags(actual), {'recipe':flags(command),'recorded':flags(actual)}
 assert not(ROOT/'dryrun-unused-output').exists()
 results.append({'check':'verified-parent dry run reproduces recorded bounded trainer flags without GPU execution','passed':True})
 snapshot={'passed':True,'target_directory':'experiments/round04','files':{name:{'bytes':(ROOT/name).stat().st_size,'sha256':sha(ROOT/name)} for name in FILES},'checks':results,'source_only':True,'model_inference_or_training_executed':False,'full_task_datasets_or_traces_included':False,'contains_measured_outcomes':False,'publication_owner':'root'}
 (ROOT/'PUBLICATION.json').write_text(json.dumps(snapshot,indent=2)+'\n',encoding='utf8')
 print(json.dumps({'passed':True,'files':len(FILES),'checks':len(results),'receipt_sha256':sha(ROOT/'PUBLICATION.json')}))

if __name__=='__main__':main()
