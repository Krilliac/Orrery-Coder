"""Curate a source-only publication candidate from the recorded round-four work."""
from pathlib import Path
import ast,hashlib,json,re,subprocess,sys

OUT=Path(__file__).resolve().parent
SOURCE=OUT.parent
RUN=Path(r'D:/CodexScratch/orrery-coder-20261201')
REPO=RUN/'worktree'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text(encoding='utf8'))
def put(name,data):
 p=OUT/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_text(data,encoding='utf8',newline='\n')
def portable(name,src,replacements):
 text=src.read_text(encoding='utf8')
 for old,new in replacements:
  if text.count(old)!=1:raise ValueError('Expected one source anchor in '+src.name+': '+old[:60])
  text=text.replace(old,new,1)
 ast.parse(text);put(name,text)
 return {'source_role':src.relative_to(SOURCE).as_posix(),'original_sha256':sha(src),'published_path':name,'published_sha256':sha(OUT/name),'changes':'Only input/output locations and CLI setup are parameterized; generation/scoring/training algorithms retained.'}

def main():
 mappings=[]
 # CLI parsed before package imports so --help works in a clone without optional libraries installed.
 cfg="""import argparse
_args = argparse.ArgumentParser(description=__doc__)
_args.add_argument('--repo',type=Path,default=Path.cwd(),help='Checkout containing orrery/')
_args.add_argument('--assets',type=Path,required=True,help='Local eval assets containing wasm/runtime')
_args.add_argument('--tokenizer',type=Path,required=True,help='Original native 32768-token tokenizer directory')
_args.add_argument('--out',type=Path,required=True,help='Fresh working output directory')
_cfg = _args.parse_args()
ROOT=_cfg.out.resolve()
ROOT.mkdir(parents=True,exist_ok=True)
REPO=_cfg.repo.resolve()
ASSETS=_cfg.assets.resolve()
TOKENIZER=_cfg.tokenizer.resolve()"""
 original="ROOT=Path(__file__).resolve().parent\nREPO=Path(r'D:/CodexScratch/orrery-coder-20261201/worktree')\nASSETS=Path(r'D:/CodexScratch/orrery-coder-20261201/eval')"
 mappings.append(portable('curriculum_build.py',SOURCE/'curriculum/build.py',[(original,cfg),("r'C:/Users/Nathan/Desktop/astra_wt/data/tok32k_v1'","TOKENIZER")]))
 original="ROOT=Path(__file__).resolve().parent\nsys.path.insert(0,r'D:/CodexScratch/orrery-coder-20261201/worktree')\nASSETS=Path(r'D:/CodexScratch/orrery-coder-20261201/eval')"
 cfg_verify=cfg.replace("ROOT.mkdir(parents=True,exist_ok=True)\n",'')+"\nsys.path.insert(0,str(REPO))"
 mappings.append(portable('curriculum_verify.py',SOURCE/'curriculum/verify.py',[(original,cfg_verify),("r'C:/Users/Nathan/Desktop/astra_wt/data/tok32k_v1'","TOKENIZER")]))
 mappings.append(portable('curriculum_seal.py',SOURCE/'curriculum/seal.py',[("ROOT=Path(__file__).resolve().parent", "import argparse\n_args=argparse.ArgumentParser(description=__doc__)\n_args.add_argument('--out',type=Path,required=True,help='The generated, independently verified curriculum directory')\nROOT=_args.parse_args().out.resolve()"),("['build.py','verify.py','manifest.json','verification.json','outcomes.jsonl','train.jsonl','dev.jsonl','sft-train.jsonl','sft-dev.jsonl']","['manifest.json','verification.json','outcomes.jsonl','train.jsonl','dev.jsonl','sft-train.jsonl','sft-dev.jsonl']")]))
 # Verifier binds generator sources at their real script location after parameterization.
 verify=OUT/'curriculum_verify.py';text=verify.read_text(encoding='utf8')
 text=text.replace("['build.py','train.jsonl','dev.jsonl','outcomes.jsonl','manifest.json']","['train.jsonl','dev.jsonl','outcomes.jsonl','manifest.json']")
 put('curriculum_verify.py',text);mappings[-2]['published_sha256']=sha(verify)
 cfg_mut="""import argparse
_parser=argparse.ArgumentParser(description=__doc__)
_parser.add_argument('--repo',type=Path,default=Path.cwd())
_parser.add_argument('--source-root',type=Path,required=True,help='Verified instruct-03 training input directory')
_parser.add_argument('--assets',type=Path,required=True,help='Local eval asset root containing wasm/runtime')
_parser.add_argument('--out',type=Path,required=True)
_cfg=_parser.parse_args()
HERE=_cfg.out.resolve()
HERE.mkdir(parents=True,exist_ok=True)
REPO=_cfg.repo.resolve()
INPUT=_cfg.source_root.resolve()
ASSETS=_cfg.assets.resolve()"""
 mappings.append(portable('mutation_build.py',SOURCE/'mutations/build.py',[("HERE=Path(__file__).resolve().parent\nBASE=Path(r'D:/CodexScratch/orrery-coder-20261201')\nREPO=BASE/'worktree'",cfg_mut),("sys.path.append(str(BASE/'eval/wasm/runtime-env/Lib/site-packages'))","sys.path.append(str(ASSETS/'wasm/runtime-env/Lib/site-packages'))"),("root=BASE/'data/instruct-03'","root=INPUT"),("WasmPythonJudge(BASE/'eval/wasm/runtime'","WasmPythonJudge(ASSETS/'wasm/runtime'")]))
 # Canonical mixer accepts external prepared replay material. Its historical first-stage output is fingerprinted separately.
 cfg_mix="""_parser=argparse.ArgumentParser(description=__doc__)
_parser.add_argument('phase',choices=['repair','new','new-clean'])
_parser.add_argument('--run-root',type=Path,required=True,help='Prior run root containing runs/foundation-03/sft-data')
_parser.add_argument('--model',type=Path,required=True,help='Native dense parent tokenizer/model directory')
_parser.add_argument('--repo',type=Path,default=Path.cwd())
_parser.add_argument('--out-root',type=Path,required=True,help='Fresh parent for mix-<phase> output')
_parser.add_argument('--extra',nargs=2,action='append',default=[])
_cfg=_parser.parse_args()
HERE=_cfg.out_root.resolve()
RUN=_cfg.run_root.resolve()
REPO=_cfg.repo.resolve()"""
 mappings.append(portable('mixture_build.py',SOURCE/'mix.py',[("HERE=Path(__file__).resolve().parent\nRUN=Path('D:/CodexScratch/orrery-coder-20261201')\nREPO=RUN/'worktree'",cfg_mix),("BASE=Path(json.loads((RUN/'runs/foundation-03/wide-selection.json').read_text())['selected'])","BASE=_cfg.model.resolve()"),("    p=argparse.ArgumentParser();p.add_argument('phase',choices=['repair','new','new-clean']);p.add_argument('--extra',nargs=2,action='append',default=[]);a=p.parse_args()\n    build(a.phase,a.extra)","    build(_cfg.phase,_cfg.extra)")]))
 source_hashes={p.relative_to(SOURCE).as_posix():sha(p) for p in [SOURCE/'round.py',SOURCE/'mix.py',SOURCE/'PROTOCOL.md',SOURCE/'AUDIT-ADDENDUM.md',SOURCE/'curriculum/build.py',SOURCE/'curriculum/verify.py',SOURCE/'curriculum/seal.py',SOURCE/'mutations/build.py']}
 for name in ('PROTOCOL.md','AUDIT-ADDENDUM.md'):put(name,(SOURCE/name).read_text(encoding='utf8'))
 all_manifests={}
 for phase in ('repair','new-clean'):
  src=SOURCE/('mix-'+phase);m=read(src/'manifest.json')
  inputs=[]
  for path,digest in m['inputs'].items():
   path=path.replace('\\','/')
   role=('prior-replay/'+Path(path).name if '/foundation-03/sft-data/' in path else 'original-curriculum/'+Path(path).name if '/curriculum/' in path else 'mutated-provider/'+Path(path).name)
   inputs.append({'role':role,'sha256':digest})
  all_manifests[phase]={'original_manifest_sha256':sha(src/'manifest.json'),'runtime_system_sha256':m['runtime_system_sha256'],'inputs':inputs,**{s:{k:v for k,v in m[s].items() if k in ('rows','retained','drops','sha256')} for s in ('train','dev')}}
  for split in ('train','dev'):
   assert sha(src/(split+'.jsonl'))==m[split]['sha256']
  if phase=='new-clean':all_manifests[phase]['cross_split_overlap_counts']=read(src/'cross-split-check.json')
 record={'schema':'orrery-round04-source-publication-v1','scope':'Source recipes, aggregate counts and immutable input identities only. Final model quality and release eligibility are reported separately.','source_git_commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=REPO,text=True).strip(),'orrery_tree':subprocess.check_output(['git','rev-parse','HEAD:orrery'],cwd=REPO,text=True).strip(),'runtime_source_sha256':{name:sha(REPO/name) for name in ('orrery/posttrain_code.py','orrery/tool_protocol.py','orrery/workspace_tools.py','orrery/coder_workspace_session.py','orrery/coder_chat.py')},'original_script_sha256':source_hashes,'portable_scripts':mappings,'mixtures':all_manifests,'curriculum':{'workspaces':150,'train_workspaces':120,'dev_workspaces':30,'train_families':12,'dev_families':3,'positive_train_rows':792,'positive_dev_rows':198,'original_ready_sha256':sha(SOURCE/'curriculum/READY.json'),'independent_replay_passed':read(SOURCE/'curriculum/verification.json')['passed'],'max_context_tokens':1698},'mutations':{k:v for k,v in read(SOURCE/'mutations/manifest.json').items() if k in ('functions','rows','counts','files','input_files','split_policy','teacher_contract','builder_sha256')},'parent_checkpoint':{'parameters':537997312,'export_integrity_sha256':read(RUN/'runs/coding-round-04/protocol.json')['base_seal'],'origin':'Selected native 538M foundation-03 dense instruction-tuned export; supply this local artifact for exact historical reproduction.'}}
 put('FINGERPRINTS.json',json.dumps(record,indent=2)+'\n')
 print('Curated',len(mappings),'portable source scripts and sealed mixture identities.')

if __name__=='__main__':main()
