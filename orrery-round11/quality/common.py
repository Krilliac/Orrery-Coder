"""Local round11 assets and the actual source-bound docs bridge. CPU only."""
from pathlib import Path
import hashlib
import importlib.util
import json
import os
import sys

H=Path(__file__).resolve().parent;W=H.parents[1]
REPO=Path('D:/CodexScratch/orrery-coder-20261201/worktree')
BASE=W/'repair-round06/base-release'
PARENT=W/'training-round08/rtx/anchor-pair/line/trained/ordinary-512/repair-adapter.safetensors'
BASE_SHA='45a30f84a1ca9146c81aa566f9f41b0435487a283234157b8b8c5ddc51646d84'
PARENT_SHA='4bf0a6efe9880401d3958306efb839a88c6256c60f65de23f1832dd9d08f9d4a'
QA_PARENT=W/'orrery-round10/learning/runs-retry1/B/repair-adapter.safetensors'
QA_PARENT_SHA='37b77eb3496f3c5b5fd7ad0984e88bd4bc35c21e2b280e14781f5df3ad168779'
POLICY=('You are Orrery, a coding collaborator answering source-backed project and Python questions. '
 'Only docs and final tools are available in this question-answer mode. Return one JSON action per turn. '
 'docs takes args {"query":"search question"}; you may reuse the user question. It reads the current registered project documentation. '
 'For an unfamiliar project setting or Python fact, call docs before answering. '
 'After a docs observation, return final with the short answer from that current evidence. '
 'final takes args {"answer":"short value","confidence":"low|medium|high","status":"complete|blocked"}. '
 'If docs says not_found or ambiguous, return answer "unknown", confidence "low", status "blocked". '
 'When the user explicitly supplies the answer in their request, answer directly without docs. '
 'There are no shell, read, edit or tests tools in this mode.')
os.environ.update(PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',RAYON_NUM_THREADS='2',HF_HUB_OFFLINE='1',TOKENIZERS_PARALLELISM='false')
sys.dont_write_bytecode=True;sys.path.insert(0,str(REPO));sys.path.append(str(REPO.parent/'eval/wasm/runtime-env/Lib/site-packages'))
os.environ.setdefault('PROCESSOR_ARCHITECTURE','AMD64')


def sha(path):
    with Path(path).open('rb')as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def text_sha(value):return hashlib.sha256(value.encode()).hexdigest()
def read(path):return json.loads(Path(path).read_text(encoding='utf8'))
def rows(path):return [json.loads(line)for line in Path(path).read_text(encoding='utf8').splitlines()if line.strip()]
def write(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('x',encoding='utf8',newline='\n')as stream:json.dump(value,stream,indent=2,ensure_ascii=False);stream.write('\n')
def jsonl(path,values):
    with Path(path).open('x',encoding='utf8',newline='\n')as stream:
        for value in values:stream.write(json.dumps(value,ensure_ascii=False)+'\n')
def module(name,path):
    spec=importlib.util.spec_from_file_location(name,path);value=importlib.util.module_from_spec(spec);spec.loader.exec_module(value);return value
def memory():return module('actual_round10_memory',W/'repair-round09/knowledge/memory.py')
def system(scope):return POLICY+' Active project scope: '+scope+'.'
def canonical(value):
    try:return json.dumps(json.loads(value.strip()),sort_keys=True,separators=(',',':'),ensure_ascii=False)
    except(ValueError,TypeError,AttributeError):return value.strip()if isinstance(value,str)else''


class FactLibrary:
    """Actual current memory receipts, with explicit host lexical projection."""
    def __init__(self,scope):
        self.scope=scope;self.lib=memory().PersistentReferenceLibrary(H/'runtime-memory'/(scope+'.sqlite'),H/'projects'/scope/'catalog.json',scope)
        self.records=rows(H/'projects'/scope/'verified.jsonl')
        self.ranker=module('round10_frozen_lexical_ranker',W/'repair-round09/retrieval/query.py')
    def close(self):self.lib.close()
    def __enter__(self):return self
    def __exit__(self,*_):self.close()
    def lookup(self,args):
        if not isinstance(args,dict)or set(args)!={'query'}or not isinstance(args['query'],str)or not 1<=len(args['query'])<=300:return self.lib.lookup(args)
        valid=[r for r in self.records if self.lib.validate_record(r).get('valid')]
        selected,diagnostics=self.ranker.rank(args['query'],valid)
        if selected is None:return {'tool':'docs','ok':False,'status':'ambiguous'if diagnostics.get('reason')=='ambiguous_margin'else'not_found','returncode':1,'stdout':'','stderr':'No unique currently supported source record matches this question.','changes':[],'truncated':False,'retrieval_bridge':{'host_lexical_projection':False,'diagnostics':diagnostics}}
        canonical_query=selected['question']
        receipt=self.lib.lookup({'query':canonical_query})
        receipt['retrieval_bridge']={'host_lexical_projection':selected is not None,'canonical_query':canonical_query,'rule_version':self.ranker.RULE_VERSION,'diagnostics':diagnostics}
        return receipt


class DocsOnly:
    def run(self,action):return {'tool':action['tool'],'ok':False,'status':'rejected','returncode':1,'stdout':'','stderr':'Only docs and final are available in question-answer mode.','changes':[],'truncated':False}
