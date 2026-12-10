"""Independent final evaluation contract. No model weights are loaded on import."""
from pathlib import Path
import hashlib
import importlib.util
import json
import os
import sys

HERE = Path(__file__).resolve().parent
WORKSPACE = HERE.parents[2]
REPO = Path(os.environ.get('ORRERY_REPO_ROOT') or HERE.parents[3])
os.environ.setdefault('PROCESSOR_ARCHITECTURE', 'AMD64')
os.environ.setdefault('OMP_NUM_THREADS', '2')
os.environ.setdefault('MKL_NUM_THREADS', '2')
sys.dont_write_bytecode = True
sys.path.insert(0, str(REPO))
sys.path.append(str(Path(os.environ.get('ORRERY_SCRATCH_DIR') or (Path.home()/'orrery-scratch'))/'eval/wasm/runtime-env/Lib/site-packages'))


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf8'))


def rows(path):
    return [json.loads(line) for line in Path(path).read_text(encoding='utf8').splitlines() if line.strip()]


def write(path, value):
    with Path(path).open('x', encoding='utf8') as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False)
        stream.write('\n')


def jsonl(path, values):
    with Path(path).open('x', encoding='utf8') as stream:
        for value in values:
            stream.write(json.dumps(value, ensure_ascii=False)+'\n')


POLICY_MODULE = module('round10_fixed_policy', WORKSPACE/'orrery-round10/learning/common.py')
POLICY = POLICY_MODULE.POLICY
MEMORY = module('round11_independent_memory', WORKSPACE/'repair-round09/knowledge/memory.py')
RANKER = module('round11_independent_ranker', WORKSPACE/'repair-round09/retrieval/query.py')


class Library:
    def __init__(self, scope):
        self.scope = scope
        self.root = HERE/'final/projects'/scope
        self.lib = MEMORY.PersistentReferenceLibrary(HERE/'runtime'/(scope+'.sqlite'), self.root/'catalog.json', scope)
        self.records = rows(self.root/'verified.jsonl')

    def close(self):
        self.lib.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def lookup(self, args):
        if (not isinstance(args, dict) or set(args) != {'query'} or not isinstance(args['query'], str)
                or not 1 <= len(args['query']) <= 300):
            return self.lib.lookup(args)
        valid = [r for r in self.records if self.lib.validate_record(r).get('valid')]
        selected, diagnostics = RANKER.rank(args['query'], valid)
        if selected is None:
            return {'tool':'docs', 'ok':False, 'status':'not_found', 'returncode':1, 'stdout':'',
                    'stderr':'No unique currently supported source record matches this question.',
                    'changes':[], 'truncated':False, 'retrieval_bridge':diagnostics}
        receipt = self.lib.lookup({'query':selected['question']})
        receipt['retrieval_bridge'] = {'canonical_query':selected['question'], 'host_lexical_projection':True,
                                       'rule_version':RANKER.RULE_VERSION, 'diagnostics':diagnostics}
        return receipt


class DocsOnly:
    def run(self, action):
        return {'tool':action['tool'], 'ok':False, 'status':'rejected', 'returncode':1,
                'stdout':'', 'stderr':'Only docs and final are available.', 'changes':[], 'truncated':False}
