"""Independent Round-12 sealed evaluation contract. No model weights or torch are loaded on import."""
from pathlib import Path
import hashlib
import importlib.util
import json
import os
import sys

HERE = Path(__file__).resolve().parent
EVAL_ROOT = HERE.parent
ROUND_ROOT = EVAL_ROOT.parent
WORK = ROUND_ROOT.parent
REPO = WORK / 'publish-orrery' / 'repository'
WASM_RUNTIME = Path(r'D:\CodexScratch\orrery-coder-20261201\eval\wasm\runtime')
WASM_SITE = Path(r'D:\CodexScratch\orrery-coder-20261201\eval\wasm\runtime-env\Lib\site-packages')

os.environ.setdefault('PROCESSOR_ARCHITECTURE', 'AMD64')
os.environ.setdefault('OMP_NUM_THREADS', '2')
os.environ.setdefault('MKL_NUM_THREADS', '2')
os.environ.setdefault('RAYON_NUM_THREADS', '2')
os.environ.setdefault('HF_HUB_OFFLINE', '1')
os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
sys.dont_write_bytecode = True


def _pin_paths():
    repo_str = str(REPO)
    wasm_str = str(WASM_SITE)
    if wasm_str not in sys.path:
        sys.path.append(wasm_str)
    while repo_str in sys.path:
        sys.path.remove(repo_str)
    sys.path.insert(0, repo_str)


_pin_paths()
import orrery  # Pin package root to REPO before legacy helpers adjust sys.path.
if Path(orrery.__file__).resolve().parent != (REPO / 'orrery').resolve():
    raise RuntimeError(f'orrery imported from wrong root: {orrery.__file__}')


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    _pin_paths()
    return value


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf8'))


def rows(path):
    return [json.loads(line) for line in Path(path).read_text(encoding='utf8').splitlines() if line.strip()]


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf8', newline='\n') as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False)
        stream.write('\n')


def jsonl(path, values):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf8', newline='\n') as stream:
        for value in values:
            stream.write(json.dumps(value, ensure_ascii=False) + '\n')


POLICY_MODULE = module('round10_fixed_policy', WORK / 'orrery-round10/learning/common.py')
POLICY = POLICY_MODULE.POLICY
MEMORY_PATH = WORK / 'repair-round09/knowledge/memory.py'
RANKER_PATH = WORK / 'repair-round09/retrieval/query.py'
MEMORY = module('round12_independent_memory', MEMORY_PATH)
RANKER = module('round12_independent_ranker', RANKER_PATH)


class Library:
    def __init__(self, scope):
        self.scope = scope
        self.root = HERE / 'final/projects' / scope
        self.lib = MEMORY.PersistentReferenceLibrary(
            HERE / 'runtime' / (scope + '.sqlite'),
            self.root / 'catalog.json',
            scope,
        )
        self.records = rows(self.root / 'verified.jsonl')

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
            return {
                'tool': 'docs', 'ok': False, 'status': 'not_found', 'returncode': 1, 'stdout': '',
                'stderr': 'No unique currently supported source record matches this question.',
                'changes': [], 'truncated': False, 'retrieval_bridge': diagnostics,
            }
        receipt = self.lib.lookup({'query': selected['question']})
        receipt['retrieval_bridge'] = {
            'canonical_query': selected['question'], 'host_lexical_projection': True,
            'rule_version': RANKER.RULE_VERSION, 'diagnostics': diagnostics,
        }
        return receipt


class DocsOnly:
    def run(self, action):
        return {
            'tool': action['tool'], 'ok': False, 'status': 'rejected', 'returncode': 1,
            'stdout': '', 'stderr': 'Only docs and final are available.', 'changes': [], 'truncated': False,
        }
