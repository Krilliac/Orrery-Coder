"""Host-only frozen confirmation adapter; private assertions stay evaluator-side."""
from pathlib import Path
import hashlib
import json
from orrery.tool_bench import (ToolTask, materialize, public_test_runner, grade,
                               reference_actions, reference_completion)

HERE=Path(__file__).resolve().parent


def fixture_digest():
    return hashlib.sha256((HERE/'suite.json').read_bytes()).hexdigest()


def tasks():
    check=json.loads((HERE/'verification.json').read_text(encoding='utf8'))
    if not check['ready'] or fixture_digest()!=check['suite_sha256']:
        raise ValueError('Confirmation fixture verification identity changed')
    return rows()


def rows():
    data=json.loads((HERE/'suite.json').read_text(encoding='utf8'))
    if data['eligible_for_training'] is not False or data['split']!='confirmation_only':
        raise ValueError('Expected evaluation-only confirmation fixtures')
    return tuple(ToolTask(id=r['id'],prompt=r['prompt'],sandbox_files=r['sandbox_files'],
                         candidate_path=r['candidate_path'],public_tests=tuple(r['public_tests']),
                         mutable_paths=tuple(r['mutable_paths']),dialect=r['dialect'],
                         _hidden_tests=tuple(r['hidden_tests']),
                         _edits=tuple(tuple(e)for e in r['reference_edits']),_docs=tuple(r['docs']))for r in data['tasks'])
