"""Host-only adapter for the frozen fresh workspace suite.

Expose only task.prompt/public_manifest and materialized sandbox_files to a
model. suite.json contains private reference edits and hidden assertions.
"""
import hashlib
import json
from pathlib import Path

from orrery.tool_bench import (ToolTask, materialize, public_test_runner, grade,
                               reference_actions, reference_completion)

ROOT=Path(__file__).resolve().parent


def fixture_digest():
    return hashlib.sha256((ROOT/'suite.json').read_bytes()).hexdigest()


def tasks():
    verification=json.loads((ROOT/'verification.json').read_text(encoding='utf8'))
    if fixture_digest()!=verification['suite_sha256']:
        raise ValueError('Frozen workspace suite checksum mismatch')
    rows=json.loads((ROOT/'suite.json').read_text(encoding='utf8'))['tasks']
    return tuple(ToolTask(id=row['id'],prompt=row['prompt'],sandbox_files=row['sandbox_files'],
                         candidate_path=row['candidate_path'],public_tests=tuple(row['public_tests']),
                         mutable_paths=tuple(row['mutable_paths']),dialect=row['dialect'],
                         _hidden_tests=tuple(row['hidden_tests']),
                         _edits=tuple(tuple(edit) for edit in row['reference_edits']),
                         _docs=tuple(row['docs'])) for row in rows)
