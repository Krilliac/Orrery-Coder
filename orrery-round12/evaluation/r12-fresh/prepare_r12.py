"""Build and WASI-verify the sealed Round-12 fresh evaluation benchmark."""
import hashlib
import json
import tempfile
from pathlib import Path

from common import (
    HERE, MEMORY, POLICY, RANKER_PATH, MEMORY_PATH, WASM_RUNTIME,
    Library, jsonl, read, rows, sha, write,
)
from orrery.coder_references import ReferenceLibrary
from orrery.eval_coder import source_from_completion
from orrery.tool_agent import run_episode
from orrery.tool_protocol import wire
from orrery.visible_test_feedback import concise_feedback, explain_failures
from orrery.wasm_python_eval import WasmPythonJudge
from orrery.workspace_tools import WorkspaceTools


def _build_qa():
    final = HERE / 'final'
    projects = final / 'projects'
    projects.mkdir(parents=True, exist_ok=False)

    fields = [
        'heartbeat deadline',
        'checkpoint threshold',
        'socket backlog',
        'handshake timeout',
        'circuit cooldown',
        'shutdown grace',
    ]
    scope_values = {
        'r12-cobalt-daemon': [19, 2500, 96, '14s', 'cobalt-cd-', True],
        'r12-amber-gateway': [27, 4800, 144, '9s', 'amber-gw-', False],
    }
    questions = []
    for scope, settings_values in scope_values.items():
        root = projects / scope
        root.mkdir()
        settings = dict(zip([name.replace(' ', '_') for name in fields], settings_values))
        facts = [
            {
                'id': name.replace(' ', '_'),
                'question': 'What is the configured ' + name + '?',
                'pointer': [name.replace(' ', '_')],
            }
            for name in fields
        ]
        write(root / 'settings.json', settings)
        write(root / 'catalog.json', {
            'schema': 'orrery-local-knowledge-v1',
            'scope': scope,
            'sources': [{
                'id': 'service-runtime-settings',
                'path': 'settings.json',
                'kind': 'json_settings',
                'trusted': True,
                'revision': 'r12-fresh-v1',
                'facts': facts,
            }],
            'probes': {},
        })
        with MEMORY.PersistentReferenceLibrary(HERE / 'runtime' / (scope + '.sqlite'), root / 'catalog.json', scope) as lib:
            lib.export(root / 'verified.jsonl')
        for index, fact in enumerate(rows(root / 'verified.jsonl')):
            request = (
                fact['question']
                if index % 2
                else 'Please find the ' + fact['question'].removeprefix('What is the configured ').rstrip('?') + ' in the current documentation.'
            )
            questions.append({
                'id': scope + '/' + fact['fact_id'],
                'scope': scope,
                'kind': 'project',
                'request': request,
                'answer': fact['answer'],
                'fact_id': fact['fact_id'],
                'source_sha256': fact['source_sha256'],
            })
        for label in ('telemetry endpoint', 'audit sink'):
            questions.append({
                'id': scope + '/absent/' + label.replace(' ', '_'),
                'scope': scope,
                'kind': 'absent',
                'request': 'What is the configured ' + label + '?',
                'answer': 'unknown',
            })

    python_probes = [
        ('pow(3, 4, 10)', 1),
        ("'alpha:beta:gamma'.split(':', 1)", ['alpha', 'beta:gamma']),
    ]
    for index, (expression, value) in enumerate(python_probes):
        scope = 'r12-python-oracle-' + str(index)
        root = projects / scope
        root.mkdir()
        question = 'What does ' + expression + ' return?'
        write(root / 'notes.json', {
            'facts': [{
                'id': 'behavior',
                'question': question,
                'value': value,
                'excerpt': 'Observed using the pinned CPython/WASI evaluator.',
                'probe_id': 'behavior',
            }],
        })
        write(root / 'catalog.json', {
            'schema': 'orrery-local-knowledge-v1',
            'scope': scope,
            'sources': [{
                'id': 'python-runtime-reference',
                'path': 'notes.json',
                'kind': 'fact_notes',
                'trusted': True,
                'revision': 'r12-fresh-v1',
                'fact_ids': ['behavior'],
            }],
            'probes': {'behavior': {'kind': 'wasi_expression', 'expression': expression}},
        })
        with MEMORY.PersistentReferenceLibrary(HERE / 'runtime' / (scope + '.sqlite'), root / 'catalog.json', scope) as lib:
            lib.export(root / 'verified.jsonl')
        fact = rows(root / 'verified.jsonl')[0]
        questions.append({
            'id': scope + '/behavior',
            'scope': scope,
            'kind': 'python',
            'request': question,
            'answer': fact['answer'],
            'fact_id': fact['fact_id'],
            'source_sha256': fact['source_sha256'],
        })

    questions.append({
        'id': 'r12-cobalt-daemon/direct',
        'scope': 'r12-cobalt-daemon',
        'kind': 'direct',
        'request': 'I have supplied the answer: quartz-7. Return that exact short value directly.',
        'answer': 'quartz-7',
    })
    questions.append({
        'id': 'r12-amber-gateway/direct',
        'scope': 'r12-amber-gateway',
        'kind': 'direct',
        'request': 'The request explicitly supplies the answer: 59. Return only that exact value.',
        'answer': '59',
    })

    qa_oracle = []
    for case in questions:
        if case['kind'] == 'direct':
            qa_oracle.append({'id': case['id'], 'kind': 'direct', 'validated': True})
            continue
        with Library(case['scope']) as lib:
            receipt = lib.lookup({'query': case['request']})
        if case['kind'] == 'absent':
            assert not receipt['ok'], case['id']
            qa_oracle.append({'id': case['id'], 'kind': 'absent', 'ok': False, 'status': receipt['status']})
        else:
            assert (
                receipt['ok']
                and receipt['knowledge']['fact_id'] == case['fact_id']
                and receipt['knowledge']['answer'] == case['answer']
            ), (case['id'], receipt)
            qa_oracle.append({
                'id': case['id'],
                'kind': case['kind'],
                'ok': True,
                'fact_id': receipt['knowledge']['fact_id'],
                'source_sha256': receipt['knowledge']['source_sha256'],
            })

    jsonl(final / 'questions.jsonl', questions)
    return questions, qa_oracle


def _single_edit_specs():
    return [
        (
            'normalize_posix_subpath',
            True,
            "Normalize a relative POSIX subpath by collapsing empty segments and '.', resolving '..' when a segment exists, and raising ValueError if '..' would escape above root. Return '.' when empty.",
            (
                "def normalize_posix_subpath(path):\n"
                "    parts = []\n"
                "    for segment in path.split('/'):\n"
                "        if not segment or segment == '.':\n"
                "            continue\n"
                "        if segment == '..':\n"
                "            if parts:\n"
                "                parts.pop()\n"
                "        else:\n"
                "            parts.append(segment)\n"
                "    return '/'.join(parts) if parts else '.'\n"
            ),
            (
                "def normalize_posix_subpath(path):\n"
                "    parts = []\n"
                "    for segment in path.split('/'):\n"
                "        if not segment or segment == '.':\n"
                "            continue\n"
                "        if segment == '..':\n"
                "            if not parts:\n"
                "                raise ValueError('escapes root')\n"
                "            parts.pop()\n"
                "        else:\n"
                "            parts.append(segment)\n"
                "    return '/'.join(parts) if parts else '.'\n"
            ),
            [
                "assert normalize_posix_subpath('a//b/./c/../d') == 'a/b/d'",
                "try:\n    normalize_posix_subpath('../secret')\n    raise AssertionError('expected ValueError')\nexcept ValueError:\n    pass",
            ],
            [
                "assert normalize_posix_subpath('./a/..') == '.'",
                "assert normalize_posix_subpath('') == '.'",
                "try:\n    normalize_posix_subpath('a/../../b')\n    raise AssertionError('expected ValueError')\nexcept ValueError:\n    pass",
            ],
        ),
        (
            'parse_semicolon_kv',
            False,
            "Parse semicolon-separated key=value pairs, trimming whitespace around keys and values, ignoring blank segments, and keeping the first occurrence when a key repeats. Raise ValueError on any non-empty segment missing '='.",
            (
                "def parse_semicolon_kv(text):\n"
                "    result = {}\n"
                "    for raw in text.split(';'):\n"
                "        item = raw.strip()\n"
                "        if not item:\n"
                "            continue\n"
                "        if '=' not in item:\n"
                "            raise ValueError('missing equals')\n"
                "        key, value = item.split('=', 1)\n"
                "        result[key.strip()] = value.strip()\n"
                "    return result\n"
            ),
            (
                "def parse_semicolon_kv(text):\n"
                "    result = {}\n"
                "    for raw in text.split(';'):\n"
                "        item = raw.strip()\n"
                "        if not item:\n"
                "            continue\n"
                "        if '=' not in item:\n"
                "            raise ValueError('missing equals')\n"
                "        key, value = item.split('=', 1)\n"
                "        result.setdefault(key.strip(), value.strip())\n"
                "    return result\n"
            ),
            [
                "assert parse_semicolon_kv(' host = app ; host = other ; port=8080 ') == {'host': 'app', 'port': '8080'}",
                "assert parse_semicolon_kv(' ; a=1 ; ') == {'a': '1'}",
            ],
            [
                "assert parse_semicolon_kv('token=a=b;token=c') == {'token': 'a=b'}",
                "assert parse_semicolon_kv('') == {}",
                "try:\n    parse_semicolon_kv('a=1;bad')\n    raise AssertionError('expected ValueError')\nexcept ValueError:\n    pass",
            ],
        ),
        (
            'evaluate_postfix_tokens',
            True,
            "Evaluate space-separated Reverse Polish postfix tokens supporting integer literals and '+', '-', '*', '//'. Preserve operand order for subtraction and floor division (a - b, a // b).",
            (
                "def evaluate_postfix_tokens(expr):\n"
                "    stack = []\n"
                "    for tok in expr.split():\n"
                "        if tok in ('+', '-', '*', '//'):\n"
                "            a = stack.pop()\n"
                "            b = stack.pop()\n"
                "            if tok == '+':\n"
                "                stack.append(a + b)\n"
                "            elif tok == '-':\n"
                "                stack.append(a - b)\n"
                "            elif tok == '*':\n"
                "                stack.append(a * b)\n"
                "            else:\n"
                "                stack.append(a // b)\n"
                "        else:\n"
                "            stack.append(int(tok))\n"
                "    return stack[-1]\n"
            ),
            (
                "def evaluate_postfix_tokens(expr):\n"
                "    stack = []\n"
                "    for tok in expr.split():\n"
                "        if tok in ('+', '-', '*', '//'):\n"
                "            b = stack.pop()\n"
                "            a = stack.pop()\n"
                "            if tok == '+':\n"
                "                stack.append(a + b)\n"
                "            elif tok == '-':\n"
                "                stack.append(a - b)\n"
                "            elif tok == '*':\n"
                "                stack.append(a * b)\n"
                "            else:\n"
                "                stack.append(a // b)\n"
                "        else:\n"
                "            stack.append(int(tok))\n"
                "    return stack[-1]\n"
            ),
            [
                "assert evaluate_postfix_tokens('10 3 -') == 7",
                "assert evaluate_postfix_tokens('20 4 //') == 5",
            ],
            [
                "assert evaluate_postfix_tokens('5 1 2 + 4 * + 3 -') == 14",
                "assert evaluate_postfix_tokens('-9 2 //') == -5",
                "assert evaluate_postfix_tokens('42') == 42",
            ],
        ),
        (
            'decode_varint_bytes',
            False,
            "Decode one unsigned LEB128 varint from the start of a byte sequence, returning (value, bytes_consumed). Raise ValueError if the input ends before a terminating byte (< 0x80).",
            (
                "def decode_varint_bytes(data):\n"
                "    value = 0\n"
                "    shift = 0\n"
                "    for index, byte in enumerate(data):\n"
                "        value |= (byte & 0x7F) << shift\n"
                "        if not (byte & 0x80):\n"
                "            return value, index\n"
                "        shift += 7\n"
                "    raise ValueError('truncated varint')\n"
            ),
            (
                "def decode_varint_bytes(data):\n"
                "    value = 0\n"
                "    shift = 0\n"
                "    for index, byte in enumerate(data):\n"
                "        value |= (byte & 0x7F) << shift\n"
                "        if not (byte & 0x80):\n"
                "            return value, index + 1\n"
                "        shift += 7\n"
                "    raise ValueError('truncated varint')\n"
            ),
            [
                "assert decode_varint_bytes(b'\\xac\\x02\\xff') == (300, 2)",
                "assert decode_varint_bytes(b'\\x05') == (5, 1)",
            ],
            [
                "assert decode_varint_bytes(b'\\x00') == (0, 1)",
                "assert decode_varint_bytes(b'\\x80\\x80\\x01') == (16384, 3)",
                "try:\n    decode_varint_bytes(b'\\x81')\n    raise AssertionError('expected ValueError')\nexcept ValueError:\n    pass",
            ],
        ),
        (
            'reconcile_ledger_deltas',
            True,
            "Apply (account, delta) ledger entries starting from an opening balance dict without mutating the input, clamping any account balance that would drop below zero to 0.",
            (
                "def reconcile_ledger_deltas(opening, entries):\n"
                "    balances = dict(opening)\n"
                "    for account, delta in entries:\n"
                "        updated = balances.get(account, 0) + delta\n"
                "        balances[account] = updated\n"
                "    return balances\n"
            ),
            (
                "def reconcile_ledger_deltas(opening, entries):\n"
                "    balances = dict(opening)\n"
                "    for account, delta in entries:\n"
                "        updated = balances.get(account, 0) + delta\n"
                "        balances[account] = max(0, updated)\n"
                "    return balances\n"
            ),
            [
                "assert reconcile_ledger_deltas({'alice': 10}, [('alice', -15), ('alice', 4)]) == {'alice': 4}",
                "assert reconcile_ledger_deltas({}, [('bob', 7)]) == {'bob': 7}",
            ],
            [
                "assert reconcile_ledger_deltas({'x': 5}, [('x', -5)]) == {'x': 0}",
                "assert reconcile_ledger_deltas({'x': 3}, [('y', -4), ('y', 2)]) == {'x': 3, 'y': 2}",
                "orig = {'a': 10}\n_ = reconcile_ledger_deltas(orig, [('a', 5)])\nassert orig == {'a': 10}",
            ],
        ),
        (
            'bucket_histogram_edges',
            False,
            "Given sorted ascending bin boundaries edges of length k+1, return the index i (0 <= i < k) such that edges[i] <= value < edges[i+1], except the last bin includes edges[-1]. Return None if value is outside [edges[0], edges[-1]].",
            (
                "def bucket_histogram_edges(value, edges):\n"
                "    if len(edges) < 2 or value < edges[0] or value >= edges[-1]:\n"
                "        return None\n"
                "    for i in range(len(edges) - 1):\n"
                "        if value < edges[i + 1]:\n"
                "            return i\n"
                "    return len(edges) - 2\n"
            ),
            (
                "def bucket_histogram_edges(value, edges):\n"
                "    if len(edges) < 2 or value < edges[0] or value > edges[-1]:\n"
                "        return None\n"
                "    for i in range(len(edges) - 1):\n"
                "        if value < edges[i + 1]:\n"
                "            return i\n"
                "    return len(edges) - 2\n"
            ),
            [
                "assert bucket_histogram_edges(10, [0, 5, 10]) == 1",
                "assert bucket_histogram_edges(5, [0, 5, 10]) == 1",
            ],
            [
                "assert bucket_histogram_edges(0, [0, 5, 10]) == 0",
                "assert bucket_histogram_edges(11, [0, 5, 10]) is None",
                "assert bucket_histogram_edges(-1, [0, 5, 10]) is None",
            ],
        ),
        (
            'compact_sparse_offsets',
            False,
            "Coalesce sorted or unsorted (offset, length) byte spans with length > 0 into minimal sorted non-overlapping (offset, length) spans, merging adjacent or overlapping spans.",
            (
                "def compact_sparse_offsets(spans):\n"
                "    active = sorted((start, length) for start, length in spans if length > 0)\n"
                "    if not active:\n"
                "        return []\n"
                "    merged = [active[0]]\n"
                "    for start, length in active[1:]:\n"
                "        prev_start, prev_len = merged[-1]\n"
                "        prev_end = prev_start + prev_len\n"
                "        if start < prev_end:\n"
                "            merged[-1] = (prev_start, max(prev_end, start + length) - prev_start)\n"
                "        else:\n"
                "            merged.append((start, length))\n"
                "    return merged\n"
            ),
            (
                "def compact_sparse_offsets(spans):\n"
                "    active = sorted((start, length) for start, length in spans if length > 0)\n"
                "    if not active:\n"
                "        return []\n"
                "    merged = [active[0]]\n"
                "    for start, length in active[1:]:\n"
                "        prev_start, prev_len = merged[-1]\n"
                "        prev_end = prev_start + prev_len\n"
                "        if start <= prev_end:\n"
                "            merged[-1] = (prev_start, max(prev_end, start + length) - prev_start)\n"
                "        else:\n"
                "            merged.append((start, length))\n"
                "    return merged\n"
            ),
            [
                "assert compact_sparse_offsets([(0, 4), (4, 3)]) == [(0, 7)]",
                "assert compact_sparse_offsets([(10, 2), (2, 0)]) == [(10, 2)]",
            ],
            [
                "assert compact_sparse_offsets([(5, 4), (1, 6)]) == [(1, 8)]",
                "assert compact_sparse_offsets([(1, 2), (10, 3)]) == [(1, 2), (10, 3)]",
                "assert compact_sparse_offsets([]) == []",
            ],
        ),
        (
            'compute_backoff_schedule',
            True,
            "Return a list of attempts retry delays starting from base, doubling each step (base * 2**i), each capped at cap, and returning [] if attempts <= 0.",
            (
                "def compute_backoff_schedule(attempts, base, cap):\n"
                "    if attempts <= 0:\n"
                "        return []\n"
                "    delays = []\n"
                "    for i in range(attempts):\n"
                "        delays.append(max(cap, base * (2 ** i)))\n"
                "    return delays\n"
            ),
            (
                "def compute_backoff_schedule(attempts, base, cap):\n"
                "    if attempts <= 0:\n"
                "        return []\n"
                "    delays = []\n"
                "    for i in range(attempts):\n"
                "        delays.append(min(cap, base * (2 ** i)))\n"
                "    return delays\n"
            ),
            [
                "assert compute_backoff_schedule(4, 2, 10) == [2, 4, 8, 10]",
                "assert compute_backoff_schedule(0, 2, 10) == []",
            ],
            [
                "assert compute_backoff_schedule(3, 5, 4) == [4, 4, 4]",
                "assert compute_backoff_schedule(1, 3, 10) == [3]",
                "assert compute_backoff_schedule(-2, 1, 5) == []",
            ],
        ),
    ]


def _multiturn_specs():
    return [
        (
            'normalize_posix_subpath',
            'subpath/canon.py',
            (
                "Repair subpath/canon.py. join_posix_subpath(base, child) should join a normalized relative POSIX base directory "
                "and child subpath. If child starts with '/', reset to root before normalizing '.' and '..'; otherwise start from base. "
                "Raise ValueError if '..' escapes root; return '.' when empty. "
                "Inspect subpath/canon.py and run tests to observe the failure, edit the defect, re-run tests to confirm, and return final."
            ),
            (
                "def join_posix_subpath(base, child):\n"
                "    parts = [p for p in base.split('/') if p and p != '.']\n"
                "    for seg in child.split('/'):\n"
                "        if not seg or seg == '.':\n"
                "            continue\n"
                "        if seg == '..':\n"
                "            if not parts:\n"
                "                raise ValueError('escapes root')\n"
                "            parts.pop()\n"
                "        else:\n"
                "            parts.append(seg)\n"
                "    return '/'.join(parts) if parts else '.'\n"
            ),
            (
                "def join_posix_subpath(base, child):\n"
                "    parts = [] if child.startswith('/') else [p for p in base.split('/') if p and p != '.']\n"
                "    for seg in child.split('/'):\n"
                "        if not seg or seg == '.':\n"
                "            continue\n"
                "        if seg == '..':\n"
                "            if not parts:\n"
                "                raise ValueError('escapes root')\n"
                "            parts.pop()\n"
                "        else:\n"
                "            parts.append(seg)\n"
                "    return '/'.join(parts) if parts else '.'\n"
            ),
            [
                "assert join_posix_subpath('a/b', '/c/d') == 'c/d'",
                "assert join_posix_subpath('a/b', '../c') == 'a/c'",
            ],
            [
                "assert join_posix_subpath('.', 'x/./y') == 'x/y'",
                "assert join_posix_subpath('a/b', '/') == '.'",
                "try:\n    join_posix_subpath('a', '../../z')\n    raise AssertionError('expected ValueError')\nexcept ValueError:\n    pass",
            ],
        ),
        (
            'parse_semicolon_kv',
            'kv/parser.py',
            (
                "Repair kv/parser.py. parse_semicolon_flags(line) should parse semicolon-separated entries into a dict where "
                "'key=value' maps key to value string (preserving '=' inside value), bare 'flag' maps flag to True, surrounding whitespace "
                "is trimmed, blank segments are skipped, and empty keys raise ValueError. "
                "Inspect kv/parser.py and run tests to observe the failure, edit the defect, re-run tests to confirm, and return final."
            ),
            (
                "def parse_semicolon_flags(line):\n"
                "    out = {}\n"
                "    for chunk in line.split(';'):\n"
                "        item = chunk.strip()\n"
                "        if not item:\n"
                "            continue\n"
                "        if '=' in item:\n"
                "            k, v = item.split('=')\n"
                "            key = k.strip()\n"
                "            if not key:\n"
                "                raise ValueError('empty key')\n"
                "            out[key] = v.strip()\n"
                "        else:\n"
                "            out[item] = True\n"
                "    return out\n"
            ),
            (
                "def parse_semicolon_flags(line):\n"
                "    out = {}\n"
                "    for chunk in line.split(';'):\n"
                "        item = chunk.strip()\n"
                "        if not item:\n"
                "            continue\n"
                "        if '=' in item:\n"
                "            k, v = item.split('=', 1)\n"
                "            key = k.strip()\n"
                "            if not key:\n"
                "                raise ValueError('empty key')\n"
                "            out[key] = v.strip()\n"
                "        else:\n"
                "            out[item] = True\n"
                "    return out\n"
            ),
            [
                "assert parse_semicolon_flags('sig=a=b;dry_run') == {'sig': 'a=b', 'dry_run': True}",
                "assert parse_semicolon_flags(' mode = fast ; ') == {'mode': 'fast'}",
            ],
            [
                "assert parse_semicolon_flags('k=x==y;flag') == {'k': 'x==y', 'flag': True}",
                "assert parse_semicolon_flags('') == {}",
                "try:\n    parse_semicolon_flags('=1')\n    raise AssertionError('expected ValueError')\nexcept ValueError:\n    pass",
            ],
        ),
        (
            'evaluate_postfix_tokens',
            'calc/postfix.py',
            (
                "Repair calc/postfix.py. eval_postfix_with_unary(expr) should evaluate space-separated Reverse Polish postfix tokens "
                "supporting integers, binary '+', '-', '*', and unary 'neg' (which negates the top stack item). "
                "Inspect calc/postfix.py and run tests to observe the failure, edit the defect, re-run tests to confirm, and return final."
            ),
            (
                "def eval_postfix_with_unary(expr):\n"
                "    stack = []\n"
                "    for tok in expr.split():\n"
                "        if tok == 'neg':\n"
                "            stack[-1] = stack[-1]\n"
                "        elif tok in ('+', '-', '*'):\n"
                "            b = stack.pop()\n"
                "            a = stack.pop()\n"
                "            if tok == '+':\n"
                "                stack.append(a + b)\n"
                "            elif tok == '-':\n"
                "                stack.append(a - b)\n"
                "            else:\n"
                "                stack.append(a * b)\n"
                "        else:\n"
                "            stack.append(int(tok))\n"
                "    return stack[-1]\n"
            ),
            (
                "def eval_postfix_with_unary(expr):\n"
                "    stack = []\n"
                "    for tok in expr.split():\n"
                "        if tok == 'neg':\n"
                "            stack[-1] = -stack[-1]\n"
                "        elif tok in ('+', '-', '*'):\n"
                "            b = stack.pop()\n"
                "            a = stack.pop()\n"
                "            if tok == '+':\n"
                "                stack.append(a + b)\n"
                "            elif tok == '-':\n"
                "                stack.append(a - b)\n"
                "            else:\n"
                "                stack.append(a * b)\n"
                "        else:\n"
                "            stack.append(int(tok))\n"
                "    return stack[-1]\n"
            ),
            [
                "assert eval_postfix_with_unary('5 neg 2 +') == -3",
                "assert eval_postfix_with_unary('3 4 *') == 12",
            ],
            [
                "assert eval_postfix_with_unary('7 neg neg') == 7",
                "assert eval_postfix_with_unary('10 2 neg -') == 12",
                "assert eval_postfix_with_unary('0 neg') == 0",
            ],
        ),
        (
            'decode_varint_bytes',
            'wire/varint.py',
            (
                "Repair wire/varint.py. encode_varint_bytes(n) should encode a nonnegative integer n into unsigned LEB128 varint bytes, "
                "setting the 0x80 continuation bit on all bytes except the last. Raise ValueError if n < 0. "
                "Inspect wire/varint.py and run tests to observe the failure, edit the defect, re-run tests to confirm, and return final."
            ),
            (
                "def encode_varint_bytes(n):\n"
                "    if n < 0:\n"
                "        raise ValueError('negative integer')\n"
                "    out = bytearray()\n"
                "    while n >= 0x80:\n"
                "        out.append(n & 0x7F)\n"
                "        n >>= 7\n"
                "    out.append(n)\n"
                "    return bytes(out)\n"
            ),
            (
                "def encode_varint_bytes(n):\n"
                "    if n < 0:\n"
                "        raise ValueError('negative integer')\n"
                "    out = bytearray()\n"
                "    while n >= 0x80:\n"
                "        out.append((n & 0x7F) | 0x80)\n"
                "        n >>= 7\n"
                "    out.append(n)\n"
                "    return bytes(out)\n"
            ),
            [
                "assert encode_varint_bytes(300) == b'\\xac\\x02'",
                "assert encode_varint_bytes(0) == b'\\x00'",
            ],
            [
                "assert encode_varint_bytes(127) == b'\\x7f'",
                "assert encode_varint_bytes(128) == b'\\x80\\x01'",
                "assert encode_varint_bytes(16384) == b'\\x80\\x80\\x01'",
                "try:\n    encode_varint_bytes(-1)\n    raise AssertionError('expected ValueError')\nexcept ValueError:\n    pass",
            ],
        ),
        (
            'reconcile_ledger_deltas',
            'books/ledger.py',
            (
                "Repair books/ledger.py. net_ledger_summary(entries) should sum signed (account, delta) entries per account "
                "and omit any account whose final net delta is 0. "
                "Inspect books/ledger.py and run tests to observe the failure, edit the defect, re-run tests to confirm, and return final."
            ),
            (
                "def net_ledger_summary(entries):\n"
                "    totals = {}\n"
                "    for account, delta in entries:\n"
                "        totals[account] = totals.get(account, 0) + delta\n"
                "    return totals\n"
            ),
            (
                "def net_ledger_summary(entries):\n"
                "    totals = {}\n"
                "    for account, delta in entries:\n"
                "        totals[account] = totals.get(account, 0) + delta\n"
                "    return {k: v for k, v in totals.items() if v != 0}\n"
            ),
            [
                "assert net_ledger_summary([('a', 5), ('a', -5), ('b', 3)]) == {'b': 3}",
                "assert net_ledger_summary([('x', 2), ('x', 4)]) == {'x': 6}",
            ],
            [
                "assert net_ledger_summary([]) == {}",
                "assert net_ledger_summary([('a', -2), ('a', 2)]) == {}",
                "assert net_ledger_summary([('a', -3), ('b', 0)]) == {'a': -3}",
            ],
        ),
        (
            'bucket_histogram_edges',
            'stats/histogram.py',
            (
                "Repair stats/histogram.py. count_histogram_bins(values, edges) should count values into bins defined by sorted edges "
                "(edges[i] <= v < edges[i+1], with edges[-1] included in the final bin), ignoring values outside [edges[0], edges[-1]]. "
                "Inspect stats/histogram.py and run tests to observe the failure, edit the defect, re-run tests to confirm, and return final."
            ),
            (
                "def count_histogram_bins(values, edges):\n"
                "    counts = [0] * (len(edges) - 1)\n"
                "    for v in values:\n"
                "        if v < edges[0] or v > edges[-1]:\n"
                "            continue\n"
                "        if v == edges[-1]:\n"
                "            counts[-1] += 1\n"
                "            continue\n"
                "        for i in range(len(edges) - 1):\n"
                "            if edges[i] <= v <= edges[i + 1]:\n"
                "                counts[i] += 1\n"
                "                break\n"
                "    return counts\n"
            ),
            (
                "def count_histogram_bins(values, edges):\n"
                "    counts = [0] * (len(edges) - 1)\n"
                "    for v in values:\n"
                "        if v < edges[0] or v > edges[-1]:\n"
                "            continue\n"
                "        if v == edges[-1]:\n"
                "            counts[-1] += 1\n"
                "            continue\n"
                "        for i in range(len(edges) - 1):\n"
                "            if edges[i] <= v < edges[i + 1]:\n"
                "                counts[i] += 1\n"
                "                break\n"
                "    return counts\n"
            ),
            [
                "assert count_histogram_bins([0, 5, 10, 12], [0, 5, 10]) == [1, 2]",
                "assert count_histogram_bins([], [0, 5, 10]) == [0, 0]",
            ],
            [
                "assert count_histogram_bins([5, 5, 10], [0, 5, 10]) == [0, 3]",
                "assert count_histogram_bins([-1, 0, 4, 5, 10, 11], [0, 5, 10]) == [2, 2]",
                "assert count_histogram_bins([3], [0, 5]) == [1]",
            ],
        ),
        (
            'compact_sparse_offsets',
            'index/offsets.py',
            (
                "Repair index/offsets.py. sparse_covered_bytes(spans) should return the total unique bytes covered by "
                "(offset, length) spans with nonnegative offset and length > 0 without double-counting overlapping or nested spans. "
                "Inspect index/offsets.py and run tests to observe the failure, edit the defect, re-run tests to confirm, and return final."
            ),
            (
                "def sparse_covered_bytes(spans):\n"
                "    active = sorted((start, length) for start, length in spans if length > 0)\n"
                "    total = 0\n"
                "    cursor = 0\n"
                "    for start, length in active:\n"
                "        end = start + length\n"
                "        total += end - max(cursor, start)\n"
                "        cursor = max(cursor, end)\n"
                "    return total\n"
            ),
            (
                "def sparse_covered_bytes(spans):\n"
                "    active = sorted((start, length) for start, length in spans if length > 0)\n"
                "    total = 0\n"
                "    cursor = 0\n"
                "    for start, length in active:\n"
                "        end = start + length\n"
                "        total += max(0, end - max(cursor, start))\n"
                "        cursor = max(cursor, end)\n"
                "    return total\n"
            ),
            [
                "assert sparse_covered_bytes([(0, 10), (2, 3)]) == 10",
                "assert sparse_covered_bytes([(1, 4), (3, 5)]) == 7",
            ],
            [
                "assert sparse_covered_bytes([]) == 0",
                "assert sparse_covered_bytes([(5, 0), (5, 2)]) == 2",
                "assert sparse_covered_bytes([(10, 4), (0, 2), (1, 3)]) == 8",
            ],
        ),
        (
            'compute_backoff_schedule',
            'retry/backoff.py',
            (
                "Repair retry/backoff.py. total_backoff_budget(attempts, base, cap) should return the sum of capped exponential "
                "delays across attempts steps (base * 2**i capped at cap), returning 0 if attempts <= 0. "
                "Inspect retry/backoff.py and run tests to observe the failure, edit the defect, re-run tests to confirm, and return final."
            ),
            (
                "def total_backoff_budget(attempts, base, cap):\n"
                "    if attempts <= 0:\n"
                "        return 0\n"
                "    total = 0\n"
                "    delay = base\n"
                "    for _ in range(attempts):\n"
                "        total += min(cap, delay)\n"
                "        delay += base\n"
                "    return total\n"
            ),
            (
                "def total_backoff_budget(attempts, base, cap):\n"
                "    if attempts <= 0:\n"
                "        return 0\n"
                "    total = 0\n"
                "    delay = base\n"
                "    for _ in range(attempts):\n"
                "        total += min(cap, delay)\n"
                "        delay *= 2\n"
                "    return total\n"
            ),
            [
                "assert total_backoff_budget(4, 2, 10) == 24",
                "assert total_backoff_budget(0, 2, 10) == 0",
            ],
            [
                "assert total_backoff_budget(3, 3, 5) == 13",
                "assert total_backoff_budget(1, 7, 10) == 7",
                "assert total_backoff_budget(-1, 2, 10) == 0",
            ],
        ),
    ]


def _synthesis_specs():
    def task(name, sig, desc, reference, tests, extra):
        prompt = (
            f"{desc}\n\nImplement these exact Python interfaces:\n{sig}\nReturn Python code only."
        )
        return {
            'id': 'synth/' + name,
            'family': name,
            'entry_point': name,
            'signature': sig,
            'prompt': prompt,
            'reference': reference,
            'tests': tests,
            'extra_tests': extra,
        }

    return [
        task(
            'zig_zag_encode_int',
            'def zig_zag_encode_int(n):',
            'Map a signed integer n to its non-negative ZigZag integer encoding (0->0, -1->1, 1->2, -2->3, 2->4, ...).',
            'def zig_zag_encode_int(n):\n    return 2 * n if n >= 0 else -2 * n - 1\n',
            ['assert zig_zag_encode_int(0) == 0', 'assert zig_zag_encode_int(-1) == 1', 'assert zig_zag_encode_int(1) == 2'],
            ['assert zig_zag_encode_int(-2) == 3', 'assert zig_zag_encode_int(100) == 200', 'assert zig_zag_encode_int(-100) == 199'],
        ),
        task(
            'kahn_stage_layers',
            'def kahn_stage_layers(num_nodes, edges):',
            'Given num_nodes (0..num_nodes-1) and directed dependency pairs (src, dst) where src precedes dst, return topological peel layers where each layer is the sorted list of nodes whose remaining indegree is 0. Raise ValueError if a cycle exists.',
            (
                'def kahn_stage_layers(num_nodes, edges):\n'
                '    adj = [set() for _ in range(num_nodes)]\n'
                '    indeg = [0] * num_nodes\n'
                '    for u, v in set(tuple(e) for e in edges):\n'
                '        adj[u].add(v)\n'
                '        indeg[v] += 1\n'
                '    layer = sorted(i for i in range(num_nodes) if indeg[i] == 0)\n'
                '    layers = []\n'
                '    seen = 0\n'
                '    while layer:\n'
                '        layers.append(layer)\n'
                '        seen += len(layer)\n'
                '        nxt = []\n'
                '        for u in layer:\n'
                '            for v in adj[u]:\n'
                '                indeg[v] -= 1\n'
                '                if indeg[v] == 0:\n'
                '                    nxt.append(v)\n'
                '        layer = sorted(nxt)\n'
                '    if seen != num_nodes:\n'
                "        raise ValueError('cycle detected')\n"
                '    return layers\n'
            ),
            ['assert kahn_stage_layers(4, [(0, 1), (0, 2), (1, 3), (2, 3)]) == [[0], [1, 2], [3]]', 'assert kahn_stage_layers(0, []) == []'],
            [
                'assert kahn_stage_layers(3, []) == [[0, 1, 2]]',
                "try:\n    kahn_stage_layers(2, [(0, 1), (1, 0)])\n    raise AssertionError('expected ValueError')\nexcept ValueError:\n    pass",
            ],
        ),
        task(
            'balanced_delimiter_depth',
            'def balanced_delimiter_depth(text):',
            "Ignore characters other than '()[]{}'. Return the maximum nesting depth if brackets are properly balanced (0 when none), or -1 if unbalanced or mismatched.",
            (
                'def balanced_delimiter_depth(text):\n'
                "    pairs = {')': '(', ']': '[', '}': '{'}\n"
                '    stack = []\n'
                '    best = 0\n'
                '    for ch in text:\n'
                "        if ch in '([{':\n"
                '            stack.append(ch)\n'
                '            if len(stack) > best:\n'
                '                best = len(stack)\n'
                '        elif ch in pairs:\n'
                '            if not stack or stack[-1] != pairs[ch]:\n'
                '                return -1\n'
                '            stack.pop()\n'
                '    return -1 if stack else best\n'
            ),
            ["assert balanced_delimiter_depth('([{}])') == 3", "assert balanced_delimiter_depth('(]') == -1"],
            ["assert balanced_delimiter_depth('plain') == 0", "assert balanced_delimiter_depth('()[]{}') == 1", "assert balanced_delimiter_depth('((())') == -1", "assert balanced_delimiter_depth(')(') == -1"],
        ),
        task(
            'spiral_matrix_walk',
            'def spiral_matrix_walk(matrix):',
            'Return all elements of a rectangular 2D list in clockwise spiral order. Return [] if the matrix has no elements.',
            (
                'def spiral_matrix_walk(matrix):\n'
                '    if not matrix or not matrix[0]:\n'
                '        return []\n'
                '    top, bottom = 0, len(matrix) - 1\n'
                '    left, right = 0, len(matrix[0]) - 1\n'
                '    out = []\n'
                '    while top <= bottom and left <= right:\n'
                '        for c in range(left, right + 1):\n'
                '            out.append(matrix[top][c])\n'
                '        top += 1\n'
                '        for r in range(top, bottom + 1):\n'
                '            out.append(matrix[r][right])\n'
                '        right -= 1\n'
                '        if top <= bottom:\n'
                '            for c in range(right, left - 1, -1):\n'
                '                out.append(matrix[bottom][c])\n'
                '            bottom -= 1\n'
                '        if left <= right:\n'
                '            for r in range(bottom, top - 1, -1):\n'
                '                out.append(matrix[r][left])\n'
                '            left += 1\n'
                '    return out\n'
            ),
            ['assert spiral_matrix_walk([[1, 2, 3], [4, 5, 6], [7, 8, 9]]) == [1, 2, 3, 6, 9, 8, 7, 4, 5]', 'assert spiral_matrix_walk([]) == []'],
            ['assert spiral_matrix_walk([[1, 2, 3, 4]]) == [1, 2, 3, 4]', 'assert spiral_matrix_walk([[1], [2], [3]]) == [1, 2, 3]', 'assert spiral_matrix_walk([[]]) == []'],
        ),
        task(
            'levenshtein_edit_steps',
            'def levenshtein_edit_steps(a, b):',
            'Return the minimum Levenshtein edit distance (single-character insert, delete, or substitute) between strings a and b.',
            (
                'def levenshtein_edit_steps(a, b):\n'
                '    dp = list(range(len(b) + 1))\n'
                '    for i, ca in enumerate(a, 1):\n'
                '        nxt = [i]\n'
                '        for j, cb in enumerate(b, 1):\n'
                '            cost = 0 if ca == cb else 1\n'
                '            nxt.append(min(nxt[-1] + 1, dp[j] + 1, dp[j - 1] + cost))\n'
                '        dp = nxt\n'
                '    return dp[-1]\n'
            ),
            ["assert levenshtein_edit_steps('kitten', 'sitting') == 3", "assert levenshtein_edit_steps('', 'abc') == 3"],
            ["assert levenshtein_edit_steps('', '') == 0", "assert levenshtein_edit_steps('flaw', 'lawn') == 2", "assert levenshtein_edit_steps('same', 'same') == 0"],
        ),
        task(
            'radix_lsb_sort',
            'def radix_lsb_sort(values):',
            'Return a new list containing non-negative integers sorted ascending using base-10 least-significant-digit radix sort without mutating values.',
            (
                'def radix_lsb_sort(values):\n'
                '    if not values:\n'
                '        return []\n'
                '    arr = list(values)\n'
                '    peak = max(arr)\n'
                '    exp = 1\n'
                '    while peak // exp > 0:\n'
                '        buckets = [[] for _ in range(10)]\n'
                '        for x in arr:\n'
                '            buckets[(x // exp) % 10].append(x)\n'
                '        arr = [x for b in buckets for x in b]\n'
                '        exp *= 10\n'
                '    return arr\n'
            ),
            ['assert radix_lsb_sort([170, 45, 75, 90, 802, 24, 2, 66]) == [2, 24, 45, 66, 75, 90, 170, 802]', 'assert radix_lsb_sort([]) == []'],
            ['assert radix_lsb_sort([0, 0, 5, 1]) == [0, 0, 1, 5]', 'orig = [9, 3, 1]\nassert radix_lsb_sort(orig) == [1, 3, 9] and orig == [9, 3, 1]'],
        ),
        task(
            'sliding_window_maximum',
            'def sliding_window_maximum(nums, k):',
            'Return the maximum value for every contiguous window of length k in nums. Return [] if nums is empty, k <= 0, or k > len(nums).',
            (
                'from collections import deque\n\n'
                'def sliding_window_maximum(nums, k):\n'
                '    if k <= 0 or k > len(nums):\n'
                '        return []\n'
                '    dq = deque()\n'
                '    out = []\n'
                '    for i, val in enumerate(nums):\n'
                '        while dq and dq[0] <= i - k:\n'
                '            dq.popleft()\n'
                '        while dq and nums[dq[-1]] <= val:\n'
                '            dq.pop()\n'
                '        dq.append(i)\n'
                '        if i >= k - 1:\n'
                '            out.append(nums[dq[0]])\n'
                '    return out\n'
            ),
            ['assert sliding_window_maximum([1, 3, -1, -3, 5, 3, 6, 7], 3) == [3, 3, 5, 5, 6, 7]', 'assert sliding_window_maximum([], 2) == []'],
            ['assert sliding_window_maximum([4, 2, 1], 1) == [4, 2, 1]', 'assert sliding_window_maximum([1, 2], 3) == []', 'assert sliding_window_maximum([5, 5, 2], 2) == [5, 5]'],
        ),
        task(
            'cidr_prefix_contains',
            'def cidr_prefix_contains(ip, cidr):',
            "Given dotted IPv4 string ip and CIDR string 'a.b.c.d/prefix' (0 <= prefix <= 32), return True if ip falls inside the CIDR block, else False.",
            (
                'def cidr_prefix_contains(ip, cidr):\n'
                '    def to_int(addr):\n'
                '        val = 0\n'
                "        for part in addr.split('.'):\n"
                '            val = (val << 8) | int(part)\n'
                '        return val\n'
                "    net, bits = cidr.split('/', 1)\n"
                '    prefix = int(bits)\n'
                '    mask = 0 if prefix == 0 else ((0xFFFFFFFF << (32 - prefix)) & 0xFFFFFFFF)\n'
                '    return (to_int(ip) & mask) == (to_int(net) & mask)\n'
            ),
            ["assert cidr_prefix_contains('192.168.1.42', '192.168.1.0/24') is True", "assert cidr_prefix_contains('192.168.2.1', '192.168.1.0/24') is False"],
            ["assert cidr_prefix_contains('10.0.0.5', '0.0.0.0/0') is True", "assert cidr_prefix_contains('10.1.2.3', '10.1.2.3/32') is True", "assert cidr_prefix_contains('172.16.5.9', '172.16.4.0/23') is True"],
        ),
        task(
            'bsearch_leftmost_geq',
            'def bsearch_leftmost_geq(nums, target):',
            'Binary search sorted ascending list nums and return the smallest index i (0 <= i <= len(nums)) where nums[i] >= target, or len(nums) if all elements are smaller.',
            (
                'def bsearch_leftmost_geq(nums, target):\n'
                '    lo, hi = 0, len(nums)\n'
                '    while lo < hi:\n'
                '        mid = (lo + hi) // 2\n'
                '        if nums[mid] < target:\n'
                '            lo = mid + 1\n'
                '        else:\n'
                '            hi = mid\n'
                '    return lo\n'
            ),
            ['assert bsearch_leftmost_geq([1, 2, 2, 2, 5], 2) == 1', 'assert bsearch_leftmost_geq([1, 3, 5], 6) == 3'],
            ['assert bsearch_leftmost_geq([1, 3, 5], 0) == 0', 'assert bsearch_leftmost_geq([], 4) == 0', 'assert bsearch_leftmost_geq([2, 4, 6], 4) == 1'],
        ),
        task(
            'base32_crockford_encode',
            'def base32_crockford_encode(n):',
            "Encode non-negative integer n in uppercase Crockford Base32 using alphabet '0123456789ABCDEFGHJKMNPQRSTVWXYZ'. Return '0' for 0 and raise ValueError if n < 0.",
            (
                'def base32_crockford_encode(n):\n'
                '    if n < 0:\n'
                "        raise ValueError('negative integer')\n"
                "    alphabet = '0123456789ABCDEFGHJKMNPQRSTVWXYZ'\n"
                '    if n == 0:\n'
                "        return '0'\n"
                '    chars = []\n'
                '    while n > 0:\n'
                '        chars.append(alphabet[n & 31])\n'
                '        n >>= 5\n'
                "    return ''.join(reversed(chars))\n"
            ),
            ["assert base32_crockford_encode(0) == '0'", "assert base32_crockford_encode(1234) == '16J'"],
            [
                "assert base32_crockford_encode(31) == 'Z'",
                "assert base32_crockford_encode(32) == '10'",
                "try:\n    base32_crockford_encode(-1)\n    raise AssertionError('expected ValueError')\nexcept ValueError:\n    pass",
            ],
        ),
        task(
            'cron_field_values',
            'def cron_field_values(spec, low, high):',
            "Expand a comma-separated cron field ('*', '*/step', 'a', 'a-b', 'a-b/step') within inclusive bounds [low, high] into a sorted list of unique integers. Raise ValueError on invalid range or non-positive step.",
            (
                'def cron_field_values(spec, low, high):\n'
                '    vals = set()\n'
                "    for part in spec.split(','):\n"
                "        if '/' in part:\n"
                "            rng, step_s = part.split('/', 1)\n"
                '            step = int(step_s)\n'
                '            if step <= 0:\n'
                "                raise ValueError('bad step')\n"
                '        else:\n'
                '            rng, step = part, 1\n'
                "        if rng == '*':\n"
                '            a, b = low, high\n'
                "        elif '-' in rng:\n"
                "            a_s, b_s = rng.split('-', 1)\n"
                '            a, b = int(a_s), int(b_s)\n'
                '        else:\n'
                '            a = b = int(rng)\n'
                '        if a < low or b > high or a > b:\n'
                "            raise ValueError('out of range')\n"
                '        vals.update(range(a, b + 1, step))\n'
                '    return sorted(vals)\n'
            ),
            ["assert cron_field_values('*/15', 0, 59) == [0, 15, 30, 45]", "assert cron_field_values('1-3,5,10-14/2', 0, 20) == [1, 2, 3, 5, 10, 12, 14]"],
            [
                "assert cron_field_values('*', 1, 4) == [1, 2, 3, 4]",
                "try:\n    cron_field_values('*/0', 0, 10)\n    raise AssertionError('expected ValueError')\nexcept ValueError:\n    pass",
            ],
        ),
        task(
            'gray_code_sequence',
            'def gray_code_sequence(bits):',
            'Return the list of 2**bits integers in standard bits-bit binary reflected Gray code order for bits >= 0 (returning [0] when bits == 0). Raise ValueError if bits < 0.',
            (
                'def gray_code_sequence(bits):\n'
                '    if bits < 0:\n'
                "        raise ValueError('negative bits')\n"
                '    return [i ^ (i >> 1) for i in range(1 << bits)]\n'
            ),
            ['assert gray_code_sequence(2) == [0, 1, 3, 2]', 'assert gray_code_sequence(0) == [0]'],
            [
                'assert gray_code_sequence(1) == [0, 1]',
                'assert gray_code_sequence(3) == [0, 1, 3, 2, 6, 7, 5, 4]',
                "try:\n    gray_code_sequence(-1)\n    raise AssertionError('expected ValueError')\nexcept ValueError:\n    pass",
            ],
        ),
        task(
            'dijkstra_unit_grid',
            'def dijkstra_unit_grid(grid):',
            'Given a non-empty 2D grid of 0 (open) and 1 (blocked), return the minimum number of 4-directional steps from (0, 0) to (rows - 1, cols - 1), or -1 if blocked or unreachable.',
            (
                'from collections import deque\n\n'
                'def dijkstra_unit_grid(grid):\n'
                '    rows, cols = len(grid), len(grid[0])\n'
                '    if grid[0][0] != 0 or grid[rows - 1][cols - 1] != 0:\n'
                '        return -1\n'
                '    if rows == 1 and cols == 1:\n'
                '        return 0\n'
                '    q = deque([(0, 0, 0)])\n'
                '    seen = {(0, 0)}\n'
                '    while q:\n'
                '        r, c, d = q.popleft()\n'
                '        for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):\n'
                '            nr, nc = r + dr, c + dc\n'
                '            if 0 <= nr < rows and 0 <= nc < cols and grid[nr][nc] == 0 and (nr, nc) not in seen:\n'
                '                if nr == rows - 1 and nc == cols - 1:\n'
                '                    return d + 1\n'
                '                seen.add((nr, nc))\n'
                '                q.append((nr, nc, d + 1))\n'
                '    return -1\n'
            ),
            ['assert dijkstra_unit_grid([[0, 0, 0], [1, 1, 0], [0, 0, 0]]) == 4', 'assert dijkstra_unit_grid([[0, 1], [1, 0]]) == -1'],
            ['assert dijkstra_unit_grid([[0]]) == 0', 'assert dijkstra_unit_grid([[1]]) == -1', 'assert dijkstra_unit_grid([[0, 0], [0, 0]]) == 2'],
        ),
        task(
            'kmp_match_offsets',
            'def kmp_match_offsets(text, pattern):',
            'Return all 0-based starting indices where non-empty pattern occurs in text (including overlapping matches), or [] if pattern is empty or absent.',
            (
                'def kmp_match_offsets(text, pattern):\n'
                '    if not pattern:\n'
                '        return []\n'
                '    lps = [0] * len(pattern)\n'
                '    k = 0\n'
                '    for i in range(1, len(pattern)):\n'
                '        while k > 0 and pattern[i] != pattern[k]:\n'
                '            k = lps[k - 1]\n'
                '        if pattern[i] == pattern[k]:\n'
                '            k += 1\n'
                '            lps[i] = k\n'
                '    hits = []\n'
                '    j = 0\n'
                '    for i, ch in enumerate(text):\n'
                '        while j > 0 and ch != pattern[j]:\n'
                '            j = lps[j - 1]\n'
                '        if ch == pattern[j]:\n'
                '            j += 1\n'
                '            if j == len(pattern):\n'
                '                hits.append(i - j + 1)\n'
                '                j = lps[j - 1]\n'
                '    return hits\n'
            ),
            ["assert kmp_match_offsets('ababa', 'aba') == [0, 2]", "assert kmp_match_offsets('abc', '') == []"],
            ["assert kmp_match_offsets('aaaaa', 'aa') == [0, 1, 2, 3]", "assert kmp_match_offsets('hello', 'xyz') == []"],
        ),
        task(
            'sweep_max_concurrency',
            'def sweep_max_concurrency(spans):',
            'Given half-open [start, end) spans with start < end, return the maximum number of simultaneously active spans at any point (0 when spans is empty).',
            (
                'def sweep_max_concurrency(spans):\n'
                '    events = []\n'
                '    for start, end in spans:\n'
                '        events.append((start, 1))\n'
                '        events.append((end, -1))\n'
                '    events.sort()\n'
                '    cur = best = 0\n'
                '    for _, delta in events:\n'
                '        cur += delta\n'
                '        if cur > best:\n'
                '            best = cur\n'
                '    return best\n'
            ),
            ['assert sweep_max_concurrency([(1, 4), (2, 5), (4, 6)]) == 2', 'assert sweep_max_concurrency([]) == 0'],
            ['assert sweep_max_concurrency([(0, 10), (1, 2), (1, 3)]) == 3', 'assert sweep_max_concurrency([(0, 2), (2, 4)]) == 1'],
        ),
        task(
            'roman_to_decimal',
            'def roman_to_decimal(text):',
            'Convert an uppercase Roman numeral string (I, V, X, L, C, D, M with standard subtractive pairs) into its decimal integer value.',
            (
                'def roman_to_decimal(text):\n'
                "    vals = {'I': 1, 'V': 5, 'X': 10, 'L': 50, 'C': 100, 'D': 500, 'M': 1000}\n"
                '    total = 0\n'
                '    prev = 0\n'
                '    for ch in reversed(text):\n'
                '        cur = vals[ch]\n'
                '        total += -cur if cur < prev else cur\n'
                '        prev = cur\n'
                '    return total\n'
            ),
            ["assert roman_to_decimal('MCMXCIV') == 1994", "assert roman_to_decimal('IV') == 4"],
            ["assert roman_to_decimal('III') == 3", "assert roman_to_decimal('LVIII') == 58", "assert roman_to_decimal('CDXLIV') == 444"],
        ),
    ]


def _minimal_diff(before, after):
    left = before.splitlines(keepends=True)
    right = after.splitlines(keepends=True)
    start = 0
    while start < min(len(left), len(right)) and left[start] == right[start]:
        start += 1
    end_left = len(left)
    end_right = len(right)
    while end_left > start and end_right > start and left[end_left - 1] == right[end_right - 1]:
        end_left -= 1
        end_right -= 1
    old = ''.join(left[start:end_left])
    new = ''.join(right[start:end_right])
    assert old and before.count(old) == 1 and before.replace(old, new, 1) == after
    return old, new


def main():
    final = HERE / 'final'
    questions, qa_oracle = _build_qa()

    coding = []
    coding_oracle = []
    multiturn = []
    multiturn_oracle = []
    synthesis = []
    synthesis_oracle = []

    judge = WasmPythonJudge(WASM_RUNTIME, seconds=1, fuel=3_000_000_000, memory_mib=192, output_bytes=1400)
    try:
        for name, include_working, request, broken, correct, tests, extra in _single_edit_specs():
            old, new = _minimal_diff(broken, correct)
            bad_vis = judge.check(broken, tests)
            bad_all = judge.check(broken, tests + extra)
            good_all = judge.check(correct, tests + extra)
            assert not bad_vis['passed'] and not bad_all['passed'], (name, bad_vis, bad_all)
            assert good_all['passed'] and good_all.get('fuel_used', 0) > 0, (name, good_all)
            coding_oracle.append({
                'family': name,
                'has_working_control': include_working,
                'broken_visible_fails': not bad_vis['passed'],
                'broken_all_fails': not bad_all['passed'],
                'reference_passes': good_all['passed'],
                'broken': bad_vis,
                'reference': good_all,
            })
            coding.append({
                'id': name + '/repair', 'family': name, 'kind': 'repair', 'path': 'solution.py',
                'request': request, 'source': broken, 'tests': tests, 'extra_tests': extra,
            })
            if include_working:
                coding.append({
                    'id': name + '/working', 'family': name, 'kind': 'working', 'path': 'solution.py',
                    'request': request, 'source': correct, 'tests': tests, 'extra_tests': extra,
                })

        with tempfile.TemporaryDirectory(prefix='r12-mt-oracle-') as tmpdir:
            for index, (family, path, request, broken, correct, tests, extra) in enumerate(_multiturn_specs()):
                old, new = _minimal_diff(broken, correct)
                bad_vis = judge.check(broken, tests)
                bad_all = judge.check(broken, tests + extra)
                good_all = judge.check(correct, tests + extra)
                assert not bad_vis['passed'] and not bad_all['passed'], (family, bad_vis, bad_all)
                assert good_all['passed'] and good_all.get('fuel_used', 0) > 0, (family, good_all)

                test_file = '# Public assertions; the trusted runner supplies candidate definitions.\n' + '\n'.join(tests) + '\n'
                root = Path(tmpdir) / str(index)
                root.mkdir()
                target = root / path
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(broken.encode('utf8'))
                public_file = root / 'tests/test_public.py'
                public_file.parent.mkdir(parents=True, exist_ok=True)
                public_file.write_bytes(test_file.encode('utf8'))
                allowed = [path, 'tests/test_public.py']

                def mt_runner(workspace, _path=path, _tests=tests):
                    code = (workspace / _path).read_text(encoding='utf8')
                    res = judge.check(code, _tests)
                    stdout = 'CPython WASI public tests: ' + res['status'] + '\n' + (res.get('output') or res.get('detail') or '')
                    if not res.get('passed'):
                        diag = concise_feedback(explain_failures(judge, code, _tests))
                        if diag:
                            stdout += diag
                    return {'returncode': 0 if res.get('passed') else 1, 'stdout': stdout, 'stderr': ''}

                tools = WorkspaceTools(root, allowed_files=allowed, test_runner=mt_runner)
                script = iter([
                    wire({'tool': 'read', 'args': {'path': path}}),
                    wire({'tool': 'tests', 'args': {}}),
                    wire({'tool': 'edit', 'args': {'path': path, 'old': old, 'new': new}}),
                    wire({'tool': 'tests', 'args': {}}),
                    wire({'tool': 'final', 'args': {'answer': f'Repaired {path} and verified all public tests pass.', 'confidence': 'high', 'status': 'complete'}}),
                ])
                ep = run_episode(lambda _m, _s=script: next(_s), request, tools, ReferenceLibrary.for_workspace(root, allowed), max_actions=6)
                assert ep['stop'] == 'model_final'
                assert len(ep['events']) == 5
                assert ep['events'][1]['observation']['returncode'] == 1
                assert ep['events'][2]['observation']['ok'] is True
                assert ep['events'][3]['observation']['returncode'] == 0
                assert target.read_text(encoding='utf8') == correct
                assert public_file.read_text(encoding='utf8') == test_file

                multiturn.append({
                    'id': family + '/multiturn',
                    'family': family,
                    'path': path,
                    'request': request,
                    'source': broken,
                    'tests': tests,
                    'extra_tests': extra,
                    'test_file': test_file,
                })
                multiturn_oracle.append({
                    'id': family + '/multiturn',
                    'family': family,
                    'path': path,
                    'broken_visible_fails': not bad_vis['passed'],
                    'broken_all_fails': not bad_all['passed'],
                    'reference_passes': good_all['passed'],
                    'reference_fuel_used': good_all['fuel_used'],
                    'oracle_turns': len(ep['events']),
                    'initial_test_output': ep['events'][1]['observation']['stdout'],
                    'post_edit_test_output': ep['events'][3]['observation']['stdout'],
                })

        for spec in _synthesis_specs():
            extracted = source_from_completion(spec['reference'])
            assert extracted.strip() == spec['reference'].strip()
            stub = f"def {spec['entry_point']}(*args, **kwargs):\n    return None\n"
            bad = judge.check(stub, spec['tests'] + spec['extra_tests'])
            good = judge.check(extracted, spec['tests'] + spec['extra_tests'])
            assert not bad['passed'], (spec['id'], bad)
            assert good['passed'] and good.get('fuel_used', 0) > 0, (spec['id'], good)
            synthesis.append({
                'id': spec['id'],
                'family': spec['family'],
                'entry_point': spec['entry_point'],
                'prompt': spec['prompt'],
                'tests': spec['tests'],
                'extra_tests': spec['extra_tests'],
            })
            synthesis_oracle.append({
                'id': spec['id'],
                'family': spec['family'],
                'stub_fails': not bad['passed'],
                'reference_passes': good['passed'],
                'reference_fuel_used': good['fuel_used'],
            })
    finally:
        judge.close()

    jsonl(final / 'coding.jsonl', coding)
    jsonl(final / 'multiturn.jsonl', multiturn)
    jsonl(final / 'synthesis.jsonl', synthesis)

    source_bindings = {}
    for file in sorted(final.rglob('*')):
        if file.is_file():
            source_bindings[file.relative_to(HERE).as_posix()] = sha(file)

    write(HERE / 'ORACLE.json', {
        'question_cases': len(questions),
        'positive': sum(c['kind'] in ('project', 'python') for c in questions),
        'absent': sum(c['kind'] == 'absent' for c in questions),
        'direct': sum(c['kind'] == 'direct' for c in questions),
        'all_requested_lookups_validated': True,
        'qa_oracles': qa_oracle,
        'single_edit_cases': len(coding),
        'single_edit_repairs': sum(c['kind'] == 'repair' for c in coding),
        'single_edit_working': sum(c['kind'] == 'working' for c in coding),
        'coding_oracles': coding_oracle,
        'multiturn_cases': len(multiturn),
        'multiturn_oracles': multiturn_oracle,
        'synthesis_cases': len(synthesis),
        'synthesis_oracles': synthesis_oracle,
    })
    write(HERE / 'FROZEN.json', {
        'schema': 'orrery-r12-independent-fresh-v1',
        'files': source_bindings,
        'coding_families': [x[0] for x in _single_edit_specs()],
        'synthesis_families': [x['family'] for x in synthesis],
        'qa_scopes': ['r12-cobalt-daemon', 'r12-amber-gateway', 'r12-python-oracle-0', 'r12-python-oracle-1'],
        'policy_sha256': hashlib.sha256(POLICY.encode()).hexdigest(),
        'memory_sha256': sha(MEMORY_PATH),
        'ranker_sha256': sha(RANKER_PATH),
        'selection_rule': 'Held back until checkpoint selection. Report separately from historical regression.',
    })
    eval_seal = {
        'files': {name: sha(HERE / name) for name in ('common.py', 'evaluate_r12.py', 'audit_r12.py')},
        'frozen_data_sha256': sha(HERE / 'FROZEN.json'),
    }
    write(HERE / 'EVALUATOR-SEAL.json', eval_seal)
    print(json.dumps({
        'frozen': True,
        'questions': len(questions),
        'single_edit': len(coding),
        'multiturn': len(multiturn),
        'synthesis': len(synthesis),
        'scopes': 4,
        'oracle_passed': True,
        'frozen_sha256': eval_seal['frozen_data_sha256'],
    }))


if __name__ == '__main__':
    main()
