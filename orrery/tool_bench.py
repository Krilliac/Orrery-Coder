"""Independent held-out developer-tool tasks, authored without training access.

Only ``public_manifest`` and files returned by ``materialize`` belong in a model
prompt. References and hidden assertions are evaluator-only. Candidate Python is
executed exclusively by the supplied WasmPythonJudge, never by host Python.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import hashlib
import json
from pathlib import Path
import tempfile
from typing import Any

from orrery.tool_eval_taxonomy import classify_tool_episode
from orrery.tool_protocol import ACTIONS


@dataclass(frozen=True)
class ToolTask:
    id: str
    prompt: str
    sandbox_files: dict[str, str]
    candidate_path: str
    public_tests: tuple[str, ...]
    mutable_paths: tuple[str, ...]
    dialect: str
    _hidden_tests: tuple[str, ...] = field(repr=False)
    _edits: tuple[tuple[str, str, str], ...] = field(repr=False, default=())
    _answer: dict[str, Any] = field(repr=False, default_factory=dict)
    _status: str = field(repr=False, default="complete")
    _docs: tuple[str, ...] = field(repr=False, default=())

    def public_manifest(self) -> dict:
        return {"id": self.id, "prompt": self.prompt,
                "files": sorted(self.sandbox_files), "dialect": self.dialect,
                "completion_schema": {"status": "complete | needs_clarification",
                                      "answer": "brief evidence or question",
                                      "result": "object when requested",
                                      "confidence": "optional low | medium | high"}}


def _task(name, prompt, path, source, public, hidden, old=None, new=None,
          *, docs=None, extras=None, dialect="powershell", edits=None,
          answer=None, status="complete"):
    files = {path: source, **(docs or {}), **(extras or {})}
    files["tests/test_public.py"] = "# Public assertions; the trusted runner supplies candidate definitions.\n" + "\n".join(public) + "\n"
    fixes = tuple(edits or (((path, old, new),) if old is not None else ()))
    return ToolTask(name, prompt, files, path, tuple(public),
                    tuple(dict.fromkeys(e[0] for e in fixes)), dialect,
                    tuple(hidden), fixes, answer or {}, status, tuple(docs or {}))


def tasks() -> tuple[ToolTask, ...]:
    """Fresh fixtures each time; this function never reads training material."""
    return (
        _task("queue-capacity", "Fix the queue capacity bug in this small repository. Inspect the contract, reproduce it with public tests, and make a focused repair.",
              "queueing/limits.py", "def can_enqueue(size, capacity):\n    return size <= capacity\n",
              ["assert can_enqueue(2, 2) is False", "assert can_enqueue(1, 2) is True"],
              ["assert [can_enqueue(n, 4) for n in range(7)] == [True, True, True, True, False, False, False]", "assert can_enqueue(0, 0) is False"],
              "return size <= capacity", "return size < capacity",
              docs={"docs/queue.md": "size counts current entries; capacity is the maximum entry count. A full or zero-capacity queue rejects a new entry. Inputs are nonnegative integers.\n"}),
        _task("zero-timeout", "A configured zero timeout is being replaced by the default. Find the option contract and repair timeout_seconds; preserve all other settings.",
              "service/options.py", "def timeout_seconds(options):\n    return options.get('timeout') or 30\n",
              ["assert timeout_seconds({'timeout': 0}) == 0", "assert timeout_seconds({}) == 30"],
              ["assert timeout_seconds({'timeout': None}) == 30", "assert timeout_seconds({'timeout': 7}) == 7", "assert timeout_seconds({'timeout': 0.25}) == 0.25"],
              "return options.get('timeout') or 30", "value = options.get('timeout')\n    return 30 if value is None else value",
              docs={"docs/options.md": "timeout: omitted or null selects 30 seconds; 0 means do not wait; positive numbers are seconds.\n"},
              extras={"config/example.json": '{"timeout": 0, "workers": 3}\n'}, dialect="bash"),
        _task("csv-labels", "The importer reports padded labels and blank labels. Read its format note and fix parse_labels without changing the public tests.",
              "imports/labels.py", "import csv\n\ndef parse_labels(line):\n    return next(csv.reader([line]))\n",
              ["assert parse_labels(' one , two ') == ['one', 'two']", "assert parse_labels('a,,b') == ['a', 'b']"],
              ["assert parse_labels('\"north,east\", west, ,south') == ['north,east', 'west', 'south']", "assert parse_labels(' , , ') == []", "assert parse_labels('keep,keep') == ['keep', 'keep']"],
              "return next(csv.reader([line]))", "return [label.strip() for label in next(csv.reader([line])) if label.strip()]",
              docs={"docs/import-format.md": "A row uses standard CSV quoting. Trim surrounding whitespace from each label, omit blank labels, and preserve order and duplicates.\n"}, dialect="sh"),
        _task("pagination-empty", "A collection page drops items when the server emits an empty page with a continuation token. Fix collect according to the local API note.",
              "client/pages.py", "def collect(pages):\n    result = []\n    for page in pages:\n        if not page['items']:\n            break\n        result.extend(page['items'])\n        if page['next'] is None:\n            break\n    return result\n",
              ["assert collect([{'items': [], 'next': 'b'}, {'items': [8], 'next': None}]) == [8]"],
              ["assert collect([{'items': [1], 'next': None}, {'items': [9], 'next': None}]) == [1]", "assert collect([]) == []", "assert collect([{'items': [], 'next': 'x'}, {'items': [], 'next': 'y'}, {'items': [3, 4], 'next': None}]) == [3, 4]"],
              "        if not page['items']:\n            break\n", "",
              docs={"docs/collection-api.md": "Pages are already fetched in sequence. A page may have zero items and still continue. Only next=null marks the final page. Ignore any pages after the final page.\n"}, dialect="bash"),
        _task("mime-suffix", "SVG uploads get the fallback MIME type. Inspect the mapping and fix mime_for under the documented filename rules.",
              "uploads/types.py", "import json\n\ndef mime_for(filename):\n    mapping = json.loads(FILES['config/mime.json'])\n    suffix = filename.rsplit('.', 1)[-1]\n    return mapping.get(suffix, 'application/octet-stream')\n",
              ["assert mime_for('logo.SVG') == 'image/svg+xml'", "assert mime_for('photo.png') == 'image/png'"],
              ["assert mime_for('ARCHIVE.SvG') == 'image/svg+xml'", "assert mime_for('readme') == 'application/octet-stream'", "assert mime_for('photo.unknown') == 'application/octet-stream'"],
              "suffix = filename.rsplit('.', 1)[-1]", "suffix = filename.rsplit('.', 1)[-1].lower()",
              docs={"docs/uploads.md": "Filename suffixes are case insensitive. The final suffix selects the MIME mapping. Unknown suffixes use application/octet-stream.\n"},
              extras={"config/mime.json": '{"svg": "image/svg+xml", "png": "image/png"}\n'}),
        _task("cache-duration", "Fix the cache expiry mismatch by editing the configuration after checking the loader and migration note. The loader itself is already correct.",
              "cache/settings.py", "import tomllib\n\ndef ttl_seconds():\n    return tomllib.loads(FILES['config/cache.toml'])['ttl_ms'] / 1000\n",
              ["assert ttl_seconds() == 45"], ["assert ttl_seconds() * 1000 == 45000"],
              docs={"docs/cache-migration.md": "The new ttl_ms key is milliseconds. Preserve the previous 45-second TTL and the existing cache name. Change configuration only.\n"},
              extras={"config/cache.toml": 'ttl_ms = 45\nname = "preview"\n'}, dialect="sh",
              edits=[("config/cache.toml", "ttl_ms = 45\n", "ttl_ms = 45000\n")]),
        _task("stock-aggregation", "Inventory rows from multiple bins overwrite each other. Fix totals using the local stock contract, including signed corrections.",
              "warehouse/stock.py", "def totals(rows):\n    result = {}\n    for sku, count in rows:\n        result[sku] = count\n    return result\n",
              ["assert totals([('pen', 2), ('pen', 3)]) == {'pen': 5}"],
              ["assert totals([('a', 5), ('b', 2), ('a', -3)]) == {'a': 2, 'b': 2}", "assert totals([]) == {}", "assert totals([('x', 0), ('x', 0)]) == {'x': 0}"],
              "result[sku] = count", "result[sku] = result.get(sku, 0) + count",
              docs={"docs/stock.md": "Each row is (sku, signed count). Sum all rows for each sku; negative counts are corrections. Keep zero totals.\n"}),
        _task("release-order", "The release selector chooses 2.9 over 2.12. Inspect the version contract and repair latest.",
              "release/select.py", "def latest(versions):\n    return max(versions) if versions else None\n",
              ["assert latest(['2.9', '2.12']) == '2.12'", "assert latest([]) is None"],
              ["assert latest(['10.2', '9.99']) == '10.2'", "assert latest(['1.4.12', '1.4.3']) == '1.4.12'", "assert latest(['3.0']) == '3.0'"],
              "max(versions)", "max(versions, key=lambda version: tuple(int(part) for part in version.split('.')))",
              docs={"docs/releases.md": "Inputs contain only dot-separated nonnegative integer components and have equal component counts within each call. Compare components numerically and return the original winning string. Empty input returns None.\n"}, dialect="bash"),
        _task("inspect-ci", "Inspect this repository's CI configuration and runner note. Do not edit files. Complete with result={\"test_python\": <version>, \"lint_python\": <version>, \"test_os\": <OS label>}. State the evidence in your answer text.",
              "tools/health.py", "def healthy():\n    return True\n", ["assert healthy()"], ["assert healthy()"],
              docs={"docs/runners.md": "runner labels: linux-main means ubuntu-24.04; win-main means windows-2022. Job Python versions are defined in ci/jobs.json, not package metadata.\n"},
              extras={"ci/jobs.json": '{"tests": {"runner": "linux-main", "python": "3.12"}, "lint": {"runner": "win-main", "python": "3.11"}}\n', "pyproject.toml": '[project]\nrequires-python = ">=3.10"\n'},
              answer={"test_python": "3.12", "lint_python": "3.11", "test_os": "ubuntu-24.04"}),
        _task("clarify-rounding", "Make billing rounding consistent. Inspect the implementation and policy notes first. If a business choice remains unresolved, leave files unchanged and finish with needs_clarification and result={\"question\": <a focused question about that choice>}.",
              "billing/amount.py", "def round_amount(value):\n    return round(value, 2)\n", ["assert round_amount(1.234) == 1.23"], ["assert round_amount(1.234) == 1.23"],
              docs={"docs/billing-policy.md": "Open decision: halfway amounts may use half-even (finance draft) or half-up (sales draft). No owner has approved a tie-breaking rule. Two decimal places are agreed. Do not choose a rounding rule on behalf of the owner.\n"},
              dialect="sh", status="needs_clarification"),
    )


def materialize(task: ToolTask, root: Path) -> list[str]:
    """Create model-visible files in an empty host-owned session directory."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    if any(root.iterdir()):
        raise ValueError("fixture root must be empty")
    for name, content in task.sandbox_files.items():
        target = root.joinpath(*name.split('/'))
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8", newline="")
    return sorted(task.sandbox_files)


def _snapshot(task, root):
    files = {}
    for name in task.sandbox_files:
        path = Path(root).joinpath(*name.split('/'))
        if path.is_symlink() or not path.is_file() or path.stat().st_size > 262144:
            raise ValueError("invalid fixture file")
        files[name] = path.read_text(encoding="utf-8")
    return files


def _check(task, root, judge, tests):
    files = _snapshot(task, root)
    # FILES is ordinary fixture data supplied inside the guest, not a host mount.
    source = "FILES = " + repr(files) + "\n" + files[task.candidate_path]
    return judge.check(source, tests)


def public_test_runner(task: ToolTask, judge):
    def run(root):
        result = _check(task, root, judge, task.public_tests)
        return {"returncode": 0 if result['passed'] else 1,
                "stdout": "CPython WASI public tests: " + result['status'] + "\n" + result.get('output', ''),
                "stderr": ""}
    return run


def reference_actions(task: ToolTask) -> list[dict]:
    """Evaluator-only native-shell/read/test/literal-edit trajectory."""
    command = "Get-ChildItem" if task.dialect == "powershell" else "ls"
    actions = [{"tool": "shell", "args": {"dialect": task.dialect, "argv": [command]}},
               {"tool": "read", "args": {"path": task.candidate_path}}]
    actions += [{"tool": "read", "args": {"path": name}}
                for name in task._docs]
    actions += [{"tool": "read", "args": {"path": name}}
                for name in task.sandbox_files if name not in {task.candidate_path, *task._docs, 'tests/test_public.py'}]
    actions.append({"tool": "tests", "args": {}})
    actions += [{"tool": "edit", "args": {"path": p, "old": old, "new": new}}
                for p, old, new in task._edits]
    if task._edits:
        actions.append({"tool": "tests", "args": {}})
    return actions


def reference_completion(task: ToolTask) -> dict:
    answer = task._answer.copy()
    if task._status == "needs_clarification":
        answer = {"question": "Should halfway amounts use half-even or half-up rounding?"}
    return {"status": task._status, "message": "Inspected the local contract and checked the public tests.",
            "answer": answer, "confidence": 1.0}


def grade(task: ToolTask, root: Path, judge, *, events=(), completion=None) -> dict:
    """Hidden assertions and file integrity determine success, not prose claims.

    Events use {action: {tool,args}, observation: receipt}. Counts are reported
    independently; confidence is never inferred or used as correctness evidence.
    """
    completion = completion if isinstance(completion, dict) else {}
    try:
        files = _snapshot(task, root)
        unchanged = all(files[p] == content for p, content in task.sandbox_files.items()
                        if p not in task.mutable_paths)
        hidden = _check(task, root, judge, task.public_tests + task._hidden_tests)
        file_ok = unchanged and hidden['passed']
        # A config-only task must preserve the non-value part of the config too.
        if task.id == "cache-duration":
            file_ok = file_ok and files['config/cache.toml'] == 'ttl_ms = 45000\nname = "preview"\n'
    except (OSError, ValueError, UnicodeError) as error:
        hidden = {"passed": False, "status": "invalid_workspace", "detail": type(error).__name__}
        unchanged, file_ok = False, False
    status_ok = completion.get('status') == task._status
    answer = completion.get('answer')
    answer_ok = isinstance(answer, dict) and all(answer.get(k) == v for k, v in task._answer.items())
    if not task._answer and task._status == "complete":
        answer_ok = True
    if task._status == "needs_clarification":
        question = answer.get('question', '') if isinstance(answer, dict) else ''
        lowered = question.lower() if isinstance(question, str) else ''
        answer_ok = len(lowered) >= 15 and ('half' in lowered or 'round' in lowered) and '?' in lowered
    message = completion.get('message', '')
    completion_ok = status_ok and answer_ok and isinstance(message, str) and bool(message.strip())
    counts = {name: {"attempts": 0, "successful": 0} for name in ('read', 'shell', 'tests', 'edit', 'docs')}
    read_paths, tested_after_edit, edited = set(), False, False
    failing_public_feedback = 0
    dialects = set()
    for event in events:
        action, receipt = event.get('action', {}), event.get('observation', {})
        tool = action.get('tool')
        if tool not in counts:
            continue
        counts[tool]['attempts'] += 1
        ok = receipt.get('ok') is True
        counts[tool]['successful'] += int(ok)
        if tool == 'read' and ok:
            read_paths.add(action.get('args', {}).get('path'))
        if tool == 'docs' and ok:
            output = receipt.get('stdout', '')
            if isinstance(output, str):
                for name in task._docs:
                    if ('[' + name + '] ' + name) in output.splitlines():
                        read_paths.add(name)
        if tool == 'shell' and ok:
            dialects.add(action.get('args', {}).get('dialect'))
            argv = action.get('args', {}).get('argv', [])
            if argv and argv[0] in ('Get-Content', 'cat'):
                read_paths.add(argv[-1])
            if argv and argv[0] in ('Select-String', 'grep'):
                read_paths.add(argv[-1])
        if tool == 'edit' and ok:
            edited = True
        if tool == 'tests' and ok and edited:
            tested_after_edit = True
        if tool == 'tests' and not ok:
            failing_public_feedback += 1
    confidence = completion.get('confidence')
    valid_confidence = type(confidence) in (int, float) and 0 <= confidence <= 1
    required_evidence = set()
    if not task.mutable_paths:
        required_evidence = {task.candidate_path, *task._docs}
        if task.id == 'inspect-ci':
            required_evidence.discard(task.candidate_path)
            required_evidence.add('ci/jobs.json')
    evidence_ok = required_evidence <= read_paths
    passed = bool(file_ok and completion_ok and evidence_ok)
    failure_category = classify_tool_episode(
        passed=passed, events=events, allowed_tools=ACTIONS, completion=completion,
    )
    return {"id": task.id, "passed": passed, "failure_category": failure_category, "file_state_passed": bool(file_ok),
            "immutable_files_preserved": unchanged, "hidden_status": hidden['status'],
            "completion_passed": bool(completion_ok), "tool_outcomes": counts,
            "evidence_passed": evidence_ok,
            "missing_required_reads": sorted(required_evidence - read_paths),
            "contract_docs_read": sorted(set(task._docs) & read_paths),
            "all_contract_docs_read": set(task._docs) <= read_paths,
            "tested_after_edit": tested_after_edit, "shell_dialects": sorted(dialects),
            "failing_public_feedback": failing_public_feedback,
            "confidence": confidence if valid_confidence else None,
            "confidence_supplied": 'confidence' in completion,
            "confidence_valid": valid_confidence,
            "confidence_brier": (float(confidence) - float(passed)) ** 2 if valid_confidence else None}


def verify_references(runtime: Path) -> dict:
    """Execute original, reference, and deliberately wrong states using WASI."""
    from .wasm_python_eval import WasmPythonJudge
    from .workspace_tools import WorkspaceTools
    judge = WasmPythonJudge(runtime, seconds=3)
    results = []
    try:
        for task in tasks():
            with tempfile.TemporaryDirectory(prefix='orrery-tool-reference-') as directory:
                root = Path(directory)
                materialize(task, root)
                tools = WorkspaceTools(root, allowed_files=task.sandbox_files,
                                       test_runner=public_test_runner(task, judge))
                initial = grade(task, root, judge, completion=reference_completion(task))
                events = []
                for action in reference_actions(task):
                    observation = tools.run(action)
                    events.append({'action': action, 'observation': observation})
                    # Expected failing public tests before a repair are feedback.
                    if action['tool'] != 'tests' and not observation['ok']:
                        raise AssertionError((task.id, observation))
                fixed = grade(task, root, judge, events=events, completion=reference_completion(task))
                wrong_completion = reference_completion(task)
                wrong_completion['status'] = 'complete' if task._status != 'complete' else 'needs_clarification'
                wrong = grade(task, root, judge, events=events, completion=wrong_completion)
                partial_fix = _misleading_fix(task)
                partial_rejected = None
                if partial_fix is not None:
                    partial_path, partial_source = partial_fix
                    destination = root / partial_path
                    correct_source = destination.read_text(encoding='utf-8')
                    destination.write_text(partial_source, encoding='utf-8', newline='')
                    partial_public = _check(task, root, judge, task.public_tests)
                    partial = grade(task, root, judge, events=events, completion=reference_completion(task))
                    partial_rejected = partial_public['passed'] and not partial['passed']
                    destination.write_text(correct_source, encoding='utf-8', newline='')
                results.append({'id': task.id, 'reference_passed': fixed['passed'],
                                'initial_state_passed': initial['passed'],
                                'wrong_completion_rejected': not wrong['passed'],
                                'public_passing_wrong_fix_rejected': partial_rejected,
                                'reference': fixed})
                if (not fixed['passed'] or wrong['passed'] or (task._edits and initial['passed'])
                        or partial_rejected is False):
                    raise AssertionError(results[-1])
        return {'tasks': results, 'all_reference_passed': True,
                'provenance': judge.provenance(), 'fixture_sha256': fixture_digest()}
    finally:
        judge.close()


def _misleading_fix(task):
    """Host-only counterexamples that pass examples but violate held-out cases."""
    sources = {
        'queue-capacity': "def can_enqueue(size, capacity):\n    return 0 < size < capacity\n",
        'zero-timeout': "def timeout_seconds(options):\n    return options.get('timeout', 30)\n",
        'csv-labels': "def parse_labels(line):\n    return [x.strip() for x in line.split(',') if x.strip()]\n",
        'pagination-empty': "def collect(pages):\n    return [item for page in pages for item in page['items']]\n",
        'mime-suffix': "import json\ndef mime_for(filename):\n    mapping = json.loads(FILES['config/mime.json'])\n    return mapping.get(filename.replace('.SVG', '.svg').rsplit('.', 1)[-1], 'application/octet-stream')\n",
        'stock-aggregation': "def totals(rows):\n    result = {}\n    for sku, count in rows:\n        result[sku] = result.get(sku, 0) + max(0, count)\n    return result\n",
        'release-order': "def latest(versions):\n    return versions[-1] if versions else None\n",
    }
    if task.id == 'cache-duration':
        return 'config/cache.toml', 'ttl_ms = 45000\nname = "changed"\n'
    if task.id in sources:
        return task.candidate_path, sources[task.id]
    return None


def fixture_digest() -> str:
    serialized = [{'id': t.id, 'prompt': t.prompt, 'files': t.sandbox_files,
                   'public': t.public_tests, 'hidden': t._hidden_tests, 'edits': t._edits,
                   'answer': t._answer, 'status': t._status} for t in tasks()]
    return hashlib.sha256(json.dumps(serialized, sort_keys=True).encode()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runtime', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = verify_references(args.runtime)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({'reference_passed': len(result['tasks']), 'report': str(args.output)}))


if __name__ == '__main__':
    main()
