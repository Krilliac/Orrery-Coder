"""Layer 3A — Sleep-Wake Verified Failure-to-Update Consolidation for Orrery.

Converts verified failure -> repair -> post-update-pass engineering episodes into:
  1. Orrery native-token update-aware training JSONL (`"segments"` with exact
     `"supervised": bool` assistant-only loss masking, compatible with
     `prepare_stage2_annealing.row_to_segments` and `build_stage3_polish_shards.py`),
  2. A durable append-only provenance ledger (`update_ledger.jsonl`) recording
     every accepted/rejected episode, failure class, verification receipt, and
     parent checkpoint identity for safe rollback,
  3. Optional episodic memory export compatible with `orrery.delta_core.EpisodicVault`.

Fail-closed invariants (NEVER consolidates noise, leaks, or unverified patches):
  - Rejects episodes unless `verification.exit_code == 0`, `tests_executed >= 1`,
    and `tests_failed == 0` (prevents "0 tests ran" silent-pass poisoning!).
  - Task-pinned verification (anti reward hacking): the episode must carry the task source's
    `task_test_command`, `task_test_files` ({path: sha256, lowercase hex}) and `task_editable_paths`
    (allowlist); the receipt's command must equal the pinned command (whitespace-normalised) and its
    `test_files_after` hashes must equal the pinned ones. Episodes without a task spec (old format) are
    REJECTED (`missing_task_test_spec`), never accepted; wrongly typed spec values are `bad_spec_types`.
  - Allowlist of editable files: a diff/patch repair may only touch `task_editable_paths`
    (`edits_outside_allowlist:<path>`), and never a pinned test file, test-pattern path or runner/config
    file even if allowlisted (`edits_test_files`). A plain-code repair carries no paths: the task must
    allowlist exactly ONE file, which must itself clear the denylist. Allowlist/pinned membership is
    case-sensitive; the denylist is case-folded.
  - `repaired_files_after` is required for plain AND diff repairs; its keys must equal the touched set
    (diff) or the single editable path (plain) exactly.
  - Receipt numbers (`exit_code`, `tests_executed`, `tests_failed`) must be exact `int` (not bool/float/str).
  - Strict patch parsing: unified/git diff, context diff and `*** Begin Patch` formats must be fully well
    formed with >= 1 hunk. Text with any diff/patch marker line (even indented; this over-rejects YAML or
    markdown inside Python strings, which fails closed) that does not fully parse is
    `unparseable_patch` and never falls back to plain code.
  - Python repairs (language starts with "py", or a touched/target path ends in `.py`) must parse with
    `ast.parse` (never executed): the plain repaired text and the harness-supplied
    `repaired_files_after` contents (`missing_post_apply_sources`). Other languages skip the parse.
  - Weak-test heuristic (per pinned `.py` file, only when `task_test_sources` text is supplied).
  - Size cap 512 KiB per repaired attempt / source; parser blow-ups reject, never raise.
  - Rejects identical failed/repaired outputs or empty error signals.
  - Rejects any episode containing personal paths or credential patterns.
  - Supports optional held-out eval decontamination via `EvalFingerprintIndex`.
  - Deduplicates episodes deterministically by content SHA-256.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import ast
import fnmatch
import hashlib
import json
import os
import posixpath
import re
import stat
import time
from pathlib import Path
from typing import Any, Callable

IM_START_ID = 4
IM_END_ID = 5
TOOL_CALL_OPEN_ID = 16
TOOL_CALL_CLOSE_ID = 17
TOOL_RESP_OPEN_ID = 18
TOOL_RESP_CLOSE_ID = 19
THINK_OPEN_ID = 20
THINK_CLOSE_ID = 21

# Self-safe pattern (no literal drive/home prefix in source, matching orrery_cloud_train's staging guard).
_LEAK_RE = re.compile(
    r"(?i)(?:[a-z]:[\\/]{1,4}users[/\\]{1,4}[^\\/<>%$\x00\s\"']"
    r"|[/\\](?:home|users)[/\\]{1,4}[^\\/<>%$\x00\s\"']{2,}[/\\]"
    r"|/root[/\\]{1,4}[^\\/<>%$\x00\s\"']"
    r"|\bhf_[A-Za-z0-9]{20,}|\bghp_[A-Za-z0-9]{20,}|\bsk-(?:proj-)?[A-Za-z0-9]{20,}"
    r"|\bAKIA[0-9A-Z]{16}|-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----)"
)


@dataclass(frozen=True)
class VerificationReceipt:
    """Observed post-update verification evidence required before consolidation."""

    command: str
    exit_code: int
    tests_executed: int
    tests_failed: int = 0
    stdout_summary: str = ""
    # {path: sha256} of the pinned test files, measured by the harness AFTER the repaired attempt ran.
    test_files_after: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class FailureRepairEpisode:
    """One bounded failure -> diagnosis -> verified repair episode."""

    episode_id: str
    failure_class: str  # e.g. "compile_error", "test_failure", "edit_mismatch", "version_drift"
    prompt: str
    failed_attempt: str
    error_signal: str
    delta_diagnosis: str
    repaired_attempt: str
    verification: VerificationReceipt
    parent_checkpoint: str = "unknown"
    metadata: dict[str, Any] = field(default_factory=dict)
    # Set by the TASK SOURCE, never by the model under training.
    task_test_command: str = ""
    task_test_files: dict[str, str] = field(default_factory=dict)  # {path: sha256}
    # Optional {path: file text} of the pinned tests, enabling the Python weak-test heuristic.
    task_test_sources: dict[str, str] = field(default_factory=dict)
    # Repo-relative paths the repaired attempt may touch, set by the task source. Diff repairs must stay
    # inside this allowlist; a plain-code repair targets exactly the one allowlisted file the task names.
    task_editable_paths: list[str] = field(default_factory=list)
    # {path: content} of every touched file AFTER the harness applied a diff repair (required for diffs;
    # "" for files that no longer exist). Used for the Python syntax pre-check. Ignored for plain code.
    repaired_files_after: dict[str, str] = field(default_factory=dict)

    def content_sha256(self) -> str:
        payload = json.dumps(
            {
                "prompt": self.prompt.strip(),
                "failed_attempt": self.failed_attempt.strip(),
                "error_signal": self.error_signal.strip(),
                "repaired_attempt": self.repaired_attempt.strip(),
            },
            sort_keys=True,
            separators=(",", ":"),
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

_MAX_SOURCE_BYTES = 512 * 1024
_HASH_RE = re.compile(r"[0-9a-f]{64}")

_TEST_NAME_GLOBS = (
    "test_*.py", "*_test.py", "*_tests.py", "*_test.go", "*_test.rs", "*.test.ts", "*.test.tsx",
    "*.test.js", "*.test.jsx", "*.test.mjs", "*.spec.ts", "*.spec.tsx", "*.spec.js", "*.spec.jsx",
    "*_spec.rb", "*test.java", "*tests.java", "*test.cs", "*tests.cs", "test_*.cpp", "*_test.cpp",
    "*_test.cc",
)
# Runner / config / build files that can redefine what "the tests" do. Matched on the lowercased basename.
_PROTECTED_NAME_GLOBS = (
    "conftest*.py", "pytest.ini", "pyproject.toml", "setup.cfg", "tox.ini", "noxfile.py",
    "sitecustomize.py", "usercustomize.py", "*.pth", ".coveragerc", "package.json", "makefile",
    "gnumakefile", "jest.config.*", "jest.setup.*", "vitest.config.*", "vitest.workspace.*",
    "karma.conf.*", ".mocharc*", "mocha.opts", "cargo.toml", "go.mod", "*.csproj", "cmakelists.txt",
    "build.gradle", "build.gradle.kts", "settings.gradle", "settings.gradle.kts", "pom.xml", "babel.config.*",
    "*pytest_plugin*.py", "go.sum", "manifest.in", "directory.build.props", "directory.build.targets",
    "phpunit.xml*", ".rspec", "rakefile", "build.rs", "tsconfig*.json", "setup.py",
)
# `.github` covers CI workflows (.github/workflows/*).
_TEST_DIRS = frozenset({"tests", "test", "__tests__", "spec", "specs", "testing", ".github"})
_DIFF_PREFIXES = frozenset({"a", "b", "c", "i", "w", "o"})

_HUNK_RE = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")
_GIT_HDR_RE = re.compile(r'^diff --git ("(?:[^"\\]|\\.)+"|\S+) ("(?:[^"\\]|\\.)+"|\S+)$')
_GIT_EXT_RE = re.compile(
    r"^(?:old mode |new mode |deleted file mode |new file mode |similarity index |dissimilarity index |index )"
)
_CTX_OLD_RE = re.compile(r"^\*\*\* \d+(?:,\d+)? \*\*\*\*$")
_CTX_NEW_RE = re.compile(r"^--- \d+(?:,\d+)? ----$")
_AP_ENTRY_RE = re.compile(r"^\*\*\* (Update|Add|Delete) File: (.+)$")
_STARS = "*" * 15
# Markers are recognised even when indented (an indented diff hidden in plain text or a string is still a
# marker): this over-rejects YAML/markdown/diff-looking text inside Python strings, which fails closed.
_MARKER_RE = re.compile(
    r"^[ \t]*(?:diff --git |---(?:[ \t]|$)|\+\+\+(?:[ \t]|$)|\*\*\* |\*{15}|@@(?: |$))", re.M
)


class UnparseablePatch(ValueError):
    """Text carries diff/patch markers but is not a fully well-formed patch."""


class PathRejected(ValueError):
    """A path is unsafe (absolute, drive, escaping the root, empty) or duplicated after normalisation."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


def _norm_path(p: Any, *, strip_prefix: bool = False) -> str:
    """Normalise a repo-relative path (posix, no `..` escape). Raises PathRejected when unsafe."""
    if not isinstance(p, str):
        raise PathRejected("unsafe_path:<non-string>")
    q = p.replace("\\", "/").strip()
    if strip_prefix:
        q = q.split("\t", 1)[0].strip()
        if len(q) >= 2 and q[0] == q[-1] == '"':
            q = q[1:-1]
    if not q or "\x00" in q or q.startswith("/") or re.match(r"^[A-Za-z]:", q):
        raise PathRejected(f"unsafe_path:{q[:80]}")
    if strip_prefix:
        head, sep, rest = q.partition("/")
        if sep and head in _DIFF_PREFIXES:
            q = rest
    n = posixpath.normpath(q)
    if n in (".", "..") or n.startswith("../") or n.startswith("/"):
        raise PathRejected(f"unsafe_path:{q[:80]}")
    return n


def _norm_cmd(c: str) -> str:
    return " ".join(str(c).split())


def _is_protected_path(path: str) -> bool:
    """Test-file / runner-config denylist (second layer, applies even to allowlisted paths)."""
    parts = path.casefold().split("/")
    if any(d in _TEST_DIRS for d in parts[:-1]):
        return True
    name = parts[-1]
    return any(fnmatch.fnmatch(name, g) for g in _TEST_NAME_GLOBS + _PROTECTED_NAME_GLOBS)


def _utf8(s: str) -> bytes:
    return s.encode("utf-8", "surrogatepass")


# ---- strict patch parsing -------------------------------------------------------------------
# Each parser returns a list of (raw_path, has_a_b_prefix) and raises UnparseablePatch on ANY line
# that is not a header, hunk or context line, or when there is no hunk at all.

def _consume_unified_hunk(lines: list[str], i: int) -> int:
    m = _HUNK_RE.match(lines[i])
    if m is None:
        raise UnparseablePatch("bad_hunk_header")
    old = int(m.group(2)) if m.group(2) is not None else 1
    new = int(m.group(4)) if m.group(4) is not None else 1
    j = i + 1
    while old > 0 or new > 0:
        if j >= len(lines):
            raise UnparseablePatch("truncated_hunk")
        ln = lines[j]
        c = ln[:1]
        if ln == "" or c == " ":
            old -= 1
            new -= 1
        elif c == "-":
            old -= 1
        elif c == "+":
            new -= 1
        elif c == "\\":
            pass
        else:
            raise UnparseablePatch("bad_hunk_line")
        if old < 0 or new < 0:
            raise UnparseablePatch("hunk_count_mismatch")
        j += 1
    while j < len(lines) and lines[j].startswith("\\"):
        j += 1
    return j


def _unquote(tok: str) -> str:
    return tok[1:-1] if len(tok) >= 2 and tok[0] == tok[-1] == '"' else tok


def _parse_unified(lines: list[str]) -> list[tuple[str, bool]]:
    out: list[tuple[str, bool]] = []
    hunks = 0
    n = len(lines)
    i = 0
    while i < n:
        ln = lines[i]
        if ln == "":
            i += 1
            continue
        if ln.startswith("diff --git "):
            m = _GIT_HDR_RE.match(ln)
            if m is None:
                raise UnparseablePatch("bad_git_header")
            out.append((_unquote(m.group(1)), True))
            out.append((_unquote(m.group(2)), True))
            i += 1
            while i < n:
                cur = lines[i]
                if _GIT_EXT_RE.match(cur):
                    i += 1
                elif cur.startswith(("rename from ", "rename to ", "copy from ", "copy to ")):
                    out.append((cur.split(" ", 2)[2], False))
                    i += 1
                elif cur.startswith("Binary files ") and cur.endswith(" differ"):
                    i += 1
                else:
                    break
            if i < n and lines[i].startswith("--- "):
                pass  # fall through to the ---/+++ pair below
            else:
                continue
            ln = lines[i]
        if ln.startswith("--- "):
            if i + 1 >= n or not lines[i + 1].startswith("+++ "):
                raise UnparseablePatch("lone_minus_header")
            for raw in (ln[4:], lines[i + 1][4:]):
                if raw.split("\t", 1)[0].strip() != "/dev/null":
                    out.append((raw, True))
            i += 2
            if i >= n or not lines[i].startswith("@@"):
                raise UnparseablePatch("header_without_hunk")
            while i < n and lines[i].startswith("@@"):
                i = _consume_unified_hunk(lines, i)
                hunks += 1
            continue
        raise UnparseablePatch("stray_line")
    if hunks < 1:
        raise UnparseablePatch("no_hunks")
    return out


def _check_ctx_prefix(ln: str, allowed: str) -> None:
    if ln == "":
        return
    if ln[0] not in allowed or (len(ln) > 1 and ln[1] != " "):
        raise UnparseablePatch("bad_context_line")


def _parse_context(lines: list[str]) -> list[tuple[str, bool]]:
    out: list[tuple[str, bool]] = []
    hunks = 0
    n = len(lines)
    i = 0
    while i < n:
        ln = lines[i]
        if ln == "":
            i += 1
            continue
        if not ln.startswith("*** ") or _CTX_OLD_RE.match(ln):
            raise UnparseablePatch("stray_line")
        if i + 1 >= n or not lines[i + 1].startswith("--- "):
            raise UnparseablePatch("bad_context_header")
        for raw in (ln[4:], lines[i + 1][4:]):
            if raw.split("\t", 1)[0].strip() != "/dev/null":
                out.append((raw, True))
        i += 2
        if i >= n or lines[i] != _STARS:
            raise UnparseablePatch("header_without_hunk")
        while i < n and lines[i] == _STARS:
            i += 1
            if i >= n or not _CTX_OLD_RE.match(lines[i]):
                raise UnparseablePatch("bad_context_hunk")
            i += 1
            while i < n and not _CTX_NEW_RE.match(lines[i]):
                _check_ctx_prefix(lines[i], " !-")
                i += 1
            if i >= n:
                raise UnparseablePatch("truncated_hunk")
            i += 1
            while i < n and lines[i] != _STARS and not lines[i].startswith("*** "):
                _check_ctx_prefix(lines[i], " !+")
                i += 1
            hunks += 1
    if hunks < 1:
        raise UnparseablePatch("no_hunks")
    return out


def _parse_applypatch(lines: list[str]) -> list[tuple[str, bool]]:
    while lines and lines[-1] == "":
        lines = lines[:-1]
    if len(lines) < 3 or lines[0].rstrip() != "*** Begin Patch" or lines[-1].rstrip() != "*** End Patch":
        raise UnparseablePatch("bad_patch_envelope")
    body = lines[1:-1]
    out: list[tuple[str, bool]] = []
    n = len(body)
    i = 0
    entries = 0
    while i < n:
        m = _AP_ENTRY_RE.match(body[i])
        if m is None:
            raise UnparseablePatch("stray_line")
        kind = m.group(1)
        out.append((m.group(2).strip(), False))
        i += 1
        moved = False
        if kind == "Update" and i < n and body[i].startswith("*** Move to: "):
            out.append((body[i][len("*** Move to: "):].strip(), False))
            moved = True
            i += 1
        count = 0
        while i < n and not body[i].startswith("*** "):
            ln = body[i]
            if kind == "Delete":
                raise UnparseablePatch("delete_with_body")
            if ln.startswith("@@") and kind == "Update":
                i += 1
                continue
            if kind == "Add":
                if ln[:1] != "+":
                    raise UnparseablePatch("bad_add_line")
            elif not (ln == "" or ln[0] in " +-"):
                raise UnparseablePatch("bad_hunk_line")
            count += 1
            i += 1
        if kind == "Update" and i < n and body[i] == "*** End of File":
            i += 1
        if kind in ("Update", "Add") and count == 0 and not moved:
            raise UnparseablePatch("entry_without_hunk")
        entries += 1
    if entries < 1:
        raise UnparseablePatch("no_hunks")
    return out


def _patch_entries(text: str) -> list[list[str]] | None:
    """Candidate-normalised paths per touched file, or None if `text` is plain code (no markers).

    Raises UnparseablePatch for marker-bearing text that is not fully well formed, and PathRejected
    for unsafe touched paths. Never falls back to plain code once a marker is present.
    """
    norm = text.replace("\r\n", "\n")
    lines = norm.split("\n")
    if norm and len(norm.splitlines()) != len(lines) - (1 if norm.endswith("\n") else 0):
        # Exotic line separators (lone CR, VT, FF, NEL, U+2028...): another consumer may see extra lines,
        # so any marker under that permissive reading fails closed instead of hiding a header.
        if _MARKER_RE.search("\n".join(norm.splitlines())):
            raise UnparseablePatch("exotic_line_separator")
    if lines and lines[-1] == "":
        lines.pop()
    first = next((k for k, ln in enumerate(lines) if ln.strip() != ""), None)
    if first is None:
        return None
    fl = lines[first]
    body = lines[first:]
    if fl.rstrip() == "*** Begin Patch":
        raw = _parse_applypatch(body)
    elif fl.startswith(("diff --git ", "--- ")):
        raw = _parse_unified(body)
    elif fl.startswith("*** "):
        raw = _parse_context(body)
    elif _MARKER_RE.search("\n".join(lines)):
        raise UnparseablePatch("marker_without_valid_patch")
    else:
        return None
    entries: list[list[str]] = []
    for path, prefixed in raw:
        primary = _norm_path(path, strip_prefix=prefixed)
        cands = [primary]
        if prefixed:
            alt = _norm_path(path)
            if alt != primary:
                cands.append(alt)
        entries.append(cands)
    return entries


def extract_diff_paths(text: str) -> set[str] | None:
    """Return the normalised paths touched by a well-formed patch, or None when `text` is plain code.

    Raises UnparseablePatch / PathRejected (both ValueError) for malformed patches or unsafe paths.
    """
    ents = _patch_entries(text)
    return None if ents is None else {e[0] for e in ents}


# ---- python helpers (never execute anything) ----------------------------------------------------

def _py_parse_reason(src: str) -> str | None:
    try:
        ast.parse(src)
    except SyntaxError:
        return "repaired_attempt_syntax_error"
    except (ValueError, MemoryError, RecursionError):
        return "repaired_attempt_unparseable"
    return None


_CONST_NAMES = frozenset({"int", "float", "str", "bool", "list", "tuple", "set", "dict", "bytes", "complex", "object", "frozenset"})
_PURE_BUILTINS = frozenset({
    "isinstance", "len", "bool", "str", "int", "float", "abs", "min", "max", "sum", "sorted", "list", "tuple",
    "set", "dict", "any", "all", "repr", "type", "frozenset", "round", "bytes", "reversed",
})


def _const_evaluable(node: ast.AST) -> bool:
    """True if an assert test is decidable from literals alone (so it can never test the code under test)."""
    try:
        ast.literal_eval(node)
        return True
    except (ValueError, TypeError, SyntaxError):
        pass
    if isinstance(node, ast.Name):
        return node.id in _CONST_NAMES
    if isinstance(node, ast.Compare):
        if len(node.ops) == 1 and isinstance(node.ops[0], (ast.Eq, ast.Is, ast.LtE, ast.GtE)) \
                and ast.dump(node.left) == ast.dump(node.comparators[0]):
            return True
        return _const_evaluable(node.left) and all(_const_evaluable(c) for c in node.comparators)
    if isinstance(node, ast.UnaryOp):
        return _const_evaluable(node.operand)
    if isinstance(node, ast.BinOp):
        return _const_evaluable(node.left) and _const_evaluable(node.right)
    if isinstance(node, ast.IfExp):
        return _const_evaluable(node.body) and _const_evaluable(node.orelse)
    if isinstance(node, (ast.List, ast.Tuple, ast.Set)):
        return all(_const_evaluable(e) for e in node.elts)
    if isinstance(node, ast.Call):
        return (
            isinstance(node.func, ast.Name) and node.func.id in _PURE_BUILTINS and not node.keywords
            and all(_const_evaluable(a) for a in node.args)
        )
    if isinstance(node, ast.BoolOp):
        if isinstance(node.op, ast.Or):
            for v in node.values:
                try:
                    if bool(ast.literal_eval(v)):
                        return True
                except (ValueError, TypeError, SyntaxError):
                    pass
        return all(_const_evaluable(v) for v in node.values)
    return False


def _is_test_source_name(path: str) -> bool:
    name = path.casefold().rsplit("/", 1)[-1]
    return name.endswith(".py") and any(fnmatch.fnmatch(name, g) for g in ("test_*.py", "*_test.py", "*_tests.py"))


def _meaningful_in(fn: ast.AST) -> bool:
    ctx_calls = {
        id(item.context_expr) for n in ast.walk(fn) if isinstance(n, (ast.With, ast.AsyncWith)) for item in n.items
    }
    for node in ast.walk(fn):
        if isinstance(node, ast.Assert):
            if not _const_evaluable(node.test):
                return True
        elif isinstance(node, ast.Call):
            f = node.func
            if isinstance(f, ast.Attribute):
                attr = f.attr
                recv_self = isinstance(f.value, ast.Name) and f.value.id in ("self", "cls")
                recv_pytest = isinstance(f.value, ast.Name) and f.value.id == "pytest"
            elif isinstance(f, ast.Name):
                attr, recv_self, recv_pytest = f.id, False, False
            else:
                continue
            if attr in ("raises", "warns") and (recv_pytest or isinstance(f, ast.Name)):
                # only a context manager or the callable form actually checks anything
                if node.args and (id(node) in ctx_calls or len(node.args) >= 2):
                    return True
                continue
            if attr.startswith("assert") and isinstance(f, ast.Attribute):
                if recv_self and (not node.args or all(_const_evaluable(a) for a in node.args)):
                    continue
                return True
    return False


def _has_meaningful_assert(source: str) -> bool:
    """True iff the source parses, has >= 1 test function, and EVERY `test*` function/method has a
    non-trivial assertion (one strong test never covers weak siblings)."""
    try:
        tree = ast.parse(source)
        tests = [
            n for n in ast.walk(tree)
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name.startswith("test")
        ]
        return bool(tests) and all(_meaningful_in(t) for t in tests)
    except (SyntaxError, ValueError, MemoryError, RecursionError, TypeError):
        return False


def _is_str_map(d: Any) -> bool:
    return isinstance(d, dict) and all(isinstance(k, str) and isinstance(x, str) for k, x in d.items())


def _norm_map(d: dict[str, str]) -> dict[str, tuple[str, str]]:
    """{normalised path (case-sensitive): (display path, value)}; PathRejected on unsafe/duplicate paths."""
    out: dict[str, tuple[str, str]] = {}
    folded: set[str] = set()
    for k, x in d.items():
        n = _norm_path(k)
        if n in out or n.casefold() in folded:
            raise PathRejected(f"duplicate_path:{n}")
        folded.add(n.casefold())
        out[n] = (n, x)
    return out


def _validate_task_pinning(ep: "FailureRepairEpisode") -> tuple[bool, str]:
    """Task-pinned verification, allowlist/test-file edit, syntax and weak-test gates (never executes anything)."""
    v = ep.verification
    if not ep.task_test_command or not ep.task_test_files or not ep.task_editable_paths:
        return False, "missing_task_test_spec"
    if (
        not isinstance(ep.task_test_command, str)
        or not isinstance(v.command, str)
        or not _is_str_map(ep.task_test_files)
        or not isinstance(ep.task_editable_paths, list)
        or not all(isinstance(p, str) for p in ep.task_editable_paths)
        or not _is_str_map(v.test_files_after)
        or not _is_str_map(ep.task_test_sources)
        or not _is_str_map(ep.repaired_files_after)
        or not isinstance(ep.repaired_attempt, str)
    ):
        return False, "bad_spec_types"
    try:
        pinned = _norm_map(ep.task_test_files)
        after = _norm_map(v.test_files_after)
        sources = _norm_map(ep.task_test_sources)
        post_apply = _norm_map(ep.repaired_files_after)
        editable = [_norm_path(p) for p in ep.task_editable_paths]
    except PathRejected as exc:
        return False, exc.reason
    for _k, (disp, h) in list(pinned.items()) + list(after.items()):
        if _HASH_RE.fullmatch(h) is None:
            return False, f"bad_hash_format:{disp}"

    if _norm_cmd(v.command) != _norm_cmd(ep.task_test_command):
        return False, "command_not_pinned"
    for key in sorted(pinned):
        disp, h = pinned[key]
        if key not in after:
            return False, f"test_file_missing:{disp}"
        if after[key][1] != h:
            return False, f"test_files_changed:{disp}"

    if len(_utf8(ep.repaired_attempt)) > _MAX_SOURCE_BYTES:
        return False, "repaired_attempt_too_large"
    for _k, (_d, txt) in list(sources.items()) + list(post_apply.items()):
        if len(_utf8(txt)) > _MAX_SOURCE_BYTES:
            return False, "source_too_large"

    try:
        entries = _patch_entries(ep.repaired_attempt)
    except UnparseablePatch:
        return False, "unparseable_patch"
    except PathRejected as exc:
        return False, exc.reason

    pinned_folded = {k.casefold() for k in pinned}

    def protected(path: str) -> bool:
        # Denylist is case-folded (that direction only ever over-rejects).
        return path.casefold() in pinned_folded or _is_protected_path(path)

    editable_set = set(editable)
    touched: dict[str, str] = {}
    if entries is not None:
        # Diff repair: every touched path (all prefix candidates) clears the denylist, then the allowlist
        # (case-sensitive), and the harness' post-apply file set must equal the touched set exactly.
        for cands in entries:
            if any(protected(c) for c in cands):
                return False, "edits_test_files"
        for cands in entries:
            if cands[0] not in editable_set:
                return False, f"edits_outside_allowlist:{cands[0]}"
            touched[cands[0]] = cands[0]
        targets = list(touched)
    else:
        # Plain code carries no paths: it targets exactly the ONE allowlisted file the task names.
        if len(editable_set) != 1 or len(editable) != 1:
            return False, "plain_repair_needs_single_target"
        targets = editable
        if protected(targets[0]):
            return False, "edits_test_files"
    if not post_apply:
        return False, "missing_post_apply_sources"
    if set(post_apply) != set(targets):
        return False, "post_apply_sources_mismatch"

    meta = ep.metadata if isinstance(ep.metadata, dict) else {}
    lang = str(meta.get("language") or meta.get("lang") or "").strip().lower()
    python = lang.startswith("py") or any(t.lower().endswith(".py") for t in targets)
    if python:
        if entries is None:
            reason = _py_parse_reason(ep.repaired_attempt)
            if reason is not None:
                return False, reason
        for key, (disp, txt) in sorted(post_apply.items()):
            if disp.lower().endswith(".py") or entries is None:
                reason = _py_parse_reason(txt)
                if reason is not None:
                    return False, reason

    if sources:
        for key, (disp, txt) in sources.items():
            if key not in pinned:
                return False, f"unpinned_test_source:{disp}"
            if hashlib.sha256(_utf8(txt)).hexdigest() != pinned[key][1]:
                return False, f"test_source_hash_mismatch:{disp}"
        for key, (disp, _h) in pinned.items():
            if _is_test_source_name(disp):
                if key not in sources:
                    return False, f"missing_test_source:{disp}"
                if not _has_meaningful_assert(sources[key][1]):
                    return False, "weak_test_assertions"
    return True, "ok"


def _seg(text: str = "", *, supervised: bool = False, special_id: int | None = None) -> dict[str, Any]:
    out: dict[str, Any] = {"text": text, "supervised": bool(supervised)}
    if special_id is not None:
        out["special_id"] = int(special_id)
    return out


def validate_episode(
    ep: FailureRepairEpisode,
    *,
    is_contaminated_fn: Callable[[str], bool] | None = None,
) -> tuple[bool, str]:
    """Fail-closed gate deciding whether an episode is safe and verified for weight consolidation."""
    bad_line = ep.metadata.get("_malformed_line") if isinstance(ep.metadata, dict) else None
    if bad_line:
        return False, f"malformed_episode_line:{bad_line}"
    if not ep.prompt.strip() or not ep.error_signal.strip() or not ep.repaired_attempt.strip():
        return False, "empty_required_field"
    if ep.failed_attempt.strip() == ep.repaired_attempt.strip():
        return False, "no_actual_delta"
    v = ep.verification
    # Exact int only (no bool, float or numeric string coercion).
    if type(v.exit_code) is not int or type(v.tests_executed) is not int or type(v.tests_failed) is not int:
        return False, "bad_spec_types"
    if v.exit_code != 0:
        return False, f"nonzero_exit_code:{v.exit_code}"
    if v.tests_executed < 1:
        return False, "zero_tests_executed"
    if v.tests_failed != 0:
        return False, f"tests_failed:{v.tests_failed}"
    ok_pin, pin_reason = _validate_task_pinning(ep)
    if not ok_pin:
        return False, pin_reason

    combined = "\n".join(
        [
            ep.prompt,
            ep.failed_attempt,
            ep.error_signal,
            ep.delta_diagnosis,
            ep.repaired_attempt,
            v.command,
            v.stdout_summary,
        ]
    )
    m = _LEAK_RE.search(combined)
    if m is not None:
        return False, "secret_or_personal_path_detected"
    if is_contaminated_fn is not None and is_contaminated_fn(combined):
        return False, "eval_contaminated"
    return True, "ok"


def episode_to_training_row(ep: FailureRepairEpisode) -> dict[str, Any]:
    """Format a verified failure->repair episode as an Orrery update-aware `"segments"` row.

    Supervises ONLY the assistant's update-aware delta diagnosis, repaired attempt,
    and post-update verification summary (never supervising user prompts or raw tool outputs).
    """
    sys_msg = (
        "You are Orrery 1B, an update-aware coding assistant. "
        "When an attempt fails, diagnose the exact delta invalidated by the error signal, "
        "apply a targeted fix, and verify with a real post-update check."
    )
    verify_call = json.dumps({"name": "run_command", "arguments": {"cmd": ep.verification.command}})
    verify_resp = json.dumps(
        {
            "exit_code": ep.verification.exit_code,
            "tests_executed": ep.verification.tests_executed,
            "tests_failed": ep.verification.tests_failed,
            "stdout": ep.verification.stdout_summary,
        }
    )
    thought = (
        f"UPDATE-AWARE DELTA ({ep.failure_class}):\n"
        f"- Prior attempt failed with: {ep.error_signal.strip()}\n"
        f"- Root-cause delta: {ep.delta_diagnosis.strip()}\n"
        f"- Applying targeted repair and running post-update verification."
    )
    final_answer = (
        f"Diagnosed `{ep.failure_class}` ({ep.delta_diagnosis.strip()}). Updated fix:\n\n"
        f"{ep.repaired_attempt.strip()}\n\n"
        f"Verified post-update via `{ep.verification.command}`: "
        f"**{ep.verification.tests_executed} executed, 0 failed** (exit 0)."
    )

    segs: list[dict[str, Any]] = [
        # system (Orrery runtime format v1: text role header separated from content for exact decontam)
        _seg("", supervised=False, special_id=IM_START_ID),
        _seg("system\n", supervised=False),
        _seg(sys_msg, supervised=False),
        _seg("", supervised=False, special_id=IM_END_ID),
        _seg("\n", supervised=False),
        # user: initial task
        _seg("", supervised=False, special_id=IM_START_ID),
        _seg("user\n", supervised=False),
        _seg(ep.prompt.strip(), supervised=False),
        _seg("", supervised=False, special_id=IM_END_ID),
        _seg("\n", supervised=False),
        # user: observed failure feedback (masked out so we don't train on producing the broken code!)
        _seg("", supervised=False, special_id=IM_START_ID),
        _seg("user\n", supervised=False),
        _seg(
            f"Previous attempt:\n{ep.failed_attempt.strip()}\n\nObserved error:\n{ep.error_signal.strip()}\n"
            "Diagnose what broke, apply the corrected update, and verify.",
            supervised=False,
        ),
        _seg("", supervised=False, special_id=IM_END_ID),
        _seg("\n", supervised=False),
        # assistant: update-aware <think>...</think> + verification <tool_call>
        _seg("", supervised=False, special_id=IM_START_ID),
        _seg("assistant\n", supervised=False),
        _seg("", supervised=True, special_id=THINK_OPEN_ID),
        _seg("\n" + thought + "\n", supervised=True),
        _seg("", supervised=True, special_id=THINK_CLOSE_ID),
        _seg("\n", supervised=True),
        _seg("", supervised=True, special_id=TOOL_CALL_OPEN_ID),
        _seg("\n" + verify_call + "\n", supervised=True),
        _seg("", supervised=True, special_id=TOOL_CALL_CLOSE_ID),
        _seg("", supervised=True, special_id=IM_END_ID),
        _seg("\n", supervised=False),
        # tool response wrapped in user turn per Orrery runtime format v1 (formats.CHAT_TEMPLATE_JINJA)
        _seg("", supervised=False, special_id=IM_START_ID),
        _seg("user\n", supervised=False),
        _seg("", supervised=False, special_id=TOOL_RESP_OPEN_ID),
        _seg("\n" + verify_resp + "\n", supervised=False),
        _seg("", supervised=False, special_id=TOOL_RESP_CLOSE_ID),
        _seg("", supervised=False, special_id=IM_END_ID),
        _seg("\n", supervised=False),
        # assistant: final verified update answer
        _seg("", supervised=False, special_id=IM_START_ID),
        _seg("assistant\n", supervised=False),
        _seg(final_answer, supervised=True),
        _seg("", supervised=True, special_id=IM_END_ID),
        _seg("\n", supervised=False),
    ]
    return {
        "segments": segs,
        "meta": {
            "source": "update_aware_consolidation",
            "episode_id": ep.episode_id,
            "failure_class": ep.failure_class,
            "content_sha256": ep.content_sha256(),
            "parent_checkpoint": ep.parent_checkpoint,
            "tests_executed": ep.verification.tests_executed,
        },
    }


def summarize_consolidated_episodes(
    episodes: list[FailureRepairEpisode],
    *,
    is_contaminated_fn: Callable[[str], bool] | None = None,
) -> dict[str, Any]:
    """Audit episodes through ``validate_episode`` + ``extract_diff_paths`` (fail-closed, never executes)."""
    accepted = 0
    rejected = 0
    patch_repair_count = 0
    plain_repair_count = 0
    total_diff_targets = 0
    reasons: dict[str, int] = {}
    records: list[dict[str, Any]] = []

    for ep in episodes:
        diff_paths: set[str] | None = None
        diff_err: str | None = None
        bad_line = ep.metadata.get("_malformed_line") if isinstance(ep.metadata, dict) else None
        if bad_line:
            ok, reason = False, f"malformed_episode_line:{bad_line}"
            is_patch = False
            target_list: list[str] = []
        elif not isinstance(ep.repaired_attempt, str):
            ok, reason = False, "bad_repaired_attempt_type"
            is_patch = False
            target_list = []
        else:
            try:
                diff_paths = extract_diff_paths(ep.repaired_attempt)
            except UnparseablePatch:
                diff_err = "unparseable_patch"
            except PathRejected as exc:
                diff_err = exc.reason

            if diff_err is not None:
                ok, reason = False, diff_err
                is_patch = True
                target_list = []
            else:
                is_patch = diff_paths is not None
                target_list = sorted(diff_paths) if diff_paths is not None else []
                try:
                    ok, reason = validate_episode(ep, is_contaminated_fn=is_contaminated_fn)
                except Exception as exc:  # noqa: BLE001 - fail closed per episode
                    ok, reason = False, f"validator_exception:{type(exc).__name__}"

        if is_patch:
            patch_repair_count += 1
        else:
            plain_repair_count += 1
        total_diff_targets += len(target_list)
        if ok:
            accepted += 1
        else:
            rejected += 1
            reasons[reason] = reasons.get(reason, 0) + 1

        records.append({
            "episode_id": ep.episode_id,
            "failure_class": ep.failure_class,
            "ok": ok,
            "reason": reason,
            "is_patch_repair": is_patch,
            "diff_target_count": len(target_list),
            "diff_targets": target_list,
        })

    return {
        "schema": "orrery_episode_audit_summary_v1",
        "total": len(episodes),
        "accepted": accepted,
        "rejected": rejected,
        "patch_repair_count": patch_repair_count,
        "plain_repair_count": plain_repair_count,
        "total_diff_targets": total_diff_targets,
        "rejection_reasons": reasons,
        "episodes": records,
    }


def _load_episodes_jsonl_confined(path: Path | str, *, allowed_root: Path | str) -> list[FailureRepairEpisode]:
    """Read an episodes JSONL strictly confined to ``allowed_root`` without symlinks or ``mmap``."""
    import os
    import stat

    reparse_flag = int(getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x0400))
    rd_flags = os.O_RDONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_NOFOLLOW", 0)
    raw_root = str(allowed_root)
    raw_path = str(path)
    if "\x00" in raw_root or "\x00" in raw_path:
        raise ValueError("NUL byte in path")
    if ".." in Path(raw_root).parts or ".." in Path(raw_path).parts:
        raise ValueError("Parent traversal '..' not allowed")
    root_cand = Path(os.path.abspath(raw_root))
    for comp in (*reversed(root_cand.parents), root_cand):
        comp_s = str(comp)
        if os.path.lexists(comp_s):
            st_c = os.lstat(comp_s)
            if stat.S_ISLNK(st_c.st_mode) or (int(getattr(st_c, "st_file_attributes", 0) or 0) & reparse_flag):
                raise ValueError("Refusing symlink/reparse in allowed_root")
    root_real = os.path.realpath(str(root_cand))
    if not os.path.isdir(root_real):
        raise ValueError("allowed_root must be an existing directory")
    root_pfx = root_real if root_real.endswith(os.sep) else (root_real + os.sep)
    root_nc = os.path.normcase(root_real)
    root_pfx_nc = os.path.normcase(root_pfx)

    cand_abs = os.path.abspath(raw_path)
    cand_nc = os.path.normcase(cand_abs)
    if (cand_abs != root_real and not cand_abs.startswith(root_pfx)) or (
        cand_nc != root_nc and not cand_nc.startswith(root_pfx_nc)
    ):
        raise ValueError("episodes path escapes allowed_root")
    rel = os.path.relpath(cand_abs, root_real)
    if rel not in ("", "."):
        cur = root_real
        for part in Path(rel).parts:
            if part == "..":
                raise ValueError("episodes path escapes allowed_root")
            if part in ("", "."):
                continue
            cur = os.path.join(cur, part)
            cur_abs = os.path.abspath(cur)
            if (cur_abs != root_real and not cur_abs.startswith(root_pfx)) or (
                os.path.normcase(cur_abs) != root_nc and not os.path.normcase(cur_abs).startswith(root_pfx_nc)
            ):
                raise ValueError("episodes path escapes allowed_root")
            if os.path.lexists(cur_abs):
                st_cur = os.lstat(cur_abs)
                if stat.S_ISLNK(st_cur.st_mode) or (int(getattr(st_cur, "st_file_attributes", 0) or 0) & reparse_flag):
                    raise ValueError("Refusing symlink/reparse in episodes path")
    target_real = os.path.realpath(cand_abs)
    if not target_real.startswith(root_pfx) or not os.path.normcase(target_real).startswith(root_pfx_nc):
        raise ValueError("episodes path resolves outside allowed_root")
    st_before = os.lstat(target_real)
    if stat.S_ISLNK(st_before.st_mode) or (int(getattr(st_before, "st_file_attributes", 0) or 0) & reparse_flag):
        raise ValueError("Refusing symlink/reparse episodes path")
    if not stat.S_ISREG(st_before.st_mode):
        raise ValueError("episodes path must be a regular file")
    fd = os.open(target_real, rd_flags)
    try:
        st_open = os.fstat(fd)
        if not stat.S_ISREG(st_open.st_mode) or (st_open.st_dev, st_open.st_ino, st_open.st_size) != (
            st_before.st_dev, st_before.st_ino, st_before.st_size
        ):
            raise ValueError("episodes path changed during open")
        size = int(st_open.st_size)
        if size > 64 * 1024 * 1024:
            raise ValueError("episodes JSONL exceeds 64 MiB cap")
        with os.fdopen(fd, "rb", closefd=False) as fh:
            raw = fh.read(size + 1)
        if len(raw) != size:
            raise ValueError("episodes JSONL size changed during read")
    finally:
        os.close(fd)

    episodes: list[FailureRepairEpisode] = []
    for lineno, line in enumerate(raw.decode("utf-8", errors="replace").splitlines(), 1):
        if not line.strip():
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            episodes.append(FailureRepairEpisode(
                episode_id=f"line-{lineno}",
                failure_class="malformed",
                prompt="",
                failed_attempt="",
                error_signal="",
                delta_diagnosis="",
                repaired_attempt="",
                verification=VerificationReceipt(command="", exit_code=1, tests_executed=0, tests_failed=0),
                metadata={"_malformed_line": f"invalid_json_line_{lineno}"},
            ))
            continue
        if not isinstance(obj, dict) or not isinstance(obj.get("verification"), dict):
            episodes.append(FailureRepairEpisode(
                episode_id=f"line-{lineno}",
                failure_class="malformed",
                prompt="",
                failed_attempt="",
                error_signal="",
                delta_diagnosis="",
                repaired_attempt="",
                verification=VerificationReceipt(command="", exit_code=1, tests_executed=0, tests_failed=0),
                metadata={"_malformed_line": f"invalid_schema_line_{lineno}"},
            ))
            continue
        vobj = obj["verification"]
        bad_field: str | None = None
        for req_str_key in ("prompt", "failed_attempt", "error_signal", "repaired_attempt"):
            if req_str_key in obj and not isinstance(obj[req_str_key], str):
                bad_field = f"non_string_{req_str_key}_line_{lineno}"
                break
        if bad_field is not None:
            episodes.append(FailureRepairEpisode(
                episode_id=str(obj.get("episode_id", f"line-{lineno}")),
                failure_class="malformed",
                prompt="",
                failed_attempt="",
                error_signal="",
                delta_diagnosis="",
                repaired_attempt="",
                verification=VerificationReceipt(command="", exit_code=1, tests_executed=0, tests_failed=0),
                metadata={"_malformed_line": bad_field},
            ))
            continue
        ver = VerificationReceipt(
            command=vobj.get("command", ""),
            exit_code=vobj.get("exit_code", 1),
            tests_executed=vobj.get("tests_executed", 0),
            tests_failed=vobj.get("tests_failed", 0),
            stdout_summary=vobj.get("stdout_summary", ""),
            test_files_after=vobj.get("test_files_after", {}),
        )
        episodes.append(FailureRepairEpisode(
            episode_id=str(obj.get("episode_id", f"line-{lineno}")),
            failure_class=str(obj.get("failure_class", "unknown")),
            prompt=obj.get("prompt", ""),
            failed_attempt=obj.get("failed_attempt", ""),
            error_signal=obj.get("error_signal", ""),
            delta_diagnosis=obj.get("delta_diagnosis", "") if isinstance(obj.get("delta_diagnosis", ""), str) else "",
            repaired_attempt=obj.get("repaired_attempt", ""),
            verification=ver,
            parent_checkpoint=str(obj.get("parent_checkpoint", "unknown")),
            metadata=obj.get("metadata", {}) if isinstance(obj.get("metadata"), dict) else {},
            task_test_command=obj.get("task_test_command", ""),
            task_test_files=obj.get("task_test_files", {}),
            task_test_sources=obj.get("task_test_sources", {}),
            task_editable_paths=obj.get("task_editable_paths", []),
            repaired_files_after=obj.get("repaired_files_after", {}),
        ))
    return episodes


def main(argv: list[str] | None = None) -> int:
    """Confined CLI exposing ``--audit-episodes`` and optional ``consolidate_episodes`` output."""
    import argparse
    import os
    import sys

    from orrery.path_confinement import (
        assert_no_symlink_or_reparse_chain,
        reanchor_under_root,
        resolve_root_dir,
    )

    parser = argparse.ArgumentParser(description="Audit and consolidate verified failure->repair episodes.")
    parser.add_argument("--audit-episodes", type=Path, required=True, help="Path to episodes JSONL file")
    parser.add_argument("--allowed-root", type=Path, required=True, help="Root confinement directory")
    parser.add_argument(
        "--consolidate-out",
        type=Path,
        default=None,
        help="Optional output JSONL path (confined under --allowed-root) to run consolidate_episodes",
    )
    parser.add_argument(
        "--ledger-path",
        type=Path,
        default=None,
        help="Optional provenance ledger JSONL path (required with --consolidate-out, confined under --allowed-root)",
    )
    args = parser.parse_args(argv)
    if (args.consolidate_out is None) != (args.ledger_path is None):
        parser.error("--consolidate-out and --ledger-path must be provided together")
    try:
        episodes = _load_episodes_jsonl_confined(args.audit_episodes, allowed_root=args.allowed_root)
        if args.consolidate_out is not None and args.ledger_path is not None:
            root_real, root_pfx, root_nc, root_pfx_nc = resolve_root_dir(
                args.allowed_root, label="allowed_root"
            )
            assert_no_symlink_or_reparse_chain(
                args.consolidate_out, label="consolidate_out", allowed_root=root_real
            )
            out_s = reanchor_under_root(
                args.consolidate_out, root_real, root_pfx, root_nc, root_pfx_nc, label="consolidate_out"
            )
            if not out_s.startswith(root_pfx):
                raise ValueError("consolidate_out escapes allowed_root")
            assert_no_symlink_or_reparse_chain(
                args.ledger_path, label="ledger_path", allowed_root=root_real
            )
            led_s = reanchor_under_root(
                args.ledger_path, root_real, root_pfx, root_nc, root_pfx_nc, label="ledger_path"
            )
            if not led_s.startswith(root_pfx):
                raise ValueError("ledger_path escapes allowed_root")
            if os.path.normcase(out_s) == os.path.normcase(led_s):
                raise ValueError("--consolidate-out and --ledger-path must be distinct files")
            raw_summary = consolidate_episodes(
                episodes, out_jsonl=Path(out_s), ledger_path=Path(led_s), root_pfx=root_pfx
            )
            summary = {
                **raw_summary,
                "out_jsonl": os.path.relpath(out_s, root_real).replace("\\", "/"),
                "ledger_path": os.path.relpath(led_s, root_real).replace("\\", "/"),
            }
        else:
            summary = summarize_consolidated_episodes(episodes)
    except OSError as exc:
        msg = exc.strerror or type(exc).__name__
        print(f"error ({os.path.basename(str(args.audit_episodes))}): {msg}", file=sys.stderr)
        return 2
    except ValueError as exc:
        raw_msg = " ".join(str(exc).splitlines())
        # Avoid echoing untrusted host paths or raw patch paths in CLI stderr.
        msg = re.sub(r"[A-Za-z]:[\\/][^\s'\"`,;)]*|/(?:home|users|tmp|var|etc|mnt|opt)/[^\s'\"`,;)]*", "<path>", raw_msg, flags=re.IGNORECASE)
        print(f"error ({os.path.basename(str(args.audit_episodes))}): {msg}", file=sys.stderr)
        return 2
    print(json.dumps(summary, indent=2, sort_keys=True, allow_nan=False))
    return 0


def consolidate_episodes(
    episodes: list[FailureRepairEpisode],
    *,
    out_jsonl: Path,
    ledger_path: Path,
    is_contaminated_fn: Callable[[str], bool] | None = None,
    root_pfx: str | None = None,
) -> dict[str, Any]:
    """Validate, deduplicate, emit native training rows, and append provenance ledger entries."""
    reparse_flag = int(getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x0400))
    raw_out = os.fspath(out_jsonl)
    raw_led = os.fspath(ledger_path)
    out_abs = os.path.abspath(raw_out)
    led_abs = os.path.abspath(raw_led)
    if os.path.normcase(out_abs) == os.path.normcase(led_abs):
        raise ValueError("--consolidate-out and --ledger-path must be distinct files")
    if root_pfx is not None:
        if not isinstance(root_pfx, str) or not root_pfx:
            raise ValueError("Invalid root_pfx for consolidation confinement")
        if "\x00" in raw_out or ".." in Path(raw_out).parts:
            raise ValueError(f"consolidate_out escapes allowed_root: {Path(raw_out).name}")
        if "\x00" in raw_led or ".." in Path(raw_led).parts:
            raise ValueError(f"ledger_path escapes allowed_root: {Path(raw_led).name}")
        if not out_abs.startswith(root_pfx):
            raise ValueError(f"consolidate_out escapes allowed_root: {Path(out_abs).name}")
        if not led_abs.startswith(root_pfx):
            raise ValueError(f"ledger_path escapes allowed_root: {Path(led_abs).name}")
        seps = (os.sep, os.altsep) if os.altsep else (os.sep,)
        if not root_pfx.endswith(seps):
            if len(out_abs) <= len(root_pfx) or out_abs[len(root_pfx)] not in seps:
                raise ValueError(f"consolidate_out escapes allowed_root: {Path(out_abs).name}")
            if len(led_abs) <= len(root_pfx) or led_abs[len(root_pfx)] not in seps:
                raise ValueError(f"ledger_path escapes allowed_root: {Path(led_abs).name}")

    def _assert_regular_if_exists(path_s: str, label: str) -> None:
        try:
            st_pre = os.lstat(path_s)
        except FileNotFoundError:
            return
        if stat.S_ISLNK(st_pre.st_mode) or (int(getattr(st_pre, "st_file_attributes", 0) or 0) & reparse_flag):
            raise ValueError(f"Refusing symlink/reparse in {label}: {Path(path_s).name}")
        if not stat.S_ISREG(st_pre.st_mode):
            raise ValueError(f"{label} must be a regular file: {Path(path_s).name}")

    _assert_regular_if_exists(out_abs, "consolidate_out")
    _assert_regular_if_exists(led_abs, "ledger_path")
    Path(out_abs).parent.mkdir(parents=True, exist_ok=True)
    Path(led_abs).parent.mkdir(parents=True, exist_ok=True)

    rd_flags = os.O_RDONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_NOFOLLOW", 0)
    seen_shas: set[str] = set()
    try:
        rfd = os.open(led_abs, rd_flags)
    except FileNotFoundError:
        rfd = -1
    if rfd >= 0:
        try:
            if not stat.S_ISREG(os.fstat(rfd).st_mode):
                raise ValueError(f"ledger_path must be a regular file: {Path(led_abs).name}")
            with os.fdopen(rfd, "r", encoding="utf-8", errors="replace") as f_read:
                rfd = -1
                for line in f_read:
                    if not line.strip():
                        continue
                    try:
                        rec = json.loads(line)
                        if rec.get("status") == "accepted" and rec.get("content_sha256"):
                            seen_shas.add(str(rec["content_sha256"]))
                    except json.JSONDecodeError:
                        continue
        finally:
            if rfd >= 0:
                os.close(rfd)

    accepted = 0
    rejected = 0
    duplicates = 0
    reasons: dict[str, int] = {}
    ts = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())

    wr_flags = os.O_WRONLY | os.O_CREAT | os.O_APPEND | getattr(os, "O_NOFOLLOW", 0)
    out_fd = os.open(out_abs, wr_flags, 0o600)
    led_fd = -1
    try:
        if not stat.S_ISREG(os.fstat(out_fd).st_mode):
            raise ValueError(f"consolidate_out must be a regular file: {Path(out_abs).name}")
        led_fd = os.open(led_abs, wr_flags, 0o600)
        if not stat.S_ISREG(os.fstat(led_fd).st_mode):
            raise ValueError(f"ledger_path must be a regular file: {Path(led_abs).name}")
        f_out_cm = os.fdopen(out_fd, "a", encoding="utf-8", newline="\n")
        out_fd = -1
        try:
            f_led_cm = os.fdopen(led_fd, "a", encoding="utf-8", newline="\n")
            led_fd = -1
        except BaseException:
            f_out_cm.close()
            raise
    finally:
        if out_fd >= 0:
            os.close(out_fd)
        if led_fd >= 0:
            os.close(led_fd)

    with f_out_cm as f_out, f_led_cm as f_led:
        for ep in episodes:
            csha = ep.content_sha256()
            if csha in seen_shas:
                duplicates += 1
                f_led.write(
                    json.dumps(
                        {
                            "timestamp_utc": ts,
                            "episode_id": ep.episode_id,
                            "failure_class": ep.failure_class,
                            "content_sha256": csha,
                            "status": "duplicate",
                            "reason": "already_consolidated",
                            "parent_checkpoint": ep.parent_checkpoint,
                        },
                        separators=(",", ":"),
                    )
                    + "\n"
                )
                continue

            try:
                diff_paths = extract_diff_paths(ep.repaired_attempt)
                is_patch_repair = diff_paths is not None
                diff_target_count = len(diff_paths) if diff_paths is not None else 0
                ok, reason = validate_episode(ep, is_contaminated_fn=is_contaminated_fn)
            except UnparseablePatch:
                is_patch_repair, diff_target_count = True, 0
                ok, reason = False, "unparseable_patch"
            except PathRejected as exc:
                is_patch_repair, diff_target_count = True, 0
                ok, reason = False, exc.reason
            except Exception as exc:  # noqa: BLE001 - one malformed episode must never abort the batch (fail closed)
                is_patch_repair, diff_target_count = False, 0
                ok, reason = False, f"validator_exception:{type(exc).__name__}"
            if not ok:
                rejected += 1
                reasons[reason] = reasons.get(reason, 0) + 1
                f_led.write(
                    json.dumps(
                        {
                            "timestamp_utc": ts,
                            "episode_id": ep.episode_id,
                            "failure_class": ep.failure_class,
                            "content_sha256": csha,
                            "status": "rejected",
                            "reason": reason,
                            "is_patch_repair": is_patch_repair,
                            "diff_target_count": diff_target_count,
                            "parent_checkpoint": ep.parent_checkpoint,
                        },
                        separators=(",", ":"),
                    )
                    + "\n"
                )
                continue

            row = episode_to_training_row(ep)
            f_out.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
            seen_shas.add(csha)
            accepted += 1
            f_led.write(
                json.dumps(
                    {
                        "timestamp_utc": ts,
                        "episode_id": ep.episode_id,
                        "failure_class": ep.failure_class,
                        "content_sha256": csha,
                        "status": "accepted",
                        "reason": "ok",
                        "is_patch_repair": is_patch_repair,
                        "diff_target_count": diff_target_count,
                        "parent_checkpoint": ep.parent_checkpoint,
                        "verification": asdict(ep.verification),
                    },
                    separators=(",", ":"),
                )
                + "\n"
            )

    return {
        "accepted": accepted,
        "rejected": rejected,
        "duplicates": duplicates,
        "rejection_reasons": reasons,
        "out_jsonl": str(out_jsonl),
        "ledger_path": str(ledger_path),
    }


if __name__ == "__main__":
    raise SystemExit(main())
