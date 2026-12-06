"""Eval registry + freeze (fail closed) and the decontamination gate.

The gate composes the existing ``OrreryZeroDecontaminator`` (15-grams, strict AST families, blocked function
names, test I/O signatures) with: a 13-gram index over every language, a token-AST hash for non-Python code,
MultiPL-E prompt-shell regexes, problem title/id lists, and shell skeletons (tldr). Behavioural decontamination
(running eval tests) is sandbox execution and belongs to stage 2.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path
from typing import Any, Iterable, Iterator, Optional

from . import reuse
from .framework import Gate, GateResult, Row, RunContext


class EvalFreezeError(Exception):
    """Eval registry/freeze problem; maps to exit code 8."""


def _sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def _resolve(entry_path: str, registry_path: Path, env_name: Optional[str]) -> Path:
    p = Path(entry_path)
    if p.is_absolute():
        return p
    root = os.environ.get(env_name or "")
    return (Path(root) if root else registry_path.parent) / p


def freeze_evals(registry_path: Path, out_path: Optional[Path] = None) -> dict[str, Any]:
    """Hash every registered eval file. A missing file, an empty registry or a duplicate id fails closed."""
    registry_path = Path(registry_path)
    reg = json.loads(registry_path.read_text(encoding="utf-8"))
    entries = reg.get("entries") or []
    if not entries:
        raise EvalFreezeError("eval registry has no entries: refusing to freeze an empty eval set")
    out: list[dict[str, Any]] = []
    seen: set[str] = set()
    for e in entries:
        eid = e["id"]
        if eid in seen:
            raise EvalFreezeError(f"duplicate eval id {eid}")
        seen.add(eid)
        p = _resolve(e["path"], registry_path, reg.get("env_root"))
        if not p.is_file():
            raise EvalFreezeError(f"required eval file missing: {eid} -> {p}")
        out.append({"id": eid, "path": e["path"], "kind": e.get("kind", "jsonl"), "lang": e.get("lang"),
                    "sha256": _sha256_file(p)})
    out.sort(key=lambda x: x["id"])
    freeze = {"schema": "orrery-eval-freeze-v1", "env_root": reg.get("env_root"), "entries": out,
              "eval_freeze_sha256": hashlib.sha256(
                  json.dumps([(x["id"], x["path"], x["sha256"]) for x in out]).encode()).hexdigest()}
    if out_path is not None:
        reuse.atomic_write_json(Path(out_path), freeze)
    return freeze


def verify_freeze(freeze: dict[str, Any], registry_path: Path) -> None:
    """Fail closed when any frozen file is missing or changed since the freeze."""
    for e in freeze["entries"]:
        p = _resolve(e["path"], Path(registry_path), freeze.get("env_root"))
        if not p.is_file():
            raise EvalFreezeError(f"frozen eval file missing: {e['id']} -> {p}")
        if _sha256_file(p) != e["sha256"]:
            raise EvalFreezeError(f"frozen eval file changed: {e['id']}")
    want = hashlib.sha256(json.dumps([(x["id"], x["path"], x["sha256"]) for x in freeze["entries"]]).encode()).hexdigest()
    if want != freeze["eval_freeze_sha256"]:
        raise EvalFreezeError("eval_freeze_sha256 does not match its entries")


def _iter_json_values(p: Path) -> Iterator[Any]:
    text = p.read_text(encoding="utf-8", errors="replace")
    stripped = text.lstrip()
    if p.suffix == ".jsonl" or (stripped[:1] == "{" and "\n{" in stripped):
        for line in text.splitlines():
            line = line.strip()
            if line:
                try:
                    yield json.loads(line)
                except ValueError:
                    continue
    else:
        try:
            yield json.loads(text)
        except ValueError:
            yield text


def _walk_strings(v: Any, key: str = "") -> Iterator[tuple[str, str]]:
    if isinstance(v, str):
        yield key, v
    elif isinstance(v, dict):
        for k, x in v.items():
            yield from _walk_strings(x, str(k))
    elif isinstance(v, list):
        for x in v:
            yield from _walk_strings(x, key)


_WORDS = re.compile(r"\w+", re.UNICODE)
_CJK = re.compile(r"[\u3400-\u9fff\uf900-\ufaff]")
_ID_KEYS = {"task_id", "id", "problem_id", "question_id", "frontend_question_id", "name"}
_TITLE_KEYS = {"title", "problem_title", "question_title", "title_slug", "slug", "titleslug"}
_SHELL_KEYS = {"bash", "command", "cmd", "shell", "ground_truth", "gold", "canonical_solution_sh"}


def ngram_hashes(text: str, n: int = 13) -> set[int]:
    w = [x.casefold() for x in _WORDS.findall(text)]
    if len(w) < n:
        return set()
    return {int.from_bytes(hashlib.blake2b(" ".join(w[i:i + n]).encode("utf-8", "surrogatepass"), digest_size=8).digest(), "big")
            for i in range(len(w) - n + 1)}


def shell_skeleton(cmd: str) -> str:
    """Command name plus flags, arguments abstracted: ``tar -xzf a.tgz -C /x`` -> ``tar -xzf ARG -C ARG``."""
    toks = cmd.strip().split()
    out: list[str] = []
    for t in toks[:24]:
        if t.startswith("-") or not out:
            out.append(t)
        elif t in ("|", "&&", "||", ";"):
            out.append(t)
        else:
            if out[-1] != "ARG":
                out.append("ARG")
    return " ".join(out)


# MultiPL-E prompt shells. UNVERIFIED: identified from memory in the audit; confirm against nuprl/MultiPL-E and
# record the confirmation in the eval freeze before relying on them.
_CS_USINGS = ("System", "System.Numerics", "System.Diagnostics", "System.Collections.Generic", "System.Linq",
              "System.Text", "System.Security.Cryptography")
_CPP_DOC = re.compile(r"(?m)^[ \t]{0,8}//[ \t]{0,4}>>>[ \t]{0,4}[A-Za-z_]\w{0,60}\(")
_BASH_DOC = re.compile(r"(?m)^[ \t]{0,8}#[ \t]{0,4}>>>[ \t]{0,4}\$\([ \t]{0,4}[A-Za-z_]\w{0,60}")


def multipl_e_shell(text: str, lang: Optional[str]) -> Optional[str]:
    if lang == "csharp" or "class Problem" in text:
        n = sum(1 for u in _CS_USINGS if re.search(r"(?m)^[ \t]*using[ \t]+" + re.escape(u) + r"[ \t]*;", text))
        if n >= 6 and re.search(r"\bclass[ \t]+Problem\b", text):
            return "csharp"
    if lang in ("cpp", None) and len(_CPP_DOC.findall(text)) >= 2:
        return "cpp"
    if lang in ("shell", None) and len(_BASH_DOC.findall(text)) >= 1:
        return "bash"
    return None


_FUNC_TYPES = frozenset({"function_definition", "function_declaration", "method_declaration", "function_item",
                         "method_definition", "local_function_statement", "constructor_declaration"})
_ID_TYPES = frozenset({"identifier", "type_identifier", "field_identifier", "property_identifier",
                       "namespace_identifier", "variable_name", "name"})


def token_ast_hashes(lang: str, text: str, parsers: Any, min_tokens: int = 30) -> set[int]:
    """Hashes of function bodies (identifiers -> ID, comments dropped, >= ``min_tokens`` tokens). Needs tree-sitter."""
    parser = parsers.get(lang) if parsers is not None else None
    if parser is None or not hasattr(parser, "_tree"):
        return set()
    tree, state, data = parser._tree(text)
    if state["timed_out"]:
        return set()
    out: set[int] = set()
    stack = [tree.root_node]
    while stack:
        n = stack.pop()
        if n.type in _FUNC_TYPES:
            toks: list[str] = []
            inner = [n]
            while inner:
                m = inner.pop()
                if "comment" in m.type:
                    continue
                if not m.children:
                    toks.append("ID" if m.type in _ID_TYPES else data[m.start_byte:m.end_byte].decode("utf-8", "replace"))
                else:
                    inner.extend(reversed(m.children))
            if len(toks) >= min_tokens:
                out.add(int.from_bytes(hashlib.blake2b(" ".join(toks).encode("utf-8"), digest_size=8).digest(), "big"))
        stack.extend(n.children)
    return out


_EXERCISE_REPO = re.compile(r"(?:eval|bench|leetcode|exercise|exercism|solutions?|swe-?bench|humaneval|mbpp|"
                            r"codeforces|agent|kata|interview|algorithms?)", re.I)


class DeconSuite:
    """Everything the gate checks against, built once from a freeze (or from explicit parts in tests)."""

    def __init__(self, *, base: Any = None, ngrams13: Optional[set[int]] = None, token_ast: Optional[set[int]] = None,
                 titles: Optional[set[str]] = None, numeric_ids: Optional[set[str]] = None,
                 skeletons: Optional[set[str]] = None, freeze_sha256: Optional[str] = None,
                 problem_id_strings: Optional[set[str]] = None):
        self.base = base
        self.ngrams13 = ngrams13 or set()
        self.token_ast = token_ast or set()
        self.titles = titles or set()
        self.id_strings = problem_id_strings or set()
        self.numeric_ids = numeric_ids or set()
        self.skeletons = skeletons or set()
        self.freeze_sha256 = freeze_sha256
        self._num_rx = (re.compile(r"(?i)(?:leetcode|lintcode|lc|problem|no|question)[ _#:\-.]{0,3}0*(" +
                                   "|".join(sorted(map(re.escape, self.numeric_ids))) + r")(?!\d)")
                        if self.numeric_ids else None)

    @classmethod
    def from_freeze(cls, freeze: dict[str, Any], registry_path: Path, *, parsers: Any = None,
                    with_base: bool = True) -> "DeconSuite":
        verify_freeze(freeze, registry_path)
        files = [(_resolve(e["path"], Path(registry_path), freeze.get("env_root")), e) for e in freeze["entries"]]
        base = None
        if with_base:
            from orrery.wasi_factory import OrreryZeroDecontaminator
            base = OrreryZeroDecontaminator(required_eval_files=[p for p, _ in files])
        ng: set[int] = set()
        tast: set[int] = set()
        titles: set[str] = set()
        id_strings: set[str] = set()
        nums: set[str] = set()
        skel: set[str] = set()
        for p, e in files:
            for val in _iter_json_values(p):
                for key, s in _walk_strings(val):
                    ng |= ngram_hashes(s)
                    lk = key.lower()
                    if lk in _ID_KEYS and len(s) >= 4 and not s.isdigit():
                        id_strings.add(s.casefold())
                    elif lk in _ID_KEYS and s.isdigit():
                        nums.add(str(int(s)))
                    if lk in _TITLE_KEYS and (len(s) >= 6 or len(_CJK.findall(s)) >= 3):
                        titles.add(s.casefold())
                    if lk in _SHELL_KEYS and s.strip():
                        skel.add(shell_skeleton(s))
                    if e.get("lang") and parsers is not None and len(s) > 80:
                        tast |= token_ast_hashes(e["lang"], s, parsers)
                if isinstance(val, dict):
                    for k in ("question_id", "frontend_question_id", "problem_id", "id"):
                        v = val.get(k)
                        if isinstance(v, int) and not isinstance(v, bool):
                            nums.add(str(v))
        return cls(base=base, ngrams13=ng, token_ast=tast, titles=titles, numeric_ids=nums, skeletons=skel,
                   freeze_sha256=freeze["eval_freeze_sha256"], problem_id_strings=id_strings)

    def check(self, row: Row, parsers: Any = None) -> Optional[str]:
        text = row.text or ""
        if self.base is not None:
            r = self.base.check_document(text)
            if r:
                return str(r)
        if self.ngrams13 and not self.ngrams13.isdisjoint(ngram_hashes(text)):
            return "13gram"
        if self.token_ast and row.lang and row.lang != "python":
            if not self.token_ast.isdisjoint(token_ast_hashes(row.lang, text, parsers)):
                return "token_ast"
        shell = multipl_e_shell(text, row.lang)
        if shell:
            return "multipl_e_shell"
        low = text.casefold() + "\n" + (row.path or "").casefold()
        if any(t in low for t in self.titles) or any(s in low for s in self.id_strings):
            return "problem_id"
        if self._num_rx is not None and self._num_rx.search(low):
            return "problem_id"
        if self.skeletons and "shell_doc" in row.tags:
            for c in row.upstream.get("commands", []):
                sk = shell_skeleton(c)
                if len(sk.split()) >= 2 and sk in self.skeletons:
                    return "shell_skeleton"
        return None


class DeconGate(Gate):
    """Gate 17."""
    id = "decon"

    def check(self, row: Row, ctx: RunContext) -> GateResult:
        suite: Optional[DeconSuite] = ctx.decon
        if row.text is None:
            return self.skip("no_text")
        if suite is None:
            raise RuntimeError("decon gate configured without an eval freeze: refusing to run (fail closed)")
        r = suite.check(row, ctx.parsers)
        if r:
            row.upstream["decon_repo_like"] = bool(_EXERCISE_REPO.search((row.repo or "") + "/" + (row.path or "")))
            return self.drop(f"decon:{r}")
        return self.keep()
