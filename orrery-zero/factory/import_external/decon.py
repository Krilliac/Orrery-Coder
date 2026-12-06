"""Eval registry + freeze (fail closed) and the decontamination gate.

The gate composes the existing ``OrreryZeroDecontaminator`` (15-grams, strict AST families, blocked function
names, test I/O signatures) with: a 13-gram index over every language, a token-AST hash for non-Python code,
MultiPL-E prompt-shell regexes, problem title/id lists, and shell skeletons (tldr). Behavioural decontamination
(running eval tests) is sandbox execution and belongs to stage 2.

Schema of the public-set exports (``evalsets/<set>/problems.jsonl``, one JSON object per line; written by a separate
preparation step from the official sources). Every key is optional except where a tier needs it; unknown keys are still
walked for their strings (13-gram index), so a richer export only adds coverage:

* id tier:     ``question_id`` / ``frontend_question_id`` (LeetCode numbers; an int or a digit string). Other ids
               (``task_id``, ``id``, ``problem_id``) are NOT matched by number: MBPP, APPS and similar sets number
               their problems 1..N, and ordinary prose such as "there is no 2nd argument" would then drop files.
* title tier:  ``title``, ``problem_title``, ``question_title``, ``title_slug``, ``slug``, ``titleSlug`` (CJK titles too).
* shell tier:  ``bash``, ``command``, ``cmd``, ``shell``, ``ground_truth``, ``gold`` (skeletons for the shell sets).
* canary seeds (see ``canary.decon_canaries``): ``humaneval``: ``prompt`` (a ``def`` line) + ``canonical_solution`` (or
               ``solution``), optional ``entry_point``; ``mbpp``: ``text`` or ``prompt`` of at least 20 words;
               ``multipl_e``: a C# ``prompt`` (``class Problem`` with the ``using`` block), optional.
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
from .parsing import _TREE_SITTER_MODULES


class EvalFreezeError(Exception):
    """Eval registry/freeze problem; maps to exit code 8."""


def _sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


# Public benchmark sets named by the design (section 4.7) that must be registered next to the repo's own required
# eval files. Each is a normalised local export (one JSON object per line) produced by a separate preparation step
# from the official sources; the layout under the ``evalsets`` root is this package's convention, not upstream's.
PUBLIC_EVAL_SETS: tuple[str, ...] = (
    "humaneval", "humaneval_plus", "mbpp", "mbpp_plus", "multipl_e", "apps", "codecontests", "livecodebench", "ds1000",
    "cruxeval", "bfcl", "tau2", "mcp_universe", "nl2sh_alfa", "intercode", "nl2bash", "shio")
PUBLIC_EVAL_ROOT = "evalsets"


def _norm_slash(p: Any) -> str:
    return str(p).replace("\\", "/")


def required_eval_keys() -> frozenset[str]:
    """Every eval the gate must cover: ``root:relpath`` keys for ``default_required_eval_files()`` plus the public sets.

    The repo roots are taken from the same module that defines the 37 files, so the list cannot drift from it.
    """
    from orrery import wasi_factory as wf
    repo = _norm_slash(wf.REPO_ROOT).rstrip("/") + "/"
    scratch = _norm_slash(wf.SCRATCH_EVAL_DIR.parent).rstrip("/") + "/"
    keys: set[str] = set()
    for p in wf.default_required_eval_files():
        s = _norm_slash(p)
        if s.startswith(repo):
            keys.add("repo:" + s[len(repo):])
        elif s.startswith(scratch):
            keys.add("scratch:" + s[len(scratch):])
        else:
            raise EvalFreezeError(f"required eval file {p} is under no known root; update decon.required_eval_keys")
    keys.update(f"{PUBLIC_EVAL_ROOT}:{name}/problems.jsonl" for name in PUBLIC_EVAL_SETS)
    return frozenset(keys)


def _entry_key(e: dict[str, Any]) -> str:
    root = e.get("root")
    return f"{root}:{_norm_slash(e['path'])}" if root else f"_:{_norm_slash(e['path'])}"


def _check_coverage(entries: list[dict[str, Any]]) -> None:
    missing = sorted(required_eval_keys() - {_entry_key(e) for e in entries})
    if missing:
        raise EvalFreezeError(f"eval registry does not cover {len(missing)} required evals, first: {missing[:5]}")


def _roots_table(reg: dict[str, Any]) -> dict[str, Any]:
    return reg.get("roots") or {}


def _resolve(entry: dict[str, Any], registry_path: Path, reg: dict[str, Any]) -> Path:
    """Entry path -> file. ``root`` names a root from the registry (env var, optional ``repo`` fallback); without a
    root the legacy rule applies (absolute, else ``env_root`` env var, else next to the registry)."""
    p = Path(entry["path"])
    if p.is_absolute():
        return p
    root_name = entry.get("root")
    if root_name:
        spec = _roots_table(reg).get(root_name)
        if spec is None:
            raise EvalFreezeError(f"eval {entry.get('id')}: root {root_name!r} is not defined in the registry")
        env = os.environ.get(spec.get("env") or "")
        if env:
            return Path(env) / p
        if spec.get("fallback") == "repo":
            return reuse.REPO_ROOT / p
        raise EvalFreezeError(f"eval {entry.get('id')}: set the environment variable {spec.get('env')} for root {root_name!r}")
    root = os.environ.get(reg.get("env_root") or "")
    return (Path(root) if root else registry_path.parent) / p


def freeze_evals(registry_path: Path, out_path: Optional[Path] = None) -> dict[str, Any]:
    """Hash every registered eval file. A missing file, an empty registry, a duplicate id, or a registry that does not
    cover every required eval (``required_eval_keys``) fails closed."""
    registry_path = Path(registry_path)
    reg = json.loads(registry_path.read_text(encoding="utf-8"))
    entries = reg.get("entries") or []
    if not entries:
        raise EvalFreezeError("eval registry has no entries: refusing to freeze an empty eval set")
    _check_coverage(entries)
    out: list[dict[str, Any]] = []
    seen: set[str] = set()
    for e in entries:
        eid = e["id"]
        if eid in seen:
            raise EvalFreezeError(f"duplicate eval id {eid}")
        seen.add(eid)
        p = _resolve(e, registry_path, reg)
        if not p.is_file():
            raise EvalFreezeError(f"required eval file missing: {eid} -> {p}")
        out.append({"id": eid, "path": e["path"], "root": e.get("root"), "kind": e.get("kind", "jsonl"), "lang": e.get("lang"),
                    "sha256": _sha256_file(p)})
    out.sort(key=lambda x: x["id"])
    freeze = {"schema": "orrery-eval-freeze-v1", "env_root": reg.get("env_root"), "roots": _roots_table(reg), "entries": out,
              "eval_freeze_sha256": _freeze_digest(out)}
    if out_path is not None:
        reuse.atomic_write_json(Path(out_path), freeze)
    return freeze


def _freeze_digest(entries: list[dict[str, Any]]) -> str:
    return hashlib.sha256(json.dumps([(x["id"], x["path"], x["sha256"]) for x in entries]).encode()).hexdigest()


def verify_freeze(freeze: dict[str, Any], registry_path: Path) -> None:
    """Fail closed when any frozen file is missing or changed since the freeze, or coverage is incomplete."""
    _check_coverage(freeze["entries"])
    for e in freeze["entries"]:
        p = _resolve(e, Path(registry_path), freeze)
        if not p.is_file():
            raise EvalFreezeError(f"frozen eval file missing: {e['id']} -> {p}")
        if _sha256_file(p) != e["sha256"]:
            raise EvalFreezeError(f"frozen eval file changed: {e['id']}")
    if _freeze_digest(freeze["entries"]) != freeze["eval_freeze_sha256"]:
        raise EvalFreezeError("eval_freeze_sha256 does not match its entries")


def _iter_json_values(p: Path) -> Iterator[Any]:
    text = p.read_text(encoding="utf-8", errors="replace")
    stripped = text.lstrip()
    if p.suffix == ".jsonl" or (stripped[:1] == "{" and "\n{" in stripped):
        bad: list[int] = []
        for no, line in enumerate(text.splitlines(), 1):
            line = line.strip()
            if line:
                try:
                    val = json.loads(line)
                except ValueError:
                    bad.append(no)
                    continue
                yield val
        if bad:  # an unparsed record is an unprotected eval problem: fail closed once every good line has been read
            raise EvalFreezeError(f"{p}: {len(bad)} malformed JSONL line(s) (first at line {bad[0]}): an eval record that "
                                  f"cannot be read cannot be decontaminated against")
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
_NUMBERED_KEYS = {"question_id", "frontend_question_id"}   # real public problem numbers (LeetCode); see the module doc
_WORD_TOK = re.compile(r"[^\W_]+", re.UNICODE)
_CJK_RUN = re.compile(r"[㐀-鿿豈-﫿]{3,}")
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


class DeconAstTierError(EvalFreezeError):
    """The token-AST decontamination tier cannot work (no hashes, or a parser that cannot hash): the run is refused
    instead of letting a silently inert tier read as protection (exit 8 like any other freeze problem)."""


# Languages the token-AST tier is meant to hash: every language with a tree-sitter grammar mapping, except Python (the base
# decontaminator's AST check covers it). JSON (strict ``JsonParser``), markdown and other data formats are not covered.
AST_TIER_LANGS: frozenset[str] = frozenset(_TREE_SITTER_MODULES) - {"python"}


def token_ast_hashes(lang: str, text: str, parsers: Any, min_tokens: int = 30,
                     covered: Iterable[str] = ()) -> set[int]:
    """Hashes of function bodies (identifiers -> ID, comments dropped, >= ``min_tokens`` tokens).

    Python is covered by the base decontaminator's AST check, so it yields nothing here. A language with no parser at all
    yields nothing (the suite refuses to build when that leaves the tier empty). A parser without the public
    ``function_ast_hashes`` method yields nothing for a language the tier does not cover (``JsonParser`` for ``json``), and
    raises ``DeconAstTierError`` for a covered one: one in ``AST_TIER_LANGS`` or in ``covered`` (the languages a suite
    actually hashed), where an inert parser would silently disable the tier.
    """
    if lang == "python":
        return set()
    parser = parsers.get(lang) if parsers is not None else None
    if parser is None:
        return set()
    fn = getattr(parser, "function_ast_hashes", None)
    if fn is None:
        if lang not in AST_TIER_LANGS and lang not in covered:
            return set()
        raise DeconAstTierError(f"the {lang} parser ({getattr(parser, 'name', type(parser).__name__)}) has no "
                                f"function_ast_hashes(): the token-AST decontamination tier cannot use it")
    return set(fn(text, min_tokens))


_LANG_ALIASES = {"js": "javascript", "node": "javascript", "ts": "typescript", "cs": "csharp", "c#": "csharp",
                 "c++": "cpp", "rs": "rust", "rb": "ruby", "sh": "shell", "bash": "shell", "py": "python",
                 "kt": "kotlin", "golang": "go"}
_REC_LANG_KEYS = ("language", "lang", "programming_language")


def _record_lang(val: Any, entry_lang: Optional[str]) -> Optional[str]:
    """The language of one eval record (MultiPL-E mixes languages inside one file); the registry entry's ``lang`` is the
    fallback."""
    if isinstance(val, dict):
        for k in _REC_LANG_KEYS:
            v = val.get(k)
            if isinstance(v, str) and v.strip():
                c = v.strip().casefold()
                return _LANG_ALIASES.get(c, c)
    if isinstance(entry_lang, str) and entry_lang.strip():
        c = entry_lang.strip().casefold()
        return _LANG_ALIASES.get(c, c)
    return None


_EXERCISE_REPO = re.compile(r"(?:eval|bench|leetcode|exercise|exercism|solutions?|swe-?bench|humaneval|mbpp|"
                            r"codeforces|agent|kata|interview|algorithms?)", re.I)


_HE_DEF = re.compile(r"(?m)^def[ \t]+(\w+)[ \t]*\([^\n]*:[ \t]*$")


def _renamed_ast_seed(lang: str, text: str, hashes: set[int], parsers: Any) -> Optional[dict[str, Any]]:
    """An eval string with every identifier renamed, kept only when it still hashes into ``hashes`` (self-checking)."""
    parser = parsers.get(lang)
    rename = getattr(parser, "rename_identifiers", None)
    if rename is None:
        return None
    renamed = rename(text, "canary_renamed_")
    if renamed == text or hashes.isdisjoint(token_ast_hashes(lang, renamed, parsers)):
        return None
    return {"lang": lang, "text": renamed}


def _set_name(entry: dict[str, Any]) -> Optional[str]:
    """``humaneval`` for the entry ``evalsets:humaneval/problems.jsonl``; None for the repo/scratch eval files."""
    if entry.get("root") != "evalsets":
        return None
    return _norm_slash(entry["path"]).split("/")[0]


def _synthetic_cs_shell() -> str:
    """The MultiPL-E C# prompt shell as ``multipl_e_shell`` describes it (UNVERIFIED, see above): the ``using`` block
    and ``class Problem``. Used so the shell regex itself is exercised even when the export has no C# record."""
    usings = "".join(f"using {u};\n" for u in _CS_USINGS)
    return usings + "class Problem {\n    public static long Solve(long n) {\n        return n * 2;\n    }\n}\n"


def _collect_canary_seed(seeds: dict[str, Any], set_name: str, val: dict[str, Any]) -> None:
    """Keeps the first usable record of each kind (see the module doc for the export schema)."""
    if set_name == "humaneval" and "humaneval" not in seeds:
        prompt, sol = val.get("prompt"), val.get("canonical_solution") or val.get("solution")
        if isinstance(prompt, str) and isinstance(sol, str) and len(sol.split()) >= 12:
            defs = _HE_DEF.findall(prompt)
            entry = val.get("entry_point") if isinstance(val.get("entry_point"), str) else (defs[-1] if defs else None)
            if entry and entry in defs:
                sig = next(m.group(0) for m in _HE_DEF.finditer(prompt) if m.group(1) == entry)
                seeds["humaneval"] = {"entry_point": entry, "signature": sig, "solution": sol}
    elif set_name == "mbpp" and "mbpp" not in seeds:
        text = val.get("text") or val.get("prompt")
        if isinstance(text, str) and len(text.split()) >= 20:
            seeds["mbpp"] = {"prompt": text}
    elif set_name == "multipl_e" and "multipl_e_csharp" not in seeds:
        prompt = val.get("prompt")
        if isinstance(prompt, str) and "class Problem" in prompt and multipl_e_shell(prompt, "csharp") == "csharp":
            seeds["multipl_e_csharp"] = {"text": prompt}


class TitleIndex:
    """Problem titles matched without testing every title against every file.

    A Latin title is normalised to its words (``[^\\W_]+``, casefolded, joined by one space) and indexed by its first two
    words (one word for a one-word title); a CJK run of three or more characters is indexed by its first three. A file is
    normalised the same way once, its word pairs / CJK trigrams are intersected with the index (set operations), and only
    the titles whose anchor occurs are verified as a whole-word substring. Cost is linear in the file, not in the number
    of titles times the file length."""

    def __init__(self, titles: Iterable[str] = ()):
        self.latin: dict[tuple[str, ...], list[str]] = {}
        self.cjk: dict[str, list[str]] = {}
        self.size = 0
        for t in titles:
            self.add(t)

    def add(self, title: str) -> None:
        low = title.casefold()
        runs = _CJK_RUN.findall(low)
        for run in runs:
            self.cjk.setdefault(run[:3], []).append(run)
            self.size += 1
        rest = _CJK_RUN.sub(" ", low)
        words = _WORD_TOK.findall(rest)
        if words and len(" ".join(words)) >= 6:
            self.latin.setdefault(tuple(words[:2]), []).append(" ".join(words))
            self.size += 1

    def __len__(self) -> int:
        return self.size

    def search(self, text_low: str) -> Optional[str]:
        """The first indexed title found in the casefolded ``text_low``, else None."""
        if not self.size:
            return None
        if self.cjk:
            runs = _CJK_RUN.findall(text_low)
            for run in runs:
                for i in range(len(run) - 2):
                    for cand in self.cjk.get(run[i:i + 3], ()):
                        if cand in run[i:]:
                            return cand
        if self.latin:
            words = _WORD_TOK.findall(_CJK_RUN.sub(" ", text_low))
            if words:
                joined = " " + " ".join(words) + " "
                keys = set(zip(words, words[1:]))
                keys.update((w,) for w in set(words))
                for k in keys & self.latin.keys():
                    for cand in self.latin[k]:
                        if " " + cand + " " in joined:
                            return cand
        return None


class DeconSuite:
    """Everything the gate checks against, built once from a freeze (or from explicit parts in tests).

    ``canary_seeds`` holds one usable record per canary kind taken from the frozen eval sets, and ``canary_required`` is
    True for a suite built from a freeze: such a suite must be able to supply them (``canary.decon_canaries``)."""

    # A number on its own is not a problem id. A site name before it is enough ("LeetCode 2", "lc-2"). "problem" and
    # "question" need punctuation around the number ("question_1", "problem #2", "Problem 2: two sum"); a bare "problem
    # 2 of the sheet" is prose. "no" is too common a word: it only counts before an id of at least three digits
    # ("no. 724"), never for "there is no 2nd argument" or "no 2".
    _STRONG = r"(?:leetcode|lintcode|lc)[ _#:\-.]{0,3}0*(?:@IDS@)(?![A-Za-z0-9])"
    _PUNCT = (r"(?:problem|question)(?:[ ]{0,2}[#_\-:.][ ]{0,2}0*(?:@IDS@)(?![A-Za-z0-9])"
              r"|[ ]{1,2}0*(?:@IDS@)(?=[ ]{0,1}[:.)\-](?:[ ]|$)))")
    _WEAK = r"no[ _#:\-.]{0,3}0*(?:@IDS@)(?![A-Za-z0-9])"

    def __init__(self, *, base: Any = None, ngrams13: Optional[set[int]] = None, token_ast: Optional[set[int]] = None,
                 titles: Optional[set[str]] = None, numeric_ids: Optional[set[str]] = None,
                 skeletons: Optional[set[str]] = None, freeze_sha256: Optional[str] = None,
                 problem_id_strings: Optional[set[str]] = None, canary_seeds: Optional[dict[str, Any]] = None,
                 canary_required: bool = False, token_ast_required: bool = False,
                 token_ast_langs: Optional[set[str]] = None):
        self.base = base
        self.token_ast_required = token_ast_required
        self.token_ast_langs = frozenset(token_ast_langs or ())  # languages whose eval records yielded AST hashes
        self.ngrams13 = ngrams13 or set()
        self.token_ast = token_ast or set()
        self.titles = titles or set()
        self.title_index = TitleIndex(self.titles)
        self.id_strings = problem_id_strings or set()
        self.numeric_ids = numeric_ids or set()
        self.skeletons = skeletons or set()
        self.freeze_sha256 = freeze_sha256
        self.canary_seeds = canary_seeds or {}
        self.canary_required = canary_required
        self._num_rx = None
        if self.numeric_ids:
            alt = lambda ids: "|".join(sorted(map(re.escape, ids), key=lambda x: (-len(x), x)))  # noqa: E731
            ids3 = [i for i in self.numeric_ids if len(i) >= 3]
            parts = [self._STRONG.replace("@IDS@", alt(self.numeric_ids)), self._PUNCT.replace("@IDS@", alt(self.numeric_ids))]
            if ids3:
                parts.append(self._WEAK.replace("@IDS@", alt(ids3)))
            self._num_rx = re.compile(r"(?i)\b(?:" + "|".join(parts) + ")")

    @classmethod
    def from_freeze(cls, freeze: dict[str, Any], registry_path: Path, *, parsers: Any = None,
                    with_base: bool = True, require_token_ast: Optional[bool] = None) -> "DeconSuite":
        """Builds the suite from a verified freeze. ``parsers`` enables the token-AST tier; with parsers given (the default
        for ``require_token_ast``) a suite whose AST hash set comes out empty is refused with ``DeconAstTierError``, because
        an inert tier is indistinguishable from a passing one. Passing ``parsers=None`` builds without the tier."""
        if require_token_ast is None:
            require_token_ast = parsers is not None
        verify_freeze(freeze, registry_path)
        files = [(_resolve(e, Path(registry_path), freeze), e) for e in freeze["entries"]]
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
        seeds: dict[str, Any] = {}
        ast_langs: set[str] = set()  # languages that yielded hashes: a parser for them that cannot hash must raise
        # (lang, text, hashes) of every eval string that hashed; renamed only after the loop, and only until one passes
        ast_candidates: list[tuple[str, str, set[int]]] = []
        for p, e in files:
            for val in _iter_json_values(p):
                rec_lang = _record_lang(val, e.get("lang"))
                for key, s in _walk_strings(val):
                    ng |= ngram_hashes(s)
                    lk = key.lower()
                    if lk in _NUMBERED_KEYS and s.isdigit():
                        nums.add(str(int(s)))
                    if lk in _TITLE_KEYS and (len(s) >= 6 or len(_CJK.findall(s)) >= 3):
                        titles.add(s.casefold())
                    if lk in _SHELL_KEYS and s.strip():
                        skel.add(shell_skeleton(s))
                    if rec_lang and parsers is not None and len(s) > 80:
                        hs = token_ast_hashes(rec_lang, s, parsers)
                        if hs:
                            tast |= hs
                            ast_langs.add(rec_lang)
                            ast_candidates.append((rec_lang, s, hs))
                if isinstance(val, dict):
                    for k in _NUMBERED_KEYS:
                        v = val.get(k)
                        if isinstance(v, int) and not isinstance(v, bool):
                            nums.add(str(v))
                    set_name = _set_name(e)
                    if set_name:
                        _collect_canary_seed(seeds, set_name, val)
        for c_lang, c_text, c_hashes in ast_candidates:
            # the seed must reach the token-AST tier: DeconSuite.check tries the base and 13-gram tiers first, so a renamed
            # text that either of them already catches would pass with an inert AST tier. Checked against the complete
            # 13-gram set (hence after the loop); renaming stops at the first candidate that passes.
            ren = _renamed_ast_seed(c_lang, c_text, c_hashes, parsers)
            if ren is None or not ng.isdisjoint(ngram_hashes(ren["text"])):
                continue
            if base is not None and base.check_document(ren["text"]):
                continue
            seeds["token_ast"] = ren
            break
        del ast_candidates
        if require_token_ast and not tast:
            raise DeconAstTierError(
                "the token-AST decontamination tier has no hashes: no non-Python eval record yielded a function body "
                "(missing 'lang' on the registry entry/record, no tree-sitter grammar installed, or bodies shorter than the "
                "token floor). Refusing to run with an inert tier.")
        seeds.setdefault("multipl_e_csharp_synthetic", {"text": _synthetic_cs_shell()})
        return cls(base=base, ngrams13=ng, token_ast=tast, titles=titles, numeric_ids=nums, skeletons=skel,
                   freeze_sha256=freeze["eval_freeze_sha256"], problem_id_strings=id_strings,
                   canary_seeds=seeds, canary_required=True, token_ast_required=bool(require_token_ast),
                   token_ast_langs=ast_langs)

    def check(self, row: Row, parsers: Any = None) -> Optional[str]:
        text = row.text or ""
        if self.base is not None:
            r = self.base.check_document(text)
            if r:
                return str(r)
        if self.ngrams13 and not self.ngrams13.isdisjoint(ngram_hashes(text)):
            return "13gram"
        if self.token_ast and row.lang and row.lang != "python":
            if not self.token_ast.isdisjoint(token_ast_hashes(row.lang, text, parsers, covered=self.token_ast_langs)):
                return "token_ast"
        shell = multipl_e_shell(text, row.lang)
        if shell:
            return "multipl_e_shell"
        low = text.casefold() + "\n" + (row.path or "").casefold()
        if self.title_index.search(low) is not None:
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
        if suite.token_ast_required and not suite.token_ast:
            raise DeconAstTierError("the token-AST decontamination tier is required but empty: refusing to run (fail closed)")
        r = suite.check(row, ctx.parsers)
        if r:
            row.upstream["decon_repo_like"] = bool(_EXERCISE_REPO.search((row.repo or "") + "/" + (row.path or "")))
            return self.drop(f"decon:{r}")
        return self.keep()
