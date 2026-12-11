"""Language scope (the 25 canonical languages, plus the opt-in languages of extra_langs) and the English-comment gate. No language-ID model."""
from __future__ import annotations

import functools
import io
import re
import tokenize
import unicodedata
from typing import Any, Optional

from . import extra_langs, reuse
from .framework import Gate, GateResult, Row, RunContext

_ALIASES = {
    "c++": "cpp", "c#": "csharp", "c-sharp": "csharp", "csharp": "csharp", "cpp": "cpp", "bash": "shell", "sh": "shell",
    "shellscript": "shell", "zsh": "shell", "batchfile": "batch", "bat": "batch", "docker": "dockerfile",
    "js": "javascript", "ts": "typescript", "py": "python", "golang": "go", "kt": "kotlin", "rb": "ruby",
    "ps1": "powershell", "md": "markdown", "yml": "yaml",
}


def canonical_from_label(label: Any, extended: bool = False) -> Optional[str]:
    """Dataset language label -> one of the 25 canonical keys, or None.

    ``extended=True`` additionally resolves the languages of ``extra_langs.NEW_LANGS`` when the 25-language lookup finds
    nothing, so the answer for every label the 25 know is the same either way. Callers pass ``extra_langs.extended_for``
    of the source's language set; the default keeps every existing source on the 25-language behaviour.
    """
    if not isinstance(label, str) or not label.strip():
        return None
    key = label.strip().lower()
    if key in reuse.CANONICAL_LANGS:
        return key
    if key in _ALIASES:
        return _ALIASES[key]
    mapped = reuse.fm.GITHUB_LANG_MAP.get(label.strip())
    if mapped:
        return mapped
    mapped = reuse.fm.STARCODER_FOLDER_MAP.get(key)
    if mapped is None and extended:
        return extra_langs.label_to_key(label)
    return mapped


def canonical_from_path(path: str, extended: bool = False) -> Optional[str]:
    gh = reuse.fm.github_lang_from_path(path)
    if gh:
        got = reuse.fm.GITHUB_LANG_MAP.get(gh) or reuse.fm.GITHUB_LANG_MAP.get(gh.title())
        if got is None and extended:
            return extra_langs.path_to_key(path)  # e.g. ``.asm`` is "Assembly" upstream, which the 25 do not map
        return got
    low = (path or "").lower()
    for ext, lang in ((".json", "json"), (".yaml", "yaml"), (".yml", "yaml"), (".kt", "kotlin"), (".kts", "kotlin"),
                      (".mk", "makefile"), (".cmake", "cmake")):
        if low.endswith(ext):
            return lang
    return extra_langs.path_to_key(path) if extended else None


class LanguageScopeGate(Gate):
    """Gate 1. Sets ``row.lang`` to the canonical key."""
    id = "lang_scope"

    def check(self, row: Row, ctx: RunContext) -> GateResult:
        spec = ctx.spec
        if row.config is not None and row.config in spec.excluded_configs:
            return self.drop("config_excluded", config=row.config)
        ext = extra_langs.extended_for(spec.languages)
        lang = canonical_from_label(row.lang, ext)
        if lang is None and not (isinstance(row.lang, str) and row.lang.strip()):
            lang = canonical_from_path(row.path, ext)
            if lang is None:
                return self.drop("lang_unmapped")
        if lang is None:
            return self.drop("lang_outside_25", label=str(row.lang)[:40])
        row.lang = lang
        if lang not in spec.languages:
            return self.drop("lang_not_in_source_scope", lang=lang)
        return self.keep(lang=lang)


# --------------------------------------------------------------------------- comment extraction

_LINE = {"hash": ("#",), "slash": ("//",), "dash": ("--",), "none": ()}
_FAMILY: dict[str, dict[str, Any]] = {}


def _cfg(line: tuple[str, ...], block: tuple[tuple[str, str], ...], quotes: str) -> dict[str, Any]:
    return {"line": line, "block": block, "quotes": quotes}


_FAMILY.update({
    "python": _cfg(("#",), (), "\"'"),
    "shell": _cfg(("#",), (), "\"'"), "powershell": _cfg(("#",), (("<#", "#>"),), "\"'"),
    "makefile": _cfg(("#",), (), ""), "dockerfile": _cfg(("#",), (), ""), "cmake": _cfg(("#",), (), "\""),
    "yaml": _cfg(("#",), (), ""), "ruby": _cfg(("#",), (("=begin", "=end"),), "\"'"),
    "c": _cfg(("//",), (("/*", "*/"),), "\""), "cpp": _cfg(("//",), (("/*", "*/"),), "\""),
    "csharp": _cfg(("//",), (("/*", "*/"),), "\""), "java": _cfg(("//",), (("/*", "*/"),), "\""),
    "javascript": _cfg(("//",), (("/*", "*/"),), "\"'`"), "typescript": _cfg(("//",), (("/*", "*/"),), "\"'`"),
    "go": _cfg(("//",), (("/*", "*/"),), "\"`"), "rust": _cfg(("//",), (("/*", "*/"),), "\""),
    "kotlin": _cfg(("//",), (("/*", "*/"),), "\""), "php": _cfg(("//", "#"), (("/*", "*/"),), "\"'"),
    "css": _cfg((), (("/*", "*/"),), "\"'"), "sql": _cfg(("--",), (("/*", "*/"),), "'"),
    "lua": _cfg(("--",), (("--[[", "]]"),), "\"'"), "html": _cfg((), (("<!--", "-->"),), ""),
    "batch": _cfg(("::", "REM ", "rem "), (), ""),
})
# Languages added after the 25 (``extra_langs``). Assembly dialects differ: ``;`` (x86 NASM/MASM, Z80, 6502), ``#`` (GAS on
# x86 / RISC-V / MIPS, and preprocessor lines, which then count as comment text), ``//`` and ``/* */`` (GAS C-style, ARM64),
# ``@`` (ARM GAS). ``!`` (SPARC), ``|`` (m68k GAS) and column-0 ``*`` (m68k) are not recognised.
_C_LIKE = _cfg(("//",), (("/*", "*/"),), "\"")
_FAMILY.update({
    "assembly": _cfg((";", "#", "//", "@"), (("/*", "*/"),), "\"'"),
    "hlsl": _C_LIKE, "glsl": _C_LIKE, "cuda": _C_LIKE, "wgsl": _C_LIKE,
    "xml": _cfg((), (("<!--", "-->"),), ""), "toml": _cfg(("#",), (), "\"'"),
})


def _skip_string(text: str, i: int, q: str, n: int, dead: Optional[set[int]] = None) -> int:
    """End index (exclusive) of a single-line string starting at ``i``, or -1 when it does not close on its line.

    ``dead`` (optional, one set per quote character per scan) memoises positions from which a scan is known to fail: what the
    scan does from position ``j`` depends only on ``j`` and ``q``, so a later opener that reaches a dead position fails too.
    That keeps a long line of unclosed, escaped quotes linear instead of quadratic; the result is the same either way.
    """
    j = i + 1
    seen: list[int] = []
    while j < n:
        if dead is not None:
            if j in dead:
                dead.update(seen)
                return -1
            seen.append(j)
        c = text[j]
        if c == "\\":
            j += 2
            continue
        if c == q:
            return j + 1
        if c == "\n":
            if dead is not None:
                dead.update(seen)
            return -1
        j += 1
    if dead is not None:
        dead.update(seen)
    return -1


def _scan_comments(text: str, cfg: dict[str, Any]) -> list[tuple[int, int]]:
    markers = [m for m in cfg["line"]] + [b[0] for b in cfg["block"]] + list(cfg["quotes"])
    if not markers:
        return []
    rx = re.compile("|".join(re.escape(m) for m in sorted(set(markers), key=len, reverse=True)))
    spans: list[tuple[int, int]] = []
    dead: dict[str, set[int]] = {}
    n = len(text)
    i = 0
    while i < n:
        m = rx.search(text, i)
        if not m:
            break
        tok, s = m.group(0), m.start()
        if tok in cfg["quotes"] and len(tok) == 1:
            end = _skip_string(text, s, tok, n, dead.setdefault(tok, set()))
            i = end if end > 0 else s + 1
            continue
        blk = next((b for b in cfg["block"] if b[0] == tok), None)
        if blk is not None:
            e = text.find(blk[1], s + len(tok))
            e = n if e < 0 else e + len(blk[1])
            spans.append((s, e))
            i = e
            continue
        e = text.find("\n", s)
        e = n if e < 0 else e
        spans.append((s, e))
        i = e
    return spans


def _python_spans(text: str) -> list[tuple[int, int]]:
    starts = [0]
    for m in re.finditer("\n", text):
        starts.append(m.end())
    spans: list[tuple[int, int]] = []
    prev: Optional[int] = None
    pending: Optional[tuple[int, int]] = None
    try:
        for tok in tokenize.generate_tokens(io.StringIO(text).readline):
            t = tok.type
            if t == tokenize.COMMENT:
                a = starts[tok.start[0] - 1] + tok.start[1]
                spans.append((a, starts[tok.end[0] - 1] + tok.end[1]))
                continue
            if t == tokenize.NL:
                continue
            if pending is not None:
                if t == tokenize.NEWLINE:
                    spans.append(pending)
                pending = None
            if t == tokenize.STRING and prev in (None, tokenize.NEWLINE, tokenize.INDENT, tokenize.DEDENT,
                                                 tokenize.ENCODING):
                pending = (starts[tok.start[0] - 1] + tok.start[1], starts[tok.end[0] - 1] + tok.end[1])
            prev = t
    except (tokenize.TokenError, IndentationError, SyntaxError, ValueError):
        return _scan_comments(text, _FAMILY["python"])
    return spans


def comment_spans(lang: str, text: str, parsers: Any = None) -> list[tuple[int, int]]:
    """Character spans of comments (and Python docstrings). Markdown: the whole text. JSON: none."""
    if lang == "markdown":
        return [(0, len(text))]
    if lang == "json" or not text:
        return []
    if parsers is not None and hasattr(parsers, "comment_spans"):
        got = parsers.comment_spans(lang, text)
        if got is not None:
            return got
    if lang == "python":
        return _python_spans(text)
    cfg = _FAMILY.get(lang)
    return _scan_comments(text, cfg) if cfg else []


# --------------------------------------------------------------------------- English scope

_EN = frozenset("""the of and to in is that it for this with as are be on by or an if not from will can we you which when
return returns should may all any each was has have but then than so there their they these those used use using
into also its only more other such what where while whether would could does do did been being how about after before
between both our your them his her she him let set get true false none null value values default given must""".split())
_OTHER: dict[str, frozenset[str]] = {k: frozenset(v.split()) - _EN for k, v in {
    "es": "el la los las de que y en un una es por con para se del al como más pero su sus este esta eso lo le ya muy sin sobre entre también cuando donde esto estos están hay ser fue son",
    "pt": "os as de que em um uma é por com para não se do da dos das como mais mas seu sua isso este esta ao nos nas são foi pelo pela também quando onde",
    "fr": "le la les des et en un une est pour que qui dans pas sur avec ce cette au aux du ne se par plus sont être nous vous cette ces aussi mais comme lors",
    "de": "der die das und ist nicht ein eine zu den mit für auf von dem des sich auch im wird werden sind oder wenn dass aber wie nach bei",
    "it": "il lo gli di che è per con una un non si come più ma sono della del nel anche questo questa quando dove sono essere",
    "nl": "de het een en van dat op te voor met niet zijn als aan er maar ook wordt worden dit deze naar bij",
    "id": "yang dan di dengan untuk dari ini itu tidak pada adalah akan ke atau juga dapat sebuah oleh karena jika",
    "tr": "ve bir bu için ile olarak da de çok daha gibi ama veya değil eğer olan",
    "vi": "và của là có không được cho một những các trong này để khi với",
    "pl": "nie się na jest do że to jak ale po czy oraz dla przez lub gdy",
}.items()}
_OTHER_ALL = frozenset().union(*_OTHER.values())
_LETTERS = re.compile(r"[^\W\d_]+")


@functools.lru_cache(maxsize=4096)
def _is_latin(ch: str) -> bool:
    try:
        return unicodedata.name(ch).startswith("LATIN")
    except ValueError:
        return False


def english_metrics(comment_text: str) -> dict[str, Any]:
    words = _LETTERS.findall(comment_text)
    letters = sum(len(w) for w in words)
    non_latin = sum(len(w) for w in words if not _is_latin(w[0])) if letters else 0
    en = other = 0
    for w in words:
        lw = w.lower()
        if len(lw) < 2:
            continue
        if lw in _EN:
            en += 1
        elif lw in _OTHER_ALL:
            other += 1
    tot = en + other
    return {"comment_letters": letters, "non_latin_frac": (non_latin / letters) if letters else 0.0,
            "en_stop_hits": en, "other_stop_hits": other, "en_stop_share": (en / tot) if tot else 1.0}


class EnglishScopeGate(Gate):
    """Gate 12. Judges comment/prose text only; identifiers and string literals are ignored."""
    id = "english"

    def __init__(self, min_letters: int = 200, max_non_latin: float = 0.30, min_hits: int = 10,
                 max_other_share: float = 0.5):
        self.min_letters, self.max_non_latin = min_letters, max_non_latin
        self.min_hits, self.max_other_share = min_hits, max_other_share

    @classmethod
    def from_policy(cls, policy: dict[str, Any]) -> "EnglishScopeGate":
        e = policy["english"]
        return cls(e["min_comment_letters"], e["max_non_latin_frac"], e["min_stopword_hits"], e["max_non_english_share"])

    def check(self, row: Row, ctx: RunContext) -> GateResult:
        if row.text is None:
            return self.skip("no_text")
        spans = comment_spans(row.lang or "", row.text, ctx.parsers)
        comment = "\n".join(row.text[a:b] for a, b in spans)
        m = english_metrics(comment)
        row.upstream["english"] = {k: (round(v, 4) if isinstance(v, float) else v) for k, v in m.items()}
        if m["comment_letters"] < self.min_letters:
            row.tags.add("english_unjudged")
            return self.keep(**m, judged=False)
        hits = m["en_stop_hits"] + m["other_stop_hits"]
        if m["non_latin_frac"] > self.max_non_latin:
            return self.drop("non_english_comments", **m)
        if hits >= self.min_hits and (m["other_stop_hits"] / hits) > self.max_other_share:
            return self.drop("non_english_comments", **m)
        return self.keep(**m, judged=True)
