"""Unit selection: which source files may be handed to a compiler at all. Pure functions, stdlib only.

A unit is one source file that must compile alone against the stub headers in ``stubs/``. Everything that would let the
compiler read a file we did not choose (local or absolute includes, ``#embed``, ``include_str!``, ``#[path]``, ``mod x;``) or
run code at compile time (proc macros, build scripts, ``asm!``) is rejected here, before any compiler starts. The sandbox is the
second layer, not the first.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Optional

STUB_DIR = Path(__file__).resolve().parent / "stubs"
MIN_BYTES, MAX_BYTES, MAX_LINES = 150, 32_768, 1_200

C_STD_HEADERS = frozenset(p.name for p in STUB_DIR.glob("*.h")) if STUB_DIR.is_dir() else frozenset()
CXX_WRAPPERS = frozenset(p.name for p in STUB_DIR.iterdir() if p.is_file() and "." not in p.name) if STUB_DIR.is_dir() else frozenset()

_WS = r"[ \t\f\v]"
# A directive line: optional blanks, `#` (or its digraph `%:`), optional blanks, then the directive name and the rest of the line.
_INCLUDE = re.compile(r"^" + _WS + r"*(?:#|%:)" + _WS + r"*(\w*)(.*)$", re.M)
_ALLOWED_DIRECTIVES = frozenset({"include", "define", "undef", "if", "ifdef", "ifndef", "elif", "else", "endif", "pragma", "error",
                                 "warning"})  # `line` is NOT allowed: `#line 1 "../x.h"` makes gcc echo that file's text into caret diagnostics


# Strictest-simple rules (yield is not a goal here): no C++ raw string literals at all, and no line continuation inside a directive.
_RAW_STRING = re.compile(r'(?<![A-Za-z0-9_])(?:u8|u|U|L)?R"')
_DIRECTIVE_SPLICE = re.compile(r"^" + _WS + r"*(?:#|%:)[^\n]*\\[ \t\f\v]*\n", re.M)


_PRAGMA_OK = re.compile(r"^" + _WS + r"*(?:once|pack|STDC|GCC" + _WS + r"+diagnostic|clang" + _WS + r"+diagnostic)\b")


def normalize_newlines(text: str) -> str:
    """CR and CRLF become LF, so a lone CR cannot hide a directive from one reader and show it to another."""
    return text.replace("\r\n", "\n").replace("\r", "\n")


def _directive_kind_problem(kind: str, rest: str) -> Optional[str]:
    """None for an allowlisted directive (or the null directive ``#`` alone); else the reason code."""
    if kind == "":
        return None if not rest.strip() else "directive_unknown"  # `#` followed by anything else is not a directive we know
    if kind not in _ALLOWED_DIRECTIVES:
        return f"directive_{kind}"
    if kind == "pragma" and not _PRAGMA_OK.match(rest):
        return "pragma_not_allowed"  # GCC dependency, GCC poison, clang __debug, include_alias, comment, weak ... all rejected
    return None
_ANGLE = re.compile(r"^" + _WS + r"*<([^>]+)>" + _WS + r"*$")
_C_BANNED = re.compile(r"\b(asm|__asm__|__asm|_Pragma|__has_include|__has_include_next|__has_embed|__has_c_attribute"
                       r"|__DATE__|__TIME__|__TIMESTAMP__)\b|\.incbin")
_FUNC = re.compile(r"\)\s*\{")
# Trigraphs are NOT mapped: gcc and clang in gnu modes ignore them, so mapping them would make the filter read a different file than
# the compiler. Any `??` + one of `=/'()!<>-` rejects the unit instead.
_TRIGRAPH_ANY = re.compile(r"\?\?[=/'()!<>-]")
_SPLICE = re.compile(r"\\[ \t]*\r?\n")


def c_translation_phases_1_to_3(text: str) -> str:
    """What the preprocessor sees after phases 1-3 (trigraphs are rejected earlier, never mapped): backslash-newline splices joined (also with trailing blanks, which gcc accepts), comments replaced by one space
    (string and character literals are skipped), and the ``%:`` digraph read as ``#``. The include and ban checks run on
    this text, so ``#\\<newline>include``, ``#/**/include`` and ``%:include`` are seen as ``#include``."""
    text = _SPLICE.sub("", text)
    out: list[str] = []
    i, n = 0, len(text)
    while i < n:
        c = text[i]
        if c == "/" and text.startswith("//", i):
            j = text.find("\n", i)
            i = n if j < 0 else j
            out.append(" ")
        elif c == "/" and text.startswith("/*", i):
            j = text.find("*/", i + 2)
            nl = text.count("\n", i, n if j < 0 else j)
            out.append(" " + "\n" * nl)  # keep line structure so a directive cannot swallow the next line
            i = n if j < 0 else j + 2
        elif c in "\"'":
            j = i + 1
            while j < n and text[j] not in (c, "\n"):
                j += 2 if text[j] == "\\" else 1
            out.append(text[i:j + 1])
            i = j + 1
        else:
            out.append(c)
            i += 1
    return "".join(out).replace("%:%:", "##").replace("%:", "#")


C_EXT = {".c": "c"}
CXX_EXT = {".cc": "cpp", ".cpp": "cpp", ".cxx": "cpp"}
RUST_EXT = {".rs": "rust"}


def language_of(path: str) -> Optional[str]:
    ext = Path(path).suffix.lower()
    return C_EXT.get(ext) or CXX_EXT.get(ext) or RUST_EXT.get(ext)


_INCLUDE_LINE = re.compile(r"^" + _WS + r"*(?:#|%:)" + _WS + r"*include\b(.*)$", re.M)


def _include_target_problem(text: str, lang: str) -> Optional[str]:
    """Every include directive in ``text`` (raw or splice-joined, comments NOT stripped) must be ``<name>`` with a stubbed ``name``:
    no quoted target and no absolute or relative path, anywhere, even inside what the stripper believes is a comment."""
    ok = (C_STD_HEADERS | CXX_WRAPPERS) if lang == "cpp" else C_STD_HEADERS
    for m in _INCLUDE_LINE.finditer(text):
        am = _ANGLE.match(re.sub(r"/\*.*?\*/|//.*$", "", m.group(1)))
        if not am:
            return "local_or_computed_include"
        name = am.group(1).strip()
        if "/" in name or "\\" in name or ".." in name:
            return "path_include"
        if name not in ok:
            return "unstubbed_header"
    return None


def c_reject_reason(text: str, lang: str = "c") -> Optional[str]:
    """None when the C/C++ file may be compiled, else a short reason code. The directive checks see phases 1-3 output."""
    n = len(text.encode("utf-8", "replace"))
    if n < MIN_BYTES:
        return "too_small"
    if n > MAX_BYTES or text.count("\n") > MAX_LINES:
        return "too_large"
    if "\x00" in text:
        return "binary"
    text = normalize_newlines(text)
    if _C_BANNED.search(text):
        return "asm_or_embed"  # also on the raw text: a ban word hidden by an odd splice still shows here or below
    if _TRIGRAPH_ANY.search(text):
        return "trigraph"
    mapped = text
    if _SPLICE.search(mapped):
        return "line_continuation"  # blunt: a backslash-newline anywhere rejects the unit
    joined = _SPLICE.sub("", mapped)
    if _RAW_STRING.search(mapped) or _RAW_STRING.search(joined):
        return "raw_string_literal"
    if _DIRECTIVE_SPLICE.search(text):
        return "directive_line_continuation"
    if _C_BANNED.search(joined):
        return "asm_or_embed"
    bad = _include_target_problem(text, lang)
    if bad:
        return bad
    # Defence in depth against a lexing mismatch with the compiler (C++ digit separators 1'000, raw strings R"x(...)x" can
    # desync the comment/string stripper below): every `#` / `%:` line of the UNSTRIPPED text must be an allowlisted directive.
    for m in _INCLUDE.finditer(text):
        bad = _directive_kind_problem(m.group(1), m.group(2))
        if bad:
            return bad
    spliced = _SPLICE.sub("", text)  # the allowlist again on the splice-joined, still unstripped text
    for m in _INCLUDE.finditer(spliced):
        bad = _directive_kind_problem(m.group(1), m.group(2))
        if bad:
            return bad
    clean = c_translation_phases_1_to_3(text)
    if _C_BANNED.search(clean):
        return "asm_or_embed"
    for m in _INCLUDE.finditer(clean):
        kind, rest = m.group(1), m.group(2)
        bad = _directive_kind_problem(kind, rest)
        if bad:
            return bad
        if kind != "include":
            continue
        am = _ANGLE.match(rest)
        if not am:
            return "local_or_computed_include"
        name = am.group(1).strip()
        if "/" in name or "\\" in name or ".." in name:
            return "path_include"
        ok = (C_STD_HEADERS | CXX_WRAPPERS) if lang == "cpp" else C_STD_HEADERS
        if name not in ok:
            return "unstubbed_header"
    if not _FUNC.search(clean):
        return "no_function"
    return None


# Identifiers that can read a file or the environment at compile time. Banned ANYWHERE in the text (code, comments, strings),
# so renames (`use std::include_str as s`), `macro_rules!` that pass the name through, and path forms (`std::env!`) all fail.
_RS_BANNED_IDENT = re.compile(r"\b(include_str|include_bytes|include|env|option_env|asm|global_asm|concat_idents|compile_error|proc_macro|cfg_attr|debugger_visualizer|macro_rules)\b")
# Attributes that load other files or change linking, in any position and over several lines.
_RS_BANNED_ATTR = re.compile(r"#\s*!?\s*\[[^\]]*\b(feature|path|link|link_name|global_allocator|panic_handler)\b", re.S)
# Attribute allowlist: only attributes that cannot load a file, run code or change linking. Everything else is rejected;
# crate-level `#![...]` is restricted further.
_RS_ATTR = re.compile(r"#\s*(!?)\s*\[\s*(?:unsafe\s*\(\s*)?([A-Za-z_][\w]*(?:::[A-Za-z_]\w*)*)")
_RS_ATTR_COMMENT = re.compile(r"#\s*!?\s*(?:\[\s*)?(?://|/\*)")
_RS_ATTR_DOLLAR = re.compile(r"#\s*!?\s*\[[^\]]*\$", re.S)
_RS_META_FRAGMENT = re.compile(r":\s*meta\b")
_RS_ATTRS_OK = frozenset({"derive", "inline", "cfg", "allow", "warn", "deny", "forbid", "expect", "must_use", "repr", "test", "doc",
                          "non_exhaustive", "no_mangle", "cold", "track_caller", "deprecated", "automatically_derived",
                          "rustfmt::skip", "clippy::all", "ignore", "should_panic", "default", "derive_const"})
_RS_CRATE_ATTRS_OK = frozenset({"allow", "warn", "deny", "forbid", "doc"})
# Any `mod name;` (file module), whatever precedes it: `pub mod`, `pub(crate) mod`, after an attribute on the same line.
_RS_MOD_FILE = re.compile(r"\bmod\s+(?:r#)?\w+\s*;")
_RS_EXTERN_CRATE = re.compile(r"\bextern\s+crate\b")
_RS_USE = re.compile(r"^\s*(?:pub(?:\([\w: ]+\))?\s+)?use\s+(?:::)?(\w+)", re.M)
_RS_OK_ROOTS = frozenset({"std", "core", "alloc", "self"})
_RS_SIBLING = re.compile(r"(?<![\w:])(?:crate|super)::")
_RS_DERIVE = re.compile(r"#\[\s*derive\s*\(([^)]*)\)\s*\]")
_RS_STD_DERIVES = frozenset({"Debug", "Clone", "Copy", "PartialEq", "Eq", "PartialOrd", "Ord", "Hash", "Default"})


def rust_reject_reason(text: str) -> Optional[str]:
    text = normalize_newlines(text)
    n = len(text.encode("utf-8", "replace"))
    if n < MIN_BYTES:
        return "too_small"
    if n > MAX_BYTES or text.count("\n") > MAX_LINES:
        return "too_large"
    if "\x00" in text:
        return "binary"
    if _RS_BANNED_IDENT.search(text) or _RS_BANNED_ATTR.search(text) or _RS_MOD_FILE.search(text) or _RS_EXTERN_CRATE.search(text):
        return "banned_construct"
    if _RS_ATTR_COMMENT.search(text):
        return "attribute_obfuscation"  # `#` + comment + `[`: a reader that skips comments sees a different attribute
    if _RS_ATTR_DOLLAR.search(text) or _RS_META_FRAGMENT.search(text):
        return "attribute_macro_indirection"  # `$x` inside an attribute, or a `:meta` macro fragment, can build any attribute
    for m in _RS_ATTR.finditer(text):
        name = m.group(2)
        if name not in (_RS_CRATE_ATTRS_OK if m.group(1) else _RS_ATTRS_OK):
            return "attribute_not_allowed"
    if _RS_SIBLING.search(text):
        return "sibling_module_path"  # crate::x / super::x name modules that live in other files of the repository
    for m in _RS_USE.finditer(text):
        if m.group(1) not in _RS_OK_ROOTS:
            return "external_crate"
    for m in _RS_DERIVE.finditer(text):
        names = {x.strip().split("::")[-1] for x in m.group(1).split(",") if x.strip()}
        if not names <= _RS_STD_DERIVES:
            return "external_derive"
    if not re.search(r"\bfn\s+\w+", text):
        return "no_function"
    return None


def reject_reason(text: str, lang: str) -> Optional[str]:
    return rust_reject_reason(text) if lang == "rust" else c_reject_reason(text, lang)


def rust_crate_type(text: str) -> str:
    """``bin`` when the file has ``fn main`` (everything reachable from it is generated), else ``lib``."""
    return "bin" if re.search(r"(?m)^\s*(?:pub\s+)?fn\s+main\s*\(", text) else "lib"
