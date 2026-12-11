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

_INCLUDE = re.compile(r"^\s*#\s*(include|include_next|import|embed)\b(.*)$", re.M)
_ANGLE = re.compile(r"^\s*<([^>]+)>\s*(?:(?://|/\*).*)?$")
_C_BANNED = re.compile(r"\b(asm|__asm__|__asm|__has_embed|__has_include_next)\b|\.incbin|#\s*pragma\s+(?:comment|weak)\b")
_FUNC = re.compile(r"\)\s*\{")

C_EXT = {".c": "c"}
CXX_EXT = {".cc": "cpp", ".cpp": "cpp", ".cxx": "cpp"}
RUST_EXT = {".rs": "rust"}


def language_of(path: str) -> Optional[str]:
    ext = Path(path).suffix.lower()
    return C_EXT.get(ext) or CXX_EXT.get(ext) or RUST_EXT.get(ext)


def c_reject_reason(text: str, lang: str = "c") -> Optional[str]:
    """None when the C/C++ file may be compiled, else a short reason code."""
    n = len(text.encode("utf-8", "replace"))
    if n < MIN_BYTES:
        return "too_small"
    if n > MAX_BYTES or text.count("\n") > MAX_LINES:
        return "too_large"
    if "\x00" in text:
        return "binary"
    for m in _INCLUDE.finditer(text):
        kind, rest = m.group(1), m.group(2)
        if kind != "include":
            return f"directive_{kind}"
        am = _ANGLE.match(rest)
        if not am:
            return "local_or_computed_include"
        name = am.group(1).strip()
        if "/" in name or "\\" in name or ".." in name:
            return "path_include"
        ok = (C_STD_HEADERS | CXX_WRAPPERS) if lang == "cpp" else C_STD_HEADERS
        if name not in ok:
            return "unstubbed_header"
    if _C_BANNED.search(text):
        return "asm_or_embed"
    if not _FUNC.search(text):
        return "no_function"
    return None


_RS_BANNED = re.compile(
    r"\b(include_str|include_bytes|include|env|option_env|asm|global_asm|concat_idents|compile_error)\s*!"
    r"|#!?\[\s*(feature|path|link|link_name|proc_macro|global_allocator|panic_handler)\b"
    r"|\bextern\s+crate\b|^\s*(?:pub\s+)?mod\s+\w+\s*;|\bproc_macro\b", re.M)
_RS_USE = re.compile(r"^\s*(?:pub(?:\([\w: ]+\))?\s+)?use\s+(?:::)?(\w+)", re.M)
_RS_OK_ROOTS = frozenset({"std", "core", "alloc", "self"})
_RS_SIBLING = re.compile(r"(?<![\w:])(?:crate|super)::")
_RS_DERIVE = re.compile(r"#\[\s*derive\s*\(([^)]*)\)\s*\]")
_RS_STD_DERIVES = frozenset({"Debug", "Clone", "Copy", "PartialEq", "Eq", "PartialOrd", "Ord", "Hash", "Default"})


def rust_reject_reason(text: str) -> Optional[str]:
    n = len(text.encode("utf-8", "replace"))
    if n < MIN_BYTES:
        return "too_small"
    if n > MAX_BYTES or text.count("\n") > MAX_LINES:
        return "too_large"
    if "\x00" in text:
        return "binary"
    if _RS_BANNED.search(text):
        return "banned_construct"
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
