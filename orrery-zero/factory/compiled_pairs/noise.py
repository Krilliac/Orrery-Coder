"""Assembly noise stripping and symbol demangling for the compiled-pairs family.

Pure functions, stdlib only, no I/O, safe to call from any thread.

What is removed (it carries no information a reader of the source needs, or it is recomputable):
  * unwind / debug / section plumbing directives (``.cfi_*``, ``.file``, ``.loc``, ``.section``, ``.ident``, ``.size`` ...),
  * compiler comments (``# %bb.0:``, ``// %bb.0``, ``#APP``) on instruction lines,
  * local labels that no retained line refers to (``.LFB0``, ``.LFE0``, ``.Lfunc_end0``, ``.Ltmp3`` ...),
  * runs of blank lines.
What is kept: instructions, function labels, jump-target local labels, and the data directives that carry bytes
(``.string``, ``.asciz``, ``.quad`` ... and the ``.L.str`` / ``.LC0`` style labels in front of them).

Symbols: Rust legacy mangling (``_ZN...17h<16 hex>E``) is decoded here and the hash is dropped; Itanium C++ names
(``_Z...``) are decoded through a ``demangle_map`` the caller built with ``c++filt`` (the farm does this inside the
sandbox). A symbol that is not in the map is left as it was.
"""
from __future__ import annotations

import re
from typing import Iterable, Mapping, Optional

# Directive names (without the dot) that are dropped outright.
_DROP_DIRECTIVES = frozenset({
    "cfi_startproc", "cfi_endproc", "cfi_def_cfa", "cfi_def_cfa_offset", "cfi_def_cfa_register", "cfi_offset",
    "cfi_restore", "cfi_remember_state", "cfi_restore_state", "cfi_escape", "cfi_personality", "cfi_lsda",
    "cfi_adjust_cfa_offset", "cfi_same_value", "cfi_undefined", "cfi_window_save", "cfi_sections", "cfi_rel_offset",
    "cfi_register", "cfi_return_column", "cfi_val_offset", "cfi_signal_frame",
    "file", "loc", "ident", "section", "text", "data", "bss", "globl", "global", "weak", "hidden", "protected",
    "internal", "local", "type", "size", "p2align", "align", "balign", "addrsig", "addrsig_sym", "def", "scl", "endef",
    "seh_proc", "seh_endproc", "seh_stackalloc", "seh_pushreg", "seh_setframe", "seh_endprologue", "seh_handler",
    "seh_handlerdata", "seh_savereg", "seh_save_reg", "seh_save_regp", "seh_save_fplr", "seh_save_fplr_x",
    "seh_endepilogue", "seh_startepilogue", "seh_save_reg_x", "seh_save_regp_x", "seh_set_fp", "seh_add_fp",
    "seh_nop", "seh_stackalloc",
    "arch", "arch_extension", "cpu", "fpu", "eabi_attribute", "build_version", "subsections_via_symbols",
    "linker_option", "private_extern", "no_dead_strip", "indirect_symbol", "set", "comm", "lcomm", "zerofill",
    "cg_profile", "uleb128", "sleb128", "variant_pcs", "attribute", "weak_definition", "tls", "tlsdesc",
    "intel_syntax_noop",
})
# Directives that carry the actual bytes of a data object; kept.
_KEEP_DATA = frozenset({"string", "asciz", "ascii", "byte", "short", "word", "hword", "long", "int", "quad",
                        "xword", "zero", "space", "skip", "float", "double", "octa", "inst", "4byte", "8byte",
                        "2byte", "fill"})

_LABEL = re.compile(r"^([A-Za-z_.$][\w.$@]*|\"[^\"]+\"):")
_DIRECTIVE = re.compile(r"^\s*\.([A-Za-z_][\w]*)\b")
_LOCAL_LABEL_REF = re.compile(r"\.L[\w.$]*")
_MACHO_OR_ELF_COMMENT_X86 = re.compile(r"\s+#.*$")
_COMMENT_ARM = re.compile(r"\s+//.*$")
_RUST_LEGACY = re.compile(r"_ZN[\w$.]+E(?![\w$.])")
_ITANIUM = re.compile(r"_Z[A-Za-z0-9_$.]+")
_ANON_HASH = re.compile(r"\.Lanon\.[0-9a-f]{32}\.")  # rustc: .Lanon.<crate hash>.<n>; the hash is run noise
_HASH_SEG = re.compile(r"^h[0-9a-f]{16}$")

_RUST_ESCAPES = (
    ("$SP$", "@"), ("$BP$", "*"), ("$RF$", "&"), ("$LT$", "<"), ("$GT$", ">"), ("$LP$", "("), ("$RP$", ")"),
    ("$C$", ","), ("$u20$", " "), ("$u27$", "'"), ("$u5b$", "["), ("$u5d$", "]"), ("$u7b$", "{"), ("$u7d$", "}"),
    ("$u3b$", ";"), ("$u2b$", "+"), ("$u22$", '"'),
)


def demangle_rust_legacy(sym: str) -> Optional[str]:
    """``_ZN4core3fmt9Arguments6new_v117h0123456789abcdefE`` -> ``core::fmt::Arguments::new_v1``.

    Returns None when ``sym`` is not a well-formed legacy Rust symbol (so the caller keeps it unchanged)."""
    if not sym.startswith("_ZN") or not sym.endswith("E"):
        return None
    body = sym[3:-1]
    segs: list[str] = []
    i = 0
    while i < len(body):
        j = i
        while j < len(body) and body[j].isdigit():
            j += 1
        if j == i:
            return None
        n = int(body[i:j])
        seg = body[j:j + n]
        if len(seg) != n or n == 0:
            return None
        segs.append(seg)
        i = j + n
    if not segs:
        return None
    if not _HASH_SEG.match(segs[-1]) or len(segs) < 2:
        return None  # legacy Rust symbols always end in a 17h<hash> segment; anything else is C++ or unknown
    segs = segs[:-1]
    out: list[str] = []
    for seg in segs:
        if seg.startswith("_$"):
            seg = seg[1:]
        for a, b in _RUST_ESCAPES:
            seg = seg.replace(a, b)
        seg = seg.replace("..", "::")
        out.append(seg)
    return "::".join(out)


_RUST_V0 = re.compile(r"_R[A-Z][\w]+")


def demangle_rust_v0(sym: str) -> Optional[str]:
    """Rust v0 symbols made only of crate roots and nested paths (``_RNvNtCs..._4core9panicking5panic``).

    Generic arguments, impl paths and back-references return None (the symbol stays as it was), never a guess."""
    if not sym.startswith("_R"):
        return None
    pos = 2

    def disambiguator() -> None:
        nonlocal pos
        if pos < len(sym) and sym[pos] == "s":
            end = sym.find("_", pos)
            if end < 0:
                raise ValueError
            pos = end + 1

    def ident() -> str:
        nonlocal pos
        j = pos
        while j < len(sym) and sym[j].isdigit():
            j += 1
        if j == pos:
            raise ValueError
        n = int(sym[pos:j])
        if j < len(sym) and sym[j] == "_":
            j += 1
        name = sym[j:j + n]
        if len(name) != n:
            raise ValueError
        pos = j + n
        return name

    def path() -> str:
        nonlocal pos
        if pos >= len(sym):
            raise ValueError
        tag = sym[pos]
        pos += 1
        if tag == "C":
            disambiguator()
            return ident()
        if tag == "N":
            if pos >= len(sym) or sym[pos] not in "vtCa":
                raise ValueError
            pos += 1
            parent = path()
            disambiguator()
            return parent + "::" + ident()
        raise ValueError

    try:
        out = path()
    except (ValueError, IndexError):
        return None
    return out if pos == len(sym) else None


def demangle_symbols(text: str, demangle_map: Optional[Mapping[str, str]] = None) -> str:
    """Replace mangled names in ``text``: Rust legacy by the built-in decoder, Itanium through ``demangle_map``."""
    def rust(m: "re.Match[str]") -> str:
        d = demangle_rust_legacy(m.group(0))
        return d if d is not None else m.group(0)

    text = _RUST_LEGACY.sub(rust, text)
    text = _RUST_V0.sub(lambda m: demangle_rust_v0(m.group(0)) or m.group(0), text)
    if demangle_map:
        def itanium(m: "re.Match[str]") -> str:
            return demangle_map.get(m.group(0), m.group(0))
        text = _ITANIUM.sub(itanium, text)
    return text


def mangled_symbols(text: str) -> list[str]:
    """Itanium names left in ``text`` (after the Rust decoder), de-duplicated, in first-seen order, for ``c++filt``."""
    seen: dict[str, None] = {}
    for m in _ITANIUM.finditer(_RUST_LEGACY.sub("", text)):
        seen.setdefault(m.group(0), None)
    return list(seen)


def clean_asm(asm: str, *, arch: str = "x86_64", demangle_map: Optional[Mapping[str, str]] = None,
              keep_local_labels: bool = False) -> str:
    """Return ``asm`` without compiler noise. ``arch`` is ``x86_64`` or ``aarch64`` (comment syntax differs)."""
    comment = _COMMENT_ARM if arch == "aarch64" else _MACHO_OR_ELF_COMMENT_X86
    asm = asm.replace("\r\n", "\n")
    kept: list[str] = []
    for raw in asm.split("\n"):
        line = raw.rstrip()
        if not line.strip():
            kept.append("")
            continue
        stripped = line.lstrip()
        if stripped.startswith(("#", "//", "@", ";")) and not stripped.startswith("#include"):
            continue  # whole-line comment (#APP, # %bb.0:, // %bb.0, .. )
        lm = _LABEL.match(stripped)
        if lm:
            rest = stripped[lm.end():].strip()
            kept.append(lm.group(0))
            if not rest:
                continue
            line = "\t" + rest
            stripped = rest
        m = _DIRECTIVE.match(line)
        if m:
            name = m.group(1)
            if name in _KEEP_DATA or name in ("intel_syntax", "att_syntax"):
                kept.append("\t" + stripped)
            elif name in _DROP_DIRECTIVES or name.startswith(("cfi_", "seh_", "debug_")):
                pass
            else:
                # an unknown directive is kept: dropping information we have not looked at is the worse error
                kept.append("\t" + stripped)
            continue
        body = comment.sub("", line).rstrip()
        if body.strip():
            kept.append(body if body.startswith("\t") else "\t" + body.lstrip())
    if not keep_local_labels:
        kept = _drop_unreferenced_local_labels(kept)
    out: list[str] = []
    blank = True  # swallow leading blank lines
    for ln in kept:
        if ln == "":
            if blank:
                continue
            blank = True
        else:
            blank = False
        out.append(ln)
    while out and out[-1] == "":
        out.pop()
    # demangle last: a decoded name contains ':' and would be mistaken for a label, so structure is parsed on raw names
    text = _ANON_HASH.sub(".Lanon.", demangle_symbols("\n".join(out), demangle_map))
    return text + ("\n" if out else "")


def _drop_unreferenced_local_labels(lines: Iterable[str]) -> list[str]:
    lines = list(lines)
    refs: set[str] = set()
    for ln in lines:
        if _LABEL.match(ln.strip()) and ln.strip().endswith(":") and not ln.startswith("\t"):
            continue
        for m in _LOCAL_LABEL_REF.finditer(ln):
            refs.add(m.group(0))
    out: list[str] = []
    for ln in lines:
        if not ln.startswith("\t") and ln.endswith(":"):
            name = ln[:-1]
            if name.startswith(".L") and name not in refs:
                continue
        out.append(ln)
    return out


def instruction_count(asm: str) -> int:
    """Instruction-like lines (indented, not a directive) in cleaned assembly; used to reject empty outputs."""
    n = 0
    for ln in asm.split("\n"):
        s = ln.strip()
        if ln.startswith("\t") and s and not s.startswith("."):
            n += 1
    return n


_ANSI = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
# An absolute path of any extension (or none), spaces allowed inside a component but not at its edges, and only where a path can
# start (line start, whitespace, quote, bracket, `=` or `:`), so a division such as `a / b / c` is left alone.
_COMP = r"[\w.+@~-](?:[\w .+@~-]*[\w.+@~-])?"
_ABS_PATH = re.compile(r"(?:(?<=\s)|(?<=['\"`(\[=:])|^)(?:[A-Za-z]:[\\/]|/|~[\\/])(?:" + _COMP + r"[\\/])+(?=" + _COMP + r")", re.M)
# Relative paths that climb out of the unit directory (`../stubs/stdio.h`, `./../x`): the prefix goes, the basename stays.
_REL_PATH = re.compile(r"(?<![\w.])(?:\.{1,2}[\\/])+(?:[\w.+@~-]+[\\/])*(?=[\w.+@~-])")
_HOME_DIRS = re.compile(r"(?:~|\$HOME)[\\/]\.(?:rustup|cargo)\b[\w/\\.-]*")


def clean_diagnostic(stderr: str, *, max_lines: int = 40, max_chars: int = 4000) -> str:
    """Make a compiler's stderr safe and stable to train on, without rewording it.

    Removes ANSI colour and the work directory (every absolute path to a source file becomes its basename, so no host or
    sandbox path reaches a document), trims trailing blanks, and caps the length (a cut ends with a marker line).
    The diagnostic text itself (message, caret lines, notes, error codes) is untouched."""
    text = _ANSI.sub("", stderr.replace("\r\n", "\n"))
    text = _HOME_DIRS.sub("", text)
    text = _REL_PATH.sub("", text)
    text = _ABS_PATH.sub("", text)  # `/in/a.c` -> `a.c`; `/opt/rust/lib/x.rs` -> `x.rs`; `C:\\u\\p q\\a.c` -> `a.c`
    lines = [ln.rstrip() for ln in text.split("\n")]
    while lines and not lines[-1]:
        lines.pop()
    cut = False
    if len(lines) > max_lines:
        lines, cut = lines[:max_lines], True
    out = "\n".join(lines)
    if len(out) > max_chars:
        out, cut = out[:max_chars].rsplit("\n", 1)[0], True
    return out + ("\n[... diagnostic truncated ...]" if cut else "")


def error_count(diag: str) -> int:
    """Number of ``error`` diagnostics (gcc/clang ``error:``, rustc ``error[E0000]:`` / ``error:``)."""
    return len(re.findall(r"(?m)^(?:[^\n]*?:\d+:\d+: )?error(?:\[E\d+\])?:", diag))
