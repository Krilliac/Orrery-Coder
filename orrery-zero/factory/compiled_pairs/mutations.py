"""Small, realistic source mutations that make a compiling unit fail to compile (compiler-error -> fix pairs).

Every function is pure and deterministic: ``(source, seed) -> Mutation | None``. ``None`` means the source has no site for
that kind. A mutation is only a *candidate*: the compile farm must confirm that the original compiles and the mutant fails with
a diagnostic before a document is built (several kinds, for example ``missing_include``, only fail when the include was
actually needed). Mutations never touch comments, string/char literals or (for C) preprocessor lines, except
``missing_include``, which edits exactly one ``#include`` line. Stdlib only; no I/O.

Not in the catalogue on purpose: a plain off-by-one in an array index or a loop bound. It compiles, so it has no compiler
diagnostic; it would need execution to detect, which this family never does. The "index type" kinds below (a float index in C,
an ``i32`` index in Rust) are the compile-time relatives of that mistake.
"""
from __future__ import annotations

import random
import re
from dataclasses import dataclass
from typing import Callable, Optional

C_KINDS = ("missing_semicolon", "undeclared_ident", "pointer_int_mismatch", "missing_include", "index_type",
           "too_few_args", "unbalanced_paren", "misspelled_keyword")
RUST_KINDS = ("missing_semicolon", "undeclared_var", "wrong_type", "index_type", "use_after_move", "drop_mut",
              "missing_use", "shared_then_mut_borrow")


@dataclass(frozen=True)
class Mutation:
    kind: str
    lang: str          # "c" or "rust"
    text: str          # the mutated source
    line: int          # 1-based line of the first changed line
    before: str        # the original line (stripped)
    after: str         # the mutated line (stripped); for an inserted line, that line

    def describe(self) -> str:
        return f"{self.kind} at line {self.line}"


# --------------------------------------------------------------------------- code mask


def code_mask(src: str, lang: str) -> bytearray:
    """1 for characters that are real code, 0 for comments, string/char literals and (C) preprocessor lines."""
    n = len(src)
    mask = bytearray(b"\x01") * n
    i = 0
    line_start = True
    while i < n:
        c = src[i]
        if lang == "c" and line_start and c in " \t":
            j = i
            while j < n and src[j] in " \t":
                j += 1
            if j < n and src[j] == "#":
                k = j
                while k < n:
                    if src[k] == "\n" and src[k - 1] != "\\":
                        break
                    k += 1
                for x in range(i, min(k, n)):
                    mask[x] = 0
                i = k
                continue
        if lang == "c" and line_start and c == "#":
            k = i
            while k < n:
                if src[k] == "\n" and src[k - 1] != "\\":
                    break
                k += 1
            for x in range(i, min(k, n)):
                mask[x] = 0
            i = k
            continue
        if c == "\n":
            line_start = True
            i += 1
            continue
        if c not in " \t":
            line_start = False
        if c == "/" and i + 1 < n and src[i + 1] == "/":
            k = src.find("\n", i)
            k = n if k < 0 else k
            for x in range(i, k):
                mask[x] = 0
            i = k
            continue
        if c == "/" and i + 1 < n and src[i + 1] == "*":
            depth = 1
            k = i + 2
            while k < n and depth:
                if lang == "rust" and src.startswith("/*", k):
                    depth += 1
                    k += 2
                elif src.startswith("*/", k):
                    depth -= 1
                    k += 2
                else:
                    k += 1
            for x in range(i, min(k, n)):
                mask[x] = 0
            i = k
            continue
        if lang == "rust" and c == "r" and re.match(r'r#*"', src[i:i + 8]) and (i == 0 or not (src[i - 1].isalnum() or src[i - 1] == "_")):
            m = re.match(r'r(#*)"', src[i:i + 8])
            assert m is not None
            closer = '"' + m.group(1)
            k = src.find(closer, i + len(m.group(0)))
            k = n if k < 0 else k + len(closer)
            for x in range(i, k):
                mask[x] = 0
            i = k
            continue
        if c == '"':
            k = i + 1
            while k < n and src[k] != '"':
                k += 2 if src[k] == "\\" else 1
            k = min(k + 1, n)
            for x in range(i, k):
                mask[x] = 0
            i = k
            continue
        if c == "'":
            m = re.match(r"'(?:\\.[^']{0,8}|[^\\'\n])'", src[i:i + 12])
            if m:
                for x in range(i, i + len(m.group(0))):
                    mask[x] = 0
                i += len(m.group(0))
                continue
        i += 1
    return mask


def _lines(src: str) -> list[str]:
    return src.split("\n")


def _line_offsets(lines: list[str]) -> list[int]:
    out, pos = [], 0
    for ln in lines:
        out.append(pos)
        pos += len(ln) + 1
    return out


def _code_line(line: str, mask_slice: bytearray) -> str:
    """The line with non-code characters blanked, so regexes only see code."""
    return "".join(ch if m else " " for ch, m in zip(line, mask_slice))


def _prep(src: str, lang: str) -> tuple[list[str], list[str]]:
    mask = code_mask(src, lang)
    lines = _lines(src)
    offs = _line_offsets(lines)
    code = [_code_line(ln, mask[o:o + len(ln)]) for ln, o in zip(lines, offs)]
    return lines, code


def _rebuild(lines: list[str], idx: int, new_line: str, kind: str, lang: str) -> Mutation:
    out = list(lines)
    before = lines[idx].strip()
    out[idx] = new_line
    return Mutation(kind, lang, "\n".join(out), idx + 1, before, new_line.strip())


def _insert(lines: list[str], idx: int, new_lines: list[str], kind: str, lang: str, text_line: str) -> Mutation:
    out = lines[:idx] + new_lines + lines[idx:]
    return Mutation(kind, lang, "\n".join(out), idx + 1, text_line.strip(), new_lines[0].strip())


def _pick(rng: random.Random, items: list) -> object:
    return items[rng.randrange(len(items))]


def _idents(code: list[str]) -> set[str]:
    return set(re.findall(r"[A-Za-z_]\w*", "\n".join(code)))


def _typo(name: str, taken: set[str]) -> Optional[str]:
    """A misspelling of ``name`` that is not already an identifier of the unit."""
    if len(name) >= 3:
        for i in range(len(name) - 1):
            if name[i] != name[i + 1]:
                cand = name[:i] + name[i + 1] + name[i] + name[i + 2:]
                if cand not in taken and re.match(r"[A-Za-z_]\w*$", cand):  # still a lexically valid identifier
                    return cand
    for cand in (name + "_", name + "s", "_" + name):
        if cand not in taken:
            return cand
    return None


def _split_args(s: str) -> list[str]:
    args, depth, cur = [], 0, []
    for ch in s:
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth -= 1
        if ch == "," and depth == 0:
            args.append("".join(cur))
            cur = []
        else:
            cur.append(ch)
    if "".join(cur).strip():
        args.append("".join(cur))
    return args


# --------------------------------------------------------------------------- shared kinds


def _missing_semicolon(src: str, seed: int, lang: str) -> Optional[Mutation]:
    lines, code = _prep(src, lang)
    sites = []
    for i, (ln, cd) in enumerate(zip(lines, code)):
        s = cd.rstrip()
        if not s.endswith(";") or s.strip() in (";", "};"):
            continue
        if re.match(r"\s*(for|typedef|struct|enum|union)\b", s) or (lang == "rust" and re.match(r"\s*(use|mod|pub use)\b", s)):
            continue
        if s.count(";") != 1:
            continue
        if not ln.rstrip().endswith(";"):  # a trailing comment hides the real end; skip
            continue
        sites.append(i)
    if not sites:
        return None
    i = _pick(random.Random(seed), sites)
    assert isinstance(i, int)
    ln = lines[i].rstrip()
    return _rebuild(lines, i, ln[:-1], "missing_semicolon", lang)


# --------------------------------------------------------------------------- C kinds

_C_DECL = re.compile(r"^\s+(?:const\s+|unsigned\s+|static\s+)*(?:int|long|short|char|float|double|size_t|u?int\d+_t|bool|_Bool)\s+\**\s*([A-Za-z_]\w*)\s*(?:=|;|\[|,)")


def _c_undeclared(src: str, seed: int) -> Optional[Mutation]:
    lines, code = _prep(src, "c")
    taken = _idents(code)
    sites = []
    for i, cd in enumerate(code):
        m = _C_DECL.match(cd)
        if not m:
            continue
        name = m.group(1)
        if len(name) < 2:
            continue
        for j in range(i + 1, min(len(code), i + 60)):
            if re.search(rf"\b{re.escape(name)}\b", code[j]) and not _C_DECL.match(code[j]) and not re.match(r"^[A-Za-z_]", code[j]):
                sites.append((j, name))
                break
    if not sites:
        return None
    j, name = _pick(random.Random(seed), sites)  # type: ignore[misc]
    typo = _typo(name, taken)
    if typo is None:
        return None
    mk = re.search(rf"\b{re.escape(name)}\b", code[j])
    assert mk is not None
    new = lines[j][:mk.start()] + typo + lines[j][mk.end():]
    return _rebuild(lines, j, new, "undeclared_ident", "c")


_C_INT_INIT = re.compile(r"^(\s+)(?:const\s+)?(int|long|unsigned|size_t)\s+([A-Za-z_]\w*)\s*=\s*(.+);\s*$")


def _c_pointer_int(src: str, seed: int) -> Optional[Mutation]:
    lines, code = _prep(src, "c")
    sites = [i for i, cd in enumerate(code) if _C_INT_INIT.match(cd) and "(" not in cd.split("=", 1)[0]]
    if not sites:
        return None
    i = _pick(random.Random(seed), sites)
    assert isinstance(i, int)
    m = _C_INT_INIT.match(lines[i])
    if not m:
        return None
    new = f"{m.group(1)}char *{m.group(3)} = {m.group(4)};"
    return _rebuild(lines, i, new, "pointer_int_mismatch", "c")


def _c_missing_include(src: str, seed: int) -> Optional[Mutation]:
    lines = _lines(src)
    sites = [i for i, ln in enumerate(lines) if re.match(r"\s*#\s*include\s*<[\w./]+>", ln)]
    if not sites:
        return None
    i = _pick(random.Random(seed), sites)
    assert isinstance(i, int)
    out = lines[:i] + lines[i + 1:]
    return Mutation("missing_include", "c", "\n".join(out), i + 1, lines[i].strip(), "")


_C_INDEX = re.compile(r"\b([A-Za-z_]\w*)\[([A-Za-z_]\w*)\]")


def _c_index_type(src: str, seed: int) -> Optional[Mutation]:
    lines, code = _prep(src, "c")
    sites = [(i, m) for i, cd in enumerate(code) for m in _C_INDEX.finditer(cd) if not re.match(r"\s*(typedef|struct)\b", cd)]
    if not sites:
        return None
    i, m = _pick(random.Random(seed), sites)  # type: ignore[misc]
    new = lines[i][:m.start(2)] + f"{m.group(2)} * 1.5" + lines[i][m.end(2):]
    return _rebuild(lines, i, new, "index_type", "c")


_C_FUNC_DEF = re.compile(r"^[A-Za-z_][\w\s\*]*?\b([A-Za-z_]\w*)\s*\(([^;{}]*)\)\s*\{", re.M)
_CALL = re.compile(r"\b([A-Za-z_]\w*)\s*\(")


def _c_too_few_args(src: str, seed: int) -> Optional[Mutation]:
    lines, code = _prep(src, "c")
    joined = "\n".join(code)
    funcs: dict[str, int] = {}
    for m in _C_FUNC_DEF.finditer(joined):
        params = [p for p in _split_args(m.group(2)) if p.strip() and p.strip() != "void"]
        if "..." in m.group(2):
            continue
        if len(params) >= 2:
            funcs[m.group(1)] = len(params)
    if not funcs:
        return None
    sites = []
    for i, cd in enumerate(code):
        if re.match(r"^[A-Za-z_]", cd):
            continue  # a definition or declaration line, not a call site
        for m in _CALL.finditer(cd):
            name = m.group(1)
            if name not in funcs:
                continue
            depth, k = 1, m.end()
            while k < len(cd) and depth:
                depth += (cd[k] == "(") - (cd[k] == ")")
                k += 1
            if depth:
                continue
            inner = cd[m.end():k - 1]
            args = _split_args(inner)
            if len(args) == funcs[name]:
                sites.append((i, m.end(), k - 1, args))
    if not sites:
        return None
    i, a, b, args = _pick(random.Random(seed), sites)  # type: ignore[misc]
    kept = ",".join(args[:-1])
    new = lines[i][:a] + kept + lines[i][b:]
    return _rebuild(lines, i, new, "too_few_args", "c")


_C_COND = re.compile(r"^(\s*(?:\}\s*else\s+)?(?:if|while)\s*\(.*)\)(\s*\{?\s*)$")


def _c_unbalanced_paren(src: str, seed: int) -> Optional[Mutation]:
    lines, code = _prep(src, "c")
    sites = [i for i, cd in enumerate(code) if _C_COND.match(cd.rstrip()) and cd.count("(") == cd.count(")")]
    if not sites:
        return None
    i = _pick(random.Random(seed), sites)
    assert isinstance(i, int)
    m = _C_COND.match(lines[i].rstrip())
    if not m:
        return None
    return _rebuild(lines, i, m.group(1) + m.group(2), "unbalanced_paren", "c")


_C_KEYWORDS = (("return", "retrun"), ("while", "whlie"), ("unsigned", "unsigend"), ("struct", "strcut"), ("static", "staitc"),
               ("const", "cosnt"), ("break", "braek"), ("continue", "contineu"))


def _c_misspell(src: str, seed: int) -> Optional[Mutation]:
    lines, code = _prep(src, "c")
    sites = []
    for i, cd in enumerate(code):
        for good, bad in _C_KEYWORDS:
            for m in re.finditer(rf"\b{good}\b", cd):
                sites.append((i, m, bad))
    if not sites:
        return None
    i, m, bad = _pick(random.Random(seed), sites)  # type: ignore[misc]
    new = lines[i][:m.start()] + bad + lines[i][m.end():]
    return _rebuild(lines, i, new, "misspelled_keyword", "c")


# --------------------------------------------------------------------------- Rust kinds

_RS_LET = re.compile(r"^(\s*)let\s+(mut\s+)?([a-z_]\w*)\b")


def _rs_undeclared(src: str, seed: int) -> Optional[Mutation]:
    lines, code = _prep(src, "rust")
    taken = _idents(code)
    sites = []
    for i, cd in enumerate(code):
        m = _RS_LET.match(cd)
        if not m or len(m.group(3)) < 2:
            continue
        name = m.group(3)
        for j in range(i + 1, min(len(code), i + 60)):
            if re.search(rf"\b{re.escape(name)}\b", code[j]) and not _RS_LET.match(code[j]):
                sites.append((j, name))
                break
    if not sites:
        return None
    j, name = _pick(random.Random(seed), sites)  # type: ignore[misc]
    typo = _typo(name, taken)
    if typo is None:
        return None
    mk = re.search(rf"\b{re.escape(name)}\b", code[j])
    assert mk is not None
    new = lines[j][:mk.start()] + typo + lines[j][mk.end():]
    return _rebuild(lines, j, new, "undeclared_var", "rust")


_RS_TYPED_LET = re.compile(r"^(\s*let\s+(?:mut\s+)?[a-z_]\w*\s*:\s*)(i8|i16|i32|i64|u8|u16|u32|u64|usize|isize|f32|f64|bool)(\s*=.*;\s*)$")
_RS_RET = re.compile(r"^(.*\)\s*->\s*)(i8|i16|i32|i64|u8|u16|u32|u64|usize|isize|f32|f64|bool)(\s*\{?\s*)$")


def _rs_wrong_type(src: str, seed: int) -> Optional[Mutation]:
    lines, code = _prep(src, "rust")
    sites = []
    for i, cd in enumerate(code):
        m = _RS_TYPED_LET.match(cd)
        if m:
            sites.append((i, m, "&str"))
            continue
        m = _RS_RET.match(cd)
        if m and cd.lstrip().startswith(("fn ", "pub fn ", "pub(crate) fn ")):
            sites.append((i, m, "String"))
    if not sites:
        return None
    i, m, repl = _pick(random.Random(seed), sites)  # type: ignore[misc]
    new = lines[i][:m.start(2)] + repl + lines[i][m.end(2):]
    return _rebuild(lines, i, new, "wrong_type", "rust")


_RS_INDEX = re.compile(r"\b([a-z_]\w*)\[([a-z_]\w*)\]")


def _rs_index_type(src: str, seed: int) -> Optional[Mutation]:
    lines, code = _prep(src, "rust")
    sites = [(i, m) for i, cd in enumerate(code) for m in _RS_INDEX.finditer(cd)]
    if not sites:
        return None
    i, m = _pick(random.Random(seed), sites)  # type: ignore[misc]
    new = lines[i][:m.start(2)] + f"{m.group(2)} as i32" + lines[i][m.end(2):]
    return _rebuild(lines, i, new, "index_type", "rust")


_RS_OWNING = re.compile(r"String::from|\.to_string\(\)|\.to_owned\(\)|String::new\(\)|vec!\[|Vec::new\(\)|Vec::with_capacity|format!\(|\.to_vec\(\)|\.collect")


def _rs_use_after_move(src: str, seed: int) -> Optional[Mutation]:
    lines, code = _prep(src, "rust")
    sites = []
    for i, cd in enumerate(code):
        m = _RS_LET.match(cd)
        if not m or not cd.rstrip().endswith(";") or not _RS_OWNING.search(cd):
            continue
        name = m.group(3)
        indent = m.group(1)
        for j in range(i + 1, min(len(code), i + 40)):
            if code[j].strip() and not code[j].startswith(indent) and not code[j].strip().startswith("}"):
                break
            if code[j].strip().startswith("}") and not code[j].startswith(indent + " "):
                if len(code[j]) - len(code[j].lstrip()) < len(indent):
                    break
            if re.search(rf"\b{re.escape(name)}\b", code[j]):
                sites.append((i, name, indent))
                break
    if not sites:
        return None
    i, name, indent = _pick(random.Random(seed), sites)  # type: ignore[misc]
    return _insert(lines, i + 1, [f"{indent}let _moved_{name} = {name};"], "use_after_move", "rust", lines[i])


def _rs_drop_mut(src: str, seed: int) -> Optional[Mutation]:
    lines, code = _prep(src, "rust")
    sites = []
    for i, cd in enumerate(code):
        m = re.search(r"\blet\s+mut\s+", cd)
        if m:
            sites.append((i, m.start(), m.end(), "let "))
            continue
        m = re.search(r"&mut\s+(?=[A-Za-z_\[])", cd)
        if m and cd.lstrip().startswith(("fn ", "pub fn ")):
            sites.append((i, m.start(), m.end(), "&"))
    if not sites:
        return None
    i, a, b, repl = _pick(random.Random(seed), sites)  # type: ignore[misc]
    new = lines[i][:a] + repl + lines[i][b:]
    return _rebuild(lines, i, new, "drop_mut", "rust")


def _rs_missing_use(src: str, seed: int) -> Optional[Mutation]:
    lines = _lines(src)
    sites = [i for i, ln in enumerate(lines) if re.match(r"\s*use\s+(std|core|alloc)::[\w:{}, *]+;\s*$", ln)]
    if not sites:
        return None
    i = _pick(random.Random(seed), sites)
    assert isinstance(i, int)
    out = lines[:i] + lines[i + 1:]
    return Mutation("missing_use", "rust", "\n".join(out), i + 1, lines[i].strip(), "")


_RS_MUTATING_CALL = re.compile(r"^(\s*)([a-z_]\w*)\.(push|push_str|insert|clear|pop|remove|sort|extend)\(.*\);\s*$")


def _rs_shared_then_mut(src: str, seed: int) -> Optional[Mutation]:
    lines, code = _prep(src, "rust")
    muts = {m.group(3) for cd in code for m in [_RS_LET.match(cd)] if m and m.group(2)}
    sites = [i for i, cd in enumerate(code) if (m := _RS_MUTATING_CALL.match(cd)) and m.group(2) in muts]
    if not sites:
        return None
    i = _pick(random.Random(seed), sites)
    assert isinstance(i, int)
    m = _RS_MUTATING_CALL.match(lines[i])
    assert m is not None
    indent, name = m.group(1), m.group(2)
    out = lines[:i] + [f"{indent}let _held = &{name};"] + [lines[i]] + [f"{indent}let _ = _held;"] + lines[i + 1:]
    return Mutation("shared_then_mut_borrow", "rust", "\n".join(out), i + 1, lines[i].strip(), f"let _held = &{name};")


# --------------------------------------------------------------------------- registry

_C_FUNCS: dict[str, Callable[[str, int], Optional[Mutation]]] = {
    "missing_semicolon": lambda s, seed: _missing_semicolon(s, seed, "c"),
    "undeclared_ident": _c_undeclared,
    "pointer_int_mismatch": _c_pointer_int,
    "missing_include": _c_missing_include,
    "index_type": _c_index_type,
    "too_few_args": _c_too_few_args,
    "unbalanced_paren": _c_unbalanced_paren,
    "misspelled_keyword": _c_misspell,
}
_RUST_FUNCS: dict[str, Callable[[str, int], Optional[Mutation]]] = {
    "missing_semicolon": lambda s, seed: _missing_semicolon(s, seed, "rust"),
    "undeclared_var": _rs_undeclared,
    "wrong_type": _rs_wrong_type,
    "index_type": _rs_index_type,
    "use_after_move": _rs_use_after_move,
    "drop_mut": _rs_drop_mut,
    "missing_use": _rs_missing_use,
    "shared_then_mut_borrow": _rs_shared_then_mut,
}


def mutate(source: str, lang: str, kind: str, seed: int = 0) -> Optional[Mutation]:
    """Apply one mutation kind. ``None`` when the source has no site for it or the result equals the source."""
    table = _C_FUNCS if lang == "c" else _RUST_FUNCS if lang == "rust" else None
    if table is None:
        raise ValueError(f"unsupported language {lang!r}")
    fn = table.get(kind)
    if fn is None:
        raise ValueError(f"unknown mutation kind {kind!r} for {lang}")
    src = source.replace("\r\n", "\n")
    out = fn(src, seed)
    if out is None or out.text == src:
        return None
    return out


def candidates(source: str, lang: str, seed: int = 0, kinds: Optional[tuple[str, ...]] = None) -> list[Mutation]:
    """One candidate per kind that has a site, in catalogue order."""
    kinds = kinds or (C_KINDS if lang == "c" else RUST_KINDS)
    out = []
    for k in kinds:
        m = mutate(source, lang, k, seed)
        if m is not None:
            out.append(m)
    return out
