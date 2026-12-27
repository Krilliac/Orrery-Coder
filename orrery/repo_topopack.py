"""Deterministic, CPU-only topological causal repository packer (IDF + Tarjan + Eades + 2-opt).

Extracts provider -> consumer rare-symbol and local-import dependency arcs from
Python (AST) and C/C++/Rust/TypeScript (lexical), splits oversized files on
newline boundaries before packing, clusters files into fixed-capacity context
windows using a modular frontier heuristic + FFD range-max segment tree, and
orders each window causally via iterative Tarjan SCC condensation, weighted
Eades sink/source peeling, and bounded-distance 2-opt swap refinement.

Zero hardcoded host paths; rejects symlinks and path traversal in filesystem scans.
"""
from __future__ import annotations

import ast
import hashlib
import math
import os
import posixpath
import re
import stat
import sys
import time
from bisect import bisect_right
from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import chain
from operator import index
from pathlib import Path
from typing import Any, Callable, Hashable, Iterable, Mapping, Sequence

EXTENSIONS: dict[str, set[str]] = {
    "python": {".py", ".pyi"},
    "cpp": {".cpp", ".cc", ".cxx", ".h", ".hh", ".hpp", ".hxx", ".c", ".cu", ".cuh"},
    "rust": {".rs"},
    "typescript": {".ts", ".tsx", ".mts", ".cts"},
}
LANGUAGE: dict[str, str] = {ext: lang for lang, exts in EXTENSIONS.items() for ext in exts}
HEADERS: set[str] = {".h", ".hh", ".hpp", ".hxx", ".cuh"}


def _integer(value: int, name: str, minimum: int = 1) -> int:
    if isinstance(value, bool):
        raise TypeError(f"{name} must be an integer, got bool")
    val = index(value)
    if val < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {val}")
    return val


def idf(documents: int, frequency: int) -> float:
    """Smoothed inverse file frequency in nats, with a positive floor of 1.0."""
    n = _integer(documents, "documents", minimum=1)
    df = _integer(frequency, "frequency", minimum=1)
    if df > n:
        raise ValueError(f"frequency ({df}) exceeds corpus size ({n})")
    return 1.0 + math.log((n + 1) / (df + 1))


@dataclass(frozen=True, slots=True)
class Arc:
    """Provider -> consumer directed dependency edge."""

    source: int
    target: int
    weight: float
    feature: Hashable | None = None


def first_fit_decreasing(sizes: Sequence[int], capacity: int) -> list[list[int]]:
    """True first-fit decreasing using a range-maximum segment tree over bins."""
    cap = _integer(capacity, "capacity", minimum=1)
    size_list = [_integer(s, "size", minimum=1) for s in sizes]
    if any(s > cap for s in size_list):
        raise ValueError("an item exceeds capacity; split it before packing")
    n = len(size_list)
    if n == 0:
        return []
    base = 1 << max(0, n - 1).bit_length()
    free = [0] * (2 * base)
    bins: list[list[int]] = []
    for item in sorted(range(n), key=lambda v: -size_list[v]):
        need = size_list[item]
        pos = 1
        if free[pos] < need:
            pos = base + len(bins)
            bins.append([])
            free[pos] = cap
        else:
            while pos < base:
                pos *= 2
                if free[pos] < need:
                    pos += 1
        bins[pos - base].append(item)
        free[pos] -= need
        while pos > 1:
            pos //= 2
            free[pos] = max(free[2 * pos], free[2 * pos + 1])
    return bins


def _clusters(
    sizes: Sequence[int],
    links: Sequence[Sequence[tuple[int, float, Hashable | None]]],
    capacity: int,
) -> list[list[int]]:
    priority = []
    for v, neighbors in enumerate(links):
        mass: dict[int, float] = defaultdict(float)
        for u, w, _ in neighbors:
            if sizes[u] + sizes[v] <= capacity:
                mass[u] += w
        priority.append((max(mass.values(), default=0.0), sum(mass.values()), sizes[v], -v))
    unused = set(range(len(sizes)))
    blocks: list[list[int]] = []
    for seed in sorted(unused, key=priority.__getitem__, reverse=True):
        if seed not in unused:
            continue
        room = capacity
        block: list[int] = []
        frontier: dict[int, list[tuple[float, Hashable | None]]] = defaultdict(list)
        covered: dict[Hashable, float] = {}
        chosen: int | None = seed
        while chosen is not None:
            unused.remove(chosen)
            block.append(chosen)
            room -= sizes[chosen]
            for w, feature in frontier.pop(chosen, ()):
                if feature is not None:
                    covered[feature] = max(covered.get(feature, 0.0), w)
            for v, w, feature in links[chosen]:
                if v in unused and sizes[v] <= room:
                    frontier[v].append((w, feature))
            best = None
            chosen = None
            for v, cross in frontier.items():
                if sizes[v] > room:
                    continue
                novel: dict[Hashable, float] = {}
                total = 0.0
                for w, feature in cross:
                    total += w
                    if feature is not None:
                        gain = w - covered.get(feature, 0.0)
                        if gain > novel.get(feature, 0.0):
                            novel[feature] = gain
                rank = (total + sum(novel.values()), total, sizes[v], -v)
                if best is None or rank > best:
                    best, chosen = rank, v
        blocks.append(block)
    return blocks


def _tarjan(vertices: Sequence[int], out: dict[int, dict[int, float]]) -> list[list[int]]:
    """Iterative Tarjan SCC, returning components in source-to-sink condensation order."""
    number: dict[int, int] = {}
    low: dict[int, int] = {}
    active: set[int] = set()
    stack: list[int] = []
    components: list[list[int]] = []

    def push(v: int):
        number[v] = low[v] = len(number)
        active.add(v)
        stack.append(v)
        return v, iter(out[v])

    for root in vertices:
        if root in number:
            continue
        frames = [push(root)]
        while frames:
            v, edges = frames[-1]
            u = next(edges, None)
            if u is None:
                frames.pop()
                if frames:
                    parent = frames[-1][0]
                    if low[v] < low[parent]:
                        low[parent] = low[v]
                if low[v] == number[v]:
                    comp: list[int] = []
                    while True:
                        node = stack.pop()
                        active.remove(node)
                        comp.append(node)
                        if node == v:
                            break
                    components.append(comp)
            elif u not in number:
                frames.append(push(u))
            elif u in active and number[u] < low[v]:
                low[v] = number[u]
    components.reverse()
    return components


def _eades(
    comp: Sequence[int],
    out: dict[int, dict[int, float]],
    incoming: dict[int, dict[int, float]],
) -> list[int]:
    """Weighted sink/source peeling with max ``(out - in)`` on the residual SCC."""
    alive = set(comp)
    outgoing = {v: {u: w for u, w in out[v].items() if u in alive} for v in comp}
    entering = {v: {u: w for u, w in incoming[v].items() if u in alive} for v in comp}
    left: list[int] = []
    right: list[int] = []
    while alive:
        sink = min((v for v in alive if not outgoing[v]), default=None)
        if sink is not None:
            pick = sink
            right.append(pick)
        else:
            pick = min((v for v in alive if not entering[v]), default=None)
            if pick is None:
                pick = max(
                    alive,
                    key=lambda v: (
                        math.fsum(outgoing[v].values()) - math.fsum(entering[v].values()),
                        -v,
                    ),
                )
            left.append(pick)
        alive.remove(pick)
        for v in outgoing[pick]:
            del entering[v][pick]
        for v in entering[pick]:
            del outgoing[v][pick]
    return left + right[::-1]


def _swap_refine(
    order: list[int],
    out: dict[int, dict[int, float]],
    passes: int,
    radius: int,
) -> list[int]:
    """Strictly improving bounded-distance two-position swaps inside one SCC."""

    def gain(a: int, b: int) -> float:
        return out[b].get(a, 0.0) - out[a].get(b, 0.0)

    for _ in range(passes):
        changed = False
        for i, a in enumerate(order):
            for j in range(i + 1, min(len(order), i + radius + 1)):
                b = order[j]
                delta = gain(a, b) + math.fsum(
                    gain(a, x) + gain(x, b) for x in order[i + 1 : j]
                )
                if delta > 0.0:
                    order[i], order[j] = b, a
                    changed = True
                    break
        if not changed:
            break
    return order


def causal_order(
    vertices: Sequence[int],
    arcs: Iterable[Arc],
    *,
    passes: int = 2,
    radius: int = 8,
) -> list[int]:
    """Order one context window causally. Endpoints must belong to ``vertices``."""
    passes_i = _integer(passes, "passes", minimum=0)
    radius_i = _integer(radius, "radius", minimum=1)
    out: dict[int, dict[int, float]] = {v: {} for v in vertices}
    if len(out) != len(vertices):
        raise ValueError("duplicate vertex")
    incoming: dict[int, dict[int, float]] = {v: {} for v in vertices}
    for edge in arcs:
        a, b, w = edge.source, edge.target, float(edge.weight)
        if a not in out or b not in out or not math.isfinite(w) or w < 0.0:
            raise ValueError("invalid arc")
        if a != b and w > 0.0:
            out[a][b] = incoming[b][a] = out[a].get(b, 0.0) + w
    result: list[int] = []
    for comp in _tarjan(vertices, out):
        if len(comp) > 1:
            comp = _swap_refine(_eades(comp, out, incoming), out, passes_i, radius_i)
        result.extend(comp)
    return result


def pack_repo(
    sizes: Sequence[int],
    arcs: Iterable[Arc],
    capacity: int = 8192,
    *,
    reserve: int = 0,
    passes: int = 2,
    radius: int = 8,
) -> list[list[int]]:
    """Cluster and bin-pack pre-sized units, then order each window causally."""
    room = _integer(capacity, "capacity", minimum=1) - _integer(reserve, "reserve", minimum=0)
    size_list = [_integer(s, "size", minimum=1) for s in sizes]
    n = len(size_list)
    if room <= 0 or any(s > room for s in size_list):
        raise ValueError("nonpositive room or oversized unit; split before packing")
    links: list[list[tuple[int, float, Hashable | None]]] = [[] for _ in size_list]
    directed: list[Arc] = []
    for arc in arcs:
        a = _integer(arc.source, "source", minimum=0)
        b = _integer(arc.target, "target", minimum=0)
        w = float(arc.weight)
        if max(a, b) >= n or not math.isfinite(w) or w < 0.0:
            raise ValueError("invalid arc")
        if a == b or w == 0.0 or size_list[a] + size_list[b] > room:
            continue
        links[a].append((b, w, arc.feature))
        links[b].append((a, w, arc.feature))
        directed.append(arc)
    blocks = _clusters(size_list, links, room)
    groups = first_fit_decreasing([sum(size_list[v] for v in g) for g in blocks], room)
    windows = [[v for g in row for v in blocks[g]] for row in groups]
    owner = {v: i for i, row in enumerate(windows) for v in row}
    inside: list[list[Arc]] = [[] for _ in windows]
    for arc in directed:
        if owner[arc.source] == owner[arc.target]:
            inside[owner[arc.source]].append(arc)
    return [
        causal_order(row, edges, passes=passes, radius=radius)
        for row, edges in zip(windows, inside)
    ]


def next_fit(order: Sequence[int], sizes: Sequence[int], room: int) -> list[list[int]]:
    """Baseline sequential next-fit packing preserving ``order``."""
    room_i = _integer(room, "room", minimum=1)
    rows: list[list[int]] = []
    free = 0
    for u in order:
        sz = sizes[u]
        if sz > room_i:
            raise ValueError("oversized unit exceeds room")
        if free < sz:
            rows.append([])
            free = room_i
        rows[-1].append(u)
        free -= sz
    return rows


# ---------------------------------------------------------------------------
# Multi-language symbol & local-import arc extraction (Python, C/C++, Rust, TS)
# ---------------------------------------------------------------------------

_WORD_RE = re.compile(r"\b[A-Za-z_]\w*\b", re.ASCII)
_CPP_TYPE_RE = re.compile(r"\b(?:enum(?:\s+class)?|class|struct|union)\s+([A-Za-z_]\w*)\b(?=\s*(?:$|[{:;]|final\b))")
_CPP_ALIAS_RE = re.compile(r"\b(?:using|concept)\s+([A-Za-z_]\w*)\s*=")
_TS_DEF_RE = re.compile(r"\b(?:class|function|interface|enum|const|let|var|type)\s+(\w+)")
_TS_IMPORT_RE = re.compile(r'''(?:\bfrom|\bimport|\brequire\()\s*["']([^"']+)["']''')
_RS_DEF_RE = re.compile(r"\b(?:struct|enum|trait|type|const|static|fn)\s+([A-Za-z_]\w*)")
_RS_USE_RE = re.compile(r"(?m:^[ \t]*(?:pub(?:\([^)\r\n]*\))?[ \t]+)?use[ \t]+(?:crate|super|self)::([A-Za-z0-9_:]+))")
_RS_MOD_RE = re.compile(r"(?m:^[ \t]*(?:pub(?:\([^)\r\n]*\))?[ \t]+)?mod[ \t]+([A-Za-z_]\w*)[ \t]*;)")
_NON_DECL = frozenset({
    "return", "co_return", "else", "if", "for", "while", "case", "throw", "new",
    "delete", "switch", "static_assert", "sizeof", "using", "namespace", "catch",
})


def _is_ident_char(ch: str) -> bool:
    return ("a" <= ch <= "z") or ("A" <= ch <= "Z") or ("0" <= ch <= "9") or ch == "_"


def _is_ident_start(ch: str) -> bool:
    return ("a" <= ch <= "z") or ("A" <= ch <= "Z") or ch == "_"


def _find_trailing_ident_start(head: str) -> int | None:
    """Return start index of the trailing ASCII identifier in ``head``, or ``None`` (O(ident))."""
    end = len(head)
    while end > 0 and head[end - 1].isspace():
        end -= 1
    if end == 0:
        return None
    start = end
    while start > 0 and _is_ident_char(head[start - 1]):
        start -= 1
    if start == end or not _is_ident_start(head[start]):
        return None
    return start


def _find_cpp_constexpr_defs(line: str) -> list[int]:
    """Return start offsets of identifiers defined by ``constexpr`` in ``line`` (O(len(line)))."""
    if "constexpr" not in line or ("=" not in line and "{" not in line):
        return []
    anchors: list[int] = []
    n = len(line)
    seg_start = 0
    while seg_start < n:
        semi = line.find(";", seg_start)
        seg_end = n if semi == -1 else semi
        pos = seg_start
        while pos < seg_end:
            idx = line.find("constexpr", pos, seg_end)
            if idx == -1:
                break
            after = idx + 9
            left_ok = idx == seg_start or not _is_ident_char(line[idx - 1])
            right_ok = after >= seg_end or not _is_ident_char(line[after])
            if not (left_ok and right_ok):
                pos = after
                continue
            # Scan forward for the first '=' or '{' before any '(', ')', or ';'.
            scan = after
            eq_pos = -1
            while scan < seg_end:
                ch = line[scan]
                if ch in ("(", ")"):
                    break
                if ch in ("=", "{"):
                    eq_pos = scan
                    break
                scan += 1
            if eq_pos != -1:
                k = eq_pos - 1
                while k >= after and line[k] in (" ", "\t"):
                    k -= 1
                ident_end = k + 1
                while k >= after and _is_ident_char(line[k]):
                    k -= 1
                ident_start = k + 1
                if ident_start < ident_end and _is_ident_start(line[ident_start]):
                    anchors.append(ident_start)
                pos = eq_pos + 1
            else:
                pos = scan + 1
        if semi == -1:
            break
        seg_start = semi + 1
    return anchors


def _mask_c_family(text: str, on_include: Callable[[str, int], None]) -> str:
    """Linear O(N) C-family comment/string/raw-string masker preserving physical newlines."""
    n = len(text)
    out: list[str] = []
    pos = 0
    line_no = 1
    at_line_start = True

    while pos < n:
        ch = text[pos]
        if ch == "\n":
            out.append("\n")
            line_no += 1
            pos += 1
            at_line_start = True
            continue
        if at_line_start and ch in (" ", "\t"):
            out.append(ch)
            pos += 1
            continue
        if at_line_start and ch == "#":
            # Match `^[ \t]*#[ \t]*include[ \t]*[<"]([^>"\r\n]+)[>"]` linearly.
            k = pos + 1
            while k < n and text[k] in (" ", "\t"):
                k += 1
            if text.startswith("include", k):
                m = k + 7
                while m < n and text[m] in (" ", "\t"):
                    m += 1
                if m < n and text[m] in ("<", '"'):
                    close = ">" if text[m] == "<" else '"'
                    end_q = m + 1
                    while end_q < n and text[end_q] not in (close, "\n", "\r"):
                        end_q += 1
                    if end_q < n and text[end_q] == close and end_q > m + 1:
                        on_include(text[m + 1 : end_q], line_no)
                        out.append(" ")
                        pos = end_q + 1
                        at_line_start = False
                        continue
            out.append(ch)
            pos += 1
            at_line_start = False
            continue
        if ch == "/" and pos + 1 < n:
            nxt = text[pos + 1]
            if nxt == "/":
                nl = text.find("\n", pos + 2)
                if nl == -1:
                    out.append(" ")
                    break
                out.append(" ")
                pos = nl
                at_line_start = False
                continue
            if nxt == "*":
                close_pos = text.find("*/", pos + 2)
                if close_pos == -1:
                    newlines = text.count("\n", pos + 2)
                    out.append(" ")
                    if newlines:
                        out.append("\n" * newlines)
                    break
                newlines = text.count("\n", pos + 2, close_pos)
                out.append(" ")
                if newlines:
                    out.append("\n" * newlines)
                    line_no += newlines
                pos = close_pos + 2
                at_line_start = False
                continue
        if ch == "R" and pos + 1 < n and text[pos + 1] == '"':
            # C++ raw string R"delim(...)delim" with max 16-char delimiter.
            d_end = pos + 2
            d_limit = min(n, pos + 18)
            while d_end < d_limit and text[d_end] not in ("(", ")", "\\", " ", "\t", "\n", "\r"):
                d_end += 1
            if d_end < n and text[d_end] == "(":
                delim = text[pos + 2 : d_end]
                sentinel = ")" + delim + '"'
                close_pos = text.find(sentinel, d_end + 1)
                if close_pos == -1:
                    newlines = text.count("\n", d_end + 1)
                    out.append(" ")
                    if newlines:
                        out.append("\n" * newlines)
                    break
                newlines = text.count("\n", d_end + 1, close_pos)
                out.append(" ")
                if newlines:
                    out.append("\n" * newlines)
                    line_no += newlines
                pos = close_pos + len(sentinel)
                at_line_start = False
                continue
        if ch in ('"', "'"):
            quote = ch
            k = pos + 1
            while k < n:
                c = text[k]
                if c == "\n":
                    break
                if c == "\\" and k + 1 < n and text[k + 1] != "\n":
                    k += 2
                    continue
                if c == quote:
                    k += 1
                    break
                k += 1
            out.append(" ")
            pos = k
            at_line_start = False
            continue
        out.append(ch)
        pos += 1
        at_line_start = False
    return "".join(out)


def _validate_rel_posix_path(raw: str) -> str:
    if not isinstance(raw, str) or not raw or "\x00" in raw or "\\" in raw:
        raise ValueError(f"unsafe relative repository path: {raw!r}")
    if raw.startswith("/") or (len(raw) >= 2 and raw[1] == ":"):
        raise ValueError(f"unsafe absolute path / traversal rejected: {raw!r}")
    norm = posixpath.normpath(raw)
    if norm in ("", ".", "..") or norm.startswith("../") or "/../" in f"/{norm}":
        raise ValueError(f"path traversal rejected: {raw!r}")
    return norm


def _make_token_counter(tokenizer: Any | None) -> tuple[Callable[[str], int], Callable[[str], list[tuple[int, int]]]]:
    """Return ``(count_tokens, offsets_for_text)`` supporting HuggingFace ``tokenizers.Tokenizer`` or a fast fallback."""
    if tokenizer is None:
        # Deterministic stdlib proxy (~3.5 chars/token, zero external dependencies).
        token_re = re.compile(r"\S+|\s+")

        def _count(text: str) -> int:
            return sum(max(1, (m.end() - m.start() + 3) // 4) for m in token_re.finditer(text))

        def _offsets(text: str) -> list[tuple[int, int]]:
            spans: list[tuple[int, int]] = []
            for m in token_re.finditer(text):
                s, e = m.start(), m.end()
                for pos in range(s, e, 4):
                    spans.append((pos, min(e, pos + 4)))
            return spans

        return _count, _offsets

    if hasattr(tokenizer, "encode"):
        def _count_tok(text: str) -> int:
            enc = tokenizer.encode(text, add_special_tokens=False)
            return len(enc.ids) if hasattr(enc, "ids") else len(enc)

        def _offsets_tok(text: str) -> list[tuple[int, int]]:
            enc = tokenizer.encode(text, add_special_tokens=False)
            if hasattr(enc, "offsets") and enc.offsets:
                return list(enc.offsets)
            # Fallback if a PreTrainedTokenizerFast wrapper was passed directly
            ids = enc.ids if hasattr(enc, "ids") else list(enc)
            if not ids:
                return []
            step = max(1, len(text) // max(1, len(ids)))
            return [(min(len(text), i * step), min(len(text), (i + 1) * step)) for i in range(len(ids))]

        return _count_tok, _offsets_tok

    raise TypeError("tokenizer must be None or provide an .encode(text, add_special_tokens=False) method")


def split_text_fragments(
    path: str,
    text: str,
    room: int,
    *,
    tokenizer: Any | None = None,
    chunk_target: int = 3900,
) -> tuple[list[int], list[int], list[str]]:
    """Split a file into newline-delimited fragments so every fragment fits in ``room`` tokens."""
    room_i = _integer(room, "room", minimum=2)
    target = max(1, min(_integer(chunk_target, "chunk_target", minimum=1), room_i - 1))
    count_fn, offsets_fn = _make_token_counter(tokenizer)
    header = path + "\n"
    full_text = header + text
    full_len = count_fn(full_text)
    if full_len + 1 <= room_i:
        return [1], [full_len + 1], [text]

    offsets = offsets_fn(full_text)
    starts: list[int] = []
    sizes: list[int] = []
    chunks: list[str] = []
    start, line, i = 0, 1, 0
    header_len = len(header)
    text_len = len(text)

    while start < text_len:
        cur_target = target
        i = min(len(offsets), i + cur_target)
        if i >= len(offsets):
            stop = text_len
        else:
            char = offsets[i][0] - header_len
            stop = text.rfind("\n", start, char) + 1
            if stop <= start:
                stop = text.find("\n", start) + 1 or text_len
        part = text[start:stop]
        size = 1 + count_fn(header + part)
        # If a line boundary pushed slightly over room, shrink greedily by newline or char slice.
        while size > room_i and stop > start + 1:
            prev_nl = text.rfind("\n", start, stop - 1) + 1
            if prev_nl > start:
                stop = prev_nl
            else:
                stop = start + max(1, (stop - start) // 2)
            part = text[start:stop]
            size = 1 + count_fn(header + part)
        if size <= 0 or size > room_i or start >= stop:
            raise ValueError(f"cannot split {path} line {line} to fit window room={room_i}")
        starts.append(line)
        sizes.append(size)
        chunks.append(part)
        line += part.count("\n")
        start = stop
        i = bisect_right(offsets, (start + header_len, -1))
    return starts, sizes, chunks


def _python_facts(
    path: str,
    text: str,
    package: str,
    modules: dict[str, str],
    define: Callable[..., None],
    use: Callable[..., None],
    include: Callable[..., None],
) -> None:
    try:
        tree = ast.parse(text.removeprefix("\ufeff"), filename=path)
    except SyntaxError:
        return
    pkg = [package, *path.split("/")[:-1]]
    for node in tree.body:
        if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            # Match lane05: keep Python defs in references (not call_sites-only) so
            # callbacks, decorators, and re-exports also form provider->consumer arcs.
            define(node.name, node.lineno, False)
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            for target in targets:
                if isinstance(target, ast.Name):
                    define(target.id, node.lineno, False)
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
            use(node.id, node.lineno, False)
        elif isinstance(node, ast.Attribute) and isinstance(node.ctx, ast.Load):
            use(node.attr, node.lineno, False)
        elif isinstance(node, ast.Import):
            for alias in node.names:
                include(modules.get(alias.name), node.lineno)
        elif isinstance(node, ast.ImportFrom):
            base_len = max(0, len(pkg) - node.level + 1)
            parts = pkg[:base_len] if node.level else []
            if node.module:
                parts += node.module.split(".")
            mod = ".".join(parts)
            for alias in node.names:
                include(modules.get(mod + "." + alias.name, modules.get(mod)), node.lineno)


def _c_family_facts(
    path: str,
    text: str,
    language: str,
    paths: set[str],
    suffixes: dict[str, str | None],
    define: Callable[..., None],
    use: Callable[..., None],
    include: Callable[..., None],
) -> None:
    is_ts = language == "typescript"
    is_rs = language == "rust"
    is_header = Path(path).suffix.lower() in HEADERS

    def resolve(spec: str) -> str | None:
        local = posixpath.normpath(posixpath.join(posixpath.dirname(path), spec))
        candidates = (
            [local] + [local + ext for ext in (".ts", ".tsx", "/index.ts")]
            if is_ts
            else [local]
        )
        for name in candidates:
            if name in paths:
                return name
        return suffixes.get(spec)

    line_starts = [m.start() for m in re.finditer("\n", text)]

    if is_ts:
        for n, line in enumerate(text.split("\n"), 1):
            for match in _TS_IMPORT_RE.finditer(line):
                include(resolve(match.group(1)), n)
    elif is_rs:
        dir_prefix = posixpath.dirname(path)
        for match in _RS_MOD_RE.finditer(text):
            mod_name = match.group(1)
            line_no = 1 + bisect_right(line_starts, match.start())
            for cand in (
                posixpath.normpath(posixpath.join(dir_prefix, f"{mod_name}.rs")),
                posixpath.normpath(posixpath.join(dir_prefix, mod_name, "mod.rs")),
            ):
                if cand in paths:
                    include(cand, line_no)
                    break
            else:
                include(None, line_no)
        for match in _RS_USE_RE.finditer(text):
            segments = match.group(1).split("::")
            line_no = 1 + bisect_right(line_starts, match.start())
            resolved = None
            for k in range(len(segments), 0, -1):
                mod_path = "/".join(segments[:k])
                for cand in (f"{mod_path}.rs", f"{mod_path}/mod.rs"):
                    if cand in paths:
                        resolved = cand
                        break
                    hit = suffixes.get(cand)
                    if hit is not None:
                        resolved = hit
                        break
                if resolved is not None:
                    break
            include(resolved, line_no)

    def _on_include(inc_spec: str, inc_line: int) -> None:
        include(resolve(inc_spec), inc_line)

    masked_text = _mask_c_family(text, _on_include)
    for number, line in enumerate(masked_text.split("\n"), 1):
        if not line.strip() or (not is_rs and line.lstrip().startswith("#")):
            continue
        anchors: set[int] = set()
        function_pos: int | None = None
        if is_ts:
            anchors = {m.start(1) for m in _TS_DEF_RE.finditer(line)}
        elif is_rs:
            for m in _RS_DEF_RE.finditer(line):
                anchors.add(m.start(1))
                if m.group(0).startswith("fn "):
                    function_pos = m.start(1)
        else:
            for regex in (_CPP_TYPE_RE, _CPP_ALIAS_RE):
                for m in regex.finditer(line):
                    anchors.add(m.start(1))
            anchors.update(_find_cpp_constexpr_defs(line))
            head, paren, tail = line.partition("(")
            if (
                paren
                and (is_header or "{" in tail.split(";")[0])
                and not any(sym in head for sym in ("=", "->", ".", ";", "{", "}"))
            ):
                last_start = _find_trailing_ident_start(head)
                words = _WORD_RE.findall(head)
                if (
                    last_start is not None
                    and len(words) >= 2
                    and not _NON_DECL.intersection(words)
                    and not head[:last_start].rstrip().endswith("::")
                ):
                    function_pos = last_start
        line_len = len(line)
        for m in _WORD_RE.finditer(line):
            pos = m.start()
            if pos in anchors or pos == function_pos:
                define(m.group(0), number, pos == function_pos)
            else:
                k = m.end()
                while k < line_len and line[k] in (" ", "\t"):
                    k += 1
                use(m.group(0), number, k < line_len and line[k] == "(")


DEFAULT_MAX_TOTAL_BYTES = 64 * 1024 * 1024


def _scan_files_in_memory(
    files: Sequence[tuple[str, str]],
    *,
    repo_name: str,
    tokenizer: Any | None = None,
    capacity: int = 8192,
    chunk_target: int = 3900,
    reserve: int | None = None,
    raw_hashes: dict[str, bytes] | None = None,
    max_total_bytes: int = DEFAULT_MAX_TOTAL_BYTES,
    deadline: float | None = None,
) -> dict[str, Any]:
    count_fn, _ = _make_token_counter(tokenizer)
    cap = _integer(capacity, "capacity", minimum=16)
    max_total_bytes_i = _integer(max_total_bytes, "max_total_bytes", minimum=1)
    eff_reserve = (3 + count_fn(repo_name + "\n")) if reserve is None else _integer(reserve, "reserve", minimum=0)
    room = cap - eff_reserve
    if room < 2:
        raise ValueError(f"capacity ({cap}) minus reserve ({eff_reserve}) leaves nonpositive room")

    validated: list[tuple[str, str]] = []
    seen_paths: set[str] = set()
    budget_used = 0
    for raw_path, text in files:
        if deadline is not None and time.monotonic() > deadline:
            raise TimeoutError("repository scan deadline exceeded")
        norm = _validate_rel_posix_path(raw_path)
        if norm in seen_paths:
            raise ValueError(f"duplicate repository path: {norm!r}")
        seen_paths.add(norm)
        text_bytes = len(text.encode("utf-8"))
        if budget_used + text_bytes > max_total_bytes_i:
            raise ValueError(f"repository exceeds max_total_bytes limit ({max_total_bytes_i})")
        budget_used += text_bytes
        validated.append((norm, text))
    validated.sort(key=lambda item: item[0])

    paths = [p for p, _ in validated]
    lookup = set(paths)
    modules: dict[str, str] = {}
    suffixes: dict[str, str | None] = {}
    for p in paths:
        if p.endswith(".py"):
            mod_full = repo_name + "." + p[:-3].replace("/", ".")
            modules[mod_full.removesuffix(".__init__")] = p
            # Also register without leading repo prefix so `from defs import X` resolves cleanly
            short_mod = p[:-3].replace("/", ".").removesuffix(".__init__")
            modules.setdefault(short_mod, p)
        parts = p.split("/")
        for k in range(len(parts)):
            key = "/".join(parts[k:])
            suffixes[key] = None if key in suffixes else p

    units: list[tuple[str, int]] = []
    unit_texts: list[str] = []
    sizes: list[int] = []
    first: dict[str, int] = {}
    ext_counts: Counter[str] = Counter()
    definitions: dict[str, dict[str, int]] = defaultdict(dict)
    references: dict[str, Counter[int]] = defaultdict(Counter)
    call_sites: dict[str, Counter[int]] = defaultdict(Counter)
    callable_names: set[str] = set()
    other_names: set[str] = set()
    import_sites: dict[tuple[str, str], int] = {}
    all_df: Counter[str] = Counter()
    raw_bytes = 0
    oversized = 0
    unresolved = 0
    tree_hash = hashlib.sha256()

    for path, text in validated:
        if deadline is not None and time.monotonic() > deadline:
            raise TimeoutError("repository scan deadline exceeded")
        raw_b = text.encode("utf-8")
        digest = raw_hashes[path] if raw_hashes is not None and path in raw_hashes else hashlib.sha256(raw_b).digest()
        tree_hash.update(path.encode("utf-8") + b"\0" + digest)
        raw_bytes += len(raw_b)
        ext = Path(path).suffix.lower()
        language = LANGUAGE.get(ext, "text")
        ext_counts[ext] += 1
        starts, parts, chunks = split_text_fragments(
            path, text, room, tokenizer=tokenizer, chunk_target=chunk_target
        )
        first[path] = base = len(units)
        oversized += int(len(parts) > 1)
        units.extend((path, line) for line in starts)
        unit_texts.extend(chunks)
        sizes.extend(parts)
        seen_syms: set[str] = set()

        def unit_idx(line_no: int, _base: int = base, _starts: list[int] = starts) -> int:
            return _base + bisect_right(_starts, line_no) - 1

        def define(symbol: str, line_no: int, is_fn: bool = False, _p: str = path) -> None:
            if len(symbol) >= 4:
                seen_syms.add(symbol)
                (callable_names if is_fn else other_names).add(symbol)
                per_file = definitions[symbol]
                u = unit_idx(line_no)
                if _p not in per_file or u < per_file[_p]:
                    per_file[_p] = u

        def use(symbol: str, line_no: int, is_call: bool = False) -> None:
            if len(symbol) >= 4:
                seen_syms.add(symbol)
                u = unit_idx(line_no)
                references[symbol][u] += 1
                if is_call:
                    call_sites[symbol][u] += 1

        def include(provider: str | None, line_no: int, _p: str = path) -> None:
            nonlocal unresolved
            if provider is None:
                unresolved += 1
            elif provider != _p:
                key = (provider, _p)
                u = unit_idx(line_no)
                if key not in import_sites or u < import_sites[key]:
                    import_sites[key] = u

        if language == "python":
            _python_facts(path, text, repo_name, modules, define, use, include)
        elif language in ("cpp", "rust", "typescript"):
            _c_family_facts(path, text, language, lookup, suffixes, define, use, include)
        all_df.update(seen_syms)

    n = len(paths)
    rare_limit = min(32, max(2, math.ceil(0.05 * n))) if n > 0 else 0
    arcs: list[Arc] = []
    occurrences: list[tuple[int, int, int, int, float]] = []
    imports: list[tuple[int, int]] = []
    symbols: set[str] = set()

    for symbol, defs in sorted(definitions.items()):
        if not (2 <= all_df[symbol] <= rare_limit) or symbol not in references:
            continue
        hdrs = [p for p in defs if Path(p).suffix.lower() in HEADERS]
        if len(defs) > 1 and len(hdrs) != 1:
            continue
        provider = hdrs[0] if hdrs else next(iter(defs))
        a = defs[provider]
        evidence = call_sites if (symbol in callable_names and symbol not in other_names) else references
        for b, count in sorted(evidence[symbol].items()):
            if units[b][0] in defs:
                continue
            weight = idf(n, all_df[symbol]) * count
            arcs.append(Arc(a, b, weight, ("name", symbol)))
            occurrences.append((a, b, count, count * len(symbol.encode("utf-8")), weight))
            symbols.add(symbol)

    fanout = Counter(provider for provider, _ in import_sites)
    for (provider, _consumer), b in sorted(import_sites.items()):
        a = first[provider]
        imports.append((a, b))
        arcs.append(Arc(a, b, 4.0 * idf(n, fanout[provider] + 1), ("import", provider)))

    info: dict[str, Any] = {
        "files": n,
        "source_bytes": raw_bytes,
        "extensions": dict(sorted(ext_counts.items())),
        "language_files": {k: sum(ext_counts[ext] for ext in exts) for k, exts in EXTENSIONS.items()},
        "source_tree_sha256": tree_hash.hexdigest(),
        "oversize_files": oversized,
        "units": len(units),
        "max_unit_tokens": max(sizes, default=0),
        "unit_tokens": sum(sizes),
        "reserved_per_window": eff_reserve,
        "capacity": cap,
        "rare_max_df": rare_limit,
        "rare_symbols": len(symbols),
        "name_arcs": len(occurrences),
        "local_import_edges": len(imports),
        "unresolved_or_external_import_items": unresolved,
        "feasible_import_edges": sum(sizes[a] + sizes[b] <= room for a, b in imports),
        "feasible_references": sum(c for a, b, c, _, _ in occurrences if sizes[a] + sizes[b] <= room),
    }
    return {
        "units": units,
        "unit_texts": unit_texts,
        "sizes": sizes,
        "arcs": arcs,
        "occurrences": occurrences,
        "imports": imports,
        "info": info,
    }


def extract_repo_arcs(
    root: str | Path,
    *,
    repo_name: str | None = None,
    tokenizer: Any | None = None,
    capacity: int = 8192,
    chunk_target: int = 3900,
    reserve: int | None = None,
    max_file_bytes: int = 8_000_000,
    max_files: int = 10_000,
    max_total_bytes: int = DEFAULT_MAX_TOTAL_BYTES,
    include_extensions: Iterable[str] | None = None,
    timeout_seconds: float = 180.0,
) -> dict[str, Any]:
    """Walk ``root`` safely (rejecting symlinks/junctions/traversal) and extract causal repo arcs."""
    root_path = Path(root)
    if not root_path.is_dir():
        raise FileNotFoundError(f"Repository root does not exist or is not a directory: {root_path}")
    max_files_i = _integer(max_files, "max_files", minimum=1)
    max_bytes_i = _integer(max_file_bytes, "max_file_bytes", minimum=1)
    max_total_bytes_i = _integer(max_total_bytes, "max_total_bytes", minimum=1)
    root_real = os.path.realpath(str(root_path))
    root_prefix = root_real if root_real.endswith(os.sep) else root_real + os.sep
    allowed_exts = {e.lower() for e in include_extensions} if include_extensions is not None else set(LANGUAGE)
    eff_name = repo_name or root_path.name or "repo"
    deadline = time.monotonic() + float(timeout_seconds)
    is_junction = getattr(os.path, "isjunction", lambda _p: False)

    files: list[tuple[str, str]] = []
    raw_hashes: dict[str, bytes] = {}
    total_bytes = 0

    def _on_walk_error(err: OSError) -> None:
        raise err

    for directory, subdirs, names in os.walk(root_real, onerror=_on_walk_error, followlinks=False):
        if time.monotonic() > deadline:
            raise TimeoutError("repository scan deadline exceeded")
        kept_subdirs: list[str] = []
        for d in sorted(subdirs):
            if d in {".git", "__pycache__", "node_modules", ".pytest_cache"}:
                continue
            full_d = os.path.join(directory, d)
            full_d_abs = os.path.abspath(full_d)
            if not full_d_abs.startswith(root_prefix) or not os.path.normcase(full_d_abs).startswith(os.path.normcase(root_prefix)):
                continue
            try:
                st_d = os.lstat(full_d_abs)
            except OSError:
                continue
            reparse_flag = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x0400)
            if (
                os.path.islink(full_d_abs)
                or is_junction(full_d_abs)
                or stat.S_ISLNK(st_d.st_mode)
                or (int(getattr(st_d, "st_file_attributes", 0) or 0) & reparse_flag)
            ):
                continue
            kept_subdirs.append(d)
        subdirs[:] = kept_subdirs
        for name in sorted(names):
            if time.monotonic() > deadline:
                raise TimeoutError("repository scan deadline exceeded")
            full_f = os.path.join(directory, name)
            full_f_abs = os.path.abspath(full_f)
            if not full_f_abs.startswith(root_prefix) or not os.path.normcase(full_f_abs).startswith(os.path.normcase(root_prefix)):
                continue
            try:
                st_f = os.lstat(full_f_abs)
            except OSError:
                continue
            reparse_flag = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x0400)
            if (
                os.path.islink(full_f_abs)
                or is_junction(full_f_abs)
                or stat.S_ISLNK(st_f.st_mode)
                or (int(getattr(st_f, "st_file_attributes", 0) or 0) & reparse_flag)
            ):
                continue
            ext = os.path.splitext(name)[1].lower()
            if ext not in allowed_exts:
                continue
            if len(files) >= max_files_i:
                raise ValueError(f"repository exceeds max_files limit ({max_files_i})")
            resolved_f = os.path.realpath(full_f_abs)
            if not resolved_f.startswith(root_prefix) or not os.path.normcase(resolved_f).startswith(os.path.normcase(root_prefix)):
                raise ValueError(f"path traversal detected outside repository root: {full_f!r}")
            rd_flags = os.O_RDONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_NOFOLLOW", 0)
            rfd = os.open(resolved_f, rd_flags)
            try:
                st = os.fstat(rfd)
                if not stat.S_ISREG(st.st_mode):
                    raise ValueError(f"source path is not a regular file: {full_f!r}")
                if int(st.st_size) > max_bytes_i:
                    raise ValueError(f"source file exceeds scan limit ({max_bytes_i} bytes): {full_f}")
                if total_bytes + int(st.st_size) > max_total_bytes_i:
                    raise ValueError(
                        f"repository exceeds max_total_bytes limit ({max_total_bytes_i} bytes) before reading: {full_f}"
                    )
                remaining_budget = max_total_bytes_i - total_bytes
                read_limit = min(max_bytes_i, remaining_budget)
                with os.fdopen(rfd, "rb", closefd=False) as fh:
                    raw = fh.read(read_limit + 1)
            finally:
                os.close(rfd)
            if len(raw) > max_bytes_i:
                raise ValueError(f"source file exceeds scan limit ({max_bytes_i} bytes): {full_f}")
            if total_bytes + len(raw) > max_total_bytes_i:
                raise ValueError(
                    f"repository exceeds max_total_bytes limit ({max_total_bytes_i} bytes): {full_f}"
                )
            total_bytes += len(raw)
            rel = os.path.relpath(resolved_f, root_real).replace(os.sep, "/")
            rel = _validate_rel_posix_path(rel)
            text = raw.decode("utf-8", errors="replace")
            files.append((rel, text))
            raw_hashes[rel] = hashlib.sha256(raw).digest()

    if not files:
        raise ValueError(f"no supported source files found under {root_path}")
    return _scan_files_in_memory(
        files,
        repo_name=eff_name,
        tokenizer=tokenizer,
        capacity=capacity,
        chunk_target=chunk_target,
        reserve=reserve,
        raw_hashes=raw_hashes,
        max_total_bytes=max_total_bytes_i,
        deadline=deadline,
    )


def evaluate_packing(
    rows: Sequence[Sequence[int]],
    sizes: Sequence[int],
    arcs: Sequence[Arc],
    occurrences: Sequence[tuple[int, int, int, int, float]],
    imports: Sequence[tuple[int, int]],
    info: dict[str, Any],
    *,
    include_next_fit_baseline: bool = False,
) -> dict[str, Any]:
    """Evaluate window fill, overflow count, rare-identifier recall, and import satisfaction."""
    cap = int(info["capacity"])
    reserve = int(info["reserved_per_window"])
    if sorted(chain.from_iterable(rows)) != list(range(len(sizes))):
        raise ValueError("packing does not cover every unit exactly once")
    loads = [sum(sizes[u] for u in row) + reserve for row in rows]
    overflows = sum(x > cap for x in loads)
    loc = {v: (i, j) for i, row in enumerate(rows) for j, v in enumerate(row)}

    def before(a: int, b: int) -> bool:
        return loc[a][0] == loc[b][0] and loc[a][1] < loc[b][1]

    def same(a: int, b: int) -> bool:
        return loc[a][0] == loc[b][0]

    total_refs = sum(x[2] for x in occurrences)
    causal_refs = sum(c for a, b, c, _, _ in occurrences if before(a, b))
    total_idf = math.fsum(w for _, _, _, _, w in occurrences)
    causal_idf = math.fsum(w for a, b, _, _, w in occurrences if before(a, b))
    total_imp = len(imports)
    causal_imp = sum(before(a, b) for a, b in imports)
    src_bytes = max(1, int(info["source_bytes"]))
    causal_bytes = sum(k for a, b, _, k, _ in occurrences if before(a, b))
    pct = lambda num, den: round(100.0 * num / den, 6) if den else 0.0

    result: dict[str, Any] = {
        "windows": len(rows),
        "source_bytes": int(info["source_bytes"]),
        "unit_tokens": sum(sizes),
        "occupied_tokens": sum(loads),
        "max_load": max(loads, default=0),
        "overflows": overflows,
        "references": total_refs,
        "feasible_references": int(info["feasible_references"]),
        "colocated_references": sum(c for a, b, c, _, _ in occurrences if same(a, b)),
        "causal_references": causal_refs,
        "causal_identifier_bytes": causal_bytes,
        "idf_reference_weight": total_idf,
        "causal_idf_weight": causal_idf,
        "import_edges": total_imp,
        "feasible_import_edges": int(info["feasible_import_edges"]),
        "colocated_imports": sum(same(a, b) for a, b in imports),
        "causal_imports": causal_imp,
        "colocated_weight": math.fsum(e.weight for e in arcs if same(e.source, e.target)),
        "forward_weight": math.fsum(e.weight for e in arcs if before(e.source, e.target)),
        "rare_identifier_recall_pct": pct(causal_refs, total_refs),
        "idf_weighted_recall_pct": pct(causal_idf, total_idf),
        "import_satisfaction_pct": pct(causal_imp, total_imp),
        "feasible_recall_pct": pct(causal_refs, int(info["feasible_references"])),
        "feasible_import_satisfaction_pct": pct(causal_imp, int(info["feasible_import_edges"])),
        "fill_pct": pct(sum(loads), cap * len(rows)) if rows else 0.0,
        "estimated_bpb_saved_vs_no_cross_file": round((2.10 / src_bytes) * causal_bytes, 9),
    }
    if include_next_fit_baseline:
        result["next_fit_baseline"] = _evaluate_next_fit_baseline(
            sizes, arcs, occurrences, imports, info
        )
    return result


def _evaluate_next_fit_baseline(
    sizes: Sequence[int],
    arcs: Sequence[Arc],
    occurrences: Sequence[tuple[int, int, int, int, float]],
    imports: Sequence[tuple[int, int]],
    info: dict[str, Any],
) -> dict[str, Any]:
    """Run sequential ``next_fit`` in extracted unit order and score it with ``evaluate_packing``."""
    cap = _integer(info["capacity"], "capacity", minimum=1)
    reserve = _integer(info["reserved_per_window"], "reserved_per_window", minimum=0)
    room = cap - reserve
    if room < 1:
        raise ValueError(f"usable room after reserve must be >= 1, got {room} (capacity={cap}, reserve={reserve})")
    size_list = [_integer(sz, f"sizes[{i}]", minimum=1) for i, sz in enumerate(sizes)]
    order = list(range(len(size_list)))
    nf_rows = next_fit(order, size_list, room)
    baseline = evaluate_packing(nf_rows, size_list, arcs, occurrences, imports, info)
    baseline["policy"] = "next_fit"
    baseline["capacity"] = cap
    baseline["reserved_per_window"] = reserve
    baseline["usable_room"] = room
    return baseline


REPO_TOPOPACK_MANIFEST_SCHEMA = "orrery_repo_topopack_manifest_v1"


def _encode_tokens_digest(tokens: Sequence[int], encoding: str) -> str:
    from array import array
    import sys

    if not tokens:
        return hashlib.sha256(b"").hexdigest()
    arr = array("H" if encoding == "u16le" else "I", (int(t) for t in tokens))
    if sys.byteorder != "little":
        arr.byteswap()
    return hashlib.sha256(arr.tobytes()).hexdigest()


def build_repo_topopack_manifest(
    files: Sequence[tuple[str, str]],
    *,
    repo_name: str = "repo",
    tokenize_fn: Callable[[str], Sequence[int]] | None = None,
    tokenizer: Any | None = None,
    file_sep_id: int = 15,
    capacity: int = 8192,
    chunk_target: int = 3900,
    reserve: int | None = None,
    passes: int = 2,
    radius: int = 8,
    order_policy: str = "causal_v1",
) -> tuple[list[int], dict[str, Any]]:
    """Build a causally ordered multi-file token stream plus versioned ``orrery_repo_topopack_manifest_v1``.

    Zero graph metadata is injected into the returned token stream; only file token IDs separated by
    ``file_sep_id`` are emitted.
    """
    import json

    sep_id = _integer(file_sep_id, "file_sep_id", minimum=0)
    if not files:
        empty_manifest: dict[str, Any] = {
            "schema": REPO_TOPOPACK_MANIFEST_SCHEMA,
            "repo_name": repo_name,
            "file_sep_id": sep_id,
            "token_encoding": "u16le",
            "ordered_paths": [],
            "spans": [],
            "split_count": 0,
            "boundary_count": 0,
            "arc_summary": {
                "forward_arc_count": 0,
                "backward_arc_count": 0,
                "forward_import_weight": 0.0,
                "backward_import_weight": 0.0,
                "forward_name_weight": 0.0,
                "backward_name_weight": 0.0,
            },
            "packed_token_count": 0,
            "packed_stream_sha256": hashlib.sha256(b"").hexdigest(),
        }
        canonical = json.dumps(empty_manifest, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
        empty_manifest["manifest_sha256"] = hashlib.sha256(canonical).hexdigest()
        verify_repo_topopack_manifest(empty_manifest, [])
        return [], empty_manifest

    scanned = _scan_files_in_memory(
        files,
        repo_name=repo_name,
        tokenizer=tokenizer,
        capacity=capacity,
        chunk_target=chunk_target,
        reserve=reserve,
    )
    windows = pack_repo(
        scanned["sizes"],
        scanned["arcs"],
        capacity=capacity,
        reserve=scanned["info"]["reserved_per_window"],
        passes=passes,
        radius=radius,
    )
    if order_policy == "cohesive_causal_v2":
        windows = cohesive_windows_v2(scanned, windows)
    elif order_policy == "language_aware":
        windows = language_aware_windows(scanned, windows)
    elif order_policy != "causal_v1":
        raise ValueError(f"unknown order policy: {order_policy!r}")
    units = scanned["units"]
    unit_texts = scanned["unit_texts"]
    flat_order = [u for row in windows for u in row]

    def _default_tok(text: str) -> list[int]:
        if tokenizer is not None and hasattr(tokenizer, "encode"):
            enc = tokenizer.encode(text, add_special_tokens=False)
            return [int(x) for x in (enc.ids if hasattr(enc, "ids") else enc)]
        # Deterministic byte-level fallback when no tokenizer is supplied.
        return [int(b) for b in text.encode("utf-8")]

    tok_fn = tokenize_fn or _default_tok
    per_unit_tokens: list[list[int]] = [[int(t) for t in tok_fn(unit_texts[u])] for u in flat_order]
    max_tok = max((max(ts) for ts in per_unit_tokens if ts), default=0)
    token_encoding = "u16le" if max(sep_id, max_tok) < 65536 else "u32le"

    packed_tokens: list[int] = []
    spans: list[dict[str, Any]] = []
    seen_paths_count: Counter[str] = Counter()
    for idx, (u, u_toks) in enumerate(zip(flat_order, per_unit_tokens)):
        if idx > 0:
            packed_tokens.append(sep_id)
        rel_path, part_line = units[u]
        seen_paths_count[rel_path] += 1
        start = len(packed_tokens)
        packed_tokens.extend(u_toks)
        end = len(packed_tokens)
        file_sha = hashlib.sha256(unit_texts[u].encode("utf-8")).hexdigest()
        spans.append(
            {
                "path": rel_path,
                "unit_id": int(u),
                "part_line": int(part_line),
                "token_start": start,
                "token_end": end,
                "token_count": end - start,
                "file_sha256": file_sha,
                "ids_sha256": _encode_tokens_digest(u_toks, token_encoding),
            }
        )

    loc = {u: pos for pos, u in enumerate(flat_order)}
    fwd_cnt = 0
    bwd_cnt = 0
    fwd_imp_w = 0.0
    bwd_imp_w = 0.0
    fwd_name_w = 0.0
    bwd_name_w = 0.0
    for arc in scanned["arcs"]:
        if arc.source not in loc or arc.target not in loc or arc.source == arc.target:
            continue
        is_fwd = loc[arc.source] < loc[arc.target]
        kind = arc.feature[0] if isinstance(arc.feature, tuple) and arc.feature else "name"
        w = float(arc.weight)
        if is_fwd:
            fwd_cnt += 1
            if kind == "import":
                fwd_imp_w += w
            else:
                fwd_name_w += w
        else:
            bwd_cnt += 1
            if kind == "import":
                bwd_imp_w += w
            else:
                bwd_name_w += w

    manifest: dict[str, Any] = {
        "schema": REPO_TOPOPACK_MANIFEST_SCHEMA,
        "repo_name": repo_name,
        "file_sep_id": sep_id,
        "token_encoding": token_encoding,
        "ordered_paths": [sp["path"] for sp in spans],
        "spans": spans,
        "split_count": sum(max(0, c - 1) for c in seen_paths_count.values()),
        "boundary_count": max(0, len(spans) - 1),
        "arc_summary": {
            "forward_arc_count": fwd_cnt,
            "backward_arc_count": bwd_cnt,
            "forward_import_weight": round(fwd_imp_w, 9),
            "backward_import_weight": round(bwd_imp_w, 9),
            "forward_name_weight": round(fwd_name_w, 9),
            "backward_name_weight": round(bwd_name_w, 9),
        },
        "packed_token_count": len(packed_tokens),
        "packed_stream_sha256": _encode_tokens_digest(packed_tokens, token_encoding),
    }
    canonical = json.dumps(manifest, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    manifest["manifest_sha256"] = hashlib.sha256(canonical).hexdigest()
    verify_repo_topopack_manifest(manifest, packed_tokens)
    return packed_tokens, manifest


def verify_repo_topopack_manifest(manifest: dict[str, Any], packed_tokens: Sequence[int]) -> dict[str, Any]:
    """Verify integrity of an ``orrery_repo_topopack_manifest_v1`` manifest against its packed token stream."""
    import json

    if not isinstance(manifest, dict) or manifest.get("schema") != REPO_TOPOPACK_MANIFEST_SCHEMA:
        raise ValueError(
            f"Unsupported topopack manifest schema: {manifest.get('schema') if isinstance(manifest, dict) else type(manifest).__name__}"
        )
    digest = manifest.get("manifest_sha256")
    if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
        raise ValueError("topopack manifest missing or invalid manifest_sha256")
    body = {k: v for k, v in manifest.items() if k != "manifest_sha256"}
    canonical = json.dumps(body, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    if hashlib.sha256(canonical).hexdigest() != digest:
        raise ValueError("topopack manifest_sha256 mismatch")

    sep_id = _integer(manifest["file_sep_id"], "file_sep_id", minimum=0)
    enc = manifest.get("token_encoding", "u16le")
    if enc not in ("u16le", "u32le"):
        raise ValueError(f"Unsupported token_encoding: {enc!r}")
    toks = [_integer(t, "token_id", minimum=0) for t in packed_tokens]
    expected_tok_count = _integer(manifest["packed_token_count"], "packed_token_count", minimum=0)
    if len(toks) != expected_tok_count:
        raise ValueError(
            f"packed_token_count mismatch: stream has {len(toks)}, manifest expects {expected_tok_count}"
        )
    actual_stream_sha = _encode_tokens_digest(toks, enc)
    if actual_stream_sha != manifest["packed_stream_sha256"]:
        raise ValueError("packed_stream_sha256 mismatch")

    spans = manifest.get("spans")
    if not isinstance(spans, list):
        raise ValueError("manifest spans must be a list")
    ordered_paths = manifest.get("ordered_paths")
    if not isinstance(ordered_paths, list) or ordered_paths != [sp.get("path") for sp in spans]:
        raise ValueError("manifest ordered_paths disagrees with spans")
    expected_splits = sum(max(0, c - 1) for c in Counter(ordered_paths).values())
    if _integer(manifest["split_count"], "split_count", minimum=0) != expected_splits:
        raise ValueError(f"split_count mismatch: {manifest['split_count']} != {expected_splits}")
    expected_boundaries = max(0, len(spans) - 1)
    if _integer(manifest["boundary_count"], "boundary_count", minimum=0) != expected_boundaries:
        raise ValueError(f"boundary_count mismatch: {manifest['boundary_count']} != {expected_boundaries}")

    cursor = 0
    for idx, sp in enumerate(spans):
        if idx > 0:
            if cursor >= len(toks) or toks[cursor] != sep_id:
                raise ValueError(f"missing expected file_sep_id={sep_id} at offset {cursor}")
            cursor += 1
        start = _integer(sp["token_start"], f"span[{idx}].token_start", minimum=0)
        end = _integer(sp["token_end"], f"span[{idx}].token_end", minimum=0)
        count = _integer(sp["token_count"], f"span[{idx}].token_count", minimum=0)
        if start != cursor or end < start or end - start != count or end > len(toks):
            raise ValueError(f"invalid span[{idx}] offsets ({start}, {end}, count={count}) at cursor {cursor}")
        sl = toks[start:end]
        if _encode_tokens_digest(sl, enc) != sp["ids_sha256"]:
            raise ValueError(f"span[{idx}] ids_sha256 mismatch for {sp.get('path')!r}")
        cursor = end
    if cursor != len(toks):
        raise ValueError(f"unreferenced trailing tokens in packed stream: cursor={cursor}, len={len(toks)}")

    arc_summary = manifest.get("arc_summary")
    if not isinstance(arc_summary, dict):
        raise ValueError("manifest arc_summary must be a dict")
    _integer(arc_summary["forward_arc_count"], "arc_summary.forward_arc_count", minimum=0)
    _integer(arc_summary["backward_arc_count"], "arc_summary.backward_arc_count", minimum=0)
    for wkey in (
        "forward_import_weight",
        "backward_import_weight",
        "forward_name_weight",
        "backward_name_weight",
    ):
        wv = float(arc_summary[wkey])
        if not math.isfinite(wv) or wv < 0.0:
            raise ValueError(f"invalid arc_summary[{wkey!r}]={wv!r}")

    return {
        "valid": True,
        "schema": REPO_TOPOPACK_MANIFEST_SCHEMA,
        "spans": len(spans),
        "boundary_count": expected_boundaries,
        "packed_token_count": len(toks),
        "packed_stream_sha256": actual_stream_sha,
    }


# Literal module specifiers only. Linear O(n) single-pass scanner (zero regex backtracking).
def _scan_ts_tokens_v2(text: str) -> list[str]:
    tokens: list[str] = []
    n = len(text)
    i = 0
    while i < n:
        ch = text[i]
        if ch.isspace():
            i += 1
            continue
        if ch == "/" and i + 1 < n:
            nxt = text[i + 1]
            if nxt == "/":
                j = text.find("\n", i + 2)
                i = n if j < 0 else j + 1
                continue
            if nxt == "*":
                j = text.find("*/", i + 2)
                i = n if j < 0 else j + 2
                continue
        if ch in ("'", '"', "`"):
            quote = ch
            j = i + 1
            while j < n:
                c = text[j]
                if c == "\\":
                    j += 2
                    continue
                if c == quote:
                    j += 1
                    break
                j += 1
            tokens.append(text[i:j])
            i = j
            continue
        if ch.isalnum() or ch == "_" or ch == "$":
            j = i + 1
            while j < n and (text[j].isalnum() or text[j] == "_" or text[j] == "$"):
                j += 1
            tokens.append(text[i:j])
            i = j
            continue
        tokens.append(ch)
        i += 1
    return tokens


def _ts_links_v2(path, text, paths):
    tokens = _scan_ts_tokens_v2(text)
    tokens += [""] * 3
    for i, op in enumerate(tokens):
        if op not in ("import", "export", "require"):
            continue
        j = i + 1
        if op == "require":
            if tokens[j] != "(":
                continue
            j += 1
        if not (len(tokens[j]) >= 2 and tokens[j][0] in ("'", '"') and tokens[j][-1] == tokens[j][0]):
            if op == "require" or tokens[j] == "(" or tokens[j].startswith(("'", '"')):
                continue
            # Statements need not have semicolons. Stop at the next statement.
            while tokens[j] not in ("from", ";", "", "import", "export"):
                j += 1
            if tokens[j] != "from":
                continue
            clause = tokens[i + 1 : j]
            j += 1
        else:
            clause = []
        tok_spec = tokens[j]
        if not (len(tok_spec) >= 2 and tok_spec[0] in ("'", '"') and tok_spec[-1] == tok_spec[0]):
            continue
        spec = tok_spec[1:-1]
        if not spec.startswith("."):
            continue
        stem = posixpath.normpath(posixpath.join(posixpath.dirname(path), spec))
        if stem.endswith((".js", ".jsx")):
            stem = posixpath.splitext(stem)[0]
        provider = next((stem + suffix for suffix in
                         ("", ".ts", ".tsx", "/index.ts", "/index.tsx")
                         if stem + suffix in paths), None)
        if not provider or provider == path:
            continue
        names = []
        if "{" in clause:
            parts = " ".join(clause[clause.index("{") + 1 :]).split("}")[0].split(",")
            for part in parts:
                item = part.split()
                if item and not (item[0] == "type" and len(item) > 1 and item[1] != "as"):
                    names.append((item[0], item[-1]))
        typed = (clause[:1] == ["type"] and len(clause) > 1) or (
            clause[:1] == ["{"] and not names and len(clause) > 2)
        kind = "type" if typed else "barrel" if op == "export" else "value"
        yield provider, kind, names, "*" in clause


def cohesive_edges_v2(scanned):
    """Return hard edges and the classified evidence. Never infer a TS import from a local name."""
    paths = [u[0] for u in scanned["units"]]
    if len(set(paths)) != len(paths):
        raise ValueError("cohesive_edges_v2 requires whole files")
    by_path = {p: i for i, p in enumerate(paths)}
    ts = {i for i, p in enumerate(paths) if p.endswith((".ts", ".tsx"))}
    hard = []
    evidence = []
    exports = defaultdict(list)
    imports = []
    for e in scanned["arcs"]:
        if e.target not in ts:
            hard.append(e)
        elif e.feature[0] == "name":
            evidence.append((e.source, e.target, "unverified_name"))
    for i in sorted(ts):
        for path, kind, names, star in _ts_links_v2(paths[i], scanned["unit_texts"][i], by_path):
            j = by_path[path]
            evidence.append((j, i, kind))
            if kind == "barrel":
                exports[i].append((j, names, star))
            elif kind == "value":
                imports.append((j, i, names))
    # Named value imports can bypass re-export chains. Ambiguous stars stay soft.
    # Keep direct imports of a module's own definitions. No reverse edge through a barrel.
    for provider, consumer, names in imports:
        targets = set()
        if not names or provider not in exports:
            targets.add(provider)
        for name, _ in names:
            pending = [(provider, name)]
            seen = set()
            while pending:
                p, symbol = pending.pop()
                if (p, symbol) in seen:
                    continue
                seen.add((p, symbol))
                links = [(q, src) for q, pairs, _ in exports.get(p, ())
                         for src, dest in pairs if dest == symbol]
                if not links:
                    stars = [q for q, _, star in exports.get(p, ()) if star]
                    if len(stars) == 1:
                        links = [(stars[0], symbol)]
                if links:
                    pending.extend(links)
                else:
                    targets.add(p)
        for source in sorted(targets - {consumer}):
            hard.append(Arc(source, consumer, 4.0, ("value", paths[source])))
            if source != provider:
                evidence.append((source, consumer, "via_barrel"))
    return hard, evidence


def cohesive_causal_v2(vertices, arcs, paths):
    """Kahn frontier over SCCs, longest shared path prefix first, then lexical path."""
    vertices = list(vertices)
    if len(set(vertices)) != len(vertices):
        raise ValueError("duplicate vertex")
    out = {v: {} for v in vertices}
    kept = []
    for edge in arcs:
        a, b, w = edge.source, edge.target, float(edge.weight)
        if a not in out or b not in out or not math.isfinite(w) or w < 0:
            raise ValueError("invalid arc")
        if a != b and w:
            out[a][b] = out[a].get(b, 0.0) + w
            kept.append(edge)
    components = _tarjan(vertices, out)
    owner = {v: k for k, comp in enumerate(components) for v in comp}
    internal = [[] for _ in components]
    children = [set() for _ in components]
    degree = [0] * len(components)
    for edge in kept:
        a, b = owner[edge.source], owner[edge.target]
        if a == b:
            internal[a].append(edge)
        elif b not in children[a]:
            children[a].add(b)
            degree[b] += 1
    for k, comp in enumerate(components):
        if len(comp) > 1:
            components[k] = causal_order(sorted(comp, key=lambda v: paths[v]), internal[k])
    ready = {k for k, d in enumerate(degree) if not d}
    result = []
    while ready:
        last = paths[result[-1]] if result else ""

        def priority(k):
            path = paths[components[k][0]]
            common = posixpath.commonprefix((last, path))
            return (-common.count("/"), -len(common), path, k)

        k = min(ready, key=priority)
        ready.remove(k)
        result.extend(components[k])
        for child in children[k]:
            degree[child] -= 1
            if not degree[child]:
                ready.add(child)
    return result


def cohesive_windows_v2(scanned, windows):
    """Preserve v1 membership, separator accounting and split-file behavior."""
    paths = [u[0] for u in scanned["units"]]
    if len(set(paths)) != len(paths):
        return windows
    edges, _ = cohesive_edges_v2(scanned)
    owner = {v: k for k, row in enumerate(windows) for v in row}
    inside = [[] for _ in windows]
    for edge in edges:
        k = owner[edge.source]
        if owner[edge.target] == k:
            inside[k].append(edge)
    return [cohesive_causal_v2(row, local, paths) for row, local in zip(windows, inside)]


def language_aware_windows(scanned, windows):
    """Exploratory opt-in. Only fully TypeScript windows switch from v1."""
    if not any(path.endswith((".ts", ".tsx")) for path, _ in scanned["units"]):
        return windows
    candidates = cohesive_windows_v2(scanned, windows)
    return [candidate if all(scanned["units"][v][0].endswith((".ts", ".tsx")) for v in row)
            else row for row, candidate in zip(windows, candidates)]


def order_repo_files(
    files: Sequence[tuple[str, str]],
    *,
    repo_name: str = "repo",
    tokenizer: Any | None = None,
    capacity: int = 8192,
    chunk_target: int = 3900,
    reserve: int | None = None,
    passes: int = 2,
    radius: int = 8,
    order_policy: str = "causal_v1",
) -> list[list[tuple[str, str]]]:
    """Pack in-memory ``(rel_posix_path, text)`` files into causally ordered windows."""
    if not files:
        return []
    scanned = _scan_files_in_memory(
        files,
        repo_name=repo_name,
        tokenizer=tokenizer,
        capacity=capacity,
        chunk_target=chunk_target,
        reserve=reserve,
    )
    windows = pack_repo(
        scanned["sizes"],
        scanned["arcs"],
        capacity=capacity,
        reserve=scanned["info"]["reserved_per_window"],
        passes=passes,
        radius=radius,
    )
    if order_policy == "cohesive_causal_v2":
        windows = cohesive_windows_v2(scanned, windows)
    elif order_policy == "language_aware":
        windows = language_aware_windows(scanned, windows)
    elif order_policy != "causal_v1":
        raise ValueError(f"unknown order policy: {order_policy!r}")
    units = scanned["units"]
    unit_texts = scanned["unit_texts"]
    return [[(units[u][0], unit_texts[u]) for u in row] for row in windows]


def _sanitize_cli_error(msg: str) -> str:
    """Scrub raw host paths from CLI stderr ValueError messages."""
    flat = " ".join(str(msg).splitlines())
    return re.sub(
        r"[A-Za-z]:[\\/][^\s'\"`,;)]*|/(?:home|users|tmp|var|etc|mnt|opt)/[^\s'\"`,;)]*",
        "<path>",
        flat,
        flags=re.IGNORECASE,
    )


def _assert_no_symlink_or_reparse_chain(
    raw_path: Path, *, label: str, allowed_root: str | Path | None = None
) -> None:
    """Reject symlinks and Windows reparse points on `raw_path` and its ancestors before `realpath()`."""
    raw_str = str(raw_path)
    if "\x00" in raw_str:
        raise ValueError(f"Unsafe NUL byte in {label}")
    reparse_flag = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x0400)
    seen: set[str] = set()

    def _visit(cand: str) -> None:
        if not cand or cand in seen:
            return
        seen.add(cand)
        try:
            st = os.lstat(cand)
        except FileNotFoundError:
            return
        except OSError as exc:
            raise ValueError(f"Cannot inspect {label} path component: {exc.strerror or type(exc).__name__}") from exc
        if stat.S_ISLNK(st.st_mode):
            raise ValueError(f"Refusing symlink in {label} path component")
        if int(getattr(st, "st_file_attributes", 0) or 0) & reparse_flag:
            raise ValueError(f"Refusing reparse point in {label} path component")

    if allowed_root is not None:
        root_real = os.path.realpath(str(allowed_root))
        root_pfx = root_real if root_real.endswith(os.sep) else root_real + os.sep
        root_nc = os.path.normcase(root_real)
        root_pfx_nc = os.path.normcase(root_pfx)
        cand_abs = os.path.abspath(raw_str)
        cand_nc = os.path.normcase(cand_abs)
        if (cand_abs != root_real and not cand_abs.startswith(root_pfx)) or (
            cand_nc != root_nc and not cand_nc.startswith(root_pfx_nc)
        ):
            raise ValueError(f"{label} escapes allowed_root")
        _visit(root_real)
        rel = os.path.relpath(cand_abs, root_real)
        if rel not in ("", "."):
            cur_s = root_real
            for part in Path(rel).parts:
                if part in ("", "."):
                    continue
                if part == "..":
                    raise ValueError(f"{label} escapes allowed_root")
                cur_s = os.path.join(cur_s, part)
                cur_abs = os.path.abspath(cur_s)
                if (cur_abs != root_real and not cur_abs.startswith(root_pfx)) or (
                    os.path.normcase(cur_abs) != root_nc and not os.path.normcase(cur_abs).startswith(root_pfx_nc)
                ):
                    raise ValueError(f"{label} escapes allowed_root")
                if os.path.lexists(cur_abs):
                    st_cur = os.lstat(cur_abs)
                    if stat.S_ISLNK(st_cur.st_mode):
                        raise ValueError(f"Refusing symlink in {label} path component")
                    if int(getattr(st_cur, "st_file_attributes", 0) or 0) & reparse_flag:
                        raise ValueError(f"Refusing reparse point in {label} path component")
        return

    candidates: list[str] = []
    parts = raw_path.parts
    if parts:
        acc = parts[0]
        candidates.append(acc)
        for part in parts[1:]:
            acc = os.path.join(acc, part)
            candidates.append(acc)
    cur = Path(os.path.abspath(raw_str))
    while True:
        candidates.append(str(cur))
        parent = cur.parent
        if parent == cur:
            break
        cur = parent
    for cand in candidates:
        _visit(cand)


def _json_safe_feature(feature: Any) -> Any:
    if feature is None or isinstance(feature, (str, int, float, bool)):
        return feature
    if isinstance(feature, (tuple, list)):
        return [_json_safe_feature(x) for x in feature]
    return str(feature)


def summarize_repo_topopack_run(
    metrics_or_report: Mapping[str, Any] | None = None,
    *,
    order_policy: str | None = None,
    manifest: Mapping[str, Any] | None = None,
    rows: Sequence[Sequence[int]] | None = None,
    units: Sequence[tuple[str, int]] | None = None,
    next_fit_baseline: Mapping[str, Any] | None = None,
    cohesive_ts_windows: int | None = None,
    causal_default_windows: int | None = None,
) -> dict[str, Any]:
    """Build a concise operator summary for a ``repo_topopack`` run (including ``language_aware`` stats)."""
    src = metrics_or_report or {}
    packing = src.get("packing") if isinstance(src.get("packing"), Mapping) else src
    eff_policy = order_policy or src.get("order_policy") or "causal_v1"

    cohesive_n = cohesive_ts_windows
    causal_n = causal_default_windows
    if (cohesive_n is None or causal_n is None) and rows is not None and units is not None:
        if eff_policy == "cohesive_causal_v2":
            cohesive_n = len(rows)
            causal_n = 0
        elif eff_policy == "language_aware":
            ts_wins = sum(
                1 for row in rows if row and all(units[u][0].endswith((".ts", ".tsx")) for u in row)
            )
            cohesive_n = ts_wins
            causal_n = len(rows) - ts_wins
        else:
            cohesive_n = 0
            causal_n = len(rows)
    if cohesive_n is None:
        cohesive_n = int(src.get("cohesive_ts_windows", 0))
    if causal_n is None:
        causal_n = int(src.get("causal_default_windows", 0))

    m_sha = None
    packed_tok_count = None
    boundary_count = None
    split_count = None
    if isinstance(manifest, Mapping):
        m_sha = manifest.get("manifest_sha256")
        packed_tok_count = manifest.get("packed_token_count")
        boundary_count = manifest.get("boundary_count")
        split_count = manifest.get("split_count")
    if packed_tok_count is None:
        packed_tok_count = packing.get("packed_token_count", src.get("packed_token_count"))
    if boundary_count is None:
        boundary_count = packing.get("boundary_count", src.get("boundary_count"))
    if split_count is None:
        split_count = packing.get("split_count", src.get("split_count"))
    if m_sha is None:
        m_sha = src.get("manifest_sha256")

    nf = next_fit_baseline
    if nf is None and isinstance(src.get("next_fit_baseline"), Mapping):
        nf = src["next_fit_baseline"]
    elif nf is None and isinstance(packing.get("next_fit_baseline"), Mapping):
        nf = packing["next_fit_baseline"]

    summary: dict[str, Any] = {
        "schema": "orrery-repo-topopack-summary-v1",
        "order_policy": eff_policy,
        "cohesive_ts_windows": int(cohesive_n),
        "causal_default_windows": int(causal_n),
        "window_count": int(cohesive_n) + int(causal_n),
        "packed_token_count": None if packed_tok_count is None else int(packed_tok_count),
        "boundary_count": None if boundary_count is None else int(boundary_count),
        "split_count": None if split_count is None else int(split_count),
        "manifest_sha256": m_sha,
    }
    if isinstance(packing, Mapping):
        for key in ("forward_dep_ratio", "cross_chunk_arc_recall", "forward_weight", "total_arc_weight"):
            if key in packing and packing[key] is not None:
                summary[key] = float(packing[key])
    if isinstance(nf, Mapping):
        summary["next_fit_baseline"] = dict(nf)
        if "forward_weight" in packing and "forward_weight" in nf:
            summary["delta_forward_weight_vs_next_fit"] = round(
                float(packing["forward_weight"]) - float(nf["forward_weight"]), 6
            )
        if "causal_references" in packing and "causal_references" in nf:
            summary["delta_causal_refs_vs_next_fit"] = int(packing["causal_references"]) - int(nf["causal_references"])
    return summary


def format_repo_topopack_summary_text(summary: Mapping[str, Any]) -> str:
    """Render a compact single-block plain-text summary for ``repo_topopack``."""
    lines = [
        f"order_policy={summary.get('order_policy')}",
        f"windows={summary.get('window_count')} "
        f"(cohesive_ts={summary.get('cohesive_ts_windows')}, "
        f"causal_default={summary.get('causal_default_windows')})",
        f"packed_token_count={summary.get('packed_token_count')} "
        f"boundary_count={summary.get('boundary_count')} "
        f"split_count={summary.get('split_count')}",
        f"manifest_sha256={summary.get('manifest_sha256')}",
    ]
    if "forward_dep_ratio" in summary or "cross_chunk_arc_recall" in summary:
        lines.append(
            f"forward_dep_ratio={summary.get('forward_dep_ratio')} "
            f"cross_chunk_arc_recall={summary.get('cross_chunk_arc_recall')}"
        )
    if "delta_forward_weight_vs_next_fit" in summary or "delta_causal_refs_vs_next_fit" in summary:
        lines.append(
            f"delta_vs_next_fit: forward_weight={summary.get('delta_forward_weight_vs_next_fit')} "
            f"causal_refs={summary.get('delta_causal_refs_vs_next_fit')}"
        )
    return "\n".join(lines) + "\n"


def _atomic_write_bytes_confined(
    dest_path: Path | str,
    payload: bytes,
    *,
    allowed_root: Path | str,
    label: str,
) -> str:
    """Atomically write ``payload`` inside ``allowed_root`` without following symlinks/reparse points."""
    import tempfile

    _assert_no_symlink_or_reparse_chain(Path(allowed_root), label="allowed_root")
    root_real = os.path.realpath(str(allowed_root))
    if not os.path.isdir(root_real):
        raise ValueError("allowed_root must be an existing directory")
    root_pfx = root_real if root_real.endswith(os.sep) else root_real + os.sep
    root_nc = os.path.normcase(root_real)
    root_pfx_nc = os.path.normcase(root_pfx)
    _assert_no_symlink_or_reparse_chain(Path(dest_path), label=label, allowed_root=root_real)
    out_real = os.path.realpath(os.path.abspath(str(dest_path)))
    if not out_real.startswith(root_pfx) or not os.path.normcase(out_real).startswith(root_pfx_nc):
        raise ValueError(f"{label} escapes allowed_root")
    reparse_flag = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x0400)
    if os.path.lexists(out_real):
        st_out = os.lstat(out_real)
        if stat.S_ISLNK(st_out.st_mode) or (int(getattr(st_out, "st_file_attributes", 0) or 0) & reparse_flag):
            raise ValueError(f"Refusing symlink/reparse {label}")
        if not stat.S_ISREG(st_out.st_mode):
            raise ValueError(f"{label} must be a regular file")
    out_parent_real = os.path.realpath(os.path.dirname(out_real))
    out_parent_nc = os.path.normcase(out_parent_real)
    if (out_parent_real != root_real and not out_parent_real.startswith(root_pfx)) or (
        out_parent_nc != root_nc and not out_parent_nc.startswith(root_pfx_nc)
    ):
        raise ValueError(f"{label} parent escapes allowed_root")
    os.makedirs(out_parent_real, exist_ok=True)
    tmp_real: str | None = None
    tmp_confined = False
    tfd = -1
    try:
        tfd, tmp_path = tempfile.mkstemp(prefix=".topopack_", suffix=".tmp", dir=out_parent_real)
        st_tfd = os.fstat(tfd)
        if not stat.S_ISREG(st_tfd.st_mode):
            raise ValueError(f"Temp {label} is not a regular file")
        tmp_real = os.path.realpath(tmp_path)
        if not tmp_real.startswith(root_pfx) or not os.path.normcase(tmp_real).startswith(root_pfx_nc):
            raise ValueError(f"Temp {label} escapes allowed_root")
        tmp_confined = True
        with os.fdopen(tfd, "wb") as tfh:
            tfd = -1
            tfh.write(payload)
            tfh.flush()
            os.fsync(tfh.fileno())
        st_tmp = os.lstat(tmp_real)
        if (
            not stat.S_ISREG(st_tmp.st_mode)
            or stat.S_ISLNK(st_tmp.st_mode)
            or (int(getattr(st_tmp, "st_file_attributes", 0) or 0) & reparse_flag)
        ):
            raise ValueError(f"Temp {label} is not a regular file")
        if os.path.lexists(out_real):
            st_dst = os.lstat(out_real)
            if (
                not stat.S_ISREG(st_dst.st_mode)
                or stat.S_ISLNK(st_dst.st_mode)
                or (int(getattr(st_dst, "st_file_attributes", 0) or 0) & reparse_flag)
            ):
                raise ValueError(f"Refusing non-regular or symlink/reparse {label}")
        os.replace(tmp_real, out_real)
        tmp_confined = False
        return out_real
    finally:
        if tfd >= 0:
            os.close(tfd)
        if tmp_confined and tmp_real is not None and os.path.lexists(tmp_real):
            try:
                st_clean = os.lstat(tmp_real)
                if (
                    stat.S_ISREG(st_clean.st_mode)
                    and not stat.S_ISLNK(st_clean.st_mode)
                    and not (int(getattr(st_clean, "st_file_attributes", 0) or 0) & reparse_flag)
                ):
                    os.unlink(tmp_real)
            except OSError:
                pass


def build_repo_topopack_from_dir(
    input_dir: Path | str,
    manifest_out: Path | str,
    packed_tokens_out: Path | str,
    *,
    allowed_root: Path | str,
    repo_name: str | None = None,
    file_sep_id: int = 15,
    capacity: int = 8192,
    chunk_target: int = 3900,
    reserve: int | None = None,
    passes: int = 2,
    radius: int = 8,
    order_policy: str = "causal_v1",
    max_files: int = 10_000,
    max_file_bytes: int = 8_000_000,
    max_total_bytes: int = DEFAULT_MAX_TOTAL_BYTES,
) -> dict[str, Any]:
    """Confined zero-mmap directory scanner wrapping ``build_repo_topopack_manifest`` + atomic artifact emit."""
    import json
    from array import array

    _assert_no_symlink_or_reparse_chain(Path(allowed_root), label="allowed_root")
    root_real = os.path.realpath(str(allowed_root))
    if not os.path.isdir(root_real):
        raise ValueError("allowed_root must be an existing directory")
    root_pfx = root_real if root_real.endswith(os.sep) else root_real + os.sep
    root_nc = os.path.normcase(root_real)
    root_pfx_nc = os.path.normcase(root_pfx)

    _assert_no_symlink_or_reparse_chain(Path(input_dir), label="input_dir", allowed_root=root_real)
    in_real = os.path.realpath(os.path.abspath(str(input_dir)))
    if (in_real != root_real and not in_real.startswith(root_pfx)) or (
        os.path.normcase(in_real) != root_nc and not os.path.normcase(in_real).startswith(root_pfx_nc)
    ):
        raise ValueError("input_dir escapes allowed_root")
    if not os.path.isdir(in_real):
        raise FileNotFoundError("input_dir does not exist or is not a directory")
    in_pfx = in_real if in_real.endswith(os.sep) else in_real + os.sep
    in_pfx_nc = os.path.normcase(in_pfx)

    max_files_i = _integer(max_files, "max_files", minimum=1)
    max_bytes_i = _integer(max_file_bytes, "max_file_bytes", minimum=1)
    max_total_bytes_i = _integer(max_total_bytes, "max_total_bytes", minimum=1)
    is_junction = getattr(os.path, "isjunction", lambda _p: False)
    reparse_flag = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x0400)
    rd_flags = os.O_RDONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_NOFOLLOW", 0)

    files: list[tuple[str, str]] = []
    total_bytes = 0
    for directory, subdirs, names in os.walk(in_real, followlinks=False):
        kept_subdirs: list[str] = []
        for d in sorted(subdirs):
            if d in {".git", "__pycache__", "node_modules", ".pytest_cache"}:
                continue
            full_d_abs = os.path.abspath(os.path.join(directory, d))
            if not full_d_abs.startswith(in_pfx) or not os.path.normcase(full_d_abs).startswith(in_pfx_nc):
                continue
            try:
                st_d = os.lstat(full_d_abs)
            except OSError:
                continue
            if (
                os.path.islink(full_d_abs)
                or is_junction(full_d_abs)
                or stat.S_ISLNK(st_d.st_mode)
                or (int(getattr(st_d, "st_file_attributes", 0) or 0) & reparse_flag)
            ):
                continue
            kept_subdirs.append(d)
        subdirs[:] = kept_subdirs
        for name in sorted(names):
            full_f_abs = os.path.abspath(os.path.join(directory, name))
            if not full_f_abs.startswith(in_pfx) or not os.path.normcase(full_f_abs).startswith(in_pfx_nc):
                continue
            try:
                st_f = os.lstat(full_f_abs)
            except OSError:
                continue
            if (
                os.path.islink(full_f_abs)
                or is_junction(full_f_abs)
                or stat.S_ISLNK(st_f.st_mode)
                or (int(getattr(st_f, "st_file_attributes", 0) or 0) & reparse_flag)
                or not stat.S_ISREG(st_f.st_mode)
            ):
                continue
            if os.path.splitext(name)[1].lower() not in LANGUAGE:
                continue
            if len(files) >= max_files_i:
                raise ValueError(f"input_dir exceeds max_files limit ({max_files_i})")
            resolved_f = os.path.realpath(full_f_abs)
            if not resolved_f.startswith(in_pfx) or not os.path.normcase(resolved_f).startswith(in_pfx_nc):
                raise ValueError("source file escapes input_dir")
            st_res = os.lstat(resolved_f)
            if (
                stat.S_ISLNK(st_res.st_mode)
                or (int(getattr(st_res, "st_file_attributes", 0) or 0) & reparse_flag)
                or not stat.S_ISREG(st_res.st_mode)
            ):
                raise ValueError("source path is not a regular file")
            rfd = os.open(resolved_f, rd_flags)
            try:
                st_open = os.fstat(rfd)
                if not stat.S_ISREG(st_open.st_mode) or (st_open.st_dev, st_open.st_ino, st_open.st_size) != (
                    st_res.st_dev, st_res.st_ino, st_res.st_size
                ):
                    raise ValueError("source path changed during open")
                if int(st_open.st_size) > max_bytes_i:
                    raise ValueError(f"source file exceeds max_file_bytes limit ({max_bytes_i})")
                if total_bytes + int(st_open.st_size) > max_total_bytes_i:
                    raise ValueError(f"input_dir exceeds max_total_bytes limit ({max_total_bytes_i})")
                read_limit = min(max_bytes_i, max_total_bytes_i - total_bytes)
                with os.fdopen(rfd, "rb", closefd=False) as fh:
                    raw = fh.read(read_limit + 1)
            finally:
                os.close(rfd)
            if len(raw) > max_bytes_i or total_bytes + len(raw) > max_total_bytes_i:
                raise ValueError("source file exceeded scan byte budget during read")
            total_bytes += len(raw)
            rel = _validate_rel_posix_path(os.path.relpath(resolved_f, in_real).replace(os.sep, "/"))
            files.append((rel, raw.decode("utf-8", errors="replace")))

    if not files:
        raise ValueError("no supported source files found under input_dir")

    eff_name = repo_name or os.path.basename(in_real) or "repo"
    packed_tokens, manifest = build_repo_topopack_manifest(
        files,
        repo_name=eff_name,
        file_sep_id=file_sep_id,
        capacity=capacity,
        chunk_target=chunk_target,
        reserve=reserve,
        passes=passes,
        radius=radius,
        order_policy=order_policy,
    )
    enc = manifest["token_encoding"]
    arr = array("H" if enc == "u16le" else "I", (int(t) for t in packed_tokens))
    if sys.byteorder != "little":
        arr.byteswap()
    tok_bytes = arr.tobytes()
    man_bytes = (json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")

    tok_real = _atomic_write_bytes_confined(packed_tokens_out, tok_bytes, allowed_root=root_real, label="packed_tokens_out")
    man_real = _atomic_write_bytes_confined(manifest_out, man_bytes, allowed_root=root_real, label="manifest_out")
    summary = summarize_repo_topopack_run(manifest=manifest, order_policy=order_policy)
    return {
        "schema": manifest["schema"],
        "repo_name": eff_name,
        "order_policy": order_policy,
        "file_count": len(files),
        "spans": len(manifest["spans"]),
        "split_count": manifest["split_count"],
        "boundary_count": manifest["boundary_count"],
        "token_encoding": enc,
        "packed_token_count": manifest["packed_token_count"],
        "packed_stream_sha256": manifest["packed_stream_sha256"],
        "manifest_sha256": manifest["manifest_sha256"],
        "manifest_basename": os.path.basename(man_real),
        "packed_tokens_basename": os.path.basename(tok_real),
        "summary": summary,
    }


def main(argv: Sequence[str] | None = None) -> int:
    """Confined CLI exposing `extract_repo_arcs`, `evaluate_packing`, `--build-manifest`, and `--verify-manifest`."""
    import argparse
    import json
    import tempfile
    from array import array

    parser = argparse.ArgumentParser(description="Extract causal repo dependency arcs and evaluate topological packing.")
    parser.add_argument("--repo-root", type=Path, default=None, help="Repository root directory to scan")
    parser.add_argument("--allowed-root", type=Path, required=True, help="Allowed root directory for path confinement")
    parser.add_argument("--build-manifest", type=Path, default=None, help="Output orrery_repo_topopack_manifest_v1 JSON path")
    parser.add_argument("--packed-tokens-out", type=Path, default=None, help="Output packed u16le/u32le token stream path")
    parser.add_argument("--input-dir", type=Path, default=None, help="Input repository directory for --build-manifest")
    parser.add_argument("--file-sep-id", type=int, default=15, help="Separator token ID for --build-manifest")
    parser.add_argument("--verify-manifest", type=Path, default=None, help="Verify an orrery_repo_topopack_manifest_v1 JSON file")
    parser.add_argument("--packed-tokens", type=Path, default=None, help="Packed u16le/u32le token stream paired with --verify-manifest")
    parser.add_argument("--repo-name", default=None, help="Optional repo label for scan metadata")
    parser.add_argument("--evaluate-packing", action="store_true", help="Pack units and emit packing evaluation metrics")
    parser.add_argument(
        "--include-next-fit-baseline",
        action="store_true",
        help="Under --evaluate-packing, also evaluate sequential next_fit baseline in original unit order.",
    )
    parser.add_argument(
        "--order-policy",
        choices=("causal_v1", "cohesive_causal_v2", "language_aware"),
        default="causal_v1",
        help="Window ordering policy (default: causal_v1; language_aware switches all-TS/TSX windows to cohesive_causal_v2).",
    )
    parser.add_argument(
        "--summary-format",
        choices=("json", "text"),
        default="json",
        help="Output format for run summary (default: json).",
    )
    parser.add_argument("--emit-arcs", action="store_true", help="Include serialized unit and arc inventory in output")
    parser.add_argument("--report-json", type=Path, default=None, help="Optional atomic JSON report output path")
    parser.add_argument("--capacity", type=int, default=8192)
    parser.add_argument("--chunk-target", type=int, default=3900)
    parser.add_argument("--passes", type=int, default=2)
    parser.add_argument("--radius", type=int, default=8)
    parser.add_argument("--max-files", type=int, default=10_000)
    parser.add_argument("--max-file-bytes", type=int, default=8_000_000)
    parser.add_argument("--max-total-bytes", type=int, default=DEFAULT_MAX_TOTAL_BYTES)
    args = parser.parse_args(argv)
    try:
        _integer(args.max_total_bytes, "--max-total-bytes", minimum=1)
    except ValueError as exc:
        raise ValueError(_sanitize_cli_error(str(exc))) from None

    try:
        _assert_no_symlink_or_reparse_chain(args.allowed_root, label="allowed_root")
        root_real = os.path.realpath(str(args.allowed_root))
        root_pfx = root_real if root_real.endswith(os.sep) else root_real + os.sep
        root_nc = os.path.normcase(root_real)
        root_pfx_nc = os.path.normcase(root_pfx)
    except OSError as exc:
        msg = exc.strerror or type(exc).__name__
        print(f"error (allowed_root): {msg}", file=sys.stderr)
        return 2
    except ValueError as exc:
        print(f"error (allowed_root): {_sanitize_cli_error(str(exc))}", file=sys.stderr)
        return 2

    if args.build_manifest is not None:
        if args.packed_tokens_out is None or args.input_dir is None:
            parser.error("--packed-tokens-out and --input-dir are required with --build-manifest")
        try:
            built = build_repo_topopack_from_dir(
                args.input_dir,
                args.build_manifest,
                args.packed_tokens_out,
                allowed_root=root_real,
                repo_name=args.repo_name,
                file_sep_id=args.file_sep_id,
                capacity=args.capacity,
                chunk_target=args.chunk_target,
                passes=args.passes,
                radius=args.radius,
                order_policy=args.order_policy,
                max_files=args.max_files,
                max_file_bytes=args.max_file_bytes,
                max_total_bytes=args.max_total_bytes,
            )
        except OSError as exc:
            msg = exc.strerror or type(exc).__name__
            print(f"error ({os.path.basename(str(args.build_manifest))}): {msg}", file=sys.stderr)
            return 2
        except ValueError as exc:
            print(f"error ({os.path.basename(str(args.build_manifest))}): {_sanitize_cli_error(str(exc))}", file=sys.stderr)
            return 2
        if args.summary_format == "text":
            print(format_repo_topopack_summary_text(built["summary"]), end="")
        else:
            print(json.dumps(built, indent=2, sort_keys=True))
        return 0

    if args.verify_manifest is not None:
        if args.packed_tokens is None:
            parser.error("--packed-tokens is required with --verify-manifest")
        try:
            _assert_no_symlink_or_reparse_chain(args.verify_manifest, label="verify_manifest", allowed_root=root_real)
            _assert_no_symlink_or_reparse_chain(args.packed_tokens, label="packed_tokens", allowed_root=root_real)
            man_real = os.path.realpath(str(args.verify_manifest))
            tok_real = os.path.realpath(str(args.packed_tokens))
            if not man_real.startswith(root_pfx) or not os.path.normcase(man_real).startswith(root_pfx_nc):
                raise ValueError("verify_manifest escapes allowed_root")
            if not tok_real.startswith(root_pfx) or not os.path.normcase(tok_real).startswith(root_pfx_nc):
                raise ValueError("packed_tokens escapes allowed_root")
            rd_flags = os.O_RDONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_NOFOLLOW", 0)
            reparse_flag = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x0400)
            st_m_before = os.lstat(man_real)
            if stat.S_ISLNK(st_m_before.st_mode) or (int(getattr(st_m_before, "st_file_attributes", 0) or 0) & reparse_flag):
                raise ValueError("Refusing symlink/reparse verify_manifest")
            if not stat.S_ISREG(st_m_before.st_mode):
                raise ValueError("verify_manifest must be a regular file")
            man_fd = os.open(man_real, rd_flags)
            try:
                st_m = os.fstat(man_fd)
                if (
                    not stat.S_ISREG(st_m.st_mode)
                    or int(st_m.st_size) > 16 * 1024 * 1024
                    or (st_m.st_dev, st_m.st_ino, st_m.st_size)
                    != (st_m_before.st_dev, st_m_before.st_ino, st_m_before.st_size)
                ):
                    raise ValueError("verify_manifest must be a regular file <= 16 MiB")
                with os.fdopen(man_fd, "rb", closefd=False) as mfh:
                    man_bytes = mfh.read(int(st_m.st_size) + 1)
                if len(man_bytes) != int(st_m.st_size):
                    raise ValueError("verify_manifest size changed during read")
            finally:
                os.close(man_fd)

            def _reject_dup_json_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
                out: dict[str, Any] = {}
                for k, v in pairs:
                    if k in out:
                        raise ValueError(f"Duplicate JSON key: {k!r}")
                    out[k] = v
                return out

            try:
                manifest = json.loads(
                    man_bytes.decode("utf-8"),
                    object_pairs_hook=_reject_dup_json_pairs,
                    parse_constant=lambda c: (_ for _ in ()).throw(ValueError(f"Non-finite JSON constant: {c}")),
                )
            except (UnicodeDecodeError, json.JSONDecodeError, RecursionError) as exc:
                raise ValueError("Malformed verify_manifest JSON") from exc
            st_t_before = os.lstat(tok_real)
            if stat.S_ISLNK(st_t_before.st_mode) or (int(getattr(st_t_before, "st_file_attributes", 0) or 0) & reparse_flag):
                raise ValueError("Refusing symlink/reparse packed_tokens")
            if not stat.S_ISREG(st_t_before.st_mode):
                raise ValueError("packed_tokens must be a regular file")
            tok_fd = os.open(tok_real, rd_flags)
            try:
                st_t = os.fstat(tok_fd)
                if (
                    not stat.S_ISREG(st_t.st_mode)
                    or int(st_t.st_size) > 64 * 1024 * 1024
                    or (st_t.st_dev, st_t.st_ino, st_t.st_size)
                    != (st_t_before.st_dev, st_t_before.st_ino, st_t_before.st_size)
                ):
                    raise ValueError("packed_tokens must be a regular file <= 64 MiB")
                with os.fdopen(tok_fd, "rb", closefd=False) as tfh:
                    tok_bytes = tfh.read(int(st_t.st_size) + 1)
                if len(tok_bytes) != int(st_t.st_size):
                    raise ValueError("packed_tokens size changed during read")
            finally:
                os.close(tok_fd)
            enc = manifest.get("token_encoding", "u16le") if isinstance(manifest, dict) else "u16le"
            if enc not in ("u16le", "u32le"):
                raise ValueError(f"Unsupported token_encoding: {enc!r}")
            width = 2 if enc == "u16le" else 4
            if len(tok_bytes) % width != 0:
                raise ValueError(f"packed_tokens byte length {len(tok_bytes)} not divisible by {width}")
            arr = array("H" if enc == "u16le" else "I")
            arr.frombytes(tok_bytes)
            if sys.byteorder != "little":
                arr.byteswap()
            verified = verify_repo_topopack_manifest(manifest, list(arr))
            verified["manifest_sha256"] = manifest["manifest_sha256"]
            verified["order_policy"] = args.order_policy
        except OSError as exc:
            raise ValueError(f"{os.path.basename(str(args.verify_manifest))}: {exc.strerror or type(exc).__name__}") from None
        except ValueError as exc:
            raise ValueError(_sanitize_cli_error(str(exc))) from None
        if args.summary_format == "text":
            print(format_repo_topopack_summary_text(summarize_repo_topopack_run(manifest=manifest, order_policy=args.order_policy)), end="")
        else:
            print(json.dumps(verified, indent=2, sort_keys=True))
        return 0

    if args.repo_root is None:
        parser.error("--repo-root is required unless --verify-manifest is specified")

    try:
        _assert_no_symlink_or_reparse_chain(args.repo_root, label="repo_root", allowed_root=root_real)
        repo_real = os.path.realpath(str(args.repo_root))
        if (
            (repo_real != root_real and not repo_real.startswith(root_pfx))
            or (
                os.path.normcase(repo_real) != root_nc
                and not os.path.normcase(repo_real).startswith(root_pfx_nc)
            )
        ):
            raise ValueError("repo_root escapes allowed_root")

        scanned = extract_repo_arcs(
            Path(repo_real),
            repo_name=args.repo_name,
            capacity=args.capacity,
            chunk_target=args.chunk_target,
            max_file_bytes=args.max_file_bytes,
            max_files=args.max_files,
            max_total_bytes=args.max_total_bytes,
        )
        info = scanned["info"]
        arcs = scanned["arcs"]
        report: dict[str, Any] = {
            "schema": "orrery-repo-topopack-report-v1",
            "repo_name": args.repo_name or os.path.basename(repo_real) or "repo",
            "repo_root": repo_real,
            "order_policy": args.order_policy,
            "unit_count": len(scanned["units"]),
            "arc_count": len(arcs),
            "import_count": len(scanned["imports"]),
            "info": info,
        }
        if args.emit_arcs:
            report["units"] = [
                {"id": idx, "path": u[0], "part": u[1], "tokens": scanned["sizes"][idx]}
                for idx, u in enumerate(scanned["units"])
            ]
            report["arcs"] = [
                {
                    "source": e.source,
                    "target": e.target,
                    "weight": float(e.weight),
                    "feature": _json_safe_feature(e.feature),
                }
                for e in arcs
            ]
        if args.evaluate_packing:
            rows = pack_repo(
                scanned["sizes"],
                arcs,
                capacity=args.capacity,
                reserve=int(info["reserved_per_window"]),
                passes=args.passes,
                radius=args.radius,
            )
            if args.order_policy == "cohesive_causal_v2":
                rows = cohesive_windows_v2(scanned, rows)
            elif args.order_policy == "language_aware":
                rows = language_aware_windows(scanned, rows)
            metrics = evaluate_packing(
                rows,
                scanned["sizes"],
                arcs,
                scanned["occurrences"],
                scanned["imports"],
                info,
                include_next_fit_baseline=bool(args.include_next_fit_baseline),
            )
            total_weight = math.fsum(e.weight for e in arcs)
            forward_ratio = round(metrics["forward_weight"] / total_weight, 6) if total_weight > 0 else 0.0
            cross_chunk_recall = (
                round(metrics["causal_references"] / metrics["references"], 6)
                if metrics["references"] > 0
                else 0.0
            )
            metrics["total_arc_weight"] = total_weight
            metrics["forward_dep_ratio"] = forward_ratio
            metrics["cross_chunk_arc_recall"] = cross_chunk_recall
            report["packing"] = metrics
            if "next_fit_baseline" in metrics:
                report["next_fit_baseline"] = metrics["next_fit_baseline"]
            summary = summarize_repo_topopack_run(
                report,
                order_policy=args.order_policy,
                rows=rows,
                units=scanned["units"],
                next_fit_baseline=metrics.get("next_fit_baseline"),
            )
            report["summary"] = summary
            report["cohesive_ts_windows"] = summary["cohesive_ts_windows"]
            report["causal_default_windows"] = summary["causal_default_windows"]

        if args.report_json is not None:
            reparse_flag = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x0400)
            _assert_no_symlink_or_reparse_chain(args.report_json, label="report_json", allowed_root=root_real)
            out_real = os.path.realpath(str(args.report_json))
            if (
                (out_real != root_real and not out_real.startswith(root_pfx))
                or not os.path.normcase(out_real).startswith(root_pfx_nc)
            ):
                raise ValueError("report_json escapes allowed_root")
            out_parent_real = os.path.realpath(os.path.dirname(out_real))
            out_parent_nc = os.path.normcase(out_parent_real)
            if (out_parent_real != root_real and not out_parent_real.startswith(root_pfx)) or (
                out_parent_nc != root_nc and not out_parent_nc.startswith(root_pfx_nc)
            ):
                raise ValueError("report_json parent escapes allowed_root")
            os.makedirs(out_parent_real, exist_ok=True)
            tmp_real: str | None = None
            tmp_confined = False
            tfd = -1
            try:
                tfd, tmp_path = tempfile.mkstemp(prefix=".topopack_", suffix=".tmp", dir=out_parent_real)
                st_tfd = os.fstat(tfd)
                if not stat.S_ISREG(st_tfd.st_mode):
                    raise ValueError("Temp report file is not a regular file")
                tmp_real = os.path.realpath(tmp_path)
                if not tmp_real.startswith(root_pfx) or not os.path.normcase(tmp_real).startswith(root_pfx_nc):
                    raise ValueError("Temp report path escapes allowed_root")
                tmp_confined = True
                with os.fdopen(tfd, "w", encoding="utf-8", newline="\n") as tfh:
                    tfd = -1
                    tfh.write(json.dumps(report, indent=2, sort_keys=True) + "\n")
                    tfh.flush()
                    os.fsync(tfh.fileno())
                st_tmp = os.lstat(tmp_real)
                if (
                    not stat.S_ISREG(st_tmp.st_mode)
                    or stat.S_ISLNK(st_tmp.st_mode)
                    or (int(getattr(st_tmp, "st_file_attributes", 0) or 0) & reparse_flag)
                ):
                    raise ValueError("Temp report file is not a regular file")
                if os.path.lexists(out_real):
                    st_dst = os.lstat(out_real)
                    if (
                        not stat.S_ISREG(st_dst.st_mode)
                        or stat.S_ISLNK(st_dst.st_mode)
                        or (int(getattr(st_dst, "st_file_attributes", 0) or 0) & reparse_flag)
                    ):
                        raise ValueError("Refusing non-regular or symlink/reparse report_json")
                os.replace(tmp_real, out_real)
                tmp_confined = False
            finally:
                if tfd >= 0:
                    os.close(tfd)
                if tmp_confined and tmp_real is not None and os.path.lexists(tmp_real):
                    try:
                        st_clean = os.lstat(tmp_real)
                        if (
                            stat.S_ISREG(st_clean.st_mode)
                            and not stat.S_ISLNK(st_clean.st_mode)
                            and not (int(getattr(st_clean, "st_file_attributes", 0) or 0) & reparse_flag)
                        ):
                            os.unlink(tmp_real)
                    except OSError:
                        pass
    except OSError as exc:
        raise ValueError(f"{os.path.basename(str(args.repo_root))}: {exc.strerror or type(exc).__name__}") from None
    except ValueError as exc:
        raise ValueError(_sanitize_cli_error(str(exc))) from None

    if args.summary_format == "text":
        sum_obj = report.get("summary") or summarize_repo_topopack_run(report, order_policy=args.order_policy)
        print(format_repo_topopack_summary_text(sum_obj), end="")
    else:
        print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
