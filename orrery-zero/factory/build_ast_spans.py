"""Build the per-token AST-span sidecar (``train_NNN.astb``) next to a frozen pretraining shard set (plan C2-4).

One ``uint8`` per token of each train shard, consumed by ``PinnedShardLoader(fim_mode="ast")`` (plan C2-5):

    bits 0-2  kind (1..7) of the span that STARTS at this token       (0 = none)
    bits 3-5  kind (1..7) of the span that ENDS at this token (inclusive)
    bit  6    first code token of the document
    bit  7    token of a document that parsed (header, ``<|file_sep|>`` and ``<eos>`` are never set)

Documents are ``<|file_sep|>{path}\\n{code}<eos>`` (``build_multilang_shards``). Spans come from a per-language
*provider* that maps the code bytes to ``(kind, byte_start, byte_end)`` triples; this module ships one provider,
``python`` (stdlib ``ast``, which parses and never executes). A language without a provider, a document that fails to
parse, one with a special token or invalid UTF-8 inside it, and one without a header newline are left unmarked
(all zero), and the coverage per language is written to ``ast_spans.json``. tree-sitter providers belong to the
corpus-gates lane (``import_external.parsing``) and plug in through ``PROVIDERS`` / ``EXTENSIONS``.

Span boundaries are token aligned: the first token of a span may begin with whitespace that precedes the node, and the
last token may end with whitespace after it, but a token that straddles the header newline, or that contains any
non-whitespace byte outside the node, rejects the span. Spans are accepted outermost first and each claims its start
and end token, so the accepted spans are properly nested with distinct start tokens and distinct end tokens, which makes
the loader's stack matching exact. Selection of which span to cut is uniform with a length cap in the loader (``fim_ast_max_span`` tokens, default
512; spans longer than the cap are never the middle, so a class body of nearly the whole file is not chosen); nothing
is ported from gonglinyuan/ast_fim (licence not checked). The loader reads the report through
``orrery.data_pipeline.sidecar_specs_from_ast_report`` (it checks each ``.astb`` against the pinned sha256 and the
shard it was built from).

The tokenizer must be ByteLevel (``tokenizer.json`` pre-tokenizer and decoder contain a ``ByteLevel`` entry); token
bytes come from the vocab through the GPT-2 byte<->unicode table, so no ``transformers`` import is needed.

CLI (never run on real shards by the lane that wrote it)::

    python build_ast_spans.py --shard-dir <frozen shard dir> --out-dir <new dir> [--tokenizer-dir <dir>]

The shard dir is only read. The output dir must be new or empty. Thread affinity: single threaded, no shared state.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import sys
import warnings
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent.parent
for _p in (str(REPO_ROOT), str(HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

SCHEMA = "orrery-ast-spans-v1"
BIT_CODE_START = 0x40
BIT_PARSED = 0x80
_WS = frozenset(b" \t\r\n\x0b\x0c")

Span = tuple[int, int, int]  # (kind 1..7, byte_start, byte_end_exclusive) relative to the code bytes
Provider = Callable[[bytes], "list[Span] | None"]

KIND_FUNCTION, KIND_CLASS, KIND_BLOCK, KIND_CALL, KIND_STATEMENT, KIND_IMPORT = 1, 2, 3, 4, 5, 6


def bytes_to_unicode() -> dict[int, str]:
    """The GPT-2 / ByteLevel byte -> printable unicode table."""
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(0xA1, 0xAC + 1)) + list(range(0xAE, 0xFF + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {b: chr(c) for b, c in zip(bs, cs)}


def _contains_bytelevel(node: Any) -> bool:
    if isinstance(node, dict):
        if node.get("type") == "ByteLevel":
            return True
        return any(_contains_bytelevel(v) for v in node.values())
    if isinstance(node, list):
        return any(_contains_bytelevel(v) for v in node)
    return False


class ByteTokenizer:
    """Token id -> bytes for a ByteLevel tokenizer.json; ``None`` for special / unmappable ids."""

    def __init__(self, tokenizer_json: dict[str, Any]) -> None:
        if not (_contains_bytelevel(tokenizer_json.get("pre_tokenizer")) and _contains_bytelevel(tokenizer_json.get("decoder"))):
            raise ValueError("build_ast_spans needs a ByteLevel tokenizer (ByteLevel pre_tokenizer and decoder); refusing")
        model = tokenizer_json.get("model") or {}
        vocab = model.get("vocab")
        if not isinstance(vocab, dict) or not vocab:
            raise ValueError("tokenizer.json has no model.vocab")
        inverse = {c: b for b, c in bytes_to_unicode().items()}
        size = max(int(i) for i in vocab.values()) + 1
        for added in tokenizer_json.get("added_tokens") or []:
            size = max(size, int(added["id"]) + 1)
        table: list[bytes | None] = [None] * size
        for tok, idx in vocab.items():
            try:
                table[int(idx)] = bytes(inverse[ch] for ch in tok)
            except KeyError:
                table[int(idx)] = None
        for added in tokenizer_json.get("added_tokens") or []:
            table[int(added["id"])] = None if added.get("special", True) else str(added["content"]).encode("utf-8")
        self.table = table
        self.vocab_size = size

    @classmethod
    def from_file(cls, path: str | Path) -> "ByteTokenizer":
        return cls(json.loads(Path(path).read_text(encoding="utf-8")))

    def bytes_of(self, tid: int) -> bytes | None:
        return self.table[tid] if 0 <= tid < self.vocab_size else None


# ---------------------------------------------------------------------------------------------------------------------
# Providers
# ---------------------------------------------------------------------------------------------------------------------
def _python_kind(node: ast.AST) -> int:
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
        return KIND_FUNCTION
    if isinstance(node, ast.ClassDef):
        return KIND_CLASS
    if isinstance(node, (ast.If, ast.For, ast.AsyncFor, ast.While, ast.With, ast.AsyncWith, ast.Try, ast.Match)):
        return KIND_BLOCK
    if isinstance(node, ast.Call):
        return KIND_CALL
    if isinstance(node, (ast.Assign, ast.AugAssign, ast.AnnAssign, ast.Return, ast.Expr, ast.Raise, ast.Assert)):
        return KIND_STATEMENT
    if isinstance(node, (ast.Import, ast.ImportFrom)):
        return KIND_IMPORT
    return 0


def python_spans(code: bytes) -> list[Span] | None:
    """Spans of a Python file via stdlib ``ast`` (parse only, never executed); ``None`` when it does not parse."""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            tree = ast.parse(code)
    except (SyntaxError, ValueError, RecursionError, MemoryError, UnicodeDecodeError):
        return None
    line_start = [0]
    for line in code.splitlines(keepends=True):
        line_start.append(line_start[-1] + len(line))
    spans: list[Span] = []
    for node in ast.walk(tree):
        kind = _python_kind(node)
        end_line = getattr(node, "end_lineno", None)
        if not kind or end_line is None or not hasattr(node, "lineno"):
            continue
        try:
            start = line_start[node.lineno - 1] + node.col_offset
            end = line_start[end_line - 1] + node.end_col_offset
        except (IndexError, TypeError):
            continue
        if 0 <= start < end <= len(code):
            spans.append((kind, start, end))
    return spans


PROVIDERS: dict[str, Provider] = {"python": python_spans}
EXTENSIONS: dict[str, str] = {".py": "python", ".pyi": "python"}


def language_of(path_bytes: bytes) -> str | None:
    name = path_bytes.decode("utf-8", errors="replace").lower()
    dot = name.rfind(".")
    return EXTENSIONS.get(name[dot:]) if dot >= 0 else None


# ---------------------------------------------------------------------------------------------------------------------
# Marking
# ---------------------------------------------------------------------------------------------------------------------
def mark_document(
    doc_tokens: np.ndarray,
    tk: ByteTokenizer,
    sep_id: int,
    eos_id: int,
    providers: dict[str, Provider] = PROVIDERS,
    stats: dict[str, Any] | None = None,
) -> np.ndarray:
    """Marks (uint8, one per token) for one ``[<file_sep>, path+code tokens..., <eos>]`` document.

    A document that is not framed that way, cannot be mapped to bytes, or does not parse returns all zeros.
    """
    n = int(doc_tokens.shape[0])
    marks = np.zeros(n, dtype=np.uint8)

    def done(reason: str, lang: str | None = None) -> np.ndarray:
        if stats is not None:
            key = lang or "(unknown)"
            row = stats.setdefault("languages", {}).setdefault(key, {"docs": 0, "parsed": 0, "spans": 0, "tokens": 0})
            row["docs"] += 1
            if reason == "ok":
                row["parsed"] += 1
            stats.setdefault("unparsed_reasons", {})
            if reason != "ok":
                stats["unparsed_reasons"][reason] = stats["unparsed_reasons"].get(reason, 0) + 1
        return marks

    if n < 3 or int(doc_tokens[0]) != sep_id or int(doc_tokens[-1]) != eos_id:
        return done("not_framed")
    body = doc_tokens[1:-1]
    parts: list[bytes] = []
    for t in body.tolist():
        b = tk.bytes_of(int(t))
        if b is None:
            return done("special_or_unmapped_token")
        parts.append(b)
    ends = np.cumsum([len(p) for p in parts], dtype=np.int64)
    starts = ends - np.array([len(p) for p in parts], dtype=np.int64)
    doc_bytes = b"".join(parts)
    nl = doc_bytes.find(b"\n")
    if nl < 0:
        return done("no_header_newline")
    lang = language_of(doc_bytes[:nl])
    provider = providers.get(lang) if lang else None
    if provider is None:
        return done("no_provider", lang)
    code_start = nl + 1
    spans = provider(doc_bytes[code_start:])
    if spans is None:
        return done("parse_failed", lang)

    first_code = int(np.searchsorted(starts, code_start, side="left"))  # first token starting inside the code
    if first_code >= len(parts):
        return done("empty_code", lang)
    marks[1 + first_code : n - 1] |= BIT_PARSED
    marks[1 + first_code] |= BIT_CODE_START
    start_taken: set[int] = set()
    end_taken: set[int] = set()
    n_spans = 0
    for kind, bs, be in sorted(spans, key=lambda s: (s[1], -s[2], s[0])):
        abs_s, abs_e = code_start + bs, code_start + be
        i = int(np.searchsorted(ends, abs_s, side="right"))  # first token ending after the span start
        j = int(np.searchsorted(starts, abs_e, side="left")) - 1  # last token starting before the span end
        if i >= len(parts) or j < i or i < first_code:
            continue
        if starts[i] < abs_s and not all(c in _WS for c in doc_bytes[starts[i] : abs_s]):
            continue
        if ends[j] > abs_e and not all(c in _WS for c in doc_bytes[abs_e : ends[j]]):
            continue
        if i in start_taken or j in end_taken:
            continue
        start_taken.add(i)
        end_taken.add(j)
        marks[1 + i] |= kind & 0x07
        marks[1 + j] |= (kind & 0x07) << 3
        n_spans += 1
    if stats is not None:
        done("ok", lang)
        row = stats["languages"][lang]
        row["spans"] += n_spans
        row["tokens"] += int(len(parts) - first_code)
    return marks


def mark_shard(
    tokens: np.ndarray,
    tk: ByteTokenizer,
    sep_id: int,
    eos_id: int,
    providers: dict[str, Provider] = PROVIDERS,
    stats: dict[str, Any] | None = None,
) -> np.ndarray:
    """Sidecar bytes for a whole shard; a trailing document without ``<eos>`` stays unmarked."""
    out = np.zeros(tokens.shape[0], dtype=np.uint8)
    eos_pos = np.flatnonzero(tokens == eos_id)
    begin = 0
    for e in eos_pos.tolist():
        out[begin : e + 1] = mark_document(tokens[begin : e + 1], tk, sep_id, eos_id, providers, stats)
        begin = e + 1
    if begin < tokens.shape[0] and stats is not None:
        stats.setdefault("unparsed_reasons", {})["trailing_partial_document"] = (
            stats.setdefault("unparsed_reasons", {}).get("trailing_partial_document", 0) + 1
        )
    return out


def _sha256(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def build(shard_dir: Path, out_dir: Path, tokenizer_dir: Path | None = None) -> dict[str, Any]:
    """Write ``<stem>.astb`` per train shard and ``ast_spans.json`` into the new ``out_dir``; return the report."""
    from orrery.data_pipeline import (  # local: keeps the module importable without torch for the pure helpers
        load_manifest,
        manifest_train_shards,
        resolve_manifest_tokenizer_dir,
        resolve_tokenizer_json,
    )

    manifest_path = Path(shard_dir) / "manifest.json"
    manifest = load_manifest(manifest_path)
    tok_dir = tokenizer_dir or resolve_manifest_tokenizer_dir(manifest.get("tokenizer_dir"), manifest_path)
    if tok_dir is None:
        raise ValueError("the manifest has no tokenizer_dir; pass --tokenizer-dir")
    tok_json = resolve_tokenizer_json(tok_dir)
    if manifest.get("tokenizer_json_sha256") and _sha256(tok_json) != manifest["tokenizer_json_sha256"]:
        raise ValueError("tokenizer.json does not match the manifest's tokenizer_json_sha256")
    tk = ByteTokenizer.from_file(tok_json)
    sep_id = manifest.get("file_sep_token_id")
    eos_id = manifest.get("eos_token_id")
    if not isinstance(sep_id, int) or not isinstance(eos_id, int):
        raise ValueError("the manifest needs integer file_sep_token_id and eos_token_id (special-token-id framing)")
    out_dir = Path(out_dir)
    if out_dir.exists() and any(out_dir.iterdir()):
        raise ValueError(f"{out_dir} is not empty; the sidecar output goes to a new directory")
    out_dir.mkdir(parents=True, exist_ok=True)

    stats: dict[str, Any] = {}
    shards: list[dict[str, Any]] = []
    for rec in manifest_train_shards(manifest):
        src = Path(shard_dir) / str(rec["filename"])
        tokens = np.fromfile(src, dtype="<u2")
        expected = rec.get("num_tokens")
        if expected is not None and int(expected) != int(tokens.shape[0]):
            raise ValueError(f"{src}: {tokens.shape[0]} tokens but the manifest says {expected}")
        marks = mark_shard(tokens, tk, sep_id, eos_id, PROVIDERS, stats)
        dst = out_dir / (Path(rec["filename"]).stem + ".astb")
        marks.tofile(dst)
        if dst.stat().st_size != tokens.shape[0]:
            raise ValueError(f"{dst}: sidecar length differs from its shard")
        shards.append({"filename": dst.name, "shard": rec["filename"], "num_bytes": int(marks.shape[0]),
                       "sha256": _sha256(dst), "shard_sha256": rec.get("sha256")})
    report = {
        "schema": SCHEMA,
        "manifest_sha256": _sha256(manifest_path),
        "tokenizer_json_sha256": _sha256(tok_json),
        "bit_layout": {"starts": "bits 0-2", "ends": "bits 3-5", "code_start": "bit 6", "parsed": "bit 7"},
        "grammar_versions": {"python": f"stdlib ast, CPython {sys.version.split()[0]}"},
        "languages": stats.get("languages", {}),
        "unparsed_reasons": stats.get("unparsed_reasons", {}),
        "sidecars": shards,
    }
    (out_dir / "ast_spans.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return report


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--shard-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--tokenizer-dir", type=Path, default=None)
    args = ap.parse_args(argv)
    report = build(args.shard_dir, args.out_dir, args.tokenizer_dir)
    print(json.dumps({"languages": report["languages"], "unparsed_reasons": report["unparsed_reasons"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
