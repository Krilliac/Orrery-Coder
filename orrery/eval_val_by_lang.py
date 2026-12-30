"""Validation bits per byte per language, for one or several checkpoints, on the trainer's own validation slice.

The trainer scores one packed validation set (``val.bin``, rows of ``--seq-len`` tokens) with
``orrery.train_lm.evaluate_val``: pure next-token cross-entropy on ``x[:, 1:]`` of every row, ``packed_doc_mask`` when
the model trains with the intra-document mask, bits per byte over the UTF-8 bytes of exactly those targets (special
tokens are 0 bytes, ``orrery.bpb`` byte table). This tool builds the same slice with the trainer's loaders
(``load_val_tokens`` / ``load_val_batches`` + ``regroup_val_batches``), runs the same forward (same autocast rule, same
``packed_doc_mask``, same softcap inside the model), but keeps the per-token cross-entropy so every scored target token
can be charged to the language of the document it belongs to. The overall figure is the sum over all scored tokens, so it
equals the trainer's ``val_bpb`` up to float summation order (``--verify-trainer`` runs both and reports the difference).

How a document gets a language (``method: "path-extension"``): the multi-language shards write every document as
``<|file_sep|>{path}\\n{code}<eos>`` (manifest ``document_format``). val.bin carries no per-document metadata and no
sidecar, but the ``{path}`` is in the token stream: the tool finds each document start token, decodes the tokens up to the
first newline, and maps the file name / extension to one of the corpus languages (``language_of_path``). A document whose
path has an unknown extension is ``other``. ``_unattributed`` is (a) the tokens before the first document start in the
slice (the slice begins mid-document) and (b) a document whose path header is not complete within ``MAX_PATH_TOKENS``
tokens (no newline found): it is never guessed. The coverage of the named languages is reported in the output, and the
tool refuses (exit 2) when no scored token maps to a named language.

    python -m orrery.eval_val_by_lang --checkpoint A --checkpoint B --val DATA_DIR_OR_val.bin \\
        --tokenizer-dir TOK --out result.json
    python -m orrery.eval_val_by_lang --average A B C --val ... --tokenizer-dir TOK --out result.json
    python -m orrery.eval_val_by_lang --composition-only --val ... --tokenizer-dir TOK     (no model is built)

Checkpoints are Hugging Face export directories (``OrreryForCausalLM.from_pretrained``), loaded in float32 and freed one
at a time. ``--average`` writes the uniform average (``orrery.average_checkpoints``) to a temporary directory, scores it
and deletes it (a failed deletion is reported loudly on stderr). CPU is the default; each model is moved to ``--device``.
The tool does not hide GPUs itself, so the CALLER sets ``CUDA_VISIBLE_DEVICES=-1`` for a CPU-only run.
``--verify-trainer`` exits 3 when the trainer's own ``evaluate_val`` disagrees beyond ``VERIFY_REL_TOL``.
"""
from __future__ import annotations

import argparse
import contextlib
import gc
import json
import math
import shutil
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any, Callable, Sequence

SCHEMA = "orrery-val-by-lang-v1"
UNATTRIBUTED = "_unattributed"
OTHER = "other"
UNNAMED = frozenset({UNATTRIBUTED, OTHER})
MAX_PATH_TOKENS = 96
VERIFY_REL_TOL = 1e-4

# Language of a document path. Copy of the entries of ``GITHUB_EXT_TO_LANG`` in
# orrery-zero/factory/fetch_multilang_corpus.py (codeparrot/github-code-clean ``lang_from_name``) that map to a corpus
# language: matched CASE-SENSITIVELY by suffix, so ``.C`` / ``.H`` are C++ and ``.c`` / ``.h`` are C. A test imports the
# upstream module and asserts this table equals it, so the two cannot drift apart.
_UPSTREAM_EXT: dict[str, str] = {
    ".bat": "batch", ".cmd": "batch", ".c": "c", ".h": "c", ".cs": "csharp", ".cpp": "cpp", ".hpp": "cpp", ".c++": "cpp",
    ".h++": "cpp", ".cc": "cpp", ".hh": "cpp", ".C": "cpp", ".H": "cpp", ".cmake": "cmake", ".css": "css",
    ".dockerfile": "dockerfile", ".go": "go", ".html": "html", ".java": "java", ".js": "javascript", ".lua": "lua",
    ".md": "markdown", ".markdown": "markdown", ".php": "php", ".php3": "php", ".php4": "php", ".php5": "php",
    ".phps": "php", ".phpt": "php", ".ps1": "powershell", ".psd1": "powershell", ".psm1": "powershell", ".py": "python",
    ".rb": "ruby", ".rs": "rust", ".sql": "sql", ".sh": "shell", ".bash": "shell", ".command": "shell", ".zsh": "shell",
    ".ts": "typescript", ".tsx": "typescript",
}
# Upstream also lists "Dockerfile" and "Makefile" as non-dotted suffixes (``prod.Dockerfile``, ``OMakefile``).
_UPSTREAM_SUFFIX: dict[str, str] = {"Dockerfile": "dockerfile", "Makefile": "makefile"}
# Beyond upstream (its list has no JSON, YAML or Kotlin; the corpus does): matched case-insensitively, after upstream.
# ``.cshtml`` and ``.gemspec`` are not in upstream's list and stay ``other``.
_EXTRA_EXT: dict[str, str] = {
    ".json": "json", ".yml": "yaml", ".yaml": "yaml", ".kt": "kotlin", ".kts": "kotlin", ".jsx": "javascript",
    ".mjs": "javascript", ".cjs": "javascript", ".htm": "html", ".cxx": "cpp", ".hxx": "cpp", ".mk": "makefile",
}
_NAME_TO_LANG: dict[str, str] = {
    "dockerfile": "dockerfile", "makefile": "makefile", "gnumakefile": "makefile", "cmakelists.txt": "cmake",
}


_LOWER_UPSTREAM: dict[str, str] = {}
for _k, _v in _UPSTREAM_EXT.items():
    _LOWER_UPSTREAM.setdefault(_k.lower(), _v)  # ".C" lower-cases to ".c": the first (C) wins; exact ".C" is handled above


def language_of_path(path: str) -> str:
    """The corpus language of a document path: upstream's case-sensitive rules first, then a case-insensitive
    fallback (known file names, ``Dockerfile.*``, the extra extensions, upstream extensions in any case); ``other``
    when nothing matches."""
    path = path.strip().replace("\\", "/")
    for ext, lang in _UPSTREAM_EXT.items():
        if path.endswith(ext):
            return lang
    for suffix, lang in _UPSTREAM_SUFFIX.items():
        if path.endswith(suffix):
            return lang
    name = PurePosixPath(path).name.lower()
    if not name:
        return OTHER
    if name in _NAME_TO_LANG:
        return _NAME_TO_LANG[name]
    if name.startswith("dockerfile."):
        return "dockerfile"
    dot = name.rfind(".")
    if dot >= 0:
        ext = name[dot:]
        return _EXTRA_EXT.get(ext) or _LOWER_UPSTREAM.get(ext, OTHER)
    return OTHER


def document_ids(flat: Any, doc_start_id: int) -> Any:
    """Per position: index of the document it belongs to (0-based, in order of appearance); -1 before the first start."""
    import torch

    return torch.cumsum((flat == doc_start_id).to(torch.int64), dim=0) - 1


def document_headers(flat: Any, doc_start_id: int, decode: Callable[[list[int]], str]) -> list[str | None]:
    """The path header of every document that starts in ``flat`` (None when no complete header is in the window)."""
    starts = (flat == doc_start_id).nonzero().flatten().tolist()
    n = int(flat.numel())
    out: list[str | None] = []
    for s in starts:
        seg = flat[s + 1 : min(n, s + 1 + MAX_PATH_TOKENS)].tolist()
        if doc_start_id in seg:
            seg = seg[: seg.index(doc_start_id)]
        text = decode(seg)
        out.append(text.split("\n", 1)[0] if "\n" in text else None)  # no complete header: do not guess
    return out


def document_languages(flat: Any, doc_start_id: int, decode: Callable[[list[int]], str]) -> list[str]:
    """Language of every document that starts in ``flat``, from the path that follows its start token."""
    return [UNATTRIBUTED if h is None else language_of_path(h) for h in document_headers(flat, doc_start_id, decode)]


def preflight_language_coverage(
    token_segments: Sequence[Any],
    doc_start_id: int,
    decode: Callable[[list[int]], str],
    *,
    max_documents: int = 100_000,
    max_tokens: int = 2_000_000,
) -> dict[str, Any]:
    """Aggregate language coverage preflight using ``document_languages`` with boundary carry-over.

    Never emits decoded file paths or document contents. Headers split across segment boundaries
    are buffered (at most ``MAX_PATH_TOKENS + 1`` tokens) and classified once when complete.
    """
    import torch

    if isinstance(max_documents, bool) or not isinstance(max_documents, int) or max_documents < 1:
        raise ValueError(f"max_documents must be a positive int, got {max_documents!r}")
    if isinstance(max_tokens, bool) or not isinstance(max_tokens, int) or max_tokens < 1:
        raise ValueError(f"max_tokens must be a positive int, got {max_tokens!r}")

    counts: dict[str, int] = {}
    carry: list[int] = []
    tokens_seen = 0
    docs_seen = 0
    truncated_tokens = False
    truncated_docs = False

    def _record_languages(langs: list[str]) -> bool:
        nonlocal docs_seen, truncated_docs
        for lang in langs:
            if docs_seen >= max_documents:
                truncated_docs = True
                return False
            counts[lang] = counts.get(lang, 0) + 1
            docs_seen += 1
        return True

    def _flush_carry(final: bool = False) -> bool:
        if not carry:
            return True
        if not final:
            return True
        buf_t = torch.tensor(carry, dtype=torch.int64)
        carry.clear()
        return _record_languages(document_languages(buf_t, doc_start_id, decode))

    from itertools import islice

    for seg in token_segments:
        if truncated_tokens or truncated_docs:
            break
        remaining_tok = max_tokens - tokens_seen
        take = remaining_tok + 1
        if isinstance(seg, torch.Tensor):
            flat = seg.detach().reshape(-1)
            raw_list = [int(x) for x in flat[:take].cpu().to(torch.int64).tolist()]
        elif hasattr(seg, "shape") and hasattr(seg, "__getitem__") and hasattr(seg, "tolist"):
            seq_obj = seg if len(seg.shape) <= 1 or not hasattr(seg, "reshape") else seg.reshape(-1)
            raw_list = [int(x) for x in seq_obj[:take].tolist()]
        else:
            raw_list = [int(x) for x in islice(seg, take)]
        if not raw_list:
            continue
        if len(raw_list) > remaining_tok:
            raw_list = raw_list[:remaining_tok]
            truncated_tokens = True
        tokens_seen += len(raw_list)

        combined = carry + raw_list
        carry.clear()
        start_positions = [i for i, tok in enumerate(combined) if tok == doc_start_id]
        if not start_positions:
            continue
        # If the final document header might still be incomplete at this segment boundary,
        # carry it forward so it is classified once when the next segment arrives.
        last_start = start_positions[-1]
        tail_after_last = combined[last_start + 1 :]
        if (
            not truncated_tokens
            and len(tail_after_last) < MAX_PATH_TOKENS
            and "\n" not in decode(tail_after_last)
        ):
            complete_part = combined[:last_start]
            carry.extend(combined[last_start : last_start + 1 + MAX_PATH_TOKENS])
        else:
            complete_part = combined
        if complete_part:
            if not _record_languages(document_languages(torch.tensor(complete_part, dtype=torch.int64), doc_start_id, decode)):
                carry.clear()
                break

    if not truncated_docs and carry:
        _flush_carry(final=True)

    unattributed = counts.get(UNATTRIBUTED, 0)
    other = counts.get(OTHER, 0)
    named = docs_seen - unattributed - other
    return {
        "schema": "orrery-lang-coverage-preflight-v1",
        "doc_start_id": int(doc_start_id),
        "tokens_scanned": tokens_seen,
        "documents_scanned": docs_seen,
        "named_language_docs": named,
        "other_docs": other,
        "unattributed_docs": unattributed,
        "language_counts": {k: counts[k] for k in sorted(counts)},
        "truncated_tokens": truncated_tokens,
        "truncated_documents": truncated_docs,
        "max_tokens": max_tokens,
        "max_documents": max_documents,
    }


# ----------------------------------------------------------------------------- families
@dataclass(frozen=True)
class FamilyParams:
    """Thresholds of the document families and of the ``clean`` figure (all on the document's scored target tokens)."""

    hex_threshold: float = 0.30      # hex_blob: MORE than this fraction of the tokens is the backslash-x token
    digit_threshold: float = 0.10    # data_table/numeric: MORE than this fraction of the tokens contain a digit ...
    distinct_ratio: float = 0.05     # ... and FEWER than this many distinct tokens per token (a repeated row layout) ...
    table_min_tokens: int = 1000     # ... in a document of at least this many tokens (the ratio is noise below that)
    giant_tokens: int = 32768        # giant: MORE scored tokens than this


# The one table that defines the families. Order matters: the first rule that matches wins, ``normal`` is the rest.
# Each rule gets (tokens, hex_fraction, digit_fraction, distinct_ratio, params).
FAMILY_RULES: tuple[tuple[str, Callable[[int, float, float, float, FamilyParams], bool]], ...] = (
    ("hex_blob", lambda t, hx, dg, dr, p: hx > p.hex_threshold),
    ("data_table/numeric", lambda t, hx, dg, dr, p: t >= p.table_min_tokens and dg > p.digit_threshold and dr < p.distinct_ratio),
    ("giant(>32k tokens)", lambda t, hx, dg, dr, p: t > p.giant_tokens),
)
FAMILY_DEFAULT = "normal"
FAMILY_NAMES = tuple(n for n, _ in FAMILY_RULES) + (FAMILY_DEFAULT,)
HEX_TOKEN = "\\x"


def classify_family(tokens: int, hex_fraction: float, digit_fraction: float, distinct_ratio: float, params: FamilyParams) -> str:
    for name, rule in FAMILY_RULES:
        if rule(tokens, hex_fraction, digit_fraction, distinct_ratio, params):
            return name
    return FAMILY_DEFAULT


def digit_token_table(tokenizer: Any, size: int) -> Any:
    """``bool[size]``: byte-level BPE tokens whose text contains a digit."""
    import torch

    from orrery.bpb import _bytes_to_unicode

    u2b = {ch: b for b, ch in _bytes_to_unicode().items()}
    table = torch.zeros(size, dtype=torch.bool)
    for tok_str, tid in tokenizer.get_vocab().items():
        if tid < size and all(ch in u2b for ch in tok_str) and any(chr(u2b[ch]).isdigit() for ch in tok_str):
            table[tid] = True
    return table


@dataclass
class Attribution:
    """Model independent bookkeeping of one validation slice: which language owns every scored target token."""

    batches: list[Any]
    languages: list[str]                    # sorted names present among scored targets
    batch_lang: list[Any]                   # per batch: int64 [rows, width-1] index into ``languages``
    tokens: dict[str, int] = field(default_factory=dict)
    bytes: dict[str, int] = field(default_factory=dict)
    docs: dict[str, int] = field(default_factory=dict)
    doc_start_id: int = -1
    doc_langs: list[str] = field(default_factory=list)
    # Per document slot (slot 0 = tokens before the first document start, slot k = k-th document of the slice):
    batch_doc: list[Any] = field(default_factory=list)       # per batch: int64 [rows, width-1] slot of every target
    doc_paths: list[str | None] = field(default_factory=list)
    doc_lang: list[str] = field(default_factory=list)
    doc_tokens: list[int] = field(default_factory=list)      # scored target tokens
    doc_bytes: list[int] = field(default_factory=list)
    doc_hex: list[int] = field(default_factory=list)         # scored targets equal to the backslash-x token
    doc_digit: list[int] = field(default_factory=list)       # scored targets whose token contains a digit
    doc_distinct: list[int] = field(default_factory=list)    # distinct target tokens
    doc_family: list[str] = field(default_factory=list)
    params: FamilyParams = field(default_factory=FamilyParams)
    hex_token_id: int | None = None
    max_doc_tokens: int = 2048
    batch_capped_mask: list[Any] = field(default_factory=list)  # per batch: bool [rows, width-1] within per-doc cap
    doc_capped_tokens: list[int] = field(default_factory=list)
    doc_capped_bytes: list[int] = field(default_factory=list)

    def doc_hex_fraction(self, slot: int) -> float:
        return self.doc_hex[slot] / self.doc_tokens[slot] if self.doc_tokens[slot] else 0.0

    def excluded_slots(self) -> list[int]:
        """Slots the ``clean`` figure leaves out: documents with more than ``hex_threshold`` of backslash-x tokens."""
        return [k for k in range(len(self.doc_tokens)) if self.doc_tokens[k] and self.doc_hex_fraction(k) > self.params.hex_threshold]

    def capped_excluded_slots(self) -> list[int]:
        """Slots ``overall_capped_clean`` leaves out: ``hex_blob`` and ``data_table/numeric``."""
        return [
            k
            for k in range(len(self.doc_tokens))
            if self.doc_tokens[k] and (self.doc_family[k] in ("hex_blob", "data_table/numeric") or self.doc_hex_fraction(k) > self.params.hex_threshold)
        ]

    def describe_doc(self, slot: int) -> dict[str, Any]:
        return {
            "index": slot - 1, "path": self.doc_paths[slot], "language": self.doc_lang[slot],
            "family": self.doc_family[slot], "tokens": self.doc_tokens[slot], "bytes": self.doc_bytes[slot],
            "hex_fraction": self.doc_hex_fraction(slot),
        }

    @property
    def total_tokens(self) -> int:
        return sum(self.tokens.values())

    @property
    def total_bytes(self) -> int:
        return sum(self.bytes.values())

    def coverage(self) -> dict[str, Any]:
        named_t = sum(v for k, v in self.tokens.items() if k not in UNNAMED)
        named_d = sum(v for k, v in self.docs.items() if k not in UNNAMED)
        tot_t, tot_d = self.total_tokens, sum(self.docs.values())
        return {
            "method": "path-extension",
            "doc_start_id": self.doc_start_id,
            "documents_starting_in_slice": len(self.doc_langs),
            "named_language_token_fraction": (named_t / tot_t) if tot_t else 0.0,
            "named_language_doc_fraction": (named_d / tot_d) if tot_d else 0.0,
            "other_tokens": self.tokens.get(OTHER, 0),
            "unattributed_tokens": self.tokens.get(UNATTRIBUTED, 0),
            "other_docs": self.docs.get(OTHER, 0),
            "unattributed_docs": self.docs.get(UNATTRIBUTED, 0),
        }


def build_attribution(
    batches: Sequence[Any], byte_table: Any, doc_start_id: int, decode: Callable[[list[int]], str],
    *, hex_token_id: int | None = None, digit_table: Any = None, params: FamilyParams | None = None,
    max_doc_tokens: int = 2048,
) -> Attribution:
    """Charge every scored target (``x[:, 1:]`` of each row, the trainer's scored set) to a language and count bytes."""
    import torch

    if not batches:
        raise ValueError("no validation batches")
    flat = torch.cat([b.reshape(-1) for b in batches]).cpu().long()
    docs = document_ids(flat, doc_start_id)
    headers = document_headers(flat, doc_start_id, decode)
    doc_langs = [UNATTRIBUTED if h is None else language_of_path(h) for h in headers]
    params = params or FamilyParams()
    slots = len(doc_langs) + 1
    slot_tokens = torch.zeros(slots, dtype=torch.int64)
    slot_bytes = torch.zeros(slots, dtype=torch.int64)
    slot_capped_tokens = torch.zeros(slots, dtype=torch.int64)
    slot_capped_bytes = torch.zeros(slots, dtype=torch.int64)
    slot_seen_so_far = [0] * slots
    cap_limit = max(1, int(max_doc_tokens)) if max_doc_tokens is not None and int(max_doc_tokens) > 0 else 0
    batch_capped_mask: list[Any] = []
    slot_hex = torch.zeros(slots, dtype=torch.int64)
    slot_num = torch.zeros(slots, dtype=torch.int64)
    distinct: set[int] = set()  # unique (slot, token id) among scored targets
    batch_doc: list[Any] = []
    names = sorted(set(doc_langs) | {UNATTRIBUTED})
    lut = torch.tensor([names.index(UNATTRIBUTED)] + [names.index(n) for n in doc_langs], dtype=torch.int64)
    lang_flat = lut[docs + 1]  # doc -1 (before the first start) -> index 0 -> UNATTRIBUTED
    batch_lang: list[Any] = []
    used = torch.zeros(len(names), dtype=torch.bool)
    tokens = torch.zeros(len(names), dtype=torch.int64)
    nbytes = torch.zeros(len(names), dtype=torch.int64)
    pairs: set[int] = set()  # unique (language index, document id) among scored targets
    stride = len(doc_langs) + 2
    off = 0
    for b in batches:
        rows, width = int(b.shape[0]), int(b.shape[-1])
        n = rows * width
        lang_b = lang_flat[off : off + n].view(rows, width)[:, 1:].contiguous()
        doc_b = docs[off : off + n].view(rows, width)[:, 1:]
        x = b.reshape(rows, width).cpu().long()
        by = byte_table[x[:, 1:]]
        if lang_b.numel():
            tokens += torch.bincount(lang_b.flatten(), minlength=len(names))
            nbytes.index_add_(0, lang_b.flatten(), by.flatten())
            slot_b = (doc_b + 1).flatten()
            tgt = x[:, 1:].flatten()
            slot_tokens += torch.bincount(slot_b, minlength=slots)
            slot_bytes.index_add_(0, slot_b, by.flatten())
            if cap_limit > 0:
                slot_list = slot_b.tolist()
                keep_flags: list[bool] = []
                for sk in slot_list:
                    c = slot_seen_so_far[sk]
                    if c < cap_limit:
                        slot_seen_so_far[sk] = c + 1
                        keep_flags.append(True)
                    else:
                        keep_flags.append(False)
                cap_m = torch.tensor(keep_flags, dtype=torch.bool).view_as(doc_b)
            else:
                cap_m = torch.ones_like(doc_b, dtype=torch.bool)
            cap_flat = cap_m.flatten()
            if bool(cap_flat.any()):
                slot_capped_tokens += torch.bincount(slot_b[cap_flat], minlength=slots)
                slot_capped_bytes.index_add_(0, slot_b[cap_flat], by.flatten()[cap_flat])
            if hex_token_id is not None:
                slot_hex += torch.bincount(slot_b[tgt == hex_token_id], minlength=slots)
            if digit_table is not None:
                slot_num += torch.bincount(slot_b[digit_table[tgt]], minlength=slots)
            distinct.update(torch.unique(slot_b * int(byte_table.numel()) + tgt).tolist())
            pairs.update(torch.unique(lang_b.flatten() * stride + doc_b.flatten() + 1).tolist())
        else:
            cap_m = torch.zeros_like(doc_b, dtype=torch.bool)
        batch_lang.append(lang_b)
        batch_doc.append((doc_b + 1).contiguous())
        batch_capped_mask.append(cap_m.contiguous())
        off += n
    doc_count = torch.zeros(len(names), dtype=torch.int64)
    for v in pairs:
        doc_count[v // stride] += 1
    langs_present = [i for i in range(len(names)) if int(tokens[i]) > 0]
    remap = torch.full((len(names),), -1, dtype=torch.int64)
    for new, old in enumerate(langs_present):
        remap[old] = new
    batch_lang = [remap[t] if t.numel() else t for t in batch_lang]
    present_names = [names[i] for i in langs_present]
    d_tokens, d_hex, d_num = slot_tokens.tolist(), slot_hex.tolist(), slot_num.tolist()
    d_distinct = [0] * slots
    for v in distinct:
        d_distinct[v // int(byte_table.numel())] += 1
    d_family = [
        classify_family(d_tokens[k], d_hex[k] / d_tokens[k], d_num[k] / d_tokens[k], d_distinct[k] / d_tokens[k], params)
        if d_tokens[k] else FAMILY_DEFAULT
        for k in range(slots)
    ]
    return Attribution(
        batch_doc=batch_doc, doc_paths=[None] + headers, doc_lang=[UNATTRIBUTED] + doc_langs, doc_tokens=d_tokens,
        doc_bytes=slot_bytes.tolist(), doc_hex=d_hex, doc_digit=d_num, doc_distinct=d_distinct, doc_family=d_family, params=params,
        hex_token_id=hex_token_id,
        max_doc_tokens=cap_limit,
        batch_capped_mask=batch_capped_mask,
        doc_capped_tokens=slot_capped_tokens.tolist(),
        doc_capped_bytes=slot_capped_bytes.tolist(),
        batches=list(batches),
        languages=present_names,
        batch_lang=batch_lang,
        tokens={names[i]: int(tokens[i]) for i in langs_present},
        bytes={names[i]: int(nbytes[i]) for i in langs_present},
        docs={names[i]: int(doc_count[i]) for i in langs_present},
        doc_start_id=int(doc_start_id),
        doc_langs=doc_langs,
    )


def _bpb(nll: float, n_bytes: int) -> float | None:
    from orrery.bpb import bpb

    return bpb(nll, n_bytes) if n_bytes > 0 else None


@dataclass
class ModelScore:
    nll: dict[str, float]
    packed_doc_mask: bool
    doc_nll: list[float] = field(default_factory=list)  # per document slot, see Attribution
    doc_capped_nll: list[float] = field(default_factory=list)  # per document slot capped at attr.max_doc_tokens


def score_model(model: Any, attr: Attribution, device: Any) -> ModelScore:
    """Per language summed next-token NLL (nats) of ``model`` over ``attr.batches``; forward as ``evaluate_val``."""
    import torch
    import torch.nn.functional as F

    from orrery.train_lm import training_autocast, unwrap_model

    was_training = model.training
    model.eval()
    raw = unwrap_model(model)
    doc_mask = bool(getattr(getattr(raw, "config", None), "intra_doc_mask", False))
    doc_kw: dict[str, Any] = {"packed_doc_mask": True} if doc_mask else {}
    use_cpu_bf16 = device.type == "cpu" and any(p.dtype == torch.bfloat16 for p in raw.parameters())
    nll_t = torch.zeros(len(attr.languages), dtype=torch.float64)
    doc_nll_t = torch.zeros(len(attr.doc_tokens), dtype=torch.float64)
    doc_capped_nll_t = torch.zeros(len(attr.doc_tokens), dtype=torch.float64)
    cap_masks = attr.batch_capped_mask if len(attr.batch_capped_mask) == len(attr.batches) else [None] * len(attr.batches)
    try:
        with torch.no_grad():
            for x, lang_b, doc_b, cap_m in zip(attr.batches, attr.batch_lang, attr.batch_doc, cap_masks):
                if lang_b.numel() == 0:
                    continue
                xb = x.to(device, non_blocking=(device.type == "cuda"))
                with training_autocast(device, cpu_bf16=use_cpu_bf16):
                    out = model(input_ids=xb, **doc_kw)
                logits = out.logits
                if logits is None:
                    raise RuntimeError("the model returned no logits; per-token scoring needs them")
                per_tok = F.cross_entropy(
                    logits[:, :-1, :].float().reshape(-1, logits.size(-1)),
                    xb[:, 1:].reshape(-1),
                    reduction="none",
                )
                per_tok_cpu = per_tok.detach().cpu().double()
                flat_doc = doc_b.flatten()
                nll_t.index_add_(0, lang_b.flatten(), per_tok_cpu)
                doc_nll_t.index_add_(0, flat_doc, per_tok_cpu)
                if cap_m is not None:
                    cm = cap_m.flatten()
                    if bool(cm.any()):
                        doc_capped_nll_t.index_add_(0, flat_doc[cm], per_tok_cpu[cm])
                else:
                    doc_capped_nll_t.index_add_(0, flat_doc, per_tok_cpu)
                del out, logits, per_tok
    finally:
        if was_training:
            model.train()
    return ModelScore(
        nll={lang: float(nll_t[i]) for i, lang in enumerate(attr.languages)}, packed_doc_mask=doc_mask,
        doc_nll=doc_nll_t.tolist(),
        doc_capped_nll=doc_capped_nll_t.tolist(),
    )


def _block(nll: float, tokens: int, nbytes: int, docs: int) -> dict[str, Any]:
    return {"bpb": _bpb(nll, nbytes), "nll_nats": nll, "tokens": tokens, "bytes": nbytes, "docs": docs}


def result_for(
    label: str, source: dict[str, Any], attr: Attribution, score: ModelScore, *, top_docs: int = 10
) -> dict[str, Any]:
    """The per checkpoint JSON block: overall and per language bpb, tokens, bytes and document counts."""
    slots = range(len(attr.doc_tokens))
    excluded = set(attr.excluded_slots())
    per_language: dict[str, Any] = {}
    for lang in attr.languages:
        n = score.nll[lang]
        ks = [k for k in slots if attr.doc_lang[k] == lang and attr.doc_tokens[k] > 0]
        kept = [k for k in ks if k not in excluded]
        big = max(ks, key=lambda k: (attr.doc_tokens[k], -k))  # the largest document of this language
        per_language[lang] = {
            "bpb": _bpb(n, attr.bytes[lang]),
            "nll_nats": n,
            "tokens": attr.tokens[lang],
            "bytes": attr.bytes[lang],
            "docs": attr.docs[lang],
            # The same language without the documents the clean filter drops (hex blobs).
            "clean": _block(math.fsum(score.doc_nll[k] for k in kept), sum(attr.doc_tokens[k] for k in kept),
                            sum(attr.doc_bytes[k] for k in kept), len(kept)),
            # How much of the language one document is: a swing in this language may be that one file.
            "largest_doc": {
                "path": attr.doc_paths[big], "index": big - 1, "tokens": attr.doc_tokens[big],
                "token_share": attr.doc_tokens[big] / attr.tokens[lang] if attr.tokens[lang] else None,
                "nll_share": score.doc_nll[big] / n if n > 0 else None,
            },
        }
    total_nll = math.fsum(score.nll.values())
    total_tokens = attr.total_tokens
    per_family: dict[str, Any] = {}
    for fam in FAMILY_NAMES:
        ks = [k for k in slots if attr.doc_family[k] == fam and attr.doc_tokens[k] > 0]
        if ks:
            per_family[fam] = _block(math.fsum(score.doc_nll[k] for k in ks), sum(attr.doc_tokens[k] for k in ks),
                                     sum(attr.doc_bytes[k] for k in ks), len(ks))
    kept = [k for k in slots if k not in excluded and attr.doc_tokens[k] > 0]
    clean = _block(math.fsum(score.doc_nll[k] for k in kept), sum(attr.doc_tokens[k] for k in kept),
                   sum(attr.doc_bytes[k] for k in kept), len(kept))
    clean["val_loss"] = (clean["nll_nats"] / clean["tokens"]) if clean["tokens"] else None
    clean["excluded_docs"] = len(excluded)

    # Capped-clean (excludes hex_blob + data_table/numeric and caps each doc at attr.max_doc_tokens)
    cap_excluded = set(attr.capped_excluded_slots())
    cap_toks = attr.doc_capped_tokens if len(attr.doc_capped_tokens) == len(attr.doc_tokens) else attr.doc_tokens
    cap_bytes = attr.doc_capped_bytes if len(attr.doc_capped_bytes) == len(attr.doc_tokens) else attr.doc_bytes
    cap_nll = score.doc_capped_nll if len(score.doc_capped_nll) == len(attr.doc_tokens) else score.doc_nll
    cap_kept = [k for k in slots if k not in cap_excluded and cap_toks[k] > 0]
    cap_total_toks = sum(cap_toks[k] for k in cap_kept)
    capped_clean = _block(
        math.fsum(cap_nll[k] for k in cap_kept),
        cap_total_toks,
        sum(cap_bytes[k] for k in cap_kept),
        len(cap_kept),
    )
    capped_clean["val_loss"] = (capped_clean["nll_nats"] / capped_clean["tokens"]) if capped_clean["tokens"] else None
    capped_clean["max_doc_tokens"] = attr.max_doc_tokens
    capped_clean["excluded_docs"] = len(cap_excluded)
    if cap_total_toks > 0:
        shares = [cap_toks[k] / cap_total_toks for k in cap_kept]
        capped_clean["max_doc_token_share"] = max(shares)
        hhi = math.fsum(p * p for p in shares)
        capped_clean["effective_docs_neff"] = (1.0 / hhi) if hhi > 0 else 0.0
    else:
        capped_clean["max_doc_token_share"] = None
        capped_clean["effective_docs_neff"] = 0.0

    # Equal-weight macro-average BPB across named languages (using capped-clean per-language scores)
    macro_lang_bpbs: dict[str, float] = {}
    for lang in attr.languages:
        if lang in UNNAMED:
            continue
        lks = [k for k in cap_kept if attr.doc_lang[k] == lang]
        lb = sum(cap_bytes[k] for k in lks)
        if lb > 0:
            val_b = _bpb(math.fsum(cap_nll[k] for k in lks), lb)
            if val_b is not None and math.isfinite(val_b):
                macro_lang_bpbs[lang] = val_b
    macro_clean = {
        "bpb": (math.fsum(macro_lang_bpbs.values()) / len(macro_lang_bpbs)) if macro_lang_bpbs else None,
        "languages_included": len(macro_lang_bpbs),
        "per_language_bpb": macro_lang_bpbs,
    }

    largest = sorted((k for k in slots if attr.doc_tokens[k] > 0), key=lambda k: (-attr.doc_tokens[k], k))[: max(0, top_docs)]
    largest_docs = [
        {**attr.describe_doc(k), "bpb": _bpb(score.doc_nll[k], attr.doc_bytes[k]), "nll_nats": score.doc_nll[k]} for k in largest
    ]
    return {
        "label": label,
        "source": source,
        "packed_doc_mask": score.packed_doc_mask,
        "overall": {
            "bpb": _bpb(total_nll, attr.total_bytes),
            "val_loss": (total_nll / total_tokens) if total_tokens else None,
            "nll_nats": total_nll,
            "tokens": total_tokens,
            "bytes": attr.total_bytes,
            "docs": sum(attr.docs.values()),
        },
        "overall_clean": clean,
        "overall_capped_clean": capped_clean,
        "overall_macro_clean": macro_clean,
        "per_language": per_language,
        "per_family": per_family,
        "largest_docs": largest_docs,
    }


_RANK_BY_FIELD = {
    "overall": "overall",
    "clean": "overall_clean",
    "capped_clean": "overall_capped_clean",
    "macro_clean": "overall_macro_clean",
}


def rank_labels(results: Sequence[dict[str, Any]], *, rank_by: str = "overall") -> list[str]:
    """Labels ordered best (lowest bpb under ``rank_by``) first; missing/non-finite sorts last; ties keep input order."""
    if rank_by not in _RANK_BY_FIELD:
        raise ValueError(f"rank_by must be one of {sorted(_RANK_BY_FIELD)}, got {rank_by!r}")
    field_name = _RANK_BY_FIELD[rank_by]

    def key(item: tuple[int, dict[str, Any]]) -> tuple[int, float, int]:
        i, r = item
        blk = r.get(field_name) or {}
        v = blk.get("bpb")
        ok = v is not None and math.isfinite(v)
        return (0 if ok else 1, float(v) if ok else 0.0, i)

    return [r["label"] for _, r in sorted(enumerate(results), key=key)]


def resolve_val_path(val: str | Path) -> Path:
    """``val`` is a val.bin, or a shard directory whose manifest.json names it (``shards.val.filename``)."""
    p = Path(val)
    if p.is_dir():
        manifest = p / "manifest.json"
        if not manifest.is_file():
            raise FileNotFoundError(f"{p} is a directory without manifest.json; pass the val .bin itself")
        info = json.loads(manifest.read_text(encoding="utf-8"))
        return p / info["shards"]["val"]["filename"]
    return p


def load_val_slice(
    val_bin: Path, *, seq_len: int, batch_size: int, eval_batch_size: int, val_tokens: int, max_batches: int | None
) -> list[Any]:
    """The trainer's validation rows: ``--val-batches`` (``max_batches``) or ``--val-tokens``, then ``--eval-batch-size``."""
    from orrery.data_pipeline import load_val_batches, load_val_tokens
    from orrery.train_lm import regroup_val_batches

    if max_batches is not None:
        batches = load_val_batches(val_bin, seq_len=seq_len, batch_size=batch_size, max_batches=max_batches)
    else:
        batches = load_val_tokens(val_bin, seq_len=seq_len, batch_size=batch_size, val_tokens=val_tokens)
    if eval_batch_size != batch_size:
        batches = regroup_val_batches(batches, eval_batch_size)
    return batches


def resolve_doc_start_id(tokenizer: Any, batches: Sequence[Any], explicit: int | None) -> int:
    """``explicit``, else the ``<|file_sep|>`` id when it occurs in the slice, else the tokenizer's ``<bos>`` id."""
    import torch

    if explicit is not None:
        return int(explicit)
    flat = torch.cat([b.reshape(-1) for b in batches])
    vocab = tokenizer.get_vocab()
    for name in ("<|file_sep|>", getattr(tokenizer, "bos_token", None)):
        if name is not None and name in vocab and bool((flat == int(vocab[name])).any()):
            return int(vocab[name])
    raise ValueError("no document start token (<|file_sep|> or <bos>) occurs in the validation slice; pass --doc-start-id")


def evaluate_checkpoints(
    entries: Sequence[tuple[str, dict[str, Any], Callable[[], Any]]],
    attr: Attribution,
    device: Any,
    *,
    verify_trainer: bool = False,
    byte_table: Any = None,
    top_docs: int = 10,
    progress: Callable[[str], None] = lambda s: None,
) -> list[dict[str, Any]]:
    """Score ``(label, source, loader)`` entries one at a time; each model is dropped before the next is loaded."""
    results: list[dict[str, Any]] = []
    for label, source, loader in entries:
        progress(f"loading {label}")
        # score_model moves only the batches, so the model must be on ``device`` (else --device cuda fails in forward).
        model = loader().to(device)
        try:
            score = score_model(model, attr, device)
            res = result_for(label, source, attr, score, top_docs=top_docs)
            if verify_trainer:
                from orrery.train_lm import evaluate_val

                tr = evaluate_val(model, attr.batches, device, with_raw=True, byte_table=byte_table)
                mine = res["overall"]["bpb"]
                res["trainer_check"] = {
                    "trainer_val_bpb": tr["val_bpb"],
                    "trainer_val_tokens": tr["val_tokens"],
                    "trainer_val_bytes": tr["val_bytes"],
                    "abs_diff": abs(mine - tr["val_bpb"]),
                    "rel_diff": abs(mine - tr["val_bpb"]) / max(abs(tr["val_bpb"]), 1e-12),
                    "tokens_match": tr["val_tokens"] == res["overall"]["tokens"],
                    "bytes_match": tr["val_bytes"] == res["overall"]["bytes"],
                }
            progress(f"{label}: overall bpb {res['overall']['bpb']}")
            results.append(res)
        finally:
            del model
            gc.collect()
    return results


def checkpoint_label(path: str) -> str:
    """Label of a checkpoint directory: its name, or the name of the folder above it when the leaf is the generic ``hf``
    (an export ``<name>/hf`` is called ``<name>``)."""
    p = Path(path)
    return (p.parent.name if p.name.lower() == "hf" and p.parent.name else p.name) or str(path)


def _unique_labels(names: Sequence[str]) -> list[str]:
    seen: dict[str, int] = {}
    out = []
    for n in names:
        k = seen.get(n, 0)
        seen[n] = k + 1
        out.append(n if k == 0 else f"{n}#{k + 1}")
    return out


def _load_hf(path: str) -> Any:
    import torch

    from orrery.modeling_orrery import OrreryForCausalLM

    return OrreryForCausalLM.from_pretrained(path, torch_dtype=torch.float32, local_files_only=True).eval()


@contextlib.contextmanager
def _averaged_dir(inputs: Sequence[str], *, mode: str = "uniform", allow_uniform_spacing: bool = False):
    from orrery.average_checkpoints import average_checkpoints

    tmp = tempfile.mkdtemp(prefix="orrery_val_avg_")
    try:
        averaged = Path(tmp) / "averaged"
        average_checkpoints(list(inputs), averaged, mode=mode, allow_uniform_spacing=allow_uniform_spacing)
        yield str(averaged)
    finally:
        _remove_tree(tmp)


def _file_sha256(path: Path) -> str:
    from orrery.average_checkpoints import sha256_file

    return sha256_file(Path(path))


def _weights_sha256(ckpt_dir: str) -> str | None:
    """sha256 of the checkpoint's ``model.safetensors`` (what the quality-baseline receipts pin), None when absent."""
    f = Path(ckpt_dir) / "model.safetensors"
    return _file_sha256(f) if f.is_file() else None


def _remove_tree(path: str) -> bool:
    """Delete ``path``; when that fails say so on stderr (the averaged weights are a full checkpoint copy)."""
    try:
        shutil.rmtree(path)
    except OSError as exc:
        print(f"WARNING: could not delete the temporary averaged checkpoint {path}: {exc}. "
              f"It holds a full copy of the weights; remove it by hand.", file=sys.stderr, flush=True)
    return not Path(path).exists()


def verify_failures(results: Sequence[dict[str, Any]], tol: float = VERIFY_REL_TOL) -> list[str]:
    """Labels whose ``--verify-trainer`` block disagrees with the trainer (token/byte counts or bpb beyond ``tol``)."""
    bad = []
    for r in results:
        chk = r.get("trainer_check")
        if chk is not None and not (chk["tokens_match"] and chk["bytes_match"] and chk["rel_diff"] <= tol):
            bad.append(str(r["label"]))
    return bad


def _family_composition(attr: Attribution) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for fam in FAMILY_NAMES:
        ks = [k for k in range(len(attr.doc_tokens)) if attr.doc_family[k] == fam and attr.doc_tokens[k] > 0]
        if ks:
            out[fam] = {"tokens": sum(attr.doc_tokens[k] for k in ks), "bytes": sum(attr.doc_bytes[k] for k in ks), "docs": len(ks)}
    return out


def _build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--checkpoint", action="append", default=[], help="HF export dir; repeat to compare several")
    ap.add_argument("--average", action="append", nargs="+", default=[], metavar="DIR",
                    help="evaluate the average of these checkpoint dirs (repeatable)")
    ap.add_argument("--average-mode", choices=("uniform", "wsm-linear", "wsm-1sqrt", "wsm-sqrt"), default="uniform",
                    help="averaging weight scheme for --average")
    ap.add_argument("--assume-uniform-spacing", action="store_true",
                    help="allow WSM averaging when milestone tokens are unavailable")
    ap.add_argument("--max-doc-tokens", type=int, default=2048,
                    help="per-document scored target cap for overall_capped_clean / overall_macro_clean (0 disables)")
    ap.add_argument("--rank-by", choices=tuple(_RANK_BY_FIELD), default="overall",
                    help="metric used to order ranking[] (overall, clean, capped_clean, macro_clean)")
    ap.add_argument("--val", required=True, help="val .bin, or the shard directory holding manifest.json")
    ap.add_argument("--tokenizer-dir", default=None, help="tokenizer dir (default: the first checkpoint dir)")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--max-batches", type=int, default=None, help="trainer --val-batches: first N batches of --batch-size rows")
    ap.add_argument("--val-tokens", type=int, default=2000896, help="trainer --val-tokens (used without --max-batches)")
    ap.add_argument("--seq-len", type=int, default=2048)
    ap.add_argument("--batch-size", type=int, default=1, help="the trainer's --batch-size (decides --max-batches rows)")
    ap.add_argument("--eval-batch-size", type=int, default=1, help="rows per forward (the trainer launch used 4; the result does not depend on it)")
    ap.add_argument("--doc-start-id", type=int, default=None)
    ap.add_argument("--hex-token", default=HEX_TOKEN, help="token string counted as a hex-escape token (backslash-x)")
    ap.add_argument("--hex-threshold", type=float, default=FamilyParams.hex_threshold,
                    help="documents with MORE than this fraction of hex-escape tokens are excluded from the clean figure")
    ap.add_argument("--digit-threshold", type=float, default=FamilyParams.digit_threshold)
    ap.add_argument("--distinct-ratio", type=float, default=FamilyParams.distinct_ratio)
    ap.add_argument("--giant-tokens", type=int, default=FamilyParams.giant_tokens)
    ap.add_argument("--top-docs", type=int, default=10, help="per checkpoint: bpb of the N largest documents")
    ap.add_argument("--verify-trainer", action="store_true", help="also run evaluate_val and record the difference")
    ap.add_argument("--composition-only", action="store_true", help="no model: report the val set's language composition")
    ap.add_argument(
        "--preflight-language-coverage",
        action="store_true",
        help="no model: bounded aggregate language-coverage preflight via document_languages (no paths or bodies emitted)",
    )
    ap.add_argument("--preflight-max-docs", type=int, default=100_000, help="document cap for --preflight-language-coverage")
    ap.add_argument("--preflight-max-tokens", type=int, default=2_000_000, help="token cap for --preflight-language-coverage")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--allowed-root", default=None, help="Optional root confinement directory for --out")
    ap.add_argument("--out", default=None, help="write the JSON here (also printed to stdout when absent)")
    return ap


def main(argv: Sequence[str] | None = None) -> int:
    ns = _build_parser().parse_args(argv)
    if not ns.preflight_language_coverage and not ns.composition_only and not (ns.checkpoint or ns.average):
        print("give at least one --checkpoint / --average (or --composition-only / --preflight-language-coverage)", file=sys.stderr)
        return 2
    import torch

    torch.set_num_threads(max(1, ns.threads))
    device = torch.device(ns.device)
    from transformers import PreTrainedTokenizerFast

    from orrery.train_lm import build_val_byte_table

    tok_dir = ns.tokenizer_dir or (ns.checkpoint[0] if ns.checkpoint else (ns.average[0][0] if ns.average else None))
    if tok_dir is None:
        print("--composition-only needs --tokenizer-dir", file=sys.stderr)
        return 2
    tokenizer = PreTrainedTokenizerFast.from_pretrained(tok_dir, local_files_only=True)
    byte_table = build_val_byte_table(tokenizer)
    if byte_table is None:
        print("cannot build the byte-length table for this tokenizer", file=sys.stderr)
        return 2
    val_bin = resolve_val_path(ns.val)
    batches = load_val_slice(
        val_bin, seq_len=ns.seq_len, batch_size=ns.batch_size, eval_batch_size=ns.eval_batch_size,
        val_tokens=ns.val_tokens, max_batches=ns.max_batches,
    )
    max_id = max(int(b.max()) for b in batches)
    if int(byte_table.numel()) <= max_id:
        byte_table = torch.cat([byte_table, torch.zeros(max_id + 1 - int(byte_table.numel()), dtype=byte_table.dtype)])
    start_id = resolve_doc_start_id(tokenizer, batches, ns.doc_start_id)
    if ns.preflight_language_coverage:
        preflight = preflight_language_coverage(
            batches,
            start_id,
            lambda ids: tokenizer.decode(ids, skip_special_tokens=False),
            max_documents=ns.preflight_max_docs,
            max_tokens=ns.preflight_max_tokens,
        )
        text = json.dumps(preflight, indent=2, sort_keys=True) + "\n"
        if ns.out:
            import os as _os
            import stat as _stat

            out_abs = _os.path.abspath(str(ns.out))
            root_real = _os.path.realpath(str(ns.allowed_root) if ns.allowed_root else _os.path.dirname(out_abs))
            root_pfx = root_real if root_real.endswith(_os.sep) else (root_real + _os.sep)
            out_real = _os.path.realpath(out_abs)
            if not out_real.startswith(root_pfx) or not _os.path.normcase(out_real).startswith(_os.path.normcase(root_pfx)):
                raise ValueError(f"--out resolves outside allowed root {root_real}: {ns.out}")
            if _os.path.lexists(out_real):
                st_o = _os.lstat(out_real)
                if _stat.S_ISLNK(st_o.st_mode) or (int(getattr(st_o, "st_file_attributes", 0) or 0) & 0x0400):
                    raise ValueError(f"Refusing symlink/reparse --out path: {ns.out}")
            out_parent = _os.path.realpath(_os.path.dirname(out_real))
            if out_parent != root_real and not out_parent.startswith(root_pfx):
                raise ValueError(f"--out parent resolves outside allowed root {root_real}: {out_parent}")
            _os.makedirs(out_parent, exist_ok=True)
            tfd, tmp_p = tempfile.mkstemp(prefix=".eval_lang_", suffix=".tmp", dir=out_parent)
            try:
                with _os.fdopen(tfd, "w", encoding="utf-8") as tfh:
                    tfh.write(text)
                    tfh.flush()
                    _os.fsync(tfh.fileno())
                tmp_real = _os.path.realpath(tmp_p)
                if not tmp_real.startswith(root_pfx) or not _os.path.normcase(tmp_real).startswith(_os.path.normcase(root_pfx)):
                    raise ValueError(f"Temp output escapes {root_real}")
                _os.replace(tmp_real, out_real)
            finally:
                if _os.path.exists(tmp_p):
                    try:
                        _os.unlink(tmp_p)
                    except OSError:
                        pass
        else:
            print(text)
        return 0 if preflight["named_language_docs"] > 0 else 2
    vocab = tokenizer.get_vocab()
    hex_id = vocab.get(ns.hex_token)
    attr = build_attribution(
        batches, byte_table, start_id, lambda ids: tokenizer.decode(ids, skip_special_tokens=False),
        hex_token_id=None if hex_id is None else int(hex_id),
        digit_table=digit_token_table(tokenizer, int(byte_table.numel())),
        params=FamilyParams(hex_threshold=ns.hex_threshold, digit_threshold=ns.digit_threshold, distinct_ratio=ns.distinct_ratio, giant_tokens=ns.giant_tokens),
        max_doc_tokens=ns.max_doc_tokens,
    )
    cov = attr.coverage()
    if cov["named_language_token_fraction"] == 0.0:
        print("no scored token could be attributed to a named language (see attribution coverage); refusing", file=sys.stderr)
        return 2

    out: dict[str, Any] = {
        "schema": SCHEMA,
        "val": {
            "path": str(val_bin), "sha256": _file_sha256(val_bin), "seq_len": ns.seq_len, "val_tokens": ns.val_tokens, "max_batches": ns.max_batches,
            "batch_size": ns.batch_size, "eval_batch_size": ns.eval_batch_size, "batches": len(batches),
            "scored_tokens": attr.total_tokens, "scored_bytes": attr.total_bytes,
        },
        "attribution": cov,
        "composition": {
            lang: {"tokens": attr.tokens[lang], "bytes": attr.bytes[lang], "docs": attr.docs[lang]} for lang in attr.languages
        },
        "clean_filter": {
            "hex_token": ns.hex_token, "hex_token_id": attr.hex_token_id, "threshold": ns.hex_threshold,
            "rule": "documents with MORE than threshold of their scored tokens equal to the hex token are excluded",
            "excluded": [attr.describe_doc(k) for k in attr.excluded_slots()],
        },
        "family_rules": {"digit_threshold": ns.digit_threshold, "distinct_ratio": ns.distinct_ratio, "giant_tokens": ns.giant_tokens,
                         "order": list(FAMILY_NAMES)},
        "composition_family": _family_composition(attr),
        "checkpoints": [],
        "ranking": [],
    }
    if not ns.composition_only:
        specs: list[tuple[str, dict[str, Any], Callable[[], Any], list[str] | None]] = []
        labels = _unique_labels(
            [checkpoint_label(c) for c in ns.checkpoint] + [f"avg({'+'.join(checkpoint_label(a) for a in grp)})" for grp in ns.average]
        )
        for i, c in enumerate(ns.checkpoint):
            specs.append((labels[i], {"checkpoint": c, "weights_sha256": _weights_sha256(c)}, (lambda c=c: _load_hf(c)), None))
        for j, grp in enumerate(ns.average):
            specs.append((labels[len(ns.checkpoint) + j], {"average": list(grp)}, None, list(grp)))  # type: ignore[arg-type]
        results: list[dict[str, Any]] = []
        for label, source, loader, avg in specs:
            if avg is None:
                results.extend(evaluate_checkpoints([(label, source, loader)], attr, device,
                                                    verify_trainer=ns.verify_trainer, byte_table=byte_table, top_docs=ns.top_docs,
                                                    progress=lambda s: print(s, flush=True)))
            else:
                with _averaged_dir(avg, mode=ns.average_mode, allow_uniform_spacing=ns.assume_uniform_spacing) as tmp:
                    results.extend(evaluate_checkpoints([(label, source, lambda t=tmp: _load_hf(t))], attr, device,
                                                        verify_trainer=ns.verify_trainer, byte_table=byte_table, top_docs=ns.top_docs,
                                                        progress=lambda s: print(s, flush=True)))
        out["checkpoints"] = results
        out["ranking_metric"] = ns.rank_by
        out["ranking"] = rank_labels(results, rank_by=ns.rank_by)
    text = json.dumps(out, indent=2) + "\n"
    if ns.out:
        Path(ns.out).parent.mkdir(parents=True, exist_ok=True)
        Path(ns.out).write_text(text, encoding="utf-8")
    else:
        print(text)
    bad = verify_failures(out["checkpoints"])
    if bad:
        print(f"--verify-trainer: {bad} disagree with the trainer's evaluate_val beyond {VERIFY_REL_TOL}", file=sys.stderr)
        return 3
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
