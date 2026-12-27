"""Zero-`mmap` streaming builder and disjointness guard for CPLM novel lexical memory.

Constructs document-isolated 1-gram and 2-gram top-K successor tables from bounded
streaming reads (`open(..., "rb")`, never `mmap`) of uint16 `.bin` token shards,
verifies strict disjointness against validation and training slices (failing closed
on any overlap, identical content, missing path, or invalid range), populates
``CPLMPointerHead`` via ``build_and_set_lexical_memory``, and writes an atomic
JSON provenance receipt.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import ast
import base64
import hashlib
import io
import json
import math
import os
import re
import stat
import struct
import sys
import zipfile
import zlib
from pathlib import Path
from typing import Any, Iterator, Mapping, NamedTuple, Sequence, cast

import numpy as np
import torch

_DEFAULT_CHUNK_BYTES = 4 * 1024 * 1024  # 2,097,152 uint16 tokens per read
_MAX_CHUNK_BYTES = 64 * 1024 * 1024
_MAX_MANIFEST_BYTES = 4 * 1024 * 1024
_MAX_TOKENIZER_JSON_BYTES = 64 * 1024 * 1024
_MAX_VOCAB_SIZE = 0x7FFFFFFF  # matches int32 dense buffers and positive I64 bi_keys
_MAX_SIDECAR_HEADER_BYTES = 16 * 1024 * 1024
_MAX_SIDECAR_BYTES = 512 * 1024 * 1024
_MAX_DENSE_BYTES = 512 * 1024 * 1024
_MAX_ARCHIVE_HEADER_BYTES = 1024 * 1024
_MAX_ARCHIVE_BYTES = 512 * 1024 * 1024
_MAX_ARCHIVE_DECOMPRESSED_BYTES = 512 * 1024 * 1024
_MAX_RICHGATE_FEATURES_BYTES = 64 * 1024 * 1024
_MAX_RICHGATE_RECEIPT_BYTES = 1 * 1024 * 1024
_MAX_RICHGATE_NPZ_MEMBERS = 64
_MAX_RICHGATE_ROWS = 2_000_000
_RICHGATE_BOOL_COLS: frozenset[str] = frozenset({"has_bigram_hit", "has_skip_hit", "base_novel", "morph_active"})
_MAX_INT_DIGITS = 20
_DELTA_ZLIB_MAGIC = b"OCZ1"
_LOWER_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")

LEX_FORMAT_CSR_V1 = "csr_v1"
LEX_FORMAT_DENSE_V1 = "dense_v1"
LEX_FORMAT_RANS_V1 = "rans_v1"
SCORE_ENCODING_RAW = "raw_counts_v1"
SCORE_ENCODING_MKN_U16 = "mkn_u16_v1"
LEX_RANS_BLOB_KEY = "cplm_head.lex_rans_v1_blob"
OCSR14_MAGIC = b"OCSR14\x00\x01"
OCSR14_HEADER = struct.Struct("<8sI8I32s32s")
OCSR14_MODE_ANS = 5
OCSR14_LIMIT = 16 << 20
OCSR14_LANES = 64
OCSR14_SCALE = 4096
OCSR14_GROUPS = ("bi", "skip", "uni")
OCSR14_DEFAULT_VOCAB_SIZE = 32768
OCSR14_DEFAULT_SEP_ID = 15
OCSR14_DEFAULT_TOKEN_SHA256 = bytes.fromhex(
    "4fd99c5408976bba5de83b7ad31ea21c2fecdf97e0e82b9916ebf497899166ba"
)
# Exact log2 fixed-point U16 codebooks: score = 2^((k - 1) / rate - offset), code 0 reserved.
MKN_U16_LOG_GRID: dict[str, tuple[int, int]] = {
    "bi": (18, 2048),
    "uni": (21, 3072),
    "skip": (18, 2048),
}
CONTEXTUAL_RICHGATE_6F_SCHEMA = "contextual_richgate_6f_v1"
CONTEXTUAL_RICHGATE_6F_FEATURES: tuple[str, ...] = (
    "intercept",
    "base_novel_entropy",
    "log1p_lex_max_prob",
    "has_bigram_hit",
    "has_skip_hit",
    "pointer_seen_mass",
)
CONTEXTUAL_RICHGATE_10F_NOC3_SCHEMA = "contextual_richgate_10f_noc3_v1"
CONTEXTUAL_RICHGATE_10F_NOC3_FEATURES: tuple[str, ...] = (
    "intercept",
    "base_novel_entropy",
    "log1p_lex_max_prob",
    "has_bigram_hit",
    "has_skip_hit",
    "pointer_seen_mass",
    "log1p_bigram_mass",
    "log1p_skip_mass",
    "bigram_skip_agreement",
    "base_top1_prob",
)
CONTEXTUAL_RICHGATE_12F_DECL_SCHEMA = "contextual_richgate_12f_decl_v1"
CONTEXTUAL_RICHGATE_12F_DECL_FEATURES: tuple[str, ...] = (
    *CONTEXTUAL_RICHGATE_10F_NOC3_FEATURES,
    "decl_cue_hit",
    "decl_top_prob",
)
DECL_RING_KEYWORDS: tuple[str, ...] = (
    "def",
    "class",
    "fn",
    "function",
    "interface",
    "type",
    "struct",
    "import",
    "from",
    "#include",
)
_DECL_RING_KEYWORDS_SET = frozenset(DECL_RING_KEYWORDS)
_DECL_RING_PATH_KEYWORDS = frozenset({"import", "from", "#include"})
_DECL_RING_END_DELIMS = frozenset({"(", "()", ":", "<", ">"})
_DECL_RING_BOUNDARY_SUFFIXES = (" ", ".", "(", "[", "\n")
_DECL_WORD_SUFFIX_RE = re.compile(r"(?<![A-Za-z_0-9])[A-Za-z_][A-Za-z_0-9]*$")
_DECL_WORD_START_RE = re.compile(r"[a-zA-Z_0-9]")
_DECL_TRAILING_WORD_RE = re.compile(r"\w\Z")
_DECL_PATH_PART_RE = re.compile(r"[A-Za-z0-9_./-]+")
_DECL_IDENT_PART_RE = re.compile(r"[A-Za-z0-9_]+")
DECL_RING_MAX_ENTRIES = 64
DECL_RING_MAX_CHAIN = 12
DECL_RING_FILE_SEP_ID = 15
DECL_RING_CLEAR_IDS: tuple[int, ...] = (1, 2, 14)
DECL_RESIDUAL_PRIOR_BACKOFF = 0.002
DECL_RESIDUAL_PRIOR_CUE = 0.25
DECL_RESIDUAL_L2 = 0.01
RICHGATE_12F_DECL_PARAM_BYTES = 160
MAX_RICHGATE_ENVELOPE_BYTES = 4096
CPLM_LEX_ACTIVATION_SCHEMA = "orrery_cplm_lex_activation_v1"
TREE2_DRAFT_GATE_SCHEMA = "cplm_tree2_draft_gate_2x16_v1"
TREE2_DRAFT_GATE_FEATURES: tuple[str, ...] = (
    "bias",
    "length/32",
    "distinct_successors/32",
    "ind_hit",
    "ind_fraction",
    "ptr_top",
    "ptr_next",
    "lex_hit",
    "lex_top",
    "lex_next",
    "bi_hit",
    "skip_hit",
    "log1p_bi",
    "log1p_skip_half",
    "log(.001+ptr_top)",
    "log(.001+lex_top)",
)
TREE2_DRAFT_EXPERT_ORDER: tuple[str, ...] = ("pointer", "lexical")
TREE2_DRAFT_PARAM_BYTES = 128
DEFAULT_TREE2_DRAFT_L2 = 1e-3
TREE2_STOP_TOKEN_IDS: tuple[int, ...] = (2, 15)
TREE2_BUDGET_SCHEMA = "cplm_tree2_budget_controller_v1"
TREE2_BUDGET_PARAM_BYTES = 96
TREE2_BUDGET_MODES: tuple[str, ...] = ("greedy", "T0.8")
TREE2_BUDGET_PRIMARY_FEATURES: tuple[str, ...] = (
    "bias",
    "D2_pointer",
    "D2_lexical",
    "pointer_top_if_primary",
    "lex_top_if_primary",
    "lex_top2_mass",
    "lex_H_top1_top2_rest_nats",
    "longest_previous_suffix/sqrt(lag)",
    "declaration_cue",
)
TREE2_BUDGET_SIBLING_FEATURES: tuple[str, ...] = (
    "bias",
    "min_D2_match",
    "raw_secondary_score",
)
DEFAULT_TREE2_BUDGET_L2 = 1e-3
# Wave-24 lane04 measured verification prices in microseconds (B1, B2, B3, B4)
DEFAULT_TREE2_BUDGET_PRICE_Q4: tuple[float, ...] = (1334.0, 1747.540, 2170.418, 2617.308)
DEFAULT_TREE2_BUDGET_PRICE_Q4_Q8_GREEDY: tuple[float, ...] = (2112.100, 2508.640, 3296.518, 4136.008)
DEFAULT_TREE2_BUDGET_PRICE_Q4_Q8_STOCHASTIC: tuple[float, ...] = (2272.650, 2712.690, 3441.018, 4193.158)
# Wave-24 lane04 empirical policy recommendation: fixed B=2 for greedy (1.6097x Mixed Q4+Q8);
# dynamic B in {1,2,3,4} for stochastic T>0 (1.1488x Mixed / 1.2278x E2).
DEFAULT_TREE2_GREEDY_FIXED_BUDGET = 2
CPLM_TREE2_LAZY_PREGATE_SCHEMA = "cplm_tree2_lazy_pregate_v1"
TREE2_LAZY_PREGATE_SCHEMA = CPLM_TREE2_LAZY_PREGATE_SCHEMA
TREE2_LAZY_PREGATE_SLOTS = 66
TREE2_LAZY_PREGATE_PARAM_BYTES = TREE2_LAZY_PREGATE_SLOTS * 2 * 2 * 4  # 1,056 B (<264f: 2 temps x 66 x [primary, joint])
TREE2_LAZY_PREGATE_MODES: tuple[str, ...] = ("greedy", "T0.8")
TREE2_LAZY_ACTION_ABSTAIN_B1 = 0
TREE2_LAZY_ACTION_ROOT_ONLY_B2 = 1
TREE2_LAZY_ACTION_FULL_PREVIEW_B4 = 2
DEFAULT_TREE2_LAZY_PSEUDO_COUNT = 4.0
MAX_ACTIVATION_ENVELOPE_BYTES = 8192
_F32_MAX = 3.4028234e38
_F32_STD_MIN = 1e-12
DEFAULT_LEGACY_LEX_GATE_CAP = 0.70
DEFAULT_RICHGATE_L2 = 1e-2
DEFAULT_RICHGATE_STD_FLOOR = 1e-6
DEFAULT_MORPH_WEIGHT = 0.03
_LEX_BUFFER_KEYS = (
    "cplm_head.lex_uni_keys",
    "cplm_head.lex_uni_ids",
    "cplm_head.lex_uni_cnts",
    "cplm_head.lex_bi_keys",
    "cplm_head.lex_bi_ids",
    "cplm_head.lex_bi_cnts",
)
_LEX_SKIP_BUFFER_KEYS = (
    "cplm_head.lex_skip_keys",
    "cplm_head.lex_skip_ids",
    "cplm_head.lex_skip_cnts",
)
_LEX_CSR_KEYS = (
    "cplm_head.lex_uni_keys",
    "cplm_head.lex_uni_indptr",
    "cplm_head.lex_uni_ids",
    "cplm_head.lex_uni_cnts",
    "cplm_head.lex_bi_keys",
    "cplm_head.lex_bi_indptr",
    "cplm_head.lex_bi_ids",
    "cplm_head.lex_bi_cnts",
)
_LEX_SKIP_CSR_KEYS = (
    "cplm_head.lex_skip_keys",
    "cplm_head.lex_skip_indptr",
    "cplm_head.lex_skip_ids",
    "cplm_head.lex_skip_cnts",
)
_MORPH_BUFFER_KEYS = (
    "cplm_head.morph_stem_of_tok",
    "cplm_head.morph_indptr",
    "cplm_head.morph_members",
)
_MORPH_GATE_KEYS = (
    "cplm_head.morph_gate_proj.weight",
    "cplm_head.morph_gate_proj.bias",
)

_ST_DTYPE_TO_TORCH: dict[str, torch.dtype] = {
    "I16": torch.int16,
    "U16": torch.uint16,
    "U32": torch.uint32,
    "U64": torch.uint64,
    "I32": torch.int32,
    "I64": torch.int64,
    "F32": torch.float32,
}
_TORCH_TO_ST_DTYPE: dict[torch.dtype, str] = {v: k for k, v in _ST_DTYPE_TO_TORCH.items()}
_ST_DTYPE_TO_NUMPY: dict[str, np.dtype[Any]] = {
    "I16": np.dtype("<i2"),
    "U16": np.dtype("<u2"),
    "U32": np.dtype("<u4"),
    "U64": np.dtype("<u8"),
    "I32": np.dtype("<i4"),
    "I64": np.dtype("<i8"),
    "F32": np.dtype("<f4"),
}


def cplm_novel_lex_gate_in_features(
    *,
    use_dirichlet_backoff: bool = False,
    use_mkn_backoff: bool = False,
    use_skip_bigram: bool = False,
    use_rich_lex_gate: bool = False,
) -> int:
    """Shared input width for ``CPLMPointerHead.novel_lex_gate_proj`` (base 12 + mode extras)."""
    del use_mkn_backoff  # cardinality-only M1/M3 and raw B3 share 2/3 extras; rich adds 6/9
    if use_dirichlet_backoff:
        extra = 6 if use_skip_bigram else 4
        if use_rich_lex_gate:
            extra += 3 if use_skip_bigram else 2
        return 12 + extra
    if use_rich_lex_gate:
        return 12 + (9 if use_skip_bigram else 6)
    return 12 + (3 if use_skip_bigram else 2)


def encode_mkn_u16(scores: np.ndarray, group: str) -> np.ndarray:
    """Encode strictly positive finite MKN scores to ``U16`` log2 fixed-point codes (code 0 reserved)."""
    if group not in MKN_U16_LOG_GRID:
        raise ValueError(f"Unknown MKN_U16 group {group!r}; expected one of {tuple(MKN_U16_LOG_GRID)}")
    offset, rate = MKN_U16_LOG_GRID[group]
    s64 = np.asarray(scores, dtype=np.float64)
    if s64.size == 0:
        return np.empty(s64.shape, dtype=np.dtype("<u2"))
    if not bool(np.all(np.isfinite(s64) & (s64 > 0.0))):
        raise ValueError(f"MKN_U16 {group}: non-positive or non-finite score before encode")
    codes = 1.0 + np.rint((np.log2(s64) + offset) * rate)
    if not bool(np.all((codes >= 1.0) & (codes <= 65535.0))):
        raise ValueError(
            f"MKN_U16 {group}: score outside LOG_GRID=({offset}, {rate}); "
            f"score range [{float(s64.min())}, {float(s64.max())}], "
            f"code range [{float(codes.min())}, {float(codes.max())}]"
        )
    return codes.astype(np.dtype("<u2"))


def decode_mkn_u16(codes: np.ndarray, group: str) -> np.ndarray:
    """Decode ``U16`` log2 fixed-point MKN codes ``2^((k - 1) / rate - offset)`` to FP32."""
    if group not in MKN_U16_LOG_GRID:
        raise ValueError(f"Unknown MKN_U16 group {group!r}; expected one of {tuple(MKN_U16_LOG_GRID)}")
    offset, rate = MKN_U16_LOG_GRID[group]
    arr = np.asarray(codes)
    if arr.size == 0:
        return np.empty(arr.shape, dtype=np.dtype("<f4"))
    c_i64 = arr.astype(np.int64, copy=False)
    if bool((c_i64 < 1).any() or (c_i64 > 65535).any()):
        raise ValueError(f"MKN_U16 {group}: codes must lie in [1, 65535] (code 0 is reserved)")
    return np.exp2((c_i64.astype(np.float64) - 1.0) / rate - offset).astype(np.dtype("<f4"))


def counts_of_counts_mkn(
    counts: np.ndarray,
    *,
    discount_override: tuple[float, float, float] | None = None,
) -> dict[str, Any]:
    """Compute exact Modified Kneser-Ney count-of-counts discounts ``(D1, D2, D3+)``."""
    c = np.asarray(counts, dtype=np.int64)
    n = [int(np.count_nonzero(c == i)) for i in range(1, 5)]
    if discount_override is not None:
        ds = [float(d) for d in discount_override]
        if len(ds) != 3 or not all(np.isfinite(d) and 0.0 < d < r for r, d in enumerate(ds, 1)):
            raise ValueError(f"Invalid MKN discount_override: {discount_override!r}")
        return {"n1_to_n4": n, "Y": None, "D1_D2_D3plus": ds, "types": int(c.size), "count_sum": int(c.sum())}
    if min(n) <= 0:
        raise ValueError(f"Count-of-counts MKN estimator not identified: n1..n4={n}")
    y = n[0] / (n[0] + 2.0 * n[1])
    ds = [r - (r + 1.0) * y * n[r] / n[r - 1] for r in (1, 2, 3)]
    if not all(0.0 < d < r for r, d in enumerate(ds, 1)):
        raise ValueError(f"Invalid MKN discounts (no silent clamping): {ds}")
    return {"n1_to_n4": n, "Y": float(y), "D1_D2_D3plus": ds, "types": int(c.size), "count_sum": int(c.sum())}


def canonical_subword_stem(surface: str) -> str | None:
    """Linear ASCII scan canonicalizer for ByteLevel vocab surfaces (zero regexes).

    Strips maximal leading run of ``\\u0120`` (``Ġ``), ASCII space ``' '``, and ``'_'``;
    requires remainder matching ASCII ``[A-Za-z][A-Za-z0-9]*`` and folds ASCII uppercase to lowercase.
    """
    if not isinstance(surface, str) or not surface:
        return None
    i = 0
    n = len(surface)
    while i < n and surface[i] in ("\u0120", " ", "_"):
        i += 1
    if i >= n:
        return None
    c0 = surface[i]
    if not (("A" <= c0 <= "Z") or ("a" <= c0 <= "z")):
        return None
    out_chars: list[str] = [chr(ord(c0) + 32) if "A" <= c0 <= "Z" else c0]
    for ch in surface[i + 1 :]:
        if "A" <= ch <= "Z":
            out_chars.append(chr(ord(ch) + 32))
        elif ("a" <= ch <= "z") or ("0" <= ch <= "9"):
            out_chars.append(ch)
        else:
            return None
    return "".join(out_chars)


def validate_subword_morphology_csr(
    stem_of_tok: torch.Tensor,
    indptr: torch.Tensor,
    members: torch.Tensor,
    *,
    vocab_size: int | None = None,
    sep_token_id: int | None = None,
    require_nonempty: bool = False,
) -> dict[str, int]:
    """Validate static subword morphology CSR invariants fail-closed."""
    if stem_of_tok.ndim != 1 or stem_of_tok.dtype != torch.int16:
        raise ValueError(
            f"morph_stem_of_tok must be 1-D int16, got shape={tuple(stem_of_tok.shape)}, dtype={stem_of_tok.dtype}"
        )
    if indptr.ndim != 1 or indptr.dtype != torch.uint16:
        raise ValueError(
            f"morph_indptr must be 1-D uint16, got shape={tuple(indptr.shape)}, dtype={indptr.dtype}"
        )
    if members.ndim != 1 or members.dtype != torch.uint16:
        raise ValueError(
            f"morph_members must be 1-D uint16, got shape={tuple(members.shape)}, dtype={members.dtype}"
        )
    v_len = int(stem_of_tok.numel())
    if vocab_size is not None and v_len != int(vocab_size):
        raise ValueError(f"morph_stem_of_tok length {v_len} != vocab_size {vocab_size}")
    if int(indptr.numel()) < 1:
        raise ValueError("morph_indptr must have length >= 1")
    s_np = stem_of_tok.detach().cpu().numpy()
    ip_np = indptr.detach().cpu().numpy().astype(np.int64, copy=False)
    m_np = members.detach().cpu().numpy().astype(np.int64, copy=False)
    num_classes = int(ip_np.size) - 1
    if int(ip_np[0]) != 0:
        raise ValueError(f"morph_indptr[0] must be 0, got {int(ip_np[0])}")
    if int(ip_np[-1]) != int(m_np.size):
        raise ValueError(f"morph_indptr[-1] ({int(ip_np[-1])}) != len(morph_members) ({int(m_np.size)})")
    if num_classes == 0:
        if require_nonempty:
            raise ValueError("Subword morphology CSR graph is empty (0 classes)")
        if bool((s_np != -1).any()):
            raise ValueError("morph_stem_of_tok contains non-negative stem ID while morph_indptr has 0 classes")
        return {"vocab_size": v_len, "classes": 0, "eligible_tokens": 0}
    if int(s_np.min()) < -1 or int(s_np.max()) >= num_classes:
        raise ValueError(f"morph_stem_of_tok values out of [-1, {num_classes - 1}] range")
    if sep_token_id is not None and 0 <= int(sep_token_id) < v_len and int(s_np[int(sep_token_id)]) != -1:
        raise ValueError(f"morph_stem_of_tok[sep_token_id={sep_token_id}] must be -1")
    sizes = ip_np[1:] - ip_np[:-1]
    if bool((sizes < 1).any()):
        raise ValueError("morph_indptr contains an empty stem class")
    if int(m_np.min()) < 0 or int(m_np.max()) >= v_len:
        raise ValueError(f"morph_members token ID out of [0, {v_len - 1}] range")
    eligible = np.flatnonzero(s_np >= 0)
    if eligible.size != m_np.size:
        raise ValueError(f"morph_members length ({m_np.size}) != eligible token count ({eligible.size})")
    class_of_slot = np.repeat(np.arange(num_classes, dtype=np.int64), sizes)
    if not bool(np.array_equal(s_np[m_np], class_of_slot)):
        raise ValueError("morph_members does not match morph_stem_of_tok class assignments")
    if m_np.size > 1:
        same_cls = class_of_slot[1:] == class_of_slot[:-1]
        if bool((same_cls & (m_np[1:] <= m_np[:-1])).any()):
            raise ValueError("morph_members must be strictly sorted ascending within each stem class")
    return {
        "vocab_size": v_len,
        "classes": num_classes,
        "eligible_tokens": int(m_np.size),
        "bytes": int(stem_of_tok.numel() * 2 + indptr.numel() * 2 + members.numel() * 2),
    }


def build_subword_morphology_csr(
    tokenizer_or_vocab: str | Path | Mapping[str, int],
    *,
    vocab_size: int | None = None,
    special_ids: Sequence[int] | set[int] = (),
    sep_token_id: int | None = None,
    allowed_root: str | Path | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build deterministic ``(morph_stem_of_tok: int16[V], morph_indptr: uint16[C+1], morph_members: uint16[I])``.

    Accepts a ``tokenizer.json`` path (zero-mmap read) or an in-memory ``{surface: id}`` vocabulary mapping.
    """
    specials: set[int] = {int(s) for s in special_ids}
    if isinstance(tokenizer_or_vocab, (str, Path)):
        spec = read_json_file_bounded(
            tokenizer_or_vocab,
            max_bytes=_MAX_TOKENIZER_JSON_BYTES,
            allowed_root=allowed_root,
            label="tokenizer.json",
        )
        if not isinstance(spec, dict) or not isinstance(spec.get("model"), dict):
            raise ValueError("tokenizer.json missing dict 'model' object")
        vocab_map = spec["model"].get("vocab")
        if not isinstance(vocab_map, dict):
            raise ValueError("tokenizer.json missing dict model.vocab")
        added = spec.get("added_tokens", ())
        if not isinstance(added, list):
            added = ()
        for entry in added:
            if isinstance(entry, dict) and entry.get("special") and "id" in entry:
                specials.add(int(entry["id"]))
        if sep_token_id is None and "<|file_sep|>" in vocab_map:
            sep_token_id = int(vocab_map["<|file_sep|>"])
        eff_v = len(vocab_map) if vocab_size is None else int(vocab_size)
    else:
        vocab_map = tokenizer_or_vocab
        eff_v = len(vocab_map) if vocab_size is None else int(vocab_size)

    if eff_v <= 0 or eff_v > 65536:
        raise ValueError(f"Subword morphology uint16 CSR supports vocab_size in [1, 65536], got {eff_v}")
    if sep_token_id is not None:
        specials.add(int(sep_token_id))

    groups: dict[str, list[int]] = {}
    for surface, raw_id in vocab_map.items():
        tok_id = int(raw_id)
        if tok_id < 0 or tok_id >= eff_v or tok_id in specials:
            continue
        stem_key = canonical_subword_stem(surface)
        if stem_key is not None:
            groups.setdefault(stem_key, []).append(tok_id)

    sorted_keys = sorted(groups)
    num_classes = len(sorted_keys)
    if num_classes > 32767:
        raise ValueError(f"Subword morphology class count {num_classes} exceeds int16 maximum (32767)")

    stem_np = np.full(eff_v, -1, dtype=np.dtype("<i2"))
    indptr_list: list[int] = [0]
    members_list: list[int] = []
    for cls_id, key in enumerate(sorted_keys):
        cls_members = sorted(set(groups[key]))
        for m_id in cls_members:
            stem_np[m_id] = cls_id
        members_list.extend(cls_members)
        indptr_list.append(len(members_list))

    if len(members_list) > 65535:
        raise ValueError(f"Subword morphology eligible token count {len(members_list)} exceeds uint16 maximum (65535)")

    stem_t = torch.from_numpy(np.ascontiguousarray(stem_np))
    indptr_t = torch.from_numpy(np.ascontiguousarray(indptr_list, dtype=np.dtype("<u2")))
    members_t = torch.from_numpy(np.ascontiguousarray(members_list, dtype=np.dtype("<u2")))
    validate_subword_morphology_csr(stem_t, indptr_t, members_t, vocab_size=eff_v, sep_token_id=sep_token_id)
    return stem_t, indptr_t, members_t


def _project_mkn_table_dense(
    *,
    group: str,
    keys: np.ndarray,
    raw: np.ndarray,
    main: np.ndarray,
    shift: int,
    vocab_size: int,
    min_count: int,
    top_k: int,
    base: np.ndarray | None = None,
    discount_override: tuple[float, float, float] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, Any]]:
    """Project Modified Kneser-Ney scores onto ``(raw >= min_count, top_k)`` dense buffers with exact U16 quantization."""
    mask = (1 << shift) - 1
    if keys.size == 0:
        return (
            torch.empty(0, dtype=torch.int64),
            torch.empty((0, top_k), dtype=torch.int32),
            torch.empty((0, top_k), dtype=torch.float32),
            {"group": group, "retained_contexts": 0, "retained_entries": 0},
        )
    coc = counts_of_counts_mkn(main, discount_override=discount_override)
    discount = np.array([0.0, *coc["D1_D2_D3plus"]], dtype=np.float64)
    context = keys >> shift
    starts = np.r_[0, np.flatnonzero(context[1:] != context[:-1]) + 1]
    totals = np.add.reduceat(main, starts).astype(np.float64)
    removed = np.add.reduceat(discount[np.minimum(main, 3)], starts)

    keep = np.flatnonzero(raw >= min_count)
    if keep.size == 0:
        return (
            torch.empty(0, dtype=torch.int64),
            torch.empty((0, top_k), dtype=torch.int32),
            torch.empty((0, top_k), dtype=torch.float32),
            {"group": group, "retained_contexts": 0, "retained_entries": 0, **coc},
        )
    keep = keep[np.lexsort((keys[keep] & mask, -raw[keep], context[keep]))]
    ctx = context[keep]
    first = np.r_[0, np.flatnonzero(ctx[1:] != ctx[:-1]) + 1]
    sizes = np.diff(np.r_[first, len(ctx)])
    keep = keep[np.arange(len(keep)) - np.repeat(first, sizes) < top_k]
    sizes = np.minimum(sizes, top_k)
    ptr = np.r_[0, np.cumsum(sizes)].astype(np.int64)
    row = ctx[first]
    at = np.searchsorted(context[starts], row)
    ids = (keys[keep] & mask).astype(np.int64)

    kept_c = main[keep].astype(np.float64)
    direct = kept_c - discount[np.minimum(main[keep], 3)]
    remain = totals[at] - np.add.reduceat(direct, ptr[:-1])
    if bool(np.any(remain <= 0.0)):
        raise ValueError(f"MKN {group}: non-positive remaining backoff mass")

    if group in ("bi", "skip"):
        scores = direct / np.repeat(remain, sizes)
        row_out = ((row >> shift) << 32) | (row & mask)
    else:
        assert base is not None
        scores = (direct + np.repeat(remain, sizes) * base[ids]) / np.repeat(totals[at], sizes)
        row_out = row

    f32 = scores.astype(np.dtype("<f4"))
    u16 = encode_mkn_u16(f32, group)
    q_f32 = decode_mkn_u16(u16, group)

    # Canonical per-row ordering by (-u16_code, id) matching CSR v1 verifier.
    grp = np.repeat(np.arange(len(row_out), dtype=np.int64), sizes)
    order = np.lexsort((ids, -u16.astype(np.int64), grp))
    ids_ord = ids[order].astype(np.int32)
    val_ord = q_f32[order].astype(np.float32)

    n_rows = int(row_out.size)
    dense_ids = np.full((n_rows, top_k), vocab_size, dtype=np.int32)
    dense_cnts = np.zeros((n_rows, top_k), dtype=np.float32)
    row_idx = grp[order]
    col_idx = np.arange(ids_ord.size, dtype=np.int64) - np.repeat(ptr[:-1], sizes)
    dense_ids[row_idx, col_idx] = ids_ord
    dense_cnts[row_idx, col_idx] = val_ord

    info = {
        **coc,
        "group": group,
        "retained_contexts": n_rows,
        "retained_entries": int(ids_ord.size),
        "min_u16_code": int(u16.min()),
        "max_u16_code": int(u16.max()),
        "mean_gamma": float((removed / totals).mean()),
    }
    return (
        torch.from_numpy(np.ascontiguousarray(row_out, dtype=np.int64)),
        torch.from_numpy(np.ascontiguousarray(dense_ids, dtype=np.int32)),
        torch.from_numpy(np.ascontiguousarray(dense_cnts, dtype=np.float32)),
        info,
    )


def _pack_raw_table_dense(
    *,
    group: str,
    keys: np.ndarray,
    raw: np.ndarray,
    shift: int,
    vocab_size: int,
    min_count: int,
    top_k: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
    mask = (1 << shift) - 1
    keep = np.flatnonzero(raw >= min_count)
    if keep.size == 0:
        return (
            torch.empty(0, dtype=torch.int64),
            torch.empty((0, top_k), dtype=torch.int32),
            torch.empty((0, top_k), dtype=torch.float32),
            0,
        )
    context = keys >> shift
    keep = keep[np.lexsort((keys[keep] & mask, -raw[keep], context[keep]))]
    ctx = context[keep]
    first = np.r_[0, np.flatnonzero(ctx[1:] != ctx[:-1]) + 1]
    sizes = np.diff(np.r_[first, len(ctx)])
    sel = np.arange(len(keep)) - np.repeat(first, sizes) < top_k
    keep = keep[sel]
    sizes = np.minimum(sizes, top_k)
    ptr = np.r_[0, np.cumsum(sizes)].astype(np.int64)
    row = ctx[first]
    row_out = (((row >> shift) << 32) | (row & mask)) if group in ("bi", "skip") else row
    ids = (keys[keep] & mask).astype(np.int32)
    vals = raw[keep].astype(np.float32)

    n_rows = int(row_out.size)
    dense_ids = np.full((n_rows, top_k), vocab_size, dtype=np.int32)
    dense_cnts = np.zeros((n_rows, top_k), dtype=np.float32)
    row_idx = np.repeat(np.arange(n_rows, dtype=np.int64), sizes)
    col_idx = np.arange(ids.size, dtype=np.int64) - np.repeat(ptr[:-1], sizes)
    dense_ids[row_idx, col_idx] = ids
    dense_cnts[row_idx, col_idx] = vals
    return (
        torch.from_numpy(np.ascontiguousarray(row_out, dtype=np.int64)),
        torch.from_numpy(np.ascontiguousarray(dense_ids, dtype=np.int32)),
        torch.from_numpy(np.ascontiguousarray(dense_cnts, dtype=np.float32)),
        int(ids.size),
    )


def build_cplm_mkn_and_skip_tables(
    chunks: Iterator[torch.Tensor | None],
    *,
    vocab_size: int,
    bos_token_id: int | None = None,
    min_count: int = 2,
    top_k: int = 32,
    use_mkn_backoff: bool = True,
    use_skip_bigram: bool = True,
    mkn_discounts: tuple[float, float, float] | None = None,
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """Streaming, ``<|file_sep|>``-isolated builder for ``uni``, ``bi``, and optional ``skip`` lexical tables.

    When ``use_mkn_backoff=True``, emits exact ``MKN_U16`` log2-grid-decoded FP32 tables ready for lossless
    ``score_encoding="mkn_u16_v1"`` CSR export.
    """
    shift = max(1, (int(vocab_size) - 1).bit_length())
    if 3 * shift > 63:
        raise ValueError(f"vocab_size={vocab_size} exceeds 63-bit packed trigram key capacity")
    mask = (1 << shift) - 1
    sep_id = int(bos_token_id) if bos_token_id is not None else -1

    prev = np.empty(0, dtype=np.int64)
    bg_parts: list[np.ndarray] = []
    tg_parts: list[np.ndarray] = []
    sk_parts: list[np.ndarray] = []
    for chunk in chunks:
        if chunk is None:
            prev = np.empty(0, dtype=np.int64)
            continue
        arr = chunk.detach().cpu().to(torch.int64).numpy().reshape(-1)
        if arr.size == 0:
            continue
        if int(arr.min()) < 0 or int(arr.max()) >= vocab_size:
            raise ValueError(f"Token ID out of [0, {vocab_size - 1}] range in lexical builder")
        a = np.concatenate((prev, arr)) if prev.size > 0 else arr
        lp = int(prev.size)
        j1 = max(1, lp)
        if a.size > j1:
            valid_u = a[j1:] != sep_id
            if bool(valid_u.any()):
                bg_parts.append(((a[j1 - 1 : -1] << shift) | a[j1:])[valid_u])
        j2 = max(2, lp)
        if a.size > j2:
            valid_b = (a[j2 - 1 : -1] != sep_id) & (a[j2:] != sep_id)
            if bool(valid_b.any()):
                tg_parts.append(((a[j2 - 2 : -2] << (2 * shift)) | (a[j2 - 1 : -1] << shift) | a[j2:])[valid_b])
        if use_skip_bigram:
            j3 = max(3, lp)
            if a.size > j3:
                valid_s = (a[j3 - 2 : -2] != sep_id) & (a[j3 - 1 : -1] != sep_id) & (a[j3:] != sep_id)
                if bool(valid_s.any()):
                    sk_parts.append(((a[j3 - 3 : -3] << (2 * shift)) | (a[j3 - 1 : -1] << shift) | a[j3:])[valid_s])
        prev = a[-3:].copy()

    def _reduce(parts: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
        if not parts:
            return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)
        k, c = np.unique(np.concatenate(parts), return_counts=True)
        parts.clear()
        return k.astype(np.int64, copy=False), c.astype(np.int64, copy=False)

    k1, c1 = _reduce(bg_parts)
    k2, c2 = _reduce(tg_parts)
    ksk, csk = _reduce(sk_parts) if use_skip_bigram else (np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64))

    stats: dict[str, Any] = {
        "score_encoding": SCORE_ENCODING_MKN_U16 if use_mkn_backoff else SCORE_ENCODING_RAW,
    }
    out_bufs: dict[str, torch.Tensor] = {}

    if use_mkn_backoff:
        global_f = np.bincount(k1 & mask, minlength=vocab_size).astype(np.float64)
        base = (global_f + 0.5) / (float(len(k1)) + 0.5 * float(vocab_size))
        lower = np.zeros_like(k1)
        if k2.size > 0 and k1.size > 0:
            suffix, num_prefix = np.unique(k2 & ((1 << (2 * shift)) - 1), return_counts=True)
            where = np.searchsorted(k1, suffix)
            hit_w = where < k1.size
            hit_w[hit_w] &= k1[where[hit_w]] == suffix[hit_w]
            lower[where[hit_w]] = num_prefix[hit_w]
        missing = lower == 0
        lower[missing] = c1[missing]

        uk, ui, uc, u_info = _project_mkn_table_dense(
            group="uni",
            keys=k1,
            raw=c1,
            main=lower,
            shift=shift,
            vocab_size=vocab_size,
            min_count=min_count,
            top_k=top_k,
            base=base,
            discount_override=mkn_discounts,
        )
        bk, bi, bc, b_info = _project_mkn_table_dense(
            group="bi",
            keys=k2,
            raw=c2,
            main=c2,
            shift=shift,
            vocab_size=vocab_size,
            min_count=min_count,
            top_k=top_k,
            discount_override=mkn_discounts,
        )
        stats["uni_contexts"] = int(uk.numel())
        stats["bi_contexts"] = int(bk.numel())
        stats["stored_entries"] = int(u_info["retained_entries"]) + int(b_info["retained_entries"])
        stats["uni_mkn"] = u_info
        stats["bi_mkn"] = b_info
        out_bufs.update({"uni_keys": uk, "uni_ids": ui, "uni_cnts": uc, "bi_keys": bk, "bi_ids": bi, "bi_cnts": bc})
        if use_skip_bigram:
            sk_k, sk_i, sk_c, sk_info = _project_mkn_table_dense(
                group="skip",
                keys=ksk,
                raw=csk,
                main=csk,
                shift=shift,
                vocab_size=vocab_size,
                min_count=min_count,
                top_k=top_k,
                discount_override=mkn_discounts,
            )
            stats["skip_contexts"] = int(sk_k.numel())
            stats["stored_entries"] += int(sk_info["retained_entries"])
            stats["skip_mkn"] = sk_info
            out_bufs.update({"skip_keys": sk_k, "skip_ids": sk_i, "skip_cnts": sk_c})
    else:
        uk, ui, uc, n_u = _pack_raw_table_dense(
            group="uni", keys=k1, raw=c1, shift=shift, vocab_size=vocab_size, min_count=min_count, top_k=top_k
        )
        bk, bi, bc, n_b = _pack_raw_table_dense(
            group="bi", keys=k2, raw=c2, shift=shift, vocab_size=vocab_size, min_count=min_count, top_k=top_k
        )
        stats["uni_contexts"] = int(uk.numel())
        stats["bi_contexts"] = int(bk.numel())
        stats["stored_entries"] = n_u + n_b
        out_bufs.update({"uni_keys": uk, "uni_ids": ui, "uni_cnts": uc, "bi_keys": bk, "bi_ids": bi, "bi_cnts": bc})
        if use_skip_bigram:
            sk_k, sk_i, sk_c, n_sk = _pack_raw_table_dense(
                group="skip", keys=ksk, raw=csk, shift=shift, vocab_size=vocab_size, min_count=min_count, top_k=top_k
            )
            stats["skip_contexts"] = int(sk_k.numel())
            stats["stored_entries"] += n_sk
            out_bufs.update({"skip_keys": sk_k, "skip_ids": sk_i, "skip_cnts": sk_c})

    return out_bufs, stats


def _root_prefix(root_base: str) -> str:
    return root_base if root_base.endswith(os.sep) else root_base + os.sep


_FILE_ATTRIBUTE_REPARSE_POINT = 0x400


def _check_single_lstat_no_reparse(path_obj: str | Path, *, label: str) -> None:
    try:
        st = os.lstat(path_obj)
    except FileNotFoundError:
        return
    except OSError as exc:
        raise ValueError(f"Cannot inspect {label} component {path_obj}: {exc}") from exc
    if stat.S_ISLNK(st.st_mode):
        raise ValueError(f"Refusing symlink in {label} path component: {path_obj}")
    file_attrs = int(getattr(st, "st_file_attributes", 0) or 0)
    if file_attrs & _FILE_ATTRIBUTE_REPARSE_POINT:
        raise ValueError(f"Refusing reparse point/junction in {label} path component: {path_obj}")


def _assert_no_symlink_or_reparse_chain(
    raw_path: Path, *, label: str, allowed_root: str | Path | None = None
) -> None:
    """Reject symlinks and Windows reparse points on ``raw_path`` and its ancestors BEFORE ``realpath()``."""
    raw_str = str(raw_path)
    if "\x00" in raw_str:
        raise ValueError(f"Unsafe NUL byte in {label}: {raw_path!r}")
    seen: set[str] = set()

    def _visit(candidate: str) -> None:
        if not candidate or candidate in seen:
            return
        seen.add(candidate)
        _check_single_lstat_no_reparse(candidate, label=label)

    if allowed_root is not None:
        root_real = os.path.realpath(str(allowed_root))
        root_pfx = root_real if root_real.endswith(os.sep) else root_real + os.sep
        root_nc = os.path.normcase(root_real)
        root_pfx_nc = os.path.normcase(root_pfx)
        cand_abs = os.path.abspath(raw_str)
        cand_nc = os.path.normcase(cand_abs)
        if cand_nc != root_nc and not cand_nc.startswith(root_pfx_nc):
            raise ValueError(f"{label} resolves outside {root_real}: {raw_path}")
        _visit(root_real)
        rel = os.path.relpath(cand_abs, root_real)
        if rel not in ("", "."):
            cur = root_real
            for part in Path(rel).parts:
                if part in ("", "."):
                    continue
                if part == "..":
                    raise ValueError(f"{label} contains traversal outside {root_real}: {raw_path}")
                cur = os.path.join(cur, part)
                cur_abs = os.path.abspath(cur)
                if not cur_abs.startswith(root_pfx) or not os.path.normcase(cur_abs).startswith(root_pfx_nc):
                    raise ValueError(f"{label} resolves outside {root_real}: {raw_path}")
                _visit(cur_abs)
        return

    # Walk raw parts left-to-right first so `symlink_dir/..` cannot be collapsed away before inspection.
    parts = raw_path.parts
    if parts:
        acc = parts[0]
        _visit(acc)
        for part in parts[1:]:
            acc = os.path.join(acc, part)
            _visit(acc)
    # Also walk absolute ancestors (covers relative paths where parent symlinks sit above CWD).
    cur_p = Path(os.path.abspath(raw_str))
    while True:
        _visit(str(cur_p))
        parent = cur_p.parent
        if parent == cur_p:
            break
        cur_p = parent


def read_json_file_bounded(
    path: str | Path,
    *,
    max_bytes: int = _MAX_MANIFEST_BYTES,
    allowed_root: str | Path | None = None,
    label: str = "JSON file",
) -> Any:
    """Safely read a JSON file via pre-``realpath`` ``lstat`` checks, ``O_NOFOLLOW``, ``S_ISREG``, and size bound."""
    raw_path = Path(path)
    _assert_no_symlink_or_reparse_chain(raw_path, label=label, allowed_root=allowed_root)
    real_p = os.path.normcase(os.path.realpath(str(raw_path)))
    if allowed_root is not None:
        root_base = os.path.normcase(os.path.realpath(str(allowed_root)))
        root_prefix = _root_prefix(root_base)
        if not real_p.startswith(root_prefix):
            raise ValueError(f"{label} resolves outside allowed root {root_base}: {raw_path}")
    flags = os.O_RDONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_NOFOLLOW", 0)
    try:
        fd = os.open(real_p, flags)
    except FileNotFoundError as exc:
        raise FileNotFoundError(f"{label} does not exist: {raw_path}") from exc
    except OSError as exc:
        raise ValueError(f"Refusing {label} {raw_path}: {exc}") from exc
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise ValueError(f"{label} is not a regular file: {raw_path}")
        file_size = int(st.st_size)
        if file_size > max_bytes:
            raise ValueError(f"{label} ({file_size} bytes) exceeds max_bytes ({max_bytes}): {raw_path}")
        with os.fdopen(fd, "rb", closefd=False) as fh:
            data = fh.read(file_size + 1)
        if len(data) != file_size:
            raise ValueError(f"{label} size changed during read: {raw_path}")
    finally:
        os.close(fd)
    try:
        return json.loads(data.decode("utf-8"))
    except Exception as exc:
        raise ValueError(f"Corrupt JSON in {label} {raw_path}: {exc}") from exc


def _safe_child_file(root_dir: Path, raw_name: str, *, label: str) -> Path:
    if (
        not isinstance(raw_name, str)
        or not raw_name
        or "\x00" in raw_name
        or "/" in raw_name
        or "\\" in raw_name
        or ":" in raw_name
        or raw_name in (".", "..")
    ):
        raise ValueError(f"Unsafe {label} filename: {raw_name!r}")
    root_base = os.path.realpath(str(root_dir))
    prefix = _root_prefix(root_base)
    resolved_str = os.path.realpath(os.path.join(root_base, raw_name))
    if not resolved_str.startswith(prefix) or os.path.dirname(resolved_str) != root_base:
        raise ValueError(f"{label} {raw_name!r} resolves outside directory {root_base}")
    if not os.path.isfile(resolved_str):
        raise FileNotFoundError(f"{label} {raw_name!r} does not exist in {root_base}")
    return Path(resolved_str)


def resolve_lexical_shards(data_dir: Path) -> tuple[list[Path], list[Path]]:
    """Resolve uint16 `.bin` train lexical shards (and any sibling val shards) inside ``data_dir``.

    Supports both Orrery's `manifest.json` schema (`shards["train_shards"]` / `shards["train"]` +
    `shards["val"]`) and plain directories containing `*.bin` files. Strict realpath containment.
    """
    root = Path(data_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"CPLM lexical data directory does not exist: {root}")
    root_base = os.path.realpath(str(root))
    prefix = _root_prefix(root_base)

    manifest_candidate = os.path.join(root_base, "manifest.json")
    manifest_real = os.path.realpath(manifest_candidate)
    if os.path.lexists(manifest_candidate):
        if not manifest_real.startswith(prefix) or os.path.dirname(manifest_real) != root_base:
            raise ValueError(f"Manifest path resolves outside directory {root_base}: {manifest_candidate}")
        if not os.path.isfile(manifest_real):
            raise ValueError(f"Manifest path is not a regular file: {manifest_real}")
        man_size = int(os.path.getsize(manifest_real))
        if man_size > _MAX_MANIFEST_BYTES:
            raise ValueError(
                f"Manifest exceeds maximum allowed size ({man_size} > {_MAX_MANIFEST_BYTES}): {manifest_real}"
            )
        raw_manifest = json.loads(Path(manifest_real).read_text(encoding="utf-8"))
        if not isinstance(raw_manifest, dict):
            raise ValueError(f"Invalid manifest root in {manifest_real}: expected dict")
        shards_obj = raw_manifest.get("shards")
        if not isinstance(shards_obj, dict):
            raise ValueError(f"Invalid manifest shards mapping in {manifest_real}: expected dict")
        from orrery.data_pipeline import manifest_train_shards

        train_entries = manifest_train_shards(raw_manifest)
        train_shards: list[Path] = []
        for entry in train_entries:
            if not isinstance(entry, dict):
                raise ValueError(f"Manifest train shard entry must be a dict: {entry!r}")
            fname = entry.get("filename")
            if not isinstance(fname, str):
                raise ValueError(f"Manifest train shard entry missing string filename: {entry!r}")
            train_shards.append(_safe_child_file(root, fname, label="lexical manifest train shard"))
        if not train_shards:
            raise ValueError(f"Manifest in {root} contains no train shards for CPLM lexical memory")
        val_shards: list[Path] = []
        val_entry = shards_obj.get("val")
        if isinstance(val_entry, dict) and isinstance(val_entry.get("filename"), str):
            val_shards.append(_safe_child_file(root, val_entry["filename"], label="lexical manifest val shard"))
        return train_shards, val_shards

    bin_files: list[Path] = []
    for name in sorted(os.listdir(root_base)):
        if not name.lower().endswith(".bin"):
            continue
        candidate = os.path.join(root_base, name)
        resolved_str = os.path.realpath(candidate)
        if not resolved_str.startswith(prefix) or os.path.dirname(resolved_str) != root_base:
            raise ValueError(f"Lexical shard {name!r} resolves outside directory {root_base}")
        if os.path.isfile(resolved_str):
            bin_files.append(Path(resolved_str))
    if not bin_files:
        raise ValueError(f"No uint16 .bin shards found in CPLM lexical data directory: {root}")
    return bin_files, []


def _streaming_file_sha256(path: Path, *, chunk_bytes: int = _DEFAULT_CHUNK_BYTES) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            buf = fh.read(chunk_bytes)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def _intervals_overlap(a_start: int, a_end: int, b_start: int, b_end: int) -> bool:
    return a_start < b_end and b_start < a_end


def _compute_lexical_table_sha256_impl(
    tensors: Mapping[str, torch.Tensor],
    *,
    groups: Sequence[str],
) -> str:
    h = hashlib.sha256()
    for grp in groups:
        for suffix in ("keys", "ids", "cnts"):
            key = f"cplm_head.lex_{grp}_{suffix}"
            if key not in tensors:
                raise ValueError(f"Missing lexical tensor {key!r} for SHA-256 digest")
            t = tensors[key].detach().cpu().contiguous()
            st_dt = _TORCH_TO_ST_DTYPE.get(t.dtype)
            if st_dt is None:
                raise ValueError(f"Unsupported lexical tensor dtype for {key!r}: {t.dtype}")
            meta = json.dumps([key, st_dt, [int(d) for d in t.shape]], separators=(",", ":")).encode("utf-8")
            h.update(struct.pack("<I", len(meta)))
            h.update(meta)
            np_dt = _ST_DTYPE_TO_NUMPY[st_dt]
            arr = t.numpy().astype(np_dt, copy=False)
            h.update(arr.tobytes())
    return h.hexdigest()


def compute_lexical_table_sha256(tensors: Mapping[str, torch.Tensor]) -> str:
    """Compute a deterministic SHA-256 content digest over dense CPLM lexical buffers."""
    has_skip = any(k in tensors for k in _LEX_SKIP_BUFFER_KEYS)
    if has_skip and not all(k in tensors for k in _LEX_SKIP_BUFFER_KEYS):
        raise ValueError("Partial skip lexical buffers cannot be hashed deterministically")
    groups = ("uni", "bi", "skip") if has_skip else ("uni", "bi")
    return _compute_lexical_table_sha256_impl(tensors, groups=groups)


def compute_lexical_receipt_body_sha256(receipt: Mapping[str, Any]) -> str:
    """Compute canonical SHA-256 digest of a ``cplm_lexical_receipt.json`` payload (excluding ``receipt_sha256``)."""
    body = {k: v for k, v in receipt.items() if k != "receipt_sha256"}
    return hashlib.sha256(json.dumps(body, sort_keys=True).encode("utf-8")).hexdigest()


def _write_receipt_atomic(path: Path, payload: dict[str, Any]) -> None:
    from orrery.checkpointing import _write_json_atomic

    path.parent.mkdir(parents=True, exist_ok=True)
    _write_json_atomic(path, payload)


def build_cplm_lexical_memory_from_dir(
    head: Any,
    *,
    lexical_data_dir: Path,
    max_tokens: int = 6_000_000,
    min_count: int = 2,
    skip_tokens: int = 0,
    bos_token_id: int | None = None,
    train_shard_paths: Sequence[Path] = (),
    val_shard_paths: Sequence[Path] = (),
    train_slice_ranges: Sequence[tuple[Path, int, int]] = (),
    train_source_paths: Sequence[Path] = (),
    val_source_paths: Sequence[Path] = (),
    chunk_bytes: int = _DEFAULT_CHUNK_BYTES,
    receipt_path: Path | None = None,
    use_mkn_backoff: bool | None = None,
    use_skip_bigram: bool | None = None,
    mkn_discounts: tuple[float, float, float] | None = None,
) -> dict[str, Any]:
    """Stream uint16 `.bin` shards into ``head.build_and_set_lexical_memory`` with disjointness proofs."""
    if not bool(getattr(head, "use_novel_lexical_mem", False)):
        raise ValueError("CPLM lexical builder requires config.cplm_use_novel_lexical_mem=True")
    eff_mkn = bool(getattr(head, "use_mkn_backoff", False)) if use_mkn_backoff is None else bool(use_mkn_backoff)
    eff_skip = bool(getattr(head, "use_skip_bigram", False)) if use_skip_bigram is None else bool(use_skip_bigram)
    if isinstance(max_tokens, bool) or int(max_tokens) < 1:
        raise ValueError(f"cplm_lexical_max_tokens must be >= 1, got {max_tokens!r}")
    if isinstance(min_count, bool) or int(min_count) < 1:
        raise ValueError(f"cplm_lexical_min_count must be >= 1, got {min_count!r}")
    if isinstance(skip_tokens, bool) or int(skip_tokens) < 0:
        raise ValueError(f"cplm_lexical_disjoint_skip_tokens must be >= 0, got {skip_tokens!r}")
    if isinstance(chunk_bytes, bool) or not isinstance(chunk_bytes, int) or chunk_bytes < 2 or chunk_bytes > _MAX_CHUNK_BYTES:
        raise ValueError(f"chunk_bytes must be an int in [2, {_MAX_CHUNK_BYTES}], got {chunk_bytes!r}")
    if bos_token_id is not None and (isinstance(bos_token_id, bool) or not isinstance(bos_token_id, int)):
        raise ValueError(f"bos_token_id must be an int or None, got {bos_token_id!r}")
    eff_chunk_bytes = chunk_bytes & ~1
    eff_max_tokens = int(max_tokens)
    eff_skip_tokens = int(skip_tokens)
    eff_min_count = int(min_count)
    eff_bos = getattr(head, "bos_token_id", None) if bos_token_id is None else bos_token_id

    lex_shards, sibling_val_shards = resolve_lexical_shards(Path(lexical_data_dir))
    shard_meta: list[tuple[Path, str, int, int]] = []  # (path, realpath, size_bytes, total_tokens)
    for sp in lex_shards:
        real_sp = os.path.realpath(str(sp))
        size_b = int(os.path.getsize(real_sp))
        if size_b <= 0:
            raise ValueError(f"CPLM lexical shard is empty: {sp}")
        if (size_b & 1) != 0:
            raise ValueError(f"CPLM lexical shard has odd byte length ({size_b}) for uint16 tokens: {sp}")
        shard_meta.append((sp, real_sp, size_b, size_b // 2))

    # Pre-plan exact [token_start, token_end) slice per shard before reading any tokens.
    planned_slices: list[tuple[Path, str, int, int, int, int]] = []  # (path, real, total_tok, start_tok, end_tok, size_b)
    rem_skip = eff_skip_tokens
    rem_take = eff_max_tokens
    for sp, real_sp, size_b, total_tok in shard_meta:
        if rem_take <= 0:
            break
        if rem_skip >= total_tok:
            rem_skip -= total_tok
            continue
        start_tok = rem_skip
        rem_skip = 0
        take_here = min(rem_take, total_tok - start_tok)
        end_tok = start_tok + take_here
        rem_take -= take_here
        planned_slices.append((sp, real_sp, total_tok, start_tok, end_tok, size_b))

    if not planned_slices:
        total_avail = sum(t for _, _, _, t in shard_meta)
        raise ValueError(
            f"CPLM lexical skip_tokens={eff_skip_tokens:,} leaves 0 tokens across {len(shard_meta)} shard(s) "
            f"(total available={total_avail:,})"
        )

    # Strict validation disjointness: never overlap val path or identical-content val file.
    val_paths_all = [*val_shard_paths, *val_source_paths, *sibling_val_shards]
    val_reals: dict[str, int] = {}
    for vp in val_paths_all:
        vp_real = os.path.realpath(str(vp))
        if os.path.isfile(vp_real):
            val_reals[vp_real] = int(os.path.getsize(vp_real))
        else:
            val_reals[vp_real] = -1
    val_size_to_reals: dict[int, list[str]] = {}
    for vr, vsz in val_reals.items():
        if vsz > 0:
            val_size_to_reals.setdefault(vsz, []).append(vr)
    val_hash_cache: dict[str, str] = {}

    # Strict training disjointness: check both realpath AND size-gated streaming SHA-256 content.
    train_ranges_by_real: dict[str, list[tuple[int, int]]] = {}
    train_reals_all: dict[str, int] = {}
    for tp, t_start, t_end in train_slice_ranges:
        t_real = os.path.realpath(str(tp))
        if int(t_end) < int(t_start) or int(t_start) < 0:
            raise ValueError(f"Invalid train slice range ({t_start}, {t_end}) for {tp}")
        train_ranges_by_real.setdefault(t_real, []).append((int(t_start), int(t_end)))
        train_reals_all[t_real] = int(os.path.getsize(t_real)) if os.path.isfile(t_real) else -1
    train_reals_unbounded: set[str] = set()
    for tp in (*train_shard_paths, *train_source_paths):
        t_real = os.path.realpath(str(tp))
        train_reals_all[t_real] = int(os.path.getsize(t_real)) if os.path.isfile(t_real) else -1
        if t_real not in train_ranges_by_real:
            train_reals_unbounded.add(t_real)
    train_size_to_reals: dict[int, list[str]] = {}
    for tr, tsz in train_reals_all.items():
        if tsz > 0:
            train_size_to_reals.setdefault(tsz, []).append(tr)
    train_hash_cache: dict[str, str] = {}

    same_file_val_checked = 0
    content_hash_val_checked = 0
    same_file_train_checked = 0
    content_hash_train_checked = 0
    for sp, real_sp, total_tok, start_tok, end_tok, size_b in planned_slices:
        lex_file_sha: str | None = None
        if real_sp in val_reals:
            raise ValueError(
                f"CPLM lexical shard overlaps validation file (identical realpath): {sp.name}"
            )
        same_file_val_checked += 1
        matching_val_reals = val_size_to_reals.get(size_b, ())
        if matching_val_reals:
            lex_file_sha = _streaming_file_sha256(Path(real_sp), chunk_bytes=eff_chunk_bytes)
            for vr in matching_val_reals:
                if vr not in val_hash_cache:
                    val_hash_cache[vr] = _streaming_file_sha256(Path(vr), chunk_bytes=eff_chunk_bytes)
                content_hash_val_checked += 1
                if lex_file_sha == val_hash_cache[vr]:
                    raise ValueError(
                        f"CPLM lexical shard {sp.name!r} has identical content (sha256={lex_file_sha[:16]}...) "
                        f"to validation file {Path(vr).name!r}"
                    )
        if real_sp in train_reals_unbounded:
            raise ValueError(
                f"CPLM lexical shard {sp.name!r} shares realpath with unbounded training shard; "
                "use a separate disjoint lexical directory or pass a bounded training slice range."
            )
        if real_sp in train_ranges_by_real:
            for t_start, t_end in train_ranges_by_real[real_sp]:
                same_file_train_checked += 1
                if _intervals_overlap(start_tok, end_tok, t_start, t_end):
                    raise ValueError(
                        f"CPLM lexical token slice [{start_tok}, {end_tok}) overlaps training slice "
                        f"[{t_start}, {t_end}) in {sp.name!r}; increase --cplm-lexical-disjoint-skip-tokens "
                        f"to >= {t_end} or supply a disjoint --cplm-lexical-data-dir."
                    )
        # Also reject renamed/copied duplicates of ANY training shard at a distinct realpath.
        matching_train_reals = [tr for tr in train_size_to_reals.get(size_b, ()) if tr != real_sp]
        if matching_train_reals:
            if lex_file_sha is None:
                lex_file_sha = _streaming_file_sha256(Path(real_sp), chunk_bytes=eff_chunk_bytes)
            for tr in matching_train_reals:
                if tr not in train_hash_cache:
                    train_hash_cache[tr] = _streaming_file_sha256(Path(tr), chunk_bytes=eff_chunk_bytes)
                content_hash_train_checked += 1
                if lex_file_sha == train_hash_cache[tr]:
                    raise ValueError(
                        f"CPLM lexical shard {sp.name!r} has identical content (sha256={lex_file_sha[:16]}...) "
                        f"to training shard {Path(tr).name!r}"
                    )

    slice_receipts: list[dict[str, Any]] = []
    total_tokens_read = 0
    total_bytes_read = 0

    def _iter_token_chunks() -> Iterator[torch.Tensor | None]:
        nonlocal total_tokens_read, total_bytes_read
        for shard_idx, (sp, real_sp, total_tok, start_tok, end_tok, _size_b) in enumerate(planned_slices):
            if shard_idx > 0:
                yield None  # break 1-gram/2-gram carry at shard boundary
            byte_start = start_tok * 2
            byte_end = end_tok * 2
            want_bytes = byte_end - byte_start
            slice_h = hashlib.sha256()
            bytes_here = 0
            toks_here = 0
            with open(real_sp, "rb") as fh:
                fh.seek(byte_start)
                while bytes_here < want_bytes:
                    to_read = min(eff_chunk_bytes, want_bytes - bytes_here)
                    raw = fh.read(to_read)
                    if not raw:
                        break
                    even_len = len(raw) & ~1
                    if even_len <= 0:
                        break
                    chunk_view = memoryview(raw)[:even_len]
                    slice_h.update(chunk_view)
                    arr = np.frombuffer(chunk_view, dtype=np.dtype("<u2"))
                    if arr.size == 0:
                        break
                    bytes_here += even_len
                    toks_here += int(arr.size)
                    yield torch.from_numpy(arr.astype(np.int64))
            total_bytes_read += bytes_here
            total_tokens_read += toks_here
            slice_receipts.append(
                {
                    "filename": sp.name,
                    "total_tokens": total_tok,
                    "token_start": start_tok,
                    "token_end": start_tok + toks_here,
                    "byte_start": byte_start,
                    "byte_end": byte_start + bytes_here,
                    "bytes_read": bytes_here,
                    "tokens_read": toks_here,
                    "slice_sha256": slice_h.hexdigest(),
                }
            )

    if eff_mkn or eff_skip:
        bufs, build_stats = build_cplm_mkn_and_skip_tables(
            _iter_token_chunks(),
            vocab_size=int(getattr(head, "vocab_size")),
            bos_token_id=eff_bos,
            min_count=eff_min_count,
            top_k=int(getattr(head, "lexical_top_k", 32)),
            use_mkn_backoff=eff_mkn,
            use_skip_bigram=eff_skip,
            mkn_discounts=mkn_discounts,
        )
        head.set_lexical_memory(
            uni_keys=bufs["uni_keys"],
            uni_ids=bufs["uni_ids"],
            uni_cnts=bufs["uni_cnts"],
            bi_keys=bufs["bi_keys"],
            bi_ids=bufs["bi_ids"],
            bi_cnts=bufs["bi_cnts"],
            skip_keys=bufs.get("skip_keys"),
            skip_ids=bufs.get("skip_ids"),
            skip_cnts=bufs.get("skip_cnts"),
        )
    else:
        build_stats = head.build_and_set_lexical_memory(
            _iter_token_chunks(),
            bos_token_id=eff_bos,
            min_count=eff_min_count,
        )
    if total_tokens_read <= 0:
        raise ValueError(f"CPLM lexical builder read 0 tokens from {lexical_data_dir}")

    # Local-only provenance receipt: records basenames and SHA-256 slice digests without leaking host paths.
    receipt: dict[str, Any] = {
        "schema": "orrery_cplm_lexical_receipt_v1",
        "io_mode": "streaming_rb_no_mmap",
        "chunk_bytes": eff_chunk_bytes,
        "lexical_dir_name": Path(lexical_data_dir).name,
        "max_tokens": eff_max_tokens,
        "skip_tokens": eff_skip_tokens,
        "min_count": eff_min_count,
        "top_k": int(getattr(head, "lexical_top_k", 32)),
        "bos_token_id": eff_bos,
        "score_encoding": build_stats.get("score_encoding", SCORE_ENCODING_RAW),
        "use_skip_bigram": eff_skip,
        "total_tokens_read": total_tokens_read,
        "total_bytes_read": total_bytes_read,
        "uni_contexts": int(build_stats["uni_contexts"]),
        "bi_contexts": int(build_stats["bi_contexts"]),
        "skip_contexts": int(build_stats.get("skip_contexts", 0)),
        "stored_entries": int(build_stats["stored_entries"]),
        "slices": slice_receipts,
        "disjointness": {
            "overlap_detected": False,
            "val_files_checked": len(val_reals),
            "val_realpath_checks": same_file_val_checked,
            "val_content_hash_checks": content_hash_val_checked,
            "train_unbounded_files_checked": len(train_reals_unbounded),
            "train_bounded_range_checks": same_file_train_checked,
            "train_content_hash_checks": content_hash_train_checked,
        },
    }
    digest_payload = json.dumps(receipt, sort_keys=True).encode("utf-8")
    receipt["receipt_sha256"] = hashlib.sha256(digest_payload).hexdigest()
    if hasattr(head, "lex_uni_keys") and hasattr(head, "lex_bi_keys"):
        lex_snap: dict[str, torch.Tensor] = {
            "cplm_head.lex_uni_keys": head.lex_uni_keys,
            "cplm_head.lex_uni_ids": head.lex_uni_ids,
            "cplm_head.lex_uni_cnts": head.lex_uni_cnts,
            "cplm_head.lex_bi_keys": head.lex_bi_keys,
            "cplm_head.lex_bi_ids": head.lex_bi_ids,
            "cplm_head.lex_bi_cnts": head.lex_bi_cnts,
        }
        if eff_skip and hasattr(head, "lex_skip_keys"):
            lex_snap.update(
                {
                    "cplm_head.lex_skip_keys": head.lex_skip_keys,
                    "cplm_head.lex_skip_ids": head.lex_skip_ids,
                    "cplm_head.lex_skip_cnts": head.lex_skip_cnts,
                }
            )
        receipt["lexical_table_sha256"] = compute_lexical_table_sha256(lex_snap)
        receipt["receipt_sha256"] = compute_lexical_receipt_body_sha256(receipt)
    if receipt_path is not None:
        _write_receipt_atomic(Path(receipt_path), receipt)
    return receipt


def sync_dynamic_lexical_buffers(model: Any, state_dict: dict[str, torch.Tensor]) -> None:
    """Re-register dynamic-length `cplm_head.lex_*` / `morph_*` buffers to match ``state_dict`` before `load_state_dict`."""
    head = getattr(model, "cplm_head", None)
    if head is None:
        return
    if bool(getattr(head, "use_novel_lexical_mem", False)) and all(k in state_dict for k in _LEX_BUFFER_KEYS):
        has_skip = bool(getattr(head, "use_skip_bigram", False)) and all(k in state_dict for k in _LEX_SKIP_BUFFER_KEYS)
        head.set_lexical_memory(
            uni_keys=state_dict["cplm_head.lex_uni_keys"],
            uni_ids=state_dict["cplm_head.lex_uni_ids"],
            uni_cnts=state_dict["cplm_head.lex_uni_cnts"],
            bi_keys=state_dict["cplm_head.lex_bi_keys"],
            bi_ids=state_dict["cplm_head.lex_bi_ids"],
            bi_cnts=state_dict["cplm_head.lex_bi_cnts"],
            skip_keys=state_dict["cplm_head.lex_skip_keys"] if has_skip else None,
            skip_ids=state_dict["cplm_head.lex_skip_ids"] if has_skip else None,
            skip_cnts=state_dict["cplm_head.lex_skip_cnts"] if has_skip else None,
        )
    if bool(getattr(head, "use_subword_morphology", False)) and all(k in state_dict for k in _MORPH_BUFFER_KEYS):
        head.set_subword_morphology_csr(
            stem_of_tok=state_dict["cplm_head.morph_stem_of_tok"],
            indptr=state_dict["cplm_head.morph_indptr"],
            members=state_dict["cplm_head.morph_members"],
        )


def _parse_strict_uint(meta: Mapping[str, str], key: str, *, allow_zero: bool = True, max_val: int | None = None) -> int:
    if key not in meta:
        raise ValueError(f"Missing required CPLM lexical metadata key {key!r}")
    raw = meta[key]
    if (
        not isinstance(raw, str)
        or not raw
        or len(raw) > _MAX_INT_DIGITS
        or not raw.isascii()
        or not raw.isdigit()
    ):
        shown = repr(raw[:64]) if isinstance(raw, str) else repr(type(raw).__name__)
        raise ValueError(f"CPLM lexical metadata {key!r} must be a non-negative ASCII integer, got {shown}")
    val = int(raw)
    if not allow_zero and val == 0:
        raise ValueError(f"CPLM lexical metadata {key!r} must be > 0, got {val}")
    if max_val is not None and val > max_val:
        raise ValueError(f"CPLM lexical metadata {key!r} exceeds maximum {max_val}, got {val}")
    return val


def _check_dense_expansion_budget(
    *,
    uni_rows: int,
    bi_rows: int,
    skip_rows: int = 0,
    top_k: int,
    vocab_size: int,
    max_dense_bytes: int,
) -> None:
    if uni_rows > vocab_size:
        raise ValueError(f"CPLM lexical uni_rows ({uni_rows}) exceeds vocab_size ({vocab_size})")
    if bi_rows > vocab_size * vocab_size:
        raise ValueError(f"CPLM lexical bi_rows ({bi_rows}) exceeds vocab_size^2 ({vocab_size * vocab_size})")
    if skip_rows > vocab_size * vocab_size:
        raise ValueError(f"CPLM lexical skip_rows ({skip_rows}) exceeds vocab_size^2 ({vocab_size * vocab_size})")
    # Dense representation stores int64 keys (8 B) + int32 ids (4 B) + float32 cnts (4 B) per slot.
    est_dense_bytes = (uni_rows + bi_rows + skip_rows) * (8 + top_k * 8)
    if est_dense_bytes > max_dense_bytes:
        raise ValueError(
            f"CPLM lexical dense expansion ({est_dense_bytes} bytes) exceeds max_dense_bytes ({max_dense_bytes})"
        )


def _choose_counts_dtype(values: np.ndarray, *, counts_mode: str, table_label: str) -> str:
    """Select lossless safetensors dtype (`U16` | `U32` | `F32`) for strictly positive CSR counts."""
    if counts_mode not in ("auto", "u16", "u32", "f32"):
        raise ValueError(f"Invalid counts_mode {counts_mode!r}; expected 'auto', 'u16', 'u32', or 'f32'")
    if values.size == 0:
        return "U32" if counts_mode == "u32" else ("F32" if counts_mode == "f32" else "U16")
    if np.issubdtype(values.dtype, np.integer):
        v_i64 = values.astype(np.int64, copy=False)
        if bool((v_i64 <= 0).any()):
            raise ValueError(f"CPLM lexical {table_label} CSR counts must be > 0")
        all_exact_int = True
        max_c = int(v_i64.max())
    else:
        v_f64 = values.astype(np.float64, copy=False)
        if not bool(np.isfinite(v_f64).all()) or bool((v_f64 <= 0.0).any()):
            raise ValueError(f"CPLM lexical {table_label} CSR counts must be finite and > 0")
        # float64 represents every integer up to 2**53 exactly (covers full uint32 range).
        all_exact_int = bool(np.all(np.floor(v_f64) == v_f64) and float(v_f64.max()) <= float(1 << 53))
        max_c = int(v_f64.max()) if all_exact_int else -1

    if counts_mode == "f32":
        if all_exact_int and max_c > (1 << 24):
            raise ValueError(
                f"CPLM lexical {table_label} integer count max={max_c} exceeds float32 exact integer limit (2^24)"
            )
        v_f32 = values.astype(np.float32, copy=False)
        if not bool(np.isfinite(v_f32).all()) or bool((v_f32 <= 0.0).any()):
            raise ValueError(f"CPLM lexical {table_label} counts overflow/underflow float32")
        return "F32"
    if counts_mode == "u16":
        if not all_exact_int or max_c > 0xFFFF:
            raise ValueError(
                f"CPLM lexical {table_label} counts cannot be losslessly encoded as uint16 "
                f"(exact_int={all_exact_int}, max={max_c}); use 'auto' or 'u32' fallback."
            )
        return "U16"
    if counts_mode == "u32":
        if not all_exact_int or max_c > 0xFFFFFFFF:
            raise ValueError(
                f"CPLM lexical {table_label} counts cannot be losslessly encoded as uint32 "
                f"(exact_int={all_exact_int}, max={max_c}); use 'auto' or 'f32' fallback."
            )
        return "U32"
    # auto: pick smallest lossless representation, failing closed on exact integers > UINT32_MAX.
    if all_exact_int:
        if max_c <= 0xFFFF:
            return "U16"
        if max_c <= 0xFFFFFFFF:
            return "U32"
        raise ValueError(
            f"CPLM lexical {table_label} integer count max={max_c} exceeds uint32 maximum and cannot be stored losslessly"
        )
    v_f32 = values.astype(np.float32, copy=False)
    if not bool(np.isfinite(v_f32).all()) or bool((v_f32 <= 0.0).any()):
        raise ValueError(f"CPLM lexical {table_label} float counts overflow/underflow float32")
    return "F32"


def _pack_one_dense_table_to_csr(
    *,
    group: str,
    keys_t: torch.Tensor,
    ids_t: torch.Tensor,
    cnts_t: torch.Tensor,
    vocab_size: int,
    top_k: int,
    counts_mode: str,
    uni_keys_dtype: str,
    bi_keys_dtype: str,
    bi_key_shift: int,
    ids_dtype: str,
    score_encoding: str = SCORE_ENCODING_RAW,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, str]:
    """Validate and pack one dense `(keys, ids, cnts)` table into CSR numpy arrays."""
    if keys_t.ndim != 1:
        raise ValueError(f"CPLM lexical {group}_keys must be 1-D, got {tuple(keys_t.shape)}")
    m_in = int(keys_t.numel())
    if ids_t.shape != (m_in, top_k) or cnts_t.shape != (m_in, top_k):
        raise ValueError(
            f"CPLM lexical {group}_ids/{group}_cnts must have shape ({m_in}, {top_k}), "
            f"got {tuple(ids_t.shape)} / {tuple(cnts_t.shape)}"
        )
    if keys_t.is_floating_point() or keys_t.is_complex() or keys_t.dtype == torch.bool:
        raise ValueError(f"CPLM lexical {group}_keys must have an integer dtype, got {keys_t.dtype}")
    if ids_t.is_floating_point() or ids_t.is_complex() or ids_t.dtype == torch.bool:
        raise ValueError(f"CPLM lexical {group}_ids must have an integer dtype, got {ids_t.dtype}")
    if cnts_t.is_complex() or cnts_t.dtype == torch.bool:
        raise ValueError(f"CPLM lexical {group}_cnts must be numeric real dtype, got {cnts_t.dtype}")
    keys_np = keys_t.detach().cpu().to(torch.int64).contiguous().numpy()
    ids_np = ids_t.detach().cpu().to(torch.int64).contiguous().numpy()
    cnts_raw = cnts_t.detach().cpu().contiguous()
    if cnts_raw.is_floating_point():
        cnts_np = cnts_raw.to(torch.float64).numpy()
        if not bool(np.isfinite(cnts_np).all()) or bool((cnts_np < 0.0).any()):
            raise ValueError(f"CPLM lexical {group}_cnts must be finite and non-negative")
    else:
        cnts_np = cnts_raw.to(torch.int64).numpy()
        if bool((cnts_np < 0).any()):
            raise ValueError(f"CPLM lexical {group}_cnts must be non-negative")

    if m_in > 1 and bool((keys_np[1:] <= keys_np[:-1]).any()):
        raise ValueError(f"CPLM lexical {group}_keys must be strictly sorted ascending")

    if group == "uni":
        if m_in > 0 and (int(keys_np[0]) < 0 or int(keys_np[-1]) >= vocab_size):
            raise ValueError(
                f"CPLM lexical uni_keys out of [0, {vocab_size - 1}] range: "
                f"min={int(keys_np[0])}, max={int(keys_np[-1])}"
            )
    else:
        if m_in > 0:
            if bool((keys_np < 0).any()):
                raise ValueError("CPLM lexical bi_keys must be non-negative packed (prev << 32) | cur keys")
            prev_tok = keys_np >> 32
            cur_tok = keys_np & 0xFFFFFFFF
            if bool((prev_tok >= vocab_size).any()) or bool((cur_tok >= vocab_size).any()):
                raise ValueError(
                    f"CPLM lexical bi_keys unpack outside [0, {vocab_size - 1}] vocab range"
                )

    active = cnts_np > 0
    if bool(active.any()):
        active_ids = ids_np[active]
        if int(active_ids.min()) < 0 or int(active_ids.max()) >= vocab_size:
            raise ValueError(
                f"CPLM lexical {group}_ids contain out-of-range token ID for active entry "
                f"(vocab_size={vocab_size}, min={int(active_ids.min())}, max={int(active_ids.max())})"
            )

    row_lens = active.sum(axis=1).astype(np.int64, copy=False)
    keep_rows = row_lens > 0
    kept_keys_i64 = keys_np[keep_rows]
    kept_lens = row_lens[keep_rows]
    kept_active = active[keep_rows]
    kept_ids_2d = ids_np[keep_rows]
    kept_cnts_2d = cnts_np[keep_rows]

    # Check for duplicate active token IDs inside any row (and preserve (-cnt, id) ordering if needed).
    if kept_keys_i64.size > 0 and top_k > 1:
        # Sort row ids with inactive masked to sentinel > vocab_size to detect duplicates in O(M K log K).
        sentinel_ids = np.where(kept_active, kept_ids_2d, vocab_size + np.arange(top_k, dtype=np.int64)[None, :])
        sorted_ids = np.sort(sentinel_ids, axis=1)
        dup_mask = (sorted_ids[:, 1:] == sorted_ids[:, :-1]) & (sorted_ids[:, 1:] < vocab_size)
        if bool(dup_mask.any()):
            bad_row = int(np.nonzero(dup_mask.any(axis=1))[0][0])
            raise ValueError(f"CPLM lexical {group} row {bad_row} contains duplicate candidate token IDs")

    # Flatten active entries in row-major order, ensuring non-active slots are never emitted.
    flat_ids = kept_ids_2d[kept_active]
    flat_cnts = kept_cnts_2d[kept_active]

    indptr_u64 = np.zeros(kept_keys_i64.size + 1, dtype=np.dtype("<u8"))
    if kept_lens.size > 0:
        np.cumsum(kept_lens, dtype=np.uint64, out=indptr_u64[1:])

    # Ensure each row is sorted by (-cnt, id) deterministically.
    if kept_keys_i64.size > 0 and top_k > 1:
        # Fast vectorized check: in each kept row, is every active adjacent pair already ordered (-cnt, id)?
        # Fall back to per-row reorder only for the subset of rows that are out of order.
        row_starts = indptr_u64[:-1]
        row_ends = indptr_u64[1:]
        cnt_ok = np.where(
            kept_active[:, :-1] & kept_active[:, 1:],
            (kept_cnts_2d[:, :-1] > kept_cnts_2d[:, 1:])
            | ((kept_cnts_2d[:, :-1] == kept_cnts_2d[:, 1:]) & (kept_ids_2d[:, :-1] < kept_ids_2d[:, 1:])),
            True,
        )
        # Also ensure no inactive hole precedes an active slot.
        hole_ok = np.where((~kept_active[:, :-1]) & kept_active[:, 1:], False, True)
        bad_rows = np.nonzero(~(cnt_ok & hole_ok).all(axis=1))[0]
        if bad_rows.size > 0:
            for r in bad_rows.tolist():
                s = int(row_starts[r])
                e = int(row_ends[r])
                r_ids = flat_ids[s:e]
                r_cnts = flat_cnts[s:e]
                order = np.lexsort((r_ids, -r_cnts))
                flat_ids[s:e] = r_ids[order]
                flat_cnts[s:e] = r_cnts[order]

    if score_encoding == SCORE_ENCODING_MKN_U16:
        if counts_mode == "u32":
            raise ValueError("score_encoding='mkn_u16_v1' requires U16 log2 fixed-point counts (incompatible with csr_u32)")
        cnts_out = encode_mkn_u16(flat_cnts, group)
        cnts_st_dtype = "U16"
        # Re-order rows canonically by (-u16_code, id) if ties/rounding shifted order.
        if kept_keys_i64.size > 0 and top_k > 1:
            row_starts = indptr_u64[:-1]
            row_ends = indptr_u64[1:]
            for r in range(kept_keys_i64.size):
                s = int(row_starts[r])
                e = int(row_ends[r])
                if e - s > 1:
                    r_ids = flat_ids[s:e]
                    r_codes = cnts_out[s:e]
                    order = np.lexsort((r_ids, -r_codes.astype(np.int64)))
                    flat_ids[s:e] = r_ids[order]
                    cnts_out[s:e] = r_codes[order]
    else:
        cnts_st_dtype = _choose_counts_dtype(flat_cnts, counts_mode=counts_mode, table_label=group)
        cnts_out = flat_cnts.astype(_ST_DTYPE_TO_NUMPY[cnts_st_dtype], copy=False)
    if group == "uni":
        keys_out = kept_keys_i64.astype(_ST_DTYPE_TO_NUMPY[uni_keys_dtype], copy=False)
    else:
        if bi_key_shift == 16:
            repacked = ((kept_keys_i64 >> 32) << 16) | (kept_keys_i64 & 0xFFFF)
        else:
            repacked = kept_keys_i64
        if repacked.size > 1 and bool((repacked[1:] <= repacked[:-1]).any()):
            raise ValueError(f"CPLM lexical {group}_keys not strictly sorted after shift={bi_key_shift} packing")
        keys_out = repacked.astype(_ST_DTYPE_TO_NUMPY[bi_keys_dtype], copy=False)

    ids_out = flat_ids.astype(_ST_DTYPE_TO_NUMPY[ids_dtype], copy=False)
    return keys_out, indptr_u64, ids_out, cnts_out, cnts_st_dtype


def encode_lexical_tables_csr(
    *,
    uni_keys: torch.Tensor,
    uni_ids: torch.Tensor,
    uni_cnts: torch.Tensor,
    bi_keys: torch.Tensor,
    bi_ids: torch.Tensor,
    bi_cnts: torch.Tensor,
    vocab_size: int,
    top_k: int,
    counts_mode: str = "auto",
    skip_keys: torch.Tensor | None = None,
    skip_ids: torch.Tensor | None = None,
    skip_cnts: torch.Tensor | None = None,
    score_encoding: str = SCORE_ENCODING_RAW,
) -> tuple[dict[str, torch.Tensor], dict[str, str]]:
    """Encode dense CPLM lexical tables into lossless Sparse CSR v1 safetensors tensors + metadata.

    Automatically uses compact `U16` token IDs and `U16` keys/counts when lossless (`vocab_size <= 65536`,
    counts in `[1, 65535]`), automatically promoting counts per table to `U32` (or `F32` for non-integer
    or `> UINT32_MAX` values) so zero counts are ever clipped. When ``score_encoding="mkn_u16_v1"``,
    encodes positive MKN scores onto the exact ``U16`` log2 fixed-point grid.
    """
    if score_encoding not in (SCORE_ENCODING_RAW, SCORE_ENCODING_MKN_U16):
        raise ValueError(
            f"Unsupported score_encoding {score_encoding!r}; expected {SCORE_ENCODING_RAW!r} or {SCORE_ENCODING_MKN_U16!r}"
        )
    has_skip_args = (skip_keys is not None, skip_ids is not None, skip_cnts is not None)
    if any(has_skip_args) and not all(has_skip_args):
        raise ValueError("skip_keys, skip_ids, and skip_cnts must all be provided together or all be None")
    include_skip = all(has_skip_args)
    if isinstance(vocab_size, bool) or not isinstance(vocab_size, int) or vocab_size < 1:
        raise ValueError(f"vocab_size must be a positive int, got {vocab_size!r}")
    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 1 or top_k > 256:
        raise ValueError(f"top_k must be an int in [1, 256], got {top_k!r}")
    if vocab_size > _MAX_VOCAB_SIZE:
        raise ValueError(f"vocab_size={vocab_size} exceeds INT32_MAX ({_MAX_VOCAB_SIZE}) supported by CSR v1")

    if vocab_size <= 0x10000:
        uni_keys_dtype = "U16"
        bi_keys_dtype = "U32"
        bi_key_shift = 16
        ids_dtype = "U16"
    else:
        uni_keys_dtype = "U32"
        bi_keys_dtype = "I64"
        bi_key_shift = 32
        ids_dtype = "U32"

    u_k, u_ip_u64, u_i, u_c, u_cnt_dt = _pack_one_dense_table_to_csr(
        group="uni",
        keys_t=uni_keys,
        ids_t=uni_ids,
        cnts_t=uni_cnts,
        vocab_size=vocab_size,
        top_k=top_k,
        counts_mode=counts_mode,
        uni_keys_dtype=uni_keys_dtype,
        bi_keys_dtype=bi_keys_dtype,
        bi_key_shift=bi_key_shift,
        ids_dtype=ids_dtype,
        score_encoding=score_encoding,
    )
    b_k, b_ip_u64, b_i, b_c, b_cnt_dt = _pack_one_dense_table_to_csr(
        group="bi",
        keys_t=bi_keys,
        ids_t=bi_ids,
        cnts_t=bi_cnts,
        vocab_size=vocab_size,
        top_k=top_k,
        counts_mode=counts_mode,
        uni_keys_dtype=uni_keys_dtype,
        bi_keys_dtype=bi_keys_dtype,
        bi_key_shift=bi_key_shift,
        ids_dtype=ids_dtype,
        score_encoding=score_encoding,
    )
    s_k = s_ip_u64 = s_i = s_c = None
    s_cnt_dt = ""
    if include_skip:
        assert skip_keys is not None and skip_ids is not None and skip_cnts is not None
        s_k, s_ip_u64, s_i, s_c, s_cnt_dt = _pack_one_dense_table_to_csr(
            group="skip",
            keys_t=skip_keys,
            ids_t=skip_ids,
            cnts_t=skip_cnts,
            vocab_size=vocab_size,
            top_k=top_k,
            counts_mode=counts_mode,
            uni_keys_dtype=uni_keys_dtype,
            bi_keys_dtype=bi_keys_dtype,
            bi_key_shift=bi_key_shift,
            ids_dtype=ids_dtype,
            score_encoding=score_encoding,
        )

    if u_k.size == 0 and b_k.size == 0 and (not include_skip or s_k is None or s_k.size == 0):
        raise ValueError("Cannot encode empty CPLM lexical memory: all tables have 0 active rows")

    max_nnz = max(int(u_i.size), int(b_i.size), int(s_i.size) if s_i is not None else 0)
    indptr_dtype = "U32" if max_nnz <= 0xFFFFFFFF else "U64"
    ip_np_dt = _ST_DTYPE_TO_NUMPY[indptr_dtype]
    u_ip = u_ip_u64.astype(ip_np_dt, copy=False)
    b_ip = b_ip_u64.astype(ip_np_dt, copy=False)

    # Create contiguous PyTorch tensors backed by copied numpy buffers (safe for safetensors.torch.save_file).
    csr_tensors: dict[str, torch.Tensor] = {
        "cplm_head.lex_uni_keys": torch.from_numpy(np.ascontiguousarray(u_k)),
        "cplm_head.lex_uni_indptr": torch.from_numpy(np.ascontiguousarray(u_ip)),
        "cplm_head.lex_uni_ids": torch.from_numpy(np.ascontiguousarray(u_i)),
        "cplm_head.lex_uni_cnts": torch.from_numpy(np.ascontiguousarray(u_c)),
        "cplm_head.lex_bi_keys": torch.from_numpy(np.ascontiguousarray(b_k)),
        "cplm_head.lex_bi_indptr": torch.from_numpy(np.ascontiguousarray(b_ip)),
        "cplm_head.lex_bi_ids": torch.from_numpy(np.ascontiguousarray(b_i)),
        "cplm_head.lex_bi_cnts": torch.from_numpy(np.ascontiguousarray(b_c)),
    }
    csr_meta: dict[str, str] = {
        "orrery_cplm_lex_format": LEX_FORMAT_CSR_V1,
        "orrery_cplm_lex_score_encoding": score_encoding,
        "orrery_cplm_lex_vocab_size": str(vocab_size),
        "orrery_cplm_lexical_top_k": str(top_k),
        "orrery_cplm_lex_uni_rows": str(int(u_k.size)),
        "orrery_cplm_lex_bi_rows": str(int(b_k.size)),
        "orrery_cplm_lex_uni_nnz": str(int(u_i.size)),
        "orrery_cplm_lex_bi_nnz": str(int(b_i.size)),
        "orrery_cplm_lex_uni_keys_dtype": uni_keys_dtype,
        "orrery_cplm_lex_bi_keys_dtype": bi_keys_dtype,
        "orrery_cplm_lex_bi_key_shift": str(bi_key_shift),
        "orrery_cplm_lex_indptr_dtype": indptr_dtype,
        "orrery_cplm_lex_ids_dtype": ids_dtype,
        "orrery_cplm_lex_uni_cnts_dtype": u_cnt_dt,
        "orrery_cplm_lex_bi_cnts_dtype": b_cnt_dt,
    }
    if score_encoding == SCORE_ENCODING_MKN_U16:
        csr_meta["orrery_cplm_use_mkn_backoff"] = "1"
    if include_skip and s_k is not None and s_ip_u64 is not None and s_i is not None and s_c is not None:
        s_ip = s_ip_u64.astype(ip_np_dt, copy=False)
        csr_tensors.update(
            {
                "cplm_head.lex_skip_keys": torch.from_numpy(np.ascontiguousarray(s_k)),
                "cplm_head.lex_skip_indptr": torch.from_numpy(np.ascontiguousarray(s_ip)),
                "cplm_head.lex_skip_ids": torch.from_numpy(np.ascontiguousarray(s_i)),
                "cplm_head.lex_skip_cnts": torch.from_numpy(np.ascontiguousarray(s_c)),
            }
        )
        csr_meta.update(
            {
                "orrery_cplm_lex_skip_rows": str(int(s_k.size)),
                "orrery_cplm_lex_skip_nnz": str(int(s_i.size)),
                "orrery_cplm_lex_skip_keys_dtype": bi_keys_dtype,
                "orrery_cplm_lex_skip_key_shift": str(bi_key_shift),
                "orrery_cplm_lex_skip_cnts_dtype": s_cnt_dt,
            }
        )
    return csr_tensors, csr_meta


def _validate_and_unpack_one_csr_table(
    *,
    group: str,
    keys_t: torch.Tensor,
    indptr_t: torch.Tensor,
    ids_t: torch.Tensor,
    cnts_t: torch.Tensor,
    expected_rows: int,
    expected_nnz: int,
    expected_keys_dtype: str,
    expected_indptr_dtype: str,
    expected_ids_dtype: str,
    expected_cnts_dtype: str,
    bi_key_shift: int,
    vocab_size: int,
    top_k: int,
    score_encoding: str = SCORE_ENCODING_RAW,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fail-closed validation and lossless expansion of one CSR lexical table into dense PyTorch tensors."""
    for suffix, t, exp_dt in (
        ("keys", keys_t, expected_keys_dtype),
        ("indptr", indptr_t, expected_indptr_dtype),
        ("ids", ids_t, expected_ids_dtype),
        ("cnts", cnts_t, expected_cnts_dtype),
    ):
        if t.ndim != 1:
            raise ValueError(f"CPLM CSR {group}_{suffix} must be 1-D, got shape {tuple(t.shape)}")
        got_dt = _TORCH_TO_ST_DTYPE.get(t.dtype)
        if got_dt != exp_dt:
            raise ValueError(
                f"CPLM CSR {group}_{suffix} dtype mismatch: metadata says {exp_dt}, tensor is {t.dtype}"
            )

    if int(keys_t.numel()) != expected_rows:
        raise ValueError(
            f"CPLM CSR {group}_keys length mismatch: metadata says {expected_rows}, got {int(keys_t.numel())}"
        )
    if int(indptr_t.numel()) != expected_rows + 1:
        raise ValueError(
            f"CPLM CSR {group}_indptr length mismatch: expected {expected_rows + 1}, got {int(indptr_t.numel())}"
        )
    if int(ids_t.numel()) != expected_nnz or int(cnts_t.numel()) != expected_nnz:
        raise ValueError(
            f"CPLM CSR {group}_ids/{group}_cnts length mismatch: metadata nnz={expected_nnz}, "
            f"got ids={int(ids_t.numel())}, cnts={int(cnts_t.numel())}"
        )

    # Convert to numpy via unsigned-safe dtypes (torch.uint16/uint32/uint64 match numpy directly).
    np_keys = keys_t.detach().cpu().contiguous().numpy()
    np_ip = indptr_t.detach().cpu().contiguous().numpy().astype(np.uint64, copy=False)
    np_ids = ids_t.detach().cpu().contiguous().numpy().astype(np.int64, copy=False)
    np_cnts_raw = cnts_t.detach().cpu().contiguous().numpy()

    if int(np_ip[0]) != 0:
        raise ValueError(f"CPLM CSR {group}_indptr[0] must be 0, got {int(np_ip[0])}")
    if int(np_ip[-1]) != expected_nnz:
        raise ValueError(
            f"CPLM CSR {group}_indptr[-1] must equal nnz ({expected_nnz}), got {int(np_ip[-1])}"
        )
    if expected_rows > 0:
        if bool((np_ip[1:] < np_ip[:-1]).any()):
            raise ValueError(f"CPLM CSR {group}_indptr must be monotonically non-decreasing")
        row_lens = np_ip[1:] - np_ip[:-1]
        if int(row_lens.min()) == 0:
            raise ValueError(f"CPLM CSR {group} contains empty row (row_len == 0)")
        if int(row_lens.max()) > top_k:
            raise ValueError(
                f"CPLM CSR {group} row length {int(row_lens.max())} exceeds top_k={top_k}"
            )
    else:
        row_lens = np.empty(0, dtype=np.uint64)

    if expected_keys_dtype == "I64" and expected_rows > 0 and bool((np_keys < 0).any()):
        raise ValueError(f"CPLM CSR {group}_keys contains negative I64 key")
    if expected_rows > 1 and bool((np_keys[1:] <= np_keys[:-1]).any()):
        raise ValueError(f"CPLM CSR {group}_keys must be strictly sorted ascending")

    if group == "uni":
        keys_i64 = np_keys.astype(np.int64, copy=False)
        if expected_rows > 0 and (int(keys_i64[0]) < 0 or int(keys_i64[-1]) >= vocab_size):
            raise ValueError(
                f"CPLM CSR uni_keys out of [0, {vocab_size - 1}] range: "
                f"min={int(keys_i64[0])}, max={int(keys_i64[-1])}"
            )
    else:
        keys_u64 = np_keys.astype(np.uint64, copy=False)
        if bi_key_shift == 16:
            prev_tok = (keys_u64 >> np.uint64(16)).astype(np.int64)
            cur_tok = (keys_u64 & np.uint64(0xFFFF)).astype(np.int64)
        else:
            prev_tok = (keys_u64 >> np.uint64(32)).astype(np.int64)
            cur_tok = (keys_u64 & np.uint64(0xFFFFFFFF)).astype(np.int64)
        if expected_rows > 0 and (
            int(prev_tok.min()) < 0
            or int(prev_tok.max()) >= vocab_size
            or int(cur_tok.min()) < 0
            or int(cur_tok.max()) >= vocab_size
        ):
            raise ValueError(f"CPLM CSR bi_keys unpack outside [0, {vocab_size - 1}] vocab range")
        keys_i64 = (prev_tok << 32) | cur_tok

    if expected_nnz > 0:
        if int(np_ids.min()) < 0 or int(np_ids.max()) >= vocab_size:
            raise ValueError(
                f"CPLM CSR {group}_ids out of [0, {vocab_size - 1}] range: "
                f"min={int(np_ids.min())}, max={int(np_ids.max())}"
            )
        if score_encoding == SCORE_ENCODING_MKN_U16:
            if expected_cnts_dtype != "U16":
                raise ValueError(
                    f"CPLM CSR {group}_cnts must be U16 under score_encoding={SCORE_ENCODING_MKN_U16!r}, got {expected_cnts_dtype!r}"
                )
            if bool((np_cnts_raw == 0).any()):
                raise ValueError(f"CPLM CSR {group}_cnts (MKN_U16) codes must be in [1, 65535]")
            np_cnts_f32 = decode_mkn_u16(np_cnts_raw, group)
        elif expected_cnts_dtype == "F32":
            np_cnts_f64 = np_cnts_raw.astype(np.float64, copy=False)
            if not bool(np.isfinite(np_cnts_f64).all()) or bool((np_cnts_f64 <= 0.0).any()):
                raise ValueError(f"CPLM CSR {group}_cnts (F32) must be finite and > 0")
            np_cnts_f32 = np_cnts_raw.astype(np.float32, copy=False)
        else:
            if bool((np_cnts_raw == 0).any()):
                raise ValueError(f"CPLM CSR {group}_cnts ({expected_cnts_dtype}) must be strictly > 0")
            np_cnts_f32 = np_cnts_raw.astype(np.float32)
    else:
        np_cnts_f32 = np.empty(0, dtype=np.float32)

    if expected_rows == 0:
        return (
            torch.empty(0, dtype=torch.int64),
            torch.empty((0, top_k), dtype=torch.int32),
            torch.empty((0, top_k), dtype=torch.float32),
        )

    dense_ids = np.full((expected_rows, top_k), vocab_size, dtype=np.int32)
    dense_cnts = np.zeros((expected_rows, top_k), dtype=np.float32)
    if expected_nnz > 0:
        row_idx = np.repeat(np.arange(expected_rows, dtype=np.int64), row_lens.astype(np.int64, copy=False))
        col_idx = np.arange(expected_nnz, dtype=np.int64) - np.repeat(
            np_ip[:-1].astype(np.int64, copy=False), row_lens.astype(np.int64, copy=False)
        )
        # Validate canonical per-row (-cnt, id) ordering fail-closed.
        if expected_nnz > 1:
            same_row = row_idx[1:] == row_idx[:-1]
            cnt_cmp = np_cnts_raw if expected_cnts_dtype != "F32" else np_cnts_f32
            order_ok = (cnt_cmp[1:] < cnt_cmp[:-1]) | (
                (cnt_cmp[1:] == cnt_cmp[:-1]) & (np_ids[1:] > np_ids[:-1])
            )
            bad_order = same_row & (~order_ok)
            if bool(bad_order.any()):
                bad_pos = int(np.nonzero(bad_order)[0][0])
                raise ValueError(
                    f"CPLM CSR {group} row {int(row_idx[bad_pos])} entries must be sorted by (-cnt, id)"
                )
        dense_ids[row_idx, col_idx] = np_ids.astype(np.int32, copy=False)
        dense_cnts[row_idx, col_idx] = np_cnts_f32
        if top_k > 1:
            # Fail closed on duplicate candidate token IDs within any single row.
            sentinel = np.where(dense_cnts > 0.0, dense_ids.astype(np.int64), vocab_size + np.arange(top_k, dtype=np.int64)[None, :])
            s_ids = np.sort(sentinel, axis=1)
            dup = (s_ids[:, 1:] == s_ids[:, :-1]) & (s_ids[:, 1:] < vocab_size)
            if bool(dup.any()):
                bad_row = int(np.nonzero(dup.any(axis=1))[0][0])
                raise ValueError(f"CPLM CSR {group} row {bad_row} contains duplicate candidate token IDs")

    return (
        torch.from_numpy(np.ascontiguousarray(keys_i64, dtype=np.int64)),
        torch.from_numpy(np.ascontiguousarray(dense_ids, dtype=np.int32)),
        torch.from_numpy(np.ascontiguousarray(dense_cnts, dtype=np.float32)),
    )


def _validate_lexical_feature_metadata(
    metadata: Mapping[str, str],
    *,
    lex_fmt: str | None,
    score_encoding: str,
    label: str,
) -> None:
    """Enforce cross-repo Wave-14 lane08 feature/encoding/provenance metadata invariants."""
    dirichlet_flag = metadata.get("orrery_cplm_use_dirichlet_backoff")
    mkn_flag = metadata.get("orrery_cplm_use_mkn_backoff")
    skip_flag = metadata.get("orrery_cplm_use_skip_bigram")
    morph_flag = metadata.get("orrery_cplm_use_subword_morphology")

    # Ranks 2 & 3: dense_v1 does not support MKN backoff, skip-bigram, or subword morphology.
    if lex_fmt == LEX_FORMAT_DENSE_V1 and (
        mkn_flag == "1"
        or skip_flag == "1"
        or morph_flag == "1"
        or score_encoding == SCORE_ENCODING_MKN_U16
    ):
        raise ValueError(
            f"{label} declares orrery_cplm_lex_format={LEX_FORMAT_DENSE_V1!r} which does not support "
            "use_mkn_backoff, use_skip_bigram, or use_subword_morphology (use 'csr_v1' or 'rans_v1')"
        )

    # Ranks 7, 13, 14 + strict binary flag check (Rank 26 alignment).
    if mkn_flag not in (None, "", "0", "1"):
        shown = repr(str(mkn_flag)[:64])
        raise ValueError(f"{label} has invalid orrery_cplm_use_mkn_backoff={shown} (expected '0' or '1')")
    if dirichlet_flag == "1" and mkn_flag == "1":
        raise ValueError(
            f"{label} declares both orrery_cplm_use_dirichlet_backoff=1 and "
            "orrery_cplm_use_mkn_backoff=1 (mutually exclusive)"
        )
    if mkn_flag == "1" and score_encoding != SCORE_ENCODING_MKN_U16:
        raise ValueError(
            f"{label} declares orrery_cplm_use_mkn_backoff=1 but score_encoding={score_encoding!r} "
            f"(expected {SCORE_ENCODING_MKN_U16!r})"
        )
    if score_encoding == SCORE_ENCODING_MKN_U16 and mkn_flag != "1":
        shown = repr(str(mkn_flag)[:64]) if mkn_flag is not None else "None"
        raise ValueError(
            f"{label} declares score_encoding={SCORE_ENCODING_MKN_U16!r} but "
            f"orrery_cplm_use_mkn_backoff={shown} (expected '1')"
        )

    # Rank 25: reject negative tokens_read and non-positive min_count in optional provenance metadata.
    if "orrery_cplm_lex_tokens_read" in metadata:
        _parse_strict_uint(metadata, "orrery_cplm_lex_tokens_read", allow_zero=True)
    if "orrery_cplm_lex_min_count" in metadata:
        _parse_strict_uint(metadata, "orrery_cplm_lex_min_count", allow_zero=False)


def decode_lexical_tables_csr(
    tensors: Mapping[str, torch.Tensor],
    metadata: Mapping[str, str],
    *,
    expected_vocab_size: int | None = None,
    expected_top_k: int | None = None,
    max_dense_bytes: int = _MAX_DENSE_BYTES,
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """Validate and decode Sparse CSR v1 tensors + metadata back to exact dense CPLM buffers."""
    fmt = metadata.get("orrery_cplm_lex_format")
    if fmt != LEX_FORMAT_CSR_V1:
        shown = repr(fmt[:64]) if isinstance(fmt, str) else repr(type(fmt).__name__)
        raise ValueError(f"Expected orrery_cplm_lex_format={LEX_FORMAT_CSR_V1!r}, got {shown}")
    if "orrery_cplm_lex_overlap_detected" in metadata:
        ov = metadata["orrery_cplm_lex_overlap_detected"]
        if ov != "0":
            shown = repr(ov[:64]) if isinstance(ov, str) else repr(type(ov).__name__)
            raise ValueError(f"Refusing CPLM lexical sidecar with overlap_detected={shown}")

    vocab_size = _parse_strict_uint(metadata, "orrery_cplm_lex_vocab_size", allow_zero=False, max_val=_MAX_VOCAB_SIZE)
    if expected_vocab_size is not None and vocab_size != int(expected_vocab_size):
        raise ValueError(
            f"CPLM CSR vocab_size mismatch: metadata={vocab_size}, expected={expected_vocab_size}"
        )
    top_k = _parse_strict_uint(metadata, "orrery_cplm_lexical_top_k", allow_zero=False, max_val=256)
    if expected_top_k is not None and top_k != int(expected_top_k):
        raise ValueError(f"CPLM CSR lexical_top_k mismatch: metadata={top_k}, expected={expected_top_k}")

    score_encoding = metadata.get("orrery_cplm_lex_score_encoding", SCORE_ENCODING_RAW)
    if score_encoding not in (SCORE_ENCODING_RAW, SCORE_ENCODING_MKN_U16):
        shown = repr(score_encoding[:64]) if isinstance(score_encoding, str) else repr(type(score_encoding).__name__)
        raise ValueError(f"Unsupported orrery_cplm_lex_score_encoding={shown}")
    _validate_lexical_feature_metadata(
        metadata,
        lex_fmt=fmt,
        score_encoding=score_encoding,
        label="CPLM CSR sidecar",
    )

    has_skip_meta = any(k.startswith("orrery_cplm_lex_skip_") for k in metadata)
    has_skip_tensors = any(k in tensors for k in _LEX_SKIP_CSR_KEYS)
    if metadata.get("orrery_cplm_use_skip_bigram") == "1" and not (has_skip_meta and has_skip_tensors):
        raise ValueError("CPLM CSR sidecar declares orrery_cplm_use_skip_bigram=1 but skip table tensors/metadata are missing")
    if metadata.get("orrery_cplm_use_skip_bigram") == "0" and (has_skip_meta or has_skip_tensors):
        raise ValueError("CPLM CSR sidecar declares orrery_cplm_use_skip_bigram=0 but unexpected skip table data is present")
    include_skip = has_skip_meta or has_skip_tensors
    if include_skip and not (has_skip_meta and has_skip_tensors):
        raise ValueError("CPLM CSR sidecar has partial skip table metadata/tensors")

    uni_rows = _parse_strict_uint(metadata, "orrery_cplm_lex_uni_rows")
    bi_rows = _parse_strict_uint(metadata, "orrery_cplm_lex_bi_rows")
    uni_nnz = _parse_strict_uint(metadata, "orrery_cplm_lex_uni_nnz")
    bi_nnz = _parse_strict_uint(metadata, "orrery_cplm_lex_bi_nnz")
    skip_rows = _parse_strict_uint(metadata, "orrery_cplm_lex_skip_rows") if include_skip else 0
    skip_nnz = _parse_strict_uint(metadata, "orrery_cplm_lex_skip_nnz") if include_skip else 0
    if uni_rows == 0 and bi_rows == 0 and skip_rows == 0:
        raise ValueError("CPLM CSR sidecar has all lexical tables empty (0 rows)")
    _check_dense_expansion_budget(
        uni_rows=uni_rows,
        bi_rows=bi_rows,
        skip_rows=skip_rows,
        top_k=top_k,
        vocab_size=vocab_size,
        max_dense_bytes=max_dense_bytes,
    )
    if uni_nnz < uni_rows or uni_nnz > uni_rows * top_k:
        raise ValueError(f"CPLM CSR uni_nnz={uni_nnz} out of valid [{uni_rows}, {uni_rows * top_k}] range")
    if bi_nnz < bi_rows or bi_nnz > bi_rows * top_k:
        raise ValueError(f"CPLM CSR bi_nnz={bi_nnz} out of valid [{bi_rows}, {bi_rows * top_k}] range")
    if include_skip and (skip_nnz < skip_rows or skip_nnz > skip_rows * top_k):
        raise ValueError(f"CPLM CSR skip_nnz={skip_nnz} out of valid [{skip_rows}, {skip_rows * top_k}] range")

    uni_keys_dtype = metadata.get("orrery_cplm_lex_uni_keys_dtype", "")
    bi_keys_dtype = metadata.get("orrery_cplm_lex_bi_keys_dtype", "")
    indptr_dtype = metadata.get("orrery_cplm_lex_indptr_dtype", "")
    ids_dtype = metadata.get("orrery_cplm_lex_ids_dtype", "")
    uni_cnts_dtype = metadata.get("orrery_cplm_lex_uni_cnts_dtype", "")
    bi_cnts_dtype = metadata.get("orrery_cplm_lex_bi_cnts_dtype", "")
    bi_key_shift = _parse_strict_uint(metadata, "orrery_cplm_lex_bi_key_shift", allow_zero=False)

    if uni_keys_dtype not in ("U16", "U32", "I64"):
        raise ValueError(f"Invalid orrery_cplm_lex_uni_keys_dtype: {uni_keys_dtype!r}")
    if bi_keys_dtype not in ("U32", "I64"):
        raise ValueError(f"Invalid orrery_cplm_lex_bi_keys_dtype: {bi_keys_dtype!r}")
    if indptr_dtype not in ("U32", "U64"):
        raise ValueError(f"Invalid orrery_cplm_lex_indptr_dtype: {indptr_dtype!r}")
    if ids_dtype not in ("U16", "U32"):
        raise ValueError(f"Invalid orrery_cplm_lex_ids_dtype: {ids_dtype!r}")
    if uni_cnts_dtype not in ("U16", "U32", "F32"):
        raise ValueError(f"Invalid orrery_cplm_lex_uni_cnts_dtype: {uni_cnts_dtype!r}")
    if bi_cnts_dtype not in ("U16", "U32", "F32"):
        raise ValueError(f"Invalid orrery_cplm_lex_bi_cnts_dtype: {bi_cnts_dtype!r}")
    if (bi_key_shift == 16 and (bi_keys_dtype != "U32" or vocab_size > 0x10000)) or (
        bi_key_shift == 32 and bi_keys_dtype != "I64"
    ) or bi_key_shift not in (16, 32):
        raise ValueError(
            f"Incompatible bi_key_shift={bi_key_shift}, bi_keys_dtype={bi_keys_dtype!r}, vocab_size={vocab_size}"
        )
    if ids_dtype == "U16" and vocab_size > 0x10000:
        raise ValueError(f"Incompatible ids_dtype='U16' for vocab_size={vocab_size} > 65536")
    if uni_keys_dtype == "U16" and vocab_size > 0x10000:
        raise ValueError(f"Incompatible uni_keys_dtype='U16' for vocab_size={vocab_size} > 65536")

    expected_keys = (*_LEX_CSR_KEYS, *_LEX_SKIP_CSR_KEYS) if include_skip else _LEX_CSR_KEYS
    for req_k in expected_keys:
        if req_k not in tensors:
            raise ValueError(f"CPLM CSR sidecar missing required tensor {req_k!r}")
    extra_lex = sorted(k for k in tensors if k.startswith("cplm_head.lex_") and k not in expected_keys)
    if extra_lex:
        raise ValueError(f"CPLM CSR sidecar contains unexpected lexical tensors: {extra_lex}")

    u_k, u_i, u_c = _validate_and_unpack_one_csr_table(
        group="uni",
        keys_t=tensors["cplm_head.lex_uni_keys"],
        indptr_t=tensors["cplm_head.lex_uni_indptr"],
        ids_t=tensors["cplm_head.lex_uni_ids"],
        cnts_t=tensors["cplm_head.lex_uni_cnts"],
        expected_rows=uni_rows,
        expected_nnz=uni_nnz,
        expected_keys_dtype=uni_keys_dtype,
        expected_indptr_dtype=indptr_dtype,
        expected_ids_dtype=ids_dtype,
        expected_cnts_dtype=uni_cnts_dtype,
        bi_key_shift=bi_key_shift,
        vocab_size=vocab_size,
        top_k=top_k,
        score_encoding=score_encoding,
    )
    b_k, b_i, b_c = _validate_and_unpack_one_csr_table(
        group="bi",
        keys_t=tensors["cplm_head.lex_bi_keys"],
        indptr_t=tensors["cplm_head.lex_bi_indptr"],
        ids_t=tensors["cplm_head.lex_bi_ids"],
        cnts_t=tensors["cplm_head.lex_bi_cnts"],
        expected_rows=bi_rows,
        expected_nnz=bi_nnz,
        expected_keys_dtype=bi_keys_dtype,
        expected_indptr_dtype=indptr_dtype,
        expected_ids_dtype=ids_dtype,
        expected_cnts_dtype=bi_cnts_dtype,
        bi_key_shift=bi_key_shift,
        vocab_size=vocab_size,
        top_k=top_k,
        score_encoding=score_encoding,
    )

    dense = {
        "cplm_head.lex_uni_keys": u_k,
        "cplm_head.lex_uni_ids": u_i,
        "cplm_head.lex_uni_cnts": u_c,
        "cplm_head.lex_bi_keys": b_k,
        "cplm_head.lex_bi_ids": b_i,
        "cplm_head.lex_bi_cnts": b_c,
    }
    info: dict[str, Any] = {
        "format": LEX_FORMAT_CSR_V1,
        "score_encoding": score_encoding,
        "vocab_size": vocab_size,
        "top_k": top_k,
        "uni_rows": uni_rows,
        "bi_rows": bi_rows,
        "uni_nnz": uni_nnz,
        "bi_nnz": bi_nnz,
        "uni_keys_dtype": uni_keys_dtype,
        "bi_keys_dtype": bi_keys_dtype,
        "bi_key_shift": bi_key_shift,
        "indptr_dtype": indptr_dtype,
        "ids_dtype": ids_dtype,
        "uni_cnts_dtype": uni_cnts_dtype,
        "bi_cnts_dtype": bi_cnts_dtype,
    }
    if include_skip:
        skip_keys_dtype = metadata.get("orrery_cplm_lex_skip_keys_dtype", "")
        skip_cnts_dtype = metadata.get("orrery_cplm_lex_skip_cnts_dtype", "")
        skip_key_shift = _parse_strict_uint(metadata, "orrery_cplm_lex_skip_key_shift", allow_zero=False)
        if skip_keys_dtype not in ("U32", "I64"):
            raise ValueError(f"Invalid orrery_cplm_lex_skip_keys_dtype: {skip_keys_dtype!r}")
        if skip_cnts_dtype not in ("U16", "U32", "F32"):
            raise ValueError(f"Invalid orrery_cplm_lex_skip_cnts_dtype: {skip_cnts_dtype!r}")
        if (skip_key_shift == 16 and (skip_keys_dtype != "U32" or vocab_size > 0x10000)) or (
            skip_key_shift == 32 and skip_keys_dtype != "I64"
        ) or skip_key_shift not in (16, 32):
            raise ValueError(
                f"Incompatible skip_key_shift={skip_key_shift}, skip_keys_dtype={skip_keys_dtype!r}, vocab_size={vocab_size}"
            )
        s_k, s_i, s_c = _validate_and_unpack_one_csr_table(
            group="skip",
            keys_t=tensors["cplm_head.lex_skip_keys"],
            indptr_t=tensors["cplm_head.lex_skip_indptr"],
            ids_t=tensors["cplm_head.lex_skip_ids"],
            cnts_t=tensors["cplm_head.lex_skip_cnts"],
            expected_rows=skip_rows,
            expected_nnz=skip_nnz,
            expected_keys_dtype=skip_keys_dtype,
            expected_indptr_dtype=indptr_dtype,
            expected_ids_dtype=ids_dtype,
            expected_cnts_dtype=skip_cnts_dtype,
            bi_key_shift=skip_key_shift,
            vocab_size=vocab_size,
            top_k=top_k,
            score_encoding=score_encoding,
        )
        dense.update(
            {
                "cplm_head.lex_skip_keys": s_k,
                "cplm_head.lex_skip_ids": s_i,
                "cplm_head.lex_skip_cnts": s_c,
            }
        )
        info.update(
            {
                "skip_rows": skip_rows,
                "skip_nnz": skip_nnz,
                "skip_keys_dtype": skip_keys_dtype,
                "skip_key_shift": skip_key_shift,
                "skip_cnts_dtype": skip_cnts_dtype,
            }
        )
    return dense, info


def _validate_dense_lexical_tables(
    tensors: Mapping[str, torch.Tensor],
    metadata: Mapping[str, str],
    *,
    expected_vocab_size: int | None = None,
    expected_top_k: int | None = None,
    max_dense_bytes: int = _MAX_DENSE_BYTES,
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """Backward-compatible fail-closed validator for legacy/dense `.cplm.safetensors` lexical tables."""
    if "orrery_cplm_lex_overlap_detected" in metadata:
        ov = metadata["orrery_cplm_lex_overlap_detected"]
        if ov != "0":
            shown = repr(ov[:64]) if isinstance(ov, str) else repr(type(ov).__name__)
            raise ValueError(f"Refusing CPLM lexical sidecar with overlap_detected={shown}")
    score_encoding = metadata.get("orrery_cplm_lex_score_encoding", SCORE_ENCODING_RAW)
    if score_encoding not in (SCORE_ENCODING_RAW, SCORE_ENCODING_MKN_U16):
        shown = repr(score_encoding[:64]) if isinstance(score_encoding, str) else repr(type(score_encoding).__name__)
        raise ValueError(f"Unsupported orrery_cplm_lex_score_encoding={shown}")
    _validate_lexical_feature_metadata(
        metadata,
        lex_fmt=metadata.get("orrery_cplm_lex_format"),
        score_encoding=score_encoding,
        label="Dense CPLM lexical sidecar",
    )
    has_skip_tensors = any(k in tensors for k in _LEX_SKIP_BUFFER_KEYS)
    if metadata.get("orrery_cplm_use_skip_bigram") == "1" and not has_skip_tensors:
        raise ValueError("Dense CPLM lexical sidecar declares orrery_cplm_use_skip_bigram=1 but skip tensors are missing")
    if metadata.get("orrery_cplm_use_skip_bigram") == "0" and has_skip_tensors:
        raise ValueError("Dense CPLM lexical sidecar declares orrery_cplm_use_skip_bigram=0 but unexpected skip tensors are present")
    expected_keys = (*_LEX_BUFFER_KEYS, *_LEX_SKIP_BUFFER_KEYS) if has_skip_tensors else _LEX_BUFFER_KEYS
    extra_lex = sorted(k for k in tensors if k.startswith("cplm_head.lex_") and k not in expected_keys)
    if extra_lex:
        raise ValueError(f"Dense CPLM lexical sidecar contains unexpected lexical tensors: {extra_lex}")
    for req_k in expected_keys:
        if req_k not in tensors:
            raise ValueError(f"Dense CPLM lexical sidecar missing required tensor {req_k!r}")

    top_k = _parse_strict_uint(metadata, "orrery_cplm_lexical_top_k", allow_zero=False, max_val=256)
    if expected_top_k is not None and top_k != int(expected_top_k):
        raise ValueError(f"Dense CPLM lexical_top_k mismatch: metadata={top_k}, expected={expected_top_k}")

    vocab_size: int | None = None
    if "orrery_cplm_lex_vocab_size" in metadata:
        vocab_size = _parse_strict_uint(metadata, "orrery_cplm_lex_vocab_size", allow_zero=False, max_val=_MAX_VOCAB_SIZE)
        if expected_vocab_size is not None and vocab_size != int(expected_vocab_size):
            raise ValueError(f"Dense CPLM vocab_size mismatch: metadata={vocab_size}, expected={expected_vocab_size}")
    elif expected_vocab_size is not None:
        if int(expected_vocab_size) < 1 or int(expected_vocab_size) > _MAX_VOCAB_SIZE:
            raise ValueError(f"Invalid expected_vocab_size: {expected_vocab_size!r}")
        vocab_size = int(expected_vocab_size)

    u_rows_est = int(tensors["cplm_head.lex_uni_keys"].numel())
    b_rows_est = int(tensors["cplm_head.lex_bi_keys"].numel())
    s_rows_est = int(tensors["cplm_head.lex_skip_keys"].numel()) if has_skip_tensors else 0
    if vocab_size is not None:
        _check_dense_expansion_budget(
            uni_rows=u_rows_est,
            bi_rows=b_rows_est,
            skip_rows=s_rows_est,
            top_k=top_k,
            vocab_size=vocab_size,
            max_dense_bytes=max_dense_bytes,
        )
    elif (u_rows_est + b_rows_est + s_rows_est) * (8 + top_k * 8) > max_dense_bytes:
        raise ValueError(f"Dense CPLM lexical table exceeds max_dense_bytes ({max_dense_bytes})")

    dense_out: dict[str, torch.Tensor] = {}
    row_counts: dict[str, int] = {}
    groups = ("uni", "bi", "skip") if has_skip_tensors else ("uni", "bi")
    for grp in groups:
        gk = tensors[f"cplm_head.lex_{grp}_keys"]
        gi = tensors[f"cplm_head.lex_{grp}_ids"]
        gc = tensors[f"cplm_head.lex_{grp}_cnts"]
        if gk.ndim != 1 or gk.dtype != torch.int64:
            raise ValueError(f"Dense CPLM lex_{grp}_keys must be 1-D int64, got shape={tuple(gk.shape)}, dtype={gk.dtype}")
        m = int(gk.numel())
        row_counts[grp] = m
        exp_meta_key = f"orrery_cplm_lex_{grp}_rows"
        if exp_meta_key in metadata:
            exp_m = _parse_strict_uint(metadata, exp_meta_key)
            if exp_m != m:
                raise ValueError(f"Dense CPLM {exp_meta_key}={exp_m} does not match actual rows={m}")
        if gi.shape != (m, top_k) or gi.dtype != torch.int32:
            raise ValueError(
                f"Dense CPLM lex_{grp}_ids must be int32 ({m}, {top_k}), got shape={tuple(gi.shape)}, dtype={gi.dtype}"
            )
        if gc.shape != (m, top_k) or not gc.is_floating_point():
            raise ValueError(
                f"Dense CPLM lex_{grp}_cnts must be float ({m}, {top_k}), got shape={tuple(gc.shape)}, dtype={gc.dtype}"
            )
        if m > 1 and bool((gk[1:] <= gk[:-1]).any()):
            raise ValueError(f"Dense CPLM lex_{grp}_keys must be strictly sorted ascending")
        gc_f32 = gc.detach().cpu().to(torch.float32).contiguous()
        if not bool(torch.isfinite(gc_f32).all()) or bool((gc_f32 < 0.0).any()):
            raise ValueError(f"Dense CPLM lex_{grp}_cnts must be finite and non-negative")
        gi_i32 = gi.detach().cpu().to(torch.int32).contiguous()
        if vocab_size is not None and m > 0:
            active = gc_f32 > 0.0
            if bool(active.any()):
                ai = gi_i32[active]
                if int(ai.min().item()) < 0 or int(ai.max().item()) >= vocab_size:
                    raise ValueError(f"Dense CPLM lex_{grp}_ids out of [0, {vocab_size - 1}] range")
        dense_out[f"cplm_head.lex_{grp}_keys"] = gk.detach().cpu().to(torch.int64).contiguous()
        dense_out[f"cplm_head.lex_{grp}_ids"] = gi_i32
        dense_out[f"cplm_head.lex_{grp}_cnts"] = gc_f32

    if row_counts["uni"] == 0 and row_counts["bi"] == 0 and row_counts.get("skip", 0) == 0:
        raise ValueError("Dense CPLM lexical sidecar has all tables empty")

    info: dict[str, Any] = {
        "format": metadata.get("orrery_cplm_lex_format", "dense_legacy"),
        "score_encoding": score_encoding,
        "vocab_size": vocab_size,
        "top_k": top_k,
        "uni_rows": row_counts["uni"],
        "bi_rows": row_counts["bi"],
    }
    if "skip" in row_counts:
        info["skip_rows"] = row_counts["skip"]
    return dense_out, info


def load_cplm_lexical_sidecar(
    path: Path,
    *,
    expected_vocab_size: int | None = None,
    expected_top_k: int | None = None,
    max_sidecar_bytes: int = _MAX_SIDECAR_BYTES,
    max_dense_bytes: int = _MAX_DENSE_BYTES,
    allowed_root: str | Path | None = None,
) -> tuple[dict[str, torch.Tensor], dict[str, str], dict[str, Any]]:
    """Load and validate a `.cplm.safetensors` sidecar without `mmap` (`open(..., 'rb')` + `safetensors.torch.load`).

    Enforces `O_NOFOLLOW` (plus symlink/reparse refusal), optional ``allowed_root`` containment,
    bounded `max_sidecar_bytes`, header-first validation, and bounded `max_dense_bytes`.
    Supports `rans_v1`, `csr_v1`, and backward-compatible `dense_v1`/legacy dense.
    Returns ``(tensors_with_dense_lex, metadata, lex_info)``.
    """
    from safetensors.torch import load as _st_load_bytes

    sidecar_path = Path(path)
    _assert_no_symlink_or_reparse_chain(sidecar_path, label="CPLM sidecar")
    real_sidecar = os.path.normcase(os.path.realpath(str(sidecar_path)))
    if allowed_root is not None:
        root_base = os.path.normcase(os.path.realpath(str(allowed_root)))
        if not real_sidecar.startswith(_root_prefix(root_base)):
            raise ValueError(f"CPLM sidecar resolves outside allowed root {root_base}: {sidecar_path}")
    flags = os.O_RDONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_NOFOLLOW", 0)
    try:
        fd = os.open(real_sidecar, flags)
    except FileNotFoundError as exc:
        raise FileNotFoundError(f"CPLM sidecar does not exist: {sidecar_path}") from exc
    except OSError as exc:
        raise ValueError(f"Refusing CPLM sidecar {sidecar_path}: {exc}") from exc

    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise ValueError(f"CPLM sidecar is not a regular file: {sidecar_path}")
        file_size = int(st.st_size)
        if file_size > max_sidecar_bytes:
            raise ValueError(
                f"CPLM sidecar ({file_size} bytes) exceeds max_sidecar_bytes ({max_sidecar_bytes}): {sidecar_path}"
            )
        with os.fdopen(fd, "rb", closefd=False) as fh:
            prefix = fh.read(8)
            if len(prefix) < 8:
                raise ValueError(f"Truncated safetensors sidecar ({len(prefix)} bytes < 8): {sidecar_path}")
            (hdr_len,) = struct.unpack_from("<Q", prefix, 0)
            if hdr_len == 0 or hdr_len > _MAX_SIDECAR_HEADER_BYTES or 8 + hdr_len > file_size:
                raise ValueError(f"Invalid or truncated safetensors header length ({hdr_len}) in {sidecar_path}")
            hdr_bytes = fh.read(hdr_len)
            if len(hdr_bytes) != hdr_len:
                raise ValueError(f"Truncated safetensors header in {sidecar_path}")
            try:
                header = json.loads(hdr_bytes.decode("utf-8"))
            except Exception as exc:
                raise ValueError(f"Corrupt safetensors JSON header in {sidecar_path}: {exc}") from exc
            if not isinstance(header, dict):
                raise ValueError(f"Invalid safetensors header root in {sidecar_path}: expected dict")
            raw_meta = header.get("__metadata__")
            metadata: dict[str, str] = {}
            if raw_meta is not None:
                if not isinstance(raw_meta, dict):
                    raise ValueError(f"Invalid safetensors __metadata__ in {sidecar_path}: expected dict")
                for k, v in raw_meta.items():
                    if not isinstance(k, str) or not isinstance(v, str):
                        raise ValueError(f"Non-string safetensors metadata entry in {sidecar_path}")
                    metadata[k] = v
            remaining_expected = file_size - (8 + hdr_len)
            if metadata.get("orrery_cplm_lex_format") == LEX_FORMAT_RANS_V1 and LEX_RANS_BLOB_KEY in header:
                if remaining_expected > OCSR14_LIMIT + 1_048_576:
                    raise ValueError(
                        f"CPLM rans_v1 sidecar payload ({remaining_expected} bytes) exceeds cap "
                        f"({OCSR14_LIMIT + 1_048_576} bytes) in {sidecar_path}"
                    )
                blob_meta = header[LEX_RANS_BLOB_KEY]
                if not isinstance(blob_meta, dict) or blob_meta.get("dtype") != "U8":
                    raise ValueError(f"Invalid {LEX_RANS_BLOB_KEY!r} dtype in {sidecar_path} (expected 'U8')")
                blob_offs = blob_meta.get("data_offsets")
                if (
                    not isinstance(blob_offs, list)
                    or len(blob_offs) != 2
                    or not all(isinstance(o, int) and not isinstance(o, bool) for o in blob_offs)
                ):
                    raise ValueError(f"Invalid {LEX_RANS_BLOB_KEY!r} data_offsets in {sidecar_path}")
                b_start, b_end = blob_offs
                if b_start < 0 or b_end < b_start or b_end > remaining_expected:
                    raise ValueError(f"Out-of-bounds {LEX_RANS_BLOB_KEY!r} data_offsets in {sidecar_path}")
                b_size = b_end - b_start
                if not (OCSR14_HEADER.size <= b_size <= OCSR14_LIMIT):
                    raise ValueError(
                        f"{LEX_RANS_BLOB_KEY!r} byte size {b_size} out of bounds "
                        f"[{OCSR14_HEADER.size}, {OCSR14_LIMIT}] in {sidecar_path}"
                    )
            payload_bytes = fh.read(remaining_expected + 1)
            if len(payload_bytes) != remaining_expected:
                raise ValueError(f"CPLM sidecar size changed during read: {sidecar_path}")
        raw = prefix + hdr_bytes + payload_bytes
    finally:
        os.close(fd)

    try:
        tensors = _st_load_bytes(raw)
    except Exception as exc:
        raise ValueError(f"Failed to parse safetensors payload in {sidecar_path}: {exc}") from exc

    use_morph_meta = metadata.get("orrery_cplm_use_subword_morphology")
    lex_fmt = metadata.get("orrery_cplm_lex_format")
    morph_present = sorted(k for k in tensors if k.startswith("cplm_head.morph_"))
    if use_morph_meta == "1":
        if lex_fmt == LEX_FORMAT_RANS_V1:
            for packed_k in _MORPH_BUFFER_KEYS:
                if packed_k in tensors:
                    raise ValueError(
                        f"CPLM rans_v1 sidecar must pack {packed_k!r} inside {LEX_RANS_BLOB_KEY!r}, not as a raw tensor"
                    )
            req_morph_keys = _MORPH_GATE_KEYS
        else:
            req_morph_keys = (*_MORPH_BUFFER_KEYS, *_MORPH_GATE_KEYS)
        for req_k in req_morph_keys:
            if req_k not in tensors:
                raise ValueError(f"CPLM sidecar declares orrery_cplm_use_subword_morphology=1 but missing {req_k!r}")
        extra_morph = [k for k in morph_present if k not in req_morph_keys]
        if extra_morph:
            raise ValueError(f"CPLM sidecar contains unexpected morphology tensors: {extra_morph}")
        bos_meta = metadata.get("orrery_bos_token_id")
        sep_id = int(bos_meta) if (bos_meta is not None and bos_meta.isdigit()) else None
        if lex_fmt != LEX_FORMAT_RANS_V1:
            validate_subword_morphology_csr(
                tensors["cplm_head.morph_stem_of_tok"],
                tensors["cplm_head.morph_indptr"],
                tensors["cplm_head.morph_members"],
                vocab_size=expected_vocab_size,
                sep_token_id=sep_id,
                require_nonempty=True,
            )
        mw = tensors["cplm_head.morph_gate_proj.weight"]
        mb = tensors["cplm_head.morph_gate_proj.bias"]
        if tuple(mw.shape) != (1, 14) or not mw.is_floating_point() or not bool(torch.isfinite(mw.float()).all()):
            raise ValueError(f"Invalid morph_gate_proj.weight in {sidecar_path}: shape={tuple(mw.shape)}, dtype={mw.dtype}")
        if tuple(mb.shape) != (1,) or not mb.is_floating_point() or not bool(torch.isfinite(mb.float()).all()):
            raise ValueError(f"Invalid morph_gate_proj.bias in {sidecar_path}: shape={tuple(mb.shape)}, dtype={mb.dtype}")
    elif morph_present:
        raise ValueError(
            f"CPLM sidecar has orrery_cplm_use_subword_morphology={use_morph_meta!r} but unexpected morphology tensors present: {morph_present}"
        )

    use_lex = metadata.get("orrery_cplm_use_novel_lexical_mem", "0")
    has_lex_tensors = any(k.startswith("cplm_head.lex_") for k in tensors)
    if (use_morph_meta == "1" or lex_fmt == LEX_FORMAT_RANS_V1) and (use_lex != "1" or not has_lex_tensors):
        if lex_fmt == LEX_FORMAT_RANS_V1:
            raise ValueError(
                f"CPLM rans_v1 sidecar requires orrery_cplm_use_novel_lexical_mem=1 and {LEX_RANS_BLOB_KEY!r}: {sidecar_path}"
            )
        if use_morph_meta == "1" and lex_fmt == LEX_FORMAT_RANS_V1:
            raise ValueError(f"CPLM morphology sidecar missing lexical blob: {sidecar_path}")
    if use_lex != "1" and not has_lex_tensors:
        return dict(tensors), metadata, {"format": "none"}
    if use_lex == "1" and not has_lex_tensors:
        raise ValueError(f"CPLM sidecar declares orrery_cplm_use_novel_lexical_mem=1 but has no lex_* tensors: {sidecar_path}")

    if lex_fmt == LEX_FORMAT_RANS_V1:
        unpacked_rans, lex_info = decode_lexical_tables_rans(
            tensors,
            metadata,
            expected_vocab_size=expected_vocab_size,
            expected_top_k=expected_top_k,
            max_dense_bytes=max_dense_bytes,
        )
        merged = {k: v for k, v in tensors.items() if not k.startswith("cplm_head.lex_")}
        merged.update(unpacked_rans)
        return merged, metadata, lex_info
    if lex_fmt == LEX_FORMAT_CSR_V1:
        dense_lex, lex_info = decode_lexical_tables_csr(
            tensors,
            metadata,
            expected_vocab_size=expected_vocab_size,
            expected_top_k=expected_top_k,
            max_dense_bytes=max_dense_bytes,
        )
        merged = {k: v for k, v in tensors.items() if not k.startswith("cplm_head.lex_")}
        merged.update(dense_lex)
        return merged, metadata, lex_info
    if lex_fmt is None or lex_fmt == LEX_FORMAT_DENSE_V1:
        dense_lex, lex_info = _validate_dense_lexical_tables(
            tensors,
            metadata,
            expected_vocab_size=expected_vocab_size,
            expected_top_k=expected_top_k,
            max_dense_bytes=max_dense_bytes,
        )
        merged = {k: v for k, v in tensors.items() if not k.startswith("cplm_head.lex_")}
        merged.update(dense_lex)
        return merged, metadata, lex_info
    shown = repr(lex_fmt[:64]) if isinstance(lex_fmt, str) else repr(type(lex_fmt).__name__)
    raise ValueError(f"Unsupported orrery_cplm_lex_format={shown} in {sidecar_path}")


def pack_lexical_csr_delta_zlib(
    csr_tensors: Mapping[str, torch.Tensor],
    csr_meta: Mapping[str, str],
    *,
    level: int = 6,
) -> bytes:
    """Lossless archival compression of CSR v1 lexical tables via delta-encoding + zlib.

    Delta-encodes strictly ascending `keys`, monotonic `indptr`, and per-row ascending-sorted
    `(or raw)` `ids` into compact byte streams compressed with zlib and guarded by SHA-256.
    """
    if csr_meta.get("orrery_cplm_lex_format") != LEX_FORMAT_CSR_V1:
        raise ValueError(f"pack_lexical_csr_delta_zlib requires {LEX_FORMAT_CSR_V1!r} metadata")
    if not isinstance(level, int) or isinstance(level, bool) or not (0 <= level <= 9):
        raise ValueError(f"zlib level must be an int in [0, 9], got {level!r}")

    chunks: list[bytes] = []
    manifest: dict[str, dict[str, Any]] = {}
    has_skip = any(k in csr_tensors for k in _LEX_SKIP_CSR_KEYS)
    csr_keys = (*_LEX_CSR_KEYS, *_LEX_SKIP_CSR_KEYS) if has_skip else _LEX_CSR_KEYS
    expected_set = set(csr_keys)
    actual_set = set(csr_tensors.keys())
    missing_keys = sorted(expected_set - actual_set)
    unexpected_keys = sorted(actual_set - expected_set)
    if missing_keys or unexpected_keys:
        parts: list[str] = []
        if missing_keys:
            parts.append(f"missing={missing_keys}")
        if unexpected_keys:
            parts.append(f"unexpected={unexpected_keys}")
        raise ValueError(
            f"CSR tensor key mismatch for archival packing (expected {len(expected_set)} exact keys): "
            + ", ".join(parts)
        )
    # Validate CSR shapes, key monotonicity, and indptr monotonicity/bounds before packing.
    csr_groups = ("uni", "bi", "skip") if has_skip else ("uni", "bi")
    for grp in csr_groups:
        k_t = csr_tensors[f"cplm_head.lex_{grp}_keys"]
        p_t = csr_tensors[f"cplm_head.lex_{grp}_indptr"]
        i_t = csr_tensors[f"cplm_head.lex_{grp}_ids"]
        c_t = csr_tensors[f"cplm_head.lex_{grp}_cnts"]
        for suf, t in (("keys", k_t), ("indptr", p_t), ("ids", i_t), ("cnts", c_t)):
            if t.ndim != 1:
                raise ValueError(f"CSR tensor cplm_head.lex_{grp}_{suf} must be 1-D, got shape {tuple(t.shape)}")
        k_arr = k_t.detach().cpu().numpy()
        p_arr = p_t.detach().cpu().numpy()
        if p_arr.size != k_arr.size + 1:
            raise ValueError(
                f"CSR indptr length mismatch for {grp}: len(indptr)={p_arr.size}, expected {k_arr.size + 1}"
            )
        if p_arr.size > 0 and int(p_arr[0]) != 0:
            raise ValueError(f"CSR indptr for {grp} must start at 0, got {int(p_arr[0])}")
        if p_arr.size > 1 and bool(np.any(p_arr[1:] < p_arr[:-1])):
            raise ValueError(f"CSR indptr for {grp} must be monotonically non-decreasing")
        if p_arr.size > 0 and (int(p_arr[-1]) != i_t.numel() or int(p_arr[-1]) != c_t.numel()):
            raise ValueError(
                f"CSR indptr[-1] ({int(p_arr[-1])}) for {grp} must match ids ({i_t.numel()}) and cnts ({c_t.numel()})"
            )
        if k_arr.size > 1 and bool(np.any(k_arr[1:] <= k_arr[:-1])):
            raise ValueError(f"CSR keys for {grp} must be strictly ascending")
    for key in csr_keys:
        if key not in csr_tensors:
            raise ValueError(f"Missing CSR tensor {key!r} for archival packing")
        arr = np.ascontiguousarray(csr_tensors[key].detach().cpu().numpy())
        st_dt = _TORCH_TO_ST_DTYPE.get(csr_tensors[key].dtype)
        if st_dt is None:
            raise ValueError(f"Unsupported CSR tensor dtype for {key!r}: {csr_tensors[key].dtype}")
        if key.endswith("_keys") or key.endswith("_indptr"):
            if arr.size > 1:
                work = np.empty_like(arr)
                work[0] = arr[0]
                work[1:] = arr[1:] - arr[:-1]
            else:
                work = arr
            enc_mode = "delta"
        else:
            work = arr
            enc_mode = "raw"
        raw_b = work.astype(_ST_DTYPE_TO_NUMPY[st_dt], copy=False).tobytes()
        manifest[key] = {
            "dtype": st_dt,
            "numel": int(arr.size),
            "enc": enc_mode,
            "offset": sum(len(c) for c in chunks),
            "nbytes": len(raw_b),
        }
        chunks.append(raw_b)

    payload_raw = b"".join(chunks)
    payload_sha = hashlib.sha256(payload_raw).hexdigest()
    compressed = zlib.compress(payload_raw, level=level)
    header_obj = {
        "schema": "orrery_cplm_lex_csr_delta_zlib_v1",
        "meta": dict(csr_meta),
        "tensors": manifest,
        "raw_nbytes": len(payload_raw),
        "raw_sha256": payload_sha,
    }
    header_bytes = json.dumps(header_obj, sort_keys=True, separators=(",", ":")).encode("utf-8")
    if len(header_bytes) > _MAX_ARCHIVE_HEADER_BYTES:
        raise ValueError(
            f"CPLM delta+zlib header ({len(header_bytes)} bytes) exceeds max ({_MAX_ARCHIVE_HEADER_BYTES})"
        )
    return _DELTA_ZLIB_MAGIC + struct.pack("<I", len(header_bytes)) + header_bytes + compressed


def unpack_lexical_csr_delta_zlib(
    blob: bytes,
    *,
    max_archive_bytes: int = _MAX_ARCHIVE_BYTES,
    max_dense_bytes: int = _MAX_DENSE_BYTES,
) -> tuple[dict[str, torch.Tensor], dict[str, str]]:
    """Reverse `pack_lexical_csr_delta_zlib` with strict magic, size, expansion, SHA-256, and CSR validation."""
    if not isinstance(blob, (bytes, bytearray, memoryview)):
        raise ValueError("Archive input must be bytes-like")
    view = memoryview(blob)
    if len(view) < 8 or len(view) > max_archive_bytes or bytes(view[:4]) != _DELTA_ZLIB_MAGIC:
        raise ValueError("Invalid CPLM delta+zlib archive magic, oversized input, or truncated header")
    (hdr_len,) = struct.unpack_from("<I", view, 4)
    if hdr_len == 0 or hdr_len > _MAX_ARCHIVE_HEADER_BYTES or 8 + hdr_len > len(view):
        raise ValueError(f"Invalid CPLM delta+zlib header length: {hdr_len}")
    try:
        header = json.loads(bytes(view[8 : 8 + hdr_len]).decode("utf-8"))
    except Exception as exc:
        raise ValueError(f"Corrupt CPLM delta+zlib JSON header: {exc}") from exc
    if not isinstance(header, dict) or header.get("schema") != "orrery_cplm_lex_csr_delta_zlib_v1":
        raise ValueError("Unsupported CPLM delta+zlib archive schema")
    raw_nbytes = header.get("raw_nbytes")
    raw_sha = header.get("raw_sha256")
    meta = header.get("meta")
    manifest = header.get("tensors")
    if (
        isinstance(raw_nbytes, bool)
        or not isinstance(raw_nbytes, int)
        or raw_nbytes < 0
        or raw_nbytes > _MAX_ARCHIVE_DECOMPRESSED_BYTES
    ):
        raise ValueError(f"Invalid CPLM delta+zlib raw_nbytes: {raw_nbytes!r}")
    if not isinstance(raw_sha, str) or not _LOWER_SHA256_RE.fullmatch(raw_sha):
        raise ValueError("Invalid CPLM delta+zlib raw_sha256")
    if not isinstance(meta, dict) or not all(isinstance(k, str) and isinstance(v, str) for k, v in meta.items()):
        raise ValueError("Invalid CPLM delta+zlib metadata mapping")
    expected_keys_3 = (*_LEX_CSR_KEYS, *_LEX_SKIP_CSR_KEYS)
    if not isinstance(manifest, dict) or set(manifest.keys()) not in (set(_LEX_CSR_KEYS), set(expected_keys_3)):
        raise ValueError("Invalid CPLM delta+zlib tensor manifest keys")
    csr_keys = expected_keys_3 if set(manifest.keys()) == set(expected_keys_3) else _LEX_CSR_KEYS

    # Enforce dense expansion budget & sequential non-overlapping manifest bounds BEFORE zlib decompression.
    vocab_size = _parse_strict_uint(meta, "orrery_cplm_lex_vocab_size", allow_zero=False, max_val=_MAX_VOCAB_SIZE)
    top_k = _parse_strict_uint(meta, "orrery_cplm_lexical_top_k", allow_zero=False, max_val=256)
    uni_rows = _parse_strict_uint(meta, "orrery_cplm_lex_uni_rows")
    bi_rows = _parse_strict_uint(meta, "orrery_cplm_lex_bi_rows")
    skip_rows = _parse_strict_uint(meta, "orrery_cplm_lex_skip_rows") if csr_keys is expected_keys_3 else 0
    _check_dense_expansion_budget(
        uni_rows=uni_rows,
        bi_rows=bi_rows,
        skip_rows=skip_rows,
        top_k=top_k,
        vocab_size=vocab_size,
        max_dense_bytes=max_dense_bytes,
    )
    cursor = 0
    for key in csr_keys:
        entry = manifest[key]
        if not isinstance(entry, dict):
            raise ValueError(f"Invalid archive manifest entry for {key!r}")
        st_dt = entry.get("dtype")
        numel = entry.get("numel")
        enc_mode = entry.get("enc")
        offset = entry.get("offset")
        nbytes = entry.get("nbytes")
        if st_dt not in _ST_DTYPE_TO_NUMPY or enc_mode not in ("delta", "raw"):
            raise ValueError(f"Invalid archive entry for {key!r}")
        np_dt = _ST_DTYPE_TO_NUMPY[st_dt]
        if (
            isinstance(numel, bool)
            or not isinstance(numel, int)
            or numel < 0
            or isinstance(offset, bool)
            or not isinstance(offset, int)
            or offset != cursor
            or isinstance(nbytes, bool)
            or not isinstance(nbytes, int)
            or nbytes != numel * np_dt.itemsize
        ):
            raise ValueError(f"Invalid or overlapping archive byte bounds for {key!r}")
        cursor += nbytes
    if cursor != raw_nbytes:
        raise ValueError(f"CPLM delta+zlib manifest byte sum ({cursor}) != raw_nbytes ({raw_nbytes})")

    decomp = zlib.decompressobj()
    try:
        payload_raw = decomp.decompress(view[8 + hdr_len :], max_length=raw_nbytes + 1)
    except zlib.error as exc:
        raise ValueError(f"Corrupt CPLM delta+zlib stream: {exc}") from exc
    if not decomp.eof or decomp.unused_data or decomp.unconsumed_tail:
        raise ValueError("CPLM delta+zlib stream is truncated or contains trailing bytes")
    if len(payload_raw) != raw_nbytes:
        raise ValueError(
            f"CPLM delta+zlib decompressed size mismatch: got {len(payload_raw)}, expected {raw_nbytes}"
        )
    if hashlib.sha256(payload_raw).hexdigest() != raw_sha:
        raise ValueError("CPLM delta+zlib SHA-256 checksum mismatch")

    csr_tensors: dict[str, torch.Tensor] = {}
    for key in csr_keys:
        entry = manifest[key]
        np_dt = _ST_DTYPE_TO_NUMPY[entry["dtype"]]
        arr = np.frombuffer(payload_raw, dtype=np_dt, count=entry["numel"], offset=entry["offset"]).copy()
        if entry["enc"] == "delta" and arr.size > 1:
            np.cumsum(arr, out=arr)
        csr_tensors[key] = torch.from_numpy(np.ascontiguousarray(arr))

    # Full fail-closed CSR invariant check before returning.
    decode_lexical_tables_csr(csr_tensors, meta, max_dense_bytes=max_dense_bytes)
    return csr_tensors, dict(meta)


# ---------------------------------------------------------------------------
# Wave-14 Lane 01 lossless OCSR14\x00\x01 (mode=5 C2 rANS, "rans_v1") codec
# ---------------------------------------------------------------------------


def _ocsr14_require(ok: bool, msg: str) -> None:
    if not ok:
        raise ValueError(msg)


def _ocsr14_spec_size(spec: Mapping[str, tuple[str, int]]) -> int:
    return sum(np.dtype(dt).itemsize * int(n) for dt, n in spec.values())


def ocsr14_layout(
    dims: Sequence[int],
    *,
    vocab_size: int = OCSR14_DEFAULT_VOCAB_SIZE,
    top_k: int = 32,
) -> dict[str, tuple[str, int]]:
    """Return canonical ``OCSR14`` tensor layout (exact Wave-13/14 Safetensors data section order)."""
    _ocsr14_require(len(dims) == 8, f"OCSR14 requires 8 dimensions, got {len(dims)}")
    v = int(vocab_size)
    k_max = int(top_k)
    _ocsr14_require(1 <= v <= 32768, f"OCSR14 requires vocab_size in [1, 32768], got {v}")
    _ocsr14_require(1 <= k_max <= 32, f"OCSR14 requires top_k in [1, 32], got {k_max}")
    out: dict[str, tuple[str, int]] = {}
    for j, g in enumerate(OCSR14_GROUPS):
        r, n = int(dims[2 * j]), int(dims[2 * j + 1])
        max_r = v if j == 2 else 800000
        _ocsr14_require(1 <= r <= max_r and r <= n <= min(k_max * r, 1600000), f"OCSR14 invalid {g} shape ({r}, {n})")
        out[f"lex.{g}.indptr"] = ("<u4", r + 1)
        if j != 2:
            out[f"lex.{g}.prev_offsets"] = ("<u4", v + 1)
    for j, g in enumerate(OCSR14_GROUPS):
        r, n = int(dims[2 * j]), int(dims[2 * j + 1])
        p = f"lex.{g}."
        if j != 2:
            out[p + "cur_keys"] = ("<u2", r)
        out[p + "ids"] = ("<u2", n)
        if j == 2:
            out[p + "keys"] = ("<u2", r)
        out[p + "log2_weights"] = ("<u2", n)
    s, m = int(dims[6]), int(dims[7])
    _ocsr14_require(0 < s <= m < v, f"OCSR14 invalid stem LUT shape ({s}, {m}) for vocab_size={v}")
    out.update(
        {
            "stem.indptr": ("<u2", s + 1),
            "stem.members_of_stem": ("<u2", m),
            "stem.stem_of_tok": ("<i2", v),
        }
    )
    _ocsr14_require(_ocsr14_spec_size(out) <= OCSR14_LIMIT, "OCSR14 aggregate payload exceeds 16 MiB cap")
    return out


def ocsr14_dimensions(arrays: Mapping[str, np.ndarray]) -> tuple[int, ...]:
    return (
        *[int(x) for g in OCSR14_GROUPS for x in (arrays[f"lex.{g}.indptr"].size - 1, arrays[f"lex.{g}.ids"].size)],
        int(arrays["stem.indptr"].size - 1),
        int(arrays["stem.members_of_stem"].size),
    )


def ocsr14_raw_bytes(
    arrays: Mapping[str, np.ndarray],
    *,
    vocab_size: int = OCSR14_DEFAULT_VOCAB_SIZE,
) -> bytes:
    spec = ocsr14_layout(ocsr14_dimensions(arrays), vocab_size=vocab_size)
    return b"".join(memoryview(np.ascontiguousarray(arrays[k])).cast("B") for k in spec)


def _ocsr14_views(buf: bytes | bytearray | memoryview | np.ndarray, spec: Mapping[str, tuple[str, int]]) -> dict[str, np.ndarray]:
    out: dict[str, np.ndarray] = {}
    offset = 0
    for key, (dt, n) in spec.items():
        out[key] = np.frombuffer(buf, dt, n, offset)
        offset += out[key].nbytes
    _ocsr14_require(offset == len(buf), "OCSR14 payload length mismatch")
    return out


def ocsr14_validate_arrays(
    arrays: Mapping[str, np.ndarray],
    *,
    vocab_size: int = OCSR14_DEFAULT_VOCAB_SIZE,
    sep_token_id: int = OCSR14_DEFAULT_SEP_ID,
) -> None:
    """Fail-closed validation of all ``OCSR14`` CSR and inverse stem LUT invariants."""
    v = int(vocab_size)
    sep = int(sep_token_id)
    _ocsr14_require(0 <= sep < v, f"OCSR14 sep_token_id={sep} out of [0, {v - 1}]")
    for g in OCSR14_GROUPS:
        p = f"lex.{g}."
        ptr = arrays[p + "indptr"]
        ids = arrays[p + "ids"]
        w = arrays[p + "log2_weights"]
        lengths = np.diff(ptr)
        _ocsr14_require(len(lengths) > 0, f"OCSR14 {g} table cannot have 0 rows")
        _ocsr14_require(
            int(ptr[0]) == 0 and int(ptr[-1]) == int(len(ids)) and int(lengths.min()) >= 1 and int(lengths.max()) <= 32,
            f"OCSR14 {g} row bounds violation",
        )
        _ocsr14_require(
            int(ids.min()) >= 0 and int(ids.max()) < v and not bool(np.any(ids == sep)) and int(w.min()) > 0,
            f"OCSR14 {g} invalid candidate ID or zero log2 weight",
        )
        if len(ids) > 1:
            row_idx = np.repeat(np.arange(len(lengths), dtype=np.uint64), lengths)
            packed = (row_idx << np.uint64(32)) | ids.astype(np.uint64)
            packed.sort()
            _ocsr14_require(
                not bool(np.any(packed[1:] == packed[:-1])),
                f"OCSR14 {g} duplicate candidate token ID within a row",
            )
        k = arrays[p + ("keys" if g == "uni" else "cur_keys")]
        bad = k[1:] <= k[:-1]
        if g != "uni":
            prev = arrays[p + "prev_offsets"]
            _ocsr14_require(
                int(prev[0]) == 0 and int(prev[-1]) == int(len(k)) and bool(np.all(prev[1:] >= prev[:-1])),
                f"OCSR14 {g} prev_offsets monotonicity violation",
            )
            _ocsr14_require(not bool(np.any(k == sep)), f"OCSR14 {g} cur_keys contains separator token")
            bounds = prev[(prev > 0) & (prev < len(k))]
            bad[bounds - 1] = False
        _ocsr14_require(
            int(k.min()) >= 0 and int(k.max()) < v and not bool(bad.any()),
            f"OCSR14 {g} key ordering violation",
        )
    ptr = arrays["stem.indptr"]
    mem = arrays["stem.members_of_stem"]
    stem = arrays["stem.stem_of_tok"]
    _ocsr14_require(
        int(ptr[0]) == 0 and int(ptr[-1]) == int(len(mem)) and bool(np.all(ptr[1:] > ptr[:-1])),
        "OCSR14 stem indptr violation",
    )
    _ocsr14_require(
        int(stem.min()) >= -1 and int(stem.max()) < len(ptr) - 1 and int(stem[sep]) == -1,
        "OCSR14 stem_of_tok range or separator violation",
    )
    _ocsr14_require(bool(np.array_equal(np.sort(mem), np.flatnonzero(stem >= 0))), "OCSR14 stem partition mismatch")
    _ocsr14_require(
        bool(np.array_equal(stem[mem], np.repeat(np.arange(len(ptr) - 1), np.diff(ptr)))),
        "OCSR14 stem inverse LUT mismatch",
    )
    bad_m = mem[1:] <= mem[:-1]
    bad_m[ptr[1:-1] - 1] = False
    _ocsr14_require(not bool(bad_m.any()), "OCSR14 stem member ordering violation")


def _ocsr14_parts(arrays: Mapping[str, np.ndarray], g: str) -> tuple[np.ndarray | None, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    p = f"lex.{g}."
    ptr, ids, w = arrays[p + "indptr"], arrays[p + "ids"], arrays[p + "log2_weights"]
    keys = arrays[p + ("keys" if g == "uni" else "cur_keys")]
    kd = np.diff(keys, prepend=np.uint16(0))
    counts: np.ndarray | None = None
    if g != "uni":
        prev = arrays[p + "prev_offsets"]
        counts = np.diff(prev).astype("<u2")
        at = prev[:-1][counts != 0]
        kd[at] = keys[at]
    return counts, kd, np.diff(ptr).astype("u1"), ids, w


def _ocsr14_prefix_u32(q: np.ndarray) -> np.ndarray:
    ptr = np.empty(len(q) + 1, dtype="<u4")
    ptr[0] = 0
    np.cumsum(q, dtype="<u4", out=ptr[1:])
    return ptr


def _ocsr14_segmented_u16(q: np.ndarray, starts: np.ndarray | None) -> np.ndarray:
    # Widen before finding segment bases so unsigned U16 wrapping cannot make
    # the accumulated base decrease. The final cast restores wire arithmetic.
    y = np.cumsum(q, dtype=np.uint64)
    if starts is not None and len(starts) > 1:
        bases = np.zeros_like(y)
        bases[starts[1:]] = y[starts[1:] - 1]
        np.maximum.accumulate(bases, out=bases)
        y -= bases
    return y.astype("<u2")


def _ocsr14_payload_digest(arrays: Mapping[str, np.ndarray], spec: Mapping[str, tuple[str, int]]) -> bytes:
    """Hash canonical tensor bytes without allocating a second complete payload."""
    digest = hashlib.sha256()
    for key in spec:
        digest.update(memoryview(np.ascontiguousarray(arrays[key])).cast("B"))
    return digest.digest()


def _ocsr14_dictionary_ranks(
    arrays: Mapping[str, np.ndarray],
    parts: list[tuple[Any, ...]],
    vocab_size: int,
) -> list[np.ndarray]:
    """Look up every candidate in one sorted search over packed bigram keys."""
    v = np.uint32(vocab_size)
    prev = arrays["lex.bi.prev_offsets"]
    bigrams = np.repeat(np.arange(vocab_size, dtype="<u4"), np.diff(prev))
    bigrams *= v
    bigrams += arrays["lex.bi.cur_keys"]
    current = np.concatenate(
        [
            np.repeat(arrays[f"lex.{g}." + ("keys" if g == "uni" else "cur_keys")], lengths)
            for g, _, _, lengths, _, _ in parts
        ],
        dtype="<u4",
    )
    candidate_ids = np.concatenate([ids for _, _, _, _, ids, _ in parts])
    targets = current * v + candidate_ids
    positions = np.searchsorted(bigrams, targets)
    np.minimum(positions, len(bigrams) - 1, out=positions)
    hits = bigrams[positions] == targets
    ranks = candidate_ids + np.uint16(vocab_size)
    ranks[hits] = (positions[hits] - prev[current[hits]]).astype("<u2")
    boundaries = np.cumsum([len(ids) for _, _, _, _, ids, _ in parts[:-1]])
    return list(np.split(ranks, boundaries))


def _ocsr14_restore_candidate_ids(
    ids: np.ndarray,
    keys: np.ndarray,
    lengths: np.ndarray,
    dictionary_keys: np.ndarray,
    dictionary_offsets: np.ndarray,
    vocab_size: int,
) -> None:
    hits = ids < vocab_size
    if hits.any():
        contexts = np.repeat(keys, lengths)[hits].astype(np.uint32)
        lookup = dictionary_offsets[contexts] + ids[hits]
        _ocsr14_require(
            bool(np.all(lookup < dictionary_offsets[contexts + 1])),
            "OCSR14 dictionary rank out of bounds",
        )
        ids[hits] = dictionary_keys[lookup]
    ids[~hits] -= np.uint16(vocab_size)


_OCSR14_FRAME_HEADER = struct.Struct("<II256H")
_OCSR14_FRAME_BYTES = 1288
_OCSR14_LOWER_BOUND = 65536
_OCSR14_DECODE_ENTRY = np.dtype([("frequency", "u4"), ("rank", "u2"), ("symbol", "u2")])


class _Ocsr14RansFrame(NamedTuple):
    symbols: int
    padded_symbols: int
    mode: str
    frequencies: list[int]
    dictionary: np.ndarray
    states: np.ndarray
    words: np.ndarray
    extra: memoryview


def _ocsr14_read_frame(body: memoryview, pos: int, n: int, how: str) -> tuple[_Ocsr14RansFrame, int]:
    if pos + _OCSR14_FRAME_BYTES > len(body):
        raise ValueError("OCSR14 ANS frame header truncated")
    count, extra, *freq = _OCSR14_FRAME_HEADER.unpack_from(body, pos)
    mapped = np.frombuffer(body, "<u2", 256, pos + 520)
    states = np.frombuffer(body, "<u4", OCSR14_LANES, pos + 1032)
    pos += _OCSR14_FRAME_BYTES
    rounded = n + (-n % OCSR14_LANES)
    if (
        sum(freq) != OCSR14_SCALE
        or int(states.min()) < _OCSR14_LOWER_BOUND
        or count % 2
        or count > 2 * rounded
        or extra > 2 * n
        or pos + count + extra > len(body)
    ):
        raise ValueError("OCSR14 ANS frame bounds violation")
    if how == "high" and extra != n:
        raise ValueError("OCSR14 ANS low-byte plane length mismatch")
    if how != "high" and extra % 2:
        raise ValueError("OCSR14 ANS escape count mismatch")
    words = np.frombuffer(body, "<u2", count // 2, pos)
    tail = body[pos + count : pos + count + extra]
    return _Ocsr14RansFrame(n, rounded, how, freq, mapped, states, words, tail), pos + count + extra


def _ocsr14_decode_lut(freq: list[int]) -> np.ndarray:
    freq_arr = np.asarray(freq, dtype=np.uint32)
    starts = np.cumsum(freq_arr, dtype=np.uint32) - freq_arr
    entries = np.empty(OCSR14_SCALE, dtype=_OCSR14_DECODE_ENTRY)
    entries["frequency"] = np.repeat(freq_arr, freq_arr)
    entries["rank"] = np.arange(OCSR14_SCALE, dtype=np.uint32) - np.repeat(starts, freq_arr)
    entries["symbol"] = np.repeat(np.arange(256, dtype=np.uint16), freq_arr)
    return entries


def _ocsr14_expand_frame(sym: np.ndarray, frame: _Ocsr14RansFrame) -> np.ndarray:
    if frame.mode == "high":
        return (sym.astype("<u2") << 8) | np.frombuffer(frame.extra, "u1")
    esc = sym == 255
    if len(frame.extra) != 2 * int(np.count_nonzero(esc)):
        raise ValueError("OCSR14 ANS escape count mismatch")
    out = frame.dictionary[sym].copy() if frame.mode == "mapped" else sym.astype("<u2")
    if frame.extra:
        out[esc] = np.frombuffer(frame.extra, "<u2")
    return out


def _ocsr14_decode_rows_one(
    rows: np.ndarray, states: np.ndarray, table: np.ndarray, words: np.ndarray, cursor: int
) -> tuple[np.ndarray, int]:
    """Decode one frame with sparse lane updates and a scalar word cursor."""
    for row in rows:
        entry = table[states & 4095]
        row[:] = entry["symbol"]
        value = entry["frequency"] * (states >> 12) + entry["rank"]
        need = (value < _OCSR14_LOWER_BOUND).nonzero()[0]
        end = cursor + need.size
        value[need] = (value[need] << 16) | words[cursor + 1 : end + 1]
        states = value
        cursor = end
    return states, cursor


def _ocsr14_decode_batch(frames: list[tuple[int, _Ocsr14RansFrame]], out: list[np.ndarray | None]) -> None:
    # Layout gives each frame enough slots for even a corrupt stream that
    # requests one word per symbol. Cursor equality rejects any such overread.
    n_frames = len(frames)
    steps = [frame.padded_symbols // OCSR14_LANES for _, frame in frames]
    row_symbols = np.empty((steps[0], n_frames, OCSR14_LANES), dtype=np.uint8)
    states = np.stack([frame.states for _, frame in frames])
    tables = np.concatenate([_ocsr14_decode_lut(frame.frequencies) for _, frame in frames])
    slots_base = (np.arange(n_frames, dtype=np.uint32) * OCSR14_SCALE)[:, None]
    cursors = np.empty((n_frames, 1), dtype=np.uint32)
    limits = np.empty_like(cursors)
    words = np.zeros(sum(frame.padded_symbols + 1 for _, frame in frames), dtype=np.uint32)
    pos = 0
    for i, (_, frame) in enumerate(frames):
        encoded = frame.words
        cursors[i, 0] = pos
        limits[i, 0] = pos + len(encoded)
        words[pos + 1 : pos + 1 + len(encoded)] = encoded
        pos += frame.padded_symbols + 1

    offsets = np.empty_like(states)
    first = 0
    for active in range(n_frames, 0, -1):
        stop = steps[active - 1]
        if first != stop and active == 1:
            state, cursor = _ocsr14_decode_rows_one(
                row_symbols[first:stop, 0], states[0], tables[:OCSR14_SCALE], words, int(cursors[0, 0])
            )
            states = state[None, :]
            cursors[0, 0] = cursor
            first = stop
        elif first != stop:
            offsets = offsets[:active]
            base = slots_base[:active]
            cursor = cursors[:active]
            for row in row_symbols[first:stop, :active]:
                entry = tables[base + (states & 4095)]
                row[:] = entry["symbol"]
                value = entry["frequency"] * (states >> 12) + entry["rank"]
                need = value < _OCSR14_LOWER_BOUND
                np.add.accumulate(need, axis=1, dtype=np.uint32, out=offsets)
                offsets += cursor
                states = np.where(need, (value << 16) | words[offsets], value)
                cursor[:, 0] = offsets[:, -1]
            first = stop

        index, frame = frames[active - 1]
        if cursors[active - 1, 0] > limits[active - 1, 0]:
            raise ValueError("OCSR14 ANS renormalization underflow")
        n = frame.symbols
        symbols = row_symbols[:stop, active - 1].reshape(-1)
        if (
            cursors[active - 1, 0] != limits[active - 1, 0]
            or not np.all(states[-1] == _OCSR14_LOWER_BOUND)
            or np.any(symbols[n:])
        ):
            raise ValueError("OCSR14 ANS frame final state/padding check failed")
        out[index] = _ocsr14_expand_frame(symbols[:n], frame)
        states = states[:-1]


def _ocsr14_ans_decode_frames(
    body: memoryview, inputs: list[tuple[int, str]], start: int = 0
) -> tuple[list[np.ndarray], int]:
    """Scan bounded frames, then decode independent frame states together."""
    out: list[np.ndarray | None] = [None] * len(inputs)
    active: list[tuple[int, _Ocsr14RansFrame]] = []
    pos = start
    for i, (n, how) in enumerate(inputs):
        frame, pos = _ocsr14_read_frame(body, pos, n, how)
        if frame.padded_symbols and OCSR14_SCALE not in frame.frequencies:
            active.append((i, frame))
            continue

        # A single 4096-frequency symbol leaves the state unchanged.
        symbol = frame.frequencies.index(OCSR14_SCALE) if frame.padded_symbols else 0
        if frame.words.size or np.any(frame.states != _OCSR14_LOWER_BOUND) or (frame.padded_symbols != n and symbol):
            raise ValueError("OCSR14 ANS frame final state/padding check failed")
        out[i] = _ocsr14_expand_frame(np.full(n, symbol, dtype=np.uint8), frame)
    if active:
        active.sort(key=lambda item: item[1].padded_symbols, reverse=True)
        _ocsr14_decode_batch(active, out)
    return cast(list[np.ndarray], out), pos


def _ocsr14_ans_decode_frame(body: memoryview, pos: int, n: int, how: str) -> tuple[np.ndarray, int]:
    """Vectorized 64-lane rANS frame decoder (100% bit-exact with Wave-14 lane01 ``ans_read``)."""
    frames, end = _ocsr14_ans_decode_frames(body, [(n, how)], pos)
    return frames[0], end


def _ocsr14_ans_encode_frames(inputs: list[tuple[np.ndarray, str]]) -> list[bytes]:
    """Encode independent frames together, preserving input order and wire bytes."""
    if not inputs:
        return []
    prepared = []
    for original_index, (x, how) in enumerate(inputs):
        n = int(len(x))
        lut = np.arange(256, dtype="<u2")
        if how == "mapped":
            histogram = np.bincount(x, minlength=65536)
            lut[:255] = np.argsort(-histogram, kind="stable")[:255]
            remap = np.full(65536, 255, dtype="u1")
            remap[lut[:255]] = np.arange(255, dtype="u1")
            sym = remap[x]
        elif how == "high":
            sym = (x >> 8).astype("u1")
        else:
            sym = np.minimum(x, 255).astype("u1")
        extra = x.astype("u1").tobytes() if how == "high" else x[sym == 255].astype("<u2").tobytes()
        padding = -n % OCSR14_LANES
        if padding:
            sym = np.pad(sym, (0, padding))
        counts = np.bincount(sym, minlength=256)
        if n == 0:
            counts[0] = 1
        total = int(counts.sum())
        numer = counts * (OCSR14_SCALE - int(np.count_nonzero(counts)))
        freq = (counts != 0).astype(np.int64) + numer // total
        remaining = int(OCSR14_SCALE - int(freq.sum()))
        if remaining > 0:
            order = np.argsort(-(numer % total), kind="stable")
            freq[order[:remaining]] += 1
        start = (np.cumsum(freq) - freq).astype(np.uint32)
        # A one-symbol normalized model has frequency 4096 and maps state
        # 65536 to itself for every symbol, including any zero padding.
        rows = 0 if np.count_nonzero(freq) == 1 else len(sym) // OCSR14_LANES
        prepared.append((rows, original_index, sym.reshape(-1, OCSR14_LANES), freq.astype(np.uint32), start, lut, extra))

    prepared.sort(key=lambda item: item[0], reverse=True)
    frame_count = len(prepared)
    states = np.full((frame_count, OCSR14_LANES), _OCSR14_LOWER_BOUND, dtype=np.uint32)
    word_blocks: list[list[bytes]] = [[] for _ in prepared]
    boundaries = sorted({item[0] for item in prepared if item[0]})
    row_begin = 0
    active = frame_count
    for boundary in boundaries:
        while active and prepared[active - 1][0] <= row_begin:
            active -= 1
        # At most 262144 symbol positions per slab, around 4 MiB of temporaries.
        rows_per_slab = max(1, 262144 // (OCSR14_LANES * active))
        for begin in range(row_begin, boundary, rows_per_slab):
            end = min(boundary, begin + rows_per_slab)
            shape = (end - begin, active, OCSR14_LANES)
            frequencies = np.empty(shape, dtype=np.uint32)
            starts = np.empty(shape, dtype=np.uint32)
            thresholds = np.empty(shape, dtype=np.uint32)
            for column, (_, _, sym, freq, start, _, _) in enumerate(prepared[:active]):
                symbols = sym[::-1][begin:end]
                frequencies[:, column] = freq[symbols]
                starts[:, column] = start[symbols]
            # Active models contain >= 2 symbols, so max freq is 4095 and
            # every threshold fits exactly in uint32.
            np.left_shift(frequencies, np.uint32(20), out=thresholds)
            words = np.empty(shape, dtype="<u2")
            emitted = np.empty(shape, dtype=np.bool_)
            state = states[:active]
            for row in range(end - begin):
                frequency = frequencies[row]
                emit = emitted[row]
                np.greater_equal(state, thresholds[row], out=emit)
                words[row] = state
                state[:] = np.where(emit, state >> np.uint32(16), state)
                quotient, remainder = np.divmod(state, frequency)
                state[:] = (quotient << np.uint32(12)) + remainder + starts[row]
            for column in range(active):
                word_blocks[column].append(words[:, column][::-1][emitted[:, column][::-1]].tobytes())
        row_begin = boundary

    results = [b""] * frame_count
    for column, (_rows, original_index, _, freq, _, lut, extra) in enumerate(prepared):
        put = b"".join(reversed(word_blocks[column]))
        results[original_index] = (
            _OCSR14_FRAME_HEADER.pack(len(put), len(extra), *freq.tolist())
            + lut.tobytes()
            + states[column].astype("<u4", copy=False).tobytes()
            + put
            + extra
        )
    return results


def _ocsr14_ans_encode_frame(x: np.ndarray, how: str = "direct") -> bytes:
    """Vectorized 64-lane rANS frame encoder (100% bit-exact with Wave-14 lane01 ``ans_frame``)."""
    return _ocsr14_ans_encode_frames([(x, how)])[0]


def encode_ocsr14_rans(
    arrays: Mapping[str, np.ndarray],
    *,
    vocab_size: int = OCSR14_DEFAULT_VOCAB_SIZE,
    sep_token_id: int = OCSR14_DEFAULT_SEP_ID,
    tokenizer_sha256: bytes = OCSR14_DEFAULT_TOKEN_SHA256,
) -> bytes:
    """Encode canonical ``OCSR14`` arrays into a 108-byte-header ``mode=5`` ``C2 rANS`` blob."""
    _ocsr14_require(sys.byteorder == "little", "OCSR14 requires little-endian host byte order")
    _ocsr14_require(isinstance(tokenizer_sha256, (bytes, bytearray)) and len(tokenizer_sha256) == 32, "OCSR14 tokenizer_sha256 must be 32 bytes")
    v = int(vocab_size)
    dims = ocsr14_dimensions(arrays)
    spec = ocsr14_layout(dims, vocab_size=v)
    _ocsr14_require(
        set(spec) == set(arrays)
        and all(
            arrays[k].dtype == dt and arrays[k].shape == (n,) and arrays[k].flags.c_contiguous
            for k, (dt, n) in spec.items()
        ),
        "OCSR14 tensor schema mismatch",
    )
    ocsr14_validate_arrays(arrays, vocab_size=v, sep_token_id=sep_token_id)

    parts = [(g, *_ocsr14_parts(arrays, g)) for g in OCSR14_GROUPS]
    ranks = _ocsr14_dictionary_ranks(arrays, parts, v)
    inputs: list[tuple[np.ndarray, str]] = []
    for (g, counts, key_deltas, lengths, _, weights), rank in zip(parts, ranks):
        if counts is not None:
            inputs.append((counts, "direct"))
        inputs.append((key_deltas, "high" if counts is not None else "direct"))
        inputs.append((lengths, "row"))
        inputs.append((rank, "mapped" if g == "uni" else "direct"))
        if g == "uni":
            inputs.append((-np.diff(weights, prepend=np.uint16(0)), "high"))
        else:
            ends = arrays[f"lex.{g}.indptr"][1:] - 1
            last = weights[ends]
            inputs.append((last, "mapped"))
            residuals = weights - np.repeat(last, lengths)
            mask = np.ones(len(weights), dtype=bool)
            mask[ends] = False
            inputs.append((residuals[mask], "mapped"))
    fields = _ocsr14_ans_encode_frames(inputs)
    lut_tail = b"".join(memoryview(arrays[k]).cast("B") for k in spec if k.startswith("stem."))
    hdr = OCSR14_HEADER.pack(
        OCSR14_MAGIC,
        OCSR14_MODE_ANS,
        *dims,
        bytes(tokenizer_sha256),
        _ocsr14_payload_digest(arrays, spec),
    )
    blob = hdr + b"".join(fields) + lut_tail
    _ocsr14_require(len(blob) <= OCSR14_LIMIT, f"OCSR14 encoded blob exceeds 16 MiB cap ({len(blob)})")
    return blob


def decode_ocsr14_rans(
    blob: bytes | bytearray | memoryview,
    *,
    expected_sha256: bytes | None = None,
    expected_payload_sha256: bytes | None = None,
    expected_tokenizer_sha256: bytes | None = None,
    vocab_size: int = OCSR14_DEFAULT_VOCAB_SIZE,
    sep_token_id: int = OCSR14_DEFAULT_SEP_ID,
    max_bytes: int = OCSR14_LIMIT,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Fail-closed decoder for ``OCSR14\\x00\\x01`` ``mode=5`` ``C2 rANS`` blobs."""
    _ocsr14_require(sys.byteorder == "little", "OCSR14 requires little-endian host byte order")
    _ocsr14_require(isinstance(blob, (bytes, bytearray, memoryview)), "OCSR14 input must be bytes-like")
    view = memoryview(blob)
    cap = min(int(max_bytes), OCSR14_LIMIT)
    _ocsr14_require(OCSR14_HEADER.size <= len(view) <= cap, "OCSR14 wire size out of bounds")
    blob_digest = hashlib.sha256(view).digest()
    if expected_sha256 is not None:
        _ocsr14_require(blob_digest == expected_sha256, "OCSR14 artifact SHA-256 mismatch")

    magic, flags, *dims, tok_sha, payload_digest = OCSR14_HEADER.unpack_from(view)
    _ocsr14_require(magic == OCSR14_MAGIC, "OCSR14 invalid magic/version")
    _ocsr14_require(flags == OCSR14_MODE_ANS, f"OCSR14 expected mode=5 flags=5, got {flags}")
    if expected_tokenizer_sha256 is not None:
        _ocsr14_require(tok_sha == expected_tokenizer_sha256, "OCSR14 tokenizer SHA-256 mismatch")
    if expected_payload_sha256 is not None:
        _ocsr14_require(payload_digest == expected_payload_sha256, "OCSR14 expected payload SHA-256 mismatch")

    v = int(vocab_size)
    spec = ocsr14_layout(dims, vocab_size=v)
    body = view[OCSR14_HEADER.size :]
    frame_inputs: list[tuple[int, str]] = []
    for j, g in enumerate(OCSR14_GROUPS):
        r, n = int(dims[2 * j]), int(dims[2 * j + 1])
        if g != "uni":
            frame_inputs.append((v, "direct"))
        frame_inputs.extend([(r, "direct" if g == "uni" else "high"), (r, "row"), (n, "mapped" if g == "uni" else "direct")])
        frame_inputs.extend([(n, "high")] if g == "uni" else [(r, "mapped"), (n - r, "mapped")])
    decoded, pos = _ocsr14_ans_decode_frames(body, frame_inputs)
    frames = iter(decoded)
    out: dict[str, np.ndarray] = {}
    for j, g in enumerate(OCSR14_GROUPS):
        p = f"lex.{g}."
        r, n = int(dims[2 * j]), int(dims[2 * j + 1])
        starts = None
        if g != "uni":
            counts = next(frames)
            prev = out[p + "prev_offsets"] = _ocsr14_prefix_u32(counts)
            _ocsr14_require(int(prev[-1]) == r, f"OCSR14 {g} bucket count sum mismatch")
            starts = prev[:-1][counts != 0]
        key_deltas = next(frames)
        keys = out[p + ("keys" if g == "uni" else "cur_keys")] = _ocsr14_segmented_u16(key_deltas, starts)
        lengths = next(frames)
        ptr = out[p + "indptr"] = _ocsr14_prefix_u32(lengths)
        _ocsr14_require(
            int(ptr[-1]) == n and int(lengths.min()) >= 1 and int(lengths.max()) <= 32,
            f"OCSR14 {g} decoded row lengths out of bounds",
        )
        ids = next(frames)
        _ocsr14_require(int(keys.max()) < v, f"OCSR14 {g} key out of range")
        _ocsr14_restore_candidate_ids(
            ids, keys, lengths, out["lex.bi.cur_keys"], out["lex.bi.prev_offsets"], v
        )
        if g == "uni":
            weights = -np.cumsum(next(frames), dtype="<u2")
        else:
            weights = np.repeat(next(frames), lengths)
            mask = np.ones(n, dtype=bool)
            mask[ptr[1:] - 1] = False
            residuals = next(frames)
            if n > r:
                weights[mask] += residuals
            else:
                _ocsr14_require(residuals.size == 0, "OCSR14 unexpected non-empty residual frame")
        out[p + "ids"] = ids
        out[p + "log2_weights"] = weights

    stem_spec = {k: entry for k, entry in spec.items() if k.startswith("stem.")}
    stem_nbytes = _ocsr14_spec_size(stem_spec)
    _ocsr14_require(pos + stem_nbytes == len(body), "OCSR14 trailing or truncated stem LUT tail")
    for key, array in _ocsr14_views(body[pos : pos + stem_nbytes], stem_spec).items():
        out[key] = array.copy()

    _ocsr14_require(_ocsr14_payload_digest(out, spec) == payload_digest, "OCSR14 decoded payload SHA-256 mismatch")
    ocsr14_validate_arrays(out, vocab_size=v, sep_token_id=sep_token_id)

    info = {
        "dims": tuple(int(d) for d in dims),
        "raw_bytes": _ocsr14_spec_size(spec),
        "blob_bytes": len(view),
        "payload_sha256": payload_digest.hex(),
        "blob_sha256": blob_digest.hex(),
        "tokenizer_sha256": tok_sha.hex(),
    }
    return out, info


def read_ocsr14_file(
    path: str | Path,
    *,
    max_bytes: int = OCSR14_LIMIT,
    allowed_root: str | Path | None = None,
) -> bytes:
    """Safely read an ``OCSR14`` file with symlink/reparse checks, ``allowed_root``, ``O_NOFOLLOW``, ``S_ISREG``, and 16 MiB cap."""
    raw_path = Path(path)
    _assert_no_symlink_or_reparse_chain(raw_path, label="OCSR14 file")
    real_p = os.path.normcase(os.path.realpath(str(raw_path)))
    if allowed_root is not None:
        root_base = os.path.normcase(os.path.realpath(str(allowed_root)))
        if not real_p.startswith(_root_prefix(root_base)):
            raise ValueError(f"OCSR14 file resolves outside allowed root {root_base}: {raw_path}")
    cap = min(int(max_bytes), OCSR14_LIMIT)
    flags = os.O_RDONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_NOFOLLOW", 0)
    try:
        fd = os.open(real_p, flags)
    except FileNotFoundError as exc:
        raise FileNotFoundError(f"OCSR14 file does not exist: {raw_path}") from exc
    except OSError as exc:
        raise ValueError(f"Refusing OCSR14 file {raw_path}: {exc}") from exc
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise ValueError(f"OCSR14 path is not a regular file: {raw_path}")
        fsize = int(st.st_size)
        _ocsr14_require(OCSR14_HEADER.size <= fsize <= cap, f"OCSR14 file size {fsize} out of bounds [108, {cap}]")
        with os.fdopen(fd, "rb", closefd=False) as fh:
            data = fh.read(fsize + 1)
        _ocsr14_require(len(data) == fsize, f"OCSR14 file size changed during read: {raw_path}")
        return data
    finally:
        os.close(fd)


def _csr_to_ocsr14_arrays(
    *,
    csr_tensors: Mapping[str, torch.Tensor],
    morph_stem_of_tok: torch.Tensor,
    morph_indptr: torch.Tensor,
    morph_members: torch.Tensor,
    vocab_size: int,
    sep_token_id: int,
) -> dict[str, np.ndarray]:
    """Convert CSR v1 ``mkn_u16_v1`` (uni/bi/skip) + morphology CSR tensors into canonical ``OCSR14`` arrays."""
    v = int(vocab_size)
    _ocsr14_require(1 <= v <= 32768, f"OCSR14 rans_v1 requires vocab_size in [1, 32768], got {v}")
    arrays: dict[str, np.ndarray] = {}
    for g in ("bi", "skip"):
        keys_u32 = csr_tensors[f"cplm_head.lex_{g}_keys"].detach().cpu().numpy().astype(np.uint32, copy=False)
        ip = csr_tensors[f"cplm_head.lex_{g}_indptr"].detach().cpu().numpy().astype("<u4", copy=True)
        ids = csr_tensors[f"cplm_head.lex_{g}_ids"].detach().cpu().numpy().astype("<u2", copy=True)
        w = csr_tensors[f"cplm_head.lex_{g}_cnts"].detach().cpu().numpy().astype("<u2", copy=True)
        prev_tok = (keys_u32 >> np.uint32(16)).astype(np.int64)
        cur_keys = (keys_u32 & np.uint32(0xFFFF)).astype("<u2")
        counts = np.bincount(prev_tok, minlength=v).astype("<u4")
        prev_offsets = _ocsr14_prefix_u32(counts)
        arrays[f"lex.{g}.indptr"] = np.ascontiguousarray(ip)
        arrays[f"lex.{g}.prev_offsets"] = np.ascontiguousarray(prev_offsets)
        arrays[f"lex.{g}.cur_keys"] = np.ascontiguousarray(cur_keys)
        arrays[f"lex.{g}.ids"] = np.ascontiguousarray(ids)
        arrays[f"lex.{g}.log2_weights"] = np.ascontiguousarray(w)
    arrays["lex.uni.indptr"] = np.ascontiguousarray(csr_tensors["cplm_head.lex_uni_indptr"].detach().cpu().numpy().astype("<u4", copy=True))
    arrays["lex.uni.ids"] = np.ascontiguousarray(csr_tensors["cplm_head.lex_uni_ids"].detach().cpu().numpy().astype("<u2", copy=True))
    arrays["lex.uni.keys"] = np.ascontiguousarray(csr_tensors["cplm_head.lex_uni_keys"].detach().cpu().numpy().astype("<u2", copy=True))
    arrays["lex.uni.log2_weights"] = np.ascontiguousarray(csr_tensors["cplm_head.lex_uni_cnts"].detach().cpu().numpy().astype("<u2", copy=True))
    arrays["stem.indptr"] = np.ascontiguousarray(morph_indptr.detach().cpu().numpy().astype("<u2", copy=True))
    arrays["stem.members_of_stem"] = np.ascontiguousarray(morph_members.detach().cpu().numpy().astype("<u2", copy=True))
    arrays["stem.stem_of_tok"] = np.ascontiguousarray(morph_stem_of_tok.detach().cpu().numpy().astype("<i2", copy=True))
    ocsr14_validate_arrays(arrays, vocab_size=v, sep_token_id=sep_token_id)
    return arrays


def _ocsr14_arrays_to_dense_and_morph(
    arrays: Mapping[str, np.ndarray],
    *,
    vocab_size: int,
    top_k: int,
    max_dense_bytes: int,
) -> tuple[dict[str, torch.Tensor], dict[str, int]]:
    """Expand validated ``OCSR14`` arrays back to Orrery dense ``lex_*`` buffers + ``morph_*`` CSR tensors."""
    v = int(vocab_size)
    k_lim = int(top_k)
    uni_r = int(arrays["lex.uni.indptr"].size - 1)
    bi_r = int(arrays["lex.bi.indptr"].size - 1)
    skip_r = int(arrays["lex.skip.indptr"].size - 1)
    _check_dense_expansion_budget(
        uni_rows=uni_r,
        bi_rows=bi_r,
        skip_rows=skip_r,
        top_k=k_lim,
        vocab_size=v,
        max_dense_bytes=max_dense_bytes,
    )
    out: dict[str, torch.Tensor] = {}
    counts_summary: dict[str, int] = {
        "uni_rows": uni_r,
        "bi_rows": bi_r,
        "skip_rows": skip_r,
        "uni_nnz": int(arrays["lex.uni.ids"].size),
        "bi_nnz": int(arrays["lex.bi.ids"].size),
        "skip_nnz": int(arrays["lex.skip.ids"].size),
        "morph_classes": int(arrays["stem.indptr"].size - 1),
        "morph_members": int(arrays["stem.members_of_stem"].size),
    }
    for g in ("uni", "bi", "skip"):
        ip = arrays[f"lex.{g}.indptr"].astype(np.int64, copy=False)
        ids = arrays[f"lex.{g}.ids"].astype(np.int32, copy=False)
        codes = arrays[f"lex.{g}.log2_weights"]
        r = int(ip.size - 1)
        n = int(ids.size)
        row_lens = np.diff(ip)
        _ocsr14_require(int(row_lens.max()) <= k_lim, f"OCSR14 {g} row length exceeds top_k={k_lim}")
        if g == "uni":
            keys_i64 = arrays["lex.uni.keys"].astype(np.int64)
        else:
            prev_off = arrays[f"lex.{g}.prev_offsets"]
            prev_tok = np.repeat(np.arange(v, dtype=np.int64), np.diff(prev_off).astype(np.int64, copy=False))
            cur_tok = arrays[f"lex.{g}.cur_keys"].astype(np.int64, copy=False)
            keys_i64 = (prev_tok << 32) | cur_tok
        cnts_f32 = decode_mkn_u16(codes, g)
        dense_ids = np.full((r, k_lim), v, dtype=np.int32)
        dense_cnts = np.zeros((r, k_lim), dtype=np.float32)
        row_idx = np.repeat(np.arange(r, dtype=np.int64), row_lens)
        col_idx = np.arange(n, dtype=np.int64) - np.repeat(ip[:-1], row_lens)
        dense_ids[row_idx, col_idx] = ids
        dense_cnts[row_idx, col_idx] = cnts_f32
        out[f"cplm_head.lex_{g}_keys"] = torch.from_numpy(np.ascontiguousarray(keys_i64, dtype=np.int64))
        out[f"cplm_head.lex_{g}_ids"] = torch.from_numpy(np.ascontiguousarray(dense_ids, dtype=np.int32))
        out[f"cplm_head.lex_{g}_cnts"] = torch.from_numpy(np.ascontiguousarray(dense_cnts, dtype=np.float32))
    out["cplm_head.morph_stem_of_tok"] = torch.from_numpy(np.ascontiguousarray(arrays["stem.stem_of_tok"], dtype=np.dtype("<i2")))
    out["cplm_head.morph_indptr"] = torch.from_numpy(np.ascontiguousarray(arrays["stem.indptr"], dtype=np.dtype("<u2")))
    out["cplm_head.morph_members"] = torch.from_numpy(np.ascontiguousarray(arrays["stem.members_of_stem"], dtype=np.dtype("<u2")))
    return out, counts_summary


def encode_lexical_tables_rans(
    *,
    uni_keys: torch.Tensor,
    uni_ids: torch.Tensor,
    uni_cnts: torch.Tensor,
    bi_keys: torch.Tensor,
    bi_ids: torch.Tensor,
    bi_cnts: torch.Tensor,
    skip_keys: torch.Tensor,
    skip_ids: torch.Tensor,
    skip_cnts: torch.Tensor,
    morph_stem_of_tok: torch.Tensor,
    morph_indptr: torch.Tensor,
    morph_members: torch.Tensor,
    vocab_size: int,
    top_k: int,
    sep_token_id: int = OCSR14_DEFAULT_SEP_ID,
    tokenizer_sha256: bytes = OCSR14_DEFAULT_TOKEN_SHA256,
) -> tuple[dict[str, torch.Tensor], dict[str, str]]:
    """Pack dense CPLM ``mkn_u16_v1`` (uni/bi/skip) + morphology CSR tables into a single ``U8`` ``OCSR14`` blob."""
    _ocsr14_require(1 <= int(vocab_size) <= 32768, f"rans_v1 requires vocab_size in [1, 32768], got {vocab_size}")
    _ocsr14_require(1 <= int(top_k) <= 32, f"rans_v1 requires top_k in [1, 32], got {top_k}")
    csr_tensors, csr_meta = encode_lexical_tables_csr(
        uni_keys=uni_keys,
        uni_ids=uni_ids,
        uni_cnts=uni_cnts,
        bi_keys=bi_keys,
        bi_ids=bi_ids,
        bi_cnts=bi_cnts,
        skip_keys=skip_keys,
        skip_ids=skip_ids,
        skip_cnts=skip_cnts,
        vocab_size=vocab_size,
        top_k=top_k,
        counts_mode="u16",
        score_encoding=SCORE_ENCODING_MKN_U16,
    )
    arrays = _csr_to_ocsr14_arrays(
        csr_tensors=csr_tensors,
        morph_stem_of_tok=morph_stem_of_tok,
        morph_indptr=morph_indptr,
        morph_members=morph_members,
        vocab_size=vocab_size,
        sep_token_id=sep_token_id,
    )
    blob = encode_ocsr14_rans(
        arrays,
        vocab_size=vocab_size,
        sep_token_id=sep_token_id,
        tokenizer_sha256=tokenizer_sha256,
    )
    raw_bytes_len = len(ocsr14_raw_bytes(arrays, vocab_size=vocab_size))
    _magic, _flags, *_dims, _tok_sha, payload_digest = OCSR14_HEADER.unpack_from(blob)
    blob_sha_hex = hashlib.sha256(blob).hexdigest()
    blob_tensor = torch.from_numpy(np.frombuffer(blob, dtype=np.uint8).copy())
    rans_meta: dict[str, str] = {
        "orrery_cplm_lex_format": LEX_FORMAT_RANS_V1,
        "orrery_cplm_lex_score_encoding": SCORE_ENCODING_MKN_U16,
        "orrery_cplm_lex_vocab_size": str(int(vocab_size)),
        "orrery_cplm_lexical_top_k": str(int(top_k)),
        "orrery_cplm_lex_rans_raw_bytes": str(raw_bytes_len),
        "orrery_cplm_lex_rans_payload_sha256": payload_digest.hex(),
        "orrery_cplm_lex_rans_blob_sha256": blob_sha_hex,
        "orrery_cplm_lex_rans_tokenizer_sha256": bytes(tokenizer_sha256).hex(),
        "orrery_cplm_lex_uni_rows": csr_meta["orrery_cplm_lex_uni_rows"],
        "orrery_cplm_lex_bi_rows": csr_meta["orrery_cplm_lex_bi_rows"],
        "orrery_cplm_lex_skip_rows": csr_meta["orrery_cplm_lex_skip_rows"],
        "orrery_cplm_lex_uni_nnz": csr_meta["orrery_cplm_lex_uni_nnz"],
        "orrery_cplm_lex_bi_nnz": csr_meta["orrery_cplm_lex_bi_nnz"],
        "orrery_cplm_lex_skip_nnz": csr_meta["orrery_cplm_lex_skip_nnz"],
        "orrery_cplm_lex_morph_classes": str(int(arrays["stem.indptr"].size - 1)),
        "orrery_cplm_lex_morph_members": str(int(arrays["stem.members_of_stem"].size)),
    }
    return {LEX_RANS_BLOB_KEY: blob_tensor}, rans_meta


def decode_lexical_tables_rans(
    tensors: Mapping[str, torch.Tensor],
    metadata: Mapping[str, str],
    *,
    expected_vocab_size: int | None = None,
    expected_top_k: int | None = None,
    max_dense_bytes: int = _MAX_DENSE_BYTES,
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """Fail-closed decoder from ``rans_v1`` sidecar tensor/metadata back to dense CPLM + morphology tensors."""
    fmt = metadata.get("orrery_cplm_lex_format")
    _ocsr14_require(fmt == LEX_FORMAT_RANS_V1, f"Expected orrery_cplm_lex_format={LEX_FORMAT_RANS_V1!r}, got {fmt!r}")
    if "orrery_cplm_lex_overlap_detected" in metadata and metadata["orrery_cplm_lex_overlap_detected"] != "0":
        raise ValueError("Refusing CPLM rans_v1 sidecar with overlap_detected != '0'")
    score_enc = metadata.get("orrery_cplm_lex_score_encoding")
    _ocsr14_require(score_enc == SCORE_ENCODING_MKN_U16, f"rans_v1 requires score_encoding={SCORE_ENCODING_MKN_U16!r}, got {score_enc!r}")
    if metadata.get("orrery_cplm_use_skip_bigram") != "1":
        raise ValueError("CPLM rans_v1 sidecar requires explicit orrery_cplm_use_skip_bigram=1")
    if metadata.get("orrery_cplm_use_subword_morphology") != "1":
        raise ValueError("CPLM rans_v1 sidecar requires explicit orrery_cplm_use_subword_morphology=1")
    _validate_lexical_feature_metadata(
        metadata,
        lex_fmt=fmt,
        score_encoding=score_enc,
        label="CPLM rans_v1 sidecar",
    )

    vocab_size = _parse_strict_uint(metadata, "orrery_cplm_lex_vocab_size", allow_zero=False, max_val=32768)
    if expected_vocab_size is not None:
        _ocsr14_require(vocab_size == int(expected_vocab_size), f"rans_v1 vocab_size mismatch: {vocab_size} != {expected_vocab_size}")
    top_k = _parse_strict_uint(metadata, "orrery_cplm_lexical_top_k", allow_zero=False, max_val=32)
    if expected_top_k is not None:
        _ocsr14_require(top_k == int(expected_top_k), f"rans_v1 top_k mismatch: {top_k} != {expected_top_k}")
    raw_bytes_exp = _parse_strict_uint(metadata, "orrery_cplm_lex_rans_raw_bytes", allow_zero=False, max_val=OCSR14_LIMIT)
    payload_sha_hex = metadata.get("orrery_cplm_lex_rans_payload_sha256", "")
    _ocsr14_require(isinstance(payload_sha_hex, str) and bool(_LOWER_SHA256_RE.fullmatch(payload_sha_hex)), "Invalid orrery_cplm_lex_rans_payload_sha256")
    blob_sha_opt: bytes | None = None
    if "orrery_cplm_lex_rans_blob_sha256" in metadata:
        bhex = metadata["orrery_cplm_lex_rans_blob_sha256"]
        _ocsr14_require(isinstance(bhex, str) and bool(_LOWER_SHA256_RE.fullmatch(bhex)), "Invalid orrery_cplm_lex_rans_blob_sha256")
        blob_sha_opt = bytes.fromhex(bhex)
    tok_sha_opt: bytes | None = None
    if "orrery_cplm_lex_rans_tokenizer_sha256" in metadata:
        thex = metadata["orrery_cplm_lex_rans_tokenizer_sha256"]
        _ocsr14_require(isinstance(thex, str) and bool(_LOWER_SHA256_RE.fullmatch(thex)), "Invalid orrery_cplm_lex_rans_tokenizer_sha256")
        tok_sha_opt = bytes.fromhex(thex)
    sep_token_id = (
        _parse_strict_uint(metadata, "orrery_bos_token_id", max_val=vocab_size - 1)
        if "orrery_bos_token_id" in metadata
        else OCSR14_DEFAULT_SEP_ID
    )

    lex_keys = sorted(k for k in tensors if k.startswith("cplm_head.lex_"))
    _ocsr14_require(lex_keys == [LEX_RANS_BLOB_KEY], f"rans_v1 sidecar must contain only {LEX_RANS_BLOB_KEY!r}, got {lex_keys}")
    for packed_k in _MORPH_BUFFER_KEYS:
        _ocsr14_require(packed_k not in tensors, f"rans_v1 sidecar must omit packed morphology buffer {packed_k!r}")
    blob_t = tensors[LEX_RANS_BLOB_KEY]
    _ocsr14_require(blob_t.ndim == 1 and blob_t.dtype == torch.uint8, f"{LEX_RANS_BLOB_KEY!r} must be 1-D uint8")
    blob_nbytes = int(blob_t.shape[0])
    _ocsr14_require(
        OCSR14_HEADER.size <= blob_nbytes <= OCSR14_LIMIT,
        f"OCSR14 wire size out of bounds: {blob_nbytes} bytes (expected [{OCSR14_HEADER.size}, {OCSR14_LIMIT}])",
    )
    blob = blob_t.detach().cpu().contiguous().numpy().tobytes()

    arrays, dec_info = decode_ocsr14_rans(
        blob,
        expected_sha256=blob_sha_opt,
        expected_payload_sha256=bytes.fromhex(payload_sha_hex),
        expected_tokenizer_sha256=tok_sha_opt,
        vocab_size=vocab_size,
        sep_token_id=sep_token_id,
    )
    _ocsr14_require(dec_info["raw_bytes"] == raw_bytes_exp, f"rans_v1 raw_bytes mismatch: decoded={dec_info['raw_bytes']}, metadata={raw_bytes_exp}")
    dense_and_morph, counts = _ocsr14_arrays_to_dense_and_morph(
        arrays, vocab_size=vocab_size, top_k=top_k, max_dense_bytes=max_dense_bytes
    )
    validate_subword_morphology_csr(
        dense_and_morph["cplm_head.morph_stem_of_tok"],
        dense_and_morph["cplm_head.morph_indptr"],
        dense_and_morph["cplm_head.morph_members"],
        vocab_size=vocab_size,
        sep_token_id=sep_token_id,
        require_nonempty=True,
    )
    info: dict[str, Any] = {
        "format": LEX_FORMAT_RANS_V1,
        "score_encoding": SCORE_ENCODING_MKN_U16,
        "vocab_size": vocab_size,
        "top_k": top_k,
        "raw_bytes": dec_info["raw_bytes"],
        "blob_bytes": dec_info["blob_bytes"],
        "payload_sha256": dec_info["payload_sha256"],
        "blob_sha256": dec_info["blob_sha256"],
        "tokenizer_sha256": dec_info["tokenizer_sha256"],
        **counts,
    }
    return dense_and_morph, info


class LexScoreWithHits(NamedTuple):
    """Single-row causal lexical score with zero-overhead bigram/skip hit flags."""

    probability: float
    coverage: float
    confidence: float
    has_bigram_hit: bool
    has_skip_hit: bool


def _build_seen_successors_and_segment_start(
    context: Sequence[int] | np.ndarray,
    *,
    vocab_size: int,
    sep_token_id: int,
) -> tuple[set[int], int]:
    """Match ``score_lane07.cpp`` ``BuildSeenSuccessors`` and ``SegmentStart`` semantics."""
    n = len(context)
    last_sep = -1
    for i in range(n):
        if int(context[i]) == sep_token_id:
            last_sep = i
    if last_sep >= 0:
        seg_start = last_sep + 1
    else:
        seg_start = n
        for i in range(n):
            tok = int(context[i])
            if 0 <= tok < vocab_size:
                seg_start = i
                break
    seen: set[int] = set()
    begin = last_sep + 1 if last_sep >= 0 else 0
    have_first = False
    for i in range(begin, n):
        tok = int(context[i])
        if tok < 0 or tok >= vocab_size:
            continue
        if have_first:
            seen.add(tok)
        have_first = True
    return seen, seg_start


def score_lex(
    groups: Mapping[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    context: Sequence[int] | np.ndarray,
    target: int,
    *,
    vocab_size: int = OCSR14_DEFAULT_VOCAB_SIZE,
    sep_token_id: int = OCSR14_DEFAULT_SEP_ID,
    scales: tuple[float, float, float] = (1.0, 1.0, 0.5),
    return_hit_flags: bool = False,
) -> tuple[float, float, float] | LexScoreWithHits:
    """Single-pass causal CSR lexical scorer matching ``score_lane07.cpp``.

    Each entry in ``groups`` (optional keys ``"uni"``, ``"bi"``, ``"skip"``) is a
    4-tuple ``(keys, indptr, ids, weights)`` with ascending ``keys``. When
    ``return_hit_flags=False`` (default), returns ``(probability, coverage, confidence)``;
    when ``True``, returns :class:`LexScoreWithHits` with exact unseen-masked
    ``has_bigram_hit`` and ``has_skip_hit`` flags at zero extra archive/resident bytes.
    """
    if isinstance(vocab_size, bool) or int(vocab_size) < 1:
        raise ValueError(f"vocab_size must be a positive int, got {vocab_size!r}")
    if isinstance(sep_token_id, bool) or int(sep_token_id) < 0:
        raise ValueError(f"sep_token_id must be a non-negative int, got {sep_token_id!r}")
    if len(scales) != 3 or not all(
        not isinstance(s, bool) and math.isfinite(float(s)) and float(s) >= 0.0 for s in scales
    ):
        raise ValueError(f"scales must be 3 non-negative finite floats, got {scales!r}")
    v = int(vocab_size)
    sep = int(sep_token_id)
    tgt = int(target)
    n = len(context)
    if n == 0 or tgt < 0 or tgt >= v:
        if return_hit_flags:
            return LexScoreWithHits(0.0, 0.0, 0.0, False, False)
        return (0.0, 0.0, 0.0)
    last = int(context[n - 1])
    if last < 0 or last >= v:
        if return_hit_flags:
            return LexScoreWithHits(0.0, 0.0, 0.0, False, False)
        return (0.0, 0.0, 0.0)

    seen, seg_start = _build_seen_successors_and_segment_start(context, vocab_size=v, sep_token_id=sep)
    shift = max(1, (v - 1).bit_length())
    key_uni: int | None = last
    key_bi: int | None = None
    key_skip: int | None = None
    if n - 2 >= seg_start:
        prev1 = int(context[n - 2])
        if 0 <= prev1 < v:
            key_bi = (prev1 << shift) | last
            if n - 3 >= seg_start:
                prev2 = int(context[n - 3])
                if 0 <= prev2 < v:
                    key_skip = (prev2 << shift) | last

    group_specs = (("uni", key_uni, float(scales[0])), ("bi", key_bi, float(scales[1])), ("skip", key_skip, float(scales[2])))
    # Running-maximum normalization prevents finite large-scale masses (e.g. 1e308) from
    # overflowing total_mass to inf and silently collapsing true probabilities to 0.0.
    m_max = 0.0
    total_scaled = 0.0
    target_scaled = 0.0
    has_bigram_hit = False
    has_skip_hit = False

    for group_name, key, scale in group_specs:
        if key is None or scale == 0.0:
            continue
        table = groups.get(group_name)
        if table is None:
            continue
        keys_arr, ptr_arr, ids_arr, weights_arr = table
        n_rows = len(keys_arr)
        if n_rows == 0:
            continue
        if len(ptr_arr) != n_rows + 1:
            raise ValueError(
                f"score_lex group {group_name!r}: indptr length {len(ptr_arr)} != len(keys) + 1 ({n_rows + 1})"
            )
        row_idx = int(np.searchsorted(keys_arr, key, side="left"))
        if row_idx >= n_rows or int(keys_arr[row_idx]) != key:
            continue
        begin = int(ptr_arr[row_idx])
        end = int(ptr_arr[row_idx + 1])
        if begin < 0 or end < begin or end > len(ids_arr) or end > len(weights_arr):
            raise ValueError(
                f"score_lex group {group_name!r}: invalid CSR slice [{begin}, {end}) for row {row_idx}"
            )
        group_has_hit = False
        for idx in range(begin, end):
            tok = int(ids_arr[idx])
            if 0 <= tok < v and tok in seen:
                continue
            mass = float(weights_arr[idx]) * scale
            if not (mass > 0.0 and math.isfinite(mass)):
                continue
            group_has_hit = True
            if mass > m_max:
                if m_max > 0.0:
                    ratio = m_max / mass
                    total_scaled *= ratio
                    target_scaled *= ratio
                m_max = mass
            scaled = mass / m_max
            total_scaled += scaled
            if tok == tgt:
                target_scaled += scaled
        if group_name == "bi" and group_has_hit:
            has_bigram_hit = True
        elif group_name == "skip" and group_has_hit:
            has_skip_hit = True

    if m_max > 0.0 and total_scaled > 0.0:
        prob = target_scaled / total_scaled
        cov = 1.0
        conf = 1.0 / total_scaled
    else:
        prob = 0.0
        cov = 0.0
        conf = 0.0
    if return_hit_flags:
        return LexScoreWithHits(prob, cov, conf, has_bigram_hit, has_skip_hit)
    return (prob, cov, conf)


def score_lex_with_hits(
    groups: Mapping[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    context: Sequence[int] | np.ndarray,
    target: int,
    *,
    vocab_size: int = OCSR14_DEFAULT_VOCAB_SIZE,
    sep_token_id: int = OCSR14_DEFAULT_SEP_ID,
    scales: tuple[float, float, float] = (1.0, 1.0, 0.5),
) -> LexScoreWithHits:
    """Typed wrapper around :func:`score_lex` returning ``LexScoreWithHits``."""
    return cast(
        LexScoreWithHits,
        score_lex(
            groups,
            context,
            target,
            vocab_size=vocab_size,
            sep_token_id=sep_token_id,
            scales=scales,
            return_hit_flags=True,
        ),
    )


def _require_strict_finite_float(val: Any, *, label: str) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float, np.integer, np.floating)):
        raise ValueError(f"{label} must be a finite number, got {type(val).__name__}")
    try:
        out = float(val)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{label} must be a finite number, got {val!r}") from exc
    if not math.isfinite(out):
        raise ValueError(f"{label} must be finite, got {val!r}")
    return out


def _require_strict_nonneg_int(val: Any, *, label: str) -> int:
    if isinstance(val, bool) or not isinstance(val, (int, np.integer)):
        raise ValueError(f"{label} must be a non-negative integer, got {type(val).__name__}")
    out = int(val)
    if out < 0:
        raise ValueError(f"{label} must be >= 0, got {out}")
    return out


def _require_float32_compat(val: float, *, label: str, min_positive: float | None = None) -> float:
    if not math.isfinite(val) or abs(val) > _F32_MAX:
        raise ValueError(f"{label} exceeds IEEE-754 float32 finite range (±{_F32_MAX}): {val!r}")
    try:
        f32 = float(struct.unpack("<f", struct.pack("<f", val))[0])
    except OverflowError as exc:
        raise ValueError(f"{label} overflows IEEE-754 float32: {val!r}") from exc
    if not math.isfinite(f32):
        raise ValueError(f"{label} converts to non-finite float32: {val!r}")
    if val != 0.0 and f32 == 0.0:
        raise ValueError(f"{label} underflows IEEE-754 float32 to zero: {val!r} -> {f32!r}")
    if min_positive is not None and not (f32 > min_positive):
        raise ValueError(
            f"{label} underflows IEEE-754 float32 positive threshold (>{min_positive}): {val!r} -> {f32!r}"
        )
    return val


def _require_finite_float_tuple(
    vals: Any,
    *,
    expected_len: int,
    label: str,
    strictly_positive: bool = False,
    require_float32: bool = False,
    f32_min_positive: float | None = None,
) -> tuple[float, ...]:
    if not isinstance(vals, (list, tuple, np.ndarray)):
        raise ValueError(f"{label} must be a sequence of length {expected_len}, got {type(vals).__name__}")
    if isinstance(vals, np.ndarray) and vals.ndim != 1:
        raise ValueError(f"{label} must be 1-D of length {expected_len}, got shape {vals.shape}")
    if len(vals) != expected_len:
        raise ValueError(f"{label} must have exact length {expected_len}, got {len(vals)}")
    out: list[float] = []
    for i, item in enumerate(vals):
        f = _require_strict_finite_float(item, label=f"{label}[{i}]")
        if strictly_positive and f <= 0.0:
            raise ValueError(f"{label}[{i}] must be strictly positive, got {f!r}")
        if require_float32:
            _require_float32_compat(f, label=f"{label}[{i}]", min_positive=f32_min_positive)
        out.append(f)
    return tuple(out)


def _stable_sigmoid(z: np.ndarray | float) -> np.ndarray:
    """Overflow-safe IEEE-754 logistic sigmoid handling extreme ±500 logits without warnings."""
    arr = np.asarray(z, dtype=np.float64)
    if not bool(np.all(np.isfinite(arr))):
        raise ValueError("Non-finite logit in _stable_sigmoid")
    out = np.empty_like(arr, dtype=np.float64)
    pos = arr >= 0.0
    if bool(pos.any()):
        ez_neg = np.exp(-np.minimum(arr[pos], 709.0))
        out[pos] = 1.0 / (1.0 + ez_neg)
    neg = ~pos
    if bool(neg.any()):
        ez_pos = np.exp(np.maximum(arr[neg], -709.0))
        out[neg] = ez_pos / (1.0 + ez_pos)
    return out


def build_richgate_6f_features(
    base_novel_entropy: np.ndarray | Sequence[float],
    lex_max_prob: np.ndarray | Sequence[float],
    has_bigram_hit: np.ndarray | Sequence[float | bool],
    has_skip_hit: np.ndarray | Sequence[float | bool],
    pointer_seen_mass: np.ndarray | Sequence[float],
) -> np.ndarray:
    """Build exact Wave-15G ``(N, 6)`` contextual richgate design matrix.

    Columns: ``[1.0, base_novel_entropy, log1p(max(lex_max_prob, 0)), has_bigram_hit, has_skip_hit, pointer_seen_mass]``.
    """
    bne = np.asarray(base_novel_entropy, dtype=np.float64)
    lmp = np.asarray(lex_max_prob, dtype=np.float64)
    hbi = np.asarray(has_bigram_hit, dtype=np.float64)
    hsk = np.asarray(has_skip_hit, dtype=np.float64)
    psm = np.asarray(pointer_seen_mass, dtype=np.float64)
    if not (bne.ndim == 1 and lmp.ndim == 1 and hbi.ndim == 1 and hsk.ndim == 1 and psm.ndim == 1):
        raise ValueError("All richgate feature vectors must be 1-D")
    n = bne.shape[0]
    if not (lmp.shape[0] == n and hbi.shape[0] == n and hsk.shape[0] == n and psm.shape[0] == n):
        raise ValueError("All richgate feature vectors must have identical length")
    for name, arr in (
        ("base_novel_entropy", bne),
        ("lex_max_prob", lmp),
        ("has_bigram_hit", hbi),
        ("has_skip_hit", hsk),
        ("pointer_seen_mass", psm),
    ):
        if not bool(np.all(np.isfinite(arr))):
            raise ValueError(f"Non-finite value in richgate feature {name!r}")
    out = np.empty((n, 6), dtype=np.float64)
    out[:, 0] = 1.0
    out[:, 1] = bne
    out[:, 2] = np.log1p(np.maximum(lmp, 0.0))
    out[:, 3] = hbi
    out[:, 4] = hsk
    out[:, 5] = psm
    return out


def score_lex_with_mass_stats(
    groups: Mapping[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    context: Sequence[int] | np.ndarray,
    target: int,
    *,
    vocab_size: int = OCSR14_DEFAULT_VOCAB_SIZE,
    sep_token_id: int = OCSR14_DEFAULT_SEP_ID,
    scales: tuple[float, float, float] = (1.0, 1.0, 0.5),
) -> tuple[LexScoreWithHits, float, float, float]:
    """Compute native lexical score, hit flags, and Wave-21 lane05 ``noC3`` continuous mass features.

    Returns ``(LexScoreWithHits, log1p_bigram_mass, log1p_skip_mass, bigram_skip_agreement)``
    matching ``run_lane05_ab.py`` lines 168-171 verbatim with 0 extra archive bytes.
    """
    base_res = score_lex_with_hits(
        groups, context, target, vocab_size=vocab_size, sep_token_id=sep_token_id, scales=scales
    )
    v = int(vocab_size)
    sep = int(sep_token_id)
    n = len(context)
    if n < 2:
        return base_res, 0.0, 0.0, 0.0
    last = int(context[n - 1])
    if last < 0 or last >= v:
        return base_res, 0.0, 0.0, 0.0
    seen, seg_start = _build_seen_successors_and_segment_start(context, vocab_size=v, sep_token_id=sep)
    shift = max(1, (v - 1).bit_length())
    key_bi: int | None = None
    key_skip: int | None = None
    if n - 2 >= seg_start:
        prev1 = int(context[n - 2])
        if 0 <= prev1 < v:
            key_bi = (prev1 << shift) | last
            if n - 3 >= seg_start:
                prev2 = int(context[n - 3])
                if 0 <= prev2 < v:
                    key_skip = (prev2 << shift) | last
    parts: dict[str, dict[int, float]] = {"bi": {}, "skip": {}}
    for group_name, key, scale in (("bi", key_bi, float(scales[1])), ("skip", key_skip, float(scales[2]))):
        if key is None or scale == 0.0:
            continue
        table = groups.get(group_name)
        if table is None:
            continue
        keys_arr, ptr_arr, ids_arr, weights_arr = table
        n_rows = len(keys_arr)
        if n_rows == 0:
            continue
        row_idx = int(np.searchsorted(keys_arr, key, side="left"))
        if row_idx >= n_rows or int(keys_arr[row_idx]) != key:
            continue
        begin = int(ptr_arr[row_idx])
        end = int(ptr_arr[row_idx + 1])
        gmap = parts[group_name]
        for idx in range(begin, end):
            tok = int(ids_arr[idx])
            if 0 <= tok < v and tok in seen:
                continue
            mass = float(weights_arr[idx]) * scale
            if not (mass > 0.0 and math.isfinite(mass)):
                continue
            gmap[tok] = gmap.get(tok, 0.0) + mass
    bi_map = parts["bi"]
    skip_map = parts["skip"]
    b_mass = sum(bi_map.values())
    s_mass = sum(skip_map.values())
    agree = (
        sum(m * skip_map.get(k, 0.0) for k, m in bi_map.items()) / (b_mass * s_mass)
        if (b_mass > 0.0 and s_mass > 0.0)
        else 0.0
    )
    return base_res, math.log1p(b_mass), math.log1p(s_mass), agree


def _validate_richgate_features_cols(features: np.ndarray, *, expected_cols: int, label: str = "features") -> np.ndarray:
    x = np.asarray(features, dtype=np.float64)
    if x.ndim != 2 or x.shape[1] != expected_cols:
        raise ValueError(f"{label} must have shape (N, {expected_cols}), got {x.shape}")
    if x.size > 0 and not bool(np.all(np.isfinite(x))):
        raise ValueError(f"{label} contains non-finite values")
    if x.shape[0] > 0 and not bool(np.allclose(x[:, 0], 1.0, atol=1e-12, rtol=0.0)):
        raise ValueError(f"{label}[:, 0] must be the constant intercept column (1.0)")
    return x


def _validate_richgate_6f_features(features: np.ndarray, *, label: str = "features") -> np.ndarray:
    return _validate_richgate_features_cols(features, expected_cols=6, label=label)


def build_richgate_10f_noc3_features(
    base_novel_entropy: np.ndarray | Sequence[float],
    lex_max_prob: np.ndarray | Sequence[float],
    has_bigram_hit: np.ndarray | Sequence[float | bool],
    has_skip_hit: np.ndarray | Sequence[float | bool],
    pointer_seen_mass: np.ndarray | Sequence[float],
    log1p_bigram_mass: np.ndarray | Sequence[float],
    log1p_skip_mass: np.ndarray | Sequence[float],
    bigram_skip_agreement: np.ndarray | Sequence[float],
    base_top1_prob: np.ndarray | Sequence[float],
) -> np.ndarray:
    """Build exact Wave-21 lane05 ``noC3`` ``(N, 10)`` continuous-mass contextual richgate matrix.

    Columns match ``run_lane05_ab.py`` with C3 columns ``[9, 10]`` removed:
    ``[1.0, base_novel_entropy, log1p(max(lex_max_prob, 0)), has_bigram_hit, has_skip_hit,
       pointer_seen_mass, log1p_bigram_mass, log1p_skip_mass, bigram_skip_agreement, base_top1_prob]``.
    """
    base6 = build_richgate_6f_features(
        base_novel_entropy, lex_max_prob, has_bigram_hit, has_skip_hit, pointer_seen_mass
    )
    n = base6.shape[0]
    lbm = np.asarray(log1p_bigram_mass, dtype=np.float64)
    lsm = np.asarray(log1p_skip_mass, dtype=np.float64)
    bsa = np.asarray(bigram_skip_agreement, dtype=np.float64)
    bt1 = np.asarray(base_top1_prob, dtype=np.float64)
    for name, arr in (
        ("log1p_bigram_mass", lbm),
        ("log1p_skip_mass", lsm),
        ("bigram_skip_agreement", bsa),
        ("base_top1_prob", bt1),
    ):
        if arr.ndim != 1 or arr.shape[0] != n:
            raise ValueError(f"Richgate feature {name!r} must be 1-D of length {n}, got shape {arr.shape}")
        if not bool(np.all(np.isfinite(arr))):
            raise ValueError(f"Non-finite value in richgate feature {name!r}")
    out = np.empty((n, 10), dtype=np.float64)
    out[:, :6] = base6
    out[:, 6] = lbm
    out[:, 7] = lsm
    out[:, 8] = bsa
    out[:, 9] = bt1
    return out


def _standardize_richgate_6f_features(
    features: np.ndarray,
    mean: Sequence[float] | np.ndarray,
    std: Sequence[float] | np.ndarray,
) -> np.ndarray:
    z = features.copy()
    if z.shape[0] > 0:
        mu = np.asarray(mean, dtype=np.float64)
        sd = np.asarray(std, dtype=np.float64)
        z[:, 1:] = (features[:, 1:] - mu) / sd
    return z


@dataclass(frozen=True)
class ContextualRichgate6F:
    """Calibrated Wave-15G Track A ``L4c`` 6-feature contextual logistic richgate."""

    weights: tuple[float, float, float, float, float, float]
    feature_mean: tuple[float, float, float, float, float]
    feature_std: tuple[float, float, float, float, float]
    l2: float = DEFAULT_RICHGATE_L2
    schema_version: str = CONTEXTUAL_RICHGATE_6F_SCHEMA
    stem_mode: str = "uniform"
    train_samples: int = 0
    converged: bool = True
    iterations: int = 0
    train_nll: float | None = None

    def __post_init__(self) -> None:
        if self.schema_version != CONTEXTUAL_RICHGATE_6F_SCHEMA:
            raise ValueError(
                f"Unsupported contextual richgate schema_version {self.schema_version!r}; "
                f"expected {CONTEXTUAL_RICHGATE_6F_SCHEMA!r}"
            )
        w = _require_finite_float_tuple(self.weights, expected_len=6, label="weights", require_float32=True)
        mu = _require_finite_float_tuple(self.feature_mean, expected_len=5, label="feature_mean", require_float32=True)
        sd = _require_finite_float_tuple(
            self.feature_std,
            expected_len=5,
            label="feature_std",
            strictly_positive=True,
            require_float32=True,
            f32_min_positive=_F32_STD_MIN,
        )
        l2_val = _require_strict_finite_float(self.l2, label="l2")
        if l2_val < 0.0:
            raise ValueError(f"l2 must be >= 0.0, got {l2_val!r}")
        if self.stem_mode != "uniform":
            raise ValueError(f"Unsupported stem_mode {self.stem_mode!r}; expected 'uniform'")
        n_samples = _require_strict_nonneg_int(self.train_samples, label="train_samples")
        if not isinstance(self.converged, bool):
            raise ValueError(f"converged must be a bool, got {type(self.converged).__name__}")
        n_iter = _require_strict_nonneg_int(self.iterations, label="iterations")
        nll_val: float | None = None
        if self.train_nll is not None:
            nll_val = _require_strict_finite_float(self.train_nll, label="train_nll")
        object.__setattr__(self, "weights", cast(tuple[float, float, float, float, float, float], w))
        object.__setattr__(self, "feature_mean", cast(tuple[float, float, float, float, float], mu))
        object.__setattr__(self, "feature_std", cast(tuple[float, float, float, float, float], sd))
        object.__setattr__(self, "l2", l2_val)
        object.__setattr__(self, "train_samples", n_samples)
        object.__setattr__(self, "iterations", n_iter)
        object.__setattr__(self, "train_nll", nll_val)

    def to_receipt_dict(self) -> dict[str, Any]:
        """Serialize parameters and scaler into a strict JSON-safe receipt payload (128 B float64)."""
        return {
            "schema_version": self.schema_version,
            "feature_names": list(CONTEXTUAL_RICHGATE_6F_FEATURES),
            "weights": list(self.weights),
            "feature_mean": list(self.feature_mean),
            "feature_std": list(self.feature_std),
            "l2": self.l2,
            "stem_mode": self.stem_mode,
            "param_bytes": (6 + 5 + 5) * 8,
            "train_samples": self.train_samples,
            "converged": self.converged,
            "iterations": self.iterations,
            "train_nll": self.train_nll,
        }

    @classmethod
    def from_receipt_dict(cls, payload: Mapping[str, Any]) -> ContextualRichgate6F:
        """Fail-closed deserializer validating schema, shapes, positivity, and finiteness."""
        if not isinstance(payload, Mapping):
            raise ValueError(f"contextual_richgate_6f receipt must be a mapping, got {type(payload).__name__}")
        schema = payload.get("schema_version")
        if schema != CONTEXTUAL_RICHGATE_6F_SCHEMA:
            raise ValueError(
                f"Invalid contextual_richgate_6f schema_version {schema!r}; expected {CONTEXTUAL_RICHGATE_6F_SCHEMA!r}"
            )
        if "feature_names" in payload:
            fnames = payload["feature_names"]
            if not isinstance(fnames, list) or tuple(fnames) != CONTEXTUAL_RICHGATE_6F_FEATURES:
                raise ValueError(
                    f"Invalid contextual_richgate_6f feature_names {fnames!r}; "
                    f"expected {list(CONTEXTUAL_RICHGATE_6F_FEATURES)!r}"
                )
        if "param_bytes" in payload:
            pb = _require_strict_nonneg_int(payload["param_bytes"], label="param_bytes")
            if pb != 128:
                raise ValueError(f"Invalid contextual_richgate_6f param_bytes {pb}; expected 128")
        for req in ("weights", "feature_mean", "feature_std"):
            if req not in payload:
                raise ValueError(f"Missing required contextual_richgate_6f field {req!r}")
        w = _require_finite_float_tuple(payload["weights"], expected_len=6, label="weights", require_float32=True)
        mu = _require_finite_float_tuple(payload["feature_mean"], expected_len=5, label="feature_mean", require_float32=True)
        sd = _require_finite_float_tuple(
            payload["feature_std"],
            expected_len=5,
            label="feature_std",
            strictly_positive=True,
            require_float32=True,
            f32_min_positive=_F32_STD_MIN,
        )
        l2_val = _require_strict_finite_float(payload.get("l2", DEFAULT_RICHGATE_L2), label="l2")
        stem_mode = payload.get("stem_mode", "uniform")
        if not isinstance(stem_mode, str):
            raise ValueError(f"stem_mode must be a string, got {type(stem_mode).__name__}")
        n_samples = _require_strict_nonneg_int(payload.get("train_samples", 0), label="train_samples")
        converged = payload.get("converged", True)
        if not isinstance(converged, bool):
            raise ValueError(f"converged must be a bool, got {type(converged).__name__}")
        n_iter = _require_strict_nonneg_int(payload.get("iterations", 0), label="iterations")
        raw_nll = payload.get("train_nll")
        nll_val = None if raw_nll is None else _require_strict_finite_float(raw_nll, label="train_nll")
        return cls(
            weights=cast(tuple[float, float, float, float, float, float], w),
            feature_mean=cast(tuple[float, float, float, float, float], mu),
            feature_std=cast(tuple[float, float, float, float, float], sd),
            l2=l2_val,
            schema_version=schema,
            stem_mode=stem_mode,
            train_samples=n_samples,
            converged=converged,
            iterations=n_iter,
            train_nll=nll_val,
        )


def validate_richgate_6f_receipt(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Validate a ``contextual_richgate_6f_v1`` receipt (direct or wrapped) including float32 bounds."""
    if not isinstance(payload, Mapping):
        raise ValueError(f"richgate receipt must be a mapping, got {type(payload).__name__}")
    if "schema_version" in payload:
        gate = ContextualRichgate6F.from_receipt_dict(payload)
    elif "contextual_richgate_6f" in payload:
        raw = payload["contextual_richgate_6f"]
        if not isinstance(raw, Mapping):
            raise ValueError(f"contextual_richgate_6f entry must be a mapping, got {type(raw).__name__}")
        gate = ContextualRichgate6F.from_receipt_dict(raw)
    else:
        raise ValueError("richgate receipt missing schema_version/contextual_richgate_6f")
    return gate.to_receipt_dict()


@dataclass(frozen=True)
class ContextualRichgate10FNoc3:
    """Calibrated Wave-21 lane05 ``noC3`` 10-column continuous-mass linear richgate (0 extra archive bytes)."""

    weights: tuple[float, ...]
    feature_mean: tuple[float, ...]
    feature_std: tuple[float, ...]
    l2: float = DEFAULT_RICHGATE_L2
    schema_version: str = CONTEXTUAL_RICHGATE_10F_NOC3_SCHEMA
    stem_mode: str = "uniform"
    train_samples: int = 0
    converged: bool = True
    iterations: int = 0
    train_nll: float | None = None

    def __post_init__(self) -> None:
        if self.schema_version != CONTEXTUAL_RICHGATE_10F_NOC3_SCHEMA:
            raise ValueError(
                f"Unsupported contextual richgate schema_version {self.schema_version!r}; "
                f"expected {CONTEXTUAL_RICHGATE_10F_NOC3_SCHEMA!r}"
            )
        w = _require_finite_float_tuple(self.weights, expected_len=10, label="weights", require_float32=True)
        mu = _require_finite_float_tuple(self.feature_mean, expected_len=9, label="feature_mean", require_float32=True)
        sd = _require_finite_float_tuple(
            self.feature_std,
            expected_len=9,
            label="feature_std",
            strictly_positive=True,
            require_float32=True,
            f32_min_positive=_F32_STD_MIN,
        )
        l2_val = _require_strict_finite_float(self.l2, label="l2")
        if l2_val < 0.0:
            raise ValueError(f"l2 must be >= 0.0, got {l2_val!r}")
        if self.stem_mode != "uniform":
            raise ValueError(f"Unsupported stem_mode {self.stem_mode!r}; expected 'uniform'")
        n_samples = _require_strict_nonneg_int(self.train_samples, label="train_samples")
        if not isinstance(self.converged, bool):
            raise ValueError(f"converged must be a bool, got {type(self.converged).__name__}")
        n_iter = _require_strict_nonneg_int(self.iterations, label="iterations")
        nll_val = None if self.train_nll is None else _require_strict_finite_float(self.train_nll, label="train_nll")
        object.__setattr__(self, "weights", w)
        object.__setattr__(self, "feature_mean", mu)
        object.__setattr__(self, "feature_std", sd)
        object.__setattr__(self, "l2", l2_val)
        object.__setattr__(self, "train_samples", n_samples)
        object.__setattr__(self, "iterations", n_iter)
        object.__setattr__(self, "train_nll", nll_val)

    def to_receipt_dict(self) -> dict[str, Any]:
        """Serialize parameters and scaler into a strict JSON-safe receipt payload (112 B float32)."""
        return {
            "schema_version": self.schema_version,
            "feature_names": list(CONTEXTUAL_RICHGATE_10F_NOC3_FEATURES),
            "weights": list(self.weights),
            "feature_mean": list(self.feature_mean),
            "feature_std": list(self.feature_std),
            "l2": self.l2,
            "stem_mode": self.stem_mode,
            "param_bytes": (10 + 9 + 9) * 4,
            "train_samples": self.train_samples,
            "converged": self.converged,
            "iterations": self.iterations,
            "train_nll": self.train_nll,
        }

    @classmethod
    def from_receipt_dict(cls, payload: Mapping[str, Any]) -> ContextualRichgate10FNoc3:
        if not isinstance(payload, Mapping):
            raise ValueError(f"contextual_richgate_10f_noc3 receipt must be a mapping, got {type(payload).__name__}")
        schema = payload.get("schema_version")
        if schema != CONTEXTUAL_RICHGATE_10F_NOC3_SCHEMA:
            raise ValueError(
                f"Invalid contextual_richgate_10f_noc3 schema_version {schema!r}; "
                f"expected {CONTEXTUAL_RICHGATE_10F_NOC3_SCHEMA!r}"
            )
        if "feature_names" in payload:
            fnames = payload["feature_names"]
            if not isinstance(fnames, list) or tuple(fnames) != CONTEXTUAL_RICHGATE_10F_NOC3_FEATURES:
                raise ValueError(
                    f"Invalid contextual_richgate_10f_noc3 feature_names {fnames!r}; "
                    f"expected {list(CONTEXTUAL_RICHGATE_10F_NOC3_FEATURES)!r}"
                )
        if "param_bytes" in payload:
            pb = _require_strict_nonneg_int(payload["param_bytes"], label="param_bytes")
            if pb != 112:
                raise ValueError(f"Invalid contextual_richgate_10f_noc3 param_bytes {pb}; expected 112")
        for req in ("weights", "feature_mean", "feature_std"):
            if req not in payload:
                raise ValueError(f"Missing required contextual_richgate_10f_noc3 field {req!r}")
        w = _require_finite_float_tuple(payload["weights"], expected_len=10, label="weights", require_float32=True)
        mu = _require_finite_float_tuple(payload["feature_mean"], expected_len=9, label="feature_mean", require_float32=True)
        sd = _require_finite_float_tuple(
            payload["feature_std"],
            expected_len=9,
            label="feature_std",
            strictly_positive=True,
            require_float32=True,
            f32_min_positive=_F32_STD_MIN,
        )
        l2_val = _require_strict_finite_float(payload.get("l2", DEFAULT_RICHGATE_L2), label="l2")
        stem_mode = payload.get("stem_mode", "uniform")
        if not isinstance(stem_mode, str):
            raise ValueError(f"stem_mode must be a string, got {type(stem_mode).__name__}")
        n_samples = _require_strict_nonneg_int(payload.get("train_samples", 0), label="train_samples")
        converged = payload.get("converged", True)
        if not isinstance(converged, bool):
            raise ValueError(f"converged must be a bool, got {type(converged).__name__}")
        n_iter = _require_strict_nonneg_int(payload.get("iterations", 0), label="iterations")
        raw_nll = payload.get("train_nll")
        nll_val = None if raw_nll is None else _require_strict_finite_float(raw_nll, label="train_nll")
        return cls(
            weights=w,
            feature_mean=mu,
            feature_std=sd,
            l2=l2_val,
            schema_version=schema,
            stem_mode=stem_mode,
            train_samples=n_samples,
            converged=converged,
            iterations=n_iter,
            train_nll=nll_val,
        )


def validate_richgate_10f_noc3_receipt(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Validate a ``contextual_richgate_10f_noc3_v1`` receipt (direct or wrapped) including float32 bounds."""
    if not isinstance(payload, Mapping):
        raise ValueError(f"richgate 10f_noc3 receipt must be a mapping, got {type(payload).__name__}")
    if "schema_version" in payload:
        gate = ContextualRichgate10FNoc3.from_receipt_dict(payload)
    elif "contextual_richgate_10f_noc3" in payload:
        raw = payload["contextual_richgate_10f_noc3"]
        if not isinstance(raw, Mapping):
            raise ValueError(f"contextual_richgate_10f_noc3 entry must be a mapping, got {type(raw).__name__}")
        gate = ContextualRichgate10FNoc3.from_receipt_dict(raw)
    else:
        raise ValueError("richgate receipt missing schema_version/contextual_richgate_10f_noc3")
    return gate.to_receipt_dict()


class DeclarationSymbolEntry(NamedTuple):
    keyword: str
    file_index: int
    chain: tuple[int, ...]
    prefixes: tuple[str, ...]


class DeclarationSymbolSignal(NamedTuple):
    prob: dict[int, float]
    hit: int
    top: float
    prior: bool
    matched: int


EMPTY_DECLARATION_SIGNAL = DeclarationSymbolSignal({}, 0, 0.0, False, 0)


class DeclarationSymbolRing:
    """Causal 64-entry FIFO declaration symbol ring persisting across ``<|file_sep|>`` (ID 15).

    Faithfully matches Wave-23 lane04 ``Ring``: clears on BOS/EOS/repo-marker IDs ``(1, 2, 14)``,
    recognizes ``def``, ``class``, ``fn``, ``function``, ``interface``, ``type``, ``struct``,
    ``import``, ``from``, and ``#include`` (including split ``#`` + ``include``), rejects immediate
    undelimited word continuations so keywords inside longer identifiers never false-trigger,
    collects up to 12 piece IDs, and combines matching continuations by ``1 / sqrt(rank)``
    newest-rank-1 normalization.
    """

    def __init__(
        self,
        pieces: Sequence[str],
        *,
        token_ids: Mapping[str, int] | None = None,
        special_ids: frozenset[int] | set[int] | None = None,
        maxlen: int = DECL_RING_MAX_ENTRIES,
        max_chain: int = DECL_RING_MAX_CHAIN,
        file_sep_id: int = DECL_RING_FILE_SEP_ID,
        clear_ids: Sequence[int] = DECL_RING_CLEAR_IDS,
    ) -> None:
        if isinstance(maxlen, bool) or int(maxlen) < 1:
            raise ValueError(f"maxlen must be >= 1, got {maxlen!r}")
        if isinstance(max_chain, bool) or int(max_chain) < 1:
            raise ValueError(f"max_chain must be >= 1, got {max_chain!r}")
        self._pieces: tuple[str, ...] = tuple(str(p) for p in pieces)
        if token_ids is None:
            inferred: dict[str, int] = {}
            for idx, piece in enumerate(self._pieces):
                if piece:
                    inferred[piece] = idx
            self._token_ids: dict[str, int] = inferred
        else:
            self._token_ids = dict(token_ids)
        self._file_sep_id = int(file_sep_id)
        self._clear_ids = frozenset(int(x) for x in clear_ids)
        if special_ids is None:
            self._special_ids = self._clear_ids | frozenset((self._file_sep_id,))
        else:
            self._special_ids = frozenset(int(x) for x in special_ids)
        self._maxlen = int(maxlen)
        self._max_chain = int(max_chain)
        self.entries: deque[DeclarationSymbolEntry] = deque(maxlen=self._maxlen)
        self.file_index = 0
        self.pending: tuple[str, tuple[int, ...], tuple[str, ...]] | None = None
        self.tail = ""
        self.count = 0
        self.multi = 0

    def fork(self) -> DeclarationSymbolRing:
        branch = DeclarationSymbolRing.__new__(DeclarationSymbolRing)
        branch._pieces = self._pieces
        branch._token_ids = self._token_ids
        branch._file_sep_id = self._file_sep_id
        branch._clear_ids = self._clear_ids
        branch._special_ids = self._special_ids
        branch._maxlen = self._maxlen
        branch._max_chain = self._max_chain
        branch.entries = self.entries.copy()
        branch.file_index = self.file_index
        branch.pending = self.pending
        branch.tail = self.tail
        branch.count = self.count
        branch.multi = self.multi
        return branch

    def finish(self, end: int | None = None) -> None:
        if self.pending is not None:
            kw, chain, parts = self.pending
            if chain:
                retain = end is not None and len(chain) < self._max_chain
                ids = chain + (end,) if retain else chain
                self.entries.append(
                    DeclarationSymbolEntry(kw, self.file_index, ids, parts[: len(ids) - 1])
                )
                self.count += 1
                self.multi += int(len(chain) > 1)
        self.pending = None

    def boundary(self) -> None:
        self.finish()
        self.file_index += 1
        self.tail = ""

    def consume(self, token: int) -> None:
        tok = int(token)
        if tok == self._file_sep_id:
            self.boundary()
            return
        if tok in self._special_ids:
            self.pending = None
            self.tail = ""
            if tok in self._clear_ids:
                self.entries.clear()
                self.file_index = 0
            return
        if tok < 0 or tok >= len(self._pieces):
            raise ValueError(f"DeclarationSymbolRing token ID {tok} out of range [0, {len(self._pieces)})")
        s = self._pieces[tok]
        before = self.tail
        self.tail = (self.tail + s)[-128:]
        word = s.strip()
        if self.pending is not None:
            kw, chain, parts = self.pending
            is_path = kw in _DECL_RING_PATH_KEYWORDS
            # Reject immediate undelimited word continuations so keywords inside longer words do not trigger.
            if not chain and before and before[-1].isalpha() and _DECL_WORD_START_RE.match(s):
                self.pending = None
                return
            if not chain and not s.strip(" \t"):
                return
            if not chain and is_path and word in ('"', "'", "<", "{"):
                return
            part = s if chain else s.lstrip(" \t")
            if not chain and is_path:
                part = part.lstrip("\"'<")
            part_re = _DECL_PATH_PART_RE if is_path else _DECL_IDENT_PART_RE
            if (
                part
                and len(chain) < self._max_chain
                and part_re.fullmatch(part) is not None
                and (chain or not part[0].isdigit())
            ):
                name = (parts[-1] if parts else "") + part
                self.pending = (kw, chain + (tok,), parts + (name,))
                return
            self.finish(tok if word in _DECL_RING_END_DELIMS else None)
        if word == "include" and before.rstrip(" \t").endswith("#"):
            word = "#include"
        if word in _DECL_RING_KEYWORDS_SET and (
            not before or (s and s[0].isspace()) or _DECL_TRAILING_WORD_RE.search(before) is None
        ):
            self.pending = (word, (), ())

    def query(self) -> DeclarationSymbolSignal:
        if not self.entries:
            return EMPTY_DECLARATION_SIGNAL
        suffix = _DECL_WORD_SUFFIX_RE.search(self.tail)
        needle = suffix.group() if suffix else ""
        trigger = self.pending[0] if self.pending is not None and not self.pending[1] else None
        votes: dict[int, float] = {}
        best = -1
        prior = False
        for age, entry in enumerate(reversed(self.entries), 1):
            depth = 0
            if needle:
                for j, prefix in enumerate(entry.prefixes):
                    if prefix == needle or (
                        len(prefix) > len(needle)
                        and self.tail.endswith(prefix)
                        and (
                            len(self.tail) == len(prefix)
                            or _DECL_TRAILING_WORD_RE.match(self.tail[-len(prefix) - 1]) is None
                        )
                    ):
                        depth = j + 1
            quality = 1 + depth if depth else int(trigger == entry.keyword)
            if quality < best:
                continue
            if quality > best:
                votes.clear()
                best = quality
                prior = False
            prior = prior or (entry.file_index < self.file_index)
            candidate = entry.chain[depth]
            if not depth and self.tail.endswith(_DECL_RING_BOUNDARY_SUFFIXES):
                stripped = self._pieces[candidate].lstrip(" ") if 0 <= candidate < len(self._pieces) else ""
                if stripped in self._token_ids:
                    candidate = self._token_ids[stripped]
            votes[candidate] = votes.get(candidate, 0.0) + (1.0 / math.sqrt(age))
        total = sum(votes.values())
        if total <= 0.0:
            return EMPTY_DECLARATION_SIGNAL
        prob = {k: v / total for k, v in votes.items()}
        return DeclarationSymbolSignal(prob, int(best > 0), max(prob.values()), prior, max(0, best - 1))


def build_richgate_12f_decl_features(
    base_10f_features: np.ndarray,
    decl_cue_hit: np.ndarray | Sequence[float | bool],
    decl_top_prob: np.ndarray | Sequence[float],
) -> np.ndarray:
    """Append Wave-23 lane04 declaration ring features ``[decl_cue_hit, decl_top_prob]`` to ``(N, 10)``."""
    base10 = _validate_richgate_features_cols(base_10f_features, expected_cols=10, label="base_10f_features")
    n = base10.shape[0]
    cue = np.asarray(decl_cue_hit, dtype=np.float64)
    top = np.asarray(decl_top_prob, dtype=np.float64)
    for name, arr in (("decl_cue_hit", cue), ("decl_top_prob", top)):
        if arr.ndim != 1 or arr.shape[0] != n:
            raise ValueError(f"Richgate feature {name!r} must be 1-D of length {n}, got shape {arr.shape}")
        if arr.size > 0 and not bool(np.all(np.isfinite(arr))):
            raise ValueError(f"Non-finite value in richgate feature {name!r}")
    out = np.empty((n, 12), dtype=np.float64)
    out[:, :10] = base10
    out[:, 10] = cue
    out[:, 11] = top
    return out


@dataclass(frozen=True)
class ContextualRichgate12FDecl:
    """Opt-in Wave-23 lane04 ``L7_decl_12f`` residual gate (160 B = 40 little-endian float32 values)."""

    l6_weights: tuple[float, ...]
    feature_mean: tuple[float, ...]
    feature_std: tuple[float, ...]
    residual_weights: tuple[float, ...]
    l2: float = DECL_RESIDUAL_L2
    prior_backoff: float = DECL_RESIDUAL_PRIOR_BACKOFF
    prior_cue: float = DECL_RESIDUAL_PRIOR_CUE
    schema_version: str = CONTEXTUAL_RICHGATE_12F_DECL_SCHEMA
    stem_mode: str = "uniform"
    train_samples: int = 0
    converged: bool = True
    iterations: int = 0
    train_nll: float | None = None

    def __post_init__(self) -> None:
        if self.schema_version != CONTEXTUAL_RICHGATE_12F_DECL_SCHEMA:
            raise ValueError(
                f"Unsupported contextual richgate schema_version {self.schema_version!r}; "
                f"expected {CONTEXTUAL_RICHGATE_12F_DECL_SCHEMA!r}"
            )
        w6 = _require_finite_float_tuple(self.l6_weights, expected_len=10, label="l6_weights", require_float32=True)
        mu = _require_finite_float_tuple(self.feature_mean, expected_len=9, label="feature_mean", require_float32=True)
        sd = _require_finite_float_tuple(
            self.feature_std,
            expected_len=9,
            label="feature_std",
            strictly_positive=True,
            require_float32=True,
            f32_min_positive=_F32_STD_MIN,
        )
        b = _require_finite_float_tuple(
            self.residual_weights, expected_len=12, label="residual_weights", require_float32=True
        )
        l2_val = _require_strict_finite_float(self.l2, label="l2")
        if l2_val < 0.0:
            raise ValueError(f"l2 must be >= 0.0, got {l2_val!r}")
        p_back = _require_strict_finite_float(self.prior_backoff, label="prior_backoff")
        p_cue = _require_strict_finite_float(self.prior_cue, label="prior_cue")
        if not (0.0 < p_back < 1.0):
            raise ValueError(f"prior_backoff must lie in (0, 1), got {p_back!r}")
        if not (0.0 < p_cue < 1.0):
            raise ValueError(f"prior_cue must lie in (0, 1), got {p_cue!r}")
        if self.stem_mode != "uniform":
            raise ValueError(f"Unsupported stem_mode {self.stem_mode!r}; expected 'uniform'")
        n_samples = _require_strict_nonneg_int(self.train_samples, label="train_samples")
        if not isinstance(self.converged, bool):
            raise ValueError(f"converged must be a bool, got {type(self.converged).__name__}")
        n_iter = _require_strict_nonneg_int(self.iterations, label="iterations")
        nll_val = None if self.train_nll is None else _require_strict_finite_float(self.train_nll, label="train_nll")
        packed = np.asarray((*w6, *mu, *sd, *b), dtype="<f4")
        if packed.shape != (40,) or len(packed.tobytes()) != RICHGATE_12F_DECL_PARAM_BYTES:
            raise ValueError("contextual_richgate_12f_decl failed 160-byte float32 packing check")
        if not bool(np.all(np.isfinite(packed))):
            raise ValueError("contextual_richgate_12f_decl contains non-finite float32 value")
        object.__setattr__(self, "l6_weights", w6)
        object.__setattr__(self, "feature_mean", mu)
        object.__setattr__(self, "feature_std", sd)
        object.__setattr__(self, "residual_weights", b)
        object.__setattr__(self, "l2", l2_val)
        object.__setattr__(self, "prior_backoff", p_back)
        object.__setattr__(self, "prior_cue", p_cue)
        object.__setattr__(self, "train_samples", n_samples)
        object.__setattr__(self, "iterations", n_iter)
        object.__setattr__(self, "train_nll", nll_val)

    def to_f32_payload_bytes(self) -> bytes:
        """Pack exact 160-byte little-endian float32 payload: 10 L6 + 9 means + 9 stds + 12 residual."""
        arr = np.asarray(
            (*self.l6_weights, *self.feature_mean, *self.feature_std, *self.residual_weights),
            dtype="<f4",
        )
        raw = arr.tobytes()
        if len(raw) != RICHGATE_12F_DECL_PARAM_BYTES:
            raise ValueError(f"Expected {RICHGATE_12F_DECL_PARAM_BYTES} B payload, got {len(raw)} B")
        return raw

    def to_receipt_dict(self) -> dict[str, Any]:
        """Serialize into a strict JSON-safe receipt with paired 160 B float32 payload_b64 + SHA-256."""
        raw = self.to_f32_payload_bytes()
        return {
            "schema_version": self.schema_version,
            "feature_names": list(CONTEXTUAL_RICHGATE_12F_DECL_FEATURES),
            "l6_weights": list(self.l6_weights),
            "feature_mean": list(self.feature_mean),
            "feature_std": list(self.feature_std),
            "residual_weights": list(self.residual_weights),
            "param_bytes": RICHGATE_12F_DECL_PARAM_BYTES,
            "payload_b64": base64.b64encode(raw).decode("ascii"),
            "payload_sha256": hashlib.sha256(raw).hexdigest(),
            "l2": self.l2,
            "prior_backoff": self.prior_backoff,
            "prior_cue": self.prior_cue,
            "stem_mode": self.stem_mode,
            "ring_config": {
                "max_entries": DECL_RING_MAX_ENTRIES,
                "max_chain": DECL_RING_MAX_CHAIN,
                "file_sep_id": DECL_RING_FILE_SEP_ID,
                "clear_ids": list(DECL_RING_CLEAR_IDS),
                "keywords": list(DECL_RING_KEYWORDS),
            },
            "train_samples": self.train_samples,
            "converged": self.converged,
            "iterations": self.iterations,
            "train_nll": self.train_nll,
        }

    @classmethod
    def from_receipt_dict(cls, payload: Mapping[str, Any]) -> ContextualRichgate12FDecl:
        if not isinstance(payload, Mapping):
            raise ValueError(f"contextual_richgate_12f_decl receipt must be a mapping, got {type(payload).__name__}")
        schema = payload.get("schema_version")
        if schema != CONTEXTUAL_RICHGATE_12F_DECL_SCHEMA:
            raise ValueError(
                f"Invalid contextual_richgate_12f_decl schema_version {schema!r}; "
                f"expected {CONTEXTUAL_RICHGATE_12F_DECL_SCHEMA!r}"
            )
        if "feature_names" in payload:
            fnames = payload["feature_names"]
            if not isinstance(fnames, list) or tuple(fnames) != CONTEXTUAL_RICHGATE_12F_DECL_FEATURES:
                raise ValueError(
                    f"Invalid contextual_richgate_12f_decl feature_names {fnames!r}; "
                    f"expected {list(CONTEXTUAL_RICHGATE_12F_DECL_FEATURES)!r}"
                )
        if "param_bytes" in payload:
            pb = _require_strict_nonneg_int(payload["param_bytes"], label="param_bytes")
            if pb != RICHGATE_12F_DECL_PARAM_BYTES:
                raise ValueError(
                    f"Invalid contextual_richgate_12f_decl param_bytes {pb}; expected {RICHGATE_12F_DECL_PARAM_BYTES}"
                )
        for req in ("l6_weights", "feature_mean", "feature_std", "residual_weights"):
            if req not in payload:
                raise ValueError(f"Missing required contextual_richgate_12f_decl field {req!r}")
        w6 = _require_finite_float_tuple(payload["l6_weights"], expected_len=10, label="l6_weights", require_float32=True)
        mu = _require_finite_float_tuple(payload["feature_mean"], expected_len=9, label="feature_mean", require_float32=True)
        sd = _require_finite_float_tuple(
            payload["feature_std"],
            expected_len=9,
            label="feature_std",
            strictly_positive=True,
            require_float32=True,
            f32_min_positive=_F32_STD_MIN,
        )
        b = _require_finite_float_tuple(
            payload["residual_weights"], expected_len=12, label="residual_weights", require_float32=True
        )
        packed = np.asarray((*w6, *mu, *sd, *b), dtype="<f4").tobytes()
        if "payload_b64" in payload:
            payload_b64 = payload["payload_b64"]
            if not isinstance(payload_b64, str) or not payload_b64:
                raise ValueError("contextual_richgate_12f_decl payload_b64 must be a non-empty string")
            try:
                blob = base64.b64decode(payload_b64.encode("ascii"), validate=True)
            except Exception as exc:
                raise ValueError(f"contextual_richgate_12f_decl invalid payload_b64: {exc}") from exc
            if len(blob) != RICHGATE_12F_DECL_PARAM_BYTES:
                raise ValueError(
                    f"contextual_richgate_12f_decl payload length {len(blob)} != {RICHGATE_12F_DECL_PARAM_BYTES}"
                )
            if base64.b64encode(blob).decode("ascii") != payload_b64:
                raise ValueError("contextual_richgate_12f_decl payload_b64 is not canonical base64")
            if blob != packed:
                raise ValueError("contextual_richgate_12f_decl payload_b64 does not match float32 parameter arrays")
            actual_sha = hashlib.sha256(blob).hexdigest()
            if "payload_sha256" in payload:
                rec_sha = payload["payload_sha256"]
                if not isinstance(rec_sha, str) or not _LOWER_SHA256_RE.fullmatch(rec_sha) or rec_sha != actual_sha:
                    raise ValueError(
                        f"contextual_richgate_12f_decl payload_sha256 mismatch: recorded={rec_sha!r}, actual={actual_sha}"
                    )
        elif "payload_sha256" in payload:
            rec_sha = payload["payload_sha256"]
            actual_sha = hashlib.sha256(packed).hexdigest()
            if not isinstance(rec_sha, str) or not _LOWER_SHA256_RE.fullmatch(rec_sha) or rec_sha != actual_sha:
                raise ValueError(
                    f"contextual_richgate_12f_decl payload_sha256 mismatch: recorded={rec_sha!r}, actual={actual_sha}"
                )
        l2_val = _require_strict_finite_float(payload.get("l2", DECL_RESIDUAL_L2), label="l2")
        p_back = _require_strict_finite_float(payload.get("prior_backoff", DECL_RESIDUAL_PRIOR_BACKOFF), label="prior_backoff")
        p_cue = _require_strict_finite_float(payload.get("prior_cue", DECL_RESIDUAL_PRIOR_CUE), label="prior_cue")
        if "ring_config" not in payload or not isinstance(payload["ring_config"], Mapping):
            raise ValueError(
                "contextual_richgate_12f_decl missing required ring_config mapping"
            )
        rc = payload["ring_config"]
        expected_rc_keys = {"max_entries", "max_chain", "file_sep_id", "clear_ids", "keywords"}
        if set(rc.keys()) != expected_rc_keys:
            raise ValueError(
                f"Invalid contextual_richgate_12f_decl ring_config keys {sorted(rc.keys())!r}; "
                f"expected {sorted(expected_rc_keys)!r}"
            )
        expected_ints = (
            ("max_entries", DECL_RING_MAX_ENTRIES),
            ("max_chain", DECL_RING_MAX_CHAIN),
            ("file_sep_id", DECL_RING_FILE_SEP_ID),
        )
        for rk, r_exp in expected_ints:
            rv = rc[rk]
            if isinstance(rv, bool) or not isinstance(rv, int) or rv != r_exp:
                raise ValueError(
                    f"Invalid contextual_richgate_12f_decl ring_config.{rk}={rv!r}; expected {r_exp}"
                )
        cids = rc["clear_ids"]
        if (
            not isinstance(cids, list)
            or any(isinstance(x, bool) or not isinstance(x, int) for x in cids)
            or cids != list(DECL_RING_CLEAR_IDS)
        ):
            raise ValueError(
                f"Invalid contextual_richgate_12f_decl ring_config.clear_ids={cids!r}; "
                f"expected {list(DECL_RING_CLEAR_IDS)!r}"
            )
        kws = rc["keywords"]
        if (
            not isinstance(kws, list)
            or any(not isinstance(x, str) for x in kws)
            or kws != list(DECL_RING_KEYWORDS)
        ):
            raise ValueError(
                f"Invalid contextual_richgate_12f_decl ring_config.keywords={kws!r}; "
                f"expected {list(DECL_RING_KEYWORDS)!r}"
            )
        stem_mode = payload.get("stem_mode", "uniform")
        if not isinstance(stem_mode, str):
            raise ValueError(f"stem_mode must be a string, got {type(stem_mode).__name__}")
        n_samples = _require_strict_nonneg_int(payload.get("train_samples", 0), label="train_samples")
        converged = payload.get("converged", True)
        if not isinstance(converged, bool):
            raise ValueError(f"converged must be a bool, got {type(converged).__name__}")
        n_iter = _require_strict_nonneg_int(payload.get("iterations", 0), label="iterations")
        raw_nll = payload.get("train_nll")
        nll_val = None if raw_nll is None else _require_strict_finite_float(raw_nll, label="train_nll")
        return cls(
            l6_weights=w6,
            feature_mean=mu,
            feature_std=sd,
            residual_weights=b,
            l2=l2_val,
            prior_backoff=p_back,
            prior_cue=p_cue,
            schema_version=schema,
            stem_mode=stem_mode,
            train_samples=n_samples,
            converged=converged,
            iterations=n_iter,
            train_nll=nll_val,
        )


def validate_richgate_12f_decl_receipt(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Validate a ``contextual_richgate_12f_decl_v1`` receipt (direct or wrapped) including 160 B float32 payload."""
    if not isinstance(payload, Mapping):
        raise ValueError(f"richgate 12f_decl receipt must be a mapping, got {type(payload).__name__}")
    if payload.get("schema_version") == CPLM_LEX_ACTIVATION_SCHEMA and "contextual_richgate_12f_decl" in payload:
        if payload.get("contextual_richgate_6f") is not None or payload.get("contextual_richgate_10f_noc3") is not None:
            raise ValueError("Conflicting active richgate schemas in activation envelope")
        raw = payload["contextual_richgate_12f_decl"]
        if not isinstance(raw, Mapping):
            raise ValueError(f"contextual_richgate_12f_decl entry must be a mapping, got {type(raw).__name__}")
        gate = ContextualRichgate12FDecl.from_receipt_dict(raw)
        emitted = gate.to_receipt_dict()
        recorded_sha = payload.get("richgate_12f_decl_sha256")
        canonical = json.dumps(emitted, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
        actual_sha = hashlib.sha256(canonical).hexdigest()
        if not isinstance(recorded_sha, str) or recorded_sha != actual_sha:
            raise ValueError(
                f"richgate_12f_decl_sha256 missing or mismatch: recorded={recorded_sha!r}, computed={actual_sha!r}"
            )
        return emitted
    if "schema_version" in payload:
        if (
            payload.get("schema_version") == CONTEXTUAL_RICHGATE_12F_DECL_SCHEMA
            and "contextual_richgate_12f_decl" in payload
        ):
            raise ValueError("Direct contextual_richgate_12f_decl receipt must not contain nested wrapper key")
        gate = ContextualRichgate12FDecl.from_receipt_dict(payload)
    elif "contextual_richgate_12f_decl" in payload:
        raw = payload["contextual_richgate_12f_decl"]
        if not isinstance(raw, Mapping):
            raise ValueError(f"contextual_richgate_12f_decl entry must be a mapping, got {type(raw).__name__}")
        gate = ContextualRichgate12FDecl.from_receipt_dict(raw)
    else:
        raise ValueError("richgate receipt missing schema_version/contextual_richgate_12f_decl")
    return gate.to_receipt_dict()


def _validate_tree2_weights_f32(raw_weights: Any, *, label: str = "weights_f32") -> np.ndarray:
    """Validate a finite (2, 16) IEEE-754 float32 draft gate matrix (exact 128 bytes)."""
    if isinstance(raw_weights, np.ndarray):
        arr_obj = raw_weights.tolist()
    elif isinstance(raw_weights, (list, tuple)):
        arr_obj = list(raw_weights)
    else:
        raise ValueError(f"{label} must be a 2x16 sequence, got {type(raw_weights).__name__}")
    if len(arr_obj) != 2:
        raise ValueError(f"{label} must have 2 rows (pointer, lexical), got {len(arr_obj)}")
    rows: list[list[float]] = []
    for r_idx, row in enumerate(arr_obj):
        vals = _require_finite_float_tuple(row, expected_len=16, label=f"{label}[{r_idx}]", require_float32=True)
        rows.append(list(vals))
    w_f32 = np.asarray(rows, dtype="<f4")
    if w_f32.shape != (2, 16) or len(w_f32.tobytes()) != TREE2_DRAFT_PARAM_BYTES:
        raise ValueError(f"{label} failed 128-byte float32 packing check")
    if not bool(np.all(np.isfinite(w_f32))) or bool(np.any(np.abs(w_f32.astype(np.float64)) > _F32_MAX)):
        raise ValueError(f"{label} contains non-finite or out-of-range float32 value")
    return w_f32


def validate_tree2_draft_gate_receipt(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Validate a ``cplm_tree2_draft_gate_2x16_v1`` 128-byte 2-head draft gate receipt (direct or wrapped)."""
    if not isinstance(payload, Mapping):
        raise ValueError(f"tree2 draft gate receipt must be a mapping, got {type(payload).__name__}")
    if "schema_version" in payload:
        doc = payload
    elif "tree2_draft_gate" in payload:
        raw = payload["tree2_draft_gate"]
        if not isinstance(raw, Mapping):
            raise ValueError(f"tree2_draft_gate entry must be a mapping, got {type(raw).__name__}")
        doc = raw
    else:
        raise ValueError("tree2 draft gate receipt missing schema_version/tree2_draft_gate")

    schema = doc.get("schema_version")
    if schema != TREE2_DRAFT_GATE_SCHEMA:
        raise ValueError(
            f"Invalid tree2 draft gate schema_version {schema!r}; expected {TREE2_DRAFT_GATE_SCHEMA!r}"
        )
    fnames = doc.get("feature_names")
    if not isinstance(fnames, list) or tuple(fnames) != TREE2_DRAFT_GATE_FEATURES:
        raise ValueError(
            f"Invalid tree2 draft gate feature_names {fnames!r}; expected {list(TREE2_DRAFT_GATE_FEATURES)!r}"
        )
    experts = doc.get("expert_order")
    if not isinstance(experts, list) or tuple(experts) != TREE2_DRAFT_EXPERT_ORDER:
        raise ValueError(
            f"Invalid tree2 draft gate expert_order {experts!r}; expected {list(TREE2_DRAFT_EXPERT_ORDER)!r}"
        )
    pb = _require_strict_nonneg_int(doc.get("param_bytes"), label="param_bytes")
    if pb != TREE2_DRAFT_PARAM_BYTES:
        raise ValueError(f"Invalid tree2 draft gate param_bytes {pb}; expected {TREE2_DRAFT_PARAM_BYTES}")
    target_schema = doc.get("target_schema")
    if not isinstance(target_schema, str) or not target_schema.strip():
        raise ValueError(f"tree2 draft gate target_schema must be a non-empty string, got {target_schema!r}")
    stoch = doc.get("stochastic_enabled_default")
    if stoch is not False:
        raise ValueError(
            f"tree2 draft gate stochastic_enabled_default must be False, got {stoch!r}"
        )
    payload_b64 = doc.get("payload_b64")
    if not isinstance(payload_b64, str) or not payload_b64:
        raise ValueError("tree2 draft gate missing payload_b64")
    try:
        blob = base64.b64decode(payload_b64.encode("ascii"), validate=True)
    except Exception as exc:
        raise ValueError(f"tree2 draft gate payload_b64 is invalid base64: {exc}") from exc
    if len(blob) != TREE2_DRAFT_PARAM_BYTES:
        raise ValueError(
            f"tree2 draft gate decoded payload length {len(blob)} != {TREE2_DRAFT_PARAM_BYTES}"
        )
    if base64.b64encode(blob).decode("ascii") != payload_b64:
        raise ValueError("tree2 draft gate payload_b64 is not canonical base64")
    actual_sha = hashlib.sha256(blob).hexdigest()
    recorded_sha = doc.get("payload_sha256")
    if not isinstance(recorded_sha, str) or not _LOWER_SHA256_RE.fullmatch(recorded_sha):
        raise ValueError(f"tree2 draft gate payload_sha256 must be lowercase 64-hex, got {recorded_sha!r}")
    if recorded_sha != actual_sha:
        raise ValueError(
            f"tree2 draft gate payload_sha256 mismatch: recorded={recorded_sha}, computed={actual_sha}"
        )
    w_f32 = np.frombuffer(blob, dtype="<f4").reshape(2, 16)
    if not bool(np.all(np.isfinite(w_f32))) or bool(np.any(np.abs(w_f32.astype(np.float64)) > _F32_MAX)):
        raise ValueError("tree2 draft gate payload contains non-finite or out-of-range float32 value")
    if "weights_f32" in doc and doc["weights_f32"] is not None:
        w_listed = _validate_tree2_weights_f32(doc["weights_f32"], label="weights_f32")
        if w_listed.tobytes() != blob:
            raise ValueError("tree2 draft gate weights_f32 does not round-trip identically to payload_b64")
    l2_val = _require_strict_finite_float(doc.get("l2", DEFAULT_TREE2_DRAFT_L2), label="l2")
    if l2_val < 0.0:
        raise ValueError(f"tree2 draft gate l2 must be >= 0.0, got {l2_val!r}")
    fit_rows = _require_strict_nonneg_int(doc.get("fit_rows", 0), label="fit_rows")
    converged = doc.get("converged", True)
    if not isinstance(converged, bool):
        raise ValueError(f"tree2 draft gate converged must be bool, got {type(converged).__name__}")
    out: dict[str, Any] = {
        "schema_version": TREE2_DRAFT_GATE_SCHEMA,
        "feature_names": list(TREE2_DRAFT_GATE_FEATURES),
        "expert_order": list(TREE2_DRAFT_EXPERT_ORDER),
        "target_schema": target_schema,
        "param_bytes": TREE2_DRAFT_PARAM_BYTES,
        "payload_b64": payload_b64,
        "payload_sha256": actual_sha,
        "l2": l2_val,
        "fit_rows": fit_rows,
        "converged": converged,
        "stochastic_enabled_default": False,
        "weights_f32": [[float(v) for v in row] for row in w_f32],
    }
    if "positives" in doc and doc["positives"] is not None:
        pos = _require_finite_float_tuple(doc["positives"], expected_len=2, label="positives")
        if pos[0] < 0.0 or pos[1] < 0.0:
            raise ValueError(f"tree2 draft gate positives must be >= 0, got {pos!r}")
        out["positives"] = [float(pos[0]), float(pos[1])]
    if "gradient_inf" in doc and doc["gradient_inf"] is not None:
        grads = _require_finite_float_tuple(doc["gradient_inf"], expected_len=2, label="gradient_inf")
        out["gradient_inf"] = [float(grads[0]), float(grads[1])]
    return out


def _lookup_tree2_group(
    table: Mapping[Any, Sequence[tuple[int, float]]] | Sequence[tuple[int, float]] | None,
    *,
    key: int,
    pair_key: tuple[int, int] | None = None,
) -> Sequence[tuple[int, float]]:
    if table is None:
        return ()
    if isinstance(table, Mapping):
        if key in table:
            return table[key]
        if pair_key is not None and pair_key in table:
            return table[pair_key]
        return ()
    return table


def _top2_candidates(scores: Mapping[int, float]) -> tuple[tuple[int, int], tuple[float, float]]:
    """Return top-2 (token_id, weight) pairs ranked by descending weight, tie-breaking smaller token ID."""
    ids = [-1, -1]
    ws = [0.0, 0.0]
    for tok, w in scores.items():
        if tok < 0 or not math.isfinite(w) or w <= 0.0:
            continue
        for i in range(2):
            if w > ws[i] or (w == ws[i] and (ids[i] < 0 or tok < ids[i])):
                if i == 0:
                    ids[1], ws[1] = ids[0], ws[0]
                ids[i], ws[i] = int(tok), float(w)
                break
    return (ids[0], ids[1]), (ws[0], ws[1])


def _tail_nonneg_int_list(
    prefix_ids: Sequence[int] | np.ndarray,
    context_window: int,
    *,
    chunk_size: int = 4096,
) -> list[int]:
    """Validate ``prefix_ids`` are non-negative integers in bounded chunks and convert only the trailing window to a list."""
    if isinstance(context_window, bool) or not isinstance(context_window, int) or context_window < 1:
        raise ValueError(f"context_window must be >= 1, got {context_window!r}")
    if isinstance(prefix_ids, np.ndarray):
        if prefix_ids.ndim != 1 or prefix_ids.size == 0:
            raise ValueError(f"prefix_ids must be a non-empty 1D array, got shape {prefix_ids.shape}")
        if prefix_ids.dtype == np.bool_ or not np.issubdtype(prefix_ids.dtype, np.integer):
            raise ValueError(f"prefix_ids array must have an integer dtype, got {prefix_ids.dtype}")
        n_total = int(prefix_ids.size)
        if n_total > context_window:
            stop = n_total - context_window
            for start in range(0, stop, chunk_size):
                if bool(np.any(prefix_ids[start : min(start + chunk_size, stop)] < 0)):
                    raise ValueError("prefix_ids must contain non-negative token IDs")
        tail = [int(x) for x in prefix_ids[-context_window:].tolist()]
    elif isinstance(prefix_ids, Sequence) and not isinstance(prefix_ids, (str, bytes, bytearray)):
        n_total = len(prefix_ids)
        if n_total == 0:
            raise ValueError("prefix_ids must be non-empty")
        if n_total > context_window:
            stop = n_total - context_window
            for start in range(0, stop, chunk_size):
                end = min(start + chunk_size, stop)
                for idx in range(start, end):
                    val = prefix_ids[idx]
                    if isinstance(val, bool) or not isinstance(val, (int, np.integer)) or int(val) < 0:
                        raise ValueError("prefix_ids must contain non-negative token IDs")
        tail_slice = prefix_ids[n_total - context_window :] if n_total > context_window else prefix_ids
        tail = []
        for val in tail_slice:
            if isinstance(val, bool) or not isinstance(val, (int, np.integer)) or int(val) < 0:
                raise ValueError("prefix_ids must contain non-negative token IDs")
            tail.append(int(val))
    else:
        buf: deque[int] = deque(maxlen=context_window)
        saw_any = False
        for val in prefix_ids:
            saw_any = True
            if isinstance(val, bool) or not isinstance(val, (int, np.integer)) or int(val) < 0:
                raise ValueError("prefix_ids must contain non-negative token IDs")
            buf.append(int(val))
        if not saw_any:
            raise ValueError("prefix_ids must be non-empty")
        tail = list(buf)
    if any(x < 0 for x in tail):
        raise ValueError("prefix_ids must contain non-negative token IDs")
    return tail


def extract_tree2_draft_16f(
    prefix_ids: Sequence[int] | np.ndarray,
    *,
    uni_successors: Mapping[Any, Sequence[tuple[int, float]]] | Sequence[tuple[int, float]] | None = None,
    bi_successors: Mapping[Any, Sequence[tuple[int, float]]] | Sequence[tuple[int, float]] | None = None,
    skip_successors: Mapping[Any, Sequence[tuple[int, float]]] | Sequence[tuple[int, float]] | None = None,
    context_window: int = 32,
) -> dict[str, Any]:
    """Extract Wave-22 lane04 causal 16-feature vector and pointer/lexical top-2 candidates."""
    h = _tail_nonneg_int_list(prefix_ids, context_window)
    n = len(h)
    last = h[n - 1]

    seen: set[int] = set()
    sym_by_tok: dict[int, float] = {}
    ind_by_tok: dict[int, float] = {}
    sym_total = 0.0
    ind_total = 0.0
    for j in range(1, n):
        tok = h[j]
        seen.add(tok)
        m = 1.0 / math.sqrt(float(n - j))
        sym_total += m
        sym_by_tok[tok] = sym_by_tok.get(tok, 0.0) + m
        if h[j - 1] == last:
            ind_total += m
            ind_by_tok[tok] = ind_by_tok.get(tok, 0.0) + m

    ptr_scores: dict[int, float] = {}
    for tok in seen:
        s_val = 0.12 * sym_by_tok[tok] / sym_total if sym_total > 0.0 else 0.0
        i_val = 0.18 * ind_by_tok.get(tok, 0.0) / ind_total if ind_total > 0.0 else 0.0
        ptr_scores[tok] = s_val + i_val
    ptr_ids, ptr_w = _top2_candidates(ptr_scores)

    lex_by_tok: dict[int, float] = {}
    mass = [0.0, 0.0, 0.0]
    total_lex = 0.0
    group_specs = (
        (0, uni_successors, 1.0),
        (1, bi_successors, 1.0),
        (2, skip_successors, 0.5),
    )
    for a, table, scale in group_specs:
        if a >= n:
            continue
        if a == 0:
            key = last
            pair_key = None
        else:
            prev = h[n - 1 - a]
            key = (prev << 15) | last
            pair_key = (prev, last)
        for tok_raw, wt_raw in _lookup_tree2_group(table, key=key, pair_key=pair_key):
            tok = int(tok_raw)
            wt = float(wt_raw)
            if tok < 0 or tok in seen or not math.isfinite(wt) or wt <= 0.0:
                continue
            m = wt * scale
            lex_by_tok[tok] = lex_by_tok.get(tok, 0.0) + m
            mass[a] += m
            total_lex += m

    lex_scores = {tok: m / total_lex for tok, m in lex_by_tok.items()} if total_lex > 0.0 else {}
    lex_ids, lex_w = _top2_candidates(lex_scores)

    feat = np.array(
        [
            1.0,
            n / 32.0,
            len(seen) / 32.0,
            1.0 if ind_total > 0.0 else 0.0,
            (ind_total / sym_total) if sym_total > 0.0 else 0.0,
            ptr_w[0],
            ptr_w[1],
            1.0 if total_lex > 0.0 else 0.0,
            lex_w[0],
            lex_w[1],
            1.0 if mass[1] > 0.0 else 0.0,
            1.0 if mass[2] > 0.0 else 0.0,
            math.log1p(mass[1]),
            math.log1p(mass[2]),
            math.log(0.001 + ptr_w[0]),
            math.log(0.001 + lex_w[0]),
        ],
        dtype=np.float64,
    )
    return {
        "features": feat,
        "ptr_ids": ptr_ids,
        "ptr_weights": ptr_w,
        "lex_ids": lex_ids,
        "lex_weights": lex_w,
    }


def fit_tree2_draft_gate(
    features: np.ndarray,
    labels: np.ndarray,
    *,
    target_schema: str = CONTEXTUAL_RICHGATE_10F_NOC3_SCHEMA,
    l2: float = DEFAULT_TREE2_DRAFT_L2,
    max_iter: int = 60,
    grad_tol: float = 1e-9,
    std_floor: float = DEFAULT_RICHGATE_STD_FLOOR,
) -> dict[str, Any]:
    """Fit Wave-22 lane04 2-head logistic TREE2 draft gate (128-byte folded float32 receipt)."""
    l2_val = _require_strict_finite_float(l2, label="l2")
    if l2_val < 0.0:
        raise ValueError(f"l2 must be >= 0.0, got {l2_val!r}")
    if isinstance(max_iter, bool) or int(max_iter) < 1:
        raise ValueError(f"max_iter must be >= 1, got {max_iter!r}")
    tol_val = _require_strict_finite_float(grad_tol, label="grad_tol")
    if tol_val <= 0.0:
        raise ValueError(f"grad_tol must be > 0.0, got {tol_val!r}")
    sf_val = _require_strict_finite_float(std_floor, label="std_floor")
    if sf_val <= 0.0:
        raise ValueError(f"std_floor must be > 0.0, got {sf_val!r}")
    if not isinstance(target_schema, str) or not target_schema.strip():
        raise ValueError(f"target_schema must be a non-empty string, got {target_schema!r}")

    x = np.asarray(features, dtype=np.float64)
    if x.ndim != 2 or x.shape[1] != 16 or x.shape[0] == 0:
        raise ValueError(f"features must have shape (N>=1, 16), got {x.shape}")
    if not bool(np.all(np.isfinite(x))):
        raise ValueError("features contains non-finite values")
    if not bool(np.allclose(x[:, 0], 1.0, atol=1e-12, rtol=0.0)):
        raise ValueError("features column 0 (bias) must be identically 1.0")

    y = np.asarray(labels, dtype=np.float64)
    if y.ndim != 2 or y.shape != (x.shape[0], 2):
        raise ValueError(f"labels must have shape ({x.shape[0]}, 2), got {y.shape}")
    if not bool(np.all(np.isfinite(y))) or not bool(np.all((y == 0.0) | (y == 1.0))):
        raise ValueError("labels must contain binary {0, 1} values only")

    n = x.shape[0]
    mu = x[:, 1:].mean(axis=0)
    sd = np.maximum(x[:, 1:].std(axis=0), sf_val)
    z = np.empty_like(x, dtype=np.float64)
    z[:, 0] = 1.0
    z[:, 1:] = (x[:, 1:] - mu) / sd
    penalty = np.diag([0.0] + [l2_val] * 15)

    out_rows: list[np.ndarray] = []
    grads: list[float] = []
    all_converged = True
    eye_16 = np.eye(16, dtype=np.float64)

    for col in range(2):
        y_col = y[:, col]
        b = np.zeros(16, dtype=np.float64)
        g = np.zeros(16, dtype=np.float64)
        converged = False
        for _ in range(int(max_iter)):
            logits = z @ b
            p = _stable_sigmoid(logits)
            g = (z.T @ (p - y_col)) / n + penalty @ b
            g_inf = float(np.max(np.abs(g)))
            if not math.isfinite(g_inf):
                raise ValueError(f"tree2 draft gate head {col} gradient became non-finite")
            if g_inf < tol_val:
                converged = True
                break
            w_diag = p * (1.0 - p)
            hess = (z.T @ (w_diag[:, None] * z)) / n + penalty
            try:
                step_vec = np.linalg.solve(hess, g)
            except np.linalg.LinAlgError:
                step_vec = np.linalg.solve(hess + 1e-10 * eye_16, g)
            # Backtracking line search against regularized BCE objective.
            f_cur = float(np.mean(np.logaddexp(0.0, logits) - y_col * logits)) + 0.5 * l2_val * float(np.sum(b[1:] ** 2))
            step = 1.0
            accepted = False
            while step > 1e-10:
                cand = b - step * step_vec
                if bool(np.all(np.isfinite(cand))):
                    c_logits = z @ cand
                    f_cand = float(np.mean(np.logaddexp(0.0, c_logits) - y_col * c_logits)) + 0.5 * l2_val * float(np.sum(cand[1:] ** 2))
                    if math.isfinite(f_cand) and f_cand <= f_cur + 1e-12:
                        b = cand
                        accepted = True
                        break
                step *= 0.5
            if not accepted:
                converged = g_inf < max(tol_val * 100.0, 1e-6)
                break
        g_final = float(np.max(np.abs(g)))
        grads.append(g_final)
        all_converged = all_converged and converged
        folded = b.copy()
        folded[1:] /= sd
        folded[0] -= float(mu @ folded[1:])
        if not bool(np.all(np.isfinite(folded))) or bool(np.any(np.abs(folded) > _F32_MAX)):
            raise ValueError(f"tree2 draft gate head {col} folded weights overflow IEEE-754 float32")
        out_rows.append(folded)

    w_f32 = np.asarray(out_rows, dtype="<f4")
    if w_f32.shape != (2, 16) or not bool(np.all(np.isfinite(w_f32))):
        raise ValueError("tree2 draft gate float32 packing produced invalid weights")
    blob = w_f32.tobytes()
    if len(blob) != TREE2_DRAFT_PARAM_BYTES:
        raise ValueError(f"tree2 draft gate payload must be {TREE2_DRAFT_PARAM_BYTES} bytes, got {len(blob)}")
    doc = {
        "schema_version": TREE2_DRAFT_GATE_SCHEMA,
        "feature_names": list(TREE2_DRAFT_GATE_FEATURES),
        "expert_order": list(TREE2_DRAFT_EXPERT_ORDER),
        "target_schema": target_schema,
        "param_bytes": TREE2_DRAFT_PARAM_BYTES,
        "payload_b64": base64.b64encode(blob).decode("ascii"),
        "payload_sha256": hashlib.sha256(blob).hexdigest(),
        "l2": l2_val,
        "fit_rows": int(n),
        "positives": [float(y[:, 0].sum()), float(y[:, 1].sum())],
        "gradient_inf": grads,
        "converged": bool(all_converged),
        "stochastic_enabled_default": False,
        "weights_f32": [[float(v) for v in row] for row in w_f32],
    }
    return validate_tree2_draft_gate_receipt(doc)


def score_tree2_routed_draft(
    gate_doc: Mapping[str, Any],
    prefix_ids: Sequence[int] | np.ndarray,
    *,
    uni_successors: Mapping[Any, Sequence[tuple[int, float]]] | Sequence[tuple[int, float]] | None = None,
    bi_successors: Mapping[Any, Sequence[tuple[int, float]]] | Sequence[tuple[int, float]] | None = None,
    skip_successors: Mapping[Any, Sequence[tuple[int, float]]] | Sequence[tuple[int, float]] | None = None,
    children: int = 2,
    stop_token_ids: Sequence[int] = TREE2_STOP_TOKEN_IDS,
    context_window: int = 32,
    routed: bool = True,
) -> dict[str, Any]:
    """Score Wave-22 lane04 ``D2_routed`` (or fixed) TREE2 root siblings and continuation child."""
    validated = validate_tree2_draft_gate_receipt(gate_doc)
    w_f32 = np.frombuffer(base64.b64decode(validated["payload_b64"].encode("ascii"), validate=True), dtype="<f4").reshape(2, 16)
    w_f64 = w_f32.astype(np.float64)

    def _predict_pair(state: dict[str, Any]) -> tuple[float, float]:
        feat = state["features"]
        p_ptr = 0.0 if state["ptr_ids"][0] < 0 else float(_stable_sigmoid(np.array([float(feat @ w_f64[0])]))[0])
        p_lex = 0.0 if state["lex_ids"][0] < 0 else float(_stable_sigmoid(np.array([float(feat @ w_f64[1])]))[0])
        return p_ptr, p_lex

    root_state = extract_tree2_draft_16f(
        prefix_ids,
        uni_successors=uni_successors,
        bi_successors=bi_successors,
        skip_successors=skip_successors,
        context_window=context_window,
    )
    p_ptr, p_lex = _predict_pair(root_state)
    ptr_ids = root_state["ptr_ids"]
    lex_ids = root_state["lex_ids"]

    if ptr_ids[0] < 0:
        root_ids = lex_ids
        root_weights = root_state["lex_weights"]
        primary_expert = "lexical" if lex_ids[0] >= 0 else "none"
    elif lex_ids[0] < 0:
        root_ids = ptr_ids
        root_weights = root_state["ptr_weights"]
        primary_expert = "pointer"
    else:
        lex_first = bool(routed and (p_lex > p_ptr))
        if lex_first:
            root_ids = (lex_ids[0], ptr_ids[0])
            root_weights = (p_lex, p_ptr)
            primary_expert = "lexical"
        else:
            root_ids = (ptr_ids[0], lex_ids[0])
            root_weights = (p_ptr, p_lex)
            primary_expert = "pointer"

    stops = {int(t) for t in stop_token_ids}
    child_ids = [-1, -1]
    base_prefix = _tail_nonneg_int_list(prefix_ids, context_window)
    for i in range(min(max(0, int(children)), 2)):
        tok = root_ids[i]
        if tok < 0 or tok in stops:
            continue
        ext_prefix = (base_prefix + [tok])[-context_window:]
        u_state = extract_tree2_draft_16f(
            ext_prefix,
            uni_successors=uni_successors,
            bi_successors=bi_successors,
            skip_successors=skip_successors,
            context_window=context_window,
        )
        cp_ptr, cp_lex = _predict_pair(u_state)
        child_ids[i] = u_state["lex_ids"][0] if cp_lex > cp_ptr else u_state["ptr_ids"][0]

    return {
        "root_ids": root_ids,
        "root_weights": root_weights,
        "child_ids": (child_ids[0], child_ids[1]),
        "confidence": (p_ptr, p_lex),
        "primary_expert": primary_expert,
        "routed": bool(routed),
        "features": root_state["features"],
    }


def _validate_tree2_budget_weights_f32(raw_weights: Any, *, label: str = "weights_f32") -> np.ndarray:
    """Validate a finite (2, 12) IEEE-754 float32 TREE2 budget controller matrix (exact 96 bytes)."""
    if isinstance(raw_weights, np.ndarray):
        arr_obj = raw_weights.tolist()
    elif isinstance(raw_weights, (list, tuple)):
        arr_obj = list(raw_weights)
    else:
        raise ValueError(f"{label} must be a 2x12 sequence, got {type(raw_weights).__name__}")
    if len(arr_obj) != 2:
        raise ValueError(f"{label} must have 2 rows (greedy, T0.8), got {len(arr_obj)}")
    rows: list[list[float]] = []
    for r_idx, row in enumerate(arr_obj):
        vals = _require_finite_float_tuple(row, expected_len=12, label=f"{label}[{r_idx}]", require_float32=True)
        rows.append(list(vals))
    w_f32 = np.asarray(rows, dtype="<f4")
    if w_f32.shape != (2, 12) or len(w_f32.tobytes()) != TREE2_BUDGET_PARAM_BYTES:
        raise ValueError(f"{label} failed 96-byte float32 packing check")
    if not bool(np.all(np.isfinite(w_f32))) or bool(np.any(np.abs(w_f32.astype(np.float64)) > _F32_MAX)):
        raise ValueError(f"{label} contains non-finite or out-of-range float32 value")
    return w_f32


def _validate_price_profile(raw_prices: Any, *, label: str = "price_profile") -> list[float]:
    vals = _require_finite_float_tuple(raw_prices, expected_len=4, label=label, strictly_positive=True)
    return [float(v) for v in vals]


def validate_tree2_budget_controller_receipt(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Validate a ``cplm_tree2_budget_controller_v1`` 96-byte ``<24f`` dynamic TREE2 budget controller receipt."""
    if not isinstance(payload, Mapping):
        raise ValueError(f"tree2 budget controller receipt must be a mapping, got {type(payload).__name__}")
    if "schema_version" in payload:
        doc = payload
    elif "cplm_tree2_budget_controller" in payload or "tree2_budget_controller" in payload:
        has_cplm = payload.get("cplm_tree2_budget_controller") is not None
        has_plain = payload.get("tree2_budget_controller") is not None
        if has_cplm and has_plain:
            raise ValueError(
                "tree2 budget controller receipt contains both 'cplm_tree2_budget_controller' and 'tree2_budget_controller'"
            )
        raw = payload["cplm_tree2_budget_controller"] if has_cplm else payload.get("tree2_budget_controller")
        if not isinstance(raw, Mapping):
            raise ValueError(f"tree2 budget controller entry must be a mapping, got {type(raw).__name__}")
        doc = raw
    else:
        raise ValueError(
            "tree2 budget controller receipt missing schema_version/cplm_tree2_budget_controller/tree2_budget_controller"
        )

    schema = doc.get("schema_version")
    if schema != TREE2_BUDGET_SCHEMA:
        raise ValueError(
            f"Invalid tree2 budget controller schema_version {schema!r}; expected {TREE2_BUDGET_SCHEMA!r}"
        )
    pb = _require_strict_nonneg_int(doc.get("param_bytes"), label="param_bytes")
    if pb != TREE2_BUDGET_PARAM_BYTES:
        raise ValueError(f"Invalid tree2 budget controller param_bytes {pb}; expected {TREE2_BUDGET_PARAM_BYTES}")
    if "feature_names" in doc:
        fnames = doc["feature_names"]
        if not isinstance(fnames, list) or tuple(fnames) != TREE2_BUDGET_PRIMARY_FEATURES:
            raise ValueError(
                f"Invalid tree2 budget controller feature_names {fnames!r}; "
                f"expected {list(TREE2_BUDGET_PRIMARY_FEATURES)!r}"
            )
    if "sibling_feature_names" in doc:
        snames = doc["sibling_feature_names"]
        if not isinstance(snames, list) or tuple(snames) != TREE2_BUDGET_SIBLING_FEATURES:
            raise ValueError(
                f"Invalid tree2 budget controller sibling_feature_names {snames!r}; "
                f"expected {list(TREE2_BUDGET_SIBLING_FEATURES)!r}"
            )
    if "modes" in doc:
        modes = doc["modes"]
        if not isinstance(modes, list) or tuple(modes) != TREE2_BUDGET_MODES:
            raise ValueError(
                f"Invalid tree2 budget controller modes {modes!r}; expected {list(TREE2_BUDGET_MODES)!r}"
            )
    payload_b64 = doc.get("payload_b64")
    if not isinstance(payload_b64, str) or not payload_b64:
        raise ValueError("tree2 budget controller missing payload_b64")
    try:
        blob = base64.b64decode(payload_b64.encode("ascii"), validate=True)
    except Exception as exc:
        raise ValueError(f"tree2 budget controller payload_b64 is invalid base64: {exc}") from exc
    if len(blob) != TREE2_BUDGET_PARAM_BYTES:
        raise ValueError(
            f"tree2 budget controller decoded payload length {len(blob)} != {TREE2_BUDGET_PARAM_BYTES}"
        )
    if base64.b64encode(blob).decode("ascii") != payload_b64:
        raise ValueError("tree2 budget controller payload_b64 is not canonical base64")
    actual_sha = hashlib.sha256(blob).hexdigest()
    recorded_sha = doc.get("payload_sha256")
    if not isinstance(recorded_sha, str) or not _LOWER_SHA256_RE.fullmatch(recorded_sha):
        raise ValueError(f"tree2 budget controller payload_sha256 must be lowercase 64-hex, got {recorded_sha!r}")
    if recorded_sha != actual_sha:
        raise ValueError(
            f"tree2 budget controller payload_sha256 mismatch: recorded={recorded_sha}, computed={actual_sha}"
        )
    w_f32 = np.frombuffer(blob, dtype="<f4").reshape(2, 12)
    if not bool(np.all(np.isfinite(w_f32))) or bool(np.any(np.abs(w_f32.astype(np.float64)) > _F32_MAX)):
        raise ValueError("tree2 budget controller payload contains non-finite or out-of-range float32 value")
    if "weights_f32" in doc and doc["weights_f32"] is not None:
        w_listed = _validate_tree2_budget_weights_f32(doc["weights_f32"], label="weights_f32")
        if w_listed.tobytes() != blob:
            raise ValueError("tree2 budget controller weights_f32 does not round-trip identically to payload_b64")
    price_profile = _validate_price_profile(
        doc.get("price_profile", DEFAULT_TREE2_BUDGET_PRICE_Q4_Q8_STOCHASTIC),
        label="price_profile",
    )
    greedy_fixed = doc.get("greedy_fixed_budget", DEFAULT_TREE2_GREEDY_FIXED_BUDGET)
    if isinstance(greedy_fixed, bool) or not isinstance(greedy_fixed, int) or not (1 <= greedy_fixed <= 4):
        raise ValueError(f"greedy_fixed_budget must be int in [1, 4], got {greedy_fixed!r}")
    greedy_dyn_opt_in = doc.get("greedy_dynamic_opt_in", False)
    if not isinstance(greedy_dyn_opt_in, bool):
        raise ValueError(f"greedy_dynamic_opt_in must be bool, got {type(greedy_dyn_opt_in).__name__}")
    l2_val = _require_strict_finite_float(doc.get("l2", DEFAULT_TREE2_BUDGET_L2), label="l2")
    if l2_val < 0.0:
        raise ValueError(f"tree2 budget controller l2 must be >= 0.0, got {l2_val!r}")
    fit_rows = _require_strict_nonneg_int(doc.get("fit_rows", 0), label="fit_rows")
    converged = doc.get("converged", True)
    if not isinstance(converged, bool):
        raise ValueError(f"tree2 budget controller converged must be bool, got {type(converged).__name__}")
    out: dict[str, Any] = {
        "schema_version": TREE2_BUDGET_SCHEMA,
        "feature_names": list(TREE2_BUDGET_PRIMARY_FEATURES),
        "sibling_feature_names": list(TREE2_BUDGET_SIBLING_FEATURES),
        "modes": list(TREE2_BUDGET_MODES),
        "param_bytes": TREE2_BUDGET_PARAM_BYTES,
        "payload_b64": payload_b64,
        "payload_sha256": actual_sha,
        "weights_f32": [[float(v) for v in row] for row in w_f32],
        "price_profile": price_profile,
        "greedy_fixed_budget": greedy_fixed,
        "greedy_dynamic_opt_in": greedy_dyn_opt_in,
        "l2": l2_val,
        "fit_rows": fit_rows,
        "converged": converged,
    }
    if "target_schema" in doc and doc["target_schema"] is not None:
        ts = doc["target_schema"]
        if not isinstance(ts, str) or not ts.strip():
            raise ValueError(f"tree2 budget controller target_schema must be non-empty str, got {ts!r}")
        out["target_schema"] = ts
    return out


def _longest_previous_suffix_score(history: Sequence[int]) -> float:
    """Longest matching prior suffix length divided by sqrt(nearest lag), matching Wave-24 lane04."""
    n = len(history)
    if n < 2:
        return 0.0
    best_len = 0
    best_lag = 1
    last_tok = history[-1]
    for i in range(n - 2, -1, -1):
        if history[i] != last_tok:
            continue
        length = 1
        while i - length >= 0 and n - 1 - length >= 0 and history[i - length] == history[n - 1 - length]:
            length += 1
        if length > best_len:
            best_len = length
            best_lag = n - 1 - i
    return float(best_len) / math.sqrt(float(best_lag)) if best_len > 0 else 0.0


def extract_tree2_budget_features(
    draft_receipt: Mapping[str, Any],
    prefix_ids: Sequence[int] | np.ndarray,
    *,
    uni_successors: Mapping[Any, Sequence[tuple[int, float]]] | Sequence[tuple[int, float]] | None = None,
    bi_successors: Mapping[Any, Sequence[tuple[int, float]]] | Sequence[tuple[int, float]] | None = None,
    skip_successors: Mapping[Any, Sequence[tuple[int, float]]] | Sequence[tuple[int, float]] | None = None,
    decl_cue: float = 0.0,
    context_window: int = 32,
    stop_token_ids: Sequence[int] = TREE2_STOP_TOKEN_IDS,
) -> dict[str, Any]:
    """Extract Wave-24 lane04 9-feature primary/child and 3-feature sibling vectors from a prefix."""
    tail = _tail_nonneg_int_list(prefix_ids, context_window)
    routed = score_tree2_routed_draft(
        draft_receipt,
        tail,
        uni_successors=uni_successors,
        bi_successors=bi_successors,
        skip_successors=skip_successors,
        children=1,
        stop_token_ids=stop_token_ids,
        context_window=context_window,
        routed=True,
    )
    feat = routed["features"]
    a, b = routed["confidence"]
    x_top1 = float(feat[8])
    y_top2 = float(feat[9])
    rest = max(0.0, 1.0 - x_top1 - y_top2)
    entropy = -sum(z * math.log(z) for z in (x_top1, y_top2, rest) if z > 0.0)
    lexical = b > a
    ptr_top = float(feat[5])
    ptr_next = float(feat[6])
    suffix_score = _longest_previous_suffix_score(tail)
    cue = float(bool(decl_cue))
    primary_9f = (
        1.0,
        float(a),
        float(b),
        0.0 if lexical else ptr_top,
        x_top1 if lexical else 0.0,
        x_top1 + y_top2,
        float(entropy),
        suffix_score,
        cue,
    )
    secondary_3f = (
        1.0,
        float(min(a, b)),
        (ptr_top if lexical else x_top1) if (a > 0.0 and b > 0.0) else (y_top2 if lexical else ptr_next),
    )
    child_id = int(routed["child_ids"][0])
    child_primary_9f: tuple[float, ...] | None = None
    if child_id >= 0:
        ext_tail = (tail + [int(routed["root_ids"][0])])[-context_window:]
        c_state = extract_tree2_draft_16f(
            ext_tail,
            uni_successors=uni_successors,
            bi_successors=bi_successors,
            skip_successors=skip_successors,
            context_window=context_window,
        )
        c_feat = c_state["features"]
        cx, cy = float(c_feat[8]), float(c_feat[9])
        crest = max(0.0, 1.0 - cx - cy)
        cent = -sum(z * math.log(z) for z in (cx, cy, crest) if z > 0.0)
        child_primary_9f = (
            1.0,
            float(a),
            float(b),
            0.0 if lexical else float(c_feat[5]),
            cx if lexical else 0.0,
            cx + cy,
            float(cent),
            _longest_previous_suffix_score(ext_tail),
            cue,
        )
    return {
        "primary_9f": primary_9f,
        "sibling_3f": secondary_3f,
        "child_primary_9f": child_primary_9f,
        "root_ids": routed["root_ids"],
        "child_id": child_id,
    }


def _fit_weighted_logistic(
    x: np.ndarray,
    hit: np.ndarray,
    exposure: np.ndarray,
    *,
    l2: float = DEFAULT_TREE2_BUDGET_L2,
    max_iter: int = 60,
) -> tuple[np.ndarray, bool]:
    take = exposure > 0.0
    if not bool(np.any(take)):
        raise ValueError("No positive-exposure rows available for TREE2 budget controller logistic fit")
    xs = np.asarray(x[take], dtype=np.float64)
    hs = np.asarray(hit[take], dtype=np.float64)
    es = np.asarray(exposure[take], dtype=np.float64)
    if not bool(np.all(np.isfinite(xs))) or not bool(np.all(np.isfinite(hs))) or not bool(np.all(np.isfinite(es))):
        raise ValueError("Non-finite input in TREE2 budget controller fit")
    if bool(np.any(hs < 0.0)) or bool(np.any(hs > es + 1e-12)):
        raise ValueError("TREE2 budget controller hit targets must lie in [0, exposure]")
    d = xs.shape[1]
    mu = xs[:, 1:].mean(axis=0)
    sd = np.maximum(xs[:, 1:].std(axis=0), 1e-6)
    z = np.empty_like(xs)
    z[:, 0] = 1.0
    z[:, 1:] = (xs[:, 1:] - mu) / sd
    reg = np.diag([0.0] + [float(l2)] * (d - 1))
    beta = np.zeros(d, dtype=np.float64)
    denom = float(es.sum())
    converged = False
    for _ in range(max_iter):
        p = _stable_sigmoid(z @ beta)
        grad = z.T @ (es * p - hs) / denom + reg @ beta
        if float(np.max(np.abs(grad))) < 1e-9:
            converged = True
            break
        hess = z.T @ ((es * p * (1.0 - p))[:, None] * z) / denom + reg
        try:
            step = np.linalg.solve(hess, grad)
        except np.linalg.LinAlgError:
            hess = hess + np.eye(d) * 1e-8
            step = np.linalg.solve(hess, grad)
        beta = beta - step
    if not converged:
        p = _stable_sigmoid(z @ beta)
        grad = z.T @ (es * p - hs) / denom + reg @ beta
        converged = float(np.max(np.abs(grad))) < 1e-6
    folded = np.empty(d, dtype=np.float64)
    folded[1:] = beta[1:] / sd
    folded[0] = beta[0] - float(mu @ folded[1:])
    return folded, converged


def fit_tree2_budget_controller(
    primary_9f: np.ndarray,
    sibling_3f: np.ndarray,
    child_primary_9f: np.ndarray,
    *,
    greedy_hits: np.ndarray,
    stochastic_hits: np.ndarray,
    present_mask: np.ndarray | None = None,
    price_profile: Sequence[float] = DEFAULT_TREE2_BUDGET_PRICE_Q4_Q8_STOCHASTIC,
    target_schema: str = CONTEXTUAL_RICHGATE_10F_NOC3_SCHEMA,
    l2: float = DEFAULT_TREE2_BUDGET_L2,
    greedy_dynamic_opt_in: bool = False,
) -> dict[str, Any]:
    """Fit Wave-24 lane04 96-byte ``cplm_tree2_budget_controller_v1`` (2x12 float32: greedy & T=0.8)."""
    x = np.asarray(primary_9f, dtype=np.float64)
    s = np.asarray(sibling_3f, dtype=np.float64)
    z = np.asarray(child_primary_9f, dtype=np.float64)
    n = x.shape[0]
    if x.shape != (n, 9) or s.shape != (n, 3) or z.shape != (n, 9) or n < 1:
        raise ValueError(f"Expected primary(N,9), sibling(N,3), child(N,9) with N>=1, got {x.shape}, {s.shape}, {z.shape}")
    gh = np.asarray(greedy_hits, dtype=np.float64)
    sh = np.asarray(stochastic_hits, dtype=np.float64)
    if gh.shape != (n, 3) or sh.shape != (n, 3):
        raise ValueError(f"Expected greedy_hits and stochastic_hits shape ({n}, 3), got {gh.shape}, {sh.shape}")
    if present_mask is None:
        pm = np.ones((n, 3), dtype=np.float64)
    else:
        pm = np.asarray(present_mask, dtype=np.float64)
        if pm.shape != (n, 3):
            raise ValueError(f"Expected present_mask shape ({n}, 3), got {pm.shape}")
    rows_f32: list[list[float]] = []
    all_conv = True
    for hits in (gh, sh):
        a = hits[:, 0]
        b = hits[:, 1]
        c = hits[:, 2]
        exp_primary = pm[:, 0] * 1.0
        exp_child = pm[:, 2] * np.maximum(a, 0.0)
        exp_sib = pm[:, 1] * np.maximum(1.0 - a, 0.0)
        w_pc, c_pc = _fit_weighted_logistic(
            np.vstack([x, z]),
            np.concatenate([a, c]),
            np.concatenate([exp_primary, exp_child]),
            l2=l2,
        )
        w_sb, c_sb = _fit_weighted_logistic(s, b, exp_sib, l2=l2)
        all_conv = all_conv and c_pc and c_sb
        packed_row = np.asarray(np.concatenate([w_pc, w_sb]), dtype="<f4")
        if not bool(np.all(np.isfinite(packed_row))):
            raise ValueError("Non-finite float32 coefficient in TREE2 budget controller fit")
        rows_f32.append([float(v) for v in packed_row])
    blob = np.asarray(rows_f32, dtype="<f4").tobytes()
    if len(blob) != TREE2_BUDGET_PARAM_BYTES:
        raise ValueError(f"Expected 96 B payload, got {len(blob)} B")
    doc = {
        "schema_version": TREE2_BUDGET_SCHEMA,
        "feature_names": list(TREE2_BUDGET_PRIMARY_FEATURES),
        "sibling_feature_names": list(TREE2_BUDGET_SIBLING_FEATURES),
        "modes": list(TREE2_BUDGET_MODES),
        "param_bytes": TREE2_BUDGET_PARAM_BYTES,
        "payload_b64": base64.b64encode(blob).decode("ascii"),
        "payload_sha256": hashlib.sha256(blob).hexdigest(),
        "weights_f32": rows_f32,
        "price_profile": _validate_price_profile(price_profile),
        "greedy_fixed_budget": DEFAULT_TREE2_GREEDY_FIXED_BUDGET,
        "greedy_dynamic_opt_in": bool(greedy_dynamic_opt_in),
        "target_schema": target_schema,
        "l2": float(l2),
        "fit_rows": int(n),
        "converged": bool(all_conv),
    }
    return validate_tree2_budget_controller_receipt(doc)


def _require_finite_feature_vec(vec: Sequence[float], expected_len: int, *, label: str) -> np.ndarray:
    """Validate exact length and finite non-bool float64 values for a TREE2 budget feature vector."""
    if isinstance(vec, (str, bytes, bytearray, Mapping)):
        raise ValueError(f"{label} must be a 1-D sequence of {expected_len} finite numbers, got {type(vec).__name__}")
    try:
        arr_obj = np.asarray(vec)
    except Exception as exc:
        raise ValueError(f"{label} could not be converted to a numeric vector: {exc}") from exc
    if arr_obj.ndim != 1 or arr_obj.shape != (expected_len,):
        raise ValueError(f"{label} must have exact shape ({expected_len},), got {arr_obj.shape}")
    if arr_obj.dtype == np.dtype("bool"):
        raise ValueError(f"{label} must not contain boolean values")
    out = np.empty(expected_len, dtype=np.float64)
    for i in range(expected_len):
        val = vec[i] if isinstance(vec, Sequence) else arr_obj[i].item()
        if isinstance(val, (bool, np.bool_)):
            raise ValueError(f"{label}[{i}] must not be bool")
        try:
            fv = float(val)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"{label}[{i}] is not a finite float: {val!r}") from exc
        if not math.isfinite(fv):
            raise ValueError(f"{label}[{i}] must be finite, got {val!r}")
        out[i] = fv
    return out


def predict_tree2_budget_expected_tau(
    controller_doc: Mapping[str, Any],
    primary_9f: Sequence[float],
    sibling_3f: Sequence[float],
    child_primary_9f: Sequence[float] | None = None,
    *,
    temperature: float = 0.0,
    has_primary: bool = True,
    has_sibling: bool = True,
    has_child: bool = True,
) -> tuple[float, float, float, float]:
    """Predict ``E[tau(B)]`` for ``B in {1, 2, 3, 4}`` using the validated 96-byte controller."""
    validated = validate_tree2_budget_controller_receipt(controller_doc)
    if isinstance(temperature, (bool, np.bool_)):
        raise ValueError(f"temperature must be finite and >= 0, got {temperature!r}")
    try:
        temp = float(temperature)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"temperature must be finite and >= 0, got {temperature!r}") from exc
    if not math.isfinite(temp) or temp < 0.0:
        raise ValueError(f"temperature must be finite and >= 0, got {temperature!r}")
    p_vec = _require_finite_feature_vec(primary_9f, 9, label="primary_9f")
    s_vec = _require_finite_feature_vec(sibling_3f, 3, label="sibling_3f")
    c_vec = p_vec if child_primary_9f is None else _require_finite_feature_vec(child_primary_9f, 9, label="child_primary_9f")
    w_f32 = np.frombuffer(
        base64.b64decode(validated["payload_b64"].encode("ascii"), validate=True), dtype="<f4"
    ).reshape(2, 12).astype(np.float64)
    row = w_f32[1] if temp > 0.0 else w_f32[0]
    w_pc = row[:9]
    w_sb = row[9:]

    def _sig(w: np.ndarray, v: np.ndarray, *, label: str) -> float:
        dot = float(w @ v)
        if not math.isfinite(dot):
            raise ValueError(f"Non-finite TREE2 budget dot product for {label}: {dot!r}")
        z = float(np.clip(dot, -60.0, 60.0))
        prob = 1.0 / (1.0 + math.exp(-z))
        if not math.isfinite(prob):
            raise ValueError(f"Non-finite TREE2 budget acceptance probability for {label}: {prob!r}")
        return prob

    a = _sig(w_pc, p_vec, label="primary_9f") if has_primary else 0.0
    b = (1.0 - a) * _sig(w_sb, s_vec, label="sibling_3f") if has_sibling else 0.0
    c = a * _sig(w_pc, c_vec, label="child_primary_9f") if has_child else 0.0
    expected_tau = (1.0, 1.0 + a, 1.0 + a + b, 1.0 + a + b + c)
    if not all(math.isfinite(val) for val in expected_tau):
        raise ValueError(f"Non-finite TREE2 expected acceptance values: {expected_tau!r}")
    return expected_tau


def select_tree2_budget(
    controller_doc: Mapping[str, Any],
    primary_9f: Sequence[float],
    sibling_3f: Sequence[float],
    child_primary_9f: Sequence[float] | None = None,
    *,
    temperature: float = 0.0,
    price_profile: Sequence[float] | None = None,
    overhead_us: float = 0.0,
    has_primary: bool = True,
    has_sibling: bool = True,
    has_child: bool = True,
    allow_dynamic_greedy: bool | None = None,
) -> dict[str, Any]:
    """Select verification budget ``B in {1, 2, 3, 4}``.

    By Wave-24 lane04 empirical policy, greedy (``T=0``) defaults to fixed ``B=2`` unless
    ``allow_dynamic_greedy=True`` (or the receipt sets ``greedy_dynamic_opt_in=True``).
    Stochastic decoding (``T > 0``) dynamically maximizes ``E[tau(B)] / (price[B-1] + overhead_us)``.
    """
    validated = validate_tree2_budget_controller_receipt(controller_doc)
    if isinstance(temperature, (bool, np.bool_)):
        raise ValueError(f"temperature must be finite and >= 0, got {temperature!r}")
    try:
        temp = float(temperature)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"temperature must be finite and >= 0, got {temperature!r}") from exc
    if not math.isfinite(temp) or temp < 0.0:
        raise ValueError(f"temperature must be finite and >= 0, got {temperature!r}")
    if isinstance(overhead_us, (bool, np.bool_)):
        raise ValueError(f"overhead_us must be finite and >= 0, got {overhead_us!r}")
    try:
        ov_us = float(overhead_us)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"overhead_us must be finite and >= 0, got {overhead_us!r}") from exc
    if not math.isfinite(ov_us) or ov_us < 0.0:
        raise ValueError(f"overhead_us must be finite and >= 0, got {overhead_us!r}")
    prices = _validate_price_profile(
        validated["price_profile"] if price_profile is None else price_profile, label="price_profile"
    )
    expected_tau = predict_tree2_budget_expected_tau(
        validated,
        primary_9f,
        sibling_3f,
        child_primary_9f,
        temperature=temp,
        has_primary=has_primary,
        has_sibling=has_sibling,
        has_child=has_child,
    )
    if not all(math.isfinite(val) for val in expected_tau):
        raise ValueError(f"Non-finite TREE2 expected acceptance values: {expected_tau!r}")
    use_dynamic = (temp > 0.0) or (
        validated["greedy_dynamic_opt_in"] if allow_dynamic_greedy is None else bool(allow_dynamic_greedy)
    )
    if not use_dynamic:
        chosen = int(validated["greedy_fixed_budget"])
        policy = "fixed_greedy_b2" if chosen == 2 else f"fixed_greedy_b{chosen}"
    else:
        scores = [expected_tau[j] / (prices[j] + ov_us) for j in range(4)]
        if not all(math.isfinite(s) for s in scores):
            raise ValueError(f"Non-finite TREE2 budget utility scores: {scores!r}")
        best_j = max(range(4), key=lambda j: scores[j])  # Python max keeps first index on ties -> smallest B
        chosen = best_j + 1
        policy = "dynamic_stochastic" if temp > 0.0 else "dynamic_greedy_opt_in"
    return {
        "budget": chosen,
        "policy": policy,
        "expected_tau": expected_tau,
        "prices_us": prices,
        "overhead_us": ov_us,
        "temperature": temp,
    }


def score_tree2_budget_for_prefix(
    budget_receipt: Mapping[str, Any],
    draft_receipt: Mapping[str, Any],
    prefix_ids: Sequence[int] | np.ndarray,
    *,
    uni_successors: Mapping[Any, Sequence[tuple[int, float]]] | Sequence[tuple[int, float]] | None = None,
    bi_successors: Mapping[Any, Sequence[tuple[int, float]]] | Sequence[tuple[int, float]] | None = None,
    skip_successors: Mapping[Any, Sequence[tuple[int, float]]] | Sequence[tuple[int, float]] | None = None,
    decl_cue: float = 0.0,
    temperature: float = 0.0,
    price_profile: Sequence[float] | None = None,
    overhead_us: float = 0.0,
    allow_dynamic_greedy: bool | None = None,
    context_window: int = 32,
    stop_token_ids: Sequence[int] = TREE2_STOP_TOKEN_IDS,
) -> dict[str, Any]:
    """Score a TREE2 verification budget end-to-end on a token prefix using ``extract_tree2_budget_features``."""
    validated_budget = validate_tree2_budget_controller_receipt(budget_receipt)
    validated_draft = validate_tree2_draft_gate_receipt(draft_receipt)
    feats = extract_tree2_budget_features(
        validated_draft,
        prefix_ids,
        uni_successors=uni_successors,
        bi_successors=bi_successors,
        skip_successors=skip_successors,
        decl_cue=decl_cue,
        context_window=context_window,
        stop_token_ids=stop_token_ids,
    )
    root_ids = tuple(int(v) for v in feats["root_ids"])
    child_id = int(feats["child_id"])
    has_primary = len(root_ids) >= 1 and root_ids[0] >= 0
    has_sibling = len(root_ids) >= 2 and root_ids[1] >= 0
    has_child = child_id >= 0 and feats["child_primary_9f"] is not None
    sel = select_tree2_budget(
        validated_budget,
        feats["primary_9f"],
        feats["sibling_3f"],
        feats["child_primary_9f"],
        temperature=temperature,
        price_profile=price_profile,
        overhead_us=overhead_us,
        has_primary=has_primary,
        has_sibling=has_sibling,
        has_child=has_child,
        allow_dynamic_greedy=allow_dynamic_greedy,
    )
    return {
        "schema": "cplm_tree2_budget_prefix_eval_v1",
        "budget": sel["budget"],
        "policy": sel["policy"],
        "expected_tau": list(sel["expected_tau"]),
        "prices_us": list(sel["prices_us"]),
        "overhead_us": sel["overhead_us"],
        "temperature": sel["temperature"],
        "root_ids": list(root_ids),
        "child_id": child_id,
        "has_primary": has_primary,
        "has_sibling": has_sibling,
        "has_child": has_child,
        "primary_9f": [float(v) for v in feats["primary_9f"]],
        "sibling_3f": [float(v) for v in feats["sibling_3f"]],
        "child_primary_9f": (
            [float(v) for v in feats["child_primary_9f"]]
            if feats["child_primary_9f"] is not None
            else None
        ),
        "budget_payload_sha256": validated_budget["payload_sha256"],
        "draft_payload_sha256": validated_draft["payload_sha256"],
    }


def tree2_lazy_pregate_bucket(
    history: Sequence[int],
    unigram_bins: Sequence[int],
    bigram_bins: Mapping[int, int],
) -> int:
    """Compute the 0..65 Wave-25 lane04 lexical-concentration bucket without candidate or branch queries."""
    if not history:
        return 0
    last = int(history[-1])
    uni_code = int(unigram_bins[last]) if 0 <= last < len(unigram_bins) else 0
    if not (0 <= uni_code <= 10):
        uni_code = 0
    if len(history) == 1:
        return uni_code
    prev = int(history[-2])
    raw_bi = bigram_bins.get((prev << 15) | last, 0) if (0 <= last < 32768 and 0 <= prev < 32768) else 0
    bi_code = int(raw_bi) if raw_bi else 0
    if not (0 <= bi_code <= 10):
        bi_code = 0
    base = (bi_code + 11) if bi_code else uni_code
    repeated = any(int(history[i]) == last for i in range(len(history) - 1))
    return base + (44 if repeated else 22)


def _compute_lazy_pregate_actions_row(
    est_66x2: np.ndarray,
    root_cut: float,
    child_cut: float,
) -> list[int]:
    out: list[int] = []
    for slot in range(TREE2_LAZY_PREGATE_SLOTS):
        p = float(est_66x2[slot, 0])
        j = float(est_66x2[slot, 1])
        if p > root_cut:
            out.append(TREE2_LAZY_ACTION_FULL_PREVIEW_B4 if j > child_cut else TREE2_LAZY_ACTION_ROOT_ONLY_B2)
        else:
            out.append(TREE2_LAZY_ACTION_ABSTAIN_B1)
    return out


def validate_tree2_lazy_pregate_receipt(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Validate a ``cplm_tree2_lazy_pregate_v1`` 1,056-byte (2 x 66 x 2 float32) Two-Stage Lazy TREE2 pre-gate receipt."""
    if not isinstance(payload, Mapping):
        raise ValueError(f"tree2 lazy pregate receipt must be a mapping, got {type(payload).__name__}")
    if "schema_version" in payload:
        doc = payload
    elif "tree2_lazy_pregate" in payload:
        raw = payload["tree2_lazy_pregate"]
        if not isinstance(raw, Mapping):
            raise ValueError(f"tree2_lazy_pregate entry must be a mapping, got {type(raw).__name__}")
        doc = raw
    else:
        raise ValueError("tree2 lazy pregate receipt missing schema_version / tree2_lazy_pregate")

    schema = doc.get("schema_version")
    if schema != CPLM_TREE2_LAZY_PREGATE_SCHEMA:
        raise ValueError(
            f"Invalid tree2 lazy pregate schema_version {schema!r}; expected {CPLM_TREE2_LAZY_PREGATE_SCHEMA!r}"
        )
    slots = _require_strict_nonneg_int(doc.get("slots", TREE2_LAZY_PREGATE_SLOTS), label="slots")
    if slots != TREE2_LAZY_PREGATE_SLOTS:
        raise ValueError(f"Invalid tree2 lazy pregate slots {slots}; expected {TREE2_LAZY_PREGATE_SLOTS}")
    pb = _require_strict_nonneg_int(doc.get("param_bytes"), label="param_bytes")
    if pb != TREE2_LAZY_PREGATE_PARAM_BYTES:
        raise ValueError(
            f"Invalid tree2 lazy pregate param_bytes {pb}; expected {TREE2_LAZY_PREGATE_PARAM_BYTES}"
        )
    if "modes" in doc:
        modes = doc["modes"]
        if not isinstance(modes, list) or tuple(modes) != TREE2_LAZY_PREGATE_MODES:
            raise ValueError(
                f"Invalid tree2 lazy pregate modes {modes!r}; expected {list(TREE2_LAZY_PREGATE_MODES)!r}"
            )
    payload_b64 = doc.get("payload_b64")
    if not isinstance(payload_b64, str) or not payload_b64:
        raise ValueError("tree2 lazy pregate missing payload_b64")
    try:
        blob = base64.b64decode(payload_b64.encode("ascii"), validate=True)
    except Exception as exc:
        raise ValueError(f"tree2 lazy pregate payload_b64 is invalid base64: {exc}") from exc
    if len(blob) != TREE2_LAZY_PREGATE_PARAM_BYTES:
        raise ValueError(
            f"tree2 lazy pregate decoded payload length {len(blob)} != {TREE2_LAZY_PREGATE_PARAM_BYTES}"
        )
    if base64.b64encode(blob).decode("ascii") != payload_b64:
        raise ValueError("tree2 lazy pregate payload_b64 is not canonical base64")
    actual_sha = hashlib.sha256(blob).hexdigest()
    recorded_sha = doc.get("payload_sha256")
    if not isinstance(recorded_sha, str) or not _LOWER_SHA256_RE.fullmatch(recorded_sha):
        raise ValueError(f"tree2 lazy pregate payload_sha256 must be lowercase 64-hex, got {recorded_sha!r}")
    if recorded_sha != actual_sha:
        raise ValueError(
            f"tree2 lazy pregate payload_sha256 mismatch: recorded={recorded_sha}, computed={actual_sha}"
        )
    est = np.frombuffer(blob, dtype="<f4").reshape(2, TREE2_LAZY_PREGATE_SLOTS, 2)
    if not bool(np.all(np.isfinite(est))):
        raise ValueError("tree2 lazy pregate survival table contains non-finite float32 values")
    primary = est[:, :, 0].astype(np.float64)
    joint = est[:, :, 1].astype(np.float64)
    if bool(np.any(joint < 0.0)) or bool(np.any(primary > 1.0)) or bool(np.any(joint > primary)):
        raise ValueError("tree2 lazy pregate violates monotone survival bounds 0 <= joint <= primary <= 1")

    price_profile = _validate_price_profile(
        doc.get("price_profile", DEFAULT_TREE2_BUDGET_PRICE_Q4_Q8_STOCHASTIC),
        label="price_profile",
    )
    root_us = _require_strict_finite_float(doc.get("root_us", 0.0), label="root_us")
    preview_us = _require_strict_finite_float(doc.get("preview_us", 0.0), label="preview_us")
    if root_us < 0.0 or preview_us < 0.0:
        raise ValueError("tree2 lazy pregate root_us and preview_us must be >= 0.0")
    pseudo_count = _require_strict_finite_float(
        doc.get("pseudo_count", DEFAULT_TREE2_LAZY_PSEUDO_COUNT), label="pseudo_count"
    )
    if pseudo_count < 0.0:
        raise ValueError(f"tree2 lazy pregate pseudo_count must be >= 0.0, got {pseudo_count!r}")
    gain_us = list(_require_finite_float_tuple(doc.get("gain_us"), expected_len=2, label="gain_us", strictly_positive=True))
    root_cut = list(_require_finite_float_tuple(doc.get("root_cut"), expected_len=2, label="root_cut"))
    child_cut = list(_require_finite_float_tuple(doc.get("child_cut"), expected_len=2, label="child_cut"))
    for idx in range(2):
        if root_cut[idx] < 0.0 or child_cut[idx] < 0.0:
            raise ValueError("tree2 lazy pregate thresholds must be >= 0.0")
        exp_root = (price_profile[1] - price_profile[0] + root_us) / gain_us[idx]
        exp_child = (price_profile[3] - price_profile[1] + preview_us) / gain_us[idx]
        if abs(root_cut[idx] - exp_root) > 1e-6 * max(1.0, abs(exp_root)):
            raise ValueError(
                f"tree2 lazy pregate root_cut[{idx}]={root_cut[idx]} disagrees with (C2-C1+root_us)/G={exp_root}"
            )
        if abs(child_cut[idx] - exp_child) > 1e-6 * max(1.0, abs(exp_child)):
            raise ValueError(
                f"tree2 lazy pregate child_cut[{idx}]={child_cut[idx]} disagrees with (C4-C2+preview_us)/G={exp_child}"
            )

    expected_actions = [
        _compute_lazy_pregate_actions_row(est[idx], root_cut[idx], child_cut[idx])
        for idx in range(2)
    ]
    if "actions" in doc and doc["actions"] is not None:
        raw_actions = doc["actions"]
        if not isinstance(raw_actions, list) or len(raw_actions) != 2:
            raise ValueError("tree2 lazy pregate actions must be a 2x66 list of ints in {0, 1, 2}")
        for idx, row in enumerate(raw_actions):
            if (
                not isinstance(row, list)
                or len(row) != TREE2_LAZY_PREGATE_SLOTS
                or any(type(v) is not int or v not in (0, 1, 2) for v in row)
            ):
                raise ValueError(f"tree2 lazy pregate actions[{idx}] must contain 66 ints in {{0, 1, 2}}")
            if row != expected_actions[idx]:
                raise ValueError(f"tree2 lazy pregate actions[{idx}] disagrees with survival table and thresholds")

    greedy_fixed = doc.get("greedy_fixed_budget", DEFAULT_TREE2_GREEDY_FIXED_BUDGET)
    if isinstance(greedy_fixed, bool) or not isinstance(greedy_fixed, int) or not (1 <= greedy_fixed <= 4):
        raise ValueError(f"greedy_fixed_budget must be int in [1, 4], got {greedy_fixed!r}")
    greedy_dyn_opt_in = doc.get("greedy_dynamic_opt_in", False)
    if not isinstance(greedy_dyn_opt_in, bool):
        raise ValueError(f"greedy_dynamic_opt_in must be bool, got {type(greedy_dyn_opt_in).__name__}")

    out: dict[str, Any] = {
        "schema_version": CPLM_TREE2_LAZY_PREGATE_SCHEMA,
        "slots": TREE2_LAZY_PREGATE_SLOTS,
        "modes": list(TREE2_LAZY_PREGATE_MODES),
        "param_bytes": TREE2_LAZY_PREGATE_PARAM_BYTES,
        "payload_b64": payload_b64,
        "payload_sha256": actual_sha,
        "actions": expected_actions,
        "price_profile": price_profile,
        "root_us": root_us,
        "preview_us": preview_us,
        "pseudo_count": pseudo_count,
        "gain_us": gain_us,
        "root_cut": root_cut,
        "child_cut": child_cut,
        "greedy_fixed_budget": greedy_fixed,
        "greedy_dynamic_opt_in": greedy_dyn_opt_in,
    }
    if "target_schema" in doc and doc["target_schema"] is not None:
        ts = doc["target_schema"]
        if not isinstance(ts, str) or not ts.strip():
            raise ValueError(f"tree2 lazy pregate target_schema must be non-empty str, got {ts!r}")
        out["target_schema"] = ts
    return out


def fit_tree2_lazy_pregate(
    bucket_labels: Sequence[int] | np.ndarray,
    greedy_hits: np.ndarray,
    stochastic_hits: np.ndarray,
    *,
    price_profile: Sequence[float] = DEFAULT_TREE2_BUDGET_PRICE_Q4_Q8_STOCHASTIC,
    root_us: float = 0.0,
    preview_us: float = 0.0,
    pseudo_count: float = DEFAULT_TREE2_LAZY_PSEUDO_COUNT,
    greedy_fixed_budget: int = DEFAULT_TREE2_GREEDY_FIXED_BUDGET,
    greedy_dynamic_opt_in: bool = False,
    target_schema: str | None = CONTEXTUAL_RICHGATE_10F_NOC3_SCHEMA,
) -> dict[str, Any]:
    """Fit Wave-25 lane04 Two-Stage Lazy TREE2 pre-gate (66 x 2 float32 per temperature = 1,056 B)."""
    labels = np.asarray(bucket_labels, dtype=np.int64)
    if labels.ndim != 1 or labels.size < 1:
        raise ValueError(f"bucket_labels must be non-empty 1-D, got shape {labels.shape}")
    if int(labels.min()) < 0 or int(labels.max()) >= TREE2_LAZY_PREGATE_SLOTS:
        raise ValueError(f"bucket_labels must lie in [0, {TREE2_LAZY_PREGATE_SLOTS - 1}]")
    n = int(labels.size)
    prices = _validate_price_profile(price_profile, label="price_profile")
    root_v = _require_strict_finite_float(root_us, label="root_us")
    prev_v = _require_strict_finite_float(preview_us, label="preview_us")
    pseudo_v = _require_strict_finite_float(pseudo_count, label="pseudo_count")
    if root_v < 0.0 or prev_v < 0.0 or pseudo_v < 0.0:
        raise ValueError("root_us, preview_us, and pseudo_count must be >= 0.0")
    counts = np.bincount(labels, minlength=TREE2_LAZY_PREGATE_SLOTS).astype(np.float64)

    est_all = np.empty((2, TREE2_LAZY_PREGATE_SLOTS, 2), dtype="<f4")
    gain_us: list[float] = []
    root_cut: list[float] = []
    child_cut: list[float] = []
    actions: list[list[int]] = []

    for mode_idx, raw_hits in enumerate((greedy_hits, stochastic_hits)):
        arr = np.asarray(raw_hits, dtype=np.float64)
        if arr.shape != (n, 2) or not bool(np.all(np.isfinite(arr))):
            raise ValueError(f"hits[{mode_idx}] must be finite shape ({n}, 2), got {arr.shape}")
        if bool(np.any(arr < 0.0)) or bool(np.any(arr > 1.0)) or bool(np.any(arr[:, 1] > arr[:, 0] + 1e-12)):
            raise ValueError(f"hits[{mode_idx}] must satisfy 0 <= joint <= primary <= 1")
        prior = arr.mean(axis=0)
        est = np.empty((TREE2_LAZY_PREGATE_SLOTS, 2), dtype=np.float64)
        for b in range(TREE2_LAZY_PREGATE_SLOTS):
            mask = labels == b
            num = arr[mask].sum(axis=0) + pseudo_v * prior
            den = counts[b] + pseudo_v
            est[b] = num / den if den > 0.0 else prior
        est = np.clip(est, 0.0, 1.0)
        est[:, 1] = np.minimum(est[:, 1], est[:, 0])
        est_f32 = est.astype("<f4")
        est_f32[:, 1] = np.minimum(est_f32[:, 1], est_f32[:, 0])
        est_all[mode_idx] = est_f32

        est_d = est_f32.astype(np.float64)
        gain = prices[0]
        for _ in range(16):
            cut = (prices[1] - prices[0] + root_v) / gain
            p_obs = est_d[labels, 0]
            use = p_obs > cut
            gain = (prices[0] + (prices[1] - prices[0] + root_v) * float(use.mean())) / (
                1.0 + float((use * p_obs).mean())
            )
        r_cut = (prices[1] - prices[0] + root_v) / gain
        c_cut = (prices[3] - prices[1] + prev_v) / gain
        gain_us.append(float(gain))
        root_cut.append(float(r_cut))
        child_cut.append(float(c_cut))
        actions.append(_compute_lazy_pregate_actions_row(est_f32, r_cut, c_cut))

    blob = est_all.tobytes()
    if len(blob) != TREE2_LAZY_PREGATE_PARAM_BYTES:
        raise ValueError(f"Expected {TREE2_LAZY_PREGATE_PARAM_BYTES} B payload, got {len(blob)} B")
    doc: dict[str, Any] = {
        "schema_version": CPLM_TREE2_LAZY_PREGATE_SCHEMA,
        "slots": TREE2_LAZY_PREGATE_SLOTS,
        "modes": list(TREE2_LAZY_PREGATE_MODES),
        "param_bytes": TREE2_LAZY_PREGATE_PARAM_BYTES,
        "payload_b64": base64.b64encode(blob).decode("ascii"),
        "payload_sha256": hashlib.sha256(blob).hexdigest(),
        "actions": actions,
        "price_profile": prices,
        "root_us": root_v,
        "preview_us": prev_v,
        "pseudo_count": pseudo_v,
        "gain_us": gain_us,
        "root_cut": root_cut,
        "child_cut": child_cut,
        "greedy_fixed_budget": int(greedy_fixed_budget),
        "greedy_dynamic_opt_in": bool(greedy_dynamic_opt_in),
    }
    if target_schema is not None:
        doc["target_schema"] = target_schema
    return validate_tree2_lazy_pregate_receipt(doc)


class Tree2LazyPregateLookup:
    """Specialized O(1) cached byte-action lookup for Wave-25 lane04 Two-Stage Lazy TREE2 drafting."""

    __slots__ = (
        "actions",
        "_primary",
        "_joint",
        "_unigram_bins",
        "_bigram_bins",
        "root_cut",
        "child_cut",
        "gain_us",
        "mode",
        "fixed_fast_path",
        "_fixed_action",
    )

    def __init__(
        self,
        *,
        actions: bytes,
        primary: tuple[float, ...],
        joint: tuple[float, ...],
        unigram_bins: Sequence[int],
        bigram_bins: Mapping[int, int],
        root_cut: float,
        child_cut: float,
        gain_us: float,
        mode: str,
        fixed_fast_path: bool,
        fixed_action: int,
    ) -> None:
        self.actions = actions
        self._primary = primary
        self._joint = joint
        self._unigram_bins = unigram_bins
        self._bigram_bins = bigram_bins
        self.root_cut = float(root_cut)
        self.child_cut = float(child_cut)
        self.gain_us = float(gain_us)
        self.mode = mode
        self.fixed_fast_path = bool(fixed_fast_path)
        self._fixed_action = int(fixed_action)

    def __call__(self, history: Sequence[int], signal: Any = None) -> int:
        if self.fixed_fast_path:
            return self._fixed_action
        idx = tree2_lazy_pregate_bucket(history, self._unigram_bins, self._bigram_bins)
        if signal is None or not getattr(signal, "hit", False):
            return self.actions[idx]
        p = self._primary[idx]
        j = self._joint[idx]
        top_raw = float(getattr(signal, "top", 0.0))
        top_val = max(0.0, top_raw) if math.isfinite(top_raw) else 0.0
        boost = (0.25 if getattr(signal, "matched", False) else 0.05) * top_val
        if p + boost * (1.0 - p) > self.root_cut:
            return (
                TREE2_LAZY_ACTION_FULL_PREVIEW_B4
                if j > self.child_cut
                else TREE2_LAZY_ACTION_ROOT_ONLY_B2
            )
        return TREE2_LAZY_ACTION_ABSTAIN_B1


def compile_tree2_lazy_pregate_lookup(
    pregate_doc: Mapping[str, Any],
    unigram_bins: Sequence[int],
    bigram_bins: Mapping[int, int],
    *,
    temperature: float = 0.0,
    allow_dynamic_greedy: bool | None = None,
) -> Tree2LazyPregateLookup:
    """Compile a validated ``cplm_tree2_lazy_pregate_v1`` receipt into an O(1) cached byte-action lookup.

    Keeps the fixed ``B=2`` greedy fast-path option when ``temperature == 0.0`` unless
    ``allow_dynamic_greedy=True`` (or the receipt sets ``greedy_dynamic_opt_in=True``).
    """
    validated = validate_tree2_lazy_pregate_receipt(pregate_doc)
    temp = float(temperature)
    if isinstance(temperature, bool) or not math.isfinite(temp) or temp < 0.0:
        raise ValueError(f"temperature must be finite and >= 0, got {temperature!r}")
    mode_idx = 1 if temp > 0.0 else 0
    blob = base64.b64decode(validated["payload_b64"].encode("ascii"), validate=True)
    est = np.frombuffer(blob, dtype="<f4").reshape(2, TREE2_LAZY_PREGATE_SLOTS, 2)[mode_idx]
    use_dynamic = (temp > 0.0) or (
        validated["greedy_dynamic_opt_in"] if allow_dynamic_greedy is None else bool(allow_dynamic_greedy)
    )
    fixed_budget = int(validated["greedy_fixed_budget"])
    fixed_action = (
        TREE2_LAZY_ACTION_ABSTAIN_B1
        if fixed_budget <= 1
        else (TREE2_LAZY_ACTION_ROOT_ONLY_B2 if fixed_budget == 2 else TREE2_LAZY_ACTION_FULL_PREVIEW_B4)
    )
    return Tree2LazyPregateLookup(
        actions=bytes(validated["actions"][mode_idx]),
        primary=tuple(float(v) for v in est[:, 0]),
        joint=tuple(float(v) for v in est[:, 1]),
        unigram_bins=unigram_bins,
        bigram_bins=bigram_bins,
        root_cut=validated["root_cut"][mode_idx],
        child_cut=validated["child_cut"][mode_idx],
        gain_us=validated["gain_us"][mode_idx],
        mode="dynamic_stochastic" if temp > 0.0 else ("dynamic_greedy_opt_in" if use_dynamic else f"fixed_greedy_b{fixed_budget}"),
        fixed_fast_path=not use_dynamic,
        fixed_action=fixed_action,
    )


def is_multifile_repo_pack(
    token_ids: Sequence[int] | np.ndarray,
    *,
    file_sep_id: int = DECL_RING_FILE_SEP_ID,
) -> bool:
    """Return True iff ``token_ids`` contains at least one ``<|file_sep|>`` separator with tokens on both sides."""
    if isinstance(token_ids, np.ndarray):
        if token_ids.ndim != 1 or token_ids.size < 3:
            return False
        sep_positions = np.flatnonzero(token_ids[1:-1] == int(file_sep_id))
        return bool(sep_positions.size > 0)
    n = len(token_ids)
    if n < 3:
        return False
    target = int(file_sep_id)
    return any(int(token_ids[i]) == target for i in range(1, n - 1))


def recommend_richgate_mode_for_stream(
    token_ids: Sequence[int] | np.ndarray,
    *,
    file_sep_id: int = DECL_RING_FILE_SEP_ID,
) -> dict[str, Any]:
    """Recommend ``L6a_noC3`` + ``D2_routed`` by default, or ``L7_decl_12f`` carry on verified multi-file repo packs."""
    multifile = is_multifile_repo_pack(token_ids, file_sep_id=file_sep_id)
    if multifile:
        return {
            "richgate_mode": "L7_decl_12f",
            "declaration_carry": "carry_repo_pack",
            "draft_mode": "D2_routed",
            "is_multifile_repo_pack": True,
            "file_sep_id": int(file_sep_id),
        }
    return {
        "richgate_mode": "L6a_noC3",
        "declaration_carry": "disabled",
        "draft_mode": "D2_routed",
        "is_multifile_repo_pack": False,
        "file_sep_id": int(file_sep_id),
    }


def eval_repopack_decl_carry(
    files: Sequence[tuple[str, str]],
    tokenize_fn: Any,
    *,
    ring_pieces: Sequence[str],
    mode: str = "carry_repo_pack",
    capacity: int = 8192,
    file_sep_id: int = DECL_RING_FILE_SEP_ID,
) -> dict[str, Any]:
    """Pack repository files via ``orrery.repo_topopack.order_repo_files`` and trace ``DeclarationSymbolRing``.

    Supports ``mode`` in ``("carry_repo_pack", "reset_at_file", "cold")``.
    """
    if mode not in ("carry_repo_pack", "reset_at_file", "cold"):
        raise ValueError(f"Unsupported repo-pack declaration mode {mode!r}")
    from orrery.repo_topopack import order_repo_files

    windows = order_repo_files(files, capacity=capacity)
    if not windows:
        return {
            "mode": mode,
            "windows": 0,
            "files": 0,
            "tokens_with_sep": 0,
            "decl_hits": 0,
            "prior_file_hits": 0,
            "recommended": recommend_richgate_mode_for_stream([]),
        }
    total_files = 0
    total_tokens_with_sep = 0
    decl_hits = 0
    prior_hits = 0
    consumer_hits = 0
    file_order: list[str] = []
    recommended: dict[str, Any] = recommend_richgate_mode_for_stream([], file_sep_id=file_sep_id)
    for ordered_files in windows:
        packed_ids: list[int] = []
        file_spans: list[tuple[str, int, int]] = []
        for f_idx, (rel_path, text) in enumerate(ordered_files):
            if f_idx > 0:
                packed_ids.append(int(file_sep_id))
            f_toks = [int(t) for t in tokenize_fn(text)]
            start = len(packed_ids)
            packed_ids.extend(f_toks)
            file_spans.append((rel_path, start, len(packed_ids)))

        ring = DeclarationSymbolRing(ring_pieces, file_sep_id=int(file_sep_id))
        for f_idx, (_rel_path, start, end) in enumerate(file_spans):
            if mode in ("reset_at_file", "cold"):
                ring = DeclarationSymbolRing(ring_pieces, file_sep_id=int(file_sep_id))
            elif f_idx > 0:
                ring.consume(int(file_sep_id))
            for pos in range(start, end):
                if mode == "cold":
                    ring = DeclarationSymbolRing(ring_pieces, file_sep_id=int(file_sep_id))
                sig = ring.query()
                if sig.hit:
                    decl_hits += 1
                    if sig.prior:
                        prior_hits += 1
                    if f_idx > 0:
                        consumer_hits += 1
                ring.consume(packed_ids[pos])
        total_files += len(ordered_files)
        total_tokens_with_sep += len(packed_ids)
        file_order.extend(fp for fp, _, _ in file_spans)
        if not recommended.get("is_multifile_repo_pack"):
            win_rec = recommend_richgate_mode_for_stream(packed_ids, file_sep_id=file_sep_id)
            if win_rec.get("is_multifile_repo_pack"):
                recommended = win_rec
    return {
        "mode": mode,
        "windows": len(windows),
        "files": total_files,
        "tokens_with_sep": total_tokens_with_sep,
        "decl_hits": decl_hits,
        "prior_file_hits": prior_hits,
        "consumer_decl_hits": consumer_hits,
        "file_order": file_order,
        "recommended": recommended,
    }


def build_cplm_lex_activation_envelope(
    lex_receipt_sha256: str | None,
    richgate_fit_doc: Mapping[str, Any] | None = None,
    *,
    richgate_10f_noc3_doc: Mapping[str, Any] | None = None,
    richgate_12f_decl_doc: Mapping[str, Any] | None = None,
    tree2_draft_doc: Mapping[str, Any] | None = None,
    tree2_budget_doc: Mapping[str, Any] | None = None,
    tree2_lazy_pregate_doc: Mapping[str, Any] | None = None,
) -> str:
    """Build bounded compact JSON for ``orrery_cplm_lex_receipt_json`` metadata.

    Enforces <= 4096 B for richgate-only envelopes (and <= 8192 B when ``tree2_draft_doc`` is attached)
    and rejects conflicting active richgate versions.
    """
    norm_lex_sha: str | None = None
    if lex_receipt_sha256 is not None:
        if not isinstance(lex_receipt_sha256, str) or not _LOWER_SHA256_RE.fullmatch(lex_receipt_sha256):
            raise ValueError(f"lex_receipt_sha256 must be lowercase 64-hex SHA-256 or None, got {lex_receipt_sha256!r}")
        norm_lex_sha = lex_receipt_sha256

    gate_6f_doc: dict[str, Any] | None = None
    richgate_sha: str | None = None
    if richgate_fit_doc is not None:
        if not isinstance(richgate_fit_doc, Mapping):
            raise ValueError(f"richgate_fit_doc must be a mapping or None, got {type(richgate_fit_doc).__name__}")
        wrapped_keys = (
            "contextual_richgate_6f",
            "contextual_richgate_10f_noc3",
            "contextual_richgate_12f_decl",
        )
        non_null_wrapped = [k for k in wrapped_keys if richgate_fit_doc.get(k) is not None]
        if len(non_null_wrapped) > 1:
            raise ValueError(
                f"Conflicting active richgate schemas in wrapped receipt: {non_null_wrapped}"
            )
        top_schema = richgate_fit_doc.get("schema_version")
        if top_schema is not None and non_null_wrapped:
            expected_top = {
                "contextual_richgate_6f": CONTEXTUAL_RICHGATE_6F_SCHEMA,
                "contextual_richgate_10f_noc3": CONTEXTUAL_RICHGATE_10F_NOC3_SCHEMA,
                "contextual_richgate_12f_decl": CONTEXTUAL_RICHGATE_12F_DECL_SCHEMA,
            }[non_null_wrapped[0]]
            if top_schema != expected_top:
                raise ValueError(
                    f"Conflicting active richgate schemas: schema_version={top_schema!r} vs {non_null_wrapped[0]!r}"
                )
        is_12f = (
            top_schema == CONTEXTUAL_RICHGATE_12F_DECL_SCHEMA
            or (top_schema is None and non_null_wrapped == ["contextual_richgate_12f_decl"])
        )
        is_10f = (
            top_schema == CONTEXTUAL_RICHGATE_10F_NOC3_SCHEMA
            or (top_schema is None and non_null_wrapped == ["contextual_richgate_10f_noc3"])
        )
        if is_12f:
            if richgate_12f_decl_doc is not None:
                raise ValueError("richgate_12f_decl_doc provided twice")
            richgate_12f_decl_doc = richgate_fit_doc
        elif is_10f:
            if richgate_10f_noc3_doc is not None:
                raise ValueError("richgate_10f_noc3_doc provided twice")
            richgate_10f_noc3_doc = richgate_fit_doc
        else:
            gate_6f_doc = validate_richgate_6f_receipt(richgate_fit_doc)
            canonical_6f = json.dumps(gate_6f_doc, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
            richgate_sha = hashlib.sha256(canonical_6f).hexdigest()

    active_versions = sum(
        x is not None for x in (gate_6f_doc, richgate_10f_noc3_doc, richgate_12f_decl_doc)
    )
    if active_versions > 1:
        raise ValueError("Conflicting active richgate schemas in activation envelope; provide at most one")

    envelope: dict[str, Any] = {
        "schema_version": CPLM_LEX_ACTIVATION_SCHEMA,
        "lex_receipt_sha256": norm_lex_sha,
        "contextual_richgate_6f": gate_6f_doc,
    }
    if richgate_sha is not None:
        envelope["richgate_sha256"] = richgate_sha
    if richgate_10f_noc3_doc is not None:
        gate_10f = validate_richgate_10f_noc3_receipt(richgate_10f_noc3_doc)
        canonical_10f = json.dumps(gate_10f, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
        envelope["contextual_richgate_10f_noc3"] = gate_10f
        envelope["richgate_10f_noc3_sha256"] = hashlib.sha256(canonical_10f).hexdigest()
    if richgate_12f_decl_doc is not None:
        gate_12f = validate_richgate_12f_decl_receipt(richgate_12f_decl_doc)
        canonical_12f = json.dumps(gate_12f, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
        envelope["contextual_richgate_12f_decl"] = gate_12f
        envelope["richgate_12f_decl_sha256"] = hashlib.sha256(canonical_12f).hexdigest()
    if tree2_draft_doc is not None:
        validated_t2 = validate_tree2_draft_gate_receipt(tree2_draft_doc)
        canonical_t2 = json.dumps(validated_t2, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
        envelope["tree2_draft_gate"] = validated_t2
        envelope["tree2_draft_sha256"] = hashlib.sha256(canonical_t2).hexdigest()
    if tree2_budget_doc is not None:
        validated_tb = validate_tree2_budget_controller_receipt(tree2_budget_doc)
        canonical_tb = json.dumps(validated_tb, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
        envelope["cplm_tree2_budget_controller"] = validated_tb
        envelope["tree2_budget_sha256"] = hashlib.sha256(canonical_tb).hexdigest()
    if tree2_lazy_pregate_doc is not None:
        validated_lp = validate_tree2_lazy_pregate_receipt(tree2_lazy_pregate_doc)
        canonical_lp = json.dumps(validated_lp, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
        envelope["tree2_lazy_pregate"] = validated_lp
        envelope["tree2_lazy_pregate_sha256"] = hashlib.sha256(canonical_lp).hexdigest()

    encoded = json.dumps(envelope, sort_keys=True, separators=(",", ":"), allow_nan=False)
    cap_bytes = (
        MAX_ACTIVATION_ENVELOPE_BYTES
        if (tree2_draft_doc is not None or tree2_budget_doc is not None or tree2_lazy_pregate_doc is not None)
        else MAX_RICHGATE_ENVELOPE_BYTES
    )
    if len(encoded.encode("utf-8")) > cap_bytes:
        raise ValueError(
            f"CPLM activation envelope ({len(encoded.encode('utf-8'))} B) exceeds {cap_bytes} B"
        )
    return encoded


def load_contextual_richgate_6f_from_receipt(receipt: Mapping[str, Any]) -> ContextualRichgate6F | None:
    """Return calibrated gate from a sidecar/receipt mapping, or ``None`` to preserve legacy ``<= 0.70`` gating."""
    if not isinstance(receipt, Mapping):
        raise ValueError(f"Receipt must be a mapping, got {type(receipt).__name__}")
    raw = receipt.get("contextual_richgate_6f")
    if raw is None:
        return None
    if not isinstance(raw, Mapping):
        raise ValueError(f"contextual_richgate_6f entry must be a mapping or null, got {type(raw).__name__}")
    return ContextualRichgate6F.from_receipt_dict(raw)


def _coerce_1d_finite(arr: np.ndarray | Sequence[float] | None, *, n: int, default_value: float, label: str) -> np.ndarray:
    if arr is None:
        return np.full(n, default_value, dtype=np.float64)
    out = np.asarray(arr, dtype=np.float64)
    if out.ndim != 1 or out.shape[0] != n:
        raise ValueError(f"{label} must have shape ({n},), got {out.shape}")
    if out.size > 0 and not bool(np.all(np.isfinite(out))):
        raise ValueError(f"{label} contains non-finite values")
    return out


def fit_contextual_richgate_10f_noc3(
    features: np.ndarray,
    *,
    base_p: np.ndarray,
    base_outside: np.ndarray,
    lex_p_y: np.ndarray,
    lex_active_mass: np.ndarray,
    base_novel: np.ndarray | None = None,
    morph_y: np.ndarray | None = None,
    morph_active: np.ndarray | None = None,
    token_bytes: np.ndarray | None = None,
    l2: float = DEFAULT_RICHGATE_L2,
    morph_weight: float = DEFAULT_MORPH_WEIGHT,
    max_iter: int = 200,
    grad_tol: float = 1e-8,
    intercept_only: bool = False,
) -> ContextualRichgate10FNoc3:
    """Fit Wave-21 lane05 ``noC3`` 10-column linear contextual richgate using pure-NumPy BFGS."""
    w_full, mu, sd, n_m, converged, iters, nll = _fit_logistic_richgate_impl(
        features,
        expected_cols=10,
        base_p=base_p,
        base_outside=base_outside,
        lex_p_y=lex_p_y,
        lex_active_mass=lex_active_mass,
        base_novel=base_novel,
        morph_y=morph_y,
        morph_active=morph_active,
        token_bytes=token_bytes,
        l2=l2,
        morph_weight=morph_weight,
        max_iter=max_iter,
        grad_tol=grad_tol,
        intercept_only=intercept_only,
    )
    return ContextualRichgate10FNoc3(
        weights=tuple(float(v) for v in w_full),
        feature_mean=tuple(float(v) for v in mu),
        feature_std=tuple(float(v) for v in sd),
        l2=float(l2),
        stem_mode="uniform",
        train_samples=int(n_m),
        converged=converged,
        iterations=iters,
        train_nll=float(nll),
    )


def eval_contextual_richgate_10f_noc3(gate: ContextualRichgate10FNoc3, features: np.ndarray) -> np.ndarray:
    """Evaluate calibrated 10-column ``noC3`` contextual logistic richgate in ``[0, 1]``."""
    x_raw = _validate_richgate_features_cols(features, expected_cols=10, label="features")
    if x_raw.shape[0] == 0:
        return np.empty(0, dtype=np.float64)
    z = _standardize_richgate_6f_features(x_raw, gate.feature_mean, gate.feature_std)
    w = np.asarray(gate.weights, dtype=np.float64)
    return _stable_sigmoid(z @ w)


def score_richgate_10f_noc3_context(
    gate: ContextualRichgate10FNoc3 | Mapping[str, Any],
    groups: Mapping[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    context: Sequence[int] | np.ndarray,
    target: int,
    *,
    base_novel_entropy: float,
    pointer_seen_mass: float,
    base_top1_prob: float,
    vocab_size: int = OCSR14_DEFAULT_VOCAB_SIZE,
    sep_token_id: int = OCSR14_DEFAULT_SEP_ID,
    scales: tuple[float, float, float] = (1.0, 1.0, 0.5),
) -> dict[str, Any]:
    """Live single-context ``10f_noc3`` continuous-mass scorer directly from OCSR14 lexical groups."""
    gate_obj = gate if isinstance(gate, ContextualRichgate10FNoc3) else ContextualRichgate10FNoc3.from_receipt_dict(gate)
    lex_res, log1p_bi_mass, log1p_skip_mass, bi_skip_agree = score_lex_with_mass_stats(
        groups,
        context,
        target,
        vocab_size=vocab_size,
        sep_token_id=sep_token_id,
        scales=scales,
    )
    feats_10f = build_richgate_10f_noc3_features(
        [float(base_novel_entropy)],
        [float(lex_res.confidence)],
        [1.0 if lex_res.has_bigram_hit else 0.0],
        [1.0 if lex_res.has_skip_hit else 0.0],
        [float(pointer_seen_mass)],
        [float(log1p_bi_mass)],
        [float(log1p_skip_mass)],
        [float(bi_skip_agree)],
        [float(base_top1_prob)],
    )
    prob = float(eval_contextual_richgate_10f_noc3(gate_obj, feats_10f)[0])
    return {
        "schema": "cplm_richgate_10f_noc3_context_score_v1",
        "gate_prob": prob,
        "features_10f": [float(v) for v in feats_10f[0]],
        "lex_probability": float(lex_res.probability),
        "lex_coverage": float(lex_res.coverage),
        "lex_confidence": float(lex_res.confidence),
        "has_bigram_hit": bool(lex_res.has_bigram_hit),
        "has_skip_hit": bool(lex_res.has_skip_hit),
        "log1p_bigram_mass": float(log1p_bi_mass),
        "log1p_skip_mass": float(log1p_skip_mass),
        "bigram_skip_agreement": float(bi_skip_agree),
    }


def fit_contextual_richgate_12f_decl(
    features: np.ndarray,
    *,
    base_p: np.ndarray,
    base_outside: np.ndarray,
    lex_p_y: np.ndarray,
    lex_active_mass: np.ndarray,
    decl_p_y: np.ndarray,
    l6_gate: ContextualRichgate10FNoc3 | None = None,
    base_novel: np.ndarray | None = None,
    morph_y: np.ndarray | None = None,
    morph_active: np.ndarray | None = None,
    token_bytes: np.ndarray | None = None,
    l2: float = DECL_RESIDUAL_L2,
    prior_backoff: float = DECL_RESIDUAL_PRIOR_BACKOFF,
    prior_cue: float = DECL_RESIDUAL_PRIOR_CUE,
    morph_weight: float = DEFAULT_MORPH_WEIGHT,
    max_iter: int = 160,
    grad_tol: float = 1e-8,
) -> ContextualRichgate12FDecl:
    """Fit opt-in Wave-23 lane04 ``L7_decl_12f`` residual gate with regularized BFGS."""
    l2_val = _require_strict_finite_float(l2, label="l2")
    if l2_val < 0.0:
        raise ValueError(f"l2 must be >= 0.0, got {l2_val!r}")
    p_back = _require_strict_finite_float(prior_backoff, label="prior_backoff")
    p_cue = _require_strict_finite_float(prior_cue, label="prior_cue")
    if not (0.0 < p_back < 1.0) or not (0.0 < p_cue < 1.0):
        raise ValueError("prior_backoff and prior_cue must lie strictly in (0, 1)")
    mw_val = _require_strict_finite_float(morph_weight, label="morph_weight")
    if not (0.0 <= mw_val < 1.0):
        raise ValueError(f"morph_weight must lie in [0.0, 1.0), got {mw_val!r}")
    if isinstance(max_iter, bool) or int(max_iter) < 1:
        raise ValueError(f"max_iter must be >= 1, got {max_iter!r}")
    tol_val = _require_strict_finite_float(grad_tol, label="grad_tol")
    if tol_val <= 0.0:
        raise ValueError(f"grad_tol must be > 0.0, got {tol_val!r}")

    x12 = _validate_richgate_features_cols(features, expected_cols=12, label="features")
    n = x12.shape[0]
    if n == 0:
        raise ValueError("Cannot fit contextual_richgate_12f_decl on 0 samples")
    x10 = x12[:, :10]
    p = _coerce_1d_finite(base_p, n=n, default_value=0.0, label="base_p")
    outside = _coerce_1d_finite(base_outside, n=n, default_value=0.0, label="base_outside")
    p_y = _coerce_1d_finite(lex_p_y, n=n, default_value=0.0, label="lex_p_y")
    active = _coerce_1d_finite(lex_active_mass, n=n, default_value=0.0, label="lex_active_mass")
    decl = _coerce_1d_finite(decl_p_y, n=n, default_value=0.0, label="decl_p_y")
    novel = _coerce_1d_finite(base_novel, n=n, default_value=1.0, label="base_novel")
    m_y = _coerce_1d_finite(morph_y, n=n, default_value=0.0, label="morph_y")
    m_active = _coerce_1d_finite(morph_active, n=n, default_value=0.0, label="morph_active")
    sizes = _coerce_1d_finite(token_bytes, n=n, default_value=1.0, label="token_bytes")

    if l6_gate is None:
        l6_gate = fit_contextual_richgate_10f_noc3(
            x10,
            base_p=p,
            base_outside=outside,
            lex_p_y=p_y,
            lex_active_mass=active,
            base_novel=novel,
            morph_y=m_y,
            morph_active=m_active,
            token_bytes=sizes,
            l2=l2_val,
            morph_weight=mw_val,
        )
    w6_q = np.asarray(l6_gate.weights, dtype="<f4").astype(np.float64)
    mu_q = np.asarray(l6_gate.feature_mean, dtype="<f4").astype(np.float64)
    sd_q = np.asarray(l6_gate.feature_std, dtype="<f4").astype(np.float64)
    z10 = _standardize_richgate_6f_features(x10, mu_q, sd_q)
    a6 = _stable_sigmoid(z10 @ w6_q)
    mt = mw_val * m_active
    p_lex = p * (1.0 - a6 * active) + outside * a6 * p_y
    p_morph = p_lex * (1.0 - mt) + outside * mt * m_y
    p6f = np.where(novel > 0.5, p_morph, p)

    z12 = np.column_stack((z10, x12[:, 10:12]))
    mask = (sizes > 0.0) & (x12[:, 11] > 0.0)
    if not bool(mask.any()):
        raise ValueError("No active declaration-ring rows available to fit contextual_richgate_12f_decl")
    xm = np.ascontiguousarray(z12[mask], dtype=np.float64)
    bm = np.maximum(p6f[mask], 1e-15)
    dm = decl[mask]
    n_m = xm.shape[0]

    prior = np.zeros(12, dtype=np.float64)
    prior[0] = math.log(p_back / (1.0 - p_back))
    prior[10] = math.log(p_cue / (1.0 - p_cue)) - prior[0]

    def _loss_and_grad(b_vec: np.ndarray) -> tuple[float, np.ndarray]:
        a = _stable_sigmoid(xm @ b_vec)
        pm = np.maximum(bm * (1.0 - a) + a * dm, 1e-15)
        diff = b_vec - prior
        grad = xm.T @ ((bm - dm) * a * (1.0 - a) / pm) / n_m + l2_val * diff
        loss = float(-np.mean(np.log(pm)) + 0.5 * l2_val * float(diff @ diff))
        return loss, grad

    b = prior.copy()
    h_inv = np.eye(12, dtype=np.float64)
    eye_12 = np.eye(12, dtype=np.float64)
    f, g = _loss_and_grad(b)
    converged = False
    iters = 0
    for it in range(int(max_iter)):
        if float(np.linalg.norm(g, ord=np.inf)) < tol_val:
            converged = True
            iters = it
            break
        iters = it + 1
        step = -(h_inv @ g)
        slope = float(g @ step)
        if not math.isfinite(slope) or slope >= 0.0:
            h_inv = eye_12.copy()
            step = -g
            slope = float(g @ step)
        accepted = False
        scale = 1.0
        b_new = b
        f_new = f
        g_new = g
        while scale > 1e-12:
            cand = b + scale * step
            if bool(np.all(np.isfinite(cand))):
                fc, gc = _loss_and_grad(cand)
                if math.isfinite(fc) and bool(np.all(np.isfinite(gc))) and fc <= f + 1e-4 * scale * slope:
                    b_new, f_new, g_new = cand, fc, gc
                    step = scale * step
                    accepted = True
                    break
            scale *= 0.5
        if not accepted:
            converged = float(np.linalg.norm(g, ord=np.inf)) < max(tol_val * 100.0, 1e-6)
            break
        y = g_new - g
        curvature = float(step @ y)
        if math.isfinite(curvature) and curvature > 1e-18:
            m = eye_12 - np.outer(step, y) / curvature
            h_inv = m @ h_inv @ m.T + np.outer(step, step) / curvature
        b, f, g = b_new, f_new, g_new
    else:
        converged = float(np.linalg.norm(g, ord=np.inf)) < tol_val

    if not math.isfinite(f) or not bool(np.all(np.isfinite(b))):
        raise ValueError("contextual_richgate_12f_decl optimizer produced non-finite parameters")
    return ContextualRichgate12FDecl(
        l6_weights=tuple(float(v) for v in w6_q),
        feature_mean=tuple(float(v) for v in mu_q),
        feature_std=tuple(float(v) for v in sd_q),
        residual_weights=tuple(float(v) for v in b),
        l2=l2_val,
        prior_backoff=p_back,
        prior_cue=p_cue,
        stem_mode="uniform",
        train_samples=int(n_m),
        converged=converged,
        iterations=iters,
        train_nll=float(f),
    )


def eval_contextual_richgate_12f_decl(gate: ContextualRichgate12FDecl, features: np.ndarray) -> np.ndarray:
    """Evaluate residual mix weight ``alpha`` in ``[0, 1]`` (forced to ``0.0`` on declaration abstention)."""
    x12 = _validate_richgate_features_cols(features, expected_cols=12, label="features")
    if x12.shape[0] == 0:
        return np.empty(0, dtype=np.float64)
    z10 = _standardize_richgate_6f_features(x12[:, :10], gate.feature_mean, gate.feature_std)
    z12 = np.column_stack((z10, x12[:, 10:12]))
    b = np.asarray(gate.residual_weights, dtype=np.float64)
    alpha = _stable_sigmoid(z12 @ b)
    return np.where(x12[:, 11] > 0.0, alpha, 0.0)


def blend_with_contextual_richgate_12f_decl(
    p6f: np.ndarray,
    decl_p_y: np.ndarray,
    *,
    gate: ContextualRichgate12FDecl,
    features: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Blend ``P6f`` with declaration ring vote ``S``: ``P7 = (1 - a) * P6f + a * S`` (``a = 0`` on abstention)."""
    base = np.asarray(p6f, dtype=np.float64)
    if base.ndim != 1:
        raise ValueError(f"p6f must be 1-D, got shape {base.shape}")
    n = base.shape[0]
    if n == 0:
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)
    decl = _coerce_1d_finite(decl_p_y, n=n, default_value=0.0, label="decl_p_y")
    alpha = eval_contextual_richgate_12f_decl(gate, features)
    if alpha.shape[0] != n:
        raise ValueError(f"features row count {alpha.shape[0]} != len(p6f) {n}")
    p7 = (1.0 - alpha) * base + alpha * decl
    if not bool(np.all(np.isfinite(p7))) or bool(np.any(p7 < 0.0)) or bool(np.any(p7 > 1.0)):
        raise ValueError("Invalid fused probability from blend_with_contextual_richgate_12f_decl")
    return p7, alpha


def _fit_logistic_richgate_impl(
    features: np.ndarray,
    *,
    expected_cols: int,
    base_p: np.ndarray,
    base_outside: np.ndarray,
    lex_p_y: np.ndarray,
    lex_active_mass: np.ndarray,
    base_novel: np.ndarray | None = None,
    morph_y: np.ndarray | None = None,
    morph_active: np.ndarray | None = None,
    token_bytes: np.ndarray | None = None,
    l2: float = DEFAULT_RICHGATE_L2,
    morph_weight: float = DEFAULT_MORPH_WEIGHT,
    max_iter: int = 120,
    grad_tol: float = 1e-8,
    intercept_only: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int, bool, int, float]:
    l2_val = _require_strict_finite_float(l2, label="l2")
    if l2_val < 0.0:
        raise ValueError(f"l2 must be >= 0.0, got {l2_val!r}")
    mw_val = _require_strict_finite_float(morph_weight, label="morph_weight")
    if not (0.0 <= mw_val < 1.0):
        raise ValueError(f"morph_weight must lie in [0.0, 1.0), got {mw_val!r}")
    if isinstance(max_iter, bool) or int(max_iter) < 1:
        raise ValueError(f"max_iter must be >= 1, got {max_iter!r}")
    tol_val = _require_strict_finite_float(grad_tol, label="grad_tol")
    if tol_val <= 0.0:
        raise ValueError(f"grad_tol must be > 0.0, got {tol_val!r}")

    x_raw = _validate_richgate_features_cols(features, expected_cols=expected_cols, label="features")
    n = x_raw.shape[0]
    if n == 0:
        raise ValueError("Cannot fit contextual richgate on 0 samples")

    p = _coerce_1d_finite(base_p, n=n, default_value=0.0, label="base_p")
    outside = _coerce_1d_finite(base_outside, n=n, default_value=0.0, label="base_outside")
    p_y = _coerce_1d_finite(lex_p_y, n=n, default_value=0.0, label="lex_p_y")
    active = _coerce_1d_finite(lex_active_mass, n=n, default_value=0.0, label="lex_active_mass")
    novel = _coerce_1d_finite(base_novel, n=n, default_value=1.0, label="base_novel")
    m_y = _coerce_1d_finite(morph_y, n=n, default_value=0.0, label="morph_y")
    m_active = _coerce_1d_finite(morph_active, n=n, default_value=0.0, label="morph_active")
    sizes = _coerce_1d_finite(token_bytes, n=n, default_value=1.0, label="token_bytes")

    mu = x_raw[:, 1:].mean(axis=0)
    sd = np.maximum(x_raw[:, 1:].std(axis=0), DEFAULT_RICHGATE_STD_FLOOR)
    z_all = _standardize_richgate_6f_features(x_raw, mu, sd)

    mask = (novel > 0.5) & (sizes > 0.0) & (active > 0.0)
    if not bool(mask.any()):
        raise ValueError("No active novel rows available to fit contextual richgate")

    zm_full = np.ascontiguousarray(z_all[mask], dtype=np.float64)
    zm = zm_full[:, :1] if intercept_only else zm_full
    pm = p[mask]
    om = outside[mask]
    pym = p_y[mask]
    act = active[mask]
    mt = mw_val * m_active[mask]
    myt = m_y[mask]
    n_m, d = zm.shape
    c0 = pm * (1.0 - mt) + om * mt * myt
    c1 = (om * pym - pm * act) * (1.0 - mt)

    def _loss_and_grad(w_vec: np.ndarray) -> tuple[float, np.ndarray]:
        a = _stable_sigmoid(zm @ w_vec)
        raw_p = c0 + a * c1
        pmorph = np.maximum(raw_p, 1e-15)
        nll = float(-np.mean(np.log(pmorph)))
        active_grad = raw_p > 1e-15
        dz = np.zeros(n_m, dtype=np.float64)
        dz[active_grad] = (-c1[active_grad] / pmorph[active_grad]) * (
            a[active_grad] * (1.0 - a[active_grad])
        ) / n_m
        g = zm.T @ dz
        if not intercept_only and l2_val > 0.0:
            nll += 0.5 * l2_val * float(np.sum(w_vec[1:] ** 2))
            g[1:] += l2_val * w_vec[1:]
        return nll, g

    w = np.zeros(d, dtype=np.float64)
    h_inv = np.eye(d, dtype=np.float64)
    eye_d = np.eye(d, dtype=np.float64)
    f, g = _loss_and_grad(w)
    converged = False
    iters = 0
    for it in range(int(max_iter)):
        if float(np.linalg.norm(g, ord=np.inf)) < tol_val:
            converged = True
            iters = it
            break
        iters = it + 1
        direction = -(h_inv @ g)
        slope = float(g @ direction)
        if not math.isfinite(slope) or slope >= 0.0:
            h_inv = eye_d.copy()
            direction = -g
            slope = float(g @ direction)
        step = 1.0
        accepted = False
        w_new = w
        f_new = f
        g_new = g
        while step > 1e-10:
            cand = w + step * direction
            if bool(np.all(np.isfinite(cand))):
                fc, gc = _loss_and_grad(cand)
                if math.isfinite(fc) and bool(np.all(np.isfinite(gc))) and fc <= f + 1e-4 * step * slope:
                    w_new, f_new, g_new = cand, fc, gc
                    accepted = True
                    break
            step *= 0.5
        if not accepted:
            converged = float(np.linalg.norm(g, ord=np.inf)) < max(tol_val * 100.0, 1e-6)
            break
        s = w_new - w
        y = g_new - g
        sy = float(s @ y)
        s_norm = float(np.linalg.norm(s))
        y_norm = float(np.linalg.norm(y))
        if math.isfinite(sy) and sy > 1e-18 and sy > 1e-10 * s_norm * y_norm:
            rho = 1.0 / sy
            v_mat = eye_d - rho * np.outer(s, y)
            h_inv = v_mat @ h_inv @ v_mat.T + rho * np.outer(s, s)
        w, f, g = w_new, f_new, g_new
    else:
        converged = float(np.linalg.norm(g, ord=np.inf)) < tol_val

    if not math.isfinite(f) or not bool(np.all(np.isfinite(w))):
        raise ValueError("Contextual richgate optimizer produced non-finite parameters or loss")
    w_full = np.zeros(expected_cols, dtype=np.float64)
    w_full[:d] = w
    return w_full, mu, sd, int(n_m), converged, iters, float(f)


def fit_contextual_richgate_6f(
    features: np.ndarray,
    *,
    base_p: np.ndarray,
    base_outside: np.ndarray,
    lex_p_y: np.ndarray,
    lex_active_mass: np.ndarray,
    base_novel: np.ndarray | None = None,
    morph_y: np.ndarray | None = None,
    morph_active: np.ndarray | None = None,
    token_bytes: np.ndarray | None = None,
    l2: float = DEFAULT_RICHGATE_L2,
    morph_weight: float = DEFAULT_MORPH_WEIGHT,
    max_iter: int = 120,
    grad_tol: float = 1e-8,
    intercept_only: bool = False,
) -> ContextualRichgate6F:
    """Fit Wave-15G ``L4c`` 6-feature contextual logistic richgate using pure-NumPy BFGS.

    Applies feature standardization (clamping ``std >= 1e-6``) on columns ``1..5``,
    L2 regularization ``l2`` on non-intercept weights only (``0.0`` on intercept),
    Armijo backtracking line search, and strict finite/convergence verification.
    """
    w_full, mu, sd, n_m, converged, iters, f = _fit_logistic_richgate_impl(
        features,
        expected_cols=6,
        base_p=base_p,
        base_outside=base_outside,
        lex_p_y=lex_p_y,
        lex_active_mass=lex_active_mass,
        base_novel=base_novel,
        morph_y=morph_y,
        morph_active=morph_active,
        token_bytes=token_bytes,
        l2=l2,
        morph_weight=morph_weight,
        max_iter=max_iter,
        grad_tol=grad_tol,
        intercept_only=intercept_only,
    )
    return ContextualRichgate6F(
        weights=cast(tuple[float, float, float, float, float, float], tuple(float(v) for v in w_full)),
        feature_mean=cast(tuple[float, float, float, float, float], tuple(float(v) for v in mu)),
        feature_std=cast(tuple[float, float, float, float, float], tuple(float(v) for v in sd)),
        l2=float(l2),
        stem_mode="uniform",
        train_samples=int(n_m),
        converged=converged,
        iterations=iters,
        train_nll=float(f),
    )


def eval_contextual_richgate_6f(gate: ContextualRichgate6F, features: np.ndarray) -> np.ndarray:
    """Evaluate calibrated 6-feature contextual logistic richgate in ``[0, 1]``."""
    x_raw = _validate_richgate_6f_features(features, label="features")
    if x_raw.shape[0] == 0:
        return np.empty(0, dtype=np.float64)
    z = _standardize_richgate_6f_features(x_raw, gate.feature_mean, gate.feature_std)
    w = np.asarray(gate.weights, dtype=np.float64)
    return _stable_sigmoid(z @ w)


def blend_with_contextual_richgate_6f(
    base_p: np.ndarray,
    base_outside: np.ndarray,
    lex_p_y: np.ndarray,
    lex_active_mass: np.ndarray,
    *,
    gate: ContextualRichgate6F | None = None,
    features: np.ndarray | None = None,
    base_novel: np.ndarray | None = None,
    morph_y: np.ndarray | None = None,
    morph_active: np.ndarray | None = None,
    morph_weight: float = DEFAULT_MORPH_WEIGHT,
    legacy_strength: float = DEFAULT_LEGACY_LEX_GATE_CAP,
    lex_confidence: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Blend base/pointer, lexical, and uniform-stem probabilities via richgate or legacy scalar ``<= 0.70``.

    Returns ``(fused_probabilities, gate_weights)`` as float64 arrays of shape ``(N,)``.
    """
    mw_val = _require_strict_finite_float(morph_weight, label="morph_weight")
    if not (0.0 <= mw_val < 1.0):
        raise ValueError(f"morph_weight must lie in [0.0, 1.0), got {mw_val!r}")
    p = np.asarray(base_p, dtype=np.float64)
    if p.ndim != 1:
        raise ValueError(f"base_p must be 1-D, got shape {p.shape}")
    n = p.shape[0]
    if n == 0:
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)
    if not bool(np.all(np.isfinite(p))):
        raise ValueError("base_p contains non-finite values")
    outside = _coerce_1d_finite(base_outside, n=n, default_value=0.0, label="base_outside")
    p_y = _coerce_1d_finite(lex_p_y, n=n, default_value=0.0, label="lex_p_y")
    active = _coerce_1d_finite(lex_active_mass, n=n, default_value=0.0, label="lex_active_mass")
    novel = _coerce_1d_finite(base_novel, n=n, default_value=1.0, label="base_novel")
    m_y = _coerce_1d_finite(morph_y, n=n, default_value=0.0, label="morph_y")
    m_active = _coerce_1d_finite(morph_active, n=n, default_value=0.0, label="morph_active")

    if gate is not None:
        if features is None:
            raise ValueError("features is required when blending with a ContextualRichgate6F")
        a = eval_contextual_richgate_6f(gate, features)
        if a.shape[0] != n:
            raise ValueError(f"features row count {a.shape[0]} != len(base_p) {n}")
    else:
        ls = _require_strict_finite_float(legacy_strength, label="legacy_strength")
        if not (0.0 <= ls <= DEFAULT_LEGACY_LEX_GATE_CAP):
            raise ValueError(
                f"legacy_strength must lie in [0.0, {DEFAULT_LEGACY_LEX_GATE_CAP}], got {ls!r}"
            )
        conf = _coerce_1d_finite(lex_confidence, n=n, default_value=1.0, label="lex_confidence")
        a = ls * (0.5 + 0.5 * conf)

    m = mw_val * m_active
    p_lex = p * (1.0 - a * active) + outside * a * p_y
    p_morph = p_lex * (1.0 - m) + outside * m * m_y
    result = np.where(novel > 0.5, p_morph, p)
    if not bool(np.all(np.isfinite(result))) or bool(np.any(result <= 0.0)) or bool(np.any(result > 1.0)):
        raise ValueError("Invalid fused probability from blend_with_contextual_richgate_6f")
    return result, a


def evaluate_richgate_6f_metrics(
    gate: ContextualRichgate6F,
    features: np.ndarray,
    *,
    base_p: np.ndarray,
    base_outside: np.ndarray,
    lex_p_y: np.ndarray,
    lex_active_mass: np.ndarray,
    base_novel: np.ndarray | None = None,
    morph_y: np.ndarray | None = None,
    morph_active: np.ndarray | None = None,
    token_bytes: np.ndarray | None = None,
    lex_confidence: np.ndarray | None = None,
    legacy_strength: float = DEFAULT_LEGACY_LEX_GATE_CAP,
    morph_weight: float = DEFAULT_MORPH_WEIGHT,
) -> dict[str, Any]:
    """Evaluate contextual 6F richgate against the legacy fixed scalar ``<= 0.70`` gate."""
    p_ctx, a_ctx = blend_with_contextual_richgate_6f(
        base_p,
        base_outside,
        lex_p_y,
        lex_active_mass,
        gate=gate,
        features=features,
        base_novel=base_novel,
        morph_y=morph_y,
        morph_active=morph_active,
        morph_weight=morph_weight,
    )
    p_leg, _ = blend_with_contextual_richgate_6f(
        base_p,
        base_outside,
        lex_p_y,
        lex_active_mass,
        gate=None,
        base_novel=base_novel,
        morph_y=morph_y,
        morph_active=morph_active,
        morph_weight=morph_weight,
        legacy_strength=legacy_strength,
        lex_confidence=lex_confidence,
    )
    n = p_ctx.shape[0]
    sizes = _coerce_1d_finite(token_bytes, n=n, default_value=1.0, label="token_bytes")
    novel = _coerce_1d_finite(base_novel, n=n, default_value=1.0, label="base_novel")
    active = _coerce_1d_finite(lex_active_mass, n=n, default_value=0.0, label="lex_active_mass")
    keep = sizes > 0.0
    if not bool(keep.any()):
        raise ValueError("Zero-byte evaluation split")
    total_bytes = float(sizes[keep].sum())
    ctx_bpb = float(-np.log2(p_ctx[keep]).sum() / total_bytes)
    leg_bpb = float(-np.log2(p_leg[keep]).sum() / total_bytes)
    ctx_nll = float(-np.mean(np.log(p_ctx[keep])))
    leg_nll = float(-np.mean(np.log(p_leg[keep])))
    return {
        "n_tokens": int(keep.sum()),
        "n_novel_active": int(np.sum((novel > 0.5) & keep & (active > 0.0))),
        "total_bytes": total_bytes,
        "bpb": ctx_bpb,
        "legacy_bpb": leg_bpb,
        "delta_bpb_vs_legacy": ctx_bpb - leg_bpb,
        "nll_nats": ctx_nll,
        "legacy_nll_nats": leg_nll,
        "delta_nll_vs_legacy": ctx_nll - leg_nll,
        "legacy_strength": float(legacy_strength),
        "gate_mean": float(np.mean(a_ctx)),
        "gate_p10": float(np.percentile(a_ctx, 10)),
        "gate_p50": float(np.percentile(a_ctx, 50)),
        "gate_p90": float(np.percentile(a_ctx, 90)),
    }


def _validate_strict_zip_bytes(raw: bytes, zf: zipfile.ZipFile, *, label: str) -> None:
    """Enforce zero prepended bytes, empty archive comment, and EOCD ending exactly at EOF."""
    if len(raw) < 22:
        raise ValueError(f"{label} ZIP archive truncated ({len(raw)} bytes)")
    if zf.comment != b"":
        raise ValueError(f"{label} ZIP archive contains non-empty comment ({len(zf.comment)} bytes)")
    if raw[-22:-18] != b"PK\x05\x06":
        raise ValueError(f"{label} ZIP archive contains trailing bytes after EOCD or non-canonical EOCD")
    (comment_len,) = struct.unpack_from("<H", raw, len(raw) - 2)
    if comment_len != 0:
        raise ValueError(f"{label} ZIP archive EOCD declares non-zero comment length ({comment_len})")
    cd_size, cd_offset = struct.unpack_from("<II", raw, len(raw) - 10)
    if cd_offset + cd_size != len(raw) - 22 or int(zf.start_dir) != cd_offset:
        raise ValueError(f"{label} ZIP archive central directory layout is non-canonical")
    members = zf.infolist()
    if members:
        first_offset = min(int(info.header_offset) for info in members)
        if first_offset != 0 or raw[:4] != b"PK\x03\x04":
            raise ValueError(f"{label} ZIP archive contains prepended bytes before first local file header")
        # Enforce strict contiguous packing of local file headers + payloads (+ optional data descriptor)
        # from offset 0 through cd_offset so zero polyglot gap bytes can hide between entries or before CD.
        cursor = 0
        for info in sorted(members, key=lambda m: int(m.header_offset)):
            hdr_off = int(info.header_offset)
            if hdr_off != cursor:
                raise ValueError(
                    f"{label} ZIP archive contains {hdr_off - cursor} polyglot gap bytes before {info.filename!r}"
                )
            if hdr_off + 30 > cd_offset or raw[hdr_off : hdr_off + 4] != b"PK\x03\x04":
                raise ValueError(f"{label} ZIP archive has invalid local file header for {info.filename!r}")
            (
                lfh_sig,
                lfh_ver,
                lfh_flags,
                lfh_method,
                lfh_time,
                lfh_date,
                lfh_crc,
                lfh_csz,
                lfh_usz,
                fname_len,
                extra_len,
            ) = struct.unpack_from("<4s5H3I2H", raw, hdr_off)
            if lfh_sig != b"PK\x03\x04":
                raise ValueError(f"{label} ZIP archive has invalid local file header for {info.filename!r}")
            if lfh_ver != int(info.extract_version):
                raise ValueError(
                    f"{label} ZIP archive local/CD version_needed mismatch for {info.filename!r}: "
                    f"local={lfh_ver} cd={int(info.extract_version)}"
                )
            cd_dt = info.date_time
            cd_dos_time = (int(cd_dt[3]) << 11) | (int(cd_dt[4]) << 5) | (int(cd_dt[5]) // 2)
            cd_dos_date = ((int(cd_dt[0]) - 1980) << 9) | (int(cd_dt[1]) << 5) | int(cd_dt[2])
            if lfh_time != cd_dos_time or lfh_date != cd_dos_date:
                raise ValueError(
                    f"{label} ZIP archive local/CD DOS timestamp mismatch for {info.filename!r}: "
                    f"local=({lfh_time:#06x},{lfh_date:#06x}) cd=({cd_dos_time:#06x},{cd_dos_date:#06x})"
                )
            if lfh_flags != int(info.flag_bits):
                raise ValueError(
                    f"{label} ZIP archive local/CD flag_bits mismatch for {info.filename!r}: "
                    f"local={lfh_flags:#x} cd={int(info.flag_bits):#x}"
                )
            if lfh_method != int(info.compress_type):
                raise ValueError(
                    f"{label} ZIP archive local/CD method mismatch for {info.filename!r}: "
                    f"local={lfh_method} cd={int(info.compress_type)}"
                )
            data_off = hdr_off + 30 + fname_len + extra_len
            if data_off > cd_offset:
                raise ValueError(
                    f"{label} ZIP archive local header extra field for {info.filename!r} extends past central directory"
                )
            if (lfh_flags & 0x8) == 0:
                if lfh_crc != (int(info.CRC) & 0xFFFFFFFF):
                    raise ValueError(
                        f"{label} ZIP archive local/CD CRC mismatch for {info.filename!r}"
                    )
                if lfh_csz == 0xFFFFFFFF or lfh_usz == 0xFFFFFFFF:
                    # np.savez writes force_zip64=True LFH entries with 0xFFFFFFFF placeholders
                    # and real 64-bit (uncompressed_size, compressed_size) in extra tag 0x0001.
                    ex_pos = hdr_off + 30 + fname_len
                    ex_end = data_off
                    found_z64 = False
                    while ex_pos + 4 <= ex_end:
                        tag, sz = struct.unpack_from("<HH", raw, ex_pos)
                        ex_pos += 4
                        if ex_pos + sz > ex_end:
                            raise ValueError(f"{label} ZIP archive truncated extra field for {info.filename!r}")
                        if tag == 0x0001:
                            need = (8 if lfh_usz == 0xFFFFFFFF else 0) + (8 if lfh_csz == 0xFFFFFFFF else 0)
                            if sz < need:
                                raise ValueError(f"{label} ZIP archive truncated ZIP64 extra field for {info.filename!r}")
                            off = ex_pos
                            z_usz = struct.unpack_from("<Q", raw, off)[0] if lfh_usz == 0xFFFFFFFF else lfh_usz
                            if lfh_usz == 0xFFFFFFFF:
                                off += 8
                            z_csz = struct.unpack_from("<Q", raw, off)[0] if lfh_csz == 0xFFFFFFFF else lfh_csz
                            if z_usz != int(info.file_size) or z_csz != int(info.compress_size):
                                raise ValueError(
                                    f"{label} ZIP archive local ZIP64/CD size mismatch for {info.filename!r}"
                                )
                            found_z64 = True
                            break
                        ex_pos += sz
                    if not found_z64:
                        raise ValueError(f"{label} ZIP archive missing ZIP64 extra field for {info.filename!r}")
                elif lfh_csz != (int(info.compress_size) & 0xFFFFFFFF) or lfh_usz != (int(info.file_size) & 0xFFFFFFFF):
                    raise ValueError(
                        f"{label} ZIP archive local/CD metadata mismatch for {info.filename!r}"
                    )
            data_end = data_off + int(info.compress_size)
            if data_end > cd_offset:
                raise ValueError(f"{label} ZIP archive local entry {info.filename!r} extends past central directory")
            cursor = data_end
            if int(info.flag_bits) & 0x8:
                if cursor + 16 <= cd_offset and raw[cursor : cursor + 4] == b"PK\x07\x08":
                    dd_crc, dd_csz, dd_usz = struct.unpack_from("<III", raw, cursor + 4)
                    cursor += 16
                elif cursor + 12 <= cd_offset:
                    dd_crc, dd_csz, dd_usz = struct.unpack_from("<III", raw, cursor)
                    cursor += 12
                else:
                    raise ValueError(f"{label} ZIP archive truncated data descriptor for {info.filename!r}")
                if (
                    dd_crc != (int(info.CRC) & 0xFFFFFFFF)
                    or dd_csz != (int(info.compress_size) & 0xFFFFFFFF)
                    or dd_usz != (int(info.file_size) & 0xFFFFFFFF)
                ):
                    raise ValueError(f"{label} ZIP archive data descriptor mismatch for {info.filename!r}")
        if cursor != cd_offset:
            raise ValueError(
                f"{label} ZIP archive contains {cd_offset - cursor} polyglot gap bytes before central directory"
            )
    elif cd_offset != 0:
        raise ValueError(f"{label} empty ZIP archive contains prepended bytes before central directory")


def _read_npy_member_strict(member_bytes: bytes, *, member_name: str, key: str, label: str, allow_bool_keys: frozenset[str], projected_f64_bytes: int) -> tuple[np.ndarray, int]:
    """Read a single `.npy` v1/v2/v3 member (C or Fortran order) with zero trailing bytes allowed."""
    bio_m = io.BytesIO(member_bytes)
    ver = np.lib.format.read_magic(bio_m)
    if ver == (1, 0):
        shape, _fortran, dtype = np.lib.format.read_array_header_1_0(bio_m)
    elif ver == (2, 0):
        shape, _fortran, dtype = np.lib.format.read_array_header_2_0(bio_m)
    elif ver == (3, 0):
        raw_hlen = bio_m.read(4)
        if len(raw_hlen) != 4:
            raise ValueError(f"{label} member {member_name!r} truncated NPY v3.0 header length")
        (hdr_len,) = struct.unpack("<I", raw_hlen)
        if hdr_len == 0 or hdr_len > 65536:
            raise ValueError(
                f"{label} member {member_name!r} invalid NPY v3.0 header length {hdr_len}"
            )
        hdr_bytes = bio_m.read(hdr_len)
        if len(hdr_bytes) != hdr_len:
            raise ValueError(f"{label} member {member_name!r} truncated NPY v3.0 header")
        try:
            hdr_str = hdr_bytes.decode("utf-8")
            hdr_dict = ast.literal_eval(hdr_str)
        except (UnicodeDecodeError, SyntaxError, ValueError, TypeError, MemoryError, RecursionError) as exc:
            raise ValueError(
                f"{label} member {member_name!r} malformed NPY v3.0 header: {exc}"
            ) from exc
        if (
            not isinstance(hdr_dict, dict)
            or set(hdr_dict.keys()) != {"descr", "fortran_order", "shape"}
            or type(hdr_dict["fortran_order"]) is not bool
        ):
            raise ValueError(f"{label} member {member_name!r} invalid NPY v3.0 header dict")
        try:
            dtype = np.lib.format.descr_to_dtype(hdr_dict["descr"])
        except Exception as exc:
            raise ValueError(
                f"{label} member {member_name!r} invalid NPY v3.0 dtype descriptor: {exc}"
            ) from exc
        shape = hdr_dict["shape"]
    else:
        raise ValueError(f"{label} member {member_name!r} has unsupported .npy version {ver!r}")
    if not isinstance(shape, tuple) or not all(type(d) is int and d >= 0 for d in shape):
        raise ValueError(f"{label} member {member_name!r} has invalid shape {shape!r}")
    if dtype.kind == "b":
        if key not in allow_bool_keys:
            raise ValueError(f"{label} continuous column {key!r} must not have bool dtype")
    elif dtype.kind not in ("i", "u", "f"):
        raise ValueError(f"{label} array {key!r} has non-numeric dtype {dtype}")
    elem_count = math.prod(shape) if shape else 1
    proj_bytes = int(elem_count) * 8
    if projected_f64_bytes + proj_bytes > _MAX_RICHGATE_FEATURES_BYTES:
        raise ValueError(
            f"{label} projected float64 size ({projected_f64_bytes + proj_bytes} B) "
            f"exceeds cap ({_MAX_RICHGATE_FEATURES_BYTES} B)"
        )
    bio_m.seek(0)
    arr = np.lib.format.read_array(bio_m, allow_pickle=False)
    trailing_pos = bio_m.tell()
    if trailing_pos != len(member_bytes) or bio_m.read(1):
        raise ValueError(
            f"{label} member {member_name!r} contains {len(member_bytes) - trailing_pos} trailing bytes after NPY payload"
        )
    return np.asarray(arr, dtype=np.float64), projected_f64_bytes + proj_bytes


def _load_npz_strict_no_mmap(raw: bytes, *, label: str, allow_bool_keys: frozenset[str]) -> dict[str, np.ndarray]:
    """Load bounded `.npz` strictly enforcing ZIP/NPY zero-trailing-bytes canonicality and no pickle/mmap."""
    arrays: dict[str, np.ndarray] = {}
    seen_names: set[str] = set()
    total_read = 0
    projected_f64_bytes = 0
    try:
        with zipfile.ZipFile(io.BytesIO(raw), mode="r") as zf:
            _validate_strict_zip_bytes(raw, zf, label=label)
            members = zf.infolist()
            if len(members) > _MAX_RICHGATE_NPZ_MEMBERS:
                raise ValueError(f"{label} contains too many archive members ({len(members)})")
            for info in members:
                if info.is_dir():
                    raise ValueError(f"{label} contains unexpected directory member {info.filename!r}")
                if info.flag_bits & 0x1:
                    raise ValueError(f"{label} contains encrypted archive member {info.filename!r}")
                if info.filename in seen_names:
                    raise ValueError(f"{label} contains duplicate archive member {info.filename!r}")
                seen_names.add(info.filename)
                if not info.filename.endswith(".npy") or "/" in info.filename or "\\" in info.filename:
                    raise ValueError(f"{label} contains invalid archive member {info.filename!r}")
                key = info.filename[:-4]
                if not key or key in arrays:
                    raise ValueError(f"{label} contains empty or duplicate array key {key!r}")
                with zf.open(info, mode="r") as member_fp:
                    remaining = _MAX_RICHGATE_FEATURES_BYTES - total_read
                    chunks: list[bytes] = []
                    while True:
                        buf = member_fp.read(min(65536, remaining + 1))
                        if not buf:
                            break
                        total_read += len(buf)
                        remaining -= len(buf)
                        if total_read > _MAX_RICHGATE_FEATURES_BYTES:
                            raise ValueError(
                                f"{label} uncompressed stream exceeds cap ({_MAX_RICHGATE_FEATURES_BYTES} B)"
                            )
                        chunks.append(buf)
                    member_bytes = b"".join(chunks)
                if len(member_bytes) != int(info.file_size):
                    raise ValueError(
                        f"{label} member {info.filename!r} decompressed length {len(member_bytes)} != declared {info.file_size}"
                    )
                arr, projected_f64_bytes = _read_npy_member_strict(
                    member_bytes,
                    member_name=info.filename,
                    key=key,
                    label=label,
                    allow_bool_keys=allow_bool_keys,
                    projected_f64_bytes=projected_f64_bytes,
                )
                arrays[key] = arr
    except ValueError:
        raise
    except (zipfile.BadZipFile, zlib.error, EOFError, RuntimeError) as exc:
        raise ValueError(f"Invalid .npz archive in {label}: {exc}") from exc
    return arrays


def _parse_tree2_draft_dataset_bytes(raw: bytes, *, suffix: str, label: str) -> tuple[np.ndarray, np.ndarray]:
    """Decode bounded `.npz` or `.jsonl` dataset for TREE2 draft gate fitting/eval (zero mmap)."""
    low_suffix = suffix.lower()
    if low_suffix == ".npz":
        parsed = _load_npz_strict_no_mmap(raw, label=label, allow_bool_keys=frozenset({"labels"}))
        if "features" not in parsed or "labels" not in parsed:
            raise ValueError(f"{label} missing required 'features' and/or 'labels' arrays")
        features = parsed["features"]
        labels = parsed["labels"]
    elif low_suffix in (".jsonl", ".ndjson"):
        rows_x: list[list[float]] = []
        rows_y: list[list[float]] = []
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ValueError(f"Non-UTF-8 content in {label}: {exc}") from exc
        for lineno, line in enumerate(text.splitlines(), 1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                obj = json.loads(stripped)
            except (json.JSONDecodeError, RecursionError) as exc:
                raise ValueError(f"Invalid JSON at {label}:{lineno}: {exc}") from exc
            if not isinstance(obj, dict):
                raise ValueError(f"Expected JSON object at {label}:{lineno}")
            fx = _require_finite_float_tuple(obj.get("features"), expected_len=16, label=f"row[{lineno}].features")
            raw_lbl = obj.get("labels")
            if not isinstance(raw_lbl, list) or len(raw_lbl) != 2:
                raise ValueError(f"row[{lineno}].labels must be a length-2 list")
            ly: list[float] = []
            for j, v in enumerate(raw_lbl):
                if isinstance(v, bool):
                    ly.append(1.0 if v else 0.0)
                else:
                    fv = _require_strict_finite_float(v, label=f"row[{lineno}].labels[{j}]")
                    if fv not in (0.0, 1.0):
                        raise ValueError(f"row[{lineno}].labels[{j}] must be binary 0/1, got {fv!r}")
                    ly.append(fv)
            rows_x.append(list(fx))
            rows_y.append(ly)
            if len(rows_x) > _MAX_RICHGATE_ROWS:
                raise ValueError(f"{label} exceeds maximum row count ({_MAX_RICHGATE_ROWS})")
        if not rows_x:
            raise ValueError(f"{label} contains zero rows")
        features = np.asarray(rows_x, dtype=np.float64)
        labels = np.asarray(rows_y, dtype=np.float64)
    else:
        raise ValueError(f"Unsupported tree2 draft dataset format {suffix!r} (expected .npz or .jsonl)")
    if features.ndim != 2 or features.shape[1] != 16 or features.shape[0] == 0:
        raise ValueError(f"{label} features must have shape (N>=1, 16), got {features.shape}")
    if labels.ndim != 2 or labels.shape != (features.shape[0], 2):
        raise ValueError(f"{label} labels must have shape ({features.shape[0]}, 2), got {labels.shape}")
    if not bool(np.all(np.isfinite(features))) or not bool(np.all(np.isfinite(labels))):
        raise ValueError(f"{label} contains non-finite values")
    if not bool(np.all((labels == 0.0) | (labels == 1.0))):
        raise ValueError(f"{label} labels must contain binary {{0, 1}} values only")
    return features, labels


def _parse_richgate_features_bytes(
    raw: bytes, *, suffix: str, label: str, expected_cols: int = 6
) -> dict[str, np.ndarray]:
    """Decode bounded `.npz` (no pickle, no mmap, zip-bomb & zero-trailing-bytes checked) or `.jsonl` richgate dataset."""
    low_suffix = suffix.lower()
    if low_suffix == ".npz":
        parsed = _load_npz_strict_no_mmap(raw, label=label, allow_bool_keys=_RICHGATE_BOOL_COLS)
    elif low_suffix in (".jsonl", ".ndjson"):
        rows: list[dict[str, Any]] = []
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ValueError(f"Non-UTF-8 content in {label}: {exc}") from exc
        for lineno, line in enumerate(text.splitlines(), 1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                obj = json.loads(stripped)
            except (json.JSONDecodeError, RecursionError) as exc:
                raise ValueError(f"Invalid JSON at {label}:{lineno}: {exc}") from exc
            if not isinstance(obj, dict):
                raise ValueError(f"Expected JSON object at {label}:{lineno}")
            rows.append(obj)
            if len(rows) > _MAX_RICHGATE_ROWS:
                raise ValueError(f"{label} exceeds maximum row count ({_MAX_RICHGATE_ROWS})")
        if not rows:
            raise ValueError(f"{label} contains zero feature rows")
        parsed = {}
        all_keys = {k for r in rows for k in r.keys()}
        for key in sorted(all_keys):
            if key == "features":
                mat = []
                for i, r in enumerate(rows):
                    val = r.get("features")
                    mat.append(list(_require_finite_float_tuple(val, expected_len=expected_cols, label=f"row[{i}].features")))
                parsed["features"] = np.asarray(mat, dtype=np.float64)
            else:
                vec: list[float] = []
                for i, r in enumerate(rows):
                    if key not in r:
                        raise ValueError(f"Missing field {key!r} in {label} row {i}")
                    v = r[key]
                    if key in _RICHGATE_BOOL_COLS and isinstance(v, bool):
                        vec.append(1.0 if v else 0.0)
                    else:
                        vec.append(_require_strict_finite_float(v, label=f"row[{i}].{key}"))
                parsed[key] = np.asarray(vec, dtype=np.float64)
    else:
        raise ValueError(f"Unsupported richgate features format {suffix!r} (expected .npz or .jsonl)")

    for req in ("base_p", "base_outside", "lex_p_y", "lex_active_mass"):
        if req not in parsed:
            raise ValueError(f"Missing required column {req!r} in {label}")
    if "features" in parsed:
        features = _validate_richgate_features_cols(
            parsed["features"], expected_cols=expected_cols, label=f"{label}.features"
        )
    else:
        req_cols = (
            "base_novel_entropy",
            "lex_max_prob",
            "has_bigram_hit",
            "has_skip_hit",
            "pointer_seen_mass",
        )
        if expected_cols in (10, 12):
            req_cols = (
                *req_cols,
                "log1p_bigram_mass",
                "log1p_skip_mass",
                "bigram_skip_agreement",
                "base_top1_prob",
            )
        if expected_cols == 12:
            req_cols = (*req_cols, "decl_cue_hit", "decl_top_prob")
        missing = [c for c in req_cols if c not in parsed]
        if missing:
            raise ValueError(f"Missing richgate feature columns {missing} in {label}")
        if expected_cols == 12:
            base10 = build_richgate_10f_noc3_features(
                parsed["base_novel_entropy"],
                parsed["lex_max_prob"],
                parsed["has_bigram_hit"],
                parsed["has_skip_hit"],
                parsed["pointer_seen_mass"],
                parsed["log1p_bigram_mass"],
                parsed["log1p_skip_mass"],
                parsed["bigram_skip_agreement"],
                parsed["base_top1_prob"],
            )
            features = build_richgate_12f_decl_features(
                base10,
                parsed["decl_cue_hit"],
                parsed["decl_top_prob"],
            )
        elif expected_cols == 10:
            features = build_richgate_10f_noc3_features(
                parsed["base_novel_entropy"],
                parsed["lex_max_prob"],
                parsed["has_bigram_hit"],
                parsed["has_skip_hit"],
                parsed["pointer_seen_mass"],
                parsed["log1p_bigram_mass"],
                parsed["log1p_skip_mass"],
                parsed["bigram_skip_agreement"],
                parsed["base_top1_prob"],
            )
        else:
            features = build_richgate_6f_features(
                parsed["base_novel_entropy"],
                parsed["lex_max_prob"],
                parsed["has_bigram_hit"],
                parsed["has_skip_hit"],
                parsed["pointer_seen_mass"],
            )
    out: dict[str, np.ndarray] = {
        "features": features,
        "base_p": parsed["base_p"],
        "base_outside": parsed["base_outside"],
        "lex_p_y": parsed["lex_p_y"],
        "lex_active_mass": parsed["lex_active_mass"],
    }
    for opt in ("base_novel", "morph_y", "morph_active", "token_bytes", "lex_confidence", "decl_p_y"):
        if opt in parsed:
            out[opt] = parsed[opt]
    n = features.shape[0]
    for k, arr in out.items():
        if k == "features":
            continue
        if arr.ndim != 1 or arr.shape[0] != n:
            raise ValueError(f"{label} column {k!r} shape {arr.shape} != ({n},)")
        if arr.size > 0 and not bool(np.all(np.isfinite(arr))):
            raise ValueError(f"{label} column {k!r} contains non-finite values")
    return out


def main(argv: Sequence[str] | None = None) -> int:
    """Bounded CLI inspector and CSR delta+zlib archiver for OCSR14 / `.cplm.safetensors` sidecars (zero mmap)."""
    import argparse
    import tempfile

    parser = argparse.ArgumentParser(
        description="Inspect OCSR14 / CPLM sidecars or archive/unarchive CSR v1 lexical tables (zero mmap)."
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--inspect-ocsr14", type=Path, help="Path to an OCSR14 binary file")
    group.add_argument("--inspect-sidecar", type=Path, help="Path to a .cplm.safetensors sidecar")
    group.add_argument("--archive-csr", type=Path, help="Pack a csr_v1 .safetensors sidecar into an OCZ1 delta+zlib archive")
    group.add_argument("--unarchive-csr", type=Path, help="Unpack an OCZ1 delta+zlib archive into a csr_v1 .safetensors file")
    group.add_argument(
        "--fit-richgate-6f",
        type=Path,
        help="Fit Wave-15G L4c 6-feature contextual logistic richgate from .npz or .jsonl features (zero mmap)",
    )
    group.add_argument(
        "--eval-richgate-6f",
        type=Path,
        help="Evaluate a calibrated contextual_richgate_6f_v1 receipt on .npz or .jsonl features (zero mmap)",
    )
    group.add_argument(
        "--fit-tree2-draft-gate",
        type=Path,
        help="Fit Wave-22 lane04 D2_routed 128-byte 2-head TREE2 draft gate from .npz or .jsonl features (zero mmap)",
    )
    group.add_argument(
        "--eval-tree2-draft-gate",
        type=Path,
        help="Evaluate a calibrated cplm_tree2_draft_gate_2x16_v1 receipt on .npz or .jsonl features (zero mmap)",
    )
    group.add_argument(
        "--fit-tree2-budget-controller",
        type=Path,
        help="Fit Wave-24 lane04 96-byte cplm_tree2_budget_controller_v1 receipt from .npz or .json dataset (zero mmap)",
    )
    group.add_argument(
        "--eval-tree2-budget-controller",
        type=Path,
        help="Evaluate a calibrated cplm_tree2_budget_controller_v1 receipt on .npz or .json dataset (zero mmap)",
    )
    group.add_argument(
        "--eval-tree2-budget-prefix",
        type=Path,
        help="Score a TREE2 verification budget on a token prefix JSON spec (zero mmap)",
    )
    group.add_argument(
        "--eval-repopack-decl-carry",
        type=Path,
        help="Evaluate multi-window <|file_sep|> declaration carry from a JSON windows spec (zero mmap)",
    )
    parser.add_argument("--output", type=Path, default=None, help="Output path for --archive-csr / --unarchive-csr")
    parser.add_argument("--level", type=int, default=6, help="zlib compression level [0..9] for --archive-csr")
    parser.add_argument("--richgate-out", type=Path, default=None, help="Output receipt JSON path for --fit-richgate-6f")
    parser.add_argument("--richgate-in", type=Path, default=None, help="Input receipt JSON path for --eval-richgate-6f")
    parser.add_argument("--tree2-out", type=Path, default=None, help="Output receipt JSON path for --fit-tree2-draft-gate")
    parser.add_argument("--tree2-in", type=Path, default=None, help="Input receipt JSON path for --eval-tree2-draft-gate")
    parser.add_argument(
        "--tree2-budget-receipt",
        type=Path,
        default=None,
        help="Input/output cplm_tree2_budget_controller_v1 (96 B) receipt JSON path",
    )
    parser.add_argument("--tree2-budget-l2", type=float, default=DEFAULT_TREE2_BUDGET_L2, help="L2 penalty for TREE2 budget controller")
    parser.add_argument("--tree2-budget-temperature", type=float, default=0.0, help="Sampling temperature for --eval-tree2-budget-controller")
    parser.add_argument("--allow-dynamic-greedy", action="store_true", help="Opt-in dynamic budget selection for greedy T=0")
    parser.add_argument("--tree2-l2", type=float, default=DEFAULT_TREE2_DRAFT_L2, help="L2 penalty on non-bias TREE2 draft gate weights")
    parser.add_argument(
        "--target-schema",
        type=str,
        default=CONTEXTUAL_RICHGATE_10F_NOC3_SCHEMA,
        help="Target verifier schema identifier recorded in TREE2 draft gate receipts",
    )
    parser.add_argument("--l2", type=float, default=DEFAULT_RICHGATE_L2, help="L2 penalty on non-intercept richgate weights")
    parser.add_argument(
        "--gate-arch",
        choices=["6f", "10f_noc3", "12f_decl"],
        default="6f",
        help="Richgate feature architecture for --fit-richgate-6f / --eval-richgate-6f (default: 6f)",
    )
    parser.add_argument(
        "--legacy-strength",
        type=float,
        default=DEFAULT_LEGACY_LEX_GATE_CAP,
        help="Legacy fixed scalar gate strength (<= 0.70) for baseline comparison",
    )
    parser.add_argument(
        "--morph-weight",
        type=float,
        default=DEFAULT_MORPH_WEIGHT,
        help="Uniform unseen stem morphology mix weight (default 0.03)",
    )
    parser.add_argument(
        "--root",
        "--allowed-root",
        dest="allowed_root",
        type=Path,
        required=True,
        help="Allowed root directory for path confinement",
    )
    args = parser.parse_args(argv)

    _assert_no_symlink_or_reparse_chain(args.allowed_root, label="allowed_root")
    root_real = os.path.realpath(str(args.allowed_root))
    root_pfx = root_real if root_real.endswith(os.sep) else (root_real + os.sep)
    root_nc = os.path.normcase(root_real)
    root_pfx_nc = os.path.normcase(root_pfx)

    if args.inspect_ocsr14 is not None:
        target_path = Path(args.inspect_ocsr14)
        _assert_no_symlink_or_reparse_chain(target_path, label="OCSR14 file", allowed_root=root_real)
        target_real = os.path.realpath(str(target_path))
        if (
            not target_real.startswith(root_pfx)
            or not os.path.normcase(target_real).startswith(root_pfx_nc)
        ):
            raise ValueError(f"OCSR14 path resolves outside {root_real}: {target_path}")
        blob = read_ocsr14_file(target_real, allowed_root=root_real)
        _arrays, info = decode_ocsr14_rans(blob)
        receipt = {
            "kind": "ocsr14",
            "path": target_real,
            "byte_size": len(blob),
            **{k: v for k, v in info.items() if not isinstance(v, (bytes, bytearray))},
        }
    elif args.inspect_sidecar is not None:
        target_path = Path(args.inspect_sidecar)
        _assert_no_symlink_or_reparse_chain(target_path, label="CPLM sidecar", allowed_root=root_real)
        target_real = os.path.realpath(str(target_path))
        if (
            not target_real.startswith(root_pfx)
            or not os.path.normcase(target_real).startswith(root_pfx_nc)
        ):
            raise ValueError(f"CPLM sidecar resolves outside {root_real}: {target_path}")
        tensors, metadata, lex_info = load_cplm_lexical_sidecar(Path(target_real), allowed_root=root_real)
        receipt = {
            "kind": "cplm_sidecar",
            "path": target_real,
            "tensor_count": len(tensors),
            "metadata_keys": sorted(metadata.keys()),
            "lex_info": lex_info,
        }
    elif args.archive_csr is not None:
        from safetensors.torch import load as _st_load_bytes

        if args.output is None:
            parser.error("--output is required with --archive-csr")
        if not (0 <= args.level <= 9):
            raise ValueError(f"--level must be in [0, 9], got {args.level!r}")
        in_path = Path(args.archive_csr)
        out_path = Path(args.output)
        _assert_no_symlink_or_reparse_chain(in_path, label="CSR sidecar input", allowed_root=root_real)
        _assert_no_symlink_or_reparse_chain(out_path, label="CSR archive output", allowed_root=root_real)
        in_real = os.path.realpath(str(in_path))
        out_real = os.path.realpath(str(out_path))
        if (
            (in_real != root_real and not in_real.startswith(root_pfx))
            or not os.path.normcase(in_real).startswith(root_pfx_nc)
        ):
            raise ValueError(f"CSR input path resolves outside {root_real}: {in_path}")
        if (
            (out_real != root_real and not out_real.startswith(root_pfx))
            or not os.path.normcase(out_real).startswith(root_pfx_nc)
        ):
            raise ValueError(f"CSR archive output path resolves outside {root_real}: {out_path}")
        if os.path.normcase(in_real) == os.path.normcase(out_real):
            raise ValueError("Refusing in-place --archive-csr overwrite of input file")

        flags = os.O_RDONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_NOFOLLOW", 0)
        fd = os.open(in_real, flags)
        try:
            st = os.fstat(fd)
            if not stat.S_ISREG(st.st_mode):
                raise ValueError(f"CSR input is not a regular file: {in_path}")
            file_size = int(st.st_size)
            if file_size > _MAX_SIDECAR_BYTES:
                raise ValueError(f"CSR input ({file_size} bytes) exceeds max ({_MAX_SIDECAR_BYTES})")
            with os.fdopen(fd, "rb", closefd=False) as fh:
                raw = fh.read(file_size + 1)
            if len(raw) != file_size:
                raise ValueError(f"CSR input size changed during read: {in_path}")
        finally:
            os.close(fd)

        if len(raw) < 8:
            raise ValueError(f"Truncated safetensors input: {in_path}")
        (hdr_len,) = struct.unpack_from("<Q", raw, 0)
        if hdr_len == 0 or hdr_len > _MAX_SIDECAR_HEADER_BYTES or 8 + hdr_len > len(raw):
            raise ValueError(f"Invalid safetensors header length ({hdr_len}) in {in_path}")
        header = json.loads(raw[8 : 8 + hdr_len].decode("utf-8"))
        raw_meta = header.get("__metadata__") if isinstance(header, dict) else None
        if not isinstance(raw_meta, dict) or not all(isinstance(k, str) and isinstance(v, str) for k, v in raw_meta.items()):
            raise ValueError(f"Missing or invalid safetensors __metadata__ in {in_path}")
        all_tensors = _st_load_bytes(raw)
        has_skip_csr = any(k in all_tensors for k in _LEX_SKIP_CSR_KEYS)
        expected_csr_keys = set((*_LEX_CSR_KEYS, *_LEX_SKIP_CSR_KEYS) if has_skip_csr else _LEX_CSR_KEYS)
        actual_keys = set(all_tensors.keys())
        missing_k = sorted(expected_csr_keys - actual_keys)
        unexpected_k = sorted(actual_keys - expected_csr_keys)
        if missing_k or unexpected_k:
            raise ValueError(
                f"Refusing --archive-csr on non-exact CSR tensor set (expected {len(expected_csr_keys)} keys): "
                f"missing={missing_k}, unexpected={unexpected_k}"
            )
        archive_blob = pack_lexical_csr_delta_zlib(all_tensors, raw_meta, level=args.level)

        out_parent_real = os.path.realpath(os.path.dirname(out_real))
        out_parent_nc = os.path.normcase(out_parent_real)
        if (out_parent_real != root_real and not out_parent_real.startswith(root_pfx)) or (
            out_parent_nc != root_nc and not out_parent_nc.startswith(root_pfx_nc)
        ):
            raise ValueError(f"CSR archive parent resolves outside {root_real}")
        os.makedirs(out_parent_real, exist_ok=True)
        validated_tmp_real: str | None = None
        try:
            tfd, tmp_path = tempfile.mkstemp(prefix=".cplm_csr_", suffix=".tmp", dir=out_parent_real)
            tmp_real = os.path.realpath(tmp_path)
            if not tmp_real.startswith(root_pfx) or not os.path.normcase(tmp_real).startswith(root_pfx_nc):
                os.close(tfd)
                raise ValueError(f"Temp archive path escapes {root_real}")
            validated_tmp_real = tmp_real
            with os.fdopen(tfd, "wb") as tfh:
                tfh.write(archive_blob)
                tfh.flush()
                os.fsync(tfh.fileno())
            os.replace(validated_tmp_real, out_real)
            validated_tmp_real = None
        finally:
            if validated_tmp_real is not None and os.path.exists(validated_tmp_real):
                try:
                    os.unlink(validated_tmp_real)
                except OSError:
                    pass
        receipt = {
            "kind": "archive_csr",
            "input_path": in_real,
            "output_path": out_real,
            "lex_format": raw_meta.get("orrery_cplm_lex_format"),
            "tensor_count": len(all_tensors),
            "input_bytes": len(raw),
            "archive_bytes": len(archive_blob),
            "compression_ratio": round(len(archive_blob) / max(1, len(raw)), 6),
            "archive_sha256": hashlib.sha256(archive_blob).hexdigest(),
            "level": args.level,
        }
    elif args.unarchive_csr is not None:
        from safetensors.torch import save as _st_save_bytes

        if args.output is None:
            parser.error("--output is required with --unarchive-csr")
        in_path = Path(args.unarchive_csr)
        out_path = Path(args.output)
        _assert_no_symlink_or_reparse_chain(in_path, label="CSR archive input", allowed_root=root_real)
        _assert_no_symlink_or_reparse_chain(out_path, label="CSR sidecar output", allowed_root=root_real)
        in_real = os.path.realpath(str(in_path))
        out_real = os.path.realpath(str(out_path))
        if (
            (in_real != root_real and not in_real.startswith(root_pfx))
            or not os.path.normcase(in_real).startswith(root_pfx_nc)
        ):
            raise ValueError(f"CSR archive input resolves outside {root_real}: {in_path}")
        if (
            (out_real != root_real and not out_real.startswith(root_pfx))
            or not os.path.normcase(out_real).startswith(root_pfx_nc)
        ):
            raise ValueError(f"CSR sidecar output resolves outside {root_real}: {out_path}")
        if os.path.normcase(in_real) == os.path.normcase(out_real):
            raise ValueError("Refusing in-place --unarchive-csr overwrite of input file")

        flags = os.O_RDONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_NOFOLLOW", 0)
        fd = os.open(in_real, flags)
        try:
            st = os.fstat(fd)
            if not stat.S_ISREG(st.st_mode):
                raise ValueError(f"CSR archive is not a regular file: {in_path}")
            file_size = int(st.st_size)
            if file_size > _MAX_ARCHIVE_BYTES:
                raise ValueError(f"CSR archive ({file_size} bytes) exceeds max ({_MAX_ARCHIVE_BYTES})")
            with os.fdopen(fd, "rb", closefd=False) as fh:
                blob = fh.read(file_size + 1)
            if len(blob) != file_size:
                raise ValueError(f"CSR archive size changed during read: {in_path}")
        finally:
            os.close(fd)

        csr_tensors, csr_meta = unpack_lexical_csr_delta_zlib(blob)
        out_bytes = _st_save_bytes(csr_tensors, metadata=csr_meta)

        out_parent_real = os.path.realpath(os.path.dirname(out_real))
        out_parent_nc = os.path.normcase(out_parent_real)
        if (out_parent_real != root_real and not out_parent_real.startswith(root_pfx)) or (
            out_parent_nc != root_nc and not out_parent_nc.startswith(root_pfx_nc)
        ):
            raise ValueError(f"CSR sidecar parent resolves outside {root_real}")
        os.makedirs(out_parent_real, exist_ok=True)
        validated_tmp_real = None
        try:
            tfd, tmp_path = tempfile.mkstemp(prefix=".cplm_st_", suffix=".tmp", dir=out_parent_real)
            tmp_real = os.path.realpath(tmp_path)
            if not tmp_real.startswith(root_pfx) or not os.path.normcase(tmp_real).startswith(root_pfx_nc):
                os.close(tfd)
                raise ValueError(f"Temp sidecar path escapes {root_real}")
            validated_tmp_real = tmp_real
            with os.fdopen(tfd, "wb") as tfh:
                tfh.write(out_bytes)
                tfh.flush()
                os.fsync(tfh.fileno())
            os.replace(validated_tmp_real, out_real)
            validated_tmp_real = None
        finally:
            if validated_tmp_real is not None and os.path.exists(validated_tmp_real):
                try:
                    os.unlink(validated_tmp_real)
                except OSError:
                    pass
        receipt = {
            "kind": "unarchive_csr",
            "input_path": in_real,
            "output_path": out_real,
            "lex_format": csr_meta.get("orrery_cplm_lex_format"),
            "tensor_count": len(csr_tensors),
            "metadata_keys": sorted(csr_meta.keys()),
            "archive_bytes": len(blob),
            "output_bytes": len(out_bytes),
            "output_sha256": hashlib.sha256(out_bytes).hexdigest(),
        }
    elif args.fit_richgate_6f is not None:
        if args.richgate_out is None:
            parser.error("--richgate-out is required with --fit-richgate-6f")
        in_path = Path(args.fit_richgate_6f)
        out_path = Path(args.richgate_out)
        _assert_no_symlink_or_reparse_chain(in_path, label="richgate features input", allowed_root=root_real)
        _assert_no_symlink_or_reparse_chain(out_path, label="richgate receipt output", allowed_root=root_real)
        in_real = os.path.realpath(str(in_path))
        out_real = os.path.realpath(str(out_path))
        if not in_real.startswith(root_pfx) or not os.path.normcase(in_real).startswith(root_pfx_nc):
            raise ValueError(f"richgate features path resolves outside {root_real}: {in_path}")
        if not out_real.startswith(root_pfx) or not os.path.normcase(out_real).startswith(root_pfx_nc):
            raise ValueError(f"richgate receipt output path resolves outside {root_real}: {out_path}")
        if os.path.normcase(in_real) == os.path.normcase(out_real):
            raise ValueError("Refusing in-place --fit-richgate-6f overwrite of input file")

        flags = os.O_RDONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_NOFOLLOW", 0)
        fd = os.open(in_real, flags)
        try:
            st = os.fstat(fd)
            if not stat.S_ISREG(st.st_mode):
                raise ValueError(f"richgate features input is not a regular file: {in_path}")
            file_size = int(st.st_size)
            if file_size > _MAX_RICHGATE_FEATURES_BYTES:
                raise ValueError(
                    f"richgate features ({file_size} bytes) exceeds max ({_MAX_RICHGATE_FEATURES_BYTES})"
                )
            with os.fdopen(fd, "rb", closefd=False) as fh:
                raw_feat = fh.read(file_size + 1)
            if len(raw_feat) != file_size:
                raise ValueError(f"richgate features size changed during read: {in_path}")
        finally:
            os.close(fd)

        expected_cols = 12 if args.gate_arch == "12f_decl" else (10 if args.gate_arch == "10f_noc3" else 6)
        ds = _parse_richgate_features_bytes(
            raw_feat, suffix=in_path.suffix, label=str(in_path), expected_cols=expected_cols
        )
        if args.gate_arch == "12f_decl":
            if "decl_p_y" not in ds:
                raise ValueError("Missing required column 'decl_p_y' for --gate-arch=12f_decl")
            gate_12f = fit_contextual_richgate_12f_decl(
                ds["features"],
                base_p=ds["base_p"],
                base_outside=ds["base_outside"],
                lex_p_y=ds["lex_p_y"],
                lex_active_mass=ds["lex_active_mass"],
                decl_p_y=ds["decl_p_y"],
                base_novel=ds.get("base_novel"),
                morph_y=ds.get("morph_y"),
                morph_active=ds.get("morph_active"),
                token_bytes=ds.get("token_bytes"),
                l2=args.l2,
                morph_weight=args.morph_weight,
            )
            gate_doc = gate_12f.to_receipt_dict()
            fit_kind = "fit_richgate_12f_decl"
            gate_key = "contextual_richgate_12f_decl"
        elif args.gate_arch == "10f_noc3":
            gate_10f = fit_contextual_richgate_10f_noc3(
                ds["features"],
                base_p=ds["base_p"],
                base_outside=ds["base_outside"],
                lex_p_y=ds["lex_p_y"],
                lex_active_mass=ds["lex_active_mass"],
                base_novel=ds.get("base_novel"),
                morph_y=ds.get("morph_y"),
                morph_active=ds.get("morph_active"),
                token_bytes=ds.get("token_bytes"),
                l2=args.l2,
                morph_weight=args.morph_weight,
            )
            gate_doc = gate_10f.to_receipt_dict()
            fit_kind = "fit_richgate_10f_noc3"
            gate_key = "contextual_richgate_10f_noc3"
        else:
            gate = fit_contextual_richgate_6f(
                ds["features"],
                base_p=ds["base_p"],
                base_outside=ds["base_outside"],
                lex_p_y=ds["lex_p_y"],
                lex_active_mass=ds["lex_active_mass"],
                base_novel=ds.get("base_novel"),
                morph_y=ds.get("morph_y"),
                morph_active=ds.get("morph_active"),
                token_bytes=ds.get("token_bytes"),
                l2=args.l2,
                morph_weight=args.morph_weight,
            )
            gate_doc = gate.to_receipt_dict()
            fit_kind = "fit_richgate_6f"
            gate_key = "contextual_richgate_6f"
        gate_bytes = (json.dumps(gate_doc, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")

        out_parent_real = os.path.realpath(os.path.dirname(out_real))
        if out_parent_real != root_real and (
            not out_parent_real.startswith(root_pfx) or not os.path.normcase(out_parent_real).startswith(root_pfx_nc)
        ):
            raise ValueError(f"richgate receipt parent resolves outside {root_real}")
        os.makedirs(out_parent_real, exist_ok=True)
        validated_tmp_real = None
        try:
            tfd, tmp_path = tempfile.mkstemp(prefix=".richgate6f_", suffix=".tmp", dir=out_parent_real)
            tmp_real = os.path.realpath(tmp_path)
            if not tmp_real.startswith(root_pfx) or not os.path.normcase(tmp_real).startswith(root_pfx_nc):
                os.close(tfd)
                raise ValueError(f"Temp richgate receipt path escapes {root_real}")
            validated_tmp_real = tmp_real
            with os.fdopen(tfd, "wb") as tfh:
                tfh.write(gate_bytes)
                tfh.flush()
                os.fsync(tfh.fileno())
            os.replace(validated_tmp_real, out_real)
            validated_tmp_real = None
        finally:
            if validated_tmp_real is not None and os.path.exists(validated_tmp_real):
                try:
                    os.unlink(validated_tmp_real)
                except OSError:
                    pass
        receipt = {
            "kind": fit_kind,
            "input_path": in_real,
            "output_path": out_real,
            "input_bytes": len(raw_feat),
            "output_bytes": len(gate_bytes),
            "output_sha256": hashlib.sha256(gate_bytes).hexdigest(),
            gate_key: gate_doc,
        }
    elif args.eval_richgate_6f is not None:
        if args.richgate_in is None:
            parser.error("--richgate-in is required with --eval-richgate-6f")
        feat_path = Path(args.eval_richgate_6f)
        rg_path = Path(args.richgate_in)
        _assert_no_symlink_or_reparse_chain(feat_path, label="richgate eval features", allowed_root=root_real)
        _assert_no_symlink_or_reparse_chain(rg_path, label="richgate receipt input", allowed_root=root_real)
        feat_real = os.path.realpath(str(feat_path))
        rg_real = os.path.realpath(str(rg_path))
        if not feat_real.startswith(root_pfx) or not os.path.normcase(feat_real).startswith(root_pfx_nc):
            raise ValueError(f"richgate eval features path resolves outside {root_real}: {feat_path}")
        if not rg_real.startswith(root_pfx) or not os.path.normcase(rg_real).startswith(root_pfx_nc):
            raise ValueError(f"richgate receipt input path resolves outside {root_real}: {rg_path}")

        flags = os.O_RDONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_NOFOLLOW", 0)
        fd_f = os.open(feat_real, flags)
        try:
            st_f = os.fstat(fd_f)
            if not stat.S_ISREG(st_f.st_mode):
                raise ValueError(f"richgate eval features is not a regular file: {feat_path}")
            f_size = int(st_f.st_size)
            if f_size > _MAX_RICHGATE_FEATURES_BYTES:
                raise ValueError(
                    f"richgate eval features ({f_size} bytes) exceeds max ({_MAX_RICHGATE_FEATURES_BYTES})"
                )
            with os.fdopen(fd_f, "rb", closefd=False) as fh_f:
                raw_feat = fh_f.read(f_size + 1)
            if len(raw_feat) != f_size:
                raise ValueError(f"richgate eval features size changed during read: {feat_path}")
        finally:
            os.close(fd_f)

        fd_r = os.open(rg_real, flags)
        try:
            st_r = os.fstat(fd_r)
            if not stat.S_ISREG(st_r.st_mode):
                raise ValueError(f"richgate receipt is not a regular file: {rg_path}")
            r_size = int(st_r.st_size)
            if r_size > _MAX_RICHGATE_RECEIPT_BYTES:
                raise ValueError(
                    f"richgate receipt ({r_size} bytes) exceeds max ({_MAX_RICHGATE_RECEIPT_BYTES})"
                )
            with os.fdopen(fd_r, "rb", closefd=False) as fh_r:
                raw_rg = fh_r.read(r_size + 1)
            if len(raw_rg) != r_size:
                raise ValueError(f"richgate receipt size changed during read: {rg_path}")
        finally:
            os.close(fd_r)

        try:
            rg_doc = json.loads(raw_rg.decode("utf-8"))
        except Exception as exc:
            raise ValueError(f"Corrupt JSON in richgate receipt {rg_path}: {exc}") from exc
        if not isinstance(rg_doc, dict):
            raise ValueError(f"richgate receipt root must be a JSON object: {rg_path}")
        if "schema_version" in rg_doc:
            if args.gate_arch == "12f_decl":
                eval_gate: Any = ContextualRichgate12FDecl.from_receipt_dict(rg_doc)
            elif args.gate_arch == "10f_noc3":
                gate_10f = ContextualRichgate10FNoc3.from_receipt_dict(rg_doc)
                eval_gate = gate_10f
            else:
                eval_gate = ContextualRichgate6F.from_receipt_dict(rg_doc)
        elif args.gate_arch == "12f_decl" and "contextual_richgate_12f_decl" in rg_doc:
            eval_gate = ContextualRichgate12FDecl.from_receipt_dict(rg_doc["contextual_richgate_12f_decl"])
        elif args.gate_arch == "10f_noc3" and "contextual_richgate_10f_noc3" in rg_doc:
            eval_gate = ContextualRichgate10FNoc3.from_receipt_dict(rg_doc["contextual_richgate_10f_noc3"])
        elif args.gate_arch == "6f" and "contextual_richgate_6f" in rg_doc:
            eval_gate = ContextualRichgate6F.from_receipt_dict(rg_doc["contextual_richgate_6f"])
        else:
            raise ValueError(f"richgate receipt missing expected schema_version for --gate-arch={args.gate_arch}: {rg_path}")

        expected_cols = 12 if args.gate_arch == "12f_decl" else (10 if args.gate_arch == "10f_noc3" else 6)
        ds = _parse_richgate_features_bytes(
            raw_feat, suffix=feat_path.suffix, label=str(feat_path), expected_cols=expected_cols
        )
        if args.gate_arch == "12f_decl":
            if "decl_p_y" not in ds:
                raise ValueError("Missing required column 'decl_p_y' for --gate-arch=12f_decl")
            n_eval = ds["base_p"].shape[0]
            if n_eval == 0:
                raise ValueError("Empty evaluation split")
            mw_v = _require_strict_finite_float(args.morph_weight, label="morph_weight")
            if not (0.0 <= mw_v <= 1.0):
                raise ValueError(f"morph_weight must lie in [0.0, 1.0], got {mw_v!r}")
            m_act = _coerce_1d_finite(ds.get("morph_active"), n=n_eval, default_value=0.0, label="morph_active")
            m_y = _coerce_1d_finite(ds.get("morph_y"), n=n_eval, default_value=0.0, label="morph_y")
            b_nov = _coerce_1d_finite(ds.get("base_novel"), n=n_eval, default_value=1.0, label="base_novel")
            sizes_e = _coerce_1d_finite(ds.get("token_bytes"), n=n_eval, default_value=1.0, label="token_bytes")
            z10 = _standardize_richgate_6f_features(ds["features"][:, :10], eval_gate.feature_mean, eval_gate.feature_std)
            a6 = _stable_sigmoid(z10 @ np.asarray(eval_gate.l6_weights, dtype=np.float64))
            mt = mw_v * m_act
            p_lex = ds["base_p"] * (1.0 - a6 * ds["lex_active_mass"]) + ds["base_outside"] * a6 * ds["lex_p_y"]
            p_morph = p_lex * (1.0 - mt) + ds["base_outside"] * mt * m_y
            p6f = np.where(b_nov > 0.5, p_morph, ds["base_p"])
            p_ctx, a_ctx = blend_with_contextual_richgate_12f_decl(
                p6f, ds["decl_p_y"], gate=eval_gate, features=ds["features"]
            )
            if bool(np.any(p_ctx <= 0.0)):
                raise ValueError("Non-positive fused probability from eval_richgate_12f_decl")
            p_leg, _ = blend_with_contextual_richgate_6f(
                ds["base_p"],
                ds["base_outside"],
                ds["lex_p_y"],
                ds["lex_active_mass"],
                gate=None,
                base_novel=ds.get("base_novel"),
                morph_y=ds.get("morph_y"),
                morph_active=ds.get("morph_active"),
                morph_weight=mw_v,
                legacy_strength=args.legacy_strength,
                lex_confidence=ds.get("lex_confidence"),
            )
            keep_e = sizes_e > 0.0
            if not bool(keep_e.any()):
                raise ValueError("Zero-byte evaluation split")
            total_b = float(sizes_e[keep_e].sum())
            ctx_bpb = float(-np.log2(p_ctx[keep_e]).sum() / total_b)
            p6f_bpb = float(-np.log2(np.maximum(p6f[keep_e], 1e-15)).sum() / total_b)
            leg_bpb = float(-np.log2(p_leg[keep_e]).sum() / total_b)
            ctx_nll = float(-np.mean(np.log(p_ctx[keep_e])))
            leg_nll = float(-np.mean(np.log(p_leg[keep_e])))
            eval_metrics = {
                "n_tokens": int(keep_e.sum()),
                "n_decl_active": int(np.sum(keep_e & (ds["features"][:, 11] > 0.0))),
                "total_bytes": total_b,
                "bpb": ctx_bpb,
                "p6f_bpb": p6f_bpb,
                "delta_bpb_vs_p6f": ctx_bpb - p6f_bpb,
                "legacy_bpb": leg_bpb,
                "delta_bpb_vs_legacy": ctx_bpb - leg_bpb,
                "nll_nats": ctx_nll,
                "legacy_nll_nats": leg_nll,
                "delta_nll_vs_legacy": ctx_nll - leg_nll,
                "legacy_strength": float(args.legacy_strength),
                "gate_mean": float(np.mean(a_ctx)),
                "gate_p10": float(np.percentile(a_ctx, 10)),
                "gate_p50": float(np.percentile(a_ctx, 50)),
                "gate_p90": float(np.percentile(a_ctx, 90)),
            }
            eval_kind = "eval_richgate_12f_decl"
        elif args.gate_arch == "10f_noc3":
            a_ctx = eval_contextual_richgate_10f_noc3(eval_gate, ds["features"])
            n_eval = ds["base_p"].shape[0]
            if n_eval == 0:
                raise ValueError("Empty evaluation split")
            mw_v = _require_strict_finite_float(args.morph_weight, label="morph_weight")
            if not (0.0 <= mw_v <= 1.0):
                raise ValueError(f"morph_weight must lie in [0.0, 1.0], got {mw_v!r}")
            m_act = _coerce_1d_finite(ds.get("morph_active"), n=n_eval, default_value=0.0, label="morph_active")
            m_y = _coerce_1d_finite(ds.get("morph_y"), n=n_eval, default_value=0.0, label="morph_y")
            b_nov = _coerce_1d_finite(ds.get("base_novel"), n=n_eval, default_value=1.0, label="base_novel")
            sizes_e = _coerce_1d_finite(ds.get("token_bytes"), n=n_eval, default_value=1.0, label="token_bytes")
            mt = mw_v * m_act
            p_lex = ds["base_p"] * (1.0 - a_ctx * ds["lex_active_mass"]) + ds["base_outside"] * a_ctx * ds["lex_p_y"]
            p_morph = p_lex * (1.0 - mt) + ds["base_outside"] * mt * m_y
            p_ctx = np.where(b_nov > 0.5, p_morph, ds["base_p"])
            if not bool(np.all(np.isfinite(p_ctx))) or bool(np.any(p_ctx <= 0.0)) or bool(np.any(p_ctx > 1.0)):
                raise ValueError("Invalid fused probability from eval_richgate_10f_noc3")
            p_leg, _ = blend_with_contextual_richgate_6f(
                ds["base_p"],
                ds["base_outside"],
                ds["lex_p_y"],
                ds["lex_active_mass"],
                gate=None,
                base_novel=ds.get("base_novel"),
                morph_y=ds.get("morph_y"),
                morph_active=ds.get("morph_active"),
                morph_weight=mw_v,
                legacy_strength=args.legacy_strength,
                lex_confidence=ds.get("lex_confidence"),
            )
            keep_e = sizes_e > 0.0
            if not bool(keep_e.any()):
                raise ValueError("Zero-byte evaluation split")
            total_b = float(sizes_e[keep_e].sum())
            ctx_bpb = float(-np.log2(p_ctx[keep_e]).sum() / total_b)
            leg_bpb = float(-np.log2(p_leg[keep_e]).sum() / total_b)
            ctx_nll = float(-np.mean(np.log(p_ctx[keep_e])))
            leg_nll = float(-np.mean(np.log(p_leg[keep_e])))
            eval_metrics = {
                "n_tokens": int(keep_e.sum()),
                "n_novel_active": int(np.sum((b_nov > 0.5) & keep_e & (ds["lex_active_mass"] > 0.0))),
                "total_bytes": total_b,
                "bpb": ctx_bpb,
                "legacy_bpb": leg_bpb,
                "delta_bpb_vs_legacy": ctx_bpb - leg_bpb,
                "nll_nats": ctx_nll,
                "legacy_nll_nats": leg_nll,
                "delta_nll_vs_legacy": ctx_nll - leg_nll,
                "legacy_strength": float(args.legacy_strength),
                "gate_mean": float(np.mean(a_ctx)),
                "gate_p10": float(np.percentile(a_ctx, 10)),
                "gate_p50": float(np.percentile(a_ctx, 50)),
                "gate_p90": float(np.percentile(a_ctx, 90)),
            }
            eval_kind = "eval_richgate_10f_noc3"
        else:
            eval_metrics = evaluate_richgate_6f_metrics(
                eval_gate,
                ds["features"],
                base_p=ds["base_p"],
                base_outside=ds["base_outside"],
                lex_p_y=ds["lex_p_y"],
                lex_active_mass=ds["lex_active_mass"],
                base_novel=ds.get("base_novel"),
                morph_y=ds.get("morph_y"),
                morph_active=ds.get("morph_active"),
                token_bytes=ds.get("token_bytes"),
                lex_confidence=ds.get("lex_confidence"),
                legacy_strength=args.legacy_strength,
                morph_weight=args.morph_weight,
            )
            eval_kind = "eval_richgate_6f"
        receipt = {
            "kind": eval_kind,
            "features_path": feat_real,
            "richgate_path": rg_real,
            "schema_version": eval_gate.schema_version,
            "metrics": eval_metrics,
        }
    elif args.fit_tree2_draft_gate is not None:
        if args.tree2_out is None:
            parser.error("--tree2-out is required with --fit-tree2-draft-gate")
        in_path = Path(args.fit_tree2_draft_gate)
        out_path = Path(args.tree2_out)
        _assert_no_symlink_or_reparse_chain(in_path, label="tree2 draft features input", allowed_root=root_real)
        _assert_no_symlink_or_reparse_chain(out_path, label="tree2 draft receipt output", allowed_root=root_real)
        in_real = os.path.realpath(str(in_path))
        out_real = os.path.realpath(str(out_path))
        if not in_real.startswith(root_pfx) or not os.path.normcase(in_real).startswith(root_pfx_nc):
            raise ValueError(f"tree2 draft features path resolves outside {root_real}: {in_path}")
        if not out_real.startswith(root_pfx) or not os.path.normcase(out_real).startswith(root_pfx_nc):
            raise ValueError(f"tree2 draft receipt output path resolves outside {root_real}: {out_path}")
        if os.path.normcase(in_real) == os.path.normcase(out_real):
            raise ValueError("Refusing in-place --fit-tree2-draft-gate overwrite of input file")

        flags = os.O_RDONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_NOFOLLOW", 0)
        fd = os.open(in_real, flags)
        try:
            st = os.fstat(fd)
            if not stat.S_ISREG(st.st_mode):
                raise ValueError(f"tree2 draft features input is not a regular file: {in_path}")
            file_size = int(st.st_size)
            if file_size > _MAX_RICHGATE_FEATURES_BYTES:
                raise ValueError(
                    f"tree2 draft features ({file_size} bytes) exceeds max ({_MAX_RICHGATE_FEATURES_BYTES})"
                )
            with os.fdopen(fd, "rb", closefd=False) as fh:
                raw_feat = fh.read(file_size + 1)
            if len(raw_feat) != file_size:
                raise ValueError(f"tree2 draft features size changed during read: {in_path}")
        finally:
            os.close(fd)

        x_feat, y_lbl = _parse_tree2_draft_dataset_bytes(raw_feat, suffix=in_path.suffix, label=str(in_path))
        gate_doc = fit_tree2_draft_gate(
            x_feat,
            y_lbl,
            target_schema=args.target_schema,
            l2=args.tree2_l2,
        )
        gate_bytes = (json.dumps(gate_doc, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")
        out_parent_real = os.path.realpath(os.path.dirname(out_real))
        if out_parent_real != root_real and (
            not out_parent_real.startswith(root_pfx) or not os.path.normcase(out_parent_real).startswith(root_pfx_nc)
        ):
            raise ValueError(f"tree2 draft receipt parent resolves outside {root_real}")
        os.makedirs(out_parent_real, exist_ok=True)
        validated_tmp_real = None
        try:
            tfd, tmp_path = tempfile.mkstemp(prefix=".tree2draft_", suffix=".tmp", dir=out_parent_real)
            tmp_real = os.path.realpath(tmp_path)
            if not tmp_real.startswith(root_pfx) or not os.path.normcase(tmp_real).startswith(root_pfx_nc):
                os.close(tfd)
                raise ValueError(f"Temp tree2 draft receipt path escapes {root_real}")
            validated_tmp_real = tmp_real
            with os.fdopen(tfd, "wb") as tfh:
                tfh.write(gate_bytes)
                tfh.flush()
                os.fsync(tfh.fileno())
            os.replace(validated_tmp_real, out_real)
            validated_tmp_real = None
        finally:
            if validated_tmp_real is not None and os.path.exists(validated_tmp_real):
                try:
                    os.unlink(validated_tmp_real)
                except OSError:
                    pass
        receipt = {
            "kind": "fit_tree2_draft_gate",
            "input_path": in_real,
            "output_path": out_real,
            "input_bytes": len(raw_feat),
            "output_bytes": len(gate_bytes),
            "output_sha256": hashlib.sha256(gate_bytes).hexdigest(),
            "tree2_draft_gate": gate_doc,
        }
    elif args.eval_tree2_draft_gate is not None:
        if args.tree2_in is None:
            parser.error("--tree2-in is required with --eval-tree2-draft-gate")
        feat_path = Path(args.eval_tree2_draft_gate)
        t2_path = Path(args.tree2_in)
        _assert_no_symlink_or_reparse_chain(feat_path, label="tree2 eval features", allowed_root=root_real)
        _assert_no_symlink_or_reparse_chain(t2_path, label="tree2 draft receipt input", allowed_root=root_real)
        feat_real = os.path.realpath(str(feat_path))
        t2_real = os.path.realpath(str(t2_path))
        if not feat_real.startswith(root_pfx) or not os.path.normcase(feat_real).startswith(root_pfx_nc):
            raise ValueError(f"tree2 eval features path resolves outside {root_real}: {feat_path}")
        if not t2_real.startswith(root_pfx) or not os.path.normcase(t2_real).startswith(root_pfx_nc):
            raise ValueError(f"tree2 draft receipt input path resolves outside {root_real}: {t2_path}")

        flags = os.O_RDONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_NOFOLLOW", 0)
        fd_f = os.open(feat_real, flags)
        try:
            st_f = os.fstat(fd_f)
            if not stat.S_ISREG(st_f.st_mode):
                raise ValueError(f"tree2 eval features is not a regular file: {feat_path}")
            f_size = int(st_f.st_size)
            if f_size > _MAX_RICHGATE_FEATURES_BYTES:
                raise ValueError(
                    f"tree2 eval features ({f_size} bytes) exceeds max ({_MAX_RICHGATE_FEATURES_BYTES})"
                )
            with os.fdopen(fd_f, "rb", closefd=False) as fh_f:
                raw_feat = fh_f.read(f_size + 1)
            if len(raw_feat) != f_size:
                raise ValueError(f"tree2 eval features size changed during read: {feat_path}")
        finally:
            os.close(fd_f)

        fd_r = os.open(t2_real, flags)
        try:
            st_r = os.fstat(fd_r)
            if not stat.S_ISREG(st_r.st_mode):
                raise ValueError(f"tree2 draft receipt is not a regular file: {t2_path}")
            r_size = int(st_r.st_size)
            if r_size > _MAX_RICHGATE_RECEIPT_BYTES:
                raise ValueError(
                    f"tree2 draft receipt ({r_size} bytes) exceeds max ({_MAX_RICHGATE_RECEIPT_BYTES})"
                )
            with os.fdopen(fd_r, "rb", closefd=False) as fh_r:
                raw_t2 = fh_r.read(r_size + 1)
            if len(raw_t2) != r_size:
                raise ValueError(f"tree2 draft receipt size changed during read: {t2_path}")
        finally:
            os.close(fd_r)

        try:
            t2_doc = json.loads(raw_t2.decode("utf-8"))
        except Exception as exc:
            raise ValueError(f"Corrupt JSON in tree2 draft receipt {t2_path}: {exc}") from exc
        validated_t2 = validate_tree2_draft_gate_receipt(t2_doc)
        w_f32 = np.frombuffer(
            base64.b64decode(validated_t2["payload_b64"].encode("ascii"), validate=True),
            dtype="<f4",
        ).reshape(2, 16)
        x_feat, y_lbl = _parse_tree2_draft_dataset_bytes(raw_feat, suffix=feat_path.suffix, label=str(feat_path))
        if not bool(np.allclose(x_feat[:, 0], 1.0, atol=1e-12, rtol=0.0)):
            raise ValueError("tree2 eval features column 0 (bias) must be identically 1.0")
        probs = np.column_stack([_stable_sigmoid(x_feat @ w_f32[0].astype(np.float64)), _stable_sigmoid(x_feat @ w_f32[1].astype(np.float64))])
        brier = np.mean((probs - y_lbl) ** 2, axis=0)
        choose_lex = probs[:, 1] > probs[:, 0]
        routed_hits = np.where(choose_lex, y_lbl[:, 1], y_lbl[:, 0])
        receipt = {
            "kind": "eval_tree2_draft_gate",
            "features_path": feat_real,
            "tree2_receipt_path": t2_real,
            "schema_version": validated_t2["schema_version"],
            "target_schema": validated_t2["target_schema"],
            "payload_sha256": validated_t2["payload_sha256"],
            "param_bytes": TREE2_DRAFT_PARAM_BYTES,
            "metrics": {
                "n_rows": int(x_feat.shape[0]),
                "pred_pointer_mean": float(np.mean(probs[:, 0])),
                "pred_lexical_mean": float(np.mean(probs[:, 1])),
                "actual_pointer_mean": float(np.mean(y_lbl[:, 0])),
                "actual_lexical_mean": float(np.mean(y_lbl[:, 1])),
                "brier_pointer": float(brier[0]),
                "brier_lexical": float(brier[1]),
                "routed_lexical_fraction": float(np.mean(choose_lex)),
                "routed_first_hit_rate": float(np.mean(routed_hits)),
            },
        }
    elif args.fit_tree2_budget_controller is not None:
        if args.tree2_budget_receipt is None:
            parser.error("--tree2-budget-receipt is required with --fit-tree2-budget-controller")
        in_path = Path(args.fit_tree2_budget_controller)
        out_path = Path(args.tree2_budget_receipt)
        _assert_no_symlink_or_reparse_chain(in_path, label="tree2 budget dataset", allowed_root=root_real)
        _assert_no_symlink_or_reparse_chain(out_path, label="tree2 budget receipt output", allowed_root=root_real)
        in_real = os.path.realpath(str(in_path))
        out_real = os.path.realpath(str(out_path))
        if not in_real.startswith(root_pfx) or not os.path.normcase(in_real).startswith(root_pfx_nc):
            raise ValueError(f"tree2 budget dataset resolves outside {root_real}: {in_path}")
        if not out_real.startswith(root_pfx) or not os.path.normcase(out_real).startswith(root_pfx_nc):
            raise ValueError(f"tree2 budget output resolves outside {root_real}: {out_path}")
        flags = os.O_RDONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_NOFOLLOW", 0)
        if not in_real.startswith(root_pfx) or not os.path.normcase(in_real).startswith(root_pfx_nc):
            raise ValueError(f"tree2 budget dataset resolves outside {root_real}: {in_path}")
        fd = os.open(in_real, flags)
        try:
            st = os.fstat(fd)
            if not stat.S_ISREG(st.st_mode) or int(st.st_size) > _MAX_RICHGATE_FEATURES_BYTES:
                raise ValueError(f"Invalid tree2 budget dataset file: {in_path}")
            f_sz = int(st.st_size)
            with os.fdopen(fd, "rb", closefd=False) as fh:
                raw_ds = fh.read(f_sz + 1)
            if len(raw_ds) != f_sz:
                raise ValueError(f"tree2 budget dataset size changed during read: {in_path}")
        finally:
            os.close(fd)
        if in_path.suffix.lower() == ".npz":
            ds_obj = _load_npz_strict_no_mmap(raw_ds, label="tree2 budget dataset", allow_bool_keys=frozenset())
            p9, s3, c9 = ds_obj["primary_9f"], ds_obj["sibling_3f"], ds_obj["child_primary_9f"]
            gh, sh = ds_obj["greedy_hits"], ds_obj["stochastic_hits"]
            pm = ds_obj.get("present_mask")
        else:
            ds_json = json.loads(raw_ds.decode("utf-8"))
            p9, s3, c9 = ds_json["primary_9f"], ds_json["sibling_3f"], ds_json["child_primary_9f"]
            gh, sh = ds_json["greedy_hits"], ds_json["stochastic_hits"]
            pm = ds_json.get("present_mask")
        ctrl_doc = fit_tree2_budget_controller(
            np.asarray(p9, dtype=np.float64),
            np.asarray(s3, dtype=np.float64),
            np.asarray(c9, dtype=np.float64),
            greedy_hits=np.asarray(gh, dtype=np.float64),
            stochastic_hits=np.asarray(sh, dtype=np.float64),
            present_mask=None if pm is None else np.asarray(pm, dtype=np.float64),
            target_schema=args.target_schema,
            l2=args.tree2_budget_l2,
            greedy_dynamic_opt_in=args.allow_dynamic_greedy,
        )
        ctrl_bytes = (json.dumps(ctrl_doc, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")
        out_dir = os.path.realpath(os.path.dirname(out_real))
        if out_dir != root_real and (
            not out_dir.startswith(root_pfx) or not os.path.normcase(out_dir).startswith(root_pfx_nc)
        ):
            raise ValueError(f"tree2 budget output parent resolves outside {root_real}: {out_dir}")
        os.makedirs(out_dir, exist_ok=True)
        tfd, tmp_path = tempfile.mkstemp(prefix=".tree2budget_", suffix=".tmp", dir=out_dir)
        try:
            with os.fdopen(tfd, "wb") as tfh:
                tfh.write(ctrl_bytes)
                tfh.flush()
                os.fsync(tfh.fileno())
            tmp_real = os.path.realpath(tmp_path)
            if not tmp_real.startswith(root_pfx) or not os.path.normcase(tmp_real).startswith(root_pfx_nc):
                raise ValueError(f"Temp tree2 budget receipt escapes {root_real}: {tmp_real}")
            os.replace(tmp_real, out_real)
        except BaseException:
            if os.path.exists(tmp_path):
                os.unlink(tmp_path)
            raise
        receipt = {
            "kind": "fit_tree2_budget_controller",
            "input_path": in_real,
            "output_path": out_real,
            "param_bytes": TREE2_BUDGET_PARAM_BYTES,
            "payload_sha256": ctrl_doc["payload_sha256"],
            "cplm_tree2_budget_controller": ctrl_doc,
        }
    elif args.eval_tree2_budget_controller is not None:
        if args.tree2_budget_receipt is None:
            parser.error("--tree2-budget-receipt is required with --eval-tree2-budget-controller")
        in_path = Path(args.eval_tree2_budget_controller)
        r_path = Path(args.tree2_budget_receipt)
        _assert_no_symlink_or_reparse_chain(in_path, label="tree2 budget eval dataset", allowed_root=root_real)
        _assert_no_symlink_or_reparse_chain(r_path, label="tree2 budget receipt", allowed_root=root_real)
        in_real = os.path.realpath(str(in_path))
        r_real = os.path.realpath(str(r_path))
        if not in_real.startswith(root_pfx) or not os.path.normcase(in_real).startswith(root_pfx_nc):
            raise ValueError(f"tree2 budget eval dataset resolves outside {root_real}: {in_path}")
        if not r_real.startswith(root_pfx) or not os.path.normcase(r_real).startswith(root_pfx_nc):
            raise ValueError(f"tree2 budget receipt resolves outside {root_real}: {r_path}")
        flags = os.O_RDONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_NOFOLLOW", 0)
        for p_real, max_sz, store_name in ((in_real, _MAX_RICHGATE_FEATURES_BYTES, "ds"), (r_real, _MAX_RICHGATE_RECEIPT_BYTES, "rc")):
            if not p_real.startswith(root_pfx) or not os.path.normcase(p_real).startswith(root_pfx_nc):
                raise ValueError(f"eval_tree2_budget_controller input resolves outside {root_real}: {p_real}")
            fd = os.open(p_real, flags)
            try:
                st = os.fstat(fd)
                if not stat.S_ISREG(st.st_mode) or int(st.st_size) > max_sz:
                    raise ValueError(f"Invalid file for eval_tree2_budget_controller: {p_real}")
                f_sz = int(st.st_size)
                with os.fdopen(fd, "rb", closefd=False) as fh:
                    buf = fh.read(f_sz + 1)
                if len(buf) != f_sz:
                    raise ValueError(f"File size changed during read for eval_tree2_budget_controller: {p_real}")
            finally:
                os.close(fd)
            if store_name == "ds":
                raw_ds = buf
            else:
                raw_rc = buf
        ctrl_doc = validate_tree2_budget_controller_receipt(json.loads(raw_rc.decode("utf-8")))
        if in_path.suffix.lower() == ".npz":
            ds_obj = _load_npz_strict_no_mmap(raw_ds, label="tree2 budget eval dataset", allow_bool_keys=frozenset())
            p9 = np.asarray(ds_obj["primary_9f"], dtype=np.float64)
            s3 = np.asarray(ds_obj["sibling_3f"], dtype=np.float64)
            c9 = np.asarray(ds_obj["child_primary_9f"], dtype=np.float64)
        else:
            ds_json = json.loads(raw_ds.decode("utf-8"))
            p9 = np.asarray(ds_json["primary_9f"], dtype=np.float64)
            s3 = np.asarray(ds_json["sibling_3f"], dtype=np.float64)
            c9 = np.asarray(ds_json["child_primary_9f"], dtype=np.float64)
        counts = {1: 0, 2: 0, 3: 0, 4: 0}
        for i in range(p9.shape[0]):
            sel = select_tree2_budget(
                ctrl_doc,
                p9[i],
                s3[i],
                c9[i],
                temperature=args.tree2_budget_temperature,
                allow_dynamic_greedy=True if args.allow_dynamic_greedy else None,
            )
            counts[sel["budget"]] += 1
        receipt = {
            "kind": "eval_tree2_budget_controller",
            "schema_version": ctrl_doc["schema_version"],
            "payload_sha256": ctrl_doc["payload_sha256"],
            "temperature": float(args.tree2_budget_temperature),
            "n_rows": int(p9.shape[0]),
            "budget_counts": {f"B{k}": v for k, v in counts.items()},
        }
    elif args.eval_tree2_budget_prefix is not None:
        import re as _re
        import sys as _sys

        def _sanitize_prefix_err(msg: str) -> str:
            flat = " ".join(str(msg).splitlines())
            return _re.sub(
                r"[A-Za-z]:[\\/][^\s'\"`,;)]*|/(?:home|users|tmp|var|etc|mnt|opt)/[^\s'\"`,;)]*",
                "<path>",
                flat,
                flags=_re.IGNORECASE,
            )

        if args.tree2_budget_receipt is None or args.tree2_in is None:
            parser.error("--tree2-budget-receipt and --tree2-in are required with --eval-tree2-budget-prefix")
        spec_path = Path(args.eval_tree2_budget_prefix)
        b_path = Path(args.tree2_budget_receipt)
        d_path = Path(args.tree2_in)
        try:
            for label_p, raw_p in (
                ("allowed_root", str(args.allowed_root)),
                ("tree2 prefix spec", str(spec_path)),
                ("tree2 budget receipt", str(b_path)),
                ("tree2 draft receipt", str(d_path)),
            ):
                if "\x00" in raw_p:
                    raise ValueError(f"NUL byte in {label_p}")
                if ".." in Path(raw_p).parts:
                    raise ValueError(f"Parent traversal '..' not allowed in {label_p}")
            _assert_no_symlink_or_reparse_chain(spec_path, label="tree2 prefix spec", allowed_root=root_real)
            _assert_no_symlink_or_reparse_chain(b_path, label="tree2 budget receipt", allowed_root=root_real)
            _assert_no_symlink_or_reparse_chain(d_path, label="tree2 draft receipt", allowed_root=root_real)
            spec_real = os.path.realpath(str(spec_path))
            b_real = os.path.realpath(str(b_path))
            d_real = os.path.realpath(str(d_path))
            if not spec_real.startswith(root_pfx) or not os.path.normcase(spec_real).startswith(root_pfx_nc):
                raise ValueError("tree2 prefix spec resolves outside allowed_root")
            if not b_real.startswith(root_pfx) or not os.path.normcase(b_real).startswith(root_pfx_nc):
                raise ValueError("tree2 budget receipt resolves outside allowed_root")
            if not d_real.startswith(root_pfx) or not os.path.normcase(d_real).startswith(root_pfx_nc):
                raise ValueError("tree2 draft receipt resolves outside allowed_root")
            reparse_flag = int(getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x0400))
            flags = os.O_RDONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_NOFOLLOW", 0)
            loaded_bufs: dict[str, bytes] = {}
            for key_name, p_real, max_sz in (
                ("spec", spec_real, _MAX_RICHGATE_RECEIPT_BYTES),
                ("budget", b_real, _MAX_RICHGATE_RECEIPT_BYTES),
                ("draft", d_real, _MAX_RICHGATE_RECEIPT_BYTES),
            ):
                if not p_real.startswith(root_pfx) or not os.path.normcase(p_real).startswith(root_pfx_nc):
                    raise ValueError("eval_tree2_budget_prefix input resolves outside allowed_root")
                st_before = os.lstat(p_real)
                if stat.S_ISLNK(st_before.st_mode) or (int(getattr(st_before, "st_file_attributes", 0) or 0) & reparse_flag):
                    raise ValueError("Refusing symlink/reparse input for eval_tree2_budget_prefix")
                if not stat.S_ISREG(st_before.st_mode) or int(st_before.st_size) > max_sz:
                    raise ValueError("Invalid input file for eval_tree2_budget_prefix")
                fd = os.open(p_real, flags)
                try:
                    st_open = os.fstat(fd)
                    if (
                        not stat.S_ISREG(st_open.st_mode)
                        or (st_open.st_dev, st_open.st_ino, st_open.st_size)
                        != (st_before.st_dev, st_before.st_ino, st_before.st_size)
                    ):
                        raise ValueError("Input file changed during open for eval_tree2_budget_prefix")
                    f_sz = int(st_open.st_size)
                    with os.fdopen(fd, "rb", closefd=False) as fh:
                        buf = fh.read(f_sz + 1)
                    if len(buf) != f_sz:
                        raise ValueError("Input file size changed during read for eval_tree2_budget_prefix")
                    loaded_bufs[key_name] = buf
                finally:
                    os.close(fd)

            def _reject_dup_prefix(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
                out_d: dict[str, Any] = {}
                for k, v in pairs:
                    if k in out_d:
                        raise ValueError(f"Duplicate JSON key: {k!r}")
                    out_d[k] = v
                return out_d

            def _strict_loads_prefix(raw_b: bytes) -> Any:
                try:
                    return json.loads(
                        raw_b.decode("utf-8"),
                        object_pairs_hook=_reject_dup_prefix,
                        parse_constant=lambda c: (_ for _ in ()).throw(ValueError(f"Non-finite JSON constant: {c}")),
                    )
                except (UnicodeDecodeError, json.JSONDecodeError, RecursionError):
                    raise ValueError("Malformed JSON payload") from None

            spec_doc = _strict_loads_prefix(loaded_bufs["spec"])
            budget_doc = _strict_loads_prefix(loaded_bufs["budget"])
            draft_doc = _strict_loads_prefix(loaded_bufs["draft"])
            if not isinstance(spec_doc, dict) or not isinstance(spec_doc.get("prefix_ids"), list):
                raise ValueError("tree2 prefix spec must be a JSON object with a 'prefix_ids' list")

            def _req_nonbool_int(val: Any, label_i: str) -> int:
                if isinstance(val, bool) or not isinstance(val, int):
                    raise ValueError(f"{label_i} must be an integer")
                return int(val)

            def _req_finite_float(val: Any, label_f: str) -> float:
                if isinstance(val, bool) or not isinstance(val, (int, float)):
                    raise ValueError(f"{label_f} must be a finite number")
                fv = float(val)
                if not math.isfinite(fv):
                    raise ValueError(f"{label_f} must be finite")
                return fv

            def _parse_succ_map(raw_map: Any) -> dict[Any, list[tuple[int, float]]] | None:
                if raw_map is None:
                    return None
                if not isinstance(raw_map, Mapping):
                    raise ValueError("Successor map must be a JSON object")
                parsed_m: dict[Any, list[tuple[int, float]]] = {}
                for k_str, entries in raw_map.items():
                    if not isinstance(k_str, str) or not isinstance(entries, list):
                        raise ValueError("Successor map entries must map string keys to lists")
                    try:
                        if "," in k_str:
                            a_s, b_s = k_str.split(",", 1)
                            map_key: Any = (int(a_s), int(b_s))
                        else:
                            map_key = int(k_str)
                    except ValueError:
                        raise ValueError("Invalid successor map key") from None
                    parsed_entries: list[tuple[int, float]] = []
                    for pair in entries:
                        if not isinstance(pair, (list, tuple)) or len(pair) != 2:
                            raise ValueError("Successor map entry must be a [token_id, weight] pair")
                        tok_id = _req_nonbool_int(pair[0], "successor token_id")
                        wt = _req_finite_float(pair[1], "successor weight")
                        parsed_entries.append((tok_id, wt))
                    parsed_m[map_key] = parsed_entries
                return parsed_m

            prefix_ids = [_req_nonbool_int(t, "prefix_ids element") for t in spec_doc["prefix_ids"]]
            prefix_res = score_tree2_budget_for_prefix(
                budget_doc,
                draft_doc,
                prefix_ids,
                uni_successors=_parse_succ_map(spec_doc.get("uni_successors")),
                bi_successors=_parse_succ_map(spec_doc.get("bi_successors")),
                skip_successors=_parse_succ_map(spec_doc.get("skip_successors")),
                decl_cue=_req_finite_float(spec_doc.get("decl_cue", 0.0), "decl_cue"),
                temperature=_req_finite_float(
                    spec_doc.get("temperature", args.tree2_budget_temperature), "temperature"
                ),
                overhead_us=_req_finite_float(spec_doc.get("overhead_us", 0.0), "overhead_us"),
                allow_dynamic_greedy=True if args.allow_dynamic_greedy else spec_doc.get("allow_dynamic_greedy"),
            )
            receipt = {
                "kind": "eval_tree2_budget_prefix",
                **prefix_res,
            }
        except OSError as exc:
            msg = exc.strerror or type(exc).__name__
            print(f"error (eval-tree2-budget-prefix): {msg}", file=_sys.stderr)
            return 2
        except ValueError as exc:
            print(f"error (eval-tree2-budget-prefix): {_sanitize_prefix_err(str(exc))}", file=_sys.stderr)
            return 2
    elif args.eval_repopack_decl_carry is not None:
        win_path = Path(args.eval_repopack_decl_carry)
        _assert_no_symlink_or_reparse_chain(win_path, label="repopack windows JSON", allowed_root=root_real)
        win_real = os.path.realpath(str(win_path))
        if not win_real.startswith(root_pfx) or not os.path.normcase(win_real).startswith(root_pfx_nc):
            raise ValueError(f"repopack windows JSON resolves outside {root_real}: {win_path}")
        max_win_bytes = 1 * (1 << 20)
        reparse_flag = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x0400)
        st_before = os.lstat(win_real)
        if stat.S_ISLNK(st_before.st_mode) or (int(getattr(st_before, "st_file_attributes", 0) or 0) & reparse_flag):
            raise ValueError("Refusing symlink/reparse repopack windows JSON")
        if not stat.S_ISREG(st_before.st_mode):
            raise ValueError("repopack windows JSON must be a regular file")
        flags = os.O_RDONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_NOFOLLOW", 0)
        fd = os.open(win_real, flags)
        try:
            st = os.fstat(fd)
            if (
                not stat.S_ISREG(st.st_mode)
                or int(st.st_size) > max_win_bytes
                or (st.st_dev, st.st_ino, st.st_size)
                != (st_before.st_dev, st_before.st_ino, st_before.st_size)
            ):
                raise ValueError("Invalid repopack windows JSON file")
            f_sz = int(st.st_size)
            with os.fdopen(fd, "rb", closefd=False) as fh:
                raw_win = fh.read(f_sz + 1)
            if len(raw_win) != f_sz:
                raise ValueError("repopack windows JSON size changed during read")
        finally:
            os.close(fd)
        def _reject_dup_json_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
            out: dict[str, Any] = {}
            for k, v in pairs:
                if k in out:
                    raise ValueError(f"Duplicate JSON key: {k!r}")
                out[k] = v
            return out

        try:
            spec = json.loads(
                raw_win.decode("utf-8"),
                object_pairs_hook=_reject_dup_json_pairs,
                parse_constant=lambda c: (_ for _ in ()).throw(ValueError(f"Non-finite JSON constant: {c}")),
            )
        except (UnicodeDecodeError, json.JSONDecodeError, RecursionError) as exc:
            raise ValueError(f"Malformed repopack windows JSON: {exc}") from exc
        if not isinstance(spec, dict) or not isinstance(spec.get("files"), list):
            raise ValueError("repopack windows JSON must be an object with a 'files' list")
        files_list: list[tuple[str, str]] = []
        for idx, item in enumerate(spec["files"]):
            if not isinstance(item, (list, tuple)) or len(item) != 2 or not all(isinstance(x, str) for x in item):
                raise ValueError(f"repopack windows files[{idx}] must be [rel_path, text]")
            files_list.append((item[0], item[1]))
        ring_pieces = spec.get("ring_pieces")
        if not isinstance(ring_pieces, list) or not all(isinstance(p, str) for p in ring_pieces):
            raise ValueError("repopack windows JSON requires 'ring_pieces' list of strings")
        piece_to_id: dict[str, int] = {p: i for i, p in enumerate(ring_pieces)}
        explicit_map = spec.get("token_map")
        if isinstance(explicit_map, dict):
            piece_to_id = {str(k): int(v) for k, v in explicit_map.items()}
        pre_tok = spec.get("file_tokens")
        if isinstance(pre_tok, dict):
            pre_map = {str(k): [int(t) for t in v] for k, v in pre_tok.items()}
            text_to_toks: dict[str, list[int]] = {}
            for idx, (rel, text) in enumerate(files_list):
                toks_entry = pre_map.get(rel)
                if toks_entry is None:
                    toks_entry = pre_map.get(str(idx))
                if toks_entry is not None:
                    if text in text_to_toks and text_to_toks[text] != toks_entry:
                        raise ValueError("Conflicting file_tokens for duplicate file text")
                    text_to_toks[text] = toks_entry

            def _tok_fn(text: str) -> list[int]:
                return list(text_to_toks.get(text, ()))
        else:
            def _tok_fn(text: str) -> list[int]:
                return [piece_to_id[ch] for ch in text if ch in piece_to_id]
        carry_res = eval_repopack_decl_carry(
            files_list,
            _tok_fn,
            ring_pieces=ring_pieces,
            mode=str(spec.get("mode", "carry_repo_pack")),
            capacity=int(spec.get("capacity", 8192)),
            file_sep_id=int(spec.get("file_sep_id", DECL_RING_FILE_SEP_ID)),
        )
        receipt = {
            "kind": "eval_repopack_decl_carry",
            **carry_res,
        }
    print(json.dumps(receipt, indent=2, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
