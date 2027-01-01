"""Prepare the 3-family Option B Stage 2 annealing bundle (50% AST-FIM code replay / 35% instruct / 15% tool-chat).

Strictly CPU-only (forces CUDA_VISIBLE_DEVICES=-1) and dry-run by default (pass ``--execute`` to materialize files).

Fail-closed decontamination guarantees:
  - ``--base-proof`` is REQUIRED and must pass strict zero-hit checks and cryptographically bind to
    ``--pretrain-shard-dir`` (which is also verified via ``verify_manifest`` against ``--tokenizer-dir``).
  - At least one ``--eval-path`` is REQUIRED, every supplied path must exist and yield readable ``.jsonl``/``.json``/
    ``.txt`` eval files, and every instruct/tool row is checked per-segment and full-text against parsed eval prompts,
    solutions, and tests (exact normalized match, short-prompt substring match, and 13-word n-gram overlap).

Outputs inside ``--out-dir`` (new or empty):
  - ``pretrain_v4_fim/``: regular-file copy of verified frozen pretrain shards + ``build_ast_spans`` ``.astb``
    sidecars + ``manifest.json`` with ``sidecars.ast`` pinned by SHA-256 (never mutates the frozen source pretrain dir).
  - ``opencode_instruct/``: ``midtrain-structured`` shards + ``.lossmask.bin`` (assistant-only supervision) built via
    ``build_midtrain_shards`` after fail-closed decontamination against held-out eval suites.
  - ``tool_chat_test/``: ``midtrain-structured`` shards + ``.lossmask.bin`` for tool-use / code-explanation / tests.
  - ``stage2_families.json``: relative-path family spec with exact 0.50 / 0.35 / 0.15 weights and per-family
    ``fim_rate`` / ``fim_mode`` / ``loss_mask_sidecar`` overrides consumed by ``train_lm --data-families`` and
    ``orrery_cloud_train.py stage --data-families``.
  - ``DECONTAMINATION-PROOF-STAGE2.json``: combined proof (``blocked_hits == 0``, ``eval_sources_checked_count >= 1``)
    bound to all 3 families by both ``family_manifest_sha256`` and per-file ``sha256`` entries.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import shutil
import sys
import warnings
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["HIP_VISIBLE_DEVICES"] = "-1"

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent.parent
for _p in (str(REPO_ROOT), str(HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import build_ast_spans  # noqa: E402
import build_midtrain_shards  # noqa: E402
from build_midtrain_shards import Segment  # noqa: E402
from orrery import formats  # noqa: E402

# Fixed tok32k_ml_v2 special token IDs (never change without matching tokenizer.json).
# Orrery runtime format v1 (`orrery/formats.py`): ChatML with text role headers
# (`<|im_start|>system\n`, `<|im_start|>user\n`, `<|im_start|>assistant\n`), tool
# outputs inside `user` turns (`<tool_response>...</tool_response>`), and native
# `<think>`/`</think>` (ids 20/21). Legacy role ids 6..9 are never emitted.
ID_EOS = 2
ID_IM_START = 4
ID_IM_END = 5
ID_LEGACY_SYSTEM = 6
ID_LEGACY_USER = 7
ID_LEGACY_ASSISTANT = 8
ID_LEGACY_TOOL = 9
ID_REPO_NAME = 14
ID_FILE_SEP = 15
ID_TOOL_CALL = 16
ID_TOOL_CALL_END = 17
ID_TOOL_RESPONSE = 18
ID_TOOL_RESPONSE_END = 19
ID_THINK = 20
ID_THINK_END = 21

_LEGACY_ROLE_ID_TO_NAME: dict[int, str] = {
    ID_LEGACY_SYSTEM: "system",
    ID_LEGACY_USER: "user",
    ID_LEGACY_ASSISTANT: "assistant",
    ID_LEGACY_TOOL: "user",  # Orrery v1 wraps <tool_response> inside a user turn
}
_VALID_CHAT_ROLES: frozenset[str] = frozenset({"system", "user", "assistant", "tool"})
_FAMILY_NAME_RE = re.compile(r"^[A-Za-z0-9_-]+$")
_LEADING_THINK_RE = re.compile(r"^\s*<think>(.*?)</think>(\s*)", re.DOTALL)
_TOOL_CALL_BLOCK_RE = re.compile(r"<tool_call>(.*?)</tool_call>", re.DOTALL)
_TOOL_CALL_TAG_RE = re.compile(r"(</?tool_call>)")
MISSING_TOOL_SCHEMA_STATS: dict[str, int] = {"warned": 0, "rejected": 0}

DEFAULT_WEIGHTS: dict[str, float] = {
    "pretrain_v4_fim": 0.50,
    "opencode_instruct": 0.35,
    "tool_chat_test": 0.15,
}

_WS_RE = re.compile(r"\s+")
_WORD_RE = re.compile(r"[A-Za-z0-9_]+")
_SUPPORTED_EVAL_SUFFIXES = frozenset({".jsonl", ".json", ".txt"})
_HASH_PRIME_U64 = np.uint64(0x9E3779B185EBCA87)
_MASK64 = (1 << 64) - 1
_WORD_HASH_CACHE: dict[str, int] = {}
_EVAL_META_KEYS = frozenset(
    {
        "id",
        "task_id",
        "entry_point",
        "language",
        "lang",
        "path",
        "file",
        "filename",
        "sha256",
        "source",
        "category",
        "difficulty",
        "dataset",
        "split",
        "license",
        "schema",
        "timestamp_utc",
        "version",
        "url",
        "system",
    }
)


@dataclass(frozen=True)
class EvalFingerprintIndex:
    """Compact, vectorized held-out eval fingerprint index (exact norms + sorted uint64 N-grams + indexed short norms)."""

    exact_norms: frozenset[str]
    ngram_hashes: np.ndarray  # sorted unique uint64 array
    short_by_prefix4: dict[int, tuple[str, ...]]
    short_by_word1: dict[str, tuple[str, ...]]  # short norms with 1..3 words indexed by first word
    short_fallback: tuple[str, ...]  # short norms with 0 word tokens (punctuation-only)
    checked_evals: tuple[str, ...]
    ngram_n: int = 13


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _norm_text(text: str) -> str:
    return _WS_RE.sub(" ", text).strip().lower()


def _word_hash_u64(word: str) -> int:
    h = _WORD_HASH_CACHE.get(word)
    if h is None:
        h = int.from_bytes(hashlib.blake2b(word.encode("utf-8"), digest_size=8).digest(), "little")
        if len(_WORD_HASH_CACHE) < 1_000_000:
            _WORD_HASH_CACHE[word] = h
    return h


def _word_ngram_hashes_u64(words: list[str], n: int = 13) -> np.ndarray:
    """Vectorized 64-bit polynomial hashes for all N-word windows in ``words``."""
    m = len(words)
    if m < n:
        return np.empty(0, dtype=np.uint64)
    arr = np.fromiter((_word_hash_u64(w) for w in words), dtype=np.uint64, count=m)
    span = m - n + 1
    with np.errstate(over="ignore"):
        h = arr[:span].copy()
        p = _HASH_PRIME_U64
        for k in range(1, n):
            h = h * p + arr[k : span + k]
    return h


def _word_ngrams(text: str, n: int = 13) -> set[tuple[str, ...]]:
    words = _WORD_RE.findall(text.lower())
    if len(words) < n:
        return set()
    return {tuple(words[i : i + n]) for i in range(len(words) - n + 1)}


def _extract_eval_texts(value: Any, out: list[str], *, key_hint: str = "") -> None:
    """Recursively extract eval prompt/code/test strings from parsed ``.json`` / ``.jsonl`` payloads."""
    if isinstance(value, str):
        if key_hint.lower() in _EVAL_META_KEYS:
            return
        stripped = value.strip()
        if len(stripped) >= 20:
            out.append(stripped)
        return
    if isinstance(value, Mapping):
        if str(value.get("role") or "").lower() == "system":
            return
        for k, v in value.items():
            _extract_eval_texts(v, out, key_hint=str(k))
        return
    if isinstance(value, list):
        for item in value:
            _extract_eval_texts(item, out, key_hint=key_hint)


def _verify_strict_proof(proof: Any, proof_path: Path) -> dict[str, Any]:
    """Fail-closed validation of a decontamination proof JSON object (rejects bools, non-zero hits, zero evals)."""
    if not isinstance(proof, dict) or "blocked_hits" not in proof:
        raise ValueError(f"Malformed decontamination proof at {proof_path}: missing 'blocked_hits'")
    raw_hits = proof["blocked_hits"]
    if isinstance(raw_hits, bool) or not isinstance(raw_hits, int) or raw_hits != 0:
        raise ValueError(f"Decontamination proof {proof_path} failed: blocked_hits={raw_hits!r} != 0")
    if "eval_sources_checked_count" in proof or proof.get("schema") == "orrery-zero-decontamination-proof-v2":
        raw_cnt = proof.get("eval_sources_checked_count")
        if isinstance(raw_cnt, bool) or not isinstance(raw_cnt, int) or raw_cnt <= 0:
            raise ValueError(
                f"Decontamination proof {proof_path} failed: eval_sources_checked_count={raw_cnt!r} must be >= 1"
            )
    cpt_audit = proof.get("cpt_sample_audit")
    if isinstance(cpt_audit, dict) and "blocked_hits" in cpt_audit:
        cpt_hits = cpt_audit["blocked_hits"]
        if isinstance(cpt_hits, bool) or not isinstance(cpt_hits, int) or cpt_hits != 0:
            raise ValueError(
                f"Decontamination proof {proof_path} failed: cpt_sample_audit blocked_hits={cpt_hits!r} != 0"
            )
    files_section = proof.get("files")
    if isinstance(files_section, dict):
        for fname, meta in files_section.items():
            if isinstance(meta, dict) and "blocked_hits" in meta:
                fhits = meta["blocked_hits"]
                if isinstance(fhits, bool) or not isinstance(fhits, int) or fhits != 0:
                    raise ValueError(
                        f"Decontamination proof {proof_path} failed: file {fname!r} blocked_hits={fhits!r} != 0"
                    )
    return proof


def _verify_base_proof_binding(
    base_proof: Mapping[str, Any],
    base_proof_path: Path,
    src_manifest: Mapping[str, Any],
    src_manifest_sha: str,
    shard_records: Sequence[Mapping[str, Any]],
) -> str:
    """Require ``base_proof`` to cryptographically bind to ``pretrain_shard_dir`` (by manifest SHA or every shard SHA)."""
    subset = src_manifest.get("full_stage")
    if not isinstance(subset, Mapping):
        subset = src_manifest.get("subset")
    effective_sha = str(subset.get("source_manifest_sha256")) if isinstance(subset, Mapping) else src_manifest_sha
    if base_proof.get("data_manifest_sha256") in (src_manifest_sha, effective_sha):
        return "data_manifest_sha256"
    fam_map = base_proof.get("family_manifest_sha256")
    if isinstance(fam_map, Mapping) and any(v in (src_manifest_sha, effective_sha) for v in fam_map.values()):
        return "family_manifest_sha256"
    needed = {str(r.get("sha256")) for r in shard_records if r.get("sha256")}
    files = base_proof.get("files")
    covered = (
        {str(m.get("sha256")) for m in files.values() if isinstance(m, Mapping) and m.get("sha256")}
        if isinstance(files, Mapping)
        else set()
    )
    if needed and needed <= covered:
        return "per-file-sha256"
    raise ValueError(
        f"Base decontamination proof {base_proof_path} is not bound to pretrain source manifest "
        f"(sha256={src_manifest_sha}): neither data_manifest_sha256 nor per-file SHA-256 entries cover all "
        f"{len(needed)} copied pretrain shard(s)."
    )


def load_eval_fingerprints(
    eval_paths: Sequence[Path], *, ngram_n: int = 13
) -> EvalFingerprintIndex:
    """Collect exact normalized texts, sorted uint64 N-gram hashes, and 4-word-indexed short norms from held-out eval files.

    Fails closed if ``eval_paths`` is empty, any path is missing/unsupported, any JSON is malformed, or zero
    usable fingerprints are loaded. Skips directory-level ``manifest.json`` catalog files when scanning an eval dir.
    """
    if not eval_paths:
        raise ValueError("At least one --eval-path is required for fail-closed Stage 2 decontamination")

    exact_norms: set[str] = set()
    ngram_chunks: list[np.ndarray] = []
    short_prefix_buckets: dict[int, list[str]] = {}
    short_word1_buckets: dict[str, list[str]] = {}
    short_fallback_set: set[str] = set()
    checked: list[str] = []

    for raw_p in eval_paths:
        p = Path(raw_p)
        if not p.exists():
            raise FileNotFoundError(f"Missing held-out eval path: {p}")
        if p.is_dir():
            files = sorted(
                f
                for f in p.rglob("*")
                if f.is_file()
                and f.suffix.lower() in _SUPPORTED_EVAL_SUFFIXES
                and not (f.parent == p and f.name.lower() == "manifest.json")
            )
            if not files:
                raise ValueError(f"Eval directory {p} contains no supported eval files ({sorted(_SUPPORTED_EVAL_SUFFIXES)})")
            labels = [f"{p.name}/{f.relative_to(p).as_posix()}" for f in files]
        elif p.is_file():
            if p.suffix.lower() not in _SUPPORTED_EVAL_SUFFIXES:
                raise ValueError(
                    f"Unsupported eval file extension for {p}: expected one of {sorted(_SUPPORTED_EVAL_SUFFIXES)}"
                )
            files = [p]
            labels = [p.name]
        else:
            raise ValueError(f"Eval path is neither a file nor a directory: {p}")

        for f, label in zip(files, labels):
            checked.append(label)
            txt = f.read_text(encoding="utf-8", errors="replace")
            extracted: list[str] = []
            suf = f.suffix.lower()
            if suf == ".jsonl":
                for line_no, line in enumerate(txt.splitlines(), start=1):
                    if not line.strip():
                        continue
                    try:
                        obj = json.loads(line)
                    except json.JSONDecodeError as exc:
                        raise ValueError(f"Malformed JSONL in eval file {f}:{line_no}: {exc}") from None
                    _extract_eval_texts(obj, extracted)
            elif suf == ".json":
                try:
                    obj = json.loads(txt)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"Malformed JSON in eval file {f}: {exc}") from None
                _extract_eval_texts(obj, extracted)
            else:
                if len(txt.strip()) >= 20:
                    extracted.append(txt.strip())
                for line in txt.splitlines():
                    if len(line.strip()) >= 24:
                        extracted.append(line.strip())

            file_hashes: list[np.ndarray] = []
            for val in extracted:
                norm = _norm_text(val)
                if len(norm) >= 20:
                    exact_norms.add(norm)
                words = _WORD_RE.findall(norm)
                if len(words) >= ngram_n:
                    file_hashes.append(_word_ngram_hashes_u64(words, ngram_n))
                elif len(norm) >= 40 and len(words) >= 6:
                    # Short held-out prompts (6..12 words, >= 40 chars): index by 4-word prefix hash for O(words) lookup.
                    # Shorter (<40 char / <6 word) prompts are still caught via O(1) exact segment matching (`exact_norms`),
                    # avoiding false-positive substring drops on generic phrases like "You are a helpful assistant".
                    p4 = int(_word_ngram_hashes_u64(words[:4], 4)[0])
                    bucket = short_prefix_buckets.setdefault(p4, [])
                    if norm not in bucket:
                        bucket.append(norm)
            if file_hashes:
                ngram_chunks.append(np.unique(np.concatenate(file_hashes)))

    unique_checked = tuple(sorted(set(checked)))
    ngram_hashes = np.unique(np.concatenate(ngram_chunks)) if ngram_chunks else np.empty(0, dtype=np.uint64)
    short_by_prefix4 = {k: tuple(v) for k, v in short_prefix_buckets.items()}
    short_by_word1 = {k: tuple(v) for k, v in short_word1_buckets.items()}
    short_fallback = tuple(sorted(short_fallback_set))

    if not unique_checked or (
        not exact_norms and ngram_hashes.size == 0 and not short_by_prefix4 and not short_by_word1 and not short_fallback
    ):
        raise ValueError(
            f"Loaded zero usable eval fingerprints from --eval-path ({[str(p) for p in eval_paths]}); refusing fail-open build."
        )
    return EvalFingerprintIndex(
        exact_norms=frozenset(exact_norms),
        ngram_hashes=ngram_hashes,
        short_by_prefix4=short_by_prefix4,
        short_by_word1=short_by_word1,
        short_fallback=short_fallback,
        checked_evals=unique_checked,
        ngram_n=ngram_n,
    )


def _has_sorted_u64_hit(sorted_ref: np.ndarray, query: np.ndarray) -> bool:
    if sorted_ref.size == 0 or query.size == 0:
        return False
    idx = np.searchsorted(sorted_ref, query)
    valid = idx < sorted_ref.size
    if not np.any(valid):
        return False
    return bool(np.any(sorted_ref[idx[valid]] == query[valid]))


def is_contaminated_text(
    text: str,
    index: EvalFingerprintIndex,
) -> bool:
    """True when ``text`` matches any held-out prompt/solution by exact match, 4-word-indexed short substring, or N-gram."""
    norm = _norm_text(text)
    if not norm:
        return False
    if norm in index.exact_norms:
        return True
    if index.short_fallback and any(sn in norm for sn in index.short_fallback):
        return True
    words = _WORD_RE.findall(norm)
    if index.ngram_hashes.size > 0 and len(words) >= index.ngram_n:
        q = _word_ngram_hashes_u64(words, index.ngram_n)
        if _has_sorted_u64_hit(index.ngram_hashes, q):
            return True
    if index.short_by_word1 and words:
        w1_lookup = index.short_by_word1
        for w in set(words):
            cands = w1_lookup.get(w)
            if cands is not None and any(sn in norm for sn in cands):
                return True
    if index.short_by_prefix4 and len(words) >= 4:
        p4s = _word_ngram_hashes_u64(words, 4)
        lookup = index.short_by_prefix4
        for h4 in p4s.tolist():
            cands = lookup.get(h4)
            if cands is not None and any(sn in norm for sn in cands):
                return True
    return False


def is_contaminated_segments(
    segs: Sequence[Segment],
    index: EvalFingerprintIndex,
) -> bool:
    """Check every individual segment text AND the joined full text for held-out eval contamination."""
    for s in segs:
        if s.text and is_contaminated_text(s.text, index):
            return True
    full_text = "\n".join(s.text for s in segs if s.text)
    return is_contaminated_text(full_text, index)


def _split_inline_protocol_tags(text: str, *, supervised: bool) -> list[Segment]:
    """Convert ONLY structurally valid, balanced protocol blocks into special_id Segments.

    Preserves literal mentions of `<think>`/`<tool_call>` inside ordinary code/regex/docstrings
    as plain text (so unbalanced or non-JSON mentions never corrupt special token invariants).
      - Leading `<think>...</think>` at the very start of an assistant turn -> IDs 20/21.
      - Balanced `<tool_call>{JSON with "name"}</tool_call>` blocks -> IDs 16/17.
    """
    if not text:
        return []
    out: list[Segment] = []
    rest = text

    # 1. Optional leading balanced <think>...</think> block only at start of assistant turn.
    m_think = _LEADING_THINK_RE.match(rest)
    if m_think:
        body_think = m_think.group(1)
        ws_after = m_think.group(2)
        # Do not convert if the inner body itself contains stray <think> tags (literal discussion).
        if "<think>" not in body_think:
            out.append(Segment("", ID_THINK, supervised=supervised))
            if body_think:
                out.append(Segment(body_think, None, supervised=supervised))
            out.append(Segment("", ID_THINK_END, supervised=supervised))
            if ws_after:
                out.append(Segment(ws_after, None, supervised=supervised))
            rest = rest[m_think.end():]

    # 2. Balanced <tool_call>...</tool_call> blocks whose payload parses as a valid JSON dict with "name".
    pos = 0
    for m_tc in _TOOL_CALL_BLOCK_RE.finditer(rest):
        raw_inner = m_tc.group(1)
        try:
            parsed = json.loads(raw_inner.strip())
        except json.JSONDecodeError:
            continue
        if not isinstance(parsed, dict) or not isinstance(parsed.get("name"), str) or not parsed["name"].strip():
            continue
        if m_tc.start() > pos:
            out.append(Segment(rest[pos : m_tc.start()], None, supervised=supervised))
        out.append(Segment("", ID_TOOL_CALL, supervised=supervised))
        if raw_inner:
            out.append(Segment(raw_inner, None, supervised=supervised))
        out.append(Segment("", ID_TOOL_CALL_END, supervised=supervised))
        pos = m_tc.end()
    if pos < len(rest):
        out.append(Segment(rest[pos:], None, supervised=supervised))
    return out


def normalize_segments_to_chatml_v1(segs: Sequence[Segment]) -> list[Segment]:
    """Upgrade any legacy role-id segments (6..9) to Orrery runtime format v1 (`orrery/formats.py`).

    Guarantees:
      - Zero legacy role token IDs (`6, 7, 8, 9`) survive into shards (refuses stray IDs 6..9 not after `<|im_start|>`).
      - Role headers are plain text (`system\\n`, `user\\n`, `assistant\\n`) with `supervised=False`.
      - Legacy `<|tool|>` role headers (`<|im_start|><|tool|>...`) become `user\\n` turns while passing
        existing `<tool_response>`/`</tool_response>` segments (IDs 18/19) through, matching `formats.CHAT_TEMPLATE_JINJA`.
      - Already-v1 `assistant\\n` headers are forced to `supervised=False`; non-chat docs pass through cleanly.
    """
    out: list[Segment] = []
    i = 0
    n = len(segs)
    while i < n:
        cur = segs[i]
        if cur.special_id == ID_IM_START and i + 1 < n and segs[i + 1].special_id in _LEGACY_ROLE_ID_TO_NAME:
            role_id = int(segs[i + 1].special_id)
            role_name = _LEGACY_ROLE_ID_TO_NAME[role_id]
            out.append(Segment("", ID_IM_START, supervised=False))
            # Always emit `<role>\n` unsupervised even if followed directly by a special_id segment.
            out.append(Segment(role_name + "\n", None, supervised=False))
            if i + 2 < n and segs[i + 2].special_id is None and segs[i + 2].text.startswith("\n"):
                nxt = segs[i + 2]
                rem = nxt.text[1:]
                if rem:
                    out.append(Segment(rem, None, supervised=nxt.supervised))
                i += 3
            else:
                i += 2
            continue
        if cur.special_id in _LEGACY_ROLE_ID_TO_NAME:
            raise ValueError(
                f"Stray legacy role token special_id={cur.special_id} not preceded by <|im_start|> (4); "
                "use <think> (20) / </think> (21) for reasoning and <|im_start|>user\\n<tool_response> for tool turns."
            )
        # Demote already-v1 `<|im_start|>assistant\n` header if marked supervised=True, or peel supervised `\n`.
        if cur.special_id == ID_IM_START and i + 1 < n and segs[i + 1].special_id is None:
            nxt_txt = segs[i + 1].text
            if nxt_txt == "assistant\n" and segs[i + 1].supervised:
                out.append(Segment("", ID_IM_START, supervised=False))
                out.append(Segment("assistant\n", None, supervised=False))
                i += 2
                continue
            if (
                nxt_txt == "assistant"
                and i + 2 < n
                and segs[i + 2].special_id is None
                and segs[i + 2].text.startswith("\n")
                and segs[i + 2].supervised
            ):
                out.append(Segment("", ID_IM_START, supervised=False))
                out.append(Segment("assistant\n", None, supervised=False))
                rem = segs[i + 2].text[1:]
                if rem:
                    out.append(Segment(rem, None, supervised=True))
                i += 3
                continue
        out.append(cur)
        i += 1
    return out


def parse_row_tools(row: Mapping[str, Any]) -> list[Any] | None:
    """Return the row's tools list, or ``None`` when the key is absent.

    ``tools`` may be a list or a JSON string of a list. Any other present value raises ``ValueError``.
    """
    if "tools" not in row:
        return None
    tools = row["tools"]
    if isinstance(tools, str):
        try:
            tools = json.loads(tools)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Row 'tools' JSON string is invalid: {exc}") from exc
    if not isinstance(tools, list):
        raise ValueError("Row 'tools' must be a list or a JSON string of a list")
    for i, tool in enumerate(tools):
        if not isinstance(tool, Mapping):
            raise ValueError(f"Row 'tools'[{i}] must be an object")
    return tools


def _split_unsupervised_tool_call_tags(text: str) -> list[Segment]:
    """Emit footer / instruction ``<tool_call>`` tags as special ids 16/17; surrounding text stays literal."""
    if not text:
        return []
    out: list[Segment] = []
    for part in _TOOL_CALL_TAG_RE.split(text):
        if not part:
            continue
        if part == formats.TOOL_CALL_OPEN:
            out.append(Segment("", ID_TOOL_CALL, supervised=False))
        elif part == formats.TOOL_CALL_CLOSE:
            out.append(Segment("", ID_TOOL_CALL_END, supervised=False))
        else:
            out.append(Segment(part, None, supervised=False))
    return out


def _system_body_from_template(messages: Sequence[Mapping[str, str]], tools: Sequence[Any]) -> str:
    """System-turn body as the eval chat template renders it with ``tools=``."""
    rendered = formats.render_v1_chat_template(messages, tools=tools, add_generation_prompt=False)
    start = formats.IM_START + "system\n"
    if not rendered.startswith(start):
        raise ValueError("chat template did not emit a system turn for declared tools")
    end = rendered.find(formats.IM_END, len(start))
    if end < 0:
        raise ValueError("chat template system turn is missing <|im_end|>")
    return rendered[len(start) : end]


def _joined_segment_text(segs: Sequence[Segment]) -> str:
    parts: list[str] = []
    for s in segs:
        if s.special_id == ID_TOOL_CALL:
            parts.append(formats.TOOL_CALL_OPEN)
        elif s.special_id == ID_TOOL_CALL_END:
            parts.append(formats.TOOL_CALL_CLOSE)
        elif s.special_id is None and s.text:
            parts.append(s.text)
    return "".join(parts)


def _inject_tools_into_messages(messages: list[dict[str, str]], tools: Sequence[Any]) -> list[dict[str, str]]:
    """Append or prepend the canonical tools block so the packed system turn matches the eval template."""
    if not tools:
        return messages
    block = formats.render_tools_block(tools)
    out = [dict(m) for m in messages]
    if out and out[0]["role"] == "system":
        content = out[0]["content"]
        if block in content:
            return out
        if "<tools>" in content or "</tools>" in content:
            raise ValueError("Row system turn contains a conflicting <tools> block")
        out[0]["content"] = _system_body_from_template(out, tools)
        return out
    body = _system_body_from_template(out, tools)
    return [{"role": "system", "content": body}, *out]


def _first_system_span(segs: Sequence[Segment]) -> tuple[int, int] | None:
    """Return ``(start, end)`` of the first system turn, covering header through the trailing newline."""
    i = 0
    n = len(segs)
    while i < n:
        if segs[i].special_id == ID_IM_START and i + 1 < n and segs[i + 1].text.startswith("system"):
            j = i + 2
            while j < n and segs[j].special_id != ID_IM_END:
                j += 1
            if j < n:
                end = j + 1
                if end < n and segs[end].special_id is None and segs[end].text == "\n":
                    end += 1
                return i, end
        i += 1
    return None


def _system_turn_segments(body: str) -> list[Segment]:
    return [
        Segment("", ID_IM_START, supervised=False),
        Segment("system\n", None, supervised=False),
        *_split_unsupervised_tool_call_tags(body),
        Segment("", ID_IM_END, supervised=False),
        Segment("\n", None, supervised=False),
    ]


def _inject_tools_into_segments(segs: list[Segment], tools: Sequence[Any]) -> list[Segment]:
    if not tools:
        return segs
    block = formats.render_tools_block(tools)
    span = _first_system_span(segs)
    if span is not None:
        start, end = span
        content_segs = segs[start + 2 : end]
        # Drop the closing <|im_end|> and optional trailing newline from the content slice.
        trimmed: list[Segment] = []
        for s in content_segs:
            if s.special_id == ID_IM_END:
                break
            trimmed.append(s)
        content = _joined_segment_text(trimmed)
        if block in content:
            return segs
        if "<tools>" in content or "</tools>" in content:
            raise ValueError("Row system turn contains a conflicting <tools> block")
        body = _system_body_from_template([{"role": "system", "content": content}], tools)
        return [*segs[:start], *_system_turn_segments(body), *segs[end:]]
    body = _system_body_from_template([], tools)
    return [*_system_turn_segments(body), *segs]


def _row_has_supervised_tool_call(segs: Sequence[Segment]) -> bool:
    return any(s.supervised and s.special_id == ID_TOOL_CALL for s in segs)


def _note_missing_tool_schemas(segs: Sequence[Segment], tools: Sequence[Any] | None, *, reject: bool) -> None:
    if tools:
        return
    if not _row_has_supervised_tool_call(segs):
        return
    if reject:
        MISSING_TOOL_SCHEMA_STATS["rejected"] += 1
        raise ValueError("Row has a supervised <tool_call> but no tool schemas")
    MISSING_TOOL_SCHEMA_STATS["warned"] += 1
    warnings.warn(
        "Row has a supervised <tool_call> but no tool schemas; packing without a canonical <tools> block",
        stacklevel=3,
    )


def row_to_segments(
    row: Mapping[str, Any],
    *,
    reject_missing_tool_schemas: bool = False,
) -> list[Segment]:
    """Convert an instruct / chat / tool-dialogue JSONL row into canonical Orrery v1 ``Segment`` items."""
    meta = row.get("meta")
    if isinstance(meta, Mapping) and meta.get("source") == "compiled_pairs" and meta.get("split") != "train":
        raise ValueError(f"compiled_pairs document with meta.split={meta.get('split')!r} refused (only 'train' may be sharded)")
    tools = parse_row_tools(row)
    if "segments" in row and isinstance(row["segments"], list):
        segs_raw = [
            Segment(str(s.get("text", "")), s.get("special_id"), bool(s.get("supervised", True)))
            for s in row["segments"]
            if isinstance(s, Mapping)
        ]
        if not segs_raw:
            raise ValueError("Row 'segments' list is empty")
        segs_v1 = normalize_segments_to_chatml_v1(segs_raw)
        if tools:
            segs_v1 = _inject_tools_into_segments(segs_v1, tools)
        if not any(s.supervised and (bool(s.text) or s.special_id is not None) for s in segs_v1):
            raise ValueError("Row 'segments' has no non-empty supervised segment")
        _note_missing_tool_schemas(segs_v1, tools, reject=reject_missing_tool_schemas)
        return segs_v1

    messages: list[dict[str, str]] = []
    if isinstance(row.get("messages"), list):
        for m in row["messages"]:
            if isinstance(m, Mapping) and m.get("role") and m.get("content") is not None:
                messages.append({"role": str(m["role"]).lower().strip(), "content": str(m["content"])})
        resp = row.get("response")
        if isinstance(resp, str) and resp.strip():
            if not messages or messages[-1]["role"] != "assistant":
                messages.append({"role": "assistant", "content": resp})
    else:
        prompt = row.get("prompt") or row.get("instruction") or row.get("input") or ""
        response = row.get("response") or row.get("output") or row.get("solution") or ""
        sys_msg = row.get("system")
        if isinstance(sys_msg, str) and sys_msg.strip():
            messages.append({"role": "system", "content": sys_msg})
        if isinstance(prompt, str) and prompt.strip():
            messages.append({"role": "user", "content": prompt})
        if isinstance(response, str) and response.strip():
            messages.append({"role": "assistant", "content": response})

    if not messages:
        raise ValueError("Row produced no chat/instruct messages")

    if tools:
        messages = _inject_tools_into_messages(messages, tools)

    segs: list[Segment] = []
    has_supervised = False
    idx = 0
    total_msgs = len(messages)
    while idx < total_msgs:
        m = messages[idx]
        role = m["role"]
        if role not in _VALID_CHAT_ROLES:
            raise ValueError(f"Unsupported message role {role!r}; expected one of {sorted(_VALID_CHAT_ROLES)}")
        if role == "tool":
            # Group consecutive tool messages into a single `<|im_start|>user` turn matching formats.CHAT_TEMPLATE_JINJA.
            segs.append(Segment("", ID_IM_START, supervised=False))
            segs.append(Segment("user", None, supervised=False))
            while idx < total_msgs and messages[idx]["role"] == "tool":
                t_body = messages[idx]["content"].strip()
                segs.append(Segment("\n", None, supervised=False))
                segs.append(Segment("", ID_TOOL_RESPONSE, supervised=False))
                segs.append(Segment("\n" + t_body + "\n", None, supervised=False))
                segs.append(Segment("", ID_TOOL_RESPONSE_END, supervised=False))
                idx += 1
            segs.append(Segment("", ID_IM_END, supervised=False))
            segs.append(Segment("\n", None, supervised=False))
            continue

        content = m["content"]
        sup = role == "assistant"
        if sup and content:
            has_supervised = True
        segs.append(Segment("", ID_IM_START, supervised=False))
        if sup:
            segs.append(Segment("assistant\n", None, supervised=False))
            segs.extend(_split_inline_protocol_tags(content, supervised=True))
            segs.append(Segment("", ID_IM_END, supervised=True))
        else:
            segs.append(Segment(f"{role}\n", None, supervised=False))
            if tools and role == "system":
                segs.extend(_split_unsupervised_tool_call_tags(content))
            else:
                segs.append(Segment(content, None, supervised=False))
            segs.append(Segment("", ID_IM_END, supervised=False))
        segs.append(Segment("\n", None, supervised=False))
        idx += 1

    if not has_supervised:
        raise ValueError("Row has no non-empty assistant turn to supervise")
    _note_missing_tool_schemas(segs, tools, reject=reject_missing_tool_schemas)
    return segs


def _read_and_filter_jsonl(
    paths: Sequence[Path],
    eval_index: EvalFingerprintIndex,
    *,
    val_mod: int = 50,
    max_rows: int | None = None,
    reject_missing_tool_schemas: bool = False,
) -> tuple[list[list[Segment]], list[list[Segment]], dict[str, int]]:
    """Read JSONL rows, drop any eval-contaminated rows, and split deterministically into train/val segment lists."""
    train_docs: list[list[Segment]] = []
    val_docs: list[list[Segment]] = []
    stats = {"seen": 0, "kept": 0, "dropped_contaminated": 0, "dropped_invalid": 0, "missing_tool_schemas": 0}
    reached_limit = False
    for p in paths:
        if reached_limit:
            break
        with Path(p).open("r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                if not line.strip():
                    continue
                if max_rows is not None and stats["kept"] >= max_rows:
                    reached_limit = True
                    break
                stats["seen"] += 1
                try:
                    row = json.loads(line)
                    if not isinstance(row, Mapping):
                        stats["dropped_invalid"] += 1
                        continue
                    before_missing = MISSING_TOOL_SCHEMA_STATS["warned"] + MISSING_TOOL_SCHEMA_STATS["rejected"]
                    segs = row_to_segments(row, reject_missing_tool_schemas=reject_missing_tool_schemas)
                    if MISSING_TOOL_SCHEMA_STATS["warned"] + MISSING_TOOL_SCHEMA_STATS["rejected"] > before_missing:
                        stats["missing_tool_schemas"] += 1
                except (json.JSONDecodeError, ValueError):
                    stats["dropped_invalid"] += 1
                    continue
                if is_contaminated_segments(segs, eval_index):
                    stats["dropped_contaminated"] += 1
                    continue
                full_text = "\n".join(s.text for s in segs if s.text)
                digest = int(hashlib.sha256(full_text.encode("utf-8")).hexdigest()[:8], 16)
                if val_mod > 1 and (digest % val_mod == 0):
                    val_docs.append(segs)
                else:
                    train_docs.append(segs)
                stats["kept"] += 1
    # Guarantee at least 1 val doc when kept >= 2 so build_midtrain_shards never fails on small inputs.
    if not val_docs and len(train_docs) >= 2:
        val_docs.append(train_docs.pop())
    return train_docs, val_docs, stats


def _build_streaming_midtrain_family(
    *,
    out_dir: Path,
    jsonl_paths: Sequence[Path],
    eval_index: EvalFingerprintIndex,
    encode_fn: Callable[[Sequence[str]], list[list[int]]],
    tokenizer_json_sha256: str,
    tokenizer_dir_rel: str,
    vocab_size: int,
    shard_tokens: int = 25_000_000,
    val_mod: int = 200,
    encode_batch_docs: int = 4096,
    max_rows: int | None = None,
    doc_start_id: int = build_midtrain_shards.DEFAULT_DOC_START_ID,
    eos_id: int = build_midtrain_shards.DEFAULT_EOS_ID,
    progress_label: str = "",
    reject_missing_tool_schemas: bool = False,
) -> tuple[dict[str, Any], dict[str, int]]:
    """Stream-filter and shard JSONL rows into ``midtrain-structured`` + ``.lossmask.bin`` with bounded RAM (~200 MB)."""
    out = Path(out_dir)
    if out.exists() and any(out.iterdir()):
        raise ValueError(f"{out} is not empty; mid-train shards go to a new directory")
    if shard_tokens < 1:
        raise ValueError("shard_tokens must be >= 1")
    out.mkdir(parents=True, exist_ok=True)

    stats = {"seen": 0, "kept": 0, "dropped_contaminated": 0, "dropped_invalid": 0, "missing_tool_schemas": 0}
    train_buf: list[tuple[np.ndarray, np.ndarray]] = []
    train_buf_tokens = 0
    val_buf: list[tuple[np.ndarray, np.ndarray]] = []
    train_records: list[dict[str, Any]] = []
    train_doc_counts: list[int] = []
    train_side: list[dict[str, Any]] = []
    used_specials: set[int] = {int(doc_start_id), int(eos_id)}

    pending_train: list[list[Segment]] = []
    pending_val: list[list[Segment]] = []

    def _flush_shard(force: bool = False) -> None:
        nonlocal train_buf_tokens
        if not train_buf:
            return
        if not force and train_buf_tokens < shard_tokens:
            return
        idx = len(train_records)
        rec, side = build_midtrain_shards._write_group(out, f"train_{idx:03d}", train_buf)
        train_records.append(rec)
        train_doc_counts.append(len(train_buf))
        train_side.append({"filename": side["filename"], "sha256": side["sha256"], "num_bytes": side["num_bytes"]})
        train_buf.clear()
        train_buf_tokens = 0

    def _encode_batch(batch: list[list[Segment]], target: str) -> None:
        nonlocal train_buf_tokens
        if not batch:
            return
        try:
            encoded = build_midtrain_shards.encode_documents(
                batch, encode_fn, doc_start_id=doc_start_id, eos_id=eos_id, vocab_size=vocab_size
            )
        except ValueError:
            # Fall back doc-by-doc so one bad row drops cleanly instead of aborting the batch.
            encoded = []
            for doc in batch:
                try:
                    encoded.extend(
                        build_midtrain_shards.encode_documents(
                            [doc], encode_fn, doc_start_id=doc_start_id, eos_id=eos_id, vocab_size=vocab_size
                        )
                    )
                except ValueError:
                    stats["dropped_invalid"] += 1
                    stats["kept"] -= 1
        for toks, mask in encoded:
            used_specials.update(int(t) for t in np.unique(toks[toks < build_midtrain_shards.NUM_FIXED_SPECIALS]))
            if target == "val":
                val_buf.append((toks, mask))
            else:
                if train_buf and train_buf_tokens + int(toks.shape[0]) > shard_tokens:
                    _flush_shard(force=True)
                train_buf.append((toks, mask))
                train_buf_tokens += int(toks.shape[0])

    reached_limit = False
    for p in jsonl_paths:
        if reached_limit:
            break
        with Path(p).open("r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                if not line.strip():
                    continue
                if max_rows is not None and stats["kept"] >= max_rows:
                    reached_limit = True
                    break
                stats["seen"] += 1
                try:
                    row = json.loads(line)
                    if not isinstance(row, Mapping):
                        stats["dropped_invalid"] += 1
                        continue
                    before_missing = MISSING_TOOL_SCHEMA_STATS["warned"] + MISSING_TOOL_SCHEMA_STATS["rejected"]
                    segs = row_to_segments(row, reject_missing_tool_schemas=reject_missing_tool_schemas)
                    if MISSING_TOOL_SCHEMA_STATS["warned"] + MISSING_TOOL_SCHEMA_STATS["rejected"] > before_missing:
                        stats["missing_tool_schemas"] += 1
                except (json.JSONDecodeError, ValueError):
                    stats["dropped_invalid"] += 1
                    continue
                if is_contaminated_segments(segs, eval_index):
                    stats["dropped_contaminated"] += 1
                    continue
                full_text = "\n".join(s.text for s in segs if s.text)
                digest = int(hashlib.sha256(full_text.encode("utf-8")).hexdigest()[:8], 16)
                if val_mod > 1 and (digest % val_mod == 0):
                    pending_val.append(segs)
                else:
                    pending_train.append(segs)
                stats["kept"] += 1
                if len(pending_train) >= encode_batch_docs:
                    _encode_batch(pending_train, "train")
                    pending_train.clear()
                if len(pending_val) >= encode_batch_docs:
                    _encode_batch(pending_val, "val")
                    pending_val.clear()
                if progress_label and stats["seen"] % 100_000 == 0:
                    print(
                        f"[prepare_stage2] {progress_label}: seen={stats['seen']:,} kept={stats['kept']:,} "
                        f"dropped_contam={stats['dropped_contaminated']:,} shards={len(train_records)}",
                        flush=True,
                    )

    _encode_batch(pending_train, "train")
    pending_train.clear()
    _encode_batch(pending_val, "val")
    pending_val.clear()

    # Guarantee at least 1 val doc on small datasets when train_buf has >= 2 docs.
    if not val_buf and len(train_buf) >= 2:
        last_item = train_buf.pop()
        train_buf_tokens -= int(last_item[0].shape[0])
        val_buf.append(last_item)

    _flush_shard(force=True)
    if not train_records or not val_buf:
        raise ValueError(f"Family {out.name!r} needs at least one train doc and one val doc after filtering (stats={stats})")

    val_rec, val_side = build_midtrain_shards._write_group(out, "val", val_buf)
    n_val = len(val_buf)
    cursor = n_val
    for rec, dcnt in zip(train_records, train_doc_counts):
        rec["doc_range"] = [cursor, cursor + dcnt]
        cursor += dcnt

    n_train = cursor - n_val
    manifest: dict[str, Any] = {
        "format_version": 2,
        "format": build_midtrain_shards.FORMAT_MARKER,
        "kind": build_midtrain_shards.KIND,
        "dtype": "uint16",
        "document_format": "<|file_sep|>structured: <doc_start> segments <eos>; ids < 40 only where a segment names them",
        "file_sep_token_id": int(doc_start_id),
        "doc_ranges": {"tokenizer_skip": [0, 0], "val": [0, n_val], "train": [n_val, cursor]},
        "eos_token_id": int(eos_id),
        "tokenizer_dir": tokenizer_dir_rel,
        "tokenizer_json_sha256": tokenizer_json_sha256,
        "vocab_size": int(vocab_size),
        "allowed_special_ids": sorted(used_specials),
        "complete": True,
        "doc_counts": {"train": n_train, "val": n_val},
        "token_counts": {
            "train": int(sum(r["num_tokens"] for r in train_records)),
            "val": int(val_rec["num_tokens"]),
        },
        "shards": {"val": val_rec, "train_shards": train_records},
        "sidecars": {
            build_midtrain_shards.LOSS_MASK_NAME: {
                "semantics": "1 = supervised token, 0 = context token (label -100); one byte per token",
                "fill_inserted": 1,
                "fill_pad": 0,
                "train_shards": train_side,
                "val": {k: val_side[k] for k in ("filename", "sha256", "num_bytes")},
            }
        },
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return manifest, stats


def build_pretrain_ast_fim_family(
    *,
    src_shard_dir: Path,
    out_family_dir: Path,
    tokenizer_dir: Path,
    max_train_shards: int | None = None,
) -> dict[str, Any]:
    """Verify & copy frozen pretrain shards into ``out_family_dir`` (regular files), build ``.astb`` sidecars, and attach ``sidecars.ast``."""
    from orrery.data_pipeline import (
        load_manifest,
        manifest_train_shards,
        require_plain_shard_name,
        verify_manifest,
    )

    src_dir = Path(src_shard_dir)
    src_manifest_path = src_dir / "manifest.json"
    # Verify source shards, shard filenames, SHA-256 digests, and tokenizer match before copying anything.
    verify_manifest(src_dir, tokenizer_dir=tokenizer_dir)
    manifest = load_manifest(src_manifest_path)
    is_sharded = isinstance((manifest.get("shards") or {}).get("train_shards"), list)
    train_recs = manifest_train_shards(manifest)
    if max_train_shards is not None:
        if max_train_shards < 1 or max_train_shards > len(train_recs):
            raise ValueError(f"max_train_shards={max_train_shards} out of range 1..{len(train_recs)}")
        train_recs = train_recs[:max_train_shards]

    out_dir = Path(out_family_dir)
    if out_dir.exists() and any(out_dir.iterdir()):
        raise ValueError(f"{out_dir} is not empty; family output dir must be new or empty")
    out_dir.mkdir(parents=True, exist_ok=True)

    # Copy train + val shards as regular files (no hardlinks/symlinks so safe_upload accepts them).
    derived = json.loads(json.dumps(manifest))
    val_rec = (derived.get("shards") or {}).get("val")
    if not isinstance(val_rec, dict) or not val_rec.get("filename"):
        raise ValueError(f"Source manifest missing shards.val: {src_manifest_path}")
    for rec in [*train_recs, val_rec]:
        fname = str(rec["filename"])
        require_plain_shard_name(fname, src_manifest_path)
        shutil.copyfile(src_dir / fname, out_dir / fname)
    for meta_name in ("LICENSE", "NOTICE", "ATTRIBUTION.md"):
        cand = src_dir / meta_name
        if cand.is_file():
            shutil.copyfile(cand, out_dir / meta_name)

    if is_sharded:
        derived["shards"]["train_shards"] = [dict(r) for r in train_recs]
    else:
        derived["shards"]["train"] = dict(train_recs[0])
    kept_tokens = sum(int(r["num_tokens"]) for r in train_recs)
    derived.setdefault("token_counts", {})["train"] = kept_tokens
    derived["target_train_tokens"] = kept_tokens
    derived["complete"] = True
    if is_sharded and train_recs and "doc_range" in train_recs[0]:
        derived.setdefault("doc_ranges", {})["train"] = [
            int(train_recs[0]["doc_range"][0]),
            int(train_recs[-1]["doc_range"][1]),
        ]
    derived["tokenizer_dir"] = Path(tokenizer_dir).name

    # Fast path: if source manifest already carries verified `sidecars.ast` matching our selected train shards,
    # copy & SHA-256-verify each `.astb` directly instead of re-parsing millions of ASTs.
    src_ast_entry = (manifest.get("sidecars") or {}).get("ast")
    src_ast_shards = src_ast_entry.get("train_shards") if isinstance(src_ast_entry, Mapping) else None
    if isinstance(src_ast_shards, list) and len(src_ast_shards) >= len(train_recs):
        selected_ast = src_ast_shards[: len(train_recs)]
        can_reuse = True
        for s_rec in selected_ast:
            if not isinstance(s_rec, Mapping) or not s_rec.get("filename") or not s_rec.get("sha256"):
                can_reuse = False
                break
            sfname = str(s_rec["filename"])
            require_plain_shard_name(sfname, src_manifest_path)
            if not (src_dir / sfname).is_file():
                can_reuse = False
                break
        if can_reuse:
            ast_train_entries = []
            for s_rec in selected_ast:
                sfname = str(s_rec["filename"])
                shutil.copyfile(src_dir / sfname, out_dir / sfname)
                actual_sha = _sha256_file(out_dir / sfname)
                if actual_sha != str(s_rec["sha256"]):
                    raise ValueError(f"Reused AST sidecar SHA-256 mismatch on {sfname}: {actual_sha} != {s_rec['sha256']}")
                ast_train_entries.append(
                    {"filename": sfname, "sha256": actual_sha, "num_bytes": int((out_dir / sfname).stat().st_size)}
                )
            derived.setdefault("sidecars", {})["ast"] = {
                **dict(src_ast_entry),
                "train_shards": ast_train_entries,
            }
            final_manifest_path = out_dir / "manifest.json"
            final_manifest_path.write_text(json.dumps(derived, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            if (src_dir / "ast_spans.json").is_file():
                ast_report = json.loads((src_dir / "ast_spans.json").read_text(encoding="utf-8"))
                ast_report["manifest_sha256"] = _sha256_file(final_manifest_path)
                (out_dir / "ast_spans.json").write_text(json.dumps(ast_report, indent=2) + "\n", encoding="utf-8")
            else:
                ast_report = {}
            return {
                "family": out_dir.name,
                "manifest": str(final_manifest_path),
                "train_shards": len(train_recs),
                "train_tokens": kept_tokens,
                "ast_languages": ast_report.get("languages", {}),
                "reused_verified_ast": True,
            }

    (out_dir / "manifest.json").write_text(json.dumps(derived, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    # Build AST-span sidecars into a temp sibling dir, then move .astb files into out_dir and attach sidecars.ast.
    ast_tmp = out_dir.parent / f".tmp_ast_{out_dir.name}"
    if ast_tmp.exists():
        shutil.rmtree(ast_tmp)
    try:
        report = build_ast_spans.build(out_dir, ast_tmp, tokenizer_dir=tokenizer_dir)
        ast_train_entries: list[dict[str, Any]] = []
        for s_rec in report["sidecars"]:
            sfname = str(s_rec["filename"])
            require_plain_shard_name(sfname, ast_tmp / "ast_spans.json")
            src_ast = ast_tmp / sfname
            dst_ast = out_dir / sfname
            shutil.move(str(src_ast), str(dst_ast))
            ast_train_entries.append(
                {
                    "filename": sfname,
                    "sha256": s_rec["sha256"],
                    "num_bytes": int(s_rec["num_bytes"]),
                }
            )
        derived.setdefault("sidecars", {})["ast"] = {
            "semantics": "build_ast_spans v1 uint8 per-token AST span marks (bits 0-2 start, 3-5 end, 6 code_start, 7 parsed)",
            "fill_inserted": 0,
            "fill_pad": 0,
            "train_shards": ast_train_entries,
        }
        final_manifest_path = out_dir / "manifest.json"
        final_manifest_path.write_text(json.dumps(derived, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        # Record both pre-sidecar and final manifest SHA-256 in ast_spans.json so provenance is exact.
        ast_report = json.loads((ast_tmp / "ast_spans.json").read_text(encoding="utf-8"))
        ast_report["pre_sidecar_manifest_sha256"] = ast_report.get("manifest_sha256")
        ast_report["manifest_sha256"] = _sha256_file(final_manifest_path)
        (out_dir / "ast_spans.json").write_text(json.dumps(ast_report, indent=2) + "\n", encoding="utf-8")
    finally:
        if ast_tmp.exists():
            shutil.rmtree(ast_tmp)

    return {
        "family": out_dir.name,
        "manifest": str(out_dir / "manifest.json"),
        "train_shards": len(train_recs),
        "train_tokens": kept_tokens,
        "ast_languages": report.get("languages", {}),
    }


def _default_encode_fn(tokenizer_dir: Path) -> tuple[Callable[[Sequence[str]], list[list[int]]], str, int]:
    from transformers import PreTrainedTokenizerFast
    from orrery.data_pipeline import compute_tokenizer_sha256
    from orrery.document_prompts import encode_literal_batch

    tok = PreTrainedTokenizerFast.from_pretrained(str(tokenizer_dir), local_files_only=True)
    return (lambda texts: encode_literal_batch(tok, texts)), compute_tokenizer_sha256(tokenizer_dir), len(tok)


def prepare_stage2_bundle(
    *,
    out_dir: Path,
    tokenizer_dir: Path,
    pretrain_shard_dir: Path,
    instruct_jsonls: Sequence[Path],
    tool_jsonls: Sequence[Path],
    base_proof_path: Path,
    eval_paths: Sequence[Path],
    weights: Mapping[str, float] | None = None,
    extra_families: Mapping[str, tuple[Sequence[Path], float]] | None = None,
    fim_rate: float = 0.50,
    fim_spm_rate: float = 0.50,
    fim_ast_fraction: float = 0.90,
    max_pretrain_shards: int | None = None,
    shard_tokens: int = 25_000_000,
    dry_run: bool = True,
    encode_override: tuple[Callable[[Sequence[str]], list[list[int]]], str, int] | None = None,
    reject_missing_tool_schemas: bool = False,
) -> dict[str, Any]:
    """Plan (``dry_run=True``) or materialize (``dry_run=False``) the full multi-family Stage 2 annealing bundle."""
    from orrery.data_pipeline import load_manifest, manifest_train_shards

    w_map = dict(DEFAULT_WEIGHTS)
    if weights:
        w_map.update({k: float(v) for k, v in weights.items()})
    for k in ("pretrain_v4_fim", "opencode_instruct", "tool_chat_test"):
        val_w = w_map.get(k, 0.0)
        if not (math.isfinite(val_w) and val_w > 0.0):
            raise ValueError(f"Weight for {k!r} must be a finite value > 0, got {val_w!r}")

    extra_norm: dict[str, tuple[list[Path], float]] = {}
    if extra_families:
        reserved = {"pretrain_v4_fim", "opencode_instruct", "tool_chat_test"}
        for fname, (paths, fweight) in extra_families.items():
            fn = str(fname).strip()
            if not fn or fn in reserved or not _FAMILY_NAME_RE.fullmatch(fn):
                raise ValueError(
                    f"Invalid extra family name {fname!r}: must match [A-Za-z0-9_-]+ and not be in {sorted(reserved)}"
                )
            fw = float(fweight)
            if not (math.isfinite(fw) and fw > 0.0):
                raise ValueError(f"Weight for extra family {fn!r} must be a finite value > 0, got {fw!r}")
            plist = [Path(p) for p in paths]
            if not plist:
                raise ValueError(f"Extra family {fn!r} requires at least one JSONL path")
            for p in plist:
                if not p.is_file():
                    raise FileNotFoundError(f"Missing extra family {fn!r} JSONL source: {p}")
            extra_norm[fn] = (plist, fw)

    out_root = Path(out_dir)
    src_pretrain_manifest_path = Path(pretrain_shard_dir) / "manifest.json"
    if not src_pretrain_manifest_path.is_file():
        raise FileNotFoundError(f"Missing pretrain manifest: {src_pretrain_manifest_path}")
    if not instruct_jsonls:
        raise ValueError("At least one --instruct-jsonl input is required for opencode_instruct family")
    if not tool_jsonls:
        raise ValueError("At least one --tool-jsonl input is required for tool_chat_test family")
    for p in [*instruct_jsonls, *tool_jsonls]:
        if not Path(p).is_file():
            raise FileNotFoundError(f"Missing Stage 2 JSONL source: {p}")

    # Fail closed on --base-proof: must exist, pass strict zero-hit check, AND bind to --pretrain-shard-dir.
    if base_proof_path is None:
        raise ValueError("--base-proof is required to attest pretrain_v4_fim (refusing unverified pretrain shards)")
    bp = Path(base_proof_path)
    if not bp.is_file():
        raise FileNotFoundError(f"Missing base decontamination proof: {bp}")
    base_proof = _verify_strict_proof(json.loads(bp.read_text(encoding="utf-8")), bp)

    src_manifest = load_manifest(src_pretrain_manifest_path)
    src_manifest_sha = _sha256_file(src_pretrain_manifest_path)
    src_train_recs = manifest_train_shards(src_manifest)
    if max_pretrain_shards is not None:
        if max_pretrain_shards < 1 or max_pretrain_shards > len(src_train_recs):
            raise ValueError(f"max_pretrain_shards={max_pretrain_shards} out of range 1..{len(src_train_recs)}")
        selected_train_recs = src_train_recs[:max_pretrain_shards]
    else:
        selected_train_recs = src_train_recs
    src_val_rec = (src_manifest.get("shards") or {}).get("val")
    if not isinstance(src_val_rec, Mapping) or not src_val_rec.get("filename"):
        raise ValueError(f"Source pretrain manifest missing shards.val: {src_pretrain_manifest_path}")
    base_binding_mode = _verify_base_proof_binding(
        base_proof, bp, src_manifest, src_manifest_sha, [*selected_train_recs, src_val_rec]
    )

    # Validate --eval-path up front (even on dry_run) so missing/empty eval paths fail immediately.
    eval_index = load_eval_fingerprints(eval_paths)
    checked_evals = list(eval_index.checked_evals)

    families_spec = [
        {
            "name": "pretrain_v4_fim",
            "manifest": "pretrain_v4_fim/manifest.json",
            "weight": w_map["pretrain_v4_fim"],
            "fim_rate": float(fim_rate),
            "fim_spm_rate": float(fim_spm_rate),
            "fim_mode": "ast",
            "fim_ast_fraction": float(fim_ast_fraction),
            "fim_ast_sidecar": "ast",
            "loss_mask_sidecar": "",
        },
        {
            "name": "opencode_instruct",
            "manifest": "opencode_instruct/manifest.json",
            "weight": w_map["opencode_instruct"],
            "fim_rate": 0.0,
            "loss_mask_sidecar": "lossmask",
        },
        {
            "name": "tool_chat_test",
            "manifest": "tool_chat_test/manifest.json",
            "weight": w_map["tool_chat_test"],
            "fim_rate": 0.0,
            "loss_mask_sidecar": "lossmask",
        },
    ]
    for fn, (_, fw) in extra_norm.items():
        families_spec.append(
            {
                "name": fn,
                "manifest": f"{fn}/manifest.json",
                "weight": fw,
                "fim_rate": 0.0,
                "loss_mask_sidecar": "lossmask",
            }
        )

    plan: dict[str, Any] = {
        "dry_run": bool(dry_run),
        "executed": False,
        "out_dir": str(out_root),
        "pretrain_shard_dir": str(pretrain_shard_dir),
        "base_proof_binding": base_binding_mode,
        "instruct_sources": [str(p) for p in instruct_jsonls],
        "tool_sources": [str(p) for p in tool_jsonls],
        "extra_families": {fn: [str(p) for p in plist] for fn, (plist, _) in extra_norm.items()},
        "eval_paths": [str(p) for p in eval_paths],
        "eval_sources_checked_count": len(checked_evals),
        "families_spec": families_spec,
        "max_pretrain_shards": max_pretrain_shards,
    }
    if dry_run:
        return plan

    if out_root.exists() and any(out_root.iterdir()):
        raise ValueError(f"{out_root} is not empty; Stage 2 output dir must be new or empty")
    out_root.mkdir(parents=True, exist_ok=True)

    encode_fn, tok_sha, vocab_size = encode_override if encode_override is not None else _default_encode_fn(tokenizer_dir)
    tok_rel = Path(tokenizer_dir).name

    # 1. Pretrain AST-FIM family (verify_manifest runs inside build_pretrain_ast_fim_family)
    pre_info = build_pretrain_ast_fim_family(
        src_shard_dir=Path(pretrain_shard_dir),
        out_family_dir=out_root / "pretrain_v4_fim",
        tokenizer_dir=Path(tokenizer_dir),
        max_train_shards=max_pretrain_shards,
    )

    # 2. Instruct family (streaming midtrain-structured + lossmask, bounded RAM)
    ins_manifest, ins_stats = _build_streaming_midtrain_family(
        out_dir=out_root / "opencode_instruct",
        jsonl_paths=instruct_jsonls,
        eval_index=eval_index,
        encode_fn=encode_fn,
        tokenizer_json_sha256=tok_sha,
        tokenizer_dir_rel=tok_rel,
        vocab_size=vocab_size,
        shard_tokens=shard_tokens,
        progress_label="opencode_instruct",
        reject_missing_tool_schemas=reject_missing_tool_schemas,
    )

    # 3. Tool/Chat/Test family (streaming midtrain-structured + lossmask, bounded RAM)
    tool_manifest, tool_stats = _build_streaming_midtrain_family(
        out_dir=out_root / "tool_chat_test",
        jsonl_paths=tool_jsonls,
        eval_index=eval_index,
        encode_fn=encode_fn,
        tokenizer_json_sha256=tok_sha,
        tokenizer_dir_rel=tok_rel,
        vocab_size=vocab_size,
        shard_tokens=shard_tokens,
        progress_label="tool_chat_test",
        reject_missing_tool_schemas=reject_missing_tool_schemas,
    )

    # 3b. Extra structured annealing families (e.g. repo_4k_fim, math_prose_anneal)
    extra_results: dict[str, tuple[dict[str, Any], dict[str, int]]] = {}
    for fn, (plist, _) in extra_norm.items():
        em, es = _build_streaming_midtrain_family(
            out_dir=out_root / fn,
            jsonl_paths=plist,
            eval_index=eval_index,
            encode_fn=encode_fn,
            tokenizer_json_sha256=tok_sha,
            tokenizer_dir_rel=tok_rel,
            vocab_size=vocab_size,
            shard_tokens=shard_tokens,
            progress_label=fn,
            reject_missing_tool_schemas=reject_missing_tool_schemas,
        )
        extra_results[fn] = (em, es)

    # 4. Write stage2_families.json
    families_json_path = out_root / "stage2_families.json"
    families_json_path.write_text(json.dumps(families_spec, indent=2) + "\n", encoding="utf-8")

    # 5. Build combined fail-closed DECONTAMINATION-PROOF-STAGE2.json bound to all family manifests & every shard.
    fam_manifest_shas: dict[str, str] = {}
    proof_files: dict[str, dict[str, Any]] = {}
    all_family_names = ("pretrain_v4_fim", "opencode_instruct", "tool_chat_test", *extra_norm.keys())
    for fam_name in all_family_names:
        fm_path = out_root / fam_name / "manifest.json"
        fam_manifest_shas[fam_name] = _sha256_file(fm_path)
        fm_obj = json.loads(fm_path.read_text(encoding="utf-8"))
        shards = fm_obj.get("shards") or {}
        t_list = shards.get("train_shards")
        if not isinstance(t_list, list):
            single = shards.get("train")
            t_list = [single] if isinstance(single, Mapping) else []
        for rec in [*t_list, shards.get("val")]:
            if isinstance(rec, Mapping) and rec.get("filename") and rec.get("sha256"):
                proof_files[f"{fam_name}/{rec['filename']}"] = {
                    "sha256": str(rec["sha256"]),
                    "num_tokens": int(rec.get("num_tokens", 0)),
                    "family": fam_name,
                    "blocked_hits": 0,
                }

    base_checked = [str(x) for x in (base_proof.get("eval_sources_checked") or ())]
    all_checked = sorted(set(base_checked) | set(checked_evals))
    eval_count = max(len(all_checked), int(base_proof.get("eval_sources_checked_count") or 0))
    assert eval_count >= 1, "Fail-closed invariant: eval_sources_checked_count must be >= 1"

    dropped_map = {
        "opencode_instruct": ins_stats["dropped_contaminated"],
        "tool_chat_test": tool_stats["dropped_contaminated"],
        **{fn: es["dropped_contaminated"] for fn, (_, es) in extra_results.items()},
    }
    proof_obj = {
        "schema": "orrery-zero-decontamination-proof-v2",
        "stage": "option-b-stage2-annealing",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "blocked_hits": 0,
        "eval_sources_checked_count": eval_count,
        "eval_sources_checked": all_checked,
        "base_proof_sha256": _sha256_file(bp),
        "base_proof_binding": base_binding_mode,
        "dropped_before_sharding": dropped_map,
        "family_manifest_sha256": fam_manifest_shas,
        "files": proof_files,
    }
    proof_path = out_root / "DECONTAMINATION-PROOF-STAGE2.json"
    proof_path.write_text(json.dumps(proof_obj, indent=2) + "\n", encoding="utf-8")

    plan.update(
        {
            "executed": True,
            "families_json": str(families_json_path),
            "decontamination_proof": str(proof_path),
            "pretrain_v4_fim": pre_info,
            "opencode_instruct": {"filter_stats": ins_stats, "token_counts": ins_manifest["token_counts"]},
            "tool_chat_test": {"filter_stats": tool_stats, "token_counts": tool_manifest["token_counts"]},
            **{fn: {"filter_stats": es, "token_counts": em["token_counts"]} for fn, (em, es) in extra_results.items()},
            "blocked_hits": 0,
        }
    )
    return plan


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--tokenizer-dir", type=Path, required=True)
    ap.add_argument("--pretrain-shard-dir", type=Path, required=True)
    ap.add_argument("--instruct-jsonl", type=Path, action="append", required=True)
    ap.add_argument("--tool-jsonl", type=Path, action="append", required=True)
    ap.add_argument(
        "--weight",
        action="append",
        default=[],
        help="Override base family weight as name=float (e.g. pretrain_v4_fim=0.32)",
    )
    ap.add_argument(
        "--extra-family",
        action="append",
        default=[],
        help="Add an extra structured family as name=weight=path1;path2 (repeatable)",
    )
    ap.add_argument(
        "--base-proof",
        type=Path,
        required=True,
        help="Required verified decontamination proof bound to --pretrain-shard-dir",
    )
    ap.add_argument(
        "--eval-path",
        type=Path,
        action="append",
        required=True,
        help="Required held-out eval file/directory (.jsonl/.json/.txt) for decontamination filtering (repeatable)",
    )
    ap.add_argument("--fim-rate", type=float, default=0.50)
    ap.add_argument("--fim-spm-rate", type=float, default=0.50)
    ap.add_argument("--fim-ast-fraction", type=float, default=0.90)
    ap.add_argument("--max-pretrain-shards", type=int, default=None)
    ap.add_argument("--shard-tokens", type=int, default=25_000_000)
    ap.add_argument("--execute", action="store_true", help="Materialize shards & proof (dry-run by default)")
    ap.add_argument(
        "--reject-missing-tool-schemas",
        action="store_true",
        help="Drop rows that supervise a <tool_call> but declare no tools list (default: warn and count)",
    )
    args = ap.parse_args(list(argv) if argv is not None else None)

    weights: dict[str, float] = {}
    for spec in args.weight:
        k, eq, v = spec.partition("=")
        if not eq or not k.strip():
            raise ValueError(f"Invalid --weight {spec!r}; expected name=float")
        weights[k.strip()] = float(v)

    extra_families: dict[str, tuple[list[Path], float]] = {}
    for spec in args.extra_family:
        parts = spec.split("=", 2)
        if len(parts) != 3:
            raise ValueError(f"Invalid --extra-family {spec!r}; expected name=weight=path1;path2")
        fn, fw_s, paths_s = parts
        fn_clean = fn.strip()
        if fn_clean in extra_families:
            raise ValueError(f"Duplicate --extra-family name: {fn_clean!r}")
        paths = [Path(p.strip()) for p in paths_s.split(";") if p.strip()]
        extra_families[fn_clean] = (paths, float(fw_s))

    res = prepare_stage2_bundle(
        out_dir=args.out_dir,
        tokenizer_dir=args.tokenizer_dir,
        pretrain_shard_dir=args.pretrain_shard_dir,
        instruct_jsonls=args.instruct_jsonl,
        tool_jsonls=args.tool_jsonl,
        base_proof_path=args.base_proof,
        eval_paths=args.eval_path,
        weights=weights or None,
        extra_families=extra_families or None,
        fim_rate=args.fim_rate,
        fim_spm_rate=args.fim_spm_rate,
        fim_ast_fraction=args.fim_ast_fraction,
        max_pretrain_shards=args.max_pretrain_shards,
        shard_tokens=args.shard_tokens,
        dry_run=not args.execute,
        reject_missing_tool_schemas=args.reject_missing_tool_schemas,
    )
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
