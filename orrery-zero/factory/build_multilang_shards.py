"""Multi-language pretraining shard builder (corpus_ml/raw -> split -> format-2 uint16 shards).

Stage 1, ``--stage split`` (text only, no tokenizer):
  * strips the StarCoder metadata first line (``<reponame>..<filename>..<gh_stars>..``) when present;
  * per-language near-duplicate filter (same criterion as ``build_pretrain_corpus.near_dup_filter``: a doc is
    dropped when >= threshold of its substantive lines were already seen in kept docs; lines are kept as 64-bit
    hashes for memory, and docs are visited in file order rather than newest-first);
  * repo-disjoint held-out per language (repos picked by seeded hash order until ~0.5% of the language bytes,
    clipped to [200 KB, 2 MB]; a repo that would overshoot the cap is skipped, never split);
  * per-repo cap at 5% of the language's train bytes (docs kept in seeded-hash order; truncation counted).
  Outputs ``train/<lang>.jsonl``, ``heldout/<lang>.jsonl``, and ``heldout/heldout_clean.jsonl`` in the generation
  selected by ``split/split_manifest.json``. The combined held-out file interleaves languages round-robin.

Stage 2, ``--stage shards`` (needs ``--tokenizer-dir`` and ``--out-dir``):
  * every train doc becomes ``formats.build_file_document(path, text)`` + ``<eos>`` (id 2), no BOS; when the
    tokenizer has ``<|file_sep|>`` as a token its id is emitted for the header and the rest is encoded literally
    (special-token look-alikes inside code stay data), otherwise the whole string is encoded literally;
  * temperature mixing: language weight ~ bytes**alpha, expressed as a per-language token budget for one epoch of
    the mix, repeats up to ``--max-repeat`` (excess from capped languages is water-filled to the rest);
  * documents (and repeat copies) are shuffled globally with a seeded permutation, a mix-proportional validation
    sample is drawn (all copies of a val doc leave train), and train is packed into generation-specific shards in
    the existing format-2 layout; ``manifest.json`` is the existing schema plus mix/format fields.

Ownership: workers own their language's data and write their own files; the parent only merges small stats.
Thread affinity: ``encode_literal_batch`` toggles a flag on the tokenizer object, each worker has its own.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import multiprocessing as mp
import os
import re
import stat
import shutil
import socket
import struct
import sys
import tempfile
import time
import uuid
import warnings
from array import array
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from pathlib import Path
from typing import Any, Iterable, NamedTuple, Sequence

import numpy as np

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent.parent
for _p in (str(REPO_ROOT), str(HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from build_pretrain_corpus import NEAR_DUP_LINE_FRACTION, substantive_lines  # noqa: E402
from corpus_paths import checked_path, language_path, validate_language  # noqa: E402
from orrery.artifact_paths import default_multilang_corpus_dir, portable_path  # noqa: E402
from fetch_multilang_corpus import _MALWARE_RE  # noqa: E402  # raw files fetched before the fetch-time filter
from orrery import formats  # noqa: E402
from orrery.dataset_files import repository_id, split_generation_dir  # noqa: E402
from orrery.data_pipeline import (  # noqa: E402
    MANIFEST_FORMAT_VERSION_SHARDED,
    PinnedShardLoader,
    VERIFIED_CACHE_NAME,
    compute_file_sha256,
    compute_tokenizer_sha256,
    encode_literal_batch,
    relative_tokenizer_dir,
    verify_manifest,
)

FORMAT_MARKER = "orrery-file-sep-v1"
SPLIT_MANIFEST_NAME = "split_manifest.json"
META_PREFIXES = ("<reponame>", "<filename>", "<gh_stars>")

DEFAULT_HELDOUT_FRAC = 0.005
DEFAULT_HELDOUT_MIN_BYTES = 200_000
DEFAULT_HELDOUT_MAX_BYTES = 2_000_000
DEFAULT_REPO_CAP_FRAC = 0.05
MAX_HELDOUT_LANG_FRACTION = 0.5  # never hold out more than half of a language, whatever the floor says


# --------------------------------------------------------------------------------------------------------------
# small helpers
# --------------------------------------------------------------------------------------------------------------
def _sha256_text(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def _seeded_key(seed: int, *parts: str) -> int:
    h = hashlib.sha256(("|".join([str(seed), *parts])).encode("utf-8", "surrogatepass")).digest()
    return int.from_bytes(h[:8], "big")


def _line_hash(line: str) -> int:
    return int.from_bytes(hashlib.blake2b(line.encode("utf-8", "surrogatepass"), digest_size=8).digest(), "big")


def _unit_key(sha1: str) -> float:
    return int.from_bytes(hashlib.sha256(sha1.encode("utf-8", "surrogatepass")).digest()[:8], "big") / float(1 << 64)


def _write_json(path: Path, obj: Any) -> None:
    checked_path(path.parent).mkdir(parents=True, exist_ok=True)
    payload = (json.dumps(obj, indent=2, sort_keys=True) + "\n").encode("utf-8")
    checked_path(path, for_write=True).write_bytes(payload)
    if compute_file_sha256(path) != hashlib.sha256(payload).hexdigest():
        raise OSError(f"{path.name}: SHA-256 mismatch after writing staged metadata")


def _iter_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with checked_path(path).open("rb") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def _iter_jsonl_located(path: Path) -> Iterable[tuple[int, int, dict[str, Any]]]:
    """Like ``_iter_jsonl`` but also yields (byte offset, byte length) of each line so a caller can keep
    just the position of a row and re-read it later instead of holding its text."""
    offset = 0
    with checked_path(path).open("rb") as f:
        for raw in f:
            start, offset = offset, offset + len(raw)
            line = raw.strip()
            if line:
                yield start, len(raw), json.loads(line)


def _source_repository(row: dict[str, Any]) -> str:
    repo = row.get("repo")
    return repo if isinstance(repo, str) and repo else "unknown"


class _HashSet64:
    """Compact set of 64-bit integers: open addressing, linear probing, one ``array('Q')`` table at load <= 0.5.

    Replaces ``set[int]`` for the per-language line-hash set (about 16-32 bytes per entry instead of 60-90).
    Zero is the empty-slot marker, so the value 0 is tracked in a flag. Inputs are already uniform 64-bit
    hashes, so the low bits index the table directly. Not thread-safe; owned by one worker.
    """

    __slots__ = ("_tab", "_mask", "_n", "_has_zero")

    def __init__(self, capacity: int = 1 << 12) -> None:
        cap = 1 << max(4, (int(capacity) - 1).bit_length())
        self._tab = array("Q", bytes(8 * cap))
        self._mask = cap - 1
        self._n = 0
        self._has_zero = False

    def __len__(self) -> int:
        return self._n + int(self._has_zero)

    def __contains__(self, h: int) -> bool:
        if h == 0:
            return self._has_zero
        tab, mask = self._tab, self._mask
        i = h & mask
        while True:
            v = tab[i]
            if v == h:
                return True
            if v == 0:
                return False
            i = (i + 1) & mask

    def add(self, h: int) -> None:
        if h == 0:
            self._has_zero = True
            return
        tab, mask = self._tab, self._mask
        i = h & mask
        while True:
            v = tab[i]
            if v == h:
                return
            if v == 0:
                break
            i = (i + 1) & mask
        tab[i] = h
        self._n += 1
        if self._n * 2 > mask + 1:
            self._grow()

    def update(self, hashes: Iterable[int]) -> None:
        for h in hashes:
            self.add(h)

    def _grow(self) -> None:
        old = self._tab
        cap = (self._mask + 1) * 2
        self._tab = array("Q", bytes(8 * cap))
        self._mask = cap - 1
        tab, mask = self._tab, self._mask
        for v in old:
            if v:
                i = v & mask
                while tab[i]:
                    i = (i + 1) & mask
                tab[i] = v


class _KeptDoc(NamedTuple):
    """A document that survived near-dup filtering. The text stays in the raw file (``offset``/``length``
    locate its JSON line) so a language's whole text is never resident at once."""

    repo: str
    path: str
    sha1: str
    license: str
    source: str
    nbytes: int
    revision: str | None
    offset: int
    length: int


def _kept_text(raw_file, doc: _KeptDoc) -> str:
    """Re-read a kept document's text (metadata line stripped) from the open raw file."""
    raw_file.seek(doc.offset)
    row = json.loads(raw_file.read(doc.length))
    return strip_metadata_line(row.get("text") or "")[0]


def strip_metadata_line(text: str) -> tuple[str, bool]:
    """Drop a leading StarCoder metadata line (starts with <reponame>/<filename>/<gh_stars>); returns (text, stripped)."""
    if text.startswith(META_PREFIXES):
        nl = text.find("\n")
        if nl < 0:
            return "", True
        return text[nl + 1 :], True
    return text, False


# --------------------------------------------------------------------------------------------------------------
# stage 1: pure selection helpers
# --------------------------------------------------------------------------------------------------------------
def choose_heldout_repos(
    repo_bytes: dict[str, int],
    *,
    lang: str,
    seed: int,
    frac: float = DEFAULT_HELDOUT_FRAC,
    min_bytes: int = DEFAULT_HELDOUT_MIN_BYTES,
    max_bytes: int = DEFAULT_HELDOUT_MAX_BYTES,
) -> tuple[list[str], dict[str, Any]]:
    """Held-out repos for one language: seeded-hash order, accumulate until target, never exceed the cap.

    target = clip(frac * total, min_bytes, max_bytes); hard limit = min(max_bytes, 50% of the language). A repo
    that would push the held-out bytes over the hard limit is skipped (a repo is never split across sides).
    """
    total = sum(repo_bytes.values())
    hard = min(int(max_bytes), int(total * MAX_HELDOUT_LANG_FRACTION))
    target = min(max(int(math.ceil(total * frac)), int(min_bytes)), hard)
    # Rows without repo metadata share the pseudo-repo "unknown"; it is not one repository, and holding it
    # out would hide train rows from the same real repos, so only repos with an identity are candidates.
    order = sorted((r for r in repo_bytes if repository_id(r) is not None),
                   key=lambda r: (_seeded_key(seed, "heldout", lang, r), r))
    chosen: list[str] = []
    held = 0
    for repo in order:
        if held >= target:
            break
        b = repo_bytes[repo]
        if held + b > hard:
            continue
        chosen.append(repo)
        held += b
    info = {
        "target_bytes": target,
        "hard_limit_bytes": hard,
        "heldout_bytes": held,
        "below_floor": held < min(int(min_bytes), hard),
    }
    return sorted(chosen), info


SPLIT_SCHEMA = "orrery-multilang-split-v1"


def _canon(repo: str) -> str:
    """Repository identity used for every held-out/train decision: ``repository_id`` (strip + casefold).

    Repos with no identity (``unknown``/blank) only ever match themselves exactly, as before.
    """
    return repository_id(repo) or repo


def load_heldout_pin(path: Path, langs: Sequence[str], label_root: Path, *, allow_new_langs: bool = False) -> dict[str, Any]:
    """Read and verify a previous split manifest; return its held-out repo lists for ``langs``.

    Raises ValueError on: invalid JSON, unexpected schema/format, a malformed language entry, a list that is empty,
    has non-string or blank/``unknown`` entries, or entries that repeat after case/whitespace normalization, a list whose sha256 does not match the one
    recorded in the manifest (per language and overall), a missing/modified source held-out file, or a built
    language the source does not contain (unless ``allow_new_langs``; those languages use normal selection).
    """
    path = checked_path(Path(path))
    raw = path.read_bytes()
    where = f"--heldout-repos-from {path}"
    try:
        man = json.loads(raw)
    except ValueError as exc:
        raise ValueError(f"{where}: not valid JSON ({exc})") from exc
    if not isinstance(man, dict) or man.get("schema") != SPLIT_SCHEMA or man.get("format") != FORMAT_MARKER:
        raise ValueError(
            f"{where}: expected schema={SPLIT_SCHEMA!r} format={FORMAT_MARKER!r}, "
            f"got schema={man.get('schema') if isinstance(man, dict) else type(man).__name__!r} "
            f"format={man.get('format') if isinstance(man, dict) else None!r}"
        )
    by_lang = man.get("languages")
    if not isinstance(by_lang, dict) or not by_lang:
        raise ValueError(f"{where}: 'languages' is not a non-empty object")
    lists: dict[str, list[str]] = {}
    for lang, entry in by_lang.items():
        lst = entry.get("heldout_repos_list") if isinstance(entry, dict) else None
        if not isinstance(lst, list) or not lst:
            raise ValueError(f"{where}: {lang}: heldout_repos_list must be a non-empty list of repo names")
        bad = [r for r in lst if not isinstance(r, str) or repository_id(r) is None]
        if bad:
            raise ValueError(f"{where}: {lang}: non-string, blank or 'unknown' entries in heldout_repos_list: {bad[:5]!r}")
        if len({repository_id(r) for r in lst}) != len(lst):
            raise ValueError(f"{where}: {lang}: duplicate repos (after case/whitespace normalization) in heldout_repos_list")
        if entry.get("heldout_repo_list_sha256") != _sha256_text("\n".join(lst)):
            raise ValueError(f"{where}: {lang}: heldout_repos_list does not match its recorded heldout_repo_list_sha256")
        lists[lang] = list(lst)
    overall = _sha256_text("\n".join(sorted(f"{lang}:{repo}" for lang in lists for repo in lists[lang])))
    if man.get("heldout_repo_list_sha256") != overall:
        raise ValueError(f"{where}: held-out lists do not match the manifest's heldout_repo_list_sha256")
    missing = [lang for lang in langs if lang not in lists]
    if missing and not allow_new_langs:
        raise ValueError(f"{where}: manifest has no languages {missing} (pass --pin-allow-new-langs to select those normally)")
    try:
        gen_root = split_generation_dir(path.parent, man)
    except (OSError, ValueError) as exc:
        raise ValueError(f"{where}: source split files are missing or invalid ({exc})") from exc
    source_heldout: dict[str, dict[str, str]] = {}
    for lang in langs:
        if lang not in lists:
            continue
        held_file = language_path(gen_root / "heldout", lang)
        if not held_file.is_file():
            raise ValueError(f"{where}: source held-out file for {lang} not found: {held_file}")
        digest = compute_file_sha256(held_file)
        if digest != by_lang[lang].get("heldout_sha256"):
            raise ValueError(f"{where}: {lang}: source held-out file does not match its recorded heldout_sha256")
        source_heldout[lang] = {"path": str(held_file), "sha256": digest}
    return {
        "label": portable_path(path, label_root),
        "sha256": hashlib.sha256(raw).hexdigest(),
        "source_heldout_repo_list_sha256": overall,
        "source_generation_dir": man.get("generation_dir"),
        "repos": {lang: sorted(lists[lang]) for lang in langs if lang in lists},
        "source_heldout": source_heldout,
        "unpinned": [lang for lang in langs if lang not in lists],
    }


def solve_repo_cap(repo_bytes: Iterable[int], frac: float) -> int | None:
    """Per-repo byte cap c with c = frac * sum(min(b, c)); None when there are too few repos for it to bind.

    The cap is a fixed point (after capping, no repo exceeds ``frac`` of the capped total). With fewer than
    ceil(1/frac) repos no cap can satisfy that, so no cap is applied.
    """
    sizes = [int(b) for b in repo_bytes if b > 0]
    if not sizes or len(sizes) < math.ceil(1.0 / frac):
        return None
    cap = frac * sum(sizes)
    for _ in range(500):
        new = frac * sum(min(b, cap) for b in sizes)
        if abs(new - cap) <= 1e-9 * max(cap, 1.0):
            cap = new
            break
        cap = new
    cap_i = int(math.floor(cap))
    return cap_i if max(sizes) > cap_i else None


def apply_repo_cap(
    docs: Sequence[tuple[int, str, int, str]], cap: int, *, seed: int, lang: str
) -> set[int]:
    """Indices to DROP. ``docs`` = (index, repo, nbytes, sha1). Over-cap repos keep docs in seeded-hash order."""
    by_repo: dict[str, list[tuple[int, int, str]]] = {}
    for idx, repo, nb, sha in docs:
        by_repo.setdefault(repo, []).append((idx, nb, sha))
    drop: set[int] = set()
    for repo, items in by_repo.items():
        if sum(nb for _, nb, _ in items) <= cap:
            continue
        items.sort(key=lambda t: (_seeded_key(seed, "cap", lang, t[2], str(t[0])), t[0]))
        used = 0
        for idx, nb, _ in items:
            if used + nb <= cap:
                used += nb
            else:
                drop.add(idx)
    return drop


# --------------------------------------------------------------------------------------------------------------
# stage 1: per-language worker
# --------------------------------------------------------------------------------------------------------------
def split_language(task: dict[str, Any]) -> dict[str, Any]:
    lang = validate_language(task["lang"])
    raw_path = Path(task["raw_path"])
    split_dir = Path(task["split_dir"])
    seed = int(task["seed"])
    threshold = float(task["near_dup_threshold"])
    t0 = time.time()

    seen = _HashSet64()
    seen_trivial: set[bytes] = set()  # exact-text digests of documents with no substantive line (never near-dup'd)
    kept: list[_KeptDoc] = []
    st = {
        "docs_in": 0,
        "bytes_in": 0,
        "metadata_lines_stripped": 0,
        "dropped_empty": 0,
        "dropped_unencodable": 0,
        "dropped_malware_signature": 0,
        "near_dup_removed_docs": 0,
        "near_dup_removed_bytes": 0,
    }
    pinned = task.get("pinned_repos")
    pin_active = bool(task.get("pin_active"))
    raw_repos: set[str] = set()  # canonical identities seen in the raw input; only needed when pinning
    for offset, length, row in _iter_jsonl_located(raw_path):
        raw_text = row.get("text") or ""
        st["docs_in"] += 1
        if pinned is not None:
            raw_repos.add(_canon(_source_repository(row)))
        text, stripped = strip_metadata_line(raw_text)
        st["metadata_lines_stripped"] += int(stripped)
        try:
            nbytes = len(text.encode("utf-8"))
            st["bytes_in"] += nbytes
        except UnicodeEncodeError:
            st["dropped_unencodable"] += 1
            continue
        if not text.strip():
            st["dropped_empty"] += 1
            continue
        if _MALWARE_RE.search(text):
            st["dropped_malware_signature"] += 1
            continue
        lines = substantive_lines(text)
        hs = [_line_hash(ln) for ln in lines]
        if hs:
            is_dup = sum(1 for h in hs if h in seen) / len(hs) >= threshold
        else:
            # Nothing to compare line by line: fall back to an exact text match so trivial files
            # (empty-ish stubs, one-line headers) cannot be duplicated within a language.
            digest = hashlib.blake2b(text.encode("utf-8"), digest_size=16).digest()
            is_dup = digest in seen_trivial
            seen_trivial.add(digest)
        if is_dup:
            st["near_dup_removed_docs"] += 1
            st["near_dup_removed_bytes"] += nbytes
            continue
        seen.update(hs)
        revision = row.get("revision")
        kept.append(
            _KeptDoc(
                sys.intern(_source_repository(row)),
                str(row.get("path") or ""),
                str(row.get("sha1") or ""),
                sys.intern(str(row.get("license") or "")),
                sys.intern(str(row.get("source") or "")),
                nbytes,
                sys.intern(revision) if isinstance(revision, str) and revision else None,
                offset,
                length,
            )
        )
    del seen, seen_trivial
    st["docs_after_near_dup"] = len(kept)
    st["bytes_after_near_dup"] = sum(k.nbytes for k in kept)

    repo_bytes: dict[str, int] = {}
    for k in kept:
        repo_bytes[k.repo] = repo_bytes.get(k.repo, 0) + k.nbytes
    st["repos_after_near_dup"] = len(repo_bytes)

    pin_warnings: list[str] = []
    if pinned is None:
        held_repos, held_info = choose_heldout_repos(
            repo_bytes,
            lang=lang,
            seed=seed,
            frac=float(task["heldout_frac"]),
            min_bytes=int(task["heldout_min_bytes"]),
            max_bytes=int(task["heldout_max_bytes"]),
        )
        held_canon = {_canon(r) for r in held_repos}
    else:
        held_canon = {_canon(r) for r in pinned}
        absent = sorted(r for r in pinned if _canon(r) not in raw_repos)
        if absent:
            raise ValueError(
                f"{lang}: {len(absent)} of {len(pinned)} pinned held-out repos are not in the raw input "
                f"(first: {absent[:5]})"
            )
        held_repos = sorted(pinned)
    # Every spelling of a held-out repo (case/whitespace variants) is held out; none may reach train.
    held_set = {r for r in repo_bytes if _canon(r) in held_canon}
    variant_repos = sorted(held_set - set(held_repos))
    if variant_repos and pinned is None:
        held_info["heldout_bytes"] = sum(repo_bytes[r] for r in held_set)  # include the added spellings
        if held_info["heldout_bytes"] > held_info["hard_limit_bytes"]:
            held_info["over_hard_limit"] = True
            warnings.warn(f"{lang}: held-out is {held_info['heldout_bytes']} bytes after adding repo spelling variants, "
                          f"above the {held_info['hard_limit_bytes']}-byte limit")
    if pinned is not None:
        total_b = sum(repo_bytes.values())
        hard = min(int(task["heldout_max_bytes"]), int(total_b * MAX_HELDOUT_LANG_FRACTION))
        target = min(max(int(math.ceil(total_b * float(task["heldout_frac"]))), int(task["heldout_min_bytes"])), hard)
        held_b = sum(repo_bytes[r] for r in held_set)
        held_info = {
            "pinned": True,
            "target_bytes": target,
            "hard_limit_bytes": hard,
            "heldout_bytes": held_b,
            "below_floor": held_b < min(int(task["heldout_min_bytes"]), hard),
        }
        if held_b > hard:
            pin_warnings.append(f"{lang}: pinned held-out is {held_b} bytes, above the {hard}-byte limit for this corpus")
    train_idx = [i for i, k in enumerate(kept) if k.repo not in held_set]
    # The cap is per repository identity, not per spelling. Rows with no identity (no ``repo`` field, all
    # pooled under "unknown") are many unrelated repositories, so they are exempt from the cap.
    capped_idx = [i for i in train_idx if repository_id(kept[i].repo) is not None]
    train_repo_bytes: dict[str, int] = {}
    for i in capped_idx:
        c = _canon(kept[i].repo)
        train_repo_bytes[c] = train_repo_bytes.get(c, 0) + kept[i].nbytes

    cap = solve_repo_cap(train_repo_bytes.values(), float(task["repo_cap_frac"]))
    dropped_by_cap: set[int] = set()
    capped_repos: list[str] = []
    if cap is not None:
        dropped_by_cap = apply_repo_cap([(i, _canon(kept[i].repo), kept[i].nbytes, kept[i].sha1) for i in capped_idx], cap, seed=seed, lang=lang)
        capped_repos = sorted({kept[i].repo for i in dropped_by_cap})

    def _row(k: _KeptDoc, text: str) -> bytes:
        obj = {"text": text, "lang": lang, "repo": k.repo, "path": k.path, "license": k.license, "source": k.source, "sha1": k.sha1}
        if k.revision is not None:  # per-row provenance from the fetcher (source dataset commit); older corpora have none
            obj["revision"] = k.revision
        return (json.dumps(obj, ensure_ascii=False) + "\n").encode("utf-8")

    train_path = language_path(split_dir / "train", lang, for_write=True)
    held_path = language_path(split_dir / "heldout", lang, for_write=True)
    train_path.parent.mkdir(parents=True, exist_ok=True)
    held_path.parent.mkdir(parents=True, exist_ok=True)
    tr_docs = tr_bytes = ho_docs = ho_bytes = 0
    tr_repo_bytes: dict[str, int] = {}
    held_by_canon: dict[str, list[int]] = {}  # pinned only: canonical repo -> [docs, bytes]
    held_text_hashes: set[str] = set()
    with train_path.open("wb") as ft, held_path.open("wb") as fh, checked_path(raw_path).open("rb") as raw_f:
        for i, k in enumerate(kept):
            if k.repo in held_set:
                text = _kept_text(raw_f, k)
                fh.write(_row(k, text))
                ho_docs += 1
                ho_bytes += k.nbytes
                if pinned is not None:
                    c = held_by_canon.setdefault(_canon(k.repo), [0, 0])
                    c[0] += 1
                    c[1] += k.nbytes
                    held_text_hashes.add(hashlib.sha256(text.encode("utf-8")).hexdigest())
            elif i not in dropped_by_cap:
                ft.write(_row(k, _kept_text(raw_f, k)))
                tr_docs += 1
                tr_bytes += k.nbytes
                tr_repo_bytes[_canon(k.repo)] = tr_repo_bytes.get(_canon(k.repo), 0) + k.nbytes
    pin_stats = None
    if pinned is not None:
        src_repo_docs: dict[str, int] = {}
        src_hashes: set[str] = set()
        for row in _iter_jsonl(Path(task["pin_source_heldout"])):
            c = _canon(_source_repository(row))
            src_repo_docs[c] = src_repo_docs.get(c, 0) + 1
            src_hashes.add(hashlib.sha256(str(row.get("text") or "").encode("utf-8")).hexdigest())
        repos_detail: dict[str, dict[str, int]] = {}
        short: list[str] = []
        for r in held_repos:
            docs, nbytes = held_by_canon.get(_canon(r), [0, 0])
            src_docs = src_repo_docs.get(_canon(r), 0)
            repos_detail[r] = {"docs": docs, "bytes": nbytes, "source_docs": src_docs}
            if docs < src_docs:
                short.append(r)
        missing_docs = len(src_hashes - held_text_hashes)
        if short:
            pin_warnings.append(f"{lang}: {len(short)} pinned repos have fewer held-out docs than the source (first: {short[:5]})")
        if missing_docs:
            pin_warnings.append(f"{lang}: {missing_docs} of {len(src_hashes)} source held-out docs are not in the new held-out")
        if task.get("strict_pin") and (short or missing_docs):
            raise ValueError("strict pin: " + "; ".join(w for w in pin_warnings if "source" in w))
        pin_stats = {
            "pinned": len(held_repos),
            "found": len(held_repos),  # every pinned repo is present in raw (absence raised above)
            "found_after_near_dup": sum(1 for r in held_repos if _canon(r) in held_by_canon),
            "heldout_docs": ho_docs,
            "heldout_bytes": ho_bytes,
            "repos": repos_detail,
            "repos_with_doc_shortfall": len(short),
            "source_heldout_sha256": task["pin_source_heldout_sha256"],
            "source_heldout_docs": len(src_hashes),
            "source_heldout_docs_present": len(src_hashes & held_text_hashes),
            "source_heldout_docs_missing": missing_docs,
        }
    if pin_active:
        # Held-out docs whose substantive lines appear in train at/above the near-dup threshold. Measured, never dropped.
        with checked_path(raw_path).open("rb") as raw_f:
            held_hs = [[_line_hash(ln) for ln in substantive_lines(_kept_text(raw_f, k))] for k in kept if k.repo in held_set]
            held_line_set = {h for hs in held_hs for h in hs}
            in_train: set[int] = set()
            for i, k in enumerate(kept):
                if k.repo not in held_set and i not in dropped_by_cap:
                    for ln in substantive_lines(_kept_text(raw_f, k)):
                        h = _line_hash(ln)
                        if h in held_line_set:
                            in_train.add(h)
        exposed = [j for j, hs in enumerate(held_hs) if hs and sum(1 for h in hs if h in in_train) / len(hs) >= threshold]
        held_sizes = [k.nbytes for k in kept if k.repo in held_set]
        st["heldout_near_dup_in_train"] = {
            "threshold": threshold,
            "heldout_docs": len(held_hs),
            "docs": len(exposed),
            "bytes": sum(held_sizes[j] for j in exposed),
        }
    st.update(
        {
            "lang": lang,
            "train_docs": tr_docs,
            "train_bytes": tr_bytes,
            "train_repos": len(tr_repo_bytes),
            "heldout_docs": ho_docs,
            "heldout_bytes": ho_bytes,
            "heldout_repos": len(held_repos),
            "heldout_repo_list_sha256": _sha256_text("\n".join(held_repos)),
            "heldout_repo_list": held_repos,
            "heldout_selection": held_info,
            "pin_warnings": pin_warnings,
            "train_canon_repos": sorted(tr_repo_bytes),
            "repo_cap_bytes": cap,
            "repo_cap_applied": cap is not None,
            "repos_capped": len(capped_repos),
            "repos_capped_list": capped_repos,
            "repo_cap_truncated_docs": len(dropped_by_cap),
            "repo_cap_truncated_bytes": sum(kept[i].nbytes for i in dropped_by_cap),
            "max_repo_share_of_train": (max(tr_repo_bytes.values()) / tr_bytes) if tr_bytes else None,
            "train_sha256": compute_file_sha256(train_path),
            "heldout_sha256": compute_file_sha256(held_path),
            "seconds": round(time.time() - t0, 1),
        }
    )
    if variant_repos:
        st["heldout_variant_repos_list"] = variant_repos
    if pin_stats is not None:
        st["heldout_pin"] = pin_stats
    return st


def exclude_cross_language(split_dir: Path, names: Sequence[str], by_lang: dict[str, dict[str, Any]]) -> None:
    """Drop every held-out repository (by canonical identity, all languages' held-out sets) from EVERY language's train.

    ``split_language`` already keeps a language's own held-out repos out of its train; a repo held out in one
    language can still have files in another language's train. Held-out files are not touched. Train files that
    contain such rows are rewritten (checked paths, temp file removed on failure), and that language's train
    stats are recomputed; the new sha256 is taken while writing, so the rewritten file is not read again. Every
    language records ``cross_language_excluded`` (zeros when nothing was dropped), so the manifest reconciles:
    ``docs_after_near_dup == train_docs + heldout_docs + repo_cap_truncated_docs + cross_language_excluded.docs``
    (likewise for bytes). The repo cap was solved before this exclusion and is not re-solved. Repos without an
    identity (``unknown``) are never excluded.
    """
    union = {c for lang in names for r in by_lang[lang]["heldout_repo_list"] if (c := repository_id(r)) is not None}
    for lang in names:
        r = by_lang[lang]
        hit = set(r["train_canon_repos"]) & union
        if not hit:
            r["cross_language_excluded"] = {"docs": 0, "bytes": 0, "repos": 0}
            continue
        path = language_path(Path(split_dir) / "train", lang, for_write=True)
        tmp = checked_path(path.with_name(path.name + ".xlang-tmp"), for_write=True)
        docs = nbytes = dropped_docs = dropped_bytes = 0
        kept_repo_bytes: dict[str, int] = {}
        digest = hashlib.sha256()
        try:
            with checked_path(path).open("rb") as src, tmp.open("wb") as dst:
                for line in src:
                    if not line.strip():
                        continue
                    row = json.loads(line)
                    b = len(str(row.get("text") or "").encode("utf-8"))
                    c = _canon(_source_repository(row))
                    if c in hit:
                        dropped_docs += 1
                        dropped_bytes += b
                        continue
                    dst.write(line)
                    digest.update(line)
                    docs += 1
                    nbytes += b
                    kept_repo_bytes[c] = kept_repo_bytes.get(c, 0) + b
            os.replace(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)  # no-op after a successful replace; removes the partial temp on any failure
        r.update(
            train_docs=docs,
            train_bytes=nbytes,
            train_repos=len(kept_repo_bytes),
            max_repo_share_of_train=(max(kept_repo_bytes.values()) / nbytes) if nbytes else None,
            train_sha256=digest.hexdigest(),
            train_canon_repos=sorted(kept_repo_bytes),
            cross_language_excluded={"docs": dropped_docs, "bytes": dropped_bytes, "repos": len(hit)},
        )


def _map(fn, tasks: list[Any], workers: int, init=None) -> list[Any]:
    if workers <= 1 or len(tasks) <= 1:
        return [fn(t) for t in tasks]
    # ProcessPoolExecutor, not multiprocessing.Pool: when a worker is killed (for example by the OOM killer)
    # Pool.imap waits forever for the lost task, while the executor raises BrokenProcessPool.
    ctx = mp.get_context("spawn")
    pool = ProcessPoolExecutor(max_workers=min(workers, len(tasks)), mp_context=ctx, initializer=init)
    try:
        return list(pool.map(fn, tasks, chunksize=1))
    except BaseException:
        # The context-manager exit would wait for every queued and running language to finish before the error
        # surfaces (hours). Stop the workers first, as Pool's terminate() did.
        _stop_pool(pool)
        raise
    finally:
        pool.shutdown(wait=True)


def _stop_pool(pool: ProcessPoolExecutor) -> None:
    """Kill every worker of ``pool`` and drop its queue.

    The worker table must be read BEFORE ``shutdown``: ``shutdown(wait=False)`` sets ``pool._processes`` to None
    (and 3.14's ``terminate_workers`` is a no-op once the table is gone), after which the running workers can no
    longer be found and keep the interpreter alive until their tasks finish.
    """
    terminate = getattr(pool, "terminate_workers", None)  # 3.14+
    procs = list((getattr(pool, "_processes", None) or {}).values())
    if terminate is not None:
        terminate()
    pool.shutdown(wait=False, cancel_futures=True)
    for proc in procs:
        try:
            proc.terminate()
        except (OSError, ValueError, AttributeError):
            pass
    for proc in procs:
        try:
            proc.join(10)
        except (OSError, ValueError, AssertionError, AttributeError):
            pass


def write_combined_heldout(held_dir: Path, langs: Sequence[str], dest: Path) -> dict[str, Any]:
    """``heldout_clean.jsonl``: per-language held-out files interleaved round-robin (sorted language order)."""
    streams = []
    for lang in sorted(langs):
        p = language_path(held_dir, lang)
        streams.append([ln for ln in p.read_bytes().split(b"\n") if ln.strip()] if p.is_file() else [])
    n = 0
    with checked_path(dest, for_write=True).open("wb") as f:
        for r in range(max((len(s) for s in streams), default=0)):
            for s in streams:
                if r < len(s):
                    f.write(s[r] + b"\n")
                    n += 1
    return {"docs": n, "sha256": compute_file_sha256(dest)}


def run_split(
    *,
    raw_dir: Path,
    split_dir: Path,
    seed: int = 1337,
    langs: Sequence[str] | None = None,
    workers: int = 6,
    near_dup_threshold: float = NEAR_DUP_LINE_FRACTION,
    heldout_frac: float = DEFAULT_HELDOUT_FRAC,
    heldout_min_bytes: int = DEFAULT_HELDOUT_MIN_BYTES,
    heldout_max_bytes: int = DEFAULT_HELDOUT_MAX_BYTES,
    repo_cap_frac: float = DEFAULT_REPO_CAP_FRAC,
    heldout_repos_from: Path | None = None,
    strict_pin: bool = False,
    pin_allow_new_langs: bool = False,
) -> dict[str, Any]:
    """Publish a complete split generation. Serialize rebuilds with readers using older snapshots."""
    split_dir = Path(split_dir)
    _recover_publication(split_dir, SPLIT_MANIFEST_NAME)
    split_dir.parent.mkdir(parents=True, exist_ok=True)
    with _staging_dir(split_dir) as temp:
        staging = Path(temp) / "generation"
        manifest = _build_split(
            raw_dir=raw_dir, split_dir=staging, seed=seed, langs=langs, workers=workers,
            near_dup_threshold=near_dup_threshold, heldout_frac=heldout_frac,
            heldout_min_bytes=heldout_min_bytes, heldout_max_bytes=heldout_max_bytes,
            repo_cap_frac=repo_cap_frac, manifest_dir=split_dir, heldout_repos_from=heldout_repos_from,
            strict_pin=strict_pin, pin_allow_new_langs=pin_allow_new_langs,
        )
        _publish_generation(staging, split_dir, manifest, SPLIT_MANIFEST_NAME)
    return manifest


def _build_split(
    *,
    raw_dir: Path,
    split_dir: Path,
    seed: int = 1337,
    langs: Sequence[str] | None = None,
    workers: int = 6,
    near_dup_threshold: float = NEAR_DUP_LINE_FRACTION,
    heldout_frac: float = DEFAULT_HELDOUT_FRAC,
    heldout_min_bytes: int = DEFAULT_HELDOUT_MIN_BYTES,
    heldout_max_bytes: int = DEFAULT_HELDOUT_MAX_BYTES,
    repo_cap_frac: float = DEFAULT_REPO_CAP_FRAC,
    manifest_dir: Path | None = None,
    heldout_repos_from: Path | None = None,
    strict_pin: bool = False,
    pin_allow_new_langs: bool = False,
) -> dict[str, Any]:
    t0 = time.time()
    raw_dir, split_dir = checked_path(Path(raw_dir)), Path(split_dir)
    avail = sorted(p.stem for p in raw_dir.glob("*.jsonl"))
    names = sorted(langs) if langs else avail
    names = [validate_language(name) for name in names]
    if len({n.casefold() for n in names}) != len(names) or any(n.casefold() in {"clean", "heldout_clean"} for n in names):
        raise ValueError("language filenames collide with another split or heldout artifact")
    missing = [n for n in names if n not in avail]
    if missing:
        raise FileNotFoundError(f"No raw jsonl for languages {missing} in {raw_dir}")
    raw_paths = {n: language_path(raw_dir, n) for n in names}
    combined_path = checked_path(split_dir / "heldout" / "heldout_clean.jsonl", for_write=True)
    # Staging is private; the published destination is where links and hardlinks matter.
    final_dir = Path(manifest_dir) if manifest_dir is not None else split_dir
    for n in names:
        language_path(final_dir / "train", n, for_write=True)
        language_path(final_dir / "heldout", n, for_write=True)
    checked_path(final_dir / "heldout" / "heldout_clean.jsonl", for_write=True)
    checked_path(final_dir / SPLIT_MANIFEST_NAME, for_write=True)
    if heldout_repos_from is None and (strict_pin or pin_allow_new_langs):
        raise ValueError("--strict-pin and --pin-allow-new-langs need --heldout-repos-from")
    pin = (load_heldout_pin(Path(heldout_repos_from), names, final_dir, allow_new_langs=pin_allow_new_langs)
           if heldout_repos_from is not None else None)
    tasks = [
        {
            "lang": n,
            "raw_path": str(raw_paths[n]),
            "split_dir": str(split_dir),
            "seed": seed,
            "near_dup_threshold": near_dup_threshold,
            "heldout_frac": heldout_frac,
            "heldout_min_bytes": heldout_min_bytes,
            "heldout_max_bytes": heldout_max_bytes,
            "repo_cap_frac": repo_cap_frac,
            "pinned_repos": pin["repos"].get(n) if pin is not None else None,
            "pin_source_heldout": pin["source_heldout"][n]["path"] if pin is not None and n in pin["source_heldout"] else None,
            "pin_source_heldout_sha256": pin["source_heldout"][n]["sha256"] if pin is not None and n in pin["source_heldout"] else None,
            "pin_active": pin is not None,
            "strict_pin": strict_pin,
        }
        for n in sorted(names, key=lambda n: -raw_paths[n].stat().st_size)  # biggest first
    ]
    results = _map(split_language, tasks, workers)
    by_lang = {r["lang"]: r for r in results}
    exclude_cross_language(split_dir, names, by_lang)
    combined = write_combined_heldout(split_dir / "heldout", names, combined_path)
    all_held_repos = sorted(f"{lang}:{repo}" for lang in names for repo in by_lang[lang]["heldout_repo_list"])
    manifest = {
        "schema": "orrery-multilang-split-v1",
        "format": FORMAT_MARKER,
        "seed": seed,
        "raw_dir": portable_path(raw_dir, manifest_dir if manifest_dir is not None else split_dir),
        "params": {
            "near_dup_threshold": near_dup_threshold,
            "near_dup_line_hash": "blake2b-64",
            "near_dup_order": "file order",
            "heldout_frac": heldout_frac,
            "heldout_min_bytes": heldout_min_bytes,
            "heldout_max_bytes": heldout_max_bytes,
            "heldout_max_language_fraction": MAX_HELDOUT_LANG_FRACTION,
            "repo_cap_frac": repo_cap_frac,
            "strips_metadata_first_line": list(META_PREFIXES),
        },
        "heldout_repo_list_sha256": _sha256_text("\n".join(all_held_repos)),
        "heldout_clean": {"file": "heldout/heldout_clean.jsonl", **combined},
        "languages": {
            lang: {k: v for k, v in by_lang[lang].items() if k not in ("heldout_repo_list", "repos_capped_list", "pin_warnings", "train_canon_repos")}
            | {"heldout_repos_list": by_lang[lang]["heldout_repo_list"], "repos_capped_list": by_lang[lang]["repos_capped_list"]}
            for lang in names
        },
        "totals": {
            "train_bytes": sum(r["train_bytes"] for r in results),
            "train_docs": sum(r["train_docs"] for r in results),
            "heldout_bytes": sum(r["heldout_bytes"] for r in results),
            "heldout_docs": sum(r["heldout_docs"] for r in results),
            "near_dup_removed_docs": sum(r["near_dup_removed_docs"] for r in results),
            "near_dup_removed_bytes": sum(r["near_dup_removed_bytes"] for r in results),
            "repo_cap_truncated_bytes": sum(r["repo_cap_truncated_bytes"] for r in results),
        },
        "wall_seconds": round(time.time() - t0, 1),
    }
    cross = [by_lang[n]["cross_language_excluded"] for n in names if "cross_language_excluded" in by_lang[n]]
    if cross:
        manifest["totals"]["cross_language_excluded_docs"] = sum(c["docs"] for c in cross)
        manifest["totals"]["cross_language_excluded_bytes"] = sum(c["bytes"] for c in cross)
    if pin is not None:
        warnings_all = [w for lang in names for w in by_lang[lang]["pin_warnings"]]
        manifest["heldout_pin"] = {
            "source": pin["label"],
            "source_sha256": pin["sha256"],
            "source_heldout_repo_list_sha256": pin["source_heldout_repo_list_sha256"],
            "source_generation_dir": pin["source_generation_dir"],
            "strict": strict_pin,
            "allow_new_langs": pin_allow_new_langs,
            "unpinned_languages": pin["unpinned"],
            "languages": {
                n: ({k: by_lang[n]["heldout_pin"][k] for k in ("pinned", "found", "found_after_near_dup")}
                    if "heldout_pin" in by_lang[n] else None)
                for n in names
            },
            "heldout_near_dup_in_train_docs": sum(by_lang[n]["heldout_near_dup_in_train"]["docs"] for n in names),
            "warnings": warnings_all,
        }
    _write_json(split_dir / SPLIT_MANIFEST_NAME, manifest)
    return manifest


# --------------------------------------------------------------------------------------------------------------
# stage 2: mixing math (pure)
# --------------------------------------------------------------------------------------------------------------
def temperature_weights(bytes_by_lang: dict[str, int], alpha: float) -> dict[str, float]:
    """weight_l = bytes_l**alpha / sum(bytes**alpha). Languages with no bytes get weight 0."""
    raw = {k: (float(v) ** alpha if v > 0 else 0.0) for k, v in bytes_by_lang.items()}
    z = sum(raw.values())
    if z <= 0:
        raise ValueError("no language has any bytes")
    return {k: v / z for k, v in raw.items()}


def plan_budgets(
    avail_tokens: dict[str, int],
    bytes_by_lang: dict[str, int],
    *,
    alpha: float = 0.5,
    total_tokens: int | None = None,
    max_repeat: float = 4.0,
) -> dict[str, dict[str, Any]]:
    """Per-language token budget for one epoch of the mix.

    ``planned_tokens`` = weight * total (uncapped). ``budget_tokens`` additionally respects
    ``max_repeat * available``; what a capped language cannot absorb is water-filled to the others in proportion
    to their weights. ``repeat`` = budget / available (<1 means subsampling).
    """
    if max_repeat <= 0:
        raise ValueError("max_repeat must be > 0")
    weights = temperature_weights(bytes_by_lang, alpha)
    total = int(sum(avail_tokens.values()) if total_tokens is None else total_tokens)
    langs = sorted(avail_tokens)
    planned = {k: weights[k] * total for k in langs}
    budget: dict[str, float] = {}
    active = [k for k in langs if weights[k] > 0 and avail_tokens[k] > 0]
    remaining = float(total)
    while active:
        wsum = sum(weights[k] for k in active)
        over = [k for k in active if remaining * weights[k] / wsum > max_repeat * avail_tokens[k] + 1e-9]
        if not over:
            for k in active:
                budget[k] = remaining * weights[k] / wsum
            break
        for k in over:
            budget[k] = max_repeat * avail_tokens[k]
            remaining -= budget[k]
            active.remove(k)
    out: dict[str, dict[str, Any]] = {}
    for k in langs:
        b = budget.get(k, 0.0)
        out[k] = {
            "weight": weights[k],
            "bytes": int(bytes_by_lang[k]),
            "available_tokens": int(avail_tokens[k]),
            "planned_tokens": planned[k],
            "budget_tokens": int(round(b)),
            "repeat": (b / avail_tokens[k]) if avail_tokens[k] else 0.0,
            "capped_by_max_repeat": avail_tokens[k] > 0 and b >= max_repeat * avail_tokens[k] - 1e-6 and planned[k] > b + 1e-6,
        }
    return out


def select_multiplicity(lens: np.ndarray, budget: int, rng: np.random.Generator) -> np.ndarray:
    """Copies per doc: floor(budget/total) full passes plus a seeded random doc subset for the remainder.

    The remainder takes docs in random order until the running token count reaches the remainder (overshoot is at
    most one document). Returns int32 multiplicities.
    """
    n = len(lens)
    total = int(lens.sum())
    mult = np.zeros(n, dtype=np.int32)
    if n == 0 or total == 0 or budget <= 0:
        return mult
    k, rem = divmod(int(budget), total)
    mult += k
    if rem > 0:
        perm = rng.permutation(n)
        cum = np.cumsum(lens[perm], dtype=np.int64)
        j = min(int(np.searchsorted(cum, rem, side="left")) + 1, n)
        mult[perm[:j]] += 1
    return mult


# --------------------------------------------------------------------------------------------------------------
# stage 2: tokenization worker
# --------------------------------------------------------------------------------------------------------------
def _worker_init() -> None:
    os.environ.setdefault("RAYON_NUM_THREADS", "2")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "true")


def load_tokenizer(tokenizer_dir: str | Path):
    from transformers import PreTrainedTokenizerFast

    tok = PreTrainedTokenizerFast.from_pretrained(str(tokenizer_dir), local_files_only=True)
    if len(tok) > 65536:
        raise ValueError(f"vocab size {len(tok)} does not fit uint16 shards")
    if tok.convert_tokens_to_ids(formats.EOS) != formats.EOS_ID:
        raise ValueError(f"tokenizer {formats.EOS} id is {tok.convert_tokens_to_ids(formats.EOS)}, expected {formats.EOS_ID}")
    return tok


def file_sep_token_id(tok) -> int | None:
    return tok.get_vocab().get(formats.FILE_SEP)


def encode_documents(tok, docs: Sequence[tuple[str, str]], sep_id: int | None) -> list[np.ndarray]:
    """(path, text) -> uint16 arrays ``[<|file_sep|>] + tokens(path\\ncode) + [<eos>]`` (literal encoding, no BOS)."""
    bodies = []
    for path, text in docs:
        doc = formats.build_file_document(path, text)
        bodies.append(doc[len(formats.FILE_SEP):] if sep_id is not None else doc)
    ids = encode_literal_batch(tok, bodies)
    head = [sep_id] if sep_id is not None else []
    return [np.asarray(head + i + [formats.EOS_ID], dtype=np.uint16) for i in ids]


_NPY_HEADER_BYTES = 128  # fixed, 64-aligned .npy header so the shape can be patched after streaming


def _npy_u16_header(n_items: int) -> bytes:
    """Version-1.0 .npy header for a 1-D little-endian uint16 array of ``n_items`` elements, padded to a
    fixed ``_NPY_HEADER_BYTES`` so the same bytes can be rewritten once the final length is known."""
    text = "{'descr': '<u2', 'fortran_order': False, 'shape': (%d,), }" % int(n_items)
    hlen = _NPY_HEADER_BYTES - 10
    body = text.encode("latin1")
    if len(body) + 1 > hlen:
        raise ValueError("token count too large for the fixed .npy header")
    return b"\x93NUMPY\x01\x00" + struct.pack("<H", hlen) + body.ljust(hlen - 1, b" ") + b"\n"


def tokenize_language(task: dict[str, Any]) -> dict[str, Any]:
    """Tokenize one language's train file into the cache. Token ids are streamed to ``<lang>.tok.npy`` one
    batch at a time (peak RAM is one batch, not two copies of the language); the header is patched at the end."""
    lang = validate_language(task["lang"])
    checked_path(Path(task["train_path"]))
    expected_sha = task.get("tokenizer_sha256")
    if expected_sha is not None and compute_tokenizer_sha256(task["tokenizer_dir"]) != expected_sha:
        raise ValueError(f"{lang}: tokenizer.json changed after the build started (expected sha256 {expected_sha})")
    tok = load_tokenizer(task["tokenizer_dir"])
    if expected_sha is not None and compute_tokenizer_sha256(task["tokenizer_dir"]) != expected_sha:
        raise ValueError(f"{lang}: tokenizer.json changed while it was loaded (expected sha256 {expected_sha})")
    sep_id = file_sep_token_id(tok)
    frac = float(task["sample_fraction"])
    cache = checked_path(Path(task["cache_dir"]))
    cache.mkdir(parents=True, exist_ok=True)
    lens = array("q")
    digests = bytearray()
    n_tokens = 0
    nbytes = 0
    batch: list[tuple[str, str]] = []
    repositories: list[str] = []
    unknown_repo_doc_bytes: dict[int, int] = {}
    tok_path = language_path(cache, lang, ".tok.npy", for_write=True)

    with tok_path.open("wb") as tok_f:
        tok_f.write(_npy_u16_header(0))

        def flush() -> None:
            nonlocal n_tokens
            if batch:
                for a in encode_documents(tok, batch, sep_id):
                    tok_f.write(a.astype("<u2", copy=False).tobytes())
                    lens.append(len(a))
                    n_tokens += len(a)
                batch.clear()

        for row in _iter_jsonl(Path(task["train_path"])):
            if frac < 1.0 and _unit_key(str(row.get("sha1") or row.get("path") or "")) >= frac:
                continue
            text = row["text"]
            repo = _source_repository(row)
            source_bytes = len(text.encode("utf-8"))
            if repository_id(repo) is None:
                unknown_repo_doc_bytes[len(repositories)] = source_bytes
            repositories.append(repo)
            nbytes += source_bytes
            batch.append((str(row.get("path") or ""), text))
            digests += _twin_digest(batch[-1][0], text)
            if len(batch) >= 256:
                flush()
        flush()
        tok_f.seek(0)
        tok_f.write(_npy_u16_header(n_tokens))
    np.save(language_path(cache, lang, ".len.npy", for_write=True), np.frombuffer(lens, dtype=np.int64) if len(lens) else np.zeros(0, dtype=np.int64))
    np.save(
        language_path(cache, lang, _TWIN_SUFFIX, for_write=True),
        np.frombuffer(bytes(digests), dtype="<u8").reshape(-1, 2) if digests else np.zeros((0, 2), dtype="<u8"),
    )
    _write_json(language_path(cache, lang, ".repos.json", for_write=True), repositories)
    return {
        "lang": lang, "docs": int(len(lens)), "bytes": int(nbytes), "tokens": int(n_tokens),
        "unknown_repo_doc_bytes": unknown_repo_doc_bytes,
    }


# --------------------------------------------------------------------------------------------------------------
# stage 2: assembly
# --------------------------------------------------------------------------------------------------------------
def _copy_with_sha(src: Path, dst: Path) -> str:
    checked_path(dst.parent).mkdir(parents=True, exist_ok=True)
    shutil.copyfile(checked_path(src), checked_path(dst, for_write=True))
    return compute_file_sha256(dst)


def _entry_type(path: Path) -> str | None:
    try:
        info = path.lstat()
    except FileNotFoundError:
        return None
    if getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT:
        return "other"
    if stat.S_ISREG(info.st_mode):
        return "file"
    if stat.S_ISDIR(info.st_mode):
        return "dir"
    return "other"


def _generation_name(value: str) -> str:
    if not isinstance(value, str) or not re.fullmatch(r"gen-[a-f0-9]{32}", value):
        raise ValueError(f"invalid generation name: {value!r}")
    return value


_JOURNAL = ".publication.json"
_SHARD_SIDECARS = {Path(VERIFIED_CACHE_NAME), Path("training_repositories.json")}


def _inventory(manifest: dict | None, name: str) -> set[Path]:
    """Enumerate only names the builder creates, including optional legacy cache entries."""
    if manifest is None:
        return set()
    langs = [validate_language(lang) for lang in manifest.get("languages", manifest.get("mix", {}).get("per_language", {}))]
    if name == SPLIT_MANIFEST_NAME:
        if manifest.get("schema") != "orrery-multilang-split-v1":
            raise ValueError("unrecognized split publication manifest")
        base = Path(_generation_name(manifest["generation_dir"])) if "generation_dir" in manifest else Path()
        files = {base / folder / f"{lang}.jsonl" for folder in ("train", "heldout") for lang in langs}
        files.add(base / "heldout" / "heldout_clean.jsonl")
        if base != Path():
            files.add(base / name)
        return files

    if manifest.get("dataset") != "orrery-multilang-code-v1":
        raise ValueError("unrecognized shard publication manifest")
    prefix = _generation_name(manifest["generation"]) + "-" if "generation" in manifest else ""
    files = set()
    rows = [manifest["shards"]["val"], *manifest["shards"]["train_shards"]]
    for index, row in enumerate(rows):
        expected = prefix + ("val.bin" if index == 0 else f"train_{index - 1:03d}.bin")
        if row["filename"] != expected:
            raise ValueError(f"unexpected shard filename: {row['filename']!r}")
        files.add(Path(expected))
    heldout = {prefix + f"heldout_{lang}.jsonl" for lang in [*langs, "clean"]}
    cache_languages = set(langs)
    for filename in manifest.get("heldout_files_sha256", {}):
        # Older manifests omitted languages with no training rows from the mix
        # while still listing their held-out files and hashes explicitly.
        if not prefix and filename.startswith("heldout_") and filename.endswith(".jsonl"):
            lang = validate_language(filename[len("heldout_"):-len(".jsonl")])
            if lang != "clean":
                cache_languages.add(lang)
        elif filename not in heldout:
            raise ValueError(f"unexpected held-out filename: {filename!r}")
        files.add(Path(filename))
    if "token_cache_dir" in manifest or not prefix:
        cache = manifest.get("token_cache_dir", ".tok_cache")
        if cache != (prefix + "cache" if prefix else ".tok_cache"):
            raise ValueError("unexpected token cache directory")
        # Fixed-name builders only began writing repository caches when they
        # started recording training_repositories in the shard manifest.
        suffixes = (".tok.npy", ".len.npy")
        if prefix or isinstance(manifest.get("training_repositories"), list):
            suffixes += (".repos.json",)
        if (manifest.get("val_duplicate_exclusion") or {}).get("match") == _TWIN_MATCH:
            suffixes += (_TWIN_SUFFIX,)
        files.update(Path(cache) / (lang + suffix) for lang in cache_languages for suffix in suffixes)
    return files


def _check_tree(root: Path, allowed: set[Path]) -> None:
    """Reject every unexpected entry and every link, junction, or other non-regular object."""
    directories = {parent for name in allowed for parent in name.parents}
    def visit(directory: Path) -> None:
        for item in (root / directory).iterdir():
            relative = directory / item.name
            kind = _entry_type(item)
            if relative in directories and kind == "dir":
                visit(relative)
            elif relative not in allowed or kind != "file":
                raise ValueError(f"refusing destination with unrelated or unsafe entry: {item}")
    visit(Path())


def _sync_dir(path: Path) -> None:
    if os.name != "nt":
        fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


def _sync_file(path: Path) -> None:
    with path.open("r+b") as stream:
        os.fsync(stream.fileno())


def _move_published(source: Path, dest: Path) -> None:
    # MoveFileExW with WRITE_THROUGH is the Windows counterpart of rename + directory fsync.
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes

        move = ctypes.WinDLL("kernel32", use_last_error=True).MoveFileExW
        move.argtypes = (wintypes.LPCWSTR, wintypes.LPCWSTR, wintypes.DWORD)
        move.restype = wintypes.BOOL
        if not move(str(source), str(dest), 0x1 | 0x8):  # REPLACE_EXISTING | WRITE_THROUGH
            raise ctypes.WinError(ctypes.get_last_error())
    else:
        os.replace(source, dest)
        _sync_dir(dest.parent)


def _read_metadata(path: Path) -> dict | None:
    kind = _entry_type(path)
    if kind is None:
        return None
    if kind != "file":
        raise ValueError(f"refusing unrelated or unsafe metadata entry: {path}")
    metadata = json.loads(path.read_bytes())
    if not isinstance(metadata, dict):
        raise ValueError(f"invalid publication metadata: {path}")
    return metadata


def _finish_publication(root: Path, obsolete: set[Path], active: set[Path]) -> None:
    """Only unlink known files; even an unexpected raced-in directory cannot be recursively removed."""
    obsolete -= active
    directories = {p for f in obsolete for p in f.parents if p != Path()}
    active_dirs = {p for f in active for p in f.parents}
    for file in sorted(obsolete):
        (root / file).unlink(missing_ok=True)
    for directory in sorted(directories, key=lambda p: len(p.parts), reverse=True):
        if (root / directory).is_dir():
            _sync_dir(root / directory)
            if directory not in active_dirs:
                (root / directory).rmdir()
    _sync_dir(root)
    (root / _JOURNAL).unlink()
    _sync_dir(root)


def _recover_publication(root: Path, name: str) -> None:
    kind = _entry_type(root)
    if kind is None:
        return
    if kind != "dir":
        raise ValueError(f"publication destination must be a real directory: {root}")
    current = _read_metadata(root / name)
    journal = _read_metadata(root / _JOURNAL)
    active = _inventory(current, name)
    allowed = active | {Path(name)}
    if name == "manifest.json" and current is not None:
        allowed |= _SHARD_SIDECARS
    if journal is None:
        _check_tree(root, allowed)
        return
    if journal.get("manifest_name") != name:
        raise ValueError(f"unrecognized publication journal in {root}")
    old, new = journal["previous"], journal["candidate"]
    if not isinstance(new, dict) or (current != new and current != old):
        raise ValueError(f"publication journal does not match the committed manifest in {root}")
    obsolete = _inventory(old if current == new else new, name)
    if current == new and name == "manifest.json":
        obsolete |= _SHARD_SIDECARS
    _check_tree(root, allowed | obsolete | {Path(_JOURNAL)})
    _finish_publication(root, obsolete, active)


_STAGING_OWNER = ".owner.json"
_TWIN_MIN_TEXT_BYTES = 128  # shorter documents are matched on path + text (a trivial file is not a contamination signal)
_TWIN_SUFFIX = ".txt.npy"  # per-document content digests, written next to ``.len.npy`` by new builds
_TWIN_MATCH = "document-text-blake2b-16"


def _twin_digest(path: str, text: str) -> bytes:
    """16-byte identity of a document for validation-twin removal: the code text alone for any document of at
    least ``_TWIN_MIN_TEXT_BYTES`` bytes (the same file under another path or language is the same document),
    path + text below that."""
    raw = text.encode("utf-8", "surrogatepass")
    if len(raw) < _TWIN_MIN_TEXT_BYTES:
        raw = path.encode("utf-8", "surrogatepass") + bytes(1) + raw
    return hashlib.blake2b(raw, digest_size=16).digest()


def _pid_alive(pid: int) -> bool:
    """True when a process with this id exists. Never uses os.kill on Windows (it would terminate it)."""
    if pid <= 0:
        return False
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.OpenProcess.restype = wintypes.HANDLE
        kernel32.OpenProcess.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
        kernel32.GetExitCodeProcess.argtypes = (wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD))
        kernel32.CloseHandle.argtypes = (wintypes.HANDLE,)
        handle = kernel32.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
        if not handle:
            return ctypes.get_last_error() == 5  # access denied: it exists
        try:
            code = wintypes.DWORD()
            return bool(kernel32.GetExitCodeProcess(handle, ctypes.byref(code))) and code.value == 259  # STILL_ACTIVE
        finally:
            kernel32.CloseHandle(handle)
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _dir_size(path: Path) -> int:
    total = 0
    for root, _dirs, files in os.walk(path):
        for name in files:
            try:
                total += os.lstat(os.path.join(root, name)).st_size
            except OSError:
                pass
    return total


def reclaim_stale_staging(dest: Path) -> list[Path]:
    """Remove ``.<dest>.staging-*`` siblings left behind by a killed build and return them.

    Each live staging directory carries ``.owner.json`` with its builder's pid and host name. A directory whose
    owner pid is no longer running on this host is deleted; one owned by another host (a shared filesystem) is
    never touched, because its pid cannot be checked from here; one without an owner file (written by an older version) cannot be attributed, so it
    is only reported with its size. Only real directories are considered; links are never followed or removed.
    """
    dest = Path(dest)
    removed: list[Path] = []
    for entry in sorted(dest.parent.glob(f".{dest.name}.staging-*")):
        if _entry_type(entry) != "dir":
            continue
        owner = entry / _STAGING_OWNER
        pid = None
        host = None
        if _entry_type(owner) == "file":
            try:
                meta = json.loads(owner.read_bytes())
                value = meta.get("pid")
                pid = value if isinstance(value, int) else None
                host = meta.get("host") if isinstance(meta.get("host"), str) else None
            except (OSError, ValueError, AttributeError):
                pid = None
        if pid is None:
            warnings.warn(f"{entry} has no owner file ({_dir_size(entry) / 1e9:.2f} GB); delete it by hand if no build is running")
            continue
        if host is not None and host != socket.gethostname():
            continue  # another machine's builder: its liveness cannot be judged from this host
        if _pid_alive(pid):
            continue
        shutil.rmtree(entry, ignore_errors=True)
        if not entry.exists():
            removed.append(entry)
        else:
            warnings.warn(f"could not remove stale staging directory {entry}")
    return removed


class _staging_dir:
    """``tempfile.TemporaryDirectory`` next to ``dest`` that first reclaims dead builders' leftovers and
    records this process as the owner so a concurrent build is never reclaimed."""

    def __init__(self, dest: Path) -> None:
        self._dest = Path(dest)
        self._inner: tempfile.TemporaryDirectory | None = None

    def __enter__(self) -> str:
        reclaim_stale_staging(self._dest)
        self._inner = tempfile.TemporaryDirectory(prefix=f".{self._dest.name}.staging-", dir=self._dest.parent)
        try:
            Path(self._inner.name, _STAGING_OWNER).write_text(
                json.dumps({"pid": os.getpid(), "host": socket.gethostname()}), encoding="utf-8")
        except BaseException:
            self._inner.cleanup()
            raise
        return self._inner.name

    def __exit__(self, *exc: object) -> None:
        assert self._inner is not None
        self._inner.cleanup()


def _publish_generation(staging: Path, dest: Path, manifest: dict, name: str) -> None:
    """A durable journal authorizes cleanup. Only the atomic replacement of name commits data."""
    generation = "gen-" + uuid.uuid4().hex
    work = staging.parent
    previous = _read_metadata(dest / name)
    if name == SPLIT_MANIFEST_NAME:
        manifest["generation_dir"] = generation
        hashes = {Path(folder) / f"{lang}.jsonl": meta[folder + "_sha256"]
                  for lang, meta in manifest["languages"].items() for folder in ("train", "heldout")}
        hashes[Path("heldout/heldout_clean.jsonl")] = manifest["heldout_clean"]["sha256"]
        _write_json(staging / name, manifest)
        _sync_file(staging / name)
        installs = [(staging, dest / generation)]
    else:
        manifest["generation"] = generation
        hashes = {}
        installs = []
        for row in [manifest["shards"]["val"], *manifest["shards"]["train_shards"]]:
            logical = row["filename"]
            hashes[Path(logical)] = row["sha256"]
            row["filename"] = f"{generation}-{logical}"
            installs.append((staging / logical, dest / row["filename"]))
        held = manifest["heldout_files_sha256"]
        manifest["heldout_files"] = {logical: f"{generation}-{logical}" for logical in held}
        manifest["heldout_files_sha256"] = {manifest["heldout_files"][logical]: sha for logical, sha in held.items()}
        for logical, actual in manifest["heldout_files"].items():
            hashes[Path(logical)] = held[logical]
            installs.append((staging / logical, dest / actual))
        cache = staging / ".tok_cache"
        if cache.is_dir():
            manifest["token_cache_dir"] = generation + "-cache"
            for p in cache.iterdir():
                _sync_file(p)
            _sync_dir(cache)
            installs.append((cache, dest / manifest["token_cache_dir"]))

    for relative, expected in hashes.items():
        path = staging / relative
        if compute_file_sha256(path) != expected:
            raise OSError(f"{path}: staged file SHA-256 mismatch")
        _sync_file(path)
    if name == SPLIT_MANIFEST_NAME:
        for directory in (staging / "train", staging / "heldout", staging):
            _sync_dir(directory)

    commit = work / name
    _write_json(commit, manifest)
    _sync_file(commit)
    journal = work / _JOURNAL
    _write_json(journal, {"manifest_name": name, "previous": previous, "candidate": manifest})
    _sync_file(journal)
    dest.mkdir(exist_ok=True)
    _sync_dir(dest.parent)
    # Refuse conflicting entries before the journal can authorize cleanup of a new name.
    _recover_publication(dest, name)
    if any(_entry_type(target) is not None for _, target in installs):
        raise ValueError(f"publication generation already exists in {dest}")
    _move_published(journal, dest / _JOURNAL)
    for source, target in installs:
        _move_published(source, target)
    _move_published(commit, dest / name)
    _recover_publication(dest, name)


def run_shards(
    *,
    split_dir: Path,
    tokenizer_dir: Path,
    out_dir: Path,
    seed: int = 1337,
    alpha: float = 0.5,
    total_tokens: int | None = None,
    max_repeat: float = 4.0,
    val_tokens: int = 2_000_000,
    shard_tokens: int = 8_000_000,
    sample_fraction: float = 1.0,
    workers: int = 6,
    keep_cache: bool = False,
    verify_seq_len: int = 1024,
) -> dict[str, Any]:
    """Stage and verify data, then atomically publish a manifest.

    Serialize writers. A reader needing an old manifest across a rebuild must also
    coordinate with the writer, since obsolete payloads are unlinked after commit.
    """
    out_dir = Path(out_dir)
    _recover_publication(out_dir, "manifest.json")
    out_dir.parent.mkdir(parents=True, exist_ok=True)
    with _staging_dir(out_dir) as temp:
        staging = Path(temp) / "generation"
        manifest = _build_shards(
            split_dir=split_dir, tokenizer_dir=tokenizer_dir, out_dir=staging,
            seed=seed, alpha=alpha, total_tokens=total_tokens, max_repeat=max_repeat,
            val_tokens=val_tokens, shard_tokens=shard_tokens, sample_fraction=sample_fraction,
            workers=workers, keep_cache=keep_cache, verify_seq_len=verify_seq_len,
            manifest_dir=out_dir,
        )
        _publish_generation(staging, out_dir, manifest, "manifest.json")
    return manifest


def _verify_split_files(split_dir: Path, split_manifest: dict[str, Any], languages: Sequence[str]) -> None:
    """Refuse to build shards from split files that differ from what the split manifest recorded."""
    expected = [
        (split_dir / side / f"{lang}.jsonl", split_manifest["languages"][lang].get(key), f"{lang} {side}")
        for lang in languages for side, key in (("train", "train_sha256"), ("heldout", "heldout_sha256"))
    ]
    clean = split_manifest.get("heldout_clean")
    if isinstance(clean, dict):
        expected.append((split_dir / "heldout" / "heldout_clean.jsonl", clean.get("sha256"), "heldout_clean"))
    for path, digest, label in expected:
        if not isinstance(digest, str) or not digest:
            raise ValueError(f"split manifest records no sha256 for {label}; refusing to read unverified files")
        if compute_file_sha256(path) != digest:
            raise ValueError(f"{label}: {path} does not match the sha256 in the split manifest")


def _build_shards(
    *,
    split_dir: Path,
    tokenizer_dir: Path,
    out_dir: Path,
    seed: int = 1337,
    alpha: float = 0.5,
    total_tokens: int | None = None,
    max_repeat: float = 4.0,
    val_tokens: int = 2_000_000,
    shard_tokens: int = 8_000_000,
    sample_fraction: float = 1.0,
    workers: int = 6,
    keep_cache: bool = False,
    verify_seq_len: int = 1024,
    manifest_dir: Path | None = None,
) -> dict[str, Any]:
    t0 = time.time()
    split_dir, tokenizer_dir, out_dir = Path(split_dir), Path(tokenizer_dir), Path(out_dir)
    manifest_tok_dir = relative_tokenizer_dir(tokenizer_dir, manifest_dir if manifest_dir is not None else out_dir)
    split_manifest_path = checked_path(split_dir / SPLIT_MANIFEST_NAME)
    split_bytes = split_manifest_path.read_bytes()
    split_manifest = json.loads(split_bytes)
    split_languages = sorted(validate_language(lang) for lang in split_manifest["languages"])
    if "clean" in split_languages or "heldout_clean" in split_languages:
        raise ValueError("language conflicts with the combined heldout output")
    split_dir = split_generation_dir(split_dir, split_manifest)
    checked_path(out_dir)
    for output in [out_dir / "val.bin", out_dir / "manifest.json", *out_dir.glob("train_*.bin")]:
        checked_path(output, for_write=True)
    for lang in split_languages:
        language_path(split_dir / "train", lang)
        language_path(split_dir / "heldout", lang)
        checked_path(out_dir / f"heldout_{lang}.jsonl", for_write=True)
    checked_path(out_dir / "heldout_clean.jsonl", for_write=True)
    checked_path(split_dir / "heldout" / "heldout_clean.jsonl")
    _verify_split_files(split_dir, split_manifest, split_languages)
    if not (0.0 < sample_fraction <= 1.0):
        raise ValueError("sample_fraction must be in (0, 1]")
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = out_dir / ".tok_cache"
    # Pin the tokenizer before any worker starts; workers and the manifest write must see the same bytes.
    tok_sha = compute_tokenizer_sha256(tokenizer_dir)
    tasks = [
        {
            "lang": lang,
            "train_path": str(language_path(split_dir / "train", lang)),
            "tokenizer_dir": str(tokenizer_dir),
            "tokenizer_sha256": tok_sha,
            "cache_dir": str(cache_dir),
            "sample_fraction": sample_fraction,
        }
        for lang in sorted(split_languages, key=lambda n: -split_manifest["languages"][n]["train_bytes"])
    ]
    tok_results = {r["lang"]: r for r in _map(tokenize_language, tasks, workers, init=_worker_init)}
    langs = [lang for lang in split_languages if tok_results[lang]["docs"] > 0]
    if not langs:
        raise ValueError("no documents to build shards from")

    with ExitStack() as token_maps:
        toks = {lang: np.load(language_path(cache_dir, lang, ".tok.npy"), mmap_mode="r") for lang in langs}
        for token_map in toks.values():
            token_maps.callback(token_map._mmap.close)
        lens = {lang: np.load(language_path(cache_dir, lang, ".len.npy")) for lang in langs}
        repositories = [
            repo for lang in langs
            for repo in json.loads(language_path(cache_dir, lang, ".repos.json").read_text(encoding="utf-8"))
        ]
        avail = {lang: int(lens[lang].sum()) for lang in langs}
        bytes_by_lang = {lang: tok_results[lang]["bytes"] for lang in langs}
        plan = plan_budgets(avail, bytes_by_lang, alpha=alpha, total_tokens=total_tokens, max_repeat=max_repeat)

        # global document index space: gid = offset[lang] + local doc id
        doc_counts = [len(lens[lang]) for lang in langs]
        offsets = np.concatenate([[0], np.cumsum(doc_counts)]).astype(np.int64)
        lens_all = np.concatenate([lens[lang] for lang in langs])
        local_start = np.concatenate([np.concatenate([[0], np.cumsum(lens[lang])[:-1]]) for lang in langs]).astype(np.int64)
        lang_of_gid = np.repeat(np.arange(len(langs), dtype=np.int32), doc_counts)

        ents = []
        mult_by_lang: dict[str, np.ndarray] = {}
        for li, lang in enumerate(langs):
            rng = np.random.default_rng(_seeded_key(seed, "select", lang) % (2**63))
            mult = select_multiplicity(lens[lang], plan[lang]["budget_tokens"], rng)
            mult_by_lang[lang] = mult
            ents.append(np.repeat(np.arange(len(mult), dtype=np.int64) + offsets[li], mult))
        ent = np.concatenate(ents)
        ent = ent[np.random.default_rng(_seeded_key(seed, "shuffle") % (2**63)).permutation(len(ent))]
        selected_tokens = {
            lang: int((lens[lang].astype(np.int64) * mult_by_lang[lang]).sum()) for lang in langs
        }

        # validation: mix-proportional sample of unique docs in shuffled order; every copy leaves train
        uniq, first = np.unique(ent, return_index=True)
        by_first = uniq[np.argsort(first, kind="stable")]
        cum = np.cumsum(lens_all[by_first])
        n_val = min(int(np.searchsorted(cum, int(val_tokens), side="left")) + 1, len(by_first))
        if val_tokens <= 0 or n_val < 1:
            raise ValueError("val_tokens must be > 0")
        val_gids = by_first[:n_val]
        train_ent = ent[~np.isin(ent, val_gids)]

        def gather(gids: np.ndarray) -> np.ndarray:
            parts = []
            for g in gids:
                li = int(lang_of_gid[g])
                s = int(local_start[g])
                parts.append(np.asarray(toks[langs[li]][s : s + int(lens_all[g])]))
            return np.concatenate(parts) if parts else np.zeros(0, dtype=np.uint16)

        # Near-dup filtering is per language, so the same document can exist under two gids (for example a
        # header vendored into both the c and cpp corpora, under different paths). Every train copy whose text
        # digest equals a validation document's leaves train, whatever language or path it came from.
        digest_all = np.concatenate(
            [np.load(language_path(cache_dir, lang, _TWIN_SUFFIX)) for lang in langs]
        ).astype("<u8", copy=False)
        if len(digest_all) != len(lens_all):
            raise ValueError("document digest cache does not match the token cache")
        val_digests = {digest_all[int(g)].tobytes() for g in val_gids}
        cross_removed_docs = cross_removed_copies = cross_removed_tokens = 0
        if len(train_ent):
            candidates = np.unique(train_ent)
            candidates = candidates[np.isin(digest_all[candidates, 0], digest_all[val_gids, 0])]
            twins = np.asarray(
                [g for g in candidates.tolist() if digest_all[g].tobytes() in val_digests],
                dtype=np.int64,
            )
            if len(twins):
                drop = np.isin(train_ent, twins)
                cross_removed_docs = int(len(twins))
                cross_removed_copies = int(drop.sum())
                cross_removed_tokens = int(lens_all[train_ent[drop]].sum())
                train_ent = train_ent[~drop]
        if len(train_ent) == 0:
            raise ValueError("validation sample consumed every document; lower --val-tokens or use more data")

        val_arr = gather(val_gids)
        val_path = checked_path(out_dir / "val.bin", for_write=True)
        val_path.write_bytes(val_arr.astype("<u2", copy=False).tobytes())
        val_sha = compute_file_sha256(val_path)
        n_val_docs = int(len(val_gids))

        train_lens = lens_all[train_ent]
        records: list[dict[str, Any]] = []
        i = 0
        n_ent = len(train_ent)
        doc_cursor = n_val_docs
        while i < n_ent:
            fname = f"train_{len(records):03d}.bin"
            hasher = hashlib.sha256()
            shard_toks = shard_docs = 0
            start_doc = doc_cursor
            chunk: list[int] = []
            with checked_path(out_dir / fname, for_write=True).open("wb") as sf:
                while i < n_ent and (shard_toks < shard_tokens or shard_docs == 0):
                    chunk.append(int(train_ent[i]))
                    shard_toks += int(train_lens[i])
                    shard_docs += 1
                    doc_cursor += 1
                    i += 1
                    if len(chunk) >= 2048:
                        raw = gather(np.asarray(chunk)).astype("<u2", copy=False).tobytes()
                        sf.write(raw)
                        hasher.update(raw)
                        chunk = []
                if chunk:
                    raw = gather(np.asarray(chunk)).astype("<u2", copy=False).tobytes()
                    sf.write(raw)
                    hasher.update(raw)
            records.append(
                {
                    "filename": fname,
                    "num_tokens": shard_toks,
                    "num_bytes": shard_toks * 2,
                    "sha256": hasher.hexdigest(),
                    "doc_range": [start_doc, doc_cursor],
                    "raw_docs": shard_docs,
                    "nonempty_docs": shard_docs,
                }
            )
        train_total = int(sum(r["num_tokens"] for r in records))
        n_train_docs = int(n_ent)

        train_by_lang = np.bincount(lang_of_gid[train_ent], weights=train_lens, minlength=len(langs))
        val_by_lang = np.bincount(lang_of_gid[val_gids], weights=lens_all[val_gids], minlength=len(langs))
        validation_gids = set(val_gids.tolist())
        unknown_by_lang = {lang: {"docs": 0, "utf8_bytes": 0} for lang in split_languages}
        mix: dict[str, Any] = {}
        for li, lang in enumerate(langs):
            unknown = unknown_by_lang[lang]
            offset = int(offsets[li])
            multiplicities = mult_by_lang[lang]
            for doc, source_bytes in tok_results[lang]["unknown_repo_doc_bytes"].items():
                if offset + doc not in validation_gids:
                    copies = int(multiplicities[doc])
                    unknown["docs"] += copies
                    unknown["utf8_bytes"] += copies * source_bytes
            p = plan[lang]
            mix[lang] = {
                "bytes": p["bytes"],
                "weight": p["weight"],
                "docs_available": tok_results[lang]["docs"],
                "tokens_available": p["available_tokens"],
                "planned_tokens": int(round(p["planned_tokens"])),
                "budget_tokens": p["budget_tokens"],
                "planned_repeat": p["repeat"],
                "capped_by_max_repeat": p["capped_by_max_repeat"],
                "selected_tokens": selected_tokens[lang],
                "val_tokens": int(val_by_lang[li]),
                "actual_train_tokens": int(train_by_lang[li]),
                "effective_repeat": (float(train_by_lang[li]) / p["available_tokens"]) if p["available_tokens"] else 0.0,
                "max_copies_per_doc": int(mult_by_lang[lang].max()) if len(mult_by_lang[lang]) else 0,
            }

        tok = load_tokenizer(tokenizer_dir)
        sep_id = file_sep_token_id(tok)
        if compute_tokenizer_sha256(tokenizer_dir) != tok_sha:
            raise ValueError("tokenizer.json changed while the shards were being built; refusing to pin a different tokenizer")
        held_files: dict[str, str] = {}
        held_src = split_dir / "heldout"
        for lang in split_manifest["languages"]:
            src = language_path(held_src, lang)
            if src.is_file():
                held_files[f"heldout_{lang}.jsonl"] = _copy_with_sha(src, out_dir / f"heldout_{lang}.jsonl")
        held_files["heldout_clean.jsonl"] = _copy_with_sha(held_src / "heldout_clean.jsonl", out_dir / "heldout_clean.jsonl")

        manifest = {
            "format_version": MANIFEST_FORMAT_VERSION_SHARDED,
            "format": FORMAT_MARKER,
            "dtype": "uint16",
            "dataset": "orrery-multilang-code-v1",
            "config": f"temperature-alpha-{alpha:g}",
            "split": "train",
            "text_field": "text",
            "document_format": "<|file_sep|>{path}\\n{code}<eos>",
            "file_sep_encoding": "special-token-id" if sep_id is not None else "literal-bytes",
            "file_sep_token_id": sep_id,
            "tokenizer_dir": manifest_tok_dir,
            "tokenizer_json_sha256": tok_sha,
            "vocab_size": len(tok),
            "bos_token_id": tok.bos_token_id,
            "eos_token_id": tok.eos_token_id,
            "pad_token_id": tok.pad_token_id,
            "unk_token_id": tok.unk_token_id,
            "special_token_ids": {
                "bos_token_id": tok.bos_token_id,
                "eos_token_id": tok.eos_token_id,
                "pad_token_id": tok.pad_token_id,
                "unk_token_id": tok.unk_token_id,
            },
            "doc_ranges": {
                "tokenizer_skip": [0, 0],
                "val": [0, n_val_docs],
                "train": [n_val_docs, n_val_docs + n_train_docs],
            },
            "doc_counts": {
                "tokenizer_skip": 0,
                "val_raw_docs": n_val_docs,
                "val_nonempty_docs": n_val_docs,
                "train_raw_docs": n_train_docs,
                "train_nonempty_docs": n_train_docs,
            },
            "token_counts": {"val": int(len(val_arr)), "train": train_total},
            "val_duplicate_exclusion": {
                "scope": "train copies whose document text equals a validation document, any language or path",
                "match": _TWIN_MATCH,
                "train_docs": cross_removed_docs,
                "train_copies": cross_removed_copies,
                "train_tokens": cross_removed_tokens,
            },
            "target_train_tokens": train_total,
            "shuffle": {"seed": seed, "scope": "global_train_docs"},
            "complete": True,
            "shards": {
                "val": {
                    "filename": "val.bin",
                    "num_tokens": int(len(val_arr)),
                    "num_bytes": int(len(val_arr)) * 2,
                    "sha256": val_sha,
                },
                "train_shards": records,
            },
            "mix": {
                "alpha": alpha,
                "total_tokens_requested": total_tokens,
                "total_tokens_planned": int(sum(avail.values())) if total_tokens is None else int(total_tokens),
                "total_tokens_budgeted": int(sum(p["budget_tokens"] for p in plan.values())),
                "max_repeat": max_repeat,
                "sample_fraction": sample_fraction,
                "seed": seed,
                "val_tokens_requested": val_tokens,
                "per_language": mix,
            },
            "split_manifest_sha256": hashlib.sha256(split_bytes).hexdigest(),
            "heldout_repo_list_sha256": split_manifest.get("heldout_repo_list_sha256"),
            "heldout_files_sha256": held_files,
            "languages": split_languages,
            "training_repositories": sorted({repositories[int(gid)] for gid in train_ent}),
            "unknown_training_provenance": {
                "docs": sum(counts["docs"] for counts in unknown_by_lang.values()),
                "utf8_bytes": sum(counts["utf8_bytes"] for counts in unknown_by_lang.values()),
                "per_language": unknown_by_lang,
            },
        }
        _write_json(out_dir / "manifest.json", manifest)

        verify_manifest(out_dir, tokenizer_dir=tokenizer_dir)
        # verify_manifest has just hashed every shard; the smoke batch only needs the first one, and its
        # recorded digest spares the loader a second full read.
        first_shards = [out_dir / records[0]["filename"]]
        if records[0]["num_tokens"] > verify_seq_len + 1:
            with PinnedShardLoader(first_shards, seq_len=verify_seq_len, batch_size=1, pin_memory=False,
                                   epoch_seed=seed, known_sha256=[records[0]["sha256"]]) as loader:
                x, y = loader.next_batch("cpu")
                if tuple(x.shape) != (1, verify_seq_len) or tuple(y.shape) != (1, verify_seq_len):
                    raise ValueError("shard loader returned an invalid verification batch shape")

        manifest["wall_seconds"] = round(time.time() - t0, 1)
    if not keep_cache:
        shutil.rmtree(checked_path(cache_dir))
    return manifest


# --------------------------------------------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------------------------------------------
def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Multi-language pretraining shard builder (split, then shards).")
    p.add_argument("--stage", choices=("split", "shards"), required=True)
    p.add_argument("--work-root", type=Path, default=None, help="external work root for default raw/split dirs")
    p.add_argument("--raw-dir", type=Path, default=None)
    p.add_argument("--split-dir", type=Path, default=None)
    p.add_argument("--langs", type=str, default=None, help="comma-separated subset (split stage)")
    p.add_argument("--seed", type=int, default=1337)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--near-dup-threshold", type=float, default=NEAR_DUP_LINE_FRACTION)
    p.add_argument("--heldout-frac", type=float, default=DEFAULT_HELDOUT_FRAC)
    p.add_argument("--heldout-min-bytes", type=int, default=DEFAULT_HELDOUT_MIN_BYTES)
    p.add_argument("--heldout-max-bytes", type=int, default=DEFAULT_HELDOUT_MAX_BYTES)
    p.add_argument("--repo-cap-frac", type=float, default=DEFAULT_REPO_CAP_FRAC)
    p.add_argument("--heldout-repos-from", type=Path, default=None,
                   help="previous split_manifest.json: pin each language's held-out REPOS to its list (split stage). "
                        "This fixes repos, not documents: held-out docs can differ from the source's (near-dup order, "
                        "corpus changes). Cross-run comparisons must evaluate both models on the same held-out "
                        "directory (the source's), because run_ladder requires equal per-language held-out sha256.")
    p.add_argument("--strict-pin", action="store_true",
                   help="with --heldout-repos-from: fail if a pinned repo has fewer held-out docs than the source, "
                        "or any source held-out doc is missing from the new held-out")
    p.add_argument("--pin-allow-new-langs", action="store_true",
                   help="with --heldout-repos-from: languages absent from the source use normal selection (refused by default)")
    p.add_argument("--tokenizer-dir", type=Path, default=None)
    p.add_argument("--out-dir", type=Path, default=None)
    p.add_argument("--alpha", type=float, default=0.5)
    p.add_argument("--total-tokens", type=int, default=None, help="default: all available tokens")
    p.add_argument("--max-repeat", type=float, default=4.0)
    p.add_argument("--val-tokens", type=int, default=2_000_000)
    p.add_argument("--shard-tokens", type=int, default=8_000_000)
    p.add_argument("--sample-fraction", type=float, default=1.0, help="hash-selected fraction of train docs (smoke runs)")
    p.add_argument("--keep-cache", action="store_true")
    args = p.parse_args(argv)
    if args.raw_dir is None or args.split_dir is None:
        corpus_dir = default_multilang_corpus_dir(args.work_root)
        if args.raw_dir is None:
            args.raw_dir = corpus_dir / "raw"
        if args.split_dir is None:
            args.split_dir = corpus_dir / "split"
    return args


def heldout_limit_warnings(manifest: dict[str, Any]) -> list[str]:
    """One line per language whose unpinned held-out grew past its hard limit after adding repo spelling variants."""
    out = []
    for lang, r in manifest["languages"].items():
        sel = r.get("heldout_selection") or {}
        if sel.get("over_hard_limit"):
            out.append(f"{lang}: held-out is {sel['heldout_bytes']} bytes, above the {sel['hard_limit_bytes']}-byte "
                       f"limit after adding repo spelling variants")
    return out


def main(argv: Sequence[str] | None = None) -> int:
    a = _parse_args(argv)
    if a.stage == "split":
        langs = [x for x in a.langs.split(",") if x.strip()] if a.langs else None
        m = run_split(
            raw_dir=a.raw_dir,
            split_dir=a.split_dir,
            seed=a.seed,
            langs=langs,
            workers=a.workers,
            near_dup_threshold=a.near_dup_threshold,
            heldout_frac=a.heldout_frac,
            heldout_min_bytes=a.heldout_min_bytes,
            heldout_max_bytes=a.heldout_max_bytes,
            repo_cap_frac=a.repo_cap_frac,
            heldout_repos_from=a.heldout_repos_from,
            strict_pin=a.strict_pin,
            pin_allow_new_langs=a.pin_allow_new_langs,
        )
        for w in heldout_limit_warnings(m):
            print("HELDOUT WARNING:", w)
        for w in m.get("heldout_pin", {}).get("warnings", []):
            print("PIN WARNING:", w)
        if "heldout_pin" in m:
            print("PIN near-dup held-out docs in train:", m["heldout_pin"]["heldout_near_dup_in_train_docs"])
        print(f"{'lang':12s} {'trainMB':>9s} {'heldMB':>8s} {'dupDocs':>9s} {'dupMB':>8s} {'repos':>6s} {'hoRepos':>7s} {'capped':>6s} {'capTruncMB':>10s}")
        for lang, r in m["languages"].items():
            print(
                f"{lang:12s} {r['train_bytes']/1e6:9.1f} {r['heldout_bytes']/1e6:8.2f} {r['near_dup_removed_docs']:9d} "
                f"{r['near_dup_removed_bytes']/1e6:8.1f} {r['train_repos']:6d} {r['heldout_repos']:7d} {r['repos_capped']:6d} "
                f"{r['repo_cap_truncated_bytes']/1e6:10.2f}"
            )
        t = m["totals"]
        print(
            f"TOTAL train={t['train_bytes']/1e6:.1f}MB docs={t['train_docs']} heldout={t['heldout_bytes']/1e6:.2f}MB "
            f"near_dup_removed={t['near_dup_removed_docs']} docs/{t['near_dup_removed_bytes']/1e6:.1f}MB "
            f"cap_truncated={t['repo_cap_truncated_bytes']/1e6:.2f}MB wall={m['wall_seconds']}s"
        )
        return 0
    if a.tokenizer_dir is None or a.out_dir is None:
        raise SystemExit("--stage shards needs --tokenizer-dir and --out-dir")
    m = run_shards(
        split_dir=a.split_dir,
        tokenizer_dir=a.tokenizer_dir,
        out_dir=a.out_dir,
        seed=a.seed,
        alpha=a.alpha,
        total_tokens=a.total_tokens,
        max_repeat=a.max_repeat,
        val_tokens=a.val_tokens,
        shard_tokens=a.shard_tokens,
        sample_fraction=a.sample_fraction,
        workers=a.workers,
        keep_cache=a.keep_cache,
    )
    print(
        f"shards={len(m['shards']['train_shards'])} train_tokens={m['token_counts']['train']} val_tokens={m['token_counts']['val']} "
        f"train_docs={m['doc_counts']['train_raw_docs']} val_docs={m['doc_counts']['val_raw_docs']} wall={m['wall_seconds']}s"
    )
    print(f"{'lang':12s} {'avail':>12s} {'planned':>12s} {'budget':>12s} {'train':>12s} {'repeat':>7s}")
    for lang, r in m["mix"]["per_language"].items():
        print(
            f"{lang:12s} {r['tokens_available']:12d} {r['planned_tokens']:12d} {r['budget_tokens']:12d} "
            f"{r['actual_train_tokens']:12d} {r['effective_repeat']:7.2f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
