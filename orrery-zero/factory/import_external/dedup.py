"""Dedup keys K1/K2/K3, sorted digest indexes, the v4 index builder/loader, and the dedup/overlap gates.

K1  dedup_digest(raw text): the exact key of v4's ``dedup_sha1.bin`` (raw starcoderdata content, before PII
    redaction, including any ``<reponame>/<filename>/<gh_stars>`` first line).
K2  sha1 of the whitespace-collapsed text after metadata-line strip, PII redaction and placeholder
    normalisation: matches a v4 row whatever redaction/metadata state it was stored in.
K3  git blob id (sha1 of ``blob <n>\\0`` + bytes) of the metadata-stripped v4 text, only for rows without
    redaction tokens: lets pointer sources skip a fetch.
"""
from __future__ import annotations

import hashlib
import heapq
import json
import os
import re
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator, Optional

import numpy as np

from . import GATE_VERSION, reuse
from .framework import Gate, GateResult, Row, RunContext
from .minhash import (DEFAULT_SEED, LSHBandIndex, MinHasher, NUM_PERM, best_match, estimate_jaccard, exact_jaccard)

_WS = re.compile(r"\s+")
_PII_TOKENS = re.compile(r"<(?:EMAIL|IP_ADDRESS|NAME|KEY|PASSWORD)>")
V4_INDEX_SCHEMA = "orrery-import-v4-index-v2"
HELDOUT_REPOS_FILE = "heldout_repos.json"


class V4IndexError(RuntimeError):
    """The v4 inputs are inconsistent; a truncated index would silently pass duplicates, so this is hard."""


_CANON: Optional[Callable[[str], str]] = None


def canon_repo(repo: Optional[str]) -> Optional[str]:
    """Repository identity used by the v4 split (``build_multilang_shards._canon``: strip + casefold); None for no repo.

    Blank values have no identity and never match. The split's own function is used, not a copy, so the two cannot
    drift (tests pin the equality).
    """
    global _CANON
    if not isinstance(repo, str) or not repo.strip():
        return None
    if _CANON is None:  # resolved once: this runs per row in the held-out repository check
        _CANON = reuse.build_multilang_shards()._canon
    return _CANON(repo)


def strip_meta(text: str) -> str:
    return reuse.build_multilang_shards().strip_metadata_line(text)[0]


def k1(raw_text: str) -> bytes:
    return reuse.dedup_digest(raw_text)


def normalise_for_k2(text: str) -> str:
    t = strip_meta(text)
    t, _e, _i = reuse.redact_pii(t)
    t = _PII_TOKENS.sub("<PII>", t)
    return _WS.sub(" ", t).strip()


def k2(text: str) -> bytes:
    return hashlib.sha1(normalise_for_k2(text).encode("utf-8", "surrogatepass")).digest()


def sha1_git(data: bytes) -> bytes:
    return hashlib.sha1(b"blob %d\x00" % len(data) + data).digest()


def k3_of_v4_text(text: str) -> Optional[bytes]:
    if _PII_TOKENS.search(text):
        return None
    return sha1_git(strip_meta(text).encode("utf-8", "surrogatepass"))


class SortedDigestIndex:
    """Sorted unique 20-byte digests (numpy 'S20'). Lookups are binary searches; works on a memmap."""

    def __init__(self, arr: np.ndarray):
        self.arr = arr

    @classmethod
    def from_digests(cls, digests: Iterable[bytes]) -> "SortedDigestIndex":
        ds = list(digests)
        if not ds:
            return cls(np.zeros(0, dtype="S20"))
        if any(len(d) != 20 for d in ds):
            raise ValueError("digests must be 20 bytes")
        return cls(np.unique(np.frombuffer(b"".join(ds), dtype="S20")))

    @classmethod
    def from_array(cls, arr: np.ndarray) -> "SortedDigestIndex":
        """Sorted unique digests of an existing ``S20`` array (no per-digest Python objects)."""
        if arr.dtype != np.dtype("S20"):
            raise ValueError("digest array must have dtype S20")
        return cls(np.unique(arr))

    @classmethod
    def from_flat_file(cls, path: Path, committed_bytes: Optional[int] = None) -> "SortedDigestIndex":
        raw = Path(path).read_bytes()
        n = len(raw) if committed_bytes is None else committed_bytes
        if n % 20 or n > len(raw):
            raise V4IndexError(f"{path}: committed size {n} is not a multiple of 20 within {len(raw)} bytes")
        return cls(np.unique(np.frombuffer(raw[:n], dtype="S20")))

    @classmethod
    def load(cls, path: Path) -> "SortedDigestIndex":
        return cls(np.load(path, mmap_mode="r"))

    def save(self, path: Path) -> None:
        np.save(path, np.asarray(self.arr))

    def __len__(self) -> int:
        return int(self.arr.shape[0])

    def contains(self, digest: bytes) -> bool:
        a = self.arr
        n = a.shape[0]
        if n == 0:
            return False
        key = np.array(digest, dtype="S20")
        i = int(np.searchsorted(a, key))
        return i < n and bool(a[i] == key)


def _line_hash(line: str) -> int:
    return int.from_bytes(hashlib.blake2b(line.encode("utf-8", "surrogatepass"), digest_size=8).digest(), "big")


def line_hashes(text: str) -> list[int]:
    bpc = reuse.build_pretrain_corpus()
    return [_line_hash(l) for l in bpc.substantive_lines(text)]


def _sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def _committed_lines(path: Path, size: Optional[int]) -> Iterator[bytes]:
    """Non-blank lines of ``path`` within its first ``size`` committed bytes, read one line at a time (the file is
    never held in memory; a v4 language file is gigabytes)."""
    read = 0
    with open(path, "rb") as fh:
        for line in fh:
            if size is not None:
                room = size - read
                if room <= 0:
                    return
                if len(line) > room:
                    line = line[:room]
                read += len(line)
            if line.strip():
                yield line
        if size is not None and read < size:
            raise V4IndexError(f"{path} is shorter than its committed size {size}")


CANARY_SAMPLES_SCHEMA = "orrery-import-canary-samples-v1"
CANARY_MIN_CHARS = 160
CANARY_MAX_CHARS = 60_000
CANARY_TRAIN = 5
CANARY_PII = 2
CANARY_HELDOUT = 2


class _TopN:
    """The ``n`` entries with the smallest key, in O(n) memory: an entry's payload is only built when it is retained."""

    def __init__(self, n: int):
        self.n = n
        self._heap: list[tuple[int, int, Any]] = []   # (-key, seq, payload): the root is the largest retained key
        self._seq = 0

    def wants(self, key: int) -> bool:
        return len(self._heap) < self.n or key < -self._heap[0][0]

    def add(self, key: int, payload: Any) -> None:
        self._seq += 1
        item = (-key, self._seq, payload)
        if len(self._heap) < self.n:
            heapq.heappush(self._heap, item)
        elif key < -self._heap[0][0]:
            heapq.heapreplace(self._heap, item)

    def items(self) -> list[Any]:
        return [p for _k, _s, p in sorted(self._heap, key=lambda t: (-t[0], t[1]))]


def _canary_key(seed: int, kind: str, lang: str, ordinal: int) -> int:
    return int.from_bytes(hashlib.sha256(f"{seed}|{kind}|{lang}|{ordinal}".encode()).digest()[:8], "big")


def _canary_eligible(text: str) -> bool:
    return CANARY_MIN_CHARS <= len(text) <= CANARY_MAX_CHARS


SIG_CHUNK = 256
_WORKER_HASHER: Optional[MinHasher] = None


def _sig_init(seed: int, num_perm: int) -> None:
    global _WORKER_HASHER
    _WORKER_HASHER = MinHasher(seed, num_perm)


def _sig_chunk(texts: list[str]) -> np.ndarray:
    assert _WORKER_HASHER is not None
    return np.stack([_WORKER_HASHER.signature(strip_meta(t)) for t in texts])


class _SigPool:
    """Process pool computing MinHash signatures of v4 rows (the dominant cost of the index build, about 20 ms per row).
    Results are consumed in submission order, so the index is byte-identical to the single-process build. Needs a hasher
    built from ``(seed, num_perm)`` only."""

    def __init__(self, hasher: MinHasher, workers: int):
        import multiprocessing as mp
        self.window = workers * 3  # chunks in flight: bounds memory, the input is never read ahead further
        prm = hasher.params()
        self._pool = mp.get_context("spawn").Pool(workers, initializer=_sig_init, initargs=(prm["seed"], prm["num_perm"]))

    def submit(self, texts: list[str]) -> Any:
        return self._pool.apply_async(_sig_chunk, (texts,))

    def close(self) -> None:
        self._pool.terminate()
        self._pool.join()


def _records_with_signatures(lines: Iterator[bytes], hasher: MinHasher, pool: Optional["_SigPool"]) -> Iterator[tuple[dict, np.ndarray]]:
    if pool is None:
        for line in lines:
            rec = json.loads(line)
            yield rec, hasher.signature(strip_meta(rec["text"]))
        return
    from collections import deque
    inflight: deque = deque()
    def drain_one() -> Iterator[tuple[dict, np.ndarray]]:
        recs, fut = inflight.popleft()
        for r, sg in zip(recs, fut.get()):
            yield r, sg
    buf: list[dict] = []
    for line in lines:
        buf.append(json.loads(line))
        if len(buf) >= SIG_CHUNK:
            inflight.append((buf, pool.submit([r["text"] for r in buf])))
            buf = []
            if len(inflight) >= pool.window:
                yield from drain_one()
    if buf:
        inflight.append((buf, pool.submit([r["text"] for r in buf])))
    while inflight:
        yield from drain_one()


def build_v4_index(raw_dir: Path, out_dir: Path, heldout_files: Iterable[Path] = (), *,
                   hasher: Optional[MinHasher] = None, canary_seed: int = 1337, log=lambda m: None,
                   dedup_path: Optional[Path] = None, workers: int = 1) -> dict[str, Any]:
    """One pass over the v4 raw jsonl files (see module doc). Hard errors on any inconsistency.

    Accepts the legacy fetcher ``state.json`` (absolute ``dedup_path``, no ``source_identities``): only
    ``committed_sizes`` and ``dedup_committed_bytes`` are read, the digest file is taken by name.
    """
    raw_dir, out_dir = Path(raw_dir), Path(out_dir)
    hasher = hasher or MinHasher(DEFAULT_SEED)
    state_p = raw_dir / "state.json"
    state = json.loads(state_p.read_text(encoding="utf-8")) if state_p.exists() else None
    dedup_p = Path(dedup_path) if dedup_path is not None else raw_dir / "dedup_sha1.bin"  # a read-only corpus keeps it elsewhere
    if not dedup_p.is_file():
        raise V4IndexError(f"{dedup_p} not found")
    size = dedup_p.stat().st_size
    committed = int(state["dedup_committed_bytes"]) if state and "dedup_committed_bytes" in state else size
    if size % 20 != 0 and (state is None or committed == size):
        raise V4IndexError(f"{dedup_p} length {size} is not a multiple of 20")
    if committed % 20 != 0 or committed > size:
        raise V4IndexError(f"{dedup_p}: committed size {committed} invalid for a {size}-byte file")
    n_digests = committed // 20
    sizes = (state or {}).get("committed_sizes", {})
    files = sorted(raw_dir.glob("*.jsonl"))
    if not files:
        raise V4IndexError(f"no <lang>.jsonl files in {raw_dir}")
    heldout_files = [Path(h) for h in heldout_files]
    counts = {p.stem: sum(1 for _ in _committed_lines(p, sizes.get(p.stem) if state else None)) for p in files}
    total = sum(counts.values())
    if total != n_digests:
        raise V4IndexError(
            f"digest count {n_digests} != committed jsonl rows {total}: refusing to build a truncated index")
    out_dir.mkdir(parents=True, exist_ok=True)
    k1_idx = SortedDigestIndex.from_flat_file(dedup_p, committed)
    k1_idx.save(out_dir / "k1_sorted.npy")

    sigs = np.lib.format.open_memmap(out_dir / "signatures_train.npy", mode="w+", dtype=np.uint32,
                                     shape=(total, NUM_PERM))
    k2s = np.empty(total, dtype="S20")
    k3s = np.empty(total, dtype="S20")
    n3 = 0
    row = 0
    # Runtime canaries are sampled here, in the pass that already reads every row: a bounded top-n by seeded key, so
    # the run never has to re-read the v4 raw files (and never holds them) to prove its dedup gates work.
    top_train, top_pii, top_held = _TopN(CANARY_TRAIN), _TopN(CANARY_PII), _TopN(CANARY_HELDOUT)
    pool = _SigPool(hasher, workers) if workers > 1 else None
    try:
        for p in files:
            for rec, sig in _records_with_signatures(_committed_lines(p, sizes.get(p.stem) if state else None), hasher, pool):
                text = rec["text"]
                k2s[row] = k2(text)
                d3 = k3_of_v4_text(text)
                if d3 is not None:
                    k3s[n3] = d3
                    n3 += 1
                sigs[row] = sig
                if _canary_eligible(text):
                    key = _canary_key(canary_seed, "train", p.stem, row)
                    if top_train.wants(key):
                        top_train.add(key, {"lang": p.stem, "path": rec.get("path", "x"), "text": text})
                    if ("<EMAIL>" in text or "<IP_ADDRESS>" in text) and top_pii.wants(key):
                        top_pii.add(key, {"lang": p.stem, "path": rec.get("path", "x"), "text": text})
                row += 1
            log(f"v4 index: {p.stem} done ({row}/{total})")
    finally:
        if pool is not None:
            pool.close()
    sigs.flush()
    SortedDigestIndex.from_array(k2s).save(out_dir / "k2_train.npy")
    SortedDigestIndex.from_array(k3s[:n3]).save(out_dir / "k3_blob.npy")
    del k2s, k3s
    LSHBandIndex.build(np.asarray(sigs)).save(out_dir / "bands_train")
    del sigs

    h_repos: set[str] = set()
    h_k2: list[bytes] = []
    h_lines: set[int] = set()
    h_sigs: list[np.ndarray] = []
    for hp in heldout_files:
        for line in _committed_lines(Path(hp), None):
            hrec = json.loads(line)
            text = hrec.get("text", "")
            hc = canon_repo(hrec.get("repo"))
            if hc is not None:
                h_repos.add(hc)
            h_k2.append(k2(text))
            h_lines.update(line_hashes(strip_meta(text)))
            h_sigs.append(hasher.signature(strip_meta(text)))
            if _canary_eligible(text):
                key = _canary_key(canary_seed, "heldout", "", len(h_sigs))
                if top_held.wants(key):
                    top_held.add(key, {"lang": None, "path": "heldout", "text": text})
    SortedDigestIndex.from_digests(h_k2).save(out_dir / "k2_heldout.npy")
    np.save(out_dir / "heldout_lines.npy", np.array(sorted(h_lines), dtype=np.uint64))
    hs = np.stack(h_sigs) if h_sigs else np.zeros((0, NUM_PERM), dtype=np.uint32)
    np.save(out_dir / "signatures_heldout.npy", hs)
    LSHBandIndex.build(hs).save(out_dir / "bands_heldout")
    reuse.atomic_write_json(out_dir / HELDOUT_REPOS_FILE, {"schema": "orrery-import-heldout-repos-v1", "repos": sorted(h_repos)})

    samples = {"schema": CANARY_SAMPLES_SCHEMA, "seed": canary_seed, "train": top_train.items(), "pii": top_pii.items(),
               "heldout": top_held.items()}
    reuse.atomic_write_json(out_dir / "canary_samples.json", samples)

    manifest: dict[str, Any] = {
        "schema": V4_INDEX_SCHEMA, "gate_version": GATE_VERSION, "minhash": hasher.params(),
        "rows": total, "digests": n_digests, "heldout_docs": int(hs.shape[0]), "heldout_repos": len(h_repos),
        "canary_samples": {k: len(samples[k]) for k in ("train", "pii", "heldout")},
        "per_language_rows": counts,
        "inputs": {"dedup_sha1.bin": _sha256_file(dedup_p),
                   **{p.name: _sha256_file(p) for p in files},
                   **{Path(h).name: _sha256_file(Path(h)) for h in heldout_files}},
        "files": {},
    }
    for p in sorted(list(out_dir.rglob("*.npy")) + [out_dir / "canary_samples.json", out_dir / HELDOUT_REPOS_FILE]):
        manifest["files"][p.relative_to(out_dir).as_posix()] = _sha256_file(p)
    manifest["v4_index_sha256"] = hashlib.sha256(
        json.dumps({k: v for k, v in manifest.items() if k != "v4_index_sha256"}, sort_keys=True).encode()
    ).hexdigest()
    reuse.atomic_write_json(out_dir / "V4-INDEX-MANIFEST.json", manifest)
    return manifest


class V4Index:
    def __init__(self, directory: Path, *, verify: bool = True):
        d = Path(directory)
        self.dir = d
        self.manifest = json.loads((d / "V4-INDEX-MANIFEST.json").read_text(encoding="utf-8"))
        if self.manifest.get("schema") != V4_INDEX_SCHEMA:
            raise V4IndexError("unknown v4 index schema")
        if verify:
            for rel, want in self.manifest["files"].items():
                if _sha256_file(d / rel) != want:
                    raise V4IndexError(f"v4 index file {rel} does not match its recorded sha256")
        self.sha256 = self.manifest["v4_index_sha256"]
        self.k1 = SortedDigestIndex.load(d / "k1_sorted.npy")
        self.k2_train = SortedDigestIndex.load(d / "k2_train.npy")
        self.k2_heldout = SortedDigestIndex.load(d / "k2_heldout.npy")
        self.k3 = SortedDigestIndex.load(d / "k3_blob.npy")
        self.heldout_lines = np.load(d / "heldout_lines.npy", mmap_mode="r")
        self.sig_train = np.load(d / "signatures_train.npy", mmap_mode="r")
        self.sig_heldout = np.load(d / "signatures_heldout.npy", mmap_mode="r")
        self.bands_train = LSHBandIndex.load(d / "bands_train")
        self.bands_heldout = LSHBandIndex.load(d / "bands_heldout")
        p = self.manifest["minhash"]
        self.hasher = MinHasher(p["seed"], p["num_perm"])
        hr = d / HELDOUT_REPOS_FILE
        if not hr.is_file() or HELDOUT_REPOS_FILE not in self.manifest["files"]:
            raise V4IndexError(f"v4 index has no {HELDOUT_REPOS_FILE}: held-out repositories cannot be excluded; rebuild it")
        self.heldout_repos: frozenset[str] = frozenset(json.loads(hr.read_text(encoding="utf-8"))["repos"])
        cs = d / "canary_samples.json"
        self.canary_samples: Optional[dict[str, Any]] = json.loads(cs.read_text(encoding="utf-8")) if cs.is_file() else None

    @property
    def heldout_docs(self) -> int:
        return int(self.manifest.get("heldout_docs", 0))

    def lsh_report(self) -> dict[str, Any]:
        """Candidate lookups that hit an oversized bucket (members not compared are counted, never silently skipped)."""
        return {"train": self.bands_train.truncation_report(), "heldout": self.bands_heldout.truncation_report()}

    def is_heldout_repo(self, repo: Optional[str]) -> bool:
        c = canon_repo(repo)
        return c is not None and c in self.heldout_repos

    def heldout_overlap(self, text: str) -> float:
        hs = line_hashes(text)
        if not hs or self.heldout_lines.shape[0] == 0:
            return 0.0
        arr = np.array(hs, dtype=np.uint64)
        pos = np.searchsorted(self.heldout_lines, arr)
        pos[pos >= self.heldout_lines.shape[0]] = 0
        return float(np.mean(np.asarray(self.heldout_lines)[pos] == arr))


def row_signature(row: Row, hasher: Any) -> Any:
    """MinHash signature of ``row.text``, computed once per row and reused by every later consumer.

    The cache lives in ``row.upstream['_sig']`` (underscore keys are stripped before serialisation) and is valid only
    for the hasher that produced it and for the text it was computed from.
    """
    text = row.text or ""
    cached = row.upstream.get("_sig")
    if cached is not None and row.upstream.get("_sig_key") == (id(hasher), len(text), hash(text)):
        return cached
    sig = hasher.signature(text)
    row.upstream["_sig"] = sig
    row.upstream["_sig_key"] = (id(hasher), len(text), hash(text))
    return sig


class PrefetchDedupGate(Gate):
    """Gate 7 (pointer sources): a blob id found in K3 drops the row so the file is never fetched."""
    id = "prefetch_dedup"

    def check(self, row: Row, ctx: RunContext) -> GateResult:
        if row.text is not None or ctx.v4_index is None:
            return self.skip("not_pointer")
        blob = row.upstream.get("sha1_git") or row.upstream.get("blob_id")
        if isinstance(blob, str) and re.fullmatch(r"[0-9a-f]{40}", blob):
            if ctx.v4_index.k3.contains(bytes.fromhex(blob)):
                return self.drop("dup_v4_blob")
        return self.keep()


class ExactDedupGate(Gate):
    """Gate 14. Order: v4 K1, v4 held-out K2, v4 train K2, published families, earlier row of this run."""
    id = "exact_dedup"

    def check(self, row: Row, ctx: RunContext) -> GateResult:
        if row.text is None:
            return self.skip("no_text")
        v4: Optional[V4Index] = ctx.v4_index
        d2 = k2(row.text)
        row.upstream["k2"] = d2.hex()
        if v4 is not None:
            if row.raw_k1 is not None and v4.k1.contains(row.raw_k1):
                return self.drop("dup_v4_k1")
            if v4.k2_heldout.contains(d2):
                return self.drop("dup_v4_heldout")
            if v4.k2_train.contains(d2):
                return self.drop("dup_v4_k2")
        if ctx.prior_k2 is not None and ctx.prior_k2.contains(d2):
            return self.drop("dup_prior_family")
        first = ctx.run_k2.get(d2)
        if first is not None and first != row.row_id:
            return self.drop("dup_in_run", first=first)
        ctx.run_k2[d2] = row.row_id
        return self.keep()


class HeldoutOverlapGate(Gate):
    """Gate 15: protects the held-out bpb metric. Rows from a v4 held-out repository (canonical id) are dropped
    whatever their text; then line overlap and near duplicates."""
    id = "heldout_overlap"

    def __init__(self, line_threshold: float = 0.20, jaccard: float = 0.5):
        self.line_threshold, self.jaccard = line_threshold, jaccard

    def check(self, row: Row, ctx: RunContext) -> GateResult:
        v4: Optional[V4Index] = ctx.v4_index
        if v4 is not None and v4.is_heldout_repo(row.repo):
            return self.drop("heldout_repo", repo=canon_repo(row.repo))
        if row.text is None or v4 is None:
            return self.skip("no_index_or_text")
        frac = v4.heldout_overlap(row.text)
        if frac >= self.line_threshold:
            return self.drop("heldout_line_overlap", fraction=round(frac, 4))
        if v4.sig_heldout.shape[0]:
            sig = row_signature(row, v4.hasher)
            _i, j = best_match(sig, v4.bands_heldout, v4.sig_heldout)
            if j >= self.jaccard:
                return self.drop("heldout_near_dup", jaccard=round(j, 4))
        return self.keep(fraction=round(frac, 4))


def calibrate_near_dup_pairs(
    pairs: Iterable[tuple[str, str]],
    hasher: MinHasher,
    *,
    threshold: float = 0.75,
    max_pairs: int = 256,
    max_text_chars: int = 60_000,
) -> dict[str, Any]:
    """Opt-in sampled near-duplicate calibration comparing MinHash estimates against ``exact_jaccard``.

    Reuses ``hasher`` on a deterministic bounded sample of text pairs (never retaining raw text)
    and returns strictly aggregate disagreement counts.
    """
    if isinstance(max_pairs, bool) or not isinstance(max_pairs, int) or max_pairs < 1:
        raise ValueError(f"max_pairs must be a positive integer, got {max_pairs!r}")
    if isinstance(max_text_chars, bool) or not isinstance(max_text_chars, int) or max_text_chars < 1:
        raise ValueError(f"max_text_chars must be a positive integer, got {max_text_chars!r}")
    thr = float(threshold)
    if not (0.0 <= thr <= 1.0):
        raise ValueError(f"threshold must lie in [0.0, 1.0], got {threshold!r}")
    checked = 0
    false_positives = 0
    false_negatives = 0
    for text_a, text_b in pairs:
        if checked >= max_pairs:
            break
        a = str(text_a)[:max_text_chars]
        b = str(text_b)[:max_text_chars]
        est = estimate_jaccard(hasher.signature(a), hasher.signature(b))
        exact = exact_jaccard(a, b, hasher)
        est_hit = est >= thr
        exact_hit = exact >= thr
        if est_hit and not exact_hit:
            false_positives += 1
        elif not est_hit and exact_hit:
            false_negatives += 1
        checked += 1
    return {
        "checked_pairs": checked,
        "false_positives": false_positives,
        "false_negatives": false_negatives,
        "threshold": thr,
        "normalization_version": "minhash_shingle5_v1",
    }


class NearDupV4Gate(Gate):
    """Gate 16: LSH candidates against the v4 train bands, then estimated J >= threshold."""
    id = "near_dup_v4"

    def __init__(self, threshold: float = 0.75):
        self.threshold = threshold

    def check(self, row: Row, ctx: RunContext) -> GateResult:
        v4: Optional[V4Index] = ctx.v4_index
        if row.text is None or v4 is None:
            return self.skip("no_index_or_text")
        sig = row_signature(row, v4.hasher)  # reused by the held-out gate and by Phase B
        if v4.sig_train.shape[0] == 0:  # an empty index has no neighbours: evaluated, nothing to match
            return self.keep(jaccard=0.0)
        _i, j = best_match(sig, v4.bands_train, v4.sig_train)
        if j >= self.threshold:
            return self.drop("near_dup_v4", jaccard=round(j, 4))
        return self.keep(jaccard=round(j, 4))
