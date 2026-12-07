"""MinHash and banded LSH, from scratch in numpy (no datasketch, no model).

Tokens ``[A-Za-z_][A-Za-z0-9_]*|\\d+|\\S`` (case kept). Each token is hashed once with blake2b (memoised); a 5-token
shingle hash is the polynomial of its token hashes in uint64 wrap-around arithmetic, finished with a splitmix-style
avalanche. 128 hash functions ``((h ^ x_i) * a_i) >> 32`` with seeded odd ``a_i``. LSH: 16 bands x 8 rows
(threshold about 0.71), candidates confirmed by the estimated Jaccard.

The token-hash memo is a cache, not state: it holds at most ``memo_max`` entries (about 120 bytes each) and is cleared
when full, so memory stays bounded at corpus scale (100M distinct tokens would otherwise cost about 12 GB). A token that
was evicted is hashed again to the same value, so signatures never depend on the cap.
"""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Optional

import numpy as np

NUM_PERM = 128
BANDS = 16
ROWS = 8
SHINGLE = 5
DEFAULT_SEED = 20261206
_TOKEN = re.compile(r"[A-Za-z_][A-Za-z0-9_]*|\d+|\S")
_M64 = np.uint64(0xFFFFFFFFFFFFFFFF)
DEFAULT_MEMO_MAX = 1 << 18  # entries; about 30 MB


def _tok_hash(tok: str) -> int:
    return int.from_bytes(hashlib.blake2b(tok.encode("utf-8", "surrogatepass"), digest_size=8).digest(), "little")


class MinHasher:
    """Immutable after construction; ``signature`` is safe to call from several threads (the memo only caches a pure
    function: a lost or cleared entry is recomputed to the same value)."""

    def __init__(self, seed: int = DEFAULT_SEED, num_perm: int = NUM_PERM, memo_max: int = DEFAULT_MEMO_MAX):
        if memo_max < 1:
            raise ValueError("memo_max must be >= 1")
        self.memo_max = int(memo_max)
        rng = np.random.Generator(np.random.PCG64(seed))
        self.seed, self.num_perm = seed, num_perm
        self.x = rng.integers(0, 2 ** 63, size=num_perm, dtype=np.uint64) * np.uint64(2) + np.uint64(1)
        self.a = rng.integers(0, 2 ** 63, size=num_perm, dtype=np.uint64) * np.uint64(2) + np.uint64(1)
        self._memo: dict[str, int] = {}
        self._poly = np.uint64(0x9E3779B97F4A7C15)

    def params(self) -> dict[str, Any]:
        return {"num_perm": self.num_perm, "bands": BANDS, "rows": ROWS, "shingle": SHINGLE, "seed": self.seed,
                "token_regex": _TOKEN.pattern}

    def _token_hash(self, tok: str) -> int:
        memo = self._memo
        v = memo.get(tok)
        if v is None:
            v = _tok_hash(tok)
            if len(memo) >= self.memo_max:
                memo.clear()  # bounded cache: a cleared token is simply hashed again
            memo[tok] = v
        return v

    def shingle_hashes(self, text: str) -> np.ndarray:
        toks = _TOKEN.findall(text)
        if not toks:
            return np.zeros(0, dtype=np.uint64)
        th = np.fromiter((self._token_hash(t) for t in toks), dtype=np.uint64, count=len(toks))
        k = SHINGLE
        if len(th) < k:
            h = np.zeros(1, dtype=np.uint64)
            for v in th:
                h = h * self._poly + v
        else:
            m = len(th) - k + 1
            h = np.zeros(m, dtype=np.uint64)
            for j in range(k):
                h = h * self._poly + th[j:j + m]
        h ^= h >> np.uint64(33)
        h *= np.uint64(0xFF51AFD7ED558CCD)
        h ^= h >> np.uint64(29)
        return np.unique(h)

    def signature(self, text: str) -> np.ndarray:
        hs = self.shingle_hashes(text)
        sig = np.full(self.num_perm, np.iinfo(np.uint32).max, dtype=np.uint32)
        if hs.size == 0:
            return sig
        for i in range(0, hs.size, 2048):
            chunk = hs[i:i + 2048]
            mat = ((chunk[:, None] ^ self.x[None, :]) * self.a[None, :]) >> np.uint64(32)
            sig = np.minimum(sig, mat.min(axis=0).astype(np.uint32))
        return sig


def estimate_jaccard(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.mean(a == b))


def exact_jaccard(a: str, b: str, hasher: MinHasher) -> float:
    sa, sb = set(hasher.shingle_hashes(a).tolist()), set(hasher.shingle_hashes(b).tolist())
    if not sa and not sb:
        return 1.0
    return len(sa & sb) / len(sa | sb)


def band_hashes(sig: np.ndarray) -> np.ndarray:
    """(n, 128) or (128,) uint32 -> (n, BANDS) uint64 band keys."""
    s = np.atleast_2d(sig).astype(np.uint64)
    out = np.empty((s.shape[0], BANDS), dtype=np.uint64)
    p = np.uint64(0x100000001B3)
    for b in range(BANDS):
        acc = np.full(s.shape[0], np.uint64(0xCBF29CE484222325), dtype=np.uint64)
        for r in range(ROWS):
            acc = (acc ^ s[:, b * ROWS + r]) * p
        acc ^= acc >> np.uint64(32)
        out[:, b] = acc
    return out


class LSHBandIndex:
    """Sorted per-band arrays (``band_XX.h.npy`` uint64 keys, ``band_XX.i.npy`` uint32 doc ids), memmap-loadable."""

    MAX_PER_BAND = 256  # buckets larger than this are strided, never cut to a fixed prefix (see ``candidates``)

    def __init__(self, keys: list[np.ndarray], ids: list[np.ndarray]):
        self.keys, self.ids = keys, ids
        self.lookups = 0            # candidate lookups made
        self.strided_buckets = 0    # lookups that hit a bucket larger than MAX_PER_BAND
        self.strided_members = 0    # members of those buckets that were not compared

    @classmethod
    def build(cls, signatures: np.ndarray) -> "LSHBandIndex":
        bh = band_hashes(signatures) if len(signatures) else np.zeros((0, BANDS), dtype=np.uint64)
        keys, ids = [], []
        for b in range(BANDS):
            order = np.argsort(bh[:, b], kind="stable")
            keys.append(bh[order, b])
            ids.append(order.astype(np.uint32))
        return cls(keys, ids)

    def save(self, directory: Path) -> list[Path]:
        directory.mkdir(parents=True, exist_ok=True)
        paths = []
        for b in range(BANDS):
            for suffix, arr in (("h", self.keys[b]), ("i", self.ids[b])):
                p = directory / f"band_{b:02d}.{suffix}.npy"
                np.save(p, arr)
                paths.append(p)
        return paths

    @classmethod
    def load(cls, directory: Path) -> "LSHBandIndex":
        keys = [np.load(directory / f"band_{b:02d}.h.npy", mmap_mode="r") for b in range(BANDS)]
        ids = [np.load(directory / f"band_{b:02d}.i.npy", mmap_mode="r") for b in range(BANDS)]
        return cls(keys, ids)

    def candidates(self, sig: np.ndarray) -> np.ndarray:
        """Doc ids sharing a band key with ``sig``. A bucket of more than ``MAX_PER_BAND`` members is sampled with an
        even stride over the whole bucket (the same members for the same bucket, so the result is deterministic),
        instead of its first members: ids are stored in document order, so a prefix would always be the same oldest
        documents. The members that were not compared are counted in ``strided_members``."""
        bh = band_hashes(sig)[0]
        found: list[np.ndarray] = []
        self.lookups += 1
        for b in range(BANDS):
            k = self.keys[b]
            lo = int(np.searchsorted(k, bh[b], side="left"))
            hi = int(np.searchsorted(k, bh[b], side="right"))
            if hi > lo:
                n = hi - lo
                if n <= self.MAX_PER_BAND:
                    found.append(np.asarray(self.ids[b][lo:hi]))
                else:
                    pos = lo + (np.arange(self.MAX_PER_BAND, dtype=np.int64) * n) // self.MAX_PER_BAND
                    found.append(np.asarray(self.ids[b])[pos])
                    self.strided_buckets += 1
                    self.strided_members += n - self.MAX_PER_BAND
        return np.unique(np.concatenate(found)) if found else np.zeros(0, dtype=np.uint32)

    def truncation_report(self) -> dict[str, int]:
        return {"lookups": self.lookups, "strided_buckets": self.strided_buckets, "strided_members": self.strided_members}


def best_match(sig: np.ndarray, index: LSHBandIndex, signatures: np.ndarray) -> tuple[Optional[int], float]:
    """Highest estimated Jaccard among LSH candidates -> (doc index, J); (None, 0.0) when no candidate."""
    cands = index.candidates(sig)
    best, bj = None, 0.0
    for c in cands:
        j = estimate_jaccard(sig, np.asarray(signatures[int(c)]))
        if j > bj:
            best, bj = int(c), j
    return best, bj


class UnionFind:
    def __init__(self, n: int):
        self.p = list(range(n))

    def find(self, x: int) -> int:
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[max(ra, rb)] = min(ra, rb)


LARGE_BUCKET = 64


def cluster_pairs(signatures: np.ndarray, threshold: float, stats: Optional[dict[str, int]] = None) -> list[list[int]]:
    """Clusters (size >= 2) of rows whose band keys collide and whose estimated Jaccard >= ``threshold``.

    A bucket of up to ``LARGE_BUCKET`` rows is compared pairwise. A larger bucket (rows that all share one band, so
    mostly one near-duplicate family) is never cut: every member is compared with the bucket leader and with its
    neighbour in the bucket, which is linear and still links a family that is transitively similar. ``stats`` receives
    the number of large buckets and the rows in them.
    """
    n = len(signatures)
    if stats is not None:
        stats.setdefault("large_buckets", 0)
        stats.setdefault("large_bucket_rows", 0)
    if n < 2:
        return []
    bh = band_hashes(signatures)
    uf = UnionFind(n)
    seen: set[tuple[int, int]] = set()

    def link(a: int, c: int) -> None:
        key = (min(a, c), max(a, c))
        if key in seen:
            return
        seen.add(key)
        if estimate_jaccard(signatures[a], signatures[c]) >= threshold:
            uf.union(a, c)

    for b in range(BANDS):
        order = np.argsort(bh[:, b], kind="stable")
        sk = bh[order, b]
        start = 0
        while start < n:
            end = start + 1
            while end < n and sk[end] == sk[start]:
                end += 1
            size = end - start
            if size > 1:
                grp = [int(x) for x in order[start:end]]
                if size <= LARGE_BUCKET:
                    for i in range(size):
                        for j in range(i + 1, size):
                            link(grp[i], grp[j])
                else:
                    if stats is not None:
                        stats["large_buckets"] += 1
                        stats["large_bucket_rows"] += size
                    for i in range(1, size):
                        link(grp[0], grp[i])
                        link(grp[i - 1], grp[i])
            start = end
    groups: dict[int, list[int]] = {}
    for i in range(n):
        groups.setdefault(uf.find(i), []).append(i)
    return [sorted(g) for g in groups.values() if len(g) > 1]
