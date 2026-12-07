"""Per-partition (family) near-duplicate index: banded MinHash LSH stored as sorted runs on disk (an LSM design that
reuses ``dedup_index``'s commit, lock and compaction machinery) plus a signature file.

Why not SQLite: a b-tree keyed by random 64-bit band hashes becomes random-I/O bound once the partition outgrows the page
cache (measured earlier on this lane: 2090 -> 754 docs/s while growing 10k -> 60k documents, falling). Sorted runs keep
lookups at a handful of binary searches and make all writes sequential.

Parameters are those of ``import_external.minhash`` (128 permutations, 16 bands x 8 rows, FNV-style band hash) and the
default threshold is ``NearDupV4Gate``'s 0.75 on the estimated Jaccard, so v5 verdicts are comparable with v4.

Layout under ``root/<partition>/``: ``LOCK``; ``manifest.json`` (atomic; the only authority on committed runs);
``runs/lsh_XXXXXXXX.k`` (sorted uint64 keys) and ``.d`` (uint32 document ids, same order, ties by id); ``sigs.u32``
(document ``i`` at bytes ``[512*i, 512*(i+1))``: 128 little-endian uint32, read with seek/read because it grows).
A key is the band hash with its low 4 bits replaced by the band number, so one sorted sequence serves all 16 bands (60
bits of hash remain). Entries are 12 bytes; a document is 16 entries.

Contract (single writer process, single thread per partition; the writer holds ``LOCK`` for its lifetime and a second
writer refuses to open; ``read_only=True`` takes no lock, does no cleanup, cannot write):

* ``add`` buffers the document's signature and 16 entries in memory; nothing is on disk until ``commit``. The caller
  commits when ``needs_commit`` is True (no auto-commit: it would desynchronise the caller's position).
* ``commit(meta=None)`` is THE commit point: signatures are written and fsynced first, then the new runs, then the
  manifest is replaced atomically (``meta``, a string such as the caller's resume position, rides in the same manifest;
  read it back via ``committed_meta``). A crash loses exactly the uncommitted adds; every committed entry has a durable
  signature because signatures are fsynced before the manifest. Manifest copy-and-swap keeps memory consistent when a
  write fails. Orphan files are removed on the next writer open.
* Re-adding a committed id adds duplicate entries; ``query`` still reports each document once, and compaction removes
  the duplicates (``stats()['documents']`` is an upper bound until then).
* ``doc_id`` is chosen by the caller, in ``[0, 2**32)``, dense per partition (the signature file is addressed by id).
* A bucket (one key) is read through its newest ``max_per_band`` members per run; truncated lookups are counted in
  ``stats()['truncated_lookups']``. Candidates are ranked by the number of bands they share (then newest first) and at
  most ``max_verify`` are Jaccard-checked, so one hot bucket cannot starve the others. ``query_and_add(add_if_kept=True)``
  adds the document only when it matched nothing, which stops dropped duplicates from growing hot buckets.

Measured cost and throughput: see ``MEASUREMENTS`` below.
"""
from __future__ import annotations

import copy
import json
import mmap
import os
import re
from collections import Counter
from pathlib import Path
from typing import Any, Optional, Union

import numpy as np

from import_external.minhash import BANDS, NUM_PERM, ROWS

from .dedup_index import DedupIndexError, DirLock, fsync_dir, pick_merge_victims, write_file

_NAME = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")
_RESERVED = re.compile(r"^(con|prn|aux|nul|com[0-9]|lpt[0-9])$")
_SIG_BYTES = NUM_PERM * 4
DEFAULT_THRESHOLD = 0.75  # NearDupV4Gate
_FNV_OFFSET = np.uint64(0xCBF29CE484222325)
_FNV_PRIME = np.uint64(0x100000001B3)
_BAND_IDS = np.arange(BANDS, dtype=np.uint64)
_PREFIX_BOUNDS = np.arange(65536, dtype=np.uint64) << np.uint64(48)

MEASUREMENTS = """
Probe: 3,000,000 synthetic documents (random 128 x uint32 signatures; 1% planted near-duplicates of earlier documents
with 4 of 128 permutations changed), single process, ``query_and_add(add_if_kept=True)`` per document, default settings
(fsync on, 20k-document commits, max_runs 8, 128 MiB merge budget), Windows 11, NTFS on an NVMe drive scanned by
antivirus (~10 ms per fsync). Signature computation is NOT included (the caller pays that, ~ms per document for text).
  docs/s per 100k documents: 14.8k (first 100k, run 1) ... 12-16k through 2M ... 5-7k between 2.5M and 3M (dips to 3.5k
  in steps that contain a large merge); average 9.6k docs/s over 3M (312 s). Throughput falls with size because lookups
  scan up to 8 runs and merges rewrite each entry O(log N) times; it did not collapse the way the SQLite design did.
  recall of planted near-duplicates: 29,644 of 29,645. Disk: 704 B per document (0.66 GiB per million; 1.95 GiB at 3 M).
  RAM: the 20k-document buffer (~30 MB of Python dict) plus a 128 MiB merge budget; run files are mapped (OS cache).
NOT measured: 10 M+ documents. The 10-30 M target is an extrapolation (about 7-20 GiB disk); throughput there may be
nearer 3-5k docs/s, so verify at the real scale before relying on it.
"""


def band_keys(sig: np.ndarray) -> np.ndarray:
    """(NUM_PERM,) uint32 -> (BANDS,) uint64 keys. Equal to ``minhash.band_hashes`` with the low 4 bits replaced by the
    band number, computed with 8 vector operations instead of 128 scalar ones."""
    s = sig.astype(np.uint64).reshape(BANDS, ROWS)
    acc = np.full(BANDS, _FNV_OFFSET, dtype=np.uint64)
    for r in range(ROWS):
        acc = (acc ^ s[:, r]) * _FNV_PRIME
    acc ^= acc >> np.uint64(32)
    return ((acc >> np.uint64(4)) << np.uint64(4)) | _BAND_IDS


class _LRun:
    """Read-only maps of one sorted (key, doc) run; the file objects are closed right after mapping."""

    def __init__(self, directory: Path, name: str, count: int):
        self.name, self.count = name, count
        kp, dp = directory / (name + ".k"), directory / (name + ".d")
        if count <= 0 or kp.stat().st_size != count * 8 or dp.stat().st_size != count * 4:
            raise DedupIndexError(f"{name}: file sizes do not match committed count {count}")
        with open(kp, "rb") as fk, open(dp, "rb") as fd:
            self._mk = mmap.mmap(fk.fileno(), 0, access=mmap.ACCESS_READ)
            self._md = mmap.mmap(fd.fileno(), 0, access=mmap.ACCESS_READ)
        self.k: Optional[np.ndarray] = np.frombuffer(self._mk, dtype="<u8")
        self.d: Optional[np.ndarray] = np.frombuffer(self._md, dtype="<u4")

    def close(self) -> None:
        self.k = self.d = None
        for m in (self._mk, self._md):
            try:
                m.close()
            except BufferError:
                pass


class PartitionedLSH:
    def __init__(self, root: Union[str, Path], partition: str, *, threshold: float = DEFAULT_THRESHOLD,
                 max_per_band: int = 256, max_verify: int = 512, max_buffer_docs: int = 20_000, max_runs: int = 8,
                 merge_ram_bytes: int = 128 * 1024 * 1024, fsync: bool = True, read_only: bool = False):
        if not _NAME.match(partition) or _RESERVED.match(partition):
            raise ValueError("partition must match [a-z0-9][a-z0-9_-]{0,63} and not be a reserved device name")
        if not 0.0 < threshold <= 1.0:
            raise ValueError("threshold must be in (0, 1]")
        if max_runs < 2 or merge_ram_bytes < 12 * 4 * 1024:
            raise ValueError("max_runs >= 2 and merge_ram_bytes >= 48 KiB required")
        self.threshold, self.max_per_band, self.max_verify = threshold, max_per_band, max_verify
        self.max_buffer_docs, self.max_runs, self.merge_ram_bytes = max_buffer_docs, max_runs, merge_ram_bytes
        self.fsync, self.read_only = fsync, read_only
        self.dir = Path(root) / partition
        self._runs_dir = self.dir / "runs"
        self._lock: Optional[DirLock] = None
        self._sigs = None
        self._runs: dict[str, _LRun] = {}
        mp = self.dir / "manifest.json"
        if read_only:
            if not mp.is_file():
                raise DedupIndexError("read_only open of a missing partition")
        else:
            self._runs_dir.mkdir(parents=True, exist_ok=True)
            self._lock = DirLock(self.dir)
        try:
            if mp.is_file():
                self._m: dict[str, Any] = json.loads(mp.read_text(encoding="utf-8"))
                if self._m.get("version") != 2 or self._m.get("params") != f"{NUM_PERM}x{BANDS}":
                    raise DedupIndexError("unsupported manifest or minhash parameters differ")
            else:
                self._m = {"version": 2, "params": f"{NUM_PERM}x{BANDS}", "next_run": 0, "runs": [], "entries": 0,
                           "meta": None}
            self._buf: dict[int, Union[int, list[int]]] = {}
            self._buf_sigs: dict[int, bytes] = {}
            self._lookups = self._truncated = 0
            if not read_only:
                self._remove_orphans()
                if not mp.is_file():
                    self._commit_manifest(self._m)
                sp = self.dir / "sigs.u32"
                sp.touch()
                self._sigs = open(sp, "r+b", buffering=0)
            else:
                self._sigs = open(self.dir / "sigs.u32", "rb", buffering=0)
        except BaseException:
            self.close()
            raise

    # ------------------------------------------------------------------ housekeeping
    def _writable(self) -> None:
        if self.read_only:
            raise DedupIndexError("partition opened read_only")

    def _remove_orphans(self) -> None:
        keep = {r["name"] + ext for r in self._m["runs"] for ext in (".k", ".d")}
        for f in self._runs_dir.iterdir():
            if f.name not in keep:
                f.unlink()

    def _commit_manifest(self, new: dict[str, Any]) -> None:
        tmp = self.dir / "manifest.json.tmp"
        write_file(tmp, json.dumps(new, sort_keys=True).encode("utf-8"), self.fsync)
        os.replace(tmp, self.dir / "manifest.json")
        if self.fsync:
            fsync_dir(self.dir)
        self._m = new

    def _run(self, r: dict[str, Any]) -> _LRun:
        run = self._runs.get(r["name"])
        if run is None:
            run = self._runs[r["name"]] = _LRun(self._runs_dir, r["name"], r["count"])
        return run

    def close(self) -> None:
        for run in self._runs.values():
            run.close()
        self._runs.clear()
        if self._sigs is not None:
            self._sigs.close()
            self._sigs = None
        if self._lock is not None:
            self._lock.release()
            self._lock = None

    def __enter__(self) -> "PartitionedLSH":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    # ------------------------------------------------------------------ signatures
    @staticmethod
    def _check_sig(sig: np.ndarray) -> np.ndarray:
        a = np.asarray(sig)
        if a.shape != (NUM_PERM,) or a.dtype != np.uint32:
            raise ValueError(f"signature must be uint32 shape ({NUM_PERM},)")
        return a

    def _sig_bytes(self, doc_id: int) -> Optional[bytes]:
        raw = self._buf_sigs.get(doc_id)
        if raw is not None:
            return raw
        self._sigs.seek(doc_id * _SIG_BYTES)
        raw = self._sigs.read(_SIG_BYTES)
        return raw if len(raw) == _SIG_BYTES else None

    def signature(self, doc_id: int) -> Optional[np.ndarray]:
        raw = self._sig_bytes(doc_id)
        return None if raw is None else np.frombuffer(raw, dtype="<u4")

    # ------------------------------------------------------------------ query / add
    def _candidates(self, keys: np.ndarray) -> Counter:
        hits: Counter = Counter()
        cap = self.max_per_band
        truncated = False
        for k in keys.tolist():
            v = self._buf.get(k)
            if v is not None:
                members = v if isinstance(v, list) else [v]
                if len(members) > cap:
                    truncated, members = True, members[-cap:]
                hits.update(members)
        for rec in self._m["runs"]:
            run = self._run(rec)
            kk, dd = run.k, run.d
            lo = np.searchsorted(kk, keys)
            eq = kk[np.minimum(lo, run.count - 1)] == keys
            for i in np.nonzero(eq)[0].tolist():
                hi = int(np.searchsorted(kk, keys[i], side="right"))
                a = int(lo[i])
                if hi - a > cap:
                    truncated, a = True, hi - cap
                hits.update(dd[a:hi].tolist())
        self._lookups += 1
        self._truncated += truncated
        return hits

    def _query_keys(self, keys: np.ndarray, sig: np.ndarray) -> list[tuple[int, float]]:
        hits = self._candidates(keys)
        if not hits:
            return []
        ranked = sorted(hits.items(), key=lambda t: (-t[1], -t[0]))[:self.max_verify]
        out: list[tuple[int, float]] = []
        for d, _n in ranked:
            raw = self._sig_bytes(d)
            if raw is None:
                continue
            j = float(np.mean(np.frombuffer(raw, dtype="<u4") == sig))
            if j >= self.threshold:
                out.append((d, j))
        out.sort(key=lambda t: (-t[1], t[0]))
        return out

    def query(self, signature: np.ndarray) -> list[tuple[int, float]]:
        """(doc_id, estimated Jaccard) for stored documents with J >= threshold, best first."""
        sig = self._check_sig(signature)
        return self._query_keys(band_keys(sig), sig)

    def _add_keys(self, sig: np.ndarray, doc_id: int, keys: np.ndarray) -> None:
        if not 0 <= doc_id < 2 ** 32:
            raise ValueError("doc_id must be in [0, 2**32)")
        self._buf_sigs[doc_id] = sig.astype("<u4", copy=False).tobytes()
        buf = self._buf
        for k in keys.tolist():
            v = buf.get(k)
            if v is None:
                buf[k] = doc_id
            elif isinstance(v, list):
                v.append(doc_id)
            else:
                buf[k] = [v, doc_id]

    def add(self, signature: np.ndarray, doc_id: int) -> None:
        self._writable()
        sig = self._check_sig(signature)
        self._add_keys(sig, doc_id, band_keys(sig))

    def query_and_add(self, signature: np.ndarray, doc_id: int, *, add_if_kept: bool = False) -> list[int]:
        """Ids with J >= threshold among documents added BEFORE this call (best first). The document is then added,
        unless ``add_if_kept`` and something matched. Band keys are computed once for both steps."""
        self._writable()
        sig = self._check_sig(signature)
        keys = band_keys(sig)
        found = [d for d, _j in self._query_keys(keys, sig) if d != doc_id]
        if not (add_if_kept and found):
            self._add_keys(sig, doc_id, keys)
        return found

    @property
    def needs_commit(self) -> bool:
        return len(self._buf_sigs) >= self.max_buffer_docs

    # ------------------------------------------------------------------ commit
    def _write_run(self, m: dict[str, Any], ks: np.ndarray, ds: np.ndarray) -> dict[str, Any]:
        name = f"lsh_{int(m['next_run']):08x}"
        m["next_run"] += 1
        for ext, arr in ((".k", ks), (".d", ds)):
            tmp = self._runs_dir / (name + ext + ".tmp")
            write_file(tmp, np.ascontiguousarray(arr), self.fsync)
            os.replace(tmp, self._runs_dir / (name + ext))
        if self.fsync:
            fsync_dir(self._runs_dir)
        return {"name": name, "count": int(ks.shape[0])}

    def commit(self, meta: Optional[str] = None) -> int:
        """Commit point (see module docstring). Returns the number of documents committed."""
        self._writable()
        n_docs = len(self._buf_sigs)
        new = copy.deepcopy(self._m)
        if self._buf_sigs:
            for doc in sorted(self._buf_sigs):
                self._sigs.seek(doc * _SIG_BYTES)
                self._sigs.write(self._buf_sigs[doc])
            if self.fsync:
                os.fsync(self._sigs.fileno())
            ks = np.empty(sum(len(v) if isinstance(v, list) else 1 for v in self._buf.values()), dtype=np.uint64)
            ds = np.empty(ks.shape[0], dtype=np.uint32)
            i = 0
            for k, v in self._buf.items():
                for d in (v if isinstance(v, list) else (v,)):
                    ks[i], ds[i] = k, d
                    i += 1
            order = np.lexsort((ds, ks))
            ks, ds = ks[order], ds[order]
            keep = np.ones(ks.shape[0], dtype=bool)
            keep[1:] = (ks[1:] != ks[:-1]) | (ds[1:] != ds[:-1])
            ks, ds = ks[keep], ds[keep]
            new["runs"].append(self._write_run(new, ks, ds))
            new["entries"] += int(ks.shape[0])
        if meta is not None:
            new["meta"] = meta
        self._commit_manifest(new)
        self._buf, self._buf_sigs = {}, {}
        self._compact_due()
        return n_docs

    @property
    def committed_meta(self) -> Optional[str]:
        return self._m["meta"]

    # ------------------------------------------------------------------ compaction
    def _compact_due(self) -> None:
        runs = self._m["runs"]
        if len(runs) > self.max_runs:
            self._merge(pick_merge_victims(runs, self.max_runs))

    def compact(self) -> None:
        """Merge every run into one and drop duplicate (key, doc) entries."""
        self._writable()
        if self._m["runs"]:
            self._merge(list(self._m["runs"]))

    def _merge(self, victims: list[dict[str, Any]]) -> None:
        """Streaming merge by 16-bit key prefix; holds at most ``merge_ram_bytes`` (12 B/entry, ~4x for sorting)."""
        runs = [_LRun(self._runs_dir, r["name"], r["count"]) for r in victims]
        new = copy.deepcopy(self._m)
        name = f"lsh_{int(new['next_run']):08x}"
        new["next_run"] += 1
        total = 0
        tk, td = self._runs_dir / (name + ".k.tmp"), self._runs_dir / (name + ".d.tmp")
        try:
            bounds = [np.append(np.searchsorted(r.k, _PREFIX_BOUNDS).astype(np.int64), r.count) for r in runs]
            cum = np.concatenate(([0], np.cumsum(sum(bd[1:] - bd[:-1] for bd in bounds))))
            budget = max(1, self.merge_ram_bytes // (12 * 4))
            with open(tk, "wb") as fk, open(td, "wb") as fd:
                lo = 0
                while lo < 65536:
                    hi = min(65536, max(lo + 1, int(np.searchsorted(cum, cum[lo] + budget, side="right")) - 1))
                    if cum[hi] > cum[lo]:
                        sl = [(r, bd[lo], bd[hi]) for r, bd in zip(runs, bounds) if bd[hi] > bd[lo]]
                        ks = np.concatenate([r.k[a:b] for r, a, b in sl])
                        ds = np.concatenate([r.d[a:b] for r, a, b in sl])
                        order = np.lexsort((ds, ks))
                        ks, ds = ks[order], ds[order]
                        keep = np.ones(ks.shape[0], dtype=bool)
                        keep[1:] = (ks[1:] != ks[:-1]) | (ds[1:] != ds[:-1])
                        ks, ds = ks[keep], ds[keep]
                        ks.tofile(fk)
                        ds.tofile(fd)
                        total += int(ks.shape[0])
                        del sl
                    lo = hi
                if self.fsync:
                    for f in (fk, fd):
                        f.flush()
                        os.fsync(f.fileno())
        finally:
            for r in runs:
                r.close()
        os.replace(tk, self._runs_dir / (name + ".k"))
        os.replace(td, self._runs_dir / (name + ".d"))
        if self.fsync:
            fsync_dir(self._runs_dir)
        gone = {r["name"] for r in victims}
        before = sum(r["count"] for r in victims)
        new["runs"] = [r for r in new["runs"] if r["name"] not in gone] + [{"name": name, "count": total}]
        new["entries"] += total - before
        self._commit_manifest(new)
        for r in victims:
            old = self._runs.pop(r["name"], None)
            if old is not None:
                old.close()
            for ext in (".k", ".d"):
                (self._runs_dir / (r["name"] + ext)).unlink()

    # ------------------------------------------------------------------ stats
    def stats(self) -> dict[str, int]:
        pending = sum(len(v) if isinstance(v, list) else 1 for v in self._buf.values())
        return {"documents": (int(self._m["entries"]) + pending) // BANDS, "runs": len(self._m["runs"]),
                "lookups": self._lookups, "truncated_lookups": self._truncated}
