"""Per-partition (family) near-duplicate index: banded MinHash LSH stored as sorted runs on disk (an LSM design that
reuses ``dedup_index``'s commit, lock and compaction machinery) plus a signature file.

Why not SQLite: a b-tree keyed by random 64-bit band hashes becomes random-I/O bound once the partition outgrows the
page cache (measured earlier on this lane: 2090 -> 754 docs/s while growing 10k -> 60k documents, falling). Sorted
runs keep
lookups at a handful of binary searches and make all writes sequential.

Parameters are those of ``import_external.minhash`` (128 permutations, 16 bands x 8 rows, FNV-style band hash) and the
default threshold is ``NearDupV4Gate``'s 0.75 on the estimated Jaccard. Verdicts equal v4's only while every bucket a
query touches holds at most 256 members (v4's ``LSHBandIndex.MAX_PER_BAND``; v5's ``max_per_band`` default, per run)
and the query has at most ``max_verify`` candidates (v4's ``best_match`` checks all of them). Past the bucket cap v4
samples the bucket with an even stride while v5 reads its newest members per run, and past ``max_verify`` v5 checks
only the best-ranked candidates, so either can miss a match the other finds. Bucket truncations are counted in
``stats()['truncated_lookups']``.

Layout under ``root/<partition>/``: ``LOCK``; ``manifest.json`` (atomic; the only authority on committed runs);
``runs/lsh_XXXXXXXX.k`` (sorted uint64 keys) and ``.d`` (uint32 document ids, same order, ties by id); ``sigs.u32``
(document ``i`` at bytes ``[512*i, 512*(i+1))``: 128 little-endian uint32, read with seek/read because it grows).
A key is the band hash with its low 4 bits replaced by the band number, so one sorted sequence serves all 16 bands (60
bits of hash remain). Entries are 12 bytes; a document is 16 entries.

Contract (single writer process, single thread per partition; the writer holds ``LOCK`` for its lifetime and a second
writer refuses to open):

* ``add`` buffers the document's signature and 16 entries in memory; nothing is on disk until ``commit``. The caller
  commits when ``needs_commit`` is True (no auto-commit: it would desynchronise the caller's position).
* ``commit(meta=None)`` is THE commit point: signatures are written and fsynced first, then the new runs, then the
  manifest is replaced atomically (``meta``, a string such as the caller's resume position, rides in the same manifest;
  read it back via ``committed_meta``). A crash loses exactly the uncommitted adds; every committed entry has a durable
  signature because signatures are fsynced before the manifest. Orphan files are removed on the next writer open.
* ``commit`` raises only BEFORE its commit point (the ``os.replace`` of the manifest), and then keeps the buffer, the
  buffered signatures and the meta unchanged (manifest copy-and-swap), so it can simply be retried. The new manifest
  is adopted in memory the moment that replace succeeds; after it nothing raises: a failing directory fsync is
  recorded (``dir_sync_pending``) and retried, superseded runs are deleted best effort, a failed compaction is
  deferred, and warnings go through ``post_commit_warnings``, all exactly as in ``dedup_index``. Run names come from
  the same kind of never-decreasing high-water mark (a name is never reused while a file of that name exists or a
  manifest references it).
* Merge victims are not unlinked while ``dir_sync_pending`` is True: the last durable manifest may still list them.
  They wait in ``_sync_deferred`` until a later directory fsync succeeds (next commit or ``close``). On Linux a later
  successful fsync after an EIO does not prove the earlier metadata reached disk (fsyncgate), so this narrows the
  window but cannot close it. The writer-open orphan sweep first fsyncs the partition directory, so the manifest it
  reads is the durable one and it deletes only files no durable manifest references; if that fsync fails the sweep is
  skipped for this open (a warning goes to ``post_commit_warnings``) and a later open removes the orphans.
* Free-disk floor: ``commit`` and every merge first check that ``min_free_bytes`` (default 20 GiB) stays free after
  their estimated output (new entries + signature-file growth) and raise ``DiskFloorError`` before writing otherwise.
* Re-adding a committed id adds duplicate entries; ``query`` still reports each document once and counts it once per
  band, and compaction removes the duplicates (``stats()['documents']`` is an upper bound until then).
* ``doc_id`` is chosen by the caller, in ``[0, max_doc_id)`` (default 2**28, a signature file of at most 128 GiB: the
  file is addressed by id and a gap is zero-filled on NTFS), dense per partition.
* A bucket (one key) is read through its newest ``max_per_band`` members per run (highest ids; the buffer by insertion
  order). Candidates are ranked by the number of bands they share (then newest first) and at most ``max_verify`` are
  Jaccard-checked, so one hot bucket cannot starve the others. ``query_and_add(add_if_kept=True)`` adds the document
  only when it matched nothing, which stops dropped duplicates from growing hot buckets.

Concurrent ``read_only=True`` opens (no lock, no cleanup, no writes; the expected use is a cross-family check against
the ``code`` and ``qa`` partitions while their writers run). The reader maps every run of the manifest version it saw at
open (retrying if a writer removed a run in between) and queries that snapshot: it never sees later commits (reopen to
refresh) and a writer's merges cannot make it fail. Signatures are read from the live ``sigs.u32``: committed ids
keep their bytes unless the caller re-adds an id with a different signature. The writer sees what
``dedup_index`` describes: a manifest replace that collides with a reader's read is retried for 1 s (Windows), and on
Windows run files a reader maps stay on disk until a later commit, ``close`` or writer open after the reader closed.

Measured cost and throughput: see ``MEASUREMENTS`` below.
"""
from __future__ import annotations

import copy
import heapq
import json
import mmap
import os
import re
import time
from collections import Counter
from pathlib import Path
from typing import Any, Optional, Union

import numpy as np

from import_external.minhash import BANDS, NUM_PERM, ROWS

from .dedup_index import (DEFAULT_MIN_FREE_BYTES, DedupIndexError, DirLock, PostCommitLog, ensure_free_disk,
                          fsync_dir, make_dirs, pick_merge_victims, read_manifest, release_deferred,
                          replace_manifest, retry_pending, unlink_or_defer, warn_post_commit, write_file)

_RUN_RE = re.compile(r"^lsh_([0-9a-f]+)\.")  # a run's .k/.d file or its .tmp; group 1 is the run number (hex)
_NAME = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")
_RESERVED = re.compile(r"^(con|prn|aux|nul|com[0-9]|lpt[0-9])$")
_SIG_BYTES = NUM_PERM * 4
DEFAULT_THRESHOLD = 0.75  # NearDupV4Gate
_FNV_OFFSET = np.uint64(0xCBF29CE484222325)
_FNV_PRIME = np.uint64(0x100000001B3)
_BAND_IDS = np.arange(BANDS, dtype=np.uint64)
_PREFIX_BOUNDS = np.arange(65536, dtype=np.uint64) << np.uint64(48)
DEFAULT_MAX_DOC_ID = 2 ** 28  # signature file at most 128 GiB (512 B per id; NTFS zero-fills a gap, it is not sparse)
_SNAPSHOT_ATTEMPTS = 20

MEASUREMENTS = """
STALE: every figure below was measured with the cycle-2 compaction policy (merge down to max_runs // 2, whose write
amplification grows linearly: 3.8x at 3 M, 11.7x at 10 M documents). The cycle-3 policy (``pick_merge_victims``)
rewrites less (simulated 3.8x / 4.4x / 4.9x at 3 / 5 / 10 M; see ``dedup_index.AMPLIFICATION``) and the 5 M / 10 M
re-measurement is DEFERRED: the machine was running a GPU training job and other test runs (1.7 GB RAM free, disk
busy ~1000 %), so the probe was postponed to a quieter machine. Until then treat these numbers as indicative only.
Probe: 3,000,000 synthetic documents (random 128 x uint32 signatures; 1% planted near-duplicates of earlier documents
with 4 of 128 permutations changed), single process, ``query_and_add(add_if_kept=True)`` per document, default settings
(fsync on, 20k-document commits, max_runs 8, 128 MiB merge budget), Windows 11, NTFS on an NVMe drive scanned by
antivirus (~10 ms per fsync). Signature computation is NOT included (the caller pays that, ~ms per document for text).
  docs/s per 100k documents: 14.8k (first 100k, run 1) ... 12-16k through 2M ... 5-7k between 2.5M and 3M (dips to 3.5k
  in steps that contain a large merge); average 9.6k docs/s over 3M (312 s). Throughput fell with size because lookups
  scan up to 8 runs and the cycle-2 merges rewrote ever more entries; it did not collapse the way the SQLite design did.
  recall of planted near-duplicates: 29,644 of 29,645. Disk: 704 B per document (0.66 GiB per million; 1.95 GiB at 3 M).
  RAM: the 20k-document buffer (~30 MB of Python dict) plus a 128 MiB merge budget; run files are mapped (OS cache).
NOT measured: 10 M+ documents. The 10-30 M target is an extrapolation (about 7-20 GiB disk of runs and signatures).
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
                 merge_ram_bytes: int = 128 * 1024 * 1024, fsync: bool = True, read_only: bool = False,
                 max_doc_id: int = DEFAULT_MAX_DOC_ID, min_free_bytes: int = DEFAULT_MIN_FREE_BYTES):
        if not _NAME.match(partition) or _RESERVED.match(partition):
            raise ValueError("partition must match [a-z0-9][a-z0-9_-]{0,63} and not be a reserved device name")
        if not 0.0 < threshold <= 1.0:
            raise ValueError("threshold must be in (0, 1]")
        if max_runs < 2 or merge_ram_bytes < 12 * 4 * 1024 or max_verify < 1:
            raise ValueError("max_runs >= 2, merge_ram_bytes >= 48 KiB and max_verify >= 1 required")
        if not 1 <= max_doc_id <= 2 ** 32 or min_free_bytes < 0:
            raise ValueError("max_doc_id must be in [1, 2**32] and min_free_bytes >= 0")
        self.threshold, self.max_per_band, self.max_verify = threshold, max_per_band, max_verify
        self.max_buffer_docs, self.max_runs, self.merge_ram_bytes = max_buffer_docs, max_runs, merge_ram_bytes
        self.fsync, self.read_only = fsync, read_only
        self.max_doc_id, self.min_free_bytes = max_doc_id, min_free_bytes
        self.dir = Path(root) / partition
        self._runs_dir = self.dir / "runs"
        self._lock: Optional[DirLock] = None
        self._sigs = None
        self._runs: dict[str, _LRun] = {}
        self._pending_delete: list[Path] = []  # superseded run files the OS would not delete yet (see module doc)
        self._sync_deferred: list[Path] = []   # superseded run files kept until a directory fsync succeeds
        self.deferred_compaction_error: Optional[Exception] = None  # as in ExactDedupIndex
        self.dir_sync_pending = False                                # as in ExactDedupIndex
        self.post_commit_warnings = PostCommitLog()
        self._next_run = 0  # run-name high-water mark (writer only); never decreases, see ``_new_run_name``
        mp = self.dir / "manifest.json"
        if read_only:
            if not mp.is_file():
                raise DedupIndexError("read_only open of a missing partition")
        else:
            make_dirs(self._runs_dir, fsync)
            self._lock = DirLock(self.dir)
        try:
            self._buf: dict[int, Union[int, list[int]]] = {}
            self._buf_sigs: dict[int, bytes] = {}
            self._lookups = self._truncated = 0
            if not read_only:
                if mp.is_file():
                    self._m: dict[str, Any] = self._checked(read_manifest(mp))
                else:
                    self._m = {"version": 2, "params": f"{NUM_PERM}x{BANDS}", "next_run": 0, "runs": [],
                               "entries": 0, "meta": None}
                self._next_run = max(int(self._m["next_run"]), self._remove_orphans(self._sync_before_sweep()))
                if not mp.is_file():
                    self._commit_manifest(self._m)
                sp = self.dir / "sigs.u32"
                sp.touch()
                self._sigs = open(sp, "r+b", buffering=0)
            else:
                self._open_snapshot(mp)
                self._sigs = open(self.dir / "sigs.u32", "rb", buffering=0)
        except BaseException:
            self.close()
            raise

    @staticmethod
    def _checked(m: dict[str, Any]) -> dict[str, Any]:
        if m.get("version") != 2 or m.get("params") != f"{NUM_PERM}x{BANDS}":
            raise DedupIndexError("unsupported manifest or minhash parameters differ")
        return m

    def _open_snapshot(self, mp: Path) -> None:
        """read_only: map every run of one manifest version (see ``ExactDedupIndex._open_snapshot``)."""
        for _attempt in range(_SNAPSHOT_ATTEMPTS):
            m = self._checked(read_manifest(mp))
            try:
                for r in m["runs"]:
                    self._run(r)
            except (FileNotFoundError, PermissionError):
                for run in self._runs.values():
                    run.close()
                self._runs.clear()
                time.sleep(0.01)
                continue
            self._m = m
            return
        raise DedupIndexError(f"read_only open: no consistent snapshot after {_SNAPSHOT_ATTEMPTS} attempts "
                              "(a writer kept replacing runs)")

    # ------------------------------------------------------------------ housekeeping
    def _writable(self) -> None:
        if self.read_only:
            raise DedupIndexError("partition opened read_only")

    def _sync_before_sweep(self) -> bool:
        """Open-time gate of the orphan sweep (see ``ExactDedupIndex._sync_before_sweep``): fsync the partition
        directory so the manifest just read is the durable one. False, after a warning, if that failed. Never raises."""
        if not self.fsync:
            return True
        try:
            fsync_dir(self.dir)
        except Exception as e:  # noqa: BLE001 - recorded; the sweep is skipped, the open goes on
            warn_post_commit(self.post_commit_warnings,
                             f"{self.dir}: directory fsync at open failed; the orphan sweep is skipped (the files "
                             f"stay until a later open): {e!r}", stacklevel=3)
            return False
        return True

    def _remove_orphans(self, delete: bool = True) -> int:
        """Delete run files no manifest entry refers to; a file the OS refuses to delete is retried later. Returns one
        more than the highest run number of any run file seen (0 if none): the high-water mark starts above it. With
        ``delete=False`` it only scans."""
        keep = {r["name"] + ext for r in self._m["runs"] for ext in (".k", ".d")}
        top = 0
        for f in self._runs_dir.iterdir():
            m = _RUN_RE.match(f.name)
            if m:
                top = max(top, int(m.group(1), 16) + 1)
            if delete and f.name not in keep:
                unlink_or_defer(f, self._pending_delete)
        return top

    def _new_run_name(self, m: dict[str, Any]) -> str:
        """Next run name from the high-water mark (see ``ExactDedupIndex._new_run_name``); advances it now."""
        n = self._next_run
        self._next_run = n + 1
        m["next_run"] = max(int(m["next_run"]), n + 1)
        return f"lsh_{n:08x}"

    def _commit_manifest(self, new: dict[str, Any]) -> None:
        """Write ``new`` as the manifest and adopt it. Raises only before ``os.replace`` of the manifest succeeded
        (``self._m`` then unchanged); from that replace on it adopts ``new`` and never raises (see
        ``ExactDedupIndex._commit``)."""
        new["next_run"] = max(int(new["next_run"]), self._next_run)
        tmp = self.dir / "manifest.json.tmp"
        write_file(tmp, json.dumps(new, sort_keys=True).encode("utf-8"), self.fsync)
        replace_manifest(tmp, self.dir / "manifest.json")  # the commit point
        self._m = new
        self._sync_dir_after_commit()

    def _sync_dir_after_commit(self) -> None:
        """Never raises; see ``ExactDedupIndex._sync_root_after_commit``."""
        if not self.fsync:
            return
        try:
            fsync_dir(self.dir)
        except Exception as e:  # noqa: BLE001 - post-commit: recorded and retried, never raised
            self.dir_sync_pending = True
            warn_post_commit(self.post_commit_warnings,
                             f"{self.dir}: directory fsync after a committed manifest replace failed; the commit "
                             f"stands, the fsync is retried by the next commit and by close: {e!r}", stacklevel=4)
        else:
            self.dir_sync_pending = False
            release_deferred(self._sync_deferred, self._pending_delete)

    def _run(self, r: dict[str, Any]) -> _LRun:
        run = self._runs.get(r["name"])
        if run is None:
            run = self._runs[r["name"]] = _LRun(self._runs_dir, r["name"], r["count"])
        return run

    def close(self) -> None:
        for run in self._runs.values():
            run.close()
        self._runs.clear()
        if self.dir_sync_pending and self._lock is not None:
            self._sync_dir_after_commit()  # on success this releases the deferred victims into _pending_delete
        retry_pending(self._pending_delete)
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
        """Document -> number of bands it shares with ``keys``. A document counts once per band even when it sits in
        that band's bucket in several runs and/or the buffer (a re-added id before compaction)."""
        cap = self.max_per_band
        truncated = False
        per_band: list[set[int]] = [set() for _ in range(keys.shape[0])]
        for i, k in enumerate(keys.tolist()):
            v = self._buf.get(k)
            if v is not None:
                members = v if isinstance(v, list) else [v]
                if len(members) > cap:
                    truncated, members = True, members[-cap:]
                per_band[i].update(members)
        for rec in self._m["runs"]:
            run = self._run(rec)
            kk, dd = run.k, run.d
            los = np.searchsorted(kk, keys, side="left")   # one vectorised call per side and run, not one per band
            his = np.searchsorted(kk, keys, side="right")
            for i in np.nonzero(his > los)[0].tolist():    # his > los exactly when keys[i] occurs in the run
                a, hi = int(los[i]), int(his[i])
                if hi - a > cap:
                    truncated, a = True, hi - cap
                per_band[i].update(dd[a:hi].tolist())
        hits: Counter = Counter()
        for members in per_band:
            hits.update(members)
        self._lookups += 1
        self._truncated += truncated
        return hits

    def _rank(self, hits: Counter) -> list[tuple[int, int]]:
        """The ``max_verify`` best (doc, band hits): most bands first, then newest (highest id) first. ``nsmallest``
        is documented equal to ``sorted(...)[:n]`` and costs O(m log max_verify) instead of a full O(m log m) sort;
        the ids are unique, so there are no ties left to order."""
        return heapq.nsmallest(self.max_verify, hits.items(), key=lambda t: (-t[1], -t[0]))

    def _query_keys(self, keys: np.ndarray, sig: np.ndarray) -> list[tuple[int, float]]:
        hits = self._candidates(keys)
        if not hits:
            return []
        ranked = self._rank(hits)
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
        if not 0 <= doc_id < self.max_doc_id:
            raise ValueError(f"doc_id must be in [0, max_doc_id={self.max_doc_id})")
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
        name = self._new_run_name(m)
        for ext, arr in ((".k", ks), (".d", ds)):
            tmp = self._runs_dir / (name + ext + ".tmp")
            write_file(tmp, np.ascontiguousarray(arr), self.fsync)
            os.replace(tmp, self._runs_dir / (name + ext))
        if self.fsync:
            fsync_dir(self._runs_dir)
        return {"name": name, "count": int(ks.shape[0])}

    def _write_all(self, data: bytes) -> None:
        """Write all of ``data`` to the unbuffered signature file (``write`` may be short); raise OSError if it
        makes no progress. Called before the commit point, so a failure never commits a truncated signature. The loop
        is also bounded (at most ``len(data) + 8`` calls, each of which must advance by at least one byte), so a
        broken progress check cannot spin forever."""
        view = memoryview(data)
        for _ in range(len(data) + 8):
            if not len(view):
                return
            n = self._sigs.write(view)
            if not n:
                raise OSError(f"{self.dir / 'sigs.u32'}: write made no progress "
                              f"({len(view)} of {len(data)} bytes left)")
            view = view[n:]
        raise OSError(f"{self.dir / 'sigs.u32'}: signature write did not finish within {len(data) + 8} write calls")

    def commit(self, meta: Optional[str] = None) -> int:
        """Commit point (see module docstring). Returns the number of documents committed. Raises only before the
        commit point (buffer, signatures in memory and meta then unchanged)."""
        self._writable()
        self._retry_deferred_compaction()
        n_docs = len(self._buf_sigs)
        n_entries = sum(len(v) if isinstance(v, list) else 1 for v in self._buf.values())
        sig_growth = 0
        if self._buf_sigs:
            sig_growth = max(0, (max(self._buf_sigs) + 1) * _SIG_BYTES - os.fstat(self._sigs.fileno()).st_size)
        ensure_free_disk(self.dir, sig_growth + n_entries * 12, self.min_free_bytes, "LSH commit")
        new = copy.deepcopy(self._m)
        if self._buf_sigs:
            for doc in sorted(self._buf_sigs):
                self._sigs.seek(doc * _SIG_BYTES)
                self._write_all(self._buf_sigs[doc])
            if self.fsync:
                os.fsync(self._sigs.fileno())
            ks = np.empty(n_entries, dtype=np.uint64)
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
        self._commit_manifest(new)  # commit point
        self._buf, self._buf_sigs = {}, {}
        self._compact_after_commit()
        return n_docs

    @property
    def committed_meta(self) -> Optional[str]:
        return self._m["meta"]

    # ------------------------------------------------------------------ compaction
    def _compact_due(self) -> None:
        runs = self._m["runs"]
        if len(runs) > self.max_runs:
            self._merge(pick_merge_victims(runs, self.max_runs))

    def _compact_after_commit(self) -> None:
        """Never raises (the commit already happened); see ``ExactDedupIndex._compact_after_commit``."""
        retry_pending(self._pending_delete)
        try:
            self._compact_due()
        except Exception as e:  # noqa: BLE001 - recorded, warned, and re-raised by the next commit
            self.deferred_compaction_error = e
            warn_post_commit(self.post_commit_warnings,
                             f"{self.dir}: compaction after a successful commit failed and is deferred: {e!r}",
                             stacklevel=3)
        else:
            self.deferred_compaction_error = None

    def _retry_deferred_compaction(self) -> None:
        if self.deferred_compaction_error is not None:
            self._compact_due()
            self.deferred_compaction_error = None

    def compact(self) -> None:
        """Merge every run into one and drop duplicate (key, doc) entries."""
        self._writable()
        if self._m["runs"]:
            self._merge(list(self._m["runs"]))
        retry_pending(self._pending_delete)

    def _merge(self, victims: list[dict[str, Any]]) -> None:
        """Streaming merge by 16-bit key prefix; holds at most ``merge_ram_bytes`` (12 B/entry, ~4x for sorting).
        Raises only before its commit point; afterwards the superseded runs are deleted best effort."""
        ensure_free_disk(self.dir, 12 * sum(r["count"] for r in victims), self.min_free_bytes,
                         f"LSH merge of {len(victims)} runs")
        runs = [_LRun(self._runs_dir, r["name"], r["count"]) for r in victims]
        new = copy.deepcopy(self._m)
        name = self._new_run_name(new)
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
        self._commit_manifest(new)  # commit point
        for r in victims:
            old = self._runs.pop(r["name"], None)
            if old is not None:
                old.close()
            for ext in (".k", ".d"):
                if self.dir_sync_pending:
                    self._sync_deferred.append(self._runs_dir / (r["name"] + ext))  # durable manifest may list it
                else:
                    unlink_or_defer(self._runs_dir / (r["name"] + ext), self._pending_delete)

    # ------------------------------------------------------------------ stats
    def stats(self) -> dict[str, int]:
        pending = sum(len(v) if isinstance(v, list) else 1 for v in self._buf.values())
        return {"documents": (int(self._m["entries"]) + pending) // BANDS, "runs": len(self._m["runs"]),
                "lookups": self._lookups, "truncated_lookups": self._truncated}
