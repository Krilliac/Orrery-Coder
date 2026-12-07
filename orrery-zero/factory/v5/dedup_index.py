"""Disk-backed exact-duplicate index with bounded RAM, for a streaming ingest that restarts.

Digest: 20 bytes (full SHA-1, the same value ``fetch_multilang_corpus.dedup_digest`` / ``dedup.k1`` / ``dedup.k2``
produce), so v5 lookups are bit-for-bit comparable with the v4 ``dedup_sha1.bin`` flat file. 16 bytes would save 20 %
disk but could not import v4 digests without a second hash space, so 20 was chosen.

Layout under ``root``::

    manifest.json              atomic (tmp + fsync + os.replace); the only authority on what is committed
    shards/NNN/run_XXXXXXXX.bin   sorted unique raw 20-byte digests (no header); first byte picks the shard:
                                  shard = first_byte * n_shards // 256

Contract (single writer process, single thread; no cross-process lock is taken):

* ``check_and_add(d)`` returns True when ``d`` was seen (in a committed run or in the in-memory buffer), else records
  it in the buffer and returns False. Nothing is on disk until ``flush()``.
* ``flush(meta=None)`` is THE commit point. It writes one sorted run per dirty shard, fsyncs them, then atomically
  replaces the manifest (which also stores ``meta``, a JSON object the caller uses for its own resume position, so the
  digests and the position commit together). A crash before the manifest replace loses exactly the unflushed buffer;
  every digest of an earlier ``flush`` survives. Orphan run files from a crash are deleted on the next open.
* Resume: reopen, read ``committed_meta``, re-feed documents from that position. Re-fed documents whose digests were
  in the lost buffer are reported unseen (correct). Recording the position anywhere other than ``meta`` leaves a window
  in which documents committed by ``flush`` are re-fed and wrongly reported as duplicates.
* The buffer never auto-flushes (an implicit commit would desynchronise the caller's position). ``needs_flush`` turns
  True at ``max_buffer_digests``; the caller flushes at a document boundary. RAM stays bounded only if it does.
* Compaction runs inside ``flush`` (and via ``compact``): when a shard has more than ``max_runs`` runs the smallest are
  merged until it has ``max_runs // 2``. A merge streams value ranges of the 16-bit digest prefix, holding at most
  ``merge_ram_bytes`` of digests (+ sort temporaries, about 3x) at a time. Old runs are deleted only after the new
  manifest is committed.

Cost, measured by ``test_ram_and_disk_cost`` (1.06 M digests: 1 M bulk-imported from a flat file + 60 k streamed,
``max_buffer_digests=20_000``, ``merge_ram_bytes=2 MiB``, tracemalloc): peak traced Python/numpy heap 9.2 MiB
(asserted < 24 MiB), independent of the number of digests; disk 20.0 bytes per digest = 19.1 MiB per million documents
(+ a transient copy of the runs being merged, at most one shard's worth). Per-digest heap while buffered is about 100
bytes (Python ``set`` of ``bytes``), so a default 500 k buffer is about 50 MB. Run files are memory mapped: their pages
are OS cache, not process heap. Projection: 200 M documents = about 3.8 GiB of runs. Scale caveat: the ceiling holds
because merges stream by 16-bit prefix range; a single prefix range larger than the merge budget is processed whole.
Throughput is dominated by file operations (fsync per run per flush); flush rarely (hundreds of thousands of digests).
"""
from __future__ import annotations

import json
import mmap
import os
import re
from collections import OrderedDict
from pathlib import Path
from typing import Any, Iterator, Optional, Union

import numpy as np

DIGEST_LEN = 20
_MANIFEST = "manifest.json"
_RUN_RE = re.compile(r"^run_[0-9a-f]{8}\.bin$")
_OPEN_RUN_LIMIT = 256


_PREFIX_KEYS: Optional[np.ndarray] = None


def _prefix_keys() -> np.ndarray:
    """The 65536 smallest digests of each 16-bit prefix, as S20 (cached; 1.3 MB)."""
    global _PREFIX_KEYS
    if _PREFIX_KEYS is None:
        j = np.arange(65536, dtype=np.uint32)
        keys = np.zeros((65536, DIGEST_LEN), dtype=np.uint8)
        keys[:, 0] = (j >> 8).astype(np.uint8)
        keys[:, 1] = (j & 0xFF).astype(np.uint8)
        _PREFIX_KEYS = keys.view(f"S{DIGEST_LEN}").reshape(-1)
    return _PREFIX_KEYS


class DedupIndexError(RuntimeError):
    pass


class _Run:
    """Read-only memory map of one sorted run. ``close`` is explicit so Windows can delete the file."""

    def __init__(self, path: Path, count: int):
        size = path.stat().st_size
        if size != count * DIGEST_LEN or count <= 0:
            raise DedupIndexError(f"{path.name}: size {size} does not match committed count {count}")
        self._fh = open(path, "rb")
        self._mm = mmap.mmap(self._fh.fileno(), 0, access=mmap.ACCESS_READ)
        self.arr: Optional[np.ndarray] = np.frombuffer(self._mm, dtype=f"S{DIGEST_LEN}")

    def contains(self, key: np.ndarray) -> bool:
        """``key`` is a 1-element S20 array. Compared as arrays: numpy scalars strip trailing NULs, so a scalar
        ``==`` would miss digests that end in 0x00 (1 in 256)."""
        arr = self.arr
        i = int(np.searchsorted(arr, key)[0])
        return i < arr.shape[0] and bool((arr[i:i + 1] == key)[0])

    def close(self) -> None:
        self.arr = None
        self._mm.close()
        self._fh.close()


def _fsync_write(path: Path, data: Union[bytes, np.ndarray], sync: bool = True) -> None:
    with open(path, "wb") as fh:
        if isinstance(data, np.ndarray):
            data.tofile(fh)
        else:
            fh.write(data)
        if sync:
            fh.flush()
            os.fsync(fh.fileno())


class ExactDedupIndex:
    def __init__(self, root: Union[str, Path], n_shards: int = 256, *, max_buffer_digests: int = 500_000,
                 max_runs: int = 8, merge_ram_bytes: int = 256 * 1024 * 1024, fsync: bool = True):
        if not 1 <= n_shards <= 256:
            raise ValueError("n_shards must be in 1..256")
        if max_runs < 2 or max_buffer_digests < 1 or merge_ram_bytes < DIGEST_LEN * 1024:
            raise ValueError("max_runs >= 2, max_buffer_digests >= 1, merge_ram_bytes >= 20 KiB required")
        self.root = Path(root)
        self.max_buffer_digests = max_buffer_digests
        self.max_runs = max_runs
        self.fsync = fsync  # False only for tests: run files and manifest are then not durable against power loss
        self.merge_ram_bytes = merge_ram_bytes
        self.root.mkdir(parents=True, exist_ok=True)
        mp = self.root / _MANIFEST
        if mp.is_file():
            m = json.loads(mp.read_text(encoding="utf-8"))
            if m.get("version") != 1 or m.get("digest_len") != DIGEST_LEN:
                raise DedupIndexError("unsupported manifest")
            if m["n_shards"] != n_shards:
                raise DedupIndexError(f"index was created with n_shards={m['n_shards']}, not {n_shards}")
            self._m: dict[str, Any] = m
        else:
            self._m = {"version": 1, "digest_len": DIGEST_LEN, "n_shards": n_shards, "next_run": 0, "runs": {},
                       "imports": {}, "meta": None, "count": 0}
        self.n_shards = n_shards
        self._buf: list[set[bytes]] = [set() for _ in range(n_shards)]
        self._buffered = 0
        self._open: "OrderedDict[tuple[int, str], _Run]" = OrderedDict()
        self._remove_orphans()
        if not mp.is_file():
            self._commit_manifest()

    # ------------------------------------------------------------------ housekeeping
    def _shard_dir(self, s: int) -> Path:
        return self.root / "shards" / f"{s:03d}"

    def _shard_of(self, digest: bytes) -> int:
        return digest[0] * self.n_shards // 256

    def _remove_orphans(self) -> None:
        sd = self.root / "shards"
        if not sd.is_dir():
            return
        for d in sd.iterdir():
            if not d.is_dir():
                continue
            keep = {r["name"] for r in self._m["runs"].get(str(int(d.name)), [])} if d.name.isdigit() else set()
            for f in d.iterdir():
                if f.name not in keep:
                    f.unlink()

    def _commit_manifest(self) -> None:
        tmp = self.root / (_MANIFEST + ".tmp")
        _fsync_write(tmp, json.dumps(self._m, sort_keys=True).encode("utf-8"), self.fsync)
        os.replace(tmp, self.root / _MANIFEST)

    def _run(self, shard: int, name: str, count: int) -> _Run:
        key = (shard, name)
        r = self._open.get(key)
        if r is not None:
            self._open.move_to_end(key)
            return r
        r = _Run(self._shard_dir(shard) / name, count)
        self._open[key] = r
        while len(self._open) > _OPEN_RUN_LIMIT:
            self._open.popitem(last=False)[1].close()
        return r

    def _drop_run_handle(self, shard: int, name: str) -> None:
        r = self._open.pop((shard, name), None)
        if r is not None:
            r.close()

    def close(self) -> None:
        for r in self._open.values():
            r.close()
        self._open.clear()

    def __enter__(self) -> "ExactDedupIndex":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    # ------------------------------------------------------------------ queries
    @property
    def committed_meta(self) -> Any:
        return self._m["meta"]

    @property
    def needs_flush(self) -> bool:
        return self._buffered >= self.max_buffer_digests

    @property
    def buffered(self) -> int:
        return self._buffered

    @property
    def committed_count(self) -> int:
        return int(self._m["count"])

    def __len__(self) -> int:
        return self.committed_count + self._buffered

    def run_counts(self) -> list[int]:
        return [len(self._m["runs"].get(str(s), [])) for s in range(self.n_shards)]

    def _in_runs(self, shard: int, digest: bytes) -> bool:
        runs = self._m["runs"].get(str(shard))
        if not runs:
            return False
        key = np.frombuffer(digest, dtype=f"S{DIGEST_LEN}")
        for r in runs:
            if self._run(shard, r["name"], r["count"]).contains(key):
                return True
        return False

    @staticmethod
    def _check_digest(digest: bytes) -> None:
        if not isinstance(digest, (bytes, bytearray)) or len(digest) != DIGEST_LEN:
            raise ValueError(f"digest must be {DIGEST_LEN} bytes")

    def contains(self, digest: bytes) -> bool:
        self._check_digest(digest)
        s = self._shard_of(digest)
        return bytes(digest) in self._buf[s] or self._in_runs(s, bytes(digest))

    def check_and_add(self, digest: bytes) -> bool:
        """True when ``digest`` was already present (committed or buffered); otherwise buffer it and return False."""
        self._check_digest(digest)
        digest = bytes(digest)
        s = self._shard_of(digest)
        if digest in self._buf[s] or self._in_runs(s, digest):
            return True
        self._buf[s].add(digest)
        self._buffered += 1
        return False

    # ------------------------------------------------------------------ commit
    def _new_run_name(self) -> str:
        n = int(self._m["next_run"])
        self._m["next_run"] = n + 1
        return f"run_{n:08x}.bin"

    def _write_run(self, shard: int, arr: np.ndarray) -> dict[str, Any]:
        d = self._shard_dir(shard)
        d.mkdir(parents=True, exist_ok=True)
        name = self._new_run_name()
        tmp = d / (name + ".tmp")
        _fsync_write(tmp, np.ascontiguousarray(arr), self.fsync)
        os.replace(tmp, d / name)
        return {"name": name, "count": int(arr.shape[0])}

    def flush(self, meta: Any = None) -> int:
        """Commit the buffer (and ``meta``, replacing the previous meta when not None). Returns digests committed."""
        n = 0
        for s in range(self.n_shards):
            b = self._buf[s]
            if not b:
                continue
            arr = np.array(sorted(b), dtype=f"S{DIGEST_LEN}")
            self._m["runs"].setdefault(str(s), []).append(self._write_run(s, arr))
            self._m["count"] += int(arr.shape[0])
            n += int(arr.shape[0])
        if meta is not None:
            self._m["meta"] = meta
        self._commit_manifest()
        self._buf = [set() for _ in range(self.n_shards)]
        self._buffered = 0
        self._compact_due()
        return n

    # ------------------------------------------------------------------ compaction
    def _compact_due(self) -> None:
        for s in range(self.n_shards):
            runs = self._m["runs"].get(str(s), [])
            if len(runs) > self.max_runs:
                target = max(1, self.max_runs // 2)
                self._merge(s, sorted(runs, key=lambda r: r["count"])[:len(runs) - target + 1])

    def compact(self, shards: Optional[list[int]] = None) -> None:
        """Merge every run of the given shards (default all) into one."""
        for s in (range(self.n_shards) if shards is None else shards):
            runs = self._m["runs"].get(str(s), [])
            if len(runs) > 1:
                self._merge(s, list(runs))

    def _merge(self, shard: int, victims: list[dict[str, Any]]) -> None:
        """Streaming k-way merge of ``victims`` by 16-bit prefix ranges; bounded by ``merge_ram_bytes``."""
        arrs = [self._run(shard, r["name"], r["count"]).arr for r in victims]
        keyarr = _prefix_keys()
        bounds = []
        for a in arrs:
            bounds.append(np.append(np.searchsorted(a, keyarr).astype(np.int64), a.shape[0]))
        del a
        sizes = sum(bd[1:] - bd[:-1] for bd in bounds)
        cum = np.concatenate(([0], np.cumsum(sizes)))  # cum[j] = digests in ranges < j
        budget = max(1, self.merge_ram_bytes // (DIGEST_LEN * 3))
        name = self._new_run_name()
        d = self._shard_dir(shard)
        tmp = d / (name + ".tmp")
        total = 0
        with open(tmp, "wb") as out:
            lo = 0
            while lo < 65536:
                hi = max(lo + 1, int(np.searchsorted(cum, cum[lo] + budget, side="right")) - 1)
                hi = min(hi, 65536)
                if cum[hi] > cum[lo]:
                    parts = [x[bd[lo]:bd[hi]] for x, bd in zip(arrs, bounds) if bd[hi] > bd[lo]]
                    merged = np.unique(np.concatenate(parts))
                    del parts
                    merged.tofile(out)
                    total += int(merged.shape[0])
                lo = hi
            if self.fsync:
                out.flush()
                os.fsync(out.fileno())
        os.replace(tmp, d / name)
        gone = {r["name"] for r in victims}
        before = sum(r["count"] for r in victims)
        self._m["runs"][str(shard)] = [r for r in self._m["runs"][str(shard)] if r["name"] not in gone] + \
            [{"name": name, "count": total}]
        self._m["count"] += total - before
        self._commit_manifest()
        del arrs
        for r in victims:
            self._drop_run_handle(shard, r["name"])
            (d / r["name"]).unlink()

    # ------------------------------------------------------------------ bulk import of a v4 flat file
    def _new_mask(self, shard: int, keys: np.ndarray) -> np.ndarray:
        """Boolean mask of ``keys`` (sorted unique S20) that are in neither the buffer nor a committed run."""
        mask = np.ones(keys.shape[0], dtype=bool)
        for r in self._m["runs"].get(str(shard), []):
            a = self._run(shard, r["name"], r["count"]).arr
            idx = np.searchsorted(a, keys)
            idx[idx >= a.shape[0]] = 0
            mask &= a[idx] != keys
        b = self._buf[shard]
        if b and mask.any():
            mask &= np.fromiter((bytes(k) not in b for k in keys), dtype=bool, count=keys.shape[0])
        return mask

    def bulk_import_flat(self, path: Union[str, Path], *, chunk_digests: Optional[int] = None,
                         committed_bytes: Optional[int] = None) -> dict[str, int]:
        """Stream a flat file of concatenated 20-byte digests (v4 ``dedup_sha1.bin``) into the index.

        Reads ``chunk_digests`` (default ``merge_ram_bytes // 60``) at a time, never the whole file. Each chunk is
        committed with the manifest, and progress is stored under the file name + size, so an interrupted import
        resumes where it stopped. Does not touch the caller's buffer or ``meta``. Returns read/added/skipped counts
        for this call.
        """
        p = Path(path)
        size = p.stat().st_size if committed_bytes is None else committed_bytes
        if size % DIGEST_LEN or size > p.stat().st_size:
            raise DedupIndexError(f"{p.name}: committed size {size} is not a multiple of {DIGEST_LEN} within the file")
        chunk = chunk_digests or max(1, self.merge_ram_bytes // (DIGEST_LEN * 3))
        key = f"{p.name}:{size}"
        done = int(self._m["imports"].get(key, 0))
        read = added = 0
        with open(p, "rb") as fh:
            fh.seek(done)
            while done < size:
                raw = fh.read(min(chunk * DIGEST_LEN, size - done))
                if not raw:
                    raise DedupIndexError(f"{p.name}: file shrank while importing")
                arr = np.unique(np.frombuffer(raw, dtype=f"S{DIGEST_LEN}"))
                first = arr.view(np.uint8).reshape(-1, DIGEST_LEN)[:, 0].astype(np.int64)
                sid = first * self.n_shards // 256
                edges = np.searchsorted(sid, np.arange(self.n_shards + 1))
                for s in range(self.n_shards):
                    part = arr[edges[s]:edges[s + 1]]
                    if part.shape[0] == 0:
                        continue
                    new = part[self._new_mask(s, part)]
                    if new.shape[0]:
                        self._m["runs"].setdefault(str(s), []).append(self._write_run(s, new))
                        self._m["count"] += int(new.shape[0])
                        added += int(new.shape[0])
                done += len(raw)
                read += len(raw) // DIGEST_LEN
                self._m["imports"][key] = done
                self._commit_manifest()
                self._compact_due()
        return {"read": read, "added": added, "skipped": read - added}

    def iter_committed(self) -> Iterator[bytes]:
        """Every committed digest (unordered across shards); for audits."""
        for s in range(self.n_shards):
            for r in self._m["runs"].get(str(s), []):
                for x in self._run(s, r["name"], r["count"]).arr:
                    yield bytes(x).ljust(DIGEST_LEN, b"\0")
