"""Per-partition (family) near-duplicate index: banded MinHash LSH in SQLite (WAL) plus a signature file.

Parameters are those of ``import_external.minhash`` (128 permutations, 16 bands x 8 rows, ``band_hashes``) and the
default threshold is ``NearDupV4Gate``'s 0.75 on the estimated Jaccard, so v5 verdicts are comparable with v4.

Layout: ``root/<partition>/lsh.sqlite3`` (table ``bands(band, h, doc)``, WITHOUT ROWID, primary key (band, h, doc), i.e.
one b-tree: ~16 rows per document) and ``root/<partition>/sigs.u32`` (document ``i`` occupies bytes
``[512*i, 512*(i+1))``: 128 little-endian uint32). Partitions are separate directories and databases, so a lookup in
one family never sees another; a cross-family check (``code``/``qa``) is the caller opening that partition read-only.
The signature file is read with ``seek``/``read`` on one handle rather than a memmap because it grows while open.

Contract (single writer, single thread per partition):

* ``add``/``query_and_add`` write the signature to the file and the band rows to an open SQLite transaction.
  ``commit()`` is the commit point: it fsyncs the signature file first, then commits SQLite, so every committed band
  row has a durable signature. A crash loses exactly the uncommitted adds; the caller re-feeds from its own committed
  position (pass the position to ``commit(meta=...)`` to store it atomically with the rows, read via
  ``committed_meta``). Re-adding an id is idempotent (``INSERT OR IGNORE``; the signature is overwritten identically).
* ``doc_id`` is chosen by the caller, must be in ``[0, 2**32)`` and should be dense per partition (the signature file
  is sparse-addressed by id).
* Buckets larger than ``max_per_band`` are not scanned fully: the newest ``max_per_band`` members are compared and the
  lookup is counted in ``stats()['truncated_lookups']`` (never silent). At most ``max_verify`` distinct candidates are
  Jaccard-checked per query.

Cost, measured by ``test_dedup_index.py::test_lsh_cost`` (3000 random-signature documents, WAL not yet checkpointed):
830 bytes per document on disk (512 B signature + 16 band rows) = about 0.77 GiB per million documents; 100 M documents
in one partition is about 77 GB. RAM is the SQLite page cache (``cache_kib``, default 64 MiB) plus a few KiB per query;
tracemalloc shows ~0 because SQLite allocates outside Python. Insert/query throughput on the (slow, scanned) test disk
was about 380 documents/s including a commit, expect much more on a warm cache; b-tree inserts into a partition far
larger than the cache become random-I/O bound, so size ``cache_kib`` for the biggest families.
"""
from __future__ import annotations

import os
import re
import sqlite3
from pathlib import Path
from typing import Optional, Union

import numpy as np

from import_external.minhash import BANDS, NUM_PERM, band_hashes

_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")
_SIG_BYTES = NUM_PERM * 4
DEFAULT_THRESHOLD = 0.75  # NearDupV4Gate


class PartitionedLSH:
    def __init__(self, root: Union[str, Path], partition: str, *, threshold: float = DEFAULT_THRESHOLD,
                 max_per_band: int = 256, max_verify: int = 512, cache_kib: int = 65536):
        if not _NAME.match(partition) or ".." in partition:
            raise ValueError("partition must be a plain name (letters, digits, _ . -)")
        if not 0.0 < threshold <= 1.0:
            raise ValueError("threshold must be in (0, 1]")
        self.threshold, self.max_per_band, self.max_verify = threshold, max_per_band, max_verify
        self.dir = Path(root) / partition
        self.dir.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(str(self.dir / "lsh.sqlite3"), isolation_level=None)
        self._db.execute("PRAGMA journal_mode=WAL")
        self._db.execute("PRAGMA synchronous=NORMAL")
        self._db.execute(f"PRAGMA cache_size=-{int(cache_kib)}")
        self._db.execute("CREATE TABLE IF NOT EXISTS bands(band INTEGER NOT NULL, h INTEGER NOT NULL, doc INTEGER NOT NULL,"
                         " PRIMARY KEY(band, h, doc)) WITHOUT ROWID")
        self._db.execute("CREATE TABLE IF NOT EXISTS meta(k TEXT PRIMARY KEY, v TEXT)")
        row = self._db.execute("SELECT v FROM meta WHERE k='params'").fetchone()
        params = f"{NUM_PERM}x{BANDS}"
        if row is None:
            self._db.execute("INSERT INTO meta VALUES('params', ?)", (params,))
        elif row[0] != params:
            raise ValueError(f"partition was built with minhash params {row[0]}, this code uses {params}")
        self._sigs = open(self.dir / "sigs.u32", "r+b" if (self.dir / "sigs.u32").exists() else "w+b", buffering=0)
        self._in_tx = False
        self._lookups = self._truncated = 0

    # ------------------------------------------------------------------ signatures
    @staticmethod
    def _check_sig(sig: np.ndarray) -> np.ndarray:
        a = np.asarray(sig)
        if a.shape != (NUM_PERM,) or a.dtype != np.uint32:
            raise ValueError(f"signature must be uint32 shape ({NUM_PERM},)")
        return a

    def signature(self, doc_id: int) -> Optional[np.ndarray]:
        """Stored signature of ``doc_id`` or None when its slot was never written."""
        self._sigs.seek(doc_id * _SIG_BYTES)
        raw = self._sigs.read(_SIG_BYTES)
        if len(raw) != _SIG_BYTES:
            return None
        return np.frombuffer(raw, dtype="<u4")

    # ------------------------------------------------------------------ query / add
    def _begin(self) -> None:
        if not self._in_tx:
            self._db.execute("BEGIN")
            self._in_tx = True

    def query(self, signature: np.ndarray) -> list[tuple[int, float]]:
        """(doc_id, estimated Jaccard) for stored documents with J >= threshold, best first."""
        sig = self._check_sig(signature)
        bh = band_hashes(sig)[0].view(np.int64)
        cands: dict[int, None] = {}
        self._lookups += 1
        truncated = False
        for b in range(BANDS):
            rows = self._db.execute("SELECT doc FROM bands WHERE band=? AND h=? ORDER BY doc DESC LIMIT ?",
                                    (b, int(bh[b]), self.max_per_band + 1)).fetchall()
            if len(rows) > self.max_per_band:
                truncated = True
                rows = rows[:self.max_per_band]
            for (d,) in rows:
                cands.setdefault(d)
        if truncated:
            self._truncated += 1
        out: list[tuple[int, float]] = []
        for d in list(cands)[:self.max_verify]:
            other = self.signature(d)
            if other is None:
                continue
            j = float(np.mean(other == sig))
            if j >= self.threshold:
                out.append((d, j))
        out.sort(key=lambda t: (-t[1], t[0]))
        return out

    def add(self, signature: np.ndarray, doc_id: int) -> None:
        sig = self._check_sig(signature)
        if not 0 <= doc_id < 2 ** 32:
            raise ValueError("doc_id must be in [0, 2**32)")
        self._begin()
        self._sigs.seek(doc_id * _SIG_BYTES)
        self._sigs.write(sig.astype("<u4", copy=False).tobytes())
        bh = band_hashes(sig)[0].view(np.int64)
        self._db.executemany("INSERT OR IGNORE INTO bands VALUES(?,?,?)",
                             [(b, int(bh[b]), doc_id) for b in range(BANDS)])

    def query_and_add(self, signature: np.ndarray, doc_id: int) -> list[int]:
        """Candidate ids with J >= threshold among documents added BEFORE this call (best first), then add this one."""
        found = [d for d, _j in self.query(signature) if d != doc_id]
        self.add(signature, doc_id)
        return found

    # ------------------------------------------------------------------ commit
    def commit(self, meta: Optional[str] = None) -> None:
        """Commit point: fsync signatures, then commit the band rows (and ``meta``, a string, when given)."""
        self._begin()
        if meta is not None:
            self._db.execute("INSERT OR REPLACE INTO meta VALUES('user', ?)", (meta,))
        os.fsync(self._sigs.fileno())
        self._db.execute("COMMIT")
        self._in_tx = False

    @property
    def committed_meta(self) -> Optional[str]:
        row = self._db.execute("SELECT v FROM meta WHERE k='user'").fetchone()
        return None if row is None else row[0]

    def stats(self) -> dict[str, int]:
        n = self._db.execute("SELECT COUNT(*) FROM bands WHERE band=0").fetchone()[0]
        return {"documents": int(n), "lookups": self._lookups, "truncated_lookups": self._truncated}

    def close(self) -> None:
        if self._in_tx:
            self._db.execute("ROLLBACK")
            self._in_tx = False
        self._db.close()
        self._sigs.close()

    def __enter__(self) -> "PartitionedLSH":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()
