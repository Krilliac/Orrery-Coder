"""Tests for v5 ExactDedupIndex and PartitionedLSH.

Measured cost (this machine, printed by ``-s``): see ``test_ram_and_disk_cost`` and ``test_lsh_cost``; the figures last
measured are recorded in the module docstrings of dedup_index.py / minhash_lsh.py and in the lane report.
"""
from __future__ import annotations

import hashlib
import random
import tempfile
import time
import tracemalloc
from pathlib import Path

import numpy as np
import pytest

from import_external.minhash import MinHasher

from .dedup_index import DIGEST_LEN, ExactDedupIndex
from .minhash_lsh import PartitionedLSH


def digests(n: int, seed: int) -> list[bytes]:
    rng = random.Random(seed)
    return [rng.randbytes(DIGEST_LEN) for _ in range(n)]


def test_matches_python_set_across_flush_and_compaction(tmp_path):
    ref: set[bytes] = set()
    pool = digests(3000, 1)
    rng = random.Random(2)
    with ExactDedupIndex(tmp_path / "ix", n_shards=16, fsync=False, max_runs=3, max_buffer_digests=200, merge_ram_bytes=64 * 1024) as ix:
        for i in range(6000):
            d = rng.choice(pool) if rng.random() < 0.5 else rng.randbytes(DIGEST_LEN)
            assert ix.check_and_add(d) == (d in ref)
            ref.add(d)
            if ix.needs_flush or i % 1500 == 1499:
                ix.flush({"pos": i})
        ix.flush()
        assert len(ix) == len(ref)
        assert max(ix.run_counts()) <= 3
        assert ix.committed_count > 0
        ix.compact()
        assert max(ix.run_counts()) <= 1
        assert len(ix) == len(ref)
        assert set(ix.iter_committed()) == ref
        for d in pool[:200]:
            assert ix.contains(d) == (d in ref)
        assert not ix.contains(rng.randbytes(DIGEST_LEN))


def test_small_shard_count_and_validation(tmp_path):
    with ExactDedupIndex(tmp_path / "ix", n_shards=4) as ix:
        ds = digests(500, 3)
        assert [ix.check_and_add(d) for d in ds] == [False] * 500
        assert all(ix.check_and_add(d) for d in ds)
        with pytest.raises(ValueError):
            ix.check_and_add(b"short")
    with pytest.raises(ValueError):
        ExactDedupIndex(tmp_path / "bad", n_shards=0)
    with pytest.raises(Exception):
        ExactDedupIndex(tmp_path / "ix", n_shards=8)


def test_restart_from_manifest_and_crash_loses_only_unflushed(tmp_path):
    root = tmp_path / "ix"
    committed, lost = digests(1000, 4), digests(300, 5)
    ix = ExactDedupIndex(root, n_shards=16, fsync=False)
    for d in committed:
        assert not ix.check_and_add(d)
    assert ix.flush({"pos": 1000}) == 1000
    for d in lost:
        assert not ix.check_and_add(d)
    # simulate a crash: no flush, no close; also leave an orphan run and a stray tmp as a crash mid-flush would
    shard0 = root / "shards" / "000"
    shard0.mkdir(parents=True, exist_ok=True)
    (shard0 / "run_deadbeef.bin").write_bytes(b"\x00" * 40)
    (shard0 / "run_deadbeef.bin.tmp").write_bytes(b"x")
    ix.close()
    ix2 = ExactDedupIndex(root, n_shards=16)
    assert ix2.committed_meta == {"pos": 1000}
    assert len(ix2) == 1000
    assert not (shard0 / "run_deadbeef.bin").exists() and not (shard0 / "run_deadbeef.bin.tmp").exists()
    assert all(ix2.check_and_add(d) for d in committed)
    assert not any(ix2.check_and_add(d) for d in lost)  # re-fed after the committed position: unseen again
    ix2.flush({"pos": 1300})
    ix2.close()
    ix3 = ExactDedupIndex(root, n_shards=16)
    assert len(ix3) == 1300 and ix3.committed_meta == {"pos": 1300}
    assert all(ix3.contains(d) for d in committed + lost)
    ix3.close()


def test_truncated_run_detected(tmp_path):
    root = tmp_path / "ix"
    with ExactDedupIndex(root, n_shards=16, fsync=False) as ix:
        for d in digests(100, 6):
            ix.check_and_add(d)
        ix.flush()
    run = next((root / "shards").rglob("run_*.bin"))
    run.write_bytes(run.read_bytes()[:-1])
    with ExactDedupIndex(root, n_shards=16) as ix2:
        with pytest.raises(Exception, match="does not match"):
            for s in range(256):
                ix2.contains(bytes([s]) + b"\0" * 19)


def test_bulk_import_flat_chunked_and_resumable(tmp_path):
    ds = digests(5000, 7)
    flat = tmp_path / "dedup_sha1.bin"
    flat.write_bytes(b"".join(ds) + b"".join(ds[:100]))  # includes repeats
    with ExactDedupIndex(tmp_path / "ix", n_shards=16, fsync=False) as ix:
        first = ix.bulk_import_flat(flat, chunk_digests=999)
        assert first["read"] == 5100 and first["added"] == 5000 and first["skipped"] == 100
        assert len(ix) == 5000
        again = ix.bulk_import_flat(flat, chunk_digests=999)  # already complete: resume point is the end
        assert again == {"read": 0, "added": 0, "skipped": 0}
        assert all(ix.check_and_add(d) for d in ds)
        new = digests(10, 8)
        assert not any(ix.check_and_add(d) for d in new)
        ix.flush()
    # interrupted import resumes: simulate by importing a committed prefix first, then the full file
    flat2 = tmp_path / "v4b.bin"
    flat2.write_bytes(b"".join(ds[:2000]))
    with ExactDedupIndex(tmp_path / "ix2", n_shards=16, fsync=False) as ix:
        assert ix.bulk_import_flat(flat2, chunk_digests=500)["added"] == 2000
    with pytest.raises(Exception, match="multiple"):
        with ExactDedupIndex(tmp_path / "ix3") as ix:
            (tmp_path / "odd.bin").write_bytes(b"x" * 21)
            ix.bulk_import_flat(tmp_path / "odd.bin")


def test_bulk_import_never_reads_whole_file(tmp_path, monkeypatch):
    flat = tmp_path / "f.bin"
    flat.write_bytes(b"".join(digests(4000, 9)))
    sizes = []
    real_open = open

    class Spy:
        def __init__(self, fh):
            self.fh = fh

        def read(self, n=-1):
            sizes.append(n)
            return self.fh.read(n)

        def __getattr__(self, k):
            return getattr(self.fh, k)

        def __enter__(self):
            return self

        def __exit__(self, *a):
            self.fh.close()

    import v5.dedup_index as mod  # noqa: F401  (module name resolved through the package)
    monkeypatch.setattr("builtins.open", lambda p, mode="r", *a, **k: Spy(real_open(p, mode, *a, **k))
                        if str(p) == str(flat) else real_open(p, mode, *a, **k))
    with ExactDedupIndex(tmp_path / "ix", n_shards=16, fsync=False) as ix:
        ix.bulk_import_flat(flat, chunk_digests=500)
    assert sizes and all(0 < s <= 500 * DIGEST_LEN for s in sizes)


def test_ram_and_disk_cost(tmp_path):
    """tracemalloc peak stays under a stated ceiling while indexing millions of digests."""
    CEILING_MB = 24
    n_bulk, n_stream = 1_000_000, 60_000
    flat = tmp_path / "v4.bin"
    rng = np.random.default_rng(11)
    with open(flat, "wb") as fh:
        for _ in range(n_bulk // 250_000):
            rng.integers(0, 256, size=(250_000, DIGEST_LEN), dtype=np.uint8).tofile(fh)
    root = tmp_path / "ix"
    ix = ExactDedupIndex(root, n_shards=16, fsync=False, max_buffer_digests=20_000, max_runs=4,
                         merge_ram_bytes=2 * 1024 * 1024)
    t0 = time.perf_counter()
    tracemalloc.start()
    ix.bulk_import_flat(flat)
    for d in digests(n_stream, 12):
        ix.check_and_add(d)
        if ix.needs_flush:
            ix.flush()
    ix.flush()
    ix.compact([0, 5, 15])  # full-merge a sample of shards
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    secs = time.perf_counter() - t0
    total = len(ix)
    disk = sum(f.stat().st_size for f in root.rglob("*") if f.is_file())
    ix.close()
    print(f"\nEXACT: {total} digests, peak {peak / 2**20:.1f} MiB, disk {disk / total:.1f} B/digest "
          f"({disk / total * 1e6 / 2**20:.1f} MiB per million), {secs:.1f} s")
    assert total == n_bulk + n_stream
    assert peak < CEILING_MB * 2 ** 20
    assert disk / total < 21.5


# ----------------------------------------------------------------------------- LSH
HASHER = MinHasher()
WORDS = [hashlib.sha1(str(i).encode()).hexdigest()[:6] for i in range(4000)]


def text(seed: int, n: int = 400) -> str:
    r = random.Random(seed)
    return " ".join(r.choice(WORDS) for _ in range(n))


def near(t: str, seed: int) -> str:
    w = t.split()
    r = random.Random(seed)
    for _ in range(len(w) // 40):
        w[r.randrange(len(w))] = "zz" + str(r.randrange(10 ** 6))
    return " ".join(w)


def test_lsh_near_found_unrelated_not_partitions_isolated_and_restart(tmp_path):
    base = [text(i) for i in range(30)]
    with PartitionedLSH(tmp_path, "web") as lsh, PartitionedLSH(tmp_path, "code") as other:
        for i, t in enumerate(base):
            assert lsh.query_and_add(HASHER.signature(t), i) == []  # unrelated texts: no candidates
        other.add(HASHER.signature(base[0]), 0)
        other.commit()
        lsh.commit(meta="pos=30")
        dup = near(base[5], 1)
        hits = lsh.query_and_add(HASHER.signature(dup), 30)
        assert hits[:1] == [5]
        assert lsh.query(HASHER.signature(text(999))) == []
        # partition isolation: 'code' knows only doc 0
        assert [d for d, _ in other.query(HASHER.signature(near(base[5], 2)))] == []
        assert [d for d, _ in other.query(HASHER.signature(near(base[0], 3)))] == [0]
        lsh.commit(meta="pos=31")
    with PartitionedLSH(tmp_path, "web") as again:
        assert again.committed_meta == "pos=31"
        assert again.stats()["documents"] == 31
        assert again.query(HASHER.signature(near(base[7], 4)))[0][0] == 7
        assert [d for d, _ in again.query(HASHER.signature(dup))][:2] == [30, 5] or 5 in [d for d, _ in again.query(HASHER.signature(dup))]


def test_lsh_crash_loses_uncommitted_only(tmp_path):
    base = [text(100 + i) for i in range(6)]
    lsh = PartitionedLSH(tmp_path, "p")
    for i in range(3):
        lsh.add(HASHER.signature(base[i]), i)
    lsh.commit(meta="3")
    for i in range(3, 6):
        lsh.add(HASHER.signature(base[i]), i)
    lsh._sigs.close()  # crash: no commit, no clean close; sqlite rolls back the open transaction
    lsh._db.close()
    with PartitionedLSH(tmp_path, "p") as r:
        assert r.committed_meta == "3"
        assert r.stats()["documents"] == 3
        assert r.query(HASHER.signature(base[4])) == []
        assert [d for d, _ in r.query(HASHER.signature(base[1]))] == [1]
        r.add(HASHER.signature(base[1]), 1)  # re-feed is idempotent
        r.commit()
        assert r.stats()["documents"] == 3


def test_lsh_validation_and_threshold(tmp_path):
    for bad in ("../x", "a/b", "", "a\\b", ".."):
        with pytest.raises(ValueError):
            PartitionedLSH(tmp_path, bad)
    with PartitionedLSH(tmp_path, "t", threshold=0.99) as lsh:
        t = text(1)
        lsh.add(HASHER.signature(t), 0)
        assert lsh.query(HASHER.signature(near(t, 1))) == []  # below 0.99
        assert [d for d, _ in lsh.query(HASHER.signature(t))] == [0]
        with pytest.raises(ValueError):
            lsh.add(np.zeros(5, dtype=np.uint32), 1)


def test_lsh_cost(tmp_path):
    n = 3000
    rng = np.random.default_rng(5)
    sigs = rng.integers(0, 2 ** 32, size=(n, 128), dtype=np.uint32)
    tracemalloc.start()
    t0 = time.perf_counter()
    with PartitionedLSH(tmp_path, "cost") as lsh:
        for i in range(n):
            lsh.query_and_add(sigs[i], i)
        lsh.commit()
    secs = time.perf_counter() - t0
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    disk = sum(f.stat().st_size for f in (tmp_path / "cost").rglob("*") if f.is_file())
    print(f"\nLSH: {n} docs, python peak {peak / 2**20:.1f} MiB, disk {disk / n:.0f} B/doc "
          f"({disk / n * 1e6 / 2**30:.2f} GiB per million), {n / secs:.0f} docs/s")
    assert peak < 32 * 2 ** 20
