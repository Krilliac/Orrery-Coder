"""Tests for v5 ExactDedupIndex and PartitionedLSH.

Measured cost (this machine, printed by ``-s``): see ``test_ram_and_disk_cost`` and ``test_lsh_cost``; the figures last
measured are recorded in the module docstrings of dedup_index.py / minhash_lsh.py and in the lane report.
"""
from __future__ import annotations

import copy
import errno
import hashlib
import math
import os
import pickle
import random
import re
import shutil
import subprocess
import sys
import threading
import time
import tracemalloc
import warnings
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

from import_external.minhash import MinHasher

from import_external.dedup import SortedDigestIndex
from import_external.minhash import band_hashes

from . import dedup_index as dix
from . import minhash_lsh as mlsh
from .dedup_index import DIGEST_LEN, DedupIndexError, DiskFloorError, ExactDedupIndex
from .minhash_lsh import PartitionedLSH, band_keys


def digests(n: int, seed: int) -> list[bytes]:
    rng = random.Random(seed)
    return [rng.randbytes(DIGEST_LEN) for _ in range(n)]


def small(root, **kw):
    """A fast index for tests: few shards, no fsync, no free-disk floor (tested on its own with a fake disk_usage)."""
    kw.setdefault("n_shards", 16)
    kw.setdefault("fsync", False)
    kw.setdefault("min_free_bytes", 0)
    return ExactDedupIndex(root, **kw)


def test_matches_python_set_across_flush_and_compaction(tmp_path):
    ref: set[bytes] = set()
    pool = digests(3000, 1)
    rng = random.Random(2)
    with small(tmp_path / "ix", max_runs=3, max_buffer_digests=200, merge_ram_bytes=64 * 1024) as ix:
        for i in range(6000):
            d = rng.choice(pool) if rng.random() < 0.5 else rng.randbytes(DIGEST_LEN)
            assert ix.check_and_add(d) == (d in ref)
            ref.add(d)
            if ix.needs_flush or i % 1500 == 1499:
                ix.flush({"pos": i})
        ix.flush()
        assert len(ix) == len(ref)
        assert max(ix.run_counts()) <= 3
        ix.compact()
        assert max(ix.run_counts()) <= 1
        assert len(ix) == len(ref)
        assert set(ix.iter_committed()) == ref
        for d in pool[:200]:
            assert ix.contains(d) == (d in ref)
        assert not ix.contains(rng.randbytes(DIGEST_LEN))


def test_edge_digests_trailing_nul_zero_and_high_bytes(tmp_path):
    x = bytes(range(1, 20))
    edge = [x + b"\x00", x + b"\x01", b"\x00" * 20, b"\xff" * 20, b"\x00" * 19 + b"\x01", b"\x80" + b"\x00" * 19,
            x[:10] + b"\x00" * 10]
    with small(tmp_path / "ix") as ix:
        assert [ix.check_and_add(d) for d in edge] == [False] * len(edge)  # none confused with another
        assert all(ix.check_and_add(d) for d in edge)                      # buffer
        ix.flush()
        assert all(ix.check_and_add(d) for d in edge)                      # committed run
        assert not ix.contains(x + b"\x02") and not ix.contains(b"\x00" * 19 + b"\x02")
        ix.compact()
        assert all(ix.contains(d) for d in edge) and set(ix.iter_committed()) == set(edge)


def test_v4_sorted_digest_index_finds_trailing_nul_digest():
    """Pins the v4 behaviour: SortedDigestIndex.contains pads correctly for digests that end in 0x00."""
    x = bytes(range(1, 20))
    edge = [x + b"\x00", x + b"\x01", b"\x00" * 20, b"\xff" * 20]
    idx = SortedDigestIndex.from_digests(edge)
    assert all(idx.contains(d) for d in edge)
    assert not idx.contains(x + b"\x02") and not idx.contains(b"\x00" * 19 + b"\x01")


def test_small_shard_count_and_validation(tmp_path):
    with small(tmp_path / "ix", n_shards=4) as ix:
        ds = digests(500, 3)
        assert [ix.check_and_add(d) for d in ds] == [False] * 500
        assert all(ix.check_and_add(d) for d in ds)
        with pytest.raises(ValueError):
            ix.check_and_add(b"short")
    with pytest.raises(ValueError):
        ExactDedupIndex(tmp_path / "bad", n_shards=0)
    with pytest.raises(DedupIndexError, match="n_shards"):
        ExactDedupIndex(tmp_path / "ix", n_shards=8)


def test_restart_from_manifest_and_crash_loses_only_unflushed(tmp_path):
    root = tmp_path / "ix"
    committed, lost = digests(1000, 4), digests(300, 5)
    ix = small(root)
    for d in committed:
        assert not ix.check_and_add(d)
    assert ix.flush({"pos": 1000}) == 1000
    for d in lost:
        assert not ix.check_and_add(d)
    # simulate a crash: no flush; the process dies (lock released by close) leaving orphans as a crash mid-flush would
    ix.close()
    shard0 = root / "shards" / "000"
    shard0.mkdir(parents=True, exist_ok=True)
    (shard0 / "run_deadbeef.bin").write_bytes(b"\x00" * 40)
    (shard0 / "run_deadbeef.bin.tmp").write_bytes(b"x")
    ix2 = small(root)
    assert ix2.committed_meta == {"pos": 1000}
    assert len(ix2) == 1000
    assert not (shard0 / "run_deadbeef.bin").exists() and not (shard0 / "run_deadbeef.bin.tmp").exists()
    assert all(ix2.check_and_add(d) for d in committed)
    assert not any(ix2.check_and_add(d) for d in lost)  # re-fed after the committed position: unseen again
    ix2.flush({"pos": 1300})
    ix2.close()
    ix3 = small(root)
    assert len(ix3) == 1300 and ix3.committed_meta == {"pos": 1300}
    assert all(ix3.contains(d) for d in committed + lost)
    ix3.close()


def test_truncated_run_detected(tmp_path):
    root = tmp_path / "ix"
    with small(root) as ix:
        for d in digests(100, 6):
            ix.check_and_add(d)
        ix.flush()
    run = next((root / "shards").rglob("run_*.bin"))
    run.write_bytes(run.read_bytes()[:-1])
    with small(root) as ix2:
        with pytest.raises(DedupIndexError, match="does not match"):
            for s in range(256):
                ix2.contains(bytes([s]) + b"\0" * 19)


def test_run_cache_sized_for_all_runs_and_open_count_stable(tmp_path):
    ds = digests(10000, 20)
    with ExactDedupIndex(tmp_path / "ix", n_shards=64, fsync=False, max_runs=8, min_free_bytes=0) as ix:
        assert ix._open_limit >= 64 * (8 + 1)
        for chunk in range(5):
            for d in ds[chunk * 2000:(chunk + 1) * 2000]:
                ix.check_and_add(d)
            ix.flush()
        runs = sum(ix.run_counts())
        assert runs > 256  # more runs than the old fixed 256-entry cache held
        assert all(ix.contains(d) for d in ds)  # first sweep maps every run once
        opened = dix._Run.opened
        for _ in range(3):
            assert all(ix.contains(d) for d in ds[::7])
            assert not ix.contains(b"\x07" * 20)
        assert dix._Run.opened == opened  # lookups never re-open a run: no thrash


def test_thousands_of_open_runs_need_no_file_descriptors(tmp_path):
    """Run maps must not hold a CRT descriptor each (the UCRT caps open descriptors near 8192)."""
    runs = []
    try:
        for i in range(3000):
            p = tmp_path / f"r{i}.bin"
            p.write_bytes(bytes([i % 256]) * DIGEST_LEN)
            runs.append(dix._Run(p, 1))
        assert len(runs) == 3000
        extra = open(tmp_path / "r0.bin", "rb")  # a fresh descriptor is still available
        extra.close()
    finally:
        for r in runs:
            r.close()


def test_eviction_of_runs_in_use_does_not_raise(tmp_path):
    ds = digests(2000, 21)
    with small(tmp_path / "ix") as ix:
        for d in ds:
            ix.check_and_add(d)
        ix.flush()
        for d in ds[:500]:
            ix.check_and_add(d)
        ix._open_limit = 1  # force constant eviction
        seen = set()
        for i, x in enumerate(ix.iter_committed(chunk=100)):
            seen.add(x)
            if i % 50 == 0:
                ix.contains(ds[i % len(ds)])
        assert seen == set(ds)


def test_second_writer_refused_and_read_only_mode(tmp_path):
    root = tmp_path / "ix"
    ds = digests(300, 22)
    ix = small(root)
    for d in ds:
        ix.check_and_add(d)
    ix.flush({"p": 1})
    # live writer's in-flight files must survive another process trying to open
    (root / "shards" / "000").mkdir(parents=True, exist_ok=True)
    inflight = root / "shards" / "000" / "run_00000fff.bin.tmp"
    inflight.write_bytes(b"in flight")
    with pytest.raises(DedupIndexError, match="another writer"):
        small(root)
    code = ("import sys; from v5.dedup_index import ExactDedupIndex, DedupIndexError\n"
            "try:\n    ExactDedupIndex(sys.argv[1], n_shards=16)\nexcept DedupIndexError as e:\n    print('REFUSED')\n")
    out = subprocess.run([sys.executable, "-c", code, str(root)], capture_output=True, text=True,
                         cwd=Path(__file__).resolve().parent.parent, timeout=60)
    assert "REFUSED" in out.stdout, out.stderr
    assert inflight.exists()
    ro = ExactDedupIndex(root, n_shards=16, read_only=True)  # no lock, no cleanup, no writes
    assert inflight.exists()
    assert all(ro.contains(d) for d in ds) and ro.committed_meta == {"p": 1}
    with pytest.raises(DedupIndexError, match="read_only"):
        ro.check_and_add(ds[0])
    with pytest.raises(DedupIndexError, match="read_only"):
        ro.flush()
    ro.close()
    ix.close()
    small(root).close()  # lock released on close


class Boom(RuntimeError):
    pass


def fail_nth_commit(monkeypatch, ix, n):
    real, calls = ix._commit, [0]

    def commit(new):
        calls[0] += 1
        if calls[0] == n:
            raise Boom("injected manifest failure")
        return real(new)

    monkeypatch.setattr(ix, "_commit", commit)


def test_interrupted_bulk_import_resumes(tmp_path, monkeypatch):
    ds = digests(5000, 7)
    flat = tmp_path / "dedup_sha1.bin"
    flat.write_bytes(b"".join(ds) + b"".join(ds[:100]))  # 5100 digests, 5000 unique
    root = tmp_path / "ix"
    ix = small(root)
    fail_nth_commit(monkeypatch, ix, 3)  # chunks 1 and 2 commit, the 3rd manifest write fails
    with pytest.raises(Boom):
        ix.bulk_import_flat(flat, chunk_digests=1000)
    assert ix.committed_count == 2000  # the failed chunk left the in-memory state untouched
    ix.close()  # process dies
    ix2 = small(root)
    assert ix2.committed_count == 2000
    stats = ix2.bulk_import_flat(flat, chunk_digests=1000)
    assert stats["read"] == 5100 - 2000                    # only the remainder is read
    assert ix2.committed_count == 5000                      # nothing imported twice
    assert all(ix2.contains(d) for d in ds)
    ix2.close()
    files = list((root / "shards").rglob("*"))
    assert not [f for f in files if f.suffix == ".tmp"]
    runs = {r["name"] for rs in small(root)._m["runs"].values() for r in rs}
    assert {f.name for f in files if f.is_file()} == runs  # no orphans


def test_bulk_import_chunked_not_whole_file_and_complete(tmp_path, monkeypatch):
    ds = digests(4000, 9)
    flat = tmp_path / "f.bin"
    flat.write_bytes(b"".join(ds))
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

    monkeypatch.setattr("builtins.open", lambda p, mode="r", *a, **k: Spy(real_open(p, mode, *a, **k))
                        if str(p) == str(flat) else real_open(p, mode, *a, **k))
    with small(tmp_path / "ix") as ix:
        r = ix.bulk_import_flat(flat, chunk_digests=500)
        assert r == {"read": 4000, "added": 4000, "skipped": 0}
        assert ix.bulk_import_flat(flat, chunk_digests=500) == {"read": 0, "added": 0, "skipped": 0}
    assert sizes and all(0 < s <= 500 * DIGEST_LEN for s in sizes)
    with pytest.raises(DedupIndexError, match="multiple"):
        (tmp_path / "odd.bin").write_bytes(b"x" * 21)
        with small(tmp_path / "ix3") as ix:
            ix.bulk_import_flat(tmp_path / "odd.bin")


def test_bulk_import_does_not_drop_digests_only_in_buffer(tmp_path):
    ds = digests(600, 23)
    flat = tmp_path / "f.bin"
    flat.write_bytes(b"".join(ds))
    root = tmp_path / "ix"
    ix = small(root)
    assert not ix.check_and_add(ds[0])  # buffered only, never flushed
    ix.bulk_import_flat(flat, chunk_digests=100)
    ix.close()  # crash: buffer lost
    ix2 = small(root)
    assert ix2.contains(ds[0]) and ix2.committed_count == 600
    # and a buffered digest that the import also committed does not become a duplicate run entry
    ix2.check_and_add(b"\x01" * 20)
    flat2 = tmp_path / "g.bin"
    flat2.write_bytes(b"\x01" * 20)
    ix2.bulk_import_flat(flat2)
    ix2.flush()
    assert ix2.committed_count == 601
    ix2.compact()
    assert ix2.committed_count == 601 and len(set(ix2.iter_committed())) == 601
    ix2.close()


def test_failed_flush_keeps_buffer_and_state(tmp_path, monkeypatch):
    ds = digests(400, 24)
    with small(tmp_path / "ix") as ix:
        for d in ds:
            ix.check_and_add(d)
        fail_nth_commit(monkeypatch, ix, 1)
        with pytest.raises(Boom):
            ix.flush({"p": 1})
        assert ix.buffered == 400 and ix.committed_count == 0 and ix.committed_meta is None
        monkeypatch.undo()
        assert ix.flush({"p": 1}) == 400
        assert ix.committed_count == 400 and all(ix.contains(d) for d in ds)


def test_crash_mid_compaction_keeps_old_runs(tmp_path, monkeypatch):
    root = tmp_path / "ix"
    ds = digests(1500, 25)
    ix = small(root, max_runs=50)
    for i in range(0, 1500, 300):
        for d in ds[i:i + 300]:
            ix.check_and_add(d)
        ix.flush()
    before = ix.committed_count
    fail_nth_commit(monkeypatch, ix, 1)
    with pytest.raises(Boom):
        ix.compact()  # the merged file was written, the manifest swap failed
    assert ix.committed_count == before and all(ix.contains(d) for d in ds)
    ix.close()
    ix2 = small(root)
    assert ix2.committed_count == 1500 and all(ix2.contains(d) for d in ds)
    assert sum(ix2.run_counts()) > 16  # old runs intact
    ix2.compact()
    assert all(ix2.contains(d) for d in ds) and set(ix2.iter_committed()) == set(ds)
    names = {r["name"] for rs in ix2._m["runs"].values() for r in rs}
    assert {f.name for f in (root / "shards").rglob("*") if f.is_file()} == names
    ix2.close()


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
                         merge_ram_bytes=2 * 1024 * 1024, min_free_bytes=0)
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


def lsh(tmp_path, name="web", **kw):
    kw.setdefault("fsync", False)
    kw.setdefault("min_free_bytes", 0)
    return PartitionedLSH(tmp_path, name, **kw)


def rand_sigs(n, seed):
    return np.random.default_rng(seed).integers(0, 2 ** 32, size=(n, 128), dtype=np.uint32)


def test_band_keys_equal_v4_band_hashes():
    for sig in rand_sigs(20, 1):
        v4 = band_hashes(sig)[0]
        expect = ((v4 >> np.uint64(4)) << np.uint64(4)) | np.arange(16, dtype=np.uint64)
        assert np.array_equal(band_keys(sig), expect)


def test_lsh_near_found_unrelated_not_partitions_isolated_and_restart(tmp_path):
    base = [text(i) for i in range(30)]
    with lsh(tmp_path, "web") as w, lsh(tmp_path, "code") as other:
        for i, t in enumerate(base):
            assert w.query_and_add(HASHER.signature(t), i) == []  # unrelated texts: no candidates
        other.add(HASHER.signature(base[0]), 0)
        other.commit()
        w.commit(meta="pos=30")
        dup = near(base[5], 1)
        assert w.query_and_add(HASHER.signature(dup), 30)[:1] == [5]
        assert w.query(HASHER.signature(text(999))) == []
        assert [d for d, _ in other.query(HASHER.signature(near(base[5], 2)))] == []  # partition isolation
        assert [d for d, _ in other.query(HASHER.signature(near(base[0], 3)))] == [0]
        w.commit(meta="pos=31")
    with lsh(tmp_path, "web") as again:
        assert again.committed_meta == "pos=31" and again.stats()["documents"] == 31
        assert again.query(HASHER.signature(near(base[7], 4)))[0][0] == 7
        assert [d for d, _ in again.query(HASHER.signature(dup))][:2] == [5, 30] or \
            {5, 30} <= {d for d, _ in again.query(HASHER.signature(dup))}


def test_lsh_across_commits_and_compaction(tmp_path):
    base = [text(500 + i) for i in range(40)]
    sigs = [HASHER.signature(t) for t in base]
    with lsh(tmp_path, "p", max_runs=3, max_buffer_docs=5, merge_ram_bytes=64 * 1024) as p:
        for i, sg in enumerate(sigs):
            assert p.query_and_add(sg, i) == []
            if p.needs_commit:
                p.commit()
        p.commit()
        assert p.stats()["runs"] <= 3
        p.compact()
        assert p.stats()["runs"] == 1 and p.stats()["documents"] == 40
        for i in (0, 11, 39):
            assert p.query(HASHER.signature(near(base[i], i)))[0][0] == i


def test_lsh_crash_loses_uncommitted_only(tmp_path):
    base = [text(100 + i) for i in range(6)]
    p = lsh(tmp_path, "p")
    for i in range(3):
        p.add(HASHER.signature(base[i]), i)
    p.commit(meta="3")
    for i in range(3, 6):
        p.add(HASHER.signature(base[i]), i)
    p.close()  # crash: uncommitted buffer dropped
    with lsh(tmp_path, "p") as r:
        assert r.committed_meta == "3" and r.stats()["documents"] == 3
        assert r.query(HASHER.signature(base[4])) == []
        assert [d for d, _ in r.query(HASHER.signature(base[1]))] == [1]
        r.add(HASHER.signature(base[1]), 1)  # re-feed of a committed id: reported once, merged away by compaction
        r.commit()
        assert [d for d, _ in r.query(HASHER.signature(base[1]))] == [1]
        r.compact()
        assert r.stats()["documents"] == 3


def test_lsh_crash_mid_compaction_and_orphans(tmp_path, monkeypatch):
    sigs = rand_sigs(60, 3)
    p = lsh(tmp_path, "p", max_runs=100)
    for b in range(0, 60, 10):
        for i in range(b, b + 10):
            p.add(sigs[i], i)
        p.commit(meta=str(b))
    real = p._commit_manifest
    monkeypatch.setattr(p, "_commit_manifest", lambda new: (_ for _ in ()).throw(Boom("x")))
    with pytest.raises(Boom):
        p.compact()
    assert p.stats()["documents"] == 60 and p.query(sigs[7])[0][0] == 7
    monkeypatch.undo()
    p.close()
    (tmp_path / "p" / "runs" / "lsh_0000ffff.k").write_bytes(b"junk")
    with lsh(tmp_path, "p") as q:
        assert q.stats()["documents"] == 60 and q.committed_meta == "50"
        assert not (tmp_path / "p" / "runs" / "lsh_0000ffff.k").exists()
        q.compact()
        names = {f.stem for f in (tmp_path / "p" / "runs").iterdir()}
        assert names == {r["name"] for r in q._m["runs"]} and len(names) == 1
        assert q.query(sigs[33])[0][0] == 33


def test_lsh_second_writer_refused_and_read_only(tmp_path):
    sigs = rand_sigs(5, 4)
    p = lsh(tmp_path, "p")
    for i in range(5):
        p.add(sigs[i], i)
    p.commit()
    with pytest.raises(DedupIndexError, match="another writer"):
        lsh(tmp_path, "p")
    ro = PartitionedLSH(tmp_path, "p", read_only=True)
    assert ro.query(sigs[2])[0][0] == 2
    with pytest.raises(DedupIndexError, match="read_only"):
        ro.add(sigs[0], 9)
    with pytest.raises(DedupIndexError, match="read_only"):
        ro.query_and_add(sigs[0], 9)
    with pytest.raises(DedupIndexError, match="read_only"):
        ro.commit()
    with pytest.raises(DedupIndexError, match="read_only"):
        ro.compact()
    assert ro.stats()["documents"] == 5  # the refused query_and_add buffered nothing
    ro.close()
    p.close()


def test_lsh_ranks_by_band_hits_so_hot_buckets_do_not_starve(tmp_path):
    rng = np.random.default_rng(9)
    target = rng.integers(0, 2 ** 32, size=128, dtype=np.uint32)
    with lsh(tmp_path, "p", max_verify=5) as p:
        p.add(target.copy(), 0)  # shares all 16 bands
        for i in range(1, 60):   # decoys share only band 0 (rows 0..7), the first band
            d = rng.integers(0, 2 ** 32, size=128, dtype=np.uint32)
            d[:8] = target[:8]
            p.add(d, i)
        assert [d for d, _ in p.query(target)] == [0]


def test_lsh_add_if_kept_does_not_grow_buckets_with_duplicates(tmp_path):
    sig = rand_sigs(1, 5)[0]
    with lsh(tmp_path, "p") as p:
        assert p.query_and_add(sig, 0, add_if_kept=True) == []
        for i in range(1, 6):
            assert p.query_and_add(sig, i, add_if_kept=True) == [0]
        assert p.stats()["documents"] == 1
        assert p.query_and_add(sig, 9) == [0]  # default: always add
        assert p.stats()["documents"] == 2


def test_lsh_validation_and_threshold(tmp_path):
    for bad in ("../x", "a/b", "", "a\\b", "..", "Upper", "con", "NUL", "com1", "lpt9", "x.", "a.b", "-x"):
        with pytest.raises(ValueError):
            PartitionedLSH(tmp_path, bad)
    with lsh(tmp_path, "t", threshold=0.99) as p:
        t = text(1)
        p.add(HASHER.signature(t), 0)
        assert p.query(HASHER.signature(near(t, 1))) == []  # below 0.99
        assert [d for d, _ in p.query(HASHER.signature(t))] == [0]
        with pytest.raises(ValueError):
            p.add(np.zeros(5, dtype=np.uint32), 1)
        with pytest.raises(ValueError):
            p.add(HASHER.signature(t), 2 ** 32)


def test_lsh_cost(tmp_path):
    n = 4000
    sigs = rand_sigs(n, 5)
    tracemalloc.start()
    t0 = time.perf_counter()
    with lsh(tmp_path, "cost", max_buffer_docs=1000, max_runs=4) as p:
        for i in range(n):
            p.query_and_add(sigs[i], i)
            if p.needs_commit:
                p.commit()
        p.commit()
        p.compact()
        secs = time.perf_counter() - t0
        assert p.stats()["documents"] == n and p.query(sigs[1234])[0][0] == 1234
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    disk = sum(f.stat().st_size for f in (tmp_path / "cost").rglob("*") if f.is_file())
    print(f"\nLSH: {n} docs, python peak {peak / 2**20:.1f} MiB, disk {disk / n:.0f} B/doc "
          f"({disk / n * 1e6 / 2**30:.2f} GiB per million), {n / secs:.0f} docs/s (no fsync, incl. commits)")
    assert peak < 32 * 2 ** 20
    assert disk / n < 760


# ----------------------------------------------------------------------------- compaction write amplification
AMP_C = 1.0  # stated constant: entries rewritten by merges <= AMP_C * N * log2(N / batch)


def amp_sim(n_flushes: int, max_runs: int) -> tuple[int, int]:
    """Equal-size flushes through ``pick_merge_victims`` alone -> (entries rewritten, final run count)."""
    runs, rewritten, name = [], 0, 0
    for _ in range(n_flushes):
        runs.append({"name": name, "count": 1})
        name += 1
        if len(runs) > max_runs:
            victims = dix.pick_merge_victims(runs, max_runs)
            assert len(victims) >= 2 and len(runs) - len(victims) + 1 <= max_runs
            gone = {r["name"] for r in victims}
            merged = sum(r["count"] for r in victims)
            runs = [r for r in runs if r["name"] not in gone] + [{"name": name, "count": merged}]
            name += 1
            rewritten += merged
    return rewritten, len(runs)


def test_pick_merge_victims_write_amplification_is_near_logarithmic():
    for max_runs in (8, 16):
        for n in (200, 600, 1500, 5000):
            rewritten, runs = amp_sim(n, max_runs)
            assert runs <= max_runs
            assert rewritten <= AMP_C * n * math.log2(n), (max_runs, n, rewritten / n)


def amplification_table() -> dict[int, dict[int, float]]:
    """``dix.AMPLIFICATION`` parsed: max_runs -> {n flushes: rewrites per entry}."""
    table: dict[int, dict[int, float]] = {}
    for m in re.finditer(r"^\s*max_runs (\d+):\s+n = (.*?)(?:\(|$)", dix.AMPLIFICATION, re.M):
        table[int(m.group(1))] = {int(n): float(v) for n, v in re.findall(r"(\d+): ([\d.]+)", m.group(2))}
    return table


def test_write_amplification_matches_the_documented_table_within_ten_percent():
    """Pins ``pick_merge_victims`` to the figures it documents: the extension factor (2 * acc) changed either way
    (4 * acc or 1 * acc) moves several entries by far more than 10 %."""
    table = amplification_table()
    assert sorted(table) == [4, 8, 16] and all(sorted(row) == [150, 500, 1500, 5000, 10000] for row in table.values())
    for max_runs, row in table.items():
        for n, documented in row.items():
            rewritten, runs = amp_sim(n, max_runs)
            assert runs <= max_runs
            assert abs(rewritten / n - documented) <= 0.1 * documented, (max_runs, n, rewritten / n, documented)


def count_rewrites(monkeypatch, index) -> list[int]:
    """Spy on ``index._merge``: adds up the entries of every merged run (each one is rewritten once)."""
    total, real = [0], index._merge

    def merge(*args):
        total[0] += sum(r["count"] for r in args[-1])
        return real(*args)

    monkeypatch.setattr(index, "_merge", merge)
    return total


def test_compaction_write_amplification_exact_many_tiny_flushes(tmp_path, monkeypatch):
    n, batch = 600, 4
    ds = digests(n * batch, 31)
    with small(tmp_path / "ix", n_shards=1, max_runs=8) as ix:
        rewritten = count_rewrites(monkeypatch, ix)
        for i in range(n):
            for d in ds[i * batch:(i + 1) * batch]:
                assert not ix.check_and_add(d)
            ix.flush()
            assert ix.run_counts()[0] <= 8
        total = n * batch
        assert ix.committed_count == total and all(ix.contains(d) for d in ds[::37])
        assert rewritten[0] <= AMP_C * total * math.log2(total / batch), rewritten[0] / total


def test_compaction_write_amplification_lsh_many_tiny_commits(tmp_path, monkeypatch):
    n = 600
    sigs = rand_sigs(n, 32)
    with lsh(tmp_path, "amp", max_runs=8) as p:
        rewritten = count_rewrites(monkeypatch, p)
        for i in range(n):
            p.add(sigs[i], i)
            p.commit()
            assert p.stats()["runs"] <= 8
        entries = n * 16
        assert p.stats()["documents"] == n and p.query(sigs[123])[0][0] == 123
        assert rewritten[0] <= AMP_C * entries * math.log2(n), rewritten[0] / entries


# ----------------------------------------------------------------------------- readers next to a writer
windows_only = pytest.mark.skipif(sys.platform != "win32", reason="only Windows refuses to delete a mapped file")


def run_files(root: Path) -> set[str]:
    return {f.name for f in (root / "shards").rglob("*") if f.is_file()}


def manifest_runs(ix: ExactDedupIndex) -> set[str]:
    return {r["name"] for rs in ix._m["runs"].values() for r in rs}


def test_reader_snapshot_survives_writer_merges_and_compaction(tmp_path):
    root = tmp_path / "ix"
    old, newer = digests(600, 40), digests(600, 41)
    with small(root, n_shards=2, max_runs=2) as w:
        for i in range(0, 600, 200):
            for d in old[i:i + 200]:
                w.check_and_add(d)
            w.flush({"p": i})
        ro = small(root, n_shards=2, read_only=True)
        try:
            for i in range(0, 600, 200):
                for d in newer[i:i + 200]:
                    w.check_and_add(d)
                assert w.flush({"q": i}) == 200  # merges run here
            w.compact()
            assert w.run_counts() == [1, 1]
            assert all(ro.contains(d) for d in old)        # the reader keeps its snapshot ...
            assert not any(ro.contains(d) for d in newer)  # ... and does not see later commits
            assert ro.committed_meta == {"p": 400}
            assert all(w.contains(d) for d in old + newer)
        finally:
            ro.close()
    sigs = rand_sigs(120, 57)
    with lsh(tmp_path, "qa", max_runs=2) as p:
        for b in range(0, 60, 20):
            for i in range(b, b + 20):
                p.add(sigs[i], i)
            p.commit(meta=str(b))
        with PartitionedLSH(tmp_path, "qa", read_only=True) as ro:  # no query yet: the snapshot is taken at open
            for b in range(60, 120, 20):
                for i in range(b, b + 20):
                    p.add(sigs[i], i)
                p.commit(meta=str(b))
            p.compact()
            assert ro.query(sigs[5])[0][0] == 5 and ro.query(sigs[90]) == [] and ro.committed_meta == "40"


def test_reader_with_a_small_run_cache_still_holds_its_whole_snapshot(tmp_path):
    """The reader's cache must not evict snapshot runs (an evicted run may be gone when it is needed again)."""
    root = tmp_path / "ix"
    ds = digests(3000, 59)
    with small(root, n_shards=1, max_runs=50) as w:
        for i in range(0, 3000, 100):  # 30 runs in one shard
            for d in ds[i:i + 100]:
                w.check_and_add(d)
            w.flush()
        with small(root, n_shards=1, max_runs=2, read_only=True) as ro:  # its own cache would hold 1 * 3 + 16 runs
            assert len(ro._open) == 30
            w.compact()
            assert all(ro.contains(d) for d in ds)


def test_read_only_open_retries_when_a_run_vanished(tmp_path, monkeypatch):
    root = tmp_path / "ix"
    ds = digests(300, 47)
    with small(root, n_shards=1) as w:
        for d in ds:
            w.check_and_add(d)
        w.flush()
    real = dix.read_manifest
    stale = real(root / "manifest.json")
    stale["runs"]["0"] = [{"name": "run_0000abcd.bin", "count": 300}]  # merged away by a writer meanwhile
    calls = []

    def read(path):
        calls.append(path)
        return stale if len(calls) == 1 else real(path)

    monkeypatch.setattr(dix, "read_manifest", read)
    with small(root, n_shards=1, read_only=True) as ro:
        assert len(calls) == 2 and all(ro.contains(d) for d in ds)


@windows_only
def test_windows_reader_mapping_runs_does_not_break_writer(tmp_path):
    root = tmp_path / "ix"
    old, newer = digests(600, 40), digests(600, 41)
    w = small(root, n_shards=2, max_runs=2)
    for i in range(0, 600, 200):
        for d in old[i:i + 200]:
            w.check_and_add(d)
        w.flush({"p": i})
    ro = small(root, n_shards=2, read_only=True)  # maps every run of this manifest version
    assert all(ro.contains(d) for d in old)       # (and reads them, which maps them in any design)
    for i in range(0, 600, 200):
        for d in newer[i:i + 200]:
            w.check_and_add(d)
        assert w.flush({"q": i}) == 200  # merge after the commit point: superseded runs are mapped by the reader
    w.compact()
    assert w.run_counts() == [1, 1] and w.committed_meta == {"q": 400}
    assert w._pending_delete and all(p.exists() for p in w._pending_delete)  # left for later, not raised
    assert all(ro.contains(d) for d in old) and not any(ro.contains(d) for d in newer)
    w.close()
    w2 = small(root, n_shards=2, max_runs=2)  # orphan sweep meets files the reader still maps: tolerated
    assert w2._pending_delete
    for d in digests(50, 42):
        w2.check_and_add(d)
    w2.flush()
    w2.close()
    assert all(ro.contains(d) for d in old)
    ro.close()
    w3 = small(root, n_shards=2, max_runs=2)  # the reader is gone: the next writer open cleans the leftovers
    assert not w3._pending_delete and run_files(root) == manifest_runs(w3)
    assert all(w3.contains(d) for d in old + newer) and len(w3) == 1250
    w3.close()


@windows_only
def test_windows_lsh_reader_mapping_runs_does_not_break_writer(tmp_path):
    sigs = rand_sigs(140, 43)
    w = lsh(tmp_path, "code", max_runs=2)
    for b in range(0, 60, 20):
        for i in range(b, b + 20):
            w.add(sigs[i], i)
        w.commit(meta=str(b))
    ro = PartitionedLSH(tmp_path, "code", read_only=True)
    assert ro.query(sigs[7])[0][0] == 7
    for b in range(60, 120, 20):
        for i in range(b, b + 20):
            w.add(sigs[i], i)
        assert w.commit(meta=str(b)) == 20
    w.compact()
    assert w.stats()["runs"] == 1 and w.committed_meta == "100"
    assert w._pending_delete and all(p.exists() for p in w._pending_delete)
    assert ro.query(sigs[7])[0][0] == 7 and ro.query(sigs[59])[0][0] == 59 and ro.query(sigs[100]) == []
    w.close()
    w2 = lsh(tmp_path, "code", max_runs=2)
    assert w2._pending_delete
    for i in range(120, 140):
        w2.add(sigs[i], i)
    w2.commit()
    w2.close()
    assert ro.query(sigs[33])[0][0] == 33
    ro.close()
    with lsh(tmp_path, "code", max_runs=2) as w3:
        assert not w3._pending_delete
        assert {f.stem for f in (tmp_path / "code" / "runs").iterdir()} == {r["name"] for r in w3._m["runs"]}
        assert w3.stats()["documents"] == 140 and w3.query(sigs[130])[0][0] == 130


def test_undeletable_superseded_runs_never_fail_a_commit(tmp_path, monkeypatch):
    """Cross-platform version of the Windows case: unlink of run files raises PermissionError."""
    real_unlink = Path.unlink

    def unlink(self, *a, **k):
        if self.name.startswith(("run_", "lsh_")):
            raise PermissionError(errno.EACCES, "held by a reader (simulated)", str(self))
        return real_unlink(self, *a, **k)

    root = tmp_path / "ix"
    ds = digests(900, 48)
    sigs = rand_sigs(90, 49)
    monkeypatch.setattr(Path, "unlink", unlink)
    w = small(root, n_shards=1, max_runs=2)
    p = lsh(tmp_path, "p", max_runs=2)
    for i in range(0, 900, 100):
        for d in ds[i:i + 100]:
            w.check_and_add(d)
        assert w.flush({"p": i}) == 100
        for j in range(i // 10, i // 10 + 10):
            p.add(sigs[j], j)
        assert p.commit(meta=str(i)) == 10
    w.compact()
    p.compact()
    assert w._pending_delete and p._pending_delete
    w.close()
    p.close()
    w = small(root, n_shards=1, max_runs=2)  # orphan sweep cannot delete either
    p = lsh(tmp_path, "p", max_runs=2)
    assert w._pending_delete and p._pending_delete and w.committed_count == 900 and p.committed_meta == "800"
    monkeypatch.undo()
    w.check_and_add(b"\x05" * 20)
    w.flush()                              # the next commit retries the deferred deletions
    assert not w._pending_delete and run_files(root) == manifest_runs(w)
    w.close()
    p.close()  # close retries them too
    with small(root, n_shards=1, max_runs=2) as w, lsh(tmp_path, "p", max_runs=2) as p:
        assert run_files(root) == manifest_runs(w) and all(w.contains(d) for d in ds)
        assert {f.stem for f in (tmp_path / "p" / "runs").iterdir()} == {r["name"] for r in p._m["runs"]}
        assert p.query(sigs[42])[0][0] == 42


# ----------------------------------------------------------------------------- commit failures inside the commit
def fail_manifest_replace(monkeypatch):
    """Make ``os.replace`` onto any manifest.json fail (EIO: not the retried Windows sharing violation)."""
    real = os.replace

    def replace(src, dst):
        if Path(dst).name == "manifest.json":
            raise OSError(errno.EIO, "injected manifest replace failure")
        return real(src, dst)

    monkeypatch.setattr(os, "replace", replace)


def test_failed_manifest_replace_inside_commit_keeps_exact_state(tmp_path, monkeypatch):
    root = tmp_path / "ix"
    ds = digests(300, 45)
    with small(root, n_shards=4, max_runs=50) as ix:
        for b in (0, 50):  # two runs per shard, so compact() has something to merge
            for d in ds[b:b + 50]:
                ix.check_and_add(d)
            ix.flush({"p": b + 50})
        assert min(ix.run_counts()) == 2
        for d in ds[100:]:
            ix.check_and_add(d)
        runs_before = ix.run_counts()
        fail_manifest_replace(monkeypatch)
        with pytest.raises(OSError, match="injected"):
            ix.flush({"p": 300})
        assert ix.committed_count == 100 and ix.committed_meta == {"p": 100} and ix.buffered == 200
        assert ix.run_counts() == runs_before
        with pytest.raises(OSError, match="injected"):
            ix.compact()  # merged file written, manifest swap fails
        assert ix.committed_count == 100 and ix.run_counts() == runs_before
        assert all(ix.contains(d) for d in ds)
        monkeypatch.undo()
        assert ix.flush({"p": 300}) == 200
    with small(root, n_shards=4) as again:
        assert again.committed_count == 300 and again.committed_meta == {"p": 300}
        assert run_files(root) == manifest_runs(again)


def test_lsh_failed_commit_keeps_buffer_signatures_and_meta(tmp_path, monkeypatch):
    sigs = rand_sigs(20, 44)
    p = lsh(tmp_path, "p")
    for i in range(10):
        p.add(sigs[i], i)
    p.commit(meta="10")
    for i in range(10, 20):
        p.add(sigs[i], i)
    fail_manifest_replace(monkeypatch)
    with pytest.raises(OSError, match="injected"):
        p.commit(meta="20")
    assert p.committed_meta == "10" and p.stats()["runs"] == 1 and p.stats()["documents"] == 20
    assert p.query(sigs[15])[0][0] == 15                # buffered entries kept
    assert np.array_equal(p.signature(15), sigs[15])    # buffered signature kept
    monkeypatch.undo()
    assert p.commit(meta="20") == 10                    # retry works
    p.close()
    with lsh(tmp_path, "p") as q:
        assert q.committed_meta == "20" and q.stats()["documents"] == 20
        assert q.query(sigs[15])[0][0] == 15 and q.query(sigs[3])[0][0] == 3


class FailingWrites:
    """Wraps the signature file: every ``write`` fails as a full disk would."""

    def __init__(self, fh):
        self.fh = fh

    def write(self, data):
        raise OSError(errno.ENOSPC, "injected signature write failure")

    def __getattr__(self, name):
        return getattr(self.fh, name)


def test_lsh_signatures_are_written_before_any_manifest(tmp_path, monkeypatch):
    sigs = rand_sigs(30, 50)
    p = lsh(tmp_path, "p")
    for i in range(10):
        p.add(sigs[i], i)
    p.commit(meta="10")
    for i in range(10, 20):
        p.add(sigs[i], i)
    real_sigs = p._sigs
    p._sigs = FailingWrites(real_sigs)
    with pytest.raises(OSError, match="injected"):
        p.commit(meta="20")
    assert p.committed_meta == "10"  # no manifest (not even a meta-only one) was written before the signatures
    p._sigs = real_sigs
    p.close()  # crash after the failed commit
    with lsh(tmp_path, "p") as q:
        assert q.committed_meta == "10" and q.stats()["documents"] == 10
        events = []
        real_replace, sig_write = os.replace, q._sigs.write

        class Logged:
            def write(self, data):
                events.append("sig")
                return sig_write(data)

            def __getattr__(self, name):
                return getattr(real_sigs_q, name)

        real_sigs_q = q._sigs
        q._sigs = Logged()
        monkeypatch.setattr(os, "replace", lambda s, d: (events.append(Path(d).name), real_replace(s, d))[1])
        for i in range(20, 30):
            q.add(sigs[i], i)
        q.commit(meta="30")
        q._sigs = real_sigs_q
        assert events.count("sig") == 10
        assert events.index("manifest.json") > max(i for i, e in enumerate(events) if e == "sig")


def test_bulk_import_resume_key_uses_the_resolved_path(tmp_path, monkeypatch):
    ds = digests(3000, 46)
    (tmp_path / "sub").mkdir()
    flat = tmp_path / "f.bin"
    flat.write_bytes(b"".join(ds))
    alias = tmp_path / "sub" / ".." / "f.bin"  # same file, different spelling
    with small(tmp_path / "ix") as ix:
        fail_nth_commit(monkeypatch, ix, 2)
        with pytest.raises(Boom):
            ix.bulk_import_flat(alias, chunk_digests=1000)
        monkeypatch.undo()
        assert ix.committed_count == 1000
        assert ix.bulk_import_flat(flat, chunk_digests=1000)["read"] == 2000  # resumed, not restarted
        assert ix.committed_count == 3000


# ----------------------------------------------------------------------------- free-disk floor and id range
def fake_free(monkeypatch, free: int):
    real = shutil.disk_usage
    monkeypatch.setattr(shutil, "disk_usage", lambda path: real(path)._replace(free=free))


def test_free_disk_floor_refuses_flush_merge_and_compact(tmp_path, monkeypatch):
    floor = 1 << 20
    root = tmp_path / "ix"
    assert ExactDedupIndex.__init__.__kwdefaults__["min_free_bytes"] == 20 * 2 ** 30
    ds = digests(60, 51)
    with small(root, n_shards=1, max_runs=2, min_free_bytes=floor) as ix:
        for d in ds[:10]:
            ix.check_and_add(d)
        fake_free(monkeypatch, floor + 100)  # a 10-digest flush needs 200 bytes
        with pytest.raises(DiskFloorError, match="flush refused"):
            ix.flush({"p": 10})
        assert ix.buffered == 10 and ix.committed_count == 0 and ix.committed_meta is None
        assert run_files(root) == set()
        fake_free(monkeypatch, 1 << 40)
        for b in (0, 10):
            for d in ds[b:b + 10]:
                ix.check_and_add(d)
            ix.flush({"p": b + 10})
        assert ix.run_counts() == [2]
        for d in ds[20:30]:
            ix.check_and_add(d)
        fake_free(monkeypatch, floor + 300)  # the flush fits (200 bytes), the merge it triggers (600) does not
        with pytest.warns(RuntimeWarning, match="deferred"):
            assert ix.flush({"p": 30}) == 10  # committed; compaction deferred, nothing raised
        assert ix.committed_meta == {"p": 30} and ix.run_counts() == [3]
        assert isinstance(ix.deferred_compaction_error, DiskFloorError)
        for d in ds[30:40]:
            ix.check_and_add(d)
        with pytest.raises(DiskFloorError, match="merge"):
            ix.flush({"p": 40})  # the deferred compaction is retried first and refused: nothing committed
        assert ix.buffered == 10 and ix.committed_meta == {"p": 30} and ix.run_counts() == [3]
        with pytest.raises(DiskFloorError, match="merge"):
            ix.compact()
        fake_free(monkeypatch, 1 << 40)
        assert ix.flush({"p": 40}) == 10
        assert ix.deferred_compaction_error is None and ix.run_counts()[0] <= 2
        assert all(ix.contains(d) for d in ds[:40])
        fake_free(monkeypatch, floor + 100)
        flat = tmp_path / "f.bin"
        flat.write_bytes(b"".join(ds[40:]))
        with pytest.raises(DiskFloorError, match="bulk import"):
            ix.bulk_import_flat(flat)
        assert ix.committed_count == 40


def test_lsh_free_disk_floor_counts_signature_growth(tmp_path, monkeypatch):
    floor = 1 << 20
    sig = rand_sigs(1, 52)[0]
    assert PartitionedLSH.__init__.__kwdefaults__["min_free_bytes"] == 20 * 2 ** 30
    with lsh(tmp_path, "p", min_free_bytes=floor) as p:
        p.add(sig, 3000)  # the signature file grows to 3001 * 512 bytes (~1.5 MiB)
        fake_free(monkeypatch, floor + (1 << 20))
        with pytest.raises(DiskFloorError, match="LSH commit refused"):
            p.commit(meta="x")
        assert (tmp_path / "p" / "sigs.u32").stat().st_size == 0 and p.committed_meta is None
        assert p.query(sig)[0][0] == 3000
        fake_free(monkeypatch, floor + (8 << 20))
        assert p.commit(meta="x") == 1
        assert (tmp_path / "p" / "sigs.u32").stat().st_size == 3001 * 512
        p.add(rand_sigs(1, 53)[0], 1)
        fake_free(monkeypatch, floor + 100)
        with pytest.raises(DiskFloorError, match="LSH commit refused"):
            p.commit()
        with pytest.raises(DiskFloorError, match="LSH merge"):
            p.compact()
    sigs = rand_sigs(22, 58)
    with lsh(tmp_path, "m", min_free_bytes=floor, max_runs=2) as p:
        fake_free(monkeypatch, 1 << 40)
        for b in (0, 10):  # two runs of 160 entries
            for i in range(b, b + 10):
                p.add(sigs[i], i)
            p.commit(meta=str(b))
        p.add(sigs[20], 20)
        fake_free(monkeypatch, floor + 2048)  # this commit (192 B + 512 B of signature) fits, its merge (4 KB) not
        with pytest.warns(RuntimeWarning, match="deferred"):
            assert p.commit(meta="20") == 1
        assert p.committed_meta == "20" and p.stats()["runs"] == 3
        assert isinstance(p.deferred_compaction_error, DiskFloorError)
        p.add(sigs[21], 21)
        with pytest.raises(DiskFloorError, match="LSH merge"):
            p.commit(meta="21")  # deferred compaction retried first and refused: nothing committed
        assert p.committed_meta == "20" and p.query(sigs[21])[0][0] == 21
        fake_free(monkeypatch, 1 << 40)
        assert p.commit(meta="21") == 1
        assert p.deferred_compaction_error is None and p.stats()["runs"] <= 2
        assert all(p.query(sigs[i])[0][0] == i for i in range(22))


def test_lsh_doc_id_range_is_bounded(tmp_path):
    sig = rand_sigs(1, 54)[0]
    assert PartitionedLSH.__init__.__kwdefaults__["max_doc_id"] == 2 ** 28
    with lsh(tmp_path, "d") as p:
        with pytest.raises(ValueError, match="max_doc_id"):
            p.add(sig, 2 ** 28)  # would place a signature 128 GiB into the file
    with lsh(tmp_path, "e", max_doc_id=1000) as p:
        p.add(sig, 999)
        with pytest.raises(ValueError, match="max_doc_id"):
            p.add(sig, 1000)
        with pytest.raises(ValueError, match="max_doc_id"):
            p.query_and_add(sig, 1000)
        with pytest.raises(ValueError):
            p.add(sig, -1)
        assert p.commit() == 1 and (tmp_path / "e" / "sigs.u32").stat().st_size == 1000 * 512
    for bad in (0, 2 ** 32 + 1):
        with pytest.raises(ValueError, match="max_doc_id"):
            lsh(tmp_path, "f", max_doc_id=bad)


# ----------------------------------------------------------------------------- LSH ranking and truncation
def one_band_match(q: np.ndarray, rng) -> np.ndarray:
    """Equal to ``q`` in band 0 and in all but 2 rows of every other band: J = 98/128 >= 0.75, one shared key."""
    s = q.copy()
    for band in range(1, 16):
        s[band * 8:band * 8 + 2] = rng.integers(0, 2 ** 32, size=2, dtype=np.uint32)
    return s


def test_lsh_truncated_bucket_keeps_the_newest_members(tmp_path):
    rng = np.random.default_rng(55)
    q = rng.integers(0, 2 ** 32, size=128, dtype=np.uint32)
    with lsh(tmp_path, "p", max_per_band=4) as p:
        for i in range(10):
            p.add(one_band_match(q, rng), i)
        assert [d for d, _ in p.query(q)] == [6, 7, 8, 9]  # buffer: newest by insertion
        p.commit()
        assert [d for d, _ in p.query(q)] == [6, 7, 8, 9]  # committed run: newest = highest ids
        assert p.stats()["truncated_lookups"] == 2


def test_lsh_band_hits_counted_once_per_band(tmp_path):
    rng = np.random.default_rng(56)
    q = rng.integers(0, 2 ** 32, size=128, dtype=np.uint32)
    decoy = rng.integers(0, 2 ** 32, size=128, dtype=np.uint32)
    decoy[:8] = q[:8]  # shares band 0 only, J ~ 0.06
    match = one_band_match(q, rng)
    match[8:16] = q[8:16]  # shares bands 0 and 1, J = 100/128
    with lsh(tmp_path, "p", max_verify=1, max_runs=10) as p:
        p.add(match, 2)
        for _ in range(3):  # the decoy re-added in three commits sits in band 0's bucket of three runs
            p.add(decoy, 1)
            p.commit()
        p.add(decoy, 1)    # ... and in the buffer
        assert [d for d, _ in p.query(q)] == [2]  # 2 bands beat 1 band, however often it is stored


def test_make_dirs_fsyncs_parents_of_new_directories(tmp_path, monkeypatch):
    synced = []
    monkeypatch.setattr(dix, "fsync_dir", lambda d: synced.append(Path(d)))
    dix.make_dirs(tmp_path / "a" / "b" / "c", True)
    assert (tmp_path / "a" / "b" / "c").is_dir()
    assert synced == [tmp_path, tmp_path / "a", tmp_path / "a" / "b"]
    synced.clear()
    dix.make_dirs(tmp_path / "a" / "b" / "c", True)
    dix.make_dirs(tmp_path / "x", False)
    assert synced == []
    monkeypatch.setattr(mlsh, "fsync_dir", lambda d: synced.append(Path(d)))
    with ExactDedupIndex(tmp_path / "ix", n_shards=1, min_free_bytes=0) as ix:  # fsync on
        ix.check_and_add(b"\x01" * 20)
        ix.flush()
    assert tmp_path in synced and tmp_path / "ix" / "shards" in synced  # parents of root/ and shards/000/
    synced.clear()
    with PartitionedLSH(tmp_path / "l", "p", min_free_bytes=0):
        pass
    assert tmp_path in synced and tmp_path / "l" in synced and tmp_path / "l" / "p" in synced


def windows_sharing_retries(monkeypatch, seconds: float = 0.2) -> None:
    """Switch on the Windows sharing-violation retry on any OS, with a short deadline to keep the tests fast."""
    monkeypatch.setattr(dix, "_RETRY_SHARING", True)
    monkeypatch.setattr(dix, "_WIN_RETRY_S", seconds)


def test_manifest_replace_waits_out_a_transient_sharing_violation(tmp_path, monkeypatch):
    real, fails = os.replace, [3]

    def replace(src, dst):
        if Path(dst).name == "manifest.json" and fails[0]:
            fails[0] -= 1
            raise PermissionError(errno.EACCES, "a reader is reading the manifest (simulated WinError 32)")
        return real(src, dst)

    windows_sharing_retries(monkeypatch)
    with small(tmp_path / "ix") as ix:
        monkeypatch.setattr(os, "replace", replace)
        ix.check_and_add(b"\x02" * 20)
        assert ix.flush({"p": 1}) == 1 and fails[0] == 0  # transient: retried, committed
        fails[0] = 10 ** 9  # a holder that never lets go: the flush raises before its commit point
        ix.check_and_add(b"\x03" * 20)
        with pytest.raises(PermissionError, match="still locked by another process"):
            ix.flush({"p": 2})
        assert ix.committed_meta == {"p": 1} and ix.buffered == 1
        monkeypatch.setattr(dix, "_RETRY_SHARING", False)  # POSIX: no retry, the first error propagates as is
        fails[0] = 1
        with pytest.raises(PermissionError, match="simulated"):
            ix.flush({"p": 2})
        assert fails[0] == 0 and ix.committed_meta == {"p": 1}
        assert ix.flush({"p": 2}) == 1


def test_read_manifest_waits_out_a_transient_sharing_violation(tmp_path, monkeypatch):
    mp = tmp_path / "manifest.json"
    mp.write_text('{"a": 1}', encoding="utf-8")
    real, fails = Path.read_text, [3]

    def read_text(self, *a, **k):
        if self.name == "manifest.json" and fails[0]:
            fails[0] -= 1
            raise PermissionError(errno.EACCES, "a writer is replacing the manifest (simulated WinError 32)")
        return real(self, *a, **k)

    windows_sharing_retries(monkeypatch)
    monkeypatch.setattr(Path, "read_text", read_text)
    assert dix.read_manifest(mp) == {"a": 1} and fails[0] == 0  # transient: retried
    fails[0] = 10 ** 9
    with pytest.raises(PermissionError, match="manifest read .* still locked by another process"):
        dix.read_manifest(mp)
    monkeypatch.setattr(dix, "_RETRY_SHARING", False)
    fails[0] = 1
    with pytest.raises(PermissionError, match="simulated"):
        dix.read_manifest(mp)


def flaky_class(base, fails: list[int]):
    """A subclass of a run class whose constructor raises a WinError-32-style PermissionError ``fails[0]`` times."""
    class Flaky(base):
        def __init__(self, *a, **k):
            if fails[0]:
                fails[0] -= 1
                raise PermissionError(errno.EACCES, "the run is being replaced (simulated WinError 32)")
            super().__init__(*a, **k)
    return Flaky


def test_read_only_snapshot_retries_a_run_that_is_locked_for_a_moment(tmp_path, monkeypatch):
    root = tmp_path / "ix"
    ds = digests(200, 71)
    sigs = rand_sigs(10, 72)
    with small(root, n_shards=1) as w, lsh(tmp_path, "p") as p:
        for d in ds:
            w.check_and_add(d)
        w.flush()
        for i in range(10):
            p.add(sigs[i], i)
        p.commit()
    fails = [2]
    monkeypatch.setattr(dix, "_Run", flaky_class(dix._Run, fails))
    monkeypatch.setattr(mlsh, "_LRun", flaky_class(mlsh._LRun, fails))
    with small(root, n_shards=1, read_only=True) as ro:  # transient: the snapshot is retried
        assert fails[0] == 0 and all(ro.contains(d) for d in ds)
    fails[0] = 2
    with PartitionedLSH(tmp_path, "p", read_only=True) as ro:
        assert fails[0] == 0 and ro.query(sigs[4])[0][0] == 4
    fails[0] = 10 ** 9  # persistent: a clear error after the bounded number of attempts
    with pytest.raises(DedupIndexError, match="no consistent snapshot"):
        small(root, n_shards=1, read_only=True)
    with pytest.raises(DedupIndexError, match="no consistent snapshot"):
        PartitionedLSH(tmp_path, "p", read_only=True)


# ----------------------------------------------------------------------------- after the commit point; run names
class DirFsyncFault:
    """Wraps ``module.fsync_dir``: counts calls on ``target`` and raises EIO on the next one while ``armed``."""

    def __init__(self, monkeypatch, module, target: Path):
        self.real, self.target, self.armed, self.calls = module.fsync_dir, target, False, 0
        monkeypatch.setattr(module, "fsync_dir", self)

    def __call__(self, d):
        if Path(d) == self.target:
            self.calls += 1
            if self.armed:
                self.armed = False
                raise OSError(errno.EIO, "injected directory fsync failure after the manifest replace")
        return self.real(d)


class ReplaceSpy:
    """Wraps ``os.replace``: records the final name of every run-file rename and fails manifest replaces (EIO) while
    ``fail_manifest`` is set."""

    def __init__(self, monkeypatch):
        self.real, self.run_names, self.fail_manifest = os.replace, [], False
        monkeypatch.setattr(os, "replace", self)

    def __call__(self, src, dst):
        name = Path(dst).name
        if name == "manifest.json" and self.fail_manifest:
            raise OSError(errno.EIO, "injected manifest replace failure")
        if name.startswith(("run_", "lsh_")):
            self.run_names.append(name)
        return self.real(src, dst)

    def assert_no_name_reused(self):
        assert len(self.run_names) == len(set(self.run_names)), sorted(self.run_names)


def crash_exact(ix: ExactDedupIndex) -> None:
    """Abandon a writer as a killed process would: no close (no deferred-delete or fsync retry), lock released."""
    for r in ix._open.values():
        r.close()
    ix._open.clear()
    ix._lock.release()
    ix._lock = None


def crash_lsh(p: PartitionedLSH) -> None:
    for r in p._runs.values():
        r.close()
    p._runs.clear()
    p._sigs.close()
    p._sigs = None
    p._lock.release()
    p._lock = None


def lsh_files_match_manifest(p: PartitionedLSH) -> bool:
    return {f.stem for f in p._runs_dir.iterdir()} == {r["name"] for r in p._m["runs"]}


def test_exact_dir_fsync_failure_after_the_manifest_replace_is_post_commit(tmp_path, monkeypatch):
    """Reviewer case A: the root fsync fails after the replace. The flush must count as committed (memory adopts the
    new manifest), and a later flush that fails before its commit must not reuse a run name the disk refers to."""
    root = tmp_path / "ix"
    a = digests(400, 73)
    fault = DirFsyncFault(monkeypatch, dix, root)
    spy = ReplaceSpy(monkeypatch)
    w = ExactDedupIndex(root, n_shards=1, max_runs=50, fsync=True, min_free_bytes=0)
    for d in a[:100]:
        w.check_and_add(d)
    w.flush({"n": 100})
    for d in a[100:200]:
        w.check_and_add(d)
    fault.armed = True
    with pytest.warns(RuntimeWarning, match="directory fsync"):
        assert w.flush({"n": 200}) == 100  # returns: the manifest on disk was already the new one
    assert not fault.armed and w.dir_sync_pending
    assert dix.read_manifest(root / "manifest.json")["meta"] == w.committed_meta == {"n": 200}
    assert w.buffered == 0 and w.committed_count == 200
    assert any("directory fsync" in m for m in w.post_commit_warnings)
    for d in a[200:300]:  # ingesting continues
        assert not w.check_and_add(d)
    assert all(w.check_and_add(d) for d in a[:200])
    spy.fail_manifest = True
    with pytest.raises(OSError, match="injected manifest replace"):
        w.flush({"n": 300})
    spy.fail_manifest = False
    crash_exact(w)
    with small(root, n_shards=1, max_runs=50) as w2:
        assert w2.committed_meta == {"n": 200} and w2.committed_count == 200
        assert all(w2.contains(d) for d in a[:200]) and not any(w2.contains(d) for d in a[200:300])
        assert run_files(root) == manifest_runs(w2)
    spy.assert_no_name_reused()


def test_lsh_dir_fsync_failure_after_the_manifest_replace_is_post_commit(tmp_path, monkeypatch):
    sigs = rand_sigs(30, 74)
    fault = DirFsyncFault(monkeypatch, mlsh, tmp_path / "p")
    spy = ReplaceSpy(monkeypatch)
    p = PartitionedLSH(tmp_path, "p", max_runs=50, fsync=True, min_free_bytes=0)
    for i in range(10):
        p.add(sigs[i], i)
    p.commit(meta="10")
    for i in range(10, 20):
        p.add(sigs[i], i)
    fault.armed = True
    with pytest.warns(RuntimeWarning, match="directory fsync"):
        assert p.commit(meta="20") == 10
    assert not fault.armed and p.dir_sync_pending
    assert dix.read_manifest(tmp_path / "p" / "manifest.json")["meta"] == p.committed_meta == "20"
    assert p.stats()["documents"] == 20 and not p.needs_commit
    for i in range(20, 30):  # ingesting continues
        assert p.query_and_add(sigs[i], i) == []
    spy.fail_manifest = True
    with pytest.raises(OSError, match="injected manifest replace"):
        p.commit(meta="30")
    spy.fail_manifest = False
    crash_lsh(p)
    with lsh(tmp_path, "p", max_runs=50) as q:
        assert q.committed_meta == "20" and q.stats()["documents"] == 20
        assert all(q.query(sigs[i])[0][0] == i for i in range(20)) and q.query(sigs[25]) == []
        assert lsh_files_match_manifest(q)
    spy.assert_no_name_reused()


def test_failed_dir_fsync_is_retried_by_the_next_commit_and_by_close(tmp_path, monkeypatch):
    root = tmp_path / "ix"
    fault = DirFsyncFault(monkeypatch, dix, root)
    w = ExactDedupIndex(root, n_shards=1, fsync=True, min_free_bytes=0)
    fault.armed = True
    with pytest.warns(RuntimeWarning, match="directory fsync"):
        w.flush({"p": 1})
    assert w.dir_sync_pending
    w.flush({"p": 2})                      # the next commit's fsync covers the earlier rename too
    assert not w.dir_sync_pending
    fault.armed = True
    with pytest.warns(RuntimeWarning, match="directory fsync"):
        w.flush({"p": 3})
    calls = fault.calls
    w.close()                              # close retries it
    assert fault.calls == calls + 1 and not w.dir_sync_pending
    w = ExactDedupIndex(root, n_shards=1, fsync=True, min_free_bytes=0)
    fault.armed = True
    with pytest.warns(RuntimeWarning, match="directory fsync"):
        w.flush({"p": 4})
    fault.armed = True
    with pytest.warns(RuntimeWarning, match="directory fsync"):
        w.close()                          # a retry that fails again at close warns, never raises
    lfault = DirFsyncFault(monkeypatch, mlsh, tmp_path / "q")
    p = PartitionedLSH(tmp_path, "q", fsync=True, min_free_bytes=0)
    lfault.armed = True
    with pytest.warns(RuntimeWarning, match="directory fsync"):
        p.commit(meta="1")
    assert p.dir_sync_pending
    p.commit(meta="2")
    assert not p.dir_sync_pending
    lfault.armed = True
    with pytest.warns(RuntimeWarning, match="directory fsync"):
        p.commit(meta="3")
    calls = lfault.calls
    p.close()
    assert lfault.calls == calls + 1 and not p.dir_sync_pending
    with small(root, n_shards=1) as again, lsh(tmp_path, "q") as q:
        assert again.committed_meta == {"p": 4} and q.committed_meta == "3"


def test_exact_failed_manifest_replace_never_reuses_a_run_name(tmp_path, monkeypatch):
    root = tmp_path / "ix"
    ds = digests(400, 75)
    spy = ReplaceSpy(monkeypatch)
    with small(root, n_shards=1, max_runs=50) as ix:
        for b in (0, 100):
            for d in ds[b:b + 100]:
                ix.check_and_add(d)
            ix.flush({"p": b + 100})
        on_disk = {n: (root / "shards" / "000" / n).read_bytes() for n in manifest_runs(ix)}
        for d in ds[200:300]:
            ix.check_and_add(d)
        spy.fail_manifest = True
        with pytest.raises(OSError, match="injected"):
            ix.flush({"p": 300})               # its run file was written under a name, then the commit failed
        with pytest.raises(OSError, match="injected"):
            ix.compact()                       # the same for a merge
        spy.fail_manifest = False
        assert ix.flush({"p": 300}) == 100     # the retry uses a fresh name ...
        spy.assert_no_name_reused()
        for name, data in on_disk.items():     # ... and no file the disk manifest referred to was touched
            assert (root / "shards" / "000" / name).read_bytes() == data
        assert ix.committed_meta == {"p": 300} and all(ix.contains(d) for d in ds[:300])
        assert dix.read_manifest(root / "manifest.json")["next_run"] == ix._next_run
        spy.fail_manifest = True
        with pytest.raises(OSError, match="injected"):
            ix.compact()                       # hands out a name, then fails
        spy.fail_manifest = False
        ix.flush({"p": "meta only"})           # writes no run, yet the manifest records the advanced mark
        assert dix.read_manifest(root / "manifest.json")["next_run"] == ix._next_run
    with small(root, n_shards=1) as again:
        assert again.committed_count == 300 and run_files(root) == manifest_runs(again)


def test_lsh_failed_manifest_replace_never_reuses_a_run_name(tmp_path, monkeypatch):
    sigs = rand_sigs(30, 76)
    spy = ReplaceSpy(monkeypatch)
    with lsh(tmp_path, "p", max_runs=50) as p:
        for b in (0, 10):
            for i in range(b, b + 10):
                p.add(sigs[i], i)
            p.commit(meta=str(b + 10))
        on_disk = {f.name: f.read_bytes() for f in p._runs_dir.iterdir()}
        for i in range(20, 30):
            p.add(sigs[i], i)
        spy.fail_manifest = True
        with pytest.raises(OSError, match="injected"):
            p.commit(meta="30")
        with pytest.raises(OSError, match="injected"):
            p.compact()
        spy.fail_manifest = False
        assert p.commit(meta="30") == 10
        spy.assert_no_name_reused()
        for name, data in on_disk.items():
            assert (p._runs_dir / name).read_bytes() == data
        assert p.committed_meta == "30" and all(p.query(sigs[i])[0][0] == i for i in range(30))
        spy.fail_manifest = True
        with pytest.raises(OSError, match="injected"):
            p.compact()
        spy.fail_manifest = False
        p.commit(meta="meta only")
        assert dix.read_manifest(tmp_path / "p" / "manifest.json")["next_run"] == p._next_run
    with lsh(tmp_path, "p") as q:
        assert q.stats()["documents"] == 30 and lsh_files_match_manifest(q)


def test_open_starts_run_names_above_files_it_cannot_delete(tmp_path, monkeypatch):
    """A leftover run file with the very name the manifest would hand out next (an orphan a reader still maps, so the
    open cannot delete it) must not be overwritten: the high-water mark starts above every file on disk."""
    root = tmp_path / "ix"
    with small(root, n_shards=1) as ix, lsh(tmp_path, "p") as p:
        ix.check_and_add(b"\x01" * 20)
        ix.flush()
        p.add(rand_sigs(1, 77)[0], 0)
        p.commit()
        nxt, lnxt = ix._m["next_run"], p._m["next_run"]
    orphan = root / "shards" / "000" / f"run_{nxt:08x}.bin"
    lorphan = tmp_path / "p" / "runs" / f"lsh_{lnxt:08x}.k"
    orphan.write_bytes(b"orphan held by a reader")
    lorphan.write_bytes(b"orphan held by a reader")
    real_unlink = Path.unlink

    def unlink(self, *a, **k):
        if self in (orphan, lorphan):
            raise PermissionError(errno.EACCES, "mapped by a reader (simulated)", str(self))
        return real_unlink(self, *a, **k)

    monkeypatch.setattr(Path, "unlink", unlink)
    with small(root, n_shards=1) as ix, lsh(tmp_path, "p") as p:
        assert orphan in ix._pending_delete and lorphan in p._pending_delete
        ix.check_and_add(b"\x02" * 20)
        ix.flush()
        p.add(rand_sigs(1, 78)[0], 1)
        p.commit()
        assert orphan.read_bytes() == lorphan.read_bytes() == b"orphan held by a reader"
        assert orphan.name not in manifest_runs(ix) and lorphan.stem not in {r["name"] for r in p._m["runs"]}
        assert ix.contains(b"\x01" * 20) and ix.contains(b"\x02" * 20) and p.stats()["documents"] == 2
        monkeypatch.undo()
    assert not orphan.exists() and not lorphan.exists()  # close retried the deferred deletions


def test_post_commit_warnings_never_raise_even_when_filtered_as_errors(tmp_path, monkeypatch):
    """Reviewer case B: with ``warnings.simplefilter("error")`` a post-commit RuntimeWarning must not become an
    exception out of the commit call (it would read as "not committed")."""
    def boom(*a, **k):
        raise OSError(errno.EIO, "injected merge failure")

    root = tmp_path / "ix"
    b = digests(300, 79)
    sigs = rand_sigs(3, 80)
    w = small(root, n_shards=1, max_runs=2)
    p = lsh(tmp_path, "p", max_runs=2)
    for i in range(0, 200, 100):
        for d in b[i:i + 100]:
            w.check_and_add(d)
        w.flush({"n": i + 100})
        p.add(sigs[i // 100], i // 100)
        p.commit(meta=str(i))
    for d in b[200:300]:
        w.check_and_add(d)
    p.add(sigs[2], 2)
    monkeypatch.setattr(w, "_merge", boom)
    monkeypatch.setattr(p, "_merge", boom)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert w.flush({"n": 300}) == 100
        assert p.commit(meta="200") == 1
    assert w.committed_meta == {"n": 300} and w.buffered == 0 and isinstance(w.deferred_compaction_error, OSError)
    assert p.committed_meta == "200" and p.stats()["documents"] == 3 and p.deferred_compaction_error is not None
    for log in (w.post_commit_warnings, p.post_commit_warnings):
        assert any("deferred" in m for m in log) and any("suppressed" in m for m in log)
    monkeypatch.undo()
    w.close()
    p.close()
    root2 = tmp_path / "fs"
    fault = DirFsyncFault(monkeypatch, dix, root2)
    w = ExactDedupIndex(root2, n_shards=1, fsync=True, min_free_bytes=0)
    w.check_and_add(b"\x03" * 20)
    w.flush({"n": 1})  # creates shards/ (whose creation fsyncs the root before the commit point)
    w.check_and_add(b"\x04" * 20)
    fault.armed = True
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert w.flush({"n": 2}) == 1  # the directory fsync warning is guarded the same way
    assert w.dir_sync_pending and w.committed_meta == {"n": 2}
    assert any("suppressed" in m for m in w.post_commit_warnings)
    w.close()


def test_exact_close_retries_deferred_deletions(tmp_path, monkeypatch):
    root = tmp_path / "ix"
    ds = digests(300, 81)
    held = [True]
    real_unlink = Path.unlink

    def unlink(self, *a, **k):
        if held[0] and self.name.startswith("run_"):
            raise PermissionError(errno.EACCES, "held by a reader (simulated)", str(self))
        return real_unlink(self, *a, **k)

    monkeypatch.setattr(Path, "unlink", unlink)
    ix = small(root, n_shards=1, max_runs=50)
    for b in range(0, 300, 100):
        for d in ds[b:b + 100]:
            ix.check_and_add(d)
        ix.flush()
    ix.compact()
    assert len(ix._pending_delete) == 3
    held[0] = False
    ix.close()  # no further commit: only close can delete them
    disk = dix.read_manifest(root / "manifest.json")
    assert run_files(root) == {r["name"] for rs in disk["runs"].values() for r in rs}


def test_bulk_import_finishes_a_deferred_compaction_before_its_first_chunk(tmp_path, monkeypatch):
    """"At most max_runs + 1 runs per shard" must hold during an import too: its first chunk retries a compaction an
    earlier flush had to defer before it commits anything."""
    floor = 1 << 20
    ds = digests(330, 82)
    with small(tmp_path / "ix", n_shards=1, max_runs=2, min_free_bytes=floor) as ix:
        fake_free(monkeypatch, 1 << 40)
        for b in (0, 10):
            for d in ds[b:b + 10]:
                ix.check_and_add(d)
            ix.flush()
        for d in ds[20:30]:
            ix.check_and_add(d)
        fake_free(monkeypatch, floor + 300)  # the flush fits, its merge does not
        with pytest.warns(RuntimeWarning, match="deferred"):
            ix.flush()
        assert ix.run_counts() == [3] and ix.deferred_compaction_error is not None
        fake_free(monkeypatch, 1 << 40)
        runs_at_commit, real_commit = [], ix._commit

        def commit(new):
            runs_at_commit.append(len(new["runs"].get("0", [])))
            return real_commit(new)

        monkeypatch.setattr(ix, "_commit", commit)
        flat = tmp_path / "f.bin"
        flat.write_bytes(b"".join(ds[30:]))
        assert ix.bulk_import_flat(flat, chunk_digests=100)["added"] == 300
        assert runs_at_commit and max(runs_at_commit) <= ix.max_runs + 1, runs_at_commit
        assert ix.deferred_compaction_error is None and all(ix.contains(d) for d in ds)


def test_deferred_compaction_error_cleared_once_retried_even_if_the_commit_then_fails(tmp_path, monkeypatch):
    floor = 1 << 20
    ds = digests(40, 83)
    sigs = rand_sigs(22, 84)
    with small(tmp_path / "ix", n_shards=1, max_runs=2, min_free_bytes=floor) as ix, \
            lsh(tmp_path, "p", max_runs=2, min_free_bytes=floor) as p:
        fake_free(monkeypatch, 1 << 40)
        for b in (0, 10):
            for d in ds[b:b + 10]:
                ix.check_and_add(d)
            ix.flush()
            for i in range(b, b + 10):
                p.add(sigs[i], i)
            p.commit()
        for d in ds[20:30]:
            ix.check_and_add(d)
        p.add(sigs[20], 20)
        fake_free(monkeypatch, floor + 300)
        with pytest.warns(RuntimeWarning, match="deferred"):
            ix.flush()
        fake_free(monkeypatch, floor + 2048)
        with pytest.warns(RuntimeWarning, match="deferred"):
            p.commit()
        assert ix.deferred_compaction_error is not None and p.deferred_compaction_error is not None
        fake_free(monkeypatch, 1 << 40)
        fail_nth_commit(monkeypatch, ix, 2)  # 1st: the retried merge commits; 2nd: the flush's own commit fails
        real, calls = p._commit_manifest, [0]

        def commit_manifest(new):
            calls[0] += 1
            if calls[0] == 2:
                raise Boom("injected manifest failure")
            return real(new)

        monkeypatch.setattr(p, "_commit_manifest", commit_manifest)
        for d in ds[30:40]:
            ix.check_and_add(d)
        p.add(sigs[21], 21)
        with pytest.raises(Boom):
            ix.flush()
        with pytest.raises(Boom):
            p.commit()
        assert ix.deferred_compaction_error is None and ix.run_counts()[0] <= 2 and ix.buffered == 10
        assert p.deferred_compaction_error is None and p.stats()["runs"] <= 2


def test_lsh_verifies_at_most_max_verify_candidates_newest_first(tmp_path):
    rng = np.random.default_rng(85)
    q = rng.integers(0, 2 ** 32, size=128, dtype=np.uint32)
    with lsh(tmp_path, "p", max_verify=3) as p:
        for i in range(10):  # ten matches (J = 98/128), each sharing exactly one band: all tied on band hits
            p.add(one_band_match(q, rng), i)
        assert [d for d, _ in p.query(q)] == [7, 8, 9]  # only 3 verified, and the tie goes to the newest
        p.commit()
        assert [d for d, _ in p.query(q)] == [7, 8, 9]
    with pytest.raises(ValueError, match="max_verify"):
        lsh(tmp_path, "z", max_verify=0)


def test_lsh_free_disk_floor_counts_the_whole_signature_record(tmp_path, monkeypatch):
    floor = 1 << 20
    with lsh(tmp_path, "p", min_free_bytes=floor) as p:
        p.add(rand_sigs(1, 86)[0], 0)  # 16 entries of 12 B, and the empty signature file grows by one 512 B record
        need = 16 * 12 + 512
        fake_free(monkeypatch, floor + need - 1)
        with pytest.raises(DiskFloorError, match="LSH commit refused"):
            p.commit()
        fake_free(monkeypatch, floor + need)
        assert p.commit() == 1


def test_writer_open_waits_briefly_for_a_lock_that_is_being_released(tmp_path):
    root = tmp_path / "ix"
    root.mkdir()
    holder = dix.DirLock(root)  # e.g. a writer that was just killed and whose lock the OS has not freed yet
    timer = threading.Timer(0.3, holder.release)
    t0 = time.monotonic()
    timer.start()
    try:
        with small(root) as ix:
            waited = time.monotonic() - t0
            ix.check_and_add(b"\x04" * 20)
            ix.flush()
    finally:
        timer.join()
    assert 0.2 <= waited < dix._LOCK_WAIT_S + 0.5
    holder = dix.DirLock(root)
    t0 = time.monotonic()
    with pytest.raises(DedupIndexError, match="another writer"):
        small(root)  # a live holder: refused after the bounded wait
    assert time.monotonic() - t0 >= dix._LOCK_WAIT_S
    holder.release()


def test_iter_committed_is_a_snapshot_that_writes_cannot_break(tmp_path):
    root = tmp_path / "ix"
    old, newer = digests(600, 87), digests(600, 88)
    with small(root, n_shards=2, max_runs=2) as w:
        for i in range(0, 600, 200):
            for d in old[i:i + 200]:
                w.check_and_add(d)
            w.flush()
        it = w.iter_committed(chunk=50)
        first = [next(it) for _ in range(10)]
        for i in range(0, 600, 200):  # merges replace (and try to delete) the runs being iterated
            for d in newer[i:i + 200]:
                w.check_and_add(d)
            assert w.flush() == 200
        w.compact()
        rest = list(it)
        assert len(first) + len(rest) == 600 and set(first + rest) == set(old)
        it2 = w.iter_committed()      # the snapshot is taken by the call, not by the first next()
        w.check_and_add(b"\x09" * 20)
        w.flush()
        assert set(it2) == set(old + newer)
        w.check_and_add(b"\x0a" * 20)
        w.flush()                     # both iterators are finished: deferred deletions go through now
        assert not w._pending_delete and run_files(root) == manifest_runs(w)
        assert len(set(w.iter_committed())) == 1202


def reference_candidates(p: PartitionedLSH, keys: np.ndarray) -> Counter:
    """The cycle-3 ``_candidates``: one scalar ``searchsorted`` per matching band."""
    cap = p.max_per_band
    per_band: list[set[int]] = [set() for _ in range(keys.shape[0])]
    for i, k in enumerate(keys.tolist()):
        v = p._buf.get(k)
        if v is not None:
            per_band[i].update((v if isinstance(v, list) else [v])[-cap:])
    for rec in p._m["runs"]:
        run = p._run(rec)
        lo = np.searchsorted(run.k, keys)
        eq = run.k[np.minimum(lo, run.count - 1)] == keys
        for i in np.nonzero(eq)[0].tolist():
            hi = int(np.searchsorted(run.k, keys[i], side="right"))
            per_band[i].update(run.d[max(int(lo[i]), hi - cap):hi].tolist())
    hits: Counter = Counter()
    for members in per_band:
        hits.update(members)
    return hits


def test_lsh_candidates_and_ranking_identical_to_the_scalar_full_sort_version(tmp_path):
    rng = np.random.default_rng(89)
    base = rng.integers(0, 2 ** 32, size=(5, 128), dtype=np.uint32)
    with lsh(tmp_path, "p", max_per_band=6, max_verify=5, max_runs=50) as p:
        doc = 0
        for commit in range(6):          # several runs, hot buckets (truncated at 6), re-added ids, then a buffer
            for _ in range(40):
                src = base[int(rng.integers(0, 5))]
                s = src.copy()
                for band in rng.choice(16, size=int(rng.integers(0, 15)), replace=False):
                    s[band * 8 + int(rng.integers(0, 8))] = rng.integers(0, 2 ** 32, dtype=np.uint32)
                p.add(s, doc if rng.random() > 0.1 else max(0, doc - 7))
                doc += 1
            if commit < 5:
                p.commit()
        assert p.stats()["runs"] == 5
        compared = 0
        queries = list(base) + [one_band_match(b, rng) for b in base] + list(rand_sigs(3, 90))
        for q in queries:
            keys = band_keys(q)
            hits = p._candidates(keys)
            ref = reference_candidates(p, keys)
            assert sorted(hits.items()) == sorted(ref.items())
            want = sorted(ref.items(), key=lambda t: (-t[1], -t[0]))[:p.max_verify]
            assert pickle.dumps(p._rank(hits)) == pickle.dumps(want)
            compared += len(hits) > p.max_verify
        assert compared >= 8                    # the max_verify cap actually cut most rankings
        assert p.stats()["truncated_lookups"] >= 8  # and most lookups met a bucket over max_per_band


# ---------------------------------------------------------------------------------------------- lane B2 follow-ups
class StuckDirFsync:
    """Wraps ``module.fsync_dir``: while ``stuck`` every fsync of ``target`` fails with EIO (a disk that keeps
    refusing). Patching the function itself keeps this meaningful on Windows, where the real one is a no-op."""

    def __init__(self, monkeypatch, module, target: Path):
        self.real, self.target, self.stuck = module.fsync_dir, target, False
        monkeypatch.setattr(module, "fsync_dir", self)

    def __call__(self, d):
        if self.stuck and Path(d) == self.target:
            raise OSError(errno.EIO, "injected directory fsync failure")
        return self.real(d)


class ManifestHistory:
    """Wraps ``os.replace``: before each replace onto a ``manifest.json`` it records the bytes that file holds, i.e.
    the last durable manifest a power loss right after that replace could bring back."""

    def __init__(self, monkeypatch):
        self.real, self.before = os.replace, []
        monkeypatch.setattr(os, "replace", self)

    def __call__(self, src, dst):
        if Path(dst).name == "manifest.json" and Path(dst).exists():
            self.before.append(Path(dst).read_bytes())
        return self.real(src, dst)


def test_exact_merge_victims_survive_a_failed_dir_fsync_until_a_later_one_succeeds(tmp_path, monkeypatch):
    """F136: a merge whose manifest commit could not be made durable must not delete the runs the last durable
    manifest still lists; they go only after a later directory fsync succeeded."""
    root = tmp_path / "ix"
    ds = digests(500, 130)
    fault = StuckDirFsync(monkeypatch, dix, root)
    hist = ManifestHistory(monkeypatch)
    w = ExactDedupIndex(root, n_shards=1, max_runs=2, fsync=True, min_free_bytes=0)
    for i in range(2):
        for d in ds[i * 100:(i + 1) * 100]:
            w.check_and_add(d)
        w.flush({"n": i})
    victims = run_files(root)
    assert len(victims) == 2
    fault.stuck = True
    for d in ds[200:300]:
        w.check_and_add(d)
    with pytest.warns(RuntimeWarning, match="directory fsync"):
        w.flush({"n": 2})                     # commit, then a merge of 3 runs into 1 (also not fsynced)
    assert w.dir_sync_pending and len(manifest_runs(w)) == 1
    assert victims <= run_files(root), "victims were unlinked while the directory fsync was pending"
    durable_before_merge = hist.before[-1]    # what a power loss would bring back
    crashed = tmp_path / "crashed"
    shutil.copytree(root, crashed, ignore=shutil.ignore_patterns("LOCK"))
    (crashed / "manifest.json").write_bytes(durable_before_merge)
    with small(crashed, n_shards=1, max_runs=50) as r:
        assert all(r.contains(d) for d in ds[:300]) and len(r) == 300
        assert run_files(crashed) == manifest_runs(r)  # the orphan sweep still removes unreferenced files
    for d in ds[300:310]:
        w.check_and_add(d)
    with pytest.warns(RuntimeWarning, match="directory fsync"):
        w.flush({"n": 3})                     # one more commit while the fsync is still stuck (M1/M5)
    assert w.dir_sync_pending and victims <= run_files(root), "a failed fsync released the deferred victims"
    fault.stuck = False
    for d in ds[310:320]:
        w.check_and_add(d)
    w.flush({"n": 4})                         # a later fsync succeeds
    assert not w.dir_sync_pending
    assert not (victims & run_files(root)) and run_files(root) == manifest_runs(w)
    w.close()


def test_exact_deferred_victims_are_released_by_close(tmp_path, monkeypatch):
    root = tmp_path / "ix"
    ds = digests(300, 131)
    fault = StuckDirFsync(monkeypatch, dix, root)
    w = ExactDedupIndex(root, n_shards=1, max_runs=2, fsync=True, min_free_bytes=0)
    for i in range(2):
        for d in ds[i * 100:(i + 1) * 100]:
            w.check_and_add(d)
        w.flush()
    victims = run_files(root)
    fault.stuck = True
    for d in ds[200:]:
        w.check_and_add(d)
    with pytest.warns(RuntimeWarning, match="directory fsync"):
        w.flush()
    assert victims <= run_files(root)
    w.check_and_add(digests(1, 137)[0])
    with pytest.warns(RuntimeWarning, match="directory fsync"):
        w.flush()                             # one more commit while the fsync is still stuck
    assert victims <= run_files(root)
    fault.stuck = False
    w.close()                                 # the retried fsync succeeds, then the victims go
    assert not (victims & run_files(root))


def test_lsh_deferred_victims_are_released_by_close(tmp_path, monkeypatch):
    sigs = rand_sigs(31, 138)
    pdir = tmp_path / "p"
    fault = StuckDirFsync(monkeypatch, mlsh, pdir)
    p = PartitionedLSH(tmp_path, "p", max_runs=2, fsync=True, min_free_bytes=0)
    for c in range(2):
        for i in range(c * 10, c * 10 + 10):
            p.add(sigs[i], i)
        p.commit()
    victims = {f.name for f in p._runs_dir.iterdir()}
    assert len(victims) == 4
    fault.stuck = True
    for i in range(20, 30):
        p.add(sigs[i], i)
    with pytest.warns(RuntimeWarning, match="directory fsync"):
        p.commit()                            # commit, then a merge of 3 runs; the fsync fails
    assert victims <= {f.name for f in p._runs_dir.iterdir()}
    p.add(sigs[30], 30)
    with pytest.warns(RuntimeWarning, match="directory fsync"):
        p.commit()                            # one more commit while the fsync is still stuck
    assert victims <= {f.name for f in p._runs_dir.iterdir()}
    fault.stuck = False
    p.close()                                 # the retried fsync succeeds, then the victims go
    assert not (victims & {f.name for f in pdir.joinpath("runs").iterdir()})


def test_lsh_merge_victims_survive_a_failed_dir_fsync_until_a_later_one_succeeds(tmp_path, monkeypatch):
    sigs = rand_sigs(50, 132)
    pdir = tmp_path / "p"
    fault = StuckDirFsync(monkeypatch, mlsh, pdir)
    hist = ManifestHistory(monkeypatch)
    p = PartitionedLSH(tmp_path, "p", max_runs=2, fsync=True, min_free_bytes=0)
    for c in range(2):
        for i in range(c * 10, c * 10 + 10):
            p.add(sigs[i], i)
        p.commit(meta=str(c))
    victims = {f.name for f in p._runs_dir.iterdir()}
    assert len(victims) == 4                  # two runs of .k + .d
    fault.stuck = True
    for i in range(20, 30):
        p.add(sigs[i], i)
    with pytest.warns(RuntimeWarning, match="directory fsync"):
        p.commit(meta="2")                    # commit, then a merge of 3 runs
    assert p.dir_sync_pending and len(p._m["runs"]) == 1
    assert victims <= {f.name for f in p._runs_dir.iterdir()}, "victims unlinked while the dir fsync was pending"
    durable_before_merge = hist.before[-1]
    crashed = tmp_path / "crashed"
    shutil.copytree(pdir, crashed / "p", ignore=shutil.ignore_patterns("LOCK"))
    (crashed / "p" / "manifest.json").write_bytes(durable_before_merge)
    with lsh(crashed, "p", max_runs=50) as q:
        assert q.committed_meta == "2" and q.stats()["documents"] == 30
        assert all(q.query(sigs[i])[0][0] == i for i in range(30))
        assert lsh_files_match_manifest(q)
    for i in range(30, 40):
        p.add(sigs[i], i)
    with pytest.warns(RuntimeWarning, match="directory fsync"):
        p.commit(meta="3")                    # one more commit while the fsync is still stuck (M1/M5)
    assert p.dir_sync_pending
    assert victims <= {f.name for f in p._runs_dir.iterdir()}, "a failed fsync released the deferred victims"
    fault.stuck = False
    for i in range(40, 50):
        p.add(sigs[i], i)
    p.commit(meta="4")
    assert not p.dir_sync_pending
    assert not (victims & {f.name for f in p._runs_dir.iterdir()}) and lsh_files_match_manifest(p)
    p.close()


class ShortWrites:
    """Wraps the unbuffered signature file: ``write`` stores at most ``step`` bytes and returns that count (POSIX
    allows it; ``FileIO.write`` returns the number actually written). ``step=0`` makes no progress at all."""

    def __init__(self, fh, step: int):
        self.fh, self.step = fh, step

    def write(self, data):
        return self.fh.write(bytes(memoryview(data)[:self.step])) if self.step else 0

    def __getattr__(self, name):
        return getattr(self.fh, name)


def test_lsh_commit_loops_over_short_signature_writes(tmp_path):
    sigs = rand_sigs(12, 133)
    p = lsh(tmp_path, "p")
    real = p._sigs
    p._sigs = ShortWrites(real, 37)
    for i in range(12):
        p.add(sigs[i], i)
    p.commit(meta="12")
    p._sigs = real
    p.close()
    with lsh(tmp_path, "p") as q:
        assert all(np.array_equal(q.signature(i), sigs[i]) for i in range(12))


def test_lsh_commit_with_a_stalled_signature_write_raises_before_the_commit_point(tmp_path):
    sigs = rand_sigs(5, 134)
    p = lsh(tmp_path, "p")
    real = p._sigs
    for i in range(5):
        p.add(sigs[i], i)
    p._sigs = ShortWrites(real, 0)
    with pytest.raises(OSError, match="no progress"):  # the bound's own message would mean the check is broken
        p.commit(meta="5")
    assert p.committed_meta is None and p.stats()["documents"] == 5  # nothing committed, buffer kept
    p._sigs = real
    p.commit(meta="5")                        # a retry succeeds
    assert p.committed_meta == "5"
    p.close()


@pytest.mark.parametrize("which", ["exact", "lsh"])
def test_post_commit_suppressed_note_is_never_evicted(tmp_path, which):
    owner = small(tmp_path / "ix") if which == "exact" else lsh(tmp_path, "p")
    log = owner.post_commit_warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for i in range(200):
            dix.warn_post_commit(log, f"w{i}", stacklevel=1)
    entries = list(log)
    assert len(entries) <= dix._POST_COMMIT_LOG
    assert re.search(r"suppressed (\d+) further warnings", entries[-1])      # the note is the last entry
    n = int(re.search(r"suppressed (\d+) further", entries[-1]).group(1))
    assert n + len(entries) - 1 == 200 and entries[-2] == "w199"
    assert sum("suppressed" in e for e in entries) == 1
    owner.close()


def test_lsh_sigs_file_is_fsynced_before_the_manifest_replace(tmp_path, monkeypatch):
    """R14: the signature file must be fsynced before the manifest that makes its ids reachable is replaced."""
    sigs = rand_sigs(6, 135)
    p = PartitionedLSH(tmp_path, "p", fsync=True, min_free_bytes=0)
    for i in range(6):
        p.add(sigs[i], i)
    sig_fd = p._sigs.fileno()
    events: list[str] = []
    real_fsync, real_replace = os.fsync, os.replace
    monkeypatch.setattr(os, "fsync", lambda fd: (events.append("sigs") if fd == sig_fd else None, real_fsync(fd))[1])
    monkeypatch.setattr(os, "replace", lambda s, d: (events.append(Path(d).name), real_replace(s, d))[1])
    p.commit(meta="6")
    assert "sigs" in events and "manifest.json" in events
    assert events.index("sigs") < events.index("manifest.json")
    p.close()


def _snapshot_maps(monkeypatch):
    made: list = []
    real_init = dix._Run.__init__

    def init(self, path, count):
        real_init(self, path, count)
        made.append(self)

    monkeypatch.setattr(dix._Run, "__init__", init)
    return made


def _three_run_index(tmp_path):
    w = small(tmp_path / "ix", n_shards=1, max_runs=50)
    ds = digests(300, 136)
    for i in range(3):
        for d in ds[i * 100:(i + 1) * 100]:
            w.check_and_add(d)
        w.flush()
    return w


def test_iter_committed_closes_its_maps_when_exhausted(tmp_path, monkeypatch):
    """R9."""
    w = _three_run_index(tmp_path)
    made = _snapshot_maps(monkeypatch)
    it = w.iter_committed(chunk=10)
    assert len(made) == 3 and all(r.arr is not None for r in made)
    assert len(list(it)) == 300
    assert all(r.arr is None for r in made)
    w.close()


def test_iter_committed_closes_its_maps_when_closed_early(tmp_path, monkeypatch):
    """R9."""
    w = _three_run_index(tmp_path)
    made = _snapshot_maps(monkeypatch)
    it = w.iter_committed(chunk=10)
    next(it)
    assert len(made) == 3 and all(r.arr is not None for r in made)
    it.close()
    assert all(r.arr is None for r in made)
    w.close()


# ---------------------------------------------------------------------------------- B2 cycle 2: open-time sweep gate
def _orphan_scenario(tmp_path, which):
    """A closed index with one committed run plus an orphan file; returns (open_writer, orphan path, target dir)."""
    if which == "exact":
        root = tmp_path / "ix"
        w = small(root, n_shards=1)
        for d in digests(10, 140):
            w.check_and_add(d)
        w.flush()
        w.close()
        orphan = root / "shards" / "000" / "run_00000ff0.bin"
        orphan.write_bytes(b"orphan")
        return (lambda: ExactDedupIndex(root, n_shards=1, fsync=True, min_free_bytes=0)), orphan, root, dix
    p = lsh(tmp_path, "p")
    for i, sig in enumerate(rand_sigs(10, 141)):
        p.add(sig, i)
    p.commit()
    p.close()
    orphan = tmp_path / "p" / "runs" / "lsh_00000ff0.k"
    orphan.write_bytes(b"orphan")
    return (lambda: PartitionedLSH(tmp_path, "p", fsync=True, min_free_bytes=0)), orphan, tmp_path / "p", mlsh


@pytest.mark.parametrize("which", ["exact", "lsh"])
def test_open_sweep_is_skipped_with_a_warning_when_the_directory_fsync_fails(tmp_path, monkeypatch, which):
    """The sweep reads the manifest; only a successful directory fsync makes that the durable one. Otherwise the files
    it would delete may still be listed by the manifest a power loss brings back."""
    open_writer, orphan, target, module = _orphan_scenario(tmp_path, which)
    fault = StuckDirFsync(monkeypatch, module, target)
    fault.stuck = True
    with pytest.warns(RuntimeWarning, match="directory fsync at open"):
        w = open_writer()
    assert orphan.exists(), "the orphan sweep ran although the directory fsync failed"
    assert any("fsync at open" in m for m in w.post_commit_warnings)
    w.close()
    assert orphan.exists()
    fault.stuck = False
    open_writer().close()                     # a later open, with a working fsync, sweeps
    assert not orphan.exists()


@pytest.mark.parametrize("which", ["exact", "lsh"])
def test_open_sweep_removes_orphans_after_a_successful_directory_fsync(tmp_path, monkeypatch, which):
    open_writer, orphan, target, module = _orphan_scenario(tmp_path, which)
    fault = StuckDirFsync(monkeypatch, module, target)
    calls: list[Path] = []
    real = module.fsync_dir
    monkeypatch.setattr(module, "fsync_dir", lambda d: (calls.append(Path(d)), real(d))[1])
    w = open_writer()
    assert not orphan.exists()
    assert target in calls                    # the gate synced the directory the manifest lives in
    assert not list(w.post_commit_warnings)
    w.close()
    del fault


# ---------------------------------------------------------------------------------- B2 cycle 2: PostCommitLog API
def _suppressing_log():
    log = dix.PostCommitLog()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for i in range(100):
            dix.warn_post_commit(log, f"w{i}", stacklevel=1)
    assert log.suppressed > 0
    return log


@pytest.mark.parametrize("how", ["copy.copy", ".copy()", "copy.deepcopy", "pickle"])
def test_post_commit_log_copies_keep_entries_and_suppressed(how):
    log = _suppressing_log()
    c = {"copy.copy": copy.copy, ".copy()": lambda x: x.copy(), "copy.deepcopy": copy.deepcopy,
         "pickle": lambda x: pickle.loads(pickle.dumps(x))}[how](log)
    assert type(c) is dix.PostCommitLog and c is not log
    assert c.suppressed == log.suppressed and list(c) == list(log) and c.maxlen == log.maxlen
    c.append("later")                         # the copy is a working capped log, independent of the original
    assert len(c) <= dix._POST_COMMIT_LOG and c[-1].startswith("(suppressed ") and c[-2] == "later"
    assert c.suppressed == log.suppressed + 1 and "later" not in log


def test_post_commit_log_maxlen_reports_the_cap():
    assert dix.PostCommitLog().maxlen == dix._POST_COMMIT_LOG


def test_post_commit_log_refuses_the_uncapped_deque_entry_points():
    log = dix.PostCommitLog()
    log.append("a")
    for name, call in [("extend", lambda: log.extend(["x"])), ("extendleft", lambda: log.extendleft(["x"])),
                       ("appendleft", lambda: log.appendleft("x")), ("insert", lambda: log.insert(0, "x"))]:
        with pytest.raises(TypeError, match="use append"):
            call()
    with pytest.raises(TypeError, match="use append"):
        log += ["x"]
    assert list(log) == ["a"] and log.suppressed == 0

