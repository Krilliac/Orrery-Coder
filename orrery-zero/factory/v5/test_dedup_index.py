"""Tests for v5 ExactDedupIndex and PartitionedLSH.

Measured cost (this machine, printed by ``-s``): see ``test_ram_and_disk_cost`` and ``test_lsh_cost``; the figures last
measured are recorded in the module docstrings of dedup_index.py / minhash_lsh.py and in the lane report.
"""
from __future__ import annotations

import errno
import hashlib
import math
import os
import random
import shutil
import subprocess
import sys
import time
import tracemalloc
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


@windows_only
def test_manifest_replace_waits_out_a_transient_sharing_violation(tmp_path, monkeypatch):
    real, fails = os.replace, [3]

    def replace(src, dst):
        if Path(dst).name == "manifest.json" and fails[0]:
            fails[0] -= 1
            raise PermissionError(errno.EACCES, "a reader is reading the manifest (simulated)")
        return real(src, dst)

    with small(tmp_path / "ix") as ix:
        monkeypatch.setattr(os, "replace", replace)
        ix.check_and_add(b"\x02" * 20)
        assert ix.flush({"p": 1}) == 1 and fails[0] == 0
        fails[0] = 10 ** 9  # a holder that never lets go: the flush raises before its commit point
        ix.check_and_add(b"\x03" * 20)
        with pytest.raises(PermissionError):
            ix.flush({"p": 2})
        assert ix.committed_meta == {"p": 1} and ix.buffered == 1
