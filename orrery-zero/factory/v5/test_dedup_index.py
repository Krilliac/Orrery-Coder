"""Tests for v5 ExactDedupIndex and PartitionedLSH.

Measured cost (this machine, printed by ``-s``): see ``test_ram_and_disk_cost`` and ``test_lsh_cost``; the figures last
measured are recorded in the module docstrings of dedup_index.py / minhash_lsh.py and in the lane report.
"""
from __future__ import annotations

import hashlib
import random
import subprocess
import sys
import tempfile
import time
import tracemalloc
from pathlib import Path

import numpy as np
import pytest

from import_external.minhash import MinHasher

from import_external.dedup import SortedDigestIndex
from import_external.minhash import band_hashes

from . import dedup_index as dix
from .dedup_index import DIGEST_LEN, DedupIndexError, ExactDedupIndex
from .minhash_lsh import PartitionedLSH, band_keys


def digests(n: int, seed: int) -> list[bytes]:
    rng = random.Random(seed)
    return [rng.randbytes(DIGEST_LEN) for _ in range(n)]


def small(root, **kw):
    """A fast index for tests: few shards, no fsync."""
    kw.setdefault("n_shards", 16)
    kw.setdefault("fsync", False)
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
    ds = digests(6000, 20)
    with ExactDedupIndex(tmp_path / "ix", n_shards=64, fsync=False, max_runs=8) as ix:
        assert ix._open_limit >= 64 * (8 + 1)
        for chunk in range(3):
            for d in ds[chunk * 2000:(chunk + 1) * 2000]:
                ix.check_and_add(d)
            ix.flush()
        runs = sum(ix.run_counts())
        assert runs > 64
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


def lsh(tmp_path, name="web", **kw):
    kw.setdefault("fsync", False)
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
        ro.commit()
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
