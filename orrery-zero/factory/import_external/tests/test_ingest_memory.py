"""Memory bounds for the import_external ingest path at corpus scale (O02-07): MinHasher memo, journal streaming,
and the survivor index that Phase B keeps."""
from __future__ import annotations

import json
import tracemalloc
from pathlib import Path

import numpy as np

from import_external import runner
from import_external.minhash import MinHasher
from import_external.state import UnitJournal


def _texts(n_docs: int, per_doc: int):
    for d in range(n_docs):
        yield " ".join(f"tok{d * per_doc + i}" for i in range(per_doc))


def test_bounded_memo_gives_identical_signatures():
    docs = [t for t in _texts(30, 400)] + ["def f(x):\n    return x + 1\n" * 20, "", "a b c"]
    docs += [docs[0], docs[5]]  # repeats: tokens evicted by the cap come back and must hash the same
    ref = MinHasher()                    # default cap, never reached by this input
    tiny = MinHasher(memo_max=64)        # clears many times
    for t in docs:
        assert np.array_equal(ref.signature(t), tiny.signature(t))
        assert np.array_equal(ref.shingle_hashes(t), tiny.shingle_hashes(t))
    assert len(tiny._memo) <= 64


def test_memo_stays_bounded_over_a_million_distinct_tokens():
    h = MinHasher()
    tracemalloc.start()
    try:
        for t in _texts(20, 50_000):  # 1,000,000 distinct tokens
            h.shingle_hashes(t)
        current, _peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert len(h._memo) <= h.memo_max
    assert current < 80 * 1024 * 1024, f"{current / 1e6:.0f} MB held after 1M distinct tokens (unbounded memo was ~120 MB)"


def test_iter_jsonl_streams_line_by_line(tmp_path: Path):
    j = UnitJournal(tmp_path, {"k": 1})
    line = json.dumps({"pad": "x" * 480})
    survivors = [line] * 60_000  # about 29 MB
    j.commit("u0", survivors=survivors, rejects=[], signatures=b"", counters={}, rows_seen=len(survivors), kept_sigs=0)
    del survivors
    tracemalloc.start()
    try:
        n = sum(1 for _ in j.iter_jsonl("survivors.jsonl"))
        _cur, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert n == 60_000
    assert peak < 6 * 1024 * 1024, f"peak {peak / 1e6:.1f} MB: the whole stage file was read at once"


def test_iter_jsonl_stops_at_the_committed_size(tmp_path: Path):
    j = UnitJournal(tmp_path, {"k": 1})
    j.commit("u0", survivors=['{"a": 1}', '{"a": 2}'], rejects=[], signatures=b"", counters={}, rows_seen=2, kept_sigs=0)
    with open(j.stage / "survivors.jsonl", "ab") as fh:  # uncommitted tail of a crashed unit
        fh.write(b'{"a": 3}\n{"a": 4')
    assert [r["a"] for r in j.iter_jsonl("survivors.jsonl")] == [1, 2]


def test_kept_info_holds_no_text(tmp_path: Path):
    j = UnitJournal(tmp_path, {"k": 1})
    recs = [json.dumps({"row_id": f"r{i}", "lang": "python", "verdict": 0, "sig_idx": i, "bytes": 100 + i,
                        "text": "T" * 10_000}) for i in range(5)]
    recs.append(json.dumps({"row_id": "q", "lang": "c", "verdict": 1, "sig_idx": None, "bytes": 1, "text": "Q"}))
    j.commit("u0", survivors=recs, rejects=[], signatures=b"", counters={}, rows_seen=6, kept_sigs=5)
    info = runner.kept_info(j)
    assert set(info) == {0, 1, 2, 3, 4}
    assert info[2] == ("python", 102)
    assert all(isinstance(v, tuple) and len(v) == 2 for v in info.values())
