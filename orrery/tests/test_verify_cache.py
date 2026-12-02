"""verify_manifest's verified-hash cache (``use_cache=True``, ``train_lm --verify-data cached``).

CPU-only, hand-built manifest with tiny shards.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

import orrery.data_pipeline as data_pipeline  # noqa: E402
from orrery.data_pipeline import VERIFIED_CACHE_NAME, verify_manifest  # noqa: E402

N_TOK = 64


def _write_shard(path: Path, seed: int) -> dict:
    arr = np.random.default_rng(seed).integers(0, 1000, size=N_TOK, dtype=np.uint16)
    path.write_bytes(arr.tobytes())
    return {
        "filename": path.name,
        "num_tokens": N_TOK,
        "num_bytes": N_TOK * 2,
        "sha256": hashlib.sha256(arr.tobytes()).hexdigest(),
    }


@pytest.fixture()
def data_dir(tmp_path):
    d = tmp_path / "data"
    d.mkdir()
    val = _write_shard(d / "val.bin", 0)
    t0 = _write_shard(d / "train_000.bin", 1)
    t1 = _write_shard(d / "train_001.bin", 2)
    t0["doc_range"] = [2, 3]
    t1["doc_range"] = [3, 4]
    manifest = {
        "doc_ranges": {"tokenizer_skip": [0, 1], "val": [1, 2], "train": [2, 4]},
        "token_counts": {"val": N_TOK, "train": 2 * N_TOK},
        "shards": {"val": val, "train_shards": [t0, t1]},
    }
    (d / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return d


@pytest.fixture()
def hash_calls(monkeypatch):
    calls: list[str] = []
    real = data_pipeline.compute_file_sha256

    def spy(path):
        calls.append(Path(path).name)
        return real(path)

    monkeypatch.setattr(data_pipeline, "compute_file_sha256", spy)
    return calls


def _cache(d: Path) -> dict:
    return json.loads((d / VERIFIED_CACHE_NAME).read_text(encoding="utf-8"))


def test_default_never_reads_or_writes_cache(data_dir, hash_calls):
    verify_manifest(data_dir)
    verify_manifest(data_dir)
    assert len(hash_calls) == 6
    assert not (data_dir / VERIFIED_CACHE_NAME).exists()
    # A planted cache is not consulted either.
    (data_dir / VERIFIED_CACHE_NAME).write_text("{ not json", encoding="utf-8")
    verify_manifest(data_dir)
    assert len(hash_calls) == 9
    assert (data_dir / VERIFIED_CACHE_NAME).read_text(encoding="utf-8") == "{ not json"


def test_second_cached_verify_hashes_nothing(data_dir, hash_calls):
    s1: dict = {}
    verify_manifest(data_dir, use_cache=True, cache_stats=s1)
    assert sorted(hash_calls) == ["train_000.bin", "train_001.bin", "val.bin"]
    assert s1 == {"hashed": 3, "trusted": 0}
    assert set(_cache(data_dir)["shards"]) == {"val.bin", "train_000.bin", "train_001.bin"}
    assert not list(data_dir.glob("*.tmp"))
    hash_calls.clear()
    s2: dict = {}
    manifest = verify_manifest(data_dir, use_cache=True, cache_stats=s2)
    assert hash_calls == []
    assert s2 == {"hashed": 0, "trusted": 3}
    assert manifest["token_counts"]["train"] == 2 * N_TOK


def test_touched_mtime_rehashes_that_file_only(data_dir, hash_calls):
    verify_manifest(data_dir, use_cache=True)
    hash_calls.clear()
    p = data_dir / "train_001.bin"
    st = p.stat()
    os.utime(p, ns=(st.st_atime_ns, st.st_mtime_ns + 5_000_000_000))
    verify_manifest(data_dir, use_cache=True)
    assert hash_calls == ["train_001.bin"]
    hash_calls.clear()
    verify_manifest(data_dir, use_cache=True)  # entry was refreshed
    assert hash_calls == []


def test_changed_byte_and_mtime_raises_and_is_not_cached(data_dir, hash_calls):
    verify_manifest(data_dir, use_cache=True)
    p = data_dir / "train_000.bin"
    st = p.stat()
    raw = bytearray(p.read_bytes())
    raw[0] ^= 0xFF
    p.write_bytes(bytes(raw))
    os.utime(p, ns=(st.st_atime_ns, st.st_mtime_ns + 5_000_000_000))
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        verify_manifest(data_dir, use_cache=True)
    # The failed file's old entry must not vouch for the new bytes next time.
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        verify_manifest(data_dir, use_cache=True)
    entry = _cache(data_dir)["shards"].get("train_000.bin")
    assert entry is None or entry["mtime_ns"] != p.stat().st_mtime_ns


def test_cache_digest_differing_from_manifest_rehashes(data_dir, hash_calls):
    verify_manifest(data_dir, use_cache=True)
    cache = _cache(data_dir)
    cache["shards"]["val.bin"]["sha256"] = "0" * 64
    (data_dir / VERIFIED_CACHE_NAME).write_text(json.dumps(cache), encoding="utf-8")
    hash_calls.clear()
    verify_manifest(data_dir, use_cache=True)
    assert hash_calls == ["val.bin"]


def test_cache_size_or_inode_mismatch_rehashes(data_dir, hash_calls):
    verify_manifest(data_dir, use_cache=True)
    cache = _cache(data_dir)
    cache["shards"]["val.bin"]["size"] += 1
    cache["shards"]["train_000.bin"]["st_ino"] = int(cache["shards"]["train_000.bin"]["st_ino"]) + 12345 or 777
    (data_dir / VERIFIED_CACHE_NAME).write_text(json.dumps(cache), encoding="utf-8")
    hash_calls.clear()
    verify_manifest(data_dir, use_cache=True)
    expected = {"val.bin"}
    if (data_dir / "train_000.bin").stat().st_ino != 0:
        expected.add("train_000.bin")
    assert set(hash_calls) == expected


@pytest.mark.parametrize("junk", ["{ not json", "[1, 2]", '{"version": 1, "shards": 5}', '{"shards": {"val.bin": 3}}'])
def test_corrupt_cache_warns_and_hashes_everything(data_dir, hash_calls, junk):
    (data_dir / VERIFIED_CACHE_NAME).write_text(junk, encoding="utf-8")
    with pytest.warns(UserWarning, match="verified-hash cache"):
        verify_manifest(data_dir, use_cache=True)
    assert len(hash_calls) == 3
    # Self-heals: the next run trusts a rewritten cache.
    hash_calls.clear()
    verify_manifest(data_dir, use_cache=True)
    assert hash_calls == []


def test_unwritable_cache_warns_and_still_verifies(data_dir, hash_calls, monkeypatch):
    def boom(src, dst):
        raise PermissionError("read-only")

    monkeypatch.setattr(data_pipeline.os, "replace", boom)
    with pytest.warns(UserWarning, match="verified-hash cache"):
        manifest = verify_manifest(data_dir, use_cache=True)
    assert len(hash_calls) == 3 and manifest["token_counts"]["val"] == N_TOK
    assert not list(data_dir.glob("*.tmp"))


def test_train_lm_verify_data_flag_full_hashes_all_and_refreshes(data_dir, hash_calls):
    from orrery.train_lm import build_arg_parser, verify_data_manifest

    parser = build_arg_parser()
    assert parser.parse_args([]).verify_data == "cached"
    with pytest.raises(SystemExit):
        parser.parse_args(["--verify-data", "bogus"])

    cached = parser.parse_args(["--verify-data", "cached"])
    full = parser.parse_args(["--verify-data", "full"])
    lines: list[str] = []
    verify_data_manifest(data_dir, None, cached, say=lines.append)
    assert len(hash_calls) == 3 and "3 hashed, 0 trusted" in lines[-1]
    hash_calls.clear()
    verify_data_manifest(data_dir, None, cached, say=lines.append)
    assert hash_calls == [] and "0 hashed, 3 trusted" in lines[-1]
    verify_data_manifest(data_dir, None, full, say=lines.append)
    assert len(hash_calls) == 3 and "3 hashed, 0 trusted" in lines[-1]
    # full refreshed the cache: a cached run afterwards trusts it.
    hash_calls.clear()
    verify_data_manifest(data_dir, None, cached, say=lines.append)
    assert hash_calls == []
