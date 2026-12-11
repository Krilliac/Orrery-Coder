"""CPU-only tests for the DiLoCo worker's persistent data cursor (--worker-loader-state / --worker-data-start-tokens)."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from orrery.data_pipeline import PinnedShardLoader
from orrery import train_lm as T

SEQ = 8
TOTAL = 4000  # tokens in the one shard; rank 1 of 2 with weights 0.7/0.3 gets the last 30%


@pytest.fixture()
def shard(tmp_path: Path) -> Path:
    p = tmp_path / "train_000.bin"
    np.arange(TOTAL, dtype=np.uint16).tofile(p)
    return p


def _loader(shard: Path, *, batch: int = 2, seq: int = SEQ, rank: int = 1, allow_epochs: bool = False, **kw) -> PinnedShardLoader:
    return PinnedShardLoader(
        [shard], seq_len=seq, batch_size=batch, worker_rank=rank, world_size=2, pin_memory=False,
        allow_epochs=allow_epochs, worker_weights=(0.7, 0.3), **kw,
    )


def _take(ld: PinnedShardLoader, n: int) -> list[torch.Tensor]:
    return [ld.next_batch("cpu")[0].clone() for _ in range(n)]


def _same(a: list[torch.Tensor], b: list[torch.Tensor]) -> bool:
    return len(a) == len(b) and all(torch.equal(x, y) for x, y in zip(a, b))


def _restore(path: Path | None, start: int, ld: PinnedShardLoader, *, batch: int = 2, seq: int = SEQ) -> str:
    return T._worker_loader_restore_or_skip(path, start, ld, base_seq_len=seq, base_batch_size=batch)


def test_save_then_restore_gives_same_next_batches(shard: Path, tmp_path: Path) -> None:
    state = tmp_path / "w.json"
    a = _loader(shard)
    _take(a, 5)
    assert T._worker_loader_write_state(state, a, 123, base_seq_len=SEQ, base_batch_size=2)
    expected = _take(a, 6)
    saved = json.loads(state.read_text(encoding="utf-8"))
    assert saved["step"] == 123 and "written_at" in saved and saved["loader"]["cursor"] == 5 * 2 * SEQ
    b = _loader(shard)
    line = _restore(state, 0, b)
    assert line.startswith("WORKER_LOADER_RESUMED cursor=80 tokens_yielded=80 epoch=0")
    assert _same(_take(b, 6), expected)


def test_restore_across_batch_size_is_token_based(shard: Path, tmp_path: Path) -> None:
    state = tmp_path / "w.json"
    a = _loader(shard, batch=2)
    _take(a, 5)
    T._worker_loader_write_state(state, a, 1, base_seq_len=SEQ, base_batch_size=2)
    ref = _loader(shard, batch=4)
    ref.load_state_dict(a.state_dict())
    b = _loader(shard, batch=4)
    assert _restore(state, 0, b, batch=4).startswith("WORKER_LOADER_RESUMED cursor=80")
    assert b.cursor == 80
    assert _same(_take(b, 3), _take(ref, 3))


@pytest.mark.parametrize("mutation", ["rank", "seq", "seed", "sha", "slice", "garbage", "truncated"])
def test_mismatch_or_corruption_falls_back_to_fresh(shard: Path, tmp_path: Path, mutation: str, capsys) -> None:
    state = tmp_path / "w.json"
    a = _loader(shard)
    _take(a, 5)
    T._worker_loader_write_state(state, a, 1, base_seq_len=SEQ, base_batch_size=2)
    other = _loader(shard)
    if mutation == "rank":
        other = _loader(shard, rank=0)
    elif mutation == "seq":
        other = _loader(shard, seq=16)
    elif mutation == "seed":
        other = _loader(shard, epoch_seed=99)
    elif mutation == "sha":
        d = json.loads(state.read_text(encoding="utf-8"))
        d["loader"]["shard_sha256"] = "0" * 64
        state.write_text(json.dumps(d), encoding="utf-8")
    elif mutation == "slice":
        d = json.loads(state.read_text(encoding="utf-8"))
        d["loader"]["shard_start"] += 1
        state.write_text(json.dumps(d), encoding="utf-8")
    elif mutation == "garbage":
        state.write_text("not json {", encoding="utf-8")
    else:
        state.write_text(state.read_text(encoding="utf-8")[:40], encoding="utf-8")
    seq = 16 if mutation == "seq" else SEQ
    line = _restore(state, 0, other, seq=seq)
    assert line.startswith("WORKER_LOADER_FRESH reason=")
    assert other.cursor == 0 and other.epoch == 0
    assert "WARNING: worker loader state not restored" in capsys.readouterr().out


def test_missing_file_is_fresh(shard: Path, tmp_path: Path) -> None:
    b = _loader(shard)
    assert _restore(tmp_path / "absent.json", 0, b).startswith("WORKER_LOADER_FRESH")
    assert b.cursor == 0


def test_start_tokens_skips_exactly(shard: Path, tmp_path: Path) -> None:
    ref = _loader(shard)
    skip = 5 * 2 * SEQ + 3  # not a multiple of seq_len: rounds down to 83 -> 80
    _take(ref, 5)
    expected = _take(ref, 4)
    b = _loader(shard)
    line = _restore(tmp_path / "absent.json", skip, b)
    assert "WORKER_LOADER_FRESH" in line and b.cursor == (skip // SEQ) * SEQ
    assert _same(_take(b, 4), expected)
    # a valid saved state wins over start tokens
    state = tmp_path / "w.json"
    T._worker_loader_write_state(state, b, 2, base_seq_len=SEQ, base_batch_size=2)
    c = _loader(shard)
    assert _restore(state, 100_000, c).startswith("WORKER_LOADER_RESUMED")
    assert c.cursor == b.cursor


def test_start_tokens_wraps_into_next_epoch(shard: Path, tmp_path: Path) -> None:
    ld = _loader(shard, allow_epochs=True)
    n = ld.shard_len
    b = _loader(shard, allow_epochs=True)
    _restore(None, n + 5 * SEQ, b)
    assert b.epoch == 1 and b.cursor == 5 * SEQ and b.tokens_yielded >= n
    ref = _loader(shard, allow_epochs=True)
    ref.load_state_dict({**ref.state_dict(), "cursor": 5 * SEQ, "epoch": 1, "epoch_offset": ref._offset_for_epoch(1)})
    assert _same(_take(b, 3), _take(ref, 3))
    # without --allow-epochs the over-long value is refused and the worker stays fresh
    c = _loader(shard)
    assert "not applied" in _restore(None, n + SEQ, c)
    assert c.cursor == 0 and c.epoch == 0


def test_atomic_write_keeps_old_file_on_failure(shard: Path, tmp_path: Path, monkeypatch, capsys) -> None:
    state = tmp_path / "w.json"
    a = _loader(shard)
    _take(a, 2)
    assert T._worker_loader_write_state(state, a, 1, base_seq_len=SEQ, base_batch_size=2)
    before = state.read_bytes()
    _take(a, 2)

    def boom(src, dst):
        raise OSError("disk full")

    monkeypatch.setattr(os, "replace", boom)
    assert not T._worker_loader_write_state(state, a, 2, base_seq_len=SEQ, base_batch_size=2)
    monkeypatch.undo()
    assert state.read_bytes() == before
    assert [p.name for p in tmp_path.iterdir() if p.suffix == ".tmp" or ".tmp" in p.name] == []
    assert "could not save" in capsys.readouterr().out
    # a failure mid-serialisation leaves the old file too
    monkeypatch.setattr(a, "state_dict", lambda: (_ for _ in ()).throw(RuntimeError("x")))
    assert not T._worker_loader_write_state(state, a, 3, base_seq_len=SEQ, base_batch_size=2)
    assert state.read_bytes() == before
