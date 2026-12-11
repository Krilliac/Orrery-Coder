"""CPU-only tests for the DiLoCo worker's persistent data cursor (--worker-loader-state / --worker-data-start-tokens)."""
from __future__ import annotations

import json
import os
import secrets
import socket
import sys
import threading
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


# --- wiring through train_lm.main (coordinator + worker loopback, two launches) ---------------------------------------
from orrery.tests.test_asymmetric_diloco import _MICRO_PRESET, _make_mini_env, _tiny_train_argv  # noqa: E402


def _launch_pair(tmp_path: Path, tag: str, data_coord, data_worker, tok_dir, key_file, state: Path, coord_state: Path) -> None:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        port = int(sock.getsockname()[1])
    coord_argv = _tiny_train_argv(
        data_coord, tok_dir, tmp_path / f"c_{tag}",
        "--steps", "4", "--world-size", "2", "--worker-rank", "0", "--worker-weights", "1.0,0.5",
        "--diloco-role", "coordinator", "--diloco-host", "127.0.0.1", "--diloco-port", str(port),
        "--diloco-allowed-peer", "127.0.0.1", "--diloco-secret-file", str(key_file),
        "--diloco-streams", "2", "--diloco-sync-timeout", "15.0", "--diloco-wait-for-worker", "15.0",
        "--sync-every", "2", "--save-state-every", "0", "--worker-loader-state", str(coord_state),
    )
    worker_argv = _tiny_train_argv(
        data_worker, tok_dir, tmp_path / f"w_{tag}",
        "--steps", "2", "--world-size", "2", "--worker-rank", "1", "--worker-weights", "1.0,0.5",
        "--diloco-role", "worker", "--worker-id", "node1-test",
        "--diloco-host", "127.0.0.1", "--diloco-port", str(port),
        "--diloco-secret-file", str(key_file), "--diloco-streams", "2",
        "--diloco-sync-timeout", "15.0", "--sync-every", "2", "--save-state-every", "0",
        "--worker-loader-state", str(state),
    )
    errs: list[BaseException] = []

    def run() -> None:
        try:
            T.main(worker_argv)
        except BaseException as exc:  # noqa: BLE001
            errs.append(exc)

    wt = threading.Thread(target=run)
    wt.start()
    T.main(coord_argv)
    wt.join(timeout=60)
    assert not wt.is_alive()
    assert not errs, errs


def test_worker_cursor_survives_relaunch_through_main(tmp_path: Path, monkeypatch, capsys) -> None:
    monkeypatch.setitem(T.PRESETS, "tiny", dict(_MICRO_PRESET))
    data_coord, tok_dir = _make_mini_env(tmp_path, "c", n_tokens=8192)
    data_worker, _ = _make_mini_env(tmp_path, "w", n_tokens=8192)
    key_file = tmp_path / "pp.key"
    key_file.write_bytes(secrets.token_bytes(32))
    state = tmp_path / "wstate.json"
    coord_state = tmp_path / "cstate.json"
    calls: list[tuple[int, int]] = []  # (step, cursor) of every cursor save, in order
    real_write = T._worker_loader_write_state

    def recording_write(path, loader, step, **kw):
        calls.append((int(step), int(loader.cursor)))
        return real_write(path, loader, step, **kw)

    monkeypatch.setattr(T, "_worker_loader_write_state", recording_write)

    _launch_pair(tmp_path, "1", data_coord, data_worker, tok_dir, key_file, state, coord_state)
    out1 = capsys.readouterr().out
    assert "WORKER_LOADER_FRESH" in out1
    assert state.exists(), "the worker did not write its cursor"
    assert not coord_state.exists(), "the coordinator wrote a worker cursor"
    assert "only apply to --diloco-role worker" in out1  # the coordinator was told the flag is ignored
    s1 = json.loads(state.read_text(encoding="utf-8"))
    assert s1["loader"]["cursor"] == 2 * 2 * 16
    # The post-sync save (the only record that survives a hard kill) must run in addition to the exit save.
    assert len(calls) >= 2, f"expected a post-sync save and an exit save, got {calls}"
    # A coordinator-driven extra sync can add an earlier save; the sync at step 2 must precede the final exit save.
    assert (2, 64) in calls[:-1], calls
    calls.clear()

    _launch_pair(tmp_path, "2", data_coord, data_worker, tok_dir, key_file, state, coord_state)
    out2 = capsys.readouterr().out
    assert "WORKER_LOADER_RESUMED cursor=64" in out2
    s2 = json.loads(state.read_text(encoding="utf-8"))
    assert s2["loader"]["cursor"] == 128
    assert not coord_state.exists()
    assert list(tmp_path.glob("*.tmp")) == []


def test_rejected_state_is_kept_and_signal_is_not_swallowed(shard: Path, tmp_path: Path) -> None:
    state = tmp_path / "w.json"
    a = _loader(shard)
    _take(a, 3)
    T._worker_loader_write_state(state, a, 1, base_seq_len=SEQ, base_batch_size=2)
    original = state.read_bytes()
    b = _loader(shard, epoch_seed=7)
    assert _restore(state, 0, b).startswith("WORKER_LOADER_FRESH")
    assert (tmp_path / "w.json.rejected").read_bytes() == original
    a.state_dict = lambda: (_ for _ in ()).throw(T._GracefulTermSignal(15))  # type: ignore[method-assign]
    with pytest.raises(T._GracefulTermSignal):
        T._worker_loader_write_state(state, a, 2, base_seq_len=SEQ, base_batch_size=2)
    assert state.read_bytes() == original


# --- doc_shuffle (the Node1 configuration) ------------------------------------------------------------------------------
def _ds_shard(tmp_path: Path) -> Path:
    rng = np.random.default_rng(0)
    toks = rng.integers(20, 30000, size=20000).astype(np.uint16)
    pos = np.cumsum(rng.integers(5, 60, size=2000))
    toks[pos[pos < 20000]] = 1
    p = tmp_path / "ds_train_000.bin"
    toks.tofile(p)
    return p


def _ds_loader(p: Path, **kw) -> PinnedShardLoader:
    return PinnedShardLoader(
        [p], seq_len=SEQ, batch_size=2, worker_rank=1, world_size=2, pin_memory=False,
        worker_weights=(0.7, 0.3), doc_shuffle=True, **kw,
    )


@pytest.mark.parametrize("pre", [5, 3])
def test_doc_shuffle_restore_across_epoch_wrap(tmp_path: Path, pre: int) -> None:
    p = _ds_shard(tmp_path)
    st = tmp_path / "s.json"
    a = _ds_loader(p, allow_epochs=True)
    per_epoch = a.shard_len // (2 * SEQ)
    _take(a, per_epoch + pre)
    assert a.epoch == 1
    assert T._worker_loader_write_state(st, a, 9, base_seq_len=SEQ, base_batch_size=2)
    expected = _take(a, per_epoch + 4)  # runs through the next wrap
    b = _ds_loader(p, allow_epochs=True)
    assert _restore(st, 0, b).startswith("WORKER_LOADER_RESUMED")
    assert _same(_take(b, per_epoch + 4), expected)


def test_doc_shuffle_start_tokens_matches_sequential_read(tmp_path: Path) -> None:
    p = _ds_shard(tmp_path)
    a = _ds_loader(p, allow_epochs=True)
    batches = a.shard_len // (2 * SEQ) + 7
    _take(a, batches)
    expected = _take(a, 5)
    b = _ds_loader(p, allow_epochs=True)
    _restore(None, batches * 2 * SEQ, b)
    assert _same(_take(b, 5), expected)
