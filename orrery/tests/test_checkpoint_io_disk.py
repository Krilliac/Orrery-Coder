"""Checkpoint IO and disk housekeeping (O04-01, O04-02, O04-04). CPU-only, tiny models, temp dirs.

Covers: saving device weights without a full host copy (tensor-identical files), memory-mapped resume on
Windows, the orphaned temp-file sweep, opt-in pruning of parent-run states (both confined to the state root,
links and junctions never followed), and the run-identity check of the ``latest`` fallback.
"""
from __future__ import annotations

import gc
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest
import torch
from torch import nn

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

import orrery.checkpointing as checkpointing  # noqa: E402
from orrery.tests.test_review_fixes import _rotator_env  # noqa: E402


def _dead_pid() -> int:
    proc = subprocess.Popen([sys.executable, "-c", "pass"])
    proc.wait()
    return proc.pid


def _old(path: Path, age: float = 3600.0) -> Path:
    t = time.time() - age
    os.utime(path, (t, t))
    return path


def _make_link(link: Path, target: Path) -> bool:
    """Directory symlink, else a Windows junction; False if neither can be made here."""
    try:
        os.symlink(target, link, target_is_directory=True)
        return True
    except (OSError, NotImplementedError):
        pass
    if os.name == "nt":
        res = subprocess.run(["cmd", "/c", "mklink", "/J", str(link), str(target)], capture_output=True)
        return res.returncode == 0
    return False


# --------------------------------------------------------------------------------------
# O04-01: save without the full host copy
# --------------------------------------------------------------------------------------
class _FakeDeviceTensor:
    """Stands in for a CUDA tensor: ``.cpu()`` is the host copy the streaming save must not make."""

    def __init__(self, calls: list[str]) -> None:
        self.calls = calls
        self.device = torch.device("cuda", 0)

    def detach(self):
        return self

    def cpu(self):
        self.calls.append("cpu")
        return torch.zeros(1)


class _FakeModel(nn.Module):
    def __init__(self, calls: list[str]) -> None:
        super().__init__()
        self._fake = _FakeDeviceTensor(calls)

    def state_dict(self, *a, **k):  # noqa: D401
        return {"w": self._fake}


def test_streaming_save_keeps_cuda_tensors_on_device_until_torch_save_and_old_path_copies():
    calls: list[str] = []
    model = _FakeModel(calls)
    out = checkpointing._model_state_for_save(model, stream_device_weights=True)
    assert out["w"] is model._fake and calls == [], "streaming must not make a host copy of device weights"
    checkpointing._model_state_for_save(model, stream_device_weights=False)
    assert calls == ["cpu"], "the old path copies every device tensor to host"


def test_torch_save_copies_one_storage_at_a_time():
    """Documents the mechanism the streaming save relies on: torch.save moves each non-CPU storage to host itself."""
    import inspect

    src = inspect.getsource(torch.serialization._save)
    assert 'storage.device.type != "cpu"' in src and "storage.cpu()" in src


def test_streamed_and_host_copy_saves_hold_identical_tensors(tmp_path):
    state_path, common = _rotator_env(tmp_path)
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(8, 16), nn.LayerNorm(16), nn.Linear(16, 4))
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    model(torch.randn(3, 8)).sum().backward()
    opt.step()
    common = {**common, "model": model, "optimizer": opt}
    rng = checkpointing.capture_rng_state()
    kw = dict(tokens_seen=7, rng_state=rng)
    a = checkpointing.save_training_state(tmp_path / "a.pt", step=7, stream_device_weights=True, **kw, **common)
    b = checkpointing.save_training_state(tmp_path / "b.pt", step=7, stream_device_weights=False, **kw, **common)
    pa = checkpointing.load_state_file(a["path"], map_location="cpu")
    pb = checkpointing.load_state_file(b["path"], map_location="cpu")
    assert set(pa["model_state_dict"]) == set(pb["model_state_dict"]) and pa["model_state_dict"]
    for key, tensor in pa["model_state_dict"].items():
        other = pb["model_state_dict"][key]
        assert tensor.dtype == other.dtype and tensor.shape == other.shape and torch.equal(tensor, other), key
        assert tensor.device.type == "cpu"
    # on CPU the two paths are byte-identical too (nothing is copied either way)
    assert (tmp_path / "a.pt").read_bytes() == (tmp_path / "b.pt").read_bytes()
    target = nn.Sequential(nn.Linear(8, 16), nn.LayerNorm(16), nn.Linear(16, 4))
    checkpointing.load_training_state(a["path"], model=target, tokenizer_dir=common["tokenizer_dir"],
                                      manifest_path=common["manifest_path"])
    for p, q in zip(model.parameters(), target.parameters()):
        assert torch.equal(p, q)


# --------------------------------------------------------------------------------------
# O04-01: memory-mapped resume on Windows
# --------------------------------------------------------------------------------------
def test_default_resume_maps_the_file_with_the_scoped_loader_and_leaves_the_file_replaceable(tmp_path, monkeypatch):
    state_path, common = _rotator_env(tmp_path)
    src = nn.Linear(4, 4)
    rot = checkpointing.CheckpointRotator(state_path, keep_last=2)
    info = rot.save(step=3, tokens_seen=3, **{**common, "model": src})
    seen: list[object] = []
    real = checkpointing.load_state_file

    def spy(path, **kw):
        seen.append(kw.get("mmap"))
        return real(path, **kw)

    monkeypatch.setattr(checkpointing, "load_state_file", spy)
    target = nn.Linear(4, 4)
    checkpointing.load_training_state(info["path"], model=target, tokenizer_dir=common["tokenizer_dir"],
                                      manifest_path=common["manifest_path"])
    assert seen == [True], "mapped by default wherever torch has the scoped safe_globals loader (also on Windows)"
    assert torch.equal(target.weight, src.weight)
    # the mapped file does not block the next save from replacing or deleting it (verified on Windows, torch 2.14)
    mapped = real(info["path"], map_location="cpu", mmap=True)
    pointer = Path(info["path"])
    replacement = pointer.with_name("replacement.tmp")
    replacement.write_bytes(b"x")
    os.replace(replacement, pointer)
    assert torch.equal(mapped["model_state_dict"]["weight"], src.weight.detach())
    del mapped
    gc.collect()


def test_default_mmap_is_off_on_windows_only_for_the_unverified_torch24_reader(monkeypatch):
    monkeypatch.setattr(checkpointing.os, "name", "nt")
    assert checkpointing._default_mmap() == hasattr(torch.serialization, "safe_globals")
    monkeypatch.setattr(torch.serialization, "safe_globals", None, raising=False)
    monkeypatch.delattr(torch.serialization, "safe_globals")
    assert checkpointing._default_mmap() is False
    monkeypatch.setattr(checkpointing.os, "name", "posix")
    assert checkpointing._default_mmap() is True


# --------------------------------------------------------------------------------------
# O04-02: orphaned temp sweep
# --------------------------------------------------------------------------------------
def test_begin_run_sweeps_orphaned_tmp_files_of_dead_writers_only(tmp_path):
    state_path, common = _rotator_env(tmp_path)
    root = state_path.parent
    first = checkpointing.CheckpointRotator(state_path, keep_last=2)
    first.save(step=1, tokens_seen=1, **common)
    dead = _dead_pid()
    orphans = [
        root / f"training_state.pt.{dead}-0123abcd.tmp",
        root / f"latest.json.{dead}-0123abcd.tmp",
        first.run_dir / f"state.step000000002.pt.{dead}-0123abcd.tmp",
        first.run_dir / f"milestone-final.pt.{dead}-0123abcd.tmp",
    ]
    for o in orphans:
        o.write_bytes(b"partial")
        _old(o)
    keep = {
        "fresh": root / f"training_state.pt.{dead}-aaaaaaaa.tmp",  # newer than the process start
        "live_pid": root / f"training_state.pt.{os.getpid()}-bbbbbbbb.tmp",  # writer still running
        "other_name": root / f"notes.txt.{dead}-cccccccc.tmp",  # not a name this module makes
        "bad_tail": root / f"training_state.pt.{dead}-zz.tmp",
    }
    for path in keep.values():
        path.write_bytes(b"x")
    real_state = first.step_path(1)
    _old(keep["live_pid"]); _old(keep["other_name"]); _old(keep["bad_tail"])
    outside = tmp_path / "elsewhere"
    outside.mkdir()
    victim = outside / f"training_state.pt.{dead}-0123abcd.tmp"
    victim.write_bytes(b"not ours")
    _old(victim)
    second = checkpointing.CheckpointRotator(
        state_path, keep_last=2, parent={"run_id": first.run_id, "step": 1, "file": str(first.step_path(1))}
    )
    removed = second.sweep_orphan_tmp(before=time.time() - 60)  # the orphans are 1 h old, "fresh" is new
    assert {p.name for p in removed} == {p.name for p in orphans}
    for o in orphans:
        assert not o.exists()
    for path in keep.values():
        assert path.exists(), path
    assert victim.exists(), "a file outside the state root is never touched"
    assert real_state.exists(), "real state files are never matched"


def test_begin_run_runs_the_sweep_automatically_and_can_be_turned_off(tmp_path):
    state_path, common = _rotator_env(tmp_path)
    root = state_path.parent
    root.mkdir(parents=True)
    dead = _dead_pid()
    orphan = root / f"training_state.pt.{dead}-0123abcd.tmp"
    orphan.write_bytes(b"partial")
    _old(orphan)
    checkpointing.CheckpointRotator(state_path, sweep_orphans=False).begin_run()
    assert orphan.exists()
    checkpointing.CheckpointRotator(state_path).begin_run()
    assert not orphan.exists()


def test_sweep_never_follows_a_link_or_junction_and_never_deletes_through_one(tmp_path):
    state_path, common = _rotator_env(tmp_path)
    root = state_path.parent
    first = checkpointing.CheckpointRotator(state_path, keep_last=2)
    first.save(step=1, tokens_seen=1, **common)
    dead = _dead_pid()
    outside = tmp_path / "outside_run"
    outside.mkdir()
    victim = outside / f"state.step000000009.pt.{dead}-0123abcd.tmp"
    victim.write_bytes(b"outside")
    _old(victim)
    # the parent's run directory replaced by a link to a directory outside the root
    moved = first.run_dir.with_name(first.run_id + "-real")
    first.run_dir.rename(moved)
    if not _make_link(first.run_dir, outside):
        pytest.skip("neither symlinks nor junctions can be created here")
    second = checkpointing.CheckpointRotator(
        state_path, keep_last=2, parent={"run_id": first.run_id, "step": 1, "file": str(moved / "x.pt")}
    )
    try:
        assert second.sweep_orphan_tmp(before=time.time() + 10) == []
        assert victim.exists(), "the sweep followed a linked run directory out of the root"
    finally:
        _unlink_dir_link(first.run_dir)
    # a temp file that is itself a symlink to a file outside the root is skipped, and its target survives
    target_file = tmp_path / "outside_file.bin"
    target_file.write_bytes(b"keep me")
    link_name = root / f"training_state.pt.{dead}-0123abcd.tmp"
    try:
        os.symlink(target_file, link_name)
    except (OSError, NotImplementedError):
        link_name = None
    if link_name is not None:
        assert second.sweep_orphan_tmp(before=time.time() + 10) == []
        assert target_file.read_bytes() == b"keep me" and os.path.lexists(link_name)


def _unlink_dir_link(path: Path) -> None:
    """Remove a directory symlink or junction without touching what it points at."""
    try:
        os.rmdir(path)
    except OSError:
        try:
            os.unlink(path)
        except OSError:
            pass


# --------------------------------------------------------------------------------------
# O04-02: opt-in pruning of parent-run states
# --------------------------------------------------------------------------------------
def _chain(tmp_path, **second_kwargs):
    state_path, common = _rotator_env(tmp_path)
    first = checkpointing.CheckpointRotator(state_path, keep_last=3)
    for step in (1, 2, 3):
        first.save(step=step, tokens_seen=step, milestone="m1" if step == 1 else None, **common)
    second = checkpointing.CheckpointRotator(
        state_path, keep_last=2,
        parent={"run_id": first.run_id, "step": 3, "file": str(first.step_path(3))}, **second_kwargs,
    )
    return state_path, common, first, second


def test_parent_state_pruning_is_off_by_default(tmp_path):
    state_path, common, first, second = _chain(tmp_path)
    second.save(step=4, tokens_seen=4, **common)
    assert [s for s, _ in first.rolling_states()] == [1, 2, 3]


def test_parent_state_pruning_keeps_the_newest_k_across_the_chain_and_all_milestones(tmp_path):
    state_path, common, first, second = _chain(tmp_path, prune_parent_states=3)
    info = second.save(step=4, tokens_seen=4, **common)
    # chain newest first: own 4, parent 3, parent 2, parent 1 -> keep 4, 3, 2
    assert [s for s, _ in first.rolling_states()] == [2, 3]
    assert [Path(p).name for p in info["pruned_parent_states"]] == ["state.step000000001.pt"]
    assert (first.run_dir / "milestone-m1.pt").is_file() and (first.run_dir / "run.json").is_file()
    second.save(step=5, tokens_seen=5, **common)
    assert [s for s, _ in first.rolling_states()] == [3], "own 5, 4 and the parent's newest 3 remain"
    assert [s for s, _ in second.rolling_states()] == [4, 5]
    assert checkpointing.load_state_file(state_path)["step"] == 5


def test_pruning_walks_the_whole_resume_chain(tmp_path):
    state_path, common, first, second = _chain(tmp_path)
    second.save(step=4, tokens_seen=4, **common)
    third = checkpointing.CheckpointRotator(
        state_path, keep_last=1, prune_parent_states=2,
        parent={"run_id": second.run_id, "step": 4, "file": str(second.step_path(4))},
    )
    third.save(step=5, tokens_seen=5, **common)
    assert [s for s, _ in third.rolling_states()] == [5]
    assert [s for s, _ in second.rolling_states()] == [4]
    assert [s for s, _ in first.rolling_states()] == [], "the grandparent's states are older than the newest 2"
    assert (first.run_dir / "milestone-m1.pt").is_file()


def test_pruning_never_touches_files_outside_the_root_or_behind_links(tmp_path):
    state_path, common, first, second = _chain(tmp_path, prune_parent_states=1)
    outside = tmp_path / "outside_states"
    outside.mkdir()
    bystander = outside / "state.step000000001.pt"
    bystander.write_bytes(b"outside")
    # a state of the parent run that is a symlink to a file outside the root
    link = first.run_dir / "state.step000000007.pt"
    try:
        os.symlink(bystander, link)
    except (OSError, NotImplementedError):
        link = None
    second.save(step=4, tokens_seen=4, **common)
    assert bystander.read_bytes() == b"outside"
    if link is not None:
        assert os.path.lexists(link), "a symlinked state file is skipped, not followed or removed"
    assert [s for s, _ in first.rolling_states() if not (link is not None and s == 7)] == []


def test_pruning_does_not_follow_a_linked_parent_directory(tmp_path):
    state_path, common, first, second = _chain(tmp_path, prune_parent_states=1)
    outside = tmp_path / "outside_run"
    outside.mkdir()
    victims = [outside / f"state.step{n:09d}.pt" for n in (1, 2, 3)]
    for v in victims:
        v.write_bytes(b"outside")
    moved = first.run_dir.with_name("parked")
    first.run_dir.rename(moved)
    if not _make_link(first.run_dir, outside):
        first.run_dir.with_name("parked").rename(first.run_dir)
        pytest.skip("neither symlinks nor junctions can be created here")
    try:
        second.save(step=4, tokens_seen=4, **common)
        assert all(v.read_bytes() == b"outside" for v in victims)
        assert len(list(moved.glob("state.step*.pt"))) == 3, "the real directory behind the link was not pruned either"
    finally:
        _unlink_dir_link(first.run_dir)


def test_prune_parent_states_rejects_a_value_below_one(tmp_path):
    state_path, _ = _rotator_env(tmp_path)
    with pytest.raises(ValueError):
        checkpointing.CheckpointRotator(state_path, prune_parent_states=0)


# --------------------------------------------------------------------------------------
# O04-04: the ``latest`` fallback to a stray training_state.pt checks run identity
# --------------------------------------------------------------------------------------
def _save_run(state_path, common, step):
    rot = checkpointing.CheckpointRotator(state_path, keep_last=2)
    rot.save(step=step, tokens_seen=step, **common)
    return rot


def test_latest_with_a_missing_target_refuses_a_pointer_of_another_run(tmp_path):
    state_path, common = _rotator_env(tmp_path)
    root = state_path.parent
    run_a = _save_run(state_path, common, 1)
    a_file = run_a.step_path(1)
    run_b = _save_run(state_path, common, 5)  # the pointer now holds run B's state
    assert checkpointing.load_state_file(state_path)["extra"]["run_id"] == run_b.run_id
    (root / "latest.json").write_text(
        json.dumps({"run_id": run_a.run_id, "step": 1, "path": a_file.relative_to(root).as_posix()}), encoding="utf-8"
    )
    a_file.unlink()
    with pytest.raises(ValueError, match="wrong trajectory"):
        checkpointing.resolve_resume_target("latest", state_path)


def test_latest_with_a_missing_target_still_falls_back_to_the_pointer_of_the_same_run(tmp_path):
    state_path, common = _rotator_env(tmp_path)
    root = state_path.parent
    run_b = _save_run(state_path, common, 5)
    b_file = run_b.step_path(5)
    b_file.unlink()  # the pointer is a hard link, so its bytes are intact and carry run B's id
    got = checkpointing.resolve_resume_target("latest", state_path)
    assert got == state_path and checkpointing.load_state_file(got)["step"] == 5
    # a latest.json without run_id (older layout) keeps the old behaviour
    (root / "latest.json").write_text(json.dumps({"step": 5, "path": "runs/gone/state.step000000005.pt"}), encoding="utf-8")
    assert checkpointing.resolve_resume_target("latest", state_path) == state_path
