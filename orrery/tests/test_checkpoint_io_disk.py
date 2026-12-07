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
def test_default_resume_does_not_map_on_windows_and_explicit_mmap_still_works(tmp_path, monkeypatch):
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
    for name, expected in (("nt", False), ("posix", True)):
        monkeypatch.setattr(checkpointing.os, "name", name)
        assert checkpointing._default_mmap() is expected
    monkeypatch.undo()
    monkeypatch.setattr(checkpointing, "load_state_file", spy)
    target = nn.Linear(4, 4)
    checkpointing.load_training_state(info["path"], model=target, tokenizer_dir=common["tokenizer_dir"],
                                      manifest_path=common["manifest_path"])
    assert seen == [os.name != "nt"]
    seen.clear()
    checkpointing.load_training_state(info["path"], model=nn.Linear(4, 4), tokenizer_dir=common["tokenizer_dir"],
                                      manifest_path=common["manifest_path"], mmap=True)
    assert seen == [True]
    assert torch.equal(target.weight, src.weight)
    # an explicitly mapped file does not block the next save from replacing it (torch 2.14 on Windows)
    mapped = real(info["path"], map_location="cpu", mmap=True)
    pointer = Path(info["path"])
    replacement = pointer.with_name("replacement.tmp")
    replacement.write_bytes(b"x")
    os.replace(replacement, pointer)
    assert torch.equal(mapped["model_state_dict"]["weight"], src.weight.detach())
    del mapped
    gc.collect()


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


# --------------------------------------------------------------------------------------
# Review round 2: aliases of this run's own id, junctions, live writers, failed pointer, integrity
# --------------------------------------------------------------------------------------
def _make_junction(link: Path, target: Path) -> None:
    """A real NTFS junction via ``cmd /c mklink /J`` (not a symlink); skips the test elsewhere."""
    if os.name != "nt":
        pytest.skip("junctions exist on Windows only")
    res = subprocess.run(["cmd", "/c", "mklink", "/J", str(link), str(target)], capture_output=True)
    if res.returncode != 0:
        pytest.skip("mklink /J failed here")


def _case_insensitive(tmp_path: Path) -> bool:
    probe = tmp_path / "CaseProbe"
    probe.mkdir()
    return (tmp_path / "caseprobe").exists()


@pytest.mark.parametrize("alias", ["RUNB-0001", "runb-0001.", "runb-0001 "])
def test_a_parent_chain_naming_an_alias_of_this_run_never_prunes_its_own_states(tmp_path, alias):
    if not _case_insensitive(tmp_path):
        pytest.skip("aliases of one directory name need a case-insensitive filesystem")
    state_path, common = _rotator_env(tmp_path)
    parent = checkpointing.CheckpointRotator(state_path, keep_last=3)
    for step in (1, 2):
        parent.save(step=step, tokens_seen=step, **common)
    run_json = parent.run_dir / "run.json"
    meta = json.loads(run_json.read_text(encoding="utf-8"))
    meta["parent"] = {"run_id": alias, "step": 0, "file": "x"}
    run_json.write_text(json.dumps(meta), encoding="utf-8")
    own = checkpointing.CheckpointRotator(
        state_path, keep_last=2, run_id="runb-0001", prune_parent_states=1,
        parent={"run_id": parent.run_id, "step": 2, "file": str(parent.step_path(2))},
    )
    own.save(step=3, tokens_seen=3, **common)
    own.save(step=4, tokens_seen=4, **common)
    assert own._ancestor_run_ids() == [parent.run_id], "an alias of this run's own id is not an ancestor"
    assert [s for s, _ in own.rolling_states()] == [3, 4] and own.step_path(4).is_file()
    assert checkpointing.load_state_file(state_path)["step"] == 4


def test_prune_never_deletes_in_this_runs_directory_even_if_the_ids_lie(tmp_path, monkeypatch):
    state_path, common, first, second = _chain(tmp_path, prune_parent_states=1)
    second.save(step=4, tokens_seen=4, **common)
    second.save(step=5, tokens_seen=5, **common)
    monkeypatch.setattr(second, "_ancestor_run_ids", lambda: [second.run_id, "alias"])
    monkeypatch.setattr(second, "_run_dir_for", lambda rid: second.run_dir)
    assert second.prune_ancestor_states(1) == []
    assert [s for s, _ in second.rolling_states()] == [4, 5]


def test_own_states_beyond_k_are_counted_but_never_deleted(tmp_path):
    state_path, common, first, second = _chain(tmp_path, prune_parent_states=1)
    second = checkpointing.CheckpointRotator(
        state_path, keep_last=3, prune_parent_states=1,
        parent={"run_id": first.run_id, "step": 3, "file": str(first.step_path(3))},
    )
    for step in (4, 5, 6):
        second.save(step=step, tokens_seen=step, **common)
    assert [s for s, _ in second.rolling_states()] == [4, 5, 6]
    assert [s for s, _ in first.rolling_states()] == []


@pytest.mark.parametrize("bad_id", ["..", "a/b", "a\\b", "", ".", "x" * 3 + "\x00"])
def test_run_dir_for_rejects_ids_that_are_not_a_child_of_runs(tmp_path, bad_id):
    state_path, common, first, second = _chain(tmp_path)
    assert second._run_dir_for(bad_id) is None
    assert second._run_dir_for(first.run_id) == first.run_dir


def test_within_helpers_reject_paths_outside_the_base_and_links_inside_it(tmp_path):
    base = tmp_path / "base"
    base.mkdir()
    inside_dir = base / "d"
    inside_dir.mkdir()
    inside_file = inside_dir / "f"
    inside_file.write_bytes(b"x")
    outside_dir = tmp_path / "out"
    outside_dir.mkdir()
    outside_file = outside_dir / "f"
    outside_file.write_bytes(b"x")
    base_resolved = base.resolve()
    assert checkpointing._is_real_dir_within(inside_dir, base_resolved)
    assert checkpointing._is_regular_file_within(inside_file, base_resolved)
    assert not checkpointing._is_real_dir_within(outside_dir, base_resolved)
    assert not checkpointing._is_regular_file_within(outside_file, base_resolved)
    assert not checkpointing._is_real_dir_within(inside_file, base_resolved)
    assert not checkpointing._is_regular_file_within(inside_dir, base_resolved)
    # a junction (not a symlink) is refused even when its target lies inside the base
    junction = base / "j"
    _make_junction(junction, inside_dir)
    try:
        assert not checkpointing._is_real_dir_within(junction, base_resolved)
    finally:
        _unlink_dir_link(junction)


def test_forced_junction_run_dir_and_parent_dir_are_refused(tmp_path):
    state_path, common = _rotator_env(tmp_path)
    root = state_path.parent
    parent = checkpointing.CheckpointRotator(state_path, keep_last=3)
    for step in (1, 2, 3):
        parent.save(step=step, tokens_seen=step, **common)
    dead = _dead_pid()
    outside = tmp_path / "outside_target"
    outside.mkdir()
    states = [outside / f"state.step{n:09d}.pt" for n in (1, 2, 3)]
    tmps = [outside / f"state.step000000009.pt.{dead}-0123abcd.tmp", outside / f"run.json.{dead}-0123abcd.tmp"]
    for f in states + tmps:
        f.write_bytes(b"outside")
        _old(f)
    parked = parent.run_dir.with_name("parked-parent")
    parent.run_dir.rename(parked)
    _make_junction(parent.run_dir, outside)  # a junction in place of the parent's run directory
    own = checkpointing.CheckpointRotator(
        state_path, keep_last=2, prune_parent_states=1,
        parent={"run_id": parent.run_id, "step": 3, "file": str(parked / "state.step000000003.pt")},
    )
    own_junction = own.run_dir  # and one in place of this run's own directory, before it is begun
    own.runs_dir.mkdir(exist_ok=True)
    _make_junction(own_junction, outside)
    try:
        assert own.sweep_orphan_tmp(before=time.time() + 10) == []
        assert own.prune_ancestor_states(1) == []
    finally:
        _unlink_dir_link(own_junction)
        _unlink_dir_link(parent.run_dir)
    assert all(f.read_bytes() == b"outside" for f in states + tmps)
    assert len(list(parked.glob("state.step*.pt"))) == 3


def test_a_junctioned_runs_directory_is_refused(tmp_path):
    state_path, common = _rotator_env(tmp_path)
    root = state_path.parent
    root.mkdir(parents=True)
    dead = _dead_pid()
    outside = tmp_path / "outside_runs"
    (outside / "somerun").mkdir(parents=True)
    victim = outside / "somerun" / f"run.json.{dead}-0123abcd.tmp"
    victim.write_bytes(b"outside")
    _old(victim)
    _make_junction(root / "runs", outside)
    try:
        rot = checkpointing.CheckpointRotator(state_path, run_id="somerun", sweep_orphans=False)
        assert rot.sweep_orphan_tmp(before=time.time() + 10) == []
    finally:
        _unlink_dir_link(root / "runs")
    assert victim.exists()


def test_a_temp_file_of_a_live_other_process_is_kept(tmp_path):
    state_path, common = _rotator_env(tmp_path)
    root = state_path.parent
    rot = checkpointing.CheckpointRotator(state_path, keep_last=2)
    rot.save(step=1, tokens_seen=1, **common)
    sleeper = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"])
    try:
        live = root / f"training_state.pt.{sleeper.pid}-0123abcd.tmp"
        live.write_bytes(b"in flight")
        _old(live)
        assert rot.sweep_orphan_tmp(before=time.time() + 10) == []
        assert live.exists()
    finally:
        sleeper.kill()
        sleeper.wait()
    assert [p.name for p in rot.sweep_orphan_tmp(before=time.time() + 10)] == [live.name], "dead writer: swept"


def test_a_failed_pointer_update_means_no_prune(tmp_path, monkeypatch):
    state_path, common, first, second = _chain(tmp_path, prune_parent_states=1)
    monkeypatch.setattr(second, "point_latest_at", lambda *a, **k: "simulated sharing violation")
    info = second.save(step=4, tokens_seen=4, **common)
    assert "latest_error" in info and "pruned_parent_states" not in info
    assert [s for s, _ in first.rolling_states()] == [1, 2, 3]


def test_prune_requires_a_readable_zip_state_and_the_checker_rejects_damage(tmp_path, monkeypatch):
    state_path, common, first, second = _chain(tmp_path, prune_parent_states=1)
    monkeypatch.setattr(checkpointing, "_state_zip_readable", lambda p: False)
    info = second.save(step=4, tokens_seen=4, **common)
    assert "pruned_parent_states" not in info and [s for s, _ in first.rolling_states()] == [1, 2, 3]
    monkeypatch.undo()
    good = second.step_path(4)
    assert checkpointing._state_zip_readable(good)
    data = good.read_bytes()
    truncated = tmp_path / "trunc.pt"
    truncated.write_bytes(data[: len(data) // 2])
    garbage = tmp_path / "garbage.pt"
    garbage.write_bytes(b"not a zip" * 100)
    assert not checkpointing._state_zip_readable(truncated)
    assert not checkpointing._state_zip_readable(garbage)
    assert not checkpointing._state_zip_readable(tmp_path / "missing.pt")
    second.save(step=5, tokens_seen=5, **common)
    assert [s for s, _ in first.rolling_states()] == []


# --------------------------------------------------------------------------------------
# Round 3: data.pkl damage, hard-linked ancestor state, skipped-prune warning
# --------------------------------------------------------------------------------------
def test_corrupt_data_pkl_with_an_intact_zip_directory_is_not_readable(tmp_path):
    import zipfile

    state_path, common, first, second = _chain(tmp_path)
    good = second.save(step=4, tokens_seen=4, **common)["path"]
    assert checkpointing._state_zip_readable(Path(good))
    with zipfile.ZipFile(good) as z:
        info = next(i for i in z.infolist() if i.filename.endswith("/data.pkl") or i.filename == "data.pkl")
        offset, size = info.header_offset, info.compress_size
    data = bytearray(Path(good).read_bytes())
    name_len, extra_len = int.from_bytes(data[offset + 26:offset + 28], "little"), int.from_bytes(data[offset + 28:offset + 30], "little")
    start = offset + 30 + name_len + extra_len  # local header (its own lengths), then the stored bytes
    for k in range(start, start + min(size, 16)):
        data[k] ^= 0xFF
    bad = tmp_path / "bad_pkl.pt"
    bad.write_bytes(bytes(data))
    with zipfile.ZipFile(bad) as z:  # the directory still parses
        assert z.namelist()
    assert not checkpointing._state_zip_readable(bad)


def test_prune_warns_why_it_was_skipped_when_the_state_fails_the_check(tmp_path, monkeypatch, capsys):
    state_path, common, first, second = _chain(tmp_path, prune_parent_states=1)
    monkeypatch.setattr(checkpointing, "_state_zip_readable", lambda p: False)
    second.save(step=4, tokens_seen=4, **common)
    out = capsys.readouterr().out
    assert "not pruned" in out and "integrity check" in out


def test_an_ancestor_state_that_is_a_hard_link_of_this_runs_state_is_never_unlinked(tmp_path):
    state_path, common, first, second = _chain(tmp_path, prune_parent_states=1)
    second.save(step=4, tokens_seen=4, **common)
    alias = first.run_dir / "state.step000000009.pt"
    try:
        os.link(second.step_path(4), alias)
    except OSError:
        pytest.skip("hard links unavailable")
    # the alias sits in the parent's directory, so only the same-file guard protects this run's data
    removed = second.prune_ancestor_states(1)
    assert alias not in removed and alias.exists()
    assert second.step_path(4).exists()
