"""Follow-up fixes to checkpoint pointers and resume bookkeeping (review of the run-identity change).

CPU-only and synthetic.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

import orrery.checkpointing as checkpointing  # noqa: E402
import orrery.train_lm as train_lm  # noqa: E402
from orrery.tests.test_review_fixes import _rotator_env  # noqa: E402
from orrery.tests.test_run_identity import _deny_pointer_replace, _find_one  # noqa: E402
from orrery.tests.test_training_fixes import _load_state, _read_jsonl, run_env  # noqa: E402,F401


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _no_links(monkeypatch):
    def no_links(s, d, *a, **k):
        raise OSError(1, "simulated: filesystem without hard links")

    monkeypatch.setattr(os, "link", no_links)


# 1. temp file of the pointer: unique, exclusive, never copied onto an existing path ---------------
def test_link_failure_with_existing_temp_never_writes_onto_it(tmp_path, monkeypatch):
    src = tmp_path / "src.pt"
    src.write_bytes(b"SOURCE" * 100)
    dst = tmp_path / "training_state.pt"
    other = {}

    def racing_link(s, d, *a, **k):
        Path(d).write_bytes(b"ANOTHER RUN STATE")  # a concurrent process created (and linked) it first
        other["path"] = Path(d)
        raise FileExistsError(17, "exists")

    monkeypatch.setattr(os, "link", racing_link)
    with pytest.raises(FileExistsError):
        checkpointing.CheckpointRotator._link_or_copy(src, dst)
    assert other["path"].read_bytes() == b"ANOTHER RUN STATE", "a file of another process was overwritten"
    assert not dst.exists()


def test_link_or_copy_temp_names_are_unique_and_cleaned_up(tmp_path, monkeypatch):
    src = tmp_path / "src.pt"
    src.write_bytes(b"x" * 64)
    dst = tmp_path / "training_state.pt"
    names = []
    real_link = os.link

    def spy(s, d, *a, **k):
        names.append(Path(d).name)
        return real_link(s, d, *a, **k)

    monkeypatch.setattr(os, "link", spy)
    checkpointing.CheckpointRotator._link_or_copy(src, dst)
    checkpointing.CheckpointRotator._link_or_copy(src, dst)
    assert len(set(names)) == 2 and all(n != "training_state.pt.tmp" for n in names)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["src.pt", "training_state.pt"]


def test_copy_fallback_still_used_for_other_link_errors(tmp_path, monkeypatch):
    src = tmp_path / "src.pt"
    src.write_bytes(b"y" * 64)
    dst = tmp_path / "training_state.pt"
    _no_links(monkeypatch)
    checkpointing.CheckpointRotator._link_or_copy(src, dst)
    assert dst.read_bytes() == src.read_bytes() and os.stat(dst).st_nlink == 1
    assert sorted(p.name for p in tmp_path.iterdir()) == ["src.pt", "training_state.pt"]


# 2. `latest` resolves to the newer of latest.json and the pointer --------------------------------
def test_latest_prefers_newer_pointer_over_stale_latest_json(tmp_path):
    state_path, common = _rotator_env(tmp_path)
    rot = checkpointing.CheckpointRotator(state_path, keep_last=3)
    first = Path(rot.save(step=1, tokens_seen=1, **common)["path"])
    rot.save(step=2, tokens_seen=2, **common)
    # latest.json could not be written on the last save while the pointer replace succeeded.
    (state_path.parent / "latest.json").write_text(
        json.dumps({"run_id": rot.run_id, "step": 1, "path": f"runs/{rot.run_id}/{first.name}"}), encoding="utf-8"
    )
    target = checkpointing.resolve_resume_target("latest", state_path)
    assert _load_state(target)["step"] == 2


def test_latest_keeps_latest_json_when_it_is_newer(tmp_path, monkeypatch):
    state_path, common = _rotator_env(tmp_path)
    rot = checkpointing.CheckpointRotator(state_path, keep_last=3)
    rot.save(step=1, tokens_seen=1, **common)
    with monkeypatch.context() as m:
        _deny_pointer_replace(m)
        info = rot.save(step=2, tokens_seen=2, **common)
    assert "latest_error" in info
    assert checkpointing.resolve_resume_target("latest", state_path) == Path(info["path"])


def test_pointer_is_not_replaced_when_latest_json_failed(tmp_path, monkeypatch):
    state_path, common = _rotator_env(tmp_path)
    rot = checkpointing.CheckpointRotator(state_path, keep_last=3)
    rot.save(step=1, tokens_seen=1, **common)
    real = checkpointing._write_json_atomic

    def fail_latest(path, payload):
        if Path(path).name == "latest.json":
            raise PermissionError(13, "simulated: latest.json locked")
        return real(path, payload)

    monkeypatch.setattr(checkpointing, "_write_json_atomic", fail_latest)
    info = rot.save(step=2, tokens_seen=2, **common)
    assert "latest_error" in info
    assert _load_state(state_path)["step"] == 1, "the pointer moved although latest.json could not be updated"
    assert _load_state(checkpointing.resolve_resume_target("latest", state_path))["step"] == 1


# 3. parent.file never names the pointer ---------------------------------------------------------
def test_resume_from_pointer_records_the_real_run_file(run_env):
    out = run_env["out"]
    first = train_lm.main(run_env["argv"]("--steps", "3", "--save-state-every", "1"))
    train_lm.main(run_env["argv"]("--steps", "5", "--save-state-every", "1", "--allow-resume-mismatch", "--resume-state", str(out / "training_state.pt")))
    start = [r for r in _read_jsonl(out / "metrics.jsonl") if r.get("event") == "run_start"][-1]
    recorded = Path(start["parent"]["file"])
    assert recorded.name != "training_state.pt"
    assert recorded.resolve().parent == (out / "runs" / first["run_id"]).resolve()
    assert recorded.name == "state.step000000003.pt"


def test_parent_record_of_unknown_pointer_has_path_and_sha256(tmp_path):
    state_path, common = _rotator_env(tmp_path)
    scratch = checkpointing.CheckpointRotator(tmp_path / "scratch" / "training_state.pt")
    lone = Path(scratch.save(step=7, tokens_seen=7, **common)["path"]).read_bytes()
    state_path.parent.mkdir(parents=True)
    state_path.write_bytes(lone)
    record = checkpointing.resume_parent_file(state_path, state_path, "no-such-run")
    assert Path(record["file"]) == state_path.resolve()
    assert record["file_sha256"] == hashlib.sha256(lone).hexdigest()


def test_parent_record_of_copy_pointer_finds_the_run_file(tmp_path, monkeypatch):
    state_path, common = _rotator_env(tmp_path)
    _no_links(monkeypatch)
    rot = checkpointing.CheckpointRotator(state_path, keep_last=2)
    info = rot.save(step=4, tokens_seen=4, **common)
    record = checkpointing.resume_parent_file(state_path, state_path, rot.run_id)
    assert Path(record["file"]) == Path(info["path"]) and "file_sha256" not in record
    explicit = checkpointing.resume_parent_file(Path(info["path"]), state_path, rot.run_id)
    assert Path(explicit["file"]) == Path(info["path"]).resolve() and "file_sha256" not in explicit


# 5. --keep-last validated by argparse ----------------------------------------------------------
@pytest.mark.parametrize("bad", ["0", "-3"])
def test_keep_last_below_one_fails_before_anything_loads(run_env, bad, capsys, monkeypatch):
    def boom(*a, **k):
        raise AssertionError("tokenizer/model loading started")

    monkeypatch.setattr(train_lm, "build_or_load_tokenizer", boom)
    with pytest.raises(SystemExit):
        train_lm.main(run_env["argv"]("--keep-last", bad, "--save-state-every", "1"))
    assert "--keep-last" in capsys.readouterr().err
    assert not run_env["out"].exists()


# 6. a resumed run with saving off leaves the pointer pair alone ------------------------------------
def test_resume_with_saving_off_does_not_repoint_or_rename(run_env):
    out = run_env["out"]
    train_lm.main(run_env["argv"]("--steps", "6", "--save-state-every", "1", "--milestone-every", "2"))
    older = _find_one(out, "*milestone-step000000002.pt")
    latest_before = (out / "latest.json").read_bytes()
    # make the pointer a lone single-link file, which a re-point would rename aside
    data = (out / "training_state.pt").read_bytes()
    (out / "training_state.pt").unlink()
    (out / "training_state.pt").write_bytes(data)
    pointer_sha = _sha(out / "training_state.pt")
    train_lm.main(
        run_env["argv"]("--steps", "4", "--save-state-every", "0", "--save-every-minutes", "0", "--allow-resume-mismatch", "--resume-state", str(older))
    )
    assert (out / "latest.json").read_bytes() == latest_before
    assert _sha(out / "training_state.pt") == pointer_sha and _load_state(out / "training_state.pt")["step"] == 6
    assert not list(out.glob("*preserved*")), "a resumed run that saves nothing set the pointer aside"


# 7. warnings of point_latest_at survive a closed stdout -----------------------------------------------
class _ClosedStdout:
    def write(self, *_a):
        raise ValueError("I/O operation on closed file.")

    def flush(self):
        raise ValueError("I/O operation on closed file.")


def test_pointer_warning_with_closed_stdout_does_not_raise(tmp_path, monkeypatch):
    state_path, common = _rotator_env(tmp_path)
    rot = checkpointing.CheckpointRotator(state_path, keep_last=2)
    rot.save(step=1, tokens_seen=1, **common)
    _deny_pointer_replace(monkeypatch)
    monkeypatch.setattr(sys, "stdout", _ClosedStdout())
    info = rot.save(step=2, tokens_seen=2, **common)
    assert "PermissionError" in info["latest_error"]


def test_preserved_note_with_closed_stdout_does_not_raise(tmp_path, monkeypatch):
    state_path, common = _rotator_env(tmp_path)
    scratch = checkpointing.CheckpointRotator(tmp_path / "scratch" / "training_state.pt")
    lone = Path(scratch.save(step=7, tokens_seen=7, **common)["path"]).read_bytes()
    state_path.parent.mkdir(parents=True)
    state_path.write_bytes(lone)
    monkeypatch.setattr(sys, "stdout", _ClosedStdout())
    info = checkpointing.CheckpointRotator(state_path).save(step=1, tokens_seen=1, **common)
    assert "latest_error" not in info
    assert len(list(state_path.parent.glob("*preserved*"))) == 1


# 8. rolling files that fail to delete are retried; copy mode keeps no extra files ---------------------
def test_undeletable_rolling_file_is_retried_on_later_saves(tmp_path, monkeypatch):
    state_path, common = _rotator_env(tmp_path)
    rot = checkpointing.CheckpointRotator(state_path, keep_last=1)
    rot.save(step=1, tokens_seen=1, **common)
    stuck = rot.step_path(1)
    real_unlink = Path.unlink
    state = {"deny": True}

    def unlink(self, *a, **k):
        if self == stuck and state["deny"]:
            raise PermissionError(13, "simulated: file open elsewhere")
        return real_unlink(self, *a, **k)

    monkeypatch.setattr(Path, "unlink", unlink)
    rot.save(step=2, tokens_seen=2, **common)
    assert stuck.exists()
    state["deny"] = False
    rot.save(step=3, tokens_seen=3, **common)
    assert sorted(p.name for p in rot.run_dir.glob("state.step*.pt")) == ["state.step000000003.pt"]


def test_copy_mode_pointer_failures_leave_no_preserved_files(tmp_path, monkeypatch):
    state_path, common = _rotator_env(tmp_path)
    root = state_path.parent
    _no_links(monkeypatch)
    rot = checkpointing.CheckpointRotator(state_path, keep_last=1)
    rot.save(step=1, tokens_seen=1, extra={"history": list(range(10))}, **common)
    with monkeypatch.context() as m:
        _deny_pointer_replace(m)
        rot.save(step=2, tokens_seen=2, extra={"history": list(range(2000))}, **common)
    for step in (3, 4):
        info = rot.save(step=step, tokens_seen=step, extra={"history": list(range(step * 3000))}, **common)
        assert "latest_error" not in info
    assert _load_state(state_path)["step"] == 4
    assert not list(root.glob("*preserved*")), "a pointer that is a known copy of a run state was set aside"


def test_copy_pointer_of_another_process_is_recognised_by_content(tmp_path, monkeypatch):
    """A new object (new process) finds the pointer is a copy of a state that is still in some run directory."""
    state_path, common = _rotator_env(tmp_path)
    _no_links(monkeypatch)
    first = checkpointing.CheckpointRotator(state_path, keep_last=2)
    first.save(step=1, tokens_seen=1, extra={"history": list(range(10))}, **common)
    (state_path.parent / "latest.json").unlink()  # only the content check can recognise the pointer now
    second = checkpointing.CheckpointRotator(state_path, keep_last=2)
    second.save(step=2, tokens_seen=2, extra={"history": list(range(5000))}, **common)
    assert not list(state_path.parent.glob("*preserved*"))


# 9. Audit regression tests: cross-run latest, same-size lone pointer, unique json/ckpt temps, self-delete & begin_run cleanup
def test_latest_never_jumps_back_to_higher_step_abandoned_run(tmp_path, monkeypatch):
    """When latest.json moves to a new run at a lower step and the pointer stays locked on an older higher-step run,
    resolve_resume_target('latest') must stay on the new run, not jump back to the abandoned run."""
    state_path, common = _rotator_env(tmp_path)
    run_a = checkpointing.CheckpointRotator(state_path, keep_last=2)
    run_a.save(step=20, tokens_seen=20, **common)
    assert _load_state(state_path)["step"] == 20

    # New run (e.g. branched from an older milestone or --new-run) saves step 6 while training_state.pt is locked.
    run_b = checkpointing.CheckpointRotator(state_path, keep_last=2)
    with monkeypatch.context() as m:
        _deny_pointer_replace(m)
        info = run_b.save(step=6, tokens_seen=6, **common)
    assert "latest_error" in info
    assert _load_state(state_path)["step"] == 20
    target = checkpointing.resolve_resume_target("latest", state_path)
    assert target == Path(info["path"]) and _load_state(target)["extra"]["run_id"] == run_b.run_id


def test_same_size_lone_pointer_with_different_bytes_is_preserved(tmp_path, monkeypatch):
    """A single-link pointer whose byte size matches latest.json's target but whose bytes differ must be preserved."""
    state_path, common = _rotator_env(tmp_path)
    root = state_path.parent
    _no_links(monkeypatch)

    first = checkpointing.CheckpointRotator(state_path, keep_last=2)
    info1 = first.save(step=1, tokens_seen=1, extra={"tag": "AAAA"}, **common)
    size1 = Path(info1["path"]).stat().st_size

    # Craft a distinct lone state of the EXACT same byte size as info1["path"].
    scratch = checkpointing.CheckpointRotator(tmp_path / "scratch" / "training_state.pt", keep_last=2)
    other = Path(scratch.save(step=1, tokens_seen=1, extra={"tag": "BBBB"}, **common)["path"])
    lone_bytes = other.read_bytes()
    assert len(lone_bytes) == size1 and lone_bytes != Path(info1["path"]).read_bytes()
    lone_sha = hashlib.sha256(lone_bytes).hexdigest()

    # Overwrite the plain pointer with that distinct same-size lone state while latest.json still names info1.
    state_path.write_bytes(lone_bytes)
    second = checkpointing.CheckpointRotator(state_path, keep_last=2)
    second.save(step=2, tokens_seen=2, extra={"tag": "CCCC"}, **common)

    preserved = list(root.glob("training_state.preserved-*.pt"))
    assert len(preserved) == 1, f"expected lone same-size pointer to be preserved, found {preserved}"
    assert _sha(preserved[0]) == lone_sha


def test_write_json_atomic_and_save_training_state_use_unique_temp_names(tmp_path, monkeypatch):
    state_path, common = _rotator_env(tmp_path)
    replaced_srcs: list[str] = []
    real_replace = os.replace

    def spy_replace(src, dst, *a, **k):
        replaced_srcs.append(Path(src).name)
        return real_replace(src, dst, *a, **k)

    monkeypatch.setattr(os, "replace", spy_replace)
    jpath = tmp_path / "meta.json"
    checkpointing._write_json_atomic(jpath, {"v": 1})
    checkpointing._write_json_atomic(jpath, {"v": 2})
    assert len(set(replaced_srcs)) == 2 and all(n != "meta.json.tmp" and n.endswith(".tmp") for n in replaced_srcs)

    replaced_srcs.clear()
    checkpointing.save_training_state(state_path, step=1, tokens_seen=1, **common)
    checkpointing.save_training_state(state_path, step=2, tokens_seen=2, **common)
    assert len(set(replaced_srcs)) == 2 and all(
        n != "training_state.pt.tmp" and n.endswith(".tmp") for n in replaced_srcs
    )


def test_resaving_undeleted_step_does_not_self_delete(tmp_path, monkeypatch):
    state_path, common = _rotator_env(tmp_path)
    rot = checkpointing.CheckpointRotator(state_path, keep_last=1)
    rot.save(step=1, tokens_seen=1, **common)
    stuck = rot.step_path(1)
    real_unlink = Path.unlink
    deny = {"on": True}

    def unlink(self, *a, **k):
        if self == stuck and deny["on"]:
            raise PermissionError(13, "simulated: open elsewhere")
        return real_unlink(self, *a, **k)

    monkeypatch.setattr(Path, "unlink", unlink)
    rot.save(step=2, tokens_seen=2, **common)
    assert stuck in rot._undeleted
    deny["on"] = False
    # Re-saving step 1 after it could not be unlinked must keep step 1 on disk and drop step 2.
    rot.save(step=1, tokens_seen=10, **common)
    assert stuck.is_file() and _load_state(stuck)["tokens_seen"] == 10
    assert not rot.step_path(2).exists()


def test_begin_run_cleans_up_empty_dir_if_run_json_write_fails(tmp_path, monkeypatch):
    state_path, _common = _rotator_env(tmp_path)
    rot = checkpointing.CheckpointRotator(state_path, run_id="20261128T000001-dead")

    def boom(path, payload):
        raise OSError(28, "simulated: no space left on device")

    monkeypatch.setattr(checkpointing, "_write_json_atomic", boom)
    with pytest.raises(OSError, match="no space"):
        rot.begin_run()
    assert not rot.run_dir.exists()
    assert rot._begun is False


def test_resume_from_pointer_with_missing_latest_json_points_latest_at_durable_run_file(run_env):
    """If latest.json was missing/stale when resuming from training_state.pt, startup re-pointing must write
    the durable runs/<run_id>/... path into latest.json rather than self-referencing training_state.pt."""
    out = run_env["out"]
    first = train_lm.main(run_env["argv"]("--steps", "3", "--save-state-every", "1"))
    (out / "latest.json").unlink()

    seen_latest: list[dict] = []
    real_point = checkpointing.CheckpointRotator.point_latest_at

    def spy_point(self, src, *, run_id, step):
        res = real_point(self, src, run_id=run_id, step=step)
        if not seen_latest:
            seen_latest.append(json.loads((out / "latest.json").read_text(encoding="utf-8")))
        return res

    monkeypatch_orig = checkpointing.CheckpointRotator.point_latest_at
    checkpointing.CheckpointRotator.point_latest_at = spy_point
    try:
        train_lm.main(
            run_env["argv"]("--steps", "4", "--save-state-every", "1", "--allow-resume-mismatch", "--resume-state", str(out / "training_state.pt"))
        )
    finally:
        checkpointing.CheckpointRotator.point_latest_at = monkeypatch_orig

    assert seen_latest, "expected startup point_latest_at call"
    assert seen_latest[0]["path"] == f"runs/{first['run_id']}/state.step000000003.pt"


# 4. a normal (hard-link) save never hashes state files ---------------------------------------------
def test_hard_link_pointer_save_does_not_hash_state_files(tmp_path, monkeypatch):
    state_path, common = _rotator_env(tmp_path)
    rot = checkpointing.CheckpointRotator(state_path, keep_last=3)
    rot.save(step=1, tokens_seen=1, **common)
    hashed: list[Path] = []
    real_sha = checkpointing.compute_file_sha256

    def spy_sha(path, *a, **k):
        if Path(path).suffix == ".pt":  # the small data manifest is hashed on every save by design
            hashed.append(Path(path))
        return real_sha(path, *a, **k)

    monkeypatch.setattr(checkpointing, "compute_file_sha256", spy_sha)
    for step in (2, 3):
        info = rot.save(step=step, tokens_seen=step, **common)
        assert "latest_error" not in info
    assert os.stat(state_path).st_nlink > 1, "this test needs the hard-link layout"
    assert _load_state(state_path)["step"] == 3
    assert hashed == [], f"hard-link saves must not hash the state files, hashed: {hashed}"
