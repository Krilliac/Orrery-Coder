"""Run identity for training states: every trajectory saves into its own ``runs/<run_id>/`` directory.

Covers the second review's checkpoint findings: a resume must never overwrite, delete or move a state of
another run (milestones included), a refused resume or fresh run must change nothing on disk, the
``training_state.pt``/``latest.json`` pointer follows the run in progress and can never stop it, and the
older flat layout stays resumable. CPU-only and synthetic.
"""
from __future__ import annotations

import hashlib
import json
import os
import pathlib
import re
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

import orrery.checkpointing as checkpointing  # noqa: E402
import orrery.train_lm as train_lm  # noqa: E402
from orrery.tests.test_review_fixes import _rotator_env  # noqa: E402
from orrery.tests.test_training_fixes import (  # noqa: E402,F401  (run_env is a fixture)
    _load_state,
    _patch_training_forward,
    _read_jsonl,
    run_env,
)

POINTER_NAMES = {"training_state.pt", "latest.json", "training_state.pt.tmp", "latest.json.tmp"}
POINTER_TMP_RE = re.compile(r"(?:training_state\.pt|latest\.json)\.\d+-[0-9a-f]+\.tmp$")  # unique temp names of the pointer pair


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _state_files(root: Path) -> dict[str, str]:
    """``{relative path: sha256}`` of every state file under ``root`` except the top-level pointer."""
    return {
        p.relative_to(root).as_posix(): _sha(p)
        for p in sorted(root.rglob("*.pt"))
        if p != root / "training_state.pt"
    }


def _tree(root: Path, skip: tuple[str, ...] = ()) -> dict[str, str]:
    """``{relative path: sha256}`` of every file under ``root`` (``skip``: top-level names left out)."""
    return {
        p.relative_to(root).as_posix(): _sha(p)
        for p in sorted(root.rglob("*"))
        if p.is_file() and p.relative_to(root).parts[0] not in skip
    }


def _assert_all_kept(before: dict[str, str], root: Path, what: str) -> None:
    after = _state_files(root)
    lost = sorted(rel for rel, sha in before.items() if sha not in after.values())
    assert not lost, f"{what}: states no longer on disk anywhere (deleted or overwritten): {lost}"
    changed = sorted(rel for rel, sha in before.items() if after.get(rel) != sha)
    assert not changed, f"{what}: state files moved or replaced: {changed}"


def _resumed_rotator(state_path: Path, step: int, from_file, parent_run_id, keep_last: int = 2):
    """The rotator of a run resumed from the state of ``step`` saved in ``from_file``."""
    return checkpointing.CheckpointRotator(
        state_path, keep_last=keep_last, parent={"run_id": parent_run_id, "step": step, "file": str(from_file)}
    )


def _find_one(root: Path, pattern: str) -> Path:
    matches = sorted(root.rglob(pattern))
    assert len(matches) == 1, f"expected one {pattern} under {root}, found {[str(m) for m in matches]}"
    return matches[0]


MILESTONES = {100: "step000000100", 200: "pre-decay", 300: "step000000300", 400: "final"}


# --------------------------------------------------------------------------------------
# Review item 1: a resume that runs past the old run's milestones must not replace them
# --------------------------------------------------------------------------------------
def test_resume_past_old_milestones_leaves_them_unchanged(tmp_path):
    state_path, common = _rotator_env(tmp_path)
    root = state_path.parent
    first = checkpointing.CheckpointRotator(state_path, keep_last=1)
    infos = {s: first.save(step=s, tokens_seen=s, milestone=MILESTONES[s], **common) for s in (100, 200, 300, 400)}
    before = _state_files(root)
    assert len(before) == 5, before  # four milestones and the last rolling state

    resumed = _resumed_rotator(state_path, 100, infos[100]["milestone_path"], infos[100].get("run_id"), keep_last=1)
    new_infos = {s: resumed.save(step=s, tokens_seen=s + 5, milestone=MILESTONES[s], **common) for s in (200, 300, 400)}

    _assert_all_kept(before, root, "milestones of the run that was resumed from")
    for s, info in new_infos.items():
        assert "milestone_error" not in info
        assert _load_state(Path(info["milestone_path"]))["tokens_seen"] == s + 5, "the resumed run keeps its own milestones"
    assert _load_state(state_path)["tokens_seen"] == 405


# --------------------------------------------------------------------------------------
# Review item 3: A -> B -> back to A must leave B's states alone
# --------------------------------------------------------------------------------------
def test_going_back_to_an_earlier_run_keeps_the_run_in_between(tmp_path):
    state_path, common = _rotator_env(tmp_path)
    root = state_path.parent
    run_a = checkpointing.CheckpointRotator(state_path, keep_last=2)
    a = {s: run_a.save(step=s, tokens_seen=s, milestone="m500" if s == 500 else None, **common) for s in (500, 900, 1000)}
    a_run_id = a[1000].get("run_id")

    run_b = _resumed_rotator(state_path, 500, a[500]["milestone_path"], a_run_id)
    b_shas = [_sha(Path(run_b.save(step=s, tokens_seen=s + 1, **common)["path"])) for s in (700, 800)]
    before = _state_files(root)

    # Back to A: resume its step-1000 state and train on.
    run_c = _resumed_rotator(state_path, 1000, a[1000]["path"], a_run_id)
    for s in (1100, 1200):
        run_c.save(step=s, tokens_seen=s, **common)

    after = _state_files(root)
    assert all(sha in after.values() for sha in b_shas), "run B's states were deleted when run A was continued"
    _assert_all_kept(before, root, "states of runs A and B")
    assert _load_state(state_path)["step"] == 1200


# --------------------------------------------------------------------------------------
# Review item 4 and the layout rule: nothing outside the current run directory is written
# --------------------------------------------------------------------------------------
def test_run_writes_only_inside_its_own_directory(tmp_path, monkeypatch):
    state_path, common = _rotator_env(tmp_path)
    root = state_path.parent
    seed_rot = checkpointing.CheckpointRotator(state_path, keep_last=5)
    seeds = {s: Path(seed_rot.save(step=s, tokens_seen=s, **common)["path"]).read_bytes() for s in (500, 900, 1000)}
    # States of the older flat layout, next to the files of the run above.
    for s in (900, 1000):
        (root / f"training_state.step{s:09d}.pt").write_bytes(seeds[s])
    (root / "training_state.milestone-final.pt").write_bytes(seeds[1000])
    (root / "superseded").mkdir()
    (root / "superseded" / "training_state.step000000700.pt").write_bytes(seeds[500])
    before = _state_files(root)
    before_mtime = {rel: (root / rel).stat().st_mtime_ns for rel in before}

    touched: list[Path] = []
    real_replace, real_rename, real_link, real_unlink = os.replace, os.rename, os.link, pathlib.Path.unlink

    def spy_replace(src, dst, *a, **k):
        if "superseded" in Path(dst).parts:
            raise PermissionError(13, "simulated: file open in another process")
        touched.append(Path(dst))
        return real_replace(src, dst, *a, **k)

    def spy_rename(src, dst, *a, **k):
        touched.append(Path(dst))
        return real_rename(src, dst, *a, **k)

    def spy_link(src, dst, *a, **k):
        touched.append(Path(dst))
        return real_link(src, dst, *a, **k)

    def spy_unlink(self, *a, **k):
        touched.append(Path(self))
        return real_unlink(self, *a, **k)

    monkeypatch.setattr(os, "replace", spy_replace)
    monkeypatch.setattr(os, "rename", spy_rename)
    monkeypatch.setattr(os, "link", spy_link)
    monkeypatch.setattr(pathlib.Path, "unlink", spy_unlink)

    run = _resumed_rotator(state_path, 500, root / "none.pt", None)
    infos = [
        run.save(step=s, tokens_seen=s + 7, milestone="final" if s == 1100 else None, **common)
        for s in (600, 700, 800, 900, 1000, 1100)
    ]
    monkeypatch.undo()

    _assert_all_kept(before, root, "files outside the current run directory")
    assert {rel: (root / rel).stat().st_mtime_ns for rel in before} == before_mtime
    run_dir = Path(infos[-1]["path"]).parent
    assert run_dir.parent == root / "runs" and run_dir.name == infos[-1]["run_id"]
    outside = sorted({str(p) for p in touched if run_dir not in p.parents and not (p.parent == root and (p.name in POINTER_NAMES or POINTER_TMP_RE.match(p.name)))})
    assert not outside, f"paths outside {run_dir} were renamed onto, linked or deleted: {outside}"
    assert sorted(p.name for p in run_dir.iterdir()) == [
        "milestone-final.pt", "run.json", "state.step000001000.pt", "state.step000001100.pt",
    ]


def test_rotation_deletes_only_files_this_run_wrote_in_save_order(tmp_path):
    """One rotator saving a lower step after a higher one must keep the file it has just written."""
    state_path, common = _rotator_env(tmp_path)
    rot = checkpointing.CheckpointRotator(state_path, keep_last=2)
    for step in (900, 1000, 600, 700):
        info = rot.save(step=step, tokens_seen=step, **common)
        assert Path(info["path"]).is_file(), "a state was deleted as it was written"
        assert _load_state(state_path)["step"] == step
    assert [p.name for _s, p in rot.rolling_states()] == ["state.step000000600.pt", "state.step000000700.pt"]


def test_run_directory_is_never_shared(tmp_path):
    state_path, common = _rotator_env(tmp_path)
    first = checkpointing.CheckpointRotator(state_path, run_id="20260101T000000-aaaa")
    first.save(step=1, tokens_seen=1, **common)
    with pytest.raises(FileExistsError, match="never reuses"):
        checkpointing.CheckpointRotator(state_path, run_id="20260101T000000-aaaa").save(step=2, tokens_seen=2, **common)
    assert sorted(p.name for p in first.run_dir.iterdir()) == ["run.json", "state.step000000001.pt"]
    ids = {checkpointing.new_run_id() for _ in range(50)}
    assert len(ids) > 1 and all(len(i) == 20 and i[8] == "T" and i[15] == "-" for i in ids)


# --------------------------------------------------------------------------------------
# Milestones are write-once inside a run
# --------------------------------------------------------------------------------------
def test_milestone_is_write_once_within_a_run(tmp_path, capsys):
    state_path, common = _rotator_env(tmp_path)
    rot = checkpointing.CheckpointRotator(state_path, keep_last=2)
    first = rot.save(step=10, tokens_seen=10, milestone="pre-decay", **common)
    milestone = Path(first["milestone_path"])
    sha = _sha(milestone)

    again = rot.save(step=20, tokens_seen=20, milestone="pre-decay", **common)
    assert _sha(milestone) == sha and _load_state(milestone)["step"] == 10, "a milestone was replaced inside its run"
    assert "milestone_error" in again and "write-once" in capsys.readouterr().out
    assert _load_state(Path(again["path"]))["step"] == 20, "the state itself is still saved"
    # Marking the identical state again is a no-op, not an error.
    assert rot.mark_milestone(10, "pre-decay") == milestone and _sha(milestone) == sha


# --------------------------------------------------------------------------------------
# Review item 2: the pointer update can never stop a run
# --------------------------------------------------------------------------------------
def _deny_pointer_replace(monkeypatch):
    real_replace = os.replace

    def replace(src, dst, *a, **k):
        if Path(dst).name == "training_state.pt":
            raise PermissionError(13, "Access is denied (simulated WinError 5: open in another process)")
        return real_replace(src, dst, *a, **k)

    monkeypatch.setattr(os, "replace", replace)


def test_pointer_permission_error_is_reported_not_raised(tmp_path, monkeypatch, capsys):
    state_path, common = _rotator_env(tmp_path)
    rot = checkpointing.CheckpointRotator(state_path, keep_last=2)
    rot.save(step=1, tokens_seen=1, **common)
    _deny_pointer_replace(monkeypatch)
    info = rot.save(step=2, tokens_seen=2, milestone="m2", **common)
    assert "PermissionError" in info["latest_error"] and "latest_path" not in info
    assert _load_state(Path(info["path"]))["step"] == 2, "the step file is the durable copy"
    assert _load_state(Path(info["milestone_path"]))["step"] == 2
    assert _load_state(state_path)["step"] == 1, "the pointer simply stays where it was"
    assert not list(state_path.parent.glob("*.tmp")), "a failed pointer update left a temp file behind"
    assert "WARNING" in capsys.readouterr().out
    # latest.json still names the new state, so `--resume-state latest` finds it.
    assert checkpointing.resolve_resume_target("latest", state_path) == Path(info["path"])


@pytest.mark.skipif(sys.platform != "win32", reason="os.replace onto an open file only fails on Windows")
def test_pointer_held_open_by_another_handle_on_windows(tmp_path):
    state_path, common = _rotator_env(tmp_path)
    rot = checkpointing.CheckpointRotator(state_path, keep_last=2)
    rot.save(step=1, tokens_seen=1, **common)
    with state_path.open("rb"):  # no FILE_SHARE_DELETE: replacing it is refused with WinError 5
        info = rot.save(step=2, tokens_seen=2, **common)
    assert "latest_error" in info and _load_state(Path(info["path"]))["step"] == 2
    assert "latest_error" not in rot.save(step=3, tokens_seen=3, **common)
    assert _load_state(state_path)["step"] == 3


def test_training_continues_when_pointer_cannot_be_replaced(run_env, monkeypatch, capsys):
    _deny_pointer_replace(monkeypatch)
    metrics = train_lm.main(run_env["argv"]("--steps", "4", "--save-state-every", "1"))
    assert metrics["steps_completed"] == 4
    out = run_env["out"]
    assert not (out / "training_state.pt").exists()
    saves = [r for r in _read_jsonl(out / "metrics.jsonl") if r.get("event") == "save"]
    assert [r["step"] for r in saves] == [1, 2, 3, 4]
    assert all("PermissionError" in r["latest_error"] for r in saves)
    assert _load_state(Path(saves[-1]["path"]))["step"] == 4 and Path(saves[-1]["path"]).parent.parent == out / "runs"
    assert "WARNING" in capsys.readouterr().out


def test_single_link_pointer_of_unknown_origin_is_kept_aside(tmp_path):
    """A plain training_state.pt that may be the only copy of a state is renamed, not overwritten."""
    state_path, common = _rotator_env(tmp_path)
    scratch = checkpointing.CheckpointRotator(tmp_path / "scratch" / "training_state.pt")
    lone = Path(scratch.save(step=7, tokens_seen=7, **common)["path"]).read_bytes()
    state_path.parent.mkdir(parents=True)
    state_path.write_bytes(lone)
    sha = hashlib.sha256(lone).hexdigest()

    checkpointing.CheckpointRotator(state_path).save(step=1, tokens_seen=1, **common)
    assert _load_state(state_path)["step"] == 1
    assert sha in _state_files(state_path.parent).values(), "the only copy of a state was overwritten by the pointer"


def test_filesystem_without_hard_links_copies_and_keeps_no_extra_files(tmp_path, monkeypatch):
    """With copies instead of hard links the pointer is still a known duplicate: nothing is set aside."""
    state_path, common = _rotator_env(tmp_path)
    root = state_path.parent

    def no_links(src, dst, *a, **k):
        raise OSError(1, "simulated: filesystem without hard links")

    monkeypatch.setattr(os, "link", no_links)
    first = checkpointing.CheckpointRotator(state_path, keep_last=1)
    for step in (1, 2, 3):
        info = first.save(step=step, tokens_seen=step, milestone="m2" if step == 2 else None, **common)
        assert "latest_error" not in info and "milestone_error" not in info
    assert os.stat(state_path).st_nlink == 1 and _load_state(state_path)["step"] == 3
    assert _load_state(first.milestone_path("m2"))["step"] == 2

    # Resume from the plain pointer file itself, as a user would.
    resumed = _resumed_rotator(state_path, 3, state_path, first.run_id, keep_last=1)
    assert resumed.point_latest_at(state_path, run_id=first.run_id, step=3) is None
    assert json.loads((root / "latest.json").read_text(encoding="utf-8"))["path"] == f"runs/{first.run_id}/state.step000000003.pt"
    for step in (4, 5):
        assert "latest_error" not in resumed.save(step=step, tokens_seen=step, **common)
    assert _load_state(state_path)["step"] == 5
    assert sorted(p.name for p in root.iterdir()) == ["latest.json", "runs", "training_state.pt"], "extra files were left behind"
    assert sorted(p.name for p in first.run_dir.iterdir()) == ["milestone-m2.pt", "run.json", "state.step000000003.pt"]


# --------------------------------------------------------------------------------------
# Resume targets and run records (train_lm)
# --------------------------------------------------------------------------------------
def test_run_identity_is_recorded_and_resume_gets_a_new_run(run_env):
    out = run_env["out"]
    cosine = ("--save-state-every", "1", "--schedule", "cosine")  # no pre-decay milestone to account for
    first = train_lm.main(run_env["argv"]("--steps", "4", *cosine, "--milestone-every", "2"))
    run_a = first["run_id"]
    assert [p.name for p in (out / "runs").iterdir()] == [run_a]
    assert sorted(p.name for p in (out / "runs" / run_a).iterdir()) == [
        "milestone-final.pt", "milestone-step000000002.pt", "run.json", "state.step000000003.pt", "state.step000000004.pt",
    ]
    assert not list(out.glob("training_state.*.pt")) and not (out / "superseded").exists()
    run_json = json.loads((out / "runs" / run_a / "run.json").read_text(encoding="utf-8"))
    assert run_json["run_id"] == run_a and run_json["parent"] is None
    latest = json.loads((out / "latest.json").read_text(encoding="utf-8"))
    assert (latest["run_id"], latest["step"], latest["path"]) == (run_a, 4, f"runs/{run_a}/state.step000000004.pt")
    saved = _load_state(out / "training_state.pt")
    assert saved["extra"]["run_id"] == run_a and saved["extra"]["parent"] is None
    assert {r["run_id"] for r in _read_jsonl(out / "metrics.jsonl")} == {run_a}

    # Resume from a run directory: its newest rolling state.
    second = train_lm.main(
        run_env["argv"]("--steps", "6", *cosine, "--allow-resume-mismatch", "--resume-state", str(out / "runs" / run_a))
    )
    run_b = second["run_id"]
    assert run_b != run_a and second["resumed_from_step"] == 4
    parent = {"run_id": run_a, "step": 4, "file": str((out / "runs" / run_a / "state.step000000004.pt").resolve())}
    assert json.loads((out / "runs" / run_b / "run.json").read_text(encoding="utf-8"))["parent"] == parent
    assert _load_state(out / "training_state.pt")["extra"]["parent"] == parent
    assert sorted(p.name for p in (out / "runs" / run_b).iterdir()) == [
        "milestone-final.pt", "run.json", "state.step000000005.pt", "state.step000000006.pt",
    ]

    # Resume from `latest`: run B's newest state.
    third = train_lm.main(
        run_env["argv"]("--steps", "7", *cosine, "--allow-resume-mismatch", "--resume-state", "latest")
    )
    assert third["resumed_from_step"] == 6 and third["steps_completed"] == 7
    run_c_json = json.loads((out / "runs" / third["run_id"] / "run.json").read_text(encoding="utf-8"))
    assert run_c_json["parent"]["run_id"] == run_b and run_c_json["parent"]["step"] == 6
    starts = [r for r in _read_jsonl(out / "metrics.jsonl") if r.get("event") == "run_start"]
    assert [r["run_id"] for r in starts] == [run_a, run_b, third["run_id"]]
    assert starts[2]["parent"]["run_id"] == run_b

    with pytest.raises(FileNotFoundError, match="run directory"):
        train_lm.main(run_env["argv"]("--steps", "8", "--resume-state", str(out)))


def test_refused_resume_changes_nothing_on_disk(run_env):
    """Review item 5: every start-up check runs before the first write of a resume."""
    out = run_env["out"]
    train_lm.main(run_env["argv"]("--steps", "4", "--save-state-every", "1", "--milestone-every", "2"))
    older = _find_one(out, "*milestone-step000000002.pt")
    before = _tree(out)

    # Token budget: 6,000 training tokens cannot feed 100,000 steps of 32 tokens.
    with pytest.raises(ValueError, match="more training tokens"):
        train_lm.main(
            run_env["argv"]("--steps", "100000", "--save-state-every", "1", "--allow-resume-mismatch", "--resume-state", str(older))
        )
    assert _tree(out) == before, "a resume refused by the token check changed files"

    # Settings mismatch.
    with pytest.raises(ValueError, match="allow-resume-mismatch"):
        train_lm.main(run_env["argv"]("--steps", "9", "--save-state-every", "1", "--resume-state", str(older)))
    assert _tree(out) == before, "a resume refused by the settings check changed files"


def test_resume_repoints_latest_before_the_first_save(run_env, monkeypatch):
    """Review item 5: a crash before the first save must not leave the pointer on another trajectory."""
    out = run_env["out"]
    first = train_lm.main(run_env["argv"]("--steps", "6", "--save-state-every", "1", "--milestone-every", "2"))
    older = _find_one(out, "*milestone-step000000002.pt")
    assert _load_state(out / "training_state.pt")["step"] == 6
    before = _state_files(out)

    def crash(n, forward_out):
        raise RuntimeError("simulated crash before the first save")

    _patch_training_forward(monkeypatch, crash)
    with pytest.raises(RuntimeError, match="simulated crash"):
        train_lm.main(run_env["argv"]("--steps", "6", "--save-state-every", "1", "--milestone-every", "2", "--resume-state", str(older)))

    assert _load_state(out / "training_state.pt")["step"] == 2, "training_state.pt still points at the abandoned run's newest state"
    latest = json.loads((out / "latest.json").read_text(encoding="utf-8"))
    assert latest["step"] == 2 and latest["run_id"] == first["run_id"]
    assert (out / latest["path"]).resolve() == older.resolve()
    _assert_all_kept(before, out, "states of the first run")


def test_fresh_run_into_used_out_dir_is_refused_without_new_run(run_env):
    """Review item 7."""
    out = run_env["out"]
    first = train_lm.main(run_env["argv"]("--steps", "3", "--save-state-every", "1"))
    before = _tree(out)

    with pytest.raises(ValueError, match="--new-run"):
        train_lm.main(run_env["argv"]("--steps", "3", "--save-state-every", "1"))
    assert _tree(out) == before, "a refused fresh run changed files"

    second = train_lm.main(run_env["argv"]("--steps", "2", "--save-state-every", "1", "--new-run"))
    assert second["run_id"] != first["run_id"]
    assert sorted(p.name for p in (out / "runs").iterdir()) == sorted([first["run_id"], second["run_id"]])
    _assert_all_kept({rel: sha for rel, sha in before.items() if rel.endswith(".pt") and rel != "training_state.pt"}, out, "the first run")
    pointer = _load_state(out / "training_state.pt")
    assert pointer["step"] == 2 and pointer["extra"]["run_id"] == second["run_id"]

    # A directory holding only states of the older flat layout counts as used, too.
    legacy_out = run_env["tmp"] / "legacy_only"
    legacy_out.mkdir()
    (legacy_out / "training_state.step000000003.pt").write_bytes((out / "runs" / first["run_id"] / "state.step000000003.pt").read_bytes())
    argv = run_env["argv"]("--steps", "3", "--save-state-every", "1")
    argv[argv.index("--out") + 1] = str(legacy_out)
    with pytest.raises(ValueError, match="training_state.step000000003.pt"):
        train_lm.main(argv)


def test_legacy_flat_layout_state_resumes_and_is_left_alone(run_env):
    out = run_env["out"]
    train_lm.main(run_env["argv"]("--steps", "4", "--save-state-every", "1"))
    # Rebuild what the flat layout left behind: step files next to a hard-linked plain file, no run ids.
    legacy = run_env["tmp"] / "legacy"
    legacy.mkdir()
    for step in (3, 4):
        state = _load_state(_find_one(out, f"*step{step:09d}.pt"))
        state["extra"].pop("run_id", None)
        state["extra"].pop("parent", None)
        torch.save(state, legacy / f"training_state.step{step:09d}.pt")
    try:
        os.link(legacy / "training_state.step000000004.pt", legacy / "training_state.pt")
    except OSError:
        (legacy / "training_state.pt").write_bytes((legacy / "training_state.step000000004.pt").read_bytes())
    (legacy / "training_state.milestone-pre-decay.pt").write_bytes((legacy / "training_state.step000000003.pt").read_bytes())
    before = _state_files(legacy)

    argv = run_env["argv"]("--steps", "6", "--save-state-every", "1", "--allow-resume-mismatch", "--resume-state", str(legacy / "training_state.pt"))
    argv[argv.index("--out") + 1] = str(legacy)
    metrics = train_lm.main(argv)
    assert metrics["resumed_from_step"] == 4 and metrics["steps_completed"] == 6
    _assert_all_kept(before, legacy, "files of the flat layout")
    run_json = json.loads((legacy / "runs" / metrics["run_id"] / "run.json").read_text(encoding="utf-8"))
    # training_state.pt only duplicates the flat step file, so that file is recorded (the pointer moves on).
    assert run_json["parent"] == {
        "run_id": None,
        "step": 4,
        "file": str((legacy / "training_state.step000000004.pt").resolve()),
    }
    assert _load_state(legacy / "training_state.pt")["step"] == 6

    # An older step file of the flat layout can be named directly as well.
    again = run_env["argv"](
        "--steps", "5", "--save-state-every", "1", "--allow-resume-mismatch",
        "--resume-state", str(legacy / "training_state.step000000003.pt"),
    )
    again[again.index("--out") + 1] = str(legacy)
    assert train_lm.main(again)["resumed_from_step"] == 3
    _assert_all_kept(before, legacy, "files of the flat layout")
