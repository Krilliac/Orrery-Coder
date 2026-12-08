"""train_lm's lineage refusals as a distinct exit code (78), and a failed resume-time pointer update as fatal.

The restart supervisor (``orrery.supervise_train``) passes ``--resume-state latest`` on every restart and relies on two
train_lm guarantees checked here: a refused lineage exits 78 before anything is written under the state root, and a
resumed run that reaches ``run_start`` has ``latest`` resolving to the state it resumed from. CPU-only and synthetic.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import orrery.checkpointing as checkpointing  # noqa: E402
import orrery.train_lm as train_lm  # noqa: E402
from orrery.tests.test_training_fixes import (  # noqa: E402,F401  (run_env is a fixture)
    _load_state,
    _patch_training_forward,
    _read_jsonl,
    run_env,
)


def _runs_entries(out: Path) -> list[str]:
    runs = out / "runs"
    return sorted(p.name for p in runs.iterdir()) if runs.is_dir() else []


def _tree(out: Path) -> list[str]:
    return sorted(p.relative_to(out).as_posix() for p in out.rglob("*"))


# ---------------------------------------------------------------- L1 / L2: exit 78 for lineage refusals
def _prepare_refusal(out: Path, case: str) -> tuple[str, ...]:
    """Lay out ``out`` for one refusal case; returns the extra train_lm arguments of that case."""
    out.mkdir(parents=True, exist_ok=True)
    if case == "husk":
        husk = out / "runs" / "20261201T000000-abcd"
        husk.mkdir(parents=True)
        (husk / "run.json").write_text("{}", encoding="utf-8")
    elif case == "null_latest":
        (out / "latest.json").write_text(
            json.dumps({"run_id": "20261201T000000-abcd", "step": 3, "path": None, "parent_file": "elsewhere.pt"}),
            encoding="utf-8",
        )
    elif case == "states_no_flag":
        (out / "training_state.pt").write_bytes(b"not a real state")
        return ()
    return ("--resume-state", "latest")


@pytest.mark.parametrize("case", ["empty", "husk", "null_latest", "states_no_flag"])
def test_l1_cli_main_returns_78_for_a_refused_lineage_and_writes_nothing(run_env, capsys, case):
    out = run_env["out"]
    extra = _prepare_refusal(out, case)
    before = _tree(out)
    rc = train_lm.cli_main(run_env["argv"]("--steps", "2", "--save-state-every", "1", *extra))
    assert rc == train_lm.LINEAGE_REFUSED_EXIT_CODE == 78
    assert "LINEAGE REFUSED (exit 78)" in capsys.readouterr().err
    assert _tree(out) == before, "a refused launch wrote under the state root"
    assert _runs_entries(out) == ([] if case != "husk" else ["20261201T000000-abcd"])


def test_l2_main_raises_the_original_types_and_an_untagged_error_still_propagates(run_env):
    out = run_env["out"]
    out.mkdir()
    with pytest.raises(FileNotFoundError, match="neither") as missing:
        train_lm.main(run_env["argv"]("--steps", "2", "--save-state-every", "1", "--resume-state", "latest"))
    assert getattr(missing.value, "lineage_refused", False) is True
    (out / "latest.json").write_text(json.dumps({"run_id": "r", "path": None}), encoding="utf-8")
    with pytest.raises(ValueError, match="names no usable state") as unusable:
        train_lm.main(run_env["argv"]("--steps", "2", "--save-state-every", "1", "--resume-state", "latest"))
    assert getattr(unusable.value, "lineage_refused", False) is True
    with pytest.raises(ValueError, match="Refusing to start a new run") as refused:
        train_lm.main(run_env["argv"]("--steps", "2", "--save-state-every", "1"))
    assert getattr(refused.value, "lineage_refused", False) is True

    # A ValueError decided outside the lineage block (no --data-dir) is not a lineage refusal: cli_main re-raises it.
    argv = run_env["argv"]("--steps", "2", "--resume-state", "latest")
    i = argv.index("--data-dir")
    del argv[i:i + 2]
    with pytest.raises(ValueError, match="require --data-dir") as untagged:
        train_lm.cli_main(argv)
    assert not getattr(untagged.value, "lineage_refused", False)


# ---------------------------------------------------------------- L3 / L4: the resume-time pointer update
def test_l3_a_failed_resume_time_pointer_update_stops_the_run_before_run_start(run_env, monkeypatch):
    out = run_env["out"]
    base = ("--steps", "4", "--save-state-every", "1", "--keep-last", "10")
    first = train_lm.main(run_env["argv"](*base))
    step2 = out / "runs" / first["run_id"] / "state.step000000002.pt"
    assert step2.is_file()
    offset = len(_read_jsonl(out / "metrics.jsonl"))

    monkeypatch.setattr(checkpointing.CheckpointRotator, "point_latest_at", lambda self, src, *, run_id, step: "boom")
    raised: BaseException | None = None
    try:
        train_lm.main(run_env["argv"](*base, "--resume-state", str(step2)))
    except RuntimeError as exc:
        raised = exc
    assert raised is not None, "the resumed run went on although latest.json could not be pointed at its state"
    assert "boom" in str(raised) and "latest.json" in str(raised)
    new = _read_jsonl(out / "metrics.jsonl")[offset:]
    assert not [r for r in new if r.get("event") == "run_start"], "run_start was logged although latest is not repointed"
    aborts = [r for r in new if r.get("event") == "abort"]
    assert aborts and "boom" in aborts[-1]["error"]


def test_l3b_resume_time_pointer_failure_does_not_claim_training_continues(run_env, monkeypatch, capsys):
    """When real point_latest_at fails at resume time, the fatal path must not print 'Training continues'."""
    from orrery.tests.test_review_fixes import _rotator_env

    out = run_env["out"]
    base = ("--steps", "4", "--save-state-every", "1", "--keep-last", "10")
    first = train_lm.main(run_env["argv"](*base))
    step2 = out / "runs" / first["run_id"] / "state.step000000002.pt"
    assert step2.is_file()
    capsys.readouterr()

    def deny_link(src, dst):
        raise PermissionError(13, "sharing violation (simulated)")

    monkeypatch.setattr(checkpointing.CheckpointRotator, "_link_or_copy", staticmethod(deny_link))
    with pytest.raises(RuntimeError, match="stopping before training"):
        train_lm.main(run_env["argv"](*base, "--resume-state", str(step2)))
    resume_out = capsys.readouterr().out
    assert "could not point" in resume_out
    assert "Training continues" not in resume_out

    # Periodic save still continues after a pointer failure and prints that training continues.
    state_path, common = _rotator_env(run_env["tmp"] / "periodic")
    rot = checkpointing.CheckpointRotator(state_path, keep_last=2)
    info = rot.save(step=1, tokens_seen=1, **common)
    assert "PermissionError" in info["latest_error"]
    periodic_out = capsys.readouterr().out
    assert "could not point" in periodic_out and "Training continues" in periodic_out


@pytest.mark.parametrize("layout", ["hard_link", "copy", "out_of_root_parent"])
def test_l4_latest_resolves_to_the_resumed_state_once_run_start_is_logged(run_env, monkeypatch, layout):
    out = run_env["out"]
    base = ("--steps", "4", "--save-state-every", "1", "--keep-last", "10")
    if layout == "copy":
        def no_links(src, dst, *a, **k):
            raise OSError("hard links not supported here")

        monkeypatch.setattr(os, "link", no_links)
    first = train_lm.main(run_env["argv"](*base))
    step2 = out / "runs" / first["run_id"] / "state.step000000002.pt"
    assert step2.is_file() and _load_state(out / "training_state.pt")["step"] == 4

    target_out = out if layout != "out_of_root_parent" else run_env["tmp"] / "seeded"
    argv = run_env["argv"](*base, "--resume-state", str(step2))
    argv[argv.index("--out") + 1] = str(target_out)

    def crash(n, forward_out):
        raise RuntimeError("simulated crash in the first training step, after run_start")

    _patch_training_forward(monkeypatch, crash)
    with pytest.raises(RuntimeError, match="simulated crash"):
        train_lm.main(argv)
    starts = [r for r in _read_jsonl(target_out / "metrics.jsonl") if r.get("event") == "run_start"]
    assert starts and starts[-1]["step"] == 2, "the resumed run reached run_start"

    resolved = checkpointing.resolve_resume_target("latest", target_out / "training_state.pt")
    if layout == "out_of_root_parent":
        # latest.json never names a file outside its root: it names the pointer, which holds the parent's content.
        assert resolved == target_out / "training_state.pt"
        assert resolved.read_bytes() == step2.read_bytes()
    else:
        assert resolved.resolve() == step2.resolve()
    state = _load_state(resolved)
    assert state["step"] == 2 and state["extra"]["run_id"] == first["run_id"]
