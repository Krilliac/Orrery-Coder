"""Wave-15V regression & integration tests for Orrery-Coder.

Covers:
1. Deliverable A — ``eval_trajectory.py`` pre-75% ``macro_bounce`` / active sub-family ATL guard
   in ``compare_eval_trajectories``, ``_finite_float_or_none`` ``OverflowError`` hardening on huge
   Python ints (``10**400``), and AST guarantee of zero ``import re``.
2. Deliverable B — ``cplm_turnkey.score_richgate_10f_noc3_from_json_file`` rejection of negative
   ``scales`` (Python API ``ValueError`` + CLI ``rc == 2``) and ``PinnedShardLoader.__doc__``
   sync documenting ``use_mmap`` / ``ORRERY_DISABLE_MMAP``.
3. Deliverable C — All 4 wired Wave-18 zero-caller production AST orphans:
   - ``CheckpointRotator.rotation_summary`` via ``inspect_checkpoint_rotation_dir`` + CLI
     ``--inspect-checkpoint-rotation`` (strictly confined, zero ``.pt`` opens, zero ``mmap``)
   - ``inspect_selected_backend_capabilities``, ``isolation_counters``, and
     ``tool_protocol_summary`` via ``inspect_runtime_execution_protocol`` + CLI
     ``--inspect-runtime-protocol``.
"""
from __future__ import annotations

import ast
import json
import sys
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

import numpy as np
import pytest

from orrery import (
    cplm_lexical,
    cplm_turnkey,
    data_pipeline,
    eval_trajectory,
    execution_guard,
    tool_protocol,
)
from orrery.exec_isolation import isolation_counters

ROOT = Path(__file__).resolve().parents[1]

_MMAP_EVENTS: list[str] = []
_PT_OPEN_EVENTS: list[str] = []
_AUDIT_INSTALLED = False


def _ensure_audit_hooks() -> None:
    global _AUDIT_INSTALLED
    if _AUDIT_INSTALLED:
        return

    def _hook(event: str, args: tuple[object, ...]) -> None:
        if event == "mmap.__new__":
            _MMAP_EVENTS.append(event)
        elif event == "open" and args:
            target = str(args[0]).lower()
            if target.endswith(".pt"):
                _PT_OPEN_EVENTS.append(target)

    sys.addaudithook(_hook)
    _AUDIT_INSTALLED = True


@contextmanager
def _capture_mmap_and_pt_opens() -> Iterator[tuple[list[str], list[str]]]:
    _ensure_audit_hooks()
    m_start = len(_MMAP_EVENTS)
    p_start = len(_PT_OPEN_EVENTS)
    m_cap: list[str] = []
    p_cap: list[str] = []
    try:
        yield m_cap, p_cap
    finally:
        m_cap.extend(_MMAP_EVENTS[m_start:])
        p_cap.extend(_PT_OPEN_EVENTS[p_start:])


def _make_synthetic_report(
    *,
    est_tokens: int,
    latest_val_bpb: float,
    best_val_bpb: float,
    recent_bpb_per_100m: float,
    atl_count: int,
    total_fams: int = 16,
    off_atl_vel: float = 0.0005,
    off_atl_bouncing: bool = False,
) -> dict[str, object]:
    families: dict[str, dict[str, object]] = {}
    for i in range(total_fams):
        fname = f"fam_{i:02d}"
        if i < atl_count:
            families[fname] = {
                "latest_bpb": 0.60,
                "best_bpb": 0.60,
                "velocity_bpb_per_1k_steps": -0.015,
                "last_two_intervals_bpb_gain": 0.005,
                "at_all_time_low": True,
                "eval_count": 13,
                "atl_streak": 13,
            }
        elif off_atl_bouncing:
            families[fname] = {
                "latest_bpb": 0.62,
                "best_bpb": 0.60,
                "velocity_bpb_per_1k_steps": 0.012,
                "last_two_intervals_bpb_gain": -0.003,
                "at_all_time_low": False,
                "eval_count": 13,
                "atl_streak": 0,
            }
        else:
            families[fname] = {
                "latest_bpb": 0.60,
                "best_bpb": 0.60,
                "velocity_bpb_per_1k_steps": off_atl_vel,
                "last_two_intervals_bpb_gain": 0.0001,
                "at_all_time_low": False,
                "eval_count": 13,
                "atl_streak": 0,
            }
    return {
        "schema": eval_trajectory.EVAL_TRAJECTORY_SCHEMA,
        "latest_step": 3260,
        "latest_tokens": est_tokens,
        "eval_count": 13,
        "tokens_per_step": 262_144,
        "latest_tok_per_s": 13_000.0,
        "latest_lr_mult": 1.0,
        "fp8_to_bf16_decay_step": None,
        "overall_bpb_per_100m_tokens": recent_bpb_per_100m,
        "overall_bpb_per_1k_steps": recent_bpb_per_100m * 2.62144,
        "families": families,
        "eval_points": [
            {
                "step": 2750,
                "estimated_tokens": max(0, est_tokens - 500 * 262_144),
                "val_bpb": best_val_bpb,
                "val_ppl": 4.89,
                "at_all_time_low": True,
            },
            {
                "step": 3250,
                "estimated_tokens": est_tokens,
                "val_bpb": latest_val_bpb,
                "val_ppl": 4.92,
                "at_all_time_low": latest_val_bpb <= best_val_bpb + 1e-12,
            },
        ],
    }


# ===========================================================================
# 1. Deliverable A — eval_trajectory.py guards & OverflowError hardening
# ===========================================================================

def test_eval_trajectory_zero_import_re_ast() -> None:
    src = (ROOT / "orrery" / "eval_trajectory.py").read_text(encoding="utf-8")
    tree = ast.parse(src, filename="orrery/eval_trajectory.py")
    re_imports: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "re" or alias.name.startswith("re."):
                    re_imports.append(alias.name)
        elif isinstance(node, ast.ImportFrom) and node.module is not None:
            if node.module == "re" or node.module.startswith("re."):
                re_imports.append(node.module)
    assert re_imports == []


def test_pre_75_macro_bounce_and_active_atl_guard() -> None:
    # Exact Main Win11 E2 EVAL step 3250 shape (~42.8% of 2B tokens, macro_bounce=True, 7/16 ATLs)
    e2_rep = _make_synthetic_report(
        est_tokens=int(0.4281 * 2_000_000_000),
        latest_val_bpb=0.649433,
        best_val_bpb=0.646825,
        recent_bpb_per_100m=-0.001039,
        atl_count=7,
        total_fams=16,
        off_atl_bouncing=True,
    )
    with _capture_mmap_and_pt_opens() as (mmap_ev, pt_ev):
        cmp_e2 = eval_trajectory.compare_eval_trajectories({"e2": e2_rep})
    assert mmap_ev == []
    assert pt_ev == []
    r_e2 = cmp_e2["runs"]["e2"]
    assert r_e2["constant_lr_macro_bounce"] is True
    assert r_e2["anneal_readiness"]["atl_families_fraction"] == pytest.approx(7 / 16, abs=1e-4)
    assert r_e2["anneal_readiness"]["anneal_status"] == "hold_constant_lr"
    assert (
        r_e2["anneal_readiness"]["checkpoint_anneal_projection"]["recommended_checkpoint_action"]
        == "continue_constant_lr_harvesting_atls"
    )

    # Also guard when macro_bounce is False but >= 25% sub-families are actively hitting ATLs
    active_no_bounce = _make_synthetic_report(
        est_tokens=int(0.45 * 2_000_000_000),
        latest_val_bpb=0.6460,
        best_val_bpb=0.6460,
        recent_bpb_per_100m=-0.0012,
        atl_count=5,
        total_fams=16,
        off_atl_bouncing=False,
    )
    cmp_active = eval_trajectory.compare_eval_trajectories({"active": active_no_bounce})
    assert cmp_active["runs"]["active"]["constant_lr_macro_bounce"] is False
    assert cmp_active["runs"]["active"]["anneal_readiness"]["anneal_status"] == "hold_constant_lr"

    # Control < 75%: macro_bounce=False, 1/16 ATL (< 0.25), 15/16 plateaued, non-shallow slope
    # within 4 * plat_100m -> still approaching_anneal_window
    plat_approaching = _make_synthetic_report(
        est_tokens=int(0.55 * 2_000_000_000),
        latest_val_bpb=0.6460,
        best_val_bpb=0.6460,
        recent_bpb_per_100m=-0.0012,
        atl_count=1,
        total_fams=16,
        off_atl_bouncing=False,
    )
    cmp_app = eval_trajectory.compare_eval_trajectories({"plat_app": plat_approaching})
    assert cmp_app["runs"]["plat_app"]["anneal_readiness"]["anneal_status"] == "approaching_anneal_window"
    assert (
        cmp_app["runs"]["plat_app"]["anneal_readiness"]["checkpoint_anneal_projection"][
            "recommended_checkpoint_action"
        ]
        == "prepare_anneal_checkpoint_next_eval"
    )

    # Control < 75%: macro_bounce=False, 1/16 ATL (< 0.25), shallow overall slope -> ready_for_cosine_anneal
    plat_ready = _make_synthetic_report(
        est_tokens=int(0.55 * 2_000_000_000),
        latest_val_bpb=0.6460,
        best_val_bpb=0.6460,
        recent_bpb_per_100m=-0.0002,
        atl_count=1,
        total_fams=16,
        off_atl_bouncing=False,
    )
    cmp_ready = eval_trajectory.compare_eval_trajectories({"plat_ready": plat_ready})
    assert cmp_ready["runs"]["plat_ready"]["anneal_readiness"]["anneal_status"] == "ready_for_cosine_anneal"
    assert (
        cmp_ready["runs"]["plat_ready"]["anneal_readiness"]["checkpoint_anneal_projection"][
            "recommended_checkpoint_action"
        ]
        == "trigger_cosine_anneal_from_latest_ckpt"
    )

    # Control >= 75% (and < 82%) -> still approaching_anneal_window even with active ATLs
    near_horizon = _make_synthetic_report(
        est_tokens=int(0.76 * 2_000_000_000),
        latest_val_bpb=0.649433,
        best_val_bpb=0.646825,
        recent_bpb_per_100m=-0.001039,
        atl_count=7,
        total_fams=16,
        off_atl_bouncing=True,
    )
    cmp_near = eval_trajectory.compare_eval_trajectories({"near": near_horizon})
    assert cmp_near["runs"]["near"]["anneal_readiness"]["anneal_status"] == "approaching_anneal_window"

    # Exact boundary: atl_frac == 0.25 (4/16, macro_bounce=False) -> hold_constant_lr
    exact_atl_25 = _make_synthetic_report(
        est_tokens=int(0.50 * 2_000_000_000),
        latest_val_bpb=0.6460,
        best_val_bpb=0.6460,
        recent_bpb_per_100m=-0.0012,
        atl_count=4,
        total_fams=16,
        off_atl_bouncing=False,
    )
    cmp_atl_25 = eval_trajectory.compare_eval_trajectories({"atl25": exact_atl_25})
    assert cmp_atl_25["runs"]["atl25"]["anneal_readiness"]["atl_families_fraction"] == pytest.approx(0.25, abs=1e-6)
    assert cmp_atl_25["runs"]["atl25"]["anneal_readiness"]["anneal_status"] == "hold_constant_lr"

    # Exact boundary: pct_target == 75.0 -> approaching_anneal_window
    exact_pct_75 = _make_synthetic_report(
        est_tokens=int(0.75 * 2_000_000_000),
        latest_val_bpb=0.649433,
        best_val_bpb=0.646825,
        recent_bpb_per_100m=-0.001039,
        atl_count=7,
        total_fams=16,
        off_atl_bouncing=True,
    )
    cmp_pct_75 = eval_trajectory.compare_eval_trajectories({"pct75": exact_pct_75})
    assert cmp_pct_75["runs"]["pct75"]["pct_target_tokens"] == pytest.approx(75.0, abs=1e-6)
    assert cmp_pct_75["runs"]["pct75"]["anneal_readiness"]["anneal_status"] == "approaching_anneal_window"

    # Exact boundary: total_fams == 0 -> non-shallow holds constant LR, shallow triggers ready_for_cosine_anneal
    no_fams_non_shallow = _make_synthetic_report(
        est_tokens=int(0.50 * 2_000_000_000),
        latest_val_bpb=0.6460,
        best_val_bpb=0.6460,
        recent_bpb_per_100m=-0.0012,
        atl_count=0,
        total_fams=0,
    )
    cmp_nofam_hold = eval_trajectory.compare_eval_trajectories({"nofam_hold": no_fams_non_shallow})
    assert cmp_nofam_hold["runs"]["nofam_hold"]["total_families"] == 0
    assert cmp_nofam_hold["runs"]["nofam_hold"]["anneal_readiness"]["anneal_status"] == "hold_constant_lr"

    no_fams_shallow = _make_synthetic_report(
        est_tokens=int(0.50 * 2_000_000_000),
        latest_val_bpb=0.6460,
        best_val_bpb=0.6460,
        recent_bpb_per_100m=-0.0002,
        atl_count=0,
        total_fams=0,
    )
    cmp_nofam_ready = eval_trajectory.compare_eval_trajectories({"nofam_ready": no_fams_shallow})
    assert cmp_nofam_ready["runs"]["nofam_ready"]["anneal_readiness"]["anneal_status"] == "ready_for_cosine_anneal"


def test_finite_float_or_none_overflow_int_hardening() -> None:
    huge = 10**400
    assert eval_trajectory._finite_float_or_none(huge) is None
    assert eval_trajectory._finite_float_or_none(-huge) is None
    assert eval_trajectory._finite_float_or_none(1.25) == 1.25
    assert eval_trajectory._finite_float_or_none(True) is None

    rep = {
        "schema": eval_trajectory.EVAL_TRAJECTORY_SCHEMA,
        "latest_step": 1010,
        "latest_tokens": 500_000_000,
        "eval_count": 4,
        "tokens_per_step": 262_144,
        "latest_tok_per_s": huge,
        "latest_lr_mult": huge,
        "fp8_to_bf16_decay_step": None,
        "overall_bpb_per_100m_tokens": huge,
        "overall_bpb_per_1k_steps": huge,
        "families": {
            "py": {
                "latest_bpb": huge,
                "best_bpb": huge,
                "velocity_bpb_per_1k_steps": huge,
                "last_two_intervals_bpb_gain": huge,
                "eval_count": 4,
                "atl_streak": 0,
            }
        },
        "eval_points": [
            {
                "step": 1000,
                "estimated_tokens": 500_000_000,
                "val_bpb": huge,
                "val_ppl": huge,
            }
        ],
    }
    with _capture_mmap_and_pt_opens() as (mmap_ev, pt_ev):
        res = eval_trajectory.compare_eval_trajectories({"huge": rep})
    assert mmap_ev == []
    assert pt_ev == []
    r = res["runs"]["huge"]
    assert r["eval_count"] == 4
    assert r["latest_val_bpb"] is None
    assert r["best_val_bpb"] is None
    assert r["latest_lr_mult"] is None
    assert r["recent_bpb_per_100m_tokens"] is None

    # Huge ints in token/step fields and target_tokens degrade cleanly without OverflowError
    rep_huge_toks = dict(rep)
    rep_huge_toks["latest_tokens"] = huge
    rep_huge_toks["tokens_per_step"] = huge
    rep_huge_toks["eval_points"] = [{"step": 1000, "estimated_tokens": huge, "val_bpb": 0.65, "val_ppl": 4.9}]
    res_toks = eval_trajectory.compare_eval_trajectories({"huge_toks": rep_huge_toks}, target_tokens=huge)
    rt = res_toks["runs"]["huge_toks"]
    assert rt["pct_target_tokens"] is None
    assert rt["anneal_readiness"]["checkpoint_anneal_projection"]["anneal_trigger_tokens"] is None
    assert rt["anneal_readiness"]["checkpoint_anneal_projection"]["steps_to_anneal_window"] is None
    assert rt["anneal_readiness"]["checkpoint_anneal_projection"]["estimated_seconds_to_anneal_window"] is None


# ===========================================================================
# 2. Deliverable B — negative scales rejection & PinnedShardLoader docstring
# ===========================================================================

def test_score_richgate_10f_rejects_negative_scales(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    vocab_size = 64
    shift = (vocab_size - 1).bit_length()
    groups = {
        "uni": (
            np.asarray([4], dtype=np.int64),
            np.asarray([0, 1], dtype=np.int64),
            np.asarray([5], dtype=np.int64),
            np.asarray([1.0], dtype=np.float64),
        ),
        "bi": (
            np.asarray([(3 << shift) | 4], dtype=np.int64),
            np.asarray([0, 1], dtype=np.int64),
            np.asarray([5], dtype=np.int64),
            np.asarray([1.0], dtype=np.float64),
        ),
        "skip": (
            np.asarray([(2 << shift) | 4], dtype=np.int64),
            np.asarray([0, 1], dtype=np.int64),
            np.asarray([5], dtype=np.int64),
            np.asarray([1.0], dtype=np.float64),
        ),
    }
    rng = np.random.default_rng(11)
    f10 = rng.normal(0.0, 0.3, size=(32, 10)).astype(np.float64)
    f10[:, 0] = 1.0
    gate = cplm_lexical.fit_contextual_richgate_10f_noc3(
        f10,
        base_p=rng.uniform(0.1, 0.6, size=32),
        base_outside=rng.uniform(0.05, 0.3, size=32),
        lex_p_y=rng.uniform(0.1, 0.6, size=32),
        lex_active_mass=np.ones(32, dtype=np.float64),
    )
    req_path = tmp_path / "neg_scales.json"
    req_path.write_text(
        json.dumps(
            {
                "gate": gate.to_receipt_dict(),
                "groups": {k: [arr.tolist() for arr in v] for k, v in groups.items()},
                "context": [2, 3, 4],
                "target": 5,
                "base_novel_entropy": 0.8,
                "pointer_seen_mass": 0.1,
                "base_top1_prob": 0.4,
                "vocab_size": vocab_size,
                "sep_token_id": 15,
                "scales": [1.0, -0.1, 0.5],
            }
        ),
        encoding="utf-8",
    )
    with _capture_mmap_and_pt_opens() as (mmap_ev, pt_ev):
        with pytest.raises(ValueError, match="non-negative"):
            cplm_turnkey.score_richgate_10f_noc3_from_json_file(req_path, allowed_root=tmp_path)
        rc = cplm_turnkey.main(["--score-richgate-10f-json", str(req_path), "--allowed-root", str(tmp_path)])
    err = capsys.readouterr().err
    assert mmap_ev == []
    assert pt_ev == []
    assert rc == 2
    assert "non-negative" in err
    assert str(tmp_path) not in err


def test_pinned_shard_loader_docstring_documents_zero_mmap() -> None:
    doc = data_pipeline.PinnedShardLoader.__doc__ or ""
    assert "use_mmap" in doc
    assert "ORRERY_DISABLE_MMAP" in doc
    assert "_load_readonly_array_no_mmap" in doc
    close_doc = data_pipeline.PinnedShardLoader.close.__doc__ or ""
    assert "mmap handles" in close_doc
    assert "buffered arrays" in close_doc


# ===========================================================================
# 3. Deliverable C — 4 Wired Wave-18 Production AST Orphans
# ===========================================================================

def test_orphan_inspect_checkpoint_rotation_dir_and_cli(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    runs_dir = tmp_path / "runs"
    run_dir = runs_dir / "run-w15v-001"
    run_dir.mkdir(parents=True)
    # Placeholder files; must never be opened or memory-mapped.
    (run_dir / "state.step000000100.pt").write_bytes(b"not-opened")
    (run_dir / "state.step000000250.pt").write_bytes(b"not-opened")
    (run_dir / "milestone-best.pt").write_bytes(b"not-opened")
    (run_dir / "notes.txt").write_text("hi", encoding="utf-8")

    with _capture_mmap_and_pt_opens() as (mmap_ev, pt_ev):
        res = cplm_turnkey.inspect_checkpoint_rotation_dir(
            run_dir, allowed_root=tmp_path, keep_last=2
        )
    assert mmap_ev == []
    assert pt_ev == []
    assert res == {
        "schema": "orrery_checkpoint_rotation_inspection_v1",
        "run_dir": "run-w15v-001",
        "keep_last": 2,
        "rolling_count": 2,
        "steps": [100, 250],
        "latest_step": 250,
    }

    # CLI path
    with _capture_mmap_and_pt_opens() as (mmap_ev, pt_ev):
        rc = cplm_turnkey.main(
            ["--inspect-checkpoint-rotation", str(run_dir), "--allowed-root", str(tmp_path)]
        )
    out = capsys.readouterr().out
    assert mmap_ev == []
    assert pt_ev == []
    assert rc == 0
    assert json.loads(out) == res

    # Missing --allowed-root rejected
    with pytest.raises(SystemExit) as excinfo:
        cplm_turnkey.main(["--inspect-checkpoint-rotation", str(run_dir)])
    assert excinfo.value.code == 2
    _ = capsys.readouterr()

    # allowed_root=None rejected
    with pytest.raises(ValueError, match="allowed_root is required"):
        cplm_turnkey.inspect_checkpoint_rotation_dir(run_dir, allowed_root=None)

    # Bad keep_last rejected
    with pytest.raises(ValueError, match="keep_last"):
        cplm_turnkey.inspect_checkpoint_rotation_dir(run_dir, allowed_root=tmp_path, keep_last=0)
    with pytest.raises(ValueError, match="keep_last"):
        cplm_turnkey.inspect_checkpoint_rotation_dir(run_dir, allowed_root=tmp_path, keep_last=True)  # type: ignore[arg-type]

    # Traversal / escape / non-dir / non-runs layout rejected
    with pytest.raises(ValueError, match="Parent traversal"):
        cplm_turnkey.inspect_checkpoint_rotation_dir(runs_dir / ".." / "runs" / "run-w15v-001", allowed_root=tmp_path)

    confined = tmp_path / "other"
    confined.mkdir()
    with pytest.raises(ValueError, match="escapes allowed_root"):
        cplm_turnkey.inspect_checkpoint_rotation_dir(run_dir, allowed_root=confined)

    plain_file = tmp_path / "not_a_dir.txt"
    plain_file.write_text("x", encoding="utf-8")
    with pytest.raises(ValueError, match="existing directory"):
        cplm_turnkey.inspect_checkpoint_rotation_dir(plain_file, allowed_root=tmp_path)

    bad_parent = tmp_path / "not_runs" / "run-w15v-001"
    bad_parent.mkdir(parents=True)
    with pytest.raises(ValueError, match="runs"):
        cplm_turnkey.inspect_checkpoint_rotation_dir(bad_parent, allowed_root=tmp_path)

    # allowed_root=<base>/runs rejected because rotator.root (<base>) escapes allowed_root
    with pytest.raises(ValueError, match="parent root escapes allowed_root"):
        cplm_turnkey.inspect_checkpoint_rotation_dir(run_dir, allowed_root=runs_dir)


def test_inspect_checkpoint_rotation_dir_rejects_symlink_entry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run_dir = tmp_path / "runs" / "run-w15v-sym"
    run_dir.mkdir(parents=True)

    class _FakeSymlinkEntry:
        name = "state.step000000100.pt"

        def is_symlink(self) -> bool:
            return True

        def stat(self, *, follow_symlinks: bool = False) -> object:
            raise AssertionError("stat should not be needed after is_symlink() is True")

    @contextmanager
    def _fake_scandir(_path: str) -> Iterator[list[_FakeSymlinkEntry]]:
        yield [_FakeSymlinkEntry()]

    monkeypatch.setattr(cplm_turnkey.os, "scandir", _fake_scandir)
    with pytest.raises(ValueError, match="symlink"):
        cplm_turnkey.inspect_checkpoint_rotation_dir(run_dir, allowed_root=tmp_path)


def test_orphans_inspect_runtime_execution_protocol_and_cli(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.delenv("ORRERY_EXEC_ISOLATION", raising=False)
    with _capture_mmap_and_pt_opens() as (mmap_ev, pt_ev):
        res = cplm_turnkey.inspect_runtime_execution_protocol()
        rc = cplm_turnkey.main(["--inspect-runtime-protocol"])
    captured = capsys.readouterr()
    assert mmap_ev == []
    assert pt_ev == []
    assert rc == 0, captured.err
    assert res["schema"] == "orrery_runtime_execution_protocol_v1"
    assert res["execution_backend"] == execution_guard.inspect_selected_backend_capabilities()
    assert res["isolation_counters"] == isolation_counters()
    assert res["tool_protocol"] == tool_protocol.tool_protocol_summary()
    assert json.loads(captured.out) == res

    # Passive default when ORRERY_EXEC_ISOLATION is valid: zero spawn, probed=False
    monkeypatch.setenv("ORRERY_EXEC_ISOLATION", "wsl")
    passive = cplm_turnkey.inspect_runtime_execution_protocol()
    assert passive["execution_backend"] == {
        "configured": True,
        "backend": "wsl",
        "probed": False,
        "capabilities": {"languages": {}, "shells": {}},
    }
    rc_passive = cplm_turnkey.main(["--inspect-runtime-protocol"])
    out_passive = capsys.readouterr().out
    assert rc_passive == 0
    assert json.loads(out_passive)["execution_backend"]["probed"] is False

    # Empty and invalid ORRERY_EXEC_ISOLATION rejected with ExecutionRefused & CLI rc=2 (single-line sanitized)
    for bad_iso in ("", "bogus-backend"):
        monkeypatch.setenv("ORRERY_EXEC_ISOLATION", bad_iso)
        with pytest.raises(execution_guard.ExecutionRefused, match="unsupported isolation backend"):
            cplm_turnkey.inspect_runtime_execution_protocol()
        rc_bad = cplm_turnkey.main(["--inspect-runtime-protocol"])
        err_bad = capsys.readouterr().err
        assert rc_bad == 2
        assert len(err_bad.strip().splitlines()) == 1
        assert "unsupported isolation backend" in err_bad

    # Explicit mock adapter callable works directly
    def _mock_adapter(*, kind: str) -> dict[str, dict[str, str]]:
        assert kind == "capabilities"
        return {"languages": {"python": "3.12"}, "shells": {"bash": "5.2"}}

    mocked = cplm_turnkey.inspect_runtime_execution_protocol(adapter=_mock_adapter)
    assert mocked["execution_backend"] == {
        "configured": True,
        "capabilities": {"languages": {"python": "3.12"}, "shells": {"bash": "5.2"}},
    }


def test_wave18_wired_symbols_have_no_zero_caller_orphans() -> None:
    targets = {
        "rotation_summary": 0,
        "inspect_selected_backend_capabilities": 0,
        "isolation_counters": 0,
        "tool_protocol_summary": 0,
        "inspect_checkpoint_rotation_dir": 0,
        "inspect_runtime_execution_protocol": 0,
    }
    for py_path in (ROOT / "orrery").rglob("*.py"):
        tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name in targets:
                targets[node.name] += 1
            elif isinstance(node, ast.Name) and node.id in targets:
                targets[node.id] += 1
            elif isinstance(node, ast.Attribute) and node.attr in targets:
                targets[node.attr] += 1
    for sym, occ in targets.items():
        assert occ >= 2, f"{sym} has only {occ} production AST occurrence(s)"
