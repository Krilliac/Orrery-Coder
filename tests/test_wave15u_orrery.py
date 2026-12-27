"""Wave-15U regression & integration tests for Orrery-Coder.

Covers:
1. Deliverable A — ``eval_trajectory.py`` active ``OCP FP8 -> BF16`` cooldown & ``lr_mult < 0.9999``
   detection, ``"actively_annealing"`` status, ``_resolve_live_progress_display`` deduplication,
   and AST guarantee of zero ``import re``.
2. Deliverable B — ``PinnedShardLoader`` zero-``mmap`` read fallback via ``use_mmap=False`` and
   ``ORRERY_DISABLE_MMAP=1``, including sidecars, ``doc_shuffle=True``, byte-for-byte parity vs
   ``use_mmap=True``, size-change tamper rejection, and ``sys.addaudithook`` ``0`` ``mmap.__new__`` proof.
3. Deliverable C — All 4 wired Wave-17 production AST orphans:
   - ``OrreryConfig.has_delta_pillars`` & ``OrreryConfig.has_v3_pillars`` via ``pillar_summary()``
   - ``score_richgate_10f_noc3_context`` via ``score_richgate_10f_noc3_from_json_file`` + CLI
   - ``ProductKeyMicroMemory.pop_touched_slots`` via ``drain_pkm_touched_slots`` (with ``meta`` skip parity)
"""
from __future__ import annotations

import ast
import json
import math
import os
import subprocess
import sys
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

import numpy as np
import pytest
import torch
import torch.nn as nn

from orrery import (
    OrreryConfig,
    OrreryForCausalLM,
    cplm_lexical,
    cplm_turnkey,
    data_pipeline,
    delta_core,
    eval_trajectory,
)

ROOT = Path(__file__).resolve().parents[1]

_MMAP_EVENTS: list[str] = []
_AUDIT_INSTALLED = False


def _ensure_mmap_audit_hook() -> None:
    global _AUDIT_INSTALLED
    if _AUDIT_INSTALLED:
        return

    def _hook(event: str, _args: tuple[object, ...]) -> None:
        if event == "mmap.__new__":
            _MMAP_EVENTS.append(event)

    sys.addaudithook(_hook)
    _AUDIT_INSTALLED = True


@contextmanager
def _capture_mmap_events() -> Iterator[list[str]]:
    _ensure_mmap_audit_hook()
    start = len(_MMAP_EVENTS)
    captured: list[str] = []
    try:
        yield captured
    finally:
        captured.extend(_MMAP_EVENTS[start:])


def _tiny_cfg(**extra: object) -> OrreryConfig:
    base: dict[str, object] = dict(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        num_prelude_layers=1,
        num_trunk_layers=1,
        num_coda_layers=0,
        num_recursions=1,
        prelude_layer_types=["gqa"],
        trunk_layer_types=["gqa"],
        coda_layer_types=[],
        max_position_embeddings=64,
        bos_token_id=1,
        eos_token_id=2,
    )
    base.update(extra)
    return OrreryConfig(**base)


def _eval_lines_three_points(
    *,
    extra_lines: list[str] | None = None,
    lr_mult_seq: tuple[str | None, str | None, str | None] = (None, None, None),
    final_step: int = 6522,
    final_tok: int = 1_709_703_168,
) -> list[str]:
    lm0, lm1, lm2 = lr_mult_seq
    def _lm_seg(val: str | None) -> str:
        return f"lr_mult={val} | " if val is not None else ""

    lines = [
        f"step  2000/7630 | seq=4096 | loss=1.3500 | ce=1.3500 | {_lm_seg(lm0)}ep=0 | tok=524,288,000 | 7,000 tok/s | wall=30000.0s",
        "EVAL step 2000 (wall=30001.0s): {'val_bpb': 0.5500, 'val_loss': 1.35, 'val_ppl': 3.85, 'family_val_loss': {'py': {'val_bpb': 0.50, 'val_loss': 1.2, 'val_ppl': 3.3}}}",
        f"step  4500/7630 | seq=4096 | loss=1.1800 | ce=1.1800 | {_lm_seg(lm1)}ep=0 | tok=1,179,648,000 | 7,002 tok/s | wall=70000.0s",
        "EVAL step 4500 (wall=70001.0s): {'val_bpb': 0.5000, 'val_loss': 1.18, 'val_ppl': 3.25, 'family_val_loss': {'py': {'val_bpb': 0.46, 'val_loss': 1.1, 'val_ppl': 3.0}}}",
        f"step  6400/7630 | seq=4096 | loss=1.1000 | ce=1.1000 | {_lm_seg(lm1)}ep=0 | tok=1,677,721,600 | 7,004 tok/s | wall=99000.0s",
        "EVAL step 6400 (wall=99001.0s): {'val_bpb': 0.4800, 'val_loss': 1.10, 'val_ppl': 3.00, 'family_val_loss': {'py': {'val_bpb': 0.44, 'val_loss': 1.05, 'val_ppl': 2.86}}}",
    ]
    if extra_lines:
        lines.extend(extra_lines)
    lines.append(
        f"step  {final_step}/7630 | seq=4096 | loss=1.0954 | ce=1.0954 | {_lm_seg(lm2)}ep=0 | tok={final_tok:,} | 7,005 tok/s | wall=101554.8s"
    )
    return lines


# ===========================================================================
# 1. Deliverable A — eval_trajectory.py active cooldown & deduplication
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


def test_parse_progress_line_linear_backcompat_six_tuple() -> None:
    line = (
        "step  6522/7630 | seq=4096 | loss=1.0954 | ce=1.0954 | "
        "lr_mult=0.9685 | ep=0 | tok=1,709,703,168 | 7,005 tok/s | wall=101554.8s"
    )
    parsed6 = eval_trajectory._parse_progress_line_linear(line)
    assert parsed6 == (6522, 7630, 4096, 1_709_703_168, 7005.0, 101554.8)
    parsed7 = eval_trajectory._parse_progress_line_with_lr_mult(line)
    assert parsed7 == (6522, 7630, 4096, 1_709_703_168, 7005.0, 101554.8, 0.9685)


def test_eval_trajectory_active_cooldown_detection_all_cases() -> None:
    assert "actively_annealing" in eval_trajectory.ANNEAL_STATUSES

    # Case 1: Both OCP FP8 -> BF16 decay milestone and lr_mult < 0.9999 (exact Wave-15T Node1 E1 log shape)
    both_lines = _eval_lines_three_points(
        extra_lines=[
            "OCP FP8 -> BF16 decay at step 6486/7630 (frac=0.15, 120 modules switched)",
            "step  6500/7630 | seq=4096 | loss=1.0954 | ce=1.0954 | lr_mult=0.9878 | ep=0 | tok=1,703,936,000 | 7,005 tok/s | wall=101200.0s",
        ],
        lr_mult_seq=("1.0000", "1.0000", "0.9685"),
    )
    with _capture_mmap_events() as mmap_events:
        rep_both = eval_trajectory.analyze_eval_trajectory_lines(both_lines)
    assert mmap_events == []
    assert rep_both["latest_lr_mult"] == pytest.approx(0.9685, abs=1e-6)
    assert rep_both["fp8_to_bf16_decay_step"] == 6486

    # Case 2: lr_mult < 0.9999 only (no FP8 milestone line)
    rep_lr_only = eval_trajectory.analyze_eval_trajectory_lines(
        _eval_lines_three_points(lr_mult_seq=("1.0000", "1.0000", "0.9125"))
    )
    assert rep_lr_only["latest_lr_mult"] == pytest.approx(0.9125, abs=1e-6)
    assert rep_lr_only["fp8_to_bf16_decay_step"] is None

    # Case 3: FP8 -> BF16 milestone only (lr_mult == 1.0000 or absent)
    rep_fp8_only = eval_trajectory.analyze_eval_trajectory_lines(
        _eval_lines_three_points(
            extra_lines=["OCP FP8 -> BF16 decay at step 6486/7630 (frac=0.15, 120 modules switched)"],
            lr_mult_seq=("1.0000", "1.0000", "1.0000"),
        )
    )
    assert rep_fp8_only["latest_lr_mult"] == pytest.approx(1.0, abs=1e-6)
    assert rep_fp8_only["fp8_to_bf16_decay_step"] == 6486

    # Case 4: Constant LR control (lr_mult == 1.0000, no FP8 decay line) -> preserves ready_for_cosine_anneal
    rep_const = eval_trajectory.analyze_eval_trajectory_lines(
        _eval_lines_three_points(lr_mult_seq=("1.0000", "1.0000", "1.0000"))
    )
    assert rep_const["latest_lr_mult"] == pytest.approx(1.0, abs=1e-6)
    assert rep_const["fp8_to_bf16_decay_step"] is None

    # Case 5: Invalid lr_mult values (NaN, inf, -0.5, underscore) are rejected cleanly
    for bad_lm in ("NaN", "inf", "-inf", "-0.25", "0_5"):
        rep_bad = eval_trajectory.analyze_eval_trajectory_lines(
            _eval_lines_three_points(lr_mult_seq=(None, None, bad_lm))
        )
        assert rep_bad["latest_lr_mult"] is None
        assert rep_bad["latest_step"] == 6522

    # R2 polish: >4300-digit FP8 decay step & progress int tokens do not raise ValueError
    huge_digits = "5" * 5000
    assert eval_trajectory._parse_fp8_to_bf16_decay_step_linear(
        f"OCP FP8 -> BF16 decay at step {huge_digits}/7630 (frac=0.15, 120 modules switched)"
    ) is None
    assert eval_trajectory._parse_progress_line_with_lr_mult(
        f"step {huge_digits}/7630 | seq=4096 | tok=1024 | 100 tok/s | wall=1.0s"
    ) is None
    rep_huge_fp8 = eval_trajectory.analyze_eval_trajectory_lines(
        _eval_lines_three_points(
            extra_lines=[f"OCP FP8 -> BF16 decay at step {huge_digits}/7630 (frac=0.15, 120 modules switched)"],
            lr_mult_seq=("1.0000", "1.0000", "1.0000"),
        )
    )
    assert rep_huge_fp8["fp8_to_bf16_decay_step"] is None

    # R2 polish: lr_mult=-0.0 is normalized to +0.0
    rep_neg_zero = eval_trajectory.analyze_eval_trajectory_lines(
        _eval_lines_three_points(lr_mult_seq=("1.0000", "1.0000", "-0.0"))
    )
    assert rep_neg_zero["latest_lr_mult"] == 0.0
    assert math.copysign(1.0, rep_neg_zero["latest_lr_mult"]) == 1.0
    comp_neg_zero = eval_trajectory.compare_eval_trajectories({"nz": rep_neg_zero})
    nz_lm = comp_neg_zero["runs"]["nz"]["latest_lr_mult"]
    assert nz_lm == 0.0 and math.copysign(1.0, nz_lm) == 1.0

    # Compare all cases together + verify Markdown and text formatters
    comp = eval_trajectory.compare_eval_trajectories(
        {
            "e1_both": rep_both,
            "lr_only": rep_lr_only,
            "fp8_only": rep_fp8_only,
            "const_ctrl": rep_const,
        },
        target_tokens=2_000_000_000,
    )
    for label, exp_lm, exp_fp8 in (
        ("e1_both", 0.9685, 6486),
        ("lr_only", 0.9125, None),
        ("fp8_only", 1.0, 6486),
    ):
        r = comp["runs"][label]
        ar = r["anneal_readiness"]
        proj = ar["checkpoint_anneal_projection"]
        assert ar["anneal_status"] == "actively_annealing"
        assert proj["recommended_checkpoint_action"] == "monitor_active_cooldown_to_completion"
        assert "actively annealing in cooldown" in ar["recommendation"]
        assert r["latest_lr_mult"] == pytest.approx(exp_lm, abs=1e-6)
        assert r["fp8_to_bf16_decay_step"] == exp_fp8
        assert proj["latest_lr_mult"] == pytest.approx(exp_lm, abs=1e-6)
        assert proj["fp8_to_bf16_decay_step"] == exp_fp8

    r_const = comp["runs"]["const_ctrl"]
    assert r_const["anneal_readiness"]["anneal_status"] == "ready_for_cosine_anneal"
    assert (
        r_const["anneal_readiness"]["checkpoint_anneal_projection"]["recommended_checkpoint_action"]
        == "trigger_cosine_anneal_from_latest_ckpt"
    )

    md = eval_trajectory.format_eval_comparison_markdown(comp)
    txt = eval_trajectory.format_eval_comparison_text(comp)
    assert "actively_annealing" in md and "monitor_active_cooldown_to_completion" in md
    assert "6400 (live 6522)" in md
    assert "ready_for_cosine_anneal" in md
    assert "actively_annealing" in txt and "monitor_active_cooldown_to_completion" in txt
    assert "step=6400 live_step=6522" in txt
    assert "ready_for_cosine_anneal" in txt

    # Verify insufficient_evals still takes priority over active cooldown flags
    rep_short = eval_trajectory.analyze_eval_trajectory_lines(
        [
            "OCP FP8 -> BF16 decay at step 100/1000 (frac=0.15, 4 modules switched)",
            "step  120/1000 | seq=4096 | loss=1.5 | lr_mult=0.9000 | ep=0 | tok=491,520 | 5,000 tok/s | wall=100.0s",
            "EVAL step 120 (wall=101.0s): {'val_bpb': 0.8}",
        ]
    )
    comp_short = eval_trajectory.compare_eval_trajectories({"short": rep_short}, min_evals_for_anneal=3)
    assert comp_short["runs"]["short"]["anneal_readiness"]["anneal_status"] == "insufficient_evals"

    # Shared helper direct check
    ev, lv, lp, ep, ahead = eval_trajectory._resolve_live_progress_display(
        {
            "latest_eval_step": 6400,
            "live_step": 6522,
            "live_pct_target": 85.49,
            "eval_pct_target": 83.89,
        }
    )
    assert (ev, lv, lp, ep, ahead) == (6400, 6522, 85.49, 83.89, True)
    _, _, _, _, not_ahead = eval_trajectory._resolve_live_progress_display(
        {
            "latest_eval_step": 6400,
            "live_step": 6400,
            "pct_target_tokens": 83.89,
            "eval_pct_target": 83.89,
        }
    )
    assert not_ahead is False


# ===========================================================================
# 2. Deliverable B — PinnedShardLoader zero-mmap fallback
# ===========================================================================

def _write_synthetic_shard_and_sidecar(root: Path, n_tokens: int = 512) -> tuple[Path, Path]:
    rng = np.random.default_rng(12345)
    tokens = rng.integers(3, 200, size=n_tokens, dtype=np.uint16)
    # Place BOS tokens to create several documents for doc_shuffle=True.
    for pos in (0, 77, 160, 255, 340, 430):
        tokens[pos] = 1
    side = rng.integers(0, 2, size=n_tokens, dtype=np.uint8)
    shard_path = root / "train_000.bin"
    side_path = root / "train_000.mask.bin"
    shard_path.write_bytes(tokens.astype("<u2").tobytes())
    side_path.write_bytes(side.tobytes())
    return shard_path, side_path


def test_pinned_shard_loader_no_mmap_parity_and_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    shard_path, side_path = _write_synthetic_shard_and_sidecar(tmp_path, n_tokens=512)
    spec = data_pipeline.SidecarSpec(paths=(side_path,), fill_inserted=1, fill_pad=0)

    # Run use_mmap=True reference + ORRERY_DISABLE_MMAP=1 override check in a fresh subprocess so
    # the main pytest process executes 0 mmap calls even if an earlier test installed a permanent
    # sys.addaudithook(forbid_mmap).
    child_env = os.environ.copy()
    child_env["CUDA_VISIBLE_DEVICES"] = "-1"
    child_env["HIP_VISIBLE_DEVICES"] = ""
    child_env["ROCR_VISIBLE_DEVICES"] = ""
    child_env["OMP_NUM_THREADS"] = "2"
    child_env["ORRERY_DISABLE_MMAP"] = "1"
    child_env["PYTHONPATH"] = str(ROOT) + (
        os.pathsep + child_env["PYTHONPATH"] if child_env.get("PYTHONPATH") else ""
    )
    child_code = """
import json, os, sys
from pathlib import Path
from orrery import data_pipeline

shard_path = Path(sys.argv[1])
side_path = Path(sys.argv[2])
spec = data_pipeline.SidecarSpec(paths=(side_path,), fill_inserted=1, fill_pad=0)

batches = []
with data_pipeline.PinnedShardLoader(
    shard_path,
    seq_len=32,
    batch_size=4,
    pin_memory=False,
    doc_shuffle=True,
    epoch_seed=99,
    allow_epochs=True,
    sidecars={"mask": spec},
    use_mmap=True,
) as ref_loader:
    ref_use_mmap = ref_loader.use_mmap
    ref_has_mmap = any(getattr(arr, "_mmap", None) is not None for arr in (ref_loader._mmaps or []) if arr is not None)
    for _ in range(3):
        rx, ry, rside = ref_loader.next_batch("cpu")
        batches.append({
            "x": rx.tolist(),
            "y": ry.tolist(),
            "side": {k: v.tolist() for k, v in rside.items()},
        })

with data_pipeline.PinnedShardLoader(
    shard_path,
    seq_len=32,
    batch_size=4,
    pin_memory=False,
    sidecars={"mask": spec},
    use_mmap=True,
) as override_loader:
    override_use_mmap = override_loader.use_mmap
    override_has_mmap = any(
        getattr(arr, "_mmap", None) is not None for arr in (override_loader._mmaps or []) if arr is not None
    )

os.environ.pop("ORRERY_DISABLE_MMAP", None)
with data_pipeline.PinnedShardLoader(
    shard_path,
    seq_len=32,
    batch_size=4,
    pin_memory=False,
) as default_loader:
    default_use_mmap = default_loader.use_mmap

print(json.dumps({
    "ref_use_mmap": ref_use_mmap,
    "ref_has_mmap": ref_has_mmap,
    "override_use_mmap": override_use_mmap,
    "override_has_mmap": override_has_mmap,
    "default_use_mmap": default_use_mmap,
    "batches": batches,
}))
"""
    proc = subprocess.run(
        [sys.executable, "-X", "utf8", "-c", child_code, str(shard_path), str(side_path)],
        check=True,
        capture_output=True,
        text=True,
        env=child_env,
        cwd=str(ROOT),
    )
    child_res = json.loads(proc.stdout)
    assert child_res["ref_use_mmap"] is True
    assert child_res["ref_has_mmap"] is True
    # Explicit use_mmap=True overrides ORRERY_DISABLE_MMAP=1
    assert child_res["override_use_mmap"] is True
    assert child_res["override_has_mmap"] is True
    # Unset ORRERY_DISABLE_MMAP -> default use_mmap=True preserved
    assert child_res["default_use_mmap"] is True
    ref_batches = [
        (
            torch.tensor(b["x"], dtype=torch.int64),
            torch.tensor(b["y"], dtype=torch.int64),
            {k: torch.tensor(v, dtype=torch.uint8) for k, v in b["side"].items()},
        )
        for b in child_res["batches"]
    ]

    # Explicit use_mmap=False -> zero mmap.__new__ events + byte-for-byte identical batches
    with _capture_mmap_events() as mmap_events:
        with data_pipeline.PinnedShardLoader(
            shard_path,
            seq_len=32,
            batch_size=4,
            pin_memory=False,
            doc_shuffle=True,
            epoch_seed=99,
            allow_epochs=True,
            sidecars={"mask": spec},
            use_mmap=False,
        ) as loader:
            assert loader.use_mmap is False
            assert loader._mmaps is not None
            for arr in loader._mmaps:
                if arr is not None:
                    assert not arr.flags.writeable
                    assert getattr(arr, "_mmap", None) is None
            for maps in loader._sidecar_mmaps.values():
                for arr in maps:
                    if arr is not None:
                        assert not arr.flags.writeable
                        assert getattr(arr, "_mmap", None) is None
            for rx, ry, rside in ref_batches:
                nx, ny, nside = loader.next_batch("cpu")
                assert torch.equal(nx, rx)
                assert torch.equal(ny, ry)
                assert set(nside) == set(rside)
                for k in rside:
                    assert torch.equal(nside[k], rside[k])
    assert mmap_events == []

    # ORRERY_DISABLE_MMAP=1 -> automatically selects zero-mmap mode with zero mmap.__new__ events
    monkeypatch.setenv("ORRERY_DISABLE_MMAP", "1")
    with _capture_mmap_events() as env_mmap_events:
        with data_pipeline.PinnedShardLoader(
            shard_path,
            seq_len=32,
            batch_size=4,
            pin_memory=False,
            doc_shuffle=True,
            epoch_seed=99,
            allow_epochs=True,
            sidecars={"mask": spec},
        ) as env_loader:
            assert env_loader.use_mmap is False
            nx, ny, nside = env_loader.next_batch("cpu")
            assert torch.equal(nx, ref_batches[0][0])
            assert torch.equal(ny, ref_batches[0][1])
            assert torch.equal(nside["mask"], ref_batches[0][2]["mask"])
    assert env_mmap_events == []

    monkeypatch.delenv("ORRERY_DISABLE_MMAP", raising=False)

    # Size-change tamper rejection on short read and trailing bytes
    with pytest.raises(ValueError, match="changed size while the loader was opening it"):
        data_pipeline._load_readonly_array_no_mmap(
            shard_path, dtype=np.dtype("<u2"), expected_count=513, label="Shard"
        )
    with pytest.raises(ValueError, match="changed size while the loader was opening it"):
        data_pipeline._load_readonly_array_no_mmap(
            shard_path, dtype=np.dtype("<u2"), expected_count=511, label="Shard"
        )


# ===========================================================================
# 3. Deliverable C — 4 Wired Wave-17 Production AST Orphans
# ===========================================================================

def test_orphans_has_delta_and_v3_pillars_via_pillar_summary() -> None:
    base_cfg = _tiny_cfg()
    base_model = OrreryForCausalLM(base_cfg)
    assert base_cfg.pillar_summary() == {
        "has_delta_pillars": False,
        "has_v3_pillars": False,
        "effective_depth": 2,
    }
    assert base_model.pillar_summary() == base_cfg.pillar_summary()

    delta_cfg = _tiny_cfg(use_pkm_memory=True, pkm_subkeys=4, pkm_top_k=2, pkm_dim=8, pkm_device="cpu")
    delta_model = OrreryForCausalLM(delta_cfg)
    ds = delta_model.pillar_summary()
    assert ds["has_delta_pillars"] is True
    assert ds["has_v3_pillars"] is False
    assert ds["effective_depth"] == 2

    v3_cfg = _tiny_cfg(use_boundary_deliberation=True, deliberation_max_steps=2)
    vs = v3_cfg.pillar_summary()
    assert vs["has_v3_pillars"] is True
    assert vs["effective_depth"] == 2


def test_orphan_score_richgate_10f_noc3_from_json_file_and_cli(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    vocab_size = 64
    shift = (vocab_size - 1).bit_length()
    groups = {
        "uni": (
            np.asarray([4], dtype=np.int64),
            np.asarray([0, 2], dtype=np.int64),
            np.asarray([5, 6], dtype=np.int64),
            np.asarray([0.6, 0.4], dtype=np.float64),
        ),
        "bi": (
            np.asarray([(3 << shift) | 4], dtype=np.int64),
            np.asarray([0, 2], dtype=np.int64),
            np.asarray([5, 7], dtype=np.int64),
            np.asarray([0.75, 0.25], dtype=np.float64),
        ),
        "skip": (
            np.asarray([(2 << shift) | 4], dtype=np.int64),
            np.asarray([0, 2], dtype=np.int64),
            np.asarray([5, 8], dtype=np.int64),
            np.asarray([0.5, 0.5], dtype=np.float64),
        ),
    }
    rng = np.random.default_rng(7)
    f10 = rng.normal(0.0, 0.3, size=(48, 10)).astype(np.float64)
    f10[:, 0] = 1.0
    gate = cplm_lexical.fit_contextual_richgate_10f_noc3(
        f10,
        base_p=rng.uniform(0.1, 0.6, size=48),
        base_outside=rng.uniform(0.05, 0.3, size=48),
        lex_p_y=rng.uniform(0.1, 0.6, size=48),
        lex_active_mass=np.ones(48, dtype=np.float64),
    )
    expected = cplm_lexical.score_richgate_10f_noc3_context(
        gate.to_receipt_dict(),
        groups,
        [2, 3, 4],
        5,
        base_novel_entropy=0.8,
        pointer_seen_mass=0.1,
        base_top1_prob=0.4,
        vocab_size=vocab_size,
        sep_token_id=15,
    )

    req_path = tmp_path / "richgate_ctx.json"
    req_payload = {
        "gate": gate.to_receipt_dict(),
        "groups": {
            k: [arr.tolist() for arr in v]
            for k, v in groups.items()
        },
        "context": [2, 3, 4],
        "target": 5,
        "base_novel_entropy": 0.8,
        "pointer_seen_mass": 0.1,
        "base_top1_prob": 0.4,
        "vocab_size": vocab_size,
        "sep_token_id": 15,
        "scales": [1.0, 1.0, 0.5],
    }
    req_path.write_text(json.dumps(req_payload), encoding="utf-8")

    with _capture_mmap_events() as mmap_events:
        actual = cplm_turnkey.score_richgate_10f_noc3_from_json_file(req_path, allowed_root=tmp_path)
    assert mmap_events == []
    assert actual == expected

    rc = cplm_turnkey.main(["--score-richgate-10f-json", str(req_path), "--allowed-root", str(tmp_path)])
    captured = capsys.readouterr()
    assert rc == 0, captured.err
    assert json.loads(captured.out) == expected

    # Missing --allowed-root rejected
    with pytest.raises(SystemExit) as excinfo:
        cplm_turnkey.main(["--score-richgate-10f-json", str(req_path)])
    assert excinfo.value.code == 2
    _ = capsys.readouterr()

    # allowed_root=None rejected fail-closed
    with pytest.raises(ValueError, match="allowed_root is required"):
        cplm_turnkey.score_richgate_10f_noc3_from_json_file(req_path, allowed_root=None)

    # Escape outside allowed_root rejected with sanitized single-line stderr
    confined_dir = tmp_path / "confined"
    confined_dir.mkdir()
    with pytest.raises(ValueError, match="escapes allowed_root"):
        cplm_turnkey.score_richgate_10f_noc3_from_json_file(req_path, allowed_root=confined_dir)
    rc_esc = cplm_turnkey.main(["--score-richgate-10f-json", str(req_path), "--allowed-root", str(confined_dir)])
    err_esc = capsys.readouterr().err
    assert rc_esc == 2
    assert len(err_esc.strip().splitlines()) == 1
    assert str(tmp_path) not in err_esc

    # Overflow int / non-finite float / bad ptr / unsupported group rejected
    bad_group = tmp_path / "bad_group.json"
    bad_payload = dict(req_payload)
    bad_payload["groups"] = {"invalid": [[], [0], [], []]}
    bad_group.write_text(json.dumps(bad_payload), encoding="utf-8")
    with pytest.raises(ValueError, match="unsupported lexical group"):
        cplm_turnkey.score_richgate_10f_noc3_from_json_file(bad_group, allowed_root=tmp_path)

    huge_int = tmp_path / "huge_int.json"
    huge_payload = dict(req_payload)
    huge_payload["context"] = [10**25]
    huge_int.write_text(json.dumps(huge_payload), encoding="utf-8")
    with pytest.raises(ValueError, match="int64"):
        cplm_turnkey.score_richgate_10f_noc3_from_json_file(huge_int, allowed_root=tmp_path)

    nf_path = tmp_path / "nf.json"
    nf_path.write_text(
        json.dumps(req_payload).replace("0.8", "1e999", 1),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="non-finite"):
        cplm_turnkey.score_richgate_10f_noc3_from_json_file(nf_path, allowed_root=tmp_path)
    rc_nf = cplm_turnkey.main(["--score-richgate-10f-json", str(nf_path), "--allowed-root", str(tmp_path)])
    err_nf = capsys.readouterr().err
    assert rc_nf == 2
    assert len(err_nf.strip().splitlines()) == 1
    assert str(tmp_path) not in err_nf

    bad_ptr = tmp_path / "bad_ptr.json"
    bad_ptr_payload = dict(req_payload)
    bad_ptr_payload["groups"] = {"uni": [[4], [0, 99], [5, 6], [0.6, 0.4]]}
    bad_ptr.write_text(json.dumps(bad_ptr_payload), encoding="utf-8")
    with pytest.raises(ValueError, match="ptr bounds"):
        cplm_turnkey.score_richgate_10f_noc3_from_json_file(bad_ptr, allowed_root=tmp_path)

    # R2 polish: unsorted/duplicate/negative keys, out-of-range ids, negative weights, out-of-range context
    for label, mutate, pattern in (
        ("unsorted_keys", lambda d: d.update(groups={"uni": [[9, 4], [0, 1, 2], [5, 6], [0.6, 0.4]]}), "strictly increasing"),
        ("dup_keys", lambda d: d.update(groups={"uni": [[4, 4], [0, 1, 2], [5, 6], [0.6, 0.4]]}), "strictly increasing"),
        ("neg_keys", lambda d: d.update(groups={"uni": [[-1, 4], [0, 1, 2], [5, 6], [0.6, 0.4]]}), "non-negative"),
        ("bad_ids_high", lambda d: d.update(groups={"uni": [[4], [0, 2], [5, vocab_size], [0.6, 0.4]]}), r"ids must be in \[0, vocab_size\)"),
        ("bad_ids_neg", lambda d: d.update(groups={"uni": [[4], [0, 2], [-1, 6], [0.6, 0.4]]}), r"ids must be in \[0, vocab_size\)"),
        ("neg_weights", lambda d: d.update(groups={"uni": [[4], [0, 2], [5, 6], [0.6, -0.1]]}), "finite and non-negative"),
        ("bad_ctx_high", lambda d: d.update(context=[2, vocab_size, 4]), r"context tokens must be in \[0, vocab_size\)"),
    ):
        p_case = tmp_path / f"r2_{label}.json"
        payload_case = json.loads(json.dumps(req_payload))
        mutate(payload_case)
        p_case.write_text(json.dumps(payload_case), encoding="utf-8")
        with pytest.raises(ValueError, match=pattern):
            cplm_turnkey.score_richgate_10f_noc3_from_json_file(p_case, allowed_root=tmp_path)


def test_orphan_pop_touched_slots_via_drain_pkm_touched_slots() -> None:
    pkm1 = delta_core.ProductKeyMicroMemory(hidden_size=16, subkeys=4, top_k=2, pkm_dim=8, pkm_device="cpu")
    pkm2 = delta_core.ProductKeyMicroMemory(hidden_size=16, subkeys=4, top_k=2, pkm_dim=8, pkm_device="cpu")
    with torch.device("meta"):
        pkm_meta = delta_core.ProductKeyMicroMemory(hidden_size=16, subkeys=4, top_k=2, pkm_dim=8, pkm_device="cpu")

    pkm1._touched_slot_chunks.append(torch.tensor([3, 1, 3], dtype=torch.long))
    pkm2._touched_slot_chunks.append(torch.tensor([5, 2], dtype=torch.long))

    drained = delta_core.drain_pkm_touched_slots(nn.Sequential(pkm1, pkm2, pkm_meta))
    assert drained == {
        "module_count": 2,
        "skipped_meta_modules": 1,
        "touched_module_count": 2,
        "total_unique_touched_slots": 4,
        "per_module_touched": {
            "0": [1, 3],
            "1": [2, 5],
        },
    }

    # Second drain returns empty lists (pop semantics)
    drained2 = delta_core.drain_pkm_touched_slots(nn.Sequential(pkm1, pkm2, pkm_meta))
    assert drained2 == {
        "module_count": 2,
        "skipped_meta_modules": 1,
        "touched_module_count": 0,
        "total_unique_touched_slots": 0,
        "per_module_touched": {
            "0": [],
            "1": [],
        },
    }

    # OrreryForCausalLM method wiring (both materialized and meta)
    cfg_pkm = _tiny_cfg(use_pkm_memory=True, pkm_subkeys=4, pkm_top_k=2, pkm_dim=8, pkm_device="cpu")
    m_pkm = OrreryForCausalLM(cfg_pkm)
    m_pkm.model.pkm._touched_slot_chunks.append(torch.tensor([7, 0, 7], dtype=torch.long))
    res_m = m_pkm.drain_pkm_touched_slots()
    assert res_m == {
        "module_count": 1,
        "skipped_meta_modules": 0,
        "touched_module_count": 1,
        "total_unique_touched_slots": 2,
        "per_module_touched": {"model.pkm": [0, 7]},
    }
    assert m_pkm.drain_pkm_touched_slots()["total_unique_touched_slots"] == 0

    with torch.device("meta"):
        m_meta = OrreryForCausalLM(cfg_pkm)
    assert m_meta.drain_pkm_touched_slots() == {
        "module_count": 0,
        "skipped_meta_modules": 1,
        "touched_module_count": 0,
        "total_unique_touched_slots": 0,
        "per_module_touched": {},
    }
