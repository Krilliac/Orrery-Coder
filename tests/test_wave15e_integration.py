"""Wave-15E integration & regression tests.

Covers all four Wave-15E deliverables on CPU-only PyTorch with zero GPU VRAM and zero mmap:
  1. Daybreak wave19/lane01 P2: persist & restore `warm_append_origin_denom` across 2+ resumes
     (including backward compatibility for legacy pre-fix states omitting `warm_append_origin_denom`).
  2. Wave19/lane08 W19-N01: reject incomplete A1/A2 warm-append checkpoints (progress < 1.0,
     non-finite, invalid base/mode) in `export_gguf.py` preflight before opening shards or writing
     any output files; accept progress == 1.0 and legacy/ordinary checkpoints.
  3. Wave19/lane02 J3: composable `20L -> 28L 12x1` depth+expert growth (`A2`) with exact
     `0.0000000` ordinary, stitched, and forced-solo logit drift on both plain and active C3 donors;
     row-exact split-router `0.15x/1.0x` AdamW differential LR matching an independent native AdamW
     reference (`0.0` max error); specialist rehearsal rotation & exception-safe restore; and
     bit-exact mid-warmup / boundary / post-thaw save & resume.
  4. Wave19/lane07 W18-N05: `ResidualHealthGraft.calibrate_baselines` (token-weighted RMS,
     surprise ceiling, full state restore on success/failure) and `calibrate_3x1_router_ridge.py`
     `--mode health-baselines` `residual_health_graft.pt` round-trip (`weights_only=True, mmap=False`)
     with strict path-confinement & symlink/reparse rejection.
"""
from __future__ import annotations

import hashlib
import inspect
import json
import math
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import safetensors
from safetensors.torch import save_file
import torch
import torch.nn as nn
import torch.nn.functional as F

from orrery import calibrate_3x1_router_ridge as ridge_mod
from orrery import export_gguf
from orrery.checkpointing import compute_tokenizer_sha256, load_training_state, save_training_state
from orrery.configuration_orrery import OrreryConfig
from orrery.modeling_orrery import FlexOlmoMoEFFN, OrreryForCausalLM
from orrery.muon import build_fused_adamw_with_sparse_engram
from orrery.residual_health_gate import (
    ResidualHealthConfig,
    ResidualHealthGraft,
    residual_health_checkpoint_state,
    restore_residual_health_checkpoint,
)
from orrery.stream_grow_coder import stream_grow_depth
from orrery.train_lm import (
    SpecialistRehearsal,
    build_arg_parser as build_train_parser,
    classify_growth_donor_params,
    compute_warm_append_progress,
    freeze_donor_params_for_growth_warmup,
    rehearsal_expert,
    resolve_warm_append_origin,
    split_growth_router_rows,
    unfreeze_donor_and_rebuild_optimizer,
)

# Install a process-wide audit counter for Python mmap creations (gated per-test so sibling suites aren't affected).
_MMAP_CALLS: list[tuple[Any, ...]] = []
_AUDIT_INSTALLED = False
_AUDIT_ACTIVE = False


def _mmap_audit_hook(event: str, args: tuple[Any, ...]) -> None:
    if _AUDIT_ACTIVE and event == "mmap.__new__":
        _MMAP_CALLS.append(args)
        raise RuntimeError(f"mmap.__new__ is forbidden in Wave-15E tests: {args!r}")


def _ensure_mmap_audit() -> None:
    global _AUDIT_INSTALLED
    if not _AUDIT_INSTALLED:
        sys.addaudithook(_mmap_audit_hook)
        _AUDIT_INSTALLED = True


@pytest.fixture(autouse=True)
def _cpu_only_no_mmap(monkeypatch: pytest.MonkeyPatch):
    global _AUDIT_ACTIVE
    _ensure_mmap_audit()
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "-1")
    monkeypatch.setenv("HIP_VISIBLE_DEVICES", "")
    monkeypatch.setenv("ROCR_VISIBLE_DEVICES", "")
    monkeypatch.setenv("OMP_NUM_THREADS", "2")
    assert not torch.cuda.is_available()
    _MMAP_CALLS.clear()
    _AUDIT_ACTIVE = True
    try:
        yield
        assert len(_MMAP_CALLS) == 0, f"Unexpected mmap.__new__ calls: {_MMAP_CALLS}"
    finally:
        _AUDIT_ACTIVE = False


def _write_verified_manifest(
    data_dir: Path, tok_dir: Path, tokens: np.ndarray, *, vocab_size: int
) -> Path:
    data_dir.mkdir(parents=True, exist_ok=True)
    train_arr = np.asarray(tokens, dtype=np.dtype("<u2"))
    val_arr = train_arr[: max(8, min(32, train_arr.size))]
    train_bin = data_dir / "train.bin"
    val_bin = data_dir / "val.bin"
    train_bin.write_bytes(train_arr.tobytes())
    val_bin.write_bytes(val_arr.tobytes())
    tok_sha = compute_tokenizer_sha256(tok_dir)
    manifest = {
        "format_version": 1,
        "dataset": "synthetic_wave15e",
        "split_seed": 1337,
        "vocab_size": int(vocab_size),
        "eos_token_id": 2,
        "bos_token_id": 1,
        "doc_start_token_id": 1,
        "tokenizer_dir": str(tok_dir),
        "tokenizer_sha256": tok_sha,
        "tokenizer_sidecars_sha256": {},
        "doc_ranges": {"tokenizer_skip": [0, 0], "val": [0, 1], "train": [1, 2]},
        "token_counts": {"train": int(train_arr.size), "val": int(val_arr.size)},
        "shards": {
            "train": {
                "filename": "train.bin",
                "num_tokens": int(train_arr.size),
                "num_bytes": int(train_arr.nbytes),
                "sha256": hashlib.sha256(train_bin.read_bytes()).hexdigest(),
            },
            "val": {
                "filename": "val.bin",
                "num_tokens": int(val_arr.size),
                "num_bytes": int(val_arr.nbytes),
                "sha256": hashlib.sha256(val_bin.read_bytes()).hexdigest(),
            },
        },
    }
    m_path = data_dir / "manifest.json"
    m_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return m_path


def _make_tiny_j3_donor_config(*, with_c3: bool = False, num_trunk_layers: int = 20) -> OrreryConfig:
    return OrreryConfig(
        vocab_size=41,
        hidden_size=8,
        intermediate_size=12,
        shared_expert_intermediate_size=16,
        num_prelude_layers=0,
        num_trunk_layers=num_trunk_layers,
        num_coda_layers=0,
        num_recursions=1,
        prelude_layer_types=[],
        trunk_layer_types=["gqa"] * num_trunk_layers,
        coda_layer_types=[],
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=4,
        max_position_embeddings=32,
        num_experts=3,
        num_experts_per_tok=1,
        use_aux_loss_free_router=True,
        router_bias_mode="pi",
        router_aux_loss_coef=0.0,
        tie_word_embeddings=True,
        attn_value_residual=True,
        moe_use_domain_posterior_router=with_c3,
        moe_num_domains=3,
        moe_ordinary_shared_adapter_rank=2 if with_c3 else 0,
        logit_softcap=0.0,
    )


def _save_hf_no_mmap(model: OrreryForCausalLM, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    model.config.save_pretrained(out_dir)
    sd = {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}
    if getattr(model.config, "tie_word_embeddings", True):
        sd.pop("lm_head.weight", None)
    save_file(sd, str(out_dir / "model.safetensors"), metadata={"format": "pt"})


def _load_hf_no_mmap(ckpt_dir: Path) -> OrreryForCausalLM:
    return OrreryForCausalLM.from_pretrained(
        ckpt_dir, local_files_only=True, dtype=torch.float32, disable_mmap=True
    )


def _init_nonzero_c3_controls(model: OrreryForCausalLM, seed: int = 123) -> None:
    gen = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for m in model.modules():
            if not isinstance(m, FlexOlmoMoEFFN) or m.num_experts <= 1:
                continue
            if m.exp_probs_b is not None:
                m.exp_probs_b.copy_(torch.randn(m.exp_probs_b.shape, generator=gen) * 0.1)
            if m.domain_posterior_proj is not None:
                m.domain_posterior_proj.weight.copy_(
                    torch.randn(m.domain_posterior_proj.weight.shape, generator=gen) * 0.4
                )
                m.domain_posterior_proj.weight.requires_grad_(False)
                if m.domain_posterior_proj.bias is not None:
                    m.domain_posterior_proj.bias.copy_(
                        torch.randn(m.domain_posterior_proj.bias.shape, generator=gen) * 0.2
                    )
                    m.domain_posterior_proj.bias.requires_grad_(False)
            if m.router_domain_bias is not None:
                m.router_domain_bias.weight.copy_(
                    torch.randn(m.router_domain_bias.weight.shape, generator=gen) * 0.5
                )
            if m.router_logit_bias is not None:
                m.router_logit_bias.copy_(torch.randn(m.router_logit_bias.shape, generator=gen) * 0.3)
            if m.router_log_temp is not None:
                m.router_log_temp.copy_(torch.randn(m.router_log_temp.shape, generator=gen) * 0.2)
            if m.ordinary_adapter_u is not None and m.ordinary_adapter_v is not None:
                m.ordinary_adapter_u.weight.copy_(
                    torch.randn(m.ordinary_adapter_u.weight.shape, generator=gen) * 0.25
                )
                m.ordinary_adapter_v.weight.copy_(
                    torch.randn(m.ordinary_adapter_v.weight.shape, generator=gen) * 0.25
                )


def _eval_stitched(model: OrreryForCausalLM, ids: torch.Tensor) -> torch.Tensor:
    """Evaluate logits with two token-range switches across active branch experts."""
    blocks = [m for m in model.modules() if isinstance(m, FlexOlmoMoEFFN) and m.num_experts > 1]
    saved = [(m, m._active_branch_expert, m._force_active_branch_weight) for m in blocks]
    try:
        seq = ids.shape[1]
        c1, c2 = seq // 3, (2 * seq) // 3
        ranges = [(0, c1, 0), (c1, c2, 1), (c2, seq, 2)]
        outs = []
        for s, e, exp_idx in ranges:
            for m in blocks:
                m._active_branch_expert = exp_idx
                m._force_active_branch_weight = 1.0
            outs.append(model(input_ids=ids[:, s:e], use_cache=False).logits)
        return torch.cat(outs, dim=1)
    finally:
        for m, act, w in saved:
            m._active_branch_expert = act
            m._force_active_branch_weight = w


def _eval_forced(model: OrreryForCausalLM, ids: torch.Tensor, expert_idx: int) -> torch.Tensor:
    blocks = [m for m in model.modules() if isinstance(m, FlexOlmoMoEFFN) and m.num_experts > 1]
    saved = [(m, m._active_branch_expert, m._force_active_branch_weight) for m in blocks]
    try:
        for m in blocks:
            m._active_branch_expert = expert_idx
            m._force_active_branch_weight = 1.0
        return model(input_ids=ids, use_cache=False).logits
    finally:
        for m, act, w in saved:
            m._active_branch_expert = act
            m._force_active_branch_weight = w


# ---------------------------------------------------------------------------
# Deliverable 1 — Daybreak wave19/lane01 P2: warm_append_origin_denom
# ---------------------------------------------------------------------------


def test_d1_warm_append_origin_denom_two_resumes_and_legacy_compat() -> None:
    # 1st resume from legacy state at step 40, progress 0.4, CLI ramp 100 -> denom 60.
    o_step, o_prog, denom = resolve_warm_append_origin(
        start_step=40, ramp_steps=100, saved_progress=0.4, resumed_extra={}
    )
    assert (o_step, o_prog, denom) == (40, 0.4, 60)
    p60_before = compute_warm_append_progress(60, ramp_steps=denom, origin_step=o_step, origin_progress=o_prog)
    assert p60_before == pytest.approx(0.6)

    # 2nd resume WITH persisted warm_append_origin_denom=60 -> must NOT regress 0.6 -> 0.52!
    o_step2, o_prog2, denom2 = resolve_warm_append_origin(
        start_step=60,
        ramp_steps=100,
        saved_progress=p60_before,
        resumed_extra={
            "warm_append_origin_step": o_step,
            "warm_append_origin_progress": o_prog,
            "warm_append_origin_denom": denom,
        },
    )
    assert (o_step2, o_prog2, denom2) == (40, 0.4, 60)
    p60_after = compute_warm_append_progress(60, ramp_steps=denom2, origin_step=o_step2, origin_progress=o_prog2)
    assert p60_after == pytest.approx(0.6)
    assert p60_after >= p60_before
    assert compute_warm_append_progress(80, ramp_steps=denom2, origin_step=o_step2, origin_progress=o_prog2) == pytest.approx(0.8)
    assert compute_warm_append_progress(100, ramp_steps=denom2, origin_step=o_step2, origin_progress=o_prog2) == 1.0
    assert compute_warm_append_progress(120, ramp_steps=denom2, origin_step=o_step2, origin_progress=o_prog2) == 1.0

    # 2nd resume WITH persisted denom stays stable even if CLI --append-ramp-steps changes.
    _, _, denom_changed_cli = resolve_warm_append_origin(
        start_step=60,
        ramp_steps=200,
        saved_progress=p60_before,
        resumed_extra={
            "warm_append_origin_step": 40,
            "warm_append_origin_progress": 0.4,
            "warm_append_origin_denom": 60,
        },
    )
    assert denom_changed_cli == 60

    # 2nd resume from pre-fix state that saved origin_step=40/origin_progress=0.4 WITHOUT denom:
    # must preserve shortened denominator 60 (progress 0.60, not 0.52).
    o_step_leg, o_prog_leg, denom_leg = resolve_warm_append_origin(
        start_step=60,
        ramp_steps=100,
        saved_progress=0.6,
        resumed_extra={"warm_append_origin_step": 40, "warm_append_origin_progress": 0.4},
    )
    assert (o_step_leg, o_prog_leg, denom_leg) == (40, 0.4, 60)
    assert compute_warm_append_progress(60, ramp_steps=denom_leg, origin_step=o_step_leg, origin_progress=o_prog_leg) == pytest.approx(0.6)

    # Fresh-origin legacy state (origin_step=0, omitting denom) keeps denom=ramp_steps.
    assert resolve_warm_append_origin(
        start_step=10,
        ramp_steps=20,
        saved_progress=0.5,
        resumed_extra={"warm_append_origin_step": 0, "warm_append_origin_progress": 0.0},
    ) == (0, 0.0, 20)

    # Invalid persisted warm_append_origin_denom values fail closed (including floats and strings).
    for bad in (0, -5, True, False, 60.5, "60"):
        with pytest.raises(ValueError, match="warm_append_origin_denom"):
            resolve_warm_append_origin(
                start_step=60,
                ramp_steps=100,
                saved_progress=0.6,
                resumed_extra={
                    "warm_append_origin_step": 40,
                    "warm_append_origin_progress": 0.4,
                    "warm_append_origin_denom": bad,
                },
            )

    # Confirm train_lm.py persists warm_append_origin_denom in saved state extra.
    import orrery.train_lm as train_lm_mod

    src = Path(train_lm_mod.__file__).read_text(encoding="utf-8")
    assert '"warm_append_origin_denom": int(ramp_denom)' in src


# ---------------------------------------------------------------------------
# Deliverable 2 — Wave19/lane08 W19-N01: export_gguf incomplete warm append
# ---------------------------------------------------------------------------


def _base_exportable_cfg(**overrides: Any) -> dict[str, Any]:
    cfg: dict[str, Any] = {
        "model_type": "orrery",
        "vocab_size": 64,
        "hidden_size": 16,
        "intermediate_size": 32,
        "shared_expert_intermediate_size": 32,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "head_dim": 8,
        "prelude_layer_types": [],
        "trunk_layer_types": ["gqa", "gqa"],
        "coda_layer_types": [],
        "num_recursions": 1,
        "num_experts": 6,
        "num_experts_per_tok": 1,
        "logit_softcap": 0.0,
    }
    cfg.update(overrides)
    return cfg


@pytest.mark.parametrize("mode", ["A1", "A2"])
@pytest.mark.parametrize(
    "bad_progress",
    [0.0, 0.5, 0.999999, -0.1, 1.1, float("nan"), float("inf"), float("-inf"), None, True, "1.0"],
)
def test_d2_export_gguf_rejects_incomplete_or_invalid_warm_append_progress(
    mode: str, bad_progress: Any
) -> None:
    cfg = _base_exportable_cfg(
        warm_append_mode=mode, warm_append_base=3, warm_append_progress=bad_progress
    )
    with pytest.raises(ValueError, match="warm-append"):
        export_gguf.check_exportable_config(cfg)
    with pytest.raises(ValueError, match="warm-append"):
        export_gguf.validate_gguf_exportable(cfg)


@pytest.mark.parametrize("bad_base", [0, -1, 1, 6, 8, None, True, "3"])
def test_d2_export_gguf_rejects_invalid_warm_append_base(bad_base: Any) -> None:
    cfg = _base_exportable_cfg(
        num_experts=6,
        num_experts_per_tok=2,
        warm_append_mode="A2",
        warm_append_base=bad_base,
        warm_append_progress=1.0,
    )
    with pytest.raises(ValueError, match="warm_append_base"):
        export_gguf.check_exportable_config(cfg)


def test_d2_export_gguf_rejects_missing_num_experts_with_warm_append_mode() -> None:
    cfg = _base_exportable_cfg(warm_append_mode="A2", warm_append_base=3, warm_append_progress=1.0)
    cfg.pop("num_experts")
    with pytest.raises(ValueError, match="num_experts"):
        export_gguf.check_exportable_config(cfg)


@pytest.mark.parametrize("bad_mode", ["", "A3", "a2", 123])
def test_d2_export_gguf_rejects_invalid_warm_append_mode(bad_mode: Any) -> None:
    cfg = _base_exportable_cfg(
        warm_append_mode=bad_mode, warm_append_base=3, warm_append_progress=1.0
    )
    with pytest.raises(ValueError, match="warm_append_mode"):
        export_gguf.check_exportable_config(cfg)


def test_d2_export_gguf_accepts_complete_and_legacy_configs_and_writes_no_output_on_reject(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Accepted: A1/A2 at exact progress == 1.0, and legacy/ordinary configs omitting fields or mode=None.
    for cfg in (
        _base_exportable_cfg(warm_append_mode="A1", warm_append_base=3, warm_append_progress=1.0),
        _base_exportable_cfg(warm_append_mode="A2", warm_append_base=3, warm_append_progress=1.0),
        _base_exportable_cfg(),
        _base_exportable_cfg(warm_append_mode=None),
    ):
        assert export_gguf.check_exportable_config(cfg) == 0.0
        assert export_gguf.validate_gguf_exportable(cfg) == 0.0

    # Direct export must reject before touching tokenizer/shards and write zero output files.
    store_opened = False

    def _forbid_store(*args: Any, **kwargs: Any):
        nonlocal store_opened
        store_opened = True
        raise AssertionError("_CheckpointTensorStore must not be opened on invalid config")

    monkeypatch.setattr(export_gguf, "_CheckpointTensorStore", _forbid_store)
    for mode, progress in (("A1", 0.0), ("A1", 0.5), ("A2", 0.0), ("A2", 0.5)):
        ckpt = tmp_path / f"ckpt_{mode}_{str(progress).replace('.', '_')}"
        out_dir = tmp_path / f"out_{mode}_{str(progress).replace('.', '_')}"
        ckpt.mkdir()
        out_dir.mkdir()
        (ckpt / "config.json").write_text(
            json.dumps(
                _base_exportable_cfg(
                    warm_append_mode=mode, warm_append_base=3, warm_append_progress=progress
                )
            ),
            encoding="utf-8",
        )
        out_file = out_dir / "model.gguf"
        with pytest.raises(ValueError, match="incomplete"):
            export_gguf.export_orrery_to_gguf(ckpt, out_file)
        assert not store_opened
        assert list(out_dir.iterdir()) == []


# ---------------------------------------------------------------------------
# Deliverable 3 — Wave19/lane02 J3: 20L->28L 12x1 + split-router AdamW + rehearsal
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("with_c3", [False, True])
def test_d3_j3_stream_grow_zero_drift_plain_and_c3(tmp_path: Path, with_c3: bool) -> None:
    torch.manual_seed(17 if not with_c3 else 29)
    donor_cfg = _make_tiny_j3_donor_config(with_c3=with_c3, num_trunk_layers=20)
    donor = OrreryForCausalLM(donor_cfg).float()
    if with_c3:
        _init_nonzero_c3_controls(donor, seed=42)
    else:
        with torch.no_grad():
            for m in donor.modules():
                if isinstance(m, FlexOlmoMoEFFN) and m.exp_probs_b is not None:
                    m.exp_probs_b.copy_(torch.randn(m.exp_probs_b.shape) * 0.1)

    donor_dir = tmp_path / ("donor_c3" if with_c3 else "donor_plain")
    grown_dir = tmp_path / ("grown_c3" if with_c3 else "grown_plain")
    _save_hf_no_mmap(donor, donor_dir)

    receipt = stream_grow_depth(
        donor_dir, grown_dir, num_layers=28, num_experts=12, warm_append="A2"
    )
    expected_inserted = [3, 6, 10, 13, 17, 20, 24, 27]
    assert receipt["mode"] == "grow_depth_append"
    assert receipt["inserted_layer_indices"] == expected_inserted
    assert receipt["appended_expert_indices"] == list(range(3, 12))
    assert receipt["depth_growth"]["inserted_layer_indices"] == expected_inserted
    assert receipt["expert_append"]["warm_append_mode"] == "A2"

    grown = _load_hf_no_mmap(grown_dir)
    assert grown.config.growth_layer_indices == expected_inserted
    assert grown.config.warm_append_mode == "A2"
    assert grown.config.warm_append_base == 3
    assert grown.config.warm_append_progress == 0.0

    donor.eval()
    grown.eval()
    ids = torch.randint(0, donor_cfg.vocab_size, (3, 9))
    with torch.no_grad():
        ord_ref = donor(input_ids=ids, use_cache=False).logits
        ord_got = grown(input_ids=ids, use_cache=False).logits
        assert float((ord_got - ord_ref).abs().max().item()) == 0.0

        stitch_ref = _eval_stitched(donor, ids)
        stitch_got = _eval_stitched(grown, ids)
        assert float((stitch_got - stitch_ref).abs().max().item()) == 0.0

        for exp_idx in (0, 1, 2):
            f_ref = _eval_forced(donor, ids, exp_idx)
            f_got = _eval_forced(grown, ids, exp_idx)
            assert float((f_got - f_ref).abs().max().item()) == 0.0

        if with_c3:
            # Non-vacuity: zeroing C3 corrections must change ordinary logits while forced expert 1 stays exact.
            f1_before = _eval_forced(grown, ids, 1)
            for m in grown.modules():
                if isinstance(m, FlexOlmoMoEFFN) and m.router_domain_bias is not None:
                    m.router_domain_bias.weight.zero_()
                if isinstance(m, FlexOlmoMoEFFN) and m.ordinary_adapter_u is not None:
                    m.ordinary_adapter_u.weight.zero_()
            ord_no_c3 = grown(input_ids=ids, use_cache=False).logits
            assert float((ord_no_c3 - ord_ref).abs().max().item()) > 1e-3
            f1_after = _eval_forced(grown, ids, 1)
            assert float((f1_after - f1_before).abs().max().item()) == 0.0


def test_d3_split_router_adamw_exactness_rehearsal_and_resume(tmp_path: Path) -> None:
    torch.manual_seed(7)
    donor_cfg = _make_tiny_j3_donor_config(with_c3=True, num_trunk_layers=4)
    donor = OrreryForCausalLM(donor_cfg).float()
    _init_nonzero_c3_controls(donor, seed=99)

    donor_dir = tmp_path / "donor_4l"
    grown_dir = tmp_path / "grown_6l"
    _save_hf_no_mmap(donor, donor_dir)
    receipt = stream_grow_depth(
        donor_dir, grown_dir, num_layers=6, num_experts=12, warm_append="A2"
    )
    inserted = receipt["inserted_layer_indices"]

    # CLI flags parse cleanly.
    parser = build_train_parser()
    parsed = parser.parse_args(["--forced-rehearsal-weight", "0.5", "--orig-rehearsal-every", "5"])
    assert parsed.forced_rehearsal_weight == 0.5
    assert parsed.orig_rehearsal_every == 5

    # Specialist rehearsal rotation matches exact 30-step distribution.
    counts = [0] * 12
    for step in range(30):
        counts[rehearsal_expert(step, 3, 12, 5)] += 1
    assert counts == [2, 2, 2, 3, 3, 3, 3, 3, 3, 2, 2, 2]
    assert sum(counts[:3]) == 6

    def _build_run_state(model: OrreryForCausalLM):
        router_rows = split_growth_router_rows(model, inserted)
        _, donor_ids = classify_growth_donor_params(model, inserted)
        frozen = freeze_donor_params_for_growth_warmup(model, donor_ids)
        for prefix, _ in router_rows.values():
            prefix.requires_grad_(False)
        opt = build_fused_adamw_with_sparse_engram(
            model,
            lr=6e-4,
            weight_decay=0.0,
            engram_lr=6e-4,
            donor_lr_mult=0.15,
            donor_param_ids=None,
            router_rows=router_rows,
        )
        return router_rows, donor_ids, frozen, opt

    def _step_once(
        model: OrreryForCausalLM,
        opt: Any,
        router_rows: dict,
        rehearsal: SpecialistRehearsal,
        x: torch.Tensor,
        step: int,
        warmup_active: bool,
    ) -> float:
        opt.zero_grad(set_to_none=True)
        out, sub = rehearsal.mixed_forward(model, x, x, step)
        out.loss.backward()
        forced = rehearsal.backward(model, sub, 1.0, contextlib_nullcontext())
        if warmup_active:
            for full, (prefix, _) in router_rows.items():
                if full.grad is not None:
                    full.grad[: prefix.shape[0]].zero_()
        # Snapshot exact grads BEFORE step for independent native AdamW reference.
        opt.step()
        model.update_aux_loss_free_router_biases(
            frozen_prefixes={id(p): pre.shape[0] for p, (pre, _) in router_rows.items()}
            if warmup_active
            else None
        )
        return float(out.loss.detach().item() + forced.item())

    import contextlib

    def contextlib_nullcontext():
        return contextlib.nullcontext()

    # Run baseline for 6 steps with thaw at step 3 (warmup steps 0, 1, 2; thaw before step 3).
    base_model = _load_hf_no_mmap(grown_dir)
    base_model.train()
    base_rows, base_donor_ids, base_frozen, base_opt = _build_run_state(base_model)
    base_rehearsal = SpecialistRehearsal(base_model, weight=0.5, every=5)

    # Verify exception safety of SpecialistRehearsal.force().
    with pytest.raises(RuntimeError, match="boom"):
        with base_rehearsal.force(4):
            assert base_rehearsal.blocks[0]._forced_rehearsal is True
            raise RuntimeError("boom")
    assert base_rehearsal.blocks[0]._active_branch_expert is None
    assert base_rehearsal.blocks[0]._forced_rehearsal is False

    # Independent native AdamW reference trackers for every split router row.
    ref_suffix_state: dict[int, tuple[torch.Tensor, dict[str, Any]]] = {}
    ref_prefix_state: dict[int, tuple[torch.Tensor, dict[str, Any]]] = {}
    initial_prefix_snaps = {id(full): full[:3].detach().clone() for full in base_rows}
    initial_donor_snaps = {
        name: p.detach().clone()
        for name, p in base_model.named_parameters()
        if id(p) in base_donor_ids
    }
    initial_exp_b_snaps = {
        name: m.exp_probs_b[:3].detach().clone()
        for name, m in base_model.named_modules()
        if isinstance(m, FlexOlmoMoEFFN) and m.append_mode and m.router.weight in base_rows
    }

    # Dummy tokenizer & manifest for checkpointing.save_training_state / load_training_state.
    tok_dir = tmp_path / "tok"
    tok_dir.mkdir()
    (tok_dir / "tokenizer.json").write_text('{"dummy": true}', encoding="utf-8")
    manifest = _write_verified_manifest(
        tmp_path / "data_j3",
        tok_dir,
        np.arange(64, dtype=np.uint16) % donor_cfg.vocab_size,
        vocab_size=donor_cfg.vocab_size,
    )

    batches = [torch.randint(0, donor_cfg.vocab_size, (3, 6), generator=torch.Generator().manual_seed(100 + s)) for s in range(6)]
    max_row_err = 0.0
    saved_paths: dict[int, Path] = {}
    thaw_step = 3

    for step in range(6):
        warmup_active = step < thaw_step
        if step == thaw_step:
            for prefix, _ in base_rows.values():
                prefix.requires_grad_(True)
            thaw_donor_ids = set(base_donor_ids) | {id(p) for p, _ in base_rows.values()}
            base_opt, _, _, _, _, _ = unfreeze_donor_and_rebuild_optimizer(
                base_model,
                base_opt,
                frozen_donor_params=base_frozen,
                donor_param_ids=thaw_donor_ids,
                donor_lr_mult=0.15,
                build_optimizer_fn=lambda donor_lr_mult, donor_param_ids: build_fused_adamw_with_sparse_engram(
                    base_model,
                    lr=6e-4,
                    weight_decay=0.0,
                    engram_lr=6e-4,
                    donor_lr_mult=donor_lr_mult,
                    donor_param_ids=donor_param_ids,
                    router_rows=base_rows,
                ),
            )
        # Update warm-append progress monotonically before step.
        p = min(1.0, step / float(thaw_step))
        for m in base_model.modules():
            if isinstance(m, FlexOlmoMoEFFN) and m.append_mode:
                m.append_progress = p

        # Forward + mixed backward + forced backward (verify forced backward doesn't touch router grads).
        base_opt.zero_grad(set_to_none=True)
        out, sub = base_rehearsal.mixed_forward(base_model, batches[step], batches[step], step)
        out.loss.backward()
        router_grads_before_forced = {
            id(full): (None if full.grad is None else full.grad.detach().clone())
            for full in base_rows
        }
        base_rehearsal.backward(base_model, sub, 1.0, contextlib_nullcontext())
        for full in base_rows:
            g_before = router_grads_before_forced[id(full)]
            g_after = full.grad
            if g_before is None:
                assert g_after is None
            else:
                assert torch.equal(g_before, g_after)

        if warmup_active:
            for full, (prefix, _) in base_rows.items():
                if full.grad is not None:
                    full.grad[: prefix.shape[0]].zero_()

        # Build independent reference AdamW updates BEFORE stepping base_opt.
        row_refs_this_step = []
        for full, (prefix, suffix) in base_rows.items():
            if full.grad is None:
                continue
            n = prefix.shape[0]
            # Suffix (1.0x)
            s_grad = full.grad[n:].detach().clone()
            s_leaf = torch.nn.Parameter(full[n:].detach().clone())
            s_leaf.grad = s_grad
            s_opt = torch.optim.AdamW([s_leaf], lr=6e-4, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.0)
            if id(full) in ref_suffix_state:
                _, prev_st = ref_suffix_state[id(full)]
                s_opt.state[s_leaf] = {k: v.clone() for k, v in prev_st.items()}
            s_opt.step()
            ref_suffix_state[id(full)] = (s_leaf.detach().clone(), {k: v.clone() for k, v in s_opt.state[s_leaf].items()})
            row_refs_this_step.append((full, n, None, s_leaf.detach().clone()))
            # Prefix (0.15x) only after thaw.
            if not warmup_active:
                p_grad = full.grad[:n].detach().clone()
                p_leaf = torch.nn.Parameter(full[:n].detach().clone())
                p_leaf.grad = p_grad
                p_opt = torch.optim.AdamW([p_leaf], lr=6e-4 * 0.15, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.0)
                if id(full) in ref_prefix_state:
                    _, prev_st = ref_prefix_state[id(full)]
                    p_opt.state[p_leaf] = {k: v.clone() for k, v in prev_st.items()}
                p_opt.step()
                ref_prefix_state[id(full)] = (p_leaf.detach().clone(), {k: v.clone() for k, v in p_opt.state[p_leaf].items()})
                row_refs_this_step[-1] = (full, n, p_leaf.detach().clone(), s_leaf.detach().clone())

        base_opt.step()
        base_model.update_aux_loss_free_router_biases(
            frozen_prefixes={id(p): pre.shape[0] for p, (pre, _) in base_rows.items()}
            if warmup_active
            else None
        )

        # Check exact 0.0 error vs independent native AdamW reference.
        for full, n, p_ref, s_ref in row_refs_this_step:
            s_err = float((full[n:].detach() - s_ref).abs().max().item())
            max_row_err = max(max_row_err, s_err)
            if p_ref is not None:
                p_err = float((full[:n].detach() - p_ref).abs().max().item())
                max_row_err = max(max_row_err, p_err)

        if warmup_active:
            for full in base_rows:
                assert torch.equal(full[:3].detach(), initial_prefix_snaps[id(full)])
            for name, p_param in base_model.named_parameters():
                if name in initial_donor_snaps:
                    assert torch.equal(p_param.detach(), initial_donor_snaps[name])
            for name, m in base_model.named_modules():
                if name in initial_exp_b_snaps:
                    assert torch.equal(m.exp_probs_b[:3].detach(), initial_exp_b_snaps[name])

        if step in (1, 2, 4):
            save_path = tmp_path / f"state_after_{step + 1}.pt"
            save_training_state(
                save_path,
                step=step + 1,
                model=base_model,
                optimizer=base_opt,
                tokens_seen=(step + 1) * 18,
                loader=None,
                tokenizer_dir=tok_dir,
                manifest_path=manifest,
                extra={
                    "s3_donor_unfrozen": not warmup_active,
                    "warm_append_origin_step": 0,
                    "warm_append_origin_progress": 0.0,
                    "warm_append_origin_denom": thaw_step,
                },
            )
            saved_paths[step + 1] = save_path

    assert max_row_err == 0.0, f"Expected 0.0 row-split AdamW error, got {max_row_err}"

    # Verify bit-exact resume from mid-warmup (2), boundary (3, still frozen), and post-thaw (5).
    for resume_completed in (2, 3, 5):
        rm = _load_hf_no_mmap(grown_dir)
        rm.train()
        r_rows, r_donor_ids, r_frozen, r_opt = _build_run_state(rm)
        r_unfrozen = resume_completed > thaw_step
        if r_unfrozen:
            for prefix, _ in r_rows.values():
                prefix.requires_grad_(True)
            thaw_ids = set(r_donor_ids) | {id(p) for p, _ in r_rows.values()}
            r_opt, _, _, _, _, _ = unfreeze_donor_and_rebuild_optimizer(
                rm,
                r_opt,
                frozen_donor_params=r_frozen,
                donor_param_ids=thaw_ids,
                donor_lr_mult=0.15,
                build_optimizer_fn=lambda donor_lr_mult, donor_param_ids: build_fused_adamw_with_sparse_engram(
                    rm,
                    lr=6e-4,
                    weight_decay=0.0,
                    engram_lr=6e-4,
                    donor_lr_mult=donor_lr_mult,
                    donor_param_ids=donor_param_ids,
                    router_rows=r_rows,
                ),
            )
        load_training_state(
            saved_paths[resume_completed],
            model=rm,
            optimizer=r_opt,
            loader=None,
            tokenizer_dir=tok_dir,
            manifest_path=manifest,
            mmap=False,
        )
        r_rehearsal = SpecialistRehearsal(rm, weight=0.5, every=5)
        for step in range(resume_completed, 6):
            warmup_active = step < thaw_step
            if step == thaw_step and not r_unfrozen:
                for prefix, _ in r_rows.values():
                    prefix.requires_grad_(True)
                thaw_ids = set(r_donor_ids) | {id(p) for p, _ in r_rows.values()}
                r_opt, _, _, _, _, _ = unfreeze_donor_and_rebuild_optimizer(
                    rm,
                    r_opt,
                    frozen_donor_params=r_frozen,
                    donor_param_ids=thaw_ids,
                    donor_lr_mult=0.15,
                    build_optimizer_fn=lambda donor_lr_mult, donor_param_ids: build_fused_adamw_with_sparse_engram(
                        rm,
                        lr=6e-4,
                        weight_decay=0.0,
                        engram_lr=6e-4,
                        donor_lr_mult=donor_lr_mult,
                        donor_param_ids=donor_param_ids,
                        router_rows=r_rows,
                    ),
                )
                r_unfrozen = True
            p = min(1.0, step / float(thaw_step))
            for m in rm.modules():
                if isinstance(m, FlexOlmoMoEFFN) and m.append_mode:
                    m.append_progress = p
            _step_once(rm, r_opt, r_rows, r_rehearsal, batches[step], step, warmup_active)

        # Bit-exact final parameter, controller buffer, and optimizer state match against baseline.
        for (nb, pb), (nr, pr) in zip(base_model.named_parameters(), rm.named_parameters()):
            assert nb == nr
            assert torch.equal(pb.detach(), pr.detach()), f"Resume@{resume_completed} drifted on {nb}"
        for (nb, bb), (nr, br) in zip(base_model.named_buffers(), rm.named_buffers()):
            assert nb == nr
            assert torch.equal(bb.detach(), br.detach()), f"Resume@{resume_completed} buffer drifted on {nb}"
        base_core_st = base_opt.state_dict()["core"]["state"]
        res_core_st = r_opt.state_dict()["core"]["state"]
        assert len(base_core_st) == len(res_core_st)
        for k in base_core_st:
            for sk, sv in base_core_st[k].items():
                rv = res_core_st[k][sk]
                if torch.is_tensor(sv):
                    assert torch.equal(sv, rv), f"Resume@{resume_completed} optimizer state mismatch on {k}.{sk}"
                else:
                    assert sv == rv


# ---------------------------------------------------------------------------
# Deliverable 4 — Wave19/lane07 W18-N05: ResidualHealthGraft + health-baselines
# ---------------------------------------------------------------------------


def _make_tiny_health_model() -> OrreryForCausalLM:
    cfg = OrreryConfig(
        vocab_size=32,
        hidden_size=8,
        intermediate_size=16,
        shared_expert_intermediate_size=16,
        num_prelude_layers=0,
        num_trunk_layers=2,
        num_coda_layers=0,
        num_recursions=1,
        prelude_layer_types=[],
        trunk_layer_types=["gqa", "gqa"],
        coda_layer_types=[],
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=4,
        max_position_embeddings=32,
        num_experts=3,
        num_experts_per_tok=1,
        tie_word_embeddings=True,
        logit_softcap=0.0,
    )
    return OrreryForCausalLM(cfg).float()


def test_d4_residual_health_calibrate_baselines_state_restore_and_weighting() -> None:
    torch.manual_seed(5)
    model = _make_tiny_health_model()
    model.train()
    graft = ResidualHealthGraft(
        ResidualHealthConfig(hidden_size=8),
        num_trunk_layers=2,
        attach_delta_cell=True,
        delta_cell_heads=2,
        delta_cell_head_dim=4,
    )
    graft.train()
    graft.set_runtime_repair(True)
    graft.set_streaming(True)
    graft.refinement_passes_executed = 7
    sentinel_state = {"saved": True}
    graft.last_telemetry = {0: sentinel_state}  # type: ignore[assignment]

    # Empty batch list rejected.
    with pytest.raises(ValueError, match="non-empty"):
        graft.calibrate_baselines(model, [])

    # Restore state even when forward raises mid-calibration.
    orig_forward = model.forward

    def _boom_forward(*args: Any, **kwargs: Any):
        assert graft._runtime_repair_override is False
        assert graft._streaming is False
        assert model.training is False
        raise RuntimeError("boom")

    model.forward = _boom_forward  # type: ignore[method-assign]
    with pytest.raises(RuntimeError, match="boom"):
        graft.calibrate_baselines(model, [torch.randint(0, 32, (1, 4))])
    model.forward = orig_forward  # type: ignore[method-assign]
    assert graft._attached_model is None
    assert graft._runtime_repair_override is True
    assert graft._streaming is True
    assert graft.refinement_passes_executed == 7
    assert graft.last_telemetry == {0: sentinel_state}
    assert model.training is True
    assert graft.training is True

    # Real calibration across unequal sequence lengths is token-weighted and restores state.
    b1 = torch.randint(0, 32, (1, 3))
    b2 = torch.randint(0, 32, (2, 5))
    cal = graft.calibrate_baselines(model, [b1, b2])
    assert set(cal.keys()) == set(graft.layer_indices)
    assert all(math.isfinite(v) and v >= 1e-3 for v in cal.values())
    assert graft._attached_model is None
    assert graft._runtime_repair_override is True
    assert graft._streaming is True
    assert model.training is True

    # Checkpoint state round-trip preserves exact calibrated buffers.
    state = residual_health_checkpoint_state(graft)
    restored = restore_residual_health_checkpoint(model, state)
    for (k1, v1), (k2, v2) in zip(graft.state_dict().items(), restored.state_dict().items()):
        assert k1 == k2
        assert torch.equal(v1, v2)
    restored.detach()


def test_d4_health_baselines_cli_round_trip_and_path_confinement(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    torch.manual_seed(11)
    model = _make_tiny_health_model()
    src_dir = tmp_path / "src_ckpt"
    out_dir = tmp_path / "out_ckpt"
    _save_hf_no_mmap(model, src_dir)

    # Create tiny deterministic shard + manifest + receipt path.
    tok_dir = tmp_path / "tok"
    tok_dir.mkdir()
    (tok_dir / "tokenizer.json").write_text('{"dummy": true}', encoding="utf-8")
    manifest = _write_verified_manifest(
        tmp_path / "data_health",
        tok_dir,
        np.tile(np.arange(32, dtype=np.uint16), 8),
        vocab_size=32,
    )
    receipt_out = tmp_path / "receipt.json"

    # Reject out-of-range --health-max-batches.
    with pytest.raises(SystemExit):
        ridge_mod.main([
            "--model", str(src_dir),
            "--out", str(out_dir),
            "--expert-manifest", f"0={manifest}",
            "--mode", "health-baselines",
            "--health-max-batches", "0",
        ])

    # Run full --mode health-baselines CLI round-trip (zero mmap).
    rc = ridge_mod.main([
        "--model", str(src_dir),
        "--out", str(out_dir),
        "--expert-manifest", f"0={manifest}",
        "--expert-manifest", f"1={manifest}",
        "--expert-manifest", f"2={manifest}",
        "--mode", "health-baselines",
        "--health-max-batches", "4",
        "--seq-len", "8",
        "--tokens-per-expert", "16",
        "--seed", "1337",
        "--receipt-out", str(receipt_out),
    ])
    assert rc == 0
    graft_file = out_dir / "residual_health_graft.pt"
    assert graft_file.is_file()
    receipt = json.loads(receipt_out.read_text(encoding="utf-8"))
    assert receipt["mode"] == "health-baselines"
    assert receipt["runtime_repair_during_measurement"] is False
    assert len(receipt["calibrated_layers"]) >= 1

    # Reload via load_orrery_checkpoint_no_mmap (weights_only=True, mmap=False) and verify buffer equality.
    saved_state = torch.load(graft_file, map_location="cpu", weights_only=True, mmap=False)
    reloaded, _ = ridge_mod.load_orrery_checkpoint_no_mmap(out_dir, device="cpu")
    restored_graft = getattr(reloaded, "_residual_health_graft", None)
    assert restored_graft is not None
    for k, v in saved_state["state_dict"].items():
        assert torch.equal(restored_graft.state_dict()[k], v)
    restored_graft.detach()

    # Path traversal rejections on direct child resolver.
    for bad_name in ("../evil.pt", "sub/evil.pt", r"sub\evil.pt", "C:evil.pt", "a\x00b.pt", "..", "."):
        with pytest.raises(ValueError):
            ridge_mod._resolve_contained_direct_file(out_dir, bad_name, label="graft")

    # Symlink / reparse point rejection before opening residual_health_graft.pt.
    monkeypatch.setattr(
        ridge_mod,
        "_is_reparse_point_or_symlink",
        lambda p: str(p).endswith("residual_health_graft.pt"),
    )
    with pytest.raises(ValueError, match="symlink/reparse"):
        ridge_mod.load_orrery_checkpoint_no_mmap(out_dir, device="cpu")


def test_d4_router_ridge_ignores_and_reports_dropped_graft_and_bf16_fp32_precision(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    torch.manual_seed(23)
    model = _make_tiny_health_model()
    src_dir = tmp_path / "src_with_graft"
    health_dir = tmp_path / "src_calibrated"
    ridge_dir = tmp_path / "out_ridge"
    _save_hf_no_mmap(model, src_dir)

    tok_dir = tmp_path / "tok"
    tok_dir.mkdir()
    (tok_dir / "tokenizer.json").write_text('{"dummy": true}', encoding="utf-8")
    manifest = _write_verified_manifest(
        tmp_path / "data_r1",
        tok_dir,
        np.tile(np.arange(32, dtype=np.uint16), 8),
        vocab_size=32,
    )

    # First produce a checkpoint containing residual_health_graft.pt.
    rc_h = ridge_mod.main([
        "--model", str(src_dir),
        "--out", str(health_dir),
        "--expert-manifest", f"0={manifest}",
        "--expert-manifest", f"1={manifest}",
        "--expert-manifest", f"2={manifest}",
        "--mode", "health-baselines",
        "--health-max-batches", "2",
        "--seq-len", "8",
        "--tokens-per-expert", "16",
    ])
    assert rc_h == 0
    assert (health_dir / "residual_health_graft.pt").is_file()

    # load_health_graft=False must NOT attach _residual_health_graft.
    plain_loaded, _ = ridge_mod.load_orrery_checkpoint_no_mmap(
        health_dir, device="cpu", load_health_graft=False
    )
    assert getattr(plain_loaded, "_residual_health_graft", None) is None

    # --mode router-ridge must warn, drop stale graft, and record drop metadata in receipt.
    ridge_receipt_path = tmp_path / "ridge_receipt.json"
    rc_r = ridge_mod.main([
        "--model", str(health_dir),
        "--out", str(ridge_dir),
        "--expert-manifest", f"0={manifest}",
        "--expert-manifest", f"1={manifest}",
        "--expert-manifest", f"2={manifest}",
        "--mode", "router-ridge",
        "--seq-len", "8",
        "--tokens-per-expert", "16",
        "--receipt-out", str(ridge_receipt_path),
    ])
    assert rc_r == 0
    stderr = capsys.readouterr().err
    assert "dropping stale residual_health_graft.pt" in stderr
    ridge_receipt = json.loads(ridge_receipt_path.read_text(encoding="utf-8"))
    assert ridge_receipt["residual_health_graft_dropped"] is True
    assert ridge_receipt["residual_health_graft_drop_reason"] == "router_weights_changed"
    assert not (ridge_dir / "residual_health_graft.pt").exists()

    # BF16 model round-trip must preserve exact FP32 calibrated_rms & calibrated_surprise.
    bf16_model = _make_tiny_health_model().to(dtype=torch.bfloat16)
    graft = ResidualHealthGraft(
        ResidualHealthConfig(hidden_size=8),
        num_trunk_layers=2,
        attach_delta_cell=True,
        delta_cell_heads=2,
        delta_cell_head_dim=4,
    )
    exact_rms = 1.23456788
    exact_surp = 2.34567881
    for g in graft.gates.values():
        g.set_calibrated_rms(exact_rms)
        g.set_calibrated_surprise(exact_surp)
    state = residual_health_checkpoint_state(graft)
    restored_bf16 = restore_residual_health_checkpoint(bf16_model, state)
    for g in restored_bf16.gates.values():
        assert g.calibrated_rms.dtype == torch.float32
        assert g.calibrated_surprise.dtype == torch.float32
        assert g.calibrated_rms.item() == torch.tensor(exact_rms, dtype=torch.float32).item()
        assert g.calibrated_surprise.item() == torch.tensor(exact_surp, dtype=torch.float32).item()
    restored_bf16.detach()

    # Nested symlink inside a source checkpoint subdirectory must be rejected before copying.
    sub_dir = health_dir / "extra_sub"
    sub_dir.mkdir()
    (sub_dir / "nested_link").write_text("x", encoding="utf-8")
    monkeypatch.setattr(
        ridge_mod,
        "_is_reparse_point_or_symlink",
        lambda p: str(p).endswith("nested_link"),
    )
    with pytest.raises(ValueError, match="symlink/reparse"):
        ridge_mod._stream_rewrite_calibrated_checkpoint_no_mmap(
            health_dir, tmp_path / "out_nested_fail", {}, {"mode": "test"}
        )

    # stream_grow_depth must reject non-int num_experts.
    with pytest.raises(ValueError, match="larger expert count"):
        stream_grow_depth(src_dir, tmp_path / "grow_bad", num_layers=4, num_experts=12.5)  # type: ignore[arg-type]
