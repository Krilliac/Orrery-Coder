"""Numerical parity, mixed-device sparse Engram, state_dict resume, and telemetry tests for muon.py."""
from __future__ import annotations

import copy
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from orrery.configuration_orrery import OrreryConfig
from orrery.modeling_orrery import OrreryForCausalLM
from orrery.muon import (
    DualOptimizer,
    HybridMuonAdamW,
    SparseEngramAdamW,
    build_fused_adamw_with_sparse_engram,
    core_parameters,
    newton_schulz_5,
    newton_schulz_5_batched,
)


def _tiny_cfg(**overrides) -> OrreryConfig:
    base = dict(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_prelude_layers=1,
        num_trunk_layers=2,
        num_coda_layers=1,
        num_recursions=2,
        max_recursions=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        deltanet_heads=4,
        deltanet_head_dim=16,
        deltanet_chunk_size=8,
        prelude_layer_types=["deltanet"],
        trunk_layer_types=["deltanet", "gqa"],
        coda_layer_types=["gqa"],
        loop_lora_rank=8,
        use_engram=True,
        engram_num_buckets=1024,
        engram_dim=32,
        engram_num_heads=4,
        engram_device="cpu",
        max_position_embeddings=128,
    )
    base.update(overrides)
    return OrreryConfig(**base)


def _place_model_cpu_engram(model: OrreryForCausalLM, device: torch.device) -> OrreryForCausalLM:
    """Move all submodules except model.model.engram.table to `device`."""
    if device.type != "cuda" or model.model.engram is None:
        return model.to(device)
    engram = model.model.engram
    table = engram.table
    engram.table = None
    try:
        model.to(device)
    finally:
        engram.table = table
    assert model.model.engram.table.weight.device.type == "cpu"
    return model


@pytest.mark.parametrize("shape", [(64, 64), (64, 128), (128, 64), (32, 96), (96, 32)])
def test_batched_newton_schulz_matches_reference_fp32_cpu(shape: tuple[int, int]):
    """Shape-batched NS5 on CPU FP32 must match per-matrix newton_schulz_5 within atol=1e-5."""
    torch.manual_seed(101)
    n_mats = 5
    mats = torch.randn(n_mats, shape[0], shape[1], dtype=torch.float32)
    ref = torch.stack([newton_schulz_5(mats[i], steps=5) for i in range(n_mats)], dim=0)
    batched = newton_schulz_5_batched(mats, steps=5, compiled=False)
    max_diff = (batched - ref).abs().max().item()
    assert torch.allclose(batched, ref, atol=1e-5, rtol=1e-5), (
        f"CPU FP32 batched NS5 mismatch for shape={shape}: max_diff={max_diff}"
    )


@pytest.mark.parametrize("shape", [(64, 64), (64, 192), (192, 64)])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_batched_newton_schulz_matches_reference_cuda(shape: tuple[int, int], dtype: torch.dtype):
    """Shape-batched NS5 on CUDA (BF16 compute) must match per-matrix newton_schulz_5 within atol=1e-3."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    torch.manual_seed(202)
    n_mats = 4
    mats = torch.randn(n_mats, shape[0], shape[1], device="cuda", dtype=dtype)
    ref = torch.stack([newton_schulz_5(mats[i], steps=5) for i in range(n_mats)], dim=0)
    batched = newton_schulz_5_batched(mats, steps=5, compiled=False)
    max_diff = (batched.float() - ref.float()).abs().max().item()
    assert batched.dtype == dtype
    assert max_diff <= 1e-3, (
        f"CUDA batched NS5 mismatch for shape={shape}, dtype={dtype}: max_diff={max_diff}"
    )


@pytest.mark.parametrize("shape", [(576, 1536), (1536, 576)])
def test_batched_newton_schulz_large_shapes_cuda(shape: tuple[int, int]):
    """Large K=1536 shapes on CUDA: cuBLAS mm vs bmm split-K rounding stays within BF16 envelope."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    torch.manual_seed(202)
    n_mats = 4
    mats = torch.randn(n_mats, shape[0], shape[1], device="cuda", dtype=torch.bfloat16)
    ref = torch.stack([newton_schulz_5(mats[i], steps=5) for i in range(n_mats)], dim=0)
    batched = newton_schulz_5_batched(mats, steps=5, compiled=False)
    diff = (batched.float() - ref.float()).abs()
    assert diff.mean().item() < 1e-3, f"Large shape mean_diff={diff.mean().item()}"
    assert diff.max().item() < 1e-2, f"Large shape max_diff={diff.max().item()}"


def test_batched_newton_schulz_compiled_cuda():
    """Optional `compile_ns=True` path fuses epilogues in FP32 and tracks exact FP32 NS5 closely."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    torch.manual_seed(203)
    mats = torch.randn(4, 128, 256, device="cuda", dtype=torch.bfloat16)
    ref_fp32 = torch.stack([newton_schulz_5(mats[i].cpu().float(), steps=5) for i in range(4)]).cuda()
    ref_bf16 = torch.stack([newton_schulz_5(mats[i], steps=5) for i in range(4)], dim=0)
    compiled_out = newton_schulz_5_batched(mats, steps=5, compiled=True)

    diff_fp32 = (compiled_out.float() - ref_fp32).abs()
    diff_eager = (compiled_out.float() - ref_bf16.float()).abs()
    assert diff_fp32.mean().item() < 1e-3, f"Compiled NS5 vs FP32 mean_diff={diff_fp32.mean().item()}"
    assert diff_fp32.max().item() < 1e-2, f"Compiled NS5 vs FP32 max_diff={diff_fp32.max().item()}"
    assert diff_eager.max().item() < 2e-2, f"Compiled NS5 vs eager BF16 max_diff={diff_eager.max().item()}"


def test_hybrid_muon_batched_vs_unbatched_model_step_parity():
    """HybridMuonAdamW(batched_ns=True) must match batched_ns=False across full model steps."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(303)
    cfg = _tiny_cfg()
    m_ref = _place_model_cpu_engram(OrreryForCausalLM(cfg), device)
    m_bat = _place_model_cpu_engram(OrreryForCausalLM(cfg), device)
    m_bat.load_state_dict(m_ref.state_dict())
    if device.type == "cuda":
        m_bat.model.engram.place_table_on_cpu()

    opt_ref = HybridMuonAdamW.from_model(m_ref, adam_lr=1e-3, muon_lr=5e-3, batched_ns=False)
    opt_bat = HybridMuonAdamW.from_model(m_bat, adam_lr=1e-3, muon_lr=5e-3, batched_ns=True)

    for step in range(3):
        torch.manual_seed(400 + step)
        x = torch.randint(3, 120, (2, 16), device=device)
        opt_ref.zero_grad(set_to_none=True)
        opt_bat.zero_grad(set_to_none=True)
        m_ref(input_ids=x, labels=x).loss.backward()
        m_bat(input_ids=x, labels=x).loss.backward()
        opt_ref.step()
        opt_bat.step()

    atol = 1e-3 if device.type == "cuda" else 1e-5
    for (n1, p1), (_, p2) in zip(m_ref.named_parameters(), m_bat.named_parameters()):
        diff = (p1.detach().float() - p2.detach().float()).abs().max().item()
        assert diff <= atol, f"Param {n1} diverged between batched and unbatched Muon: max_diff={diff}"


def test_dual_optimizer_mixed_gpu_cpu_sparse_engram_and_telemetry():
    """DualOptimizer (Fused AdamW + sparse CPU Engram) must step cleanly on GPU+CPU and touch ONLY active rows."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(505)
    cfg = _tiny_cfg(engram_num_buckets=2048, engram_device="cpu")
    model = _place_model_cpu_engram(OrreryForCausalLM(cfg), device)

    opt = build_fused_adamw_with_sparse_engram(model, lr=1e-3, weight_decay=0.05, engram_lr=2e-3)
    assert isinstance(opt, DualOptimizer)
    assert isinstance(opt.engram_optimizer, SparseEngramAdamW)
    if device.type == "cuda":
        assert opt.core_optimizer is not None
        assert opt.core_optimizer.defaults.get("fused") is True

    before_engram = model.model.engram.table.weight.detach().clone()
    before_core = model.model.embed_tokens.weight.detach().clone()

    x = torch.randint(3, 80, (1, 8), device=device)
    opt.zero_grad(set_to_none=True)
    loss = model(input_ids=x, labels=x).loss
    loss.backward()
    torch.nn.utils.clip_grad_norm_(core_parameters(model), 1.0)
    opt.step()

    after_engram = model.model.engram.table.weight.detach()
    changed_mask = (after_engram - before_engram).abs().sum(dim=-1) > 0
    n_changed = int(changed_mask.sum().item())
    # 8 tokens * 4 heads <= 32 unique buckets out of 2048; token 7 has no causal label target (<= 28 non-zero grads)
    assert 1 <= n_changed <= 32, f"Expected sparse update (1..32 rows), got {n_changed}"
    assert not torch.equal(before_core, model.model.embed_tokens.weight.detach())

    stats = opt.engram_stats()
    for key in ("occupied_buckets", "last_unique_rows", "engram_step_ms", "core_step_ms"):
        assert key in stats, f"Missing telemetry key {key}"
    # Every changed row must be accounted for in touched buckets, and all untouched rows remain bitwise identical
    assert n_changed <= stats["last_unique_rows"] <= 32
    assert stats["occupied_buckets"] == stats["last_unique_rows"]
    row_step = opt.engram_optimizer.state[model.model.engram.table.weight]["row_step"]
    untouched = row_step == 0
    assert torch.equal(after_engram[untouched], before_engram[untouched])
    assert stats["engram_step_ms"] >= 0.0
    assert stats["core_step_ms"] >= 0.0

    # Device-filtered optimizer state bytes check
    total_b = opt.optimizer_state_bytes()
    cpu_b = opt.optimizer_state_bytes("cpu")
    cuda_b = opt.optimizer_state_bytes("cuda")
    assert cpu_b > 0
    if device.type == "cuda":
        assert cuda_b > 0
        assert total_b == cpu_b + cuda_b
    else:
        assert cuda_b == 0
        assert total_b == cpu_b


def test_dual_optimizer_sparse_engram_matches_muon_engram_exactly():
    """CPU Engram row updates must be identical between HybridMuonAdamW and DualOptimizer."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(606)
    cfg = _tiny_cfg(engram_num_buckets=1024, engram_device="cpu")
    m_muon = _place_model_cpu_engram(OrreryForCausalLM(cfg), device)
    m_adam = _place_model_cpu_engram(OrreryForCausalLM(cfg), device)
    m_adam.load_state_dict(m_muon.state_dict())
    if device.type == "cuda":
        m_adam.model.engram.place_table_on_cpu()

    opt_muon = HybridMuonAdamW.from_model(m_muon, adam_lr=1e-3, muon_lr=4e-3, engram_lr=2e-3)
    opt_adam = build_fused_adamw_with_sparse_engram(m_adam, lr=1e-3, engram_lr=2e-3)

    x = torch.randint(3, 100, (2, 12), device=device)
    opt_muon.zero_grad(set_to_none=True)
    opt_adam.zero_grad(set_to_none=True)
    m_muon(input_ids=x, labels=x).loss.backward()
    m_adam(input_ids=x, labels=x).loss.backward()
    opt_muon.step()
    opt_adam.step()

    w_muon = m_muon.model.engram.table.weight.detach()
    w_adam = m_adam.model.engram.table.weight.detach()
    assert torch.allclose(w_muon, w_adam, atol=1e-6, rtol=1e-6), (
        f"Sparse Engram update mismatch: max_diff={(w_muon - w_adam).abs().max().item()}"
    )
    assert opt_muon.engram_stats()["occupied_buckets"] == opt_adam.engram_stats()["occupied_buckets"]

    # Also verify Muon uses strictly less GPU optimizer state than Fused AdamW
    if device.type == "cuda":
        assert opt_muon.optimizer_state_bytes("cuda") < opt_adam.optimizer_state_bytes("cuda")


def test_dual_optimizer_engram_gpu_and_off_modes():
    """DualOptimizer must handle engram_mode='gpu' and use_engram=False cleanly."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    for use_engram in (False, True):
        torch.manual_seed(707 + int(use_engram))
        cfg = _tiny_cfg(use_engram=use_engram, engram_device="cuda" if device.type == "cuda" else "cpu")
        model = OrreryForCausalLM(cfg).to(device)
        opt = build_fused_adamw_with_sparse_engram(model, lr=1e-3, weight_decay=0.05)
        x = torch.randint(3, 100, (2, 12), device=device)
        opt.zero_grad(set_to_none=True)
        model(input_ids=x, labels=x).loss.backward()
        opt.step()
        stats = opt.engram_stats()
        if not use_engram:
            assert opt.engram_optimizer is None
            assert stats["occupied_buckets"] == 0
            assert stats["engram_step_ms"] == 0.0
        else:
            assert opt.engram_optimizer is not None
            assert stats["occupied_buckets"] > 0


@pytest.mark.parametrize("opt_kind", ["dual_adamw", "hybrid_muon"])
def test_optimizer_state_dict_exact_resume_parity(opt_kind: str, tmp_path: Path):
    """Saving & reloading model + optimizer state_dict mid-run must match uninterrupted training."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(808)
    cfg = _tiny_cfg(engram_num_buckets=512, engram_device="cpu")

    def _make_opt(m: OrreryForCausalLM):
        if opt_kind == "dual_adamw":
            return build_fused_adamw_with_sparse_engram(m, lr=1e-3, weight_decay=0.05, engram_lr=2e-3)
        return HybridMuonAdamW.from_model(m, adam_lr=1e-3, muon_lr=4e-3, weight_decay=0.05, engram_lr=2e-3)

    m_full = _place_model_cpu_engram(OrreryForCausalLM(cfg), device)
    init_sd = copy.deepcopy(m_full.state_dict())
    opt_full = _make_opt(m_full)

    # Pre-generate 6 deterministic batches
    batches = [torch.randint(3, 100, (2, 12), device=device) for _ in range(6)]

    # Uninterrupted 6 steps
    for x in batches:
        opt_full.zero_grad(set_to_none=True)
        m_full(input_ids=x, labels=x).loss.backward()
        opt_full.step()

    # Interrupted: 3 steps -> save -> fresh model & optimizer -> load -> 3 steps
    m_res = _place_model_cpu_engram(OrreryForCausalLM(cfg), device)
    m_res.load_state_dict(init_sd)
    if device.type == "cuda":
        m_res.model.engram.place_table_on_cpu()
    opt_res = _make_opt(m_res)

    for x in batches[:3]:
        opt_res.zero_grad(set_to_none=True)
        m_res(input_ids=x, labels=x).loss.backward()
        opt_res.step()

    ckpt_path = tmp_path / f"{opt_kind}_state.pt"
    torch.save({"model": m_res.state_dict(), "opt": opt_res.state_dict()}, ckpt_path)
    saved_occ = opt_res.engram_stats()["occupied_buckets"]

    m_res2 = _place_model_cpu_engram(OrreryForCausalLM(cfg), device)
    opt_res2 = _make_opt(m_res2)
    blob = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    m_res2.load_state_dict(blob["model"])
    if device.type == "cuda":
        m_res2.model.engram.place_table_on_cpu()
    opt_res2.load_state_dict(blob["opt"])

    # Verify critical internal dtypes survived load_state_dict intact!
    engram_param = m_res2.model.engram.table.weight
    if opt_kind == "dual_adamw":
        assert opt_res2.engram_optimizer.state[engram_param]["row_step"].dtype == torch.int64
    else:
        assert opt_res2.state[engram_param]["row_step"].dtype == torch.int64
        for g in opt_res2.param_groups:
            if g.get("use_muon", False):
                for p in g["params"]:
                    if "momentum_buffer" in opt_res2.state[p]:
                        # T7: Muon keeps momentum_buffer in FP32 on both CUDA and CPU
                        assert opt_res2.state[p]["momentum_buffer"].dtype == torch.float32
    assert opt_res2.engram_stats()["occupied_buckets"] == saved_occ

    for x in batches[3:]:
        opt_res2.zero_grad(set_to_none=True)
        m_res2(input_ids=x, labels=x).loss.backward()
        opt_res2.step()

    for (n1, p1), (_, p2) in zip(m_full.named_parameters(), m_res2.named_parameters()):
        diff = (p1.detach().float() - p2.detach().float()).abs().max().item()
        assert diff <= 1e-5, f"[{opt_kind}] Resume parity mismatch on {n1}: max_diff={diff}"
    assert opt_full.engram_stats()["occupied_buckets"] == opt_res2.engram_stats()["occupied_buckets"]


def test_place_model_cpu_engram_zero_gpu_roundtrip():
    """place_model_on_device(..., 'cpu') must NEVER allocate the Engram table in CUDA VRAM."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    from orrery.train_lm import place_model_on_device

    device = torch.device("cuda")
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    base_alloc = torch.cuda.memory_allocated(device)

    # Large Engram table (~64 MB in FP32) paired with tiny core (~<2 MB)
    cfg = _tiny_cfg(engram_num_buckets=2_000_000, engram_dim=32, engram_num_heads=4, engram_device="cpu")
    model = OrreryForCausalLM(cfg)
    engram_bytes = model.model.engram.table.weight.numel() * model.model.engram.table.weight.element_size()
    assert engram_bytes >= 60 * 1024 * 1024

    model = place_model_on_device(model, device, "cpu")
    peak_delta = torch.cuda.max_memory_allocated(device) - base_alloc

    assert model.model.engram.table.weight.device.type == "cpu"
    assert model.model.embed_tokens.weight.device.type == "cuda"
    assert model.model.engram.key_proj.weight.device.type == "cuda"
    # Peak CUDA delta must be far smaller than the 64 MB Engram table (proves zero GPU round-trip!)
    assert peak_delta < engram_bytes // 4, (
        f"CPU Engram table touched GPU VRAM! peak_delta={peak_delta:,} vs engram_bytes={engram_bytes:,}"
    )


def test_evaluate_val_reads_pure_ce_loss_ignoring_aux_and_mtp():
    """evaluate_val must report pure next-token ce_loss without router aux_loss or MTP pollution."""
    from orrery.train_lm import evaluate_val

    torch.manual_seed(909)
    cfg = _tiny_cfg(num_experts=4, num_experts_per_tok=2, mtp_steps=1, router_aux_loss_coef=0.5)
    model = OrreryForCausalLM(cfg)
    x = torch.randint(3, 120, (2, 16))
    with torch.no_grad():
        model.eval()
        out_full = model(input_ids=x, labels=x)
    assert hasattr(out_full, "ce_loss") and out_full.ce_loss is not None
    assert float(out_full.loss.item()) > float(out_full.ce_loss.item()) + 1e-3

    res = evaluate_val(model, [x], torch.device("cpu"))
    assert abs(res["val_loss"] - round(float(out_full.ce_loss.item()), 4)) <= 1e-4


def _stub_accelerator_health_check(monkeypatch) -> None:
    """Faking ``torch.cuda.is_available() -> True`` on a CPU-only host makes torch.optim's graph-capture health
    check query the (absent) accelerator; stub it so these tests exercise only the sync bookkeeping."""
    monkeypatch.setattr(
        torch.optim.Optimizer, "_accelerator_graph_capture_health_check", lambda self: None, raising=False
    )


def test_optimizer_timers_synchronize_cuda_only_when_enabled(monkeypatch):
    """sync_timing brackets timed regions with torch.cuda.synchronize and leaves the update maths unchanged."""
    calls = {"n": 0}
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *a, **k: calls.__setitem__("n", calls["n"] + 1))
    _stub_accelerator_health_check(monkeypatch)

    def _one_step(sync: bool, optimizer_kind: str) -> dict[str, torch.Tensor]:
        torch.manual_seed(11)
        model = OrreryForCausalLM(_tiny_cfg(use_engram=False))
        if optimizer_kind == "muon":
            opt = HybridMuonAdamW.from_model(model, adam_lr=1e-3, muon_lr=1e-2)
        else:
            opt = build_fused_adamw_with_sparse_engram(model, lr=1e-3, weight_decay=0.05)
        assert opt.sync_timing is False, "timers are unsynchronised unless asked"
        opt.sync_timing = sync
        x = torch.randint(3, 120, (2, 12))
        model(input_ids=x, labels=x).loss.backward()
        opt.step()
        return {k: v.detach().clone() for k, v in model.state_dict().items()}

    for kind in ("muon", "adamw"):
        calls["n"] = 0
        plain = _one_step(False, kind)
        assert calls["n"] == 0, "default timers must not add host syncs"
        synced = _one_step(True, kind)
        assert calls["n"] >= 2, f"{kind}: timed region must be bracketed by synchronize calls"
        for key in plain:
            assert torch.equal(plain[key], synced[key]), f"{kind}: sync_timing changed {key}"


def test_dual_optimizer_sync_timing_propagates_to_sparse_engram_without_double_sync(monkeypatch):
    """Setting DualOptimizer.sync_timing=True must sync SparseEngramAdamW once (2 syncs per sub-optimizer, not 4)."""
    calls = {"n": 0}
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *a, **k: calls.__setitem__("n", calls["n"] + 1))
    _stub_accelerator_health_check(monkeypatch)

    torch.manual_seed(22)
    model = OrreryForCausalLM(_tiny_cfg(use_engram=True, engram_device="cpu"))
    opt = build_fused_adamw_with_sparse_engram(model, lr=1e-3, weight_decay=0.05, fused=False)
    assert isinstance(opt.engram_optimizer, SparseEngramAdamW)
    assert opt.sync_timing is False and opt.engram_optimizer.sync_timing is False

    opt.sync_timing = True
    assert opt.engram_optimizer.sync_timing is True
    x = torch.randint(3, 120, (2, 12))
    model(input_ids=x, labels=x).loss.backward()
    opt.step()
    # 2 syncs around core_optimizer.step() + 2 syncs inside SparseEngramAdamW.step() = 4 total (not 6)
    assert calls["n"] == 4
