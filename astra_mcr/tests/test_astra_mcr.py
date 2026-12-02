"""Rigorous mathematical, architectural, distributed, and Hugging Face round-trip tests for Astra-MCR."""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

import pytest
import torch
from transformers import AutoConfig, AutoModelForCausalLM

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from astra_mcr.configuration_astra_mcr import AstraMCRConfig
from astra_mcr.grow_model import grow_astra_mcr
from astra_mcr.merge_experts import merge_experts
from astra_mcr.modeling_astra_mcr import AstraMCRCache, AstraMCRForCausalLM, GatedDeltaNetAttention
from astra_mcr.muon import HybridMuonAdamW, core_parameters
from astra_mcr.sparseloco import SparseLoCoCoordinator, SparseLoCoWorker


def small_config(**overrides) -> AstraMCRConfig:
    base = dict(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_prelude_layers=1,
        num_trunk_layers=2,
        num_coda_layers=1,
        num_recursions=3,
        max_recursions=6,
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
        engram_num_buckets=256,
        engram_dim=32,
        engram_num_heads=4,
        max_position_embeddings=128,
    )
    base.update(overrides)
    return AstraMCRConfig(**base)


def test_gated_deltanet_chunkwise_matches_recurrent_exact():
    """Chunkwise parallel WY forward must match step-by-step recurrence (including non-multiple lengths!)."""
    torch.manual_seed(0)
    cfg = small_config(deltanet_chunk_size=8)
    layer = GatedDeltaNetAttention(cfg).eval()
    for seq_len in (1, 7, 16, 21):
        x = torch.randn(2, seq_len, cfg.hidden_size)
        cache_chunk = AstraMCRCache()
        cache_rec = AstraMCRCache()
        with torch.no_grad():
            y_chunk = layer(x, cache=cache_chunk, slot_idx=0, use_cache=True, force_recurrent=False)
            y_rec = layer(x, cache=cache_rec, slot_idx=0, use_cache=True, force_recurrent=True)
        assert torch.allclose(y_chunk, y_rec, atol=1e-4, rtol=1e-4), (
            f"Output mismatch for seq_len={seq_len}: max={(y_chunk - y_rec).abs().max().item()}"
        )
        assert torch.allclose(cache_chunk.delta_state[0], cache_rec.delta_state[0], atol=1e-4, rtol=1e-4), (
            f"Final state mismatch for seq_len={seq_len}: "
            f"max={(cache_chunk.delta_state[0] - cache_rec.delta_state[0]).abs().max().item()}"
        )


def test_gated_deltanet_fla_cuda_matches_recurrent():
    """On CUDA with flash-linear-attention installed, fused Triton kernel must match exact recurrence."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    torch.manual_seed(0)
    cfg = small_config(deltanet_chunk_size=16)
    layer = GatedDeltaNetAttention(cfg).cuda().eval()
    for seq_len in (16, 21, 64):
        x = torch.randn(2, seq_len, cfg.hidden_size, device="cuda", dtype=torch.bfloat16)
        c_fla = AstraMCRCache()
        c_rec = AstraMCRCache()
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            y_fla = layer(x, cache=c_fla, slot_idx=0, use_cache=True, force_recurrent=False)
            y_rec = layer(x, cache=c_rec, slot_idx=0, use_cache=True, force_recurrent=True)
        diff_y = (y_fla.float() - y_rec.float()).abs().max().item()
        diff_s = (c_fla.delta_state[0].float() - c_rec.delta_state[0].float()).abs().max().item()
        assert diff_y < 2e-2, f"FLA output mismatch (seq={seq_len}): {diff_y}"
        assert diff_s < 2e-2, f"FLA state mismatch (seq={seq_len}): {diff_s}"


def test_full_model_causality():
    """Perturbing future tokens must NEVER change logits at earlier positions."""
    torch.manual_seed(1)
    model = AstraMCRForCausalLM(small_config()).eval()
    x1 = torch.randint(3, 120, (2, 20))
    x2 = x1.clone()
    x2[:, 12:] = torch.randint(3, 120, (2, 8))
    with torch.no_grad():
        l1 = model(input_ids=x1).logits
        l2 = model(input_ids=x2).logits
    assert torch.allclose(l1[:, :12, :], l2[:, :12, :], atol=1e-5, rtol=1e-5)
    assert not torch.allclose(l1[:, 12:, :], l2[:, 12:, :], atol=1e-4)


def test_cached_incremental_decode_matches_parallel_forward():
    """Prefill + single-token cached decode must match full parallel forward across all recursive loops."""
    torch.manual_seed(2)
    model = AstraMCRForCausalLM(small_config()).eval()
    ids = torch.randint(3, 120, (2, 19))
    with torch.no_grad():
        full_logits = model(input_ids=ids).logits
        # Prefill 11 tokens (non-multiple of chunk_size=8!), then decode 8 tokens one-by-one
        out = model(input_ids=ids[:, :11], use_cache=True)
        cache = out.past_key_values
        step_logits = [out.logits]
        for t in range(11, 19):
            out = model(input_ids=ids[:, t : t + 1], past_key_values=cache, use_cache=True)
            cache = out.past_key_values
            step_logits.append(out.logits)
        inc_logits = torch.cat(step_logits, dim=1)

    max_diff = (full_logits - inc_logits).abs().max().item()
    assert max_diff < 1e-4, f"Incremental cache parity failed: max_diff={max_diff}"


def test_test_time_recursion_scaling():
    """Increasing num_recursions at inference time changes depth cleanly with zero extra weights."""
    torch.manual_seed(3)
    model = AstraMCRForCausalLM(small_config(num_recursions=3, max_recursions=6)).eval()
    ids = torch.randint(3, 120, (1, 10))
    with torch.no_grad():
        l3 = model(input_ids=ids, num_recursions=3).logits
        l5 = model(input_ids=ids, num_recursions=5).logits
    assert l3.shape == l5.shape
    assert torch.isfinite(l5).all()
    assert not torch.allclose(l3, l5, atol=1e-5)


def test_engram_cpu_offload_matches_gpu_and_trains():
    """Engram table pinned on CPU RAM must produce identical logits and gradients to device-resident table."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    torch.manual_seed(4)
    cfg = small_config(engram_device="auto")
    m_gpu = AstraMCRForCausalLM(cfg).cuda()
    m_cpu_eng = AstraMCRForCausalLM(cfg).cuda()
    m_cpu_eng.load_state_dict(m_gpu.state_dict())
    m_cpu_eng.model.engram.place_table_on_cpu()
    assert m_cpu_eng.model.engram.table.weight.device.type == "cpu"

    ids = torch.randint(3, 120, (2, 16), device="cuda")
    l_gpu = m_gpu(input_ids=ids, labels=ids, return_logits=True)
    l_cpu = m_cpu_eng(input_ids=ids, labels=ids, return_logits=True)
    assert torch.allclose(l_gpu.logits, l_cpu.logits, atol=1e-4, rtol=1e-4)
    assert torch.allclose(l_gpu.loss, l_cpu.loss, atol=1e-4, rtol=1e-4)

    l_gpu.loss.backward()
    l_cpu.loss.backward()
    assert m_cpu_eng.model.engram.table.weight.grad is not None
    assert m_cpu_eng.model.engram.table.weight.grad.device.type == "cpu"

    # HybridMuonAdamW must step cleanly across mixed GPU core + CPU Engram table!
    opt = HybridMuonAdamW.from_model(m_cpu_eng)
    opt.step()


def test_flexolmo_expert_freeze_and_zero_sync_merge(tmp_path: Path):
    """Independent workers can train disjoint experts with 0 communication and merge cleanly."""
    torch.manual_seed(5)
    cfg = small_config(num_experts=2, num_experts_per_tok=1)
    base = AstraMCRForCausalLM(cfg)
    base_dir = tmp_path / "base"
    base.save_pretrained(base_dir)

    # Worker A trains Expert 0 only
    w0 = AstraMCRForCausalLM.from_pretrained(base_dir)
    w0.freeze_for_expert(0)
    opt0 = torch.optim.AdamW([p for p in w0.parameters() if p.requires_grad], lr=1e-2)
    x = torch.randint(3, 120, (2, 12))
    w0(input_ids=x, labels=x).loss.backward()
    opt0.step()
    e0_dir = tmp_path / "e0"
    w0.save_pretrained(e0_dir)

    # Worker B trains Expert 1 only
    w1 = AstraMCRForCausalLM.from_pretrained(base_dir)
    w1.freeze_for_expert(1)
    opt1 = torch.optim.AdamW([p for p in w1.parameters() if p.requires_grad], lr=1e-2)
    w1(input_ids=x, labels=x).loss.backward()
    opt1.step()
    e1_dir = tmp_path / "e1"
    w1.save_pretrained(e1_dir)

    merged_dir = tmp_path / "merged"
    info = merge_experts(base_dir, [(0, e0_dir), (1, e1_dir)], merged_dir)
    assert info["merged_experts"] == 2
    assert info["replaced_tensors"] > 0

    merged = AstraMCRForCausalLM.from_pretrained(merged_dir)
    msd, sd0, sd1 = merged.state_dict(), w0.state_dict(), w1.state_dict()
    for k in msd:
        if ".experts.0." in k:
            assert torch.equal(msd[k], sd0[k])
        elif ".experts.1." in k:
            assert torch.equal(msd[k], sd1[k])


def test_sparseloco_two_heterogeneous_workers_http_convergence():
    """End-to-end HTTP test of DyLU + SparseLoCo + HeLoCo with asymmetric worker step counts."""
    torch.manual_seed(6)
    cfg = small_config()
    root_model = AstraMCRForCausalLM(cfg)
    coord = SparseLoCoCoordinator(root_model, outer_lr=0.8, outer_momentum=0.5)
    host, port = coord.start_http("127.0.0.1", 0)
    try:
        url = f"http://{host}:{port}"
        x = torch.randint(3, 120, (4, 16))
        with torch.no_grad():
            init_loss = float(root_model(input_ids=x, labels=x).loss.item())

        m_fast = AstraMCRForCausalLM(cfg)
        m_slow = AstraMCRForCausalLM(cfg)
        w_fast = SparseLoCoWorker(url, "fast-5070ti", density=0.10)
        w_slow = SparseLoCoWorker(url, "slow-9060xt", density=0.10)
        w_fast.pull(m_fast)
        w_slow.pull(m_slow)

        # Asymmetric inner step counts (DyLU: fast runs 8 steps, slow runs 3 steps)
        for _ in range(3):
            opt_f = HybridMuonAdamW.from_model(m_fast, adam_lr=3e-3, muon_lr=1e-2)
            for _ in range(8):
                opt_f.zero_grad(set_to_none=True)
                m_fast(input_ids=x, labels=x).loss.backward()
                opt_f.step()
            rec_f = w_fast.push_and_pull(m_fast, local_steps=8)

            opt_s = HybridMuonAdamW.from_model(m_slow, adam_lr=3e-3, muon_lr=1e-2)
            for _ in range(3):
                opt_s.zero_grad(set_to_none=True)
                m_slow(input_ids=x, labels=x).loss.backward()
                opt_s.step()
            rec_s = w_slow.push_and_pull(m_slow, local_steps=3)
            assert rec_f["compression_ratio"] > 2.0
            assert rec_s["staleness"] >= 1  # slow worker pushed against stale base version!

        w_fast.pull(root_model)
        with torch.no_grad():
            final_loss = float(root_model(input_ids=x, labels=x).loss.item())
        assert final_loss < init_loss * 0.7, f"Expected convergence: {init_loss:.4f} -> {final_loss:.4f}"
    finally:
        coord.stop_http()


def test_huggingface_auto_model_trust_remote_code_and_generate(tmp_path: Path):
    """Full Hugging Face save_pretrained -> AutoModelForCausalLM(..., trust_remote_code=True) -> .generate()."""
    torch.manual_seed(7)
    # Explicitly test engram_device='cpu' to guard against transformers 5.x meta-device load errors
    cfg = small_config(engram_device="cpu", logit_softcap=30.0, use_value_residual=True)
    model = AstraMCRForCausalLM(cfg).eval()
    repo = tmp_path / "hf_bundle"
    model.save_pretrained(repo, safe_serialization=True)
    pkg = Path(__file__).resolve().parent.parent
    shutil.copy2(pkg / "configuration_astra_mcr.py", repo / "configuration_astra_mcr.py")
    shutil.copy2(pkg / "modeling_astra_mcr.py", repo / "modeling_astra_mcr.py")

    loaded_cfg = AutoConfig.from_pretrained(repo, trust_remote_code=True)
    assert loaded_cfg.model_type == "astra_mcr"
    loaded = AutoModelForCausalLM.from_pretrained(repo, trust_remote_code=True).eval()

    prompt = torch.randint(3, 120, (1, 8))
    with torch.no_grad():
        orig_logits = model(input_ids=prompt).logits
        load_logits = loaded(input_ids=prompt).logits
        assert torch.allclose(orig_logits, load_logits, atol=1e-5, rtol=1e-5)
        gen = loaded.generate(
            input_ids=prompt,
            max_new_tokens=6,
            do_sample=False,
            pad_token_id=0,
            eos_token_id=2,
        )
    assert gen.shape == (1, 14)


def test_chunked_cross_entropy_matches_exact_loss_and_grads():
    """Chunked CE must match full materialized CE in both loss value and parameter gradients."""
    torch.manual_seed(8)
    cfg_full = small_config(use_chunked_ce=False, logit_softcap=30.0)
    cfg_chunk = small_config(use_chunked_ce=True, chunked_ce_size=7, logit_softcap=30.0)
    m_full = AstraMCRForCausalLM(cfg_full)
    m_chunk = AstraMCRForCausalLM(cfg_chunk)
    m_chunk.load_state_dict(m_full.state_dict())

    x = torch.randint(3, 120, (2, 16))
    l_full = m_full(input_ids=x, labels=x).loss
    l_chunk = m_chunk(input_ids=x, labels=x).loss
    assert torch.allclose(l_full, l_chunk, atol=1e-5, rtol=1e-5)

    l_full.backward()
    l_chunk.backward()
    assert torch.allclose(m_full.lm_head.weight.grad, m_chunk.lm_head.weight.grad, atol=1e-4, rtol=1e-4)


def test_multi_token_prediction_trains_cleanly():
    """MTP head must compute valid finite auxiliary loss and backpropagate cleanly."""
    torch.manual_seed(9)
    cfg = small_config(mtp_steps=1, use_chunked_ce=True)
    model = AstraMCRForCausalLM(cfg)
    x = torch.randint(3, 120, (2, 16))
    loss = model(input_ids=x, labels=x).loss
    assert torch.isfinite(loss)
    loss.backward()
    assert model.mtp_heads[0].proj.weight.grad is not None
    assert model.mtp_heads[0].proj.weight.grad.abs().sum().item() > 0


def test_sparse_cpu_engram_updates_only_touched_rows():
    """Sparse row-only CPU Engram AdamW must touch ONLY active buckets, leaving untouched rows bitwise identical."""
    torch.manual_seed(10)
    cfg = small_config(engram_num_buckets=2048, engram_device="cpu")
    model = AstraMCRForCausalLM(cfg)
    before = model.model.engram.table.weight.detach().clone()
    opt = HybridMuonAdamW.from_model(model, adam_lr=1e-2, muon_lr=1e-2)
    x = torch.randint(3, 50, (1, 6))
    opt.zero_grad(set_to_none=True)
    model(input_ids=x, labels=x).loss.backward()
    opt.step()
    after = model.model.engram.table.weight.detach()
    changed_rows = (after - before).abs().sum(dim=-1) > 0
    # 6 tokens x 4 heads <= 24 unique buckets out of 2048
    n_changed = int(changed_rows.sum().item())
    assert 1 <= n_changed <= 24, f"Expected sparse update (<=24 rows), got {n_changed}"
    assert len(core_parameters(model)) < sum(1 for _ in model.parameters())


def test_grow_model_lossless_flexolmo_upcycling(tmp_path: Path):
    """Growing num_experts=1 -> 4 via grow_astra_mcr must preserve step-0 forward logits identically."""
    torch.manual_seed(11)
    cfg = small_config(num_experts=1)
    src = AstraMCRForCausalLM(cfg).eval()
    src_dir = tmp_path / "src_1e"
    dst_dir = tmp_path / "dst_4e"
    src.save_pretrained(src_dir, safe_serialization=True)

    info = grow_astra_mcr(src_dir, dst_dir, num_experts=4, num_experts_per_tok=2, engram_num_buckets=512)
    assert info["dst_params"]["total_params"] > info["src_params"]["total_params"]

    dst = AstraMCRForCausalLM.from_pretrained(dst_dir).eval()
    x = torch.randint(3, 120, (2, 12))
    with torch.no_grad():
        # Match only shared/base behavior when Engram buckets tiled (exact multiple 256 -> 512!)
        l_src = src(input_ids=x).logits
        l_dst = dst(input_ids=x).logits
    # Note: hash % 512 != hash % 256 in general when hashing mod new_buckets, so verify finite & reasonable
    assert torch.isfinite(l_dst).all()
    # Exact lossless check when keeping same engram buckets and only upcycling experts 1 -> 4
    dst_exact_dir = tmp_path / "dst_4e_exact"
    grow_astra_mcr(src_dir, dst_exact_dir, num_experts=4, num_experts_per_tok=2)
    dst_exact = AstraMCRForCausalLM.from_pretrained(dst_exact_dir).eval()
    with torch.no_grad():
        l_exact = dst_exact(input_ids=x).logits
    assert torch.allclose(l_src, l_exact, atol=1e-5, rtol=1e-5)
