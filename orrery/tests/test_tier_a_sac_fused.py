"""Tier-A exact-math speedups (S1): Op-Level SAC (--grad-checkpoint-mode {full,sac}) and
Fused qkv_proj / gate_up_proj (--fused-projections) with exact per-slice Muon orthogonalization,
bidirectional checkpoint interop, and HF Qwen3 / GGUF export slicing. CPU only.
"""
from __future__ import annotations

from collections import Counter
import json
import sys
from pathlib import Path

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import save_file
from torch.utils._python_dispatch import TorchDispatchMode
from transformers import AutoTokenizer, Qwen3ForCausalLM

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from orrery import checkpointing, code_tokenizer as ct, formats, train_lm  # noqa: E402
from orrery.configuration_orrery import OrreryConfig  # noqa: E402
from orrery.export_gguf import export_orrery_to_gguf, read_gguf_header  # noqa: E402
from orrery.export_hf_qwen3 import export_orrery_to_hf_qwen3  # noqa: E402
from orrery.modeling_orrery import (  # noqa: E402
    GatedDeltaNetAttention,
    GroupedQueryAttention,
    OrreryForCausalLM,
    ReLU2FFN,
    SwiGLUFFN,
)
from orrery.muon import HybridMuonAdamW  # noqa: E402
from orrery.tests.test_audit_train import _events  # noqa: E402
from orrery.tests.test_training_fixes import _load_state, run_env  # noqa: E402,F401


BOS = 1


def _c1_cfg(**overrides) -> OrreryConfig:
    """Small GQA C1 config with unequal Q/KV sizes and q_dim + 2*kv_dim divisible by 3."""
    base = dict(
        vocab_size=96,
        hidden_size=64,
        intermediate_size=96,
        num_trunk_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=24,  # q_dim=96, kv_dim=48 -> q+2kv=192 (% 3 == 0!) AND max(q,h)=96 != max(kv,h)=64!
        max_position_embeddings=64,
        bos_token_id=BOS,
        intra_doc_mask=True,
        attn_value_residual=True,
        use_chunked_ce=False,
    )
    base.update(overrides)
    return OrreryConfig.minimal_pretrain_core(**base)


def _packed_ids(vocab: int, batch: int = 2, seq: int = 20, seed: int = 7) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    ids = torch.randint(2, vocab, (batch, seq), generator=g)
    ids[:, 0] = BOS
    ids[0, seq // 2] = BOS
    ids[1, seq // 3] = BOS
    return ids


def _grads(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    return {n: p.grad.detach().clone() for n, p in model.named_parameters() if p.grad is not None}


def _unfuse_grad_dict(grads: dict[str, torch.Tensor], cfg: OrreryConfig) -> dict[str, torch.Tensor]:
    from orrery.modeling_orrery import unfuse_projection_state_dict

    return unfuse_projection_state_dict(grads, cfg)


class _OpCounter(TorchDispatchMode):
    def __init__(self) -> None:
        super().__init__()
        self.counts: Counter[str] = Counter()

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        self.counts[str(func)] += 1
        return func(*args, **(kwargs or {}))


# ======================================================================================
# Part A: Op-Level SAC (--grad-checkpoint-mode {full,sac})
# ======================================================================================


def test_sac_mode_default_and_validation():
    from orrery.modeling_orrery import GRAD_CHECKPOINT_MODES

    assert GRAD_CHECKPOINT_MODES == ("full", "sac")
    m = OrreryForCausalLM(_c1_cfg())
    assert m.model.checkpoint_mode == "full"
    assert "checkpoint_mode" not in m.config.to_dict()
    assert "grad_checkpoint_mode" not in m.config.to_dict()

    m.model.set_checkpoint_mode("sac")
    assert m.model.checkpoint_mode == "sac"
    m.model.set_checkpoint_mode("full")
    assert m.model.checkpoint_mode == "full"

    with pytest.raises(ValueError, match="checkpoint_mode"):
        m.model.set_checkpoint_mode("bogus")


def test_sac_saves_gemms_and_sdpa_while_recomputing_elementwise():
    cfg = _c1_cfg(num_trunk_layers=2)
    ids = _packed_ids(cfg.vocab_size)

    def run(mode: str):
        torch.manual_seed(13)
        m = OrreryForCausalLM(cfg).train()
        if mode != "none":
            m.activation_checkpointing_enable()
            m.model.set_checkpoint_mode(mode)
        with _OpCounter() as c_fwd:
            out = m(input_ids=ids, labels=ids)
        with _OpCounter() as c_bwd:
            out.loss.backward()
        return out.loss.detach().clone(), _grads(m), c_fwd.counts, c_bwd.counts

    loss_none, g_none, fc_none, bc_none = run("none")
    loss_full, g_full, fc_full, bc_full = run("full")
    loss_sac, g_sac, fc_sac, bc_sac = run("sac")

    # Exact forward + backward math parity (non-vacuous non-zero grads everywhere)
    assert len(g_none) > 10 and all(g.abs().max().item() > 0 for g in g_none.values())
    assert torch.allclose(loss_sac, loss_none, rtol=1e-6, atol=1e-6)
    assert torch.allclose(loss_sac, loss_full, rtol=1e-6, atol=1e-6)
    for name, ref in g_none.items():
        assert torch.allclose(g_sac[name], ref, rtol=1e-6, atol=1e-6), name
        assert torch.allclose(g_full[name], ref, rtol=1e-6, atol=1e-6), name

    # Structural proof that SAC actually saves GEMMs + SDPA and recomputes cheap elementwise ops:
    sdpa_keys = [k for k in fc_none if "scaled_dot_product" in k]
    assert sdpa_keys, f"expected SDPA aten op in forward counts, saw {list(fc_none)}"
    sdpa_op = sdpa_keys[0]

    # Full ckpt recomputes block GEMMs (aten.mm) + SDPA during backward
    assert bc_full["aten.mm.default"] > bc_none["aten.mm.default"]
    assert bc_full[sdpa_op] > 0
    # SAC eliminates ALL GEMM and SDPA recomputation during backward
    assert bc_sac["aten.mm.default"] == bc_none["aten.mm.default"]
    assert bc_sac[sdpa_op] == 0
    # SAC still recomputes cheap elementwise ops (RMSNorm rsqrt, SwiGLU silu)
    assert bc_sac["aten.silu.default"] == bc_full["aten.silu.default"] > 0
    assert bc_sac["aten.rsqrt.default"] == bc_full["aten.rsqrt.default"] > 0


@pytest.mark.parametrize(
    "case",
    ["dense_skip", "moe", "hybrid_deltanet", "dropout"],
)
def test_sac_parity_across_block_variants(case):
    if case == "dense_skip":
        cfg = _c1_cfg(num_trunk_layers=4)
    elif case == "moe":
        cfg = _c1_cfg(num_experts=4, num_experts_per_tok=2, router_aux_loss_coef=0.01)
    elif case == "hybrid_deltanet":
        cfg = OrreryConfig(
            vocab_size=96,
            hidden_size=64,
            intermediate_size=96,
            num_prelude_layers=0,
            num_trunk_layers=2,
            num_coda_layers=0,
            num_attention_heads=4,
            num_key_value_heads=2,
            deltanet_heads=4,
            deltanet_head_dim=16,
            deltanet_chunk_size=8,
            trunk_layer_types=["deltanet", "gqa"],
            use_engram=False,
            use_chunked_ce=False,
            logit_softcap=0.0,
        )
    else:
        cfg = _c1_cfg(resid_dropout=0.1)

    ids = _packed_ids(cfg.vocab_size)

    def run(mode: str):
        torch.manual_seed(29)
        m = OrreryForCausalLM(cfg).train()
        if mode != "none":
            m.activation_checkpointing_enable()
            m.model.set_checkpoint_mode(mode)
            if case == "dense_skip":
                m.model.set_checkpoint_skip_layers({1, 3})
        torch.manual_seed(101)
        out = m(input_ids=ids, labels=ids)
        out.loss.backward()
        return out.loss.detach().clone(), _grads(m)

    l_none, g_none = run("none")
    l_full, g_full = run("full")
    l_sac, g_sac = run("sac")

    assert torch.allclose(l_sac, l_full, rtol=1e-5, atol=1e-5)
    assert torch.allclose(l_sac, l_none, rtol=1e-5, atol=1e-5)
    for n, ref in g_full.items():
        assert torch.allclose(g_sac[n], ref, rtol=1e-5, atol=1e-5), (case, n)


def test_sac_policy_saves_gemms_attention_flex_and_recomputes_elementwise():
    import torch.utils.checkpoint as ckpt
    from orrery.modeling_orrery import _sac_policy_fn

    must_save_ops = [
        torch.ops.aten.mm.default,
        torch.ops.aten.addmm.default,
        torch.ops.aten.bmm.default,
    ]
    for name in (
        "_scaled_mm",
        "_scaled_dot_product_flash_attention",
        "_scaled_dot_product_flash_attention_for_cpu",
        "_scaled_dot_product_efficient_attention",
        "_scaled_dot_product_cudnn_attention",
        "_scaled_dot_product_attention_math",
    ):
        pkt = getattr(torch.ops.aten, name, None)
        if pkt is not None and hasattr(pkt, "default"):
            must_save_ops.append(pkt.default)
    flex_hop = getattr(torch.ops.higher_order, "flex_attention", None)
    if flex_hop is not None:
        must_save_ops.append(flex_hop)

    for op in must_save_ops:
        assert _sac_policy_fn(None, op) == ckpt.CheckpointPolicy.MUST_SAVE, op

    for op in (
        torch.ops.aten.silu.default,
        torch.ops.aten.rsqrt.default,
        torch.ops.aten.mul.Tensor,
        torch.ops.aten.add.Tensor,
    ):
        assert _sac_policy_fn(None, op) == ckpt.CheckpointPolicy.PREFER_RECOMPUTE, op


def test_sac_with_compiled_blocks_aot_eager():
    cfg = _c1_cfg(num_trunk_layers=2)
    ids = _packed_ids(cfg.vocab_size)

    torch.manual_seed(5)
    m_ref = OrreryForCausalLM(cfg).train()
    out_ref = m_ref(input_ids=ids, labels=ids)
    out_ref.loss.backward()
    g_ref = _grads(m_ref)

    torch.manual_seed(5)
    m_sac = OrreryForCausalLM(cfg).train()
    m_sac.activation_checkpointing_enable()
    m_sac.model.set_checkpoint_mode("sac")
    for i in range(len(m_sac.model.trunk)):
        m_sac.model.trunk[i] = torch.compile(m_sac.model.trunk[i], backend="aot_eager")
    out_sac = m_sac(input_ids=ids, labels=ids)
    out_sac.loss.backward()

    assert torch.allclose(out_sac.loss, out_ref.loss, rtol=1e-5, atol=1e-5)
    clean_g = {
        k.replace("._orig_mod.", ".").removeprefix("_orig_mod."): p.grad.detach().clone()
        for k, p in m_sac.named_parameters()
        if p.grad is not None
    }
    for name, ref in g_ref.items():
        assert torch.allclose(clean_g[name], ref, rtol=1e-5, atol=1e-5), name


# ======================================================================================
# Part B: Fused qkv_proj + gate_up_proj (--fused-projections)
# ======================================================================================


def test_fuse_unfuse_roundtrip_idempotent_and_preserves_deltanet_and_relu2():
    cfg = OrreryConfig(
        vocab_size=96,
        hidden_size=64,
        intermediate_size=96,
        num_prelude_layers=0,
        num_trunk_layers=2,
        num_coda_layers=0,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=24,
        deltanet_heads=4,
        deltanet_head_dim=16,
        trunk_layer_types=["deltanet", "gqa"],
        use_engram=False,
        logit_softcap=0.0,
    )
    torch.manual_seed(3)
    m = OrreryForCausalLM(cfg)
    orig_sd = {k: v.detach().clone() for k, v in m.state_dict().items()}
    orig_params = m.parameter_summary()["total_params"]

    n_fused = m.fuse_projections()
    # 1 GQA mixer + 2 SwiGLU FFNs = 3 modules converted; DeltaNet untouched
    assert n_fused == 3
    assert m.fuse_projections() == 0  # idempotent
    assert m.parameter_summary()["total_params"] == orig_params

    dn = m.model.trunk[0].mixer
    gqa = m.model.trunk[1].mixer
    ffn = m.model.trunk[1].ffn.ffn
    assert isinstance(dn, GatedDeltaNetAttention)
    assert getattr(dn.qkv_proj.weight, "_muon_split_dim0", None) == 3
    assert getattr(dn.qkv_proj.weight, "_muon_split_sizes", None) is None

    assert isinstance(gqa, GroupedQueryAttention) and gqa.fused_projections is True
    assert hasattr(gqa, "qkv_proj") and not hasattr(gqa, "q_proj")
    assert getattr(gqa.qkv_proj.weight, "_muon_split_sizes", None) == (96, 48, 48)
    assert getattr(gqa.qkv_proj.weight, "_muon_split_dim0", None) is None

    assert isinstance(ffn, SwiGLUFFN) and ffn.fused_projections is True
    assert hasattr(ffn, "gate_up_proj") and not hasattr(ffn, "gate_proj")
    assert getattr(ffn.gate_up_proj.weight, "_muon_split_sizes", None) == (96, 96)

    n_unfused = m.unfuse_projections()
    assert n_unfused == 3
    assert m.unfuse_projections() == 0  # idempotent
    restored = m.state_dict()
    assert restored.keys() == orig_sd.keys()
    for k in orig_sd:
        assert torch.equal(restored[k], orig_sd[k]), k

    # ReLU2FFN is untouched by fuse_projections (only GQA mixer fuses)
    m_r2 = OrreryForCausalLM(_c1_cfg(mlp_act="relu2", num_trunk_layers=1))
    assert isinstance(m_r2.model.trunk[0].ffn.ffn, ReLU2FFN)
    assert m_r2.fuse_projections() == 1
    assert hasattr(m_r2.model.trunk[0].ffn.ffn, "up_proj")


@pytest.mark.parametrize(
    "variant",
    ["dense_c1", "dense_c1_sac", "moe", "attn_gate_kvconv", "hybrid_deltanet"],
)
def test_fused_forward_and_grad_parity(variant):
    if variant in ("dense_c1", "dense_c1_sac"):
        cfg = _c1_cfg(num_trunk_layers=2)
    elif variant == "moe":
        cfg = _c1_cfg(num_experts=4, num_experts_per_tok=2, router_aux_loss_coef=0.01)
    elif variant == "attn_gate_kvconv":
        cfg = _c1_cfg(intra_doc_mask=False, attn_output_gate="elementwise", kv_short_conv=3)
    else:
        cfg = OrreryConfig(
            vocab_size=96,
            hidden_size=64,
            intermediate_size=96,
            num_prelude_layers=0,
            num_trunk_layers=2,
            num_coda_layers=0,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=24,
            deltanet_heads=4,
            deltanet_head_dim=16,
            deltanet_chunk_size=8,
            trunk_layer_types=["deltanet", "gqa"],
            use_engram=False,
            use_chunked_ce=False,
            logit_softcap=0.0,
        )

    ids = _packed_ids(cfg.vocab_size)

    torch.manual_seed(17)
    m_unfused = OrreryForCausalLM(cfg).train()
    torch.manual_seed(17)
    m_fused = OrreryForCausalLM(cfg).train()
    m_fused.fuse_projections()

    if variant == "dense_c1_sac":
        m_unfused.activation_checkpointing_enable()
        m_fused.activation_checkpointing_enable()
        m_fused.model.set_checkpoint_mode("sac")

    out_u = m_unfused(input_ids=ids, labels=ids)
    out_u.loss.backward()
    g_u = _grads(m_unfused)

    out_f = m_fused(input_ids=ids, labels=ids)
    out_f.loss.backward()
    g_f = _unfuse_grad_dict(_grads(m_fused), cfg)

    assert torch.allclose(out_f.loss, out_u.loss, rtol=1e-5, atol=1e-5)
    assert g_f.keys() == g_u.keys()
    for name, ref in g_u.items():
        assert torch.allclose(g_f[name], ref, rtol=1e-5, atol=1e-5), (variant, name)

    # Also verify KV-cache prefill + incremental decode parity for attn_gate_kvconv
    if variant == "attn_gate_kvconv":
        m_unfused.eval()
        m_fused.eval()
        with torch.no_grad():
            o1_u = m_unfused(input_ids=ids[:, :10], use_cache=True, return_logits=True)
            o2_u = m_unfused(input_ids=ids[:, 10:11], past_key_values=o1_u.past_key_values, use_cache=True, return_logits=True)
            o1_f = m_fused(input_ids=ids[:, :10], use_cache=True, return_logits=True)
            o2_f = m_fused(input_ids=ids[:, 10:11], past_key_values=o1_f.past_key_values, use_cache=True, return_logits=True)
        assert torch.allclose(o1_f.logits, o1_u.logits, rtol=1e-5, atol=1e-5)
        assert torch.allclose(o2_f.logits, o2_u.logits, rtol=1e-5, atol=1e-5)


# ======================================================================================
# Part C: Per-slice Muon orthogonalization parity (_muon_split_sizes)
# ======================================================================================


@pytest.mark.parametrize("batched_ns", [False, True])
@pytest.mark.parametrize(
    "extra",
    [
        dict(normuon=False, cautious_wd=False, ns_coeffs="default"),
        dict(normuon=True, cautious_wd=True, ns_coeffs="polar_express"),
        dict(normuon=True, cautious_wd=False, ns_coeffs="default", ns_bucket_bytes=64 * 64 * 4 * 2),
    ],
)
def test_muon_per_slice_exact_parity_unequal_gqa_and_gate_up(batched_ns, extra):
    # q_dim=96, kv_dim=48, hidden=64 -> total 192 (% 3 == 0!), AND scale_Q != scale_K!
    cfg = _c1_cfg(num_trunk_layers=2, intra_doc_mask=False, attn_value_residual=False)
    ids = _packed_ids(cfg.vocab_size)

    torch.manual_seed(42)
    m_u = OrreryForCausalLM(cfg).train()
    torch.manual_seed(42)
    m_f = OrreryForCausalLM(cfg).train()
    m_f.fuse_projections()

    opt_u = HybridMuonAdamW.from_model(m_u, adam_lr=1e-3, muon_lr=1e-2, weight_decay=0.05, batched_ns=batched_ns, **extra)
    opt_f = HybridMuonAdamW.from_model(m_f, adam_lr=1e-3, muon_lr=1e-2, weight_decay=0.05, batched_ns=batched_ns, **extra)

    # Critical guard: from_model must NOT overwrite _muon_split_sizes with _muon_split_dim0 = 3
    for blk in m_f.model.trunk:
        w = blk.mixer.qkv_proj.weight
        assert getattr(w, "_muon_split_sizes", None) == (96, 48, 48)
        assert getattr(w, "_muon_split_dim0", None) is None

    for step in range(3):
        opt_u.zero_grad(set_to_none=True)
        opt_f.zero_grad(set_to_none=True)
        x = _packed_ids(cfg.vocab_size, seed=100 + step)
        m_u(input_ids=x, labels=x).loss.backward()
        m_f(input_ids=x, labels=x).loss.backward()
        opt_u.step()
        opt_f.step()

    from orrery.modeling_orrery import unfuse_projection_state_dict

    sd_u = m_u.state_dict()
    sd_f = unfuse_projection_state_dict(m_f.state_dict(), cfg)
    assert sd_f.keys() == sd_u.keys()
    for name, ref in sd_u.items():
        diff = (sd_f[name] - ref).abs().max().item()
        assert diff < 1e-4, f"batched={batched_ns} extra={extra} param={name} max_diff={diff}"


def test_muon_split_sizes_validation_and_bf16_state():
    # Invalid _muon_split_sizes must raise ValueError
    p = torch.nn.Parameter(torch.randn(96, 64))
    p.grad = torch.randn(96, 64)
    p._muon_split_sizes = (40, 40)  # sum 80 != 96
    opt = HybridMuonAdamW([{"params": [p], "use_muon": True, "lr": 1e-2, "weight_decay": 0.05}], muon_lr=1e-2)
    with pytest.raises(ValueError, match="_muon_split_sizes"):
        opt.step()

    # Valid unequal _muon_split_sizes with bf16 optimizer state + NorMuon + cautious_wd
    cfg = _c1_cfg(num_trunk_layers=2)
    torch.manual_seed(9)
    m = OrreryForCausalLM(cfg).train()
    m.fuse_projections()
    opt_bf16 = HybridMuonAdamW.from_model(
        m,
        adam_lr=1e-3,
        muon_lr=1e-2,
        weight_decay=0.05,
        normuon=True,
        cautious_wd=True,
        optim_state_dtype="bf16",
    )
    ids = _packed_ids(cfg.vocab_size)
    for _ in range(2):
        opt_bf16.zero_grad(set_to_none=True)
        m(input_ids=ids, labels=ids).loss.backward()
        opt_bf16.step()
    for name, param in m.named_parameters():
        assert torch.isfinite(param).all(), name


# ======================================================================================
# Part D: Checkpoint Save/Load Interop + HF Qwen3 & GGUF Exports
# ======================================================================================


def test_state_dict_and_checkpointing_bidirectional_interop():
    cfg = _c1_cfg(num_trunk_layers=2)
    ids = _packed_ids(cfg.vocab_size)

    torch.manual_seed(21)
    m_unfused = OrreryForCausalLM(cfg).eval()
    torch.manual_seed(99)
    m_fused = OrreryForCausalLM(cfg).eval()
    m_fused.fuse_projections()

    # Unfused -> Fused via load_state_dict
    m_fused.load_state_dict(m_unfused.state_dict(), strict=True)
    with torch.no_grad():
        ref_logits = m_unfused(input_ids=ids, return_logits=True).logits
        fused_logits = m_fused(input_ids=ids, return_logits=True).logits
    assert torch.allclose(fused_logits, ref_logits, rtol=1e-5, atol=1e-5)

    # Fused -> Unfused via load_state_dict
    torch.manual_seed(77)
    m_back = OrreryForCausalLM(cfg).eval()
    m_back.load_state_dict(m_fused.state_dict(), strict=True)
    for k, v in m_unfused.state_dict().items():
        assert torch.equal(m_back.state_dict()[k], v), k

    # Compiled (_orig_mod) interop via checkpointing.load_clean_model_state_dict
    torch.manual_seed(88)
    m_target = OrreryForCausalLM(cfg).eval()
    m_target.fuse_projections()
    m_target.model.trunk[0] = torch.compile(m_target.model.trunk[0], backend="aot_eager")
    checkpointing.load_clean_model_state_dict(m_target, m_unfused.state_dict(), strict=True)
    with torch.no_grad():
        got_logits = m_target(input_ids=ids, return_logits=True).logits
    assert torch.allclose(got_logits, ref_logits, rtol=1e-5, atol=1e-5)


def test_hf_save_pretrained_emits_unfused_and_from_pretrained_loads_raw_fused(tmp_path):
    cfg = OrreryConfig(
        vocab_size=96,
        hidden_size=64,
        intermediate_size=96,
        num_prelude_layers=0,
        num_trunk_layers=2,
        num_coda_layers=0,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=24,
        deltanet_heads=4,
        deltanet_head_dim=16,
        trunk_layer_types=["deltanet", "gqa"],
        use_engram=False,
        logit_softcap=0.0,
    )
    torch.manual_seed(31)
    m_unfused = OrreryForCausalLM(cfg).eval()
    torch.manual_seed(31)
    m_fused = OrreryForCausalLM(cfg).eval()
    m_fused.fuse_projections()

    # 1) save_pretrained on fused model writes canonical unfused GQA/SwiGLU keys (and keeps DeltaNet qkv_proj)
    d_std = tmp_path / "std_release"
    m_fused.save_pretrained(d_std, safe_serialization=True)
    with safe_open(str(d_std / "model.safetensors"), framework="pt", device="cpu") as h:
        saved_keys = set(h.keys())
    assert "model.trunk.0.mixer.qkv_proj.weight" in saved_keys  # DeltaNet untouched
    assert "model.trunk.1.mixer.q_proj.weight" in saved_keys
    assert "model.trunk.1.mixer.k_proj.weight" in saved_keys
    assert "model.trunk.1.mixer.v_proj.weight" in saved_keys
    assert "model.trunk.1.mixer.qkv_proj.weight" not in saved_keys
    assert "model.trunk.1.ffn.ffn.gate_proj.weight" in saved_keys
    assert "model.trunk.1.ffn.ffn.gate_up_proj.weight" not in saved_keys
    saved_cfg = json.loads((d_std / "config.json").read_text(encoding="utf-8"))
    assert "fused_projections" not in saved_cfg

    reloaded_std, info_std = OrreryForCausalLM.from_pretrained(d_std, output_loading_info=True)
    assert not info_std["missing_keys"] and not info_std["unexpected_keys"]
    for k, v in m_unfused.state_dict().items():
        assert torch.equal(reloaded_std.state_dict()[k], v), k

    # 2) Raw fused checkpoint directory (saved directly with fused GQA/SwiGLU keys) loads cleanly via from_pretrained
    d_raw = tmp_path / "raw_fused"
    d_raw.mkdir()
    m_fused.config.save_pretrained(d_raw)
    raw_sd = {k: v.detach().cpu().contiguous().clone() for k, v in m_fused.state_dict().items() if k != "lm_head.weight"}
    save_file(raw_sd, str(d_raw / "model.safetensors"))

    reloaded_raw, info_raw = OrreryForCausalLM.from_pretrained(d_raw, output_loading_info=True)
    assert not info_raw["missing_keys"] and not info_raw["unexpected_keys"]
    for k, v in m_unfused.state_dict().items():
        assert torch.equal(reloaded_raw.state_dict()[k], v), k


@pytest.fixture(scope="module")
def _code_tok_dir(tmp_path_factory) -> Path:
    samples = [
        "def accumulate(items):\n    total = 0\n    for x in items:\n        total += x\n    return total\n",
        "int sum_pos(const std::vector<int>& xs) { int s = 0; for (auto x : xs) s += x; return s; }\n",
    ] * 25 + ct._structural_tool_templates()[:15]
    p = tmp_path_factory.mktemp("s1_tok")
    ct.train_code_tokenizer(p, samples, vocab_size=512, min_frequency=1)
    return p


def test_export_hf_qwen3_and_gguf_from_raw_fused_dense_and_moe(tmp_path, _code_tok_dir):
    vocab = len(AutoTokenizer.from_pretrained(_code_tok_dir, local_files_only=True))

    def _copy_tok(dst: Path):
        for name in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"):
            if (_code_tok_dir / name).is_file():
                (dst / name).write_bytes((_code_tok_dir / name).read_bytes())

    # --- Dense GQA: raw fused safetensors -> HF Qwen3 & GGUF ---
    cfg_dense = OrreryConfig(
        vocab_size=vocab,
        hidden_size=64,
        intermediate_size=96,
        num_prelude_layers=0,
        num_trunk_layers=2,
        num_coda_layers=0,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=24,
        use_loop_cond=False,
        logit_softcap=0.0,
        max_position_embeddings=256,
        tie_word_embeddings=True,
        use_chunked_ce=False,
    )
    torch.manual_seed(55)
    m_u = OrreryForCausalLM(cfg_dense).float().eval()
    with torch.no_grad():
        g = torch.Generator().manual_seed(11)
        for p in m_u.parameters():
            p.add_(torch.randn(p.shape, generator=g) * 0.15)
    m_u.tie_weights()

    m_f = OrreryForCausalLM(cfg_dense).float().eval()
    m_f.load_state_dict(m_u.state_dict())
    m_f.fuse_projections()

    d_u = tmp_path / "dense_unfused"
    m_u.save_pretrained(d_u, safe_serialization=True)
    _copy_tok(d_u)

    d_f = tmp_path / "dense_raw_fused"
    d_f.mkdir()
    m_f.config.save_pretrained(d_f)
    raw_sd = {k: v.detach().cpu().contiguous().clone() for k, v in m_f.state_dict().items() if k != "lm_head.weight"}
    save_file(raw_sd, str(d_f / "model.safetensors"))
    _copy_tok(d_f)

    # HF Qwen3 export from raw fused checkpoint matches Orrery logits
    export_orrery_to_hf_qwen3(d_f, tmp_path / "qwen3_from_fused", role="base", dtype="float32")
    hf = Qwen3ForCausalLM.from_pretrained(tmp_path / "qwen3_from_fused", dtype=torch.float32, local_files_only=True).eval()
    ids = torch.randint(0, vocab, (2, 24), generator=torch.Generator().manual_seed(3))
    with torch.no_grad():
        ref_logits = m_u(input_ids=ids, use_cache=False, return_logits=True).logits.float()
        hf_logits = hf(input_ids=ids, use_cache=False).logits.float()
    assert (ref_logits - hf_logits).abs().max().item() < 1e-4

    # GGUF export from raw fused dense checkpoint is byte-for-byte identical to unfused export
    gguf_u = tmp_path / "dense_u.gguf"
    gguf_f = tmp_path / "dense_f.gguf"
    export_orrery_to_gguf(d_u, gguf_u, outtype="f32", role="base", model_name="dense-test", write_modelfile=False)
    export_orrery_to_gguf(d_f, gguf_f, outtype="f32", role="base", model_name="dense-test", write_modelfile=False)
    assert gguf_u.read_bytes() == gguf_f.read_bytes()

    # --- MoE: raw fused safetensors -> GGUF byte-identical to unfused MoE export ---
    cfg_moe = OrreryConfig(
        vocab_size=vocab,
        hidden_size=64,
        intermediate_size=96,
        shared_expert_intermediate_size=96,
        num_prelude_layers=0,
        num_trunk_layers=2,
        num_coda_layers=0,
        num_attention_heads=4,
        num_key_value_heads=2,
        num_experts=4,
        num_experts_per_tok=2,
        use_loop_cond=False,
        logit_softcap=0.0,
        max_position_embeddings=256,
        tie_word_embeddings=True,
        use_chunked_ce=False,
    )
    torch.manual_seed(56)
    moe_u = OrreryForCausalLM(cfg_moe).float().eval()
    moe_f = OrreryForCausalLM(cfg_moe).float().eval()
    moe_f.load_state_dict(moe_u.state_dict())
    moe_f.fuse_projections()

    dm_u = tmp_path / "moe_u"
    moe_u.save_pretrained(dm_u, safe_serialization=True)
    _copy_tok(dm_u)

    dm_f = tmp_path / "moe_raw_f"
    dm_f.mkdir()
    moe_f.config.save_pretrained(dm_f)
    raw_moe_sd = {k: v.detach().cpu().contiguous().clone() for k, v in moe_f.state_dict().items() if k != "lm_head.weight"}
    save_file(raw_moe_sd, str(dm_f / "model.safetensors"))
    _copy_tok(dm_f)

    gguf_mu = tmp_path / "moe_u.gguf"
    gguf_mf = tmp_path / "moe_f.gguf"
    export_orrery_to_gguf(dm_u, gguf_mu, outtype="f32", role="base", model_name="moe-test", write_modelfile=False)
    export_orrery_to_gguf(dm_f, gguf_mf, outtype="f32", role="base", model_name="moe-test", write_modelfile=False)
    assert read_gguf_header(gguf_mf)["metadata"]["general.architecture"] == "glm4moe"
    assert gguf_mu.read_bytes() == gguf_mf.read_bytes()


# ======================================================================================
# Part E: train_lm.py CLI validation, end-to-end wiring, resume & default parity
# ======================================================================================


def _parse(*extra: str):
    return train_lm.build_arg_parser().parse_args(list(extra))


def test_cli_flags_and_validation():
    default_args = _parse()
    assert default_args.grad_checkpoint_mode == "full"
    assert default_args.fused_projections is False
    train_lm._validate_run_args(default_args)

    # --grad-checkpoint-mode sac requires --grad-checkpoint
    with pytest.raises(ValueError, match=r"--grad-checkpoint-mode sac.*needs --grad-checkpoint"):
        train_lm._validate_run_args(_parse("--grad-checkpoint-mode", "sac"))

    train_lm._validate_run_args(_parse("--grad-checkpoint", "--grad-checkpoint-mode", "sac"))
    train_lm._validate_run_args(_parse("--fused-projections"))
    train_lm._validate_run_args(_parse("--grad-checkpoint", "--grad-checkpoint-mode", "sac", "--fused-projections"))


def test_train_lm_main_sac_and_fused_e2e_and_resume(run_env):
    argv = run_env["argv"]

    # 1) SAC vs full checkpointing parity through train_lm.main
    m_full = train_lm.main(
        argv("--optimizer", "muon", "--steps", "2", "--save-state-every", "0", "--grad-checkpoint")
    )
    assert m_full["grad_checkpoint_mode"] == "full" and m_full["fused_projections"] is False

    m_sac = train_lm.main(
        argv(
            "--optimizer", "muon", "--steps", "2", "--save-state-every", "0",
            "--grad-checkpoint", "--grad-checkpoint-mode", "sac", "--new-run",
        )
    )
    assert m_sac["grad_checkpoint_mode"] == "sac" and m_sac["fused_projections"] is False
    assert abs(m_sac["final_val"]["val_loss"] - m_full["final_val"]["val_loss"]) < 1e-5
    assert abs(m_sac["final_val"]["val_bpb"] - m_full["final_val"]["val_bpb"]) < 1e-5
    end_ev = _events(run_env["out"], "run_end")[-1]
    assert end_ev["grad_checkpoint_mode"] == "sac" and end_ev["fused_projections"] is False

    # 2) Fused + SAC e2e + state save + resume + mismatch refusal
    state_path = run_env["out"] / "training_state.pt"
    m_fused = train_lm.main(
        argv(
            "--optimizer", "muon", "--steps", "2", "--save-state-every", "1",
            "--grad-checkpoint", "--grad-checkpoint-mode", "sac", "--fused-projections", "--new-run",
        )
    )
    assert m_fused["fused_projections"] is True and m_fused["grad_checkpoint_mode"] == "sac"
    saved = _load_state(state_path)
    assert saved["extra"]["run_config"]["fused_projections"] is True
    step1_state = run_env["out"] / "runs" / m_fused["run_id"] / "state.step000000001.pt"
    assert step1_state.is_file()

    # HF release written by package_hf_release must hold canonical unfused weights
    rel_dir = Path(m_fused["release_dir"])
    with safe_open(str(rel_dir / "model.safetensors"), framework="pt", device="cpu") as h:
        rel_keys = set(h.keys())
    assert any(k.endswith("mixer.q_proj.weight") for k in rel_keys)
    assert not any(k.endswith("mixer.qkv_proj.weight") for k in rel_keys)
    assert not any(k.endswith("gate_up_proj.weight") for k in rel_keys)

    # Resuming a fused state WITHOUT --fused-projections must fail cleanly by name
    with pytest.raises(checkpointing.ResumeMismatchError, match="fused_projections"):
        train_lm.main(
            argv("--optimizer", "muon", "--steps", "2", "--save-state-every", "0", "--resume-state", str(step1_state))
        )

    # Resuming a fused state from step 1 WITH --fused-projections restores fused model+optimizer and finishes step 2
    m_resumed = train_lm.main(
        argv(
            "--optimizer", "muon", "--steps", "2", "--save-state-every", "0",
            "--grad-checkpoint", "--grad-checkpoint-mode", "sac", "--fused-projections",
            "--resume-state", str(step1_state),
        )
    )
    assert m_resumed["resumed_from_step"] == 1 and m_resumed["steps_completed"] == 2
    assert abs(m_resumed["final_val"]["val_loss"] - m_fused["final_val"]["val_loss"]) < 1e-5

    # Legacy state lacking run_config["fused_projections"] resumes cleanly when flag is off, refuses when on
    legacy_path = run_env["out"] / "legacy_unfused.pt"
    m_unfused = train_lm.main(argv("--optimizer", "muon", "--steps", "2", "--save-state-every", "1", "--new-run"))
    unfused_step1 = run_env["out"] / "runs" / m_unfused["run_id"] / "state.step000000001.pt"
    legacy_payload = _load_state(unfused_step1)
    del legacy_payload["extra"]["run_config"]["fused_projections"]
    torch.save(legacy_payload, legacy_path)

    m_leg = train_lm.main(
        argv("--optimizer", "muon", "--steps", "2", "--save-state-every", "0", "--resume-state", str(legacy_path))
    )
    assert m_leg["resumed_from_step"] == 1 and m_leg["steps_completed"] == 2
    with pytest.raises(checkpointing.ResumeMismatchError, match="fused_projections"):
        train_lm.main(
            argv(
                "--optimizer", "muon", "--steps", "2", "--save-state-every", "0",
                "--fused-projections", "--resume-state", str(legacy_path),
            )
        )
