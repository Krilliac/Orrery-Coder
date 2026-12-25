"""Tests for MoE routed-expert single-sync dispatch, FP8/MXFP8 zero-padded row alignment, and _compile_blocks dynamic expert compilation."""
from __future__ import annotations

import copy
import logging
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from orrery import train_lm
from orrery.checkpointing import extract_clean_model_state_dict
from orrery.configuration_orrery import OrreryConfig
from orrery.lowprec_training import OrreryFP8Linear, convert_to_ocp_fp8_linear, set_ocp_fp8_enabled
from orrery.modeling_orrery import FlexOlmoMoEFFN, OrreryForCausalLM, _expert_fp8_pad_align, unwrap_compiled_model
from orrery.sparse_lowrank import configure_sparse_lowrank


def _make_moe_cfg(*, num_experts: int = 3, top_k: int = 1, num_layers: int = 3) -> OrreryConfig:
    return OrreryConfig(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        shared_intermediate_size=128,
        num_prelude_layers=0,
        num_trunk_layers=num_layers,
        num_coda_layers=0,
        num_recursions=1,
        max_recursions=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        trunk_layer_types=["gqa"] * num_layers,
        use_loop_cond=False,
        use_engram=False,
        num_experts=num_experts,
        num_experts_per_tok=top_k,
        use_shared_expert=True,
        router_aux_loss_coef=0.05,
        use_aux_loss_free_router=True,
        logit_softcap=0.0,
        use_chunked_ce=False,
        max_position_embeddings=64,
    )


def _legacy_routed_forward(
    ffn: FlexOlmoMoEFFN,
    x: torch.Tensor,
    attention_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact pre-Wave-4 mask.nonzero + F.one_hot reference implementation."""
    bsz, seq_len, dim = x.shape
    flat = x.reshape(-1, dim)
    logits_f32 = ffn.router(flat.to(ffn.router.weight.dtype)).float()
    probs = F.softmax(logits_f32, dim=-1)
    if ffn.exp_probs_b is not None:
        selection_probs = probs + ffn.exp_probs_b.float()
        topk_idx = torch.topk(selection_probs, ffn.top_k, dim=-1).indices
        topk_vals = torch.gather(probs, dim=-1, index=topk_idx)
    else:
        topk_vals, topk_idx = torch.topk(probs, ffn.top_k, dim=-1)
    if ffn.top_k > 1:
        topk_vals = topk_vals / topk_vals.sum(dim=-1, keepdim=True).clamp(min=1e-9)
    topk_vals = topk_vals.to(x.dtype)

    routed = torch.zeros_like(flat)
    for e_idx, expert in enumerate(ffn.experts):
        mask = topk_idx == e_idx
        if not mask.any():
            continue
        tok_ids, slot_ids = mask.nonzero(as_tuple=True)
        weights = topk_vals[tok_ids, slot_ids].unsqueeze(-1)
        routed.index_add_(0, tok_ids, expert(flat[tok_ids]) * weights)
    routed_3d = routed.view(bsz, seq_len, dim)

    one_hot = F.one_hot(topk_idx, num_classes=ffn.num_experts).float().sum(dim=1) / ffn.top_k
    if attention_mask is None:
        load_sum = one_hot.sum(dim=0)
        load_tokens = one_hot.new_full((), float(one_hot.shape[0]), dtype=torch.float32)
        f_i = load_sum / load_tokens.clamp(min=1.0)
        p_i = probs.mean(dim=0)
    else:
        valid = attention_mask.reshape(-1, 1).to(dtype=probs.dtype)
        load_sum = (one_hot * valid).sum(dim=0)
        load_tokens = valid.sum().to(dtype=torch.float32).reshape(())
        denom = load_tokens.clamp(min=1.0)
        f_i = load_sum / denom
        p_i = (probs * valid).sum(dim=0) / denom
    aux_loss = ffn.router_aux_loss_coef * ffn.num_experts * (f_i * p_i).sum()
    return ffn.shared_expert(x) + routed_3d, aux_loss


@pytest.mark.parametrize("top_k", [1, 2])
@pytest.mark.parametrize("use_mask", [False, True])
@pytest.mark.parametrize("routing_case", ["balanced", "one_empty", "single_active"])
def test_dispatch_routed_experts_matches_legacy_bitwise_forward_and_backward(
    top_k: int, use_mask: bool, routing_case: str
) -> None:
    if routing_case == "single_active" and top_k > 1:
        pytest.skip("single_active requires top_k == 1")
    torch.manual_seed(2026)
    cfg = _make_moe_cfg(num_experts=4, top_k=top_k, num_layers=1)
    ffn_new = FlexOlmoMoEFFN(cfg).float().train()
    if routing_case == "one_empty":
        with torch.no_grad():
            ffn_new.exp_probs_b[1] = -10.0
    elif routing_case == "single_active":
        with torch.no_grad():
            ffn_new.exp_probs_b.fill_(-10.0)
            ffn_new.exp_probs_b[2] = 10.0
    ffn_ref = copy.deepcopy(ffn_new).float().train()

    x_new = torch.randn(3, 11, cfg.hidden_size, requires_grad=True)
    x_ref = x_new.detach().clone().requires_grad_(True)
    mask = None
    if use_mask:
        mask = torch.ones((3, 11), dtype=torch.long)
        mask[0, 7:] = 0
        mask[2, 9:] = 0

    out_new, aux_new = ffn_new(x_new, attention_mask=mask)
    out_ref, aux_ref = _legacy_routed_forward(ffn_ref, x_ref, attention_mask=mask)

    assert torch.equal(out_new, out_ref)
    torch.testing.assert_close(aux_new, aux_ref, atol=1e-7, rtol=1e-7)

    grad_out = torch.randn_like(out_new)
    ((out_new * grad_out).sum() + aux_new).backward()
    ((out_ref * grad_out).sum() + aux_ref).backward()

    assert x_new.grad is not None and x_ref.grad is not None
    assert torch.equal(x_new.grad, x_ref.grad)
    for (n1, p1), (n2, p2) in zip(ffn_new.named_parameters(), ffn_ref.named_parameters(), strict=True):
        assert n1 == n2
        if p1.grad is None:
            assert p2.grad is None
        else:
            assert p2.grad is not None
            assert torch.equal(p1.grad, p2.grad), f"Gradient mismatch on {n1}"


def test_dispatch_routed_experts_handles_zero_token_sequence() -> None:
    cfg = _make_moe_cfg(num_experts=3, top_k=1, num_layers=1)
    ffn = FlexOlmoMoEFFN(cfg).float().eval()
    x_empty = torch.empty((2, 0, cfg.hidden_size), dtype=torch.float32)
    out, aux = ffn(x_empty)
    assert out.shape == (2, 0, cfg.hidden_size)
    assert torch.isfinite(aux)


@pytest.mark.parametrize("pad_align", [64, 128])
@pytest.mark.parametrize("top_k", [1, 2])
@pytest.mark.parametrize("exact_multiple", [False, True])
def test_zero_padded_expert_alignment_passes_aligned_shapes_with_zero_grad_contamination(
    monkeypatch: pytest.MonkeyPatch, pad_align: int, top_k: int, exact_multiple: bool
) -> None:
    if exact_multiple and top_k > 1:
        pytest.skip("exact_multiple single-expert check uses top_k=1")
    torch.manual_seed(77)
    cfg = _make_moe_cfg(num_experts=3, top_k=top_k, num_layers=1)
    ffn_pad = FlexOlmoMoEFFN(cfg).float().train()
    for sub in ffn_pad.modules():
        if hasattr(sub, "fuse_projections"):
            sub.fuse_projections()
    if exact_multiple:
        with torch.no_grad():
            ffn_pad.exp_probs_b.fill_(-10.0)
            ffn_pad.exp_probs_b[1] = 10.0
    ffn_unpad = copy.deepcopy(ffn_pad).float().train()
    ffn_pad._routed_pad_align_override = pad_align

    seen_rows: list[int] = []
    for expert in ffn_pad.experts:
        orig_fwd = expert.forward

        def _spy_fwd(inp: torch.Tensor, _orig=orig_fwd) -> torch.Tensor:
            seen_rows.append(int(inp.shape[0]))
            return _orig(inp)

        monkeypatch.setattr(expert, "forward", _spy_fwd)

    seq_len = pad_align if exact_multiple else 19
    bsz = 1 if exact_multiple else 3
    x_pad = torch.randn(bsz, seq_len, cfg.hidden_size, requires_grad=True)
    x_unpad = x_pad.detach().clone().requires_grad_(True)

    out_pad, aux_pad = ffn_pad(x_pad)
    out_unpad, aux_unpad = ffn_unpad(x_unpad)

    assert seen_rows and all(r > 0 and r % pad_align == 0 for r in seen_rows), f"Unaligned expert inputs: {seen_rows}"
    if exact_multiple:
        assert seen_rows == [pad_align]
    torch.testing.assert_close(out_pad, out_unpad, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(aux_pad, aux_unpad, atol=0.0, rtol=0.0)

    g = torch.randn_like(out_pad)
    ((out_pad * g).sum() + aux_pad).backward()
    ((out_unpad * g).sum() + aux_unpad).backward()

    torch.testing.assert_close(x_pad.grad, x_unpad.grad, atol=1e-6, rtol=1e-6)
    for (n1, p1), (_, p2) in zip(ffn_pad.named_parameters(), ffn_unpad.named_parameters(), strict=True):
        if p1.grad is not None:
            torch.testing.assert_close(p1.grad, p2.grad, atol=1e-6, rtol=1e-6, msg=n1)


def test_zero_padded_alignment_preserves_sparse_lowrank_gradients() -> None:
    torch.manual_seed(314)
    cfg = _make_moe_cfg(num_experts=3, top_k=2, num_layers=1)
    m_pad = OrreryForCausalLM(cfg).float().train()
    configure_sparse_lowrank(m_pad, rank=8, train_engram_val_proj=False)
    m_ref = copy.deepcopy(m_pad).float().train()
    m_pad.model.trunk[0].ffn._routed_pad_align_override = 64

    ids = torch.randint(0, cfg.vocab_size, (2, 13), generator=torch.Generator().manual_seed(55))
    out_pad = m_pad(input_ids=ids, labels=ids)
    out_ref = m_ref(input_ids=ids, labels=ids)
    torch.testing.assert_close(out_pad.loss, out_ref.loss, atol=1e-6, rtol=1e-6)

    out_pad.loss.backward()
    out_ref.loss.backward()
    for (n1, p1), (_, p2) in zip(m_pad.named_parameters(), m_ref.named_parameters(), strict=True):
        if p1.requires_grad:
            assert p1.grad is not None and p2.grad is not None
            torch.testing.assert_close(p1.grad, p2.grad, atol=1e-5, rtol=1e-5, msg=n1)


def test_expert_fp8_pad_align_selects_128_for_mxfp8_64_for_fp8_compiled_and_0_on_cpu_or_bf16_decay() -> None:
    cfg = _make_moe_cfg(num_experts=3, top_k=1, num_layers=1)
    m_mx = OrreryForCausalLM(cfg)
    m_mx.fuse_projections()
    convert_to_ocp_fp8_linear(m_mx, recipe="mxfp8", min_dim=64, strict=True)
    exp_mx = m_mx.model.trunk[0].ffn.experts[0]
    assert isinstance(exp_mx.down_proj, OrreryFP8Linear)
    assert _expert_fp8_pad_align(exp_mx, "cpu") == 0
    assert _expert_fp8_pad_align(exp_mx, "cuda") == 128

    # Double-wrapped _orig_mod expert still resolves underlying OrreryFP8Linear recipe cleanly.
    compiled_exp_mx = torch.compile(exp_mx, backend="aot_eager", dynamic=True)
    assert hasattr(compiled_exp_mx, "_orig_mod")
    assert _expert_fp8_pad_align(compiled_exp_mx, "cuda") == 128

    set_ocp_fp8_enabled(m_mx, False)
    assert _expert_fp8_pad_align(exp_mx, "cuda") == 0
    assert _expert_fp8_pad_align(compiled_exp_mx, "cuda") == 0

    m_tw = OrreryForCausalLM(cfg)
    m_tw.fuse_projections()
    convert_to_ocp_fp8_linear(m_tw, recipe="tensorwise", min_dim=64, strict=True)
    exp_tw = m_tw.model.trunk[0].ffn.experts[0]
    assert _expert_fp8_pad_align(exp_tw, "cuda") == 64


@pytest.mark.parametrize("sac_mode", ["full", "sac"])
def test_compile_blocks_compiles_routed_experts_dynamically_with_zero_recompile_thrash_and_clean_export(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, sac_mode: str
) -> None:
    import torch._dynamo.config as dyn_cfg
    import torch._dynamo.utils as dyn_utils

    orig_compile = torch.compile
    compile_calls: list[tuple[str, dict]] = []

    def _recording_compile(mod, **kw):
        compile_calls.append((type(mod).__name__, dict(kw)))
        return orig_compile(mod, backend="aot_eager", **kw)

    monkeypatch.setattr(torch, "compile", _recording_compile)

    dyn_records: list[str] = []

    class _DynamoLogCollector(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            dyn_records.append(record.getMessage())

    dyn_logger = logging.getLogger("torch._dynamo")
    handler = _DynamoLogCollector(level=logging.WARNING)
    dyn_logger.addHandler(handler)
    old_limits = (dyn_cfg.recompile_limit, dyn_cfg.accumulated_recompile_limit)
    torch._dynamo.reset()
    dyn_utils.counters.clear()
    try:
        dyn_cfg.recompile_limit = 8
        # 4 layers * 3 routed experts = 12 routed SwiGLUFFN modules (> default recompile_limit=8!)
        cfg = _make_moe_cfg(num_experts=3, top_k=1, num_layers=4)
        model = OrreryForCausalLM(cfg).train()
        model.fuse_projections()
        model.gradient_checkpointing_enable()
        model.model.checkpoint_mode = sac_mode

        n_blocks = train_lm._compile_blocks(model)
        assert n_blocks == 4
        # Limit raised to max(4, 2 * 12) + 8 = 32
        assert dyn_cfg.recompile_limit >= 32
        assert compile_calls.count(("SwiGLUFFN", {"dynamic": True})) == 12
        assert compile_calls.count(("OrreryBlock", {"dynamic": False})) == 4

        # Positive pre-unwrap check: both OrreryBlock and nested routed experts[j] are compiled (_orig_mod present)!
        assert all(hasattr(blk, "_orig_mod") for blk in model.model.trunk)
        assert all(hasattr(blk._orig_mod.ffn.experts[j], "_orig_mod") for blk in model.model.trunk for j in range(3))
        assert any("._orig_mod.ffn.experts.0._orig_mod." in k for k in model.state_dict())

        dyn_utils.counters.clear()
        dyn_records.clear()
        # Run 5 steps with varying token routing distributions; must NOT hit recompile_limit!
        for step in range(5):
            ids = torch.randint(0, cfg.vocab_size, (2, 16), generator=torch.Generator().manual_seed(100 + step))
            out = model(input_ids=ids, labels=ids)
            out.loss.backward()
            model.zero_grad(set_to_none=True)

        unimpl_keys = [k for k in dyn_utils.counters.get("unimplemented", {}) if "recompile" in k.lower()]
        assert not unimpl_keys, f"Dynamo recorded recompile_limit fallback in counters: {unimpl_keys}"
        recompile_logs = [msg for msg in dyn_records if "recompile_limit" in msg]
        assert not recompile_logs, f"Dynamo logged recompile_limit warning: {recompile_logs}"

        # Clean state_dict and save_pretrained must strip nested _orig_mod and unfuse projections cleanly.
        clean_sd = extract_clean_model_state_dict(model)
        assert all("_orig_mod" not in k for k in clean_sd)
        export_dir = tmp_path / f"export_{sac_mode}"
        model.save_pretrained(export_dir, safe_serialization=True)
        reloaded = OrreryForCausalLM.from_pretrained(export_dir, local_files_only=True)
        assert all("_orig_mod" not in k and not k.endswith(".gate_up_proj.weight") for k in reloaded.state_dict())

        # Verify train_lm.unwrap_compiled_blocks unwraps BOTH blocks and nested routed experts[j] completely!
        raw_unwrapped = train_lm.unwrap_compiled_blocks(model)
        assert all(not hasattr(blk, "_orig_mod") for blk in raw_unwrapped.model.trunk)
        assert all(not hasattr(blk.ffn.experts[j], "_orig_mod") for blk in raw_unwrapped.model.trunk for j in range(3))
        assert all("_orig_mod" not in k for k in raw_unwrapped.state_dict())
    finally:
        dyn_logger.removeHandler(handler)
        dyn_cfg.recompile_limit, dyn_cfg.accumulated_recompile_limit = old_limits
        torch._dynamo.reset()


def test_compile_blocks_leaves_single_expert_specialist_branch_unchanged(monkeypatch: pytest.MonkeyPatch) -> None:
    seen_calls: list[dict] = []

    def _fake_compile(mod, **kw):
        seen_calls.append(kw)
        return mod

    monkeypatch.setattr(torch, "compile", _fake_compile)
    cfg = _make_moe_cfg(num_experts=3, top_k=1, num_layers=2)
    model = OrreryForCausalLM(cfg)
    model.freeze_for_expert(1, train_router=False, offload_inactive_experts=True, force_active=True)
    assert train_lm._compile_blocks(model) == 2
    assert seen_calls == [{"dynamic": False}, {"dynamic": False}]
