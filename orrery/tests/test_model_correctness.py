"""Comprehensive correctness, kernel parity, masking, routing, and export tests for Orrery."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

import orrery.modeling_orrery as modeling
from orrery.configuration_orrery import OrreryConfig
from orrery.modeling_orrery import (
    OrreryCache,
    OrreryForCausalLM,
    EngramConditionalMemory,
    FlexOlmoMoEFFN,
    GatedDeltaNetAttention,
    GroupedQueryAttention,
    RotaryEmbedding,
    unwrap_compiled_model,
)


def make_cfg(**overrides) -> OrreryConfig:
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
        deltanet_chunk_size=16,
        prelude_layer_types=["deltanet"],
        trunk_layer_types=["deltanet", "gqa"],
        coda_layer_types=["gqa"],
        loop_lora_rank=8,
        use_engram=True,
        engram_num_buckets=256,
        engram_dim=32,
        engram_num_heads=4,
        max_position_embeddings=64,
    )
    base.update(overrides)
    return OrreryConfig(**base)


# ---------------------------------------------------------------------------
# 1. RoPE device sync elimination & custom position_ids parity
# ---------------------------------------------------------------------------


def test_rope_zero_sync_and_custom_position_ids(monkeypatch):
    """Contiguous RoPE paths must never call Tensor.item(), while custom position_ids still work."""
    torch.manual_seed(0)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rope = RotaryEmbedding(head_dim=16, max_position_embeddings=32, theta=10000.0)

    # Compare contiguous slice against explicit position_ids
    pos = torch.arange(5, 17, device=dev, dtype=torch.long).unsqueeze(0).expand(2, -1)
    cos_ref, sin_ref = rope(pos, dtype=torch.float32)
    cos_fast, sin_fast = rope(position_ids=None, dtype=torch.float32, past_len=5, seq_len=12, device=dev)
    assert cos_fast.shape == (1, 12, 16)
    assert torch.equal(cos_fast.expand_as(cos_ref), cos_ref)
    assert torch.equal(sin_fast.expand_as(sin_ref), sin_ref)

    # Verify ZERO Tensor.item() calls on contiguous RoPE + full model prefill, decode, and masked forward
    model = OrreryForCausalLM(make_cfg()).to(dev).eval()
    ids = torch.randint(3, 120, (2, 12), device=dev)
    mask = torch.ones(2, 12, device=dev, dtype=torch.long)
    mask[1, 8:] = 0

    item_calls = []
    orig_item = torch.Tensor.item

    def _forbid_item(self):
        item_calls.append(tuple(self.shape))
        raise AssertionError("Unexpected Tensor.item() device sync on contiguous path!")

    monkeypatch.setattr(torch.Tensor, "item", _forbid_item)
    try:
        with torch.no_grad():
            rope(position_ids=None, dtype=torch.float32, past_len=0, seq_len=20, device=dev)
            rope(position_ids=None, dtype=torch.float32, past_len=40, seq_len=1, device=dev)
            out_prefill = model(input_ids=ids[:, :10], use_cache=True)
            out_decode = model(
                input_ids=ids[:, 10:11],
                past_key_values=out_prefill.past_key_values,
                use_cache=True,
            )
            _ = model(input_ids=ids, attention_mask=mask)
    finally:
        monkeypatch.setattr(torch.Tensor, "item", orig_item)

    assert item_calls == []
    assert torch.isfinite(out_decode.logits).all()

    # Custom non-contiguous position_ids (including > default_max_pos) must still work cleanly
    custom_pos = torch.tensor([[0, 1, 2, 0, 1], [10, 20, 75, 76, 3]], device=dev, dtype=torch.long)
    cos_c, sin_c = rope(custom_pos, dtype=torch.float32)
    assert cos_c.shape == (2, 5, 16)
    # Explicit positions without `max_pos` are computed directly (no `.item()` sync, no table growth)
    # and must equal the cached-table lookup bit for bit.
    cos_t, sin_t = rope(custom_pos, dtype=torch.float32, max_pos=76)
    assert rope._cached_len >= 77
    assert torch.equal(cos_c, cos_t) and torch.equal(sin_c, sin_t)
    assert torch.allclose(cos_c[0, 3], cos_c[0, 0], atol=1e-6)
    assert torch.allclose(sin_c[0, 4], sin_c[0, 1], atol=1e-6)


# ---------------------------------------------------------------------------
# 2. Native GQA SDPA & TypeError fallback
# ---------------------------------------------------------------------------


def test_gqa_native_sdpa_parity_and_fallback(monkeypatch):
    """GroupedQueryAttention must use enable_gqa=True without K/V copy and fall back cleanly on TypeError."""
    torch.manual_seed(1)
    cfg = make_cfg(num_attention_heads=6, num_key_value_heads=2, hidden_size=96, head_dim=16)
    gqa = GroupedQueryAttention(cfg).eval()
    rope = RotaryEmbedding(cfg.head_dim, max_position_embeddings=64)

    devices = [torch.device("cpu")]
    if torch.cuda.is_available():
        devices.append(torch.device("cuda"))

    for dev in devices:
        gqa = gqa.to(dev)
        x = torch.randn(2, 10, cfg.hidden_size, device=dev)
        cos, sin = rope(None, dtype=x.dtype, past_len=0, seq_len=10, device=dev)

        # Record SDPA calls to verify enable_gqa=True and unexpanded K/V head count
        recorded = []
        orig_sdpa = F.scaled_dot_product_attention

        def _spy_sdpa(q, k, v, *args, **kwargs):
            recorded.append((q.shape[1], k.shape[1], v.shape[1], kwargs.get("enable_gqa")))
            return orig_sdpa(q, k, v, *args, **kwargs)

        monkeypatch.setattr(F, "scaled_dot_product_attention", _spy_sdpa)
        with torch.no_grad():
            cache_native = OrreryCache()
            y_prefill = gqa(x[:, :7], cos[:, :7], sin[:, :7], cache=cache_native, slot_idx=0, use_cache=True)
            y_chunk = gqa(x[:, 7:9], cos[:, 7:9], sin[:, 7:9], cache=cache_native, slot_idx=0, use_cache=True)
            y_step = gqa(x[:, 9:10], cos[:, 9:10], sin[:, 9:10], cache=cache_native, slot_idx=0, use_cache=True)
            y_native = torch.cat([y_prefill, y_chunk, y_step], dim=1)
        monkeypatch.setattr(F, "scaled_dot_product_attention", orig_sdpa)

        assert len(recorded) == 3
        for qh, kh, vh, eg in recorded:
            assert qh == 6 and kh == 2 and vh == 2 and eg is True

        # Now simulate an older PyTorch raising TypeError on enable_gqa
        def _legacy_sdpa(q, k, v, attn_mask=None, dropout_p=0.0, is_causal=False, scale=None, **kwargs):
            if "enable_gqa" in kwargs:
                raise TypeError("scaled_dot_product_attention() got an unexpected keyword argument 'enable_gqa'")
            return orig_sdpa(q, k, v, attn_mask=attn_mask, dropout_p=dropout_p, is_causal=is_causal, scale=scale)

        monkeypatch.setattr(F, "scaled_dot_product_attention", _legacy_sdpa)
        try:
            with torch.no_grad():
                cache_fb = OrreryCache()
                fb1 = gqa(x[:, :7], cos[:, :7], sin[:, :7], cache=cache_fb, slot_idx=0, use_cache=True)
                fb2 = gqa(x[:, 7:9], cos[:, 7:9], sin[:, 7:9], cache=cache_fb, slot_idx=0, use_cache=True)
                fb3 = gqa(x[:, 9:10], cos[:, 9:10], sin[:, 9:10], cache=cache_fb, slot_idx=0, use_cache=True)
                y_fb = torch.cat([fb1, fb2, fb3], dim=1)
        finally:
            monkeypatch.setattr(F, "scaled_dot_product_attention", orig_sdpa)

        assert torch.allclose(y_native, y_fb, atol=1e-5, rtol=1e-5)


# ---------------------------------------------------------------------------
# 3. Fused single-token DeltaNet decode parity (FLA vs _step_recurrent)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for FLA fused recurrent GDN")
def test_fused_recurrent_deltanet_decode_parity(monkeypatch):
    """Single-token CUDA decode must invoke _FLA_RECURRENT_GDN and match _step_recurrent."""
    assert modeling._FLA_RECURRENT_GDN is not None, "Expected flash-linear-attention installed in CUDA venv"
    torch.manual_seed(2)
    cfg = make_cfg(hidden_size=128, deltanet_heads=4, deltanet_head_dim=32, deltanet_chunk_size=16)
    layer = GatedDeltaNetAttention(cfg).cuda().eval()

    # Spy on _FLA_RECURRENT_GDN to confirm it is called for seq_len == 1
    calls = []
    orig_fn = modeling._FLA_RECURRENT_GDN

    def _spy_rec(*args, **kwargs):
        calls.append((tuple(args[0].shape), kwargs.get("use_qk_l2norm_in_kernel"), kwargs.get("use_beta_sigmoid_in_kernel")))
        return orig_fn(*args, **kwargs)

    monkeypatch.setattr(modeling, "_FLA_RECURRENT_GDN", _spy_rec)
    try:
        for dtype, tol in [(torch.float32, 1e-4), (torch.bfloat16, 1e-2)]:
            prefill = torch.randn(2, 17, cfg.hidden_size, device="cuda", dtype=dtype)
            toks = torch.randn(2, 6, cfg.hidden_size, device="cuda", dtype=dtype)

            c_fla = OrreryCache()
            c_ref = OrreryCache()
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=(dtype == torch.bfloat16)):
                # Prefill identically with force_recurrent=True so starting states are identical
                _ = layer(prefill, cache=c_fla, slot_idx=0, use_cache=True, force_recurrent=True)
                _ = layer(prefill, cache=c_ref, slot_idx=0, use_cache=True, force_recurrent=True)

                for t in range(toks.shape[1]):
                    xt = toks[:, t : t + 1, :]
                    y_fla = layer(xt, cache=c_fla, slot_idx=0, use_cache=True, force_recurrent=False)
                    y_ref = layer(xt, cache=c_ref, slot_idx=0, use_cache=True, force_recurrent=True)
                    diff_y = (y_fla.float() - y_ref.float()).abs().max().item()
                    diff_s = (c_fla.delta_state[0].float() - c_ref.delta_state[0].float()).abs().max().item()
                    assert diff_y < tol, f"{dtype} step {t} output diff {diff_y} >= {tol}"
                    assert diff_s < tol, f"{dtype} step {t} state diff {diff_s} >= {tol}"
    finally:
        monkeypatch.setattr(modeling, "_FLA_RECURRENT_GDN", orig_fn)

    assert len(calls) == 12
    assert all(shape == (2, 1, 4, 32) and l2 and bsig for shape, l2, bsig in calls)

    # Full model prefill (FLA chunk) + single-token decode (FLA recurrent) parity vs parallel forward
    m = OrreryForCausalLM(cfg).cuda().eval()
    ids = torch.randint(3, 120, (2, 23), device="cuda")
    with torch.no_grad():
        full_logits = m(input_ids=ids).logits
        out = m(input_ids=ids[:, :17], use_cache=True)
        cache = out.past_key_values
        pieces = [out.logits]
        for t in range(17, 23):
            out = m(input_ids=ids[:, t : t + 1], past_key_values=cache, use_cache=True)
            cache = out.past_key_values
            pieces.append(out.logits)
        inc_logits = torch.cat(pieces, dim=1)
    # FLA chunkwise uses TF32 tl.dot on CUDA; with long-range heads (alpha~0.9995), max diff is ~1.5e-4
    assert torch.allclose(full_logits, inc_logits, atol=5e-4, rtol=5e-4)


# ---------------------------------------------------------------------------
# 4. Multi-expert top-1 routing fix & pure CE / aux / MTP loss separation
# ---------------------------------------------------------------------------


def test_moe_top1_router_grad_and_loss_separation():
    """Top-1 routing must preserve router task-loss grad, and CausalLM must separate ce/aux/mtp losses."""
    torch.manual_seed(3)
    # 4a. Top-1 router gradient with router_aux_loss_coef=0.0 (pure task loss!)
    cfg_top1 = make_cfg(num_experts=4, num_experts_per_tok=1, router_aux_loss_coef=0.0)
    ffn = FlexOlmoMoEFFN(cfg_top1)
    x = torch.randn(2, 8, cfg_top1.hidden_size, requires_grad=True)
    y, aux = ffn(x)
    assert aux is not None and aux.item() == 0.0
    (y.pow(2).mean()).backward()
    assert ffn.router.weight.grad is not None
    assert ffn.router.weight.grad.abs().sum().item() > 1e-6, (
        "Top-1 MoE router received zero task-loss gradient!"
    )

    # 4b. Top-2 routing still normalizes weights cleanly and trains router
    cfg_top2 = make_cfg(num_experts=4, num_experts_per_tok=2, router_aux_loss_coef=0.0)
    ffn2 = FlexOlmoMoEFFN(cfg_top2)
    x2 = torch.randn(2, 8, cfg_top2.hidden_size, requires_grad=True)
    y2, _ = ffn2(x2)
    (y2.pow(2).mean()).backward()
    assert ffn2.router.weight.grad is not None and ffn2.router.weight.grad.abs().sum().item() > 1e-6

    # 4c. Loss separation on multi-expert + MTP CausalLM
    cfg_full = make_cfg(
        num_experts=4,
        num_experts_per_tok=1,
        router_aux_loss_coef=0.05,
        mtp_steps=1,
        mtp_loss_weight=0.3,
        use_chunked_ce=True,
    )
    model = OrreryForCausalLM(cfg_full)
    ids = torch.randint(3, 120, (2, 16))
    out_train = model(input_ids=ids, labels=ids)
    assert out_train.ce_loss is not None
    assert out_train.aux_loss is not None and out_train.aux_loss.item() > 0.0
    assert out_train.mtp_loss is not None and out_train.mtp_loss.item() > 0.0
    expected_total = out_train.ce_loss + cfg_full.mtp_loss_weight * out_train.mtp_loss + out_train.aux_loss
    assert torch.allclose(out_train.loss, expected_total, atol=1e-5, rtol=1e-5)

    # Verify ce_loss matches exact materialized next-token CE from logits
    out_logits = model(input_ids=ids, labels=ids, return_logits=True)
    exact_ce = F.cross_entropy(
        out_logits.logits[:, :-1, :].float().reshape(-1, cfg_full.vocab_size),
        ids[:, 1:].reshape(-1),
    )
    assert torch.allclose(out_train.ce_loss, exact_ce, atol=1e-5, rtol=1e-5)
    assert torch.allclose(out_logits.ce_loss, exact_ce, atol=1e-5, rtol=1e-5)

    # Verify return_pure_ce=True excludes aux_loss and skips MTP cleanly
    out_pure = model(input_ids=ids, labels=ids, return_pure_ce=True)
    assert out_pure.mtp_loss is None
    assert torch.allclose(out_pure.loss, exact_ce, atol=1e-5, rtol=1e-5)
    assert torch.allclose(out_pure.ce_loss, exact_ce, atol=1e-5, rtol=1e-5)

    # Verify single-expert, no-MTP has aux_loss=None, mtp_loss=None, loss==ce_loss
    m_plain = OrreryForCausalLM(make_cfg(num_experts=1, mtp_steps=0))
    out_plain = m_plain(input_ids=ids, labels=ids)
    assert out_plain.aux_loss is None and out_plain.mtp_loss is None
    assert torch.allclose(out_plain.loss, out_plain.ce_loss, atol=1e-6)


# ---------------------------------------------------------------------------
# 5. Padding attention_mask correctness & OrreryCache.crop() guard
# ---------------------------------------------------------------------------


def test_padding_attention_mask_parity_right_and_left():
    """Right-padded and left-padded batches must match unpadded single-sequence logits on valid tokens."""
    torch.manual_seed(4)
    devices = [torch.device("cpu")]
    if torch.cuda.is_available():
        devices.append(torch.device("cuda"))

    for dev in devices:
        cfg = make_cfg(deltanet_chunk_size=16, use_engram=True)
        model = OrreryForCausalLM(cfg).to(dev).eval()

        seq_a = torch.randint(3, 120, (1, 18), device=dev)
        seq_b = torch.randint(3, 120, (1, 11), device=dev)
        pad_id = 0

        with torch.no_grad():
            ref_a = model(input_ids=seq_a).logits  # [1, 18, V]
            ref_b = model(input_ids=seq_b).logits  # [1, 11, V]

            # 5a. Right-padded batch: seq_b padded on the right to length 18
            b_right = torch.cat([seq_b, torch.full((1, 7), pad_id, device=dev, dtype=torch.long)], dim=1)
            batch_right = torch.cat([seq_a, b_right], dim=0)
            mask_right = torch.tensor(
                [[1] * 18, [1] * 11 + [0] * 7],
                device=dev,
                dtype=torch.long,
            )
            c_right = OrreryCache()
            out_right = model(input_ids=batch_right, attention_mask=mask_right, past_key_values=c_right, use_cache=True).logits
            assert torch.isfinite(out_right).all()
            assert torch.allclose(out_right[0], ref_a[0], atol=1e-4, rtol=1e-4)
            assert torch.allclose(out_right[1, :11], ref_b[0], atol=1e-4, rtol=1e-4)

            # Verify DeltaNet final recurrent state is invariant to trailing right-padding!
            c_unpad_b = OrreryCache()
            _ = model(input_ids=seq_b, past_key_values=c_unpad_b, use_cache=True)
            for slot, st_unpad in c_unpad_b.delta_state.items():
                st_pad = c_right.delta_state[slot][1:2]
                assert torch.allclose(st_pad, st_unpad, atol=1e-4, rtol=1e-4), (
                    f"Right-pad DeltaNet state drifted at slot {slot}: {(st_pad - st_unpad).abs().max().item()}"
                )

            # 5b. Left-padded batch: seq_b padded on the left to length 18 + cached decode step!
            b_left = torch.cat([torch.full((1, 7), pad_id, device=dev, dtype=torch.long), seq_b], dim=1)
            batch_left = torch.cat([seq_a, b_left], dim=0)
            mask_left = torch.tensor(
                [[1] * 18, [0] * 7 + [1] * 11],
                device=dev,
                dtype=torch.long,
            )
            c_left = OrreryCache()
            out_left = model(input_ids=batch_left, attention_mask=mask_left, past_key_values=c_left, use_cache=True).logits
            assert torch.isfinite(out_left).all()
            assert torch.allclose(out_left[0], ref_a[0], atol=1e-4, rtol=1e-4)
            assert torch.allclose(out_left[1, 7:], ref_b[0], atol=1e-4, rtol=1e-4)

            # Next-token cached decode after left-padded prefill must match unpadded decode!
            next_tok_a = torch.randint(3, 120, (1, 1), device=dev)
            next_tok_b = torch.randint(3, 120, (1, 1), device=dev)
            next_batch = torch.cat([next_tok_a, next_tok_b], dim=0)
            next_mask = torch.cat([mask_left, torch.ones(2, 1, device=dev, dtype=torch.long)], dim=1)

            dec_left = model(
                input_ids=next_batch,
                attention_mask=next_mask,
                past_key_values=c_left,
                use_cache=True,
            ).logits
            ref_dec_a = model(input_ids=torch.cat([seq_a, next_tok_a], dim=1)).logits[:, -1:, :]
            ref_dec_b = model(input_ids=torch.cat([seq_b, next_tok_b], dim=1)).logits[:, -1:, :]
            assert torch.allclose(dec_left[0], ref_dec_a[0], atol=1e-4, rtol=1e-4)
            assert torch.allclose(dec_left[1], ref_dec_b[0], atol=1e-4, rtol=1e-4)

        # 5c. Engram zeroing check on padded positions & finite backward pass with mask
        engram = EngramConditionalMemory(cfg).to(dev).eval()
        h_in = torch.randn(2, 18, cfg.hidden_size, device=dev)
        with torch.no_grad():
            h_out = engram(batch_right, h_in, attention_mask=mask_right)
        assert torch.equal(h_out[1, 11:], h_in[1, 11:])

        model.train()
        labels = batch_right.clone()
        labels[mask_right == 0] = -100
        loss = model(input_ids=batch_right, attention_mask=mask_right, labels=labels).loss
        assert torch.isfinite(loss)
        loss.backward()
        for name, p in model.named_parameters():
            if p.grad is not None:
                assert torch.isfinite(p.grad).all(), f"Non-finite grad in {name} with padding mask"


def test_cache_crop_guard():
    """OrreryCache.crop() must raise NotImplementedError when recurrent states exist and cropping shrinks cache."""
    torch.manual_seed(5)
    # Hybrid model (has DeltaNet + Conv1d + Engram recurrent states)
    m_hybrid = OrreryForCausalLM(make_cfg(use_engram=True)).eval()
    ids = torch.randint(3, 120, (1, 10))
    with torch.no_grad():
        cache = m_hybrid(input_ids=ids, use_cache=True).past_key_values
    assert cache.get_seq_length() == 10

    # No-op crop (>= seen tokens) is allowed
    cache.crop(10)
    cache.crop(16)

    # Shrinking crop (positive or negative) must raise NotImplementedError
    with pytest.raises(NotImplementedError, match="recurrent"):
        cache.crop(5)
    with pytest.raises(NotImplementedError, match="recurrent"):
        cache.crop(-2)

    # Pure-GQA model without Engram has NO recurrent state -> crop() must succeed
    cfg_gqa = make_cfg(
        num_prelude_layers=0,
        num_trunk_layers=2,
        num_coda_layers=0,
        num_recursions=1,
        prelude_layer_types=[],
        coda_layer_types=[],
        trunk_layer_types=["gqa", "gqa"],
        use_engram=False,
    )
    m_gqa = OrreryForCausalLM(cfg_gqa).eval()
    with torch.no_grad():
        cache_gqa = m_gqa(input_ids=ids, use_cache=True).past_key_values
    assert not cache_gqa.delta_state and not cache_gqa.conv_state and cache_gqa.engram_conv_state is None
    cache_gqa.crop(6)
    assert cache_gqa.get_seq_length() == 6
    assert cache_gqa.kv_cache[0][0].shape[2] == 6


# ---------------------------------------------------------------------------
# 6. Untied 0-prelude / 0-coda / 1-recursion configs (Hybrid & All-SDPA)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "trunk_types,use_engram",
    [
        (["deltanet", "gqa", "deltanet", "gqa", "deltanet", "gqa"], True),
        (["gqa"] * 6, False),
    ],
)
def test_untied_zero_prelude_coda_configs(trunk_types, use_engram):
    """num_prelude_layers=0, num_coda_layers=0, num_recursions=1 must work cleanly end-to-end."""
    torch.manual_seed(6)
    cfg = make_cfg(
        num_prelude_layers=0,
        num_trunk_layers=6,
        num_coda_layers=0,
        num_recursions=1,
        max_recursions=1,
        prelude_layer_types=[],
        coda_layer_types=[],
        trunk_layer_types=trunk_types,
        use_engram=use_engram,
        use_value_residual=True,  # exercises prelude_anchor when prelude is empty!
    )
    assert cfg.effective_depth() == 6
    assert cfg.num_hidden_layers == 6

    model = OrreryForCausalLM(cfg)
    summary = model.parameter_summary()
    assert summary["effective_depth_layers"] == 6
    assert summary["effective_unrolled_core_params"] == summary["core_vram_params"]

    ids = torch.randint(3, 120, (2, 16))
    out = model(input_ids=ids, labels=ids)
    assert torch.isfinite(out.loss) and torch.isfinite(out.ce_loss)
    out.loss.backward()

    # Incremental cached decode parity & HF .generate()
    model.eval()
    with torch.no_grad():
        full = model(input_ids=ids).logits
        pre = model(input_ids=ids[:, :10], use_cache=True)
        cache = pre.past_key_values
        steps = [pre.logits]
        for t in range(10, 16):
            step = model(input_ids=ids[:, t : t + 1], past_key_values=cache, use_cache=True)
            cache = step.past_key_values
            steps.append(step.logits)
        inc = torch.cat(steps, dim=1)
        assert torch.allclose(full, inc, atol=1e-4, rtol=1e-4)

        gen = model.generate(
            input_ids=ids[:1, :6],
            max_new_tokens=4,
            do_sample=False,
            pad_token_id=0,
            eos_token_id=2,
        )
        assert gen.shape == (1, 10)


# ---------------------------------------------------------------------------
# 7. Compiled export parity test
# ---------------------------------------------------------------------------


def test_compiled_export_parity(tmp_path: Path):
    """Compile model blocks with torch.compile, train 2 steps, unwrap & save_pretrained, reload & assert parity."""
    torch.manual_seed(7)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = make_cfg(
        deltanet_chunk_size=16,
        use_engram=True,
        engram_device="auto",
        logit_softcap=30.0,
        use_value_residual=True,
    )
    model = OrreryForCausalLM(cfg).to(dev)

    # Compile individual blocks just like train_lm.py
    backend = "inductor" if dev.type == "cuda" else "eager"
    for grp in (model.model.prelude, model.model.trunk, model.model.coda):
        for i in range(len(grp)):
            grp[i] = torch.compile(grp[i], backend=backend)

    # Verify compiled submodules actually carry _orig_mod before unwrapping
    assert any("._orig_mod." in k for k in model.state_dict().keys())

    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    for step in range(2):
        x = torch.randint(3, 120, (2, 16), device=dev)
        opt.zero_grad(set_to_none=True)
        loss = model(input_ids=x, labels=x).loss
        assert torch.isfinite(loss)
        loss.backward()
        opt.step()

    model.eval()
    eval_ids = torch.randint(3, 120, (2, 16), device=dev)

    # 7a. Direct save_pretrained on still-compiled model must auto-strip `_orig_mod.` keys!
    direct_dir = tmp_path / "direct_compiled_export"
    model.save_pretrained(direct_dir, safe_serialization=True)
    reloaded_direct = OrreryForCausalLM.from_pretrained(direct_dir).to(dev).eval()
    assert not any("_orig_mod" in k for k in reloaded_direct.state_dict().keys())

    # 7b. Explicit unwrap & save_pretrained -> reload fresh unwrapped model -> assert allclose(atol=1e-5)
    unwrapped = unwrap_compiled_model(model)
    assert unwrapped is model
    assert not any("_orig_mod" in k for k in unwrapped.state_dict().keys())

    with torch.no_grad():
        logits_before = unwrapped(input_ids=eval_ids).logits

    export_dir = tmp_path / "unwrapped_export"
    unwrapped.save_pretrained(export_dir, safe_serialization=True)
    reloaded = OrreryForCausalLM.from_pretrained(export_dir).to(dev).eval()

    with torch.no_grad():
        logits_after = reloaded(input_ids=eval_ids).logits
        logits_direct = reloaded_direct(input_ids=eval_ids).logits

    assert torch.allclose(logits_before, logits_after, atol=1e-5, rtol=1e-5), (
        f"Unwrapped export mismatch: max={(logits_before - logits_after).abs().max().item()}"
    )
    assert torch.allclose(logits_before, logits_direct, atol=1e-5, rtol=1e-5), (
        f"Direct compiled export mismatch: max={(logits_before - logits_direct).abs().max().item()}"
    )


# ---------------------------------------------------------------------------
# 8. Multi-scale Mamba-2 / GDN decay gate parity, init coverage & compiled grad
# ---------------------------------------------------------------------------


def test_deltanet_mamba2_multiscale_decay_parity_and_compiled_grad():
    """Mamba-2 multi-scale decay must span <2 to >1000 tok half-lives, match all paths, and train under torch.compile."""
    torch.manual_seed(8)
    cfg = make_cfg(
        hidden_size=128,
        deltanet_heads=8,
        deltanet_head_dim=16,
        deltanet_chunk_size=16,
        deltanet_decay_mode="mamba2",
    )
    model = OrreryForCausalLM(cfg).eval()
    gdn = model.model.prelude[0].mixer
    assert isinstance(gdn, GatedDeltaNetAttention)
    assert gdn.decay_mode == "mamba2"
    assert gdn.A_log is not None and gdn.dt_bias is not None

    # Verify stratified multi-scale half-lives survive post_init(): shortest < 2 tok, longest > 1000 tok
    with torch.no_grad():
        g0 = -gdn.A_log.float().exp() * F.softplus(gdn.dt_bias.float())
        half_lives = (-0.69314718 / g0).tolist()
    assert min(half_lives) < 2.0, f"Expected fast head (<2 tok), got {half_lives}"
    assert max(half_lives) > 1000.0, f"Expected long-range head (>1000 tok), got {half_lives}"

    # Verify CPU chunkwise vs recurrent exact parity
    x_cpu = torch.randn(2, 23, cfg.hidden_size)
    with torch.no_grad():
        c_ch, c_rc = OrreryCache(), OrreryCache()
        y_ch = gdn(x_cpu, cache=c_ch, slot_idx=0, use_cache=True, force_recurrent=False)
        y_rc = gdn(x_cpu, cache=c_rc, slot_idx=0, use_cache=True, force_recurrent=True)
    assert torch.allclose(y_ch, y_rc, atol=1e-4, rtol=1e-4)
    assert torch.allclose(c_ch.delta_state[0], c_rc.delta_state[0], atol=1e-4, rtol=1e-4)

    if not torch.cuda.is_available():
        return

    # Verify CUDA FLA fused in-kernel gate matches exact recurrent (both chunk & single-token decode)
    gdn_cu = gdn.cuda().eval()
    x_cu = x_cpu.cuda()
    with torch.no_grad():
        c_fla, c_ref = OrreryCache(), OrreryCache()
        y_fla = gdn_cu(x_cu, cache=c_fla, slot_idx=0, use_cache=True, force_recurrent=False)
        y_ref = gdn_cu(x_cu, cache=c_ref, slot_idx=0, use_cache=True, force_recurrent=True)
        # FLA chunkwise uses TF32 tl.dot on CUDA (~1-2e-4 vs exact FP32 recurrence over 23 steps)
        assert torch.allclose(y_fla, y_ref, atol=5e-4, rtol=5e-4)
        assert torch.allclose(c_fla.delta_state[0], c_ref.delta_state[0], atol=5e-4, rtol=5e-4)
        # Single-token fused_recurrent step with use_gate_in_kernel=True (exact FP32 arithmetic)
        xt = torch.randn(2, 1, cfg.hidden_size, device="cuda")
        y_fla1 = gdn_cu(xt, cache=c_fla, slot_idx=0, use_cache=True, force_recurrent=False)
        y_ref1 = gdn_cu(xt, cache=c_ref, slot_idx=0, use_cache=True, force_recurrent=True)
        assert torch.allclose(y_fla1, y_ref1, atol=5e-4, rtol=5e-4)

    # Verify torch.compile + BF16 autocast forward/backward flows finite non-zero grads into A_log & dt_bias
    m_train = OrreryForCausalLM(cfg).cuda().train()
    for i in range(len(m_train.model.trunk)):
        m_train.model.trunk[i] = torch.compile(m_train.model.trunk[i])
    ids = torch.randint(3, 120, (2, 32), device="cuda")
    with torch.autocast("cuda", dtype=torch.bfloat16):
        loss = m_train(input_ids=ids, labels=ids).loss
    assert torch.isfinite(loss)
    loss.backward()
    gdn_t = m_train.model.trunk[0]._orig_mod.mixer
    assert gdn_t.A_log.grad is not None and torch.isfinite(gdn_t.A_log.grad).all() and gdn_t.A_log.grad.abs().sum() > 0
    assert gdn_t.dt_bias.grad is not None and torch.isfinite(gdn_t.dt_bias.grad).all() and gdn_t.dt_bias.grad.abs().sum() > 0
