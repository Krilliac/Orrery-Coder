"""Regression tests for the 2026-11-28 architecture inspection findings.

Every test here failed on the baseline snapshot unless its docstring says otherwise.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

import orrery.modeling_orrery as modeling
from orrery.configuration_orrery import OrreryConfig
from orrery.grow_model import grow_orrery
from orrery.merge_experts import merge_experts
from orrery.modeling_orrery import (
    FlexOlmoMoEFFN,
    GatedDeltaNetAttention,
    OrreryForCausalLM,
    RotaryEmbedding,
)


def tiny_cfg(**overrides) -> OrreryConfig:
    base = dict(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_prelude_layers=0,
        num_trunk_layers=3,
        num_coda_layers=0,
        num_recursions=1,
        max_recursions=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        deltanet_heads=4,
        deltanet_head_dim=16,
        deltanet_chunk_size=8,
        use_engram=False,
        num_experts=1,
        max_position_embeddings=64,
    )
    base.update(overrides)
    return OrreryConfig(**base)


def hybrid_cfg(**overrides) -> OrreryConfig:
    """Recursive DeltaNet + GQA + Engram config (exercises every cache field)."""
    base = dict(
        num_prelude_layers=1,
        num_trunk_layers=2,
        num_coda_layers=1,
        num_recursions=2,
        max_recursions=4,
        prelude_layer_types=["deltanet"],
        trunk_layer_types=["deltanet", "gqa"],
        coda_layer_types=["gqa"],
        loop_lora_rank=4,
        use_engram=True,
        engram_num_buckets=256,
        engram_dim=32,
        engram_num_heads=4,
    )
    base.update(overrides)
    return tiny_cfg(**base)


def _cache_kw(cache) -> dict:
    return {"cache": cache} if modeling._USE_CACHE_FIELD else {"past_key_values": cache}


# ---------------------------------------------------------------------------
# 1. DeltaNet native chunk solver
# ---------------------------------------------------------------------------


def _correlated_gdn_inputs(bsz=2, heads=2, seq_len=128, dim=32, cos=0.9, beta_bias=3.0, seed=0):
    g = torch.Generator().manual_seed(seed)
    shared = F.normalize(torch.randn(bsz, heads, 1, dim, generator=g), dim=-1)
    noise = F.normalize(torch.randn(bsz, heads, seq_len, dim, generator=g), dim=-1)
    # <k_i, k_j> ~= cos for i != j: shared direction carries `cos` of the squared norm
    k = F.normalize(math.sqrt(cos) * shared + math.sqrt(1.0 - cos) * noise, dim=-1)
    q = F.normalize(torch.randn(bsz, heads, seq_len, dim, generator=g), dim=-1)
    v = torch.randn(bsz, heads, seq_len, dim, generator=g)
    beta = torch.sigmoid(beta_bias + 0.1 * torch.randn(bsz, heads, seq_len, generator=g))
    log_alpha = -0.02 * torch.rand(bsz, heads, seq_len, generator=g)
    return q, k, v, log_alpha, beta


def test_deltanet_native_chunk_solver_stable_with_correlated_keys():
    """Native chunkwise (chunk 64, T=128) must match the step recurrence for cos~0.9 keys and beta~0.95."""
    cfg = tiny_cfg(deltanet_heads=2, deltanet_head_dim=32, deltanet_chunk_size=64)
    layer = GatedDeltaNetAttention(cfg).eval()
    q, k, v, log_alpha, beta = _correlated_gdn_inputs()
    pair_cos = torch.einsum("bhid,bhjd->bhij", k, k)
    off_diag = pair_cos[~torch.eye(k.shape[2], dtype=torch.bool).expand_as(pair_cos)]
    assert 0.85 < off_diag.mean().item() < 0.95
    assert 0.93 < beta.mean().item() < 0.97

    with torch.no_grad():
        o_ref, s_ref = layer._step_recurrent(q, k, v, torch.exp(log_alpha), beta, None)
        o_chk, s_chk = layer._chunkwise_parallel(q, k, v, log_alpha, beta, None)
    assert torch.isfinite(o_chk).all() and torch.isfinite(s_chk).all()
    out_err = (o_chk - o_ref).abs().max().item()
    state_err = (s_chk - s_ref).abs().max().item()
    assert out_err < 1e-3, f"chunkwise output error {out_err}"
    assert state_err < 1e-3, f"chunkwise state error {state_err}"


def test_deltanet_native_chunk_solver_gradients_match_recurrent():
    """Backward through the triangular solve must agree with backward through the recurrence."""
    cfg = tiny_cfg(deltanet_heads=2, deltanet_head_dim=32, deltanet_chunk_size=64)
    layer = GatedDeltaNetAttention(cfg)
    q, k, v, log_alpha, beta = _correlated_gdn_inputs(seq_len=96)
    grads = []
    for fn in ("rec", "chunk"):
        kk = k.clone().requires_grad_(True)
        vv = v.clone().requires_grad_(True)
        if fn == "rec":
            o, _ = layer._step_recurrent(q, kk, vv, torch.exp(log_alpha), beta, None)
        else:
            o, _ = layer._chunkwise_parallel(q, kk, vv, log_alpha, beta, None)
        o.pow(2).mean().backward()
        grads.append((kk.grad, vv.grad))
    for g_rec, g_chk in zip(grads[0], grads[1]):
        assert torch.isfinite(g_chk).all()
        assert (g_rec - g_chk).abs().max().item() < 1e-3 * max(1.0, g_rec.abs().max().item())


# ---------------------------------------------------------------------------
# 2. Engram touched-bucket leak
# ---------------------------------------------------------------------------


def test_engram_frozen_table_records_no_touched_buckets():
    """A frozen CPU table has no sparse optimizer group to drain the list, so nothing may be recorded."""
    torch.manual_seed(0)
    model = OrreryForCausalLM(hybrid_cfg(engram_device="cpu")).train()
    engram = model.model.engram
    engram.table.weight.requires_grad_(False)
    ids = torch.randint(3, 120, (2, 12))
    mask = torch.ones_like(ids)
    for step in range(20):
        model.zero_grad(set_to_none=True)
        kwargs = {"attention_mask": mask} if step % 2 else {}
        model(input_ids=ids, labels=ids, **kwargs).loss.backward()
    assert len(engram._touched_bucket_chunks) == 0
    assert engram.pop_touched_buckets() is None


def test_engram_trainable_table_still_records_touched_buckets():
    """Passes on baseline: the sparse row-only optimizer path must keep its bucket list."""
    torch.manual_seed(0)
    model = OrreryForCausalLM(hybrid_cfg(engram_device="cpu")).train()
    ids = torch.randint(3, 120, (2, 12))
    model(input_ids=ids, labels=ids).loss.backward()
    touched = model.model.engram.pop_touched_buckets()
    assert touched is not None and touched.numel() > 0
    assert len(model.model.engram._touched_bucket_chunks) == 0


# ---------------------------------------------------------------------------
# 3. MoE aux loss accounting
# ---------------------------------------------------------------------------


def _moe_cfg(**overrides) -> OrreryConfig:
    base = dict(num_trunk_layers=4, num_experts=4, num_experts_per_tok=2, router_aux_loss_coef=0.05)
    base.update(overrides)
    return tiny_cfg(**base)


def test_moe_aux_loss_is_mean_over_moe_layers():
    torch.manual_seed(1)
    model = OrreryForCausalLM(_moe_cfg())
    per_layer: list[torch.Tensor] = []
    hooks = [
        m.register_forward_hook(lambda _m, _inp, out: per_layer.append(out[1].detach()))
        for m in model.modules()
        if isinstance(m, FlexOlmoMoEFFN)
    ]
    ids = torch.randint(3, 120, (2, 16))
    out = model(input_ids=ids, labels=ids)
    for h in hooks:
        h.remove()
    assert len(per_layer) == 4
    expected = torch.stack(per_layer).mean()
    assert torch.allclose(out.aux_loss, expected, atol=1e-7, rtol=1e-6), (
        f"aux_loss={out.aux_loss.item()} vs mean over layers={expected.item()} (sum={torch.stack(per_layer).sum().item()})"
    )


def test_moe_aux_loss_not_added_when_router_frozen():
    torch.manual_seed(2)
    model = OrreryForCausalLM(_moe_cfg())
    ids = torch.randint(3, 120, (2, 16))

    out_live = model(input_ids=ids, labels=ids)
    assert out_live.aux_loss is not None and out_live.aux_loss.item() > 0.0
    assert torch.allclose(out_live.loss, out_live.ce_loss + out_live.aux_loss, atol=1e-6)

    model.freeze_for_expert(0, train_router=False, offload_inactive_experts=False)
    out_frozen = model(input_ids=ids, labels=ids)
    assert out_frozen.aux_loss is not None, "aux_loss stays available for logging"
    assert torch.equal(out_frozen.loss, out_frozen.ce_loss), (
        f"frozen-router loss {out_frozen.loss.item()} != ce_loss {out_frozen.ce_loss.item()}"
    )

    model.freeze_for_expert(0, train_router=True, offload_inactive_experts=False)
    out_router = model(input_ids=ids, labels=ids)
    assert torch.allclose(out_router.loss, out_router.ce_loss + out_router.aux_loss, atol=1e-6)


def test_moe_ce_loss_is_pure_cross_entropy():
    """Passes on baseline: `ce_loss` already existed; this pins its name and meaning."""
    torch.manual_seed(3)
    model = OrreryForCausalLM(_moe_cfg(mtp_steps=1))
    ids = torch.randint(3, 120, (2, 16))
    out = model(input_ids=ids, labels=ids, return_logits=True)
    exact = F.cross_entropy(out.logits[:, :-1].float().reshape(-1, 128), ids[:, 1:].reshape(-1))
    assert torch.allclose(out.ce_loss, exact, atol=1e-6)
    assert out.loss.item() > out.ce_loss.item()


def test_moe_aux_statistics_exclude_padded_positions():
    torch.manual_seed(4)
    model = OrreryForCausalLM(_moe_cfg()).eval()
    ids = torch.randint(3, 120, (1, 10))
    padded_a = torch.cat([ids, torch.full((1, 6), 5)], dim=1)
    padded_b = torch.cat([ids, torch.randint(3, 120, (1, 6))], dim=1)
    mask = torch.cat([torch.ones(1, 10, dtype=torch.long), torch.zeros(1, 6, dtype=torch.long)], dim=1)
    with torch.no_grad():
        aux_ref = model(input_ids=ids).aux_loss
        aux_a = model(input_ids=padded_a, attention_mask=mask).aux_loss
        aux_b = model(input_ids=padded_b, attention_mask=mask).aux_loss
    assert torch.allclose(aux_a, aux_b, atol=1e-7), "aux loss depends on the content of padded positions"
    assert torch.allclose(aux_a, aux_ref, atol=1e-6), (
        f"padded aux {aux_a.item()} != unpadded aux {aux_ref.item()}"
    )


# ---------------------------------------------------------------------------
# 4. generate / cache
# ---------------------------------------------------------------------------


def _manual_greedy(model, ids, mask, steps):
    ids = ids.clone()
    mask = None if mask is None else mask.clone()
    with torch.no_grad():
        for _ in range(steps):
            logits = model(input_ids=ids, attention_mask=mask).logits[:, -1, :]
            nxt = logits.argmax(dim=-1, keepdim=True)
            ids = torch.cat([ids, nxt], dim=1)
            if mask is not None:
                mask = torch.cat([mask, mask.new_ones(mask.shape[0], 1)], dim=1)
    return ids


def _gen_model(seed=5):
    torch.manual_seed(seed)
    model = OrreryForCausalLM(hybrid_cfg()).eval()
    # Never stop early: the comparison needs all new tokens from both paths.
    model.generation_config.eos_token_id = None
    return model


def test_generate_greedy_matches_full_recompute_single_prompt():
    """Passes on baseline (plain generate only ever needs the last token); kept as the reference case."""
    model = _gen_model()
    prompt = torch.randint(3, 120, (1, 9))
    expected = _manual_greedy(model, prompt, None, 8)
    with torch.no_grad():
        gen = model.generate(input_ids=prompt, do_sample=False, max_new_tokens=8, pad_token_id=0)
    assert torch.equal(gen, expected)


def test_generate_greedy_matches_full_recompute_left_padded_batch():
    """Passes on baseline; guards the mask/position handling of the cached decode path."""
    model = _gen_model(seed=6)
    ids = torch.randint(3, 120, (2, 11))
    mask = torch.ones_like(ids)
    ids[1, :4] = 0
    mask[1, :4] = 0
    expected = _manual_greedy(model, ids, mask, 8)
    with torch.no_grad():
        gen = model.generate(
            input_ids=ids, attention_mask=mask, do_sample=False, max_new_tokens=8, pad_token_id=0
        )
    assert torch.equal(gen, expected)


def test_generate_with_prefix_cache_consumes_all_new_tokens():
    """A user prefix cache plus three uncached prompt tokens: all three must reach the model."""
    model = _gen_model(seed=7)
    full = torch.randint(3, 120, (1, 9))
    expected = _manual_greedy(model, full, None, 8)
    with torch.no_grad():
        prefix_out = model(input_ids=full[:, :6], use_cache=True)
        cache = prefix_out.past_key_values
        assert cache.get_seq_length() == 6
        gen = model.generate(
            input_ids=full, do_sample=False, max_new_tokens=8, pad_token_id=0, **_cache_kw(cache)
        )
    assert torch.equal(gen, expected)


def test_prepare_inputs_slices_by_cache_length():
    model = _gen_model(seed=8)
    full = torch.randint(3, 120, (2, 9))
    with torch.no_grad():
        cache = model(input_ids=full[:, :6], use_cache=True).past_key_values
    prepared = model.prepare_inputs_for_generation(full, **_cache_kw(cache))
    assert torch.equal(prepared["input_ids"], full[:, 6:])

    # Only the new tokens passed, with the attention mask covering prefix + new tokens
    mask = torch.ones(2, 9, dtype=torch.long)
    prepared = model.prepare_inputs_for_generation(full[:, 6:], attention_mask=mask, **_cache_kw(cache))
    assert torch.equal(prepared["input_ids"], full[:, 6:])

    # Nothing new to feed: fail instead of silently replaying the last token
    with pytest.raises(ValueError, match="no new tokens"):
        model.prepare_inputs_for_generation(full[:, :6], **_cache_kw(cache))


def test_recursion_slot_mismatch_between_prefill_and_decode_raises():
    model = _gen_model(seed=9)
    ids = torch.randint(3, 120, (1, 8))
    with torch.no_grad():
        cache = model(input_ids=ids[:, :7], use_cache=True, num_recursions=3).past_key_values
        with pytest.raises(ValueError, match="num_recursions"):
            model(input_ids=ids[:, 7:], past_key_values=cache, use_cache=True, num_recursions=2)
        # Same recursion count keeps working
        out = model(input_ids=ids[:, 7:], past_key_values=cache, use_cache=True, num_recursions=3)
    assert torch.isfinite(out.logits).all()


def test_inputs_embeds_with_engram_raises():
    model = _gen_model(seed=10)
    ids = torch.randint(3, 120, (1, 8))
    embeds = model.get_input_embeddings()(ids)
    with pytest.raises(ValueError, match="Engram"):
        model(inputs_embeds=embeds)
    # Engram-free models still accept inputs_embeds
    torch.manual_seed(10)
    plain = OrreryForCausalLM(tiny_cfg()).eval()
    with torch.no_grad():
        a = plain(input_ids=ids).logits
        b = plain(inputs_embeds=plain.get_input_embeddings()(ids)).logits
    assert torch.equal(a, b)


# ---------------------------------------------------------------------------
# 5. Residual output projection init
# ---------------------------------------------------------------------------


def _residual_and_other_stds(model):
    res, other = [], []
    for name, p in model.named_parameters():
        if name.endswith("o_proj.weight") or name.endswith("down_proj.weight"):
            res.append(p.detach().float().std().item())
        elif name.endswith(("q_proj.weight", "gate_proj.weight", "up_proj.weight", "qkv_proj.weight")):
            other.append(p.detach().float().std().item())
    return res, other


def test_residual_init_scaled_is_default_and_uniform_is_opt_in():
    wide = dict(
        hidden_size=256,
        intermediate_size=512,
        num_prelude_layers=1,
        num_trunk_layers=6,
        num_coda_layers=1,
        prelude_layer_types=["deltanet"],
        trunk_layer_types=["deltanet", "gqa"] * 3,
        coda_layer_types=["gqa"],
        deltanet_head_dim=64,
        num_experts=3,
        num_experts_per_tok=2,
        mtp_steps=1,
    )
    assert tiny_cfg().residual_init == "scaled"

    torch.manual_seed(11)
    cfg = tiny_cfg(**wide)
    res, other = _residual_and_other_stds(OrreryForCausalLM(cfg))
    target = cfg.initializer_range / math.sqrt(2 * 8)
    assert len(res) >= 8 * 5 and len(other) > 0
    for s in res:
        assert abs(s - target) < 0.1 * target, f"residual projection std {s} vs scaled target {target}"
    for s in other:
        assert abs(s - cfg.initializer_range) < 0.1 * cfg.initializer_range

    torch.manual_seed(11)
    cfg_u = tiny_cfg(residual_init="uniform", **wide)
    res_u, _ = _residual_and_other_stds(OrreryForCausalLM(cfg_u))
    for s in res_u:
        assert abs(s - cfg_u.initializer_range) < 0.1 * cfg_u.initializer_range

    with pytest.raises(ValueError, match="residual_init"):
        tiny_cfg(residual_init="zero")


def test_special_inits_survive_double_post_init():
    """Passes on baseline: the re-apply block must keep working alongside the scaled init."""
    cfg = hybrid_cfg(
        use_prelude_injection=True, use_mor_gating=True, deltanet_decay_mode="logsigmoid"
    )
    model = OrreryForCausalLM(cfg)
    gdn = model.model.prelude[0].mixer
    assert torch.all(gdn.alpha_proj.bias == 2.2) and torch.all(gdn.beta_proj.bias == -1.0)
    assert torch.all(model.model.inject_gate.weight == 0) and torch.all(model.model.inject_gate.bias == -1.0)
    assert torch.all(model.model.mor_router.weight == 0) and torch.all(model.model.mor_router.bias == 1.5)
    assert model.model.engram.gate_bias.item() == -1.5
    assert model.lm_head.weight is model.model.embed_tokens.weight

    gdn2 = OrreryForCausalLM(hybrid_cfg()).model.prelude[0].mixer
    assert gdn2.A_log.min().item() < gdn2.A_log.max().item()
    assert torch.all(gdn2.beta_proj.bias == 0)


def test_saved_config_without_residual_init_still_loads(tmp_path: Path):
    """Old checkpoints have no `residual_init` key; loading them must not change their weights."""
    torch.manual_seed(12)
    model = OrreryForCausalLM(tiny_cfg(residual_init="uniform")).eval()
    model.save_pretrained(tmp_path, safe_serialization=True)
    import json

    cfg_path = tmp_path / "config.json"
    raw = json.loads(cfg_path.read_text(encoding="utf-8"))
    raw.pop("residual_init", None)
    cfg_path.write_text(json.dumps(raw), encoding="utf-8")
    loaded = OrreryForCausalLM.from_pretrained(tmp_path).eval()
    for (n1, p1), (_, p2) in zip(model.named_parameters(), loaded.named_parameters()):
        assert torch.equal(p1, p2), n1


# ---------------------------------------------------------------------------
# 6. grow_model fail-closed
# ---------------------------------------------------------------------------


def _save(cfg: OrreryConfig, path: Path, seed=13) -> OrreryForCausalLM:
    torch.manual_seed(seed)
    model = OrreryForCausalLM(cfg).eval()
    model.save_pretrained(path, safe_serialization=True)
    return model


def test_grow_accounts_for_every_destination_tensor(tmp_path: Path):
    src = _save(tiny_cfg(), tmp_path / "src")
    info = grow_orrery(
        tmp_path / "src",
        tmp_path / "dst",
        num_experts=3,
        num_experts_per_tok=2,
        enable_engram=True,
        engram_num_buckets=256,
        engram_dim=32,
        engram_num_heads=4,
    )
    dst = OrreryForCausalLM.from_pretrained(tmp_path / "dst").eval()
    acct = info["accounting"]
    names = set(dst.state_dict().keys())
    classified = set()
    for bucket in ("copied", "upcycled", "zero_init", "fresh_init"):
        assert not (classified & set(acct[bucket])), f"{bucket} overlaps another class"
        classified |= set(acct[bucket])
    assert classified == names

    expected_zero = {f"model.trunk.{i}.ffn.experts.{e}.down_proj.weight" for i in range(3) for e in range(3)}
    expected_zero |= {"model.engram.val_proj.weight", "model.engram.short_conv.conv.bias"}
    assert set(acct["zero_init"]) == expected_zero
    assert set(info["zero_init_tensors"]) == expected_zero
    sd = dst.state_dict()
    for name in expected_zero:
        assert torch.count_nonzero(sd[name]).item() == 0, name
    assert all(".ffn.router." in n or n.startswith("model.engram.") for n in acct["fresh_init"])

    x = torch.randint(3, 120, (2, 12))
    with torch.no_grad():
        assert torch.equal(src(input_ids=x).logits, dst(input_ids=x).logits)


def test_grow_refuses_unaccounted_expert_growth(tmp_path: Path):
    _save(tiny_cfg(num_experts=2, num_experts_per_tok=1), tmp_path / "src")
    with pytest.raises(ValueError, match="not accounted"):
        grow_orrery(tmp_path / "src", tmp_path / "dst", num_experts=4)
    assert not (tmp_path / "dst" / "config.json").exists()


def test_grow_refuses_engram_dim_change_and_non_multiple_buckets(tmp_path: Path):
    eng = dict(use_engram=True, engram_num_buckets=256, engram_dim=32, engram_num_heads=4)
    _save(tiny_cfg(**eng), tmp_path / "src")
    with pytest.raises(ValueError, match="engram_dim"):
        grow_orrery(tmp_path / "src", tmp_path / "d1", engram_dim=64)
    with pytest.raises(ValueError, match="integer multiple"):
        grow_orrery(tmp_path / "src", tmp_path / "d2", engram_num_buckets=384)
    with pytest.raises(ValueError, match="integer multiple"):
        grow_orrery(tmp_path / "src", tmp_path / "d3", engram_num_buckets=128)
    for d in ("d1", "d2", "d3"):
        assert not (tmp_path / d / "config.json").exists()


def test_grow_recursion_adapters_are_lossless_at_old_depth(tmp_path: Path):
    """Growing max_recursions keeps the old loops, starts new loops neutral, and is accounted as upcycled."""
    cfg = hybrid_cfg(num_recursions=2, max_recursions=2)
    src = _save(cfg, tmp_path / "src")
    with torch.no_grad():
        for p in (src.model.loop_cond.gamma, src.model.loop_cond.beta, src.model.loop_cond.lora_b):
            p.normal_(std=0.05)
    src.save_pretrained(tmp_path / "src", safe_serialization=True)
    info = grow_orrery(tmp_path / "src", tmp_path / "dst", num_recursions=4)
    dst = OrreryForCausalLM.from_pretrained(tmp_path / "dst").eval()
    assert dst.config.max_recursions == 4
    assert "model.loop_cond.gamma" in info["accounting"]["upcycled"]
    x = torch.randint(3, 120, (2, 12))
    with torch.no_grad():
        assert torch.equal(src(input_ids=x, num_recursions=2).logits, dst(input_ids=x, num_recursions=2).logits)
    assert torch.count_nonzero(dst.model.loop_cond.gamma[2:]).item() == 0
    assert torch.count_nonzero(dst.model.loop_cond.lora_b[2:]).item() == 0


# ---------------------------------------------------------------------------
# 7. merge_experts shared-core check
# ---------------------------------------------------------------------------


def test_merge_refuses_branches_with_a_different_core(tmp_path: Path):
    base = _save(tiny_cfg(num_experts=2, num_experts_per_tok=1), tmp_path / "base")
    good = OrreryForCausalLM.from_pretrained(tmp_path / "base")
    with torch.no_grad():
        good.model.trunk[0].ffn.experts[0].down_proj.weight.add_(0.5)
    good.save_pretrained(tmp_path / "good", safe_serialization=True)

    bad = OrreryForCausalLM.from_pretrained(tmp_path / "base")
    with torch.no_grad():
        bad.model.trunk[0].ffn.experts[1].down_proj.weight.sub_(0.5)
        bad.model.trunk[1].mixer.q_proj.weight.add_(1e-3)
    bad.save_pretrained(tmp_path / "bad", safe_serialization=True)

    with pytest.raises(ValueError, match="model.trunk.1.mixer.q_proj.weight"):
        merge_experts(tmp_path / "base", [(0, tmp_path / "good"), (1, tmp_path / "bad")], tmp_path / "out")
    assert not (tmp_path / "out" / "model.safetensors").exists()

    info = merge_experts(tmp_path / "base", [(0, tmp_path / "good")], tmp_path / "ok")
    merged = OrreryForCausalLM.from_pretrained(tmp_path / "ok")
    assert info["merged_experts"] == 1
    assert torch.equal(
        merged.model.trunk[0].ffn.experts[0].down_proj.weight,
        good.model.trunk[0].ffn.experts[0].down_proj.weight,
    )
    assert torch.equal(merged.model.trunk[1].mixer.q_proj.weight, base.model.trunk[1].mixer.q_proj.weight)


# ---------------------------------------------------------------------------
# 8. Active parameters per token
# ---------------------------------------------------------------------------


def test_parameter_summary_reports_active_params_per_token():
    cfg = tiny_cfg(
        num_experts=5,
        num_experts_per_tok=2,
        use_engram=True,
        engram_num_buckets=512,
        engram_dim=32,
        engram_num_heads=4,
    )
    model = OrreryForCausalLM(cfg)
    summary = model.parameter_summary()
    expert = sum(p.numel() for p in model.model.trunk[0].ffn.experts[0].parameters())
    table = model.model.engram.table.weight.numel()
    expected = summary["total_params"] - 3 * (5 - 2) * expert - table + 4 * 8
    assert summary["active_params_per_token"] == expected

    dense = OrreryForCausalLM(tiny_cfg()).parameter_summary()
    assert dense["active_params_per_token"] == dense["total_params"]


# ---------------------------------------------------------------------------
# 9. Fused loss path on CUDA
# ---------------------------------------------------------------------------


def test_fused_cuda_loss_matches_materialised_ce(monkeypatch):
    """Passes on baseline: first comparison of the real GPU training loss against exact CE."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available: the FLA fused loss path only runs on CUDA")
    if modeling._FLA_FLCE is None:
        pytest.skip("flash-linear-attention not installed: no fused loss path to compare")

    calls = []
    real_flce = modeling._FLA_FLCE

    def _spy_ctor(*args, **kwargs):
        fn = real_flce(*args, **kwargs)
        calls.append(kwargs.get("logit_softcapping"))
        return fn

    monkeypatch.setattr(modeling, "_FLA_FLCE", _spy_ctor)
    monkeypatch.setattr(modeling, "_FLCE_CACHE", {})

    torch.manual_seed(14)
    cfg = tiny_cfg(use_chunked_ce=True, logit_softcap=30.0, hidden_size=128, intermediate_size=256)
    model = OrreryForCausalLM(cfg).cuda()
    with torch.no_grad():
        # Push logits into the range where the tanh softcap is strongly non-linear
        model.model.embed_tokens.weight.mul_(60.0)
    ids = torch.randint(3, 120, (4, 65), device="cuda")
    labels = ids.clone()
    labels[0, :9] = -100
    labels[3, 40:] = -100

    out_fused = model(input_ids=ids, labels=labels)
    assert calls == [30.0], "fused FLA loss path was not taken"
    assert out_fused.logits is None

    out_exact = model(input_ids=ids, labels=labels, return_logits=True)
    with torch.no_grad():
        raw = model.lm_head(model.model(input_ids=ids).last_hidden_state)
    assert raw.abs().max().item() > 30.0, "softcap is not exercised by this input"
    exact = F.cross_entropy(
        out_exact.logits[:, :-1].float().reshape(-1, cfg.vocab_size), labels[:, 1:].reshape(-1), ignore_index=-100
    )
    assert torch.allclose(out_exact.ce_loss, exact, atol=1e-6)
    diff = (out_fused.ce_loss.float() - exact).abs().item()
    assert diff < 1e-3, f"fused loss {out_fused.ce_loss.item()} vs exact CE {exact.item()} (diff {diff})"

    out_fused.loss.backward()
    g_fused = model.model.embed_tokens.weight.grad.clone()
    model.zero_grad(set_to_none=True)
    out_exact.loss.backward()
    g_exact = model.model.embed_tokens.weight.grad
    assert (g_fused - g_exact).abs().max().item() < 1e-3 * max(1.0, g_exact.abs().max().item())


def test_fused_cuda_loss_all_ignored_batch_is_finite_zero():
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available: the FLA fused loss path only runs on CUDA")
    if modeling._FLA_FLCE is None:
        pytest.skip("flash-linear-attention not installed: no fused loss path to compare")
    torch.manual_seed(15)
    model = OrreryForCausalLM(tiny_cfg(use_chunked_ce=True, logit_softcap=30.0)).cuda()
    ids = torch.randint(3, 120, (4, 33), device="cuda")
    out = model(input_ids=ids, labels=torch.full_like(ids, -100))
    assert torch.isfinite(out.ce_loss) and out.ce_loss.item() == 0.0
    out.loss.backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)


# ---------------------------------------------------------------------------
# 10. RoPE explicit position_ids without a device sync
# ---------------------------------------------------------------------------


def test_rope_explicit_position_ids_need_no_item_sync(monkeypatch):
    rope = RotaryEmbedding(head_dim=16, max_position_embeddings=32, theta=10000.0)
    pos = torch.tensor([[0, 1, 2, 0, 1], [10, 20, 75, 76, 3]], dtype=torch.long)
    cos_cached, sin_cached = rope(pos, dtype=torch.float32, max_pos=76)

    fresh = RotaryEmbedding(head_dim=16, max_position_embeddings=32, theta=10000.0)

    def _forbid_item(self):
        raise AssertionError("Tensor.item() device sync on explicit position_ids")

    monkeypatch.setattr(torch.Tensor, "item", _forbid_item)
    cos, sin = fresh(pos, dtype=torch.float32)
    monkeypatch.undo()
    assert torch.equal(cos, cos_cached) and torch.equal(sin, sin_cached)
    assert fresh._cos_cache is None, "explicit position_ids must not mutate the RoPE cache"
