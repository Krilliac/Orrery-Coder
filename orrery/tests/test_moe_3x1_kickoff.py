"""Regression tests for stream_grow_coder --dtype and convert_to_ocp_fp8_linear CPU-offload skip."""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import pytest
import torch
from safetensors import safe_open

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from orrery.configuration_orrery import OrreryConfig
from orrery.lowprec_training import convert_to_ocp_fp8_linear
from orrery.modeling_orrery import OrreryForCausalLM
from orrery.stream_grow_coder import stream_grow
from orrery.tests.tokenizer_fixture import tiny_tokenizer_dir

TOK_CACHE = tiny_tokenizer_dir()


def _tiny_cfg(*, num_experts: int = 1, num_experts_per_tok: int = 1, attn_value_residual: bool = True) -> OrreryConfig:
    vocab_size = len(json.loads((TOK_CACHE / "tokenizer.json").read_text(encoding="utf-8"))["model"]["vocab"])
    return OrreryConfig(
        vocab_size=vocab_size,
        hidden_size=32,
        intermediate_size=64,
        num_trunk_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        trunk_layer_types=["gqa", "gqa"],
        prelude_layer_types=[],
        coda_layer_types=[],
        num_recursions=1,
        max_recursions=1,
        num_experts=num_experts,
        num_experts_per_tok=num_experts_per_tok,
        use_engram=False,
        attn_value_residual=attn_value_residual,
        logit_softcap=0.0,
        tie_word_embeddings=True,
        max_position_embeddings=64,
    )


def test_stream_grow_dtype_bf16_preserves_fp32_guards(tmp_path: Path):
    src = tmp_path / "dense_fp32"
    dst = tmp_path / "moe3_bf16"
    torch.manual_seed(7)
    model = OrreryForCausalLM(_tiny_cfg(num_experts=1, attn_value_residual=True)).eval()
    model.save_pretrained(src, safe_serialization=True)
    for fname in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"):
        p = TOK_CACHE / fname
        if p.is_file():
            shutil.copy2(p, src / fname)

    stream_grow(src, dst, num_experts=3, top_k=2, enable_engram=False, target_dtype="BF16", shard_bytes=16 * 1024**2)

    idx = json.loads((dst / "model.safetensors.index.json").read_text(encoding="utf-8"))
    wm = idx["weight_map"]
    src_f = safe_open(str(src / "model.safetensors"), framework="pt", device="cpu")
    readers = {sh: safe_open(str(dst / sh), framework="pt", device="cpu") for sh in sorted(set(wm.values()))}
    try:
        for k, sh in wm.items():
            dt = readers[sh].get_slice(k).get_dtype()
            if "value_lam" in k or "norm" in k or k == "model.embed_tokens.weight":
                assert dt == "F32", f"{k} expected F32, got {dt}"
                assert torch.equal(src_f.get_tensor(k), readers[sh].get_tensor(k))
            elif k.endswith(".ffn.router.weight"):
                assert dt == "F32", f"{k} expected F32, got {dt}"
            else:
                assert dt == "BF16", f"{k} expected BF16, got {dt}"
    finally:
        del readers, src_f


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for mixed CPU/GPU offload test")
def test_convert_to_ocp_fp8_linear_skips_cpu_offloaded_inactive_experts():
    model = OrreryForCausalLM(_tiny_cfg(num_experts=3, num_experts_per_tok=2, attn_value_residual=True))
    model.freeze_for_expert(0, train_router=False, offload_inactive_experts=True, force_active=True)
    # Move only non-offloaded modules to CUDA (matching train_lm.place_model_on_device)
    for mod in model.model.trunk:
        saved = {str(j): mod.ffn.experts._modules[str(j)] for j in (1, 2)}
        for j in saved:
            mod.ffn.experts._modules[j] = None
        mod.to("cuda")
        for j, m in saved.items():
            mod.ffn.experts._modules[j] = m
    model.model.embed_tokens.to("cuda")
    model.model.norm.to("cuda")
    model.tie_weights()

    n = convert_to_ocp_fp8_linear(model, recipe="rowwise", min_dim=16, strict=False)
    assert n > 0
    for fqn, mod in model.named_modules():
        if ".experts.1." in fqn or ".experts.2." in fqn:
            assert not getattr(mod, "_is_orrery_ocp_fp8_linear", False), f"CPU expert wrapped: {fqn}"
        if ".experts.0." in fqn and fqn.endswith(("gate_proj", "up_proj", "down_proj")):
            assert getattr(mod, "_is_orrery_ocp_fp8_linear", False), f"GPU expert not wrapped: {fqn}"


def test_aux_loss_free_router_bias_semantics_and_gguf_export(tmp_path: Path):
    """exp_probs_b shifts top-k selection only, weights come from unbiased probs, and GGUF exports real bias."""
    from orrery.export_gguf import export_orrery_to_gguf, gguf_tensor_names
    from orrery.sparse_adapters import configure_sparse_expert_outputs

    cfg = _tiny_cfg(num_experts=3, num_experts_per_tok=2, attn_value_residual=True)
    cfg.use_aux_loss_free_router = True
    cfg.router_aux_loss_coef = 0.0
    cfg.router_bias_update_speed = 0.05
    torch.manual_seed(11)
    model = OrreryForCausalLM(cfg).train()
    info = configure_sparse_expert_outputs(model)
    assert info["routed_blocks"] == 2

    # Force router to prefer experts 0, 1 strongly; bias expert 2 up strongly so selection picks (2, 0/1)
    # while weights remain drawn from unbiased softmax probabilities!
    ffn = model.model.trunk[0].ffn
    with torch.no_grad():
        ffn.router.weight.zero_()
        ffn.exp_probs_b.copy_(torch.tensor([-0.5, -0.4, 2.0], dtype=torch.float32))
    x = torch.randn(1, 4, cfg.hidden_size)
    out, aux = ffn(x)
    assert aux is None
    assert ffn._last_expert_load is not None
    # Expert 2 must have been selected on 100% of tokens (sum over top-2 / 2 = 0.5)
    assert float(ffn._last_expert_load[2]) == pytest.approx(0.5)
    # Verify exact match to unbiased weighting when exp_probs_b shifts selection only
    with torch.no_grad():
        probs = torch.softmax(ffn.router(x.reshape(-1, cfg.hidden_size)).float(), dim=-1)
        idx = torch.topk(probs + ffn.exp_probs_b, 2, dim=-1).indices
        w = torch.gather(probs, -1, idx)
        w = w / w.sum(dim=-1, keepdim=True)
        # All router logits are 0 -> unbiased weights are exactly 0.5 / 0.5
        assert torch.allclose(w, torch.full_like(w, 0.5))

    # Bias update moves overloaded experts down, underloaded up, and stays zero-centered
    before = ffn.exp_probs_b.clone()
    assert model.update_aux_loss_free_router_biases() == 1
    assert torch.allclose(ffn.exp_probs_b.mean(), torch.tensor(0.0), atol=1e-6)
    assert ffn.exp_probs_b[2] < before[2]

    # Schema & export write the real learned F32 exp_probs_b.bias
    assert gguf_tensor_names("model.trunk.0.ffn.exp_probs_b", cfg.to_dict()) == ("blk.0.exp_probs_b.bias",)
    ckpt = tmp_path / "alf_moe3"
    model.save_pretrained(ckpt, safe_serialization=True)
    for fname in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"):
        p = TOK_CACHE / fname
        if p.is_file():
            shutil.copy2(p, ckpt / fname)
    gguf_path = tmp_path / "alf_moe3.gguf"
    export_orrery_to_gguf(ckpt, gguf_path, outtype="bf16")
    # Read tensor bytes back via gguf helper / binary scan
    assert gguf_path.stat().st_size > 0
    raw = gguf_path.read_bytes()
    assert b"blk.0.exp_probs_b.bias" in raw
    expected_val = float(ffn.exp_probs_b[2].item())
    import struct
    assert struct.pack("<f", expected_val) in raw


def test_apply_sr_bf16_weights_keeps_inactive_cpu_experts_bf16():
    from orrery.lowprec_training import apply_sr_bf16_weights

    model = OrreryForCausalLM(_tiny_cfg(num_experts=3, num_experts_per_tok=2, attn_value_residual=True))
    # Simulate selective MoE load where inactive experts 1 & 2 are already BF16 on CPU
    for blk in model.model.trunk:
        for j in (1, 2):
            blk.ffn.experts[j].to(dtype=torch.bfloat16)
    model.freeze_for_expert(0, train_router=False, offload_inactive_experts=True, force_active=True)
    apply_sr_bf16_weights(model, include_embeddings=False)
    for blk in model.model.trunk:
        for j in (1, 2):
            for p in blk.ffn.experts[j].parameters():
                assert p.dtype == torch.bfloat16, f"Inactive expert {j} unexpectedly upcast to {p.dtype}"
        assert blk.ffn.router.weight.dtype == torch.float32
        assert model.model.embed_tokens.weight.dtype == torch.float32
    assert model.model.trunk[1].mixer.value_lam.dtype == torch.float32

