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
