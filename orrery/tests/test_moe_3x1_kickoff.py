"""Regression tests for FlexOlmo 3x1 kickoff: BF16 upcycle, selective loader, aux-loss-free router, and calibration."""
from __future__ import annotations

import hashlib
import json
import math
import shutil
import struct
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from safetensors import safe_open
from safetensors.torch import save_file as st_save_file

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from orrery.configuration_orrery import OrreryConfig
from orrery.export_gguf import export_orrery_to_gguf, gguf_tensor_names
from orrery.lowprec_training import apply_sr_bf16_weights, convert_to_ocp_fp8_linear, verify_fp32_guards
from orrery.modeling_orrery import OrreryForCausalLM
from orrery.sparse_adapters import (
    configure_sparse_expert_outputs,
    load_sparse_parameter_state,
    sparse_parameter_state,
    sparse_parameters_finite,
)
from orrery.sparse_lowrank import configure_sparse_lowrank
from orrery.stream_grow_coder import stream_append_experts, stream_grow
from orrery.tests.tokenizer_fixture import tiny_tokenizer_dir
from orrery.train_lm import _load_moe_branch_preserve_inactive_dtype, main as train_lm_main
from orrery.verify_coder_growth import verify_append_base, verify_append_updates, verify_updates

TOK_CACHE = tiny_tokenizer_dir()


def _copy_tok(dst: Path) -> None:
    for fname in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"):
        p = TOK_CACHE / fname
        if p.is_file():
            shutil.copy2(p, dst / fname)


def _tiny_cfg(
    *,
    num_experts: int = 1,
    num_experts_per_tok: int = 1,
    attn_value_residual: bool = True,
    use_aux_loss_free_router: bool = False,
    router_aux_loss_coef: float = 0.01,
    router_bias_update_speed: float = 0.001,
    use_engram: bool = False,
    tie_word_embeddings: bool = True,
    attn_output_gate: bool | str = False,
    mtp_steps: int = 0,
) -> OrreryConfig:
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
        router_aux_loss_coef=router_aux_loss_coef,
        use_aux_loss_free_router=use_aux_loss_free_router,
        router_bias_update_speed=router_bias_update_speed,
        use_engram=use_engram,
        engram_num_buckets=64,
        engram_dim=16,
        engram_num_heads=2,
        attn_value_residual=attn_value_residual,
        attn_output_gate=attn_output_gate,
        mtp_steps=mtp_steps,
        logit_softcap=0.0,
        tie_word_embeddings=tie_word_embeddings,
        max_position_embeddings=64,
    )


def _make_tiny_shard_dir(dst: Path, *, seed: int = 13, n_train: int = 4096, n_val: int = 512) -> Path:
    dst.mkdir(parents=True, exist_ok=True)
    _copy_tok(dst)
    tok_bytes = (dst / "tokenizer.json").read_bytes()
    tok_sha = hashlib.sha256(tok_bytes).hexdigest()
    vocab = len(json.loads(tok_bytes.decode("utf-8"))["model"]["vocab"])
    rng = np.random.default_rng(seed)
    tr = rng.integers(4, vocab, size=n_train, dtype=np.uint16)
    va = rng.integers(4, vocab, size=n_val, dtype=np.uint16)
    tr_path = dst / "train_0000.bin"
    va_path = dst / "val.bin"
    tr.tofile(tr_path)
    va.tofile(va_path)
    manifest = {
        "complete": True,
        "format_version": 2,
        "dtype": "uint16",
        "vocab_size": vocab,
        "bos_token_id": 1,
        "eos_token_id": 2,
        "tokenizer_json_sha256": tok_sha,
        "doc_ranges": {"tokenizer_skip": [0, 0], "val": [0, 16], "train": [16, 144]},
        "doc_counts": {"val": 16, "train": 128},
        "target_train_tokens": int(n_train),
        "token_counts": {"train": int(n_train), "val": int(n_val)},
        "shards": {
            "train_shards": [
                {
                    "filename": tr_path.name,
                    "doc_range": [16, 144],
                    "num_tokens": int(n_train),
                    "num_bytes": int(tr_path.stat().st_size),
                    "sha256": hashlib.sha256(tr_path.read_bytes()).hexdigest(),
                }
            ],
            "val": {
                "filename": va_path.name,
                "num_tokens": int(n_val),
                "num_bytes": int(va_path.stat().st_size),
                "sha256": hashlib.sha256(va_path.read_bytes()).hexdigest(),
            },
        },
    }
    (dst / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return dst


def test_config_rejects_invalid_router_bias_update_speed():
    for bad in (float("nan"), float("inf"), float("-inf"), -0.001):
        with pytest.raises(ValueError, match="router_bias_update_speed"):
            _tiny_cfg(num_experts=3, num_experts_per_tok=2, use_aux_loss_free_router=True, router_bias_update_speed=bad)
    ok_zero = _tiny_cfg(num_experts=3, num_experts_per_tok=2, use_aux_loss_free_router=True, router_bias_update_speed=0.0)
    assert ok_zero.router_bias_update_speed == 0.0


def test_stream_grow_and_append_bf16_preserve_fp32_guards_and_exp_probs_b(tmp_path: Path):
    src = tmp_path / "dense_fp32"
    dst = tmp_path / "moe3_bf16"
    dst_app = tmp_path / "moe5_bf16"
    torch.manual_seed(7)
    cfg = _tiny_cfg(num_experts=1, attn_value_residual=True, attn_output_gate="elementwise", mtp_steps=1)
    model = OrreryForCausalLM(cfg).eval()
    model.save_pretrained(src, safe_serialization=True)
    _copy_tok(src)

    stream_grow(src, dst, num_experts=3, top_k=2, enable_engram=False, target_dtype="BF16", shard_bytes=16 * 1024**2)

    idx = json.loads((dst / "model.safetensors.index.json").read_text(encoding="utf-8"))
    wm = idx["weight_map"]
    src_f = safe_open(str(src / "model.safetensors"), framework="pt", device="cpu")
    readers = {sh: safe_open(str(dst / sh), framework="pt", device="cpu") for sh in sorted(set(wm.values()))}
    try:
        for k, sh in wm.items():
            dt = readers[sh].get_slice(k).get_dtype()
            if any(
                tok in k
                for tok in (
                    "value_lam",
                    "norm",
                    "embed_tokens",
                    "router",
                    "attn_gate",
                    "mtp_heads",
                    "loop_cond",
                )
            ):
                assert dt == "F32", f"{k} expected F32, got {dt}"
                if k in src_f.keys():
                    assert torch.equal(src_f.get_tensor(k), readers[sh].get_tensor(k))
            else:
                assert dt == "BF16", f"{k} expected BF16, got {dt}"
    finally:
        del readers, src_f

    # Now test stream_append_experts with use_aux_loss_free_router=True + exp_probs_b prefix copy & zero suffix!
    alf_src = tmp_path / "alf_moe3"
    alf_cfg = _tiny_cfg(
        num_experts=3,
        num_experts_per_tok=2,
        use_aux_loss_free_router=True,
        router_aux_loss_coef=0.0,
        router_bias_update_speed=0.05,
    )
    alf_model = OrreryForCausalLM(alf_cfg).eval()
    with torch.no_grad():
        alf_model.model.trunk[0].ffn.exp_probs_b.copy_(torch.tensor([0.1, -0.2, 0.1], dtype=torch.float32))
        alf_model.model.trunk[1].ffn.exp_probs_b.copy_(torch.tensor([-0.3, 0.15, 0.15], dtype=torch.float32))
    alf_model.save_pretrained(alf_src, safe_serialization=True)
    _copy_tok(alf_src)

    stream_append_experts(alf_src, dst_app, num_experts=5, shard_bytes=16 * 1024**2)
    base_res = verify_append_base(alf_src, dst_app)
    assert base_res["passed"], f"verify_append_base failed: {base_res['failures']}"
    reloaded = OrreryForCausalLM.from_pretrained(dst_app, dtype=torch.float32)
    assert reloaded.model.trunk[0].ffn.exp_probs_b.dtype == torch.float32
    assert torch.equal(
        reloaded.model.trunk[0].ffn.exp_probs_b,
        torch.tensor([0.1, -0.2, 0.1, 0.0, 0.0], dtype=torch.float32),
    )


def test_convert_to_ocp_fp8_linear_skips_inactive_experts_cpu_and_cuda():
    # CPU-only check: inactive branch experts must still be skipped!
    cpu_model = OrreryForCausalLM(_tiny_cfg(num_experts=3, num_experts_per_tok=2, attn_value_residual=True))
    cpu_model.freeze_for_expert(0, train_router=False, offload_inactive_experts=True, force_active=True)
    n_cpu = convert_to_ocp_fp8_linear(cpu_model, recipe="rowwise", min_dim=16, strict=False)
    assert n_cpu > 0
    for fqn, mod in cpu_model.named_modules():
        if ".experts.1." in fqn or ".experts.2." in fqn:
            assert not getattr(mod, "_is_orrery_ocp_fp8_linear", False), f"CPU inactive expert wrapped: {fqn}"
        if ".experts.0." in fqn and fqn.endswith(("gate_proj", "up_proj", "down_proj")):
            assert getattr(mod, "_is_orrery_ocp_fp8_linear", False), f"Active expert not wrapped: {fqn}"

    if not torch.cuda.is_available():
        return
    model = OrreryForCausalLM(_tiny_cfg(num_experts=3, num_experts_per_tok=2, attn_value_residual=True))
    model.freeze_for_expert(0, train_router=False, offload_inactive_experts=True, force_active=True)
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
            assert not getattr(mod, "_is_orrery_ocp_fp8_linear", False), f"CUDA CPU-offloaded expert wrapped: {fqn}"
        if ".experts.0." in fqn and fqn.endswith(("gate_proj", "up_proj", "down_proj")):
            assert getattr(mod, "_is_orrery_ocp_fp8_linear", False), f"CUDA GPU expert not wrapped: {fqn}"


def test_aux_loss_free_router_grad_accum_checkpoint_and_skip():
    """Verify multi-microbatch accumulation, no double-count under checkpointing (full/SAC/compile), and skip reset."""
    cfg = _tiny_cfg(
        num_experts=3,
        num_experts_per_tok=2,
        attn_value_residual=True,
        use_aux_loss_free_router=True,
        router_aux_loss_coef=0.0,
        router_bias_update_speed=0.05,
    )
    torch.manual_seed(23)
    model = OrreryForCausalLM(cfg).train()
    ffn = model.model.trunk[0].ffn
    # Force deterministic routing: microbatch 1 -> experts (0, 1); microbatch 2 -> experts (0, 2)
    with torch.no_grad():
        ffn.router.weight.zero_()
        ffn.router.weight[0, 0] = 5.0
        ffn.router.weight[1, 1] = 5.0
        ffn.router.weight[2, 2] = 5.0

    # 1) grad_accum=2: microbatch 1 (6 tokens -> experts 0,1) + microbatch 2 (2 tokens -> experts 0,2)
    # Combined token-weighted frequencies: e0=0.5, e1=3/8=0.375 (>1/3), e2=1/8=0.125 (<1/3)!
    # Notice if microbatch 1 were dropped, e1 would be 0.0 (<1/3) and move UP instead of DOWN!
    x1 = torch.zeros(1, 6, cfg.hidden_size)
    x1[..., 0] = 1.0
    x1[..., 1] = 1.0
    x2 = torch.zeros(1, 2, cfg.hidden_size)
    x2[..., 0] = 1.0
    x2[..., 2] = 1.0
    ffn(x1)
    ffn(x2)
    assert float(ffn._expert_load_tokens.item()) == pytest.approx(8.0)
    assert torch.allclose(ffn._expert_load_sum / ffn._expert_load_tokens, torch.tensor([0.5, 0.375, 0.125]))
    before = ffn.exp_probs_b.clone()
    assert ffn.update_router_bias_() is True
    # Overloaded e0 (0.5) & e1 (0.375) decrease relative to underloaded e2 (0.125)!
    assert float(ffn.exp_probs_b[2] - before[2]) > 0.0
    assert float(ffn.exp_probs_b[1] - before[1]) < 0.0
    assert float(ffn._expert_load_tokens.item()) == 0.0

    # 2) Skipped step clears accumulators cleanly
    ffn(x1)
    assert float(ffn._expert_load_tokens.item()) == pytest.approx(6.0)
    model.reset_aux_loss_free_router_accumulators()
    assert float(ffn._expert_load_tokens.item()) == 0.0
    assert model.update_aux_loss_free_router_biases() == 0

    # 3) Activation checkpointing (full + SAC) must NOT double-count during backward recompute!
    for ckpt_mode in ("full", "sac"):
        m_ckpt = OrreryForCausalLM(cfg).train()
        m_ckpt.activation_checkpointing_enable()
        m_ckpt.model.set_checkpoint_mode(ckpt_mode)
        ids = torch.randint(4, cfg.vocab_size, (2, 16))
        out = m_ckpt(input_ids=ids, labels=ids)
        out.loss.backward()
        for blk in m_ckpt.model.trunk:
            assert float(blk.ffn._expert_load_tokens.item()) == pytest.approx(32.0), (
                f"ckpt_mode={ckpt_mode} double-counted tokens: {blk.ffn._expert_load_tokens.item()}"
            )
            assert torch.allclose(blk.ffn._expert_load_sum.sum(), torch.tensor(32.0), atol=1e-4)

    # 4) torch.compile(aot_eager) + activation checkpointing (whole-model & block) must not double-count!
    m_comp = OrreryForCausalLM(cfg).train()
    m_comp.activation_checkpointing_enable()
    compiled = torch.compile(m_comp, backend="aot_eager")
    ids = torch.randint(4, cfg.vocab_size, (2, 16))
    for _ in range(2):
        compiled(input_ids=ids, labels=ids).loss.backward()
    for blk in m_comp.model.trunk:
        assert float(blk.ffn._expert_load_tokens.item()) == pytest.approx(64.0)


def test_aux_loss_free_router_bias_semantics_and_gguf_export(tmp_path: Path):
    """exp_probs_b shifts top-k selection only, weights come from unbiased probs, and GGUF exports & validates bias."""
    cfg = _tiny_cfg(
        num_experts=3,
        num_experts_per_tok=2,
        attn_value_residual=True,
        use_aux_loss_free_router=True,
        router_aux_loss_coef=0.0,
        router_bias_update_speed=0.05,
    )
    torch.manual_seed(11)
    model = OrreryForCausalLM(cfg).train()
    info = configure_sparse_expert_outputs(model)
    assert info["routed_blocks"] == 2

    ffn = model.model.trunk[0].ffn
    with torch.no_grad():
        ffn.router.weight.zero_()
        ffn.exp_probs_b.copy_(torch.tensor([-0.5, -0.4, 2.0], dtype=torch.float32))
    x = torch.randn(1, 4, cfg.hidden_size)
    out, aux = ffn(x)
    assert aux is not None and float(aux.item()) == 0.0 and not aux.requires_grad
    assert float(ffn._expert_load_tokens.item()) == pytest.approx(4.0)
    assert float((ffn._expert_load_sum / ffn._expert_load_tokens)[2]) == pytest.approx(0.5)

    with torch.no_grad():
        probs = torch.softmax(ffn.router(x.reshape(-1, cfg.hidden_size)).float(), dim=-1)
        idx = torch.topk(probs + ffn.exp_probs_b, 2, dim=-1).indices
        w = torch.gather(probs, -1, idx)
        w = w / w.sum(dim=-1, keepdim=True)
        assert torch.allclose(w, torch.full_like(w, 0.5))

    before = ffn.exp_probs_b.clone()
    assert model.update_aux_loss_free_router_biases() == 1
    assert torch.allclose(ffn.exp_probs_b.mean(), torch.tensor(0.0), atol=1e-6)
    assert ffn.exp_probs_b[2] < before[2]

    # Export writes real F32 exp_probs_b.bias
    assert gguf_tensor_names("model.trunk.0.ffn.exp_probs_b", cfg.to_dict()) == ("blk.0.exp_probs_b.bias",)
    ckpt = tmp_path / "alf_moe3"
    model.save_pretrained(ckpt, safe_serialization=True)
    _copy_tok(ckpt)
    gguf_path = tmp_path / "alf_moe3.gguf"
    export_orrery_to_gguf(ckpt, gguf_path, outtype="bf16")
    raw = gguf_path.read_bytes()
    assert b"blk.0.exp_probs_b.bias" in raw
    assert struct.pack("<f", float(ffn.exp_probs_b[2].item())) in raw

    # Fail-closed checks in export_gguf.py: missing exp_probs_b when use_aux_loss_free_router=True
    missing_dir = tmp_path / "alf_missing"
    shutil.copytree(ckpt, missing_dir)
    sd = {}
    with safe_open(str(missing_dir / "model.safetensors"), framework="pt", device="cpu") as f:
        for k in f.keys():
            if not k.endswith(".ffn.exp_probs_b"):
                sd[k] = f.get_tensor(k)
    st_save_file(sd, str(missing_dir / "model.safetensors"))
    with pytest.raises(ValueError, match="missing required tensor"):
        export_orrery_to_gguf(missing_dir, tmp_path / "missing.gguf", outtype="bf16")

    # Fail-closed check: NaN in exp_probs_b
    nan_dir = tmp_path / "alf_nan"
    shutil.copytree(ckpt, nan_dir)
    sd_nan = {}
    with safe_open(str(nan_dir / "model.safetensors"), framework="pt", device="cpu") as f:
        for k in f.keys():
            t = f.get_tensor(k)
            if k == "model.trunk.0.ffn.exp_probs_b":
                t = torch.tensor([float("nan"), 0.0, 0.0], dtype=torch.float32)
            sd_nan[k] = t
    st_save_file(sd_nan, str(nan_dir / "model.safetensors"))
    with pytest.raises(ValueError, match="must be finite"):
        export_orrery_to_gguf(nan_dir, tmp_path / "nan.gguf", outtype="bf16")


def test_sparse_adapters_roundtrip_and_verify_updates_with_aux_loss_free(tmp_path: Path):
    cfg = _tiny_cfg(
        num_experts=3,
        num_experts_per_tok=2,
        use_aux_loss_free_router=True,
        router_aux_loss_coef=0.0,
        router_bias_update_speed=0.05,
    )
    torch.manual_seed(17)
    base_dir = tmp_path / "base"
    trained_dir = tmp_path / "trained"
    model = OrreryForCausalLM(cfg).train()
    model.save_pretrained(base_dir, safe_serialization=True)
    _copy_tok(base_dir)

    configure_sparse_expert_outputs(model)
    st0 = sparse_parameter_state(model)
    assert "model.trunk.0.ffn.exp_probs_b" in st0
    assert "model.trunk.1.ffn.exp_probs_b" in st0
    assert sparse_parameters_finite(model)

    # Mutate trainable routers, expert down_proj, and exp_probs_b -> roundtrip via sparse_parameter_state
    with torch.no_grad():
        for blk in model.model.trunk:
            blk.ffn.router.weight.add_(0.01)
            blk.ffn.exp_probs_b.copy_(torch.tensor([0.05, -0.05, 0.0], dtype=torch.float32))
            for exp in blk.ffn.experts:
                exp.down_proj.weight.add_(0.01)
    saved = sparse_parameter_state(model)
    with torch.no_grad():
        model.model.trunk[0].ffn.exp_probs_b.zero_()
    load_sparse_parameter_state(model, saved)
    assert torch.allclose(model.model.trunk[0].ffn.exp_probs_b, torch.tensor([0.05, -0.05, 0.0]))

    # Non-finite buffer detection
    with torch.no_grad():
        model.model.trunk[0].ffn.exp_probs_b[0] = float("nan")
    assert not sparse_parameters_finite(model)
    load_sparse_parameter_state(model, saved)
    assert sparse_parameters_finite(model)

    # verify_updates & verify_append_updates accept use_aux_loss_free_router=True + moved exp_probs_b
    model.save_pretrained(trained_dir, safe_serialization=True)
    _copy_tok(trained_dir)
    vu = verify_updates(base_dir, trained_dir)
    assert vu["passed"], f"verify_updates failed: {vu}"
    va = verify_append_updates(base_dir, trained_dir, expert_indices=[0, 1, 2], router_trained=True)
    assert va["passed"], f"verify_append_updates failed: {va}"

    # configure_sparse_lowrank also allows use_aux_loss_free_router=True, router_aux_loss_coef=0.0
    lr_model = OrreryForCausalLM(cfg).train()
    lr_counts = configure_sparse_lowrank(lr_model, rank=8)
    assert lr_counts["routed_blocks"] == 2


def test_apply_sr_bf16_weights_preserves_inactive_f16_f32_and_engram_and_guards_exp_probs_b():
    cfg = _tiny_cfg(
        num_experts=3,
        num_experts_per_tok=2,
        attn_value_residual=True,
        use_aux_loss_free_router=True,
        use_engram=True,
    )
    model = OrreryForCausalLM(cfg)
    # Put expert 1 in F16, expert 2 in F32, Engram table in BF16, and force exp_probs_b to BF16 to verify restoration
    for blk in model.model.trunk:
        blk.ffn.experts[1].to(dtype=torch.float16)
        blk.ffn.experts[2].to(dtype=torch.float32)
        blk.ffn.exp_probs_b.data = blk.ffn.exp_probs_b.data.to(torch.bfloat16)
    model.model.engram.table.weight.data = model.model.engram.table.weight.data.to(torch.bfloat16)
    model.freeze_for_expert(0, train_router=False, offload_inactive_experts=True, force_active=True)

    report = apply_sr_bf16_weights(model, include_embeddings=False)
    assert report["fp32_guards_ok"] is True
    # Inactive experts must stay untouched in F16 / F32 (proving skip_param_ids runs BEFORE loop 1!)
    for blk in model.model.trunk:
        for p in blk.ffn.experts[0].parameters():
            assert p.dtype == torch.bfloat16
        for p in blk.ffn.experts[1].parameters():
            assert p.dtype == torch.float16
        for p in blk.ffn.experts[2].parameters():
            assert p.dtype == torch.float32
        assert blk.ffn.router.weight.dtype == torch.float32
        assert blk.ffn.exp_probs_b.dtype == torch.float32
    assert model.model.engram.table.weight.dtype == torch.bfloat16
    assert model.model.embed_tokens.weight.dtype == torch.float32
    assert model.model.trunk[1].mixer.value_lam.dtype == torch.float32

    # verify_fp32_guards must catch a downcasted exp_probs_b buffer!
    model.model.trunk[0].ffn.exp_probs_b.data = model.model.trunk[0].ffn.exp_probs_b.data.to(torch.bfloat16)
    with pytest.raises(RuntimeError, match="exp_probs_b"):
        verify_fp32_guards(model)


def test_selective_moe_loader_validation_and_engram(tmp_path: Path):
    # 1) Engram BF16 preservation + non-persistent buffers materialized (zero meta buffers left)
    cfg = _tiny_cfg(num_experts=3, num_experts_per_tok=2, use_engram=True, use_aux_loss_free_router=True)
    m = OrreryForCausalLM(cfg).eval()
    ckpt = tmp_path / "engram_bf16"
    # Save with BF16 inactive experts & BF16 Engram table
    with torch.no_grad():
        for blk in m.model.trunk:
            for j in (1, 2):
                blk.ffn.experts[j].to(dtype=torch.bfloat16)
        m.model.engram.table.weight.data = m.model.engram.table.weight.data.to(torch.bfloat16)
    m.save_pretrained(ckpt, safe_serialization=True)
    loaded = _load_moe_branch_preserve_inactive_dtype(ckpt, active_expert_idx=0)
    assert loaded.model.engram.table.weight.dtype == torch.bfloat16
    assert next(loaded.model.trunk[0].ffn.experts[1].parameters()).dtype == torch.bfloat16
    assert next(loaded.model.trunk[0].ffn.experts[0].parameters()).dtype == torch.float32
    assert not any(p.is_meta for p in loaded.parameters())
    assert not any(b.is_meta for b in loaded.buffers())
    # Non-persistent buffers must stay non-persistent
    assert "_expert_load_sum" in loaded.model.trunk[0].ffn._non_persistent_buffers_set
    assert "exp_probs_b" not in loaded.model.trunk[0].ffn._non_persistent_buffers_set

    # 2) Unexpected key rejection
    bad_extra = tmp_path / "bad_extra"
    shutil.copytree(ckpt, bad_extra)
    sd = {}
    with safe_open(str(bad_extra / "model.safetensors"), framework="pt", device="cpu") as f:
        for k in f.keys():
            sd[k] = f.get_tensor(k)
    sd["model.bogus.weight"] = torch.zeros(2, 2)
    st_save_file(sd, str(bad_extra / "model.safetensors"))
    with pytest.raises(ValueError, match="Unexpected checkpoint tensor key"):
        _load_moe_branch_preserve_inactive_dtype(bad_extra, active_expert_idx=0)

    # 3) Shape mismatch rejection
    bad_shape = tmp_path / "bad_shape"
    shutil.copytree(ckpt, bad_shape)
    sd_s = {}
    with safe_open(str(bad_shape / "model.safetensors"), framework="pt", device="cpu") as f:
        for k in f.keys():
            t = f.get_tensor(k)
            if k == "model.trunk.0.ffn.router.weight":
                t = torch.zeros(3, cfg.hidden_size + 1)
            sd_s[k] = t
    st_save_file(sd_s, str(bad_shape / "model.safetensors"))
    with pytest.raises(ValueError, match="Shape mismatch"):
        _load_moe_branch_preserve_inactive_dtype(bad_shape, active_expert_idx=0)

    # 4) Fused checkpoint falls back cleanly via from_pretrained
    fused_dir = tmp_path / "fused_ckpt"
    m_plain = OrreryForCausalLM(_tiny_cfg(num_experts=3, num_experts_per_tok=2)).eval()
    m_plain.fuse_projections()
    m_plain.save_pretrained(fused_dir, safe_serialization=True)
    # Write raw fused state dict directly to simulate legacy fused checkpoint on disk
    from orrery.modeling_orrery import fuse_projection_state_dict
    m_unfused = OrreryForCausalLM(_tiny_cfg(num_experts=3, num_experts_per_tok=2)).eval()
    fused_sd = fuse_projection_state_dict(m_unfused.state_dict(), m_unfused.config)
    fused_sd.pop("lm_head.weight", None)
    st_save_file(fused_sd, str(fused_dir / "model.safetensors"))
    loaded_fused = _load_moe_branch_preserve_inactive_dtype(fused_dir, active_expert_idx=0)
    assert not any(p.is_meta for p in loaded_fused.parameters())


def test_train_lm_end_to_end_resume_train_expert_and_sparse_calibration(tmp_path: Path):
    """End-to-end train_lm.main: --resume --train-expert (with & without --sr-bf16-weights) and --tune sparse-expert-outputs."""
    data_dir = _make_tiny_shard_dir(tmp_path / "shards")
    dense_dir = tmp_path / "dense"
    moe_dir = tmp_path / "moe3_bf16"
    torch.manual_seed(31)
    dense = OrreryForCausalLM(_tiny_cfg(num_experts=1, attn_value_residual=True)).eval()
    dense.save_pretrained(dense_dir, safe_serialization=True)
    _copy_tok(dense_dir)
    stream_grow(dense_dir, moe_dir, num_experts=3, top_k=2, enable_engram=False, target_dtype="BF16", shard_bytes=16 * 1024**2)

    # (a) --resume --train-expert 0 WITH --sr-bf16-weights + --mu-loss-coef + --mu-centering (tests BLOCKING #1 & MINOR #1!)
    out_sr = tmp_path / "run_e0_sr"
    train_lm_main([
        "--resume", str(moe_dir),
        "--data-dir", str(data_dir),
        "--tokenizer-dir", str(data_dir),
        "--out", str(out_sr),
        "--train-expert", "0",
        "--train-expert-force-route",
        "--sr-bf16-weights",
        "--mu-loss-coef", "0.01",
        "--mu-centering",
        "--optimizer", "muon",
        "--muon-lr", "1e-3",
        "--adam-lr", "1e-3",
        "--steps", "2",
        "--batch-size", "2",
        "--seq-len", "32",
        "--grad-accum", "1",
        "--eval-every", "0",
        "--val-tokens", "128",
        "--skip-init-eval",
        "--skip-samples",
        "--device", "cpu",
        "--attn-backend", "math",
        "--save-state-every", "0",
    ])
    def _find_release(root: Path) -> Path:
        hits = [p for p in root.iterdir() if p.is_dir() and (p / "config.json").is_file()]
        assert len(hits) == 1, f"Expected 1 release dir in {root}, found {hits}"
        return hits[0]

    res_sr = verify_append_updates(moe_dir, _find_release(out_sr), expert_indices=[0], router_trained=False)
    assert res_sr["passed"], f"E0 SR-BF16 update check failed: {res_sr}"

    # (b) --resume --train-expert 1 WITHOUT --sr-bf16-weights (loads FP32 cleanly, updates only expert 1)
    moe_fp32_dir = tmp_path / "moe3_fp32"
    stream_grow(dense_dir, moe_fp32_dir, num_experts=3, top_k=2, enable_engram=False, target_dtype="F32", shard_bytes=16 * 1024**2)
    out_fp32 = tmp_path / "run_e1_fp32"
    train_lm_main([
        "--resume", str(moe_fp32_dir),
        "--data-dir", str(data_dir),
        "--tokenizer-dir", str(data_dir),
        "--out", str(out_fp32),
        "--train-expert", "1",
        "--train-expert-force-route",
        "--optimizer", "adamw",
        "--adam-lr", "1e-3",
        "--steps", "2",
        "--batch-size", "2",
        "--seq-len", "32",
        "--grad-accum", "1",
        "--eval-every", "0",
        "--val-tokens", "128",
        "--skip-init-eval",
        "--skip-samples",
        "--device", "cpu",
        "--attn-backend", "math",
        "--save-state-every", "0",
    ])
    res_fp32 = verify_append_updates(moe_fp32_dir, _find_release(out_fp32), expert_indices=[1], router_trained=False)
    assert res_fp32["passed"], f"E1 FP32 update check failed: {res_fp32}"

    # (c) Shard-based joint router calibration: --tune sparse-expert-outputs --use-aux-loss-free-router --grad-accum 2 --grad-checkpoint
    out_cal = tmp_path / "run_calib"
    train_lm_main([
        "--resume", str(moe_dir),
        "--data-dir", str(data_dir),
        "--tokenizer-dir", str(data_dir),
        "--out", str(out_cal),
        "--tune", "sparse-expert-outputs",
        "--use-aux-loss-free-router",
        "--router-bias-update-speed", "0.005",
        "--router-aux-loss-coef", "0.0",
        "--grad-checkpoint",
        "--optimizer", "adamw",
        "--adam-lr", "1e-3",
        "--steps", "3",
        "--batch-size", "2",
        "--seq-len", "32",
        "--grad-accum", "2",
        "--eval-every", "0",
        "--val-tokens", "128",
        "--skip-init-eval",
        "--skip-samples",
        "--device", "cpu",
        "--attn-backend", "math",
        "--save-state-every", "0",
    ])
    cal_model = OrreryForCausalLM.from_pretrained(_find_release(out_cal), dtype=torch.float32)
    assert cal_model.config.use_aux_loss_free_router is True
    assert cal_model.config.router_aux_loss_coef == 0.0
    # Verify exp_probs_b moved on every layer and stays zero-centered & FP32
    for blk in cal_model.model.trunk:
        assert blk.ffn.exp_probs_b.dtype == torch.float32
        assert torch.allclose(blk.ffn.exp_probs_b.mean(), torch.tensor(0.0), atol=1e-6)
        assert float(blk.ffn.exp_probs_b.abs().max().item()) > 0.0
    # Verify frozen weights (core, shared_expert, expert gate_proj/up_proj) stayed identical!
    orig_model = OrreryForCausalLM.from_pretrained(moe_dir, dtype=torch.float32)
    assert torch.equal(orig_model.model.embed_tokens.weight, cal_model.model.embed_tokens.weight)
    assert torch.equal(
        orig_model.model.trunk[0].ffn.experts[0].gate_proj.weight,
        cal_model.model.trunk[0].ffn.experts[0].gate_proj.weight,
    )
    assert not torch.equal(
        orig_model.model.trunk[0].ffn.router.weight,
        cal_model.model.trunk[0].ffn.router.weight,
    )


def test_sparse_lowrank_export_and_verify_with_aux_loss_free_router(tmp_path: Path):
    """End-to-end posttrain_code --tune sparse-low-rank + --use-aux-loss-free-router + verify_lowrank_updates."""
    from orrery.grow_model import grow_orrery
    from orrery.posttrain_code import main as posttrain_main
    from orrery.sparse_lowrank import verify_lowrank_updates
    from orrery.tests.test_posttrain_code import fixture_model

    torch.manual_seed(41)
    dense_dir, _ = fixture_model(tmp_path)
    base_dir = tmp_path / "base_alf"
    grow_orrery(
        dense_dir,
        base_dir,
        num_experts=3,
        num_experts_per_tok=2,
        enable_engram=False,
    )
    alf_model = OrreryForCausalLM.from_pretrained(base_dir, dtype=torch.float32)
    alf_model.enable_aux_loss_free_router(speed=0.005, router_aux_loss_coef=0.0)
    alf_model.save_pretrained(base_dir, safe_serialization=True)

    train_jsonl = tmp_path / "train.jsonl"
    val_jsonl = tmp_path / "val.jsonl"
    rows = [{"prompt": f"p{i}", "response": f"a{i}"} for i in range(12)]
    train_jsonl.write_text("\n".join(json.dumps(r) for r in rows[:8]) + "\n", encoding="utf-8")
    val_jsonl.write_text("\n".join(json.dumps(r) for r in rows[8:]) + "\n", encoding="utf-8")

    out_dir = tmp_path / "out_lowrank_alf"
    posttrain_main([
        "--model", str(base_dir),
        "--train", str(train_jsonl),
        "--validation", str(val_jsonl),
        "--out", str(out_dir),
        "--tune", "sparse-low-rank",
        "--low-rank-rank", "8",
        "--steps", "3",
        "--batch-size", "2",
        "--grad-accum", "1",
        "--max-length", "64",
        "--eval-every", "3",
        "--save-every", "3",
        "--log-every", "3",
        "--lr", "1e-2",
        "--warmup", "1",
        "--device", "cpu",
        "--attn-backend", "math",
    ])
    for role in ("last", "best"):
        report = verify_lowrank_updates(
            base_dir,
            out_dir / role,
            adapter_state=out_dir / "state.pt",
        )
        assert report["passed"], f"verify_lowrank_updates({role}) failed: {report}"
        assert report["adapter_checkpoint"]["fp32_shapes_and_roles_valid"] is True
        assert report["adapter_checkpoint"]["run_gradient_coverage_complete"] is True
        assert report["adapter_checkpoint"]["selected_adapter_fingerprint_matches_export"] is True
        assert report["adapter_merge_comparison"]["passed"] is True
        assert report["changed_roles"]["router_bias"]["verified"] >= 1


def test_posttrain_code_legacy_resume_compat_without_alf_keys(tmp_path: Path):
    """Resuming a pre-ALF state.pt whose run_config omits the 3 new ALF keys succeeds cleanly."""
    from orrery.posttrain_code import main as posttrain_main
    from orrery.tests.test_posttrain_code import fixture_model

    torch.manual_seed(43)
    base_dir, _ = fixture_model(tmp_path)

    train_jsonl = tmp_path / "train.jsonl"
    val_jsonl = tmp_path / "val.jsonl"
    rows = [{"prompt": f"q{i}", "response": f"r{i}"} for i in range(10)]
    train_jsonl.write_text("\n".join(json.dumps(r) for r in rows[:6]) + "\n", encoding="utf-8")
    val_jsonl.write_text("\n".join(json.dumps(r) for r in rows[6:]) + "\n", encoding="utf-8")

    out_dir = tmp_path / "out_legacy_resume"
    common = [
        "--model", str(base_dir),
        "--train", str(train_jsonl),
        "--validation", str(val_jsonl),
        "--out", str(out_dir),
        "--steps", "2",
        "--batch-size", "2",
        "--grad-accum", "1",
        "--max-length", "64",
        "--eval-every", "1",
        "--save-every", "1",
        "--log-every", "1",
        "--lr", "1e-3",
        "--warmup", "1",
        "--device", "cpu",
        "--attn-backend", "math",
    ]
    posttrain_main([*common, "--stop-after-step", "1"])

    # Strip the 3 new ALF keys from saved state.pt to simulate a pre-87d791e legacy checkpoint
    state_path = out_dir / "state.pt"
    saved = torch.load(state_path, map_location="cpu", weights_only=True)
    for k in ("use_aux_loss_free_router", "router_bias_update_speed", "router_aux_loss_coef"):
        saved["run_config"].pop(k, None)
    torch.save(saved, state_path)

    res = posttrain_main([*common, "--resume", str(state_path)])
    assert res["step"] == 2

