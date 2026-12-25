"""Tests for streaming MoE/dense depth upcycling, --train-layers warmup, and per-head MHAR ResFormer."""
from __future__ import annotations

import array
import json
import shutil
import typing
from pathlib import Path

import pytest
import torch
from safetensors import safe_open

from orrery.checkpointing import ResumeMismatchError, validate_resume_config
from orrery.configuration_orrery import OrreryConfig
from orrery.export_gguf import (
    _CheckpointTensorStore,
    _read_value_lam,
    check_exportable_config,
    export_orrery_to_gguf,
    read_gguf_header,
    resformer_quantize_tensor_types,
)
from orrery.low_precision import is_fast_engine_eligible
from orrery.modeling_orrery import OrreryForCausalLM, set_attention_backend
from orrery.stream_grow_coder import stream_grow, stream_grow_depth, stream_upgrade_mhar
from orrery.tests.tokenizer_fixture import TINY_VOCAB_SIZE, tiny_tokenizer_dir
from orrery.train_lm import _load_moe_branch_preserve_inactive_dtype, _validate_run_args, build_arg_parser
from orrery.verify_coder_growth import verify_parity


def _make_resformer_ckpt(
    root: Path,
    *,
    num_layers: int = 2,
    num_experts: int = 1,
    top_k: int = 1,
    per_head: bool = False,
    vocab_size: int = TINY_VOCAB_SIZE,
    hidden_size: int = 32,
    intermediate_size: int = 64,
    attn_value_residual: bool = True,
    use_pkm_memory: bool = False,
    seed: int = 101,
) -> Path:
    cfg = OrreryConfig(
        vocab_size=vocab_size,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        shared_expert_intermediate_size=intermediate_size,
        num_prelude_layers=0,
        num_trunk_layers=num_layers,
        num_coda_layers=0,
        trunk_layer_types=["gqa"] * num_layers,
        num_recursions=1,
        max_recursions=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=hidden_size // 4,
        num_experts=num_experts,
        num_experts_per_tok=top_k,
        use_aux_loss_free_router=(num_experts > 1),
        use_loop_cond=False,
        logit_softcap=0.0,
        intra_doc_mask=True,
        attn_value_residual=attn_value_residual,
        attn_value_residual_per_head=per_head,
        use_pkm_memory=use_pkm_memory,
        pkm_dim=16 if use_pkm_memory else 0,
        pkm_subkeys=4 if use_pkm_memory else 0,
        pkm_top_k=2 if use_pkm_memory else 0,
        use_chunked_ce=False,
        max_position_embeddings=64,
    )
    torch.manual_seed(seed)
    model = OrreryForCausalLM(cfg).cpu().float().eval()
    with torch.no_grad():
        if attn_value_residual:
            for i in range(1, num_layers):
                if per_head:
                    model.model.trunk[i].mixer.value_lam.copy_(torch.tensor([-2.5 - 0.1 * i, 0.35 + 0.05 * i]))
                else:
                    model.model.trunk[i].mixer.value_lam.fill_(-2.75 + 0.3 * i)
        if num_experts > 1:
            for block in model.model.trunk:
                block.ffn.exp_probs_b.copy_(torch.linspace(-0.2, 0.2, num_experts))
    ckpt = root / f"ckpt_L{num_layers}_E{num_experts}"
    shutil.copytree(tiny_tokenizer_dir(), ckpt)
    model.save_pretrained(ckpt, safe_serialization=True)
    return ckpt


def _collect_safetensor_dtypes(ckpt: Path) -> dict[str, str]:
    index_path = ckpt / "model.safetensors.index.json"
    if index_path.is_file():
        wm = json.loads(index_path.read_text(encoding="utf-8"))["weight_map"]
        shards = sorted(set(wm.values()))
    else:
        shards = ["model.safetensors"]
    out: dict[str, str] = {}
    for s in shards:
        with safe_open(str(ckpt / s), framework="pt", device="cpu") as f:
            for k in f.keys():
                out[k] = f.get_slice(k).get_dtype()
    return out


def test_type_hints_and_sequence_imports_resolve():
    hints_gguf = typing.get_type_hints(resformer_quantize_tensor_types)
    hints_freeze = typing.get_type_hints(OrreryForCausalLM.freeze_for_trunk_layers)
    assert "value_lambdas" in hints_gguf
    assert "layer_indices" in hints_freeze

    # Non-list Sequence[float] (e.g. array.array) must work without TypeError.
    overrides = resformer_quantize_tensor_types(
        {1: array.array("f", [0.5, -1.8])}, quantize="Q4_K_M"
    )
    assert ("blk.0.attn_v.weight", "f16") in overrides
    assert ("blk.1.attn_v.weight", "q8_0") in overrides


def test_config_rejects_per_head_without_attn_value_residual():
    with pytest.raises(ValueError, match="attn_value_residual_per_head=True requires attn_value_residual=True"):
        OrreryConfig(
            vocab_size=64,
            hidden_size=32,
            intermediate_size=64,
            num_trunk_layers=2,
            trunk_layer_types=["gqa", "gqa"],
            num_attention_heads=4,
            num_key_value_heads=2,
            attn_value_residual=False,
            attn_value_residual_per_head=True,
        )


def test_fast_engine_fails_closed_for_per_head_mhar(tmp_path: Path):
    src_scalar = _make_resformer_ckpt(tmp_path / "scalar", num_layers=2, num_experts=1, per_head=False, seed=7)
    src_mhar = _make_resformer_ckpt(tmp_path / "mhar", num_layers=2, num_experts=1, per_head=True, seed=7)
    m_scalar = OrreryForCausalLM.from_pretrained(src_scalar, local_files_only=True, dtype=torch.float32)
    m_mhar = OrreryForCausalLM.from_pretrained(src_mhar, local_files_only=True, dtype=torch.float32)
    assert is_fast_engine_eligible(m_scalar) is True
    assert is_fast_engine_eligible(m_mhar) is False


def test_stream_grow_depth_dense_resformer_exact_zero_diff(tmp_path: Path):
    torch.set_num_threads(1)
    src = _make_resformer_ckpt(tmp_path / "src_dense", num_layers=2, num_experts=1, seed=11)
    dst = tmp_path / "dst_dense_4L"
    receipt = stream_grow_depth(src, dst, num_layers=4, shard_bytes=16_000, seed=23)

    assert receipt["mode"] == "grow_depth"
    assert receipt["source_layers"] == 2
    assert receipt["target_layers"] == 4
    assert receipt["source_layer_for_target"] == {"0": 0, "2": 1}
    assert receipt["inserted_layer_indices"] == [1, 3]

    parity = verify_parity(src, dst, device="cpu", dtype="float32", atol=0.0, rtol=0.0)
    assert parity["passed"] is True
    assert all(seq["exact_equal"] for seq in parity["sequences"])

    grown = OrreryForCausalLM.from_pretrained(dst, local_files_only=True, dtype=torch.float32)
    assert grown.model.trunk[0].mixer.value_lam is None
    torch.testing.assert_close(grown.model.trunk[2].mixer.value_lam, torch.tensor([-2.45]), atol=0.0, rtol=0.0)
    torch.testing.assert_close(grown.model.trunk[1].mixer.value_lam, torch.tensor([1.0]), atol=0.0, rtol=0.0)
    torch.testing.assert_close(grown.model.trunk[3].mixer.value_lam, torch.tensor([1.0]), atol=0.0, rtol=0.0)

    grown.train()
    set_attention_backend(grown, "math")
    ids = torch.tensor([[3, 7, 11, 15, 2]])
    loss = grown(ids, labels=ids, use_cache=False).loss
    loss.backward()
    for idx in (1, 3):
        assert grown.model.trunk[idx].mixer.o_proj.weight.grad.abs().sum().item() > 0.0
        assert grown.model.trunk[idx].ffn.ffn.down_proj.weight.grad.abs().sum().item() > 0.0


def test_stream_grow_depth_rejects_pkm_memory(tmp_path: Path):
    src_pkm = _make_resformer_ckpt(tmp_path / "pkm", num_layers=3, num_experts=1, use_pkm_memory=True, seed=13)
    with pytest.raises(ValueError, match="PKM"):
        stream_grow_depth(src_pkm, tmp_path / "pkm_5L", num_layers=5)


def test_stream_grow_depth_moe_preserves_mixed_bf16_fp32_and_exact_zero_diff(tmp_path: Path):
    torch.set_num_threads(1)
    # Use vocab_size=2048 so FP32 embed_tokens bytes outweigh BF16 2-D trunk bytes (regression test for dtype selection).
    dense = _make_resformer_ckpt(tmp_path / "dense_src", num_layers=2, num_experts=1, vocab_size=2048, seed=19)
    moe_2l = tmp_path / "moe_2L_bf16"
    stream_grow(
        dense,
        moe_2l,
        num_experts=3,
        top_k=2,
        enable_engram=False,
        target_dtype="BF16",
        shard_bytes=64_000,
        seed=5,
    )
    src_dtypes = _collect_safetensor_dtypes(moe_2l)
    assert src_dtypes["model.trunk.0.mixer.q_proj.weight"] == "BF16"
    assert src_dtypes["model.embed_tokens.weight"] == "F32"
    assert src_dtypes["model.trunk.1.mixer.value_lam"] == "F32"

    # Depth-grow the genuine mixed BF16/FP32 checkpoint directly.
    moe_4l = tmp_path / "moe_4L_bf16"
    receipt = stream_grow_depth(moe_2l, moe_4l, num_layers=4, shard_bytes=64_000, seed=31)
    assert receipt["dtype"] == "BF16"
    assert receipt["inserted_layer_indices"] == [1, 3]
    out_dtypes = _collect_safetensor_dtypes(moe_4l)
    assert out_dtypes["model.trunk.0.mixer.q_proj.weight"] == "BF16"
    assert out_dtypes["model.trunk.1.mixer.q_proj.weight"] == "BF16"
    assert out_dtypes["model.trunk.3.ffn.experts.2.down_proj.weight"] == "BF16"
    assert out_dtypes["model.embed_tokens.weight"] == "F32"
    assert out_dtypes["model.trunk.1.mixer.value_lam"] == "F32"
    assert out_dtypes["model.trunk.2.mixer.value_lam"] == "F32"
    assert out_dtypes["model.trunk.1.ffn.router.weight"] == "F32"

    parity = verify_parity(moe_2l, moe_4l, device="cpu", dtype="float32", atol=0.0, rtol=0.0)
    assert parity["passed"] is True
    assert all(seq["exact_equal"] for seq in parity["sequences"])

    # Selective BF16 loader keeps 2-D weights in BF16 on CPU while keeping FP32 guards strictly FP32.
    loaded = _load_moe_branch_preserve_inactive_dtype(moe_4l, None, preserve_bf16_2d=True)
    assert loaded.model.trunk[0].mixer.q_proj.weight.dtype == torch.bfloat16
    assert loaded.model.trunk[1].mixer.q_proj.weight.dtype == torch.bfloat16
    assert loaded.model.embed_tokens.weight.dtype == torch.float32
    assert loaded.model.trunk[2].mixer.value_lam.dtype == torch.float32
    assert loaded.model.trunk[1].ffn.router.weight.dtype == torch.float32

    # Verify freeze_for_trunk_layers clears prior expert-branch flags, keeps frozen ALF load buffers at 0,
    # updates ONLY inserted layers, and leaves frozen base layers bit-identical.
    grown = OrreryForCausalLM.from_pretrained(moe_4l, local_files_only=True, dtype=torch.float32)
    grown.enable_aux_loss_free_router(speed=0.001, router_aux_loss_coef=0.0)
    grown.freeze_for_expert(0, train_router=False, offload_inactive_experts=True, force_active=True)
    counts = grown.freeze_for_trunk_layers(receipt["inserted_layer_indices"])
    assert counts["layers"] == [1, 3]
    assert all(blk.ffn._active_branch_expert is None for blk in grown.model.trunk)
    assert all(blk.ffn._force_active_branch_weight is None for blk in grown.model.trunk)

    set_attention_backend(grown, "math")
    orig_snap = {
        k: v.detach().clone()
        for k, v in grown.named_parameters()
        if not (k.startswith("model.trunk.1.") or k.startswith("model.trunk.3."))
    }
    opt = torch.optim.AdamW([p for p in grown.parameters() if p.requires_grad], lr=1e-2)
    ids = torch.tensor([[4, 9, 12, 18, 22, 2]])
    grown.train()
    opt.zero_grad()
    loss = grown(ids, labels=ids, use_cache=False).loss
    loss.backward()
    opt.step()

    # Frozen layers (0, 2) must not accumulate stale ALF expert-load buffers while trainable layers (1, 3) do.
    assert float(grown.model.trunk[0].ffn._expert_load_tokens.item()) == 0.0
    assert float(grown.model.trunk[2].ffn._expert_load_tokens.item()) == 0.0
    assert float(grown.model.trunk[1].ffn._expert_load_tokens.item()) > 0.0

    for k, old_t in orig_snap.items():
        cur = dict(grown.named_parameters())[k]
        assert torch.equal(cur.detach(), old_t), f"Frozen parameter changed: {k}"
    assert grown.model.trunk[1].mixer.o_proj.weight.abs().sum().item() > 0.0
    assert grown.model.trunk[3].ffn.shared_expert.down_proj.weight.abs().sum().item() > 0.0


def test_stream_upgrade_mhar_exact_zero_diff_and_per_head_grads(tmp_path: Path):
    torch.set_num_threads(1)
    src = _make_resformer_ckpt(tmp_path / "src_moe", num_layers=3, num_experts=2, top_k=2, seed=41)
    dst = tmp_path / "dst_mhar"
    receipt = stream_upgrade_mhar(src, dst, shard_bytes=32_000, seed=43)
    assert receipt["mode"] == "upgrade_mhar"
    assert receipt["num_kv_heads"] == 2

    parity = verify_parity(src, dst, device="cpu", dtype="float32", atol=0.0, rtol=0.0)
    assert parity["passed"] is True
    assert all(seq["exact_equal"] for seq in parity["sequences"])

    # Depth-growth ON TOP of an MHAR checkpoint preserves exact 0.0 diff!
    dst_deep = tmp_path / "dst_mhar_5L"
    deep_receipt = stream_grow_depth(dst, dst_deep, num_layers=5, shard_bytes=32_000, seed=47)
    assert len(deep_receipt["inserted_layer_indices"]) == 2
    parity_deep = verify_parity(dst, dst_deep, device="cpu", dtype="float32", atol=0.0, rtol=0.0)
    assert parity_deep["passed"] is True
    assert all(seq["exact_equal"] for seq in parity_deep["sequences"])

    mhar = OrreryForCausalLM.from_pretrained(dst, local_files_only=True, dtype=torch.float32)
    set_attention_backend(mhar, "math")
    assert tuple(mhar.model.trunk[1].mixer.value_lam.shape) == (2,)
    ids = torch.tensor([[5, 11, 19, 23, 7]])
    mhar.eval()
    with torch.no_grad():
        y_eq = mhar(ids, use_cache=False).logits
        mhar.model.trunk[1].mixer.value_lam.copy_(torch.tensor([-3.0, 0.9]))
        y_diff = mhar(ids, use_cache=False).logits
    assert (y_eq - y_diff).abs().max().item() > 1e-4

    mhar.train()
    loss = mhar(ids, labels=ids, use_cache=False).loss
    loss.backward()
    g = mhar.model.trunk[1].mixer.value_lam.grad
    assert g is not None and g.shape == (2,)
    assert float((g[0] - g[1]).abs().item()) > 1e-7


def test_verify_parity_rejects_invalid_architecture_pairs(tmp_path: Path):
    no_vr = _make_resformer_ckpt(tmp_path / "no_vr", num_layers=2, attn_value_residual=False, seed=61)
    mhar_2l = _make_resformer_ckpt(tmp_path / "mhar_2l", num_layers=2, per_head=True, seed=62)
    scalar_2l = _make_resformer_ckpt(tmp_path / "scalar_2l", num_layers=2, per_head=False, seed=63)
    narrow_4l = _make_resformer_ckpt(tmp_path / "narrow_4l", num_layers=4, hidden_size=16, seed=64)
    scalar_4l = _make_resformer_ckpt(tmp_path / "scalar_4l", num_layers=4, per_head=False, seed=65)
    narrow_mhar = _make_resformer_ckpt(tmp_path / "narrow_mhar", num_layers=2, hidden_size=16, per_head=True, seed=66)

    for left, right in [
        (no_vr, mhar_2l),       # attn_value_residual False -> True
        (scalar_2l, narrow_4l), # hidden_size shrank alongside depth growth
        (mhar_2l, scalar_4l),   # MHAR downgraded alongside depth growth
        (scalar_2l, narrow_mhar),  # hidden_size shrank alongside MHAR upgrade
    ]:
        with pytest.raises(ValueError, match="Parity requires a valid function-preserving growth pair"):
            verify_parity(left, right, device="cpu", dtype="float32")


def test_export_gguf_mhar_dense_and_moe_guards(tmp_path: Path):
    # Inconsistent raw config (attn_value_residual=False, per_head=True) fails closed.
    with pytest.raises(ValueError, match="attn_value_residual_per_head=True requires attn_value_residual=True"):
        check_exportable_config(
            {"attn_value_residual": False, "attn_value_residual_per_head": True, "trunk_layer_types": ["gqa"]},
            allow_attn_value_residual=True,
            allow_per_head_value_residual=True,
        )

    # Dense MHAR export guard + opt-in + shape mismatch check.
    src_dense = _make_resformer_ckpt(tmp_path / "mhar_dense", num_layers=3, num_experts=1, per_head=True, seed=53)
    gguf_dense = tmp_path / "mhar_dense.gguf"
    with pytest.raises(ValueError, match="attn_value_residual_per_head=True"):
        export_orrery_to_gguf(src_dense, gguf_dense, outtype="f32", write_modelfile=False)

    info_d = export_orrery_to_gguf(
        src_dense, gguf_dense, outtype="f32", allow_per_head_value_residual=True, write_modelfile=False
    )
    assert info_d["tensor_count"] > 0
    hdr_d = read_gguf_header(gguf_dense)
    assert hdr_d["metadata"]["qwen3.attention.value_residual"] is True
    assert hdr_d["metadata"]["qwen3.attention.value_residual_per_head"] is True
    assert hdr_d["tensors"]["blk.1.attn_v_residual.weight"]["dims"] == [2]

    # _read_value_lam rejects mismatched expected_len.
    store = _CheckpointTensorStore(src_dense)
    try:
        with pytest.raises(ValueError, match="must have shape"):
            _read_value_lam(store, "model.trunk.1.mixer.value_lam", expected_len=1)
    finally:
        store.close()

    # MoE MHAR GGUF export emits glm4moe.attention.value_residual_per_head.
    src_moe = _make_resformer_ckpt(tmp_path / "mhar_moe", num_layers=3, num_experts=2, top_k=2, per_head=True, seed=59)
    gguf_moe = tmp_path / "mhar_moe.gguf"
    export_orrery_to_gguf(
        src_moe, gguf_moe, outtype="f32", allow_per_head_value_residual=True, write_modelfile=False
    )
    hdr_m = read_gguf_header(gguf_moe)
    assert hdr_m["metadata"]["glm4moe.attention.value_residual"] is True
    assert hdr_m["metadata"]["glm4moe.attention.value_residual_per_head"] is True
    assert hdr_m["tensors"]["blk.2.attn_v_residual.weight"]["dims"] == [2]

    overrides = resformer_quantize_tensor_types(
        {1: [0.5, 0.6], 2: [0.5, -1.8]}, quantize="Q4_K_M"
    )
    assert ("blk.0.attn_v.weight", "f16") in overrides
    assert ("blk.2.attn_v.weight", "q8_0") in overrides
    assert ("blk.1.attn_v.weight", "q8_0") not in overrides


def test_train_layers_cli_validation_and_resume_config_mismatch():
    parser = build_arg_parser()
    bad_combo = parser.parse_args(["--train-layers", "1,3", "--train-expert", "0"])
    with pytest.raises(ValueError, match="--train-layers cannot be combined with --train-expert"):
        _validate_run_args(bad_combo)

    bad_growth = parser.parse_args(["--train-layers", "growth"])
    with pytest.raises(ValueError, match="--train-layers growth requires --resume"):
        _validate_run_args(bad_growth)

    for bad_spec in ("1,abc", "1,²"):
        bad_idx = parser.parse_args(["--train-layers", bad_spec])
        with pytest.raises(ValueError, match="invalid layer index"):
            _validate_run_args(bad_idx)

    good = parser.parse_args(["--train-layers", "1,3,5"])
    _validate_run_args(good)

    # Resume config mismatch must raise ResumeMismatchError in BOTH directions when train_layers differs.
    with pytest.raises(ResumeMismatchError, match="train_layers"):
        validate_resume_config(
            {"train_expert": None, "train_layers": [1, 3]},
            {"train_expert": None, "train_layers": None},
        )
    with pytest.raises(ResumeMismatchError, match="train_layers"):
        validate_resume_config(
            {"train_expert": None, "train_layers": None},
            {"train_expert": None, "train_layers": [1, 3]},
        )
