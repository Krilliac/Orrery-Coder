"""Unit tests for Orrery GGUF v3 export, GGUF-native presets, and lazy safetensors expert merging."""
from __future__ import annotations

import shutil
import struct
from pathlib import Path

import numpy as np
import pytest
import torch
from safetensors.torch import save_file

from orrery.configuration_orrery import OrreryConfig
from orrery.export_gguf import (
    GGML_TYPE_BF16,
    GGML_TYPE_F16,
    GGML_TYPE_F32,
    GGUF_MAGIC,
    GGUF_VERSION,
    LLAMA_EXPERT_GATING_SOFTMAX,
    LLAMA_FTYPE_ALL_F32,
    LLAMA_FTYPE_MOSTLY_BF16,
    LLAMA_FTYPE_MOSTLY_F16,
    check_exportable_config,
    export_orrery_to_gguf,
    read_gguf_header,
)
from orrery.export_hf_qwen3 import export_orrery_to_hf_qwen3
from orrery.grow_model import grow_orrery
from orrery.merge_experts import merge_experts
from orrery.modeling_orrery import OrreryForCausalLM
from orrery.train_lm import PRESETS
from orrery.tests.tokenizer_fixture import tiny_tokenizer_dir

ROOT = Path(__file__).resolve().parent.parent.parent
TOK_CACHE = tiny_tokenizer_dir()


def _copy_tokenizer(dst: Path, tok_dir: Path | None = None) -> None:
    for fname in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"):
        src = (tok_dir or TOK_CACHE) / fname
        if src.is_file():
            shutil.copy2(src, dst / fname)


def _save_small_model(dst: Path, tok_dir: Path | None = None, **cfg_overrides) -> OrreryForCausalLM:
    tok_json = (tok_dir or TOK_CACHE) / "tokenizer.json"
    assert tok_json.is_file(), f"Missing tokenizer cache at {tok_json}"
    import json

    vocab_size = len(json.loads(tok_json.read_text(encoding="utf-8"))["model"]["vocab"])
    defaults = dict(
        vocab_size=vocab_size,
        hidden_size=128,
        intermediate_size=256,
        num_prelude_layers=0,
        num_trunk_layers=2,
        num_coda_layers=0,
        num_recursions=1,
        max_recursions=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        trunk_layer_types=["gqa", "gqa"],
        use_loop_cond=False,
        use_engram=False,
        num_experts=1,
        logit_softcap=0.0,
        max_position_embeddings=512,
        tie_word_embeddings=True,
    )
    defaults.update(cfg_overrides)
    torch.manual_seed(42)
    cfg = OrreryConfig(**defaults)
    model = OrreryForCausalLM(cfg)
    dst.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(dst, safe_serialization=True)
    _copy_tokenizer(dst, tok_dir)
    return model


def _read_f32_tensor(gguf_path: Path, header: dict, name: str) -> np.ndarray:
    tinfo = header["tensors"][name]
    assert tinfo["type"] == GGML_TYPE_F32
    dims = tinfo["dims"]
    numel = 1
    for d in dims:
        numel *= d
    with gguf_path.open("rb") as f:
        f.seek(header["data_offset"] + tinfo["offset"])
        raw = f.read(numel * 4)
    # GGML dims are reversed relative to C-contiguous PyTorch shape
    pt_shape = tuple(reversed(dims))
    return np.frombuffer(raw, dtype="<f4").reshape(pt_shape)


@pytest.mark.parametrize(
    "outtype,expected_weight_type,expected_ftype",
    [
        ("f32", GGML_TYPE_F32, LLAMA_FTYPE_ALL_F32),
        ("f16", GGML_TYPE_F16, LLAMA_FTYPE_MOSTLY_F16),
        ("bf16", GGML_TYPE_BF16, LLAMA_FTYPE_MOSTLY_BF16),
    ],
)
def test_dense_gguf_export_qwen3(tmp_path: Path, outtype: str, expected_weight_type: int, expected_ftype: int):
    ckpt_dir = tmp_path / "dense_ckpt"
    model = _save_small_model(ckpt_dir)
    gguf_path = tmp_path / f"dense_{outtype}.gguf"

    info = export_orrery_to_gguf(ckpt_dir, gguf_path, outtype=outtype)
    assert info["architecture"] == "qwen3"
    assert info["tied_output"] is True
    assert info["loop_cond_folded"] is False

    hdr = read_gguf_header(gguf_path)
    assert hdr["version"] == GGUF_VERSION
    meta = hdr["metadata"]
    assert meta["general.architecture"] == "qwen3"
    assert meta["general.file_type"] == expected_ftype
    assert meta["qwen3.block_count"] == 2
    assert meta["qwen3.embedding_length"] == 128
    assert meta["qwen3.feed_forward_length"] == 256
    assert meta["qwen3.attention.head_count"] == 4
    assert meta["qwen3.attention.head_count_kv"] == 2
    assert meta["qwen3.attention.key_length"] == 32
    assert meta["qwen3.attention.value_length"] == 32
    assert "qwen3.attention.value_residual" not in meta
    assert meta["tokenizer.ggml.model"] == "gpt2"
    assert meta["tokenizer.ggml.pre"] == "gpt-2"
    assert len(meta["tokenizer.ggml.tokens"]) == model.config.vocab_size
    assert len(meta["tokenizer.ggml.token_type"]) == model.config.vocab_size
    assert len(meta["tokenizer.ggml.merges"]) > 0
    assert "tokenizer.chat_template" in meta

    tensors = hdr["tensors"]
    assert "output.weight" not in tensors  # tied embeddings omitted for zero-overhead duplication
    assert not any(name.endswith(".attn_v_residual.weight") for name in tensors)
    assert tensors["token_embd.weight"]["dims"] == [128, model.config.vocab_size]
    assert tensors["token_embd.weight"]["type"] == expected_weight_type
    assert tensors["output_norm.weight"]["type"] == GGML_TYPE_F32
    assert tensors["blk.0.attn_q_norm.weight"]["type"] == GGML_TYPE_F32
    assert tensors["blk.0.attn_q.weight"]["dims"] == [128, 128]
    assert tensors["blk.0.attn_k.weight"]["dims"] == [128, 64]
    assert tensors["blk.0.ffn_gate.weight"]["dims"] == [128, 256]
    assert tensors["blk.0.ffn_down.weight"]["dims"] == [256, 128]

    if outtype == "f32":
        emb_gguf = _read_f32_tensor(gguf_path, hdr, "token_embd.weight")
        np.testing.assert_allclose(emb_gguf, model.model.embed_tokens.weight.detach().numpy(), rtol=0, atol=0)
        q_gguf = _read_f32_tensor(gguf_path, hdr, "blk.1.attn_q.weight")
        np.testing.assert_allclose(q_gguf, model.model.trunk[1].mixer.q_proj.weight.detach().numpy(), rtol=0, atol=0)


def test_single_layer_value_residual_gguf_exports_plain_qwen3(tmp_path: Path, capsys):
    ckpt_dir = tmp_path / "single_layer"
    _save_small_model(
        ckpt_dir,
        attn_value_residual=True,
        num_trunk_layers=1,
        trunk_layer_types=["gqa"],
    )
    gguf_path = tmp_path / "single_layer.gguf"
    export_orrery_to_gguf(ckpt_dir, gguf_path, outtype="f32")

    header = read_gguf_header(gguf_path)
    assert header["metadata"]["general.architecture"] == "qwen3"
    assert header["metadata"]["qwen3.block_count"] == 1
    assert "qwen3.attention.value_residual" not in header["metadata"]
    assert not any(name.endswith(".attn_v_residual.weight") for name in header["tensors"])
    assert "Value residuals have no effect with one GQA layer. Exporting plain Qwen3." in capsys.readouterr().err


@pytest.mark.parametrize("outtype,weight_type", [("f32", GGML_TYPE_F32), ("f16", GGML_TYPE_F16)])
def test_value_residual_gguf_exports_direct_f32_scalars(tmp_path: Path, outtype: str, weight_type: int):
    ckpt_dir = tmp_path / "value_residual"
    model = _save_small_model(
        ckpt_dir,
        attn_value_residual=True,
        num_prelude_layers=2,
        num_coda_layers=1,
    )
    expected = [
        ("model.prelude.1.mixer.value_lam", "blk.1.attn_v_residual.weight", 0.31415927),
        ("model.trunk.0.mixer.value_lam", "blk.2.attn_v_residual.weight", -0.27182818),
        ("model.trunk.1.mixer.value_lam", "blk.3.attn_v_residual.weight", 1.2345679),
        ("model.coda.0.mixer.value_lam", "blk.4.attn_v_residual.weight", 0.125),
    ]
    with torch.no_grad():
        for key, _, value in expected:
            model.get_parameter(key).fill_(value)
    model.save_pretrained(ckpt_dir, safe_serialization=True)

    gguf_path = tmp_path / "value_residual.gguf"
    export_orrery_to_gguf(ckpt_dir, gguf_path, outtype=outtype)
    header = read_gguf_header(gguf_path)
    assert header["metadata"]["general.architecture"] == "qwen3"
    assert header["metadata"]["qwen3.attention.value_residual"] is True
    assert header["tensors"]["blk.0.attn_v.weight"]["type"] == weight_type
    assert {name for name in header["tensors"] if name.endswith(".attn_v_residual.weight")} == {
        name for _, name, _ in expected
    }
    for _, name, value in expected:
        assert header["tensors"][name]["dims"] == [1]
        assert _read_f32_tensor(gguf_path, header, name).tobytes() == struct.pack("<f", value)


@pytest.mark.parametrize(
    "enabled,malformed,match",
    [
        (True, "missing", r"missing .*model\.trunk\.1\.mixer\.value_lam"),
        (True, "first_layer", r"unexpected .*model\.trunk\.0\.mixer\.value_lam"),
        (True, "wrong_name", r"unexpected .*model\.trunk\.1\.mixer\.value_lam\.weight"),
        (True, "wrong_shape", r"value_lam.*shape \(1,\)"),
        (True, "nan", r"value_lam.*finite"),
        (True, "inf", r"value_lam.*finite"),
        (False, "flag_off", r"unexpected .*model\.trunk\.1\.mixer\.value_lam"),
    ],
)
def test_value_residual_gguf_rejects_malformed_lambdas(tmp_path: Path, enabled: bool, malformed: str, match: str):
    ckpt_dir = tmp_path / "broken_value_residual"
    model = _save_small_model(ckpt_dir, attn_value_residual=enabled)
    tensors = {key: tensor for key, tensor in model.state_dict().items() if key != "lm_head.weight"}
    key = "model.trunk.1.mixer.value_lam"
    if malformed == "missing":
        del tensors[key]
    elif malformed == "first_layer":
        tensors["model.trunk.0.mixer.value_lam"] = torch.tensor([0.5])
    elif malformed == "wrong_name":
        tensors[f"{key}.weight"] = tensors.pop(key)
    elif malformed == "wrong_shape":
        tensors[key] = torch.tensor([[0.5]])
    else:
        tensors[key] = torch.tensor([0.5 if malformed == "flag_off" else float(malformed)])
    save_file(tensors, str(ckpt_dir / "model.safetensors"))

    gguf_path = tmp_path / "broken.gguf"
    with pytest.raises(ValueError, match=match):
        export_orrery_to_gguf(ckpt_dir, gguf_path)
    assert not gguf_path.exists()
    assert not gguf_path.with_suffix(".gguf.tmp").exists()


@pytest.mark.parametrize(
    "overrides,match",
    [
        (dict(num_recursions=2), "num_recursions"),
        (dict(trunk_layer_types=["gqa", "deltanet"]), "all-GQA"),
    ],
)
def test_value_residual_gguf_config_requires_all_gqa_single_recursion(overrides: dict, match: str):
    cfg = dict(attn_value_residual=True, trunk_layer_types=["gqa", "gqa"])
    cfg.update(overrides)
    with pytest.raises(ValueError, match=match):
        check_exportable_config(cfg, allow_attn_value_residual=True)


def test_moe_value_residual_gguf_export_glm4moe(tmp_path: Path):
    """FlexOlmo MoE with attn_value_residual=True exports glm4moe.attention.value_residual + attn_v_residual tensors."""
    ckpt_dir = tmp_path / "moe_vr"
    model = _save_small_model(ckpt_dir, num_experts=3, num_experts_per_tok=2, attn_value_residual=True)
    with torch.no_grad():
        model.model.trunk[1].mixer.value_lam.fill_(-1.75)
    model.save_pretrained(ckpt_dir, safe_serialization=True)
    _copy_tokenizer(ckpt_dir)

    gguf_path = tmp_path / "moe_vr_f32.gguf"
    info = export_orrery_to_gguf(ckpt_dir, gguf_path, outtype="f32")
    assert info["architecture"] == "glm4moe"
    assert info["num_experts"] == 3

    hdr = read_gguf_header(gguf_path)
    meta = hdr["metadata"]
    assert meta["general.architecture"] == "glm4moe"
    assert meta["glm4moe.attention.value_residual"] is True
    assert "qwen3.attention.value_residual" not in meta
    lam = _read_f32_tensor(gguf_path, hdr, "blk.1.attn_v_residual.weight")
    np.testing.assert_allclose(lam, np.array([-1.75], dtype=np.float32), atol=1e-6)

    # Verify ResFormer quantization protection also applies to glm4moe value_lambdas
    from orrery.export_gguf import resformer_quantize_tensor_types

    overrides = resformer_quantize_tensor_types({1: -1.75}, quantize="Q4_K_M")
    assert ("blk.0.attn_v.weight", "f16") in overrides
    assert ("blk.1.attn_v.weight", "q8_0") in overrides


def test_value_residual_stock_hf_export_is_refused(tmp_path: Path):
    ckpt_dir = tmp_path / "value_residual"
    _save_small_model(ckpt_dir, attn_value_residual=True)
    out_dir = tmp_path / "stock_qwen3"
    with pytest.raises(ValueError, match="attn_value_residual"):
        export_orrery_to_hf_qwen3(ckpt_dir, out_dir, role="base")
    assert not out_dir.exists()


def test_moe_gguf_export_glm4moe_exact_tensor_layout(tmp_path: Path):
    ckpt_dir = tmp_path / "moe_ckpt"
    model = _save_small_model(ckpt_dir, num_experts=4, num_experts_per_tok=2)
    gguf_path = tmp_path / "moe_f32.gguf"

    info = export_orrery_to_gguf(ckpt_dir, gguf_path, outtype="f32")
    assert info["architecture"] == "glm4moe"
    assert info["num_experts"] == 4
    assert info["num_experts_per_tok"] == 2

    hdr = read_gguf_header(gguf_path)
    meta = hdr["metadata"]
    assert meta["general.architecture"] == "glm4moe"
    assert meta["glm4moe.expert_count"] == 4
    assert meta["glm4moe.expert_used_count"] == 2
    assert meta["glm4moe.expert_shared_count"] == 1
    assert meta["glm4moe.expert_feed_forward_length"] == 256
    assert meta["glm4moe.leading_dense_block_count"] == 0
    assert meta["glm4moe.expert_weights_norm"] is True
    assert meta["glm4moe.expert_weights_scale"] == pytest.approx(1.0)
    assert meta["glm4moe.expert_gating_func"] == LLAMA_EXPERT_GATING_SOFTMAX

    tensors = hdr["tensors"]
    assert "blk.0.post_attention_norm.weight" in tensors
    assert "blk.0.ffn_norm.weight" not in tensors
    assert tensors["blk.0.ffn_gate_inp.weight"]["dims"] == [128, 4]
    assert tensors["blk.0.ffn_gate_inp.weight"]["type"] == GGML_TYPE_F32
    assert tensors["blk.0.exp_probs_b.bias"]["dims"] == [4]
    assert tensors["blk.0.ffn_gate_exps.weight"]["dims"] == [128, 256, 4]
    assert tensors["blk.0.ffn_up_exps.weight"]["dims"] == [128, 256, 4]
    assert tensors["blk.0.ffn_down_exps.weight"]["dims"] == [256, 128, 4]
    assert tensors["blk.0.ffn_gate_shexp.weight"]["dims"] == [128, 256]
    assert tensors["blk.0.ffn_down_shexp.weight"]["dims"] == [256, 128]

    # Verify exact stacked expert data parity for every expert slice
    gate_exps = _read_f32_tensor(gguf_path, hdr, "blk.0.ffn_gate_exps.weight")
    assert gate_exps.shape == (4, 256, 128)
    for e in range(4):
        expected = model.model.trunk[0].ffn.experts[e].gate_proj.weight.detach().numpy()
        np.testing.assert_allclose(gate_exps[e], expected, rtol=0, atol=0)
    exp_bias = _read_f32_tensor(gguf_path, hdr, "blk.0.exp_probs_b.bias")
    np.testing.assert_array_equal(exp_bias, np.zeros(4, dtype=np.float32))


@pytest.mark.parametrize("shared_multiple", [1, 2])
def test_moe_8x2_gguf_export_metadata(tmp_path: Path, monkeypatch, shared_multiple: int):
    ckpt_dir = tmp_path / "moe_8x2"
    _save_small_model(
        ckpt_dir,
        vocab_size=128,
        hidden_size=32,
        intermediate_size=64,
        num_trunk_layers=1,
        trunk_layer_types=["gqa"],
        num_experts=8,
        num_experts_per_tok=2,
        shared_expert_intermediate_size=64 * shared_multiple,
    )
    from importlib import import_module

    monkeypatch.setattr(
        import_module("orrery.export_gguf"), "_load_tokenizer_payload",
        lambda *args, **kwargs: dict(
            pre="gpt-2", tokens=[f"token_{i}" for i in range(128)],
            token_types=[1] * 128, merges=[], bos_token_id=1, eos_token_id=2,
            unk_token_id=3, pad_token_id=0, eot_token_id=None,
            fim_token_ids={}, add_bos_token=False, add_eos_token=False,
            chat_template="", role="base",
        ),
    )
    out_path = tmp_path / "moe_8x2.gguf"
    info = export_orrery_to_gguf(ckpt_dir, out_path, outtype="f32")
    meta = read_gguf_header(out_path)["metadata"]
    assert info["architecture"] == "glm4moe"
    assert meta["glm4moe.expert_count"] == 8
    assert meta["glm4moe.expert_used_count"] == 2
    assert meta["glm4moe.expert_weights_norm"] is True
    assert meta["glm4moe.expert_gating_func"] == 1
    assert meta["glm4moe.expert_shared_count"] == shared_multiple
    assert meta["glm4moe.expert_feed_forward_length"] == 64


@pytest.mark.parametrize("active", [0, 9, True, 2.5, "2", None])
def test_moe_8x2_gguf_rejects_malformed_active_count(tmp_path: Path, active):
    import json

    ckpt_dir = tmp_path / "malformed_active"
    ckpt_dir.mkdir()
    config = dict(
        model_type="orrery", document_start={}, vocab_size=128,
        hidden_size=32, intermediate_size=64,
        num_attention_heads=4, num_key_value_heads=2,
        num_prelude_layers=0, num_trunk_layers=1, num_coda_layers=0,
        trunk_layer_types=["gqa"], num_experts=8, num_experts_per_tok=active,
    )
    (ckpt_dir / "config.json").write_text(json.dumps(config), encoding="utf-8")
    out_path = tmp_path / "rejected.gguf"
    with pytest.raises(ValueError, match="num_experts_per_tok"):
        export_orrery_to_gguf(ckpt_dir, out_path, outtype="f32")
    assert not out_path.exists()


def test_moe_8x2_gguf_rejects_nonmultiple_shared_width(tmp_path: Path):
    import json

    ckpt_dir = tmp_path / "nonmultiple_shared"
    ckpt_dir.mkdir()
    config = dict(
        model_type="orrery", document_start={}, vocab_size=128,
        hidden_size=32, intermediate_size=64,
        num_attention_heads=4, num_key_value_heads=2,
        num_prelude_layers=0, num_trunk_layers=1, num_coda_layers=0,
        trunk_layer_types=["gqa"], num_experts=8, num_experts_per_tok=2,
        shared_expert_intermediate_size=65,
    )
    (ckpt_dir / "config.json").write_text(json.dumps(config), encoding="utf-8")
    out_path = tmp_path / "rejected.gguf"
    with pytest.raises(ValueError, match="multiple"):
        export_orrery_to_gguf(ckpt_dir, out_path, outtype="f32")
    assert not out_path.exists()


def test_loop_cond_exact_fold_unties_output_weight(tmp_path: Path):
    ckpt_dir = tmp_path / "loop_cond_ckpt"
    model = _save_small_model(ckpt_dir, use_loop_cond=True, max_recursions=2)
    with torch.no_grad():
        model.model.loop_cond.gamma[0].fill_(0.25)
        model.model.loop_cond.beta[0].fill_(-0.5)
    model.save_pretrained(ckpt_dir, safe_serialization=True)

    gguf_path = tmp_path / "folded.gguf"
    info = export_orrery_to_gguf(ckpt_dir, gguf_path, outtype="f32")
    assert info["loop_cond_folded"] is True
    assert info["tied_output"] is False

    hdr = read_gguf_header(gguf_path)
    assert "output.weight" in hdr["tensors"]
    emb_folded = _read_f32_tensor(gguf_path, hdr, "token_embd.weight")
    out_w = _read_f32_tensor(gguf_path, hdr, "output.weight")
    orig = model.model.embed_tokens.weight.detach().numpy()
    np.testing.assert_allclose(out_w, orig, rtol=0, atol=0)
    np.testing.assert_allclose(emb_folded, orig * 1.25 - 0.5, rtol=1e-6, atol=1e-6)


def test_export_gguf_fail_closed_guards(tmp_path: Path):
    # 1. Softcap refused unless explicitly allowed
    sc_dir = tmp_path / "softcap"
    _save_small_model(sc_dir, logit_softcap=30.0)
    with pytest.raises(ValueError, match="logit_softcap"):
        export_orrery_to_gguf(sc_dir, tmp_path / "sc.gguf")
    ok = export_orrery_to_gguf(sc_dir, tmp_path / "sc_ok.gguf", allow_softcap_drop=True)
    assert ok["softcap_dropped"] is True

    # 2. Engram refused
    eng_dir = tmp_path / "engram"
    _save_small_model(eng_dir, use_engram=True, engram_num_buckets=128, engram_dim=64, engram_num_heads=4)
    with pytest.raises(ValueError, match="use_engram=True"):
        export_orrery_to_gguf(eng_dir, tmp_path / "eng.gguf")

    # 3. Recursive depth refused
    rec_dir = tmp_path / "rec"
    _save_small_model(rec_dir, num_recursions=2, max_recursions=2, use_loop_cond=True)
    with pytest.raises(ValueError, match="num_recursions"):
        export_orrery_to_gguf(rec_dir, tmp_path / "rec.gguf")

    # 4. DeltaNet refused
    dn_dir = tmp_path / "deltanet"
    _save_small_model(dn_dir, trunk_layer_types=["deltanet", "gqa"], deltanet_heads=4, deltanet_head_dim=32)
    with pytest.raises(ValueError, match="deltanet"):
        export_orrery_to_gguf(dn_dir, tmp_path / "dn.gguf")


def test_gguf_native_presets_meta_shapes():
    for name in ("tiny-gguf", "1b-gguf-core", "1b-gguf", "3b-gguf-core", "3b-gguf"):
        p = PRESETS[name]
        assert p["logit_softcap"] == 0.0
        assert p["use_engram"] is False
        assert p["use_loop_cond"] is False
        assert p["max_recursions"] == 1
        cfg = OrreryConfig(**p)
        with torch.device("meta"):
            m = OrreryForCausalLM(cfg)
        assert m.model.loop_cond is None
        assert m.model.engram is None


def test_lazy_merge_experts_exact_parity_and_reload(tmp_path: Path):
    base_dir = tmp_path / "base"
    core = _save_small_model(base_dir)
    moe_base = tmp_path / "moe_base"
    grow_orrery(base_dir, moe_base, num_experts=3, num_experts_per_tok=2)

    # Create two mutated branch checkpoints for expert 0 and expert 2
    b0_dir = tmp_path / "branch0"
    m0 = OrreryForCausalLM.from_pretrained(moe_base)
    with torch.no_grad():
        for blk in m0.model.trunk:
            blk.ffn.experts[0].down_proj.weight.fill_(0.125)
    m0.save_pretrained(b0_dir, safe_serialization=True)

    b2_dir = tmp_path / "branch2"
    m2 = OrreryForCausalLM.from_pretrained(moe_base)
    with torch.no_grad():
        for blk in m2.model.trunk:
            blk.ffn.experts[2].down_proj.weight.fill_(-0.25)
    m2.save_pretrained(b2_dir, safe_serialization=True)

    merged_dir = tmp_path / "merged"
    res = merge_experts(moe_base, [(0, b0_dir), (2, b2_dir)], merged_dir)
    assert res["merged_experts"] == 2
    assert res["replaced_tensors"] == 2 * 2 * 3  # 2 layers * 2 experts * (gate, up, down)

    reloaded = OrreryForCausalLM.from_pretrained(merged_dir)
    for blk in reloaded.model.trunk:
        assert torch.allclose(blk.ffn.experts[0].down_proj.weight, torch.full_like(blk.ffn.experts[0].down_proj.weight, 0.125))
        assert torch.allclose(blk.ffn.experts[1].down_proj.weight, torch.zeros_like(blk.ffn.experts[1].down_proj.weight))
        assert torch.allclose(blk.ffn.experts[2].down_proj.weight, torch.full_like(blk.ffn.experts[2].down_proj.weight, -0.25))
    # Verify merged checkpoint also exports cleanly to glm4moe GGUF!
    gguf_path = tmp_path / "merged.gguf"
    g_info = export_orrery_to_gguf(merged_dir, gguf_path, outtype="bf16")
    assert g_info["architecture"] == "glm4moe"
    assert g_info["num_experts"] == 3


def test_export_gguf_refuses_untied_checkpoint_missing_lm_head(tmp_path: Path):
    ckpt_dir = tmp_path / "untied_broken"
    model = _save_small_model(ckpt_dir, tie_word_embeddings=False)
    sd = {k: v for k, v in model.state_dict().items() if k != "lm_head.weight"}
    save_file(sd, str(ckpt_dir / "model.safetensors"))
    with pytest.raises(ValueError, match="lm_head.weight"):
        export_orrery_to_gguf(ckpt_dir, tmp_path / "broken.gguf", outtype="f32")


def test_loop_cond_fold_from_bf16_to_f32_avoids_double_rounding(tmp_path: Path):
    ckpt_dir = tmp_path / "bf16_loop_cond"
    model = _save_small_model(ckpt_dir, use_loop_cond=True, max_recursions=2)
    with torch.no_grad():
        model.model.loop_cond.gamma[0].fill_(0.123456)
        model.model.loop_cond.beta[0].fill_(-0.076543)
    model = model.bfloat16()
    model.save_pretrained(ckpt_dir, safe_serialization=True)

    gguf_path = tmp_path / "folded_f32.gguf"
    export_orrery_to_gguf(ckpt_dir, gguf_path, outtype="f32")
    hdr = read_gguf_header(gguf_path)
    emb_gguf = _read_f32_tensor(gguf_path, hdr, "token_embd.weight")
    expected = (
        model.model.embed_tokens.weight.detach().float().numpy()
        * (1.0 + model.model.loop_cond.gamma[0].detach().float().numpy())
        + model.model.loop_cond.beta[0].detach().float().numpy()
    )
    np.testing.assert_allclose(emb_gguf, expected, rtol=1e-6, atol=1e-6)


def test_llama3_pretokenizer_gguf_declares_llama_bpe(tmp_path: Path):
    tok_dir = tiny_tokenizer_dir("llama3")
    ckpt_dir = tmp_path / "ckpt"
    _save_small_model(ckpt_dir, tok_dir)
    gguf_path = tmp_path / "llama3.gguf"
    export_orrery_to_gguf(ckpt_dir, gguf_path, outtype="f32")
    meta = read_gguf_header(gguf_path)["metadata"]
    assert meta["tokenizer.ggml.model"] == "gpt2"
    assert meta["tokenizer.ggml.pre"] == "llama-bpe"
    assert len(meta["tokenizer.ggml.merges"]) > 0


def test_gguf_tensor_names_ignores_mtp_heads():
    from orrery.export_gguf import gguf_tensor_names

    cfg = OrreryConfig(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_prelude_layers=0,
        num_trunk_layers=2,
        num_coda_layers=0,
        trunk_layer_types=["gqa", "gqa"],
        num_attention_heads=4,
        num_key_value_heads=2,
        mtp_steps=1,
    ).to_dict()
    assert gguf_tensor_names("mtp_heads.0.proj.weight", cfg) == ()
    assert gguf_tensor_names("mtp_heads.0.ffn.gate_proj.weight", cfg) == ()
    assert gguf_tensor_names("_orig_mod.mtp_heads.0.e_norm.weight", cfg) == ()
