"""arch_mlp lane: mlp_act (swiglu | relu2), untied-embedding export, and softcap refusal."""
from __future__ import annotations

import json

import numpy as np
import pytest
import torch
from transformers import Qwen3ForCausalLM

from orrery.configuration_orrery import OrreryConfig
from orrery.export_gguf import export_orrery_to_gguf, read_gguf_header
from orrery.export_hf_qwen3 import export_orrery_to_hf_qwen3
from orrery.modeling_orrery import OrreryForCausalLM, ReLU2FFN, SwiGLUFFN
from orrery.tests.test_export_hf_qwen3 import _logits, _save_model, tok_dir  # noqa: F401  (tok_dir is a fixture)
from orrery.tests.test_gguf_export import _read_f32_tensor


def _tiny(**kw) -> OrreryConfig:
    base = dict(
        vocab_size=128, hidden_size=32, intermediate_size=48, num_prelude_layers=0, num_trunk_layers=2,
        num_coda_layers=0, num_attention_heads=4, num_key_value_heads=2, use_loop_cond=False, logit_softcap=0.0,
        max_position_embeddings=64, use_chunked_ce=False,
    )
    base.update(kw)
    return OrreryConfig(**base)


def test_mlp_act_defaults_to_swiglu_and_validates():
    cfg = _tiny()
    assert cfg.mlp_act == "swiglu"
    assert isinstance(OrreryForCausalLM(cfg).model.trunk[0].ffn.ffn, SwiGLUFFN)
    with pytest.raises(ValueError, match="mlp_act"):
        _tiny(mlp_act="gelu")
    with pytest.raises(ValueError, match="dense-only"):
        _tiny(mlp_act="relu2", num_experts=2, num_experts_per_tok=1)
    assert OrreryConfig.from_dict(_tiny(mlp_act="relu2").to_dict()).mlp_act == "relu2"


def test_relu2_forward_matches_formula_and_trains():
    torch.manual_seed(0)
    model = OrreryForCausalLM(_tiny(mlp_act="relu2", intermediate_size=72)).float()
    ffn = model.model.trunk[0].ffn.ffn
    assert isinstance(ffn, ReLU2FFN) and not hasattr(ffn, "gate_proj")
    x = torch.randn(2, 5, 32)
    want = ffn.down_proj(torch.relu(ffn.up_proj(x)) ** 2)
    assert torch.allclose(ffn(x), want, atol=1e-6)
    ids = torch.randint(0, 128, (2, 16))
    out = model(input_ids=ids, labels=ids)
    out.loss.backward()
    assert torch.isfinite(out.loss)
    assert ffn.up_proj.weight.grad is not None and ffn.down_proj.weight.grad.abs().sum() > 0


def test_relu2_intermediate_1p5x_matches_swiglu_params_at_62m_dims():
    """relu2 has 2*d*i' per layer vs 3*d*i for SwiGLU, so i' = 1.5*i (62M preset: 1408 -> 2112)."""
    d, i = 512, 1408
    assert i * 3 % 2 == 0 and (i * 3) // 2 == 2112
    swi = sum(p.numel() for p in SwiGLUFFN(d, i).parameters())
    rel = sum(p.numel() for p in ReLU2FFN(d, 2112).parameters())
    assert swi == rel == 3 * d * i


@pytest.mark.parametrize("fmt", ["hf", "gguf"])
def test_relu2_export_is_refused(tmp_path, tok_dir, fmt):  # noqa: F811
    _save_model(tmp_path / "orrery", tok_dir, mlp_act="relu2", intermediate_size=144)
    with pytest.raises(ValueError, match="mlp_act"):
        if fmt == "hf":
            export_orrery_to_hf_qwen3(tmp_path / "orrery", tmp_path / "hf")
        else:
            export_orrery_to_gguf(tmp_path / "orrery", tmp_path / "x.gguf", outtype="f32")


def test_gguf_refuses_nonzero_softcap(tmp_path, tok_dir):  # noqa: F811
    _save_model(tmp_path / "orrery", tok_dir, logit_softcap=30.0)
    with pytest.raises(ValueError, match="logit_softcap"):
        export_orrery_to_gguf(tmp_path / "orrery", tmp_path / "x.gguf", outtype="f32")
    assert not (tmp_path / "x.gguf").exists()


def test_untied_hf_export_logit_parity(tmp_path, tok_dir):  # noqa: F811
    model = _save_model(tmp_path / "orrery", tok_dir, tie_word_embeddings=False)
    assert model.lm_head.weight.data_ptr() != model.model.embed_tokens.weight.data_ptr()
    info = export_orrery_to_hf_qwen3(tmp_path / "orrery", tmp_path / "hf", dtype="float32")
    assert info["tied_embeddings"] is False
    cfg = json.loads((tmp_path / "hf" / "config.json").read_text(encoding="utf-8"))
    assert cfg["tie_word_embeddings"] is False
    hf = Qwen3ForCausalLM.from_pretrained(tmp_path / "hf", dtype=torch.float32, local_files_only=True).eval()
    assert hf.lm_head.weight.data_ptr() != hf.model.embed_tokens.weight.data_ptr()
    ids = torch.randint(0, model.config.vocab_size, (2, 31), generator=torch.Generator().manual_seed(9))
    ref, got = _logits(model, ids), _logits(hf, ids)
    assert (ref - got).abs().max().item() < 1e-4 and ref.abs().max().item() > 0.05


def test_untied_gguf_has_separate_output_weight(tmp_path, tok_dir):  # noqa: F811
    model = _save_model(tmp_path / "orrery", tok_dir, tie_word_embeddings=False)
    out = tmp_path / "u.gguf"
    info = export_orrery_to_gguf(tmp_path / "orrery", out, outtype="f32")
    assert info["tied_output"] is False
    hdr = read_gguf_header(out)
    assert "output.weight" in hdr["tensors"]
    emb = _read_f32_tensor(out, hdr, "token_embd.weight")
    head = _read_f32_tensor(out, hdr, "output.weight")
    np.testing.assert_allclose(head, model.lm_head.weight.detach().numpy(), rtol=1e-6, atol=1e-6)
    assert not np.allclose(head, emb)


def test_train_only_parts_do_not_break_export(tmp_path, tok_dir):  # noqa: F811
    """mtp_steps adds a train-only head; export drops it and keeps logit parity."""
    model = _save_model(tmp_path / "orrery", tok_dir, mtp_steps=1)
    info = export_orrery_to_hf_qwen3(tmp_path / "orrery", tmp_path / "hf", dtype="float32")
    assert info["dropped_training_only"] == ["mtp_heads"]
    hf = Qwen3ForCausalLM.from_pretrained(tmp_path / "hf", dtype=torch.float32, local_files_only=True).eval()
    ids = torch.randint(0, model.config.vocab_size, (2, 21), generator=torch.Generator().manual_seed(2))
    assert (_logits(model, ids) - _logits(hf, ids)).abs().max().item() < 1e-4
