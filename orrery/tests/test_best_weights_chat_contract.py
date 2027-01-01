"""--save-best-weights chat/SFT exports must persist the serving contract.

CPU-only tiny fixtures: no downloaded weights or GPU.
"""
from __future__ import annotations

import json
from pathlib import Path

import torch
from transformers import PreTrainedTokenizerFast

from orrery import formats
from orrery.configuration_orrery import OrreryConfig
from orrery.modeling_orrery import OrreryForCausalLM
from orrery.posttrain_code import configure_chat_tokenizer
from orrery.tests.test_export_hf_qwen3 import tok_dir  # noqa: F401
from orrery.train_lm import save_best_weights_export


def _tiny_model(vocab_size: int) -> OrreryForCausalLM:
    cfg = OrreryConfig(
        vocab_size=vocab_size,
        hidden_size=32,
        intermediate_size=64,
        num_prelude_layers=0,
        num_trunk_layers=1,
        num_coda_layers=0,
        num_attention_heads=4,
        num_key_value_heads=2,
        use_loop_cond=False,
        logit_softcap=0.0,
        max_position_embeddings=128,
        tie_word_embeddings=True,
        use_chunked_ce=False,
        bos_token_id=formats.BOS_ID,
        eos_token_id=formats.EOS_ID,
        pad_token_id=formats.PAD_ID,
    )
    torch.manual_seed(7)
    return OrreryForCausalLM(cfg).float().eval()


def test_chat_best_weights_persist_eos_pair_and_chat_template(tmp_path, tok_dir):  # noqa: F811
    tok = configure_chat_tokenizer(PreTrainedTokenizerFast.from_pretrained(tok_dir, local_files_only=True))
    model = _tiny_model(len(tok))
    dest = save_best_weights_export(model, tok, tmp_path, {"step": 1, "metric": "combined", "value": 1.0})

    gen = json.loads((dest / "generation_config.json").read_text(encoding="utf-8"))
    tok_cfg = json.loads((dest / "tokenizer_config.json").read_text(encoding="utf-8"))
    assert gen["eos_token_id"] == [formats.IM_END_ID, formats.EOS_ID] == [5, 2]
    assert tok_cfg.get("chat_template") == tok.chat_template
    assert (dest / "chat_template.jinja").is_file()


def test_best_weights_opt_out_keeps_training_eos(tmp_path, tok_dir):  # noqa: F811
    tok = configure_chat_tokenizer(PreTrainedTokenizerFast.from_pretrained(tok_dir, local_files_only=True))
    model = _tiny_model(len(tok))
    dest = save_best_weights_export(
        model, tok, tmp_path, {"step": 1}, persist_chat=False
    )
    gen = json.loads((dest / "generation_config.json").read_text(encoding="utf-8"))
    tok_cfg = json.loads((dest / "tokenizer_config.json").read_text(encoding="utf-8"))
    assert gen["eos_token_id"] == formats.EOS_ID
    assert "chat_template" not in tok_cfg


def test_base_best_weights_without_template_stay_base(tmp_path, tok_dir):  # noqa: F811
    tok = PreTrainedTokenizerFast.from_pretrained(tok_dir, local_files_only=True)
    model = _tiny_model(len(tok))
    dest = save_best_weights_export(model, tok, tmp_path, {"step": 1})
    gen = json.loads((dest / "generation_config.json").read_text(encoding="utf-8"))
    tok_cfg = json.loads((dest / "tokenizer_config.json").read_text(encoding="utf-8"))
    assert gen["eos_token_id"] == formats.EOS_ID
    assert not tok_cfg.get("chat_template")
