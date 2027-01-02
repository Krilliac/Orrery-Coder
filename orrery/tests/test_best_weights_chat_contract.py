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


def test_file_sep_doc_start_best_weights_align_bos_for_gguf_export(tmp_path, tok_dir):  # noqa: F811
    """Regression test: <|file_sep|>-trained checkpoints (config.bos_token_id=15, intra_doc_mask=True)
    exported via save_best_weights_export / persist_chat_serving_contract must synchronize
    tokenizer_config.json bos_token with config.bos_token_id so Wave-14A Rank 8 GGUF export succeeds."""
    from orrery.export_gguf import export_orrery_to_gguf, read_gguf_header

    tok = configure_chat_tokenizer(PreTrainedTokenizerFast.from_pretrained(tok_dir, local_files_only=True))
    file_sep_id = int(tok.convert_tokens_to_ids(formats.FILE_SEP))
    model = _tiny_model(len(tok))
    model.config.bos_token_id = file_sep_id
    model.config.intra_doc_mask = True
    model.config.document_start = {"id": file_sep_id, "kind": "file_sep"}
    model.generation_config.bos_token_id = file_sep_id

    dest = save_best_weights_export(model, tok, tmp_path, {"step": 10, "metric": "combined", "value": 0.9})
    tok_cfg = json.loads((dest / "tokenizer_config.json").read_text(encoding="utf-8"))
    gen = json.loads((dest / "generation_config.json").read_text(encoding="utf-8"))
    assert tok_cfg["bos_token"] == formats.FILE_SEP
    assert gen["bos_token_id"] == file_sep_id
    assert gen["eos_token_id"] == [formats.IM_END_ID, formats.EOS_ID]

    out_gguf = tmp_path / "chat_filesep.gguf"
    export_orrery_to_gguf(dest, out_gguf, outtype="f32", role="chat", write_modelfile=False)
    hdr = read_gguf_header(out_gguf)
    assert hdr["metadata"]["tokenizer.ggml.bos_token_id"] == file_sep_id
    assert hdr["metadata"]["tokenizer.ggml.eos_token_id"] == formats.IM_END_ID
    assert hdr["metadata"]["tokenizer.ggml.add_bos_token"] is False


def test_persist_chat_serving_contract_edge_cases(tmp_path, tok_dir):  # noqa: F811
    """Edge cases: AddedToken-dict bos_token, legacy special_tokens_map.json, missing config.json, and bos_token_id=0."""
    from orrery.serving_contract import persist_chat_serving_contract

    tok = configure_chat_tokenizer(PreTrainedTokenizerFast.from_pretrained(tok_dir, local_files_only=True))
    file_sep_id = int(tok.convert_tokens_to_ids(formats.FILE_SEP))
    d = tmp_path / "edge"
    tok.save_pretrained(d)

    # 1. Legacy special_tokens_map.json + AddedToken-dict bos_token + config.bos_token_id=file_sep_id
    tok_cfg_p = d / "tokenizer_config.json"
    tc = json.loads(tok_cfg_p.read_text(encoding="utf-8"))
    tc["bos_token"] = {"__type": "AddedToken", "content": formats.BOS, "lstrip": False, "rstrip": False}
    tc["bos_token_id"] = formats.BOS_ID
    tok_cfg_p.write_text(json.dumps(tc), encoding="utf-8")
    stm_p = d / "special_tokens_map.json"
    stm_p.write_text(json.dumps({"bos_token": formats.BOS, "eos_token": formats.EOS}), encoding="utf-8")
    (d / "config.json").write_text(json.dumps({"bos_token_id": file_sep_id}), encoding="utf-8")

    persist_chat_serving_contract(d)
    tc_after = json.loads(tok_cfg_p.read_text(encoding="utf-8"))
    stm_after = json.loads(stm_p.read_text(encoding="utf-8"))
    reloaded = PreTrainedTokenizerFast.from_pretrained(d, local_files_only=True)
    assert tc_after["bos_token"]["content"] == formats.FILE_SEP
    assert tc_after["bos_token_id"] == file_sep_id
    assert stm_after["bos_token"] == formats.FILE_SEP
    assert reloaded.bos_token == formats.FILE_SEP

    # 2. Missing config.json + generation_config bos_token_id = 0 preserved (not coerced to fallback bos_id via falsy `or`)
    (d / "config.json").unlink()
    (d / "generation_config.json").write_text(json.dumps({"bos_token_id": 0, "pad_token_id": 0}), encoding="utf-8")
    persist_chat_serving_contract(d)
    gen_after = json.loads((d / "generation_config.json").read_text(encoding="utf-8"))
    assert gen_after["bos_token_id"] == 0
