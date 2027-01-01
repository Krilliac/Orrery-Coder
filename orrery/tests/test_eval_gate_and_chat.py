"""Chat gate must fail when generation continues past the first <|im_end|>.

CPU-only: scoring helpers plus a tiny default-generate() check.
"""
from __future__ import annotations

import json

import torch
from transformers import PreTrainedTokenizerFast

from orrery import formats
from orrery.eval_gate_and_chat import (
    extra_tokens_after_first_im_end,
    extra_tokens_after_first_stop,
    run_chat_gate,
    score_generated_ids,
    score_generated_text,
    summarize_gate,
)
from orrery.modeling_orrery import OrreryForCausalLM
from orrery.posttrain_code import configure_chat_tokenizer
from orrery.tests.test_best_weights_chat_contract import _tiny_model
from orrery.tests.test_export_hf_qwen3 import tok_dir  # noqa: F401
from orrery.train_lm import save_best_weights_export


def test_first_im_end_with_no_tail_is_a_clean_stop():
    scored = score_generated_ids([11, 12, formats.IM_END_ID])
    assert scored["clean_stop"] is True
    assert scored["extra_tokens_after_first_stop"] == 0
    text = score_generated_text("hello<|im_end|>")
    assert text["clean_stop"] is True
    assert extra_tokens_after_first_im_end("hello<|im_end|>") == 0


def test_continued_generation_after_first_im_end_is_not_clean():
    # Old gate: first <|im_end|> counted as a clean stop even when tokens followed.
    ids = [11, formats.IM_END_ID, 12, formats.IM_END_ID, 13]
    scored = score_generated_ids(ids)
    assert scored["saw_stop"] is True
    assert scored["clean_stop"] is False
    assert scored["extra_tokens_after_first_stop"] == 3
    assert extra_tokens_after_first_stop(ids) == 3

    text = score_generated_text("hello<|im_end|> more<|im_end|>")
    assert text["saw_stop"] is True
    assert text["clean_stop"] is False
    assert text["extra_tokens_after_first_stop"] > 0

    summary = summarize_gate([scored, score_generated_ids([formats.IM_END_ID])])
    assert summary["n_clean"] == 1
    assert summary["n_continued_after_stop"] == 1
    assert summary["extra_tokens_after_first_stop"] == 3
    assert summary["passed"] is False


def test_missing_stop_fails_the_gate():
    summary = summarize_gate([score_generated_ids([11, 12, 13])])
    assert summary["n_missing_stop"] == 1
    assert summary["passed"] is False


def _force_im_end_then_continue(model: torch.nn.Module):
    """First new token is <|im_end|>; later steps emit a content token so a non-stopping config continues."""
    state = {"n": 0}

    def hook(_module, _inputs, output):
        logits = output.logits if hasattr(output, "logits") else output[0]
        logits.fill_(-1e4)
        state["n"] += 1
        token = formats.IM_END_ID if state["n"] == 1 else 20
        logits[..., token] = 1e4
        return output

    return model.register_forward_hook(hook)


def test_gate_fails_when_default_generation_config_runs_past_im_end(tmp_path, tok_dir):  # noqa: F811
    tok = configure_chat_tokenizer(PreTrainedTokenizerFast.from_pretrained(tok_dir, local_files_only=True))
    model = _tiny_model(len(tok))
    raw = tmp_path / "raw"
    raw.mkdir()
    model.save_pretrained(raw, safe_serialization=True)
    tok.save_pretrained(raw)
    gen = json.loads((raw / "generation_config.json").read_text(encoding="utf-8"))
    assert gen["eos_token_id"] == formats.EOS_ID

    served = OrreryForCausalLM.from_pretrained(raw, local_files_only=True).float().eval()
    handle = _force_im_end_then_continue(served)
    try:
        report = run_chat_gate(served, tok, ["hi"], max_new_tokens=6, device="cpu")
    finally:
        handle.remove()
    assert report["passed"] is False
    assert report["n_continued_after_stop"] == 1
    assert report["extra_tokens_after_first_stop"] > 0
    assert report["samples"][0]["generated_ids"][0] == formats.IM_END_ID
    assert len(report["samples"][0]["generated_ids"]) > 1


def test_gate_passes_when_best_weights_persist_chat_stops(tmp_path, tok_dir):  # noqa: F811
    tok = configure_chat_tokenizer(PreTrainedTokenizerFast.from_pretrained(tok_dir, local_files_only=True))
    model = _tiny_model(len(tok))
    dest = save_best_weights_export(model, tok, tmp_path, {"step": 1})
    served_tok = PreTrainedTokenizerFast.from_pretrained(dest, local_files_only=True)
    served = OrreryForCausalLM.from_pretrained(dest, local_files_only=True).float().eval()
    handle = _force_im_end_then_continue(served)
    try:
        report = run_chat_gate(served, served_tok, ["hi"], max_new_tokens=6, device="cpu")
    finally:
        handle.remove()
    assert report["passed"] is True
    assert report["n_clean"] == 1
    assert report["extra_tokens_after_first_stop"] == 0
    assert report["samples"][0]["generated_ids"] == [formats.IM_END_ID]
