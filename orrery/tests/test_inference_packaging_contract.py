"""Native/HF chat exports must persist ChatML, separate special IDs, and stop at turn end.

CPU-only synthetic fixtures: no downloaded weights, Hub pushes, or GPU requirements.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
from transformers import PreTrainedTokenizerFast

import chat as native_chat
from orrery import code_tokenizer as ct
from orrery import formats
from orrery.configuration_orrery import OrreryConfig
from orrery.export_hf_qwen3 import export_orrery_to_hf_qwen3
from orrery.modeling_orrery import OrreryForCausalLM
from orrery.posttrain_code import configure_chat_tokenizer, export_model
from orrery.serving_contract import persist_chat_serving_contract
from orrery.tests.test_export_hf_qwen3 import SAMPLES, tok_dir  # noqa: F401

PROMPT = [{"role": "user", "content": "hi"}]
EXPECTED_V1_PROMPT = "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n"


def _save_tiny_orrery(dst: Path, tokenizer_dir: Path) -> OrreryForCausalLM:
    tok = PreTrainedTokenizerFast.from_pretrained(tokenizer_dir, local_files_only=True)
    cfg = OrreryConfig(
        vocab_size=len(tok),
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
    model = OrreryForCausalLM(cfg).float().eval()
    dst.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(dst, safe_serialization=True)
    for name in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"):
        src = tokenizer_dir / name
        if src.is_file():
            (dst / name).write_bytes(src.read_bytes())
    return model


def _force_im_end(model: torch.nn.Module):
    def hook(_module, _inputs, output):
        logits = output.logits if hasattr(output, "logits") else output[0]
        logits.fill_(-1e4)
        logits[..., formats.IM_END_ID] = 1e4
        return output

    return model.register_forward_hook(hook)


def _prompt_ids(tokenizer) -> list[int]:
    ids = tokenizer.apply_chat_template(
        PROMPT, add_generation_prompt=True, tokenize=True, return_dict=False
    )
    return [int(x) for x in ids]


def _special_flag(tokenizer_dir: Path, token_id: int) -> bool:
    data = json.loads((tokenizer_dir / "tokenizer.json").read_text(encoding="utf-8"))
    for entry in data.get("added_tokens") or []:
        if int(entry["id"]) == token_id:
            return bool(entry.get("special"))
    raise AssertionError(f"missing added token id {token_id}")


@pytest.fixture
def chat_source(tmp_path, tok_dir):  # noqa: F811
    source = tmp_path / "source"
    _save_tiny_orrery(source, tok_dir)
    tok = configure_chat_tokenizer(PreTrainedTokenizerFast.from_pretrained(source, local_files_only=True))
    tok.save_pretrained(source)
    return source, tok


def test_unpacked_native_save_does_not_stop_on_im_end(chat_source):
    source, tok = chat_source
    model = OrreryForCausalLM.from_pretrained(source, local_files_only=True).float().eval()
    handle = _force_im_end(model)
    try:
        prompt = torch.tensor([_prompt_ids(tok)], dtype=torch.long)
        generated = model.generate(prompt, max_new_tokens=6, do_sample=False)
    finally:
        handle.remove()
    new_tokens = generated[0, prompt.shape[-1] :].tolist()
    assert new_tokens[0] == formats.IM_END_ID
    assert len(new_tokens) == 6  # generation_config eos is still 2, so <|im_end|> does not stop
    gen = json.loads((source / "generation_config.json").read_text(encoding="utf-8"))
    assert gen["eos_token_id"] == formats.EOS_ID


def test_native_export_persists_template_ids_and_stops(tmp_path, chat_source):
    source, tok = chat_source
    model = OrreryForCausalLM.from_pretrained(source, local_files_only=True).float().eval()
    out = tmp_path / "native"
    export_model(model, tok, out, {"step": 0})

    saved_template = (out / "chat_template.jinja").read_text(encoding="utf-8")
    assert formats.CHAT_TEMPLATE_JINJA.strip() in saved_template
    tok_cfg = json.loads((out / "tokenizer_config.json").read_text(encoding="utf-8"))
    assert tok_cfg["chat_template"] == tok.chat_template
    gen = json.loads((out / "generation_config.json").read_text(encoding="utf-8"))
    assert gen["eos_token_id"] == [formats.IM_END_ID, formats.EOS_ID]
    cfg = json.loads((out / "config.json").read_text(encoding="utf-8"))
    assert cfg["bos_token_id"] == formats.BOS_ID
    assert cfg["eos_token_id"] == formats.EOS_ID  # packed-training / model config IDs stay put

    loaded = PreTrainedTokenizerFast.from_pretrained(out, local_files_only=True)
    for i, name in enumerate(formats.SPECIAL_TOKENS):
        assert loaded.convert_tokens_to_ids(name) == i
    assert loaded.bos_token_id == formats.BOS_ID
    assert loaded.eos_token_id == formats.EOS_ID
    assert loaded.convert_tokens_to_ids(formats.IM_END) == formats.IM_END_ID
    assert loaded.convert_tokens_to_ids(formats.FILE_SEP) == 15
    for marker_id in range(16, 22):
        assert _special_flag(out, marker_id) is False
    assert _special_flag(out, formats.IM_END_ID) is True
    assert _special_flag(out, formats.EOS_ID) is True

    ids = _prompt_ids(loaded)
    assert ids[0] == formats.IM_START_ID
    assert formats.BOS_ID not in ids
    assert loaded.decode(ids) == EXPECTED_V1_PROMPT
    assert ids == loaded.encode(EXPECTED_V1_PROMPT, add_special_tokens=False)
    assert loaded("hi")["input_ids"][0] != formats.BOS_ID

    served = OrreryForCausalLM.from_pretrained(out, local_files_only=True).float().eval()
    handle = _force_im_end(served)
    try:
        prompt = torch.tensor([ids], dtype=torch.long)
        generated = served.generate(prompt, max_new_tokens=6, do_sample=False)
    finally:
        handle.remove()
    assert generated[0, prompt.shape[-1] :].tolist() == [formats.IM_END_ID]

    handle = _force_im_end(served)
    try:
        text = native_chat.respond(served, loaded, PROMPT, torch.device("cpu"), 6)
    finally:
        handle.remove()
    assert formats.IM_END not in text
    assert native_chat.end_token_ids(served, loaded)[:2] == [formats.IM_END_ID, formats.EOS_ID]


def _assert_chat_export_contract(directory: Path, expected_template: str) -> None:
    jinja = (directory / "chat_template.jinja").read_bytes()
    assert b"\r\n" not in jinja
    assert jinja == expected_template.encode("utf-8")
    tok_cfg = json.loads((directory / "tokenizer_config.json").read_text(encoding="utf-8"))
    assert tok_cfg["chat_template"].encode("utf-8") == jinja
    assert (directory / "tokenizer.json").is_file()
    gen = json.loads((directory / "generation_config.json").read_text(encoding="utf-8"))
    assert gen["eos_token_id"] == [formats.IM_END_ID, formats.EOS_ID]
    for marker_id in range(16, 22):
        assert _special_flag(directory, marker_id) is False


def test_export_paths_write_identical_template_and_serving_metadata(tmp_path, chat_source):
    from orrery.train_lm import package_hf_release

    source, tok = chat_source
    model = OrreryForCausalLM.from_pretrained(source, local_files_only=True).float().eval()
    expected = tok.chat_template

    native = tmp_path / "native"
    export_model(model, tok, native, {"step": 0})
    _assert_chat_export_contract(native, expected)

    release = tmp_path / "release"
    package_hf_release(
        model,
        tok,
        release,
        {
            "preset": "tiny",
            "device": "cpu",
            "tokens_seen": 1,
            "steps_completed": 1,
            "wall_seconds": 1.0,
            "param_summary": {
                "total_params": 1,
                "core_vram_params": 1,
                "effective_depth_layers": 2,
                "engram_table_params": 0,
            },
            "optimizer": "adamw",
            "peak_vram_allocated_mb": None,
            "peak_vram_reserved_mb": None,
            "gpu_optimizer_state_mb": 0.0,
            "tokens_per_sec": 1.0,
            "warm_tokens_per_sec": 1.0,
            "unique_layers": 2,
            "final_val": {"val_loss": 1.0, "val_ppl": 2.0},
            "dataset": "fixture",
            "dataset_config": "v4",
            "dataset_revision": None,
            "engram_mode": "off",
        },
        [],
    )
    _assert_chat_export_contract(release, expected)

    # export_training_core and sparse_lowrank use the same save + persist sequence.
    for name in ("training_core", "sparse"):
        out = tmp_path / name
        model.save_pretrained(out, safe_serialization=True)
        tok.save_pretrained(out)
        persist_chat_serving_contract(out, chat_template=tok.chat_template)
        _assert_chat_export_contract(out, expected)
        assert (out / "chat_template.jinja").read_bytes() == (native / "chat_template.jinja").read_bytes()

    assert (release / "chat_template.jinja").read_bytes() == (native / "chat_template.jinja").read_bytes()

    hf = tmp_path / "hf"
    export_orrery_to_hf_qwen3(native, hf, role="chat", dtype="float32")
    assert (hf / "chat_template.jinja").read_bytes() == (native / "chat_template.jinja").read_bytes()
    hf_cfg = json.loads((hf / "tokenizer_config.json").read_text(encoding="utf-8"))
    assert hf_cfg["chat_template"].encode("utf-8") == (hf / "chat_template.jinja").read_bytes()
    hf_gen = json.loads((hf / "generation_config.json").read_text(encoding="utf-8"))
    assert hf_gen["eos_token_id"] == [formats.IM_END_ID, formats.EOS_ID]


def test_chat_export_fails_closed_without_tokenizer_metadata(tmp_path, chat_source):
    source, tok = chat_source
    stub = tmp_path / "stub"
    stub.mkdir()
    (stub / "tokenizer.json").write_text("{}", encoding="utf-8")
    with pytest.raises(FileNotFoundError, match="tokenizer_config.json"):
        persist_chat_serving_contract(stub, chat_template=tok.chat_template)


def test_native_and_hf_export_prompt_and_stop_parity(tmp_path, chat_source):
    source, tok = chat_source
    model = OrreryForCausalLM.from_pretrained(source, local_files_only=True).float().eval()
    native = tmp_path / "native"
    export_model(model, tok, native, {"step": 0})
    hf = tmp_path / "hf"
    export_orrery_to_hf_qwen3(native, hf, role="chat", dtype="float32")

    native_tok = PreTrainedTokenizerFast.from_pretrained(native, local_files_only=True)
    hf_tok = PreTrainedTokenizerFast.from_pretrained(hf, local_files_only=True)
    native_ids = _prompt_ids(native_tok)
    hf_ids = _prompt_ids(hf_tok)
    assert native_ids == hf_ids
    assert native_tok.decode(native_ids) == hf_tok.decode(hf_ids) == EXPECTED_V1_PROMPT

    native_gen = json.loads((native / "generation_config.json").read_text(encoding="utf-8"))
    hf_gen = json.loads((hf / "generation_config.json").read_text(encoding="utf-8"))
    assert native_gen["eos_token_id"] == hf_gen["eos_token_id"] == [formats.IM_END_ID, formats.EOS_ID]
    assert (native / "chat_template.jinja").is_file() and (hf / "chat_template.jinja").is_file()
    assert formats.is_v1_chat_template(native_tok.chat_template)
    assert formats.is_v1_chat_template(hf_tok.chat_template)

    native_model = OrreryForCausalLM.from_pretrained(native, local_files_only=True).float().eval()
    handle = _force_im_end(native_model)
    try:
        prompt = torch.tensor([native_ids], dtype=torch.long)
        native_out = native_model.generate(prompt, max_new_tokens=5, do_sample=False)
    finally:
        handle.remove()
    assert native_out[0, prompt.shape[-1] :].tolist() == [formats.IM_END_ID]


def test_base_export_keeps_training_bos_and_eos(tmp_path, tok_dir):  # noqa: F811
    source = tmp_path / "base"
    _save_tiny_orrery(source, tok_dir)
    before = json.loads((source / "tokenizer.json").read_text(encoding="utf-8"))
    assert before.get("post_processor") is not None
    result = persist_chat_serving_contract(source)
    assert result == {"role": "base", "persisted": False}
    after = json.loads((source / "tokenizer.json").read_text(encoding="utf-8"))
    assert after.get("post_processor") == before.get("post_processor")
    tok = PreTrainedTokenizerFast.from_pretrained(source, local_files_only=True)
    assert tok("hi")["input_ids"][0] == formats.BOS_ID
    gen = json.loads((source / "generation_config.json").read_text(encoding="utf-8"))
    assert gen["eos_token_id"] == formats.EOS_ID
    cfg = json.loads((source / "config.json").read_text(encoding="utf-8"))
    assert cfg["bos_token_id"] == formats.BOS_ID


def test_training_tokenizer_builder_still_adds_bos(tmp_path):
    out = tmp_path / "trained"
    tok = ct.train_code_tokenizer(out, SAMPLES, vocab_size=512, min_frequency=1)
    assert tok("hi")["input_ids"][0] == tok.bos_token_id
    data = json.loads((out / "tokenizer.json").read_text(encoding="utf-8"))
    assert data.get("post_processor") is not None
    assert tok.convert_tokens_to_ids(formats.FILE_SEP) == 15
    assert tok.convert_tokens_to_ids(formats.IM_END) == 5
