"""Dense Orrery -> HF Qwen3ForCausalLM export (logit parity) and the runtime-format GGUF metadata."""
from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
from transformers import AutoTokenizer, Qwen3ForCausalLM

from orrery import code_tokenizer as ct
from orrery import formats
from orrery.configuration_orrery import OrreryConfig
from orrery.export_gguf import (
    LLAMA_TOKEN_TYPE_CONTROL,
    LLAMA_TOKEN_TYPE_UNKNOWN,
    LLAMA_TOKEN_TYPE_USER_DEFINED,
    export_orrery_to_gguf,
    read_gguf_header,
)
from orrery.export_hf_qwen3 import export_orrery_to_hf_qwen3
from orrery.modeling_orrery import OrreryForCausalLM
from orrery.posttrain_code import LEGACY_CHAT_TEMPLATE, configure_chat_tokenizer

SAMPLES = (
    [
        "def accumulate(items):\n    total = 0\n    for x in items:\n        total += x\n    return total\n",
        "int sum_pos(const std::vector<int>& xs) {\n    int s = 0;\n    for (auto x : xs) s += x;\n    return s;\n}\n",
    ]
    * 30
    + ct._structural_tool_templates()[:20]
)


@pytest.fixture(scope="module")
def tok_dir(tmp_path_factory) -> Path:
    path = tmp_path_factory.mktemp("code_tok")
    ct.train_code_tokenizer(path, SAMPLES, vocab_size=512, min_frequency=1)
    return path


def _perturb(model: torch.nn.Module, seed: int) -> None:
    """Random non-trivial weights everywhere (norm scales start at 1, loop_cond at 0)."""
    gen = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for p in model.parameters():
            p.add_(torch.randn(p.shape, generator=gen) * 0.2)


def _save_model(dst: Path, tok_dir: Path, **overrides) -> OrreryForCausalLM:
    vocab = len(AutoTokenizer.from_pretrained(tok_dir, local_files_only=True))
    cfg = dict(
        vocab_size=vocab, hidden_size=64, intermediate_size=96, num_prelude_layers=0, num_trunk_layers=2,
        num_coda_layers=0, num_attention_heads=4, num_key_value_heads=2, use_loop_cond=False, logit_softcap=0.0,
        max_position_embeddings=256, tie_word_embeddings=True, use_chunked_ce=False,
    )
    cfg.update(overrides)
    torch.manual_seed(7)
    model = OrreryForCausalLM(OrreryConfig(**cfg)).float().eval()
    _perturb(model, seed=11)
    model.tie_weights()
    dst.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(dst, safe_serialization=True)
    for name in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"):
        if (tok_dir / name).is_file():
            (dst / name).write_bytes((tok_dir / name).read_bytes())
    return model


def _save_v1_template(model_dir: Path) -> None:
    """Record the v1 chat template with the checkpoint, as post-training does (a bare fixture has none)."""
    path = model_dir / "tokenizer_config.json"
    cfg = json.loads(path.read_text(encoding="utf-8"))
    cfg["chat_template"] = formats.CHAT_TEMPLATE_JINJA
    path.write_text(json.dumps(cfg), encoding="utf-8")


def _logits(model, ids: torch.Tensor) -> torch.Tensor:
    with torch.no_grad():
        out = model(input_ids=ids, use_cache=False, return_logits=True) if isinstance(model, OrreryForCausalLM) \
            else model(input_ids=ids, use_cache=False)
    return out.logits.float()


CASES = {
    "tied_gqa": {},
    "untied_headdim_theta_eps": dict(
        tie_word_embeddings=False, head_dim=24, rope_theta=1_000_000.0, rms_norm_eps=1e-5,
        num_prelude_layers=1, num_trunk_layers=2, num_coda_layers=1,
    ),
    "mha_one_layer": dict(num_attention_heads=4, num_key_value_heads=4, num_trunk_layers=1, intermediate_size=64),
    "wide_kv_groups": dict(num_attention_heads=8, num_key_value_heads=1, hidden_size=64),
}


@pytest.mark.parametrize("case", sorted(CASES))
def test_hf_qwen3_logits_match_orrery(tmp_path, tok_dir, case):
    model = _save_model(tmp_path / "orrery", tok_dir, **CASES[case])
    _save_v1_template(tmp_path / "orrery")
    info = export_orrery_to_hf_qwen3(tmp_path / "orrery", tmp_path / "hf", role="chat", dtype="float32")
    assert info["model_type"] == "qwen3" and info["architecture"] == "Qwen3ForCausalLM"

    cfg = json.loads((tmp_path / "hf" / "config.json").read_text(encoding="utf-8"))
    assert cfg["model_type"] == "qwen3" and cfg["architectures"] == ["Qwen3ForCausalLM"]
    assert cfg["head_dim"] == model.config.head_dim and cfg["rope_theta"] == model.config.rope_theta
    assert cfg["tie_word_embeddings"] == model.config.tie_word_embeddings
    assert cfg["attention_bias"] is False and cfg["hidden_act"] == "silu"
    assert cfg["eos_token_id"] == 5 and cfg["bos_token_id"] == 1 and cfg["pad_token_id"] == 0

    hf = Qwen3ForCausalLM.from_pretrained(tmp_path / "hf", dtype=torch.float32, local_files_only=True).eval()
    assert hf.config.num_hidden_layers == model.config.num_hidden_layers
    assert hf.config.rope_parameters["rope_theta"] == model.config.rope_theta
    ids = torch.randint(0, model.config.vocab_size, (3, 37), generator=torch.Generator().manual_seed(5))
    ref, got = _logits(model, ids), _logits(hf, ids)
    assert ref.shape == got.shape
    assert (ref - got).abs().max().item() < 1e-4
    assert ref.abs().max().item() > 0.05  # not a vacuous all-zero comparison
    # last-token greedy ids agree too
    assert torch.equal(ref.argmax(-1), got.argmax(-1))


def test_loop_cond_is_folded_exactly(tmp_path, tok_dir):
    model = _save_model(tmp_path / "orrery", tok_dir, use_loop_cond=True, num_recursions=1, max_recursions=1,
                        loop_lora_rank=0)
    assert model.model.loop_cond.gamma.abs().max() > 0  # _perturb made it non-trivial
    info = export_orrery_to_hf_qwen3(tmp_path / "orrery", tmp_path / "hf", dtype="float32")
    assert info["loop_cond_folded"] is True and not info["tied_embeddings"]
    exported = json.loads((tmp_path / "hf" / "config.json").read_text(encoding="utf-8"))
    assert exported["tie_word_embeddings"] is False  # a separate folded lm_head.weight is stored
    hf = Qwen3ForCausalLM.from_pretrained(tmp_path / "hf", dtype=torch.float32, local_files_only=True).eval()
    ids = torch.randint(0, model.config.vocab_size, (2, 29), generator=torch.Generator().manual_seed(3))
    assert (_logits(model, ids) - _logits(hf, ids)).abs().max().item() < 1e-4


def test_hf_folder_tokenizer_generation_config_and_template(tmp_path, tok_dir):
    _save_model(tmp_path / "orrery", tok_dir)
    _save_v1_template(tmp_path / "orrery")
    export_orrery_to_hf_qwen3(tmp_path / "orrery", tmp_path / "hf", role="chat", dtype="float32")
    out = tmp_path / "hf"
    assert json.loads((out / "generation_config.json").read_text(encoding="utf-8")) == {
        "bos_token_id": 1, "eos_token_id": [5, 2], "pad_token_id": 0,
    }
    tok = AutoTokenizer.from_pretrained(out, local_files_only=True)
    assert tok.chat_template == formats.CHAT_TEMPLATE_JINJA
    assert tok.eos_token == "<|im_end|>" and tok.pad_token == "<pad>" and tok.bos_token == "<bos>"
    for i, name in enumerate(formats.SPECIAL_TOKENS):
        assert tok.convert_tokens_to_ids(name) == i
        assert tok.encode(f"a{name}b", add_special_tokens=False).count(i) == 1, name
    # chat prompts add no BOS; tool/think markers stay visible when decoding with skip_special_tokens
    assert tok("hi")["input_ids"][0] != formats.BOS_ID
    text = "<tool_call>\n{}\n</tool_call>"
    assert tok.decode(tok.encode(text, add_special_tokens=False), skip_special_tokens=True) == text
    ids = tok.apply_chat_template([{"role": "user", "content": "hi"}], add_generation_prompt=True, tokenize=True,
                                  return_dict=False)
    assert ids[0] == formats.IM_START_ID and tok.decode(ids) == "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n"
    no_think_ids = tok.apply_chat_template(
        [{"role": "user", "content": "hi"}], add_generation_prompt=True, enable_thinking=False, tokenize=True,
        return_dict=False,
    )
    assert tok.decode(no_think_ids) == "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n"

    base_out = tmp_path / "hf_base"
    export_orrery_to_hf_qwen3(tmp_path / "orrery", base_out, role="base", dtype="float32")
    assert json.loads((base_out / "generation_config.json").read_text(encoding="utf-8"))["eos_token_id"] == [2]
    assert AutoTokenizer.from_pretrained(base_out, local_files_only=True)("hi")["input_ids"][0] == formats.BOS_ID


@pytest.mark.parametrize(
    "overrides,match",
    [
        (dict(logit_softcap=30.0), "logit_softcap"),
        (dict(trunk_layer_types=["gqa", "deltanet"], deltanet_heads=4, deltanet_head_dim=16), "deltanet"),
        (dict(num_experts=2, num_experts_per_tok=1), "mixture-of-experts"),
        (dict(attn_output_gate="headwise"), "attn_output_gate"),
        (dict(embed_norm=True), "embed_norm"),
        (dict(attn_value_residual=True), "attn_value_residual"),
        (dict(kv_short_conv=3), "kv_short_conv"),
        (dict(use_delta_head=True, delta_rank=8), "use_delta_head"),
    ],
)
def test_unmappable_flags_are_refused(tmp_path, tok_dir, overrides, match):
    _save_model(tmp_path / "orrery", tok_dir, **overrides)
    with pytest.raises(ValueError, match=match):
        export_orrery_to_hf_qwen3(tmp_path / "orrery", tmp_path / "hf")
    assert not (tmp_path / "hf" / "model.safetensors").exists()


def test_nonzero_prelude_loop_cond_is_refused(tmp_path, tok_dir):
    _save_model(tmp_path / "orrery", tok_dir, use_loop_cond=True, num_prelude_layers=1, num_trunk_layers=1)
    with pytest.raises(ValueError, match="prelude"):
        export_orrery_to_hf_qwen3(tmp_path / "orrery", tmp_path / "hf")


def test_gguf_runtime_format_metadata(tmp_path, tok_dir):
    _save_model(tmp_path / "orrery", tok_dir, tie_word_embeddings=True)
    out = tmp_path / "chat.gguf"
    info = export_orrery_to_gguf(tmp_path / "orrery", out, outtype="f32", role="chat")
    assert info["role"] == "chat"
    meta = read_gguf_header(out)["metadata"]
    assert meta["general.architecture"] == "qwen3"
    assert meta["tokenizer.ggml.bos_token_id"] == 1
    assert meta["tokenizer.ggml.eos_token_id"] == 5 and meta["tokenizer.ggml.eot_token_id"] == 5
    assert meta["tokenizer.ggml.padding_token_id"] == 0 and meta["tokenizer.ggml.unknown_token_id"] == 3
    assert {k: meta[f"tokenizer.ggml.{k}_token_id"] for k in ("fim_pre", "fim_suf", "fim_mid", "fim_pad", "fim_rep", "fim_sep")} == {
        "fim_pre": 10, "fim_suf": 11, "fim_mid": 12, "fim_pad": 13, "fim_rep": 14, "fim_sep": 15,
    }
    assert meta["tokenizer.ggml.add_bos_token"] is False and meta["tokenizer.ggml.add_eos_token"] is False
    assert meta["tokenizer.chat_template"] == formats.CHAT_TEMPLATE_JINJA
    types = meta["tokenizer.ggml.token_type"]
    tokens = meta["tokenizer.ggml.tokens"]
    assert tokens[:6] == list(formats.SPECIAL_TOKENS[:6])
    assert types[3] == LLAMA_TOKEN_TYPE_UNKNOWN
    for tid in (0, 1, 2, 4, 5, 10, 11, 12, 13, 14, 15, 22, 39):
        assert types[tid] == LLAMA_TOKEN_TYPE_CONTROL, tokens[tid]
    for tid in range(16, 22):
        assert types[tid] == LLAMA_TOKEN_TYPE_USER_DEFINED, tokens[tid]

    modelfile = (tmp_path / "chat.Modelfile").read_text(encoding="utf-8")
    assert modelfile == formats.build_ollama_modelfile("chat.gguf", 256, "chat")
    assert info["modelfile_path"] == str((tmp_path / "chat.Modelfile").resolve())
    assert "PARAMETER stop <|im_end|>" in modelfile and "PARAMETER num_ctx 256" in modelfile

    base = export_orrery_to_gguf(tmp_path / "orrery", tmp_path / "base.gguf", outtype="f32", role="base")
    meta = read_gguf_header(tmp_path / "base.gguf")["metadata"]
    assert base["role"] == "base" and meta["tokenizer.ggml.eos_token_id"] == 2
    assert meta["tokenizer.ggml.eot_token_id"] == 5 and meta["tokenizer.ggml.add_bos_token"] is True
    assert "stop" not in (tmp_path / "base.Modelfile").read_text(encoding="utf-8")
    export_orrery_to_gguf(tmp_path / "orrery", tmp_path / "nomf.gguf", outtype="f32", write_modelfile=False)
    assert not (tmp_path / "nomf.Modelfile").exists()


def test_gguf_bos_guard_accepts_the_training_chat_templates(tmp_path, tok_dir):
    from transformers import PreTrainedTokenizerFast

    from orrery.posttrain_code import CHAT_TEMPLATE

    model_dir = tmp_path / "orrery"
    _save_model(model_dir, tok_dir)
    # a post-trained v1 checkpoint: template carries no BOS -> auto role is chat, no BOS added
    tok = configure_chat_tokenizer(PreTrainedTokenizerFast.from_pretrained(model_dir, local_files_only=True))
    tok.save_pretrained(model_dir)
    v1_info = export_orrery_to_gguf(model_dir, tmp_path / "v1.gguf", outtype="f32")
    assert v1_info["modelfile_path"] is not None and v1_info["modelfile_skipped_reason"] is None
    meta = read_gguf_header(tmp_path / "v1.gguf")["metadata"]
    assert meta["tokenizer.chat_template"] == CHAT_TEMPLATE
    assert meta["tokenizer.ggml.eos_token_id"] == 5 and meta["tokenizer.ggml.add_bos_token"] is False

    # an earlier pre-toggle v1 checkpoint still gets a Modelfile without warning
    tok.chat_template = formats.CHAT_TEMPLATE_JINJA_V1_PLAIN
    tok.save_pretrained(model_dir)
    plain_v1_info = export_orrery_to_gguf(model_dir, tmp_path / "v1_plain.gguf", outtype="f32")
    assert plain_v1_info["modelfile_path"] is not None and plain_v1_info["modelfile_skipped_reason"] is None
    assert read_gguf_header(tmp_path / "v1_plain.gguf")["metadata"]["tokenizer.chat_template"] == formats.CHAT_TEMPLATE_JINJA_V1_PLAIN

    # a pre-v1 post-trained checkpoint: its template writes <bos> itself. This used to be refused outright.
    legacy = configure_chat_tokenizer(PreTrainedTokenizerFast.from_pretrained(model_dir, local_files_only=True), legacy=True)
    assert legacy.chat_template == LEGACY_CHAT_TEMPLATE
    legacy.save_pretrained(model_dir)
    info = export_orrery_to_gguf(model_dir, tmp_path / "legacy.gguf", outtype="f32")
    assert info["role"] == "chat" and info["modelfile_path"] is None
    assert "not the Orrery runtime format v1" in info["modelfile_skipped_reason"]
    assert not (tmp_path / "legacy.Modelfile").exists()
    meta = read_gguf_header(tmp_path / "legacy.gguf")["metadata"]
    assert meta["tokenizer.chat_template"] == LEGACY_CHAT_TEMPLATE and meta["tokenizer.ggml.add_bos_token"] is False

    # a base export of a BOS-writing template still refuses (llama.cpp would add a second BOS)
    with pytest.raises(ValueError, match="BOS"):
        export_orrery_to_gguf(model_dir, tmp_path / "base_legacy.gguf", outtype="f32", role="base")


def test_legacy_chat_export_keeps_eos_so_multi_turn_history_renders_as_trained(tmp_path, tok_dir):
    import jinja2
    from transformers import PreTrainedTokenizerFast

    model_dir = tmp_path / "orrery"
    _save_model(model_dir, tok_dir)
    legacy = configure_chat_tokenizer(PreTrainedTokenizerFast.from_pretrained(model_dir, local_files_only=True), legacy=True)
    legacy.save_pretrained(model_dir)
    history = [{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"},
               {"role": "user", "content": "c"}, {"role": "assistant", "content": "d"}]
    trained = legacy.apply_chat_template(history, tokenize=False)
    assert "<|im_end|><eos>\n" in trained

    export_orrery_to_gguf(model_dir, tmp_path / "legacy.gguf", outtype="f32")
    meta = read_gguf_header(tmp_path / "legacy.gguf")["metadata"]
    assert meta["tokenizer.ggml.eos_token_id"] == 2 and meta["tokenizer.ggml.eot_token_id"] == 5
    tokens = meta["tokenizer.ggml.tokens"]
    env = jinja2.Environment()
    env.globals["raise_exception"] = lambda message: (_ for _ in ()).throw(ValueError(message))
    rendered = env.from_string(meta["tokenizer.chat_template"]).render(
        messages=history, bos_token=tokens[meta["tokenizer.ggml.bos_token_id"]],
        eos_token=tokens[meta["tokenizer.ggml.eos_token_id"]], add_generation_prompt=False)
    assert rendered == trained

    export_orrery_to_hf_qwen3(model_dir, tmp_path / "hf", role="chat", dtype="float32")
    hf_tok = AutoTokenizer.from_pretrained(tmp_path / "hf", local_files_only=True)
    assert hf_tok.eos_token == "<eos>"
    assert hf_tok.apply_chat_template(history, tokenize=False) == trained
    assert json.loads((tmp_path / "hf" / "generation_config.json").read_text(encoding="utf-8"))["eos_token_id"] == [5, 2]
