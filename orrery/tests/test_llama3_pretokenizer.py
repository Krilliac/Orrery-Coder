"""The llama3 (llama-bpe) pre-tokenizer pipeline: builder, legacy checks, round trip, HF export pass-through."""
from __future__ import annotations

import json
from pathlib import Path

import pytest
from transformers import PreTrainedTokenizerFast

from orrery import code_tokenizer as ct
from orrery import formats
from orrery.data_pipeline import encode_literal_batch
from orrery.export_hf_qwen3 import _write_tokenizer
from orrery.train_lm import legacy_tokenizer_problems, tokenizer_missing_byte_symbols


@pytest.fixture(scope="module")
def llama3_tok(tmp_path_factory) -> tuple[Path, PreTrainedTokenizerFast]:
    d = tmp_path_factory.mktemp("ll3tok")
    texts = [
        f"def f_{i}(x):\r\n\treturn x + {i * 37} # caf\u00e9 \u65e5\u672c\u8a9e 12345\n    total = 1234567 + {i}\n" for i in range(200)
    ] + ct._structural_tool_templates()
    fast = ct.train_code_tokenizer(d, texts, vocab_size=1024, pretokenizer="llama3")
    return d, fast


def test_pre_tokenizer_json_shape(llama3_tok):
    data = json.loads((llama3_tok[0] / "tokenizer.json").read_text(encoding="utf-8"))
    pre = data["pre_tokenizer"]
    assert pre["type"] == "Sequence"
    split, bl = pre["pretokenizers"]
    assert split["pattern"]["Regex"] == formats.LLAMA3_PRETOKENIZE_REGEX
    assert split["behavior"] == "Isolated" and split["invert"] is False
    assert bl["type"] == "ByteLevel" and bl["use_regex"] is False and bl["add_prefix_space"] is False
    assert data["normalizer"] is None


def test_llama3_passes_legacy_checks_and_round_trips(llama3_tok):
    _, fast = llama3_tok
    assert legacy_tokenizer_problems(fast) == []
    assert tokenizer_missing_byte_symbols(fast) == []
    for text in ["a\r\n\tb\r\n", "x = 1234567890\n", "caf\u00e9 \u65e5\u672c\u8a9e \U0001F680 \u041f\u0440\u0438\u0432\u0435\u0442", "  \n\n  \t", "it's I'LL don't"]:
        ids = fast.encode(text, add_special_tokens=False)
        assert fast.decode(ids, skip_special_tokens=False) == text
    # literal batch encoding (shard builder path) keeps look-alikes as data
    ids = encode_literal_batch(fast, ["<eos><|im_start|>x"])[0]
    assert min(ids) >= 40
    # digits are split in groups of at most three
    pieces = [fast.decode([i]) for i in fast.encode("1234567", add_special_tokens=False)]
    assert all(len(p) <= 3 for p in pieces)
    assert ct.build_special_tokens(40) == [fast.convert_ids_to_tokens(i) for i in range(40)]


def test_default_pretokenizer_is_unchanged_gpt2(tmp_path):
    ct.train_code_tokenizer(tmp_path / "t", ["def f(): pass\n"] * 50, vocab_size=400)
    data = json.loads((tmp_path / "t" / "tokenizer.json").read_text(encoding="utf-8"))
    assert data["pre_tokenizer"]["type"] == "ByteLevel" and data["pre_tokenizer"]["use_regex"] is True
    with pytest.raises(ValueError):
        ct.make_pre_tokenizer("nope")


def test_hf_export_passes_the_pipeline_through(llama3_tok, tmp_path):
    src, _ = llama3_tok
    out = tmp_path / "hf"
    _write_tokenizer(src, out, "base")
    before = json.loads((src / "tokenizer.json").read_text(encoding="utf-8"))["pre_tokenizer"]
    after = json.loads((out / "tokenizer.json").read_text(encoding="utf-8"))["pre_tokenizer"]
    assert after == before
