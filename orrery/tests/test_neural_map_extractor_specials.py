"""Neural Map extractor labels special tokens with the tokenizer's real names."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

from orrery import formats

ROOT = Path(__file__).resolve().parents[2]
EXTRACTOR = ROOT / "orrery-zero" / "ops" / "neural_map" / "extractor.py"


@pytest.fixture(scope="module")
def extractor():
    pytest.importorskip("safetensors")
    spec = importlib.util.spec_from_file_location("neural_map_extractor", EXTRACTOR)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_fallback_special_names_match_the_runtime_format(extractor):
    for tid, name in extractor.SPECIAL_NAMES.items():
        assert name == formats.SPECIAL_TOKENS[tid], f"special id {tid}"


def test_tokenizer_added_tokens_take_precedence(extractor, tmp_path: Path):
    vocab = {f"t{i}": i for i in range(24, 64)}
    added = [{"id": i, "content": f"<|custom_{i}|>"} for i in range(24)]
    (tmp_path / "tokenizer.json").write_text(
        json.dumps({"model": {"type": "BPE", "vocab": vocab}, "added_tokens": added}), encoding="utf-8"
    )
    chosen = extractor.select_embedding_tokens(tmp_path)
    specials = {c["id"]: c["text"] for c in chosen if c["cat"] == "special"}
    assert specials[9] == "<|custom_9|>"
    assert specials[13] == "<|custom_13|>"


def test_fallback_used_without_a_tokenizer(extractor, tmp_path: Path):
    chosen = extractor.select_embedding_tokens(tmp_path)
    specials = {c["id"]: c["text"] for c in chosen if c["cat"] == "special"}
    assert specials[9] == "<|tool|>"
    assert specials[11] == "<|fim_suffix|>"
    assert specials[12] == "<|fim_middle|>"
