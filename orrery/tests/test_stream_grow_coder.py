"""Streaming growth keeps existing predictions and respects the slab allocation cap."""
from __future__ import annotations

import hashlib
import json

import pytest
import torch
from safetensors import safe_open
from transformers import AutoModelForCausalLM, AutoTokenizer

from orrery import OrreryForCausalLM
from orrery.grow_model import grow_orrery
from orrery.posttrain_code import CHAT_TEMPLATE, configure_chat_tokenizer
from orrery.stream_grow_coder import stream_grow
from orrery.tests.test_posttrain_code import fixture_model


def _hash_files(root):
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in root.iterdir() if p.is_file()}


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
def test_stream_growth_roundtrip_logits_aliases_and_bounded_large_tensor(tmp_path, dtype):
    torch.set_num_threads(1)
    source, tokenizer = fixture_model(tmp_path)
    configure_chat_tokenizer(tokenizer).save_pretrained(source)
    dense = OrreryForCausalLM.from_pretrained(source).to(dtype)
    dense.save_pretrained(source, safe_serialization=True)
    original = _hash_files(source)
    dst = tmp_path/"streamed"
    receipt = stream_grow(source, dst, num_experts=3, top_k=2, engram_buckets=257,
                          engram_dim=16, engram_heads=4, chunk_bytes=64, shard_bytes=8192, expert_init_noise=0)
    assert _hash_files(source) == original
    assert receipt["max_chunk_bytes"] <= 64
    assert receipt["chunks_written"] > len(receipt["tensor_accounting"])
    assert receipt["dst_params"]["total_params"] > receipt["src_params"]["total_params"]
    index = json.loads((dst/"model.safetensors.index.json").read_text())
    assert "lm_head.weight" not in index["weight_map"]
    assert receipt["tied_aliases"] == {"lm_head.weight": "model.embed_tokens.weight"}
    assert len(set(index["weight_map"].values())) > 1
    sizes = []
    for name in set(index["weight_map"].values()):
        with safe_open(dst/name, framework="pt", device="cpu") as tensors:
            sizes.extend(tensors.get_tensor(k).numel()*tensors.get_tensor(k).element_size() for k in tensors.keys())
    assert max(sizes) > 128
    grown = OrreryForCausalLM.from_pretrained(dst, local_files_only=True, dtype=dtype)
    assert grown.get_input_embeddings().weight is grown.get_output_embeddings().weight
    dense.eval()
    grown.eval()
    ids = torch.tensor([[1, 20, 31, 16, 8, 2]])
    with torch.no_grad():
        torch.testing.assert_close(dense(ids).logits, grown(ids).logits, atol=0, rtol=0)
    # The established in-memory grower must copy the same shared FFN and gate/up
    # parameters. New random router and Engram weights are harmless at step zero.
    reference_path = tmp_path/"reference"
    grow_orrery(source, reference_path, num_experts=3, num_experts_per_tok=2,
                enable_engram=True, engram_num_buckets=257, engram_dim=16,
                engram_num_heads=4, engram_device="cpu", expert_init_noise=0)
    reference = OrreryForCausalLM.from_pretrained(reference_path, dtype=dtype)
    for name, value in grown.state_dict().items():
        if ".ffn.shared_expert." in name or ".ffn.experts." in name or not name.startswith("model.engram.") and ".ffn.router." not in name:
            torch.testing.assert_close(value, reference.state_dict()[name], atol=0, rtol=0)
    assert AutoTokenizer.from_pretrained(dst, local_files_only=True).chat_template == CHAT_TEMPLATE
    exported = AutoModelForCausalLM.from_pretrained(dst, trust_remote_code=True, local_files_only=True, dtype=dtype)
    with torch.no_grad():
        torch.testing.assert_close(grown(ids).logits, exported(ids).logits, atol=0, rtol=0)


def test_stream_growth_is_seeded_and_accepts_source_shards(tmp_path):
    torch.set_num_threads(1)
    source, _ = fixture_model(tmp_path)
    dense = OrreryForCausalLM.from_pretrained(source)
    # Write a standard indexed source rather than the default single-file form.
    (source/"model.safetensors").unlink()
    dense.save_pretrained(source, max_shard_size=4096)
    args = dict(num_experts=3, engram_buckets=64, engram_dim=16, engram_heads=4,
                chunk_bytes=128, shard_bytes=8192, seed=42, expert_init_noise=.001)
    a, b = tmp_path/"a", tmp_path/"b"
    stream_grow(source, a, **args)
    stream_grow(source, b, **args)
    first = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in a.glob("*.safetensors")}
    second = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in b.glob("*.safetensors")}
    assert first == second
    left = OrreryForCausalLM.from_pretrained(a)
    right = OrreryForCausalLM.from_pretrained(b)
    assert all(torch.equal(v, right.state_dict()[k]) for k,v in left.state_dict().items())


def test_stream_growth_fails_before_publish_for_unsupported_bank_and_unknown_tensor(tmp_path):
    source, _ = fixture_model(tmp_path)
    sparse = tmp_path/"sparse"
    stream_grow(source, sparse, num_experts=2, engram_buckets=64, engram_dim=16, engram_heads=4)
    with pytest.raises(ValueError, match="dense core"):
        stream_grow(sparse, tmp_path/"expanded", num_experts=4)
    assert not (tmp_path/"expanded").exists()
    with pytest.raises(ValueError, match="fresh destination"):
        stream_grow(source, sparse)
    from safetensors.torch import load_file, save_file
    weights = load_file(source/"model.safetensors")
    weights["extra.unaccounted"] = torch.ones(4)
    save_file(weights, source/"model.safetensors", metadata={"format":"pt"})
    with pytest.raises(ValueError, match="tensor names"):
        stream_grow(source, tmp_path/"bad")
    assert not (tmp_path/"bad").exists()


def test_stream_writer_failure_removes_partial_destination(tmp_path, monkeypatch):
    import orrery.stream_grow_coder as growth
    source, _ = fixture_model(tmp_path)
    original = _hash_files(source)
    normal = growth._tensor_chunks
    def interrupted(*args, **kwargs):
        yield next(normal(*args, **kwargs))
        raise OSError("injected write interruption")
    monkeypatch.setattr(growth, "_tensor_chunks", interrupted)
    with pytest.raises(OSError, match="write interruption"):
        stream_grow(source, tmp_path/"partial", num_experts=2, engram_buckets=64,
                    engram_dim=16, engram_heads=4, chunk_bytes=64)
    assert not (tmp_path/"partial").exists()
    assert not list(tmp_path.glob(".orrery-grow-*"))
    assert _hash_files(source) == original
