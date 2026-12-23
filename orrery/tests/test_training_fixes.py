"""CPU-only regression tests for the training-system fixes (tokenizer, data, checkpointing, schedule, card, SparseLoCo).

Every test here runs on small local synthetic corpora and a monkeypatched micro preset; nothing touches
the GPU or the network.
"""
from __future__ import annotations

import json
import math
import os
import random
import signal
import sys
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
from transformers import PreTrainedTokenizerFast

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

import orrery.checkpointing as checkpointing  # noqa: E402
import orrery.data_pipeline as data_pipeline  # noqa: E402
import orrery.train_lm as train_lm  # noqa: E402
from orrery.data_pipeline import PinnedShardLoader, prepare_shards, verify_manifest  # noqa: E402
from orrery.sparseloco import SparseLoCoCoordinator, SparseLoCoWorker  # noqa: E402


# --------------------------------------------------------------------------------------
# Shared helpers
# --------------------------------------------------------------------------------------
def _gpt2_byte_symbols() -> list[str]:
    """The GPT-2 byte -> printable unicode symbol table (independent of the code under test)."""
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(0xA1, 0xAC + 1)) + list(range(0xAE, 0xFF + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    table = dict(zip(bs, (chr(c) for c in cs)))
    return [table[b] for b in range(256)]


def _prose_docs(n_docs: int, with_marker: bool = True) -> list[dict[str, str]]:
    """Plain lowercase prose only: no braces, tabs, CRs, emoji or CJK, so a naive BPE never sees those bytes."""
    words = "the quick brown fox jumps over a lazy river while energy equals mass times light squared".split()
    docs = []
    for i in range(n_docs):
        body = " ".join(words[(i + j) % len(words)] for j in range(40))
        marker = f"doc{i:05d} " if with_marker else ""
        docs.append({"text": f"{marker}{body}. observation number {i} of experiment {i * 7}.\n"})
    return docs


class _FakeStreamingDataset:
    """Stands in for a Hugging Face streaming dataset (iterable, with a no-op ``shuffle``)."""

    def __init__(self, rows):
        self.rows = list(rows)

    def shuffle(self, seed=None, buffer_size=1000):
        return self

    def __iter__(self):
        return iter(self.rows)


def _legacy_tokenizer_dir(tmp_path: Path, docs: list[dict[str, str]]) -> Path:
    """A small fixture tokenizer built directly with ``tokenizers`` (not with the code under test)."""
    tok_dir = tmp_path / "fixture_tok"
    tok_dir.mkdir(parents=True, exist_ok=True)
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=400,
        min_frequency=2,
        special_tokens=["<pad>", "<bos>", "<eos>", "<unk>"],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=False,
    )
    tok.train_from_iterator((d["text"] for d in docs), trainer=trainer)
    tok.save(str(tok_dir / "tokenizer.json"))
    fast = PreTrainedTokenizerFast(
        tokenizer_file=str(tok_dir / "tokenizer.json"),
        bos_token="<bos>",
        eos_token="<eos>",
        pad_token="<pad>",
        unk_token="<unk>",
    )
    fast.save_pretrained(tok_dir)
    return tok_dir


MICRO_PRESET = dict(
    hidden_size=48,
    intermediate_size=96,
    num_prelude_layers=0,
    num_trunk_layers=2,
    num_coda_layers=0,
    num_recursions=1,
    max_recursions=1,
    num_attention_heads=3,
    num_key_value_heads=1,
    deltanet_heads=3,
    deltanet_head_dim=16,
    deltanet_chunk_size=8,
    deltanet_decay_mode="mamba2",
    prelude_layer_types=[],
    trunk_layer_types=["gqa", "gqa"],
    coda_layer_types=[],
    loop_lora_rank=0,
    use_loop_cond=False,
    use_prelude_injection=False,
    use_mor_gating=False,
    use_engram=False,
    num_experts=1,
    logit_softcap=30.0,
    use_chunked_ce=True,
    use_value_residual=False,
    max_position_embeddings=64,
)


@pytest.fixture()
def run_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Tokenizer + legacy single-shard data dir + a CPU-only micro 'tiny' preset for ``train_lm.main``."""
    docs = _prose_docs(260)
    tok_dir = _legacy_tokenizer_dir(tmp_path, docs)
    data_dir = tmp_path / "data"
    prepare_shards(
        out_dir=data_dir,
        tokenizer_dir=tok_dir,
        dataset="synthetic/unit-test",
        config="v1",
        skip_tokenizer_docs=0,
        val_docs=20,
        train_tokens=6000,
        dataset_iter=docs,
    )
    monkeypatch.setitem(train_lm.PRESETS, "tiny", dict(MICRO_PRESET))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    out_dir = tmp_path / "out"

    def _argv(*extra: str) -> list[str]:
        return [
            "--preset", "tiny",
            "--data-dir", str(data_dir),
            "--tokenizer-dir", str(tok_dir),
            "--allow-legacy-tokenizer",  # the fixture tokenizer has 4 specials and no <bos> post-processor
            "--out", str(out_dir),
            "--optimizer", "adamw",
            "--seq-len", "16",
            "--batch-size", "2",
            "--grad-accum", "1",
            "--warmup", "1",
            "--eval-every", "0",
            "--log-every", "1",
            "--skip-samples",
            *extra,
        ]

    return {"argv": _argv, "out": out_dir, "data": data_dir, "tok": tok_dir, "tmp": tmp_path}


def _patch_training_forward(monkeypatch: pytest.MonkeyPatch, hook):
    """Wrap ``OrreryForCausalLM.forward``; ``hook(call_index, out)`` runs on training-mode calls only."""
    orig = train_lm.OrreryForCausalLM.forward
    counter = {"n": 0}

    def wrapped(self, *args, **kwargs):
        out = orig(self, *args, **kwargs)
        if self.training:
            counter["n"] += 1
            replaced = hook(counter["n"], out)
            if replaced is not None:
                out = replaced
        return out

    monkeypatch.setattr(train_lm.OrreryForCausalLM, "forward", wrapped)
    return counter


def _load_state(path: Path) -> dict:
    return torch.load(path, map_location="cpu", weights_only=False)


def _only_run_dir(out_dir: Path) -> Path:
    """The run directory of an ``--out`` that holds exactly one run (``<out>/runs/<run_id>``)."""
    runs = sorted(p for p in (out_dir / "runs").iterdir() if p.is_dir())
    assert len(runs) == 1, f"expected one run under {out_dir / 'runs'}, found {[p.name for p in runs]}"
    return runs[0]


def _release_dir(out_dir: Path) -> Path:
    """The per-run release directory (``<out>/orrery-<preset>-<run_id>``) of an ``--out`` holding exactly one."""
    found = sorted(p for p in out_dir.glob("orrery-*") if (p / "training_metrics.json").is_file())
    assert len(found) == 1, f"expected one release under {out_dir}, found {[p.name for p in found]}"
    return found[0]


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


# --------------------------------------------------------------------------------------
# 1. Tokenizer
# --------------------------------------------------------------------------------------
ROUNDTRIP_TEXT = (
    "".join(chr(c) for c in range(0x20, 0x7F))
    + " {\"k\": [1, 2], 'v': {}}\tTAB\r\nCRLF\nLF "
    + "emoji \U0001F600\U0001F680 CJK 中文日本語 한국어 café"
)


def _build_small_tokenizer(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> PreTrainedTokenizerFast:
    import datasets

    docs = _prose_docs(400)
    monkeypatch.setattr(datasets, "load_dataset", lambda *a, **k: _FakeStreamingDataset(docs))
    return train_lm.build_or_load_tokenizer(tmp_path / "new_tok", "synthetic/local", "v1", vocab_size=600)


def test_tokenizer_has_all_256_byte_symbols_and_roundtrips(tmp_path, monkeypatch):
    tok = _build_small_tokenizer(tmp_path, monkeypatch)
    vocab = tok.get_vocab()
    missing = [b for b, sym in enumerate(_gpt2_byte_symbols()) if sym not in vocab]
    assert missing == [], f"byte symbols missing from the vocab: {[hex(b) for b in missing]}"

    ids = tok.encode(ROUNDTRIP_TEXT, add_special_tokens=False)
    assert tok.unk_token_id is not None and tok.unk_token_id not in ids
    assert tok.decode(ids) == ROUNDTRIP_TEXT

    all_bytes = bytes(range(256)).decode("latin-1")
    assert tok.decode(tok.encode(all_bytes, add_special_tokens=False)) == all_bytes


def test_tokenizer_bos_post_processor_and_reserved_specials(tmp_path, monkeypatch):
    tok = _build_small_tokenizer(tmp_path, monkeypatch)
    ids = tok("The solar system")["input_ids"]
    assert ids[0] == tok.bos_token_id, "inference prompts must start with BOS like training documents"
    assert tok.encode("The solar system", add_special_tokens=False)[0] != tok.bos_token_id
    assert tok.decode(ids, skip_special_tokens=True) == "The solar system"

    vocab = tok.get_vocab()
    assert [vocab[t] for t in ("<pad>", "<bos>", "<eos>", "<unk>")] == [0, 1, 2, 3]
    for marker in ("<|im_start|>", "<|im_end|>", "<|system|>", "<|user|>", "<|assistant|>", "<|tool|>"):
        assert marker in vocab
        assert tok.encode(f"a{marker}b", add_special_tokens=False).count(vocab[marker]) == 1
    tok_json = json.loads((tmp_path / "new_tok" / "tokenizer.json").read_text(encoding="utf-8"))
    specials = [t for t in tok_json["added_tokens"] if t.get("special")]
    assert len(specials) == 64
    assert sorted(t["id"] for t in specials) == list(range(64))
    assert "<|reserved_0|>" in vocab
    assert tok_json["model"]["unk_token"] == "<unk>"


def test_tokenizer_default_vocab_and_sample_flags():
    args = train_lm.build_arg_parser().parse_args([])
    assert args.vocab_size == 32768
    assert args.tokenizer_sample_bytes == 1 << 30


def test_tokenizer_sample_is_spread_and_seeded():
    docs = _prose_docs(2000)
    texts = [d["text"] for d in docs]
    target = sum(len(t.encode("utf-8")) for t in texts[:100])
    picked_a = list(train_lm.sample_tokenizer_texts(iter(docs), target_bytes=target, seed=7, keep_prob=0.1))
    picked_b = list(train_lm.sample_tokenizer_texts(iter(docs), target_bytes=target, seed=7, keep_prob=0.1))
    picked_c = list(train_lm.sample_tokenizer_texts(iter(docs), target_bytes=target, seed=8, keep_prob=0.1))
    assert picked_a == picked_b
    assert picked_a != picked_c
    assert sum(len(t.encode("utf-8")) for t in picked_a) >= target
    idx = [texts.index(t) for t in picked_a]
    assert max(idx) > 500, "sample must reach well past the head of the dataset"
    assert idx != list(range(len(idx)))


def test_new_tokenizer_is_readable_by_gguf_exporter(tmp_path, monkeypatch):
    from orrery.export_gguf import (
        LLAMA_TOKEN_TYPE_CONTROL, LLAMA_TOKEN_TYPE_UNKNOWN, LLAMA_TOKEN_TYPE_USER_DEFINED, _load_tokenizer_payload,
    )

    tok = _build_small_tokenizer(tmp_path, monkeypatch)
    payload = _load_tokenizer_payload(tmp_path / "new_tok", vocab_size=len(tok), cfg={})
    assert len(payload["tokens"]) == len(tok)
    assert (payload["pad_token_id"], payload["bos_token_id"], payload["eos_token_id"], payload["unk_token_id"]) == (0, 1, 2, 3)
    types = payload["token_types"]
    assert types[3] == LLAMA_TOKEN_TYPE_UNKNOWN
    # 63 non-unk specials, of which the six tool/think markers are exported as user-defined (Qwen3 convention).
    assert sum(1 for t in types if t == LLAMA_TOKEN_TYPE_CONTROL) == 57
    assert sum(1 for t in types if t == LLAMA_TOKEN_TYPE_USER_DEFINED) == 6
    assert len(payload["merges"]) > 0


# --------------------------------------------------------------------------------------
# 2. Data pipeline
# --------------------------------------------------------------------------------------
def _marker_docs(tok_dir: Path, shard_path: Path) -> list[str]:
    tok = PreTrainedTokenizerFast.from_pretrained(tok_dir)
    arr = np.fromfile(shard_path, dtype=np.uint16)
    text = tok.decode(arr.tolist(), skip_special_tokens=True)
    return [seg[:5] for seg in text.split("doc")[1:]]


def test_multi_shard_prep_shuffle_manifest_and_resume(tmp_path):
    docs = _prose_docs(400)
    tok_dir = _legacy_tokenizer_dir(tmp_path, docs)
    kwargs = dict(
        tokenizer_dir=tok_dir,
        dataset="synthetic/unit-test",
        config="v1",
        skip_tokenizer_docs=0,
        val_docs=10,
        dataset_iter=docs,
        shard_tokens=2000,
        shuffle_seed=11,
    )
    out_a = tmp_path / "shards_a"
    manifest = prepare_shards(out_dir=out_a, train_tokens=6000, **kwargs)
    shards = data_pipeline.manifest_train_shards(manifest)
    assert len(shards) >= 3
    assert [s["filename"] for s in shards[:3]] == ["train_000.bin", "train_001.bin", "train_002.bin"]
    assert sum(s["num_tokens"] for s in shards) == manifest["token_counts"]["train"] >= 6000
    for s in shards:
        assert data_pipeline.compute_file_sha256(out_a / s["filename"]) == s["sha256"]
    verify_manifest(out_a, tokenizer_dir=tok_dir)

    # Doc-level shuffle: each shard holds a contiguous doc range, in a seeded non-sequential order.
    first = _marker_docs(tok_dir, out_a / "train_000.bin")
    lo, hi = shards[0]["doc_range"]
    assert sorted(first) == [f"{i:05d}" for i in range(lo, hi)]
    assert first != sorted(first), "documents inside a shard must be shuffled"
    out_b = tmp_path / "shards_b"
    prepare_shards(out_dir=out_b, train_tokens=6000, **kwargs)
    assert _marker_docs(tok_dir, out_b / "train_000.bin") == first, "same seed -> same order"
    out_c = tmp_path / "shards_c"
    prepare_shards(out_dir=out_c, train_tokens=6000, **{**kwargs, "shuffle_seed": 12})
    assert _marker_docs(tok_dir, out_c / "train_000.bin") != first

    # Resume/append: more tokens requested -> finished shards are kept byte-for-byte and not rewritten.
    before = {s["filename"]: (s["sha256"], os.stat(out_a / s["filename"]).st_mtime_ns) for s in shards}
    manifest2 = prepare_shards(out_dir=out_a, train_tokens=10000, resume=True, **kwargs)
    shards2 = data_pipeline.manifest_train_shards(manifest2)
    assert len(shards2) > len(shards)
    assert manifest2["token_counts"]["train"] >= 10000
    finished = [s for s in shards if s["num_tokens"] >= 2000]
    assert len(finished) >= 2
    for s in shards2[: len(finished)]:
        assert before[s["filename"]] == (s["sha256"], os.stat(out_a / s["filename"]).st_mtime_ns)
    ranges = [tuple(s["doc_range"]) for s in shards2]
    assert all(a[1] == b[0] for a, b in zip(ranges, ranges[1:])), "shard doc ranges must be contiguous and disjoint"
    verify_manifest(out_a, tokenizer_dir=tok_dir)

    # A one-pass prep of the same target yields the same shards as prep + append.
    out_d = tmp_path / "shards_d"
    manifest_d = prepare_shards(out_dir=out_d, train_tokens=10000, **kwargs)
    assert [s["sha256"] for s in data_pipeline.manifest_train_shards(manifest_d)] == [s["sha256"] for s in shards2]


def test_loader_reads_across_shards(tmp_path):
    parts = [np.arange(0, 70, dtype=np.uint16), np.arange(70, 100, dtype=np.uint16), np.arange(100, 205, dtype=np.uint16)]
    paths = []
    for i, part in enumerate(parts):
        p = tmp_path / f"train_{i:03d}.bin"
        p.write_bytes(part.tobytes())
        paths.append(p)
    with PinnedShardLoader(paths, seq_len=8, batch_size=3, pin_memory=False) as loader:
        assert loader.total_tokens == 205
        got = []
        for _ in range(8):
            x, _ = loader.next_batch("cpu")
            got.extend(x.reshape(-1).tolist())
        assert got == list(range(192))
        state = loader.state_dict()
    with PinnedShardLoader(paths, seq_len=8, batch_size=3, pin_memory=False, allow_epochs=True) as again:
        again.load_state_dict(state)
        assert again.cursor == 192
    with (
        PinnedShardLoader(paths, seq_len=5, batch_size=4, worker_rank=0, world_size=2, pin_memory=False) as w0,
        PinnedShardLoader(paths, seq_len=5, batch_size=4, worker_rank=1, world_size=2, pin_memory=False) as w1,
    ):
        a = [int(v) for _ in range(5) for v in w0.next_batch("cpu")[0].reshape(-1)]
        b = [int(v) for _ in range(5) for v in w1.next_batch("cpu")[0].reshape(-1)]
        assert a == list(range(0, 100)) and b == list(range(103, 203))


def test_loader_wrap_raises_unless_allow_epochs_and_epochs_use_seeded_offsets(tmp_path, capsys):
    shard = tmp_path / "train.bin"
    shard.write_bytes(np.arange(1, 1001, dtype=np.uint16).tobytes())

    with PinnedShardLoader(shard, seq_len=10, batch_size=7, pin_memory=False) as strict:
        for _ in range(14):
            strict.next_batch("cpu")
        with pytest.raises(RuntimeError, match="allow"):
            strict.next_batch("cpu")
        assert strict.epoch == 0

    def _epoch_starts(seed: int) -> list[int]:
        starts = []
        with PinnedShardLoader(shard, seq_len=10, batch_size=10, pin_memory=False, allow_epochs=True, epoch_seed=seed) as ld:
            for i in range(40):
                x, _ = ld.next_batch("cpu")
                if i % 10 == 0:
                    starts.append(int(x.reshape(-1)[0]))
            assert ld.epoch == 3
        return starts

    starts = _epoch_starts(5)
    assert starts[0] == 1, "epoch 0 starts at the head of the shard"
    assert len(set(starts)) == 4, f"each epoch must start at a different window offset, got {starts}"
    assert _epoch_starts(5) == starts
    assert _epoch_starts(6) != starts
    assert "epoch 1" in capsys.readouterr().out

    # Every epoch still covers every token exactly once.
    with PinnedShardLoader(shard, seq_len=10, batch_size=10, pin_memory=False, allow_epochs=True, epoch_seed=5) as ld:
        for _ in range(10):
            ld.next_batch("cpu")
        second = sorted(int(v) for _ in range(10) for v in ld.next_batch("cpu")[0].reshape(-1))
        assert second == list(range(1, 1001))


def test_validation_slice_is_fixed_in_tokens(tmp_path):
    val = tmp_path / "val.bin"
    val.write_bytes(np.arange(0, 5000, dtype=np.uint16).tobytes())

    def _tokens(seq_len: int, batch_size: int) -> list[int]:
        batches = data_pipeline.load_val_tokens(val, seq_len=seq_len, batch_size=batch_size, val_tokens=2048)
        assert all(b.dtype == torch.int64 and b.shape[1] == seq_len and b.shape[0] <= batch_size for b in batches)
        return [int(v) for b in batches for v in b.reshape(-1)]

    ref = _tokens(16, 4)
    assert ref == list(range(2048))
    assert _tokens(64, 3) == ref
    assert _tokens(128, 8) == ref
    assert _tokens(32, 7) == ref
    assert train_lm.build_arg_parser().parse_args([]).val_tokens == 2_097_152


def test_legacy_single_train_bin_manifest_still_loads(run_env):
    manifest = verify_manifest(run_env["data"], tokenizer_dir=run_env["tok"])
    assert manifest["format_version"] == 1
    assert manifest["shards"]["train"]["filename"] == "train.bin"
    shards = data_pipeline.manifest_train_shards(manifest)
    assert [s["filename"] for s in shards] == ["train.bin"]
    metrics = train_lm.main(run_env["argv"]("--steps", "3"))
    assert metrics["steps_completed"] == 3


def test_training_run_past_the_data_raises_unless_allow_epochs(run_env):
    # 6000 train tokens, 32 tokens per step -> 250 steps wrap the data.
    with pytest.raises((RuntimeError, ValueError), match="allow-epochs"):
        train_lm.main(run_env["argv"]("--steps", "250", "--save-state-every", "0"))


def test_training_over_multi_shard_data_with_allow_epochs_and_legacy_val_batches(run_env, tmp_path, capsys):
    docs = _prose_docs(260)
    sharded = tmp_path / "sharded"
    manifest = prepare_shards(
        out_dir=sharded, tokenizer_dir=run_env["tok"], dataset="synthetic/unit-test", config="v1",
        skip_tokenizer_docs=0, val_docs=20, train_tokens=3000, dataset_iter=docs, shard_tokens=1200, shuffle_seed=3,
    )
    assert len(data_pipeline.manifest_train_shards(manifest)) >= 2
    argv = run_env["argv"]("--steps", "100", "--save-state-every", "0", "--allow-epochs", "--val-batches", "2")
    argv[argv.index("--data-dir") + 1] = str(sharded)
    metrics = train_lm.main(argv)
    assert metrics["steps_completed"] == 100
    assert metrics["epoch"] >= 1, "3,200 tokens over ~3,000 must cross into a second epoch"
    assert metrics["final_val"]["val_batches"] == 2
    assert len(metrics["data_manifest"]["train_shard_sha256"]) >= 2
    assert "epoch 1 starts at token offset" in capsys.readouterr().out
    epochs = [r["epoch"] for r in _read_jsonl(run_env["out"] / "metrics.jsonl") if r.get("event") == "train"]
    assert epochs[0] == 0 and epochs[-1] >= 1


# --------------------------------------------------------------------------------------
# 3. Checkpointing / loop safety
# --------------------------------------------------------------------------------------
def test_save_defaults_are_safe():
    args = train_lm.build_arg_parser().parse_args([])
    assert args.save_every_minutes == 30
    assert args.allow_resume_mismatch is False
    assert args.allow_epochs is False


def test_save_fsyncs_before_rename(tmp_path, monkeypatch):
    docs = _prose_docs(120)
    tok_dir = _legacy_tokenizer_dir(tmp_path, docs)
    data_dir = tmp_path / "d"
    prepare_shards(out_dir=data_dir, tokenizer_dir=tok_dir, skip_tokenizer_docs=0, val_docs=5, train_tokens=500, dataset_iter=docs)
    events: list[str] = []
    real_fsync, real_replace = os.fsync, os.replace
    monkeypatch.setattr(checkpointing.os, "fsync", lambda fd: (events.append("fsync"), real_fsync(fd))[1])
    monkeypatch.setattr(checkpointing.os, "replace", lambda a, b: (events.append("replace"), real_replace(a, b))[1])
    model = nn.Linear(4, 4)
    checkpointing.save_training_state(
        tmp_path / "s.pt", model=model, optimizer=None, step=1, tokens_seen=10, loader=None,
        tokenizer_dir=tok_dir, manifest_path=data_dir / "manifest.json",
    )
    assert "fsync" in events and "replace" in events
    assert events.index("fsync") < events.index("replace")


def test_nan_model_state_is_never_saved(tmp_path):
    docs = _prose_docs(120)
    tok_dir = _legacy_tokenizer_dir(tmp_path, docs)
    data_dir = tmp_path / "d"
    prepare_shards(out_dir=data_dir, tokenizer_dir=tok_dir, skip_tokenizer_docs=0, val_docs=5, train_tokens=500, dataset_iter=docs)
    model = nn.Linear(4, 4)
    common = dict(optimizer=None, tokens_seen=10, loader=None, tokenizer_dir=tok_dir, manifest_path=data_dir / "manifest.json")
    path = tmp_path / "s.pt"
    checkpointing.save_training_state(path, model=model, step=1, **common)
    with torch.no_grad():
        model.weight[0, 0] = float("nan")
    with pytest.raises(ValueError, match="non-finite"):
        checkpointing.save_training_state(path, model=model, step=2, **common)
    assert _load_state(path)["step"] == 1
    assert not list(tmp_path.glob("s.pt*.tmp*"))


def test_rotation_keeps_last_two_plus_milestones(tmp_path):
    docs = _prose_docs(120)
    tok_dir = _legacy_tokenizer_dir(tmp_path, docs)
    data_dir = tmp_path / "d"
    prepare_shards(out_dir=data_dir, tokenizer_dir=tok_dir, skip_tokenizer_docs=0, val_docs=5, train_tokens=500, dataset_iter=docs)
    model = nn.Linear(4, 4)
    state_path = tmp_path / "ck" / "training_state.pt"
    rot = checkpointing.CheckpointRotator(state_path, keep_last=2)
    common = dict(model=model, optimizer=None, loader=None, tokenizer_dir=tok_dir, manifest_path=data_dir / "manifest.json")
    for step in (10, 20, 30, 40, 50):
        rot.save(step=step, tokens_seen=step * 100, milestone="pre-decay" if step == 20 else None, **common)
    assert sorted(p.name for p in state_path.parent.iterdir()) == ["latest.json", "runs", "training_state.pt"]
    run_dir = _only_run_dir(state_path.parent)
    assert run_dir.name == rot.run_id
    assert sorted(p.name for p in run_dir.iterdir()) == [
        "milestone-pre-decay.pt",
        "run.json",
        "state.step000000040.pt",
        "state.step000000050.pt",
    ]
    assert _load_state(state_path)["step"] == 50
    assert _load_state(run_dir / "milestone-pre-decay.pt")["step"] == 20
    assert _load_state(run_dir / "state.step000000040.pt")["step"] == 40
    assert json.loads((state_path.parent / "latest.json").read_text(encoding="utf-8"))["step"] == 50


def test_nan_loss_aborts_and_keeps_last_good_state(run_env, monkeypatch):
    def hook(n, out):
        if n >= 4:
            out.loss = out.loss * float("nan")
        return out

    _patch_training_forward(monkeypatch, hook)
    with pytest.raises(Exception, match="(?i)non-finite"):
        train_lm.main(run_env["argv"]("--steps", "8", "--save-state-every", "1"))
    state = _load_state(run_env["out"] / "training_state.pt")
    assert state["step"] == 3, "the last good state (step 3) must survive the NaN at step 4"
    assert all(torch.isfinite(v).all() for v in state["model_state_dict"].values() if v.is_floating_point())


def test_keyboard_interrupt_saves_state_and_metrics_jsonl_is_live(run_env, monkeypatch):
    def hook(n, out):
        if n == 5:
            raise KeyboardInterrupt
        return out

    _patch_training_forward(monkeypatch, hook)
    with pytest.raises(KeyboardInterrupt):
        train_lm.main(run_env["argv"]("--steps", "50", "--save-state-every", "0"))
    state = _load_state(run_env["out"] / "training_state.pt")
    assert state["step"] == 4
    assert state["tokens_seen"] == 4 * 32
    assert state["loader_state_dict"]["cursor"] == 4 * 32, "the half-finished step must not advance the saved cursor"

    records = _read_jsonl(run_env["out"] / "metrics.jsonl")
    train_steps = [r["step"] for r in records if r.get("event") == "train"]
    assert train_steps == [1, 2, 3, 4], "metrics must be appended while training, not only at the end"


@pytest.mark.parametrize("graceful", [False, True], ids=["interrupt", "sigterm"])
def test_emergency_checkpoint_restores_rng_at_completed_step(run_env, monkeypatch, graceful):
    def draws():
        return random.random(), np.random.random(), torch.rand(()).item()

    expected = []

    def hook(n, out):
        if n == 5:  # First microbatch after step 2. These draws must be replayed on resume.
            expected.extend(draws())
        if n == 6:
            if graceful:
                raise train_lm._GracefulTermSignal(signal.SIGTERM)
            raise KeyboardInterrupt
        return out

    _patch_training_forward(monkeypatch, hook)
    args = run_env["argv"]("--steps", "5", "--grad-accum", "2", "--milestone-every", "10")
    if graceful:
        train_lm.main(args)
    else:
        with pytest.raises(KeyboardInterrupt):
            train_lm.main(args)
    state = checkpointing.load_state_file(run_env["out"] / "training_state.pt")
    assert state["step"] == 2
    assert state["tokens_seen"] == state["loader_state_dict"]["cursor"] == 128
    checkpointing.restore_rng_state(state["rng_state"])
    assert list(draws()) == expected


@pytest.mark.parametrize(("env_size", "flags"), [
    ("2", []), ("2", ["--ddp"]), ("1", ["--world-size", "2"]), ("1", ["--ddp", "--world-size", "2"]),
])
def test_multirank_resume_refused_before_distributed_setup(monkeypatch, env_size, flags):
    monkeypatch.setenv("WORLD_SIZE", env_size)
    monkeypatch.setenv("RANK", "0")
    monkeypatch.setattr(train_lm.dist, "init_process_group", lambda **_: pytest.fail("started distributed setup"))
    monkeypatch.setattr(train_lm, "_main_body", lambda *a, **kw: pytest.fail("started training setup"))
    with pytest.raises(ValueError, match="--resume-state.*per-rank"):
        train_lm.main(["--device", "cpu", "--resume-state", "latest", *flags])


def test_exception_saves_state_then_resume_validates_arguments(run_env, monkeypatch):
    def hook(n, out):
        if n == 5:
            raise RuntimeError("simulated crash")
        return out

    counter = _patch_training_forward(monkeypatch, hook)
    with pytest.raises(RuntimeError, match="simulated crash"):
        train_lm.main(run_env["argv"]("--steps", "8", "--save-state-every", "0"))
    state_path = run_env["out"] / "training_state.pt"
    assert _load_state(state_path)["step"] == 4

    counter["n"] = 100  # crash hook no longer fires
    for changed in (
        ("--batch-size", "4"),
        ("--seq-len", "8"),
        ("--grad-accum", "2"),
        ("--schedule", "cosine"),
        ("--steps", "12"),
        ("--optimizer", "muon"),
    ):
        argv = run_env["argv"]("--steps", "8", "--save-state-every", "0", "--resume-state", str(state_path), *changed)
        with pytest.raises(ValueError, match="allow-resume-mismatch"):
            train_lm.main(argv)

    metrics = train_lm.main(
        run_env["argv"]("--steps", "8", "--save-state-every", "0", "--resume-state", str(state_path))
    )
    assert metrics["steps_completed"] == 8
    assert metrics["tokens_seen"] == 8 * 32
    # tokens/sec after resume counts this session's tokens only (4 of the 8 steps ran here).
    assert metrics["tokens_per_sec"] < 1.5 * metrics["warm_tokens_per_sec"]

    extended = train_lm.main(
        run_env["argv"](
            "--steps", "10", "--save-state-every", "0", "--resume-state", str(state_path), "--allow-resume-mismatch"
        )
    )
    assert extended["steps_completed"] == 10


def test_interrupted_then_resumed_run_matches_uninterrupted_run(run_env, monkeypatch, tmp_path):
    def _train_losses(out_dir: Path) -> dict[int, float]:
        return {r["step"]: r["loss"] for r in _read_jsonl(out_dir / "metrics.jsonl") if r.get("event") == "train"}

    straight_out = tmp_path / "straight"
    argv = run_env["argv"]("--steps", "8", "--save-state-every", "0", "--grad-accum", "2")
    argv[argv.index("--out") + 1] = str(straight_out)
    train_lm.main(argv)
    reference = _train_losses(straight_out)
    assert sorted(reference) == list(range(1, 9))

    def hook(n, out):
        if n == 10:  # second microbatch of step 5: the cursor is already past the step-4 boundary
            raise KeyboardInterrupt
        return out

    counter = _patch_training_forward(monkeypatch, hook)
    interrupted = run_env["argv"]("--steps", "8", "--save-state-every", "0", "--grad-accum", "2")
    with pytest.raises(KeyboardInterrupt):
        train_lm.main(interrupted)
    counter["n"] = 1000
    train_lm.main(interrupted + ["--resume-state", str(run_env["out"] / "training_state.pt")])
    resumed = _train_losses(run_env["out"])
    assert sorted(resumed) == list(range(1, 9))
    for step in range(1, 9):
        assert resumed[step] == pytest.approx(reference[step], abs=1e-5), f"step {step} diverged after resume"


def test_wall_time_saves_rotate_during_training(run_env):
    train_lm.main(run_env["argv"]("--steps", "6", "--save-state-every", "0", "--save-every-minutes", "0.0000001"))
    assert sorted(p.name for p in run_env["out"].glob("training_state*")) == ["training_state.pt"]
    rolling = sorted(p.name for p in _only_run_dir(run_env["out"]).glob("state.step*.pt"))
    assert rolling == ["state.step000000005.pt", "state.step000000006.pt"]
    assert _load_state(run_env["out"] / "training_state.pt")["step"] == 6


def test_milestones_clock_cap_and_optional_flags(run_env, tmp_path):
    log = tmp_path / "custom_metrics.jsonl"
    metrics = train_lm.main(
        run_env["argv"](
            "--steps", "6", "--save-state-every", "0", "--milestone-every", "2", "--schedule", "cosine",
            "--sync-optimizer-timing", "--metrics-jsonl", str(log), "--seq-warmup-frac", "0.5",
        )
    )
    assert metrics["schedule"] == "cosine" and metrics["min_lr_ratio"] == 0.1
    names = sorted(p.name for p in _only_run_dir(run_env["out"]).glob("milestone-*"))
    assert names == [
        "milestone-final.pt",
        "milestone-step000000002.pt",
        "milestone-step000000004.pt",
    ]
    assert {r["event"] for r in _read_jsonl(log)} >= {"run_start", "train", "eval", "save", "run_end"}

    # Equal-clock runs use a huge --steps cap: no up-front data check, state saved when the clock stops the run.
    capped_out = tmp_path / "capped"
    argv = run_env["argv"]("--steps", "100000", "--save-state-every", "0", "--max-seconds", "0.000001", "--optimizer", "muon")
    argv[argv.index("--out") + 1] = str(capped_out)
    capped = train_lm.main(argv)
    assert capped["stopped_by_clock"] is True and capped["steps_completed"] == 1
    assert _load_state(capped_out / "training_state.pt")["step"] == 1
    assert "muon" in (_release_dir(capped_out) / "README.md").read_text(encoding="utf-8").split("---")[1]


# --------------------------------------------------------------------------------------
# 4. Schedule
# --------------------------------------------------------------------------------------
def test_wsd_floor_is_configurable_and_cosine_is_unchanged():
    wsd = train_lm.make_lr_schedule("wsd", 100, 10)
    assert wsd(50) == 1.0
    assert wsd(85) == 1.0
    assert wsd(99) == pytest.approx(1.0 / 15.0)
    assert train_lm.make_lr_schedule("wsd", 100, 10, min_lr_ratio=0.1)(99) == pytest.approx(0.1 + 0.9 / 15.0)
    cos = train_lm.make_lr_schedule("cosine", 100, 10)
    for step in (0, 5, 10, 40, 99):
        if step < 10:
            expect = (step + 1) / 10
        else:
            expect = 0.1 + 0.45 * (1.0 + math.cos(math.pi * (step - 10) / 90))
        assert cos(step) == pytest.approx(expect, abs=1e-12)
    args = train_lm.build_arg_parser().parse_args([])
    assert args.min_lr_ratio is None and args.total_tokens is None


def test_wsd_schedule_keyed_on_tokens(run_env):
    sched = train_lm.make_lr_schedule("wsd", 1000, 100, unit=10)
    assert sched(0) == pytest.approx(0.1)
    assert sched(500) == 1.0
    assert sched.stable_end == 850
    assert not sched.in_decay(840) and sched.in_decay(850)
    assert sched(925) == pytest.approx(0.5)

    # 32 tokens/step: 320 tokens -> exactly 10 steps, decay phase starts at token 272 (step 9 of 10).
    metrics = train_lm.main(run_env["argv"]("--total-tokens", "320", "--save-state-every", "0"))
    assert metrics["steps_completed"] == 10
    assert metrics["tokens_seen"] == 320


def test_pre_decay_checkpoint_saved_at_start_of_decay(run_env):
    train_lm.main(run_env["argv"]("--steps", "20", "--save-state-every", "0"))
    pre = _only_run_dir(run_env["out"]) / "milestone-pre-decay.pt"
    assert pre.is_file(), "a pre-decay checkpoint must be saved automatically"
    assert _load_state(pre)["step"] == 17  # decay = last 15% of 20 steps = 3 steps
    assert _load_state(run_env["out"] / "training_state.pt")["step"] == 20


# --------------------------------------------------------------------------------------
# 5. Logging: pure CE separately from the total loss
# --------------------------------------------------------------------------------------
def test_pure_ce_is_logged_separately_from_total_loss(run_env, monkeypatch):
    def hook(n, out):
        out.ce_loss = out.loss
        out.loss = out.loss + 5.0
        return out

    _patch_training_forward(monkeypatch, hook)
    train_lm.main(run_env["argv"]("--steps", "3", "--save-state-every", "0"))
    train = [r for r in _read_jsonl(run_env["out"] / "metrics.jsonl") if r.get("event") == "train"]
    assert len(train) == 3
    for rec in train:
        assert rec["loss"] - rec["ce_loss"] == pytest.approx(5.0, abs=1e-3)


# --------------------------------------------------------------------------------------
# 6. Model card
# --------------------------------------------------------------------------------------
def test_model_card_only_claims_enabled_features(run_env):
    metrics = train_lm.main(run_env["argv"]("--steps", "2", "--save-state-every", "0"))
    card = (_release_dir(run_env["out"]) / "README.md").read_text(encoding="utf-8")
    front = card.split("---")[1]
    tags = [line[2:].strip() for line in front.split("tags:")[1].split("datasets:")[0].splitlines() if line.startswith("- ")]
    for absent in ("engram", "flexolmo", "gated-deltanet", "sparseloco", "muon"):
        assert absent not in tags, f"tag {absent!r} claimed on a pure-GQA AdamW checkpoint"
    assert "orrery" in tags and "custom_code" in tags
    lowered = card.lower()
    for phrase in ("dylu", "sparseloco", "flexolmo", "deltanet", "newton-schulz"):
        assert phrase not in lowered, f"card prose mentions {phrase!r} which this checkpoint does not use"
    assert "engram.place_table_on_cpu" not in card
    assert "transformers>=5.25.0" in card
    assert "synthetic/unit-test" in card
    assert "revision" in lowered
    assert "fineweb" not in lowered, "the card must name the dataset the shards were built from"

    # FineWeb-Edu checkpoints carry the pinned dataset revision and the ODC-By attribution.
    cfg = json.loads((_release_dir(run_env["out"]) / "config.json").read_text(encoding="utf-8"))
    fw = dict(metrics, dataset="HuggingFaceFW/fineweb-edu", dataset_config="sample-10BT", dataset_revision="abc123def")
    fw_card = train_lm.build_model_card(fw, cfg, samples=[])
    assert "abc123def" in fw_card
    assert "ODC-By" in fw_card and "Common Crawl" in fw_card


def test_model_card_tags_follow_config():
    from orrery import push_to_hf

    full = {
        "use_engram": True, "num_experts": 5,
        "prelude_layer_types": [], "trunk_layer_types": ["deltanet", "gqa"], "coda_layer_types": [],
    }
    assert set(push_to_hf.card_feature_tags(full, optimizer="muon", sparseloco=True)) == {
        "muon", "flexolmo", "engram", "gated-deltanet", "sparseloco",
    }
    plain = {"use_engram": False, "num_experts": 1, "trunk_layer_types": ["gqa"]}
    assert push_to_hf.card_feature_tags(plain, optimizer="adamw", sparseloco=False) == []


def test_push_to_hf_rejects_overclaiming_card(tmp_path):
    from orrery import push_to_hf

    rel = tmp_path / "rel"
    rel.mkdir()
    (rel / "config.json").write_text(json.dumps({"use_engram": False, "num_experts": 1, "trunk_layer_types": ["gqa"]}))
    (rel / "README.md").write_text("---\nlicense: mit\ntags:\n- orrery\n- engram\n- custom_code\n---\n# x\n", encoding="utf-8")
    with pytest.raises(ValueError, match="engram"):
        push_to_hf.check_model_card(rel)
    (rel / "README.md").write_text("---\nlicense: mit\ntags:\n- orrery\n- custom_code\n---\n# x\n", encoding="utf-8")
    push_to_hf.check_model_card(rel)


# --------------------------------------------------------------------------------------
# 7. SparseLoCo minimal fixes
# --------------------------------------------------------------------------------------
class _FakeCompiled(nn.Module):
    """Stand-in for torch._dynamo.OptimizedModule: nests the real block under ``_orig_mod``."""

    def __init__(self, orig_mod: nn.Module):
        super().__init__()
        self._orig_mod = orig_mod

    def forward(self, *args, **kwargs):
        return self._orig_mod(*args, **kwargs)


class _TiedToy(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(80, 64)
        self.blocks = nn.ModuleList([nn.Linear(64, 64), nn.Linear(64, 64)])
        self.lm_head = nn.Linear(64, 80, bias=False)
        self.lm_head.weight = self.embed.weight


def _compiled_style(model: _TiedToy) -> _TiedToy:
    for i in range(len(model.blocks)):
        model.blocks[i] = _FakeCompiled(model.blocks[i])
    return model


def test_sparseloco_compiled_prefix_roundtrip_and_tied_embedding_sent_once():
    torch.manual_seed(0)
    root = _TiedToy()
    coord = SparseLoCoCoordinator(root, outer_lr=1.0, outer_momentum=0.0)
    host, port = coord.start_http("127.0.0.1", 0)
    try:
        torch.manual_seed(1)
        local = _compiled_style(_TiedToy())
        assert any("_orig_mod" in k for k in local.state_dict())
        worker = SparseLoCoWorker(f"http://{host}:{port}", "compiled-worker", density=1.0)
        worker.pull(local)
        assert torch.allclose(local.blocks[0]._orig_mod.weight, root.blocks[0].weight.to(torch.bfloat16).float())
        assert local.lm_head.weight is local.embed.weight

        with torch.no_grad():
            local.blocks[1]._orig_mod.weight.add_(0.25)
            local.embed.weight.add_(0.5)
        expected_block = local.blocks[1]._orig_mod.weight.detach().clone()
        expected_embed = local.embed.weight.detach().clone()

        import orrery.sparseloco as sl

        sent: dict[str, list[str]] = {}
        real_pack = sl.pack_sparse_delta

        def spy(delta, error_feedback, density=0.05, new_error_feedback=None):
            items = list(delta.items() if hasattr(delta, "items") else delta)  # a mapping or a (name, tensor) stream
            sent["keys"] = sorted(k for k, _ in items)
            return real_pack(items, error_feedback, density=density, new_error_feedback=new_error_feedback)

        sl.pack_sparse_delta = spy
        try:
            rec = worker.push_and_pull(local, local_steps=1)
        finally:
            sl.pack_sparse_delta = real_pack
        assert rec["version"] == 1
        assert not any("_orig_mod" in k for k in sent["keys"])
        assert sum(1 for k in sent["keys"] if k in ("embed.weight", "lm_head.weight")) == 1, sent["keys"]

        # outer_lr=1, momentum=0, dense fp16 payload -> the coordinator lands on the worker's weights.
        assert torch.allclose(local.blocks[1]._orig_mod.weight, expected_block, atol=5e-2)
        assert torch.allclose(local.embed.weight, expected_embed, atol=5e-2)
        assert torch.allclose(local.lm_head.weight, expected_embed, atol=5e-2)
    finally:
        coord.stop_http()


def test_sparseloco_push_content_length_is_capped():
    coord = SparseLoCoCoordinator(_TiedToy())
    host, port = coord.start_http("127.0.0.1", 0, max_push_bytes=4096)
    try:
        req = urllib.request.Request(
            f"http://{host}:{port}/push", data=b"\0" * 8192, method="POST",
            headers={"Content-Type": "application/octet-stream"},
        )
        with pytest.raises(urllib.error.HTTPError) as err:
            urllib.request.urlopen(req, timeout=10)
        assert err.value.code == 413
        assert coord.version == 0
    finally:
        coord.stop_http()


# --------------------------------------------------------------------------------------
# 8. Deep-audit regression tests (grad NaN guard, token-keyed batch-change resume,
#    closed stdout on save/abort, milestone-only saving, LRSchedule validation,
#    SparseLoCo HTTP/NaN/error-feedback safety, push_to_hf sharded + inline YAML)
# --------------------------------------------------------------------------------------
def test_non_finite_gradient_aborts_before_optimizer_step(run_env, monkeypatch):
    """A finite loss with an Inf gradient must raise the guard's own error before optimizer.step().

    Saving is disabled so a save refusal (whose message contains the pytest tmp path) cannot stand in for
    the guard, and the message match is the guard's own text. ``optimizer.step`` is spied on: the poisoned
    step (the 4th) must never reach it.
    """
    orig_clip = torch.nn.utils.clip_grad_norm_
    clip_calls = {"n": 0}
    step_calls = {"n": 0}

    def spy_clip(params, max_norm, *a, **k):
        clip_calls["n"] += 1
        if clip_calls["n"] == 4:
            # Inject an Inf gradient after finite forward+backward (just before clipping)
            for p in params:
                if p.grad is not None:
                    p.grad.fill_(float("inf"))
                    break
        return orig_clip(params, max_norm, *a, **k)

    optimizer_cls = torch.optim.AdamW

    def spy_step(self, *a, **k):
        step_calls["n"] += 1
        return orig_opt_step(self, *a, **k)

    orig_opt_step = optimizer_cls.step
    monkeypatch.setattr(optimizer_cls, "step", spy_step)
    monkeypatch.setattr(torch.nn.utils, "clip_grad_norm_", spy_clip)
    with pytest.raises(checkpointing.NonFiniteStateError, match="Non-finite gradient norm"):
        train_lm.main(
            run_env["argv"]("--steps", "6", "--save-state-every", "0", "--save-every-minutes", "0", "--milestone-every", "0")
        )
    assert clip_calls["n"] == 4
    assert step_calls["n"] == 3, "optimizer.step must run for the 3 clean steps and never for the poisoned one"
    assert not (run_env["out"] / "training_state.pt").exists(), "saving must be disabled in this test"


def test_token_keyed_resume_with_changed_batch_size_reaches_total_tokens(run_env, monkeypatch):
    """Resuming a --total-tokens run with a doubled batch size (--allow-resume-mismatch) must finish the
    remaining tokens rather than exiting immediately with 0 steps."""
    def hook(n, out):
        if n == 6:  # crash after 5 steps * 32 tokens = 160 tokens
            raise RuntimeError("simulated mid-run stop")
        return out

    counter = _patch_training_forward(monkeypatch, hook)
    with pytest.raises(RuntimeError, match="simulated mid-run stop"):
        train_lm.main(run_env["argv"]("--total-tokens", "320", "--save-state-every", "0"))
    state_path = run_env["out"] / "training_state.pt"
    assert _load_state(state_path)["step"] == 5 and _load_state(state_path)["tokens_seen"] == 160

    counter["n"] = 100
    # Double batch-size -> 64 tok/step: 160 remaining tokens need ceil(160/64) = 3 steps -> step 8 (352 tokens).
    metrics = train_lm.main(
        run_env["argv"](
            "--total-tokens", "320", "--batch-size", "4", "--save-state-every", "0",
            "--resume-state", str(state_path), "--allow-resume-mismatch",
        )
    )
    assert metrics["resumed_from_step"] == 5
    assert metrics["steps_completed"] == 8
    assert metrics["tokens_seen"] == 160 + 3 * 64


def test_guard_makes_one_host_transfer_per_step_and_keeps_both_errors(run_env, monkeypatch):
    """Loss and gradient norm reach the host in ONE transfer per optimizer step; the non-finite loss and
    non-finite gradient errors stay distinct."""
    src = Path(train_lm.__file__).read_text(encoding="utf-8").splitlines()
    first = next(i for i, line in enumerate(src, 1) if "Clip first (on the device, no sync)" in line)
    last = next(i for i, line in enumerate(src, 1) if line.strip() == "in_optimizer_step = True")
    guard_file = str(Path(train_lm.__file__))
    transfers: list[int] = []

    def counting(name):
        orig = getattr(torch.Tensor, name)

        def wrapper(self, *a, **k):
            frame = sys._getframe(1)
            if frame.f_code.co_filename == guard_file and first <= frame.f_lineno <= last:
                transfers.append(frame.f_lineno)
            return orig(self, *a, **k)

        monkeypatch.setattr(torch.Tensor, name, wrapper)

    for name in ("item", "tolist", "__float__"):
        counting(name)
    train_lm.main(run_env["argv"]("--steps", "3", "--save-state-every", "0", "--save-every-minutes", "0"))
    assert len(transfers) == 3, f"expected exactly one host transfer per optimizer step, saw lines {transfers}"


def test_non_finite_loss_error_is_distinct_from_gradient_error(run_env, monkeypatch):
    def hook(n, out):
        if n == 2:
            out.loss = out.loss * float("nan")
        return out

    _patch_training_forward(monkeypatch, hook)
    with pytest.raises(checkpointing.NonFiniteStateError) as info:
        train_lm.main(run_env["argv"]("--steps", "4", "--save-state-every", "0", "--save-every-minutes", "0"))
    assert "Non-finite training loss" in str(info.value) and "gradient" not in str(info.value)


def _fake_cpu_engram_model(rows=10, dim=4, touched=(1, 2, 2)):
    import types

    engram = nn.Module()
    engram.table = nn.Embedding(rows, dim)
    engram._touched_bucket_chunks = [torch.tensor(list(touched), dtype=torch.int64)] if touched else []
    engram.table.weight.grad = torch.zeros(rows, dim)
    return types.SimpleNamespace(model=types.SimpleNamespace(engram=engram)), engram


def test_engram_cpu_grad_check_sees_touched_rows_only():
    from orrery.muon import engram_cpu_grads_finite

    model, engram = _fake_cpu_engram_model()
    assert engram_cpu_grads_finite(model)
    engram.table.weight.grad[2, 1] = float("nan")  # a touched row
    assert not engram_cpu_grads_finite(model)
    engram.table.weight.grad[2, 1] = float("inf")
    assert not engram_cpu_grads_finite(model)
    engram.table.weight.grad[2, 1] = 0.0
    engram.table.weight.grad[7, 0] = float("nan")  # untouched: the sparse optimizer never reads it
    assert engram_cpu_grads_finite(model)
    model2, engram2 = _fake_cpu_engram_model(touched=())
    assert engram_cpu_grads_finite(model2)
    engram2.table.weight.grad[7, 0] = float("nan")  # no row list: the optimizer would update densely
    assert not engram_cpu_grads_finite(model2)
    assert engram_cpu_grads_finite(nn.Linear(2, 2))


def test_engram_cpu_grad_check_scans_a_sparse_gradient():
    from orrery.muon import engram_cpu_grads_finite

    model, engram = _fake_cpu_engram_model()
    idx = torch.tensor([[1, 5]])
    engram.table.weight.grad = torch.sparse_coo_tensor(idx, torch.ones(2, 4), (10, 4))
    assert engram.table.weight.grad.is_sparse
    assert engram_cpu_grads_finite(model)
    bad = torch.ones(2, 4)
    bad[1, 2] = float("nan")  # row 5 is not in the touched list; a sparse grad is scanned in full
    engram.table.weight.grad = torch.sparse_coo_tensor(idx, bad, (10, 4))
    assert not engram_cpu_grads_finite(model)


def test_cpu_engram_non_finite_grad_aborts_before_optimizer_step(run_env, monkeypatch):
    """Integration: a NaN in a touched row of the CPU-resident Engram table gradient (outside the clipped
    parameters, so the gradient norm stays finite) must abort before optimizer.step()."""
    preset = dict(MICRO_PRESET, engram_num_buckets=64, engram_dim=48, engram_num_heads=4)
    monkeypatch.setitem(train_lm.PRESETS, "tiny", preset)
    captured: dict = {}
    orig_forward = train_lm.OrreryForCausalLM.forward

    def capture_forward(self, *a, **k):
        captured["model"] = self
        return orig_forward(self, *a, **k)

    monkeypatch.setattr(train_lm.OrreryForCausalLM, "forward", capture_forward)
    orig_clip = torch.nn.utils.clip_grad_norm_
    calls = {"clip": 0, "step": 0}
    norms: list[float] = []

    def spy_clip(params, max_norm, *a, **k):
        calls["clip"] += 1
        if calls["clip"] == 3:
            engram = captured["model"].model.engram
            assert engram.table.weight.device.type == "cpu" and engram._touched_bucket_chunks
            row = int(engram._touched_bucket_chunks[0][0])
            engram.table.weight.grad[row, 0] = float("nan")
        norm = orig_clip(params, max_norm, *a, **k)
        norms.append(float(norm))
        return norm

    orig_step = torch.optim.AdamW.step

    def spy_step(self, *a, **k):
        calls["step"] += 1
        return orig_step(self, *a, **k)

    monkeypatch.setattr(torch.nn.utils, "clip_grad_norm_", spy_clip)
    monkeypatch.setattr(torch.optim.AdamW, "step", spy_step)
    with pytest.raises(checkpointing.NonFiniteStateError, match="Non-finite Engram table gradient"):
        train_lm.main(
            run_env["argv"](
                "--steps", "5", "--engram-mode", "cpu", "--save-state-every", "0", "--save-every-minutes", "0",
            )
        )
    assert calls["clip"] == 3 and math.isfinite(norms[-1]), "the clipped norm must not see the CPU table"
    assert calls["step"] == 2, "optimizer.step must never run for the poisoned step"


def test_second_resume_after_changed_batch_needs_no_mismatch_flag(run_env, monkeypatch):
    """The derived end step of a changed-batch resume must not become the saved ``steps``: a later resume with
    the same (new) arguments has to pass the argument check without --allow-resume-mismatch."""
    crash_at = {6, 102}

    def hook(n, out):
        if n in crash_at:
            raise RuntimeError("simulated mid-run stop")
        return out

    counter = _patch_training_forward(monkeypatch, hook)
    with pytest.raises(RuntimeError, match="simulated mid-run stop"):
        train_lm.main(run_env["argv"]("--total-tokens", "320", "--save-state-every", "0"))
    state_path = run_env["out"] / "training_state.pt"
    assert _load_state(state_path)["step"] == 5

    counter["n"] = 100
    resume_args = ("--total-tokens", "320", "--batch-size", "4", "--save-state-every", "0", "--resume-state", str(state_path))
    # First resume: batch size changed from 2 to 4, so the flag is needed. It runs one step (step 6) and stops.
    with pytest.raises(RuntimeError, match="simulated mid-run stop"):
        train_lm.main(run_env["argv"](*resume_args, "--allow-resume-mismatch"))
    saved = _load_state(state_path)
    assert saved["step"] == 6
    cfg = saved["extra"]["run_config"]
    assert cfg["batch_size"] == 4
    assert cfg["steps"] is None, "no --steps was given, so no configured steps may be recorded"
    assert cfg["end_step"] == 8, "the derived end step is stored separately"

    counter["n"] = 200
    # Second resume with the same arguments as the first, and no --allow-resume-mismatch.
    metrics = train_lm.main(run_env["argv"](*resume_args))
    assert metrics["resumed_from_step"] == 6
    assert metrics["steps_completed"] == 8
    assert metrics["tokens_seen"] == 160 + 3 * 64


def _final_state_of(run_env, *args):
    train_lm.main(run_env["argv"](*args, "--save-state-every", "0"))
    return run_env["out"] / "training_state.pt"


def test_resume_compares_configured_steps_for_token_keyed_runs(run_env):
    """Dropped, added and changed --steps caps on a --total-tokens run are all caught on resume."""
    state = _final_state_of(run_env, "--total-tokens", "320", "--steps", "4")
    assert _load_state(state)["step"] == 4
    # dropped cap: saved steps=4, now none (the run would silently train on to step 10)
    with pytest.raises(checkpointing.ResumeMismatchError, match="steps"):
        train_lm.main(run_env["argv"]("--total-tokens", "320", "--save-state-every", "0", "--resume-state", str(state)))
    # changed cap
    with pytest.raises(checkpointing.ResumeMismatchError, match="steps"):
        train_lm.main(
            run_env["argv"]("--total-tokens", "320", "--steps", "6", "--save-state-every", "0", "--resume-state", str(state))
        )
    # same cap: no error (nothing left to train, so it returns at once)
    metrics = train_lm.main(
        run_env["argv"]("--total-tokens", "320", "--steps", "4", "--save-state-every", "0", "--resume-state", str(state))
    )
    assert metrics["resumed_from_step"] == 4


def test_resume_added_cap_on_uncapped_token_keyed_run_is_caught(run_env, monkeypatch):
    def hook(n, out):
        if n == 3:
            raise RuntimeError("simulated mid-run stop")
        return out

    _patch_training_forward(monkeypatch, hook)
    with pytest.raises(RuntimeError, match="simulated mid-run stop"):
        train_lm.main(run_env["argv"]("--total-tokens", "320", "--save-state-every", "0"))
    state = run_env["out"] / "training_state.pt"
    with pytest.raises(checkpointing.ResumeMismatchError, match="steps"):
        train_lm.main(
            run_env["argv"]("--total-tokens", "320", "--steps", "6", "--save-state-every", "0", "--resume-state", str(state))
        )


def test_legacy_state_with_derived_steps_resumes_with_identical_args(run_env, monkeypatch):
    """A state written before ``end_step`` existed recorded min(--steps, tokens-derived) as ``steps``; resuming
    it with the same arguments (a --steps cap above the token-derived 10) must not report a mismatch."""
    def hook(n, out):
        if n == 3:
            raise RuntimeError("simulated mid-run stop")
        return out

    _patch_training_forward(monkeypatch, hook)
    args = ("--total-tokens", "320", "--steps", "20", "--save-state-every", "0")
    with pytest.raises(RuntimeError, match="simulated mid-run stop"):
        train_lm.main(run_env["argv"](*args))
    state = run_env["out"] / "training_state.pt"
    payload = _load_state(state)
    cfg = payload["extra"]["run_config"]
    assert cfg["steps"] == 20 and cfg["end_step"] == 10
    cfg["steps"] = 10  # the legacy value
    del cfg["end_step"]
    legacy = run_env["out"] / "legacy_state.pt"
    torch.save(payload, legacy)
    metrics = train_lm.main(run_env["argv"](*args, "--resume-state", str(legacy)))
    assert metrics["resumed_from_step"] == 2


def test_broken_stdout_during_save_and_abort_preserves_emergency_state_and_original_error(run_env, monkeypatch):
    """A broken/closed stdout during _save_state or abort handling must not hide the real error or lose the save."""
    import builtins

    def hook(n, out):
        if n == 4:
            raise RuntimeError("real training failure")
        return out

    def broken_print(*args, **kwargs):
        msg = str(args[0]) if args else ""
        if "Saved training state" in msg or "ABORT" in msg or "could not save state" in msg:
            raise BrokenPipeError(32, "simulated closed stdout")
        return builtins.print(*args, **kwargs)

    _patch_training_forward(monkeypatch, hook)
    monkeypatch.setattr(train_lm, "print", broken_print, raising=False)
    monkeypatch.setattr(checkpointing, "print", broken_print, raising=False)  # safe_print lives there
    with pytest.raises(RuntimeError, match="real training failure"):
        train_lm.main(run_env["argv"]("--steps", "6", "--save-state-every", "0"))
    assert _load_state(run_env["out"] / "training_state.pt")["step"] == 3
    events = _read_jsonl(run_env["out"] / "metrics.jsonl")
    assert any(r.get("event") == "save" and r.get("step") == 3 for r in events)
    assert any(r.get("event") == "abort" and "real training failure" in r.get("error", "") for r in events)


def test_milestone_only_mode_saves_milestones_when_periodic_saves_disabled(run_env):
    train_lm.main(
        run_env["argv"]("--steps", "4", "--save-state-every", "0", "--save-every-minutes", "0", "--milestone-every", "2")
    )
    run_dir = _only_run_dir(run_env["out"])
    names = sorted(p.name for p in run_dir.glob("milestone-*.pt"))
    assert "milestone-step000000002.pt" in names and "milestone-final.pt" in names


def test_lr_schedule_validates_decay_frac_and_supports_zero_decay():
    with pytest.raises(ValueError, match="decay_frac"):
        train_lm.make_lr_schedule("wsd", 100, 10, decay_frac=-0.1)
    with pytest.raises(ValueError, match="decay_frac"):
        train_lm.make_lr_schedule("wsd", 100, 10, decay_frac=1.5)
    flat = train_lm.make_lr_schedule("wsd", 100, 10, decay_frac=0.0)
    assert flat.stable_end == 100
    assert not flat.in_decay(99) and flat(99) == 1.0


def test_sparseloco_rejects_bad_http_requests_and_non_finite_delta_and_preserves_ef():
    import io as _io

    torch.manual_seed(0)
    root = _TiedToy()
    coord = SparseLoCoCoordinator(root, outer_lr=1.0, outer_momentum=0.0)
    orig_embed = coord.weights["embed.weight"].clone()
    host, port = coord.start_http("127.0.0.1", 0)
    try:
        # 1. Corrupt payload -> HTTP 400, coordinator untouched
        req_bad = urllib.request.Request(
            f"http://{host}:{port}/push", data=b"not-a-valid-npz", method="POST",
            headers={"Content-Type": "application/octet-stream"},
        )
        with pytest.raises(urllib.error.HTTPError) as err:
            urllib.request.urlopen(req_bad, timeout=10)
        assert err.value.code == 400 and coord.version == 0

        # 2. Malformed integer header -> HTTP 400
        req_hdr = urllib.request.Request(
            f"http://{host}:{port}/push", data=b"x", method="POST",
            headers={"Content-Type": "application/octet-stream", "X-Orrery-Base-Version": "not-an-int"},
        )
        with pytest.raises(urllib.error.HTTPError) as err2:
            urllib.request.urlopen(req_hdr, timeout=10)
        assert err2.value.code == 400 and coord.version == 0

        # 3. Non-finite delta blob -> HTTP 400, coordinator weights untouched
        buf = _io.BytesIO()
        bad_arr = np.full(orig_embed.shape, np.nan, dtype=np.float16).reshape(-1)
        np.savez_compressed(buf, **{"embed.weight__dense": bad_arr})
        req_nan = urllib.request.Request(
            f"http://{host}:{port}/push", data=buf.getvalue(), method="POST",
            headers={"Content-Type": "application/octet-stream"},
        )
        with pytest.raises(urllib.error.HTTPError) as err3:
            urllib.request.urlopen(req_nan, timeout=10)
        assert err3.value.code == 400 and coord.version == 0
        assert torch.equal(coord.weights["embed.weight"], orig_embed)

        # 4. push_and_pull before pull raises RuntimeError
        worker = SparseLoCoWorker(f"http://{host}:{port}", "w1", density=0.1)
        local = _TiedToy()
        with pytest.raises(RuntimeError, match="pull"):
            worker.push_and_pull(local, local_steps=1)

        # 5. Failed push does NOT mutate worker.error_feedback
        worker.pull(local)
        with torch.no_grad():
            local.embed.weight.add_(0.25)
        coord.stop_http()
        # Restart with tiny max_push_bytes so POST fails with 413
        host2, port2 = coord.start_http("127.0.0.1", 0, max_push_bytes=16)
        worker.url = f"http://{host2}:{port2}"
        assert worker.error_feedback == {}
        with pytest.raises(urllib.error.HTTPError) as err4:
            worker.push_and_pull(local, local_steps=1)
        assert err4.value.code == 413
        assert worker.error_feedback == {}, "error_feedback must not mutate when /push fails"
    finally:
        coord.stop_http()


def test_push_to_hf_supports_sharded_safetensors_and_inline_yaml_tags(tmp_path):
    from orrery import push_to_hf

    # Missing directory raises FileNotFoundError clearly
    with pytest.raises(FileNotFoundError, match="does not exist"):
        push_to_hf.main(["--dir", str(tmp_path / "missing"), "--repo-id", "u/m", "--dry-run"])

    # Sharded safetensors release (3B / 9B layout) passes --dry-run when all shards exist
    rel = tmp_path / "sharded_rel"
    rel.mkdir()
    for name in ("configuration_orrery.py", "modeling_orrery.py", "tokenizer.json"):
        (rel / name).write_text("{}", encoding="utf-8")
    (rel / "config.json").write_text(json.dumps({"use_engram": False, "num_experts": 1, "trunk_layer_types": ["gqa"]}))
    (rel / "README.md").write_text("---\nlicense: mit\ntags: [orrery, custom_code]\n---\n# card\n", encoding="utf-8")
    (rel / "LICENSE").write_text("MIT licence text\n", encoding="utf-8")
    from orrery.tests.notice_fixture import MINIMAL_NOTICE

    (rel / "NOTICE.md").write_text(MINIMAL_NOTICE, encoding="utf-8")
    (rel / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"a": "model-00001-of-00002.safetensors", "b": "model-00002-of-00002.safetensors"}}),
        encoding="utf-8",
    )
    (rel / "model-00001-of-00002.safetensors").write_bytes(b"s1")
    with pytest.raises(FileNotFoundError, match="model-00002-of-00002.safetensors"):
        push_to_hf.main(["--dir", str(rel), "--repo-id", "u/m", "--dry-run"])

    (rel / "model-00002-of-00002.safetensors").write_bytes(b"s2")
    push_to_hf.main(["--dir", str(rel), "--repo-id", "u/m", "--dry-run"])

    # Inline YAML sequence and uppercase tag variants are still caught by check_model_card
    (rel / "README.md").write_text("---\nlicense: mit\ntags: [orrery, Engram, custom_code]\n---\n# card\n", encoding="utf-8")
    with pytest.raises(ValueError, match="engram"):
        push_to_hf.check_model_card(rel)
