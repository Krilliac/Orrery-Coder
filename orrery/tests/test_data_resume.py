"""CPU-only tests for pretokenized shards, PinnedShardLoader, and exact resumable checkpointing."""
from __future__ import annotations

import json
import random
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn
from transformers import PreTrainedTokenizerFast

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from orrery.checkpointing import (
    extract_clean_model_state_dict,
    load_training_state,
    save_training_state,
)
from orrery.configuration_orrery import OrreryConfig
from orrery.data_pipeline import (
    PinnedShardLoader,
    compute_file_sha256,
    compute_tokenizer_sha256,
    load_manifest,
    load_val_batches,
    load_val_tokens,
    main as data_pipeline_main,
    prepare_shards,
    verify_manifest,
)
from orrery.modeling_orrery import OrreryForCausalLM
from orrery.muon import HybridMuonAdamW, core_parameters
from orrery.train_lm import PackedTokenStream, make_lr_schedule
from orrery.tests.tokenizer_fixture import tiny_tokenizer_dir


FROZEN_TOK_DIR = tiny_tokenizer_dir()
# The tokenizer the untracked data_cache was prepared with (only its integrity test needs it).
REAL_TOK_DIR = ROOT / "orrery" / "hf_release" / "_tokenizer_cache"
DATA_CACHE_DIR = ROOT / "orrery" / "data_cache"


def _synthetic_docs(n_docs: int = 80) -> list[dict[str, str]]:
    """Generate distinct synthetic documents with unique doc markers (and occasional empty docs)."""
    docs: list[dict[str, str]] = []
    for i in range(n_docs):
        if i % 17 == 5:
            docs.append({"text": ""})
            continue
        docs.append(
            {
                "text": (
                    f"DOCMARKER_{i:04d} The quick brown fox jumps over lazy river number {i}. "
                    f"Scientific observation {i}: energy equals mass times light squared in experiment {i * 7}."
                )
            }
        )
    return docs


def _split_bos_eos_docs(tokens: np.ndarray, bos_id: int, eos_id: int) -> list[list[int]]:
    """Split a flat packed uint16 stream back into per-document inner token lists."""
    docs: list[list[int]] = []
    cur: list[int] | None = None
    for tid in tokens.tolist():
        if tid == bos_id:
            assert cur is None, "Encountered <bos> before previous document closed with <eos>"
            cur = []
        elif tid == eos_id:
            assert cur is not None, "Encountered <eos> without matching <bos>"
            docs.append(cur)
            cur = None
        else:
            assert cur is not None, f"Token {tid} found outside <bos>...<eos> envelope"
            cur.append(tid)
    assert cur is None, "Trailing unclosed document missing <eos>"
    return docs


def _tiny_model_config(vocab_size: int) -> OrreryConfig:
    return OrreryConfig(
        vocab_size=vocab_size,
        hidden_size=48,
        intermediate_size=96,
        num_prelude_layers=1,
        num_trunk_layers=2,
        num_coda_layers=1,
        num_recursions=2,
        max_recursions=4,
        num_attention_heads=3,
        num_key_value_heads=1,
        deltanet_heads=3,
        deltanet_head_dim=16,
        deltanet_chunk_size=8,
        prelude_layer_types=["deltanet"],
        trunk_layer_types=["deltanet", "gqa"],
        coda_layer_types=["gqa"],
        loop_lora_rank=4,
        use_engram=True,
        engram_num_buckets=256,
        engram_dim=24,
        engram_num_heads=4,
        engram_device="cpu",
        num_experts=1,
        mtp_steps=0,
        logit_softcap=30.0,
        use_chunked_ce=True,
        chunked_ce_size=16,
        use_value_residual=True,
        max_position_embeddings=128,
    )


class _FakeOptimizedModule(nn.Module):
    """Lightweight stand-in for torch._dynamo.OptimizedModule to test _orig_mod unwrapping on CPU."""

    def __init__(self, orig_mod: nn.Module):
        super().__init__()
        self._orig_mod = orig_mod

    def forward(self, *args, **kwargs):
        return self._orig_mod(*args, **kwargs)


def test_zero_doc_overlap_and_manifest_integrity(tmp_path: Path):
    """Tokenizer-skip, val, and train splits must have zero document overlap and verified SHA-256 manifest."""
    docs = _synthetic_docs(90)
    out_dir = tmp_path / "shards"
    manifest = prepare_shards(
        out_dir=out_dir,
        tokenizer_dir=FROZEN_TOK_DIR,
        dataset="synthetic/unit-test",
        config="v1",
        skip_tokenizer_docs=12,
        val_docs=8,
        train_tokens=500,
        dataset_iter=docs,
        batch_encode_size=5,
    )

    verified = verify_manifest(out_dir, tokenizer_dir=FROZEN_TOK_DIR)
    assert verified["tokenizer_json_sha256"] == compute_tokenizer_sha256(FROZEN_TOK_DIR)
    assert verified["doc_ranges"]["tokenizer_skip"] == [0, 12]
    assert verified["doc_ranges"]["val"] == [12, 20]
    train_start, train_end = verified["doc_ranges"]["train"]
    assert train_start == 20
    assert train_end > train_start
    assert verified["token_counts"]["train"] >= 500
    assert verified["token_counts"]["val"] > 0

    tok = PreTrainedTokenizerFast.from_pretrained(FROZEN_TOK_DIR)
    assert manifest["bos_token_id"] == tok.bos_token_id
    assert manifest["eos_token_id"] == tok.eos_token_id
    assert manifest["pad_token_id"] == tok.pad_token_id

    val_arr = np.fromfile(out_dir / "val.bin", dtype=np.uint16)
    train_arr = np.fromfile(out_dir / "train.bin", dtype=np.uint16)
    val_doc_ids = _split_bos_eos_docs(val_arr, tok.bos_token_id, tok.eos_token_id)
    train_doc_ids = _split_bos_eos_docs(train_arr, tok.bos_token_id, tok.eos_token_id)

    val_texts = [tok.decode(ids) for ids in val_doc_ids]
    train_texts = [tok.decode(ids) for ids in train_doc_ids]

    # Exact doc membership and strict disjointness
    skip_markers = {f"DOCMARKER_{i:04d}" for i in range(0, 12) if docs[i]["text"]}
    val_markers_expected = {f"DOCMARKER_{i:04d}" for i in range(12, 20) if docs[i]["text"]}
    train_markers_expected = {f"DOCMARKER_{i:04d}" for i in range(20, train_end) if docs[i]["text"]}

    val_joined = "\n".join(val_texts)
    train_joined = "\n".join(train_texts)

    for m in skip_markers:
        assert m not in val_joined, f"Tokenizer-skip doc {m} leaked into val.bin"
        assert m not in train_joined, f"Tokenizer-skip doc {m} leaked into train.bin"
    for m in val_markers_expected:
        assert m in val_joined, f"Expected val doc {m} missing from val.bin"
        assert m not in train_joined, f"Val doc {m} leaked into train.bin"
    for m in train_markers_expected:
        assert m in train_joined, f"Expected train doc {m} missing from train.bin"
        assert m not in val_joined, f"Train doc {m} leaked into val.bin"

    # Tampering with shard bytes must fail verify_manifest cleanly
    corrupt_dir = tmp_path / "corrupt"
    shutil.copytree(out_dir, corrupt_dir)
    raw = bytearray((corrupt_dir / "val.bin").read_bytes())
    raw[0] ^= 0xFF
    (corrupt_dir / "val.bin").write_bytes(bytes(raw))
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        verify_manifest(corrupt_dir, tokenizer_dir=FROZEN_TOK_DIR)


def test_exact_shifted_target_parity_with_packed_token_stream(tmp_path: Path):
    """PinnedShardLoader batches and shifted targets must match PackedTokenStream identically."""
    docs = _synthetic_docs(120)
    skip_n = 10
    val_n = 10
    out_dir = tmp_path / "parity_shards"
    prepare_shards(
        out_dir=out_dir,
        tokenizer_dir=FROZEN_TOK_DIR,
        dataset="synthetic/parity",
        config="v1",
        skip_tokenizer_docs=skip_n,
        val_docs=val_n,
        train_tokens=2048,
        dataset_iter=docs,
        batch_encode_size=7,
    )

    tok = PreTrainedTokenizerFast.from_pretrained(FROZEN_TOK_DIR)
    stream_packer = PackedTokenStream(iter(docs[skip_n + val_n :]), tok)
    cpu = torch.device("cpu")

    torch.manual_seed(77)
    model = OrreryForCausalLM(_tiny_model_config(len(tok))).eval()

    with PinnedShardLoader(
        out_dir / "train.bin",
        seq_len=32,
        batch_size=4,
        worker_rank=0,
        world_size=1,
        ring_size=3,
        pin_memory=False,
    ) as loader:
        # 3 batches at (4, 32), then test set_shape -> (8, 16) without cursor loss!
        shapes = [(4, 32), (4, 32), (4, 32), (8, 16), (8, 16)]
        for step_idx, (bsz, slen) in enumerate(shapes):
            prev_cursor = loader.cursor
            loader.set_shape(bsz, slen)
            assert loader.cursor == prev_cursor, "set_shape must preserve cursor position"

            x_load, y_load = loader.next_batch(cpu)
            x_pack, y_pack = stream_packer.next_batch(bsz, slen, cpu)

            # No unnecessary clone: y aliases x directly
            assert y_load is x_load
            assert x_load.dtype == torch.int64
            assert torch.equal(x_load, x_pack), f"Input token mismatch at step {step_idx}"
            assert torch.equal(y_load[:, 1:], y_pack[:, 1:]), f"Shifted target mismatch at step {step_idx}"

            with torch.no_grad():
                loss_load = model(input_ids=x_load, labels=y_load).loss
                loss_pack = model(input_ids=x_pack, labels=y_pack).loss
            assert torch.allclose(loss_load, loss_pack, atol=1e-7, rtol=0.0)


def test_disjoint_multi_worker_shard_coverage_and_wrap(tmp_path: Path):
    """world_size=2 workers must partition every token disjointly with zero overlap and clean wrap."""
    shard_path = tmp_path / "unique_tokens.bin"
    # Odd length (501 tokens) to test exact balanced partitioning and circular wrap
    total_tokens = 501
    arr = np.arange(1, total_tokens + 1, dtype=np.uint16)
    shard_path.write_bytes(arr.tobytes())

    with (
        # allow_epochs=True: wrapping into a second epoch is now refused by default (silent wrap was a bug).
        PinnedShardLoader(
            shard_path, seq_len=10, batch_size=5, worker_rank=0, world_size=2, pin_memory=False, allow_epochs=True
        ) as w0,
        PinnedShardLoader(
            shard_path, seq_len=10, batch_size=5, worker_rank=1, world_size=2, pin_memory=False, allow_epochs=True
        ) as w1,
    ):
        assert w0.shard_start == 0
        assert w0.shard_end == w1.shard_start
        assert w1.shard_end == total_tokens
        assert w0.shard_len + w1.shard_len == total_tokens

        seen0: set[int] = set()
        seen1: set[int] = set()
        cpu = torch.device("cpu")

        # Draw 6 batches of 50 tokens = 300 tokens per worker (> 251 -> crosses epoch 0 -> 1 cleanly!)
        for _ in range(6):
            x0, _ = w0.next_batch(cpu)
            x1, _ = w1.next_batch(cpu)
            seen0.update(x0.reshape(-1).tolist())
            seen1.update(x1.reshape(-1).tolist())

        assert w0.epoch == 1
        assert w1.epoch == 1
        assert seen0.isdisjoint(seen1), "Rank 0 and Rank 1 MUST NEVER share tokens"
        assert seen0 | seen1 == set(range(1, total_tokens + 1)), "Workers must cover 100% of shard tokens"

        # Loader load_state_dict must reject wrong worker_rank or wrong shard_sha256
        sd0 = w0.state_dict()
        with pytest.raises(ValueError, match="Worker topology mismatch"):
            w1.load_state_dict(sd0)

        bad_sha_sd = dict(sd0)
        bad_sha_sd["shard_sha256"] = "0" * 64
        with pytest.raises(ValueError, match="Shard SHA-256 mismatch"):
            w0.load_state_dict(bad_sha_sd)


def test_load_val_batches_deterministic(tmp_path: Path):
    """load_val_batches must return deterministic CPU int64 tensors and guard short shards."""
    val_path = tmp_path / "val.bin"
    arr = np.arange(0, 600, dtype=np.uint16)
    val_path.write_bytes(arr.tobytes())

    b1 = load_val_batches(val_path, seq_len=16, batch_size=4, max_batches=32)
    b2 = load_val_batches(val_path, seq_len=16, batch_size=4, max_batches=32)
    assert len(b1) == 600 // 64 == 9
    assert len(b1) == len(b2)
    for t1, t2 in zip(b1, b2):
        assert t1.device.type == "cpu"
        assert t1.dtype == torch.int64
        assert t1.shape == (4, 16)
        assert torch.equal(t1, t2)

    with pytest.raises(ValueError, match="fewer than one batch"):
        load_val_batches(val_path, seq_len=100, batch_size=10, max_batches=4)


def test_checkpoint_unwrap_compile_and_hash_validation(tmp_path: Path):
    """save_training_state strips top-level and submodule _orig_mod; restore rejects hash mismatches."""
    docs = _synthetic_docs(60)
    shard_dir = tmp_path / "shards"
    prepare_shards(
        out_dir=shard_dir,
        tokenizer_dir=FROZEN_TOK_DIR,
        dataset="synthetic/ckpt",
        config="v1",
        skip_tokenizer_docs=5,
        val_docs=5,
        train_tokens=512,
        dataset_iter=docs,
    )
    tok_copy = tmp_path / "tok"
    shutil.copytree(FROZEN_TOK_DIR, tok_copy)
    manifest_path = shard_dir / "manifest.json"
    ckpt_path = tmp_path / "state.pt"

    torch.manual_seed(99)
    cfg = _tiny_model_config(vocab_size=16384)
    base_model = OrreryForCausalLM(cfg)
    # Wrap both a submodule (per-block compile pattern) and top-level model
    base_model.model.trunk[0] = _FakeOptimizedModule(base_model.model.trunk[0])
    wrapped_model = _FakeOptimizedModule(base_model)

    clean_sd = extract_clean_model_state_dict(wrapped_model)
    assert all("_orig_mod" not in k for k in clean_sd), "Unwrapped state_dict must not contain _orig_mod"

    opt = HybridMuonAdamW.from_model(wrapped_model, adam_lr=1e-3, muon_lr=4e-3)
    with PinnedShardLoader(shard_dir / "train.bin", seq_len=16, batch_size=2, pin_memory=False) as loader:
        save_training_state(
            ckpt_path,
            wrapped_model,
            opt,
            step=1,
            tokens_seen=32,
            loader=loader,
            tokenizer_dir=tok_copy,
            manifest_path=manifest_path,
            extra={"note": "compile-unwrap-test"},
        )

        # Saved checkpoint keys must have zero _orig_mod segments
        raw_ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        assert all("_orig_mod" not in k for k in raw_ckpt["model_state_dict"])

        # Restore cleanly into a fresh unwrapped model
        fresh_unwrapped = OrreryForCausalLM(cfg)
        fresh_opt = HybridMuonAdamW.from_model(fresh_unwrapped, adam_lr=1e-3, muon_lr=4e-3)
        res = load_training_state(
            ckpt_path, fresh_unwrapped, fresh_opt, loader, tok_copy, manifest_path
        )
        assert res["step"] == 1
        assert res["tokens_seen"] == 32
        assert res["extra"] == {"note": "compile-unwrap-test"}
        for k, v in fresh_unwrapped.state_dict().items():
            assert torch.equal(v, clean_sd[k])

        # Restore cleanly into a fresh block-wrapped model too
        fresh_wrapped = OrreryForCausalLM(cfg)
        fresh_wrapped.model.trunk[0] = _FakeOptimizedModule(fresh_wrapped.model.trunk[0])
        load_training_state(
            ckpt_path, fresh_wrapped, None, None, tok_copy, manifest_path
        )
        for k, v in extract_clean_model_state_dict(fresh_wrapped).items():
            assert torch.equal(v, clean_sd[k])

        # Tamper with manifest.json -> must raise ValueError
        bad_manifest = tmp_path / "bad_manifest.json"
        m_obj = load_manifest(manifest_path)
        m_obj["dataset"] = "tampered/dataset"
        bad_manifest.write_text(json.dumps(m_obj), encoding="utf-8")
        with pytest.raises(ValueError, match="Manifest SHA-256 mismatch"):
            load_training_state(
                ckpt_path, fresh_unwrapped, fresh_opt, loader, tok_copy, bad_manifest
            )

        # Tamper with tokenizer.json -> must raise ValueError
        bad_tok_dir = tmp_path / "bad_tok"
        shutil.copytree(tok_copy, bad_tok_dir)
        (bad_tok_dir / "tokenizer.json").write_text(
            (bad_tok_dir / "tokenizer.json").read_text(encoding="utf-8") + " ",
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match="Tokenizer SHA-256 mismatch"):
            load_training_state(
                ckpt_path, fresh_unwrapped, fresh_opt, loader, bad_tok_dir, manifest_path
            )


def test_exact_interruption_parity_8_steps(tmp_path: Path):
    """8 uninterrupted steps must match 4 steps -> save -> fresh restore -> 4 steps bitwise/atol=1e-6."""
    docs = _synthetic_docs(120)
    shard_dir = tmp_path / "resume_shards"
    prepare_shards(
        out_dir=shard_dir,
        tokenizer_dir=FROZEN_TOK_DIR,
        dataset="synthetic/resume",
        config="v1",
        skip_tokenizer_docs=10,
        val_docs=10,
        train_tokens=2048,
        dataset_iter=docs,
    )
    manifest_path = shard_dir / "manifest.json"
    train_bin = shard_dir / "train.bin"
    ckpt_path = tmp_path / "step4_state.pt"

    tok = PreTrainedTokenizerFast.from_pretrained(FROZEN_TOK_DIR)
    cfg = _tiny_model_config(vocab_size=len(tok))
    total_steps = 8
    grad_accum = 2
    batch_size = 2
    seq_len = 24
    schedule = make_lr_schedule("wsd", steps=total_steps, warmup=3)
    cpu = torch.device("cpu")

    def _seed_all(seed: int) -> None:
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)

    def _run_step(model, opt, clip_params, base_lrs, loader, step_idx: int):
        mult = schedule(step_idx)
        for g, blr in zip(opt.param_groups, base_lrs):
            g["lr"] = blr * mult
        lrs = [float(g["lr"]) for g in opt.param_groups]

        opt.zero_grad(set_to_none=True)
        step_loss = 0.0
        batch_ids: list[torch.Tensor] = []
        step_tokens = 0
        for _ in range(grad_accum):
            x, y = loader.next_batch(cpu)
            batch_ids.append(x.clone())
            step_tokens += int(x.numel())
            loss = model(input_ids=x, labels=y).loss / grad_accum
            loss.backward()
            step_loss += float(loss.item())

        torch.nn.utils.clip_grad_norm_(clip_params, 1.0)
        opt.step()

        # Also sample all three RNG streams each step to verify exact RNG restoration
        rng_sample = (
            random.random(),
            float(np.random.rand()),
            float(torch.rand(1).item()),
        )
        return {
            "batch_ids": batch_ids,
            "lrs": lrs,
            "loss": step_loss,
            "tokens": step_tokens,
            "rng_sample": rng_sample,
        }

    # --- Run A: 8 uninterrupted steps ---
    _seed_all(2026)
    model_a = OrreryForCausalLM(cfg)
    opt_a = HybridMuonAdamW.from_model(model_a, adam_lr=1e-3, muon_lr=4e-3, weight_decay=0.05)
    clip_a = core_parameters(model_a)
    base_lrs_a = [float(g["lr"]) for g in opt_a.param_groups]
    records_a = []
    tokens_a = 0
    with PinnedShardLoader(train_bin, seq_len=seq_len, batch_size=batch_size, pin_memory=False) as loader_a:
        for step in range(total_steps):
            rec = _run_step(model_a, opt_a, clip_a, base_lrs_a, loader_a, step)
            tokens_a += rec["tokens"]
            records_a.append(rec)
        final_loader_sd_a = loader_a.state_dict()
    final_weights_a = {k: v.detach().clone() for k, v in model_a.state_dict().items()}

    # --- Run B: 4 steps -> save -> scramble RNG -> fresh objects -> restore -> 4 steps ---
    _seed_all(2026)
    model_b1 = OrreryForCausalLM(cfg)
    opt_b1 = HybridMuonAdamW.from_model(model_b1, adam_lr=1e-3, muon_lr=4e-3, weight_decay=0.05)
    clip_b1 = core_parameters(model_b1)
    base_lrs_b = [float(g["lr"]) for g in opt_b1.param_groups]
    records_b = []
    tokens_b = 0
    with PinnedShardLoader(train_bin, seq_len=seq_len, batch_size=batch_size, pin_memory=False) as loader_b1:
        for step in range(4):
            rec = _run_step(model_b1, opt_b1, clip_b1, base_lrs_b, loader_b1, step)
            tokens_b += rec["tokens"]
            records_b.append(rec)
        save_training_state(
            ckpt_path,
            model_b1,
            opt_b1,
            step=4,
            tokens_seen=tokens_b,
            loader=loader_b1,
            tokenizer_dir=FROZEN_TOK_DIR,
            manifest_path=manifest_path,
            extra={"base_lrs": base_lrs_b},
        )

    # Deliberately scramble RNG and construct brand-new model, optimizer, and loader
    _seed_all(999999)
    model_b2 = OrreryForCausalLM(cfg)
    opt_b2 = HybridMuonAdamW.from_model(model_b2, adam_lr=1e-3, muon_lr=4e-3, weight_decay=0.05)
    clip_b2 = core_parameters(model_b2)
    with PinnedShardLoader(train_bin, seq_len=seq_len, batch_size=batch_size, pin_memory=False) as loader_b2:
        resumed = load_training_state(
            ckpt_path,
            model_b2,
            opt_b2,
            loader_b2,
            FROZEN_TOK_DIR,
            manifest_path,
        )
        assert resumed["step"] == 4
        assert resumed["tokens_seen"] == tokens_b
        restored_base_lrs = resumed["extra"]["base_lrs"]
        tokens_b2 = resumed["tokens_seen"]

        for step in range(resumed["step"], total_steps):
            rec = _run_step(model_b2, opt_b2, clip_b2, restored_base_lrs, loader_b2, step)
            tokens_b2 += rec["tokens"]
            records_b.append(rec)
        final_loader_sd_b = loader_b2.state_dict()
    final_weights_b = {k: v.detach().clone() for k, v in model_b2.state_dict().items()}

    # Assert exact parity across ALL 8 steps (especially post-resume steps 4..7)
    assert tokens_a == tokens_b2
    assert final_loader_sd_a == final_loader_sd_b
    for step in range(total_steps):
        ra, rb = records_a[step], records_b[step]
        assert ra["lrs"] == rb["lrs"], f"LR mismatch at step {step}: {ra['lrs']} vs {rb['lrs']}"
        assert ra["rng_sample"] == rb["rng_sample"], f"RNG mismatch at step {step}"
        for mb_idx, (xa, xb) in enumerate(zip(ra["batch_ids"], rb["batch_ids"])):
            assert torch.equal(xa, xb), f"Batch token ID mismatch at step {step}, microbatch {mb_idx}"
        assert abs(ra["loss"] - rb["loss"]) <= 1e-6, (
            f"Loss mismatch at step {step}: {ra['loss']} vs {rb['loss']} "
            f"(diff={abs(ra['loss'] - rb['loss'])})"
        )

    for k in final_weights_a:
        assert torch.allclose(final_weights_a[k], final_weights_b[k], atol=1e-6, rtol=0.0), (
            f"Weight mismatch in {k}: max_diff={(final_weights_a[k] - final_weights_b[k]).abs().max().item()}"
        )


def test_populated_fineweb_edu_data_cache_integrity():
    """Verify the frozen FineWeb-Edu shards in orrery/data_cache meet all invariants."""
    manifest_path = DATA_CACHE_DIR / "manifest.json"
    if not manifest_path.is_file():
        pytest.skip(f"Populated data_cache not found at {DATA_CACHE_DIR}")
    if not (REAL_TOK_DIR / "tokenizer.json").is_file():
        pytest.skip(f"Tokenizer the data_cache was prepared with not found at {REAL_TOK_DIR}")

    manifest = verify_manifest(DATA_CACHE_DIR, tokenizer_dir=REAL_TOK_DIR)
    assert manifest["dataset"] == "HuggingFaceFW/fineweb-edu"
    assert manifest["config"] == "sample-10BT"
    assert manifest["doc_ranges"]["tokenizer_skip"] == [0, 12000]
    assert manifest["doc_ranges"]["val"] == [12000, 13500]
    assert manifest["doc_ranges"]["train"][0] == 13500
    assert manifest["token_counts"]["train"] >= 20_000_000
    assert manifest["token_counts"]["val"] >= 500_000

    val_batches = load_val_batches(DATA_CACHE_DIR / "val.bin", seq_len=512, batch_size=8, max_batches=32)
    assert len(val_batches) == 32
    assert val_batches[0].shape == (8, 512)
    assert val_batches[0].dtype == torch.int64

    with PinnedShardLoader(
        DATA_CACHE_DIR / "train.bin", seq_len=512, batch_size=8, pin_memory=False
    ) as loader:
        assert loader.shard_sha256 == manifest["shards"]["train"]["sha256"]
        assert loader.total_tokens == manifest["token_counts"]["train"]
        x, y = loader.next_batch("cpu")
        assert y is x
        assert x.shape == (8, 512)
        assert int(x.min().item()) >= 0
        assert int(x.max().item()) < manifest["vocab_size"]


def test_verify_manifest_rejects_integrity_gaps(tmp_path: Path):
    """verify_manifest must reject missing format-2 doc_range, endpoint mismatch, val count mismatch, duplicate filenames, and 0-token shards."""
    docs = _synthetic_docs(90)
    out = tmp_path / "sharded"
    prepare_shards(
        out_dir=out,
        tokenizer_dir=FROZEN_TOK_DIR,
        dataset="synthetic/integrity",
        config="v1",
        skip_tokenizer_docs=5,
        val_docs=5,
        train_tokens=1600,
        dataset_iter=docs,
        shard_tokens=600,
    )
    mpath = out / "manifest.json"
    orig = json.loads(mpath.read_text(encoding="utf-8"))
    assert len(orig["shards"]["train_shards"]) >= 3

    # 1. Missing doc_range on the last format-2 shard
    m = json.loads(json.dumps(orig))
    del m["shards"]["train_shards"][-1]["doc_range"]
    mpath.write_text(json.dumps(m), encoding="utf-8")
    with pytest.raises(ValueError, match="Missing doc_range"):
        verify_manifest(out, tokenizer_dir=FROZEN_TOK_DIR)

    # 2. doc_ranges.train endpoints do not match first/last shard doc_range
    m = json.loads(json.dumps(orig))
    m["doc_ranges"]["train"][1] += 25
    mpath.write_text(json.dumps(m), encoding="utf-8")
    with pytest.raises(ValueError, match="do not cover doc_ranges.train"):
        verify_manifest(out, tokenizer_dir=FROZEN_TOK_DIR)

    # 3. token_counts.val does not match shards.val.num_tokens
    m = json.loads(json.dumps(orig))
    m["token_counts"]["val"] += 1
    mpath.write_text(json.dumps(m), encoding="utf-8")
    with pytest.raises(ValueError, match="Validation token count mismatch"):
        verify_manifest(out, tokenizer_dir=FROZEN_TOK_DIR)

    # 4. Duplicate train shard filename
    m = json.loads(json.dumps(orig))
    s0 = dict(m["shards"]["train_shards"][0])
    s1 = dict(s0)
    s1["doc_range"] = [s0["doc_range"][1], s0["doc_range"][1] + 5]
    m["shards"]["train_shards"] = [s0, s1]
    m["doc_ranges"]["train"] = [s0["doc_range"][0], s1["doc_range"][1]]
    m["token_counts"]["train"] = s0["num_tokens"] * 2
    mpath.write_text(json.dumps(m), encoding="utf-8")
    with pytest.raises(ValueError, match="Duplicate shard filename"):
        verify_manifest(out, tokenizer_dir=FROZEN_TOK_DIR)

    # 5. 0-byte / 0-token shard
    m = json.loads(json.dumps(orig))
    empty_bin = out / "empty.bin"
    empty_bin.write_bytes(b"")
    m["shards"]["val"] = {
        "filename": "empty.bin",
        "num_tokens": 0,
        "num_bytes": 0,
        "sha256": compute_file_sha256(empty_bin),
    }
    m["token_counts"]["val"] = 0
    mpath.write_text(json.dumps(m), encoding="utf-8")
    with pytest.raises(ValueError, match="Shard byte size mismatch"):
        verify_manifest(out, tokenizer_dir=FROZEN_TOK_DIR)


def test_negative_seeds_and_bad_cli_shard_tokens_rejected_upfront(tmp_path: Path):
    """Negative shuffle_seed/epoch_seed and --shard-tokens < 0 must fail immediately instead of crashing later."""
    with pytest.raises(ValueError, match="shuffle_seed"):
        prepare_shards(
            out_dir=tmp_path / "neg_shuf",
            tokenizer_dir=FROZEN_TOK_DIR,
            skip_tokenizer_docs=0,
            val_docs=2,
            train_tokens=100,
            dataset_iter=_synthetic_docs(20),
            shard_tokens=50,
            shuffle_seed=-1,
        )

    shard = tmp_path / "s.bin"
    np.arange(100, dtype=np.uint16).tofile(shard)
    with pytest.raises(ValueError, match="epoch_seed"):
        PinnedShardLoader(shard, seq_len=10, batch_size=2, allow_epochs=True, epoch_seed=-1, pin_memory=False)

    with PinnedShardLoader(shard, seq_len=10, batch_size=2, pin_memory=False) as ld:
        sd = ld.state_dict()
        with pytest.raises(ValueError, match="epoch_seed"):
            ld.load_state_dict({**sd, "epoch_seed": -5})
        with pytest.raises(ValueError, match="tokens_yielded"):
            ld.load_state_dict({**sd, "tokens_yielded": -1})
        bad_missing = dict(sd)
        del bad_missing["cursor"]
        with pytest.raises(ValueError, match="cursor"):
            ld.load_state_dict(bad_missing)

    with pytest.raises(ValueError, match="--shard-tokens"):
        data_pipeline_main(["--out-dir", str(tmp_path / "cli_bad"), "--shard-tokens", "-5"])


def test_prepare_shards_keyboard_interrupt_cleans_tmp_files(tmp_path: Path):
    """Ctrl-C (KeyboardInterrupt) during shard writing must remove partial .tmp files."""
    out = tmp_path / "kbd"

    def _interrupting_docs():
        for i in range(12):
            yield {"text": f"DOC_{i} the quick brown fox jumps over the lazy dog " * 8}
        raise KeyboardInterrupt("simulated Ctrl-C")

    with pytest.raises(KeyboardInterrupt):
        prepare_shards(
            out_dir=out,
            tokenizer_dir=FROZEN_TOK_DIR,
            skip_tokenizer_docs=0,
            val_docs=2,
            train_tokens=50_000,
            dataset_iter=_interrupting_docs(),
            shard_tokens=10_000,
        )
    assert not list(out.glob("*.tmp")), f"Partial .tmp files leaked: {list(out.iterdir())}"


def test_pinned_shard_loader_multishard_multiworker_resume_and_cleanup(tmp_path: Path, monkeypatch):
    """Multi-shard + world_size=3 + set_shape + mid-shard/boundary resume + constructor mmap cleanup + closed stdout."""
    sizes = [113, 211, 89, 307, 280]
    full = np.arange(sum(sizes), dtype=np.uint16)
    paths: list[Path] = []
    off = 0
    for i, sz in enumerate(sizes):
        p = tmp_path / f"train_{i:03d}.bin"
        full[off : off + sz].tofile(p)
        paths.append(p)
        off += sz

    # Partial constructor failure must close already-opened mmaps so Windows files can be deleted immediately.
    with pytest.raises(FileNotFoundError):
        PinnedShardLoader([paths[0], paths[1], tmp_path / "missing.bin"], seq_len=8, batch_size=2, pin_memory=False)
    copy_p = tmp_path / "deletable.bin"
    copy_p.write_bytes(paths[0].read_bytes())
    with pytest.raises(FileNotFoundError):
        PinnedShardLoader([copy_p, tmp_path / "missing.bin"], seq_len=8, batch_size=2, pin_memory=False)
    copy_p.unlink()  # fails with PermissionError on Windows if mmap leaked

    # Multi-worker (world_size=3) across 5 uneven shards with shape changes and exact resume at boundaries
    world_size = 3
    shapes = [(3, 7), (2, 11), (5, 5), (1, 13), (4, 6)]
    for rank in range(world_size):
        with PinnedShardLoader(
            paths, seq_len=7, batch_size=3, worker_rank=rank, world_size=world_size,
            pin_memory=False, allow_epochs=True, epoch_seed=42,
        ) as ref:
            ref_steps = []
            for step in range(30):
                bs, sl = shapes[step % len(shapes)]
                ref.set_shape(bs, sl)
                x, y = ref.next_batch("cpu")
                assert y is x
                ref_steps.append((bs, sl, x.clone(), ref.state_dict()))

        for cut in (0, 7, 15, 28):
            with PinnedShardLoader(
                paths, seq_len=7, batch_size=3, worker_rank=rank, world_size=world_size,
                pin_memory=False, allow_epochs=True, epoch_seed=999,
            ) as res:
                res.load_state_dict(ref_steps[cut][3])
                for step in range(cut + 1, 30):
                    bs, sl, expected_x, expected_sd = ref_steps[step]
                    res.set_shape(bs, sl)
                    x, _ = res.next_batch("cpu")
                    assert torch.equal(x, expected_x)
                    assert res.state_dict() == expected_sd

    # Exact epoch boundary resume (cursor == shard_len) and resilience to closed stdout on epoch wrap
    class _ClosedStdout:
        def write(self, *_a):
            raise ValueError("I/O operation on closed file.")

        def flush(self):
            raise ValueError("I/O operation on closed file.")

    exact_bin = tmp_path / "exact.bin"
    np.arange(100, dtype=np.uint16).tofile(exact_bin)
    with PinnedShardLoader(exact_bin, seq_len=10, batch_size=5, allow_epochs=True, epoch_seed=7, pin_memory=False) as ld:
        ld.next_batch("cpu")
        ld.next_batch("cpu")
        assert ld.cursor == 100 and ld.epoch == 0
        boundary_sd = ld.state_dict()
        expected_next, _ = ld.next_batch("cpu")
        assert ld.epoch == 1

    monkeypatch.setattr(sys, "stdout", _ClosedStdout())
    with PinnedShardLoader(exact_bin, seq_len=10, batch_size=5, allow_epochs=True, epoch_seed=0, pin_memory=False) as ld2:
        ld2.load_state_dict(boundary_sd)
        got_next, _ = ld2.next_batch("cpu")
        assert torch.equal(got_next, expected_next) and ld2.epoch == 1


def test_load_val_tokens_invariance_and_short_val_tokens_error(tmp_path: Path):
    """load_val_tokens returns the exact same tokens across shapes and reports val_tokens < seq_len accurately."""
    val_path = tmp_path / "val.bin"
    np.arange(5000, dtype=np.uint16).tofile(val_path)

    ref = torch.cat([b.reshape(-1) for b in load_val_tokens(val_path, seq_len=32, batch_size=8, val_tokens=1024)])
    other = torch.cat([b.reshape(-1) for b in load_val_tokens(val_path, seq_len=64, batch_size=3, val_tokens=1024)])
    assert torch.equal(ref, other) and len(ref) == 1024

    with pytest.raises(ValueError, match="Requested val_tokens=1000 is smaller than one sequence of seq_len=2048"):
        load_val_tokens(val_path, seq_len=2048, batch_size=4, val_tokens=1000)


def test_resume_already_satisfied_skips_stream_and_ignores_non_string_rows(tmp_path: Path):
    """Already-satisfied multi-shard resume does not re-read the stream; non-string cells are treated as empty."""
    docs = _synthetic_docs(60)
    docs.insert(15, {"text": 12345})  # non-string truthy value in train range
    docs.insert(4, {"text": ["not", "a", "str"]})  # non-string truthy value in val range
    out = tmp_path / "res_done"
    m1 = prepare_shards(
        out_dir=out,
        tokenizer_dir=FROZEN_TOK_DIR,
        skip_tokenizer_docs=2,
        val_docs=6,
        train_tokens=1200,
        dataset_iter=docs,
        shard_tokens=500,
    )
    verify_manifest(out, tokenizer_dir=FROZEN_TOK_DIR)

    # Resuming with train_tokens <= already-finished full shards must not pull from dataset_iter.
    finished_toks = sum(s["num_tokens"] for s in m1["shards"]["train_shards"] if s["num_tokens"] >= 500)
    assert finished_toks >= 1000

    def _forbid_iter():
        raise AssertionError("Stream should not be read when kept shards already cover train_tokens")
        yield {}  # pragma: no cover

    m2 = prepare_shards(
        out_dir=out,
        tokenizer_dir=FROZEN_TOK_DIR,
        skip_tokenizer_docs=2,
        val_docs=6,
        train_tokens=finished_toks,
        dataset_iter=_forbid_iter(),
        shard_tokens=500,
        resume=True,
    )
    assert m2["complete"] is True and m2["token_counts"]["train"] == finished_toks
    verify_manifest(out, tokenizer_dir=FROZEN_TOK_DIR)
