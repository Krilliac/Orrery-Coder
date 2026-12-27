"""Wave-15W tests: streaming zero-mmap Q4_0/Q8_0 CPU GGUF exporter, CLI wiring, security, and 4 orphans."""
from __future__ import annotations

import ast
import io
import json
import os
import pickle
import struct
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from orrery import formats
from orrery.configuration_orrery import OrreryConfig
from orrery.data_pipeline import compute_tokenizer_sha256
from orrery.export_checkpoint_cpu_gguf import (
    ScopedNoMmapGuard,
    StreamingPtZipStore,
    _RestrictedMetaUnpickler,
    export_checkpoint_to_cpu_gguf,
)
from orrery.export_gguf import (
    GGML_TYPE_F32,
    GGML_TYPE_Q4_0,
    GGML_TYPE_Q8_0,
    LLAMA_FTYPE_MOSTLY_Q4_0,
    quantize_q4_0_bytes,
    quantize_q8_0_bytes,
    read_gguf_header,
)
from orrery.export_training_core import main as export_training_core_main
from orrery.modeling_orrery import OrreryForCausalLM

REPO_ROOT = Path(__file__).resolve().parent.parent


def _write_chat_bytelevel_tokenizer(
    tok_dir: Path,
    *,
    vocab_size: int = 128,
    bos_token: str = "<bos>",
    bos_id: int = 1,
    eos_id: int = 2,
    pad_id: int = 0,
    unk_id: int = 3,
    include_chat_markers: bool = True,
) -> Path:
    tok_dir.mkdir(parents=True, exist_ok=True)
    special_map: dict[int, str] = {
        pad_id: "<pad>",
        bos_id: bos_token,
        eos_id: "<eos>",
        unk_id: "<unk>",
    }
    if include_chat_markers:
        for tid, tok in (
            (formats.IM_START_ID, formats.IM_START),
            (formats.IM_END_ID, formats.IM_END),
            (15, formats.FILE_SEP),
            (formats.SPECIAL_TOKEN_IDS[formats.TOOL_CALL_OPEN], formats.TOOL_CALL_OPEN),
            (formats.SPECIAL_TOKEN_IDS[formats.TOOL_CALL_CLOSE], formats.TOOL_CALL_CLOSE),
            (formats.SPECIAL_TOKEN_IDS[formats.TOOL_RESPONSE_OPEN], formats.TOOL_RESPONSE_OPEN),
            (formats.SPECIAL_TOKEN_IDS[formats.TOOL_RESPONSE_CLOSE], formats.TOOL_RESPONSE_CLOSE),
        ):
            special_map[tid] = tok
    vocab: dict[str, int] = {}
    added: list[dict[str, Any]] = []
    for tid in range(vocab_size):
        if tid in special_map:
            tok = special_map[tid]
            vocab[tok] = tid
            added.append(
                {
                    "id": tid,
                    "content": tok,
                    "special": True,
                    "single_word": False,
                    "lstrip": False,
                    "rstrip": False,
                    "normalized": False,
                }
            )
        else:
            tok = f"tok{tid}"
            vocab[tok] = tid
    tok_json = {
        "version": "1.0",
        "truncation": None,
        "padding": None,
        "added_tokens": added,
        "normalizer": None,
        "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": True, "use_regex": True},
        "post_processor": None,
        "decoder": {"type": "ByteLevel", "add_prefix_space": True, "trim_offsets": True, "use_regex": True},
        "model": {"type": "BPE", "vocab": vocab, "merges": []},
    }
    (tok_dir / "tokenizer.json").write_text(json.dumps(tok_json), encoding="utf-8")
    tok_cfg = {
        "bos_token": bos_token,
        "eos_token": "<eos>",
        "pad_token": "<pad>",
        "unk_token": "<unk>",
    }
    (tok_dir / "tokenizer_config.json").write_text(json.dumps(tok_cfg), encoding="utf-8")
    return tok_dir


def _tiny_moe_config(vocab_size: int = 128) -> OrreryConfig:
    return OrreryConfig(
        vocab_size=vocab_size,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        num_experts=3,
        num_experts_per_tok=2,
        use_shared_expert=True,
        max_position_embeddings=64,
        tie_word_embeddings=True,
        logit_softcap=0.0,
        bos_token_id=15,  # intentionally stale vs chat tokenizer bos_token_id=1
        eos_token_id=2,
        pad_token_id=0,
    )


def _dequantize_q8_0(raw: bytes) -> np.ndarray:
    assert len(raw) % 34 == 0
    dt = np.dtype([("d", "<f2"), ("qs", "i1", (32,))])
    arr = np.frombuffer(raw, dtype=dt)
    return (arr["d"].astype(np.float32)[:, None] * arr["qs"].astype(np.float32)).reshape(-1)


def _dequantize_q4_0(raw: bytes) -> np.ndarray:
    assert len(raw) % 18 == 0
    dt = np.dtype([("d", "<f2"), ("qs", "u1", (16,))])
    arr = np.frombuffer(raw, dtype=dt)
    qs = arr["qs"]
    lo = (qs & 0x0F).astype(np.int16) - 8
    hi = (qs >> 4).astype(np.int16) - 8
    vals = np.concatenate([lo, hi], axis=1).astype(np.float32)
    return (arr["d"].astype(np.float32)[:, None] * vals).reshape(-1)


def _save_synthetic_moe_pt(
    tmp_path: Path,
    *,
    step: int = 3500,
    tokens_seen: int = 917504000,
    wrap_orig_mod: bool = False,
) -> tuple[Path, Path, dict[str, Any]]:
    tok_dir = _write_chat_bytelevel_tokenizer(tmp_path / "tokenizer", vocab_size=128)
    tok_sha = compute_tokenizer_sha256(tok_dir)
    cfg = _tiny_moe_config(vocab_size=128)
    torch.manual_seed(1234)
    with torch.device("cpu"):
        model = OrreryForCausalLM(cfg)
    raw_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    if wrap_orig_mod:
        wrapped: dict[str, torch.Tensor] = {}
        for i, (k, v) in enumerate(raw_sd.items()):
            if i == 0:
                wrapped[f"_orig_mod.{k}"] = v
            elif "." in k and i % 3 == 0:
                head, tail = k.split(".", 1)
                wrapped[f"{head}._orig_mod.{tail}"] = v
            else:
                wrapped[k] = v
        raw_sd = wrapped
    model_cfg_dict = cfg.to_dict()
    model_cfg_dict["__recorded__"] = True
    payload = {
        "step": step,
        "tokens_seen": tokens_seen,
        "tokenizer_sha256": tok_sha,
        "manifest_sha256": "abc",
        "extra": {
            "run_id": "synth_moe_15w",
            "document_start": {"id": 15, "kind": "bos"},
            "run_config": {"model_config": model_cfg_dict},
        },
        "model_state_dict": raw_sd,
        "optimizer_state_dict": {"giant_opt": torch.ones(1024, dtype=torch.float32)},
    }
    pt_path = tmp_path / "ckpt.pt"
    torch.save(payload, pt_path)
    return pt_path, tok_dir, model_cfg_dict


def _run_with_mmap_counter(fn):
    mmap_events: list[tuple[str, Any]] = []

    def _counter(event: str, args: tuple[Any, ...]) -> None:
        if event == "mmap.__new__":
            mmap_events.append((event, args))

    sys.addaudithook(_counter)
    res = fn()
    return res, len(mmap_events)


def test_quantize_q4_0_and_q8_0_roundtrip_and_guards() -> None:
    rng = np.random.default_rng(7)
    t = torch.from_numpy(rng.normal(0.0, 0.5, size=(4, 64)).astype(np.float32))
    raw_q8 = quantize_q8_0_bytes(t)
    assert len(raw_q8) == (t.numel() // 32) * 34
    dec_q8 = _dequantize_q8_0(raw_q8)
    orig = t.numpy().reshape(-1)
    assert float(np.max(np.abs(dec_q8 - orig))) <= 0.025

    raw_q4 = quantize_q4_0_bytes(t)
    assert len(raw_q4) == (t.numel() // 32) * 18
    dec_q4 = _dequantize_q4_0(raw_q4)
    # Q4_0 maps to asymmetric [-8, +7] * d with d = max_signed / -8.0:
    # interior values (|x| <= 7/8 * |max_signed|) round within 0.5 * step = block_max / 16,
    # while the opposite-sign extreme may clip by up to 1.0 * step = block_max / 8.
    blocks = orig.reshape(-1, 32)
    block_max = np.max(np.abs(blocks), axis=1)
    dec_blocks = dec_q4.reshape(-1, 32)
    abs_err = np.abs(dec_blocks - blocks)
    assert np.all(np.max(abs_err, axis=1) <= (block_max / 8.0) + 1e-2)
    interior = np.abs(blocks) <= (0.875 * block_max[:, None])
    half_step = np.broadcast_to(block_max[:, None] / 16.0, blocks.shape)
    assert np.all(abs_err[interior] <= half_step[interior] + 1e-2)

    zeros = torch.zeros(64, dtype=torch.float32)
    assert np.all(_dequantize_q8_0(quantize_q8_0_bytes(zeros)) == 0.0)
    assert np.all(_dequantize_q4_0(quantize_q4_0_bytes(zeros)) == 0.0)

    assert quantize_q8_0_bytes(torch.empty(0)) == b""
    assert quantize_q4_0_bytes(torch.empty(0)) == b""

    with pytest.raises(ValueError, match="divisible by 32"):
        quantize_q8_0_bytes(torch.zeros(30))
    with pytest.raises(ValueError, match="divisible by 32"):
        quantize_q4_0_bytes(torch.zeros(33))

    for bad_val in (float("nan"), float("inf"), float("-inf")):
        bad_t = torch.full((32,), bad_val, dtype=torch.float32)
        with pytest.raises(ValueError, match="finite"):
            quantize_q8_0_bytes(bad_t)
        with pytest.raises(ValueError, match="finite"):
            quantize_q4_0_bytes(bad_t)


def test_streaming_pt_zip_store_skips_optimizer_and_strips_orig_mod(tmp_path: Path) -> None:
    pt_path, _tok_dir, _cfg = _save_synthetic_moe_pt(tmp_path, wrap_orig_mod=True)
    with ScopedNoMmapGuard(), StreamingPtZipStore(pt_path) as store:
        assert store.step == 3500
        assert store.tokens_seen == 917504000
        assert len(store.optimizer_storage_keys) >= 1
        assert all("_orig_mod" not in k for k in store.keys())
        t = store.get("model.embed_tokens.weight")
        assert tuple(t.shape) == (128, 64)
        sl = store.get_row_slice("model.embed_tokens.weight", 4, 12)
        assert tuple(sl.shape) == (8, 64)
        assert torch.equal(sl, t[4:12])
        assert len(store.opened_storage_keys) > 0
        assert store.opened_storage_keys.isdisjoint(store.optimizer_storage_keys)
        with pytest.raises(ValueError, match="Invalid row slice"):
            store.get_row_slice("model.embed_tokens.weight", 12, 4)


def test_export_checkpoint_to_cpu_gguf_mixed_q4_q8_chat_and_receipt(tmp_path: Path) -> None:
    pt_path, tok_dir, _cfg = _save_synthetic_moe_pt(tmp_path, step=3500, wrap_orig_mod=True)
    out_gguf = tmp_path / "out" / "playground.gguf"

    receipt, mmap_count = _run_with_mmap_counter(
        lambda: export_checkpoint_to_cpu_gguf(
            pt_path,
            tok_dir,
            out_gguf,
            allowed_root=tmp_path,
            configure_chat=True,
            role="chat",
        )
    )
    assert mmap_count == 0
    assert out_gguf.is_file()
    receipt_path = out_gguf.with_name(f"{out_gguf.name}.receipt.json")
    assert receipt_path.is_file()
    disk_receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    assert disk_receipt == receipt
    assert receipt["schema"] == "orrery_cpu_gguf_export_receipt_v1"
    assert receipt["step"] == 3500
    assert receipt["tokens_seen"] == 917504000
    assert receipt["run_id"] == "synth_moe_15w"
    assert receipt["manifest_sha256"] == "abc"
    assert receipt["header_verified"] is True
    assert receipt["q4_tensor_count"] > 0
    assert receipt["q8_tensor_count"] > 0
    assert receipt["f32_tensor_count"] > 0
    # No raw host paths leaked into receipt
    receipt_text = json.dumps(receipt)
    assert str(tmp_path) not in receipt_text
    assert "\\" not in receipt_text
    assert "/" not in receipt_text

    hdr = read_gguf_header(out_gguf)
    assert hdr["version"] == 3
    assert hdr["metadata"]["general.file_type"] == LLAMA_FTYPE_MOSTLY_Q4_0
    assert hdr["metadata"]["orrery.training.source_step"] == 3500
    assert hdr["metadata"]["tokenizer.ggml.bos_token_id"] == 1  # reconciled from stale 15
    assert formats.IM_START in hdr["metadata"]["tokenizer.chat_template"]
    assert formats.IM_END in hdr["metadata"]["tokenizer.chat_template"]

    # Check mixed tensor quantization layout
    tensors = hdr["tensors"]
    assert tensors["token_embd.weight"]["type"] == GGML_TYPE_Q8_0
    assert tensors["blk.0.attn_q.weight"]["type"] == GGML_TYPE_Q8_0
    assert tensors["blk.0.attn_norm.weight"]["type"] == GGML_TYPE_F32
    assert tensors["blk.0.ffn_gate_inp.weight"]["type"] == GGML_TYPE_F32
    assert tensors["blk.0.ffn_gate_exps.weight"]["type"] == GGML_TYPE_Q4_0
    assert tensors["blk.0.ffn_up_exps.weight"]["type"] == GGML_TYPE_Q4_0
    assert tensors["blk.0.ffn_down_exps.weight"]["type"] == GGML_TYPE_Q4_0
    assert tensors["blk.0.ffn_gate_shexp.weight"]["type"] == GGML_TYPE_Q4_0
    assert tensors["blk.0.ffn_up_shexp.weight"]["type"] == GGML_TYPE_Q4_0
    assert tensors["blk.0.ffn_down_shexp.weight"]["type"] == GGML_TYPE_Q4_0


def test_export_training_core_cli_cpu_playground_q4q8(tmp_path: Path) -> None:
    pt_path, tok_dir, _cfg = _save_synthetic_moe_pt(tmp_path, step=3500)
    out_gguf = tmp_path / "cli_out" / "model.gguf"
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = "-1"
    env["HIP_VISIBLE_DEVICES"] = ""
    env["ROCR_VISIBLE_DEVICES"] = ""
    env["OMP_NUM_THREADS"] = "2"
    proc = subprocess.run(
        [
            sys.executable,
            "-X",
            "utf8",
            "-m",
            "orrery.export_training_core",
            "--state",
            str(pt_path),
            "--tokenizer",
            str(tok_dir),
            "--out",
            str(out_gguf),
            "--allowed-root",
            str(tmp_path),
            "--cpu-playground-q4q8",
        ],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stderr={proc.stderr}\nstdout={proc.stdout}"
    receipt = json.loads(proc.stdout.strip().splitlines()[-1])
    assert receipt["schema"] == "orrery_cpu_gguf_export_receipt_v1"
    assert receipt["step"] == 3500
    assert receipt["header_verified"] is True
    assert out_gguf.is_file()
    hdr = read_gguf_header(out_gguf)
    assert hdr["metadata"]["orrery.training.source_step"] == 3500


def test_export_training_core_stream_no_mmap_hf_dir_and_pkm_orphan(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tok_dir = _write_chat_bytelevel_tokenizer(tmp_path / "tok_pkm", vocab_size=128)
    tok_sha = compute_tokenizer_sha256(tok_dir)
    cfg = OrreryConfig(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=64,
        tie_word_embeddings=True,
        use_pkm_memory=True,
        pkm_subkeys=4,
        pkm_top_k=2,
        pkm_dim=16,
    )
    assert cfg.has_delta_pillars is True
    torch.manual_seed(99)
    with torch.device("cpu"):
        model = OrreryForCausalLM(cfg)
    model_cfg_dict = cfg.to_dict()
    model_cfg_dict["__recorded__"] = True
    pt_path = tmp_path / "pkm.pt"
    torch.save(
        {
            "step": 42,
            "tokens_seen": 1024,
            "tokenizer_sha256": tok_sha,
            "manifest_sha256": "pkm-manifest",
            "extra": {"run_id": "synth_pkm_15w", "run_config": {"model_config": model_cfg_dict}},
            "model_state_dict": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
            "optimizer_state_dict": {"opt": torch.ones(256)},
        },
        pt_path,
    )
    out_dir = tmp_path / "hf_export"
    unwrap_calls = 0
    orig_unwrap = OrreryForCausalLM.unwrap_compiled

    def _spy_unwrap(self):
        nonlocal unwrap_calls
        unwrap_calls += 1
        return orig_unwrap(self)

    monkeypatch.setattr(OrreryForCausalLM, "unwrap_compiled", _spy_unwrap)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "export_training_core",
            "--state",
            str(pt_path),
            "--tokenizer",
            str(tok_dir),
            "--out",
            str(out_dir),
            "--allowed-root",
            str(tmp_path),
            "--stream-no-mmap",
        ],
    )
    _res, mmap_count = _run_with_mmap_counter(export_training_core_main)
    assert mmap_count == 0
    assert unwrap_calls == 1
    origin = json.loads((out_dir / "training_origin.json").read_text(encoding="utf-8"))
    assert origin["step"] == 42
    assert "pkm_dead_slot_summary" in origin
    assert origin["pkm_dead_slot_summary"]["modules"] >= 1


def test_security_unpickler_path_confinement_and_tok_sha(tmp_path: Path) -> None:
    # 1. _RestrictedMetaUnpickler blocks os.system and subprocess.Popen
    class _EvilOs:
        def __reduce__(self):
            return (os.system, ("echo pwned",))

    class _EvilSubprocess:
        def __reduce__(self):
            return (subprocess.Popen, (["echo", "pwned"],))

    for evil in (_EvilOs(), _EvilSubprocess()):
        payload = pickle.dumps(evil)
        with pytest.raises(pickle.UnpicklingError, match="Disallowed global"):
            _RestrictedMetaUnpickler(io.BytesIO(payload)).load()

    # 1b. Direct REDUCE instantiation of torch.ByteStorage is blocked by inert sentinel
    class _EvilStorageAlloc:
        def __reduce__(self):
            return (torch.ByteStorage, (10**12,))

    with pytest.raises(pickle.UnpicklingError, match="disallowed"):
        _RestrictedMetaUnpickler(io.BytesIO(pickle.dumps(_EvilStorageAlloc()))).load()

    # 1c. --stream-no-mmap requires --allowed-root (exits 2)
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = "-1"
    env["HIP_VISIBLE_DEVICES"] = ""
    env["ROCR_VISIBLE_DEVICES"] = ""
    env["OMP_NUM_THREADS"] = "2"
    bad_cli = subprocess.run(
        [
            sys.executable,
            "-X",
            "utf8",
            "-m",
            "orrery.export_training_core",
            "--state",
            str(tmp_path / "missing.pt"),
            "--tokenizer",
            str(tmp_path / "missing_tok"),
            "--out",
            str(tmp_path / "missing_out"),
            "--stream-no-mmap",
        ],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert bad_cli.returncode == 2
    assert "--allowed-root" in bad_cli.stderr

    # 2. allowed_root blocks traversal and outside-root paths
    pt_path, tok_dir, _cfg = _save_synthetic_moe_pt(tmp_path / "root")
    allowed = tmp_path / "root"
    outside = tmp_path / "outside.gguf"
    with pytest.raises(ValueError, match="escapes allowed_root"):
        export_checkpoint_to_cpu_gguf(pt_path, tok_dir, outside, allowed_root=allowed)
    with pytest.raises(ValueError, match="Parent traversal"):
        export_checkpoint_to_cpu_gguf(
            pt_path, tok_dir, allowed / "sub" / ".." / "out.gguf", allowed_root=allowed
        )

    # 3. Symlink rejection (when host allows symlink creation)
    sym_pt = allowed / "sym.pt"
    try:
        os.symlink(pt_path, sym_pt)
    except OSError:
        pass
    else:
        with pytest.raises(ValueError, match="symlink/reparse"):
            export_checkpoint_to_cpu_gguf(sym_pt, tok_dir, allowed / "sym.gguf", allowed_root=allowed)

    # 4. Tokenizer SHA-256 mismatch fails closed
    bad_tok = _write_chat_bytelevel_tokenizer(allowed / "bad_tok", vocab_size=128)
    tok_json_path = bad_tok / "tokenizer.json"
    tok_data = json.loads(tok_json_path.read_text(encoding="utf-8"))
    tok_data["model"]["vocab"]["tok127"] = tok_data["model"]["vocab"]["tok127"]
    tok_json_path.write_text(json.dumps(tok_data, indent=4), encoding="utf-8")
    with pytest.raises(ValueError, match="Tokenizer SHA-256 mismatch"):
        export_checkpoint_to_cpu_gguf(pt_path, bad_tok, allowed / "bad.gguf", allowed_root=allowed)


def test_wave19_four_orphans_have_at_least_two_ast_occurrences() -> None:
    targets = {"add_int32", "read_gguf_header", "unwrap_compiled", "pkm_dead_slot_summary"}
    counts: dict[str, int] = {t: 0 for t in targets}
    for py_file in sorted((REPO_ROOT / "orrery").glob("*.py")):
        tree = ast.parse(py_file.read_text(encoding="utf-8", errors="replace"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name in targets:
                counts[node.name] += 1
            elif isinstance(node, ast.Attribute) and node.attr in targets:
                counts[node.attr] += 1
            elif isinstance(node, ast.Name) and node.id in targets:
                counts[node.id] += 1
    for name, occ in counts.items():
        assert occ >= 2, f"Wave-19 orphan {name} still has occ={occ} < 2"
