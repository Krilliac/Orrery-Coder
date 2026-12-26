"""Wave-10 tests: Sparse CSR v1 (`u16/u16` + `u32`/`f32` fallback) CPLM lexical sidecars.

Covers lossless encoding/decoding, automatic `uint32` fallback for counts > 65,535,
large-vocab `shift=32` packing, zero-`mmap` reading, backward-compatible dense reading,
fail-closed corruption/metadata validation, `export_gguf` integration, and `delta+zlib`
archival helper. Strictly CPU-only.
"""
from __future__ import annotations

import copy
import json
import mmap
import struct
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import safetensors
import torch
from safetensors.torch import load as st_load
from safetensors.torch import save_file

from orrery.configuration_orrery import OrreryConfig
from orrery.cplm_lexical import (
    LEX_FORMAT_CSR_V1,
    LEX_FORMAT_DENSE_V1,
    build_cplm_lexical_memory_from_dir,
    decode_lexical_tables_csr,
    encode_lexical_tables_csr,
    load_cplm_lexical_sidecar,
    pack_lexical_csr_delta_zlib,
    unpack_lexical_csr_delta_zlib,
)
from orrery.export_gguf import export_orrery_to_gguf
from orrery.export_gguf import main as export_gguf_main
from orrery.modeling_orrery import OrreryForCausalLM
from orrery.tests.tokenizer_fixture import TINY_VOCAB_SIZE, tiny_tokenizer_dir


def _write_u16_bin(path: Path, tokens: list[int]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(np.asarray(tokens, dtype=np.dtype("<u2")).tobytes())
    return path


def _make_cplm_model(vocab_size: int = TINY_VOCAB_SIZE, *, top_k: int = 4) -> OrreryForCausalLM:
    torch.manual_seed(2026)
    cfg = OrreryConfig(
        vocab_size=vocab_size,
        hidden_size=32,
        intermediate_size=64,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        num_prelude_layers=1,
        num_trunk_layers=1,
        num_coda_layers=0,
        num_recursions=1,
        prelude_layer_types=["gqa"],
        trunk_layer_types=["gqa"],
        coda_layer_types=[],
        max_position_embeddings=128,
        bos_token_id=15,
        eos_token_id=2,
        pad_token_id=0,
        use_cplm_head=True,
        cplm_dim=16,
        cplm_use_induction=True,
        cplm_use_pmi_prior=False,
        cplm_use_uncertainty_gate=True,
        cplm_use_support_tilt=True,
        cplm_use_novel_lexical_mem=True,
        cplm_lexical_top_k=top_k,
        logit_softcap=0.0,
        tie_word_embeddings=True,
    )
    model = OrreryForCausalLM(cfg).float().eval()
    with torch.no_grad():
        assert model.cplm_head is not None
        assert model.cplm_head.support_tilt_proj is not None
        assert model.cplm_head.novel_lex_gate_proj is not None
        model.cplm_head.support_tilt_proj.weight.normal_(0.0, 0.25)
        model.cplm_head.support_tilt_proj.bias.fill_(0.2)
        model.cplm_head.novel_lex_gate_proj.weight.normal_(0.0, 0.25)
        model.cplm_head.novel_lex_gate_proj.bias.fill_(1.5)
    return model


def _save_ckpt_with_tok(model: OrreryForCausalLM, ckpt_dir: Path) -> None:
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(ckpt_dir, safe_serialization=True)
    for f in tiny_tokenizer_dir().iterdir():
        if f.is_file():
            (ckpt_dir / f.name).write_bytes(f.read_bytes())


def _sample_tokens() -> list[int]:
    return [
        15, 20, 21, 22, 20, 21, 22, 20, 21, 23, 20, 21, 24,
        15, 30, 31, 32, 30, 31, 33, 30, 31, 32, 40, 41, 42, 40, 41, 42,
    ] * 3


def test_csr_u16_u16_roundtrip_zero_mmap_and_exact_logprob_parity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = _make_cplm_model()
    assert model.cplm_head is not None
    lex_dir = tmp_path / "lex"
    _write_u16_bin(lex_dir / "s0.bin", _sample_tokens())
    ckpt_dir = tmp_path / "ckpt"
    ckpt_dir.mkdir()
    receipt = build_cplm_lexical_memory_from_dir(
        model.cplm_head,
        lexical_data_dir=lex_dir,
        min_count=2,
        bos_token_id=15,
        receipt_path=ckpt_dir / "cplm_lexical_receipt.json",
    )
    _save_ckpt_with_tok(model, ckpt_dir)

    g_csr = tmp_path / "m_csr.gguf"
    g_den = tmp_path / "m_den.gguf"
    res_csr = export_orrery_to_gguf(ckpt_dir, g_csr, outtype="f32", write_modelfile=False, cplm_lex_format="csr_v1")
    res_den = export_orrery_to_gguf(ckpt_dir, g_den, outtype="f32", write_modelfile=False, cplm_lex_format="dense_v1")

    sc_csr = Path(res_csr["cplm_sidecar_path"])
    sc_den = Path(res_den["cplm_sidecar_path"])
    assert res_csr["cplm_lex_meta"]["format"] == LEX_FORMAT_CSR_V1
    assert res_csr["cplm_lex_meta"]["uni_cnts_dtype"] == "U16"
    assert res_csr["cplm_lex_meta"]["bi_cnts_dtype"] == "U16"
    assert res_csr["cplm_lex_meta"]["ids_dtype"] == "U16"
    assert res_den["cplm_lex_meta"]["format"] == LEX_FORMAT_DENSE_V1
    assert res_csr["cplm_sidecar_bytes"] < res_den["cplm_sidecar_bytes"]

    # Forbid mmap and safe_open during sidecar read.
    def _forbid(*_a: Any, **_kw: Any) -> Any:
        raise AssertionError("mmap / safe_open is forbidden in load_cplm_lexical_sidecar")

    monkeypatch.setattr(mmap, "mmap", _forbid)
    monkeypatch.setattr(safetensors, "safe_open", _forbid)

    sd_csr, meta_csr, info_csr = load_cplm_lexical_sidecar(
        sc_csr, expected_vocab_size=TINY_VOCAB_SIZE, expected_top_k=4
    )
    sd_den, meta_den, info_den = load_cplm_lexical_sidecar(
        sc_den, expected_vocab_size=TINY_VOCAB_SIZE, expected_top_k=4
    )

    assert info_csr["format"] == LEX_FORMAT_CSR_V1
    assert info_den["format"] == LEX_FORMAT_DENSE_V1
    assert meta_csr["orrery_cplm_lex_receipt_sha256"] == receipt["receipt_sha256"]
    assert meta_csr["orrery_cplm_lex_min_count"] == "2"
    assert meta_csr["orrery_cplm_lex_overlap_detected"] == "0"
    assert meta_csr["orrery_cplm_lex_bi_key_shift"] == "16"
    assert meta_csr["orrery_cplm_lex_uni_keys_dtype"] == "U16"
    assert meta_csr["orrery_cplm_lex_bi_keys_dtype"] == "U32"
    assert meta_den["orrery_cplm_lex_format"] == LEX_FORMAT_DENSE_V1

    for k in (
        "cplm_head.lex_uni_keys",
        "cplm_head.lex_uni_ids",
        "cplm_head.lex_uni_cnts",
        "cplm_head.lex_bi_keys",
        "cplm_head.lex_bi_ids",
        "cplm_head.lex_bi_cnts",
    ):
        assert torch.equal(sd_csr[k], sd_den[k]), k
        assert torch.equal(sd_csr[k], model.state_dict()[k]), k

    m_csr = copy.deepcopy(model).eval()
    assert m_csr.cplm_head is not None
    m_csr.cplm_head.set_lexical_memory(
        uni_keys=sd_csr["cplm_head.lex_uni_keys"],
        uni_ids=sd_csr["cplm_head.lex_uni_ids"],
        uni_cnts=sd_csr["cplm_head.lex_uni_cnts"],
        bi_keys=sd_csr["cplm_head.lex_bi_keys"],
        bi_ids=sd_csr["cplm_head.lex_bi_ids"],
        bi_cnts=sd_csr["cplm_head.lex_bi_cnts"],
    )
    seq = torch.tensor([[15, 20, 21, 99, 30, 31, 98, 40, 41, 97]], dtype=torch.long)
    with torch.no_grad():
        lp_den = model(input_ids=seq, packed_doc_mask=False).logits
        lp_csr = m_csr(input_ids=seq, packed_doc_mask=False).logits
    assert float((lp_den - lp_csr).abs().max().item()) == 0.0
    tgt = seq[:, 1:].unsqueeze(-1)
    nll_den = float(-lp_den[:, :-1].gather(-1, tgt).mean().item())
    nll_csr = float(-lp_csr[:, :-1].gather(-1, tgt).mean().item())
    assert nll_den == nll_csr


def test_csr_u32_auto_fallback_forced_u32_f32_and_strict_u16_refusal(tmp_path: Path) -> None:
    model = _make_cplm_model()
    assert model.cplm_head is not None
    lex_dir = tmp_path / "lex"
    _write_u16_bin(lex_dir / "s0.bin", _sample_tokens())
    build_cplm_lexical_memory_from_dir(model.cplm_head, lexical_data_dir=lex_dir, min_count=2, bos_token_id=15)

    # Inject 1 count > 65535 into unigram table ONLY (mimics real e0_systems_clean!).
    with torch.no_grad():
        model.cplm_head.lex_uni_cnts[0, 0] = 70000.0

    ckpt_dir = tmp_path / "ckpt_fb"
    _save_ckpt_with_tok(model, ckpt_dir)

    # Auto CSR promotes only uni_cnts -> U32, keeping bi_cnts -> U16.
    res_auto = export_orrery_to_gguf(
        ckpt_dir, tmp_path / "auto.gguf", outtype="f32", write_modelfile=False, cplm_lex_format="csr_v1"
    )
    assert res_auto["cplm_lex_meta"]["uni_cnts_dtype"] == "U32"
    assert res_auto["cplm_lex_meta"]["bi_cnts_dtype"] == "U16"
    sd_auto, _, info_auto = load_cplm_lexical_sidecar(
        Path(res_auto["cplm_sidecar_path"]), expected_vocab_size=TINY_VOCAB_SIZE, expected_top_k=4
    )
    assert info_auto["uni_cnts_dtype"] == "U32"
    assert info_auto["bi_cnts_dtype"] == "U16"
    assert float(sd_auto["cplm_head.lex_uni_cnts"][0, 0].item()) == 70000.0

    # Forced csr_u32 promotes both tables to U32.
    res_u32 = export_orrery_to_gguf(
        ckpt_dir, tmp_path / "u32.gguf", outtype="f32", write_modelfile=False, cplm_lex_format="csr_u32"
    )
    assert res_u32["cplm_lex_meta"]["uni_cnts_dtype"] == "U32"
    assert res_u32["cplm_lex_meta"]["bi_cnts_dtype"] == "U32"

    # Strict u16 mode MUST fail closed on 70000.
    h = model.cplm_head
    with pytest.raises(ValueError, match="cannot be losslessly encoded as uint16"):
        encode_lexical_tables_csr(
            uni_keys=h.lex_uni_keys,
            uni_ids=h.lex_uni_ids,
            uni_cnts=h.lex_uni_cnts,
            bi_keys=h.lex_bi_keys,
            bi_ids=h.lex_bi_ids,
            bi_cnts=h.lex_bi_cnts,
            vocab_size=TINY_VOCAB_SIZE,
            top_k=4,
            counts_mode="u16",
        )

    # Fractional count auto-promotes to F32 losslessly and refuses u32.
    frac_cnts = h.lex_uni_cnts.clone()
    frac_cnts[0, 0] = 2.5
    csr_f, meta_f = encode_lexical_tables_csr(
        uni_keys=h.lex_uni_keys,
        uni_ids=h.lex_uni_ids,
        uni_cnts=frac_cnts,
        bi_keys=h.lex_bi_keys,
        bi_ids=h.lex_bi_ids,
        bi_cnts=h.lex_bi_cnts,
        vocab_size=TINY_VOCAB_SIZE,
        top_k=4,
        counts_mode="auto",
    )
    assert meta_f["orrery_cplm_lex_uni_cnts_dtype"] == "F32"
    assert meta_f["orrery_cplm_lex_bi_cnts_dtype"] == "U16"
    dec_f, _ = decode_lexical_tables_csr(csr_f, meta_f, expected_vocab_size=TINY_VOCAB_SIZE, expected_top_k=4)
    # Canonical (-cnt, id) reordering keeps 2.5 losslessly in row 0 (sorted after higher counts such as 3.0).
    assert 2.5 in dec_f["cplm_head.lex_uni_cnts"][0].tolist()
    with pytest.raises(ValueError, match="uint32"):
        encode_lexical_tables_csr(
            uni_keys=h.lex_uni_keys,
            uni_ids=h.lex_uni_ids,
            uni_cnts=frac_cnts,
            bi_keys=h.lex_bi_keys,
            bi_ids=h.lex_bi_ids,
            bi_cnts=h.lex_bi_cnts,
            vocab_size=TINY_VOCAB_SIZE,
            top_k=4,
            counts_mode="u32",
        )


def test_csr_large_vocab_shift32_and_one_empty_table() -> None:
    vocab_size = 70_000
    top_k = 4
    uni_keys = torch.tensor([10, 69_999], dtype=torch.int64)
    uni_ids = torch.tensor(
        [[69_998, 69_999, vocab_size, vocab_size], [5, vocab_size, vocab_size, vocab_size]],
        dtype=torch.int32,
    )
    uni_cnts = torch.tensor([[10.0, 4.0, 0.0, 0.0], [7.0, 0.0, 0.0, 0.0]], dtype=torch.float32)
    bi_keys = torch.tensor([(69_990 << 32) | 69_999], dtype=torch.int64)
    bi_ids = torch.tensor([[69_995, vocab_size, vocab_size, vocab_size]], dtype=torch.int32)
    bi_cnts = torch.tensor([[3.0, 0.0, 0.0, 0.0]], dtype=torch.float32)

    csr_t, csr_meta = encode_lexical_tables_csr(
        uni_keys=uni_keys,
        uni_ids=uni_ids,
        uni_cnts=uni_cnts,
        bi_keys=bi_keys,
        bi_ids=bi_ids,
        bi_cnts=bi_cnts,
        vocab_size=vocab_size,
        top_k=top_k,
    )
    assert csr_meta["orrery_cplm_lex_uni_keys_dtype"] == "U32"
    assert csr_meta["orrery_cplm_lex_bi_keys_dtype"] == "I64"
    assert csr_meta["orrery_cplm_lex_bi_key_shift"] == "32"
    assert csr_meta["orrery_cplm_lex_ids_dtype"] == "U32"
    assert csr_meta["orrery_cplm_lex_uni_cnts_dtype"] == "U16"
    assert csr_meta["orrery_cplm_lex_bi_cnts_dtype"] == "U16"

    dec, _ = decode_lexical_tables_csr(csr_t, csr_meta, expected_vocab_size=vocab_size, expected_top_k=top_k)
    assert torch.equal(dec["cplm_head.lex_uni_keys"], uni_keys)
    assert torch.equal(dec["cplm_head.lex_uni_ids"], uni_ids)
    assert torch.equal(dec["cplm_head.lex_uni_cnts"], uni_cnts)
    assert torch.equal(dec["cplm_head.lex_bi_keys"], bi_keys)
    assert torch.equal(dec["cplm_head.lex_bi_ids"], bi_ids)
    assert torch.equal(dec["cplm_head.lex_bi_cnts"], bi_cnts)

    # One empty table (bi empty) succeeds; both empty fails closed.
    empty_k = torch.empty(0, dtype=torch.int64)
    empty_i = torch.empty((0, top_k), dtype=torch.int32)
    empty_c = torch.empty((0, top_k), dtype=torch.float32)
    csr_one, meta_one = encode_lexical_tables_csr(
        uni_keys=uni_keys, uni_ids=uni_ids, uni_cnts=uni_cnts,
        bi_keys=empty_k, bi_ids=empty_i, bi_cnts=empty_c,
        vocab_size=vocab_size, top_k=top_k,
    )
    assert meta_one["orrery_cplm_lex_bi_rows"] == "0"
    assert meta_one["orrery_cplm_lex_bi_nnz"] == "0"
    dec_one, _ = decode_lexical_tables_csr(csr_one, meta_one, expected_vocab_size=vocab_size, expected_top_k=top_k)
    assert dec_one["cplm_head.lex_bi_keys"].numel() == 0

    with pytest.raises(ValueError, match="0 active rows"):
        encode_lexical_tables_csr(
            uni_keys=empty_k, uni_ids=empty_i, uni_cnts=empty_c,
            bi_keys=empty_k, bi_ids=empty_i, bi_cnts=empty_c,
            vocab_size=vocab_size, top_k=top_k,
        )


def test_csr_fail_closed_validation_matrix(tmp_path: Path) -> None:
    vocab_size = 128
    top_k = 4
    uni_keys = torch.tensor([5, 10], dtype=torch.int64)
    uni_ids = torch.tensor([[20, 21, vocab_size, vocab_size], [30, vocab_size, vocab_size, vocab_size]], dtype=torch.int32)
    uni_cnts = torch.tensor([[8.0, 3.0, 0.0, 0.0], [5.0, 0.0, 0.0, 0.0]], dtype=torch.float32)
    bi_keys = torch.tensor([(5 << 32) | 10], dtype=torch.int64)
    bi_ids = torch.tensor([[22, vocab_size, vocab_size, vocab_size]], dtype=torch.int32)
    bi_cnts = torch.tensor([[4.0, 0.0, 0.0, 0.0]], dtype=torch.float32)

    base_t, base_m = encode_lexical_tables_csr(
        uni_keys=uni_keys, uni_ids=uni_ids, uni_cnts=uni_cnts,
        bi_keys=bi_keys, bi_ids=bi_ids, bi_cnts=bi_cnts,
        vocab_size=vocab_size, top_k=top_k,
    )

    def _clone() -> tuple[dict[str, torch.Tensor], dict[str, str]]:
        return {k: v.clone() for k, v in base_t.items()}, dict(base_m)

    # 1. Missing tensor
    t, m = _clone()
    del t["cplm_head.lex_bi_indptr"]
    with pytest.raises(ValueError, match="missing required tensor"):
        decode_lexical_tables_csr(t, m)

    # 2. Extra lexical tensor
    t, m = _clone()
    t["cplm_head.lex_extra"] = torch.zeros(1, dtype=torch.int32)
    with pytest.raises(ValueError, match="unexpected lexical"):
        decode_lexical_tables_csr(t, m)

    # 3. Overlap detected flag
    t, m = _clone()
    m["orrery_cplm_lex_overlap_detected"] = "1"
    with pytest.raises(ValueError, match="overlap_detected"):
        decode_lexical_tables_csr(t, m)

    # 4. Unsorted keys
    t, m = _clone()
    uk = t["cplm_head.lex_uni_keys"].numpy().copy()
    uk[0], uk[1] = uk[1], uk[0]
    t["cplm_head.lex_uni_keys"] = torch.from_numpy(uk)
    with pytest.raises(ValueError, match="strictly sorted"):
        decode_lexical_tables_csr(t, m)

    # 5. indptr[0] != 0
    t, m = _clone()
    ip = t["cplm_head.lex_uni_indptr"].numpy().copy()
    ip[0] = np.uint32(1)
    t["cplm_head.lex_uni_indptr"] = torch.from_numpy(ip)
    with pytest.raises(ValueError, match="indptr\\[0\\]"):
        decode_lexical_tables_csr(t, m)

    # 6. indptr[-1] != nnz
    t, m = _clone()
    ip = t["cplm_head.lex_uni_indptr"].numpy().copy()
    ip[-1] = np.uint32(int(ip[-1]) + 1)
    t["cplm_head.lex_uni_indptr"] = torch.from_numpy(ip)
    with pytest.raises(ValueError, match="indptr\\[-1\\]"):
        decode_lexical_tables_csr(t, m)

    # 7. Decreasing indptr
    t, m = _clone()
    ip = t["cplm_head.lex_uni_indptr"].numpy().copy()
    ip[1] = np.uint32(4)
    t["cplm_head.lex_uni_indptr"] = torch.from_numpy(ip)
    with pytest.raises(ValueError, match="monotonically non-decreasing"):
        decode_lexical_tables_csr(t, m)

    # 8. Out-of-range id
    t, m = _clone()
    ids = t["cplm_head.lex_uni_ids"].numpy().copy()
    ids[0] = np.uint16(vocab_size)
    t["cplm_head.lex_uni_ids"] = torch.from_numpy(ids)
    with pytest.raises(ValueError, match="uni_ids out of"):
        decode_lexical_tables_csr(t, m)

    # 9. Zero count in CSR
    t, m = _clone()
    cnts = t["cplm_head.lex_uni_cnts"].numpy().copy()
    cnts[0] = np.uint16(0)
    t["cplm_head.lex_uni_cnts"] = torch.from_numpy(cnts)
    with pytest.raises(ValueError, match="strictly > 0"):
        decode_lexical_tables_csr(t, m)

    # 10. Duplicate candidate id within same row
    t, m = _clone()
    ids = t["cplm_head.lex_uni_ids"].numpy().copy()
    ids[1] = ids[0]
    t["cplm_head.lex_uni_ids"] = torch.from_numpy(ids)
    with pytest.raises(ValueError, match="duplicate candidate"):
        decode_lexical_tables_csr(t, m)

    # 11. Dtype mismatch between metadata and tensor
    t, m = _clone()
    m["orrery_cplm_lex_uni_cnts_dtype"] = "U32"
    with pytest.raises(ValueError, match="dtype mismatch"):
        decode_lexical_tables_csr(t, m)

    # 12. Incompatible bi_key_shift
    t, m = _clone()
    m["orrery_cplm_lex_bi_key_shift"] = "32"
    with pytest.raises(ValueError, match="Incompatible bi_key_shift"):
        decode_lexical_tables_csr(t, m)

    # 13a. nnz > rows * top_k rejected up front
    t, m = _clone()
    m["orrery_cplm_lexical_top_k"] = "1"
    with pytest.raises(ValueError, match="out of valid"):
        decode_lexical_tables_csr(t, m)

    # 13b. Single row length > top_k (even when nnz <= rows * top_k) rejected
    t, m = _clone()
    m["orrery_cplm_lexical_top_k"] = "2"
    t["cplm_head.lex_uni_indptr"] = torch.from_numpy(np.array([0, 3, 4], dtype=np.uint32))
    t["cplm_head.lex_uni_ids"] = torch.from_numpy(np.array([20, 21, 22, 30], dtype=np.uint16))
    t["cplm_head.lex_uni_cnts"] = torch.from_numpy(np.array([8, 3, 1, 5], dtype=np.uint16))
    m["orrery_cplm_lex_uni_nnz"] = "4"
    with pytest.raises(ValueError, match="exceeds top_k"):
        decode_lexical_tables_csr(t, m)

    # 14. Corrupt / truncated safetensors files & unknown lex format
    trunc = tmp_path / "trunc.safetensors"
    trunc.write_bytes(b"\x01\x02\x03")
    with pytest.raises(ValueError, match="Truncated safetensors"):
        load_cplm_lexical_sidecar(trunc)

    bad_hdr = tmp_path / "bad_hdr.safetensors"
    bad_json = b"{not json"
    bad_hdr.write_bytes(struct.pack("<Q", len(bad_json)) + bad_json)
    with pytest.raises(ValueError, match="Corrupt safetensors JSON"):
        load_cplm_lexical_sidecar(bad_hdr)

    unk_fmt = tmp_path / "unk_fmt.safetensors"
    t, m = _clone()
    m["orrery_cplm_lex_format"] = "csr_v99"
    m["orrery_cplm_use_novel_lexical_mem"] = "1"
    save_file(t, str(unk_fmt), metadata=m)
    with pytest.raises(ValueError, match="Unsupported orrery_cplm_lex_format"):
        load_cplm_lexical_sidecar(unk_fmt)


def test_csr_canonical_reordering_zero_row_drop_and_dense_legacy_compat(tmp_path: Path) -> None:
    vocab_size = 64
    top_k = 4
    # Row 0 has hole + unsorted (-cnt, id); Row 1 is all-zero and MUST be omitted; Row 2 has tie break.
    uni_keys = torch.tensor([1, 2, 3], dtype=torch.int64)
    uni_ids = torch.tensor(
        [
            [vocab_size, 9, 7, 8],
            [vocab_size, vocab_size, vocab_size, vocab_size],
            [15, 12, vocab_size, vocab_size],
        ],
        dtype=torch.int32,
    )
    uni_cnts = torch.tensor(
        [
            [0.0, 2.0, 5.0, 5.0],
            [0.0, 0.0, 0.0, 0.0],
            [4.0, 4.0, 0.0, 0.0],
        ],
        dtype=torch.float32,
    )
    bi_keys = torch.tensor([(1 << 32) | 2], dtype=torch.int64)
    bi_ids = torch.tensor([[10, vocab_size, vocab_size, vocab_size]], dtype=torch.int32)
    bi_cnts = torch.tensor([[3.0, 0.0, 0.0, 0.0]], dtype=torch.float32)

    csr_t, csr_m = encode_lexical_tables_csr(
        uni_keys=uni_keys, uni_ids=uni_ids, uni_cnts=uni_cnts,
        bi_keys=bi_keys, bi_ids=bi_ids, bi_cnts=bi_cnts,
        vocab_size=vocab_size, top_k=top_k,
    )
    assert csr_m["orrery_cplm_lex_uni_rows"] == "2"  # row key=2 dropped
    assert csr_m["orrery_cplm_lex_uni_nnz"] == "5"
    assert csr_t["cplm_head.lex_uni_ids"].tolist() == [7, 8, 9, 12, 15]
    assert csr_t["cplm_head.lex_uni_cnts"].tolist() == [5, 5, 2, 4, 4]
    assert csr_t["cplm_head.lex_uni_indptr"].tolist() == [0, 3, 5]

    # Duplicate active id in encoder rejected.
    dup_ids = uni_ids.clone()
    dup_ids[0, 0] = 7
    dup_cnts = uni_cnts.clone()
    dup_cnts[0, 0] = 1.0
    with pytest.raises(ValueError, match="duplicate candidate"):
        encode_lexical_tables_csr(
            uni_keys=uni_keys, uni_ids=dup_ids, uni_cnts=dup_cnts,
            bi_keys=bi_keys, bi_ids=bi_ids, bi_cnts=bi_cnts,
            vocab_size=vocab_size, top_k=top_k,
        )

    # Pre-Wave-10 legacy dense sidecar (NO orrery_cplm_lex_format key) still loads cleanly.
    legacy_path = tmp_path / "legacy_dense.cplm.safetensors"
    legacy_tensors = {
        "cplm_head.lex_uni_keys": uni_keys,
        "cplm_head.lex_uni_ids": uni_ids,
        "cplm_head.lex_uni_cnts": uni_cnts,
        "cplm_head.lex_bi_keys": bi_keys,
        "cplm_head.lex_bi_ids": bi_ids,
        "cplm_head.lex_bi_cnts": bi_cnts,
    }
    legacy_meta = {
        "orrery_cplm_use_novel_lexical_mem": "1",
        "orrery_cplm_lexical_top_k": str(top_k),
    }
    save_file(legacy_tensors, str(legacy_path), metadata=legacy_meta)
    loaded, _, info = load_cplm_lexical_sidecar(legacy_path, expected_vocab_size=vocab_size, expected_top_k=top_k)
    assert info["format"] == "dense_legacy"
    assert torch.equal(loaded["cplm_head.lex_uni_keys"], uni_keys)


def test_csr_delta_zlib_roundtrip_and_tamper_rejection() -> None:
    model = _make_cplm_model()
    assert model.cplm_head is not None
    toks = _sample_tokens()
    model.cplm_head.build_and_set_lexical_memory(torch.tensor(toks, dtype=torch.long), bos_token_id=15, min_count=2)
    h = model.cplm_head
    csr_t, csr_m = encode_lexical_tables_csr(
        uni_keys=h.lex_uni_keys, uni_ids=h.lex_uni_ids, uni_cnts=h.lex_uni_cnts,
        bi_keys=h.lex_bi_keys, bi_ids=h.lex_bi_ids, bi_cnts=h.lex_bi_cnts,
        vocab_size=TINY_VOCAB_SIZE, top_k=4,
    )
    blob = pack_lexical_csr_delta_zlib(csr_t, csr_m, level=6)
    unpacked_t, unpacked_m = unpack_lexical_csr_delta_zlib(blob)
    assert unpacked_m == csr_m
    for k, v in csr_t.items():
        assert torch.equal(unpacked_t[k], v)

    with pytest.raises(ValueError, match="magic"):
        unpack_lexical_csr_delta_zlib(b"NOPE" + blob[4:])

    tampered = bytearray(blob)
    tampered[-1] ^= 0xFF
    with pytest.raises(ValueError):
        unpack_lexical_csr_delta_zlib(bytes(tampered))


def test_export_gguf_rejects_invalid_cplm_lex_format_and_cli_flag(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(ValueError, match="cplm_lex_format"):
        export_orrery_to_gguf(tmp_path, tmp_path / "out.gguf", cplm_lex_format="bogus")

    # Confirm CLI exposes --cplm-lex-format and rejects invalid choices.
    monkeypatch.setattr("sys.argv", ["export_gguf", "--ckpt", str(tmp_path), "--out", str(tmp_path / "o.gguf"), "--cplm-lex-format", "bad"])
    with pytest.raises(SystemExit) as exc:
        export_gguf_main()
    assert exc.value.code == 2


def test_csr_review_hardening_guards(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import os
    import zlib

    vocab_size = 128
    top_k = 4
    uni_keys = torch.tensor([5, 10], dtype=torch.int64)
    uni_ids = torch.tensor([[20, 21, vocab_size, vocab_size], [30, vocab_size, vocab_size, vocab_size]], dtype=torch.int32)
    uni_cnts = torch.tensor([[8.0, 3.0, 0.0, 0.0], [5.0, 0.0, 0.0, 0.0]], dtype=torch.float32)
    bi_keys = torch.tensor([(5 << 32) | 10], dtype=torch.int64)
    bi_ids = torch.tensor([[22, vocab_size, vocab_size, vocab_size]], dtype=torch.int32)
    bi_cnts = torch.tensor([[4.0, 0.0, 0.0, 0.0]], dtype=torch.float32)

    base_t, base_m = encode_lexical_tables_csr(
        uni_keys=uni_keys, uni_ids=uni_ids, uni_cnts=uni_cnts,
        bi_keys=bi_keys, bi_ids=bi_ids, bi_cnts=bi_cnts,
        vocab_size=vocab_size, top_k=top_k,
    )

    def _clone() -> tuple[dict[str, torch.Tensor], dict[str, str]]:
        return {k: v.clone() for k, v in base_t.items()}, dict(base_m)

    # 1. Empty row rejected fail-closed
    t, m = _clone()
    t["cplm_head.lex_uni_indptr"] = torch.from_numpy(np.array([0, 0, 3], dtype=np.uint32))
    with pytest.raises(ValueError, match="empty row"):
        decode_lexical_tables_csr(t, m)

    # 2. Unsorted per-row (-cnt, id) rejected fail-closed
    t, m = _clone()
    ids_bad = t["cplm_head.lex_uni_ids"].numpy().copy()
    cnts_bad = t["cplm_head.lex_uni_cnts"].numpy().copy()
    ids_bad[0], ids_bad[1] = ids_bad[1], ids_bad[0]
    cnts_bad[0], cnts_bad[1] = cnts_bad[1], cnts_bad[0]
    t["cplm_head.lex_uni_ids"] = torch.from_numpy(ids_bad)
    t["cplm_head.lex_uni_cnts"] = torch.from_numpy(cnts_bad)
    with pytest.raises(ValueError, match="sorted by"):
        decode_lexical_tables_csr(t, m)

    # 3. Dense expansion budget bomb rejected in BOTH decoder and delta+zlib BEFORE decompression
    with pytest.raises(ValueError, match="max_dense_bytes"):
        decode_lexical_tables_csr(base_t, base_m, max_dense_bytes=16)

    dz_ok = pack_lexical_csr_delta_zlib(base_t, base_m, level=6)
    with pytest.raises(ValueError, match="max_dense_bytes"):
        unpack_lexical_csr_delta_zlib(dz_ok, max_dense_bytes=16)

    # 4. uni_rows > vocab_size rejected
    t, m = _clone()
    m["orrery_cplm_lex_uni_rows"] = str(vocab_size + 1)
    with pytest.raises(ValueError, match="exceeds vocab_size"):
        decode_lexical_tables_csr(t, m)

    # 5. Truncated and trailing-garbage zlib streams rejected
    with pytest.raises(ValueError, match="truncated or contains trailing"):
        unpack_lexical_csr_delta_zlib(dz_ok + b"\x00\x01")
    hdr_len = struct.unpack_from("<I", dz_ok, 4)[0]
    hdr_obj = json.loads(dz_ok[8 : 8 + hdr_len].decode("utf-8"))
    trunc_z = dz_ok[: 8 + hdr_len] + zlib.compress(b"x")[:4]
    with pytest.raises(ValueError):
        unpack_lexical_csr_delta_zlib(trunc_z)
    # Non-lowercase / bad sha256 rejected
    hdr_bad_sha = dict(hdr_obj, raw_sha256=hdr_obj["raw_sha256"].upper())
    hb = json.dumps(hdr_bad_sha, sort_keys=True, separators=(",", ":")).encode("utf-8")
    with pytest.raises(ValueError, match="raw_sha256"):
        unpack_lexical_csr_delta_zlib(b"OCZ1" + struct.pack("<I", len(hb)) + hb + dz_ok[8 + hdr_len :])
    # Non-sequential / overlapping manifest bounds rejected before decompression
    hdr_bad_off = copy.deepcopy(hdr_obj)
    hdr_bad_off["tensors"]["cplm_head.lex_uni_indptr"]["offset"] = 0
    hb2 = json.dumps(hdr_bad_off, sort_keys=True, separators=(",", ":")).encode("utf-8")
    with pytest.raises(ValueError, match="overlapping"):
        unpack_lexical_csr_delta_zlib(b"OCZ1" + struct.pack("<I", len(hb2)) + hb2 + dz_ok[8 + hdr_len :])
    # Oversized archive input rejected
    with pytest.raises(ValueError, match="oversized"):
        unpack_lexical_csr_delta_zlib(dz_ok, max_archive_bytes=16)

    # 6. Oversized sidecar file cap rejected before reading payload
    sc_path = tmp_path / "cap.cplm.safetensors"
    save_file(base_t, str(sc_path), metadata={**base_m, "orrery_cplm_use_novel_lexical_mem": "1"})
    with pytest.raises(ValueError, match="max_sidecar_bytes"):
        load_cplm_lexical_sidecar(sc_path, max_sidecar_bytes=16)

    # 7. Non-integer keys/ids rejected; integer > UINT32_MAX rejected in auto; >2^24 rejected in f32
    with pytest.raises(ValueError, match="integer dtype"):
        encode_lexical_tables_csr(
            uni_keys=uni_keys.float(), uni_ids=uni_ids, uni_cnts=uni_cnts,
            bi_keys=bi_keys, bi_ids=bi_ids, bi_cnts=bi_cnts,
            vocab_size=vocab_size, top_k=top_k,
        )
    with pytest.raises(ValueError, match="integer dtype"):
        encode_lexical_tables_csr(
            uni_keys=uni_keys, uni_ids=uni_ids.float(), uni_cnts=uni_cnts,
            bi_keys=bi_keys, bi_ids=bi_ids, bi_cnts=bi_cnts,
            vocab_size=vocab_size, top_k=top_k,
        )
    huge_cnts = torch.tensor([[10**12, 3, 0, 0], [5, 0, 0, 0]], dtype=torch.int64)
    with pytest.raises(ValueError, match="exceeds uint32 maximum"):
        encode_lexical_tables_csr(
            uni_keys=uni_keys, uni_ids=uni_ids, uni_cnts=huge_cnts,
            bi_keys=bi_keys, bi_ids=bi_ids, bi_cnts=bi_cnts,
            vocab_size=vocab_size, top_k=top_k, counts_mode="auto",
        )
    lossy_f32 = torch.tensor([[20_000_000, 3, 0, 0], [5, 0, 0, 0]], dtype=torch.int64)
    with pytest.raises(ValueError, match="2\\^24"):
        encode_lexical_tables_csr(
            uni_keys=uni_keys, uni_ids=uni_ids, uni_cnts=lossy_f32,
            bi_keys=bi_keys, bi_ids=bi_ids, bi_cnts=bi_cnts,
            vocab_size=vocab_size, top_k=top_k, counts_mode="f32",
        )

    # 8. vocab_size boundaries: 65536 (U16/shift=16) vs 65537 (U32/shift=32) + U64 indptr round-trip
    for vs, exp_uk, exp_bk, exp_shift, exp_ids in (
        (65536, "U16", "U32", "16", "U16"),
        (65537, "U32", "I64", "32", "U32"),
    ):
        uk = torch.tensor([0, vs - 1], dtype=torch.int64)
        ui = torch.tensor([[vs - 1, vs, vs, vs], [1, vs, vs, vs]], dtype=torch.int32)
        uc = torch.tensor([[9.0, 0.0, 0.0, 0.0], [2.0, 0.0, 0.0, 0.0]], dtype=torch.float32)
        bk = torch.tensor([((vs - 2) << 32) | (vs - 1)], dtype=torch.int64)
        bi = torch.tensor([[vs - 1, vs, vs, vs]], dtype=torch.int32)
        bc = torch.tensor([[4.0, 0.0, 0.0, 0.0]], dtype=torch.float32)
        ct, cm = encode_lexical_tables_csr(
            uni_keys=uk, uni_ids=ui, uni_cnts=uc, bi_keys=bk, bi_ids=bi, bi_cnts=bc,
            vocab_size=vs, top_k=4,
        )
        assert cm["orrery_cplm_lex_uni_keys_dtype"] == exp_uk
        assert cm["orrery_cplm_lex_bi_keys_dtype"] == exp_bk
        assert cm["orrery_cplm_lex_bi_key_shift"] == exp_shift
        assert cm["orrery_cplm_lex_ids_dtype"] == exp_ids
        dec, _ = decode_lexical_tables_csr(ct, cm, expected_vocab_size=vs, expected_top_k=4)
        assert torch.equal(dec["cplm_head.lex_bi_keys"], bk)

    # U64 indptr round-trip
    t_u64, m_u64 = _clone()
    t_u64["cplm_head.lex_uni_indptr"] = torch.from_numpy(t_u64["cplm_head.lex_uni_indptr"].numpy().astype(np.uint64))
    t_u64["cplm_head.lex_bi_indptr"] = torch.from_numpy(t_u64["cplm_head.lex_bi_indptr"].numpy().astype(np.uint64))
    m_u64["orrery_cplm_lex_indptr_dtype"] = "U64"
    dec_u64, info_u64 = decode_lexical_tables_csr(t_u64, m_u64)
    assert info_u64["indptr_dtype"] == "U64"
    assert torch.equal(dec_u64["cplm_head.lex_uni_keys"], uni_keys)

    # 9. dense_v1 top_k bounds check
    leg_bad = tmp_path / "leg_bad_k.cplm.safetensors"
    save_file(
        {
            "cplm_head.lex_uni_keys": uni_keys,
            "cplm_head.lex_uni_ids": uni_ids,
            "cplm_head.lex_uni_cnts": uni_cnts,
            "cplm_head.lex_bi_keys": bi_keys,
            "cplm_head.lex_bi_ids": bi_ids,
            "cplm_head.lex_bi_cnts": bi_cnts,
        },
        str(leg_bad),
        metadata={"orrery_cplm_use_novel_lexical_mem": "1", "orrery_cplm_lexical_top_k": "257"},
    )
    with pytest.raises(ValueError, match="exceeds maximum 256"):
        load_cplm_lexical_sidecar(leg_bad)

    # 10. U32 0.0 log-prob parity
    model = _make_cplm_model()
    assert model.cplm_head is not None
    lex_dir = tmp_path / "lex_u32_p"
    _write_u16_bin(lex_dir / "s0.bin", _sample_tokens())
    build_cplm_lexical_memory_from_dir(model.cplm_head, lexical_data_dir=lex_dir, min_count=2, bos_token_id=15)
    with torch.no_grad():
        model.cplm_head.lex_uni_cnts[0, 0] = 70000.0
    ckpt_u32 = tmp_path / "ckpt_u32_p"
    _save_ckpt_with_tok(model, ckpt_u32)
    res_u32 = export_orrery_to_gguf(ckpt_u32, tmp_path / "u32_p.gguf", outtype="f32", write_modelfile=False, cplm_lex_format="csr_u32")
    sd_u32, _, _ = load_cplm_lexical_sidecar(Path(res_u32["cplm_sidecar_path"]), expected_vocab_size=TINY_VOCAB_SIZE, expected_top_k=4)
    m_u32 = copy.deepcopy(model).eval()
    assert m_u32.cplm_head is not None
    m_u32.cplm_head.set_lexical_memory(
        uni_keys=sd_u32["cplm_head.lex_uni_keys"], uni_ids=sd_u32["cplm_head.lex_uni_ids"], uni_cnts=sd_u32["cplm_head.lex_uni_cnts"],
        bi_keys=sd_u32["cplm_head.lex_bi_keys"], bi_ids=sd_u32["cplm_head.lex_bi_ids"], bi_cnts=sd_u32["cplm_head.lex_bi_cnts"],
    )
    seq = torch.tensor([[15, 20, 21, 99, 30, 31, 98]], dtype=torch.long)
    with torch.no_grad():
        lp_ref = model(input_ids=seq, packed_doc_mask=False).logits
        lp_u32 = m_u32(input_ids=seq, packed_doc_mask=False).logits
    assert float((lp_ref - lp_u32).abs().max().item()) == 0.0

    # 11. export_gguf atomic temp-file cleanup when safetensors save fails mid-write
    import safetensors.torch as _st_torch

    out_fail_dir = tmp_path / "fail_cleanup"
    out_fail_dir.mkdir()
    def _boom(*_a: Any, **_kw: Any) -> bytes:
        raise RuntimeError("simulated disk write failure")
    monkeypatch.setattr(_st_torch, "save", _boom)
    with pytest.raises(RuntimeError, match="simulated disk write failure"):
        export_orrery_to_gguf(ckpt_u32, out_fail_dir / "fail.gguf", outtype="f32", write_modelfile=False)
    monkeypatch.undo()
    leftover_tmps = [p.name for p in out_fail_dir.iterdir() if p.name.endswith(".tmp")]
    assert leftover_tmps == [], f"Leaked temp files on error: {leftover_tmps}"

    # 12. Direct golden fixture verification when ORRERY_CSR_FIXTURES_DIR is provided
    fix_env = os.environ.get("ORRERY_CSR_FIXTURES_DIR")
    if fix_env:
        fix_dir = Path(fix_env)
        manifest = json.loads((fix_dir / "fixtures_manifest.json").read_text(encoding="utf-8"))
        for fname, info in manifest["fixtures"].items():
            fp = fix_dir / fname
            if info["expected_valid"]:
                load_cplm_lexical_sidecar(fp, expected_vocab_size=manifest["vocab_size"], expected_top_k=manifest["lexical_top_k"])
            else:
                with pytest.raises(ValueError):
                    load_cplm_lexical_sidecar(fp, expected_vocab_size=manifest["vocab_size"], expected_top_k=manifest["lexical_top_k"])
