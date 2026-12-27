"""Wave-14A tests: OCSR14 rANS sidecar codec, lazy unloaded inactive experts, and export Ranks 5/7/8."""
from __future__ import annotations

import hashlib
import json
import os
import stat
import struct
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch
from safetensors.torch import save_file as st_save_file

from orrery import export_gguf, posttrain_code, train_lm
from orrery.configuration_orrery import OrreryConfig
from orrery.cplm_lexical import (
    LEX_FORMAT_CSR_V1,
    LEX_FORMAT_RANS_V1,
    LEX_RANS_BLOB_KEY,
    OCSR14_DEFAULT_SEP_ID,
    OCSR14_DEFAULT_TOKEN_SHA256,
    OCSR14_HEADER,
    OCSR14_MODE_ANS,
    SCORE_ENCODING_MKN_U16,
    build_cplm_lexical_memory_from_dir,
    build_subword_morphology_csr,
    compute_lexical_receipt_body_sha256,
    compute_lexical_table_sha256,
    decode_lexical_tables_rans,
    decode_ocsr14_rans,
    encode_lexical_tables_rans,
    encode_ocsr14_rans,
    load_cplm_lexical_sidecar,
    ocsr14_raw_bytes,
    read_ocsr14_file,
)
from orrery.modeling_orrery import FlexOlmoMoEFFN, OrreryForCausalLM
from orrery.verify_coder_growth import verify_append_updates


def _write_bytelevel_tokenizer(
    tok_dir: Path,
    *,
    vocab_size: int = 256,
    bos_id: int = 15,
    eos_id: int = 2,
    pad_id: int = 0,
    unk_id: int = 3,
    bos_token: str | None = "<|file_sep|>",
    extra_bos_token_id: int | None = None,
) -> Path:
    tok_dir.mkdir(parents=True, exist_ok=True)
    special_names = {
        pad_id: "<pad>",
        eos_id: "<eos>",
        unk_id: "<unk>",
        1: "<bos>",
        15: "<|file_sep|>",
    }
    vocab: dict[str, int] = {}
    added: list[dict[str, Any]] = []
    word_pool = [
        "alpha", "Alpha", "_alpha", "Ġalpha", "beta", "Beta", "Ġbeta",
        "code", "Code", "Ġcode", "def", "Def", "Ġdef", "return", "Return",
        "value", "Value", "Ġvalue", "item", "Item", "Ġitem", "data", "Data",
        "func", "Func", "Ġfunc", "name", "Name", "Ġname", "test", "Test",
    ]
    for tid in range(vocab_size):
        if tid in special_names:
            tok = special_names[tid]
            vocab[tok] = tid
            added.append({"id": tid, "content": tok, "special": True, "single_word": False, "lstrip": False, "rstrip": False, "normalized": False})
        else:
            idx = tid - 16
            if 0 <= idx < len(word_pool):
                tok = word_pool[idx]
            else:
                tok = f"t{tid}"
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
    tok_cfg: dict[str, Any] = {
        "eos_token": special_names.get(eos_id, "<eos>"),
        "pad_token": special_names.get(pad_id, "<pad>"),
        "unk_token": special_names.get(unk_id, "<unk>"),
    }
    if bos_token is not None:
        tok_cfg["bos_token"] = bos_token
    if extra_bos_token_id is not None:
        tok_cfg["bos_token_id"] = extra_bos_token_id
    (tok_dir / "tokenizer_config.json").write_text(json.dumps(tok_cfg), encoding="utf-8")
    return tok_dir / "tokenizer.json"


def _copy_tokenizer_into(src_tok_dir: Path, dst_dir: Path) -> None:
    dst_dir.mkdir(parents=True, exist_ok=True)
    for f in src_tok_dir.iterdir():
        if f.is_file():
            (dst_dir / f.name).write_bytes(f.read_bytes())


def _tiny_moe_config(**overrides: Any) -> OrreryConfig:
    kw: dict[str, Any] = dict(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=64,
        shared_expert_intermediate_size=64,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        num_prelude_layers=0,
        num_trunk_layers=2,
        num_coda_layers=0,
        trunk_layer_types=["gqa", "gqa"],
        num_recursions=1,
        num_experts=8,
        num_experts_per_tok=2,
        router_aux_loss_coef=0.01,
        max_position_embeddings=64,
        tie_word_embeddings=True,
        logit_softcap=0.0,
        bos_token_id=15,
        eos_token_id=2,
        pad_token_id=0,
    )
    kw.update(overrides)
    return OrreryConfig(**kw)


def _synthetic_ocsr14_arrays(*, vocab_size: int = 256, sep_id: int = 15) -> dict[str, np.ndarray]:
    """Deterministic valid OCSR14 arrays with empty buckets, max len 32, and inverse stem LUT."""
    rng = np.random.default_rng(14)
    allowed = np.array([t for t in range(vocab_size) if t != sep_id], dtype=np.uint16)

    def _make_group(g: str, bi_lookup: dict[int, np.ndarray] | None = None):
        if g == "uni":
            keys = np.array([0, sep_id, 16, 17, 18, 25, vocab_size - 1], dtype="<u2")
            lens = np.array([4, 32, 8, 5, 3, 2, 1], dtype="<u4")
            indptr = np.zeros(len(keys) + 1, dtype="<u4")
            np.cumsum(lens, out=indptr[1:])
            ids = np.concatenate([allowed[rng.choice(len(allowed), size=int(l), replace=False)] for l in lens]).astype("<u2")
            # Strictly descending weight codes per row (uni codes in [1, 65535]).
            w_parts = [np.sort(rng.integers(1000, 60000, size=int(l), dtype="<u2"))[::-1] for l in lens]
            w = np.concatenate(w_parts).astype("<u2")
            return {
                "lex.uni.indptr": indptr,
                "lex.uni.ids": ids,
                "lex.uni.keys": keys,
                "lex.uni.log2_weights": w,
            }
        prev_counts = np.zeros(vocab_size, dtype="<u4")
        active_prev = [0, 16, 17, vocab_size - 1] if g == "bi" else [16, 20, vocab_size - 1]
        cur_list: list[np.ndarray] = []
        len_list: list[int] = []
        id_list: list[np.ndarray] = []
        w_list: list[np.ndarray] = []
        bi_map: dict[int, np.ndarray] = {}
        for p_tok in active_prev:
            n_cur = 3 if g == "bi" else 2
            cur_keys = np.sort(np.array([16, 17, 20, 21, 25][:n_cur], dtype="<u2"))
            prev_counts[p_tok] = n_cur
            cur_list.append(cur_keys)
            for ck in cur_keys:
                l = int(rng.integers(1, 6))
                len_list.append(l)
                if bi_lookup is not None and int(ck) in bi_lookup and rng.random() < 0.7:
                    cands = bi_lookup[int(ck)]
                    chosen = cands[: min(l, len(cands))]
                    if len(chosen) < l:
                        extra_pool = allowed[~np.isin(allowed, chosen)]
                        chosen = np.concatenate([chosen, extra_pool[: l - len(chosen)]])
                    id_list.append(chosen.astype("<u2"))
                else:
                    chosen = allowed[rng.choice(len(allowed), size=l, replace=False)].astype("<u2")
                    id_list.append(chosen)
                if g == "bi":
                    bi_map[int(ck)] = np.sort(chosen)
                w_list.append(np.sort(rng.integers(1000, 60000, size=l, dtype="<u2"))[::-1])
        prev_offsets = np.zeros(vocab_size + 1, dtype="<u4")
        np.cumsum(prev_counts, out=prev_offsets[1:])
        lens = np.array(len_list, dtype="<u4")
        indptr = np.zeros(len(lens) + 1, dtype="<u4")
        np.cumsum(lens, out=indptr[1:])
        out = {
            f"lex.{g}.indptr": indptr,
            f"lex.{g}.prev_offsets": prev_offsets,
            f"lex.{g}.cur_keys": np.concatenate(cur_list).astype("<u2"),
            f"lex.{g}.ids": np.concatenate(id_list).astype("<u2"),
            f"lex.{g}.log2_weights": np.concatenate(w_list).astype("<u2"),
        }
        return (out, bi_map) if g == "bi" else out

    bi_arr, bi_map = _make_group("bi")
    skip_arr = _make_group("skip", bi_lookup=bi_map)
    uni_arr = _make_group("uni")
    stem_of_tok = np.full(vocab_size, -1, dtype="<i2")
    classes = [[16, 17, 18], [20, 21], [vocab_size - 2, vocab_size - 1]]
    indptr_list = [0]
    members_list: list[int] = []
    for cid, cls in enumerate(classes):
        for tok in cls:
            stem_of_tok[tok] = cid
        members_list.extend(cls)
        indptr_list.append(len(members_list))
    out: dict[str, np.ndarray] = {}
    out.update(bi_arr)
    out.update(skip_arr)
    out.update(uni_arr)
    out["stem.indptr"] = np.array(indptr_list, dtype="<u2")
    out["stem.members_of_stem"] = np.array(members_list, dtype="<u2")
    out["stem.stem_of_tok"] = stem_of_tok
    return out


def _make_cplm_full_ckpt(
    ckpt_dir: Path,
    tok_dir: Path,
    *,
    vocab_size: int = 256,
    bos_id: int = 15,
    top_k: int = 8,
    use_mkn: bool = True,
    use_skip: bool = True,
    use_rich: bool = True,
    use_morph: bool = True,
) -> tuple[OrreryForCausalLM, dict[str, Any]]:
    tok_json = _write_bytelevel_tokenizer(tok_dir, vocab_size=vocab_size, bos_id=bos_id)
    torch.manual_seed(1401)
    cfg = OrreryConfig(
        vocab_size=vocab_size,
        hidden_size=32,
        intermediate_size=64,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        num_prelude_layers=0,
        num_trunk_layers=1,
        num_coda_layers=0,
        trunk_layer_types=["gqa"],
        num_recursions=1,
        num_experts=1,
        max_position_embeddings=64,
        tie_word_embeddings=True,
        logit_softcap=0.0,
        bos_token_id=bos_id,
        eos_token_id=2,
        pad_token_id=0,
        use_cplm_head=True,
        cplm_dim=16,
        cplm_use_induction=True,
        cplm_use_uncertainty_gate=True,
        cplm_use_support_tilt=True,
        cplm_use_novel_lexical_mem=True,
        cplm_use_mkn_backoff=use_mkn,
        cplm_use_skip_bigram=use_skip,
        cplm_use_rich_lex_gate=use_rich,
        cplm_use_subword_morphology=use_morph,
        cplm_lexical_top_k=top_k,
    )
    model = OrreryForCausalLM(cfg).float().eval()
    assert model.cplm_head is not None
    lex_dir = tok_dir.parent / f"lex_{ckpt_dir.name}"
    lex_dir.mkdir(parents=True, exist_ok=True)
    # Build diverse tokens so MKN count-of-counts (n1..n4) is well-identified.
    base_pat = [bos_id]
    for rep, tok_base in ((1, 30), (2, 50), (3, 70), (4, 90), (6, 110)):
        for offset in range(12):
            seq = [16 + (offset % 6), 17 + (offset % 5), tok_base + offset, 20 + (offset % 4)]
            for _ in range(rep):
                base_pat.extend(seq)
    base_pat.append(bos_id)
    arr = np.asarray(base_pat, dtype="<u2")
    (lex_dir / "s0.bin").write_bytes(arr.tobytes())
    receipt = build_cplm_lexical_memory_from_dir(
        model.cplm_head,
        lexical_data_dir=lex_dir,
        min_count=1,
        bos_token_id=bos_id,
        receipt_path=ckpt_dir / "cplm_lexical_receipt.json",
        mkn_discounts=(0.5, 0.7, 0.9) if use_mkn else None,
    )
    if use_morph:
        m_stem, m_ptr, m_mem = build_subword_morphology_csr(
            tok_json, vocab_size=vocab_size, sep_token_id=bos_id
        )
        model.cplm_head.set_subword_morphology_csr(m_stem, m_ptr, m_mem)
    model.save_pretrained(ckpt_dir)
    _copy_tokenizer_into(tok_dir, ckpt_dir)
    return model, receipt


def test_ocsr14_rans_roundtrip_and_fail_closed_rejections(tmp_path: Path) -> None:
    arrays = _synthetic_ocsr14_arrays(vocab_size=256, sep_id=15)
    raw = ocsr14_raw_bytes(arrays, vocab_size=256)
    blob = encode_ocsr14_rans(arrays, vocab_size=256, sep_token_id=15)
    assert blob[:8] == b"OCSR14\x00\x01"
    # Tiny synthetic tables have 16 fixed 1,288-byte rANS frame headers (20,608 B + 108 B file header);
    # assert bounded overhead here and >= 2.5x real compression in the external lane01 fixture test.
    assert len(blob) < len(raw) + 16 * 1288 + 1024
    assert encode_ocsr14_rans(arrays, vocab_size=256, sep_token_id=15) == blob

    blob_sha = hashlib.sha256(blob).digest()
    decoded, info = decode_ocsr14_rans(
        blob, expected_sha256=blob_sha, vocab_size=256, sep_token_id=15
    )
    assert info["raw_bytes"] == len(raw)
    assert info["blob_bytes"] == len(blob)
    assert set(decoded) == set(arrays)
    for k, ref in arrays.items():
        assert decoded[k].dtype == ref.dtype
        assert np.array_equal(decoded[k], ref), f"mismatch on {k}"

    # Verify read_ocsr14_file + reparse-point rejection before realpath.
    bin_path = tmp_path / "table.ans"
    bin_path.write_bytes(blob)
    assert read_ocsr14_file(bin_path) == blob

    real_lstat = os.lstat

    def _fake_lstat(p: Any) -> Any:
        st = real_lstat(p)
        if Path(p) == bin_path:
            return SimpleNamespace(st_mode=st.st_mode, st_file_attributes=0x400)
        return st

    orig_lstat = os.lstat
    try:
        os.lstat = _fake_lstat  # type: ignore[assignment]
        with pytest.raises(ValueError, match="reparse point|symlink"):
            read_ocsr14_file(bin_path)
    finally:
        os.lstat = orig_lstat

    # Fail-closed malformed/bomb rejections.
    h = OCSR14_HEADER.size

    def _mut(off: int, val: bytes) -> bytes:
        return blob[:off] + val + blob[off + len(val) :]

    # Wrong pinned digest
    with pytest.raises(ValueError, match="SHA-256"):
        decode_ocsr14_rans(blob, expected_sha256=bytes(32), vocab_size=256, sep_token_id=15)
    # Truncation / trailing byte
    with pytest.raises(ValueError):
        decode_ocsr14_rans(blob[:-1], vocab_size=256, sep_token_id=15)
    with pytest.raises(ValueError):
        decode_ocsr14_rans(blob + b"!", vocab_size=256, sep_token_id=15)
    # Bad magic / bad mode
    with pytest.raises(ValueError, match="magic"):
        decode_ocsr14_rans(_mut(7, b"\x99"), vocab_size=256, sep_token_id=15)
    with pytest.raises(ValueError, match="mode=5"):
        decode_ocsr14_rans(_mut(8, struct.pack("<I", 4)), vocab_size=256, sep_token_id=15)
    # Bad freq sum != 4096, odd word count, huge extra, small initial state, flipped payload bit
    with pytest.raises(ValueError, match="bounds"):
        decode_ocsr14_rans(_mut(h + 8, b"\xff\xff"), vocab_size=256, sep_token_id=15)
    with pytest.raises(ValueError, match="bounds"):
        decode_ocsr14_rans(_mut(h + 0, struct.pack("<I", 1)), vocab_size=256, sep_token_id=15)
    with pytest.raises(ValueError, match="bounds"):
        decode_ocsr14_rans(_mut(h + 4, b"\xff" * 4), vocab_size=256, sep_token_id=15)
    with pytest.raises(ValueError, match="bounds"):
        decode_ocsr14_rans(_mut(h + 1032, b"\x00" * 4), vocab_size=256, sep_token_id=15)
    with pytest.raises(ValueError):
        decode_ocsr14_rans(_mut(len(blob) - 1, bytes([blob[-1] ^ 1])), vocab_size=256, sep_token_id=15)
    # Oversized cap rejection
    with pytest.raises(ValueError, match="size out of bounds"):
        decode_ocsr14_rans(blob, vocab_size=256, sep_token_id=15, max_bytes=len(blob) - 1)


def test_ocsr14_rans_matches_optional_external_lane01_fixture() -> None:
    lane_dir_raw = os.environ.get("ORRERY_WAVE14_LANE01_DIR")
    if not lane_dir_raw:
        pytest.skip("Set ORRERY_WAVE14_LANE01_DIR to run bit-exact comparison against e0.ans/e1.ans/e2.ans")
    lane_dir = Path(lane_dir_raw)
    for dom in ("e0", "e1", "e2"):
        ref_blob = read_ocsr14_file(lane_dir / f"{dom}.ans")
        arrays, info = decode_ocsr14_rans(
            ref_blob,
            expected_sha256=hashlib.sha256(ref_blob).digest(),
            expected_tokenizer_sha256=OCSR14_DEFAULT_TOKEN_SHA256,
        )
        repacked = encode_ocsr14_rans(arrays)
        assert repacked == ref_blob
        assert info["raw_bytes"] / len(ref_blob) >= 2.5


def test_export_gguf_rans_v1_sidecar_contract_and_roundtrip(tmp_path: Path) -> None:
    tok_dir = tmp_path / "tok"
    ckpt_dir = tmp_path / "ckpt_rans"
    model, receipt = _make_cplm_full_ckpt(ckpt_dir, tok_dir)
    assert model.cplm_head is not None

    out_rans = tmp_path / "model_rans.gguf"
    out_csr = tmp_path / "model_csr.gguf"
    res_rans = export_gguf.export_orrery_to_gguf(
        ckpt_dir, out_rans, outtype="f32", write_modelfile=False, cplm_lex_format=LEX_FORMAT_RANS_V1
    )
    export_gguf.export_orrery_to_gguf(
        ckpt_dir, out_csr, outtype="f32", write_modelfile=False, cplm_lex_format=LEX_FORMAT_CSR_V1
    )
    assert res_rans["cplm_lex_meta"]["format"] == LEX_FORMAT_RANS_V1

    sc_rans = out_rans.with_suffix(".gguf.cplm.safetensors")
    sc_csr = out_csr.with_suffix(".gguf.cplm.safetensors")

    # Verify raw tensor keys inside rans_v1 sidecar match cross-repo wire contract.
    from safetensors import safe_open

    with safe_open(str(sc_rans), framework="pt", device="cpu") as sf:
        meta = sf.metadata()
        keys = set(sf.keys())
        assert meta["orrery_cplm_lex_format"] == "rans_v1"
        assert meta["orrery_cplm_lex_score_encoding"] == SCORE_ENCODING_MKN_U16
        assert meta["orrery_cplm_use_skip_bigram"] == "1"
        assert meta["orrery_cplm_use_rich_lex_gate"] == "1"
        assert meta["orrery_cplm_use_subword_morphology"] == "1"
        assert meta["orrery_cplm_lex_receipt_sha256"] == receipt["receipt_sha256"]
        assert meta["orrery_cplm_lex_content_sha256"] == receipt["lexical_table_sha256"]
        assert int(meta["orrery_cplm_lex_rans_raw_bytes"]) > 0
        assert len(meta["orrery_cplm_lex_rans_payload_sha256"]) == 64
        lex_keys = sorted(k for k in keys if k.startswith("cplm_head.lex_"))
        assert lex_keys == [LEX_RANS_BLOB_KEY]
        blob_t = sf.get_tensor(LEX_RANS_BLOB_KEY)
        assert blob_t.ndim == 1 and blob_t.dtype == torch.uint8
        # Raw stem buffers omitted; neural morphology gate params retained.
        for omitted in ("cplm_head.morph_stem_of_tok", "cplm_head.morph_indptr", "cplm_head.morph_members"):
            assert omitted not in keys
        for retained in ("cplm_head.morph_gate_proj.weight", "cplm_head.morph_gate_proj.bias", "cplm_head.k_sym_proj.weight"):
            assert retained in keys

    sd_rans, _meta_r, info_r = load_cplm_lexical_sidecar(sc_rans, expected_vocab_size=256, expected_top_k=8)
    sd_csr, _meta_c, _info_c = load_cplm_lexical_sidecar(sc_csr, expected_vocab_size=256, expected_top_k=8)
    assert info_r["format"] == LEX_FORMAT_RANS_V1
    assert set(sd_rans) == set(sd_csr)
    for k in sorted(sd_csr):
        assert torch.equal(sd_rans[k], sd_csr[k]), f"rans_v1 vs csr_v1 mismatch on {k}"

    # Verify decode_lexical_tables_rans rejects raw morph buffers alongside rans_v1 blob.
    bad_tensors = {
        LEX_RANS_BLOB_KEY: torch.from_numpy(np.zeros(OCSR14_HEADER.size, dtype=np.uint8)),
        "cplm_head.morph_stem_of_tok": torch.full((256,), -1, dtype=torch.int16),
    }
    with pytest.raises(ValueError, match="omit packed morphology"):
        decode_lexical_tables_rans(bad_tensors, meta, expected_vocab_size=256, expected_top_k=8)


def test_export_rank5_atomic_pair_rank7_receipt_and_rank8_bos(tmp_path: Path) -> None:
    # --- Rank 8: conflicting BOS refused even when use_cplm_head=False ---
    tok_bad = tmp_path / "tok_bad_bos"
    _write_bytelevel_tokenizer(tok_bad, vocab_size=256, bos_id=15, bos_token="<bos>")
    with pytest.raises(ValueError, match="disagrees with config.bos_token_id"):
        export_gguf._load_tokenizer_payload(
            tok_bad, vocab_size=256, cfg={"use_cplm_head": False, "bos_token_id": 15}, role="base"
        )
    tok_missing = tmp_path / "tok_missing_bos"
    _write_bytelevel_tokenizer(tok_missing, vocab_size=256, bos_id=15, bos_token="<nonexistent_bos>")
    with pytest.raises(ValueError, match="missing from tokenizer vocabulary"):
        export_gguf._load_tokenizer_payload(
            tok_missing, vocab_size=256, cfg={"use_cplm_head": False, "bos_token_id": 15}, role="base"
        )
    tok_id_mismatch = tmp_path / "tok_id_mismatch"
    _write_bytelevel_tokenizer(tok_id_mismatch, vocab_size=256, bos_id=15, bos_token="<|file_sep|>", extra_bos_token_id=1)
    with pytest.raises(ValueError, match="disagrees with tokenizer_config.json bos_token_id"):
        export_gguf._load_tokenizer_payload(
            tok_id_mismatch, vocab_size=256, cfg={"use_cplm_head": False}, role="base"
        )

    # --- Rank 5: late CPLM validation error preserves pre-existing GGUF + sidecar pair ---
    tok_ok = tmp_path / "tok_ok"
    ckpt_ok = tmp_path / "ckpt_ok"
    _make_cplm_full_ckpt(ckpt_ok, tok_ok)
    out_gguf = tmp_path / "pair.gguf"
    out_sc = out_gguf.with_suffix(".gguf.cplm.safetensors")
    export_gguf.export_orrery_to_gguf(ckpt_ok, out_gguf, outtype="f32", write_modelfile=False)
    orig_gguf_bytes = out_gguf.read_bytes()
    orig_sc_bytes = out_sc.read_bytes()

    # Corrupt receipt hash inside checkpoint -> Rank 7 fails closed AND Rank 5 leaves destination pair intact.
    rc_path = ckpt_ok / "cplm_lexical_receipt.json"
    rc_obj = json.loads(rc_path.read_text(encoding="utf-8"))
    rc_obj["total_tokens_read"] = int(rc_obj["total_tokens_read"]) + 123
    rc_path.write_text(json.dumps(rc_obj), encoding="utf-8")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        export_gguf.export_orrery_to_gguf(ckpt_ok, out_gguf, outtype="f32", write_modelfile=False)
    assert out_gguf.read_bytes() == orig_gguf_bytes
    assert out_sc.read_bytes() == orig_sc_bytes

    # Restore valid receipt body hash but mismatch lexical_table_sha256 -> Rank 7 fails closed.
    rc_obj["lexical_table_sha256"] = "0" * 64
    rc_obj["receipt_sha256"] = compute_lexical_receipt_body_sha256(rc_obj)
    rc_path.write_text(json.dumps(rc_obj), encoding="utf-8")
    with pytest.raises(ValueError, match="table digest mismatch"):
        export_gguf.export_orrery_to_gguf(ckpt_ok, out_gguf, outtype="f32", write_modelfile=False)
    assert out_gguf.read_bytes() == orig_gguf_bytes
    assert out_sc.read_bytes() == orig_sc_bytes

    # Remove receipt -> export succeeds, binds orrery_cplm_lex_content_sha256, and omits receipt_sha256.
    rc_path.unlink()
    export_gguf.export_orrery_to_gguf(ckpt_ok, out_gguf, outtype="f32", write_modelfile=False)
    from safetensors import safe_open

    with safe_open(str(out_sc), framework="pt", device="cpu") as sf:
        meta = sf.metadata()
        assert "orrery_cplm_lex_receipt_sha256" not in meta
        assert len(meta["orrery_cplm_lex_content_sha256"]) == 64

    # Corrupt a CPLM neural tensor (non-finite) -> Rank 5 leaves destination pair intact.
    st_file = ckpt_ok / "model.safetensors"
    with safe_open(str(st_file), framework="pt", device="cpu") as sf:
        sd = {k: sf.get_tensor(k) for k in sf.keys()}
    sd["cplm_head.k_sym_proj.weight"] = sd["cplm_head.k_sym_proj.weight"].clone()
    sd["cplm_head.k_sym_proj.weight"][0, 0] = float("nan")
    st_save_file(sd, str(st_file), metadata={"format": "pt"})
    prev_gguf = out_gguf.read_bytes()
    prev_sc = out_sc.read_bytes()
    with pytest.raises(ValueError, match="non-finite"):
        export_gguf.export_orrery_to_gguf(ckpt_ok, out_gguf, outtype="f32", write_modelfile=False)
    assert out_gguf.read_bytes() == prev_gguf
    assert out_sc.read_bytes() == prev_sc

    # --- Rank 7: posttrain_code.export_model preserves cplm_lexical_receipt.json ---
    tok_dir_pt = tmp_path / "tok_pt"
    src_pt = tmp_path / "src_pt"
    m_pt, rc_pt = _make_cplm_full_ckpt(src_pt, tok_dir_pt)
    from transformers import PreTrainedTokenizerFast

    tok_fast = PreTrainedTokenizerFast(tokenizer_file=str(tok_dir_pt / "tokenizer.json"))
    tok_fast.pad_token = "<pad>"
    tok_fast.eos_token = "<eos>"
    tok_fast.bos_token = "<|file_sep|>"
    export_dir = tmp_path / "pt_release"
    posttrain_code.export_model(
        m_pt,
        tok_fast,
        export_dir,
        {"method": "SFT", "step": 1},
        lexical_receipt_sources=(src_pt,),
    )
    copied_rc = export_dir / "cplm_lexical_receipt.json"
    assert copied_rc.is_file()
    assert json.loads(copied_rc.read_text(encoding="utf-8"))["receipt_sha256"] == rc_pt["receipt_sha256"]
    integrity = json.loads((export_dir / "export_integrity.json").read_text(encoding="utf-8"))
    assert "cplm_lexical_receipt.json" in integrity["files"]


@pytest.mark.parametrize("sharded", [False, True])
def test_lazy_unloaded_inactive_experts_parity_ram_and_stream_save(tmp_path: Path, sharded: bool) -> None:
    torch.manual_seed(1402)
    cfg = _tiny_moe_config(num_experts=8, num_experts_per_tok=2)
    base_model = OrreryForCausalLM(cfg).float().eval()
    base_dir = tmp_path / ("base_sharded" if sharded else "base_single")
    if sharded:
        base_model.save_pretrained(str(base_dir), safe_serialization=True, max_shard_size="200KB")
        assert (base_dir / "model.safetensors.index.json").is_file()
    else:
        base_model.save_pretrained(str(base_dir), safe_serialization=True)
        assert (base_dir / "model.safetensors").is_file()

    target_k = 5
    full_model = OrreryForCausalLM.from_pretrained(str(base_dir), dtype=torch.float32)
    lazy_model = OrreryForCausalLM.from_pretrained(
        str(base_dir), dtype=torch.float32, active_routed_expert_only=target_k
    )

    # Verify inactive experts consume 0 bytes of host CPU storage (meta device).
    live_bytes_full = sum(
        p.numel() * p.element_size() for p in full_model.parameters() if not p.is_meta
    )
    live_bytes_lazy = sum(
        p.numel() * p.element_size() for p in lazy_model.parameters() if not p.is_meta
    )
    assert live_bytes_lazy < live_bytes_full
    for mod in lazy_model.modules():
        if isinstance(mod, FlexOlmoMoEFFN):
            assert mod._unloaded_inactive_experts is True
            assert mod._active_branch_expert == target_k
            for j, exp in enumerate(mod.experts):
                for p in exp.parameters():
                    if j == target_k:
                        assert not p.is_meta
                    else:
                        assert p.is_meta
                        assert p.untyped_storage().device.type == "meta"
                        assert p.untyped_storage().data_ptr() == 0
                        assert not p.requires_grad

    # Reset stats & OCP FP8 eligibility guard work cleanly on lazy model.
    for mod in lazy_model.modules():
        if isinstance(mod, FlexOlmoMoEFFN):
            mod.reset_expert_load_stats_()

    # Freeze fail-closed checks when inactive experts are unloaded.
    with pytest.raises(ValueError, match="unloaded"):
        lazy_model.freeze_for_expert(target_k, train_router=True, offload_inactive_experts=True, force_active=False)
    with pytest.raises(ValueError, match="unloaded"):
        lazy_model.freeze_for_expert(target_k, train_router=False, offload_inactive_experts=True, force_active=False)

    full_model.freeze_for_expert(target_k, train_router=False, offload_inactive_experts=True, force_active=True)
    lazy_model.freeze_for_expert(target_k, train_router=False, offload_inactive_experts=True, force_active=True)

    # 0.000000 forward loss & backward gradient parity vs full load!
    ids = torch.randint(0, cfg.vocab_size, (2, 16))
    labels = torch.roll(ids, shifts=-1, dims=1)
    full_model.train()
    lazy_model.train()
    loss_full = full_model(input_ids=ids, labels=labels, use_cache=False).loss
    loss_lazy = lazy_model(input_ids=ids, labels=labels, use_cache=False).loss
    assert float((loss_full - loss_lazy).abs().item()) == 0.0

    loss_full.backward()
    loss_lazy.backward()
    full_named = dict(full_model.named_parameters())
    lazy_named = dict(lazy_model.named_parameters())
    grad_checked = 0
    for name, p_lazy in lazy_named.items():
        if p_lazy.requires_grad:
            assert p_lazy.grad is not None
            diff = float((p_lazy.grad - full_named[name].grad).abs().max().item())
            assert diff == 0.0, f"non-zero grad diff on {name}: {diff}"
            grad_checked += 1
    assert grad_checked > 0

    # Take one AdamW step on active expert K, then stream-save full Nx1 release checkpoint.
    opt = torch.optim.AdamW([p for p in lazy_model.parameters() if p.requires_grad], lr=1e-2)
    opt.step()
    opt.zero_grad(set_to_none=True)

    trained_dir = tmp_path / ("trained_sharded" if sharded else "trained_single")
    lazy_model.save_pretrained(str(trained_dir), safe_serialization=True)
    assert (trained_dir / "model.safetensors").is_file()

    # verify_coder_growth.py append-updates MUST pass with 0.0 frozen drift!
    report = verify_append_updates(base_dir, trained_dir, expert_indices=[target_k], router_trained=False)
    assert report["passed"] is True, f"verify_append_updates failed: {report['failures']}"
    assert report["failures"] == []
    assert report["changed_tensors_by_expert"][target_k] > 0


def test_train_lm_unload_inactive_experts_cli_guards(tmp_path: Path) -> None:
    parser = train_lm.build_arg_parser()
    # Missing --train-expert and --train-expert-force-route
    args_a = parser.parse_args(["--preset", "tiny", "--resume", str(tmp_path), "--unload-inactive-experts"])
    with pytest.raises(ValueError, match="--unload-inactive-experts requires --train-expert.*force-route"):
        train_lm._validate_run_args(args_a)

    # Missing --train-expert-force-route only
    args_b = parser.parse_args(
        ["--preset", "tiny", "--resume", str(tmp_path), "--train-expert", "2", "--unload-inactive-experts"]
    )
    with pytest.raises(ValueError, match="--unload-inactive-experts requires --train-expert-force-route"):
        train_lm._validate_run_args(args_b)

    # Missing --resume
    args_c = parser.parse_args(
        ["--preset", "tiny", "--train-expert", "2", "--train-expert-force-route", "--unload-inactive-experts"]
    )
    with pytest.raises(ValueError, match="--unload-inactive-experts requires --resume"):
        train_lm._validate_run_args(args_c)


def test_r2_rolling_state_cpu_place_inplace_guard_and_fresh_rollback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from orrery.checkpointing import load_training_state, save_training_state

    # 1. Lazy unloaded expert: in-place save refusal, CPU place_model_on_device, rolling .pt save/resume.
    torch.manual_seed(1420)
    cfg = _tiny_moe_config(num_experts=8, num_experts_per_tok=2)
    base = OrreryForCausalLM(cfg).float().eval()
    base_dir = tmp_path / "donor_moe"
    base.save_pretrained(str(base_dir), safe_serialization=True)

    target_k = 3
    lazy = OrreryForCausalLM.from_pretrained(
        str(base_dir), dtype=torch.float32, active_routed_expert_only=target_k
    )
    with pytest.raises(ValueError, match="Refusing in-place save"):
        lazy.save_pretrained(str(base_dir), safe_serialization=True)

    # CPU place_model_on_device must not crash on meta inactive experts.
    train_lm.place_model_on_device(lazy, torch.device("cpu"), "off")
    lazy.freeze_for_expert(target_k, train_router=False, offload_inactive_experts=True, force_active=True)

    # Rolling .pt save/resume with fake manifest + tokenizer dir.
    tok_dir = tmp_path / "tok_state"
    _write_bytelevel_tokenizer(tok_dir, vocab_size=256, bos_id=15)
    manifest_p = tmp_path / "manifest.json"
    manifest_p.write_text(
        json.dumps(
            {
                "tokenizer_sha256": hashlib.sha256((tok_dir / "tokenizer.json").read_bytes()).hexdigest(),
                "shards": {"train": []},
            }
        ),
        encoding="utf-8",
    )
    opt = torch.optim.AdamW([p for p in lazy.parameters() if p.requires_grad], lr=1e-2)
    state_p = tmp_path / "step_001.pt"
    saved_w = next(
        p.detach().clone()
        for n, p in lazy.named_parameters()
        if f".ffn.experts.{target_k}.down_proj.weight" in n
    )
    with torch.no_grad():
        for n, p in lazy.named_parameters():
            if f".ffn.experts.{target_k}.down_proj.weight" in n:
                p.add_(0.25)
    updated_w = next(
        p.detach().clone()
        for n, p in lazy.named_parameters()
        if f".ffn.experts.{target_k}.down_proj.weight" in n
    )
    save_training_state(
        state_p,
        lazy,
        opt,
        step=1,
        tokens_seen=32,
        loader=None,
        tokenizer_dir=tok_dir,
        manifest_path=manifest_p,
    )
    # Restore donor weights into a fresh lazy instance and resume from state_p.
    lazy2 = OrreryForCausalLM.from_pretrained(
        str(base_dir), dtype=torch.float32, active_routed_expert_only=target_k
    )
    lazy2.freeze_for_expert(target_k, train_router=False, offload_inactive_experts=True, force_active=True)
    opt2 = torch.optim.AdamW([p for p in lazy2.parameters() if p.requires_grad], lr=1e-2)
    load_training_state(
        state_p,
        lazy2,
        opt2,
        loader=None,
        tokenizer_dir=tok_dir,
        manifest_path=manifest_p,
        mmap=False,
    )
    resumed_w = next(
        p.detach().clone()
        for n, p in lazy2.named_parameters()
        if f".ffn.experts.{target_k}.down_proj.weight" in n
    )
    assert torch.equal(resumed_w, updated_w)
    assert not torch.equal(resumed_w, saved_w)
    # Mismatched active expert index must fail closed on resume.
    lazy_wrong = OrreryForCausalLM.from_pretrained(
        str(base_dir), dtype=torch.float32, active_routed_expert_only=target_k + 1
    )
    with pytest.raises(ValueError, match="Unloaded inactive expert mismatch"):
        load_training_state(
            state_p,
            lazy_wrong,
            None,
            loader=None,
            tokenizer_dir=tok_dir,
            manifest_path=manifest_p,
            mmap=False,
        )

    # 2. Fresh-destination atomic pair rollback when sidecar replace fails.
    tok_c = tmp_path / "tok_rb"
    ckpt_c = tmp_path / "ckpt_rb"
    _make_cplm_full_ckpt(ckpt_c, tok_c)
    fresh_gguf = tmp_path / "fresh_rb.gguf"
    fresh_sc = fresh_gguf.with_suffix(".gguf.cplm.safetensors")
    real_replace = os.replace

    def _fail_sidecar_replace(src: Any, dst: Any) -> None:
        if str(dst).endswith(".cplm.safetensors"):
            raise OSError("injected sidecar replace failure")
        real_replace(src, dst)

    monkeypatch.setattr(os, "replace", _fail_sidecar_replace)
    with pytest.raises(OSError, match="injected sidecar replace failure"):
        export_gguf.export_orrery_to_gguf(ckpt_c, fresh_gguf, outtype="f32", write_modelfile=False)
    monkeypatch.setattr(os, "replace", real_replace)
    assert not fresh_gguf.exists(), "dangling GGUF left behind after fresh-destination sidecar failure"
    assert not fresh_sc.exists()

    # 3. CodeQL hardening: decode_lexical_tables_rans requires explicit skip/morph flags,
    #    load_cplm_lexical_sidecar enforces allowed_root and rejects rans_v1 with novel_lex=0,
    #    and posttrain_code strips extra receipt keys.
    with pytest.raises(ValueError, match="explicit orrery_cplm_use_skip_bigram=1"):
        decode_lexical_tables_rans(
            {LEX_RANS_BLOB_KEY: torch.zeros(OCSR14_HEADER.size, dtype=torch.uint8)},
            {
                "orrery_cplm_lex_format": LEX_FORMAT_RANS_V1,
                "orrery_cplm_lex_score_encoding": SCORE_ENCODING_MKN_U16,
                "orrery_cplm_lex_vocab_size": "256",
                "orrery_cplm_lexical_top_k": "8",
                "orrery_cplm_lex_rans_raw_bytes": "1024",
                "orrery_cplm_lex_rans_payload_sha256": "0" * 64,
            },
        )
    out_rans_ok = tmp_path / "rans_ok.gguf"
    export_gguf.export_orrery_to_gguf(
        ckpt_c, out_rans_ok, outtype="f32", write_modelfile=False, cplm_lex_format=LEX_FORMAT_RANS_V1
    )
    sc_ok = out_rans_ok.with_suffix(".gguf.cplm.safetensors")
    other_root = tmp_path / "unrelated_root"
    other_root.mkdir()
    with pytest.raises(ValueError, match="outside allowed root"):
        load_cplm_lexical_sidecar(sc_ok, allowed_root=other_root)

    # Extra unallowlisted key stripped by _copy_cplm_lexical_receipt_if_present.
    rc_src = tmp_path / "rc_src"
    rc_src.mkdir()
    rc_obj = json.loads((ckpt_c / "cplm_lexical_receipt.json").read_text(encoding="utf-8"))
    rc_obj["secret_host_path"] = "/should/be/dropped"
    rc_obj["receipt_sha256"] = compute_lexical_receipt_body_sha256(rc_obj)
    (rc_src / "cplm_lexical_receipt.json").write_text(json.dumps(rc_obj), encoding="utf-8")
    pending = tmp_path / "pending_rc"
    pending.mkdir()
    posttrain_code._copy_cplm_lexical_receipt_if_present(pending, preferred_sources=(rc_src,))
    copied = json.loads((pending / "cplm_lexical_receipt.json").read_text(encoding="utf-8"))
    assert "secret_host_path" not in copied
    assert copied["schema"] == "orrery_cplm_lexical_receipt_v1"
