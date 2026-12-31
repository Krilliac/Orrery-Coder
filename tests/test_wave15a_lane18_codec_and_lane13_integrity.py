"""Wave-15A regression tests: lane18 batched pure-NumPy OCSR14 codec and Daybreak lane13 Ranks 1-13."""

from __future__ import annotations

import hashlib
import json
import os
import struct
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import torch
from safetensors.torch import save_file as st_save_file

from orrery import cplm_lexical as lex
from orrery import export_gguf, posttrain_code, posttrain_preferences, train_lm
from orrery.configuration_orrery import OrreryConfig
from orrery.modeling_orrery import OrreryForCausalLM, _save_pretrained_with_unloaded_experts


def _tiny_moe_config(*, num_experts: int = 4, num_experts_per_tok: int = 2) -> OrreryConfig:
    return OrreryConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=64,
        num_experts=num_experts,
        num_experts_per_tok=num_experts_per_tok,
        moe_intermediate_size=32,
        tie_word_embeddings=True,
    )


def _synthetic_ocsr14_arrays(vocab_size: int = 32, sep_id: int = 15) -> dict[str, np.ndarray]:
    """Build valid canonical OCSR14 arrays with non-trivial uni/bi/skip/stem rows."""
    v = vocab_size
    arrays: dict[str, np.ndarray] = {}
    # Bi: 3 rows across prev=0 (cur=1,2), prev=1 (cur=0)
    arrays["lex.bi.prev_offsets"] = np.array([0, 2] + [3] * (v - 1), dtype="<u4")
    arrays["lex.bi.cur_keys"] = np.array([1, 2, 0], dtype="<u2")
    arrays["lex.bi.indptr"] = np.array([0, 3, 5, 7], dtype="<u4")
    arrays["lex.bi.ids"] = np.array([2, 3, 4, 1, 5, 6, 7], dtype="<u2")
    arrays["lex.bi.log2_weights"] = np.array([120, 90, 50, 110, 60, 80, 40], dtype="<u2")

    # Skip: 2 rows (prev=0 cur=1, prev=2 cur=3)
    arrays["lex.skip.prev_offsets"] = np.array([0, 1, 1] + [2] * (v - 2), dtype="<u4")
    arrays["lex.skip.cur_keys"] = np.array([1, 3], dtype="<u2")
    arrays["lex.skip.indptr"] = np.array([0, 2, 4], dtype="<u4")
    arrays["lex.skip.ids"] = np.array([2, 4, 5, 6], dtype="<u2")
    arrays["lex.skip.log2_weights"] = np.array([100, 70, 95, 45], dtype="<u2")

    # Uni: 3 rows (keys=0,1,2), strictly descending weights in uint16 modular sense
    arrays["lex.uni.keys"] = np.array([0, 1, 2], dtype="<u2")
    arrays["lex.uni.indptr"] = np.array([0, 2, 4, 5], dtype="<u4")
    arrays["lex.uni.ids"] = np.array([2, 3, 4, 5, 6], dtype="<u2")
    arrays["lex.uni.log2_weights"] = np.array([65500, 65400, 65300, 65200, 65100], dtype="<u2")

    # Stem LUT: 2 stems with members [1,2] and [4,5,6] (sep_id=15 excluded)
    assert sep_id >= 7
    stem_of_tok = np.full(v, -1, dtype="<i2")
    stem_of_tok[[1, 2]] = 0
    stem_of_tok[[4, 5, 6]] = 1
    arrays["stem.indptr"] = np.array([0, 2, 5], dtype="<u2")
    arrays["stem.members_of_stem"] = np.array([1, 2, 4, 5, 6], dtype="<u2")
    arrays["stem.stem_of_tok"] = stem_of_tok
    return arrays


def _tiny_safetensors_bytes(tensors: dict[str, bytes]) -> tuple[bytes, int]:
    header: dict[str, object] = {"__metadata__": {"format": "pt"}}
    cursor = 0
    for key, payload in tensors.items():
        header[key] = {"dtype": "F32", "shape": [len(payload) // 4], "data_offsets": [cursor, cursor + len(payload)]}
        cursor += len(payload)
    hdr = json.dumps(header, separators=(",", ":")).encode("utf-8")
    pad = (-len(hdr)) % 8
    if pad:
        hdr += b" " * pad
    return struct.pack("<Q", len(hdr)) + hdr + b"".join(tensors.values()), 8 + len(hdr)


def _make_fake_tok(vocab_size: int = 64):
    from orrery import formats

    def save_pretrained(out):
        root = Path(out)
        added = [
            {
                "id": i,
                "content": name,
                "single_word": False,
                "lstrip": False,
                "rstrip": False,
                "normalized": False,
                "special": True,
            }
            for i, name in enumerate(formats.SPECIAL_TOKENS)
        ]
        tokenizer_json = {
            "version": "1.0",
            "truncation": None,
            "padding": None,
            "added_tokens": added,
            "normalizer": None,
            "pre_tokenizer": None,
            "post_processor": None,
            "decoder": None,
            "model": {
                "type": "BPE",
                "dropout": None,
                "unk_token": formats.UNK,
                "continuing_subword_prefix": None,
                "end_of_word_suffix": None,
                "fuse_unk": False,
                "byte_fallback": False,
                "vocab": {name: i for i, name in enumerate(formats.SPECIAL_TOKENS)},
                "merges": [],
            },
        }
        (root / "tokenizer.json").write_text(json.dumps(tokenizer_json), encoding="utf-8")
        (root / "tokenizer_config.json").write_text(
            json.dumps(
                {
                    "tokenizer_class": "PreTrainedTokenizerFast",
                    "bos_token": formats.BOS,
                    "eos_token": formats.EOS,
                    "pad_token": formats.PAD,
                    "unk_token": formats.UNK,
                    "chat_template": formats.CHAT_TEMPLATE_JINJA,
                    "add_bos_token": False,
                }
            ),
            encoding="utf-8",
        )

    return SimpleNamespace(
        backend_tokenizer=SimpleNamespace(to_str=lambda: json.dumps({"vocab_size": vocab_size})),
        chat_template=formats.CHAT_TEMPLATE_JINJA,
        save_pretrained=save_pretrained,
    )


def _make_minimal_export_model(vocab_size: int = 64):
    cfg = OrreryConfig(
        vocab_size=vocab_size,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        max_position_embeddings=32,
        tie_word_embeddings=True,
    )
    torch.manual_seed(1501)
    return OrreryForCausalLM(cfg).float().eval()


# ---------------------------------------------------------------------------
# Wave-15C Lane 18: Batched pure-NumPy OCSR14 rANS codec
# ---------------------------------------------------------------------------


def test_lane18_ocsr14_roundtrip_boundaries_zero_mmap() -> None:
    arrays = _synthetic_ocsr14_arrays(vocab_size=32, sep_id=15)
    mmap_hits = 0
    import mmap as _mmap

    orig_mmap = _mmap.mmap

    def _forbid(*args, **kwargs):
        nonlocal mmap_hits
        mmap_hits += 1
        raise AssertionError("mmap forbidden in OCSR14 codec")

    with patch.object(_mmap, "mmap", _forbid):
        blob = lex.encode_ocsr14_rans(arrays, vocab_size=32, sep_token_id=15)
        decoded, info = lex.decode_ocsr14_rans(
            blob,
            expected_sha256=hashlib.sha256(blob).digest(),
            expected_payload_sha256=bytes.fromhex(info_raw := hashlib.sha256(lex.ocsr14_raw_bytes(arrays, vocab_size=32)).hexdigest()),
            expected_tokenizer_sha256=lex.OCSR14_DEFAULT_TOKEN_SHA256,
            vocab_size=32,
            sep_token_id=15,
        )
        assert info["payload_sha256"] == info_raw
        assert set(decoded) == set(arrays)
        for k, orig in arrays.items():
            assert decoded[k].dtype == orig.dtype
            assert decoded[k].tobytes() == orig.tobytes()

        # Re-encode yields byte-identical wire blob.
        assert lex.encode_ocsr14_rans(decoded, vocab_size=32, sep_token_id=15) == blob

        # All 4 frame modes x boundary lengths including 0, 1, 63, 64, 65, 255, 256, 257.
        rng = np.random.default_rng(18)
        for how in ("direct", "mapped", "high", "row"):
            for count in (0, 1, 63, 64, 65, 255, 256, 257):
                hi = 32 if how == "row" else 1024
                sample = rng.integers(0, hi, size=count, dtype="<u2")
                if how == "row":
                    sample = sample.astype("u1")
                enc = lex._ocsr14_ans_encode_frame(sample, how)
                dec, end = lex._ocsr14_ans_decode_frame(memoryview(enc), 0, count, how)
                assert end == len(enc)
                assert np.array_equal(dec, sample.astype("<u2"))

    assert mmap_hits == 0
    assert _mmap.mmap is orig_mmap


def test_lane18_ocsr14_rejects_malformed_wire_and_pins() -> None:
    arrays = _synthetic_ocsr14_arrays(vocab_size=32, sep_id=15)
    blob = lex.encode_ocsr14_rans(arrays, vocab_size=32, sep_token_id=15)
    for bad in (
        b"",
        blob[:-1],
        blob + b"\x00",
        b"BADMAGIC" + blob[8:],
        blob[:8] + struct.pack("<I", 4) + blob[12:],
        blob[:108] + struct.pack("<I", 1) + blob[112:],  # odd word bytes
        blob[:108] + struct.pack("<I", 0xFFFFFFFE) + blob[112:],  # huge word bytes
        blob[:108 + 1032] + struct.pack("<I", 65535) + blob[108 + 1036:],  # state < L
        blob[:-1] + bytes([blob[-1] ^ 1]),  # stem tail tamper
    ):
        with pytest.raises(ValueError):
            lex.decode_ocsr14_rans(bad, vocab_size=32, sep_token_id=15)
    with pytest.raises(ValueError):
        lex.decode_ocsr14_rans(blob, vocab_size=32, sep_token_id=15, expected_sha256=bytes(32))
    with pytest.raises(ValueError):
        lex.decode_ocsr14_rans(blob, vocab_size=32, sep_token_id=15, expected_payload_sha256=bytes(32))
    with pytest.raises(ValueError):
        lex.decode_ocsr14_rans(blob, vocab_size=32, sep_token_id=15, expected_tokenizer_sha256=bytes(32))


# ---------------------------------------------------------------------------
# Daybreak Lane 13 Ranks 1..13
# ---------------------------------------------------------------------------


def test_lane13_rank1_gguf_keep_unquantized_rollback(tmp_path: Path) -> None:
    """Late failure publishing retained base GGUF restores old GGUF, sidecar, and base."""
    import ast

    src = Path(export_gguf.__file__).read_text(encoding="utf-8")
    tree = ast.parse(src)
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "export_orrery_to_gguf")
    publish_try = next(
        n
        for n in ast.walk(fn)
        if isinstance(n, ast.Try)
        and "published_gguf = True" in (ast.get_source_segment(src, n) or "")
        and not any(isinstance(sub, ast.Return) for sub in ast.walk(n))
    )
    out_path = tmp_path / "model.gguf"
    sidecar = tmp_path / "model.cplm.safetensors"
    base_gguf = tmp_path / "model.f16.tmp.gguf"
    tmp_base = tmp_path / "model.f16.tmp.gguf.n.tmp"
    tmp_quant = tmp_path / "model.gguf.n.qtmp"
    tmp_sidecar = tmp_path / "model.cplm.safetensors.n.tmp"

    out_path.write_bytes(b"OLD_GGUF")
    sidecar.write_bytes(b"OLD_SIDE")
    base_gguf.write_bytes(b"OLD_BASE")

    class _Writer:
        def write_to_path(self, path: Path) -> int:
            path.write_bytes(b"NEW_BASE")
            return 8

    class _Subproc:
        def run(self, *args, **kwargs):
            tmp_quant.write_bytes(b"NEW_QUANT")
            return SimpleNamespace(returncode=0)

    class _OSProxy:
        def __getattr__(self, name: str):
            return getattr(os, name)

        def replace(self, src_p, dst_p):
            if Path(src_p) == tmp_base and Path(dst_p) == base_gguf:
                raise OSError("injected retained-base publish failure")
            return os.replace(src_p, dst_p)

    ns = {
        "writer": _Writer(),
        "subprocess": _Subproc(),
        "os": _OSProxy(),
        "Path": Path,
        "out_path": out_path,
        "cplm_sidecar_path": sidecar,
        "base_gguf": base_gguf,
        "tmp_base_gguf": tmp_base,
        "tmp_quant_out": tmp_quant,
        "tmp_sidecar": tmp_sidecar,
        "find_llama_quantize": lambda _: Path("fake-llama-quantize"),
        "moe_quantize_tensor_types": lambda *a, **k: [],
        "protect_value_residual": False,
        "num_experts": 0,
        "layers": [],
        "imatrix": None,
        "quantize": "Q4_0",
        "quantize_bin": None,
        "keep_unquantized": True,
        "cplm_raw_bytes": b"NEW_SIDE",
        "tmp_flags": os.O_CREAT | os.O_EXCL | os.O_WRONLY,
        "created_tmps": [],
        "backup_gguf": None,
        "backup_sidecar": None,
        "backup_base_gguf": None,
        "published_gguf": False,
        "published_sidecar": False,
        "published_base_gguf": False,
        "committed_all": False,
        "_assert_no_symlink_or_reparse_chain": lambda *a, **k: None,
        "nonce": "n",
        "vocab_size": 32,
        "lex_top_k_cfg": 4,
    }
    import orrery.cplm_lexical as _cplm_lex_mod

    orig_load_sc = _cplm_lex_mod.load_cplm_lexical_sidecar
    _cplm_lex_mod.load_cplm_lexical_sidecar = lambda *a, **k: ({}, {}, {})
    try:
        code = compile(ast.Module(body=[publish_try], type_ignores=[]), "export_gguf.py", "exec")
        with pytest.raises(OSError, match="injected retained-base publish failure"):
            exec(code, ns)

        assert out_path.read_bytes() == b"OLD_GGUF"
        assert sidecar.read_bytes() == b"OLD_SIDE"
        assert base_gguf.read_bytes() == b"OLD_BASE"
        assert not any(p.exists() for p in (tmp_base, tmp_quant, tmp_sidecar))

        # Post-commit backup unlink OSError must NOT roll back or delete committed out_path.
        orig_unlink = Path.unlink

        def _fail_sidecar_bak_unlink(self: Path, *args, **kwargs):
            if self.name.startswith(sidecar.name) and self.name.endswith(".bak"):
                raise OSError("injected backup unlink failure")
            return orig_unlink(self, *args, **kwargs)

        ns2 = dict(ns)
        ns2.update(
            os=os,
            created_tmps=[],
            backup_gguf=None,
            backup_sidecar=None,
            backup_base_gguf=None,
            published_gguf=False,
            published_sidecar=False,
            published_base_gguf=False,
            committed_all=False,
            nonce="n2",
        )
        with patch.object(Path, "unlink", _fail_sidecar_bak_unlink):
            exec(code, ns2)
    finally:
        _cplm_lex_mod.load_cplm_lexical_sidecar = orig_load_sc
    assert out_path.read_bytes() == b"NEW_QUANT"
    assert sidecar.read_bytes() == b"NEW_SIDE"
    assert base_gguf.read_bytes() == b"NEW_BASE"


def test_lane13_rank2_and_rank3_atomic_shard_commit_and_donor_sha256(tmp_path: Path) -> None:
    src_dir = tmp_path / "donor"
    out_dir = tmp_path / "out"
    src_dir.mkdir()
    out_dir.mkdir()

    a_bytes = struct.pack("<f", 3.0)
    b_bytes = struct.pack("<f", 4.0)
    donor_raw, donor_start = _tiny_safetensors_bytes({"a": a_bytes, "b": b_bytes})
    donor_path = src_dir / "donor.safetensors"
    donor_path.write_bytes(donor_raw)

    old1, _ = _tiny_safetensors_bytes({"a": struct.pack("<f", 1.0)})
    old2, _ = _tiny_safetensors_bytes({"b": struct.pack("<f", 2.0)})
    f1 = out_dir / "model-00001-of-00002.safetensors"
    f2 = out_dir / "model-00002-of-00002.safetensors"
    idx = out_dir / "model.safetensors.index.json"
    f1.write_bytes(old1)
    f2.write_bytes(old2)
    old_idx = json.dumps({"weight_map": {"a": f1.name, "b": f2.name}}).encode("utf-8")
    idx.write_bytes(old_idx)

    class _Meta:
        is_meta = True
        shape = (1,)
        shape = (1,)

    class _Model:
        def __init__(self, manifest):
            self._unloaded_inactive_experts_source_dir = str(src_dir)
            self._unloaded_inactive_experts_manifest = manifest
            self.config = SimpleNamespace(tie_word_embeddings=False, save_pretrained=lambda _: None)
            self.generation_config = None
            self._state = {k: _Meta() for k in manifest}

        def state_dict(self):
            return self._state

        def modules(self):
            return []

    manifest = {
        "a": {
            "shard": "donor.safetensors",
            "source_key": "a",
            "dtype": "F32",
            "shape": [1],
            "data_start": donor_start,
            "data_offsets": [0, 4],
            "sha256": hashlib.sha256(a_bytes).hexdigest(),
        },
        "b": {
            "shard": "donor.safetensors",
            "source_key": "b",
            "dtype": "F32",
            "shape": [1],
            "data_start": donor_start,
            "data_offsets": [4, 8],
            "sha256": hashlib.sha256(b_bytes).hexdigest(),
        },
    }

    # Rank 2a: truncated donor on shard 2 leaves old generation completely intact.
    donor_path.write_bytes(donor_raw[:-4])
    with pytest.raises(ValueError, match="Unexpected EOF streaming unloaded expert"):
        _save_pretrained_with_unloaded_experts(_Model(manifest), out_dir, max_shard_size=4)
    assert f1.read_bytes() == old1
    assert f2.read_bytes() == old2
    assert idx.read_bytes() == old_idx

    # Rank 2b: mid-commit os.replace failure on shard 2 rolls back shard 1 and index.
    donor_path.write_bytes(donor_raw)
    real_replace = os.replace
    replaced = 0

    def _fail_second(s, d):
        nonlocal replaced
        if Path(d) == f2:
            raise OSError("injected shard2 commit failure")
        replaced += 1
        return real_replace(s, d)

    with patch("os.replace", side_effect=_fail_second):
        with pytest.raises(OSError, match="injected shard2 commit failure"):
            _save_pretrained_with_unloaded_experts(_Model(manifest), out_dir, max_shard_size=4)
    assert f1.read_bytes() == old1
    assert f2.read_bytes() == old2
    assert idx.read_bytes() == old_idx

    # Rank 3a: same-size donor mutation fails closed on SHA-256 mismatch.
    donor_path.write_bytes(donor_raw[:-8] + struct.pack("<f", 9.0) + b_bytes)
    with pytest.raises(ValueError, match="Donor slice SHA-256 mismatch"):
        _save_pretrained_with_unloaded_experts(_Model(manifest), out_dir, max_shard_size=4)
    assert f1.read_bytes() == old1

    # Rank 3b: missing sha256 digest in manifest fails closed.
    donor_path.write_bytes(donor_raw)
    bad_manifest = {"a": {k: v for k, v in manifest["a"].items() if k != "sha256"}}
    with pytest.raises(ValueError, match="Missing or invalid donor slice sha256"):
        _save_pretrained_with_unloaded_experts(_Model(bad_manifest), out_dir, max_shard_size=4)


def test_lane13_rank3_lazy_load_records_sha256_and_detects_donor_tamper(tmp_path: Path) -> None:
    cfg = _tiny_moe_config(num_experts=4, num_experts_per_tok=2)
    base = OrreryForCausalLM(cfg).float().eval()
    src_dir = tmp_path / "base_moe"
    base.save_pretrained(str(src_dir), safe_serialization=True)
    lazy = OrreryForCausalLM.from_pretrained(str(src_dir), dtype=torch.float32, active_routed_expert_only=0)
    assert lazy._unloaded_inactive_experts_manifest
    first_key, ent = next(iter(lazy._unloaded_inactive_experts_manifest.items()))
    assert isinstance(ent.get("sha256"), str) and len(ent["sha256"]) == 64

    # Flip one bit in the inactive donor slice on disk.
    shard_file = src_dir / ent["shard"]
    raw = bytearray(shard_file.read_bytes())
    flip_at = int(ent["data_start"]) + int(ent["data_offsets"][0])
    raw[flip_at] ^= 0x01
    shard_file.write_bytes(bytes(raw))

    out_dir = tmp_path / "saved_after_tamper"
    with pytest.raises(ValueError, match=f"Donor slice SHA-256 mismatch.*{first_key}"):
        _save_pretrained_with_unloaded_experts(lazy, out_dir)


def test_lane13_rank4_selective_resume_blocks_shard_escape(tmp_path: Path) -> None:
    cfg = _tiny_moe_config(num_experts=2, num_experts_per_tok=1)
    resume_dir = tmp_path / "resume"
    resume_dir.mkdir()
    cfg.save_pretrained(str(resume_dir))
    outside = tmp_path / "outside.safetensors"
    outside.write_bytes(b"outside")

    for bad_name in ("../outside.safetensors", "sub/shard.safetensors", "sub\\shard.safetensors", "C:evil.safetensors", 123):
        (resume_dir / "model.safetensors.index.json").write_text(
            json.dumps({"weight_map": {"model.embed_tokens.weight": bad_name}}),
            encoding="utf-8",
        )
        with patch("safetensors.safe_open", side_effect=AssertionError("safe_open must not be reached")):
            with pytest.raises(ValueError):
                train_lm._load_moe_branch_preserve_inactive_dtype(resume_dir, active_expert_idx=0)


def test_lane13_rank5_rank11_rank12_lazy_loader_case_and_metadata_validation(tmp_path: Path) -> None:
    cfg = _tiny_moe_config(num_experts=2, num_experts_per_tok=1)
    base = OrreryForCausalLM(cfg).float().eval()
    ckpt_dir = tmp_path / "mixed_case_ckpt"
    base.save_pretrained(str(ckpt_dir), safe_serialization=True)
    # Create an indexed checkpoint using mixed-case shard spelling.
    orig_st = ckpt_dir / "model.safetensors"
    mixed_name = "Model-00001-Of-00001.safetensors"
    raw_st = orig_st.read_bytes()
    orig_st.unlink()
    (ckpt_dir / mixed_name).write_bytes(raw_st)
    hlen = struct.unpack("<Q", raw_st[:8])[0]
    hdr = json.loads(raw_st[8 : 8 + hlen].decode("utf-8"))
    wm = {k: mixed_name for k in hdr if k != "__metadata__"}
    idx_path = ckpt_dir / "model.safetensors.index.json"
    idx_path.write_text(json.dumps({"weight_map": wm}), encoding="utf-8")

    # Rank 5: loads cleanly on Windows & POSIX, preserving original weight_map spelling.
    loaded = OrreryForCausalLM.from_pretrained(str(ckpt_dir), dtype=torch.float32, active_routed_expert_only=0)
    assert loaded._unloaded_inactive_experts_manifest
    assert all(ent["shard"] == mixed_name for ent in loaded._unloaded_inactive_experts_manifest.values())

    # Rank 11: mixed string/int and unhashable list in weight_map raise ValueError (not TypeError).
    for bad_wm in ({"a": mixed_name, "b": 1}, {"a": [mixed_name]}):
        idx_path.write_text(json.dumps({"weight_map": bad_wm}), encoding="utf-8")
        with pytest.raises(ValueError):
            OrreryForCausalLM.from_pretrained(str(ckpt_dir), dtype=torch.float32, active_routed_expert_only=0)

    # Rank 12: malformed data_offsets / shape raise ValueError (not IndexError / TypeError).
    idx_path.unlink()
    for bad_entry in (
        {"dtype": "F32", "shape": [1], "data_offsets": []},
        {"dtype": "F32", "shape": [1], "data_offsets": [0, 4, 8]},
        {"dtype": "F32", "shape": [1], "data_offsets": [True, 4]},
        {"dtype": "F32", "shape": "not-a-list", "data_offsets": [0, 4]},
    ):
        bad_hdr = json.dumps({"model.embed_tokens.weight": bad_entry}, separators=(",", ":")).encode("utf-8")
        bad_hdr += b" " * ((-len(bad_hdr)) % 8)
        (ckpt_dir / "model.safetensors").write_bytes(struct.pack("<Q", len(bad_hdr)) + bad_hdr + b"\x00" * 4)
        with pytest.raises(ValueError):
            OrreryForCausalLM.from_pretrained(str(ckpt_dir), dtype=torch.float32, active_routed_expert_only=0)


def test_lane13_rank6_rans_cap_before_tobytes_and_sidecar_preflight(tmp_path: Path) -> None:
    class _LargeBlob:
        ndim = 1
        dtype = torch.uint8
        shape = (lex.OCSR14_LIMIT + 1024,)

        def detach(self):
            raise AssertionError("detach/tobytes must not be reached before size cap")

    meta = {
        "orrery_cplm_lex_format": lex.LEX_FORMAT_RANS_V1,
        "orrery_cplm_lex_score_encoding": lex.SCORE_ENCODING_MKN_U16,
        "orrery_cplm_use_skip_bigram": "1",
        "orrery_cplm_use_mkn_backoff": "1",
        "orrery_cplm_use_subword_morphology": "1",
        "orrery_cplm_lex_vocab_size": "32",
        "orrery_cplm_lexical_top_k": "8",
        "orrery_cplm_lex_rans_raw_bytes": "128",
        "orrery_cplm_lex_rans_payload_sha256": "0" * 64,
    }
    with pytest.raises(ValueError, match="wire size out of bounds"):
        lex.decode_lexical_tables_rans({lex.LEX_RANS_BLOB_KEY: _LargeBlob()}, meta)

    # Outer sidecar header preflight rejects oversized rans_v1 blob span before payload read.
    sc_path = tmp_path / "oversized.cplm.safetensors"
    hdr_obj = {
        "__metadata__": {"orrery_cplm_lex_format": lex.LEX_FORMAT_RANS_V1},
        lex.LEX_RANS_BLOB_KEY: {
            "dtype": "U8",
            "shape": [lex.OCSR14_LIMIT + 16],
            "data_offsets": [0, lex.OCSR14_LIMIT + 16],
        },
    }
    hdr_b = json.dumps(hdr_obj, separators=(",", ":")).encode("utf-8")
    sc_path.write_bytes(struct.pack("<Q", len(hdr_b)) + hdr_b + b"\x00" * (lex.OCSR14_LIMIT + 16))
    with pytest.raises(ValueError, match="byte size.*out of bounds"):
        lex.load_cplm_lexical_sidecar(sc_path)


def test_lane13_rank7_ocsr14_rejects_duplicate_candidate_ids() -> None:
    for group in ("bi", "skip", "uni"):
        arrays = _synthetic_ocsr14_arrays(vocab_size=32, sep_id=15)
        ids = arrays[f"lex.{group}.ids"].copy()
        ids[1] = ids[0]
        arrays[f"lex.{group}.ids"] = ids
        with pytest.raises(ValueError, match=f"OCSR14 {group} duplicate candidate token ID"):
            lex.ocsr14_validate_arrays(arrays, vocab_size=32, sep_token_id=15)


def test_lane13_rank8_receipt_sanitization_recomputes_digest(tmp_path: Path) -> None:
    src_dir = tmp_path / "src"
    out_dir = tmp_path / "out"
    src_dir.mkdir()
    out_dir.mkdir()
    receipt = {
        "schema": "orrery_cplm_lexical_receipt_v1",
        "disjointness": {"overlap_detected": False},
        "total_tokens_read": 100,
        "extra_unlisted_field": "should-be-dropped",
    }
    receipt["receipt_sha256"] = lex.compute_lexical_receipt_body_sha256(receipt)
    (src_dir / "cplm_lexical_receipt.json").write_text(json.dumps(receipt), encoding="utf-8")

    posttrain_code._copy_cplm_lexical_receipt_if_present(out_dir, preferred_sources=(src_dir,))
    copied = json.loads((out_dir / "cplm_lexical_receipt.json").read_text(encoding="utf-8"))
    assert "extra_unlisted_field" not in copied
    assert copied["receipt_sha256"] == lex.compute_lexical_receipt_body_sha256(copied)


def test_lane13_rank9_and_rank13_export_receipt_validation_and_tamper(tmp_path: Path) -> None:
    model = _make_minimal_export_model(vocab_size=64)
    tok = _make_fake_tok(vocab_size=64)
    export_dir = tmp_path / "export"
    posttrain_code.export_model(model, tok, export_dir, {"method": "SFT", "step": 1})
    # Untampered re-call adopts cleanly.
    posttrain_code.export_model(model, tok, export_dir, {"method": "SFT", "step": 1})

    rc_path = export_dir / "export_integrity.json"
    orig_rc = json.loads(rc_path.read_text(encoding="utf-8"))

    # Rank 13: malformed files types raise ValueError (not AttributeError).
    for bad_rc in (
        {"identity": orig_rc["identity"], "files": []},
        {"identity": orig_rc["identity"], "files": {"model.safetensors": "not-a-sha256"}},
        {"identity": orig_rc["identity"], "files": {"../escape": "0" * 64}},
        ["not-a-dict"],
    ):
        rc_path.write_text(json.dumps(bad_rc), encoding="utf-8")
        with pytest.raises(ValueError):
            posttrain_code.export_model(model, tok, export_dir, {"method": "SFT", "step": 1})

    # Rank 9: modifying BOTH model.safetensors AND matching editable receipt digest fails closed.
    st_path = export_dir / "model.safetensors"
    raw = bytearray(st_path.read_bytes())
    hlen = struct.unpack("<Q", raw[:8])[0]
    raw[8 + hlen] ^= 0xFF
    st_path.write_bytes(bytes(raw))
    tampered_rc = dict(orig_rc)
    tampered_files = dict(orig_rc["files"])
    tampered_files["model.safetensors"] = hashlib.sha256(bytes(raw)).hexdigest()
    tampered_rc["files"] = tampered_files
    rc_path.write_text(json.dumps(tampered_rc), encoding="utf-8")
    with pytest.raises(ValueError, match="does not match live model"):
        posttrain_code.export_model(model, tok, export_dir, {"method": "SFT", "step": 1})


def test_lane13_rank10_preferences_unusable_pair_does_not_consume_slot(tmp_path: Path) -> None:
    pref_path = tmp_path / "prefs.jsonl"
    rows = [
        {"prompt": "same", "chosen": "LONG", "rejected": "R"},
        {"prompt": "same", "chosen": "C", "rejected": "R"},
    ]
    pref_path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")

    def _fake_encode(_tok, _prompt, answer, _max_len, **_kw):
        if answer == "LONG":
            return None
        return {"input_ids": [1, 2], "target_tokens": 1}

    with (
        patch.object(posttrain_preferences, "_forbidden_markers", return_value=[]),
        patch.object(posttrain_preferences, "encode_pair", side_effect=_fake_encode),
    ):
        kept, _keys, _sha, counts = posttrain_preferences.read_preferences(
            pref_path, None, max_length=100, limit=10, max_pairs_per_prompt=1
        )
    assert len(kept) == 1
    assert counts["used"] == 1
    assert counts["too_long"] == 1
    assert counts["duplicate"] == 0


def test_r2_modeling_3_to_2_shard_cleanup_and_config_rollback(tmp_path: Path) -> None:
    src_dir = tmp_path / "donor"
    out_dir = tmp_path / "out"
    src_dir.mkdir()
    out_dir.mkdir()

    a_b, b_b = struct.pack("<f", 3.0), struct.pack("<f", 4.0)
    donor_raw, donor_start = _tiny_safetensors_bytes({"a": a_b, "b": b_b})
    (src_dir / "donor.safetensors").write_bytes(donor_raw)

    # Pre-existing 3-shard checkpoint + config.json
    s1, _ = _tiny_safetensors_bytes({"a": struct.pack("<f", 1.0)})
    s2, _ = _tiny_safetensors_bytes({"b": struct.pack("<f", 2.0)})
    s3, _ = _tiny_safetensors_bytes({"c": struct.pack("<f", 5.0)})
    f1 = out_dir / "model-00001-of-00003.safetensors"
    f2 = out_dir / "model-00002-of-00003.safetensors"
    f3 = out_dir / "model-00003-of-00003.safetensors"
    idx = out_dir / "model.safetensors.index.json"
    cfg_p = out_dir / "config.json"
    f1.write_bytes(s1)
    f2.write_bytes(s2)
    f3.write_bytes(s3)
    old_idx = json.dumps({"weight_map": {"a": f1.name, "b": f2.name, "c": f3.name}}).encode("utf-8")
    idx.write_bytes(old_idx)
    cfg_p.write_text('{"old": true}', encoding="utf-8")

    class _Meta:
        is_meta = True
        shape = (1,)
        shape = (1,)

    def _make_model(fail_cfg: bool):
        def _save_cfg(d: Path) -> None:
            (Path(d) / "config.json").write_text('{"new": true}', encoding="utf-8")
            if fail_cfg:
                raise OSError("injected config save failure")

        manifest = {
            "a": {"shard": "donor.safetensors", "source_key": "a", "dtype": "F32", "shape": [1], "data_start": donor_start, "data_offsets": [0, 4], "sha256": hashlib.sha256(a_b).hexdigest()},
            "b": {"shard": "donor.safetensors", "source_key": "b", "dtype": "F32", "shape": [1], "data_start": donor_start, "data_offsets": [4, 8], "sha256": hashlib.sha256(b_b).hexdigest()},
        }
        return SimpleNamespace(
            _unloaded_inactive_experts_source_dir=str(src_dir),
            _unloaded_inactive_experts_manifest=manifest,
            config=SimpleNamespace(tie_word_embeddings=False, save_pretrained=_save_cfg),
            generation_config=None,
            state_dict=lambda: {k: _Meta() for k in manifest},
            modules=lambda: [],
        )

    # Failure during config.json save restores ALL 3 old shards, old index, and old config.json,
    # and removes the newly created 2-shard files.
    with pytest.raises(OSError, match="injected config save failure"):
        _save_pretrained_with_unloaded_experts(_make_model(fail_cfg=True), out_dir, max_shard_size=4)
    assert f1.read_bytes() == s1
    assert f2.read_bytes() == s2
    assert f3.read_bytes() == s3
    assert idx.read_bytes() == old_idx
    assert cfg_p.read_text(encoding="utf-8") == '{"old": true}'
    assert not (out_dir / "model-00001-of-00002.safetensors").exists()
    assert not (out_dir / "model-00002-of-00002.safetensors").exists()

    # Successful 3 -> 2 overwrite removes all 3 obsolete shard files and writes new config.
    _save_pretrained_with_unloaded_experts(_make_model(fail_cfg=False), out_dir, max_shard_size=4)
    assert not f1.exists() and not f2.exists() and not f3.exists()
    assert (out_dir / "model-00001-of-00002.safetensors").is_file()
    assert (out_dir / "model-00002-of-00002.safetensors").is_file()
    assert cfg_p.read_text(encoding="utf-8") == '{"new": true}'


def test_r2_posttrain_code_bf16_sharded_adoption_and_symlink_reject(tmp_path: Path) -> None:
    # BF16 sharded export & adoption
    model = _make_minimal_export_model(vocab_size=64).to(dtype=torch.bfloat16)
    tok = _make_fake_tok(vocab_size=64)
    export_dir = tmp_path / "sharded_bf16"
    orig_save = model.save_pretrained
    with patch.object(model, "save_pretrained", side_effect=lambda d, **kw: orig_save(d, max_shard_size="1KB", **kw)):
        posttrain_code.export_model(model, tok, export_dir, {"method": "SFT", "step": 2})
    assert (export_dir / "model.safetensors.index.json").is_file()
    # Untampered sharded BF16 adoption succeeds cleanly.
    posttrain_code.export_model(model, tok, export_dir, {"method": "SFT", "step": 2})

    # Oversized export_integrity.json rejected before parsing.
    rc_path = export_dir / "export_integrity.json"
    saved_rc = rc_path.read_bytes()
    rc_path.write_bytes(b" " * (1_048_576 + 16))
    with pytest.raises(ValueError):
        posttrain_code.export_model(model, tok, export_dir, {"method": "SFT", "step": 2})
    rc_path.write_bytes(saved_rc)

    # Symlink escape in export dir is rejected (when OS permits creating symlinks).
    extra_target = tmp_path / "outside.txt"
    extra_target.write_text("evil", encoding="utf-8")
    link_path = export_dir / "extra.txt"
    try:
        os.symlink(extra_target, link_path)
    except OSError:
        pytest.skip("OS does not permit creating symlinks without elevated privilege")
    rc_obj = json.loads(saved_rc.decode("utf-8"))
    rc_obj["files"]["extra.txt"] = hashlib.sha256(b"evil").hexdigest()
    rc_path.write_text(json.dumps(rc_obj), encoding="utf-8")
    with pytest.raises(ValueError):
        posttrain_code.export_model(model, tok, export_dir, {"method": "SFT", "step": 2})


def test_r2_train_lm_oversized_and_symlink_index(tmp_path: Path) -> None:
    cfg = _tiny_moe_config(num_experts=2, num_experts_per_tok=1)
    resume_dir = tmp_path / "resume_r2"
    resume_dir.mkdir()
    cfg.save_pretrained(str(resume_dir))
    idx_path = resume_dir / "model.safetensors.index.json"
    idx_path.write_bytes(b" " * (16 * 1024 * 1024 + 16))
    with pytest.raises(ValueError, match="16 MiB cap"):
        train_lm._load_moe_branch_preserve_inactive_dtype(resume_dir, active_expert_idx=0)

    idx_path.unlink()
    outside_idx = tmp_path / "outside.index.json"
    outside_idx.write_text('{"weight_map": {}}', encoding="utf-8")
    try:
        os.symlink(outside_idx, idx_path)
    except OSError:
        pytest.skip("OS does not permit creating symlinks without elevated privilege")
    with pytest.raises(ValueError):
        train_lm._load_moe_branch_preserve_inactive_dtype(resume_dir, active_expert_idx=0)


def test_r2_lane18_multislab_bucket_overflow_and_sidecar_checks(tmp_path: Path) -> None:
    # Multi-slab (>262,144 positions) roundtrip across active frames in _ocsr14_ans_encode_frames
    rng = np.random.default_rng(1802)
    big_a = rng.integers(0, 64, size=270_000, dtype="<u2")
    big_b = rng.integers(0, 16, size=10_000, dtype="u1")
    enc_a, enc_b = lex._ocsr14_ans_encode_frames([(big_a, "direct"), (big_b, "row")])
    dec_list, end = lex._ocsr14_ans_decode_frames(
        memoryview(enc_a + enc_b), [(len(big_a), "direct"), (len(big_b), "row")]
    )
    assert end == len(enc_a) + len(enc_b)
    assert np.array_equal(dec_list[0], big_a)
    assert np.array_equal(dec_list[1], big_b.astype("<u2"))

    # Dictionary bucket-boundary overflow (rank == bucket_len) raises ValueError
    with pytest.raises(ValueError, match="dictionary rank out of bounds"):
        lex._ocsr14_restore_candidate_ids(
            ids=np.array([2], dtype="<u2"),
            keys=np.array([0], dtype="<u2"),
            lengths=np.array([1], dtype="u1"),
            dictionary_keys=np.array([1, 2], dtype="<u2"),
            dictionary_offsets=np.array([0, 2, 2], dtype="<u4"),
            vocab_size=8,
        )

    # Zero-row table rejected cleanly in ocsr14_validate_arrays
    empty_arrays = _synthetic_ocsr14_arrays(vocab_size=32, sep_id=15)
    empty_arrays["lex.uni.indptr"] = np.array([0], dtype="<u4")
    with pytest.raises(ValueError, match="cannot have 0 rows"):
        lex.ocsr14_validate_arrays(empty_arrays, vocab_size=32, sep_token_id=15)

    # Sidecar preflight rejects non-U8 rans_v1 blob dtype and huge total remaining_expected
    for label, hdr_obj, pad_len in (
        (
            "bad_dtype",
            {
                "__metadata__": {"orrery_cplm_lex_format": lex.LEX_FORMAT_RANS_V1},
                lex.LEX_RANS_BLOB_KEY: {"dtype": "F32", "shape": [32], "data_offsets": [0, 128]},
            },
            128,
        ),
        (
            "huge_remaining",
            {
                "__metadata__": {"orrery_cplm_lex_format": lex.LEX_FORMAT_RANS_V1},
                lex.LEX_RANS_BLOB_KEY: {"dtype": "U8", "shape": [128], "data_offsets": [0, 128]},
                "extra": {"dtype": "U8", "shape": [lex.OCSR14_LIMIT + 2_000_000], "data_offsets": [128, 128 + lex.OCSR14_LIMIT + 2_000_000]},
            },
            128 + lex.OCSR14_LIMIT + 2_000_000,
        ),
    ):
        sc = tmp_path / f"{label}.cplm.safetensors"
        hb = json.dumps(hdr_obj, separators=(",", ":")).encode("utf-8")
        sc.write_bytes(struct.pack("<Q", len(hb)) + hb + b"\x00" * pad_len)
        with pytest.raises(ValueError):
            lex.load_cplm_lexical_sidecar(sc)


def test_r3_modeling_case_variant_old_index_preserves_new_shards_and_cleans_obsolete(tmp_path: Path) -> None:
    cfg = _tiny_moe_config(num_experts=2, num_experts_per_tok=1)
    donor_dir = tmp_path / "donor_case"
    donor_dir.mkdir()
    a_bytes = struct.pack("<f", 3.5)
    b_bytes = struct.pack("<f", 7.5)
    hdr = json.dumps(
        {
            "a": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]},
            "b": {"dtype": "F32", "shape": [1], "data_offsets": [4, 8]},
        },
        separators=(",", ":"),
    ).encode("utf-8")
    hdr += b" " * ((-len(hdr)) % 8)
    donor_path = donor_dir / "donor.safetensors"
    donor_path.write_bytes(struct.pack("<Q", len(hdr)) + hdr + a_bytes + b_bytes)
    data_start = 8 + len(hdr)
    manifest = {
        "a": {
            "shard": "donor.safetensors",
            "dtype": "F32",
            "shape": [1],
            "data_offsets": [0, 4],
            "data_start": data_start,
            "sha256": hashlib.sha256(a_bytes).hexdigest(),
        }
    }

    class _Meta:
        is_meta = True
        shape = (1,)

    class _Model:
        def __init__(self) -> None:
            self.config = cfg
            self.generation_config = None
            self._unloaded_inactive_experts_source_dir = str(donor_dir)
            self._unloaded_inactive_experts_manifest = manifest
            self._state = {"a": _Meta(), "b": torch.tensor([7.5], dtype=torch.float32)}

        def state_dict(self):
            return self._state

        def modules(self):
            return []

    out_dir = tmp_path / "out_case_variant"
    out_dir.mkdir()
    (out_dir / "MODEL-00001-OF-00002.SAFETENSORS").write_bytes(b"OLD_SHARD_1")
    (out_dir / "MODEL-00002-OF-00002.SAFETENSORS").write_bytes(b"OLD_SHARD_2")
    (out_dir / "MODEL-00003-OF-00003.SAFETENSORS").write_bytes(b"OLD_OBSOLETE_3")
    (out_dir / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "weight_map": {
                    "a": "MODEL-00001-OF-00002.SAFETENSORS",
                    "b": "MODEL-00002-OF-00002.SAFETENSORS",
                    "c": "MODEL-00003-OF-00003.SAFETENSORS",
                }
            }
        ),
        encoding="utf-8",
    )

    _save_pretrained_with_unloaded_experts(_Model(), out_dir, max_shard_size=4)
    assert (out_dir / "model-00001-of-00002.safetensors").is_file()
    assert (out_dir / "model-00002-of-00002.safetensors").is_file()
    assert (out_dir / "model-00001-of-00002.safetensors").read_bytes() != b"OLD_SHARD_1"
    assert not any("00003" in p.name.lower() for p in out_dir.iterdir())

