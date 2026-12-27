"""Wave-15O regression and integration test suite for Orrery-Coder.

CPU-only, pure LF, zero mmap (enforced via fixture-scoped sys.addaudithook).
Covers:
  - Group A: Deterministic golden deployable .cplm.safetensors generator/validator
      (byte determinism, all 5 receipt schemas, tamper rejection, archive_only vs deployable).
  - Group B: Zero-mmap W2 Had32 PQ2_0 / Q4_0 reference parity against independent pure-Python
      scalar FP64 oracle + confined fixture export/verify + language_aware repo_topopack summary.
  - Group C: All 4 Wave-11 Orrery AST orphans via real production entry points:
      verify_repo_topopack_manifest, eval_repopack_decl_carry,
      resolve_stage3c_generation, invalidate_ocp_fp8_weight_scale_cache.
"""
from __future__ import annotations

from array import array
import base64
import hashlib
import json
import math
import os
from pathlib import Path
import struct
import sys
from typing import Any

import numpy as np
import pytest
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from orrery import (
    cplm_lexical,
    cplm_turnkey,
    lowprec_training,
    repo_topopack,
    stage3c_red_green_miner,
    w2_repack,
)

# Process-wide mmap audit hook, strictly scoped to tests inside this module.
_MMAP_EVENTS: list[str] = []
_WAVE15O_ACTIVE: bool = False


def _mmap_audit_hook(event: str, args: tuple[Any, ...]) -> None:
    if _WAVE15O_ACTIVE and event == "mmap.__new__":
        _MMAP_EVENTS.append(f"{event}:{args!r}")


sys.addaudithook(_mmap_audit_hook)


@pytest.fixture(autouse=True)
def _scope_mmap_hook():
    global _WAVE15O_ACTIVE
    start_len = len(_MMAP_EVENTS)
    _WAVE15O_ACTIVE = True
    try:
        yield
        assert len(_MMAP_EVENTS) == start_len, f"Unexpected mmap call(s): {_MMAP_EVENTS[start_len:]}"
    finally:
        _WAVE15O_ACTIVE = False


# ===========================================================================
# Group A — Golden Deployable .cplm.safetensors Companion
# ===========================================================================

def test_golden_deployable_determinism_and_full_verification(tmp_path: Path) -> None:
    out1 = tmp_path / "g1.cplm.safetensors"
    out2 = tmp_path / "g2.cplm.safetensors"
    r1 = cplm_turnkey.build_golden_deployable_cplm_companion(out1, allowed_root=tmp_path, seed=17, dim=64, vocab_size=256)
    r2 = cplm_turnkey.build_golden_deployable_cplm_companion(out2, allowed_root=tmp_path, seed=17, dim=64, vocab_size=256)
    assert r1["companion_sha256"] == r2["companion_sha256"]
    assert out1.read_bytes() == out2.read_bytes()
    assert r1["companion_kind"] == "deployable"
    assert r1["novel_lex_gate_in_features"] == 21
    assert r1["cross_repo_rans_v1_vocab_ok"] is False

    v = cplm_turnkey.verify_deployable_cplm_companion(
        out1,
        allowed_root=tmp_path,
        expected_sha256=r1["companion_sha256"],
        require_all_receipts=True,
    )
    assert v["valid"] is True
    assert set(v["receipt_schemas"]) == {
        cplm_lexical.CONTEXTUAL_RICHGATE_10F_NOC3_SCHEMA,
        cplm_lexical.CONTEXTUAL_RICHGATE_12F_DECL_SCHEMA,
        cplm_lexical.TREE2_DRAFT_GATE_SCHEMA,
        cplm_lexical.TREE2_BUDGET_SCHEMA,
        cplm_lexical.CPLM_TREE2_LAZY_PREGATE_SCHEMA,
    }


def test_golden_deployable_cli_and_cross_repo_vocab(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    out = tmp_path / "golden_32k.cplm.safetensors"
    rc_emit = cplm_turnkey.main([
        "--emit-golden-deployable", str(out),
        "--allowed-root", str(tmp_path),
        "--seed", "17",
        "--dim", "64",
        "--vocab-size", "32768",
        "--top-k", "16",
    ])
    assert rc_emit == 0
    emit_raw = capsys.readouterr().out
    emit_doc = json.loads(emit_raw)
    assert emit_doc["cross_repo_rans_v1_vocab_ok"] is True
    assert emit_doc["output_path"] == "golden_32k.cplm.safetensors"
    assert str(tmp_path) not in emit_raw

    rc_ver = cplm_turnkey.main([
        "--verify-companion", str(out),
        "--allowed-root", str(tmp_path),
        "--expected-sha256", emit_doc["companion_sha256"],
        "--require-all-receipts",
    ])
    assert rc_ver == 0
    ver_doc = json.loads(capsys.readouterr().out)
    assert ver_doc["valid"] is True
    assert ver_doc["vocab_size"] == 32768
    assert ver_doc["novel_lex_gate_in_features"] == 21


def test_golden_deployable_tamper_and_archive_only_rejection(tmp_path: Path) -> None:
    out = tmp_path / "golden.cplm.safetensors"
    res = cplm_turnkey.build_golden_deployable_cplm_companion(
        out,
        allowed_root=tmp_path,
        seed=17,
        dim=64,
        vocab_size=256,
        use_skip_bigram=False,
        use_rich_lex_gate=False,
    )
    assert res["novel_lex_gate_in_features"] == 14
    tensors, meta, _sha, _sz = cplm_turnkey.read_safetensors_no_mmap(out, allowed_root=tmp_path, load_payload=True)

    # 1. Wrong gate shape (1, 10)
    bad_t = dict(tensors)
    bad_t["cplm_head.novel_lex_gate_proj.weight"] = ("F32", (1, 10), np.zeros((1, 10), dtype="<f4").tobytes())
    bad_shape_p = tmp_path / "bad_shape.cplm.safetensors"
    bad_shape_p.write_bytes(b"".join(cplm_turnkey.serialize_safetensors_parts(bad_t, meta)))
    with pytest.raises(ValueError, match=r"F32 \(1, 14\)"):
        cplm_turnkey.verify_deployable_cplm_companion(bad_shape_p, allowed_root=tmp_path)

    # 2. Broken outer canonical SHA-256
    bad_outer = dict(meta)
    bad_outer["orrery_cplm_tree2_budget_sha256"] = "a" * 64
    bad_outer_p = tmp_path / "bad_outer.cplm.safetensors"
    bad_outer_p.write_bytes(b"".join(cplm_turnkey.serialize_safetensors_parts(tensors, bad_outer)))
    with pytest.raises(ValueError, match="canonical SHA-256 mismatch"):
        cplm_turnkey.verify_deployable_cplm_companion(bad_outer_p, allowed_root=tmp_path)

    # 3. Broken inner payload SHA-256
    bad_inner = dict(meta)
    lp = json.loads(bad_inner[cplm_turnkey.LAZY_PREGATE_META_KEY])
    lp["payload_sha256"] = "b" * 64
    bad_inner[cplm_turnkey.LAZY_PREGATE_META_KEY] = json.dumps(lp, sort_keys=True, separators=(",", ":"))
    bad_inner_p = tmp_path / "bad_inner.cplm.safetensors"
    bad_inner_p.write_bytes(b"".join(cplm_turnkey.serialize_safetensors_parts(tensors, bad_inner)))
    with pytest.raises(ValueError, match="payload_sha256 mismatch"):
        cplm_turnkey.verify_deployable_cplm_companion(bad_inner_p, allowed_root=tmp_path)

    # 4. Missing orrery_cplm_use_mkn_backoff
    no_mkn = dict(meta)
    del no_mkn["orrery_cplm_use_mkn_backoff"]
    no_mkn_p = tmp_path / "no_mkn.cplm.safetensors"
    no_mkn_p.write_bytes(b"".join(cplm_turnkey.serialize_safetensors_parts(tensors, no_mkn)))
    with pytest.raises(ValueError, match="orrery_cplm_use_mkn_backoff"):
        cplm_turnkey.verify_deployable_cplm_companion(no_mkn_p, allowed_root=tmp_path)

    # 5. Conflicting Dirichlet + MKN backoff
    both_bo = dict(meta)
    both_bo["orrery_cplm_use_dirichlet_backoff"] = "1"
    both_bo_p = tmp_path / "both_bo.cplm.safetensors"
    both_bo_p.write_bytes(b"".join(cplm_turnkey.serialize_safetensors_parts(tensors, both_bo)))
    with pytest.raises(ValueError, match="both MKN and Dirichlet"):
        cplm_turnkey.verify_deployable_cplm_companion(both_bo_p, allowed_root=tmp_path)

    # 6. archive_only rejected by verify_deployable_cplm_companion
    arch = dict(meta)
    arch["cplm_companion_kind"] = "archive_only"
    arch_p = tmp_path / "archive_only.cplm.safetensors"
    arch_p.write_bytes(b"".join(cplm_turnkey.serialize_safetensors_parts(tensors, arch)))
    with pytest.raises(ValueError, match="deployable"):
        cplm_turnkey.verify_deployable_cplm_companion(arch_p, allowed_root=tmp_path)


# ===========================================================================
# Group B — W2 Had32 PQ2_0 / Q4_0 Scalar Oracle Parity + Topo-Pack Summary
# ===========================================================================

def _scalar_had32_oracle(vals: list[float]) -> list[float]:
    assert len(vals) == 32
    x = [float(struct.unpack("<f", struct.pack("<f", v))[0]) for v in vals]
    for stride in (8, 16, 1, 2, 4):
        nxt = list(x)
        for i in range(32):
            if (i & stride) == 0:
                a, b = x[i], x[i + stride]
                nxt[i] = float(struct.unpack("<f", struct.pack("<f", a + b))[0])
                nxt[i + stride] = float(struct.unpack("<f", struct.pack("<f", a - b))[0])
        x = nxt
    inv = float(struct.unpack("<f", struct.pack("<f", 1.0 / math.sqrt(32.0)))[0])
    return [float(struct.unpack("<f", struct.pack("<f", v * inv))[0]) for v in x]


def _scalar_round_even(v: float) -> int:
    # Python's round() implements IEEE round-to-nearest-even.
    return int(round(v))


def _scalar_choose_scale(transformed: list[float], low: int, high: int) -> int:
    best_c = 1
    best_err = float("inf")
    for c in range(1, 33):
        d = c / 16.0
        err = 0.0
        for v in transformed:
            r = v / d
            if r < low:
                r = float(low)
            elif r > high:
                r = float(high)
            q = float(_scalar_round_even(r))
            diff = v - q * d
            err += diff * diff
        if err < best_err:
            best_err = err
            best_c = c
    return best_c


def _scalar_pq2_oracle(vals: list[float]) -> bytes:
    assert len(vals) % 128 == 0
    out = bytearray()
    for blk in range(len(vals) // 128):
        chunk = vals[blk * 128 : (blk + 1) * 128]
        tr: list[float] = []
        for g in range(4):
            tr.extend(_scalar_had32_oracle(chunk[g * 32 : (g + 1) * 32]))
        c = _scalar_choose_scale(tr, -1, 2)
        d = c / 16.0
        out.extend(np.float16(d).astype("<f2").tobytes())
        codes = [
            _scalar_round_even(min(2.0, max(-1.0, v / d))) + 1
            for v in tr
        ]
        for i in range(0, 128, 4):
            out.append(codes[i] | (codes[i + 1] << 2) | (codes[i + 2] << 4) | (codes[i + 3] << 6))
    return bytes(out)


def _scalar_q4_oracle(vals: list[float]) -> bytes:
    assert len(vals) % 32 == 0
    out = bytearray()
    for blk in range(len(vals) // 32):
        tr = _scalar_had32_oracle(vals[blk * 32 : (blk + 1) * 32])
        c = _scalar_choose_scale(tr, -8, 7)
        d = c / 16.0
        out.extend(np.float16(d).astype("<f2").tobytes())
        codes = [
            _scalar_round_even(min(7.0, max(-8.0, v / d))) + 8
            for v in tr
        ]
        for j in range(16):
            out.append(codes[j] | (codes[j + 16] << 4))
    return bytes(out)


def test_w2_repack_scalar_oracle_parity_and_validation(tmp_path: Path) -> None:
    rng = np.random.default_rng(12345)
    # Use multi-block random inputs spanning several scales.
    x_pq2 = rng.uniform(-12.0, 12.0, size=(5, 128)).astype(np.float32)
    x_q4 = rng.uniform(-12.0, 12.0, size=(7, 32)).astype(np.float32)

    had_vec = w2_repack.w2_had32(x_q4)
    for b in range(x_q4.shape[0]):
        had_ref = np.asarray(_scalar_had32_oracle(x_q4[b].tolist()), dtype=np.float32)
        max_abs = float(np.max(np.abs(had_vec[b] - had_ref)))
        assert max_abs < 1e-5

    assert w2_repack.w2_repack_pq2(x_pq2) == _scalar_pq2_oracle(x_pq2.reshape(-1).tolist())
    assert w2_repack.w2_repack_q4(x_q4) == _scalar_q4_oracle(x_q4.reshape(-1).tolist())

    # Tie-break smallest c: all-zero block gives exact 0 error for every c=1..32 -> must pick c=1 (d=0.0625).
    z_pq2 = np.zeros(128, dtype=np.float32)
    z_q4 = np.zeros(32, dtype=np.float32)
    pq2_z = w2_repack.w2_repack_pq2(z_pq2)
    q4_z = w2_repack.w2_repack_q4(z_q4)
    assert float(np.frombuffer(pq2_z[:2], dtype="<f2")[0]) == 0.0625
    assert float(np.frombuffer(q4_z[:2], dtype="<f2")[0]) == 0.0625
    assert np.all(w2_repack.w2_dequant_pq2(pq2_z) == 0.0)
    assert np.all(w2_repack.w2_dequant_q4(q4_z) == 0.0)

    # Reject NaN, Inf, and |x| > 4096.0.
    for bad in (float("nan"), float("inf"), float("-inf"), 4096.5, -4097.0):
        bad_arr = np.zeros(32, dtype=np.float32)
        bad_arr[3] = bad
        with pytest.raises(ValueError):
            w2_repack.w2_had32(bad_arr)
        with pytest.raises(ValueError):
            w2_repack.w2_repack_q4(bad_arr)

    # Confined export + CLI verify round-trip + escape rejection.
    npy_in = tmp_path / "in_pq2.npy"
    np.save(npy_in, x_pq2)
    bin_out = tmp_path / "out_pq2.bin"
    rec_out = tmp_path / "out_pq2.receipt.json"
    assert w2_repack.main([
        "--emit-fixture", str(bin_out),
        "--input-npy", str(npy_in),
        "--mode", "pq2",
        "--receipt", str(rec_out),
        "--allowed-root", str(tmp_path),
    ]) == 0
    ver = w2_repack.verify_w2_repack_fixture(bin_out, rec_out, allowed_root=tmp_path)
    assert ver["valid"] is True and ver["blocks"] == 5

    other = tmp_path / "other"
    other.mkdir()
    with pytest.raises(ValueError, match="escapes allowed_root"):
        w2_repack.verify_w2_repack_fixture(bin_out, rec_out, allowed_root=other)

    # R1: .npz / ZIP payload rejected before entering zipfile, CLI returns rc=2.
    fake_zip = tmp_path / "fake.npz"
    fake_zip.write_bytes(b"PK\x03\x04" + b"\x00" * 64)
    rc_zip = w2_repack.main([
        "--emit-fixture", str(tmp_path / "zip_out.bin"),
        "--input-npy", str(fake_zip),
        "--mode", "pq2",
        "--allowed-root", str(tmp_path),
    ])
    assert rc_zip == 2

    # R1: receipt field mismatch rejection (elements / bytes_per_block / packed_bytes) with recomputed receipt_sha256.
    base_rec = json.loads(rec_out.read_text(encoding="utf-8"))
    for bad_field, bad_val in (("elements", 999), ("bytes_per_block", 18), ("packed_bytes", 1)):
        tampered = {k: v for k, v in base_rec.items() if k != "receipt_sha256"}
        tampered[bad_field] = bad_val
        tampered["receipt_sha256"] = hashlib.sha256(
            json.dumps(tampered, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
        ).hexdigest()
        bad_rec_p = tmp_path / f"bad_{bad_field}.json"
        bad_rec_p.write_text(json.dumps(tampered), encoding="utf-8")
        with pytest.raises(ValueError, match=f"{bad_field} mismatch"):
            w2_repack.verify_w2_repack_fixture(bin_out, bad_rec_p, allowed_root=tmp_path)

    # R1: duplicate JSON key and NaN constant rejected.
    dup_rec_p = tmp_path / "dup.json"
    dup_rec_p.write_text('{"schema":"orrery_w2_repack_fixture_v1","schema":"x"}', encoding="utf-8")
    with pytest.raises(ValueError, match="Duplicate JSON key"):
        w2_repack.verify_w2_repack_fixture(bin_out, dup_rec_p, allowed_root=tmp_path)
    nan_rec_p = tmp_path / "nan.json"
    nan_rec_p.write_text('{"schema":"orrery_w2_repack_fixture_v1","blocks":NaN}', encoding="utf-8")
    with pytest.raises(ValueError, match="Non-finite JSON"):
        w2_repack.verify_w2_repack_fixture(bin_out, nan_rec_p, allowed_root=tmp_path)

    # R2: NPY v2.0 and v3.0 headers parse cleanly without private numpy.lib.format._read_array_header.
    def _build_npy(arr: np.ndarray, version: tuple[int, int]) -> bytes:
        hdr = repr({"descr": arr.dtype.str, "fortran_order": False, "shape": arr.shape}).encode(
            "utf-8" if version[0] == 3 else "latin1"
        )
        prefix = 10 if version[0] == 1 else 12
        pad = (64 - ((prefix + len(hdr) + 1) % 64)) % 64
        hdr_padded = hdr + (b" " * pad) + b"\n"
        len_bytes = struct.pack("<H" if version[0] == 1 else "<I", len(hdr_padded))
        return b"\x93NUMPY" + bytes(version) + len_bytes + hdr_padded + arr.tobytes()

    for ver in ((2, 0), (3, 0)):
        npy_v = tmp_path / f"in_v{ver[0]}.npy"
        npy_v.write_bytes(_build_npy(x_q4, ver))
        out_v = tmp_path / f"out_v{ver[0]}.bin"
        rec_v = tmp_path / f"out_v{ver[0]}.json"
        assert w2_repack.main([
            "--emit-fixture", str(out_v),
            "--input-npy", str(npy_v),
            "--mode", "q4",
            "--receipt", str(rec_v),
            "--allowed-root", str(tmp_path),
        ]) == 0
        assert w2_repack.verify_w2_repack_fixture(out_v, rec_v, allowed_root=tmp_path)["blocks"] == x_q4.shape[0]


def test_repo_topopack_language_aware_summary_and_cli_verify(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    repo = tmp_path / "repo"
    (repo / "src").mkdir(parents=True)
    (repo / "src" / "leaf.ts").write_text("export const x = 1;\n", encoding="utf-8")
    (repo / "src" / "app.ts").write_text("import { x } from './leaf';\nexport const y = x;\n", encoding="utf-8")
    (repo / "src" / "helper.py").write_text("def f():\n    return 1\n", encoding="utf-8")

    # CLI --summary-format text
    rc_txt = repo_topopack.main([
        "--repo-root", str(repo),
        "--allowed-root", str(tmp_path),
        "--evaluate-packing",
        "--include-next-fit-baseline",
        "--order-policy", "language_aware",
        "--summary-format", "text",
        "--capacity", "4096",
    ])
    assert rc_txt == 0
    txt_out = capsys.readouterr().out
    assert "order_policy=language_aware" in txt_out
    assert "cohesive_ts=" in txt_out
    assert "delta_vs_next_fit:" in txt_out

    # Summary helper with manifest + next_fit baseline
    files = [
        ("src/leaf.ts", "export const x = 1;\n"),
        ("src/app.ts", "import { x } from './leaf';\nexport const y = x;\n"),
    ]
    toks, manifest = repo_topopack.build_repo_topopack_manifest(files, capacity=4096, order_policy="language_aware")
    s = repo_topopack.summarize_repo_topopack_run(
        manifest=manifest,
        order_policy="language_aware",
        cohesive_ts_windows=1,
        causal_default_windows=0,
    )
    assert s["manifest_sha256"] == manifest["manifest_sha256"]
    assert s["packed_token_count"] == len(toks)
    assert s["cohesive_ts_windows"] == 1 and s["causal_default_windows"] == 0

    # Group C Orphan #1: verify_repo_topopack_manifest CLI
    man_p = tmp_path / "topopack.manifest.json"
    tok_p = tmp_path / "topopack.tokens.bin"
    man_p.write_text(json.dumps(manifest), encoding="utf-8")
    arr = array("H" if manifest["token_encoding"] == "u16le" else "I", toks)
    if sys.byteorder != "little":
        arr.byteswap()
    tok_p.write_bytes(arr.tobytes())
    assert repo_topopack.main([
        "--verify-manifest", str(man_p),
        "--packed-tokens", str(tok_p),
        "--allowed-root", str(tmp_path),
    ]) == 0
    v_doc = json.loads(capsys.readouterr().out)
    assert v_doc["valid"] is True and v_doc["manifest_sha256"] == manifest["manifest_sha256"]

    # Tampered packed tokens fail verification
    bad_tok_p = tmp_path / "bad.tokens.bin"
    bad_arr = array(arr.typecode, toks)
    bad_arr[0] = (bad_arr[0] + 1) % 200
    bad_tok_p.write_bytes(bad_arr.tobytes())
    with pytest.raises(ValueError, match="mismatch"):
        repo_topopack.main([
            "--verify-manifest", str(man_p),
            "--packed-tokens", str(bad_tok_p),
            "--allowed-root", str(tmp_path),
        ])


# ===========================================================================
# Group C — Remaining 3 Wave-11 AST Orphans (Real Production Entry Points)
# ===========================================================================

def test_orphan2_eval_repopack_decl_carry_cli_and_turnkey_config(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    files = [
        ("a.py", "def shared_alpha():\n    return 1\n"),
        ("b.py", "def shared_beta():\n    return shared_alpha()\n"),
    ]
    pieces = [f"<s{i}>" for i in range(16)]
    for _p, txt in files:
        for ch in txt:
            if ch not in pieces:
                pieces.append(ch)
    spec_p = tmp_path / "windows.json"
    spec_p.write_text(
        json.dumps({
            "files": files,
            "ring_pieces": pieces,
            "mode": "carry_repo_pack",
            "capacity": 4096,
            "file_sep_id": 15,
        }),
        encoding="utf-8",
    )
    rc = cplm_lexical.main([
        "--eval-repopack-decl-carry", str(spec_p),
        "--allowed-root", str(tmp_path),
    ])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["kind"] == "eval_repopack_decl_carry"
    assert out["windows"] >= 1 and out["files"] == 2

    # Also exercise turnkey build_turnkey_from_config with repopack_windows present.
    tok_json = tmp_path / "tok.json"
    tok_vocab = {"<pad>": 0, "<unk>": 1, "<bos>": 2, "a": 3, "b": 4, "c": 5, "d": 6, "e": 7, "f": 8, "<|file_sep|>": 15}
    tok_raw = json.dumps({"model": {"vocab": tok_vocab}}).encode("utf-8")
    tok_json.write_bytes(tok_raw)
    train_arr = array("H", [3, 4, 5, 6, 7, 8, 15] * 24)
    val_arr = array("H", [3, 4, 5, 6, 7, 8, 15] * 12)
    if sys.byteorder != "little":
        train_arr.byteswap()
        val_arr.byteswap()
    train_p = tmp_path / "train.bin"
    val_p = tmp_path / "val.bin"
    train_p.write_bytes(train_arr.tobytes())
    val_p.write_bytes(val_arr.tobytes())

    # Build valid summary rows matching val_arr
    rows = []
    for pos in range(1, 32):
        y = int(val_arr[pos])
        alt = 4 if y != 4 else 5
        ids = sorted((y, alt))
        rows.append([float(pos), 2.0, -0.5, 0.5, 0.2, float(ids[0]), float(ids[1]), -0.5, -0.5])
    sum_p = tmp_path / "summary.npy"
    np.save(sum_p, np.asarray(rows, dtype="<f4"))
    out_st = tmp_path / "turnkey_rp.cplm.safetensors"
    cfg_p = tmp_path / "turnkey_cfg.json"
    cfg_p.write_text(
        json.dumps({
            "allowed_root": str(tmp_path),
            "vocab_size": 64,
            "sep_token_id": 15,
            "top_k": 8,
            "tokenizer": str(tok_json),
            "tokenizer_sha256": hashlib.sha256(tok_raw).hexdigest(),
            "train": str(train_p),
            "train_sha256": hashlib.sha256(train_p.read_bytes()).hexdigest(),
            "train_start": 0,
            "train_count": len(train_arr),
            "val": str(val_p),
            "val_sha256": hashlib.sha256(val_p.read_bytes()).hexdigest(),
            "val_start": 0,
            "val_count": len(val_arr),
            "summary": str(sum_p),
            "summary_sha256": hashlib.sha256(sum_p.read_bytes()).hexdigest(),
            "output": str(out_st),
            "repopack_windows": str(spec_p),
        }),
        encoding="utf-8",
    )
    tk_res = cplm_turnkey.build_turnkey_from_config(cfg_p, allowed_root=tmp_path)
    assert "repopack_decl_carry" in tk_res
    assert tk_res["repopack_decl_carry"]["files"] == 2
    assert tk_res["repopack_decl_carry"]["mode"] == "carry_repo_pack"


def test_orphan3_resolve_stage3c_generation_cli_and_mine_dataset(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out_dir = tmp_path / "secret_host_root" / "stage3c_out"
    run_id = "wave15o_test01"
    gen_dir = out_dir / "generations" / f"gen-{run_id}"
    gen_dir.mkdir(parents=True)

    # Seed an input tasks + responses run and verify via mine_dataset(..., verify_manifest_path=...)
    def _dummy_gen(_msgs: list[dict[str, str]], _rnd: int) -> str:
        return "def add(a, b):\n    return a + b\n"

    task = stage3c_red_green_miner.MiningTask(
        task_id="t1",
        prompt="Write add(a, b).",
        public_tests=("assert add(1, 2) == 3",),
        hidden_tests=("assert add(2, 5) == 7",),
    )
    # Write initial generation + manifest first so mine_dataset self-verifies an existing manifest pointer.
    receipt = stage3c_red_green_miner.mine_dataset([task], _dummy_gen, gen_dir, max_rounds=1, timeout_s=3.0)
    assert receipt["tasks_total"] == 1
    artifacts: dict[str, dict[str, Any]] = {}
    for key, fname, is_jsonl in stage3c_red_green_miner._STAGE3C_ARTIFACT_FILES:
        p = gen_dir / fname
        meta = stage3c_red_green_miner._hash_file_and_count(p, count_jsonl_rows=is_jsonl, fsync_file=False)
        artifacts[key] = {"path": f"generations/gen-{run_id}/{fname}", **meta}
    man_p = out_dir / "STAGE3C_MINING_RECEIPT.json.manifest.json"
    man_p.write_text(
        json.dumps({
            "schema": stage3c_red_green_miner._STAGE3C_MANIFEST_SCHEMA,
            "run_id": run_id,
            "generation_dir": f"generations/gen-{run_id}",
            "artifacts": artifacts,
        }, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    rc = stage3c_red_green_miner.main([
        "--resolve-generation", str(man_p),
        "--allowed-root", str(tmp_path),
    ])
    assert rc == 0
    raw_out = capsys.readouterr().out
    doc = json.loads(raw_out)
    assert doc["valid"] is True and doc["run_id"] == run_id
    assert str(tmp_path) not in raw_out
    assert "secret_host_root" not in raw_out

    # Exercise mine_dataset's verify_manifest_path hook directly on a fresh empty task batch matching manifest?
    # Better: verify with the exact already-published manifest path via a real subprocess-free check.
    tasks_jsonl = tmp_path / "tasks.jsonl"
    resps_jsonl = tmp_path / "resps.jsonl"
    tasks_jsonl.write_text(json.dumps({
        "task_id": "t1",
        "prompt": "Write add(a, b).",
        "public_tests": ["assert add(1, 2) == 3"],
        "hidden_tests": ["assert add(2, 5) == 7"],
    }) + "\n", encoding="utf-8")
    resps_jsonl.write_text(json.dumps({
        "task_id": "t1",
        "response": "def add(a, b):\n    return a + b\n",
    }) + "\n", encoding="utf-8")
    cli_out = tmp_path / "cli_out"
    rc_mine = stage3c_red_green_miner.main([
        "--input", str(tasks_jsonl),
        "--responses-jsonl", str(resps_jsonl),
        "--output", str(cli_out),
        "--allowed-root", str(tmp_path),
        "--max-rounds", "1",
    ])
    assert rc_mine == 0
    mine_doc = json.loads(capsys.readouterr().out)
    assert "verified_generation_run_id" in mine_doc and len(mine_doc["verified_generation_run_id"]) == 24


def test_orphan4_invalidate_ocp_fp8_weight_scale_cache_on_mismatch() -> None:
    model = nn.Sequential(
        lowprec_training.OrreryFP8Linear.from_linear(
            nn.Linear(16, 16, bias=False), recipe="tensorwise", fp8_enabled=True, cache_weight_scales=True
        ),
        lowprec_training.OrreryFP8Linear.from_linear(
            nn.Linear(16, 16, bias=False), recipe="tensorwise", fp8_enabled=True, cache_weight_scales=True
        ),
    )
    clean = lowprec_training.maintain_ocp_fp8_weight_scale_cache(
        model, force=True, verify_weight_scales=True, invalidate_on_mismatch=True
    )
    assert clean["scale_checked_layers"] == 2
    assert clean["scale_mismatch_layers"] == 0
    assert clean["invalidated_layers"] == 0

    gen_before = [m._weight_scale_cache.weight_generation for m in model]
    inv_before = sum(int(m._weight_scale_cache.invalidations) for m in model)
    # Corrupt one layer's cached scale buffer to simulate silent staleness.
    with torch.no_grad():
        model[0]._buffers["_fp8_sw_buf"].mul_(4.0)
    stats_bad = lowprec_training.get_ocp_fp8_weight_scale_cache_stats(
        model, verify_weight_scales=True, invalidate_on_mismatch=True
    )
    assert stats_bad["scale_mismatch_layers"] == 1
    assert stats_bad["invalidated_layers"] == 2
    assert stats_bad["invalidations"] == inv_before + 2
    gen_after = [m._weight_scale_cache.weight_generation for m in model]
    assert all(a > b for a, b in zip(gen_after, gen_before))

    # refresh_ocp_fp8_weight_scales also wires invalidate_on_mismatch.
    with torch.no_grad():
        model[1]._buffers["_fp8_sw_buf"].mul_(3.0)
    model[1]._weight_scale_cache.invalidate(bump_generation=False)
    lowprec_training.refresh_ocp_fp8_weight_scales(
        model, force=False, verify_weight_scales=True, invalidate_on_mismatch=False
    )
    assert model._last_refresh_invalidated_layers == 0
