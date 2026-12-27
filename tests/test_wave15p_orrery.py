"""Wave-15P regression and integration test suite for Orrery-Coder.

CPU-only, pure LF, zero mmap (enforced via fixture-scoped sys.addaudithook).
Covers:
  - Group A: Turnkey --emit-w2-repack-sidecar (pq2_0 & q4_0) + deployable .cplm.safetensors
      cross-linked receipt generation, verify_deployable_cplm_companion pass & tamper rejection
      (orphan digest, duplicate JSON keys, tampered .w2.bin byte, wrong had32_groups,
      non-canonical JSON, path traversal / confinement refusal), and zero host-path leakage.
  - Group B: Zero-mmap streaming MoE training-log EVAL step trajectory & sub-family BPB velocity
      analyzer (orrery/eval_trajectory.py library + CLI json/text, 16-family multi-step
      1500 -> 1750 -> 2000, exact deltas/velocities, all-time-low count, malformed/oversized
      payload refusal without eval(), path confinement).
  - Group C: All 4 Wave-12 Orrery AST orphans via real production callers:
      1. build_repo_topopack_manifest (CLI --build-manifest + turnkey topopack_build stage)
      2. maintain_ocp_fp8_weight_scale_cache (train_lm.run_ocp_fp8_cache_maintenance)
      3. extract_diff_paths (update_aware_consolidation.summarize_consolidated_episodes + CLI)
      4. AsymmetricDiLoCoCoordinator.refresh_anchor_on_resume (resume_coordinator_anchor)
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import struct
import sys
from typing import Any

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from orrery import (
    cplm_turnkey,
    eval_trajectory,
    lowprec_training,
    repo_topopack,
    sparseloco,
    train_lm,
    update_aware_consolidation as uac,
    w2_repack,
)

# Process-wide mmap audit hook, strictly scoped to tests inside this module.
_MMAP_EVENTS: list[str] = []
_WAVE15P_ACTIVE: bool = False


def _mmap_audit_hook(event: str, args: tuple[Any, ...]) -> None:
    if _WAVE15P_ACTIVE and event == "mmap.__new__":
        _MMAP_EVENTS.append(f"{event}:{args!r}")


sys.addaudithook(_mmap_audit_hook)


@pytest.fixture(autouse=True)
def _scope_mmap_hook():
    global _WAVE15P_ACTIVE
    start_len = len(_MMAP_EVENTS)
    _WAVE15P_ACTIVE = True
    try:
        yield
        assert len(_MMAP_EVENTS) == start_len, f"Unexpected mmap call(s): {_MMAP_EVENTS[start_len:]}"
    finally:
        _WAVE15P_ACTIVE = False


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_minimal_npy_f32(path: Path, arr: np.ndarray) -> None:
    """Write a C-contiguous little-endian float32 NPY v1.0 file using stdlib struct (zero mmap)."""
    a = np.ascontiguousarray(arr, dtype="<f4")
    hdr_dict = f"{{'descr': '<f4', 'fortran_order': False, 'shape': {a.shape!r}, }}"
    raw_hdr = hdr_dict.encode("latin1")
    pad = (64 - ((10 + len(raw_hdr) + 1) % 64)) % 64
    hdr = raw_hdr + b" " * pad + b"\n"
    path.write_bytes(b"\x93NUMPY\x01\x00" + struct.pack("<H", len(hdr)) + hdr + a.tobytes())


def _make_turnkey_fixture_config(tmp_path: Path, *, topopack_dir: Path | None = None) -> Path:
    """Create a minimal confined turnkey JSON config under tmp_path (zero mmap)."""
    vocab = {
        "<pad>": 0, "<unk>": 1, "<bos>": 2,
        "alpha": 3, "beta": 4, "gamma": 5, "delta": 6,
        "run": 7, "running": 8, "play": 9, "playing": 10,
        "<|file_sep|>": 15,
    }
    tok_path = tmp_path / "tokenizer.json"
    tok_path.write_text(json.dumps({"model": {"vocab": vocab}}), encoding="utf-8", newline="\n")
    vocab_size = 64
    sep_id = 15

    pattern = [3, 4, 5, 6, 7, 8, 9, 10, sep_id]
    train_toks = np.asarray(pattern * 16, dtype="<u2")
    val_toks = np.asarray([3, 4, 5, 6, 7, 8, 9, 10, 3, 4, 5, 6] * 8, dtype="<u2")
    train_path = tmp_path / "train.bin"
    val_path = tmp_path / "val.bin"
    train_path.write_bytes(train_toks.tobytes())
    val_path.write_bytes(val_toks.tobytes())

    # Build a valid base summary NPY of shape (N, 5 + 2*K) with K=2
    rng = np.random.default_rng(123)
    rows: list[list[float]] = []
    for pos in range(4, len(val_toks), 2):
        y = int(val_toks[pos])
        alt = (y + 1) % 10 + 3
        pairs = [(2.0, alt), (1.0, y)]
        t_logit = 1.0
        lse = float(np.logaddexp(pairs[0][0], pairs[1][0]))
        log_z = lse + 0.15
        entropy = float(rng.uniform(0.2, 0.8))
        unseen = float(rng.uniform(0.05, 0.25))
        rows.append([float(pos), log_z, t_logit, entropy, unseen, float(pairs[0][1]), float(pairs[1][1]), float(pairs[0][0]), float(pairs[1][0])])
    summary_arr = np.asarray(rows, dtype="<f8")
    summary_path = tmp_path / "summary.npy"
    hdr_dict = f"{{'descr': '<f8', 'fortran_order': False, 'shape': {summary_arr.shape!r}, }}"
    raw_hdr = hdr_dict.encode("latin1")
    pad = (64 - ((10 + len(raw_hdr) + 1) % 64)) % 64
    hdr = raw_hdr + b" " * pad + b"\n"
    summary_path.write_bytes(b"\x93NUMPY\x01\x00" + struct.pack("<H", len(hdr)) + hdr + summary_arr.tobytes())

    cfg: dict[str, Any] = {
        "allowed_root": str(tmp_path),
        "output": str(tmp_path / "cfg_out.cplm.safetensors"),
        "tokenizer": str(tok_path),
        "tokenizer_sha256": _sha256_file(tok_path),
        "train": str(train_path),
        "train_sha256": _sha256_file(train_path),
        "train_start": 0,
        "train_count": int(len(train_toks)),
        "val": str(val_path),
        "val_sha256": _sha256_file(val_path),
        "val_start": 0,
        "val_count": int(len(val_toks)),
        "summary": str(summary_path),
        "summary_sha256": _sha256_file(summary_path),
        "vocab_size": vocab_size,
        "sep_token_id": sep_id,
        "top_k": 8,
        "companion_mode": "archive_only",
    }
    if topopack_dir is not None:
        cfg["topopack_build"] = {
            "input_dir": str(topopack_dir),
            "manifest_out": str(tmp_path / "tp_manifest.json"),
            "packed_tokens_out": str(tmp_path / "tp_tokens.bin"),
            "order_policy": "language_aware",
            "repo_name": "mini_repo",
            "capacity": 2048,
            "chunk_target": 1024,
        }
    cfg_path = tmp_path / "turnkey_cfg.json"
    cfg_path.write_text(json.dumps(cfg, indent=2), encoding="utf-8", newline="\n")
    return cfg_path


# ===========================================================================
# Group A — Turnkey --emit-w2-repack-sidecar & Cross-Linked Bundle Verification
# ===========================================================================

@pytest.mark.parametrize("w2_format,expected_blocks,expected_groups,expected_bytes", [
    ("pq2_0", 2, 8, 2 * w2_repack.W2_PQ2_BYTES),
    ("q4_0", 8, 8, 8 * w2_repack.W2_Q4_BYTES),
])
def test_turnkey_emit_w2_repack_sidecar_cli_and_verify(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    w2_format: str,
    expected_blocks: int,
    expected_groups: int,
    expected_bytes: int,
) -> None:
    out = tmp_path / f"golden_{w2_format}.cplm.safetensors"
    sidecar = tmp_path / f"weights_{w2_format}.w2.bin"
    rc_emit = cplm_turnkey.main([
        "--emit-golden-deployable", str(out),
        "--allowed-root", str(tmp_path),
        "--seed", "23",
        "--dim", "64",
        "--vocab-size", "256",
        "--top-k", "16",
        "--emit-w2-repack-sidecar", str(sidecar),
        "--w2-format", w2_format,
    ])
    assert rc_emit == 0
    emit_raw = capsys.readouterr().out
    assert str(tmp_path) not in emit_raw
    emit_doc = json.loads(emit_raw)

    assert sidecar.is_file()
    assert Path(f"{sidecar}.receipt.json").is_file()
    assert sidecar.stat().st_size == expected_bytes

    link = emit_doc["w2_repack_receipt"]
    assert link["schema"] == "orrery_w2_repack_bundle_link_v1"
    assert link["format"] == w2_format
    assert link["blocks"] == expected_blocks
    assert link["had32_groups"] == expected_groups
    assert link["wire_bytes"] == expected_bytes
    assert link["wire_sha256"] == _sha256_file(sidecar)
    assert link["sidecar_basename"] == sidecar.name
    assert os.sep not in link["sidecar_basename"]
    assert "/" not in link["sidecar_basename"]

    canon_bytes = json.dumps(link, sort_keys=True, separators=(",", ":")).encode("utf-8")
    assert emit_doc["w2_repack_sha256"] == hashlib.sha256(canon_bytes).hexdigest()

    # Check safetensors metadata contains NO raw host paths
    _tensors, meta, _sha, _sz = cplm_turnkey.read_safetensors_no_mmap(out, allowed_root=tmp_path, load_payload=True)
    assert meta[cplm_turnkey.W2_REPACK_META_KEY] == canon_bytes.decode("utf-8")
    assert meta[cplm_turnkey.W2_REPACK_SHA_META_KEY] == emit_doc["w2_repack_sha256"]
    assert str(tmp_path) not in meta[cplm_turnkey.W2_REPACK_META_KEY]

    # Verify via CLI (explicit sidecar) and library (auto co-located sidecar)
    rc_ver = cplm_turnkey.main([
        "--verify-companion", str(out),
        "--allowed-root", str(tmp_path),
        "--expected-sha256", emit_doc["companion_sha256"],
        "--require-all-receipts",
        "--w2-sidecar", str(sidecar),
    ])
    assert rc_ver == 0
    ver_doc = json.loads(capsys.readouterr().out)
    assert ver_doc["valid"] is True
    assert ver_doc["w2_repack_verified"] is True
    assert ver_doc["w2_repack_receipt"] == link

    ver_coloc = cplm_turnkey.verify_deployable_cplm_companion(out, allowed_root=tmp_path)
    assert ver_coloc["w2_repack_verified"] is True


def test_turnkey_w2_repack_input_npy_and_tamper_rejection(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    rng = np.random.default_rng(99)
    weights = rng.normal(0.0, 0.25, size=(1, 128)).astype("<f4")
    npy_path = tmp_path / "calib_w.npy"
    _write_minimal_npy_f32(npy_path, weights)

    out = tmp_path / "npy_golden.cplm.safetensors"
    sidecar = tmp_path / "calib_w.w2.bin"
    res = cplm_turnkey.build_golden_deployable_cplm_companion(
        out,
        allowed_root=tmp_path,
        seed=17,
        dim=64,
        vocab_size=256,
        w2_repack_sidecar_path=sidecar,
        w2_repack_format="pq2_0",
        w2_repack_input=npy_path,
    )
    assert sidecar.read_bytes() == w2_repack.w2_repack_pq2(weights)
    assert res["w2_repack_receipt"]["blocks"] == 1
    assert res["w2_repack_receipt"]["had32_groups"] == 4

    tensors, meta, _sha, _sz = cplm_turnkey.read_safetensors_no_mmap(out, allowed_root=tmp_path, load_payload=True)

    # 1. Orphan receipt (missing sha256)
    m_orphan = dict(meta)
    del m_orphan[cplm_turnkey.W2_REPACK_SHA_META_KEY]
    p_orphan = tmp_path / "orphan_rec.cplm.safetensors"
    p_orphan.write_bytes(b"".join(cplm_turnkey.serialize_safetensors_parts(tensors, m_orphan)))
    with pytest.raises(ValueError, match="Orphan W2 repack metadata key"):
        cplm_turnkey.verify_deployable_cplm_companion(p_orphan, allowed_root=tmp_path)

    # 2. Orphan sha256 (missing receipt)
    m_orphan_sha = dict(meta)
    del m_orphan_sha[cplm_turnkey.W2_REPACK_META_KEY]
    p_orphan_sha = tmp_path / "orphan_sha.cplm.safetensors"
    p_orphan_sha.write_bytes(b"".join(cplm_turnkey.serialize_safetensors_parts(tensors, m_orphan_sha)))
    with pytest.raises(ValueError, match="Orphan W2 repack metadata key"):
        cplm_turnkey.verify_deployable_cplm_companion(p_orphan_sha, allowed_root=tmp_path)

    # 3. Duplicate JSON keys inside orrery_w2_repack_receipt
    orig_link = json.loads(meta[cplm_turnkey.W2_REPACK_META_KEY])
    dup_json = meta[cplm_turnkey.W2_REPACK_META_KEY][:-1] + ',"blocks":1}'
    m_dup = dict(meta)
    m_dup[cplm_turnkey.W2_REPACK_META_KEY] = dup_json
    m_dup[cplm_turnkey.W2_REPACK_SHA_META_KEY] = hashlib.sha256(dup_json.encode("utf-8")).hexdigest()
    p_dup = tmp_path / "dup_keys.cplm.safetensors"
    p_dup.write_bytes(b"".join(cplm_turnkey.serialize_safetensors_parts(tensors, m_dup)))
    with pytest.raises(ValueError, match="Duplicate JSON key"):
        cplm_turnkey.verify_deployable_cplm_companion(p_dup, allowed_root=tmp_path)

    # 4. Wrong had32_groups
    bad_grp = dict(orig_link)
    bad_grp["had32_groups"] = 1
    bad_grp_json = json.dumps(bad_grp, sort_keys=True, separators=(",", ":"))
    m_grp = dict(meta)
    m_grp[cplm_turnkey.W2_REPACK_META_KEY] = bad_grp_json
    m_grp[cplm_turnkey.W2_REPACK_SHA_META_KEY] = hashlib.sha256(bad_grp_json.encode("utf-8")).hexdigest()
    p_grp = tmp_path / "bad_grp.cplm.safetensors"
    p_grp.write_bytes(b"".join(cplm_turnkey.serialize_safetensors_parts(tensors, m_grp)))
    with pytest.raises(ValueError, match="had32_groups mismatch"):
        cplm_turnkey.verify_deployable_cplm_companion(p_grp, allowed_root=tmp_path)

    # 5. Tampered .w2.bin wire byte
    tampered_bin = tmp_path / "tampered.w2.bin"
    raw = bytearray(sidecar.read_bytes())
    raw[-1] ^= 0xFF
    tampered_bin.write_bytes(bytes(raw))
    with pytest.raises(ValueError, match="sidecar SHA-256 mismatch"):
        cplm_turnkey.verify_deployable_cplm_companion(out, allowed_root=tmp_path, w2_sidecar_path=tampered_bin)

    # 6. Path confinement refusal on CLI (error must not echo parent host path)
    outside = tmp_path.parent / "escape_secret.w2.bin"
    rc_esc = cplm_turnkey.main([
        "--emit-golden-deployable", str(tmp_path / "esc.cplm.safetensors"),
        "--allowed-root", str(tmp_path),
        "--emit-w2-repack-sidecar", str(outside),
    ])
    assert rc_esc == 2
    err_out = capsys.readouterr().err
    assert str(tmp_path.parent) not in err_out


# ===========================================================================
# Group B — Zero-mmap Streaming MoE Training-Log EVAL Step Trajectory Analyzer
# ===========================================================================

def _build_16_family_eval_log() -> str:
    fam_names = [f"fam_{i:02d}" for i in range(16)]
    step_specs = [
        (1500, 150_000_000, 12500.0, 300.0, 1.2500, 2.1000, 8.1662),
        (1750, 175_000_000, 12600.0, 350.0, 1.1800, 1.9800, 7.2427),
        (2000, 200_000_000, 12700.0, 400.0, 1.1300, 1.8900, 6.6194),
    ]
    lines: list[str] = []
    for idx, (step, tok, tps, wall, base_bpb, base_loss, base_ppl) in enumerate(step_specs):
        lines.append(
            f"step {step:5d}/20000 | seq=2048 | loss={base_loss:.4f} | ce={base_loss:.4f} | "
            f"lr_mult=1.0000 | ep=0 | tok={tok:,} | {tps:,.0f} tok/s | wall={wall:.1f}s"
        )
        fam_payload: dict[str, dict[str, Any]] = {}
        for fi, fname in enumerate(fam_names):
            # Exactly 11 of 16 families hit all-time lows at step 2000; 5 regress slightly vs 1750.
            if idx == 0:
                fbpb = round(base_bpb + fi * 0.01, 6)
            elif idx == 1:
                fbpb = round(base_bpb + fi * 0.01 - 0.05, 6)
            else:
                if fi < 11:
                    fbpb = round(base_bpb + fi * 0.01 - 0.09, 6)
                else:
                    fbpb = round(base_bpb + fi * 0.01 + 0.02, 6)
            fam_payload[fname] = {
                "val_loss": round(fbpb * 1.6, 6),
                "val_ppl": round(2.718281828 ** (fbpb * 1.6), 4),
                "val_tokens": 32768,
                "val_bpb": fbpb,
                "val_bytes": 120000,
            }
        ev = {
            "val_loss": base_loss,
            "val_ppl": base_ppl,
            "val_tokens": 524288,
            "val_bpb": base_bpb,
            "val_bytes": 1920000,
            "family_val_loss": fam_payload,
        }
        lines.append(f"  EVAL step {step} (wall={wall + 12.5:.1f}s): {ev!r}")

    # Inject malformed/executable-looking and oversized EVAL lines — must be safely rejected without eval().
    lines.append("  EVAL step 2010 (wall=420.0s): {'val_bpb': __import__('os').system('echo bad')}")
    huge_payload = "{'val_bpb': 1.0, 'pad': '" + ("x" * 70_000) + "'}"
    lines.append(f"  EVAL step 2020 (wall=425.0s): {huge_payload}")
    return "\n".join(lines) + "\n"


def test_eval_trajectory_16_family_cli_and_safety(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    log_file = tmp_path / "train_moe.log"
    log_file.write_text(_build_16_family_eval_log(), encoding="utf-8", newline="\n")

    rc_json = eval_trajectory.main([
        "--log", str(log_file),
        "--allowed-root", str(tmp_path),
        "--format", "json",
    ])
    assert rc_json == 0
    rep = json.loads(capsys.readouterr().out)
    assert rep["schema"] == "orrery_eval_trajectory_v1"
    assert rep["eval_count"] == 3
    assert rep["rejected_eval_lines"] == 2
    assert {r["reason"] for r in rep["rejected_eval_reasons"]} == {"malformed_dict_literal", "payload_too_large"}
    assert rep["tokens_per_step"] == 100_000
    assert rep["total_families"] == 16
    assert rep["families_at_all_time_low_count"] == 11

    p2000 = rep["eval_points"][-1]
    assert p2000["step"] == 2000
    assert p2000["estimated_tokens"] == 200_000_000
    assert p2000["delta_bpb_prev"] == pytest.approx(-0.05, abs=1e-6)
    assert p2000["delta_bpb_initial"] == pytest.approx(-0.12, abs=1e-6)
    assert p2000["bpb_per_1k_steps"] == pytest.approx(-0.2, abs=1e-6)
    assert p2000["bpb_per_100m_tokens"] == pytest.approx(-0.2, abs=1e-6)
    assert p2000["is_all_time_low"] is True
    assert "11/16 sub-families at all-time lows" in rep["headline"]

    assert rep["families"]["fam_00"]["at_all_time_low"] is True
    assert rep["families"]["fam_15"]["at_all_time_low"] is False
    assert rep["families"]["fam_15"]["best_step"] == 1750

    rc_txt = eval_trajectory.main([
        "--log", str(log_file),
        "--allowed-root", str(tmp_path),
        "--format", "text",
    ])
    assert rc_txt == 0
    txt_out = capsys.readouterr().out
    assert "EVAL step 2000" in txt_out
    assert "families_at_atl=11/16" in txt_out

    # Path confinement refusal
    outside = tmp_path.parent / "outside.log"
    rc_esc = eval_trajectory.main([
        "--log", str(outside),
        "--allowed-root", str(tmp_path),
    ])
    assert rc_esc == 2
    assert str(tmp_path.parent) not in capsys.readouterr().err


# ===========================================================================
# Group C — All 4 Wave-12 Orrery AST Orphans via Real Production Callers
# ===========================================================================

def test_wave12_orphan1_build_repo_topopack_manifest_cli_and_turnkey(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    repo_dir = tmp_path / "sample_repo"
    repo_dir.mkdir()
    (repo_dir / "base.ts").write_text("export const alphaKey = 42;\n", encoding="utf-8", newline="\n")
    (repo_dir / "consumer.ts").write_text(
        "import { alphaKey } from './base';\nexport const val = alphaKey + 1;\n",
        encoding="utf-8",
        newline="\n",
    )

    man_out = tmp_path / "manifest.json"
    tok_out = tmp_path / "tokens.bin"
    rc = repo_topopack.main([
        "--build-manifest", str(man_out),
        "--packed-tokens-out", str(tok_out),
        "--input-dir", str(repo_dir),
        "--allowed-root", str(tmp_path),
        "--order-policy", "language_aware",
        "--summary-format", "json",
    ])
    assert rc == 0
    out_doc = json.loads(capsys.readouterr().out)
    assert out_doc["schema"] == repo_topopack.REPO_TOPOPACK_MANIFEST_SCHEMA
    assert out_doc["order_policy"] == "language_aware"
    assert out_doc["file_count"] == 2
    assert man_out.is_file() and tok_out.is_file()
    assert str(tmp_path) not in json.dumps(out_doc)

    # Round-trip verify via CLI
    rc_v = repo_topopack.main([
        "--verify-manifest", str(man_out),
        "--packed-tokens", str(tok_out),
        "--allowed-root", str(tmp_path),
        "--order-policy", "language_aware",
        "--summary-format", "text",
    ])
    assert rc_v == 0
    assert "order_policy=language_aware" in capsys.readouterr().out

    # Turnkey build_turnkey_from_config optional topopack_build stage
    cfg_path = _make_turnkey_fixture_config(tmp_path, topopack_dir=repo_dir)
    tk_res = cplm_turnkey.build_turnkey_from_config(cfg_path, allowed_root=tmp_path)
    assert "topopack_build" in tk_res
    assert tk_res["topopack_build"]["schema"] == repo_topopack.REPO_TOPOPACK_MANIFEST_SCHEMA
    assert tk_res["topopack_build"]["order_policy"] == "language_aware"


def test_wave12_orphan2_maintain_ocp_fp8_weight_scale_cache_via_train_lm() -> None:
    model = torch.nn.Sequential(
        lowprec_training.OrreryFP8Linear.from_linear(
            torch.nn.Linear(16, 16, bias=False),
            recipe="tensorwise",
            fp8_enabled=True,
            cache_weight_scales=True,
        ),
        lowprec_training.OrreryFP8Linear.from_linear(
            torch.nn.Linear(16, 16, bias=False),
            recipe="tensorwise",
            fp8_enabled=True,
            cache_weight_scales=True,
        ),
    )
    stats = train_lm.run_ocp_fp8_cache_maintenance(
        model,
        force=True,
        verify_weight_scales=True,
        invalidate_on_mismatch=True,
    )
    assert stats["modules"] == 2
    assert stats["refreshed_layers"] == 2
    assert stats["scale_checked_layers"] == 2
    assert stats["scale_mismatch_layers"] == 0
    assert stats["invalidated_layers"] == 0

    # Corrupt one cached scale buffer and verify train_lm maintenance detects & invalidates it.
    with torch.no_grad():
        model[0]._buffers["_fp8_sw_buf"].mul_(4.0)
    bad = train_lm.run_ocp_fp8_cache_maintenance(
        model,
        force=False,
        verify_weight_scales=True,
        invalidate_on_mismatch=True,
    )
    assert bad["scale_mismatch_layers"] == 1
    assert bad["invalidated_layers"] == 2

    # Confirm train_lm wires --fp8-verify-weight-scales and run_ocp_fp8_cache_maintenance
    train_lm_src = (ROOT / "orrery" / "train_lm.py").read_text(encoding="utf-8")
    assert "--fp8-verify-weight-scales" in train_lm_src
    assert "run_ocp_fp8_cache_maintenance(" in train_lm_src


def test_wave12_orphan3_extract_diff_paths_via_episode_audit_cli(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    patch_ok = (
        "diff --git a/src/util.py b/src/util.py\n"
        "--- a/src/util.py\n"
        "+++ b/src/util.py\n"
        "@@ -1 +1 @@\n"
        "-def f(): return 0\n"
        "+def f(): return 1\n"
    )
    patch_bad = (
        "diff --git a/../../etc/passwd b/../../etc/passwd\n"
        "--- a/../../etc/passwd\n"
        "+++ b/../../etc/passwd\n"
        "@@ -1 +1 @@\n"
        "-root:x:0:0\n"
        "+hacked\n"
    )
    test_src = "def test_f():\n    assert f() == 1\n"
    test_sha = hashlib.sha256(test_src.encode("utf-8")).hexdigest()
    ep_patch = {
        "episode_id": "ep-patch-1",
        "failure_class": "test_failure",
        "prompt": "Fix f()",
        "failed_attempt": "def f(): return 0",
        "error_signal": "AssertionError: 0 != 1",
        "delta_diagnosis": "return 1 instead of 0",
        "repaired_attempt": patch_ok,
        "verification": {
            "command": "pytest test_util.py",
            "exit_code": 0,
            "tests_executed": 1,
            "tests_failed": 0,
            "test_files_after": {"test_util.py": test_sha},
        },
        "task_test_command": "pytest test_util.py",
        "task_test_files": {"test_util.py": test_sha},
        "task_test_sources": {"test_util.py": test_src},
        "task_editable_paths": ["src/util.py"],
        "repaired_files_after": {"src/util.py": "def f(): return 1\n"},
    }
    ep_traversal = dict(ep_patch, episode_id="ep-trav-2", repaired_attempt=patch_bad)
    ep_plain = dict(
        ep_patch,
        episode_id="ep-plain-3",
        repaired_attempt="def f(): return 1\n",
    )

    ep_file = tmp_path / "episodes.jsonl"
    ep_file.write_text(
        "\n".join(json.dumps(e) for e in (ep_patch, ep_traversal, ep_plain)) + "\n",
        encoding="utf-8",
        newline="\n",
    )

    rc = uac.main(["--audit-episodes", str(ep_file), "--allowed-root", str(tmp_path)])
    assert rc == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["schema"] == "orrery_episode_audit_summary_v1"
    assert summary["total"] == 3
    assert summary["accepted"] == 2
    assert summary["rejected"] == 1
    assert summary["patch_repair_count"] == 2
    assert summary["plain_repair_count"] == 1
    assert summary["total_diff_targets"] == 1

    by_id = {r["episode_id"]: r for r in summary["episodes"]}
    assert by_id["ep-patch-1"]["ok"] is True
    assert by_id["ep-patch-1"]["is_patch_repair"] is True
    assert by_id["ep-patch-1"]["diff_target_count"] == 1
    assert by_id["ep-patch-1"]["diff_targets"] == ["src/util.py"]
    assert by_id["ep-trav-2"]["ok"] is False
    assert by_id["ep-trav-2"]["is_patch_repair"] is True
    assert by_id["ep-trav-2"]["diff_target_count"] == 0
    assert by_id["ep-plain-3"]["ok"] is True
    assert by_id["ep-plain-3"]["is_patch_repair"] is False


def test_wave12_orphan4_resume_coordinator_anchor_via_sparseloco() -> None:
    model = torch.nn.Linear(4, 2, bias=False)
    with torch.no_grad():
        model.weight.fill_(1.0)
    coord = sparseloco.AsymmetricDiLoCoCoordinator(model, total_tokens=10_000)
    with torch.no_grad():
        model.weight.fill_(2.25)

    receipt = coord.resume_coordinator_anchor(model, checkpoint_id="ckpt-15p", global_tokens_seen=1200)
    assert receipt["schema"] == "orrery_diloco_anchor_refresh_receipt_v1"
    assert receipt["ok"] is True
    assert receipt["checkpoint_id"] == "ckpt-15p"
    assert receipt["refreshed_tensors"] == 1
    assert receipt["transport_stopped"] is True
    assert receipt["global_tokens_seen"] == 1200
    assert torch.allclose(coord.weights["weight"], torch.full((2, 4), 2.25))

    bad_model = torch.nn.Linear(5, 2, bias=False)
    with pytest.raises(ValueError, match="shape mismatch"):
        coord.resume_coordinator_anchor(bad_model, checkpoint_id="ckpt-bad")
    with pytest.raises(RuntimeError, match="admission refused"):
        coord.start_transport("127.0.0.1", 0, None)  # type: ignore[arg-type]

    # Confirm train_lm wires resume_coordinator_anchor before start_transport
    # and skips it when saved_coord_state already restored a mid-round round_anchor.
    train_lm_src = (ROOT / "orrery" / "train_lm.py").read_text(encoding="utf-8")
    idx_resume = train_lm_src.find("diloco_coord.resume_coordinator_anchor(")
    idx_start = train_lm_src.find("diloco_coord.start_transport(")
    assert idx_resume > 0 and idx_start > idx_resume
    assert 'isinstance(saved_coord_state.get("round_anchor"), Mapping)' in train_lm_src


def test_r1_diloco_preserves_mid_round_anchor_on_resume() -> None:
    model = torch.nn.Linear(4, 2, bias=False)
    with torch.no_grad():
        model.weight.fill_(1.0)
    coord = sparseloco.AsymmetricDiLoCoCoordinator(model, total_tokens=10_000)
    saved_mid_round = coord.state_dict(include_round_anchor=True)
    # Advance model weights mid-round so they diverge from the saved anchor.
    with torch.no_grad():
        model.weight.fill_(4.0)

    resumed_coord = sparseloco.AsymmetricDiLoCoCoordinator(model, total_tokens=10_000)
    resumed_coord.load_state_dict(saved_mid_round, model=model)
    # Guard matching train_lm.py: must NOT overwrite restored round_anchor with mid-round model weights.
    has_round_anchor = isinstance(saved_mid_round, dict) and isinstance(saved_mid_round.get("round_anchor"), dict)
    assert has_round_anchor is True
    assert torch.allclose(resumed_coord.weights["weight"], torch.full((2, 4), 1.0))

    # Without round_anchor, resume_coordinator_anchor refreshes anchor to model weights.
    saved_no_anchor = coord.state_dict(include_round_anchor=False)
    assert "round_anchor" not in saved_no_anchor
    rec = resumed_coord.resume_coordinator_anchor(model, checkpoint_id="ckpt-boundary")
    assert rec["ok"] is True
    assert torch.allclose(resumed_coord.weights["weight"], torch.full((2, 4), 4.0))


def test_r1_uac_non_string_repaired_attempt_fails_closed(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    ep_null = {
        "episode_id": "ep-null",
        "failure_class": "test_failure",
        "prompt": "Fix it",
        "failed_attempt": "x = 0",
        "error_signal": "err",
        "delta_diagnosis": "diag",
        "repaired_attempt": None,
        "verification": {"command": "pytest", "exit_code": 0, "tests_executed": 1, "tests_failed": 0},
    }
    ep_int = dict(ep_null, episode_id="ep-int", repaired_attempt=123)
    ep_file = tmp_path / "bad_types.jsonl"
    ep_file.write_text(
        json.dumps(ep_null) + "\n" + json.dumps(ep_int) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    rc = uac.main(["--audit-episodes", str(ep_file), "--allowed-root", str(tmp_path)])
    assert rc == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["total"] == 2
    assert summary["accepted"] == 0
    assert summary["rejected"] == 2
    assert all(not r["ok"] for r in summary["episodes"])

    # Also verify direct summarize_consolidated_episodes guard with non-string field.
    bad_ep = uac.FailureRepairEpisode(
        episode_id="ep-direct-bad",
        failure_class="test_failure",
        prompt="p",
        failed_attempt="f",
        error_signal="e",
        delta_diagnosis="d",
        repaired_attempt=123,  # type: ignore[arg-type]
        verification=uac.VerificationReceipt(command="pytest", exit_code=0, tests_executed=1, tests_failed=0),
    )
    direct = uac.summarize_consolidated_episodes([bad_ep])
    assert direct["rejected"] == 1
    assert direct["episodes"][0]["reason"] == "bad_repaired_attempt_type"


def test_r1_eval_trajectory_linear_time_and_multispace_oversized() -> None:
    import time

    adv_line = "step 1/2 | seq=3 | " * 2500  # ~47,500 chars
    t0 = time.perf_counter()
    rep = eval_trajectory.analyze_eval_trajectory_lines([adv_line])
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert elapsed_ms < 50.0, f"Adversarial line took {elapsed_ms:.2f} ms (expected < 50 ms)"
    assert rep["eval_count"] == 0

    # Adversarial whitespace-before-newline EVAL prefix must run in linear time (< 20 ms, zero regex).
    adv_eval = "EVAL step 1 (wall=1.0s):" + (" " * 20_000) + "\na\nb"
    t1 = time.perf_counter()
    rep_ev = eval_trajectory.analyze_eval_trajectory_lines([adv_eval])
    ev_ms = (time.perf_counter() - t1) * 1000.0
    assert ev_ms < 20.0, f"Adversarial EVAL prefix took {ev_ms:.2f} ms (expected < 20 ms)"
    assert rep_ev["eval_count"] == 0

    # Multi-space oversized EVAL   step line must be counted as rejected.
    huge_eval = "  EVAL   step 999 (wall=10.0s): {'val_bpb': 1.0, 'x': '" + ("a" * 140_000) + "'}"
    rep_ov = eval_trajectory.analyze_eval_trajectory_lines([huge_eval])
    assert rep_ov["rejected_eval_lines"] == 1
    assert rep_ov["rejected_eval_reasons"][0]["reason"] == "line_too_large"

    # Tied val_bpb keeps overall is_all_time_low consistent with per-family at_all_time_low.
    tied_lines = [
        "  EVAL step 10 (wall=1.0s): {'val_bpb': 1.2, 'family_val_loss': {'a': {'val_bpb': 1.2}}}",
        "  EVAL step 20 (wall=2.0s): {'val_bpb': 1.2, 'family_val_loss': {'a': {'val_bpb': 1.2}}}",
    ]
    rep_tied = eval_trajectory.analyze_eval_trajectory_lines(tied_lines)
    assert rep_tied["eval_points"][1]["is_all_time_low"] is True
    assert rep_tied["families"]["a"]["at_all_time_low"] is True


def test_r1_turnkey_w2_requires_root_and_respects_config_format(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # 1. Explicit allowed_root required when emitting W2 sidecar.
    with pytest.raises(ValueError, match="allowed_root is required"):
        cplm_turnkey.build_turnkey_cplm_companion(
            output_path=tmp_path / "no_root.cplm.safetensors",
            tokenizer_vocab={"<pad>": 0, "a": 1, "b": 2, "<|file_sep|>": 15},
            tokenizer_sha256="0" * 64,
            train_tokens=[1, 2, 3, 4, 15] * 4,
            features_10f=np.ones((4, 10)),
            base_p=np.full(4, 0.5),
            base_outside=np.full(4, 0.1),
            lex_p_y=np.full(4, 0.2),
            lex_active_mass=np.ones(4),
            tree2_features_16f=np.ones((4, 16)),
            tree2_labels=np.zeros((4, 2)),
            w2_repack_sidecar_path=tmp_path / "orphan.w2.bin",
            allowed_root=None,
        )

    # 2. build_turnkey_from_config & CLI respect cfg["w2_repack_format"] == "q4_0" when not overridden.
    cfg_path = _make_turnkey_fixture_config(tmp_path)
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    cfg["w2_repack_format"] = "q4_0"
    cfg_path.write_text(json.dumps(cfg, indent=2), encoding="utf-8", newline="\n")
    sidecar = tmp_path / "cfg_q4.w2.bin"
    rc = cplm_turnkey.main([
        "--config", str(cfg_path),
        "--allowed-root", str(tmp_path),
        "--emit-w2-repack-sidecar", str(sidecar),
    ])
    assert rc == 0
    out_doc = json.loads(capsys.readouterr().out)
    assert out_doc["w2_repack_receipt"]["format"] == "q4_0"

    # 3. repo_topopack CLI stderr must not leak raw host paths on error.
    bad_root = tmp_path / "does_not_exist_root"
    rc_tp = repo_topopack.main([
        "--allowed-root", str(bad_root),
        "--build-manifest", str(tmp_path / "m.json"),
        "--packed-tokens-out", str(tmp_path / "t.bin"),
        "--input-dir", str(tmp_path),
    ])
    assert rc_tp == 2
    assert str(tmp_path) not in capsys.readouterr().err
