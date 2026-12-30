"""Wave-15R tests for Krilliac/Orrery-Coder (zero mmap, zero GPU, zero regex in eval_trajectory).

Covers:
  - Case-normalized Windows root confinement in cplm_turnkey and w2_repack
    (lowercase / mixed-case drive & directory casing inside allowed_root),
    plus outside-root / '..' / NUL fail-closed rejections.
  - Byte-for-byte .w2.bin.receipt.json integrity cross-verification in
    verify_deployable_cplm_companion (closed 10-key schema, duplicate keys,
    receipt_sha256, mode, blocks, packed_bytes, packed_sha256, output_bin_name,
    missing receipt under require_w2_bundle=True vs False).
  - eval_trajectory per-sub-family atl_streak / steps_since_atl, top-level
    max_family_atl_streak / active_atl_families, compare_eval_trajectories
    checkpoint_anneal_projection (82% trigger tokens/steps/seconds & all 4
    recommended_checkpoint_action values), markdown/text formatting, zero `re`
    imports, and read-only dogfood on C:\\OrreryRuns\\moe\\logs\\e2_agents_run.log.
  - All 4 Wave-14 AST orphans wired into production callers:
      1. lazy_tree2_codes
      2. lazy_tree2_actions
      3. dispatch_lazy_tree2
         -> cplm_turnkey.evaluate_turnkey_lazy_tree2_policy
            (+ verify_deployable_cplm_companion(..., evaluate_lazy_policy=True))
      4. calibration_warnings
         -> quant_gate_protocol.summarize_quant_gate_calibration
            & quant_gate_protocol.validate_quant_gate_receipt
"""
from __future__ import annotations

import ast
import hashlib
import json
import os
import sys
from pathlib import Path
from types import MappingProxyType
from typing import Any

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from orrery import (  # noqa: E402
    cplm_lexical,
    cplm_turnkey,
    eval_trajectory,
    quant_gate_protocol,
    w2_repack,
)

E2_LOG_PATH = Path(r"C:\OrreryRuns\moe\logs\e2_agents_run.log")


# ===========================================================================
# Shared fixtures & helpers
# ===========================================================================

@pytest.fixture(autouse=True)
def _zero_mmap_audit_hook() -> Any:
    """Fail immediately if any code under test invokes mmap during Wave-15R tests."""
    active = [True]
    events: list[str] = []

    def _hook(event: str, _args: tuple[Any, ...]) -> None:
        if active[0] and "mmap" in event.lower():
            events.append(event)

    sys.addaudithook(_hook)
    yield events
    active[0] = False
    assert events == [], f"Forbidden mmap audit event(s) observed: {events}"


def _flip_case(path_str: str) -> str:
    """Flip drive letter and directory segment casing to simulate non-canonical Windows paths."""
    out_chars: list[str] = []
    toggle = True
    for ch in path_str:
        if ch.isalpha():
            out_chars.append(ch.upper() if toggle else ch.lower())
            toggle = not toggle
        else:
            out_chars.append(ch)
    return "".join(out_chars)


def _resign_w2_receipt(doc: dict[str, Any]) -> dict[str, Any]:
    body = {k: v for k, v in doc.items() if k != "receipt_sha256"}
    out = dict(body)
    out["receipt_sha256"] = hashlib.sha256(
        json.dumps(body, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    ).hexdigest()
    return out


def _make_deployable_lazy_companion(
    out_path: Path,
    *,
    allowed_root: Path,
    seed: int = 23,
    dim: int = 64,
    vocab_size: int = 128,
    sep_token_id: int = 15,
    top_k: int = 16,
    with_lazy: bool = True,
    with_budget: bool = True,
) -> dict[str, Any]:
    rng = np.random.default_rng(int(seed))
    eff_hidden = dim * 2
    tok_vocab: dict[str, int] = {
        "<pad>": 0,
        "<unk>": 1,
        "<bos>": 2,
        "alpha": 3,
        "beta": 4,
        "gamma": 5,
        "delta": 6,
        "def": 7,
        "return": 8,
        "run": 9,
        "running": 10,
        "play": 11,
        "playing": 12,
        "build": 13,
        "building": 14,
        "<|file_sep|>": sep_token_id,
    }
    tok_sha = hashlib.sha256(
        json.dumps(
            {"schema": "orrery-w15r-tok-v1", "seed": seed, "vocab": tok_vocab},
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()
    train_tokens = [3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, sep_token_id] * 24

    n_rows = 96
    f10 = rng.normal(0.0, 0.35, size=(n_rows, 10)).astype(np.float64)
    f10[:, 0] = 1.0
    base_p = rng.uniform(0.05, 0.55, size=n_rows)
    base_out = rng.uniform(0.05, 0.35, size=n_rows)
    lex_p = rng.uniform(0.05, 0.65, size=n_rows)
    lex_act = np.ones(n_rows, dtype=np.float64)
    t2_f16 = rng.normal(0.0, 0.35, size=(n_rows, 16)).astype(np.float64)
    t2_f16[:, 0] = 1.0
    t2_labels = rng.integers(0, 2, size=(n_rows, 2)).astype(np.float64)

    rg10 = cplm_lexical.fit_contextual_richgate_10f_noc3(
        f10,
        base_p=base_p,
        base_outside=base_out,
        lex_p_y=lex_p,
        lex_active_mass=lex_act,
    )
    cue = np.ones(n_rows, dtype=np.float64)
    top = rng.uniform(0.5, 0.95, size=n_rows)
    decl_p_y = np.minimum(top, rng.uniform(0.1, 0.8, size=n_rows))
    decl_obj = cplm_turnkey.fit_turnkey_decl(
        rg10,
        f10,
        cue,
        top,
        decl_p_y,
        min_positive=16,
        base_p=base_p,
        base_outside=base_out,
        lex_p_y=lex_p,
        lex_active_mass=lex_act,
    )
    decl_doc = cplm_lexical.validate_richgate_12f_decl_receipt(
        decl_obj.to_receipt_dict() if hasattr(decl_obj, "to_receipt_dict") else decl_obj
    )

    budget_doc = None
    if with_budget:
        p9 = rng.normal(0.0, 0.25, size=(n_rows, 9)).astype(np.float64)
        p9[:, 0] = 1.0
        s3 = rng.normal(0.0, 0.25, size=(n_rows, 3)).astype(np.float64)
        c9 = rng.normal(0.0, 0.25, size=(n_rows, 9)).astype(np.float64)
        c9[:, 0] = 1.0
        gh = rng.integers(0, 2, size=(n_rows, 3)).astype(np.float64)
        sh = rng.integers(0, 2, size=(n_rows, 3)).astype(np.float64)
        budget_doc = cplm_lexical.validate_tree2_budget_controller_receipt(
            cplm_lexical.fit_tree2_budget_controller(
                p9,
                s3,
                c9,
                greedy_hits=gh,
                stochastic_hits=sh,
                target_schema=cplm_lexical.CONTEXTUAL_RICHGATE_10F_NOC3_SCHEMA,
                greedy_dynamic_opt_in=False,
            )
        )

    lazy_tables = None
    lazy_counts = None
    if with_lazy:
        buckets = np.arange(66, dtype=np.int64)
        # Span low/mid/high survival probabilities so all 3 actions (0/1/2) are exercised.
        p_g = np.linspace(0.02, 0.98, 66)
        c_g = np.linspace(0.05, 0.95, 66)
        p_t = np.linspace(0.01, 0.96, 66)
        c_t = np.linspace(0.05, 0.95, 66)
        lazy_tables = {
            "greedy": cplm_turnkey.fit_lazy_tree2(buckets, p_g, c_g),
            "T0.8": cplm_turnkey.fit_lazy_tree2(buckets, p_t, c_t),
        }
        lazy_counts = [10] * 66

    def _f32_bytes(
        shape: tuple[int, ...], *, fill: float | None = None, scale: float = 0.02
    ) -> tuple[str, tuple[int, ...], bytes]:
        arr = np.full(shape, fill, dtype="<f4") if fill is not None else rng.normal(0.0, scale, size=shape).astype("<f4")
        return ("F32", shape, arr.tobytes())

    gate_in = cplm_lexical.cplm_novel_lex_gate_in_features(
        use_dirichlet_backoff=False,
        use_mkn_backoff=True,
        use_skip_bigram=True,
        use_rich_lex_gate=True,
    )
    head_tensors: dict[str, tuple[str, tuple[int, ...], bytes]] = {
        "cplm_head.q_sym_proj.weight": _f32_bytes((dim, eff_hidden)),
        "cplm_head.k_sym_proj.weight": _f32_bytes((dim, eff_hidden)),
        "cplm_head.q_sym_norm.weight": _f32_bytes((dim,), fill=1.0),
        "cplm_head.k_sym_norm.weight": _f32_bytes((dim,), fill=1.0),
        "cplm_head.w_copy_sym": _f32_bytes((eff_hidden,)),
        "cplm_head.copy_sym_bias": _f32_bytes((1,), fill=0.0),
        "cplm_head.k_sym_sink": _f32_bytes((dim,)),
        "cplm_head.sink_sym_bias": _f32_bytes((1,), fill=0.0),
        "cplm_head.q_ind_proj.weight": _f32_bytes((dim, eff_hidden)),
        "cplm_head.k_ind_proj.weight": _f32_bytes((dim, eff_hidden)),
        "cplm_head.q_ind_norm.weight": _f32_bytes((dim,), fill=1.0),
        "cplm_head.k_ind_norm.weight": _f32_bytes((dim,), fill=1.0),
        "cplm_head.w_copy_ind": _f32_bytes((eff_hidden,)),
        "cplm_head.copy_ind_bias": _f32_bytes((1,), fill=0.0),
        "cplm_head.k_ind_sink": _f32_bytes((dim,)),
        "cplm_head.sink_ind_bias": _f32_bytes((1,), fill=0.0),
        "cplm_head.sink_ind_len_scale": _f32_bytes((1,), fill=0.0),
        "cplm_head.ssmax_ind": _f32_bytes((1,), fill=0.0),
        "cplm_head.sfx_weights": _f32_bytes((3,), fill=0.0),
        "cplm_head.raw_recency": _f32_bytes((1,), fill=0.0),
        "cplm_head.router_gate_prior": _f32_bytes((10, 2), fill=0.0),
        "cplm_head.router_gate_fc1.weight": _f32_bytes((16, 10)),
        "cplm_head.router_gate_fc1.bias": _f32_bytes((16,), fill=0.0),
        "cplm_head.router_gate_fc2.weight": _f32_bytes((2, 16)),
        "cplm_head.novel_lex_gate_proj.weight": _f32_bytes((1, gate_in)),
        "cplm_head.novel_lex_gate_proj.bias": _f32_bytes((1,), fill=-3.89182),
        "cplm_head.raw_beta_skip": _f32_bytes((1,), fill=0.0),
        "cplm_head.morph_gate_proj.weight": _f32_bytes((1, 14)),
        "cplm_head.morph_gate_proj.bias": _f32_bytes((1,), fill=-3.5),
    }
    head_meta: dict[str, str] = {
        "orrery_cplm_dim": str(dim),
        "orrery_cplm_vocab_size": str(vocab_size),
        "orrery_cplm_lex_vocab_size": str(vocab_size),
        "orrery_cplm_use_induction": "1",
        "orrery_cplm_use_uncertainty_gate": "1",
        "orrery_cplm_use_novel_lexical_mem": "1",
        "orrery_cplm_use_dirichlet_backoff": "0",
        "orrery_cplm_use_mkn_backoff": "1",
        "orrery_cplm_use_skip_bigram": "1",
        "orrery_cplm_use_rich_lex_gate": "1",
        "orrery_cplm_use_subword_morphology": "1",
        "orrery_cplm_lex_format": "rans_v1",
        "orrery_cplm_lex_score_encoding": "mkn_u16_v1",
        "orrery_cplm_lexical_top_k": str(top_k),
        "orrery_bos_token_id": str(sep_token_id),
    }

    return cplm_turnkey.build_turnkey_cplm_companion(
        output_path=out_path,
        tokenizer_vocab=tok_vocab,
        tokenizer_sha256=tok_sha,
        train_tokens=train_tokens,
        features_10f=f10,
        base_p=base_p,
        base_outside=base_out,
        lex_p_y=lex_p,
        lex_active_mass=lex_act,
        tree2_features_16f=t2_f16,
        tree2_labels=t2_labels,
        head_tensors=head_tensors,
        head_metadata=head_meta,
        richgate_12f_decl_doc=decl_doc,
        tree2_budget_doc=budget_doc,
        lazy_tables=lazy_tables,
        lazy_counts=lazy_counts,
        companion_mode="deployable",
        require_deployable_head=True,
        allowed_root=allowed_root,
        vocab_size=vocab_size,
        sep_token_id=sep_token_id,
        top_k=top_k,
    )


# ===========================================================================
# Section 1 — Case-Normalized Windows Root Confinement & Sidecar Receipt Check
# ===========================================================================

@pytest.mark.skipif(os.name != "nt", reason="case-insensitive NTFS confinement test")
@pytest.mark.parametrize("w2_format", ("pq2_0", "q4_0"))
def test_case_variant_windows_confinement_bundle_and_w2_repack(
    tmp_path: Path, w2_format: str
) -> None:
    root_dir = tmp_path / "MixedCaseRoot"
    root_dir.mkdir()
    root_upper = str(root_dir)
    root_lower = root_upper.lower()
    child_mixed = _flip_case(str(root_dir / "SubBundle"))

    # 1. output_dir == allowed_root.lower()
    res_eq = cplm_turnkey.emit_and_verify_golden_w2_cplm_bundle(
        root_lower,
        allowed_root=root_upper,
        w2_repack_format=w2_format,
        blocks=4,
        seed=19,
    )
    assert res_eq["verified"] is True
    assert res_eq["w2_sidecar_receipt_verified"] is True
    assert isinstance(res_eq["w2_sidecar_receipt_sha256"], str)
    assert len(res_eq["w2_sidecar_receipt_sha256"]) == 64

    # 2. output_dir == mixed-case child directory
    res_sub = cplm_turnkey.emit_and_verify_golden_w2_cplm_bundle(
        child_mixed,
        allowed_root=root_upper,
        w2_repack_format=w2_format,
        blocks=4,
        seed=29,
    )
    assert res_sub["verified"] is True
    assert res_sub["w2_sidecar_receipt_verified"] is True

    # 3. verify_deployable_cplm_companion with flipped-case paths
    comp_path = Path(child_mixed) / res_sub["companion_basename"]
    sidecar_path = Path(child_mixed) / res_sub["w2_sidecar_basename"]
    ver = cplm_turnkey.verify_deployable_cplm_companion(
        str(comp_path).lower(),
        allowed_root=root_upper,
        w2_sidecar_path=_flip_case(str(sidecar_path)),
        require_all_receipts=True,
        require_w2_bundle=True,
    )
    assert ver["w2_bundle"]["w2_sidecar_receipt_verified"] is True
    assert ver["w2_bundle"]["w2_sidecar_receipt_sha256"] == res_sub["w2_sidecar_receipt_sha256"]

    # 4. w2_repack direct case-variant export + verify
    mode_short = "pq2" if w2_format == "pq2_0" else "q4"
    elems = w2_repack.W2_PQ2_ELEMENTS if mode_short == "pq2" else w2_repack.W2_Q4_ELEMENTS
    arr = np.random.default_rng(7).normal(0.0, 0.2, size=(2, elems)).astype(np.float32)
    bin_mixed = _flip_case(str(root_dir / f"case_{mode_short}.w2.bin"))
    rec_lower = str(root_dir / f"case_{mode_short}.w2.bin.receipt.json").lower()
    exp = w2_repack.export_w2_repack_fixture(
        bin_mixed, arr, mode=mode_short, allowed_root=root_upper, receipt_json=rec_lower
    )
    vr = w2_repack.verify_w2_repack_fixture(
        str(root_dir / f"case_{mode_short}.w2.bin").lower(),
        _flip_case(rec_lower),
        allowed_root=root_upper,
    )
    assert vr["valid"] is True
    assert vr["receipt_sha256"] == exp["receipt_sha256"]
    assert vr["output_bin_name"] == exp["output_bin_name"]

    # 5. Verify exact NTFS mixed casing is preserved on disk (both new and overwritten files/dirs).
    exact_sub = root_dir / "BundleSubDir"
    res_cased = cplm_turnkey.emit_and_verify_golden_w2_cplm_bundle(
        str(exact_sub),
        allowed_root=root_lower,
        w2_repack_format=w2_format,
        blocks=2,
        seed=37,
    )
    assert res_cased["verified"] is True
    assert "BundleSubDir" in os.listdir(root_dir)
    assert res_cased["w2_sidecar_basename"] in os.listdir(exact_sub)
    assert res_cased["w2_sidecar_receipt_basename"] in os.listdir(exact_sub)

    mixed_bin_name = f"MixedCase_{mode_short}.w2.bin"
    mixed_bin_path = exact_sub / mixed_bin_name
    mixed_rec_path = exact_sub / f"{mixed_bin_name}.receipt.json"
    exp_mixed = w2_repack.export_w2_repack_fixture(
        str(mixed_bin_path), arr, mode=mode_short, allowed_root=root_lower, receipt_json=str(mixed_rec_path)
    )
    assert mixed_bin_name in os.listdir(exact_sub)
    assert exp_mixed["output_bin_name"] == mixed_bin_name

    # Overwriting an existing mixed-case file preserves its on-disk casing even when called lowercase.
    existing_name = f"ExistingMixed_{mode_short}.w2.bin"
    existing_path = exact_sub / existing_name
    existing_rec = exact_sub / f"{existing_name}.receipt.json"
    w2_repack.export_w2_repack_fixture(
        str(existing_path), arr, mode=mode_short, allowed_root=root_upper, receipt_json=str(existing_rec)
    )
    exp_over = w2_repack.export_w2_repack_fixture(
        str(existing_path).lower(), arr, mode=mode_short, allowed_root=root_lower, receipt_json=str(existing_rec).lower()
    )
    assert existing_name in os.listdir(exact_sub)
    assert exp_over["output_bin_name"] == existing_name


def test_confinement_rejects_escape_dotdot_and_nul(tmp_path: Path) -> None:
    root_dir = tmp_path / "confined"
    root_dir.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()

    # Outside root
    with pytest.raises(ValueError, match="escapes allowed_root"):
        cplm_turnkey.emit_and_verify_golden_w2_cplm_bundle(
            outside, allowed_root=root_dir, w2_repack_format="pq2_0", blocks=2
        )
    # '..' traversal
    with pytest.raises(ValueError, match="Parent traversal"):
        cplm_turnkey.emit_and_verify_golden_w2_cplm_bundle(
            str(root_dir / ".." / "outside"), allowed_root=root_dir, w2_repack_format="pq2_0", blocks=2
        )
    # NUL byte
    with pytest.raises(ValueError, match="NUL byte"):
        cplm_turnkey.emit_and_verify_golden_w2_cplm_bundle(
            str(root_dir) + "\x00bad", allowed_root=root_dir, w2_repack_format="pq2_0", blocks=2
        )

    # w2_repack rejects outside / '..' / NUL
    arr = np.zeros((1, w2_repack.W2_Q4_ELEMENTS), dtype=np.float32)
    with pytest.raises(ValueError, match="escapes allowed_root"):
        w2_repack.export_w2_repack_fixture(outside / "x.bin", arr, mode="q4", allowed_root=root_dir)
    with pytest.raises(ValueError, match="Parent traversal"):
        w2_repack.export_w2_repack_fixture(str(root_dir / ".." / "x.bin"), arr, mode="q4", allowed_root=root_dir)
    with pytest.raises(ValueError, match="NUL byte"):
        w2_repack.export_w2_repack_fixture(str(root_dir / "x\x00.bin"), arr, mode="q4", allowed_root=root_dir)


def test_w2_sidecar_receipt_tamper_and_missing_fail_closed(tmp_path: Path) -> None:
    bundle_dir = tmp_path / "bundle"
    receipt = cplm_turnkey.emit_and_verify_golden_w2_cplm_bundle(
        bundle_dir, allowed_root=tmp_path, w2_repack_format="pq2_0", blocks=4, seed=55
    )
    comp = bundle_dir / receipt["companion_basename"]
    sidecar = bundle_dir / receipt["w2_sidecar_basename"]
    sidecar_rec = bundle_dir / receipt["w2_sidecar_receipt_basename"]
    orig_doc = json.loads(sidecar_rec.read_text(encoding="utf-8"))

    # 1. Tampered packed_sha256 (even re-signed with valid receipt_sha256)
    bad_sha = _resign_w2_receipt(dict(orig_doc, packed_sha256="0" * 64))
    sidecar_rec.write_text(json.dumps(bad_sha), encoding="utf-8")
    with pytest.raises(ValueError, match="packed_sha256 mismatch"):
        cplm_turnkey.verify_deployable_cplm_companion(comp, allowed_root=tmp_path, require_w2_bundle=True)
    with pytest.raises(ValueError, match="packed_sha256 mismatch"):
        cplm_turnkey.verify_deployable_cplm_companion(
            comp, allowed_root=tmp_path, w2_sidecar_path=sidecar, require_w2_bundle=False
        )

    # 2. Tampered blocks (re-signed)
    bad_blocks = _resign_w2_receipt(dict(orig_doc, blocks=orig_doc["blocks"] + 1))
    sidecar_rec.write_text(json.dumps(bad_blocks), encoding="utf-8")
    with pytest.raises(ValueError, match="blocks \\* bytes_per_block"):
        cplm_turnkey.verify_deployable_cplm_companion(comp, allowed_root=tmp_path, require_w2_bundle=True)

    # 3. Tampered output_bin_name (re-signed)
    bad_name = _resign_w2_receipt(dict(orig_doc, output_bin_name="other_name.w2.bin"))
    sidecar_rec.write_text(json.dumps(bad_name), encoding="utf-8")
    with pytest.raises(ValueError, match="output_bin_name mismatch"):
        cplm_turnkey.verify_deployable_cplm_companion(comp, allowed_root=tmp_path, require_w2_bundle=True)

    # 4. Tampered mode (re-signed)
    bad_mode = _resign_w2_receipt(dict(orig_doc, mode="q4"))
    sidecar_rec.write_text(json.dumps(bad_mode), encoding="utf-8")
    with pytest.raises(ValueError, match="blocks \\* bytes_per_block|mode mismatch"):
        cplm_turnkey.verify_deployable_cplm_companion(comp, allowed_root=tmp_path, require_w2_bundle=True)

    # 5. Tampered receipt_sha256
    bad_rec_sha = dict(orig_doc, receipt_sha256="f" * 64)
    sidecar_rec.write_text(json.dumps(bad_rec_sha), encoding="utf-8")
    with pytest.raises(ValueError, match="receipt_sha256 mismatch"):
        cplm_turnkey.verify_deployable_cplm_companion(comp, allowed_root=tmp_path, require_w2_bundle=True)

    # 6. Duplicate JSON key
    raw_orig = json.dumps(orig_doc, sort_keys=True, separators=(",", ":"))
    dup_raw = raw_orig[:-1] + ',"blocks":4}'
    sidecar_rec.write_text(dup_raw, encoding="utf-8")
    with pytest.raises(ValueError, match="Duplicate JSON key"):
        cplm_turnkey.verify_deployable_cplm_companion(comp, allowed_root=tmp_path, require_w2_bundle=True)

    # 7. Closed 10-key schema violation (extra unexpected key, re-signed)
    extra_key_doc = _resign_w2_receipt(dict(orig_doc, extra_field="unexpected"))
    sidecar_rec.write_text(json.dumps(extra_key_doc), encoding="utf-8")
    with pytest.raises(ValueError, match="10-key closed schema"):
        cplm_turnkey.verify_deployable_cplm_companion(comp, allowed_root=tmp_path, require_w2_bundle=True)

    # 8. Missing .receipt.json under require_w2_bundle=True fails closed; False allows & flags False
    sidecar_rec.unlink()
    with pytest.raises(ValueError, match="Required W2 repack sidecar receipt JSON missing inside allowed_root"):
        cplm_turnkey.verify_deployable_cplm_companion(comp, allowed_root=tmp_path, require_w2_bundle=True)

    ver_opt = cplm_turnkey.verify_deployable_cplm_companion(
        comp, allowed_root=tmp_path, w2_sidecar_path=sidecar, require_w2_bundle=False
    )
    assert ver_opt["w2_bundle"]["w2_bundle_verified"] is True
    assert ver_opt["w2_bundle"]["w2_sidecar_receipt_verified"] is False
    assert ver_opt["w2_bundle"]["w2_sidecar_receipt_sha256"] is None


# ===========================================================================
# Section 2 — eval_trajectory ATL Streaks, Projections & E2 Read-Only Dogfood
# ===========================================================================

def test_eval_trajectory_zero_re_and_atl_streaks_and_projection() -> None:
    src = (ROOT / "orrery" / "eval_trajectory.py").read_text(encoding="utf-8")
    tree = ast.parse(src, filename="orrery/eval_trajectory.py")
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name != "re" and not alias.name.startswith("re.")
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            assert mod != "re" and not mod.startswith("re.")
    assert "re" not in eval_trajectory.__dict__

    def _log_lines(bpbs: list[tuple[int, float, dict[str, float]]], *, tok_per_step: int, tok_per_s: float) -> list[str]:
        out: list[str] = []
        for step, bpb, fams in bpbs:
            tok = step * tok_per_step
            out.append(f"step {step}/10000 | seq=4096 | lr=1e-4 | tok={tok} | {tok_per_s:.1f} tok/s | wall={step * 2.0:.1f}s")
            fam_dict = {k: {"val_bpb": v, "val_loss": v * 0.7, "val_ppl": 2.0 ** v} for k, v in fams.items()}
            payload = {"val_bpb": bpb, "val_loss": bpb * 0.7, "val_ppl": 2.0 ** bpb, "family_val_loss": fam_dict}
            out.append(f"EVAL step {step} (wall={step * 2.0:.1f}s): {payload!r}")
        return out

    # Hold run: sub-family alpha hits 3 consecutive ATLs; beta bounces at step 300.
    hold_rep = eval_trajectory.analyze_eval_trajectory_lines(
        _log_lines(
            [
                (100, 1.20, {"alpha": 1.30, "beta": 1.20}),
                (200, 1.15, {"alpha": 1.25, "beta": 1.10}),
                (300, 1.10, {"alpha": 1.18, "beta": 1.15}),
            ],
            tok_per_step=1_000_000,
            tok_per_s=25_000.0,
        )
    )
    assert hold_rep["families"]["alpha"]["atl_streak"] == 3
    assert hold_rep["families"]["alpha"]["steps_since_atl"] == 0
    assert hold_rep["families"]["beta"]["atl_streak"] == 0
    assert hold_rep["families"]["beta"]["steps_since_atl"] == 100
    assert hold_rep["max_family_atl_streak"] == 3
    assert hold_rep["active_atl_families"] == ["alpha"]

    # Approaching run: 76% of 1B target tokens
    approaching_rep = eval_trajectory.analyze_eval_trajectory_lines(
        _log_lines(
            [
                (700, 1.05, {"alpha": 1.05}),
                (730, 1.02, {"alpha": 1.02}),
                (760, 0.99, {"alpha": 0.99}),
            ],
            tok_per_step=1_000_000,
            tok_per_s=50_000.0,
        )
    )
    # Ready run: 85% of 1B target tokens
    ready_rep = eval_trajectory.analyze_eval_trajectory_lines(
        _log_lines(
            [
                (800, 0.95, {"alpha": 0.95}),
                (825, 0.94, {"alpha": 0.94}),
                (850, 0.93, {"alpha": 0.93}),
            ],
            tok_per_step=1_000_000,
            tok_per_s=50_000.0,
        )
    )
    # Insufficient evals run: 2 eval points
    insuff_rep = eval_trajectory.analyze_eval_trajectory_lines(
        _log_lines(
            [
                (100, 1.30, {"alpha": 1.30}),
                (200, 1.25, {"alpha": 1.25}),
            ],
            tok_per_step=1_000_000,
            tok_per_s=25_000.0,
        )
    )

    comp = eval_trajectory.compare_eval_trajectories(
        {
            "hold": hold_rep,
            "approaching": approaching_rep,
            "ready": ready_rep,
            "insuff": insuff_rep,
        },
        target_tokens=1_000_000_000,
        anneal_start_fraction=0.82,
    )

    p_hold = comp["runs"]["hold"]["anneal_readiness"]["checkpoint_anneal_projection"]
    assert p_hold["anneal_start_fraction"] == 0.82
    assert p_hold["anneal_trigger_tokens"] == 820_000_000
    assert p_hold["tokens_to_anneal_window"] == 520_000_000
    assert p_hold["steps_to_anneal_window"] == 520
    assert p_hold["estimated_seconds_to_anneal_window"] == 20_800.0
    assert p_hold["max_family_atl_streak"] == 3
    assert p_hold["active_atl_families"] == ["alpha"]
    assert p_hold["recommended_checkpoint_action"] == "continue_constant_lr_harvesting_atls"

    p_app = comp["runs"]["approaching"]["anneal_readiness"]["checkpoint_anneal_projection"]
    assert p_app["tokens_to_anneal_window"] == 60_000_000
    assert p_app["steps_to_anneal_window"] == 60
    assert p_app["estimated_seconds_to_anneal_window"] == 1_200.0
    assert p_app["recommended_checkpoint_action"] == "prepare_anneal_checkpoint_next_eval"

    p_rdy = comp["runs"]["ready"]["anneal_readiness"]["checkpoint_anneal_projection"]
    assert p_rdy["tokens_to_anneal_window"] == 0
    assert p_rdy["steps_to_anneal_window"] == 0
    assert p_rdy["estimated_seconds_to_anneal_window"] == 0.0
    assert p_rdy["recommended_checkpoint_action"] == "trigger_cosine_anneal_from_latest_ckpt"

    p_ins = comp["runs"]["insuff"]["anneal_readiness"]["checkpoint_anneal_projection"]
    assert p_ins["recommended_checkpoint_action"] == "await_more_evals"

    # Formatters surface max_family_atl_streak, steps_to_anneal_window, recommended_checkpoint_action.
    md = eval_trajectory.format_eval_comparison_markdown(comp)
    txt = eval_trajectory.format_eval_comparison_text(comp)
    for rendered in (md, txt):
        assert "continue_constant_lr_harvesting_atls" in rendered
        assert "trigger_cosine_anneal_from_latest_ckpt" in rendered
        assert "520" in rendered
        assert "3" in rendered

    # Validation errors on anneal_start_fraction
    for bad_asf in (0.0, -0.5, 1.1, float("nan"), float("inf"), True):
        with pytest.raises(ValueError, match="anneal_start_fraction"):
            eval_trajectory.compare_eval_trajectories({"hold": hold_rep}, anneal_start_fraction=bad_asf)


def test_eval_trajectory_e2_log_readonly_dogfood(tmp_path: Path) -> None:
    expected_action_by_status = {
        "insufficient_evals": "await_more_evals",
        "hold_constant_lr": "continue_constant_lr_harvesting_atls",
        "approaching_anneal_window": "prepare_anneal_checkpoint_next_eval",
        "ready_for_cosine_anneal": "trigger_cosine_anneal_from_latest_ckpt",
        "actively_annealing": "monitor_active_cooldown_to_completion",
    }
    assert set(expected_action_by_status) == set(eval_trajectory.ANNEAL_STATUSES)

    def _assert_e2_trajectory_invariants(log_path: Path, *, allowed_root: Path) -> tuple[dict[str, Any], dict[str, Any]]:
        rep = eval_trajectory.analyze_eval_trajectory(log_path, allowed_root=allowed_root)
        assert rep["schema"] == eval_trajectory.EVAL_TRAJECTORY_SCHEMA
        assert isinstance(rep["max_family_atl_streak"], int) and rep["max_family_atl_streak"] >= 0
        assert isinstance(rep["active_atl_families"], list)
        assert rep["active_atl_families"] == sorted(rep["active_atl_families"])
        for info in rep["families"].values():
            assert isinstance(info["atl_streak"], int) and info["atl_streak"] >= 0
            assert isinstance(info["steps_since_atl"], int) and info["steps_since_atl"] >= 0
        comp = eval_trajectory.compare_eval_trajectories({"e2": rep}, target_tokens=2_000_000_000)
        ar = comp["runs"]["e2"]["anneal_readiness"]
        proj = ar["checkpoint_anneal_projection"]
        assert proj["anneal_trigger_tokens"] == 1_640_000_000
        status = ar["anneal_status"]
        assert status in expected_action_by_status
        assert proj["recommended_checkpoint_action"] == expected_action_by_status[status]
        if status == "insufficient_evals":
            assert rep["eval_count"] < 3
        else:
            assert rep["eval_count"] >= 3
            in_cooldown = (rep["latest_lr_mult"] is not None and rep["latest_lr_mult"] < 0.9999) or (
                rep["fp8_to_bf16_decay_step"] is not None
            )
            if status == "actively_annealing":
                assert in_cooldown
            else:
                assert not in_cooldown
        return rep, ar

    # Deterministic confined-file coverage across all E2 lifecycle phases (active training, cooldown, completed 2.0B),
    # ensuring CI without an external local dogfood log still exercises every lifecycle state.
    base_evals = [
        "step  1000/7630 | seq=4096 | loss=1.3500 | ce=1.3500 | lr_mult=1.0000 | ep=0 | tok=262,144,000 | 7,000 tok/s | wall=15000.0s",
        "EVAL step 1000 (wall=15001.0s): {'val_bpb': 0.7200, 'val_loss': 1.35, 'val_ppl': 3.85, 'family_val_loss': {'swe_patches_clean': {'val_bpb': 0.70, 'val_loss': 1.30, 'val_ppl': 3.67}, 'code_think_exec_clean': {'val_bpb': 0.74, 'val_loss': 1.40, 'val_ppl': 4.05}}}",
        "step  2000/7630 | seq=4096 | loss=1.2400 | ce=1.2400 | lr_mult=1.0000 | ep=0 | tok=524,288,000 | 7,002 tok/s | wall=30000.0s",
        "EVAL step 2000 (wall=30001.0s): {'val_bpb': 0.6800, 'val_loss': 1.24, 'val_ppl': 3.45, 'family_val_loss': {'swe_patches_clean': {'val_bpb': 0.66, 'val_loss': 1.20, 'val_ppl': 3.32}, 'code_think_exec_clean': {'val_bpb': 0.70, 'val_loss': 1.28, 'val_ppl': 3.60}}}",
        "step  3250/7630 | seq=4096 | loss=1.1800 | ce=1.1800 | lr_mult=1.0000 | ep=0 | tok=851,968,000 | 7,004 tok/s | wall=48000.0s",
        "EVAL step 3250 (wall=48001.0s): {'val_bpb': 0.6494, 'val_loss': 1.18, 'val_ppl': 3.25, 'family_val_loss': {'swe_patches_clean': {'val_bpb': 0.63, 'val_loss': 1.15, 'val_ppl': 3.16}, 'code_think_exec_clean': {'val_bpb': 0.67, 'val_loss': 1.21, 'val_ppl': 3.35}}}",
    ]
    cooldown_tail = [
        "OCP FP8 -> BF16 decay at step 6486/7630 (frac=0.15, 120 modules switched)",
        "step  7200/7630 | seq=4096 | loss=1.0600 | ce=1.0600 | lr_mult=0.3761 | ep=0 | tok=1,887,436,800 | 7,005 tok/s | wall=108000.0s",
        "EVAL step 7200 (wall=108001.0s): {'val_bpb': 0.5980, 'val_loss': 1.06, 'val_ppl': 2.89, 'family_val_loss': {'swe_patches_clean': {'val_bpb': 0.58, 'val_loss': 1.03, 'val_ppl': 2.80}, 'code_think_exec_clean': {'val_bpb': 0.61, 'val_loss': 1.09, 'val_ppl': 2.97}}}",
    ]
    completed_tail = [
        "step  7630/7630 | seq=4096 | loss=1.0450 | ce=1.0450 | lr_mult=0.1000 | ep=0 | tok=2,000,158,720 | 7,006 tok/s | wall=114500.0s",
        "EVAL step 7630 (wall=114501.0s): {'val_bpb': 0.5910, 'val_loss': 1.045, 'val_ppl': 2.84, 'family_val_loss': {'swe_patches_clean': {'val_bpb': 0.575, 'val_loss': 1.02, 'val_ppl': 2.77}, 'code_think_exec_clean': {'val_bpb': 0.605, 'val_loss': 1.07, 'val_ppl': 2.92}}}",
    ]

    active_log = tmp_path / "e2_active.log"
    active_log.write_text("\n".join(base_evals) + "\n", encoding="utf-8")
    _, ar_active = _assert_e2_trajectory_invariants(active_log, allowed_root=tmp_path)
    assert ar_active["checkpoint_anneal_projection"]["recommended_checkpoint_action"] == (
        "continue_constant_lr_harvesting_atls"
    )

    cooldown_log = tmp_path / "e2_cooldown.log"
    cooldown_log.write_text("\n".join(base_evals + cooldown_tail) + "\n", encoding="utf-8")
    _, ar_cooldown = _assert_e2_trajectory_invariants(cooldown_log, allowed_root=tmp_path)
    assert ar_cooldown["checkpoint_anneal_projection"]["recommended_checkpoint_action"] == (
        "monitor_active_cooldown_to_completion"
    )
    assert ar_cooldown["checkpoint_anneal_projection"]["tokens_to_anneal_window"] == 0

    completed_log = tmp_path / "e2_completed.log"
    completed_log.write_text("\n".join(base_evals + cooldown_tail + completed_tail) + "\n", encoding="utf-8")
    rep_done, ar_done = _assert_e2_trajectory_invariants(completed_log, allowed_root=tmp_path)
    assert rep_done["latest_step"] == rep_done["total_steps"] == 7630
    assert ar_done["checkpoint_anneal_projection"]["recommended_checkpoint_action"] == (
        "monitor_active_cooldown_to_completion"
    )
    assert ar_done["checkpoint_anneal_projection"]["steps_to_anneal_window"] == 0

    if E2_LOG_PATH.is_file():
        _assert_e2_trajectory_invariants(E2_LOG_PATH, allowed_root=E2_LOG_PATH.parent)


# ===========================================================================
# Section 3 — All 4 Wave-14 AST Orphans via Production Callers
# ===========================================================================

def test_wave14_orphans_lazy_tree2_policy_evaluator_and_verify_hook(tmp_path: Path) -> None:
    comp_path = tmp_path / "lazy_dep.cplm.safetensors"
    _make_deployable_lazy_companion(comp_path, allowed_root=tmp_path, seed=61, vocab_size=128)

    # Direct production caller exercises lazy_tree2_codes, lazy_tree2_actions, dispatch_lazy_tree2.
    ev = cplm_turnkey.evaluate_turnkey_lazy_tree2_policy(
        comp_path,
        allowed_root=tmp_path,
        temperature_mode="T0.8",
        root_us=0.35,
        preview_us=0.85,
        histories=[[3], [3, 4], [3, 4, 3], [7, 8], [12, 13, 14]],
    )
    assert ev["schema"] == "orrery_lazy_tree2_policy_eval_v1"
    assert ev["temperature_mode"] == "T0.8"
    assert len(ev["actions_hex"]) == 132  # 66 action bytes
    assert len(ev["actions_sha256"]) == 64
    assert len(ev["prices_us"]) == 4
    assert ev["evaluated_histories"] == 5
    counts = ev["action_counts"]
    assert counts["ordinary_b1"] + counts["root_b2"] + counts["full_preview"] == 5
    bcounts = ev["bucket_action_counts"]
    assert bcounts["ordinary_b1"] + bcounts["root_b2"] + bcounts["full_preview"] == 66

    # Deterministic repeat with default histories derived from archive
    ev_def = cplm_turnkey.evaluate_turnkey_lazy_tree2_policy(comp_path, allowed_root=tmp_path)
    assert ev_def["actions_sha256"] == ev["actions_sha256"]
    assert ev_def["evaluated_histories"] >= 1

    # verify_deployable_cplm_companion hook when evaluate_lazy_policy=True
    ver = cplm_turnkey.verify_deployable_cplm_companion(
        comp_path,
        allowed_root=tmp_path,
        evaluate_lazy_policy=True,
    )
    assert ver["lazy_tree2_policy_eval"] == ev_def

    # Hook omitted when evaluate_lazy_policy=False
    ver_no_hook = cplm_turnkey.verify_deployable_cplm_companion(comp_path, allowed_root=tmp_path)
    assert "lazy_tree2_policy_eval" not in ver_no_hook

    # Fail-closed validation checks
    with pytest.raises(ValueError, match="temperature_mode"):
        cplm_turnkey.evaluate_turnkey_lazy_tree2_policy(
            comp_path, allowed_root=tmp_path, temperature_mode="T99"
        )
    with pytest.raises(ValueError, match="root_us and preview_us"):
        cplm_turnkey.evaluate_turnkey_lazy_tree2_policy(
            comp_path, allowed_root=tmp_path, root_us=-1.0
        )
    with pytest.raises(ValueError, match="Invalid token id"):
        cplm_turnkey.evaluate_turnkey_lazy_tree2_policy(
            comp_path, allowed_root=tmp_path, histories=[[999]]
        )

    no_lazy_path = tmp_path / "no_lazy.cplm.safetensors"
    _make_deployable_lazy_companion(
        no_lazy_path, allowed_root=tmp_path, seed=62, vocab_size=128, with_lazy=False
    )
    with pytest.raises(ValueError, match="missing required metadata key"):
        cplm_turnkey.evaluate_turnkey_lazy_tree2_policy(no_lazy_path, allowed_root=tmp_path)
    with pytest.raises(ValueError, match="missing required metadata key"):
        cplm_turnkey.verify_deployable_cplm_companion(
            no_lazy_path, allowed_root=tmp_path, evaluate_lazy_policy=True
        )

    no_budget_path = tmp_path / "no_budget.cplm.safetensors"
    _make_deployable_lazy_companion(
        no_budget_path, allowed_root=tmp_path, seed=63, vocab_size=128, with_lazy=True, with_budget=False
    )
    with pytest.raises(ValueError, match="orrery_cplm_tree2_budget_receipt_json"):
        cplm_turnkey.verify_deployable_cplm_companion(
            no_budget_path, allowed_root=tmp_path, evaluate_lazy_policy=True
        )


def test_wave14_orphan4_calibration_warnings_via_quant_gate_protocol() -> None:
    cal = quant_gate_protocol.NUMERIC_CALIBRATION
    valid_protocol = dict(quant_gate_protocol.RELEASE_PROTOCOL)
    valid_protocol["isolation"] = {s: "windows-sandbox" for s in quant_gate_protocol.REQUIRED_SUITES}
    matching_receipt = {
        "protocol": valid_protocol,
        "runtime": {"llama_server": {"version": {"output": cal["llama_server_version"]}}},
        "numeric_check": {"ctx_size": cal["ctx_size"], "n_gpu_layers": cal["n_gpu_layers"]},
    }
    summary_ok = quant_gate_protocol.summarize_quant_gate_calibration(matching_receipt)
    assert summary_ok["schema"] == "orrery-quant-gate-calibration-summary-v1"
    assert summary_ok["matches_calibration"] is True
    assert summary_ok["warnings"] == []

    # Deeply nested non-dict Mapping (MappingProxyType) structures are normalized recursively.
    proxy_protocol = MappingProxyType(
        {
            **valid_protocol,
            "isolation": MappingProxyType(
                {s: "windows-sandbox" for s in quant_gate_protocol.REQUIRED_SUITES}
            ),
        }
    )
    proxy_receipt = MappingProxyType(
        {
            "protocol": proxy_protocol,
            "runtime": MappingProxyType(
                {
                    "llama_server": MappingProxyType(
                        {"version": MappingProxyType({"output": cal["llama_server_version"]})}
                    )
                }
            ),
            "numeric_check": MappingProxyType({"ctx_size": cal["ctx_size"], "n_gpu_layers": cal["n_gpu_layers"]}),
            "quants": MappingProxyType({"q4_0": MappingProxyType({"comparisons": MappingProxyType({})})}),
        }
    )
    proxy_summary = quant_gate_protocol.summarize_quant_gate_calibration(proxy_receipt)
    assert proxy_summary["matches_calibration"] is True
    assert proxy_summary["warnings"] == []
    proxy_val = quant_gate_protocol.validate_quant_gate_receipt(proxy_receipt, quant_name="q4_0")
    assert proxy_val["protocol_shortfalls"] == []
    assert proxy_val["warnings"] == []
    assert proxy_val["calibration"] == proxy_summary

    # Non-ideal runtime settings surface structured warnings via both summary and validator.
    drifted_receipt = {
        "protocol": valid_protocol,
        "runtime": {"llama_server": {"version": {"output": "version: 2.0.0 (deadbeef1234)"}}},
        "numeric_check": {"ctx_size": 4096, "n_gpu_layers": 32},
    }
    summary_warn = quant_gate_protocol.summarize_quant_gate_calibration(drifted_receipt)
    assert summary_warn["matches_calibration"] is False
    assert len(summary_warn["warnings"]) == 4
    joined = "\n".join(summary_warn["warnings"])
    assert "deadbeef1234" in joined
    assert "n_gpu_layers" in joined
    assert "ctx_size" in joined

    val = quant_gate_protocol.validate_quant_gate_receipt(drifted_receipt, quant_name="q4_0")
    assert val["valid"] is False
    assert val["warnings"] == summary_warn["warnings"]
    assert val["calibration"] == summary_warn
    assert val["protocol_shortfalls"] == []
    assert val["numeric_gaps"]
    assert "missing from receipt" in val["evidence_gaps"][0]
