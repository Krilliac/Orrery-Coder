"""Wave-15Q regression and integration test suite for Orrery-Coder.

CPU-only, pure LF, zero mmap (enforced via fixture-scoped sys.addaudithook).
Covers:
  - Group A: Multi-run (E1 + E2) MoE trajectory comparator & sub-family cosine-anneal
      readiness advisor (orrery/eval_trajectory.py library + CLI --compare-log,
      shared repo_4k_fim comparison, constant-LR macro-bounce detection, anneal
      readiness transitions, --format markdown/json/text, confinement/symlink refusal,
      and 0 re imports).
  - Group B: Turnkey --emit-golden-w2-bundle & --verify-w2-bundle cross-linked
      W2+CPLM bundle verifier (pq2_0 & q4_0 pass, unlinked companion rejected,
      tampered .w2.bin byte rejected, missing sidecar rejected, path-free sanitized
      CLI stderr, zero host paths in receipts/metadata).
  - Group C: All 4 Wave-13 Orrery AST orphans via real production callers:
      1. extract_tree2_budget_features -> score_tree2_budget_for_prefix + CLI
      2. score_lex_with_mass_stats -> score_richgate_10f_noc3_context
      3. OrreryForCausalLM.request_standard_inference -> set_inference_mode & generate(force_standard_inference=True)
      4. evaluate_span_delta_proposals -> SpanDeltaHead.evaluate_proposals
      Plus AST check confirming 0 bare 'orrery' imports in orrery/modeling_orrery.py.
"""
from __future__ import annotations

import ast
import json
import os
from pathlib import Path
import sys
from typing import Any

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from orrery import (
    cplm_lexical,
    cplm_turnkey,
    eval_trajectory,
    modeling_orrery,
    v3_core,
    w2_repack,
)

# Process-wide mmap audit hook, strictly scoped to tests inside this module.
_MMAP_EVENTS: list[str] = []
_WAVE15Q_ACTIVE: bool = False


def _mmap_audit_hook(event: str, args: tuple[Any, ...]) -> None:
    if _WAVE15Q_ACTIVE and event == "mmap.__new__":
        _MMAP_EVENTS.append(f"{event}:{args!r}")


sys.addaudithook(_mmap_audit_hook)


@pytest.fixture(autouse=True)
def _scope_mmap_hook():
    global _WAVE15Q_ACTIVE
    start_len = len(_MMAP_EVENTS)
    _WAVE15Q_ACTIVE = True
    try:
        yield
        assert len(_MMAP_EVENTS) == start_len, f"Unexpected mmap call(s): {_MMAP_EVENTS[start_len:]}"
    finally:
        _WAVE15Q_ACTIVE = False


def _make_eval_log(
    points: list[tuple[int, int, float, dict[str, float]]],
    *,
    total_steps: int = 20000,
    wall_start: float = 100.0,
) -> str:
    lines: list[str] = []
    for idx, (step, tok, val_bpb, fam_bpbs) in enumerate(points):
        wall = wall_start + idx * 50.0
        val_loss = round(val_bpb * 1.6, 6)
        val_ppl = round(2.718281828 ** val_loss, 4)
        lines.append(
            f"step {step:5d}/{total_steps} | seq=2048 | loss={val_loss:.4f} | ce={val_loss:.4f} | "
            f"lr_mult=1.0000 | ep=0 | tok={tok:,} | 12,500 tok/s | wall={wall:.1f}s"
        )
        fam_payload = {
            fname: {
                "val_loss": round(fbpb * 1.6, 6),
                "val_ppl": round(2.718281828 ** (fbpb * 1.6), 4),
                "val_tokens": 32768,
                "val_bpb": round(fbpb, 6),
                "val_bytes": 120000,
            }
            for fname, fbpb in fam_bpbs.items()
        }
        ev = {
            "val_loss": val_loss,
            "val_ppl": val_ppl,
            "val_tokens": 524288,
            "val_bpb": round(val_bpb, 6),
            "val_bytes": 1920000,
            "family_val_loss": fam_payload,
        }
        lines.append(f"  EVAL step {step} (wall={wall + 10.0:.1f}s): {ev!r}")
    return "\n".join(lines) + "\n"


def _make_sample_tree2_receipts(seed: int = 11) -> tuple[dict[str, Any], dict[str, Any]]:
    rng = np.random.default_rng(seed)
    n = 64
    f16 = rng.normal(0.0, 0.3, size=(n, 16)).astype(np.float64)
    f16[:, 0] = 1.0
    labels = rng.integers(0, 2, size=(n, 2)).astype(np.float64)
    draft_doc = cplm_lexical.validate_tree2_draft_gate_receipt(
        cplm_lexical.fit_tree2_draft_gate(
            f16,
            labels,
            target_schema=cplm_lexical.CONTEXTUAL_RICHGATE_10F_NOC3_SCHEMA,
        )
    )
    p9 = rng.normal(0.0, 0.25, size=(n, 9)).astype(np.float64)
    p9[:, 0] = 1.0
    s3 = rng.normal(0.0, 0.25, size=(n, 3)).astype(np.float64)
    c9 = rng.normal(0.0, 0.25, size=(n, 9)).astype(np.float64)
    c9[:, 0] = 1.0
    gh = rng.integers(0, 2, size=(n, 3)).astype(np.float64)
    sh = rng.integers(0, 2, size=(n, 3)).astype(np.float64)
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
    return budget_doc, draft_doc


# ===========================================================================
# Group A — Multi-Run Trajectory Comparator & Anneal Readiness Advisor
# ===========================================================================

def test_eval_trajectory_has_zero_re_imports() -> None:
    src = (ROOT / "orrery" / "eval_trajectory.py").read_text(encoding="utf-8")
    tree = ast.parse(src, filename="orrery/eval_trajectory.py")
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name != "re" and not alias.name.startswith("re."), (
                    f"Forbidden import of {alias.name!r} in orrery/eval_trajectory.py"
                )
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            assert mod != "re" and not mod.startswith("re."), (
                f"Forbidden from-import of {mod!r} in orrery/eval_trajectory.py"
            )


def test_eval_trajectory_compare_shared_family_macro_bounce_and_cli(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # E1: steady improvement, reaches 85% of 2B target tokens -> ready_for_cosine_anneal
    e1_log = tmp_path / "e1.log"
    e1_log.write_text(
        _make_eval_log([
            (1000, 1_500_000_000, 1.1500, {"repo_4k_fim": 1.0500, "py_algo": 1.2000}),
            (1500, 1_600_000_000, 1.1200, {"repo_4k_fim": 1.0100, "py_algo": 1.1500}),
            (2000, 1_700_000_000, 1.1000, {"repo_4k_fim": 0.9900, "py_algo": 1.1200}),
        ]),
        encoding="utf-8",
        newline="\n",
    )
    # E2: constant-LR macro-bounce at step 2250 (+0.0084 overall vs step 2000) while 4 core sub-families hit ATLs!
    e2_log = tmp_path / "e2.log"
    e2_log.write_text(
        _make_eval_log([
            (1500, 150_000_000, 1.2400, {
                "repo_4k_fim": 1.1000, "sonder_a": 1.3000, "sonder_b": 1.2800,
                "reason_c": 1.2600, "reason_d": 1.2500, "noisy_e": 1.2000,
            }),
            (1750, 175_000_000, 1.2500, {
                "repo_4k_fim": 1.0800, "sonder_a": 1.2800, "sonder_b": 1.2600,
                "reason_c": 1.2400, "reason_d": 1.2300, "noisy_e": 1.2200,
            }),
            (2000, 200_000_000, 1.2000, {
                "repo_4k_fim": 1.0600, "sonder_a": 1.2500, "sonder_b": 1.2300,
                "reason_c": 1.2100, "reason_d": 1.2000, "noisy_e": 1.1800,
            }),
            (2250, 225_000_000, 1.2084, {
                "repo_4k_fim": 1.0700, "sonder_a": 1.2200, "sonder_b": 1.2000,
                "reason_c": 1.1800, "reason_d": 1.1700, "noisy_e": 1.2400,
            }),
        ]),
        encoding="utf-8",
        newline="\n",
    )

    rc_json = eval_trajectory.main([
        "--compare-log", f"E1={e1_log}",
        "--compare-log", f"E2={e2_log}",
        "--allowed-root", str(tmp_path),
        "--target-tokens", "2000000000",
        "--format", "json",
    ])
    assert rc_json == 0
    comp = json.loads(capsys.readouterr().out)
    assert comp["schema"] == eval_trajectory.EVAL_COMPARISON_SCHEMA
    assert comp["run_count"] == 2
    assert comp["leader_by_bpb"] == "E1"
    assert comp["fastest_improving_by_100m_tokens"] == "E1"

    r1 = comp["runs"]["E1"]
    assert r1["pct_target_tokens"] == pytest.approx(85.0, abs=1e-4)
    assert r1["anneal_readiness"]["anneal_status"] == "ready_for_cosine_anneal"
    assert r1["constant_lr_macro_bounce"] is False

    r2 = comp["runs"]["E2"]
    assert r2["latest_val_bpb"] == pytest.approx(1.2084, abs=1e-6)
    assert r2["best_val_bpb"] == pytest.approx(1.2000, abs=1e-6)
    assert r2["best_eval_step"] == 2000
    assert r2["sign_flip_count"] == 2  # +0.01 -> -0.05 -> +0.0084
    assert r2["constant_lr_macro_bounce"] is True
    assert r2["families_at_all_time_low_count"] == 4
    assert r2["anneal_readiness"]["anneal_status"] == "hold_constant_lr"
    assert r2["family_statuses"]["sonder_a"] == "improving_atl"
    assert r2["family_statuses"]["repo_4k_fim"] == "bouncing"

    assert list(comp["shared_families"].keys()) == ["repo_4k_fim"]
    sf = comp["shared_families"]["repo_4k_fim"]
    assert sf["leader_run"] == "E1"
    assert sf["bpb_spread"] == pytest.approx(1.07 - 0.99, abs=1e-6)
    assert set(sf["runs"].keys()) == {"E1", "E2"}

    # Markdown & text formats on --compare-log + markdown on single --log
    rc_md = eval_trajectory.main([
        "--compare-log", f"E1={e1_log}",
        "--compare-log", f"E2={e2_log}",
        "--allowed-root", str(tmp_path),
        "--format", "markdown",
    ])
    assert rc_md == 0
    md_out = capsys.readouterr().out
    assert "### Multi-Run Eval Trajectory Comparison" in md_out
    assert "| repo_4k_fim |" in md_out
    assert str(tmp_path) not in md_out

    rc_txt = eval_trajectory.main([
        "--compare-log", f"E1={e1_log}",
        "--compare-log", f"E2={e2_log}",
        "--allowed-root", str(tmp_path),
        "--format", "text",
    ])
    assert rc_txt == 0
    assert "shared_families:" in capsys.readouterr().out

    rc_single_md = eval_trajectory.main([
        "--log", str(e1_log),
        "--allowed-root", str(tmp_path),
        "--format", "markdown",
    ])
    assert rc_single_md == 0
    assert "### Eval Trajectory Summary" in capsys.readouterr().out


def test_eval_trajectory_anneal_readiness_transitions_and_confinement(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    insuff = eval_trajectory.analyze_eval_trajectory_lines(
        _make_eval_log([
            (500, 100_000_000, 1.30, {"f0": 1.30}),
            (1000, 200_000_000, 1.25, {"f0": 1.25}),
        ]).splitlines()
    )
    hold = eval_trajectory.analyze_eval_trajectory_lines(
        _make_eval_log([
            (500, 100_000_000, 1.30, {"f0": 1.30, "f1": 1.31}),
            (1000, 200_000_000, 1.25, {"f0": 1.25, "f1": 1.26}),
            (1500, 300_000_000, 1.20, {"f0": 1.20, "f1": 1.21}),
        ]).splitlines()
    )
    approaching = eval_trajectory.analyze_eval_trajectory_lines(
        _make_eval_log([
            (1000, 1_400_000_000, 1.15, {"f0": 1.15, "f1": 1.16}),
            (1500, 1_500_000_000, 1.14, {"f0": 1.14, "f1": 1.15}),
            (2000, 1_550_000_000, 1.13, {"f0": 1.13, "f1": 1.14}),
        ]).splitlines()
    )
    plateau_ready = eval_trajectory.analyze_eval_trajectory_lines(
        _make_eval_log([
            (1000, 1_000_000_000, 1.1000, {"f0": 1.1000, "f1": 1.1000, "f2": 1.1000, "f3": 1.1000, "f4": 1.1000}),
            (1500, 1_100_000_000, 1.0998, {"f0": 1.0999, "f1": 1.0999, "f2": 1.0999, "f3": 1.0999, "f4": 1.0999}),
            (2000, 1_200_000_000, 1.0997, {"f0": 1.0998, "f1": 1.1002, "f2": 1.1002, "f3": 1.1002, "f4": 1.1002}),
        ]).splitlines()
    )

    comp = eval_trajectory.compare_eval_trajectories(
        {
            "insuff": insuff,
            "hold": hold,
            "approaching": approaching,
            "plateau_ready": plateau_ready,
        },
        target_tokens=2_000_000_000,
    )
    assert comp["runs"]["insuff"]["anneal_readiness"]["anneal_status"] == "insufficient_evals"
    assert comp["runs"]["hold"]["anneal_readiness"]["anneal_status"] == "hold_constant_lr"
    assert comp["runs"]["approaching"]["anneal_readiness"]["anneal_status"] == "approaching_anneal_window"
    assert comp["runs"]["plateau_ready"]["anneal_readiness"]["anneal_status"] == "ready_for_cosine_anneal"
    assert comp["runs"]["plateau_ready"]["family_statuses"]["f0"] == "plateaued"

    # Malformed --compare-log & bad label & confinement escape
    outside = tmp_path.parent / "secret_other.log"
    rc_bad_spec = eval_trajectory.main([
        "--compare-log", "missing_equals.log",
        "--allowed-root", str(tmp_path),
    ])
    assert rc_bad_spec == 2
    _ = capsys.readouterr()

    rc_bad_lbl = eval_trajectory.main([
        "--compare-log", f"bad label!={tmp_path / 'e1.log'}",
        "--allowed-root", str(tmp_path),
    ])
    assert rc_bad_lbl == 2
    _ = capsys.readouterr()

    rc_esc = eval_trajectory.main([
        "--compare-log", f"esc={outside}",
        "--allowed-root", str(tmp_path),
    ])
    assert rc_esc == 2
    assert str(tmp_path.parent) not in capsys.readouterr().err

    # Symlink rejection when OS allows creating symlinks
    real_log = tmp_path / "real.log"
    real_log.write_text(_make_eval_log([(100, 1000, 1.2, {})]), encoding="utf-8", newline="\n")
    link_log = tmp_path / "sym.log"
    try:
        os.symlink(real_log, link_log)
    except (OSError, NotImplementedError):
        pass
    else:
        with pytest.raises(ValueError, match="symlink"):
            eval_trajectory.compare_eval_trajectory_logs([("sym", link_log)], allowed_root=tmp_path)


# ===========================================================================
# Group B — Turnkey --emit-golden-w2-bundle & --verify-w2-bundle
# ===========================================================================

@pytest.mark.parametrize("w2_format,blocks,expected_groups,expected_bytes", [
    ("pq2_0", 16, 64, 16 * w2_repack.W2_PQ2_BYTES),
    ("q4_0", 16, 16, 16 * w2_repack.W2_Q4_BYTES),
])
def test_turnkey_emit_and_verify_golden_w2_bundle_cli(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    w2_format: str,
    blocks: int,
    expected_groups: int,
    expected_bytes: int,
) -> None:
    bundle_dir = tmp_path / f"bundle_{w2_format}"
    rc_emit = cplm_turnkey.main([
        "--emit-golden-w2-bundle", str(bundle_dir),
        "--allowed-root", str(tmp_path),
        "--w2-format", w2_format,
        "--w2-blocks", str(blocks),
        "--seed", "29",
    ])
    assert rc_emit == 0
    emit_raw = capsys.readouterr().out
    assert str(tmp_path) not in emit_raw
    receipt = json.loads(emit_raw)
    assert receipt["schema"] == cplm_turnkey.W2_CPLM_GOLDEN_BUNDLE_SCHEMA
    assert receipt["verified"] is True
    assert receipt["w2_format"] == w2_format
    assert receipt["w2_blocks"] == blocks
    assert receipt["w2_had32_groups"] == expected_groups
    assert receipt["w2_wire_bytes"] == expected_bytes
    assert os.sep not in receipt["companion_basename"]
    assert "/" not in receipt["companion_basename"]
    assert os.sep not in receipt["w2_sidecar_basename"]
    assert "/" not in receipt["w2_sidecar_basename"]
    assert receipt["cross_repo_rans_v1_vocab_ok"] is True

    companion = bundle_dir / receipt["companion_basename"]
    sidecar = bundle_dir / receipt["w2_sidecar_basename"]
    sidecar_rec = bundle_dir / receipt["w2_sidecar_receipt_basename"]
    assert companion.is_file() and sidecar.is_file() and sidecar_rec.is_file()
    assert sidecar.stat().st_size == expected_bytes

    # Strict --verify-w2-bundle via CLI (co-located auto-discovery)
    rc_ver = cplm_turnkey.main([
        "--verify-w2-bundle", str(companion),
        "--allowed-root", str(tmp_path),
        "--require-all-receipts",
    ])
    assert rc_ver == 0
    ver_raw = capsys.readouterr().out
    assert str(tmp_path) not in ver_raw
    ver_doc = json.loads(ver_raw)
    assert ver_doc["w2_bundle_verified"] is True
    wb = ver_doc["w2_bundle"]
    assert wb["w2_bundle_verified"] is True
    assert wb["w2_format"] == w2_format
    assert wb["w2_blocks"] == blocks
    assert wb["w2_had32_groups"] == expected_groups
    assert wb["w2_wire_bytes"] == expected_bytes
    assert wb["w2_wire_sha256"] == receipt["w2_wire_sha256"]
    assert wb["w2_receipt_sha256"] == receipt["w2_receipt_sha256"]
    assert wb["w2_sidecar_basename"] == sidecar.name


def test_turnkey_verify_w2_bundle_fail_closed_and_sanitized(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # 1. Unlinked deployable companion must fail under require_w2_bundle=True / --verify-w2-bundle
    unlinked = tmp_path / "unlinked.cplm.safetensors"
    cplm_turnkey.build_golden_deployable_cplm_companion(
        unlinked,
        allowed_root=tmp_path,
        seed=17,
        dim=64,
        vocab_size=256,
    )
    with pytest.raises(ValueError, match="missing orrery_w2_repack_receipt"):
        cplm_turnkey.verify_deployable_cplm_companion(
            unlinked, allowed_root=tmp_path, require_w2_bundle=True
        )
    rc_unlinked = cplm_turnkey.main([
        "--verify-w2-bundle", str(unlinked),
        "--allowed-root", str(tmp_path),
    ])
    assert rc_unlinked == 2
    err_unlinked = capsys.readouterr().err
    assert str(tmp_path) not in err_unlinked

    # 2. Tampered .w2.bin byte rejected
    bundle_dir = tmp_path / "b_tamper"
    receipt = cplm_turnkey.emit_and_verify_golden_w2_cplm_bundle(
        bundle_dir, allowed_root=tmp_path, w2_repack_format="pq2_0", blocks=4, seed=31
    )
    comp = bundle_dir / receipt["companion_basename"]
    sidecar = bundle_dir / receipt["w2_sidecar_basename"]
    tampered = bytearray(sidecar.read_bytes())
    tampered[0] ^= 0x55
    sidecar.write_bytes(bytes(tampered))
    rc_tamp = cplm_turnkey.main([
        "--verify-w2-bundle", str(comp),
        "--allowed-root", str(tmp_path),
    ])
    assert rc_tamp == 2
    err_tamp = capsys.readouterr().err
    assert "SHA-256 mismatch" in err_tamp
    assert str(tmp_path) not in err_tamp

    # 3. Missing sidecar rejected
    sidecar.unlink()
    rc_miss = cplm_turnkey.main([
        "--verify-w2-bundle", str(comp),
        "--allowed-root", str(tmp_path),
    ])
    assert rc_miss == 2
    err_miss = capsys.readouterr().err
    assert "missing inside allowed_root" in err_miss
    assert str(tmp_path) not in err_miss

    # 4. Confinement escape rejected with sanitized stderr
    esc_dir = tmp_path.parent / "w2_esc_dir"
    rc_esc = cplm_turnkey.main([
        "--emit-golden-w2-bundle", str(esc_dir),
        "--allowed-root", str(tmp_path),
    ])
    assert rc_esc == 2
    assert str(tmp_path.parent) not in capsys.readouterr().err


def test_turnkey_verify_w2_bundle_metadata_tamper_cases(tmp_path: Path) -> None:
    import hashlib

    bundle_dir = tmp_path / "b_meta_tamper"
    receipt = cplm_turnkey.emit_and_verify_golden_w2_cplm_bundle(
        bundle_dir, allowed_root=tmp_path, w2_repack_format="pq2_0", blocks=4, seed=43
    )
    comp = bundle_dir / receipt["companion_basename"]
    tensors, meta, _sha, _sz = cplm_turnkey.read_safetensors_no_mmap(
        comp, allowed_root=tmp_path, load_payload=True
    )
    orig_link = json.loads(meta[cplm_turnkey.W2_REPACK_META_KEY])

    def _write_variant(name: str, new_meta: dict[str, str]) -> Path:
        p = bundle_dir / name
        p.write_bytes(b"".join(cplm_turnkey.serialize_safetensors_parts(tensors, new_meta)))
        return p

    # 1. Wrong had32_groups
    bad_grp = dict(orig_link, had32_groups=1)
    bad_grp_json = json.dumps(bad_grp, sort_keys=True, separators=(",", ":"))
    m_grp = dict(meta)
    m_grp[cplm_turnkey.W2_REPACK_META_KEY] = bad_grp_json
    m_grp[cplm_turnkey.W2_REPACK_SHA_META_KEY] = hashlib.sha256(bad_grp_json.encode("utf-8")).hexdigest()
    with pytest.raises(ValueError, match="had32_groups mismatch"):
        cplm_turnkey.verify_deployable_cplm_companion(
            _write_variant("bad_grp.cplm.safetensors", m_grp),
            allowed_root=tmp_path,
            require_w2_bundle=True,
        )

    # 2. Wrong wire_bytes
    bad_sz = dict(orig_link, wire_bytes=orig_link["wire_bytes"] + 1)
    bad_sz_json = json.dumps(bad_sz, sort_keys=True, separators=(",", ":"))
    m_sz = dict(meta)
    m_sz[cplm_turnkey.W2_REPACK_META_KEY] = bad_sz_json
    m_sz[cplm_turnkey.W2_REPACK_SHA_META_KEY] = hashlib.sha256(bad_sz_json.encode("utf-8")).hexdigest()
    with pytest.raises(ValueError, match="wire_bytes mismatch"):
        cplm_turnkey.verify_deployable_cplm_companion(
            _write_variant("bad_sz.cplm.safetensors", m_sz),
            allowed_root=tmp_path,
            require_w2_bundle=True,
        )

    # 3. Orphan orrery_w2_repack_receipt without orrery_w2_repack_sha256
    m_no_sha = dict(meta)
    del m_no_sha[cplm_turnkey.W2_REPACK_SHA_META_KEY]
    with pytest.raises(ValueError, match="Orphan W2 repack metadata key"):
        cplm_turnkey.verify_deployable_cplm_companion(
            _write_variant("orphan_rec.cplm.safetensors", m_no_sha),
            allowed_root=tmp_path,
            require_w2_bundle=True,
        )

    # 4. Orphan orrery_w2_repack_sha256 without orrery_w2_repack_receipt
    m_no_rec = dict(meta)
    del m_no_rec[cplm_turnkey.W2_REPACK_META_KEY]
    with pytest.raises(ValueError, match="Orphan W2 repack metadata key"):
        cplm_turnkey.verify_deployable_cplm_companion(
            _write_variant("orphan_sha.cplm.safetensors", m_no_rec),
            allowed_root=tmp_path,
            require_w2_bundle=True,
        )

    # 5. Duplicate JSON keys inside orrery_w2_repack_receipt
    dup_json = meta[cplm_turnkey.W2_REPACK_META_KEY][:-1] + ',"blocks":4}'
    m_dup = dict(meta)
    m_dup[cplm_turnkey.W2_REPACK_META_KEY] = dup_json
    m_dup[cplm_turnkey.W2_REPACK_SHA_META_KEY] = hashlib.sha256(dup_json.encode("utf-8")).hexdigest()
    with pytest.raises(ValueError, match="Duplicate JSON key"):
        cplm_turnkey.verify_deployable_cplm_companion(
            _write_variant("dup_keys.cplm.safetensors", m_dup),
            allowed_root=tmp_path,
            require_w2_bundle=True,
        )


# ===========================================================================
# Group C — All 4 Wave-13 Orrery AST Orphans via Real Production Callers
# ===========================================================================

def test_wave13_orphan1_extract_tree2_budget_features_via_prefix_scorer_and_cli(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    budget_doc, draft_doc = _make_sample_tree2_receipts(seed=41)
    uni = {4: [(5, 0.8), (6, 0.2)], 5: [(7, 0.9)]}
    bi = {(3, 4): [(5, 0.7), (8, 0.3)]}
    skip = {(2, 4): [(5, 0.6)]}
    prefix = [2, 3, 4, 2, 3, 4]

    res = cplm_lexical.score_tree2_budget_for_prefix(
        budget_doc,
        draft_doc,
        prefix,
        uni_successors=uni,
        bi_successors=bi,
        skip_successors=skip,
        decl_cue=1.0,
        temperature=0.0,
    )
    assert res["schema"] == "cplm_tree2_budget_prefix_eval_v1"
    assert res["budget"] in (1, 2, 3, 4)
    assert len(res["primary_9f"]) == 9
    assert len(res["sibling_3f"]) == 3
    assert len(res["expected_tau"]) == 4

    # Exercise CLI --eval-tree2-budget-prefix end-to-end
    b_path = tmp_path / "budget.json"
    d_path = tmp_path / "draft.json"
    s_path = tmp_path / "prefix_spec.json"
    b_path.write_text(json.dumps(budget_doc), encoding="utf-8", newline="\n")
    d_path.write_text(json.dumps(draft_doc), encoding="utf-8", newline="\n")
    s_path.write_text(
        json.dumps({
            "prefix_ids": prefix,
            "uni_successors": {"4": [[5, 0.8], [6, 0.2]], "5": [[7, 0.9]]},
            "bi_successors": {"3,4": [[5, 0.7], [8, 0.3]]},
            "skip_successors": {"2,4": [[5, 0.6]]},
            "decl_cue": 1.0,
            "temperature": 0.5,
        }),
        encoding="utf-8",
        newline="\n",
    )
    rc = cplm_lexical.main([
        "--eval-tree2-budget-prefix", str(s_path),
        "--tree2-budget-receipt", str(b_path),
        "--tree2-in", str(d_path),
        "--allowed-root", str(tmp_path),
    ])
    assert rc == 0
    cli_doc = json.loads(capsys.readouterr().out)
    assert cli_doc["kind"] == "eval_tree2_budget_prefix"
    assert cli_doc["schema"] == "cplm_tree2_budget_prefix_eval_v1"
    assert cli_doc["policy"] == "dynamic_stochastic"
    assert cli_doc["budget"] in (1, 2, 3, 4)
    assert str(tmp_path) not in json.dumps(cli_doc)


def test_eval_tree2_budget_prefix_cli_sanitized_errors(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    budget_doc, draft_doc = _make_sample_tree2_receipts(seed=53)
    b_path = tmp_path / "budget.json"
    d_path = tmp_path / "draft.json"
    s_ok = tmp_path / "ok_spec.json"
    b_path.write_text(json.dumps(budget_doc), encoding="utf-8", newline="\n")
    d_path.write_text(json.dumps(draft_doc), encoding="utf-8", newline="\n")
    s_ok.write_text(json.dumps({"prefix_ids": [2, 3, 4]}), encoding="utf-8", newline="\n")

    def _assert_sanitized_rc2(argv: list[str], secret_parent: Path) -> None:
        rc = cplm_lexical.main(argv)
        err = capsys.readouterr().err
        assert rc == 2
        assert err.strip() != ""
        assert len(err.strip().splitlines()) == 1
        assert "Traceback" not in err
        assert str(tmp_path) not in err
        assert str(secret_parent) not in err

    # 1. Confinement escape
    esc_spec = tmp_path.parent / "escape_spec.json"
    _assert_sanitized_rc2(
        [
            "--eval-tree2-budget-prefix", str(esc_spec),
            "--tree2-budget-receipt", str(b_path),
            "--tree2-in", str(d_path),
            "--allowed-root", str(tmp_path),
        ],
        tmp_path.parent,
    )

    # 2. Missing file inside allowed_root
    _assert_sanitized_rc2(
        [
            "--eval-tree2-budget-prefix", str(tmp_path / "nonexistent_spec.json"),
            "--tree2-budget-receipt", str(b_path),
            "--tree2-in", str(d_path),
            "--allowed-root", str(tmp_path),
        ],
        tmp_path.parent,
    )

    # 3. Malformed JSON
    bad_json = tmp_path / "bad_json.json"
    bad_json.write_text("{not valid json", encoding="utf-8", newline="\n")
    _assert_sanitized_rc2(
        [
            "--eval-tree2-budget-prefix", str(bad_json),
            "--tree2-budget-receipt", str(b_path),
            "--tree2-in", str(d_path),
            "--allowed-root", str(tmp_path),
        ],
        tmp_path.parent,
    )

    # 4. Malformed _parse_succ_map entry (bool token_id & non-pair entry)
    bad_succ = tmp_path / "bad_succ.json"
    bad_succ.write_text(
        json.dumps({
            "prefix_ids": [2, 3, 4],
            "uni_successors": {"4": [[True, 0.5]]},
        }),
        encoding="utf-8",
        newline="\n",
    )
    _assert_sanitized_rc2(
        [
            "--eval-tree2-budget-prefix", str(bad_succ),
            "--tree2-budget-receipt", str(b_path),
            "--tree2-in", str(d_path),
            "--allowed-root", str(tmp_path),
        ],
        tmp_path.parent,
    )

    # 5. Parent traversal '..' rejected up front
    _assert_sanitized_rc2(
        [
            "--eval-tree2-budget-prefix", str(tmp_path / ".." / "ok_spec.json"),
            "--tree2-budget-receipt", str(b_path),
            "--tree2-in", str(d_path),
            "--allowed-root", str(tmp_path),
        ],
        tmp_path.parent,
    )


def test_wave13_orphan2_score_lex_with_mass_stats_via_richgate_10f_context() -> None:
    vocab_size = 64
    shift = (vocab_size - 1).bit_length()
    groups = {
        "uni": (
            np.asarray([4], dtype=np.int64),
            np.asarray([0, 2], dtype=np.int64),
            np.asarray([5, 6], dtype=np.int64),
            np.asarray([0.6, 0.4], dtype=np.float64),
        ),
        "bi": (
            np.asarray([(3 << shift) | 4], dtype=np.int64),
            np.asarray([0, 2], dtype=np.int64),
            np.asarray([5, 7], dtype=np.int64),
            np.asarray([0.75, 0.25], dtype=np.float64),
        ),
        "skip": (
            np.asarray([(2 << shift) | 4], dtype=np.int64),
            np.asarray([0, 2], dtype=np.int64),
            np.asarray([5, 8], dtype=np.int64),
            np.asarray([0.5, 0.5], dtype=np.float64),
        ),
    }
    rng = np.random.default_rng(7)
    f10 = rng.normal(0.0, 0.3, size=(48, 10)).astype(np.float64)
    f10[:, 0] = 1.0
    gate = cplm_lexical.fit_contextual_richgate_10f_noc3(
        f10,
        base_p=rng.uniform(0.1, 0.6, size=48),
        base_outside=rng.uniform(0.05, 0.3, size=48),
        lex_p_y=rng.uniform(0.1, 0.6, size=48),
        lex_active_mass=np.ones(48, dtype=np.float64),
    )

    direct_lex, direct_lbm, direct_lsm, direct_agree = cplm_lexical.score_lex_with_mass_stats(
        groups, [2, 3, 4], 5, vocab_size=vocab_size, sep_token_id=15
    )
    ctx_res = cplm_lexical.score_richgate_10f_noc3_context(
        gate.to_receipt_dict(),
        groups,
        [2, 3, 4],
        5,
        base_novel_entropy=0.8,
        pointer_seen_mass=0.1,
        base_top1_prob=0.4,
        vocab_size=vocab_size,
        sep_token_id=15,
    )
    assert ctx_res["schema"] == "cplm_richgate_10f_noc3_context_score_v1"
    assert 0.0 < ctx_res["gate_prob"] < 1.0
    assert len(ctx_res["features_10f"]) == 10
    assert ctx_res["log1p_bigram_mass"] == pytest.approx(direct_lbm, abs=1e-12)
    assert ctx_res["log1p_skip_mass"] == pytest.approx(direct_lsm, abs=1e-12)
    assert ctx_res["bigram_skip_agreement"] == pytest.approx(direct_agree, abs=1e-12)
    assert ctx_res["has_bigram_hit"] is direct_lex.has_bigram_hit
    assert ctx_res["has_skip_hit"] is direct_lex.has_skip_hit
    assert ctx_res["features_10f"][6] == pytest.approx(direct_lbm, abs=1e-12)
    assert ctx_res["features_10f"][7] == pytest.approx(direct_lsm, abs=1e-12)
    assert ctx_res["features_10f"][8] == pytest.approx(direct_agree, abs=1e-12)


def test_wave13_orphan3_request_standard_inference_and_zero_bare_orrery_imports() -> None:
    # AST check: zero bare top-level or unguarded 'orrery' imports in modeling_orrery.py
    src = (ROOT / "orrery" / "modeling_orrery.py").read_text(encoding="utf-8")
    tree = ast.parse(src, filename="orrery/modeling_orrery.py")
    parent_map: dict[ast.AST, ast.AST] = {}
    for node in ast.walk(tree):
        for child in ast.iter_child_nodes(node):
            parent_map[child] = node

    def _in_try_except(n: ast.AST) -> bool:
        cur: ast.AST | None = n
        while cur is not None:
            if isinstance(cur, ast.Try):
                return True
            cur = parent_map.get(cur)
        return False

    bare_orrery_imports: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module and (
            node.module == "orrery" or node.module.startswith("orrery.")
        ):
            if not _in_try_except(node):
                bare_orrery_imports.append((node.lineno, node.module))
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "orrery" or alias.name.startswith("orrery."):
                    if not _in_try_except(node):
                        bare_orrery_imports.append((node.lineno, alias.name))
    assert bare_orrery_imports == [], f"Unexpected bare orrery imports: {bare_orrery_imports}"

    # Exercise set_inference_mode('standard') and generate(force_standard_inference=True)
    cfg = modeling_orrery.OrreryConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        max_position_embeddings=64,
    )
    model = modeling_orrery.OrreryForCausalLM(cfg)
    model.eval()
    model._fast_inference_engine = object()
    status = model.set_inference_mode("standard", reason="wave15q_test", timeout=2.0)
    assert status["fast_inference_enabled"] is False
    assert status["was_enabled"] is True
    assert status["fallback_reason"] == "wave15q_test"
    assert model._fast_inference_engine is None

    with pytest.raises(ValueError, match="Unsupported inference mode"):
        model.set_inference_mode("bogus")

    # Draining guard on set_inference_mode('fast')
    model._fast_inference_draining = True
    try:
        with pytest.raises(RuntimeError, match="draining"):
            model.set_inference_mode("fast")
    finally:
        model._fast_inference_draining = False

    model._fast_inference_engine = object()
    ids = torch.tensor([[1, 2, 3]], dtype=torch.long)
    out = model.generate(ids, max_new_tokens=2, do_sample=False, force_standard_inference=True)
    assert model._fast_inference_engine is None
    assert out.shape[0] == 1 and out.shape[1] >= 3


def test_wave13_orphan4_evaluate_span_delta_proposals_via_head_method(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    head = v3_core.SpanDeltaHead(hidden_size=16, delta_rank=8, span_max_len=4)
    head.eval()
    h_q = torch.randn(2, 3, 16)
    h_ctx = torch.randn(2, 6, 16)
    kv_mask = torch.ones(2, 6, dtype=torch.bool)
    q_pos = torch.tensor([2, 3, 5], dtype=torch.long)

    def _forbid_predict(*_a: Any, **_kw: Any) -> Any:
        raise AssertionError("predict_span must not run when enable_span_proposals=False")

    monkeypatch.setattr(head, "predict_span", _forbid_predict)
    disabled = head.evaluate_proposals(h_q, h_ctx, kv_mask, q_pos, enable_span_proposals=False)
    assert disabled == {"enabled": False, "proposals_evaluated": 0}

    monkeypatch.undo()
    enabled = head.evaluate_proposals(
        h_q,
        h_ctx,
        kv_mask,
        q_pos,
        enable_span_proposals=True,
        target_start_idx=torch.zeros(2, 3, dtype=torch.long),
        target_end_idx=torch.zeros(2, 3, dtype=torch.long),
        target_gate=torch.zeros(2, 3, dtype=torch.float32),
    )
    assert enabled["enabled"] is True
    assert enabled["proposals_evaluated"] == 6
    assert 0.0 <= enabled["mean_gate_prob"] <= 1.0
    assert "exact_span_match_rate" in enabled
    assert "gate_brier" in enabled
