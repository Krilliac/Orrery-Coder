"""Wave-15N regression and integration test suite for Orrery-Coder.

CPU-only, pure LF, zero mmap (enforced via sys.addaudithook).
Covers:
  - Group A: all 6 Wave-26 Lane-01 Daybreak fixes
      (O-AUDIT-REOPEN, O-AUDIT-TAG + split_dir sanitization, O-PREFLIGHT-CAP,
       O-SUMMARY-NUMERIC, O-DECL-WINDOWS, O-BUDGET-NAN)
  - Group B: Wave-26 Lane-04 language-aware topopack + Lazy TREE2 turnkey API
      + Wave-26 Lane-07 Seam 2 archive_only vs deployable contract & readback digest checks
  - Group C: all 4 Wave-26 Lane-07 Wave-10 Orrery AST orphans via real production entry points
      (validate_gguf_exportable, ExclusionRegistry.check_qa, next_fit,
       OrreryFP8Linear.compute_or_get_weight_scale)
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import struct
import sys
import types
from typing import Any

import numpy as np
import pytest
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from orrery import cplm_lexical, cplm_turnkey, eval_val_by_lang, export_gguf, lowprec_training, repo_topopack

# Process-wide mmap audit hook, scoped strictly to tests inside this module.
_MMAP_EVENTS: list[str] = []
_WAVE15N_ACTIVE: bool = False


def _mmap_audit_hook(event: str, args: tuple[Any, ...]) -> None:
    if _WAVE15N_ACTIVE and event == "mmap.__new__":
        _MMAP_EVENTS.append(f"{event}:{args!r}")


sys.addaudithook(_mmap_audit_hook)


@pytest.fixture(autouse=True)
def _scope_mmap_hook():
    global _WAVE15N_ACTIVE
    _WAVE15N_ACTIVE = True
    try:
        yield
    finally:
        _WAVE15N_ACTIVE = False


def _load_module(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, str(path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _make_zero_budget_receipt(*, greedy_dynamic_opt_in: bool = False) -> dict[str, Any]:
    blob = np.zeros((2, 12), dtype="<f4").tobytes()
    doc = {
        "schema_version": cplm_lexical.TREE2_BUDGET_SCHEMA,
        "feature_names": list(cplm_lexical.TREE2_BUDGET_PRIMARY_FEATURES),
        "sibling_feature_names": list(cplm_lexical.TREE2_BUDGET_SIBLING_FEATURES),
        "modes": list(cplm_lexical.TREE2_BUDGET_MODES),
        "param_bytes": cplm_lexical.TREE2_BUDGET_PARAM_BYTES,
        "payload_b64": base64.b64encode(blob).decode("ascii"),
        "payload_sha256": hashlib.sha256(blob).hexdigest(),
        "weights_f32": [[0.0] * 12, [0.0] * 12],
        "price_profile": list(cplm_lexical.DEFAULT_TREE2_BUDGET_PRICE_Q4_Q8_STOCHASTIC),
        "greedy_fixed_budget": 2,
        "greedy_dynamic_opt_in": greedy_dynamic_opt_in,
        "target_schema": cplm_lexical.CONTEXTUAL_RICHGATE_10F_NOC3_SCHEMA,
        "l2": 1.0,
        "fit_rows": 16,
        "converged": True,
    }
    return cplm_lexical.validate_tree2_budget_controller_receipt(doc)


def _make_decl_12f_receipt(rg_10f_f32_sha: str | None = None, base_10f_bytes: bytes | None = None) -> dict[str, Any]:
    raw_10f = base_10f_bytes if base_10f_bytes is not None else np.zeros(28, dtype="<f4").tobytes()
    assert len(raw_10f) == 112
    # 160-byte payload: first 112 B = 10f base, remaining 48 B = 12f decl residual params
    raw_12f = raw_10f + np.zeros(12, dtype="<f4").tobytes()
    assert len(raw_12f) == 160
    arr = np.frombuffer(raw_12f, dtype="<f4")
    if rg_10f_f32_sha is not None:
        assert hashlib.sha256(raw_10f).hexdigest() == rg_10f_f32_sha
    return cplm_lexical.validate_richgate_12f_decl_receipt({
        "schema_version": cplm_lexical.CONTEXTUAL_RICHGATE_12F_DECL_SCHEMA,
        "feature_names": list(cplm_lexical.CONTEXTUAL_RICHGATE_12F_DECL_FEATURES),
        "weights": [float(v) for v in arr[:12]],
        "feature_mean": [float(v) for v in arr[12:24]],
        "feature_std": [1.0 if float(v) == 0.0 else float(v) for v in arr[24:36]],
        "base_10f_sha256": hashlib.sha256(raw_10f).hexdigest(),
        "payload_b64": base64.b64encode(raw_12f).decode("ascii"),
        "payload_sha256": hashlib.sha256(raw_12f).hexdigest(),
        "param_bytes": 160,
        "fit_rows": 16,
        "converged": True,
    })


def _make_turnkey_inputs(seed: int = 7) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    vocab = {"a": 3, "b": 4, "c": 5, "d": 6, "e": 7, "f": 8, "run": 9, "running": 10, "play": 11, "playing": 12}
    tok_sha = hashlib.sha256(b"wave15n-tok").hexdigest()
    train_tokens = [3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 15] * 20
    n = 64
    f10 = rng.normal(0.0, 0.5, size=(n, 10)).astype(np.float64)
    f10[:, 0] = 1.0
    base_p = rng.uniform(0.05, 0.5, size=n)
    base_out = rng.uniform(0.05, 0.4, size=n)
    lex_p = rng.uniform(0.05, 0.6, size=n)
    lex_act = np.ones(n, dtype=np.float64)
    t2_f16 = rng.normal(0.0, 0.5, size=(n, 16)).astype(np.float64)
    t2_f16[:, 0] = 1.0
    t2_y = rng.integers(0, 2, size=(n, 2)).astype(np.float64)
    return {
        "tokenizer_vocab": vocab,
        "tokenizer_sha256": tok_sha,
        "train_tokens": train_tokens,
        "features_10f": f10,
        "base_p": base_p,
        "base_outside": base_out,
        "lex_p_y": lex_p,
        "lex_active_mass": lex_act,
        "tree2_features_16f": t2_f16,
        "tree2_labels": t2_y,
        "vocab_size": 64,
        "sep_token_id": 15,
        "top_k": 8,
    }


def _make_deployable_head() -> tuple[dict[str, tuple[str, tuple[int, ...], bytes]], dict[str, str]]:
    gate_in = cplm_lexical.cplm_novel_lex_gate_in_features(use_mkn_backoff=True)
    assert gate_in == 14
    w = np.zeros((1, gate_in), dtype="<f4").tobytes()
    b = np.zeros((1,), dtype="<f4").tobytes()
    head_tensors = {
        "cplm_head.novel_lex_gate_proj.weight": ("F32", (1, gate_in), w),
        "cplm_head.novel_lex_gate_proj.bias": ("F32", (1,), b),
    }
    head_meta = {
        "orrery_cplm_use_mkn_backoff": "1",
        "orrery_cplm_lex_score_encoding": "mkn_u16_v1",
        "orrery_cplm_lex_vocab_size": "64",
    }
    return head_tensors, head_meta


# ===========================================================================
# Group A — All 6 Wave-26 Lane-01 Daybreak Audit Fixes
# ===========================================================================

def test_o_audit_reopen_single_pass_no_reopen_and_cap(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    audit_mod = _load_module("audit_v4_15n", ROOT / "orrery-zero" / "factory" / "audit_v4_corpus_gates.py")
    a = "\n".join(f"alpha_{i} = val({i})" for i in range(12)) + "\n"
    b = "\n".join(f"beta_{i} = val({i})" for i in range(12)) + "\n"
    raw = tmp_path / "python.jsonl"
    raw.write_text(
        json.dumps({"text": a}) + "\n" + json.dumps({"text": b}) + "\n" + json.dumps({"text": a}) + "\n",
        encoding="utf-8",
    )
    expected_sha = hashlib.sha256(raw.read_bytes()).hexdigest()
    expected_size = raw.stat().st_size

    # Poison iter_line_rule_removals to prove count_line_rule_removals never reopens the pathname.
    def _boom(*_a: Any, **_kw: Any) -> Any:
        raise AssertionError("O-AUDIT-REOPEN regression: pathname reopened via iter_line_rule_removals")

    monkeypatch.setattr(audit_mod, "iter_line_rule_removals", _boom)
    stats = audit_mod.count_line_rule_removals(raw, allowed_root=tmp_path)
    assert stats["source_sha256"] == expected_sha
    assert stats["source_bytes"] == expected_size
    assert stats["removed_docs"] == 1
    assert stats["removed_bytes"] == len(a.encode("utf-8"))

    # Cap enforced on actual bytes read.
    with pytest.raises(audit_mod.AuditError, match="exceeds cap"):
        audit_mod.count_line_rule_removals(raw, max_bytes=expected_size - 1, allowed_root=tmp_path)


def test_o_audit_tag_escape_symlink_and_split_dir_sanitized(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    audit_mod = _load_module("audit_v4_15n_tag", ROOT / "orrery-zero" / "factory" / "audit_v4_corpus_gates.py")
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    split_dir = tmp_path / "secret_host_prefix" / "split"
    gen_dir = split_dir / "gen-0007"
    (gen_dir / "train").mkdir(parents=True)
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    manifest = tmp_path / "manifest.json"
    manifest.write_text("{}", encoding="utf-8")

    # Reject ../escape BEFORE calling run() or creating files outside out_dir.
    orig_run = audit_mod.run

    def _no_run(_args: Any) -> dict[str, Any]:
        raise AssertionError("run() must not execute when --tag escapes")

    monkeypatch.setattr(audit_mod, "run", _no_run)
    with pytest.raises(audit_mod.AuditError, match="Unsafe --tag"):
        audit_mod.main([
            "--split-dir", str(split_dir),
            "--raw-dir", str(raw_dir),
            "--shard-manifest", str(manifest),
            "--out", str(out_dir),
            "--tag", "../escape",
        ])
    monkeypatch.setattr(audit_mod, "run", orig_run)
    assert not (tmp_path / "escape.json").exists()
    assert not (tmp_path / "escape.md").exists()

    # Symlink/reparse output target rejected (simulate Windows reparse flag reliably without admin rights).
    reparse_target = out_dir / "report-full.json"
    reparse_target.write_text("{}", encoding="utf-8")
    real_lstat = os.lstat

    def _fake_lstat(p: Any, *a: Any, **kw: Any) -> Any:
        st = real_lstat(p, *a, **kw)
        if os.path.normcase(os.path.abspath(str(p))) == os.path.normcase(str(reparse_target)):
            return types.SimpleNamespace(
                st_mode=st.st_mode,
                st_file_attributes=audit_mod._REPARSE_FLAG,
            )
        return st

    monkeypatch.setattr(os, "lstat", _fake_lstat)
    with pytest.raises(ValueError, match="symlink/reparse"):
        audit_mod._resolve_and_check_output_path(out_dir, "report-full", ".json")
    monkeypatch.setattr(os, "lstat", real_lstat)
    reparse_target.unlink()

    # Sanitized split_dir by default (basename only, no absolute host path leak).
    monkeypatch.setattr(audit_mod, "effective_repeats", lambda _p: {})
    ns = argparse.Namespace(
        split_dir=str(split_dir),
        raw_dir=str(raw_dir),
        shard_manifest=str(manifest),
        sample_rate=1.0,
        threshold=0.75,
        langs=[],
        removal_langs=[],
        workers=1,
        include_raw_paths=False,
    )
    rep = audit_mod.run(ns)
    assert rep["split_dir"] == "gen-0007"
    assert str(split_dir) not in json.dumps(rep)
    assert str(split_dir) not in audit_mod.render_markdown(rep)

    # Opt-in --include-raw-paths restores raw path for local debugging.
    ns.include_raw_paths = True
    rep_raw = audit_mod.run(ns)
    assert rep_raw["split_dir"] == str(gen_dir)


def test_o_preflight_cap_does_not_exhaust_large_generator() -> None:
    consumed = 0

    def _gen():
        nonlocal consumed
        for i in range(100_000):
            consumed += 1
            yield 1 if i == 0 else (65 + (i % 26))

    res = eval_val_by_lang.preflight_language_coverage(
        [_gen()],
        doc_start_id=1,
        decode=lambda ids: "".join(chr(t) for t in ids if 32 <= t < 127),
        max_tokens=1,
    )
    assert res["tokens_scanned"] == 1
    assert res["truncated_tokens"] is True
    assert consumed <= 2

    # Tensor path slices before converting full payload.
    t = torch.tensor([1, 102, 111, 111, 46, 112, 121, 10, 99, 99], dtype=torch.int64)
    res_t = eval_val_by_lang.preflight_language_coverage(
        [t],
        doc_start_id=1,
        decode=lambda ids: "".join(chr(x) for x in ids if 0 <= x < 128),
        max_tokens=8,
    )
    assert res_t["tokens_scanned"] == 8
    assert res_t["truncated_tokens"] is True
    assert res_t["documents_scanned"] == 1


def test_o_summary_numeric_rejects_fractional_ids_and_impossible_logsumexp(tmp_path: Path) -> None:
    tokens = [0, 1, 2, 3, 4]
    # Valid control row: log_z=1.0, top logits (0.0, -0.5) => logsumexp ~= 0.474 <= 1.0
    row = cplm_turnkey._validate_summary_row(
        (1.0, 1.0, 0.0, 0.5, 0.1),
        (1.0, 2.0),
        (0.0, -0.5),
        start=0,
        tokens=tokens,
        vocab_size=16,
        prev_pos=0,
    )
    assert row[0] == 1 and row[5] == (1, 2)

    # Fractional top token ID 1.9 must be rejected before int() conversion.
    with pytest.raises(ValueError, match="exact integer"):
        cplm_turnkey._validate_summary_row(
            (1.0, 1.0, 0.0, 0.5, 0.1),
            (1.9, 2.0),
            (0.0, -0.5),
            start=0,
            tokens=tokens,
            vocab_size=16,
            prev_pos=0,
        )

    # Bool token ID rejected.
    with pytest.raises(ValueError, match="bool"):
        cplm_turnkey._validate_summary_row(
            (1.0, 1.0, 0.0, 0.5, 0.1),
            (True, 2),
            (0.0, -0.5),
            start=0,
            tokens=tokens,
            vocab_size=16,
            prev_pos=0,
        )

    # Impossible partition sum: log_z=0.0 with top logits (0.0, -0.1) => exp(0)+exp(-0.1) > 1.0
    with pytest.raises(ValueError, match="logsumexp"):
        cplm_turnkey._validate_summary_row(
            (1.0, 0.0, 0.0, 0.5, 0.1),
            (1, 2),
            (0.0, -0.1),
            start=0,
            tokens=tokens,
            vocab_size=16,
            prev_pos=0,
        )

    # Also prove through NPY file reader path (iter_base_summary_rows).
    npy_path = tmp_path / "bad_summary.npy"
    arr = np.array([[1.0, 0.0, 0.0, 0.5, 0.1, 1.0, 2.0, 0.0, -0.1]], dtype="<f4")
    np.save(npy_path, arr)
    with pytest.raises(ValueError, match="logsumexp"):
        list(cplm_turnkey.iter_base_summary_rows(npy_path, start=0, tokens=tokens, vocab_size=16, allowed_root=tmp_path))


def test_o_decl_windows_processes_all_packed_windows() -> None:
    files = [
        ("a.py", "def shared_alpha():\n    return 1\n" + ("# pad_a\n" * 40)),
        ("b.py", "def shared_beta():\n    return shared_alpha()\n" + ("# pad_b\n" * 40)),
    ]
    pieces: list[str] = [f"<s{i}>" for i in range(16)]
    tok_map: dict[str, int] = {p: i for i, p in enumerate(pieces)}

    def _tok(text: str) -> list[int]:
        out: list[int] = []
        for ch in text:
            if ch not in tok_map:
                tok_map[ch] = len(pieces)
                pieces.append(ch)
            out.append(tok_map[ch])
        return out

    # Pre-seed pieces for both files so ring_pieces covers all emitted token IDs.
    _tok(files[0][1])
    _tok(files[1][1])

    # Force 2 windows with small capacity.
    windows = repo_topopack.order_repo_files(files, capacity=160)
    assert len(windows) >= 2

    res = cplm_lexical.eval_repopack_decl_carry(
        files,
        _tok,
        ring_pieces=pieces,
        mode="carry_repo_pack",
        capacity=160,
    )
    expected_units = sum(len(w) for w in windows)
    assert res["windows"] == len(windows)
    assert res["files"] == expected_units
    assert set(res["file_order"]) == {"a.py", "b.py"}
    assert len(res["file_order"]) == expected_units


def test_o_budget_nan_inf_bool_and_length_rejected() -> None:
    ctrl = _make_zero_budget_receipt(greedy_dynamic_opt_in=True)
    ok_9f = [0.0] * 9
    ok_3f = [0.0] * 3
    good = cplm_lexical.select_tree2_budget(ctrl, ok_9f, ok_3f, temperature=0.8)
    assert good["budget"] in (1, 2, 3, 4)

    for bad_val in (float("nan"), float("inf"), float("-inf"), True):
        bad_9f = [bad_val] + [0.0] * 8
        with pytest.raises(ValueError):
            cplm_lexical.select_tree2_budget(ctrl, bad_9f, ok_3f, temperature=0.8)
        bad_3f = [0.0, bad_val, 0.0]
        with pytest.raises(ValueError):
            cplm_lexical.select_tree2_budget(ctrl, ok_9f, bad_3f, temperature=0.8)

    with pytest.raises(ValueError, match="exact shape"):
        cplm_lexical.predict_tree2_budget_expected_tau(ctrl, [0.0] * 8, ok_3f)
    with pytest.raises(ValueError, match="exact shape"):
        cplm_lexical.predict_tree2_budget_expected_tau(ctrl, ok_9f, [0.0] * 2)


# ===========================================================================
# Group B — Language-Aware Topo-Pack + Lazy TREE2 Turnkey + Seam 2 Contract
# ===========================================================================

def test_language_aware_topopack_policy_and_manifest_preservation() -> None:
    ts_files = [
        ("src/core/leaf.ts", "export const leafVal = 42;\n"),
        ("src/core/index.ts", "export { leafVal } from './leaf';\n"),
        ("src/app/main.ts", "import { leafVal } from '../core/index';\nexport const out = leafVal;\n"),
        ("src/z_unrelated.ts", "export const z = 1;\n"),
    ]
    w_v1 = repo_topopack.order_repo_files(ts_files, capacity=4096, order_policy="causal_v1")
    w_la = repo_topopack.order_repo_files(ts_files, capacity=4096, order_policy="language_aware")
    assert len(w_v1) == 1 and len(w_la) == 1
    la_paths = [p for p, _ in w_la[0]]
    assert la_paths.index("src/core/leaf.ts") < la_paths.index("src/app/main.ts")

    # Non-TS repo stays identical to causal_v1 under language_aware.
    py_files = [
        ("pkg/a.py", "def alpha_fn():\n    return 1\n"),
        ("pkg/b.py", "from pkg.a import alpha_fn\ndef run():\n    return alpha_fn()\n"),
    ]
    assert repo_topopack.order_repo_files(py_files, capacity=4096, order_policy="language_aware") == (
        repo_topopack.order_repo_files(py_files, capacity=4096, order_policy="causal_v1")
    )

    with pytest.raises(ValueError, match="unknown order policy"):
        repo_topopack.order_repo_files(py_files, capacity=4096, order_policy="bogus_v9")

    # Wave-15M manifest integrity preserved.
    toks, manifest = repo_topopack.build_repo_topopack_manifest(ts_files, capacity=4096, order_policy="language_aware")
    verified = repo_topopack.verify_repo_topopack_manifest(manifest, toks)
    assert verified["valid"] is True
    assert manifest["schema"] == "orrery_repo_topopack_manifest_v1"

    # Linear O(n) scanner regression check (no quadratic ReDoS on unclosed escaped quotes).
    import time

    evil_ts = "'" + "\\'" * 25000
    t0 = time.perf_counter()
    toks_evil = repo_topopack._scan_ts_tokens_v2(evil_ts)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert len(toks_evil) == 1
    assert list(repo_topopack._ts_links_v2("src/evil.ts", evil_ts, {"src/evil.ts"})) == []
    assert elapsed_ms < 50.0, f"TS scanner too slow on unclosed quote payload: {elapsed_ms:.1f} ms"


def test_lazy_tree2_turnkey_api_and_seam2_deployable_contract(tmp_path: Path) -> None:
    inputs = _make_turnkey_inputs()
    # Fit survival tables and actions.
    buckets = np.arange(66, dtype=np.int64)
    p = np.linspace(0.05, 0.95, 66)
    c = np.linspace(0.1, 0.9, 66)
    tbl = cplm_turnkey.fit_lazy_tree2(buckets, p, c)
    assert tbl.shape == (66, 2) and tbl.dtype == np.dtype("<f4")
    counts = [10] * 66
    actions = cplm_turnkey.lazy_tree2_actions(tbl, counts, [10.0, 12.0, 15.0, 18.0], 0.5, 1.0)
    assert isinstance(actions, bytes) and len(actions) == 66

    uni_codes = bytearray(64)
    uni_codes[3] = 5
    bi_codes = {(3 << 15) | 4: 8}
    b, payload = cplm_turnkey.dispatch_lazy_tree2(
        [3, 4],
        (uni_codes, bi_codes),
        bytes([1]) * 66,
        issue_root=lambda h: ("root", h[-1]),
        full_preview=lambda h: (4, ("full", h[-1])),
    )
    assert b == 2 and payload == ("root", 4)

    # First build archive-only default and capture its 10f base bytes to build a matching 12f decl receipt.
    archive_out = tmp_path / "archive.cplm.safetensors"
    budget_doc = _make_zero_budget_receipt()
    arch_res = cplm_turnkey.build_turnkey_cplm_companion(
        output_path=archive_out,
        budget_receipt=budget_doc,
        allowed_root=tmp_path,
        **inputs,
    )
    assert arch_res["companion_kind"] == "archive_only"
    rd_t_a, rd_m_a, _, _ = cplm_turnkey.read_safetensors_no_mmap(
        archive_out, expected_sha256=arch_res["companion_sha256"], allowed_root=tmp_path, load_payload=True
    )
    assert rd_m_a["cplm_companion_kind"] == "archive_only"
    assert "orrery_cplm_use_mkn_backoff" not in rd_m_a
    # lazy_tree2_codes on decoded archive
    arrays, _ = cplm_turnkey.decode_ocsr14_rans(
        rd_t_a[cplm_turnkey.ARCHIVE_TENSOR_NAME][2],
        vocab_size=64,
        sep_token_id=15,
    )
    u_c, b_c = cplm_turnkey.lazy_tree2_codes(arrays, vocab_size=64)
    assert len(u_c) == 64 and isinstance(b_c, dict)

    # Seam 2: deployable mode MUST fail BEFORE creating output file when head tensors/flags are missing.
    bad_dep_out = tmp_path / "missing_head.cplm.safetensors"
    with pytest.raises(ValueError, match="head_metadata"):
        cplm_turnkey.build_turnkey_cplm_companion(
            output_path=bad_dep_out,
            companion_mode="deployable",
            allowed_root=tmp_path,
            **inputs,
        )
    assert not bad_dep_out.exists()

    # Contradictory flags rejected.
    with pytest.raises(ValueError, match="Contradictory"):
        cplm_turnkey.build_turnkey_cplm_companion(
            output_path=bad_dep_out,
            companion_mode="archive_only",
            require_deployable_head=True,
            allowed_root=tmp_path,
            **inputs,
        )
    assert not bad_dep_out.exists()

    # Build valid deployable headed companion WITH lazy tables + paired 12f decl receipt via fit_turnkey_decl.
    env_a = json.loads(rd_m_a[cplm_turnkey.ACTIVATION_META_KEY])
    rg10 = env_a["contextual_richgate_10f_noc3"]
    rg10_obj = cplm_lexical.ContextualRichgate10FNoc3.from_receipt_dict(rg10)
    n_rows = len(inputs["features_10f"])
    cue = np.ones(n_rows, dtype=np.float64)
    top = np.full(n_rows, 0.8, dtype=np.float64)
    decl_p_y = np.full(n_rows, 0.5, dtype=np.float64)
    decl_obj = cplm_turnkey.fit_turnkey_decl(
        rg10_obj,
        inputs["features_10f"],
        cue,
        top,
        decl_p_y,
        min_positive=8,
        base_p=inputs["base_p"],
        base_outside=inputs["base_outside"],
        lex_p_y=inputs["lex_p_y"],
        lex_active_mass=inputs["lex_active_mass"],
    )
    decl_doc = cplm_lexical.validate_richgate_12f_decl_receipt(
        decl_obj.to_receipt_dict() if hasattr(decl_obj, "to_receipt_dict") else decl_obj
    )
    head_tensors, head_meta = _make_deployable_head()
    dep_out = tmp_path / "deployable.cplm.safetensors"
    dep_res = cplm_turnkey.build_turnkey_cplm_companion(
        output_path=dep_out,
        head_tensors=head_tensors,
        head_metadata=head_meta,
        decl_receipt=decl_doc,
        budget_receipt=budget_doc,
        lazy_tables={"greedy": tbl, "T0.8": tbl},
        lazy_counts=counts,
        require_deployable_head=True,
        allowed_root=tmp_path,
        **inputs,
    )
    assert dep_res["companion_kind"] == "deployable"
    rd_t_d, rd_m_d, _, _ = cplm_turnkey.read_safetensors_no_mmap(
        dep_out, expected_sha256=dep_res["companion_sha256"], allowed_root=tmp_path, load_payload=True
    )
    assert rd_m_d["cplm_companion_kind"] == "deployable"
    unpacked_tables, unpacked_counts = cplm_turnkey.unpack_lazy_tree2(rd_t_d, rd_m_d)
    assert unpacked_counts == counts
    assert np.array_equal(unpacked_tables["greedy"], tbl)

    # Seam 2 readback digest enforcement: tampered canonical TREE2 draft & budget digests fail.
    bad_meta_draft = dict(rd_m_d)
    bad_meta_draft["orrery_cplm_tree2_draft_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="canonical SHA-256 mismatch"):
        cplm_turnkey._verify_companion_receipt_metadata(bad_meta_draft, tensors=rd_t_d)

    bad_meta_budget = dict(rd_m_d)
    bad_meta_budget["orrery_cplm_tree2_budget_sha256"] = "1" * 64
    with pytest.raises(ValueError, match="canonical SHA-256 mismatch"):
        cplm_turnkey._verify_companion_receipt_metadata(bad_meta_budget, tensors=rd_t_d)

    # Rewrite a tampered safetensors file and confirm read_safetensors_no_mmap rejects it!
    tampered_path = tmp_path / "tampered.cplm.safetensors"
    parts = cplm_turnkey.serialize_safetensors_parts(rd_t_d, bad_meta_budget)
    tampered_path.write_bytes(b"".join(parts))
    with pytest.raises(ValueError, match="canonical SHA-256 mismatch"):
        cplm_turnkey.read_safetensors_no_mmap(tampered_path, allowed_root=tmp_path, load_payload=True)

    # Seam 2 R1 negative checks: gate width, dtype, NaN bias, vocab_size="0", and orphan outer SHA-256 keys.
    bad_w_tensors = dict(head_tensors)
    bad_w_tensors["cplm_head.novel_lex_gate_proj.weight"] = ("F32", (1, 10), np.zeros((1, 10), dtype="<f4").tobytes())
    with pytest.raises(ValueError, match=r"expected F32 \(1, 14\)"):
        cplm_turnkey._validate_deployable_head_contract(bad_w_tensors, head_meta, 64)

    bad_dt_tensors = dict(head_tensors)
    bad_dt_tensors["cplm_head.novel_lex_gate_proj.weight"] = ("I32", (1, 14), np.zeros((1, 14), dtype="<i4").tobytes())
    with pytest.raises(ValueError, match="expected F32"):
        cplm_turnkey._validate_deployable_head_contract(bad_dt_tensors, head_meta, 64)

    nan_b_tensors = dict(head_tensors)
    nan_b_tensors["cplm_head.novel_lex_gate_proj.bias"] = ("F32", (1,), np.array([float("nan")], dtype="<f4").tobytes())
    with pytest.raises(ValueError, match="Non-finite F32"):
        cplm_turnkey._validate_deployable_head_contract(nan_b_tensors, head_meta, 64)

    bad_vsz_meta = dict(rd_m_d)
    bad_vsz_meta["orrery_cplm_lex_vocab_size"] = "0"
    with pytest.raises(ValueError, match="positive orrery_cplm_lex_vocab_size"):
        cplm_turnkey._verify_companion_receipt_metadata(bad_vsz_meta, tensors=rd_t_d)

    for digest_key, receipt_key in (
        ("orrery_cplm_tree2_draft_sha256", cplm_turnkey.DRAFT_META_KEY),
        ("orrery_cplm_tree2_budget_sha256", cplm_turnkey.BUDGET_META_KEY),
        ("orrery_cplm_richgate_12f_decl_f32_sha256", cplm_turnkey.DECL_META_KEY),
    ):
        orphan_meta = dict(rd_m_d)
        del orphan_meta[receipt_key]
        with pytest.raises(ValueError, match="Orphan digest metadata key"):
            cplm_turnkey._verify_companion_receipt_metadata(orphan_meta, tensors=rd_t_d)

    # Orphan lazy pregate SHA-256 key rejected.
    orphan_lp = dict(rd_m_d)
    orphan_lp["orrery_cplm_tree2_lazy_pregate_sha256"] = "2" * 64
    with pytest.raises(ValueError, match="Orphan digest metadata key"):
        cplm_turnkey._verify_companion_receipt_metadata(orphan_lp, tensors=rd_t_d)

    # Unconditional MKN requirement on deployable readback (even when score encoding is omitted or non-MKN).
    no_mkn_meta = dict(rd_m_d)
    del no_mkn_meta["orrery_cplm_lex_score_encoding"]
    no_mkn_meta["orrery_cplm_use_mkn_backoff"] = "0"
    with pytest.raises(ValueError, match="orrery_cplm_use_mkn_backoff='1'"):
        cplm_turnkey._verify_companion_receipt_metadata(no_mkn_meta, tensors=rd_t_d)

    non_mkn_enc_meta = dict(rd_m_d)
    non_mkn_enc_meta["orrery_cplm_lex_score_encoding"] = "csr_v1"
    with pytest.raises(ValueError, match="score encoding mismatch"):
        cplm_turnkey._verify_companion_receipt_metadata(non_mkn_enc_meta, tensors=rd_t_d)


# ===========================================================================
# Group C — All 4 Wave-10 Orrery AST Orphans (Real Production Entry Points)
# ===========================================================================

def test_rank01_export_gguf_preflight_config_cli(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    ckpt = tmp_path / "ckpt"
    ckpt.mkdir()
    base_cfg = {
        "model_type": "orrery",
        "vocab_size": 256,
        "hidden_size": 64,
        "intermediate_size": 128,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "num_hidden_layers": 2,
        "layer_types": ["gqa", "gqa"],
        "logit_softcap": 0.0,
    }
    (ckpt / "config.json").write_text(json.dumps(base_cfg), encoding="utf-8")

    # Approved config returns 0 without any weight shards present.
    rc_ok = export_gguf.main(["--ckpt", str(ckpt), "--preflight-config"])
    assert rc_ok == 0
    doc_ok = json.loads(capsys.readouterr().out)
    assert doc_ok["exportable"] is True
    assert doc_ok["effective_softcap"] == 0.0

    # Softcap > 0 rejected without --allow-softcap-drop, accepted with it.
    sc_cfg = dict(base_cfg, logit_softcap=30.0)
    (ckpt / "config.json").write_text(json.dumps(sc_cfg), encoding="utf-8")
    rc_fail = export_gguf.main(["--ckpt", str(ckpt), "--preflight-config"])
    assert rc_fail == 2
    doc_fail = json.loads(capsys.readouterr().out)
    assert doc_fail["exportable"] is False
    assert "logit_softcap" in doc_fail["error"]

    rc_drop = export_gguf.main([
        "--ckpt", str(ckpt),
        "--allowed-root", str(tmp_path),
        "--preflight-config",
        "--allow-softcap-drop",
    ])
    assert rc_drop == 0
    doc_drop = json.loads(capsys.readouterr().out)
    assert doc_drop["exportable"] is True
    assert doc_drop["config_softcap"] == 30.0
    assert doc_drop["effective_softcap"] == 0.0

    # Escape outside --allowed-root and missing config.json return structured exit code 2.
    other_root = tmp_path / "other"
    other_root.mkdir()
    rc_esc = export_gguf.main(["--ckpt", str(ckpt), "--allowed-root", str(other_root), "--preflight-config"])
    assert rc_esc == 2
    assert json.loads(capsys.readouterr().out)["exportable"] is False
    rc_miss = export_gguf.main(["--ckpt", str(other_root), "--allowed-root", str(other_root), "--preflight-config"])
    assert rc_miss == 2
    assert json.loads(capsys.readouterr().out)["exportable"] is False


def test_rank05_exclusion_registry_check_qa_wired_into_r13_admission() -> None:
    import subprocess

    # build_r13_datasets.py enforces `"torch" not in sys.modules` at import time, so test in a fresh CPU subprocess.
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = "-1"
    env["HIP_VISIBLE_DEVICES"] = ""
    env["ROCR_VISIBLE_DEVICES"] = ""
    env["OMP_NUM_THREADS"] = "2"
    code = f"""
import importlib.util, json, sys
root = {str(ROOT)!r}
for p in (root, root + r"/orrery-round12/corpus"):
    if p not in sys.path:
        sys.path.insert(0, p)
spec = importlib.util.spec_from_file_location("build_r13_15n", root + r"/orrery-round13/data/build_r13_datasets.py")
mod = importlib.util.module_from_spec(spec)
sys.modules["build_r13_15n"] = mod
spec.loader.exec_module(mod)
mod.R13Decontaminator._load_all = lambda self: None
decon = mod.R13Decontaminator()
decon.base.historical_qa_questions.add("what is the historical sentinel question?")
decon.base.historical_qa_fields.add("timeout_seconds")
decon.base.historical_python_expressions.add("len([1, 2])")
res = {{
    "allowed": decon.check_sft_row({{
        "category": "qa_project",
        "scope": "fresh-widget-service",
        "request": "How does cache eviction pick the next entry?",
        "prompt": "Read widget config.",
        "response": "It resets to zero.",
    }}),
    "scope": decon.check_sft_row({{
        "category": "qa_project",
        "scope": "r12-cobalt-daemon",
        "request": "What port is used?",
        "response": "8080",
    }}),
    "stem": decon.check_sft_row({{
        "category": "qa_project",
        "scope": "fresh-service",
        "request": "Explain settings.",
        "prompt": "Inspect the amber config note.",
        "response": "ok",
    }}),
    "hist_q": decon.check_sft_row({{
        "category": "qa_project",
        "scope": "fresh-service",
        "request": "What is the historical sentinel question?",
        "response": "x",
    }}),
    "hist_f": decon.check_sft_row({{
        "category": "qa_project",
        "scope": "fresh-service",
        "request": "What is the configured timeout_seconds?",
        "response": "30",
    }}),
    "hist_e": decon.check_sft_row({{
        "category": "qa_python",
        "scope": "fresh-service",
        "request": "What does len([1, 2]) return?",
        "response": "2",
    }}),
    "counts": dict(decon.qa_rejection_counts),
}}
print(json.dumps(res))
"""
    proc = subprocess.run(
        [sys.executable, "-X", "utf8", "-c", code],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    out = json.loads(proc.stdout.strip().splitlines()[-1])
    assert out["allowed"] is None
    assert out["scope"] is not None and out["scope"].startswith("reserved_scope:")
    assert out["stem"] is not None and out["stem"].startswith("reserved_qa_stem:")
    assert out["hist_q"] == "historical_qa_question"
    assert out["hist_f"] == "historical_qa_field:timeout_seconds"
    assert out["hist_e"] == "historical_python_expression"
    assert out["counts"]["reserved_scope"] == 1
    assert out["counts"]["reserved_qa_stem"] == 1
    assert out["counts"]["historical_qa_question"] == 1
    assert out["counts"]["historical_qa_field"] == 1
    assert out["counts"]["historical_python_expression"] == 1


def test_rank09_next_fit_baseline_wired_into_topopack_evaluate_packing(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "a.py").write_text("def helper_x():\n    return 10\n", encoding="utf-8")
    (repo / "b.py").write_text("from a import helper_x\ndef run():\n    return helper_x()\n", encoding="utf-8")
    (repo / "c.py").write_text("def isolated():\n    return 99\n", encoding="utf-8")

    rc = repo_topopack.main([
        "--repo-root", str(repo),
        "--allowed-root", str(tmp_path),
        "--evaluate-packing",
        "--include-next-fit-baseline",
        "--order-policy", "language_aware",
        "--capacity", "2048",
    ])
    assert rc == 0
    rep = json.loads(capsys.readouterr().out)
    assert "next_fit_baseline" in rep
    nf = rep["next_fit_baseline"]
    assert nf == rep["packing"]["next_fit_baseline"]
    assert nf["policy"] == "next_fit"
    assert nf["overflows"] == 0
    assert nf["unit_tokens"] == rep["packing"]["unit_tokens"]
    assert nf["capacity"] == 2048
    assert nf["usable_room"] == 2048 - nf["reserved_per_window"]

    # Empty input and invalid reserve >= capacity handled cleanly.
    empty_info = {"capacity": 64, "reserved_per_window": 4, "source_bytes": 0, "feasible_references": 0, "feasible_import_edges": 0}
    empty_ev = repo_topopack.evaluate_packing([], [], [], [], [], empty_info, include_next_fit_baseline=True)
    assert empty_ev["next_fit_baseline"]["windows"] == 0
    with pytest.raises(ValueError, match="usable room"):
        repo_topopack.evaluate_packing([], [], [], [], [], dict(empty_info, reserved_per_window=64), include_next_fit_baseline=True)


def test_rank13_fp8_compute_or_get_weight_scale_wired_into_outer_maintenance(monkeypatch: pytest.MonkeyPatch) -> None:
    torch.manual_seed(0)

    class _Toy(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.l_tw = lowprec_training.OrreryFP8Linear.from_linear(
                nn.Linear(16, 16, bias=False), recipe="tensorwise", fp8_enabled=True, cache_weight_scales=True
            )
            self.l_rw = lowprec_training.OrreryFP8Linear.from_linear(
                nn.Linear(16, 16, bias=False), recipe="rowwise", fp8_enabled=True, cache_weight_scales=True
            )
            self.l_meta = lowprec_training.OrreryFP8Linear.from_linear(
                nn.Linear(16, 16, bias=False, device="meta"), recipe="tensorwise", fp8_enabled=True, cache_weight_scales=True
            )

    model = _Toy()
    calls = 0
    orig_fn = lowprec_training.OrreryFP8Linear.compute_or_get_weight_scale

    def _spy(self: Any, *, return_inv: bool = False) -> Any:
        nonlocal calls
        calls += 1
        return orig_fn(self, return_inv=return_inv)

    monkeypatch.setattr(lowprec_training.OrreryFP8Linear, "compute_or_get_weight_scale", _spy)

    # Consistent post-refresh check: meta skipped, 2 initialized layers verified, 0 mismatches.
    lowprec_training.refresh_ocp_fp8_weight_scales(model, verify_weight_scales=True)
    assert calls == 2
    assert model._last_refresh_scale_checked == 2
    assert model._last_refresh_scale_mismatches == 0
    stats_ok = lowprec_training.get_ocp_fp8_weight_scale_cache_stats(model)
    assert stats_ok["scale_checked_layers"] == 2
    assert stats_ok["scale_mismatch_layers"] == 0

    # Corrupt one cached scale buffer without bumping version/generation; check detects mismatch.
    with torch.no_grad():
        model.l_tw._buffers["_fp8_sw_buf"].mul_(2.0)
    stats_bad = lowprec_training.get_ocp_fp8_weight_scale_cache_stats(model, verify_weight_scales=True)
    assert stats_bad["scale_checked_layers"] == 2
    assert stats_bad["scale_mismatch_layers"] == 1
    assert calls == 4

    # Refresh restores consistency on l_tw.
    lowprec_training.refresh_ocp_fp8_weight_scales(model, force=True, verify_weight_scales=True)
    assert model._last_refresh_scale_mismatches == 0

    # Non-self-silencing weight mutation: mutate weight WITHOUT refreshing -> must report mismatch AND preserve old buffer!
    old_tw_sw = model.l_tw._buffers["_fp8_sw_buf"].detach().clone()
    with torch.no_grad():
        model.l_tw.weight.mul_(10.0)
    stats_stale = lowprec_training.get_ocp_fp8_weight_scale_cache_stats(model, verify_weight_scales=True)
    assert stats_stale["scale_checked_layers"] == 2
    assert stats_stale["scale_mismatch_layers"] == 1
    assert torch.equal(model.l_tw._buffers["_fp8_sw_buf"], old_tw_sw)

    # Refresh after weight mutation clears mismatch.
    lowprec_training.refresh_ocp_fp8_weight_scales(model, verify_weight_scales=True)
    assert model._last_refresh_scale_mismatches == 0

    # Wrong-shape and None cached buffers must be flagged as mismatches (never silently skipped).
    orig_rw_sw = model.l_rw._buffers["_fp8_sw_buf"]
    model.l_rw._buffers["_fp8_sw_buf"] = None
    assert lowprec_training.get_ocp_fp8_weight_scale_cache_stats(model, verify_weight_scales=True)["scale_mismatch_layers"] == 1
    model.l_rw._buffers["_fp8_sw_buf"] = torch.ones((1, 1), dtype=torch.float32)
    assert lowprec_training.get_ocp_fp8_weight_scale_cache_stats(model, verify_weight_scales=True)["scale_mismatch_layers"] == 1
    model.l_rw._buffers["_fp8_sw_buf"] = orig_rw_sw
    assert lowprec_training.get_ocp_fp8_weight_scale_cache_stats(model, verify_weight_scales=True)["scale_mismatch_layers"] == 0

    # cache_fp8_weights=True: non-uniform weight mutation must report mismatch AND leave _fp8_wq_buf/_fp8_wtq_buf bit-identical.
    cw_model = nn.Module()
    cw_model.layer = lowprec_training.OrreryFP8Linear.from_linear(
        nn.Linear(16, 16, bias=False),
        recipe="tensorwise",
        fp8_enabled=True,
        cache_weight_scales=True,
        cache_fp8_weights=True,
    )
    lowprec_training.refresh_ocp_fp8_weight_scales(cw_model, verify_weight_scales=True)
    assert cw_model._last_refresh_scale_mismatches == 0
    old_wq = cw_model.layer._buffers["_fp8_wq_buf"].detach().clone()
    old_wtq = cw_model.layer._buffers["_fp8_wtq_buf"].detach().clone()
    with torch.no_grad():
        cw_model.layer.weight[0, 0] += 5.0
    cw_stats = lowprec_training.get_ocp_fp8_weight_scale_cache_stats(cw_model, verify_weight_scales=True)
    assert cw_stats["scale_checked_layers"] == 1
    assert cw_stats["scale_mismatch_layers"] == 1
    assert cw_model.layer.cache_fp8_weights is True
    assert torch.equal(cw_model.layer._buffers["_fp8_wq_buf"].view(torch.uint8), old_wq.view(torch.uint8))
    assert torch.equal(cw_model.layer._buffers["_fp8_wtq_buf"].view(torch.uint8), old_wtq.view(torch.uint8))


def test_zero_mmap_across_wave15n() -> None:
    assert _MMAP_EVENTS == [], f"Unexpected mmap.__new__ calls: {_MMAP_EVENTS}"
