"""Wave-15T tests for Krilliac/Orrery-Coder (zero mmap, zero GPU, zero regex in eval_trajectory).

Covers:
  1. Live progress-line anneal-window token promotion in ``orrery.eval_trajectory``
     (``81.92% -> 84.10%`` promotion, ``live_step`` / ``live_tokens`` / ``eval_pct_target`` /
     ``live_pct_target`` fields, text/markdown/json rendering, edge cases, and read-only
     dogfood on ``C:\\OrreryRuns\\moe\\logs\\e2_agents_run.log``).
  2. Prefix case-fold slice mismatch guard in ``orrery.path_confinement.reanchor_under_root``
     (Unicode ``"\\u0130"`` / ``"ß"`` case-fold expansion, NTFS case preservation, symlink refusal).
  3. All 4 wired Wave-16 Orrery AST orphans:
       - ``cplm_turnkey.fit_lazy_tree2`` via ``fit_lazy_tree2_from_json_file`` + ``--fit-lazy-tree2-json`` CLI
       - ``cplm_lexical.load_contextual_richgate_6f_from_receipt`` via ``verify_deployable_cplm_companion``
       - ``checkpointing.CheckpointRotator.rolling_states`` via ``CheckpointRotator.rotation_summary``
       - ``delta_core.ProductKeyMicroMemory.dead_slot_stats`` via ``collect_pkm_dead_slot_stats`` +
         ``OrreryForCausalLM.pkm_dead_slot_summary``
  4. Zero ``mmap`` audit hook across every test and zero ``import re`` AST assertion on ``eval_trajectory.py``.
"""
from __future__ import annotations

import ast
import json
import os
import stat
import struct
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from orrery import (  # noqa: E402
    checkpointing,
    cplm_lexical,
    cplm_turnkey,
    delta_core,
    eval_trajectory,
    path_confinement,
)
from orrery.configuration_orrery import OrreryConfig  # noqa: E402
from orrery.modeling_orrery import OrreryForCausalLM  # noqa: E402
from tests.test_wave15s_orrery import _make_deployable_lazy_companion  # noqa: E402

E2_LOG_PATH = Path(r"C:\OrreryRuns\moe\logs\e2_agents_run.log")


@pytest.fixture(autouse=True)
def _zero_mmap_audit_hook() -> Any:
    """Fail immediately if any code under test emits an mmap audit event."""
    active = [True]
    events: list[str] = []

    def _hook(event: str, _args: tuple[Any, ...]) -> None:
        if active[0] and "mmap" in event.lower():
            events.append(event)

    sys.addaudithook(_hook)
    yield events
    active[0] = False
    assert events == [], f"Forbidden mmap audit event(s) observed: {events}"


def _rewrite_safetensors_activation_env(src: Path, dst: Path, mutate_fn: Any) -> Path:
    """Pure-Python zero-mmap safetensors metadata rewriter for negative/positive receipt tests."""
    raw = src.read_bytes()
    header_len = struct.unpack("<Q", raw[:8])[0]
    header = json.loads(raw[8 : 8 + header_len].decode("utf-8"))
    payload = raw[8 + header_len :]
    meta = dict(header.get("__metadata__") or {})
    env = json.loads(meta[cplm_turnkey.ACTIVATION_META_KEY])
    env_new = mutate_fn(env)
    meta[cplm_turnkey.ACTIVATION_META_KEY] = json.dumps(env_new, sort_keys=True, separators=(",", ":"))
    header["__metadata__"] = meta
    new_header_bytes = json.dumps(header, sort_keys=True, separators=(",", ":")).encode("utf-8")
    dst.write_bytes(struct.pack("<Q", len(new_header_bytes)) + new_header_bytes + payload)
    return dst


def _make_valid_richgate_6f_dict() -> dict[str, Any]:
    rng = np.random.default_rng(19)
    n = 48
    feats = rng.normal(0.0, 0.35, size=(n, 6)).astype(np.float64)
    feats[:, 0] = 1.0
    base_p = rng.uniform(0.05, 0.55, size=n)
    base_out = rng.uniform(0.05, 0.35, size=n)
    lex_p = rng.uniform(0.05, 0.65, size=n)
    lex_act = np.ones(n, dtype=np.float64)
    gate = cplm_lexical.fit_contextual_richgate_6f(
        feats,
        base_p=base_p,
        base_outside=base_out,
        lex_p_y=lex_p,
        lex_active_mass=lex_act,
    )
    return gate.to_receipt_dict()


# ===========================================================================
# 0. Static hygiene: zero `import re` in eval_trajectory.py
# ===========================================================================

def test_eval_trajectory_zero_regex_import() -> None:
    assert "re" not in eval_trajectory.__dict__
    et_tree = ast.parse((ROOT / "orrery" / "eval_trajectory.py").read_text(encoding="utf-8"))
    for node in ast.walk(et_tree):
        if isinstance(node, ast.Import):
            assert all(alias.name != "re" for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            assert node.module != "re"


# ===========================================================================
# 1. Deliverable A — Live progress-line anneal-window promotion
# ===========================================================================

def test_live_progress_line_promotes_anneal_window_across_82_pct() -> None:
    # Mirrors Wave-15S Node1 E1: EVAL step 6250 (1,638,400,000 tok = 81.92%)
    # while live progress line has reached step 6416 (1,681,915,904 tok = 84.0958%).
    log_lines = [
        "step 5750/7629 | seq=4096 | tok=1,507,328,000 | 100000 tok/s | wall=15000.0s",
        "EVAL step 5750 (wall=15000.0s): {'val_bpb': 0.7200, 'val_loss': 2.00, 'val_ppl': 7.39}",
        "step 6000/7629 | seq=4096 | tok=1,572,864,000 | 100000 tok/s | wall=15650.0s",
        "EVAL step 6000 (wall=15650.0s): {'val_bpb': 0.7100, 'val_loss': 1.98, 'val_ppl': 7.24}",
        "step 6250/7629 | seq=4096 | tok=1,638,400,000 | 100000 tok/s | wall=16300.0s",
        "EVAL step 6250 (wall=16300.0s): {'val_bpb': 0.7000, 'val_loss': 1.96, 'val_ppl': 7.10}",
        "step 6416/7629 | seq=4096 | tok=1,681,915,904 | 100000 tok/s | wall=16735.0s",
    ]
    rep = eval_trajectory.analyze_eval_trajectory_lines(log_lines)
    assert rep["latest_step"] == 6416
    assert rep["latest_tokens"] == 1_681_915_904
    assert rep["eval_points"][-1]["step"] == 6250
    assert rep["eval_points"][-1]["estimated_tokens"] == 1_638_400_000

    comp = eval_trajectory.compare_eval_trajectories({"e1": rep}, target_tokens=2_000_000_000)
    r = comp["runs"]["e1"]
    assert r["latest_eval_step"] == 6250
    assert r["live_step"] == 6416
    assert r["live_tokens"] == 1_681_915_904
    assert r["estimated_tokens"] == 1_681_915_904
    assert r["eval_pct_target"] == pytest.approx(81.92, abs=1e-4)
    assert r["live_pct_target"] == pytest.approx(84.0958, abs=1e-4)
    assert r["pct_target_tokens"] == r["live_pct_target"]

    ar = r["anneal_readiness"]
    proj = ar["checkpoint_anneal_projection"]
    assert ar["anneal_status"] == "ready_for_cosine_anneal"
    assert proj["recommended_checkpoint_action"] == "trigger_cosine_anneal_from_latest_ckpt"
    assert proj["tokens_to_anneal_window"] == 0
    assert proj["steps_to_anneal_window"] == 0
    assert proj["estimated_seconds_to_anneal_window"] == 0.0

    md = eval_trajectory.format_eval_comparison_markdown(comp)
    txt = eval_trajectory.format_eval_comparison_text(comp)
    assert "6250 (live 6416)" in md
    assert "84.10% (eval 81.92%)" in md
    assert "live_step=6416" in txt
    assert "live_pct=84.0958" in txt
    # JSON round-trip clean.
    assert json.loads(json.dumps(comp))["runs"]["e1"]["live_step"] == 6416


def test_live_progress_edge_cases_less_and_none() -> None:
    # Edge 1: latest_tokens < eval estimated_tokens -> keeps max (eval_est_tok).
    rep_behind = {
        "schema": eval_trajectory.EVAL_TRAJECTORY_SCHEMA,
        "eval_count": 3,
        "tokens_per_step": 1000,
        "latest_step": 500,
        "latest_tokens": 500_000,
        "overall_bpb_per_100m_tokens": -0.05,
        "eval_points": [
            {"step": 100, "val_bpb": 0.9, "estimated_tokens": 100_000},
            {"step": 300, "val_bpb": 0.85, "estimated_tokens": 300_000},
            {"step": 800, "val_bpb": 0.8, "estimated_tokens": 800_000},
        ],
        "families": {},
    }
    c_behind = eval_trajectory.compare_eval_trajectories({"r": rep_behind}, target_tokens=1_000_000)["runs"]["r"]
    assert c_behind["live_step"] == 800
    assert c_behind["live_tokens"] == 800_000
    assert c_behind["estimated_tokens"] == 800_000
    assert c_behind["eval_pct_target"] == 80.0
    assert c_behind["live_pct_target"] == 80.0
    assert c_behind["anneal_readiness"]["anneal_status"] == "approaching_anneal_window"
    # Formatters do not emit "(live ...)" when live_step == latest_eval_step.
    assert "(live " not in eval_trajectory.format_eval_comparison_markdown(
        eval_trajectory.compare_eval_trajectories({"r": rep_behind}, target_tokens=1_000_000)
    )
    assert "live_step=" not in eval_trajectory.format_eval_comparison_text(
        eval_trajectory.compare_eval_trajectories({"r": rep_behind}, target_tokens=1_000_000)
    )

    # Edge 2: eval estimated_tokens is None, latest_tokens is present -> uses latest_tokens.
    rep_no_eval_tok = {
        "schema": eval_trajectory.EVAL_TRAJECTORY_SCHEMA,
        "eval_count": 3,
        "tokens_per_step": 1000,
        "latest_step": 900,
        "latest_tokens": 900_000,
        "overall_bpb_per_100m_tokens": -0.05,
        "eval_points": [
            {"step": 100, "val_bpb": 0.9, "estimated_tokens": None},
            {"step": 200, "val_bpb": 0.85, "estimated_tokens": None},
            {"step": 300, "val_bpb": 0.8, "estimated_tokens": None},
        ],
        "families": {},
    }
    c_no_et = eval_trajectory.compare_eval_trajectories({"r": rep_no_eval_tok}, target_tokens=1_000_000)["runs"]["r"]
    assert c_no_et["eval_pct_target"] is None
    assert c_no_et["live_pct_target"] == 90.0
    assert c_no_et["live_step"] == 900
    assert c_no_et["anneal_readiness"]["anneal_status"] == "ready_for_cosine_anneal"

    # Edge 3: both None -> None safely.
    rep_both_none = {
        "schema": eval_trajectory.EVAL_TRAJECTORY_SCHEMA,
        "eval_count": 3,
        "tokens_per_step": None,
        "latest_step": None,
        "latest_tokens": None,
        "overall_bpb_per_100m_tokens": -0.05,
        "eval_points": [
            {"step": 100, "val_bpb": 0.9, "estimated_tokens": None},
            {"step": 200, "val_bpb": 0.85, "estimated_tokens": None},
            {"step": 300, "val_bpb": 0.8, "estimated_tokens": None},
        ],
        "families": {},
    }
    c_none = eval_trajectory.compare_eval_trajectories({"r": rep_both_none}, target_tokens=1_000_000)["runs"]["r"]
    assert c_none["live_tokens"] is None
    assert c_none["estimated_tokens"] is None
    assert c_none["eval_pct_target"] is None
    assert c_none["live_pct_target"] is None
    assert c_none["live_step"] == 300

    # Display polish: eval_step=None with live_step=900 renders "n/a (live 900)" / "step=n/a live_step=900".
    rep_no_eval_step = {
        "schema": eval_trajectory.EVAL_TRAJECTORY_SCHEMA,
        "eval_count": 0,
        "tokens_per_step": 1000,
        "latest_step": 900,
        "latest_tokens": 900_000,
        "eval_points": [],
        "families": {},
    }
    comp_nes = eval_trajectory.compare_eval_trajectories({"r": rep_no_eval_step}, target_tokens=1_000_000)
    assert "n/a (live 900)" in eval_trajectory.format_eval_comparison_markdown(comp_nes)
    assert "step=n/a live_step=900 live_pct=90.0" in eval_trajectory.format_eval_comparison_text(comp_nes)

    # Display polish: live_step == latest_eval_step but live_pct > eval_pct triggers live_ahead rendering.
    rep_tok_ahead = {
        "schema": eval_trajectory.EVAL_TRAJECTORY_SCHEMA,
        "eval_count": 3,
        "tokens_per_step": 1000,
        "latest_step": 300,
        "latest_tokens": 900_000,
        "overall_bpb_per_100m_tokens": -0.05,
        "eval_points": [
            {"step": 100, "val_bpb": 0.9, "estimated_tokens": 100_000},
            {"step": 200, "val_bpb": 0.85, "estimated_tokens": 200_000},
            {"step": 300, "val_bpb": 0.8, "estimated_tokens": 300_000},
        ],
        "families": {},
    }
    comp_ta = eval_trajectory.compare_eval_trajectories({"r": rep_tok_ahead}, target_tokens=1_000_000)
    assert "90.00% (eval 30.00%)" in eval_trajectory.format_eval_comparison_markdown(comp_ta)
    assert "live_step=300 live_pct=90.0" in eval_trajectory.format_eval_comparison_text(comp_ta)


def test_eval_trajectory_live_e2_readonly_dogfood() -> None:
    if not E2_LOG_PATH.is_file():
        pytest.skip(f"E2 live log not present: {E2_LOG_PATH}")
    rep = eval_trajectory.analyze_eval_trajectory(E2_LOG_PATH, allowed_root=E2_LOG_PATH.parent)
    comp = eval_trajectory.compare_eval_trajectories({"e2": rep}, target_tokens=2_000_000_000)
    r = comp["runs"]["e2"]
    assert r["live_tokens"] is None or r["live_tokens"] >= (rep["eval_points"][-1]["estimated_tokens"] or 0)
    assert r["pct_target_tokens"] == r["live_pct_target"]
    if rep["latest_step"] is not None and rep["eval_points"]:
        assert r["live_step"] == max(rep["latest_step"], rep["eval_points"][-1]["step"])
    md = eval_trajectory.format_eval_comparison_markdown(comp)
    txt = eval_trajectory.format_eval_comparison_text(comp)
    assert "e2" in md and "e2" in txt


# ===========================================================================
# 2. Deliverable B — Prefix case-fold slice mismatch guard
# ===========================================================================

def test_reanchor_prefix_casefold_slice_mismatch_and_symlink_refusal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. NTFS mixed-case preservation on real directory.
    root = tmp_path / "StrasseRoot"
    (root / "Sub").mkdir(parents=True)
    f = root / "Sub" / "file.json"
    f.write_text("{}", encoding="utf-8")
    root_real, root_pfx, root_nc, root_pfx_nc = path_confinement.resolve_root_dir(root)
    if os.name == "nt":
        reanchored = path_confinement.reanchor_under_root(
            str(f).lower(), root_real, root_pfx, root_nc, root_pfx_nc, label="test"
        )
        assert reanchored.startswith(root_pfx)
        assert Path(reanchored).read_text(encoding="utf-8") == "{}"

    # 2. Unicode case-fold expansion ('ß' -> 'ss' and '\u0130' -> 'i\u0307') shifts prefix slice boundary.
    real_normcase = os.path.normcase
    monkeypatch.setattr(os.path, "normcase", lambda s: real_normcase(str(s)).casefold())

    for folder_ascii, variant_char in (("strasse", "\u00df"), ("i\u0307tem", "\u0130")):
        case_root = tmp_path / folder_ascii
        case_root.mkdir(exist_ok=True)
        r_real, r_pfx, r_nc, r_pfx_nc = path_confinement.resolve_root_dir(case_root)
        assert len(r_pfx) == len(r_pfx_nc)
        # Replace ASCII sequence matching folder_ascii with the 1-char precomposed/ligature variant.
        target_seq = "ss" if variant_char == "\u00df" else "i\u0307"
        spoof_root = r_real[: len(r_real) - len(folder_ascii)] + folder_ascii.replace(target_seq, variant_char, 1)
        spoof_cand = spoof_root + os.sep + "payload.json"
        assert os.path.normcase(os.path.abspath(spoof_cand)).startswith(r_pfx_nc)
        with pytest.raises(ValueError, match="prefix case-fold length mismatch"):
            path_confinement.reanchor_under_root(
                spoof_cand, r_real, r_pfx, r_nc, r_pfx_nc, label="unicode-test"
            )

    monkeypatch.setattr(os.path, "normcase", real_normcase)

    # 3. Symlink/reparse refusal via lstat simulation (works unprivileged on Win11).
    sym_target = root / "Sub" / "sym.json"
    sym_target.write_text("{}", encoding="utf-8")
    real_lstat = os.lstat

    def _fake_lstat(p: Any, *args: Any, **kwargs: Any) -> Any:
        st = real_lstat(p, *args, **kwargs)
        if os.path.normcase(os.path.abspath(str(p))) == os.path.normcase(os.path.abspath(str(sym_target))):
            return type(
                "_FakeStat",
                (),
                {
                    "st_mode": stat.S_IFLNK | 0o777,
                    "st_file_attributes": path_confinement.REPARSE_FLAG,
                },
            )()
        return st

    monkeypatch.setattr(os, "lstat", _fake_lstat)
    with pytest.raises(ValueError, match="Refusing symlink/reparse"):
        path_confinement.assert_no_symlink_or_reparse_chain(sym_target, label="sym", allowed_root=root)


# ===========================================================================
# 3. Deliverable C — All 4 Wave-16 Orrery AST orphans wired
# ===========================================================================

def test_orphan1_fit_lazy_tree2_from_json_file_and_cli(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    calib_path = tmp_path / "lazy_calib.json"
    calib_payload = {
        "buckets": [0, 1, 1, 22, 44, 65],
        "primary": [0.2, 0.5, 0.6, 0.7, 0.8, 0.9],
        "child": [0.4, 0.5, 0.6, 0.7, 0.8, 0.9],
    }
    calib_path.write_text(json.dumps(calib_payload), encoding="utf-8")

    # Direct library call
    res = cplm_turnkey.fit_lazy_tree2_from_json_file(calib_path, allowed_root=tmp_path)
    assert res["schema"] == "orrery_lazy_tree2_fit_v1"
    assert res["sample_count"] == 6
    assert res["bucket_count"] == 66
    assert res["nonzero_buckets"] == 5
    assert len(res["counts"]) == 66 and sum(res["counts"]) == 6
    assert res["counts"][1] == 2
    assert len(res["table"]) == 66 and all(len(row) == 2 for row in res["table"])
    expected_tbl = cplm_turnkey.fit_lazy_tree2(
        calib_payload["buckets"], calib_payload["primary"], calib_payload["child"]
    )
    np.testing.assert_allclose(np.asarray(res["table"], dtype=np.float32), expected_tbl, atol=1e-6)

    # CLI happy path
    rc = cplm_turnkey.main(["--fit-lazy-tree2-json", str(calib_path), "--allowed-root", str(tmp_path)])
    captured = capsys.readouterr()
    assert rc == 0, captured.err
    cli_res = json.loads(captured.out)
    assert cli_res == res

    # Missing --allowed-root rejected
    with pytest.raises(SystemExit) as excinfo:
        cplm_turnkey.main(["--fit-lazy-tree2-json", str(calib_path)])
    assert excinfo.value.code == 2
    _ = capsys.readouterr()

    # Outside-root escape rejected with sanitized single-line stderr
    confined_dir = tmp_path / "confined"
    confined_dir.mkdir()
    with pytest.raises(ValueError, match="escapes allowed_root"):
        cplm_turnkey.fit_lazy_tree2_from_json_file(calib_path, allowed_root=confined_dir)
    rc_bad = cplm_turnkey.main(
        ["--fit-lazy-tree2-json", str(calib_path), "--allowed-root", str(confined_dir)]
    )
    err_bad = capsys.readouterr().err
    assert rc_bad == 2
    assert len(err_bad.strip().splitlines()) == 1
    assert str(tmp_path) not in err_bad

    # Malformed payloads fail closed (missing key, bool in buckets)
    bad_path = tmp_path / "bad_calib.json"
    bad_path.write_text(json.dumps({"buckets": [0, True], "primary": [0.5, 0.5], "child": [0.5, 0.5]}), encoding="utf-8")
    with pytest.raises(ValueError, match="integers"):
        cplm_turnkey.fit_lazy_tree2_from_json_file(bad_path, allowed_root=tmp_path)
    bad_path.write_text(json.dumps({"buckets": [0], "primary": [0.5]}), encoding="utf-8")
    with pytest.raises(ValueError, match="child"):
        cplm_turnkey.fit_lazy_tree2_from_json_file(bad_path, allowed_root=tmp_path)

    # R1 Round-1 regression: allowed_root=None rejected fail-closed before any filesystem access.
    with pytest.raises(ValueError, match="allowed_root is required"):
        cplm_turnkey.fit_lazy_tree2_from_json_file(calib_path, allowed_root=None)

    # R1 Round-1 regression: huge JSON ints / out-of-range buckets / non-finite constants / deep nesting.
    huge_bucket = tmp_path / "huge_bucket.json"
    huge_bucket.write_text(
        json.dumps({"buckets": [10**29], "primary": [0.5], "child": [0.5]}), encoding="utf-8"
    )
    with pytest.raises(ValueError, match=r"\[0, 65\]"):
        cplm_turnkey.fit_lazy_tree2_from_json_file(huge_bucket, allowed_root=tmp_path)

    huge_prob = tmp_path / "huge_prob.json"
    huge_prob.write_text(
        '{"buckets": [0], "primary": [' + str(10**400) + '], "child": [0.5]}', encoding="utf-8"
    )
    with pytest.raises(ValueError, match="non-finite probability"):
        cplm_turnkey.fit_lazy_tree2_from_json_file(huge_prob, allowed_root=tmp_path)
    rc_huge = cplm_turnkey.main(["--fit-lazy-tree2-json", str(huge_prob), "--allowed-root", str(tmp_path)])
    err_huge = capsys.readouterr().err
    assert rc_huge == 2
    assert len(err_huge.strip().splitlines()) == 1
    assert str(tmp_path) not in err_huge

    for const_tok in ("NaN", "Infinity", "-Infinity"):
        nf_path = tmp_path / f"nf_{const_tok}.json"
        nf_path.write_text(
            f'{{"buckets": [0], "primary": [{const_tok}], "child": [0.5]}}', encoding="utf-8"
        )
        with pytest.raises(ValueError, match="Non-finite JSON constant"):
            cplm_turnkey.fit_lazy_tree2_from_json_file(nf_path, allowed_root=tmp_path)

    deep_path = tmp_path / "deep.json"
    deep_path.write_text('{"a":' * 4000 + "1" + "}" * 4000, encoding="utf-8")
    with pytest.raises(ValueError, match="nesting limit"):
        cplm_turnkey.fit_lazy_tree2_from_json_file(deep_path, allowed_root=tmp_path)


def test_orphan2_load_contextual_richgate_6f_via_verify_companion(tmp_path: Path) -> None:
    base_comp = tmp_path / "base.cplm.safetensors"
    _make_deployable_lazy_companion(base_comp, allowed_root=tmp_path, seed=83)

    # Absent / null -> contextual_richgate_6f_active is False
    ver_absent = cplm_turnkey.verify_deployable_cplm_companion(base_comp, allowed_root=tmp_path)
    assert ver_absent["valid"] is True
    assert ver_absent["contextual_richgate_6f_active"] is False

    # Valid contextual_richgate_6f payload -> contextual_richgate_6f_active is True
    rg6_dict = _make_valid_richgate_6f_dict()
    with_rg6 = _rewrite_safetensors_activation_env(
        base_comp,
        tmp_path / "with_rg6.cplm.safetensors",
        lambda env: {**env, "contextual_richgate_6f": rg6_dict},
    )
    ver_active = cplm_turnkey.verify_deployable_cplm_companion(with_rg6, allowed_root=tmp_path)
    assert ver_active["valid"] is True
    assert ver_active["contextual_richgate_6f_active"] is True

    # Malformed dict -> fails closed with ValueError
    bad_dict = _rewrite_safetensors_activation_env(
        base_comp,
        tmp_path / "bad_dict.cplm.safetensors",
        lambda env: {**env, "contextual_richgate_6f": {"schema_version": "bogus_v0"}},
    )
    with pytest.raises(ValueError, match="contextual_richgate_6f"):
        cplm_turnkey.verify_deployable_cplm_companion(bad_dict, allowed_root=tmp_path)

    # Malformed non-mapping -> fails closed with ValueError
    bad_type = _rewrite_safetensors_activation_env(
        base_comp,
        tmp_path / "bad_type.cplm.safetensors",
        lambda env: {**env, "contextual_richgate_6f": "not-a-mapping"},
    )
    with pytest.raises(ValueError, match="contextual_richgate_6f"):
        cplm_turnkey.verify_deployable_cplm_companion(bad_type, allowed_root=tmp_path)


def test_orphan3_checkpoint_rotator_rotation_summary(tmp_path: Path) -> None:
    rot = checkpointing.CheckpointRotator(tmp_path / "state.pt", keep_last=2, run_id="run-w15t-001")
    run_dir = rot.begin_run()

    empty = rot.rotation_summary()
    assert empty == {
        "run_dir": "run-w15t-001",
        "keep_last": 2,
        "rolling_count": 0,
        "steps": [],
        "latest_step": None,
    }

    # Create placeholder rolling files + non-rolling files (never opened by rotation_summary).
    (run_dir / "state.step000000250.pt").write_bytes(b"")
    (run_dir / "state.step000000100.pt").write_bytes(b"")
    (run_dir / "milestone-best.pt").write_bytes(b"")
    (run_dir / "notes.txt").write_text("hi", encoding="utf-8")

    summary = rot.rotation_summary()
    assert summary == {
        "run_dir": "run-w15t-001",
        "keep_last": 2,
        "rolling_count": 2,
        "steps": [100, 250],
        "latest_step": 250,
    }


def test_orphan4_pkm_dead_slot_summary_on_model_and_helper() -> None:
    # Helper directly over two ProductKeyMicroMemory submodules.
    pkm1 = delta_core.ProductKeyMicroMemory(hidden_size=16, subkeys=4, top_k=2, pkm_dim=8, pkm_device="cpu")
    pkm2 = delta_core.ProductKeyMicroMemory(hidden_size=16, subkeys=4, top_k=2, pkm_dim=8, pkm_device="cpu")
    with torch.no_grad():
        pkm1.slot_hit_counts[:4] = 1  # 4 active of 16
        pkm2.slot_hit_counts[:12] = 3  # 12 active of 16
    agg = delta_core.collect_pkm_dead_slot_stats(nn.Sequential(pkm1, pkm2))
    assert agg["modules"] == 2
    assert agg["skipped_meta_modules"] == 0
    assert agg["total_slots"] == 32
    assert agg["active_slots"] == 16
    assert agg["dead_slots"] == 16
    assert agg["dead_slot_pct"] == 50.0
    assert set(agg["per_layer"]) == {"0", "1"}

    # OrreryForCausalLM with PKM disabled -> zero summary
    cfg_no_pkm = OrreryConfig(
        vocab_size=64,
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
        max_position_embeddings=64,
        bos_token_id=1,
        eos_token_id=2,
    )
    m_no_pkm = OrreryForCausalLM(cfg_no_pkm)
    s_empty = m_no_pkm.pkm_dead_slot_summary()
    assert s_empty["modules"] == 0 and s_empty["total_slots"] == 0 and s_empty["dead_slot_pct"] == 0.0

    # OrreryForCausalLM with PKM enabled -> aggregates live slot_hit_counts
    cfg_pkm = OrreryConfig(
        vocab_size=64,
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
        max_position_embeddings=64,
        bos_token_id=1,
        eos_token_id=2,
        use_pkm_memory=True,
        pkm_subkeys=4,
        pkm_top_k=2,
        pkm_dim=8,
        pkm_device="cpu",
    )
    m_pkm = OrreryForCausalLM(cfg_pkm)
    with torch.no_grad():
        m_pkm.model.pkm.slot_hit_counts[[0, 3, 7]] = 2
    s_pkm = m_pkm.pkm_dead_slot_summary()
    assert s_pkm["modules"] == 1
    assert s_pkm["total_slots"] == 16
    assert s_pkm["active_slots"] == 3
    assert s_pkm["dead_slots"] == 13
    assert s_pkm["dead_slot_pct"] == 81.25
    assert "model.pkm" in s_pkm["per_layer"]

    # R1 Round-1 regression: unmaterialized meta-device PKM modules are genuinely skipped.
    with torch.device("meta"):
        pkm_meta = delta_core.ProductKeyMicroMemory(hidden_size=16, subkeys=4, top_k=2, pkm_dim=8, pkm_device="cpu")
        m_meta = OrreryForCausalLM(cfg_pkm)
    agg_meta = delta_core.collect_pkm_dead_slot_stats(pkm_meta)
    assert agg_meta == {
        "modules": 0,
        "skipped_meta_modules": 1,
        "total_slots": 0,
        "active_slots": 0,
        "dead_slots": 0,
        "dead_slot_pct": 0.0,
        "per_layer": {},
    }
    s_meta = m_meta.pkm_dead_slot_summary()
    assert s_meta == {
        "modules": 0,
        "skipped_meta_modules": 1,
        "total_slots": 0,
        "active_slots": 0,
        "dead_slots": 0,
        "dead_slot_pct": 0.0,
        "per_layer": {},
    }
