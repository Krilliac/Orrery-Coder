"""Wave-15S tests for Krilliac/Orrery-Coder (zero mmap, zero GPU, zero regex in eval_trajectory).

Covers:
  1. Shared pure-stdlib ``orrery.path_confinement`` deduplication across
     ``orrery.cplm_turnkey`` and ``orrery.w2_repack`` (NTFS mixed-case preservation,
     alias identity, outside-root / sibling-prefix / '..' / NUL / symlink & reparse refusal).
  2. Unrounded sub-5e-7 ``at_all_time_low`` parity between
     ``analyze_eval_trajectory_lines`` and ``compare_eval_trajectories``
     (including ``latest_at_all_time_low``, ``active_atl_families``, never marking
     ``at_all_time_low=False`` as ``"improving_atl"``, fallback behavior, and
     read-only dogfood on ``C:\\OrreryRuns\\moe\\logs\\e2_agents_run.log``).
  3. Cyclic-container and depth guards in ``quant_gate_protocol._normalize_mappings``
     (dict/list/tuple-with-dict cycles, depth > 64, diamond MappingProxyType DAG).
  4. All 4 Wave-15 Orrery AST orphans wired into real production callers:
       - ``cplm_turnkey.evaluate_turnkey_lazy_tree2_policy`` via ``--evaluate-lazy-tree2-policy`` CLI
       - ``quant_gate_protocol.validate_quant_gate_receipt`` via ``validate_quant_gate_receipt_file`` + CLI
       - ``execution_guard.backend_capabilities`` via ``inspect_selected_backend_capabilities``
       - ``tool_protocol.active_schema`` via ``hermes_tools(name=None)`` + ``tool_protocol_summary``
"""
from __future__ import annotations

import ast
import json
import os
import stat
import sys
import types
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
    execution_guard,
    path_confinement,
    quant_gate_protocol,
    tool_protocol,
    w2_repack,
)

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


def _flip_case(path_str: str) -> str:
    out_chars: list[str] = []
    toggle = True
    for ch in path_str:
        if ch.isalpha():
            out_chars.append(ch.upper() if toggle else ch.lower())
            toggle = not toggle
        else:
            out_chars.append(ch)
    return "".join(out_chars)


def _make_deployable_lazy_companion(
    out_path: Path,
    *,
    allowed_root: Path,
    seed: int = 41,
    dim: int = 64,
    vocab_size: int = 128,
    sep_token_id: int = 15,
    top_k: int = 16,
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
    tok_sha = cplm_turnkey._sha256_hex(
        json.dumps(
            {"schema": "orrery-w15s-tok-v1", "seed": seed, "vocab": tok_vocab},
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    )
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

    buckets = np.arange(66, dtype=np.int64)
    lazy_tables = {
        "greedy": cplm_turnkey.fit_lazy_tree2(buckets, np.linspace(0.02, 0.98, 66), np.linspace(0.05, 0.95, 66)),
        "T0.8": cplm_turnkey.fit_lazy_tree2(buckets, np.linspace(0.01, 0.96, 66), np.linspace(0.05, 0.95, 66)),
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
# 1. Shared path_confinement deduplication & hygiene invariants
# ===========================================================================

def test_static_invariants_zero_regex_and_zero_mmap_helpers() -> None:
    assert "re" not in eval_trajectory.__dict__
    et_tree = ast.parse((ROOT / "orrery" / "eval_trajectory.py").read_text(encoding="utf-8"))
    for node in ast.walk(et_tree):
        if isinstance(node, ast.Import):
            assert all(alias.name != "re" for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            assert node.module != "re"

    pc_tree = ast.parse((ROOT / "orrery" / "path_confinement.py").read_text(encoding="utf-8"))
    for node in ast.walk(pc_tree):
        if isinstance(node, ast.Import):
            assert all(alias.name != "mmap" for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            assert node.module != "mmap"


def test_path_confinement_shared_aliases_and_ntfs_casing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Shared helper identity across cplm_turnkey and w2_repack.
    assert cplm_turnkey._resolve_root_dir is path_confinement.resolve_root_dir
    assert cplm_turnkey._reanchor_under_root is path_confinement.reanchor_under_root
    assert cplm_turnkey._assert_no_symlink_or_reparse_chain is path_confinement.assert_no_symlink_or_reparse_chain
    assert w2_repack._resolve_root_dir is path_confinement.resolve_root_dir
    assert w2_repack._resolve_root is path_confinement.resolve_root_dir
    assert w2_repack._reanchor_under_root is path_confinement.reanchor_under_root
    assert w2_repack._assert_no_symlink_or_reparse_chain is path_confinement.assert_no_symlink_or_reparse_chain

    # Mixed NTFS casing preserved on disk regardless of caller casing.
    mixed_root = tmp_path / "MixedCaseRoot"
    sub_dir = mixed_root / "SubFolder"
    sub_dir.mkdir(parents=True)
    target = sub_dir / "Item.bin"
    target.write_bytes(b"ok")

    root_real, root_pfx, root_nc, root_pfx_nc = path_confinement.resolve_root_dir(
        str(mixed_root).lower() if os.name == "nt" else str(mixed_root)
    )
    if os.name == "nt":
        assert "MixedCaseRoot" in root_real

    cand_input = _flip_case(str(target)) if os.name == "nt" else str(target)
    reanchored = path_confinement.reanchor_under_root(
        cand_input, root_real, root_pfx, root_nc, root_pfx_nc, label="item", allow_root=False
    )
    assert reanchored.startswith(root_pfx)
    if os.name == "nt":
        assert "MixedCaseRoot" in reanchored

    # allow_root=False vs True
    with pytest.raises(ValueError, match="escapes allowed_root"):
        path_confinement.reanchor_under_root(
            root_real, root_real, root_pfx, root_nc, root_pfx_nc, label="item", allow_root=False
        )
    assert (
        path_confinement.reanchor_under_root(
            root_real, root_real, root_pfx, root_nc, root_pfx_nc, label="item", allow_root=True
        )
        == root_real
    )

    # Reject outside-root, sibling-prefix, '..' traversal, and NUL byte.
    sibling = tmp_path / "MixedCaseRoot2" / "x.bin"
    with pytest.raises(ValueError, match="escapes allowed_root"):
        path_confinement.reanchor_under_root(
            sibling, root_real, root_pfx, root_nc, root_pfx_nc, label="item", allow_root=False
        )
    with pytest.raises(ValueError, match="Parent traversal"):
        path_confinement.reanchor_under_root(
            str(mixed_root / ".." / "escape.bin"), root_real, root_pfx, root_nc, root_pfx_nc, label="item"
        )
    with pytest.raises(ValueError, match="NUL byte"):
        path_confinement.reanchor_under_root(
            str(target) + "\x00.bin", root_real, root_pfx, root_nc, root_pfx_nc, label="item"
        )
    with pytest.raises(ValueError, match="Parent traversal"):
        w2_repack._assert_no_symlink_or_reparse(
            str(mixed_root / ".." / "escape.bin"), root_real=root_real, label="item"
        )

    # Deterministic reparse/symlink refusal via mocked os.lstat (independent of Win32 symlink privileges).
    orig_lstat = os.lstat

    def _fake_lstat_reparse(p: str | os.PathLike[str], *a: Any, **kw: Any) -> Any:
        if os.path.normcase(os.path.abspath(str(p))) == os.path.normcase(str(target)):
            return types.SimpleNamespace(st_mode=stat.S_IFREG | 0o600, st_file_attributes=path_confinement.REPARSE_FLAG)
        return orig_lstat(p, *a, **kw)

    monkeypatch.setattr(os, "lstat", _fake_lstat_reparse)
    with pytest.raises(ValueError, match="symlink/reparse"):
        path_confinement.assert_no_symlink_or_reparse_chain(target, label="item", allowed_root=root_real)
    with pytest.raises(ValueError, match="symlink/reparse"):
        w2_repack._assert_no_symlink_or_reparse(str(target), root_real=root_real, label="item")
    monkeypatch.setattr(os, "lstat", orig_lstat)

    # Also test real symlink creation when OS permits.
    link_path = mixed_root / "sym_link.bin"
    try:
        os.symlink(target, link_path)
    except (OSError, NotImplementedError):
        pass
    else:
        with pytest.raises(ValueError, match="symlink/reparse"):
            path_confinement.assert_no_symlink_or_reparse_chain(link_path, label="link", allowed_root=root_real)

    # R1 hardening: allowed_root symlink/reparse is rejected BEFORE os.path.realpath(raw_root).
    realpath_calls: list[str] = []
    orig_realpath = os.path.realpath

    def _spy_realpath(p: str | os.PathLike[str], *a: Any, **kw: Any) -> str:
        realpath_calls.append(str(p))
        return orig_realpath(p, *a, **kw)

    def _fake_root_reparse(p: str | os.PathLike[str], *a: Any, **kw: Any) -> Any:
        if os.path.normcase(os.path.abspath(str(p))) == os.path.normcase(str(mixed_root)):
            return types.SimpleNamespace(st_mode=stat.S_IFDIR | 0o700, st_file_attributes=path_confinement.REPARSE_FLAG)
        return orig_lstat(p, *a, **kw)

    monkeypatch.setattr(os, "lstat", _fake_root_reparse)
    monkeypatch.setattr(os.path, "realpath", _spy_realpath)
    with pytest.raises(ValueError, match="symlink/reparse in allowed_root"):
        path_confinement.assert_no_symlink_or_reparse_chain(target, label="item", allowed_root=str(mixed_root))
    assert realpath_calls == []
    monkeypatch.setattr(os.path, "realpath", orig_realpath)
    monkeypatch.setattr(os, "lstat", orig_lstat)

    # R1 hardening: Unicode case-fold length mismatch in root_pfx vs root_pfx_nc fails closed.
    uni_root = str(tmp_path / "\u0130root")
    uni_pfx = uni_root + os.sep
    uni_nc = os.path.normcase(uni_root)
    uni_pfx_nc = os.path.normcase(uni_pfx)
    if len(uni_pfx) != len(uni_pfx_nc):
        with pytest.raises(ValueError, match="case-fold length mismatch"):
            path_confinement.reanchor_under_root(
                uni_pfx + "child.bin",
                uni_root,
                uni_pfx,
                uni_nc,
                uni_pfx_nc,
                label="item",
                allow_root=False,
            )
    else:
        with pytest.raises(ValueError, match="case-fold length mismatch"):
            path_confinement.reanchor_under_root(
                root_real + os.sep + "child.bin",
                root_real,
                root_pfx + " ",
                root_nc,
                root_pfx_nc,
                label="item",
                allow_root=False,
            )


# ===========================================================================
# 2. Sub-5e-7 at_all_time_low parity in compare_eval_trajectories
# ===========================================================================

def test_eval_trajectory_sub_5e7_at_all_time_low_parity() -> None:
    # Step 1000: best = 0.5000001; Step 1250: latest = 0.5000004 (both round to 0.500000!).
    lines = [
        "step 1000/10000 | seq=2048 | tok=2000000 | 10000.0 tok/s | wall=100.0s",
        (
            "EVAL step 1000 (wall=100.0s): "
            "{'val_bpb': 0.5000001, 'val_loss': 0.346574, 'val_ppl': 1.4142, "
            "'family_val_loss': {'alpha': {'val_bpb': 0.5000001, 'val_loss': 0.346574, 'val_ppl': 1.4142}}}"
        ),
        "step 1250/10000 | seq=2048 | tok=2500000 | 10000.0 tok/s | wall=125.0s",
        (
            "EVAL step 1250 (wall=125.0s): "
            "{'val_bpb': 0.5000004, 'val_loss': 0.346574, 'val_ppl': 1.4142, "
            "'family_val_loss': {'alpha': {'val_bpb': 0.5000004, 'val_loss': 0.346574, 'val_ppl': 1.4142}}}"
        ),
    ]
    report = eval_trajectory.analyze_eval_trajectory_lines(lines)
    assert report["families"]["alpha"]["latest_bpb"] == 0.5
    assert report["families"]["alpha"]["best_bpb"] == 0.5
    assert report["families"]["alpha"]["at_all_time_low"] is False
    assert report["families"]["alpha"]["steps_since_atl"] == 250
    assert report["families_at_all_time_low_count"] == 0
    assert report["active_atl_families"] == []
    assert report["eval_points"][-1]["is_all_time_low"] is False

    cmp = eval_trajectory.compare_eval_trajectories({"r1": report})
    run = cmp["runs"]["r1"]
    assert run["latest_at_all_time_low"] is False
    assert run["families_at_all_time_low_count"] == 0
    assert run["anneal_readiness"]["checkpoint_anneal_projection"]["active_atl_families"] == []
    assert run["family_statuses"]["alpha"] == "plateaued"
    assert run["family_statuses"]["alpha"] != "improving_atl"

    # Even with steep negative velocity, at_all_time_low=False must NEVER be classified as improving_atl.
    synthetic = {
        "schema": eval_trajectory.EVAL_TRAJECTORY_SCHEMA,
        "eval_count": 2,
        "tokens_per_step": 1000,
        "eval_points": [
            {"step": 1000, "val_bpb": 0.500000, "estimated_tokens": 1_000_000, "is_all_time_low": True},
            {"step": 2000, "val_bpb": 0.500000, "estimated_tokens": 2_000_000, "at_all_time_low": False},
        ],
        "families": {
            "f_sub": {
                "latest_bpb": 0.500000,
                "best_bpb": 0.500000,
                "velocity_bpb_per_1k_steps": -0.05,
                "last_two_intervals_bpb_gain": 0.05,
                "at_all_time_low": False,
                "eval_count": 2,
            },
            "f_fallback": {
                "latest_bpb": 0.490000,
                "best_bpb": 0.490000,
                "velocity_bpb_per_1k_steps": -0.05,
                "last_two_intervals_bpb_gain": 0.05,
                "at_all_time_low": "not_a_bool",
                "eval_count": 2,
            },
        },
    }
    cmp_syn = eval_trajectory.compare_eval_trajectories({"syn": synthetic})
    run_syn = cmp_syn["runs"]["syn"]
    assert run_syn["latest_at_all_time_low"] is False
    assert run_syn["family_statuses"]["f_sub"] == "plateaued"
    assert run_syn["family_statuses"]["f_fallback"] == "improving_atl"
    assert run_syn["families_at_all_time_low_count"] == 1
    assert run_syn["anneal_readiness"]["checkpoint_anneal_projection"]["active_atl_families"] == ["f_fallback"]

    # Top-level latest_pt at_all_time_low=False with >1e-6 regression preserves macro_bounce consistency.
    bounced_report = {
        "schema": eval_trajectory.EVAL_TRAJECTORY_SCHEMA,
        "eval_count": 2,
        "tokens_per_step": 1000,
        "eval_points": [
            {"step": 1000, "val_bpb": 0.500000, "estimated_tokens": 1_000_000, "at_all_time_low": True},
            {"step": 2000, "val_bpb": 0.500050, "estimated_tokens": 2_000_000, "at_all_time_low": False},
        ],
        "families": {
            "f_atl": {
                "latest_bpb": 0.480000,
                "best_bpb": 0.480000,
                "velocity_bpb_per_1k_steps": -0.01,
                "at_all_time_low": True,
                "eval_count": 2,
            }
        },
    }
    run_bounce = eval_trajectory.compare_eval_trajectories({"b": bounced_report})["runs"]["b"]
    assert run_bounce["latest_at_all_time_low"] is False
    assert run_bounce["constant_lr_macro_bounce"] is True

    # R1 hardening: malformed latest_pt missing 'step' with strictly lower val_bpb must NOT flag macro bounce.
    lower_no_step = {
        "schema": eval_trajectory.EVAL_TRAJECTORY_SCHEMA,
        "eval_count": 2,
        "tokens_per_step": 1000,
        "eval_points": [
            {"step": 1000, "val_bpb": 0.500000, "estimated_tokens": 1_000_000, "at_all_time_low": True},
            {"val_bpb": 0.490000, "estimated_tokens": 2_000_000, "at_all_time_low": False},
        ],
        "families": {
            "f_atl": {
                "latest_bpb": 0.480000,
                "best_bpb": 0.480000,
                "velocity_bpb_per_1k_steps": -0.01,
                "at_all_time_low": True,
                "eval_count": 2,
            }
        },
    }
    run_lower = eval_trajectory.compare_eval_trajectories({"ls": lower_no_step})["runs"]["ls"]
    assert run_lower["latest_at_all_time_low"] is False
    assert run_lower["constant_lr_macro_bounce"] is False


def test_eval_trajectory_dogfood_e2_log_readonly() -> None:
    if not E2_LOG_PATH.is_file():
        pytest.skip("Live E2 training log not present")
    report = eval_trajectory.analyze_eval_trajectory(E2_LOG_PATH, allowed_root=E2_LOG_PATH.parent)
    cmp = eval_trajectory.compare_eval_trajectories({"e2": report})
    run = cmp["runs"]["e2"]
    assert run["families_at_all_time_low_count"] == report["families_at_all_time_low_count"]
    assert run["anneal_readiness"]["checkpoint_anneal_projection"]["active_atl_families"] == report["active_atl_families"]
    if report["eval_points"]:
        assert run["latest_at_all_time_low"] is bool(report["eval_points"][-1]["is_all_time_low"])
    for fname, status in run["family_statuses"].items():
        if report["families"][fname]["at_all_time_low"] is False:
            assert status != "improving_atl"


# ===========================================================================
# 3. Cyclic-container & depth guard in quant_gate_protocol._normalize_mappings
# ===========================================================================

def test_normalize_mappings_cycles_depth_and_diamond_dag() -> None:
    # Self-referential dict cycle
    d_cyc: dict[str, Any] = {}
    d_cyc["self"] = d_cyc
    with pytest.raises(ValueError, match="Cyclic container"):
        quant_gate_protocol._normalize_mappings(d_cyc)

    # Self-referential list cycle
    l_cyc: list[Any] = []
    l_cyc.append(l_cyc)
    with pytest.raises(ValueError, match="Cyclic container"):
        quant_gate_protocol._normalize_mappings(l_cyc)

    # Tuple -> dict -> tuple cycle
    t_inner: dict[str, Any] = {}
    t_cyc = (t_inner,)
    t_inner["back"] = t_cyc
    with pytest.raises(ValueError, match="Cyclic container"):
        quant_gate_protocol._normalize_mappings(t_cyc)

    # Depth == 64 succeeds; depth > 64 fails closed with ValueError.
    at_limit: Any = 1
    for _ in range(64):
        at_limit = {"k": at_limit}
    assert isinstance(quant_gate_protocol._normalize_mappings(at_limit), dict)

    over_limit: Any = {"k": at_limit}
    with pytest.raises(ValueError, match="maximum depth"):
        quant_gate_protocol._normalize_mappings(over_limit)

    # Shared non-cyclic diamond MappingProxyType DAG normalizes cleanly.
    leaf = MappingProxyType({"x": 42, "items": (1, 2)})
    diamond = MappingProxyType({"left": leaf, "right": leaf, "seq": [leaf, leaf]})
    norm = quant_gate_protocol._normalize_mappings(diamond)
    assert type(norm) is dict
    assert type(norm["left"]) is dict and type(norm["right"]) is dict
    assert norm["left"] == {"x": 42, "items": (1, 2)}
    assert norm["right"] == {"x": 42, "items": (1, 2)}
    assert type(norm["seq"][0]) is dict and type(norm["seq"][1]) is dict


# ===========================================================================
# 4. Wire 4 Net-New Wave-15 Orrery AST Orphans
# ===========================================================================

def test_wave15_orphan1_evaluate_lazy_tree2_policy_cli(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    comp_path = tmp_path / "golden_lazy.cplm.safetensors"
    _make_deployable_lazy_companion(comp_path, allowed_root=tmp_path, seed=71)

    rc = cplm_turnkey.main(
        [
            "--evaluate-lazy-tree2-policy",
            str(comp_path),
            "--allowed-root",
            str(tmp_path),
            "--lazy-temperature-mode",
            "T0.8",
            "--lazy-root-us",
            "0.35",
            "--lazy-preview-us",
            "0.85",
        ]
    )
    captured = capsys.readouterr()
    assert rc == 0, captured.err
    payload = json.loads(captured.out)
    assert payload["schema"] == "orrery_lazy_tree2_policy_eval_v1"
    assert payload["temperature_mode"] == "T0.8"
    assert payload["root_us"] == 0.35
    assert payload["preview_us"] == 0.85
    assert payload["evaluated_histories"] >= 1
    assert sum(payload["action_counts"].values()) == payload["evaluated_histories"]

    # Missing --allowed-root rejected by argparse (SystemExit(2)).
    with pytest.raises(SystemExit) as excinfo:
        cplm_turnkey.main(["--evaluate-lazy-tree2-policy", str(comp_path)])
    assert excinfo.value.code == 2
    _ = capsys.readouterr()

    # Outside-root path exits 2 with sanitized path-free single-line stderr.
    outside_dir = tmp_path / "confined"
    outside_dir.mkdir()
    rc_bad = cplm_turnkey.main(
        [
            "--evaluate-lazy-tree2-policy",
            str(comp_path),
            "--allowed-root",
            str(outside_dir),
        ]
    )
    err_bad = capsys.readouterr().err
    assert rc_bad == 2
    assert len(err_bad.strip().splitlines()) == 1
    assert str(tmp_path) not in err_bad

    # R1 hardening: embedded CR/LF and cross-OS separators in target_label stay single-line & path-free.
    synth_home = "/".join(("", "home", "secret"))
    rc_inj = cplm_turnkey.main(
        [
            "--evaluate-lazy-tree2-policy",
            f"{synth_home}/dir\\bad\r\nlabel.cplm.safetensors",
            "--allowed-root",
            str(outside_dir),
        ]
    )
    err_inj = capsys.readouterr().err
    assert rc_inj == 2
    assert "\r" not in err_inj.rstrip("\r\n")
    assert "\n" not in err_inj.rstrip("\r\n")
    assert synth_home not in err_inj
    assert "dir\\" not in err_inj


def test_wave15_orphan2_validate_quant_gate_receipt_file_and_cli(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cal = quant_gate_protocol.NUMERIC_CALIBRATION
    valid_protocol = dict(quant_gate_protocol.RELEASE_PROTOCOL)
    valid_protocol["isolation"] = {s: "windows-sandbox" for s in quant_gate_protocol.REQUIRED_SUITES}
    receipt_doc = {
        "protocol": valid_protocol,
        "runtime": {"llama_server": {"version": {"output": cal["llama_server_version"]}}},
        "numeric_check": {"ctx_size": cal["ctx_size"], "n_gpu_layers": cal["n_gpu_layers"]},
    }
    rec_path = tmp_path / "quant_gate.json"
    rec_path.write_text(json.dumps(receipt_doc, sort_keys=True), encoding="utf-8")

    direct = quant_gate_protocol.validate_quant_gate_receipt_file(rec_path, allowed_root=tmp_path)
    assert direct["protocol_shortfalls"] == []
    assert direct["warnings"] == []
    assert direct["calibration"]["matches_calibration"] is True

    rc = quant_gate_protocol.main(
        ["--validate-receipt", str(rec_path), "--allowed-root", str(tmp_path), "--quant", "q4_0"]
    )
    captured = capsys.readouterr()
    assert rc == 0, captured.err
    cli_out = json.loads(captured.out)
    assert cli_out["valid"] is False
    assert cli_out["protocol_shortfalls"] == []
    assert any("missing from receipt" in g for g in cli_out["evidence_gaps"])

    # Duplicate keys rejected.
    dup_path = tmp_path / "dup.json"
    dup_path.write_text('{"a": 1, "a": 2}', encoding="utf-8")
    with pytest.raises(ValueError, match="Duplicate JSON key"):
        quant_gate_protocol.validate_quant_gate_receipt_file(dup_path, allowed_root=tmp_path)
    assert quant_gate_protocol.main(["--validate-receipt", str(dup_path), "--allowed-root", str(tmp_path)]) == 2
    _ = capsys.readouterr()

    # Non-finite constant rejected.
    nan_path = tmp_path / "nan.json"
    nan_path.write_text('{"x": NaN}', encoding="utf-8")
    with pytest.raises(ValueError, match="Non-finite JSON constant"):
        quant_gate_protocol.validate_quant_gate_receipt_file(nan_path, allowed_root=tmp_path)

    # Non-object root rejected.
    arr_path = tmp_path / "arr.json"
    arr_path.write_text("[1, 2, 3]", encoding="utf-8")
    with pytest.raises(ValueError, match="must be an object"):
        quant_gate_protocol.validate_quant_gate_receipt_file(arr_path, allowed_root=tmp_path)

    # Oversized (> 4 MiB) rejected.
    big_path = tmp_path / "big.json"
    big_path.write_bytes(b" " * (4 * 1024 * 1024 + 1))
    with pytest.raises(ValueError, match="out of bounds"):
        quant_gate_protocol.validate_quant_gate_receipt_file(big_path, allowed_root=tmp_path)

    # Outside-root rejected with sanitized stderr.
    sub = tmp_path / "sub"
    sub.mkdir()
    rc_esc = quant_gate_protocol.main(["--validate-receipt", str(rec_path), "--allowed-root", str(sub)])
    err_esc = capsys.readouterr().err
    assert rc_esc == 2
    assert len(err_esc.strip().splitlines()) == 1
    assert str(tmp_path) not in err_esc

    # R1 hardening: embedded CR/LF and cross-OS separators in target_label stay single-line & path-free.
    rc_qinj = quant_gate_protocol.main(
        [
            "--validate-receipt",
            "C:\\secret\\dir/bad\r\nreceipt.json",
            "--allowed-root",
            str(sub),
        ]
    )
    err_qinj = capsys.readouterr().err
    assert rc_qinj == 2
    assert "\r" not in err_qinj.rstrip("\r\n")
    assert "\n" not in err_qinj.rstrip("\r\n")
    assert "C:\\secret" not in err_qinj
    assert "dir/" not in err_qinj


def test_wave15_orphan3_inspect_selected_backend_capabilities(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ORRERY_EXEC_ISOLATION", raising=False)
    unconfigured = execution_guard.inspect_selected_backend_capabilities()
    assert unconfigured == {"configured": False, "capabilities": {"languages": {}, "shells": {}}}

    called_with: list[dict[str, Any]] = []

    def _stub_adapter(**kw: Any) -> dict[str, dict[str, str]]:
        called_with.append(kw)
        return {"languages": {"py": "python 3.12"}, "shells": {"bash": "bash 5"}}

    inspected = execution_guard.inspect_selected_backend_capabilities(_stub_adapter)
    assert called_with == [{"kind": "capabilities"}]
    assert inspected == {
        "configured": True,
        "capabilities": {"languages": {"py": "python 3.12"}, "shells": {"bash": "bash 5"}},
    }

    with pytest.raises(execution_guard.ExecutionRefused):
        execution_guard.inspect_selected_backend_capabilities("not-callable")  # type: ignore[arg-type]

    monkeypatch.setenv("ORRERY_EXEC_ISOLATION", "")
    with pytest.raises(execution_guard.ExecutionRefused):
        execution_guard.inspect_selected_backend_capabilities()


def test_wave15_orphan4_active_schema_and_tool_protocol_summary(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[str] = []
    orig_active = tool_protocol.active_schema

    def _spy_active() -> str:
        val = orig_active()
        calls.append(val)
        return val

    monkeypatch.setattr(tool_protocol, "active_schema", _spy_active)

    tools_default = tool_protocol.hermes_tools()
    assert calls == [tool_protocol.BUILTIN_SCHEMA]
    assert {t["function"]["name"] for t in tools_default} == set(tool_protocol.ACTIONS)

    summary_default = tool_protocol.tool_protocol_summary()
    assert summary_default["active_schema"] == tool_protocol.BUILTIN_SCHEMA
    assert tool_protocol.BUILTIN_SCHEMA in summary_default["known_schemas"]
    assert tool_protocol.TOOLUSE_SCHEMA in summary_default["known_schemas"]
    assert summary_default["active_actions"] == sorted(tool_protocol.ACTIONS)

    with tool_protocol.use_schema(tool_protocol.TOOLUSE_SCHEMA):
        tools_tu = tool_protocol.hermes_tools()
        assert {t["function"]["name"] for t in tools_tu} == set(tool_protocol.schema_actions(tool_protocol.TOOLUSE_SCHEMA))
        summary_tu = tool_protocol.tool_protocol_summary()
        assert summary_tu["active_schema"] == tool_protocol.TOOLUSE_SCHEMA
        assert summary_tu["active_actions"] == sorted(tool_protocol.schema_actions(tool_protocol.TOOLUSE_SCHEMA))

    assert tool_protocol.tool_protocol_summary()["active_schema"] == tool_protocol.BUILTIN_SCHEMA
