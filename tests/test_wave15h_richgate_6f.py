"""Wave-15H tests: L4c 6-feature contextual logistic richgate and zero-byte hit flags (CPU, 0 mmap)."""
from __future__ import annotations

import io
import json
import math
import os
import sys
import warnings
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from orrery import cplm_lexical as lex

_MMAP_CALLS: list[tuple[Any, ...]] = []
_AUDIT_INSTALLED = False
_AUDIT_ACTIVE = False


def _mmap_audit_hook(event: str, args: tuple[Any, ...]) -> None:
    if _AUDIT_ACTIVE and event == "mmap.__new__":
        _MMAP_CALLS.append(args)
        raise RuntimeError(f"mmap.__new__ is forbidden in Wave-15H tests: {args!r}")


def _ensure_mmap_audit() -> None:
    global _AUDIT_INSTALLED
    if not _AUDIT_INSTALLED:
        sys.addaudithook(_mmap_audit_hook)
        _AUDIT_INSTALLED = True


@pytest.fixture(autouse=True)
def _cpu_only_no_mmap(monkeypatch: pytest.MonkeyPatch):
    global _AUDIT_ACTIVE
    _ensure_mmap_audit()
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "-1")
    monkeypatch.setenv("HIP_VISIBLE_DEVICES", "")
    monkeypatch.setenv("ROCR_VISIBLE_DEVICES", "")
    monkeypatch.setenv("OMP_NUM_THREADS", "2")
    assert not torch.cuda.is_available()
    _MMAP_CALLS.clear()
    _AUDIT_ACTIVE = True
    try:
        yield
        assert len(_MMAP_CALLS) == 0, f"Unexpected mmap.__new__ calls: {_MMAP_CALLS}"
    finally:
        _AUDIT_ACTIVE = False


def _try_symlink(link: Path, target: Path, *, is_dir: bool = False) -> bool:
    try:
        os.symlink(str(target), str(link), target_is_directory=is_dir)
        return True
    except (OSError, NotImplementedError):
        return False


def _make_group(rows: list[tuple[int, list[tuple[int, float]]]]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rows_sorted = sorted(rows, key=lambda r: r[0])
    keys = np.array([r[0] for r in rows_sorted], dtype=np.uint32)
    ptr = np.zeros(len(rows_sorted) + 1, dtype=np.uint32)
    ids_list: list[int] = []
    w_list: list[float] = []
    for i, (_k, items) in enumerate(rows_sorted):
        for tok, w in items:
            ids_list.append(tok)
            w_list.append(w)
        ptr[i + 1] = len(ids_list)
    return (
        keys,
        ptr,
        np.array(ids_list, dtype=np.uint16),
        np.array(w_list, dtype=np.float32),
    )


def _make_multi_regime_dataset(seed: int, n_per_regime: int = 240) -> dict[str, np.ndarray]:
    """Build synthetic multi-regime dataset matching Wave-15G Track A L4c dynamics.

    Regime A (sharp bi+skip hit, uncertain base, low pointer_seen_mass): lexical wins strongly.
    Regime B (no bi/skip hit, confident base, high pointer_seen_mass): base/pointer wins strongly.
    Regime C (mixed uni-only partial hit): intermediate regime.
    """
    rng = np.random.default_rng(seed)
    n = n_per_regime * 3
    ent = np.empty(n, dtype=np.float64)
    lmp = np.empty(n, dtype=np.float64)
    hbi = np.empty(n, dtype=np.float64)
    hsk = np.empty(n, dtype=np.float64)
    psm = np.empty(n, dtype=np.float64)
    base_p = np.empty(n, dtype=np.float64)
    base_out = np.empty(n, dtype=np.float64)
    lex_py = np.empty(n, dtype=np.float64)
    lex_act = np.ones(n, dtype=np.float64)
    lex_conf = np.empty(n, dtype=np.float64)
    base_novel = np.ones(n, dtype=np.float64)
    morph_y = np.zeros(n, dtype=np.float64)
    morph_act = np.zeros(n, dtype=np.float64)
    tok_bytes = rng.integers(1, 5, size=n).astype(np.float64)

    # Regime A: sharp bigram + skip-bigram hits where lexical is highly accurate.
    s = slice(0, n_per_regime)
    ent[s] = rng.uniform(4.5, 6.5, n_per_regime)
    lmp[s] = rng.uniform(0.72, 0.96, n_per_regime)
    hbi[s] = 1.0
    hsk[s] = 1.0
    psm[s] = rng.uniform(0.05, 0.25, n_per_regime)
    base_out[s] = 1.0 - psm[s]
    base_p[s] = rng.uniform(0.005, 0.03, n_per_regime)
    lex_py[s] = rng.uniform(0.65, 0.92, n_per_regime)
    lex_conf[s] = lmp[s]

    # Regime B: base/pointer confident and lexical has no bi/skip hit (misses target).
    s = slice(n_per_regime, 2 * n_per_regime)
    ent[s] = rng.uniform(0.3, 1.4, n_per_regime)
    lmp[s] = rng.uniform(0.05, 0.22, n_per_regime)
    hbi[s] = 0.0
    hsk[s] = 0.0
    psm[s] = rng.uniform(0.60, 0.85, n_per_regime)
    base_out[s] = 1.0 - psm[s]
    base_p[s] = rng.uniform(0.20, 0.45, n_per_regime)
    lex_py[s] = rng.uniform(0.0, 0.008, n_per_regime)
    lex_conf[s] = lmp[s]

    # Regime C: moderate uni-only hit where base and lexical are competitive.
    s = slice(2 * n_per_regime, n)
    ent[s] = rng.uniform(2.0, 3.8, n_per_regime)
    lmp[s] = rng.uniform(0.30, 0.55, n_per_regime)
    hbi[s] = rng.integers(0, 2, n_per_regime).astype(np.float64)
    hsk[s] = 0.0
    psm[s] = rng.uniform(0.25, 0.50, n_per_regime)
    base_out[s] = 1.0 - psm[s]
    base_p[s] = rng.uniform(0.05, 0.14, n_per_regime)
    lex_py[s] = np.where(hbi[s] > 0.5, rng.uniform(0.25, 0.45, n_per_regime), rng.uniform(0.04, 0.12, n_per_regime))
    lex_conf[s] = lmp[s]

    features = lex.build_richgate_6f_features(ent, lmp, hbi, hsk, psm)
    return {
        "features": features,
        "base_novel_entropy": ent,
        "lex_max_prob": lmp,
        "has_bigram_hit": hbi,
        "has_skip_hit": hsk,
        "pointer_seen_mass": psm,
        "base_p": base_p,
        "base_outside": base_out,
        "lex_p_y": lex_py,
        "lex_active_mass": lex_act,
        "lex_confidence": lex_conf,
        "base_novel": base_novel,
        "morph_y": morph_y,
        "morph_active": morph_act,
        "token_bytes": tok_bytes,
    }


# ---------------------------------------------------------------------------
# 1. score_lex & score_lex_with_hits (backward compat + causal hit masking)
# ---------------------------------------------------------------------------


def test_score_lex_backward_compat_and_causal_hit_flags() -> None:
    v = 128
    sep = 15
    shift = (v - 1).bit_length()  # 7
    groups = {
        "uni": _make_group([(10, [(20, 0.5), (21, 0.5)])]),
        "bi": _make_group([((9 << shift) | 10, [(30, 0.8), (31, 0.2)])]),
        "skip": _make_group([((8 << shift) | 10, [(40, 0.6)])]),
    }

    # Unseen bi + skip + uni candidates: scales=(1.0, 1.0, 0.5)
    ctx = [5, 8, 9, 10]
    res3 = lex.score_lex(groups, ctx, 30, vocab_size=v, sep_token_id=sep)
    assert isinstance(res3, tuple) and len(res3) == 3
    p3, cov3, conf3 = res3
    expected_total = 0.5 + 0.5 + 0.8 + 0.2 + 0.6 * 0.5  # 2.3
    assert math.isclose(p3, 0.8 / expected_total, rel_tol=1e-6)
    assert cov3 == 1.0
    assert math.isclose(conf3, 0.8 / expected_total, rel_tol=1e-6)

    res5 = lex.score_lex(groups, ctx, 30, vocab_size=v, sep_token_id=sep, return_hit_flags=True)
    assert isinstance(res5, lex.LexScoreWithHits) and len(res5) == 5
    assert res5.has_bigram_hit is True
    assert res5.has_skip_hit is True
    assert res5[:3] == res3

    res_wrap = lex.score_lex_with_hits(groups, ctx, 30, vocab_size=v, sep_token_id=sep)
    assert res_wrap == res5

    # Mask out ALL bigram candidates (30, 31) as seen successors -> has_bigram_hit must be False.
    ctx_bi_masked = [5, 30, 31, 8, 9, 10]
    r_bm = lex.score_lex_with_hits(groups, ctx_bi_masked, 40, vocab_size=v, sep_token_id=sep)
    assert r_bm.coverage == 1.0
    assert r_bm.has_bigram_hit is False
    assert r_bm.has_skip_hit is True

    # First valid token in segment is NOT a seen successor (matches score_lane07.cpp BuildSeenSuccessors).
    groups_first = {"bi": _make_group([((9 << shift) | 10, [(30, 0.7)])])}
    r_first = lex.score_lex_with_hits(groups_first, [30, 9, 10], 30, vocab_size=v, sep_token_id=sep)
    assert r_first.has_bigram_hit is True
    assert r_first.coverage == 1.0

    # Separator resets both seen successors and segment start (so skip before sep is excluded).
    r_sep = lex.score_lex_with_hits(groups, [30, 31, 40, sep, 8, 9, 10], 30, vocab_size=v, sep_token_id=sep)
    assert r_sep.has_bigram_hit is True
    assert r_sep.has_skip_hit is True

    r_sep_short = lex.score_lex_with_hits(groups, [8, sep, 9, 10], 30, vocab_size=v, sep_token_id=sep)
    assert r_sep_short.has_bigram_hit is True
    assert r_sep_short.has_skip_hit is False  # prev2 is across separator

    # Zero/non-positive weights never produce a hit flag.
    groups_zero = {
        "uni": _make_group([(10, [(20, 0.5)])]),
        "bi": _make_group([((9 << shift) | 10, [(30, 0.0)])]),
        "skip": _make_group([((8 << shift) | 10, [(40, 0.0)])]),
    }
    r_zero = lex.score_lex_with_hits(groups_zero, [8, 9, 10], 20, vocab_size=v, sep_token_id=sep)
    assert r_zero.coverage == 1.0
    assert r_zero.has_bigram_hit is False
    assert r_zero.has_skip_hit is False

    # Padding/invalid last or target -> all zeros / False.
    assert lex.score_lex_with_hits(groups, [v, v], 30, vocab_size=v, sep_token_id=sep) == (0.0, 0.0, 0.0, False, False)
    assert lex.score_lex_with_hits(groups, [8, 9, 10], v, vocab_size=v, sep_token_id=sep) == (0.0, 0.0, 0.0, False, False)
    assert lex.score_lex_with_hits({}, [8, 9, 10], 30, vocab_size=v, sep_token_id=sep) == (0.0, 0.0, 0.0, False, False)


def test_score_lex_rejects_corrupt_indptr() -> None:
    bad = {"uni": (np.array([10], dtype=np.uint32), np.array([0], dtype=np.uint32), np.array([20], dtype=np.uint16), np.array([0.5], dtype=np.float32))}
    with pytest.raises(ValueError, match="indptr length"):
        lex.score_lex_with_hits(bad, [10], 20, vocab_size=64, sep_token_id=15)


# ---------------------------------------------------------------------------
# 2. ContextualRichgate6F fitting, evaluation, stability & JSON validation
# ---------------------------------------------------------------------------


def test_fit_eval_richgate_6f_improves_heldout_bpb_and_separates_regimes() -> None:
    tr = _make_multi_regime_dataset(seed=17, n_per_regime=240)
    va = _make_multi_regime_dataset(seed=89, n_per_regime=160)

    gate = lex.fit_contextual_richgate_6f(
        tr["features"],
        base_p=tr["base_p"],
        base_outside=tr["base_outside"],
        lex_p_y=tr["lex_p_y"],
        lex_active_mass=tr["lex_active_mass"],
        base_novel=tr["base_novel"],
        morph_y=tr["morph_y"],
        morph_active=tr["morph_active"],
        token_bytes=tr["token_bytes"],
        l2=1e-2,
    )
    assert gate.converged is True
    assert gate.schema_version == lex.CONTEXTUAL_RICHGATE_6F_SCHEMA
    assert gate.stem_mode == "uniform"
    assert len(gate.weights) == 6
    assert len(gate.feature_mean) == 5
    assert len(gate.feature_std) == 5
    assert all(s >= 1e-6 for s in gate.feature_std)

    m = lex.evaluate_richgate_6f_metrics(
        gate,
        va["features"],
        base_p=va["base_p"],
        base_outside=va["base_outside"],
        lex_p_y=va["lex_p_y"],
        lex_active_mass=va["lex_active_mass"],
        base_novel=va["base_novel"],
        morph_y=va["morph_y"],
        morph_active=va["morph_active"],
        token_bytes=va["token_bytes"],
        lex_confidence=va["lex_confidence"],
        legacy_strength=0.70,
    )
    assert m["bpb"] < m["legacy_bpb"]
    assert m["delta_bpb_vs_legacy"] < -0.05
    assert m["nll_nats"] < m["legacy_nll_nats"]

    # Sharp bi+skip hit regime should gate > 0.75; confident base/pointer miss should gate < 0.20.
    a_val = lex.eval_contextual_richgate_6f(gate, va["features"])
    assert float(a_val[:160].mean()) > 0.75
    assert float(a_val[160:320].mean()) < 0.20

    # Constant feature column clamps feature_std >= 1e-6 without NaN/Inf.
    feats_const = tr["features"].copy()
    feats_const[:, 4] = 0.0
    gate_const = lex.fit_contextual_richgate_6f(
        feats_const,
        base_p=tr["base_p"],
        base_outside=tr["base_outside"],
        lex_p_y=tr["lex_p_y"],
        lex_active_mass=tr["lex_active_mass"],
        l2=1e-2,
    )
    assert gate_const.feature_std[3] == 1e-6
    assert all(math.isfinite(w) for w in gate_const.weights)

    # Stronger L2 shrinks non-intercept norm relative to weak L2.
    gate_heavy = lex.fit_contextual_richgate_6f(
        tr["features"],
        base_p=tr["base_p"],
        base_outside=tr["base_outside"],
        lex_p_y=tr["lex_p_y"],
        lex_active_mass=tr["lex_active_mass"],
        l2=1.0,
    )
    norm_light = math.sqrt(sum(w * w for w in gate.weights[1:]))
    norm_heavy = math.sqrt(sum(w * w for w in gate_heavy.weights[1:]))
    assert norm_heavy < norm_light


def test_richgate_6f_extreme_logits_numerical_stability() -> None:
    gate_ext = lex.ContextualRichgate6F(
        weights=(0.0, 500.0, 0.0, 0.0, 0.0, 0.0),
        feature_mean=(0.0, 0.0, 0.0, 0.0, 0.0),
        feature_std=(1.0, 1.0, 1.0, 1.0, 1.0),
    )
    feats = np.array(
        [
            [1.0, -500.0, 0.0, 0.0, 0.0, 0.0],
            [1.0, -1.0, 0.0, 0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [1.0, 1.0, 0.0, 0.0, 0.0, 0.0],
            [1.0, 500.0, 0.0, 0.0, 0.0, 0.0],
        ],
        dtype=np.float64,
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        probs = lex.eval_contextual_richgate_6f(gate_ext, feats)
    assert len(caught) == 0, f"Unexpected warnings on extreme logits: {caught}"
    assert np.all(np.isfinite(probs))
    assert np.all((probs >= 0.0) & (probs <= 1.0))
    assert probs[0] < 1e-100
    assert math.isclose(probs[2], 0.5, abs_tol=1e-12)
    assert probs[4] == 1.0


def test_richgate_6f_receipt_roundtrip_legacy_fallback_and_validation() -> None:
    gate = lex.ContextualRichgate6F(
        weights=(-0.45, -0.40, 0.21, 0.62, 0.52, -0.30),
        feature_mean=(3.0, 0.4, 0.5, 0.3, 0.2),
        feature_std=(1.2, 0.2, 0.5, 0.45, 0.15),
        l2=1e-2,
        train_samples=512,
        converged=True,
        iterations=18,
        train_nll=1.2345,
    )
    raw = json.dumps(gate.to_receipt_dict(), allow_nan=False)
    decoded = lex.ContextualRichgate6F.from_receipt_dict(json.loads(raw))
    assert decoded == gate
    assert gate.to_receipt_dict()["param_bytes"] == 128

    # Missing contextual_richgate_6f preserves legacy <= 0.70 gating.
    assert lex.load_contextual_richgate_6f_from_receipt({}) is None
    assert lex.load_contextual_richgate_6f_from_receipt({"contextual_richgate_6f": None}) is None
    assert lex.load_contextual_richgate_6f_from_receipt({"contextual_richgate_6f": gate.to_receipt_dict()}) == gate

    p_leg, a_leg = lex.blend_with_contextual_richgate_6f(
        np.array([0.2, 0.3]),
        np.array([0.8, 0.7]),
        np.array([0.5, 0.1]),
        np.array([1.0, 1.0]),
        gate=None,
        legacy_strength=0.70,
        lex_confidence=np.array([1.0, 0.0]),
    )
    assert np.allclose(a_leg, [0.70, 0.35])
    assert np.all((p_leg > 0.0) & (p_leg <= 1.0))

    with pytest.raises(ValueError, match="legacy_strength"):
        lex.blend_with_contextual_richgate_6f(
            np.array([0.2]),
            np.array([0.8]),
            np.array([0.5]),
            np.array([1.0]),
            gate=None,
            legacy_strength=0.75,
        )

    base = gate.to_receipt_dict()
    bad_cases: list[dict[str, Any]] = [
        {**base, "schema_version": "wrong_v0"},
        {**base, "feature_names": ["a", "b", "c", "d", "e", "f"]},
        {**base, "weights": list(base["weights"][:5])},
        {**base, "weights": [*base["weights"], 0.1]},
        {**base, "feature_mean": list(base["feature_mean"][:4])},
        {**base, "feature_std": list(base["feature_std"][:4])},
        {**base, "feature_std": [1.0, 0.0, 1.0, 1.0, 1.0]},
        {**base, "feature_std": [1.0, -0.5, 1.0, 1.0, 1.0]},
        {**base, "weights": [float("nan"), 0.0, 0.0, 0.0, 0.0, 0.0]},
        {**base, "weights": [float("inf"), 0.0, 0.0, 0.0, 0.0, 0.0]},
        {**base, "weights": [True, 0.0, 0.0, 0.0, 0.0, 0.0]},
        {**base, "feature_mean": ["0.0", 0.0, 0.0, 0.0, 0.0]},
        {**base, "l2": True},
        {**base, "l2": -0.01},
        {**base, "stem_mode": "prior"},
        {**base, "train_samples": True},
        {**base, "converged": 1},
        {**base, "param_bytes": 64},
        {**base, "l2": 10**400},
    ]
    for bad in bad_cases:
        with pytest.raises(ValueError):
            lex.ContextualRichgate6F.from_receipt_dict(bad)


# ---------------------------------------------------------------------------
# 3. Path-confined CLI round-trip, symlink/traversal escapes & zip-bomb guards
# ---------------------------------------------------------------------------


def test_cli_richgate_6f_npz_and_jsonl_roundtrip_and_confinement(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    root = tmp_path / "allowed"
    root.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()

    tr = _make_multi_regime_dataset(seed=17, n_per_regime=120)
    va = _make_multi_regime_dataset(seed=43, n_per_regime=90)

    tr_npz = root / "train.npz"
    va_npz = root / "val.npz"
    np.savez(tr_npz, **tr)
    np.savez(va_npz, **va)
    receipt_p = root / "richgate.json"

    rc = lex.main([
        "--fit-richgate-6f", str(tr_npz),
        "--richgate-out", str(receipt_p),
        "--l2", "0.01",
        "--allowed-root", str(root),
    ])
    assert rc == 0
    fit_out = json.loads(capsys.readouterr().out)
    assert fit_out["kind"] == "fit_richgate_6f"
    assert receipt_p.is_file()
    assert not list(root.glob(".richgate6f_*.tmp"))

    rc_ev = lex.main([
        "--eval-richgate-6f", str(va_npz),
        "--richgate-in", str(receipt_p),
        "--allowed-root", str(root),
    ])
    assert rc_ev == 0
    ev_out = json.loads(capsys.readouterr().out)
    assert ev_out["kind"] == "eval_richgate_6f"
    assert ev_out["metrics"]["delta_bpb_vs_legacy"] < -0.05

    # Wrapper receipt {"contextual_richgate_6f": {...}} is also accepted.
    wrapper_p = root / "wrapper.json"
    wrapper_p.write_text(
        json.dumps({"contextual_richgate_6f": json.loads(receipt_p.read_text(encoding="utf-8"))}),
        encoding="utf-8",
    )
    rc_w = lex.main([
        "--eval-richgate-6f", str(va_npz),
        "--richgate-in", str(wrapper_p),
        "--allowed-root", str(root),
    ])
    assert rc_w == 0
    assert json.loads(capsys.readouterr().out)["metrics"]["bpb"] == pytest.approx(ev_out["metrics"]["bpb"])

    # JSONL round-trip using individual columns + bool hit flags.
    tr_jsonl = root / "train.jsonl"
    va_jsonl = root / "val.jsonl"
    for path, ds in ((tr_jsonl, tr), (va_jsonl, va)):
        lines = []
        for i in range(ds["base_p"].shape[0]):
            lines.append(
                json.dumps(
                    {
                        "base_novel_entropy": float(ds["base_novel_entropy"][i]),
                        "lex_max_prob": float(ds["lex_max_prob"][i]),
                        "has_bigram_hit": bool(ds["has_bigram_hit"][i] > 0.5),
                        "has_skip_hit": bool(ds["has_skip_hit"][i] > 0.5),
                        "pointer_seen_mass": float(ds["pointer_seen_mass"][i]),
                        "base_p": float(ds["base_p"][i]),
                        "base_outside": float(ds["base_outside"][i]),
                        "lex_p_y": float(ds["lex_p_y"][i]),
                        "lex_active_mass": float(ds["lex_active_mass"][i]),
                        "lex_confidence": float(ds["lex_confidence"][i]),
                        "token_bytes": float(ds["token_bytes"][i]),
                    }
                )
            )
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    jl_out = root / "rg_jsonl.json"
    assert (
        lex.main([
            "--fit-richgate-6f", str(tr_jsonl),
            "--richgate-out", str(jl_out),
            "--allowed-root", str(root),
        ])
        == 0
    )
    capsys.readouterr()
    assert (
        lex.main([
            "--eval-richgate-6f", str(va_jsonl),
            "--richgate-in", str(jl_out),
            "--allowed-root", str(root),
        ])
        == 0
    )
    jl_ev = json.loads(capsys.readouterr().out)
    assert jl_ev["metrics"]["bpb"] == pytest.approx(ev_out["metrics"]["bpb"], abs=1e-9)

    # Missing --allowed-root / missing paired args fail closed via SystemExit.
    with pytest.raises(SystemExit):
        lex.main(["--fit-richgate-6f", str(tr_npz), "--richgate-out", str(receipt_p)])
    with pytest.raises(SystemExit):
        lex.main(["--fit-richgate-6f", str(tr_npz), "--allowed-root", str(root)])
    with pytest.raises(SystemExit):
        lex.main(["--eval-richgate-6f", str(va_npz), "--allowed-root", str(root)])

    # Traversal / outside-root rejection on input and output.
    ext_npz = outside / "ext.npz"
    np.savez(ext_npz, **tr)
    with pytest.raises(ValueError, match="outside"):
        lex.main([
            "--fit-richgate-6f", str(ext_npz),
            "--richgate-out", str(root / "out2.json"),
            "--allowed-root", str(root),
        ])
    with pytest.raises(ValueError, match="outside"):
        lex.main([
            "--fit-richgate-6f", str(tr_npz),
            "--richgate-out", str(outside / "escape.json"),
            "--allowed-root", str(root),
        ])
    with pytest.raises(ValueError, match="outside"):
        lex.main([
            "--eval-richgate-6f", str(va_npz),
            "--richgate-in", str(root / ".." / "outside" / "escape.json"),
            "--allowed-root", str(root),
        ])
    # In-place overwrite refused.
    with pytest.raises(ValueError, match="in-place"):
        lex.main([
            "--fit-richgate-6f", str(tr_npz),
            "--richgate-out", str(tr_npz),
            "--allowed-root", str(root),
        ])

    # Symlink escape refused when OS allows symlinks.
    sym_in = root / "sym_ext.npz"
    if _try_symlink(sym_in, ext_npz):
        with pytest.raises(ValueError, match="symlink|outside"):
            lex.main([
                "--fit-richgate-6f", str(sym_in),
                "--richgate-out", str(root / "sym_out.json"),
                "--allowed-root", str(root),
            ])

    # Object-dtype .npz (pickle payload) refused fail-closed.
    obj_npz = root / "obj.npz"
    np.savez(obj_npz, base_p=np.array([{"x": 1}], dtype=object))
    with pytest.raises(ValueError):
        lex.main([
            "--fit-richgate-6f", str(obj_npz),
            "--richgate-out", str(root / "obj_out.json"),
            "--allowed-root", str(root),
        ])

    # Oversized uncompressed member inside .npz refused during streaming decompression.
    bomb_buf = io.BytesIO()
    with zipfile.ZipFile(bomb_buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("huge.npy", b"\x00" * (lex._MAX_RICHGATE_FEATURES_BYTES + 1024))
    bomb_p = root / "bomb.npz"
    bomb_p.write_bytes(bomb_buf.getvalue())
    with pytest.raises(ValueError, match="uncompressed stream exceeds cap"):
        lex.main([
            "--fit-richgate-6f", str(bomb_p),
            "--richgate-out", str(root / "bomb_out.json"),
            "--allowed-root", str(root),
        ])

    # Spoofed Central Directory file_size (claiming 16 bytes when stream is >64 MiB) is still caught.
    import struct as _struct

    spoof_raw = bytearray(bomb_buf.getvalue())
    eocd = spoof_raw.rfind(b"PK\x05\x06")
    cd_off = _struct.unpack_from("<I", spoof_raw, eocd + 16)[0]
    assert spoof_raw[cd_off : cd_off + 4] == b"PK\x01\x02"
    _struct.pack_into("<I", spoof_raw, cd_off + 24, 16)
    spoof_p = root / "spoof_bomb.npz"
    spoof_p.write_bytes(bytes(spoof_raw))
    with pytest.raises(ValueError, match="uncompressed stream exceeds cap|Bad CRC-32|local/CD metadata mismatch"):
        lex.main([
            "--fit-richgate-6f", str(spoof_p),
            "--richgate-out", str(root / "spoof_out.json"),
            "--allowed-root", str(root),
        ])

    # uint8 -> float64 8x projected-byte amplification exceeding 64 MiB cap is rejected before float64 cast.
    amp_u8 = np.zeros(lex._MAX_RICHGATE_FEATURES_BYTES // 8 + 1024, dtype=np.uint8)
    amp_npz = root / "amp_u8.npz"
    np.savez(amp_npz, base_p=amp_u8)
    with pytest.raises(ValueError, match="projected float64 size"):
        lex.main([
            "--fit-richgate-6f", str(amp_npz),
            "--richgate-out", str(root / "amp_out.json"),
            "--allowed-root", str(root),
        ])

    # Continuous .npz column must reject bool dtype.
    bool_tr = dict(tr)
    bool_tr["base_p"] = np.ones(tr["base_p"].shape[0], dtype=bool)
    bool_npz = root / "bool_base_p.npz"
    np.savez(bool_npz, **bool_tr)
    with pytest.raises(ValueError, match="bool dtype"):
        lex.main([
            "--fit-richgate-6f", str(bool_npz),
            "--richgate-out", str(root / "bool_out.json"),
            "--allowed-root", str(root),
        ])

    # Huge JSON integer (10**400) raises ValueError (not OverflowError) in .jsonl input.
    huge_int_jsonl = root / "huge_int.jsonl"
    huge_int_jsonl.write_text(
        '{"base_novel_entropy":' + str(10**400)
        + ',"lex_max_prob":0.5,"has_bigram_hit":true,"has_skip_hit":false,'
        + '"pointer_seen_mass":0.2,"base_p":0.1,"base_outside":0.8,"lex_p_y":0.5,"lex_active_mass":1.0}\n',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="finite number"):
        lex.main([
            "--fit-richgate-6f", str(huge_int_jsonl),
            "--richgate-out", str(root / "huge_int_out.json"),
            "--allowed-root", str(root),
        ])

    # Explicit NPY v3.0 (.npy magic \x93NUMPY\x03\x00 + <I UTF-8 header) round-trip in .npz (no private NumPy API).
    def _encode_npy_v3(arr: np.ndarray) -> bytes:
        hdr_text = (
            "{'descr': "
            + repr(np.lib.format.dtype_to_descr(arr.dtype))
            + ", 'fortran_order': False, 'shape': "
            + repr(tuple(int(d) for d in arr.shape))
            + ", }"
        )
        hdr_b = hdr_text.encode("utf-8")
        pad = (64 - ((10 + len(hdr_b) + 1) % 64)) % 64
        hdr_padded = hdr_b + b" " * pad + b"\n"
        return b"\x93NUMPY\x03\x00" + _struct.pack("<I", len(hdr_padded)) + hdr_padded + np.ascontiguousarray(arr).tobytes()

    v3_buf = io.BytesIO()
    with zipfile.ZipFile(v3_buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for k, v in va.items():
            zf.writestr(f"{k}.npy", _encode_npy_v3(v))
    v3_npz = root / "val_v3.npz"
    v3_npz.write_bytes(v3_buf.getvalue())
    rc_v3 = lex.main([
        "--eval-richgate-6f", str(v3_npz),
        "--richgate-in", str(receipt_p),
        "--allowed-root", str(root),
    ])
    assert rc_v3 == 0
    v3_ev = json.loads(capsys.readouterr().out)
    assert v3_ev["metrics"]["bpb"] == pytest.approx(ev_out["metrics"]["bpb"], abs=1e-12)

    # Crafted NPY v3.0 header with negative dimension in shape fails closed with ValueError.
    neg_hdr = b"{'descr': '<f8', 'fortran_order': False, 'shape': (-4,), }\n"
    neg_npy = b"\x93NUMPY\x03\x00" + _struct.pack("<I", len(neg_hdr)) + neg_hdr
    neg_buf = io.BytesIO()
    with zipfile.ZipFile(neg_buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("base_p.npy", neg_npy)
    neg_npz = root / "neg_shape.npz"
    neg_npz.write_bytes(neg_buf.getvalue())
    with pytest.raises(ValueError, match="invalid shape"):
        lex.main([
            "--fit-richgate-6f", str(neg_npz),
            "--richgate-out", str(root / "neg_out.json"),
            "--allowed-root", str(root),
        ])

    # NaN feature rejected fail-closed.
    nan_tr = dict(tr)
    nan_tr["base_p"] = tr["base_p"].copy()
    nan_tr["base_p"][0] = float("nan")
    nan_npz = root / "nan.npz"
    np.savez(nan_npz, **nan_tr)
    with pytest.raises(ValueError, match="non-finite"):
        lex.main([
            "--fit-richgate-6f", str(nan_npz),
            "--richgate-out", str(root / "nan_out.json"),
            "--allowed-root", str(root),
        ])
