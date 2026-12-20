"""C13-D: intra-document attention backend selection, ROCm flex self-check/fallback, receipt plumbing, flex-vs-SDPA parity."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

import orrery.modeling_orrery as modeling  # noqa: E402
from orrery.modeling_orrery import (  # noqa: E402
    INTRA_DOC_BACKENDS,
    GroupedQueryAttention,
    _AttnForwardCtx,
    configure_intra_doc_backend,
    intra_doc_selfcheck,
    set_intra_doc_backend,
)
import orrery.train_lm as train_lm  # noqa: E402
from orrery.tests.test_core_v2_model import _doc_model  # noqa: E402
from orrery.tests.test_train_doc_start_e2e import file_sep_env, run_env  # noqa: E402,F401  (fixtures)


def _backends(model):
    return {m.intra_doc_backend for m in model.modules() if isinstance(m, GroupedQueryAttention)}


# --- selection matrix ------------------------------------------------------------------------------------------------


def test_auto_resolution_matrix(monkeypatch):
    monkeypatch.setattr(torch.version, "hip", None, raising=False)
    model = _doc_model()
    assert configure_intra_doc_backend(model, "auto", "cpu")["resolved"] == "sdpa"
    assert _backends(model) == {"auto"}
    monkeypatch.setattr(torch.version, "hip", "7.0", raising=False)
    monkeypatch.setattr(modeling, "_triton_importable", lambda: False)
    assert configure_intra_doc_backend(model, "auto", "cuda")["resolved"] == "sdpa"
    assert _backends(model) == {"sdpa"}
    monkeypatch.setattr(modeling, "_triton_importable", lambda: True)
    ok_hip = configure_intra_doc_backend(
        model, "auto", "cuda", selfcheck=lambda *a, **k: {"ok": True, "max_rel_err": 0.002}
    )
    assert ok_hip["resolved"] == "flex" and ok_hip["fallback_reason"] is None
    assert _backends(model) == {"flex"}
    monkeypatch.setattr(torch.version, "hip", None, raising=False)
    assert configure_intra_doc_backend(model, "auto", "cuda")["resolved"] == "flex"
    assert configure_intra_doc_backend(model, "sdpa", "cuda")["resolved"] == "sdpa"
    assert _backends(model) == {"sdpa"}


def test_model_without_doc_attention_reports_not_applicable():
    assert configure_intra_doc_backend(torch.nn.Linear(2, 2), "auto", "cpu")["resolved"] == "n/a"


def test_gqa_model_without_intra_doc_mask_reports_not_applicable(monkeypatch):
    monkeypatch.setattr(torch.version, "hip", "7.0", raising=False)
    model = _doc_model()
    model.config.intra_doc_mask = False
    called = []
    info = configure_intra_doc_backend(model, "flex", "cuda", selfcheck=lambda *a, **k: called.append(1))
    assert info["resolved"] == "n/a" and not called and info["fallback_reason"] is None
    assert configure_intra_doc_backend(model, "auto", "cpu")["resolved"] == "n/a"


def test_flex_off_rocm_needs_no_selfcheck(monkeypatch):
    monkeypatch.setattr(torch.version, "hip", None, raising=False)
    called = []
    info = configure_intra_doc_backend(_doc_model(), "flex", "cuda", selfcheck=lambda *a, **k: called.append(1))
    assert info["resolved"] == "flex" and not called and info["selfcheck"] is None


def test_rocm_flex_without_triton_falls_back(monkeypatch, caplog):
    monkeypatch.setattr(torch.version, "hip", "7.0", raising=False)
    monkeypatch.setattr(modeling, "_triton_importable", lambda: False)
    model = _doc_model()
    with caplog.at_level("WARNING", logger="orrery.modeling_orrery"):
        info = configure_intra_doc_backend(model, "flex", "cuda")
    assert info["resolved"] == "sdpa" and "triton" in info["fallback_reason"]
    assert _backends(model) == {"sdpa"}
    assert any("falling back" in r.message for r in caplog.records)


def test_rocm_flex_selfcheck_pass_keeps_flex(monkeypatch):
    monkeypatch.setattr(torch.version, "hip", "7.0", raising=False)
    monkeypatch.setattr(modeling, "_triton_importable", lambda: True)
    seen = {}

    def fake(h, kv, d, device):
        seen["shape"] = (h, kv, d)
        return {"ok": True, "max_rel_err": 0.004}

    model = _doc_model()
    info = configure_intra_doc_backend(model, "flex", "cuda", selfcheck=fake)
    assert info["resolved"] == "flex" and info["fallback_reason"] is None and info["selfcheck"]["ok"]
    assert seen["shape"] == (2, 1, 16)  # the model's own head shape
    assert _backends(model) == {"flex"}


def test_rocm_flex_selfcheck_failure_and_exception_fall_back(monkeypatch):
    monkeypatch.setattr(torch.version, "hip", "7.0", raising=False)
    monkeypatch.setattr(modeling, "_triton_importable", lambda: True)
    model = _doc_model()
    bad = configure_intra_doc_backend(model, "flex", "cuda", selfcheck=lambda *a: {"ok": False, "reason": "mismatch"})
    assert bad["resolved"] == "sdpa" and "mismatch" in bad["fallback_reason"] and _backends(model) == {"sdpa"}
    # The real self-check with a flex path that fails to compile: reported, never raised.
    def boom(device_type):
        raise RuntimeError("flex unavailable")

    monkeypatch.setattr(modeling, "_get_flex_attention", boom)

    def cpu_check(h, kv, d, device):
        return intra_doc_selfcheck(h, kv, d, "cpu", dtype=torch.float32, seq_len=32)

    info = configure_intra_doc_backend(_doc_model(), "flex", "cuda", selfcheck=cpu_check)
    assert info["resolved"] == "sdpa" and info["selfcheck"]["ok"] is False


def test_unknown_backend_rejected():
    with pytest.raises(ValueError):
        configure_intra_doc_backend(_doc_model(), "bogus", "cpu")
    assert INTRA_DOC_BACKENDS == ("auto", "flex", "sdpa")


# --- self-check numerics ---------------------------------------------------------------------------------------------


def test_selfcheck_forward_passes_on_cpu_and_detects_mismatch(monkeypatch):
    ok = intra_doc_selfcheck(4, 2, 16, "cpu", dtype=torch.float32, seq_len=64, backward=False, rel_tol=1e-4)
    assert ok["ok"], ok
    # A broken flex (ignores the block mask: plain full attention) must be caught.
    real = modeling._get_flex_attention

    def broken(device_type):
        flex = real(device_type)
        return lambda q, k, v, block_mask=None, enable_gqa=False: flex(q, k, v, block_mask=None, enable_gqa=enable_gqa)

    monkeypatch.setattr(modeling, "_get_flex_attention", broken)
    bad = intra_doc_selfcheck(4, 2, 16, "cpu", dtype=torch.float32, seq_len=64, backward=False)
    assert not bad["ok"] and bad["max_rel_err"] > 2e-2


def test_selfcheck_reports_flex_exception_instead_of_raising(monkeypatch):
    def boom(device_type):
        raise RuntimeError("triton compile failed")

    monkeypatch.setattr(modeling, "_get_flex_attention", boom)
    info = intra_doc_selfcheck(4, 2, 16, "cpu", dtype=torch.float32, seq_len=64, backward=False)
    assert info["ok"] is False and "triton compile failed" in info["reason"]


# --- HIP cast path ---------------------------------------------------------------------------------------------------


def test_hip_cast_path_fp32_qk_bf16_v_matches_sdpa(monkeypatch):
    """Under HIP, fp32 q/k with bf16 v go through flex after a cast to v's dtype (eager flex would reject them)."""
    monkeypatch.setattr(torch.version, "hip", "7.0", raising=False)
    model = _doc_model()
    gqa = next(m for m in model.modules() if isinstance(m, GroupedQueryAttention))
    gqa.intra_doc_backend = "flex"
    torch.manual_seed(0)
    b, t = 2, 24
    q = torch.randn(b, 2, t, 16)
    k = torch.randn(b, 1, t, 16)
    v = torch.randn(b, 1, t, 16).bfloat16()
    doc = torch.zeros(b, t, dtype=torch.long)
    doc[:, 9:] = 1
    doc[1, 17:] = 2
    ctx = _AttnForwardCtx(doc_ids=doc)
    with torch.no_grad():
        got = gqa._doc_attention(q, k, v, ctx)
        ref = F.scaled_dot_product_attention(
            q.to(v.dtype), k.to(v.dtype), v, attn_mask=ctx.dense_mask(), is_causal=False, enable_gqa=True
        )
    assert got.dtype == torch.bfloat16
    assert float((got.float() - ref.float()).abs().max()) < 1e-2 * float(ref.float().abs().max())  # bf16 rounding


def test_non_hip_path_does_not_cast(monkeypatch):
    monkeypatch.setattr(torch.version, "hip", None, raising=False)
    gqa = next(m for m in _doc_model().modules() if isinstance(m, GroupedQueryAttention))
    gqa.intra_doc_backend = "flex"
    q = torch.randn(1, 2, 8, 16)
    k = torch.randn(1, 1, 8, 16)
    v = torch.randn(1, 1, 8, 16)
    ctx = _AttnForwardCtx(doc_ids=torch.zeros(1, 8, dtype=torch.long))
    with torch.no_grad():
        assert gqa._doc_attention(q, k, v, ctx).dtype == torch.float32


# --- CLI / receipt plumbing --------------------------------------------------------------------------------------------


def test_cli_flag_parses_with_default_auto():
    from orrery.train_lm import build_arg_parser

    p = build_arg_parser()
    assert p.parse_args([]).intra_doc_backend == "auto"
    assert p.parse_args(["--intra-doc-backend", "sdpa"]).intra_doc_backend == "sdpa"
    with pytest.raises(SystemExit):
        p.parse_args(["--intra-doc-backend", "bogus"])


@pytest.mark.parametrize("backend,requested", [("sdpa", "sdpa"), ("auto", "auto"), ("flex", "flex")])
def test_train_lm_cpu_run_records_backend_in_run_end(file_sep_env, backend, requested):
    """End to end on CPU: the CLI value reaches the modules and the receipt records requested vs resolved.

    ``flex`` on CPU is resolved to sdpa at startup (eager flex has no CPU backward)."""
    from orrery.tests.test_training_fixes import _read_jsonl

    env = file_sep_env
    out_dir = env["out"].parent / f"run_{backend}"
    train_lm.main(
        env["argv"]("--out", str(out_dir), "--steps", "2", "--intra-doc-mask", "--doc-shuffle",
                    "--intra-doc-backend", backend)
    )
    end = [e for e in _read_jsonl(out_dir / "metrics.jsonl") if e["event"] == "run_end"][0]
    assert end["intra_doc_backend"] == requested
    assert end["intra_doc_backend_resolved"] == "sdpa"
    assert end["intra_doc_selfcheck"] is None
    expected_reason = "cpu: flex requested, sdpa used" if backend == "flex" else None
    assert end["intra_doc_fallback_reason"] == expected_reason


def test_selfcheck_nonfinite_reports_none_not_infinity(monkeypatch):
    class _Nan:
        def __call__(self, q, k, v, **kw):
            return torch.full_like(q, float("nan"))

    monkeypatch.setattr(modeling, "_get_flex_attention", lambda device_type: _Nan())
    info = intra_doc_selfcheck(4, 2, 16, "cpu", dtype=torch.float32, seq_len=64, backward=False)
    assert info["ok"] is False and info["max_rel_err"] is None
    json.dumps(info, allow_nan=False)


def test_selfcheck_chunked_reference_matches_dense_fp32(monkeypatch):
    """Chunked q_chunk=512 reference (seq_len=768) must match dense FP32 SDPA on fwd and dq/dk/dv (< 1e-5)."""
    from torch.nn import functional as F

    def _dense_ref_as_flex(q, k, v, block_mask=None, enable_gqa=False):
        # Recreate the exact same 4-doc mask used inside intra_doc_selfcheck(batch=2, seq_len=768).
        b, _, t, _ = q.shape
        doc_ids = torch.zeros(b, t, dtype=torch.long, device=q.device)
        for bi in range(b):
            for c in (t // 8 + 7 * bi, t // 2 + 3 * bi, (3 * t) // 4 + 11 * bi):
                doc_ids[bi, c:] += 1
        mask = modeling._AttnForwardCtx(doc_ids=doc_ids).dense_mask()
        return F.scaled_dot_product_attention(
            q.float(), k.float(), v.float(), attn_mask=mask, is_causal=False, enable_gqa=enable_gqa
        )

    monkeypatch.setattr(modeling, "_get_flex_attention", lambda device_type: _dense_ref_as_flex)
    info = intra_doc_selfcheck(4, 2, 32, "cpu", dtype=torch.float32, batch=2, seq_len=768, rel_tol=1e-5, backward=True)
    assert info["ok"], info
    assert info["max_rel_err"] < 1e-5, info


# --- GPU-only parity --------------------------------------------------------------------------------------------------


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA/ROCm device required for compiled flex fwd+bwd")
def test_gpu_flex_vs_sdpa_fwd_bwd_microbench_shape():
    info = intra_doc_selfcheck(16, 4, 64, "cuda", batch=4, seq_len=1024, rel_tol=2e-2)
    assert info["ok"], info
