"""Offline tests for the ZeroGPU throughput bench (orrery-zero/hf_cloud/space_zerogpu_bench + zerogpu_bench.py).

Nothing here contacts the Hub or a Space: config validation, argv parity with the paid worker's d1 recipe and
train_lm's parser, and the quota guard (charge before the call, size factor, UTC-day and rolling-24h caps)."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json

import pytest

from orrery.tests.test_hf_pro_stream import (  # noqa: F401  (_isolated_hf_state is an autouse fixture)
    _HF_CLOUD_DIR,
    _isolated_hf_state,
    _load_module_from_path,
)


@pytest.fixture(scope="module")
def bc():
    return _load_module_from_path("_test_zgb_core", _HF_CLOUD_DIR / "space_zerogpu_bench" / "bench_core.py")


@pytest.fixture()
def zb():
    return _load_module_from_path("_test_zgb_client", _HF_CLOUD_DIR / "zerogpu_bench.py")


def test_d1_recipe_matches_paid_worker(bc):
    ct = _load_module_from_path("_test_zgb_ct", _HF_CLOUD_DIR / "orrery_cloud_train.py")
    d1 = ct.TRAIN_RECIPES["d1"]
    assert tuple(d1["flags"]) == bc.D1_FLAGS
    for key in ("muon_lr", "lr", "seq_len", "warmup"):
        assert d1[key] == bc.D1_SCALARS[key]


def test_default_config_is_the_paid_baseline(bc):
    cfg = bc.validate_config({})
    assert (cfg["preset"], cfg["seq_len"], cfg["batch_size"], cfg["grad_accum"]) == ("zero-core-1b-gqa", 2048, 8, 2)
    assert cfg["compile"] and not cfg["grad_checkpoint"] and not cfg["fp8"]
    assert bc.tokens_per_step(cfg) == 32_768
    assert bc.recipe_changes(cfg) == []


@pytest.mark.parametrize(
    "raw",
    [
        {"data_dir": "/etc"},
        {"batch_size": "8"},
        {"batch_size": True},
        {"steps": 10_000},
        {"preset": "zero-core-7b"},
        {"compile_mode": "model", "compile": False},
        {"label": "../../x"},
        {"max_seconds": float("nan")},
        [1, 2],
    ],
)
def test_validate_config_refuses(bc, raw):
    with pytest.raises(ValueError):
        bc.validate_config(raw)


def test_recipe_changes_flags_quality_risks(bc):
    cfg = bc.validate_config({"fp8": True, "batch_size": 16, "seq_len": 4096, "optim_state_dtype": "bf16"})
    changes = bc.recipe_changes(cfg)
    assert "fp8" in changes and "seq_len=4096" in changes
    assert any(c.startswith("tokens_per_step=") for c in changes)
    assert any(c.startswith("optim_state_dtype=bf16") for c in changes)


def test_argv_parses_with_train_lm_and_carries_d1(bc, tmp_path):
    from orrery import train_lm

    cfg = bc.validate_config({"compile_mode": "model", "no_batched_ns": True, "combine_step_stats": True})
    argv = bc.build_train_argv(cfg, data_dir=tmp_path / "d", tokenizer_dir=tmp_path / "t", out_dir=tmp_path / "o")
    args = train_lm.build_arg_parser().parse_args(argv)
    assert args.preset == "zero-core-1b-gqa" and args.batch_size == 8 and args.grad_accum == 2
    assert args.normuon and args.normuon_beta2 == 0.95 and args.attn_value_residual
    assert args.intra_doc_mask and args.doc_shuffle and args.compile and args.compile_mode == "model"
    assert args.no_batched_ns and args.combine_step_stats and args.no_final_save
    assert args.eval_every == 0 and args.log_every == 1 and args.muon_lr == 1e-3 and args.adam_lr == 6e-4
    assert not args.grad_checkpoint and not args.fp8


def test_steady_state_uses_step_deltas(bc, tmp_path):
    p = tmp_path / "metrics.jsonl"
    rows = [{"event": "run_start"}]
    t = 0.0
    for step, dt in enumerate([20.0, 1.0, 0.5, 0.5, 0.5, 0.5], start=1):
        t += dt
        rows.append({"event": "train", "step": step, "train_seconds": t, "session_tokens": step * 1000})
    p.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    series = bc.step_series(p)
    assert [r["dt"] for r in series] == [20.0, 1.0, 0.5, 0.5, 0.5, 0.5]
    st = bc.steady_state(series)
    assert st["median_step_s"] == 0.5 and st["median_tok_s"] == 2000.0


def test_quota_guard_charges_before_and_refuses_past_cap(zb, tmp_path):
    ledger = tmp_path / "ledger.json"
    log = tmp_path / "calls.jsonl"
    rec = zb.guard_and_charge("xlarge", 100, label="a", max_daily_minutes=10, ledger_path=ledger, call_log=log)
    assert rec["charge_s"] == 200.0
    assert zb.quota_status(ledger_path=ledger, call_log=log)["ledger_used_s"] == 200.0
    zb.guard_and_charge("large", 300, label="b", max_daily_minutes=10, ledger_path=ledger, call_log=log)
    with pytest.raises(zb.zh.ZeroGPUQuotaExceeded):
        zb.guard_and_charge("large", 101, label="c", max_daily_minutes=10, ledger_path=ledger, call_log=log)
    assert zb.quota_status(ledger_path=ledger, call_log=log)["ledger_used_s"] == 500.0  # refused call not charged


def test_quota_guard_never_exceeds_pro_quota(zb, tmp_path):
    ledger = tmp_path / "ledger.json"
    log = tmp_path / "calls.jsonl"
    zb.zh.record_burst_usage(40 * 60 - 50, ledger_path=ledger)
    with pytest.raises(zb.zh.ZeroGPUQuotaExceeded):
        zb.guard_and_charge("large", 60, label="x", max_daily_minutes=500, ledger_path=ledger, call_log=log)


def test_quota_guard_rolling_window_spans_utc_midnight(zb, tmp_path):
    """Charges made late yesterday (UTC) still count: HF resets the quota 24 h after first use, not at midnight."""
    ledger = tmp_path / "ledger.json"
    log = tmp_path / "calls.jsonl"
    earlier = datetime.now(timezone.utc) - timedelta(hours=3)
    log.write_text(json.dumps({"event": "charge", "time_utc": earlier.isoformat(), "charge_s": 550.0}) + "\n",
                   encoding="utf-8")
    with pytest.raises(zb.zh.ZeroGPUQuotaExceeded):
        zb.guard_and_charge("large", 60, label="x", max_daily_minutes=10, ledger_path=ledger, call_log=log)
    old = datetime.now(timezone.utc) - timedelta(hours=25)
    log.write_text(json.dumps({"event": "charge", "time_utc": old.isoformat(), "charge_s": 550.0}) + "\n",
                   encoding="utf-8")
    zb.guard_and_charge("large", 60, label="y", max_daily_minutes=10, ledger_path=ledger, call_log=log)


def test_run_dry_run_charges_nothing(zb, tmp_path):
    ledger = tmp_path / "ledger.json"
    log = tmp_path / "calls.jsonl"
    plan = zb.run("ns/space", "xlarge", {"label": "dry"}, 120, execute=False, call_log=log, ledger_path=ledger)
    assert plan["dry_run"] and plan["charge_s"] == 240.0
    assert not log.exists() and zb.quota_status(ledger_path=ledger, call_log=log)["ledger_used_s"] == 0.0


@pytest.fixture()
def bench_app(monkeypatch):
    import sys

    monkeypatch.syspath_prepend(str(_HF_CLOUD_DIR / "space_zerogpu_bench"))
    monkeypatch.delitem(sys.modules, "bench_core", raising=False)
    return _load_module_from_path("_test_zgb_app", _HF_CLOUD_DIR / "space_zerogpu_bench" / "app.py")


def test_app_does_not_import_train_lm_at_boot(bench_app):
    """train_lm (-> torch._dynamo, triton) must be imported inside the GPU worker, after spaces unpatches torch.cuda."""
    src = (_HF_CLOUD_DIR / "space_zerogpu_bench" / "app.py").read_text(encoding="utf-8")
    top_level = [ln.split("#")[0] for ln in src.splitlines() if ln.startswith(("import ", "from "))]
    assert not any("train_lm" in ln or "torch" in ln for ln in top_level)


def test_app_restores_maybe_exchange_device(bench_app, monkeypatch):
    import torch

    if not hasattr(torch._C, "_cuda_maybeExchangeDevice"):
        pytest.skip("torch build without CUDA device exchange builtins")
    monkeypatch.setattr(torch.cuda, "_maybe_exchange_device", torch.cuda._exchange_device)  # the spaces unpatch slip
    assert bench_app._restore_maybe_exchange_device() is True
    assert torch.cuda._maybe_exchange_device is torch._C._cuda_maybeExchangeDevice
    assert bench_app._restore_maybe_exchange_device() is False  # idempotent


def test_app_repairs_dynamo_cuda_interface_captured_while_patched(bench_app, monkeypatch):
    import torch
    from torch._dynamo import device_interface as di

    monkeypatch.setattr(di.CudaInterface, "synchronize", staticmethod(lambda *a: None))  # captured no-op stand-in
    fixed = bench_app._repair_dynamo_cuda_interface()
    assert "synchronize" in fixed
    assert di.CudaInterface.synchronize is torch.cuda.synchronize
