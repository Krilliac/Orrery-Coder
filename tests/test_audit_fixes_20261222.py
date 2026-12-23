"""Regression tests for verified 2026-12-22 audit fixes (P03, P04, P07, P10, P16)."""
from __future__ import annotations

import datetime as dt
import importlib.util
import sys
import types
from pathlib import Path
from unittest import mock

import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _load_module(name: str, rel_path: str):
    path = ROOT / rel_path
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    try:
        spec.loader.exec_module(mod)
    finally:
        sys.modules.pop(name, None)
    return mod


def test_p03_conftest_catches_module_level_release_collect_skips() -> None:
    cf = _load_module("_audit_conftest_mod", "conftest.py")
    for stem in (
        "test_data_resume",
        "test_tool_protocol_ids",
        "test_tool_output_ids",
        "test_wasi_factory",
        "test_stage2_fresh",
        "test_quant_gate_real_export",
    ):
        fake_collect = types.SimpleNamespace(nodeid=f"orrery/tests/{stem}.py")
        assert cf._is_release_report(fake_collect) is True
    unrelated = types.SimpleNamespace(nodeid="orrery/tests/test_unrelated_unit.py")
    assert cf._is_release_report(unrelated) is False


def test_p04_relay_watch_naive_timestamp_bool_and_fatal_loss_lines() -> None:
    rw = _load_module("_audit_relay_watch_mod", "orrery-zero/ops/relay_watch.py")

    # Fatal lines mentioning loss= must NOT be suppressed, while ordinary progress & nan-free lines stay quiet
    sample = "\n".join(
        [
            "step 100 loss=1.42 tok/s=18000",
            "step 1 | loss=nan-free line ok",
            "RuntimeError: NaN detected at loss=nan during backward",
            "CUDA out of memory while computing loss=2.41",
        ]
    )
    hits = rw.error_lines(sample, "[main]")
    assert len(hits) == 2
    assert any("NaN detected" in h for h in hits)
    assert any("out of memory" in h for h in hits)

    # Naive ISO timestamp must not raise TypeError; bool values must not trigger numeric anomalies
    ws = rw.WatchState()
    now_utc = dt.datetime(2026, 12, 23, 3, 0, tzinfo=dt.timezone.utc)
    st = {
        "polled_utc": "2026-12-23T02:58:00",  # naive ISO timestamp
        "loss": True,
        "live_spent_usd": True,
        "budget_cap_usd": 0.5,
        "global_step": 10,
    }
    ev = rw.check_status(
        st, ws, now_utc=now_utc, now_s=100.0, loss_ceiling=0.5, stale_min=10.0, stall_min=30.0
    )
    assert ev == []
    assert ws.loss_warned is False
    assert ws.budget_warned is False


def test_p07_sparseloco_rejects_invalid_local_steps_and_base_version() -> None:
    from orrery.sparseloco import SparseLoCoCoordinator, pack_sparse_delta

    mod = torch.nn.Linear(4, 4, bias=False)
    with torch.no_grad():
        mod.weight.fill_(1.0)
    srv = SparseLoCoCoordinator(mod, outer_lr=0.5, outer_momentum=0.5)
    delta = {"weight": torch.full((4, 4), 0.1, dtype=torch.float32)}
    blob, _stats = pack_sparse_delta(delta, {}, density=1.0)

    with pytest.raises(ValueError, match="local_steps"):
        srv.apply_worker_delta("w0", base_version=0, local_steps=0, blob=blob)
    with pytest.raises(ValueError, match="local_steps"):
        srv.apply_worker_delta("w0", base_version=0, local_steps=-3, blob=blob)
    with pytest.raises(ValueError, match="base_version"):
        srv.apply_worker_delta("w0", base_version=5, local_steps=1, blob=blob)
    with pytest.raises(ValueError, match="base_version"):
        srv.apply_worker_delta("w0", base_version=-1, local_steps=1, blob=blob)

    # Valid Nesterov update must succeed and match theta - eff_lr * (d + mu * m) (within int8 delta quant tolerance)
    res = srv.apply_worker_delta("w0", base_version=0, local_steps=4, blob=blob)
    assert res["version"] == 1
    assert torch.allclose(srv.weights["weight"], torch.full((4, 4), 0.925), atol=1e-2)


def test_p10_dashboard_nvidia_smi_handles_na_fields(tmp_path: Path) -> None:
    import threading

    srv_mod = _load_module("_audit_dashboard_server_mod", "orrery-zero/ops/dashboard/server.py")
    state = srv_mod.CommandCenterState.__new__(srv_mod.CommandCenterState)
    state.run_dir = tmp_path
    state._lock = threading.Lock()
    state._gpu_cache = {"ts": 0.0, "data": {}}
    fake_proc = types.SimpleNamespace(
        returncode=0,
        stdout="NVIDIA RTX 5070 Ti, 99, 12000, 16303, 70, [N/A], [N/A]\n",
    )
    with mock.patch.object(srv_mod.subprocess, "run", return_value=fake_proc):
        gpu = state.get_main_gpu()
    assert gpu["ok"] is True
    assert gpu["util_pct"] == 99.0
    assert gpu["mem_used_mib"] == 12000.0
    assert gpu["mem_total_mib"] == 16303.0
    assert gpu["mem_free_mib"] == 4303.0
    assert gpu["temp_c"] == 70.0
    assert gpu["power_w"] is None
    assert gpu["clock_sm_mhz"] is None


def test_p16_zerogpu_bench_stage_preserves_existing_dir_on_failure(tmp_path: Path) -> None:
    hf_cloud_dir = str(ROOT / "orrery-zero" / "hf_cloud")
    if hf_cloud_dir not in sys.path:
        sys.path.insert(0, hf_cloud_dir)
    zb = _load_module("_audit_zerogpu_bench_mod", "orrery-zero/hf_cloud/zerogpu_bench.py")

    out_dir = tmp_path / "existing_stage"
    out_dir.mkdir()
    sentinel = out_dir / "keep_me.txt"
    sentinel.write_text("previous_good_stage", encoding="utf-8")

    missing_data = tmp_path / "missing_data_dir"
    with pytest.raises(FileNotFoundError):
        zb.stage(out_dir=out_dir, data_dir=missing_data, tokenizer_dir=tmp_path, n_shards=1)

    assert sentinel.is_file()
    assert sentinel.read_text(encoding="utf-8") == "previous_good_stage"
    assert not out_dir.with_name(f"{out_dir.name}.staging_tmp").exists()
