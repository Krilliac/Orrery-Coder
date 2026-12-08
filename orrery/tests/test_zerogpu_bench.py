"""Offline tests for the ZeroGPU throughput bench (orrery-zero/hf_cloud/space_zerogpu_bench + zerogpu_bench.py) and
the shared billing guard in zerogpu_daily_harvest.py.

Nothing here contacts the Hub or a Space: config validation, argv parity with the paid worker's d1 recipe and
train_lm's parser, the quota guard (charge before the call, factor 2.0 plus the lease overhead, rolling-24h caps,
gate-bounded ledger entries and their floors), and the server-side deadline gate of both Space apps."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import time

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
    """Every charge is 2 x (declared lease + 60 s), whatever the size."""
    ledger = tmp_path / "ledger.json"
    log = tmp_path / "calls.jsonl"
    rec = zb.guard_and_charge("xlarge", 100, label="a", max_daily_minutes=20, ledger_path=ledger, call_log=log)
    assert rec["charge_s"] == 320.0
    assert zb.quota_status(ledger_path=ledger, call_log=log)["ledger_used_s"] == 320.0
    zb.guard_and_charge("large", 300, label="b", max_daily_minutes=20, ledger_path=ledger, call_log=log)  # 720
    with pytest.raises(zb.zh.ZeroGPUQuotaExceeded):
        zb.guard_and_charge("large", 180, label="c", max_daily_minutes=20, ledger_path=ledger, call_log=log)  # 480
    assert zb.quota_status(ledger_path=ledger, call_log=log)["ledger_used_s"] == 1040.0  # refused call not charged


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
    zb.zh.record_burst_usage(550.0, ledger_path=ledger, now=datetime.now(timezone.utc) - timedelta(hours=3))
    with pytest.raises(zb.zh.ZeroGPUQuotaExceeded):
        zb.guard_and_charge("large", 60, label="x", max_daily_minutes=10, ledger_path=ledger, call_log=log)
    older = tmp_path / "older.json"  # a fresh ledger: deleting a used one is refused (lock file without ledger)
    zb.zh.record_burst_usage(550.0, ledger_path=older, now=datetime.now(timezone.utc) - timedelta(hours=25))
    zb.guard_and_charge("large", 60, label="y", max_daily_minutes=10, ledger_path=older, call_log=log)


def test_bench_guard_reads_the_shared_ledger_not_its_own_log(zb, tmp_path):
    """One accounting: harvester bursts block the bench, and a bench-only call log entry does not."""
    ledger = tmp_path / "ledger.json"
    log = tmp_path / "calls.jsonl"
    zb.zh.record_burst_usage(550.0, ledger_path=ledger)  # as the daily harvester would
    with pytest.raises(zb.zh.ZeroGPUQuotaExceeded):
        zb.guard_and_charge("large", 60, label="x", max_daily_minutes=10, ledger_path=ledger, call_log=log)
    assert zb.quota_status(ledger_path=ledger, call_log=log)["ledger_used_s"] == 550.0
    fresh = tmp_path / "fresh.json"
    log.write_text(json.dumps({"event": "charge", "time_utc": datetime.now(timezone.utc).isoformat(),
                               "charge_s": 550.0}) + "\n", encoding="utf-8")
    zb.guard_and_charge("large", 60, label="y", max_daily_minutes=10, ledger_path=fresh, call_log=log)


# ------------------------------------------------------------ shared rolling-24h ledger (zerogpu_daily_harvest)


def _score_caller(endpoint, args):
    docs = json.loads(args[0])
    return json.dumps({"results": [{"id": d["id"], "tokens": 3, "loss": 1.0, "perplexity": 2.0,
                                    "quality_score": 0.5} for d in docs]})


def _harvest_once(zh, tmp_path, ledger, day):
    return zh.harvest_zerogpu_daily(
        space_id="u/s", model_repo_id="u/m", mode="score", items=[{"id": "d0", "text": "x = 1"}],
        out_dir=tmp_path / "out", ledger_path=ledger, burst_seconds=75.0, utc_date=day,
        space_client=_score_caller,
    )


def test_pre_and_post_midnight_bursts_are_refused_inside_one_rolling_window(zb, tmp_path):
    """RED on the per-UTC-date ledger: 1500 s on 12-03 plus 1500 s on 12-04 is 3000 s inside one 24 h window,
    over the 2160 s (36 min) cap, but each date alone is under it."""
    zh = zb.zh
    ledger = tmp_path / "state" / "ledger.json"
    zh.record_burst_usage(1500.0, ledger_path=ledger, utc_date="2026-12-03")
    zh.record_burst_usage(1500.0, ledger_path=ledger, utc_date="2026-12-04")
    with pytest.raises(zh.ZeroGPUQuotaExceeded):
        _harvest_once(zh, tmp_path, ledger, "2026-12-04")
    assert zh.load_ledger(ledger)["dates"]["2026-12-04"]["used_seconds"] == 1500.0  # nothing was spent


def test_rolling_window_with_explicit_times_around_midnight(zb, tmp_path):
    zh = zb.zh
    ledger = tmp_path / "ledger.json"
    zh.record_burst_usage(1200.0, ledger_path=ledger, now=datetime(2026, 12, 3, 23, 50, tzinfo=timezone.utc))
    zh.record_burst_usage(1200.0, ledger_path=ledger, now=datetime(2026, 12, 4, 0, 10, tzinfo=timezone.utc))
    at = datetime(2026, 12, 4, 0, 11, tzinfo=timezone.utc)
    assert zh.get_daily_usage_seconds(ledger, now=at) == pytest.approx(2400.0)
    assert zh.get_daily_usage_seconds(ledger, now=at) > zh.effective_daily_cap_seconds()


def test_burst_older_than_24h_drops_out_of_the_window(zb, tmp_path):
    zh = zb.zh
    ledger = tmp_path / "ledger.json"
    t0 = datetime(2026, 12, 3, 10, 0, tzinfo=timezone.utc)
    zh.record_burst_usage(900.0, ledger_path=ledger, now=t0)
    zh.record_burst_usage(100.0, ledger_path=ledger, now=t0 + timedelta(hours=20))
    assert zh.get_daily_usage_seconds(ledger, now=t0 + timedelta(hours=23)) == pytest.approx(1000.0)
    # 25 h after the first burst: it is out (24 h plus the 5 min safety margin has passed), the second remains
    assert zh.get_daily_usage_seconds(ledger, now=t0 + timedelta(hours=25)) == pytest.approx(100.0)
    assert zh.get_daily_usage_seconds(ledger, now=t0 + timedelta(hours=49)) == 0.0


def test_legacy_per_date_ledger_loads_and_counts_conservatively(zb, tmp_path):
    zh = zb.zh
    ledger = tmp_path / "ledger.json"
    ledger.write_text(json.dumps({
        "schema": "orrery-zero-zerogpu-ledger-v1", "daily_free_cap_minutes": 40.0,
        "dates": {"2026-12-02": {"used_seconds": 700.0, "bursts": 9, "overage_seconds": 0.0},
                  "2026-12-04": {"used_seconds": 300.0, "bursts": 4, "overage_seconds": 0.0}},
    }), encoding="utf-8")
    assert zh.load_ledger(ledger)["burst_log"] == []
    # clock 12-05 03:00: yesterday (12-04) counts as if at 23:59:59 (inside the window), 12-02 is too old
    at = datetime(2026, 12, 5, 3, 0, tzinfo=timezone.utc)
    assert zh.get_daily_usage_seconds(ledger, now=at) == pytest.approx(300.0)
    # a legacy entry for today counts in full, and a new timestamped burst on the same date is not double counted
    assert zh.get_daily_usage_seconds(ledger, now=datetime(2026, 12, 4, 1, 0, tzinfo=timezone.utc)) == pytest.approx(300.0)
    zh.record_burst_usage(75.0, ledger_path=ledger, now=datetime(2026, 12, 4, 4, 0, tzinfo=timezone.utc))
    assert zh.load_ledger(ledger)["dates"]["2026-12-04"]["used_seconds"] == 375.0
    assert zh.get_daily_usage_seconds(ledger, now=at) == pytest.approx(375.0)
    # and the legacy-only date no longer counts once it is neither today nor yesterday
    assert zh.get_daily_usage_seconds(ledger, now=datetime(2026, 12, 6, 12, 0, tzinfo=timezone.utc)) == 0.0


def test_paid_overage_stays_off_by_default(zb):
    import inspect

    sig = inspect.signature(zb.zh.harvest_zerogpu_daily)
    assert sig.parameters["allow_paid_overage"].default is False
    assert zb.zh.effective_daily_cap_seconds() == 30.0 * 60.0
    assert zb.zh.DEFAULT_MAX_DAILY_MINUTES == 30.0 and zb.DEFAULT_MAX_DAILY_MINUTES == 30.0


def test_run_dry_run_charges_nothing(zb, tmp_path):
    ledger = tmp_path / "ledger.json"
    log = tmp_path / "calls.jsonl"
    plan = zb.run("ns/space", "xlarge", {"label": "dry"}, 120, execute=False, call_log=log, ledger_path=ledger)
    assert plan["dry_run"] and plan["charge_s"] == 360.0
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


# ------------------------------------------------------------ review fixes: stamping, locking, caps, end time, deploy


class _FakeDatetime(datetime):
    """``datetime`` whose ``now`` reads ``current`` (patched into the harvest module to cross midnight)."""

    current = datetime(2026, 12, 4, 23, 50, tzinfo=timezone.utc)

    @classmethod
    def now(cls, tz=None):
        return cls.current if tz is None else cls.current.astimezone(tz)


def test_run_crossing_midnight_stamps_each_burst_with_the_real_time(zb, tmp_path, monkeypatch):
    """RED on the fixed-date clock: bursts after midnight were stamped 23:59:59 of the run's first day."""
    zh = zb.zh
    ledger = tmp_path / "ledger.json"
    monkeypatch.setattr(zh, "datetime", _FakeDatetime)
    _FakeDatetime.current = datetime(2026, 12, 4, 23, 50, tzinfo=timezone.utc)

    def caller(endpoint, args):
        _FakeDatetime.current += timedelta(minutes=20)  # the call itself takes 20 minutes
        return _score_caller(endpoint, args)

    res = zh.harvest_zerogpu_daily(
        space_id="u/s", model_repo_id="u/m", mode="score", batch_size=1, burst_seconds=75.0,
        items=[{"id": f"d{i}", "text": "x = 1"} for i in range(3)], out_dir=tmp_path / "out",
        ledger_path=ledger, space_client=caller,
    )
    assert res["bursts_completed"] == 3
    log = zh.load_ledger(ledger)["burst_log"]
    starts = [datetime.fromisoformat(b["time_utc"]) for b in log]
    assert starts == [datetime(2026, 12, 4, 23, 50, tzinfo=timezone.utc), datetime(2026, 12, 5, 0, 10, tzinfo=timezone.utc),
                      datetime(2026, 12, 5, 0, 30, tzinfo=timezone.utc)]
    assert [b["utc_date"] for b in log] == ["2026-12-04", "2026-12-05", "2026-12-05"]
    # the last two bursts are still inside the window 24 h (and a bit) after the third one started
    probe = datetime(2026, 12, 6, 0, 32, tzinfo=timezone.utc)
    assert zh.get_daily_usage_seconds(ledger, now=probe) == pytest.approx(540.0)  # 2 bursts x 2 x (75 + 60)


def test_record_never_stamps_a_shifted_date(zb, tmp_path):
    zh = zb.zh
    ledger = tmp_path / "ledger.json"
    before = datetime.now(timezone.utc)
    zh.record_burst_usage(10.0, ledger_path=ledger, utc_date="2026-12-01")
    stamp = datetime.fromisoformat(zh.load_ledger(ledger)["burst_log"][0]["time_utc"])
    assert before <= stamp <= datetime.now(timezone.utc)
    assert zh.get_daily_usage_seconds(ledger, now=stamp + timedelta(hours=23)) == pytest.approx(10.0)


def test_each_ledger_write_uses_its_own_tmp_name(zb, tmp_path, monkeypatch):
    import threading

    zh = zb.zh
    names: list[str] = []
    real = zh.os.replace

    def spy(src, dst):
        names.append(Path(src).name)
        real(src, dst)

    monkeypatch.setattr(zh.os, "replace", spy)
    data = zh.load_ledger(tmp_path / "l.json")
    zh.save_ledger(data, tmp_path / "l.json")
    zh.save_ledger(data, tmp_path / "l.json")
    t = threading.Thread(target=zh.save_ledger, args=(data, tmp_path / "l.json"))
    t.start()
    t.join()
    assert len(names) == 3 and len(set(names)) == 3
    assert sorted(p.name for p in tmp_path.iterdir()) == ["l.json"]


def test_charge_if_under_cap_is_atomic_across_threads(zb, tmp_path):
    import threading

    zh = zb.zh
    ledger = tmp_path / "ledger.json"
    accepted: list[int] = []
    errors: list[BaseException] = []

    def work():
        n = 0
        try:
            for _ in range(10):
                try:
                    zh.charge_if_under_cap(50.0, 1.0, 2160.0, ledger_path=ledger)
                    n += 1
                except zh.ZeroGPUQuotaExceeded:
                    pass
        except BaseException as exc:  # noqa: BLE001 - a thread that died must fail the test, not shrink the count
            errors.append(exc)
        accepted.append(n)

    threads = [threading.Thread(target=work) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=300)
    assert errors == [] and len(accepted) == 8
    assert sum(accepted) == 43  # 80 attempts of 50 s against 2160 s: exactly 43 fit
    assert zh.get_daily_usage_seconds(ledger) == pytest.approx(43 * 50.0)
    assert len(zh.load_ledger(ledger)["burst_log"]) == 43


def test_two_processes_charging_concurrently_lose_nothing_and_respect_the_cap(zb, tmp_path):
    import multiprocessing as mp

    zh = zb.zh
    ledger = tmp_path / "state" / "ledger.json"
    ctx = mp.get_context("spawn")
    barrier = ctx.Barrier(2)
    queue = ctx.Queue()
    from orrery.tests import _zgb_mp_worker

    procs = [ctx.Process(target=_zgb_mp_worker.charge_many,
                         args=(str(_HF_CLOUD_DIR), str(ledger), 30, 50.0, 2160.0, barrier, queue)) for _ in range(2)]
    for p in procs:
        p.start()
    accepted = [queue.get(timeout=300) for _ in procs]
    for p in procs:
        p.join(timeout=60)
        assert p.exitcode == 0
    total = sum(accepted)
    assert total == 43  # 60 attempts of 50 s against 2160 s: exactly 43 fit, whatever the interleaving
    used = zh.get_daily_usage_seconds(ledger)
    assert used == pytest.approx(total * 50.0) and used <= 2160.0
    assert len(zh.load_ledger(ledger)["burst_log"]) == total


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf"), 0.0, -5.0])
def test_bad_caps_are_refused_everywhere(zb, tmp_path, bad):
    zh = zb.zh
    ledger = tmp_path / "ledger.json"
    log = tmp_path / "calls.jsonl"
    with pytest.raises(ValueError):
        zb.guard_and_charge("large", 60, label="x", max_daily_minutes=bad, ledger_path=ledger, call_log=log)
    with pytest.raises(ValueError):
        zh.charge_if_under_cap(60.0, 1.0, bad * 60.0, ledger_path=ledger)
    with pytest.raises(ValueError):
        zh.effective_daily_cap_seconds(max_daily_minutes=bad)
    with pytest.raises(SystemExit):  # argparse rejects it before anything runs
        zb.main(["run", "--space-id", "ns/s", "--config", "{}", "--duration", "60", f"--max-daily-minutes={bad}"])
    assert not log.exists() and zh.get_daily_usage_seconds(ledger) == 0.0


def test_hard_pro_cap_is_checked_independently_of_the_given_cap(zb, tmp_path):
    zh = zb.zh
    ledger = tmp_path / "ledger.json"
    zh.record_burst_usage(2350.0, ledger_path=ledger)
    with pytest.raises(zh.ZeroGPUQuotaExceeded):
        zh.charge_if_under_cap(100.0, 1.0, 1e9, ledger_path=ledger)  # a huge cap_s cannot authorise past 40 min
    assert zh.get_daily_usage_seconds(ledger) == pytest.approx(2350.0)
    rec = zh.charge_if_under_cap(100.0, 1.0, 1e9, ledger_path=ledger, allow_paid_overage=True)
    assert rec["overage"] is True


def test_burst_end_time_extends_its_window(zb, tmp_path):
    """The finish stamp is informational: it can extend the stored bound, never shorten it."""
    zh = zb.zh
    ledger = tmp_path / "ledger.json"
    t0 = datetime(2026, 12, 3, 10, 0, tzinfo=timezone.utc)
    rec = zh.charge_if_under_cap(600.0, 1.0, 2160.0, now=t0, ledger_path=ledger)
    bound = t0 + timedelta(seconds=zh.GATE_WINDOW_S + zh.MAX_CLOCK_SKEW_S + zh.ACQUIRE_BOUND_S + 600.0)  # 26 minutes
    assert datetime.fromisoformat(rec["bound_end_utc"]) == bound
    # an early finish (30 minutes in is after the bound; 10 minutes in is before it) never shortens the bound
    assert zh.finish_burst(rec["burst_id"], ledger_path=ledger, now=t0 + timedelta(minutes=10)) is True
    assert datetime.fromisoformat(zh.load_ledger(ledger)["burst_log"][0]["time_utc_end"]) == bound
    assert zh.get_daily_usage_seconds(ledger, now=t0 + timedelta(hours=24, minutes=29)) == pytest.approx(600.0)
    # a late real end (queue + cold start) extends it
    zh.finish_burst(rec["burst_id"], ledger_path=ledger, now=t0 + timedelta(hours=3))
    assert zh.get_daily_usage_seconds(ledger, now=t0 + timedelta(hours=27)) == pytest.approx(600.0)
    assert zh.get_daily_usage_seconds(ledger, now=t0 + timedelta(hours=27, minutes=10)) == 0.0
    assert zh.finish_burst("no-such-burst", ledger_path=ledger) is False


def _write_ledger(path: Path, bursts: list[dict], dates: dict | None = None) -> Path:
    path.write_text(json.dumps({"schema": "orrery-zero-zerogpu-ledger-v1", "daily_free_cap_minutes": 40.0,
                                "dates": dates or {}, "burst_log": bursts}), encoding="utf-8")
    return path


def _burst(t0: datetime, seconds: float, **extra) -> dict:
    return {"id": "b" + str(abs(hash((t0, seconds, tuple(extra))))), "time_utc": t0.isoformat(), "seconds": seconds,
            "utc_date": t0.strftime("%Y-%m-%d"), "overage": False, **extra}


def _date_total(bursts: list[dict]) -> dict:
    out: dict = {}
    for b in bursts:
        e = out.setdefault(b["utc_date"], {"used_seconds": 0.0, "bursts": 0, "overage_seconds": 0.0})
        e["used_seconds"] += b["seconds"]
        e["bursts"] += 1
    return out


def test_gated_floor_is_pinned_to_the_second(zb, tmp_path):
    """Large, 60 s: charge 2 x (60 + 60) = 240, stored end t0 + 600 + 60 + 300 + 240 = t0 + 1200 s, counted to the second."""
    zh = zb.zh
    ledger = tmp_path / "ledger.json"
    t0 = datetime(2026, 12, 3, 10, 0, tzinfo=timezone.utc)
    rec = zb.guard_and_charge("large", 60, label="x", ledger_path=ledger, call_log=tmp_path / "calls.jsonl", now=t0)
    assert rec["charge_s"] == 240.0
    assert rec["not_after_unix"] == t0.timestamp() + 600.0
    (burst,) = zh.load_ledger(ledger)["burst_log"]
    assert burst["gate"] == 1 and "kind" not in burst
    assert datetime.fromisoformat(burst["time_utc_end"]) == t0 + timedelta(seconds=1200)
    edge = t0 + timedelta(hours=24, minutes=5, seconds=1200)
    assert zh.get_daily_usage_seconds(ledger, now=edge - timedelta(seconds=1)) == pytest.approx(240.0)
    assert zh.get_daily_usage_seconds(ledger, now=edge + timedelta(seconds=1)) == 0.0


@pytest.mark.parametrize("end", ["before_start", "unparsable"])
def test_a_gated_entry_with_a_bad_end_still_counts_until_start_plus_floor(zb, tmp_path, end):
    zh = zb.zh
    t0 = datetime(2026, 12, 3, 10, 0, tzinfo=timezone.utc)
    bad_end = (t0 - timedelta(hours=1)).isoformat() if end == "before_start" else "not-a-time"
    bursts = [_burst(t0, 240.0, gate=1, time_utc_end=bad_end)]
    ledger = _write_ledger(tmp_path / "ledger.json", bursts, _date_total(bursts))
    edge = t0 + timedelta(hours=24, minutes=5, seconds=1200)
    assert zh.get_daily_usage_seconds(ledger, now=edge - timedelta(seconds=1)) == pytest.approx(240.0)
    assert zh.get_daily_usage_seconds(ledger, now=edge + timedelta(seconds=1)) == 0.0


@pytest.mark.parametrize("where,bad", [("burst", float("nan")), ("burst", float("inf")), ("burst", -5.0),
                                       ("legacy", float("nan")), ("legacy", -5.0)])
def test_invalid_ledger_values_raise_and_leave_the_ledger_unchanged(zb, tmp_path, where, bad):
    zh = zb.zh
    t0 = datetime.now(timezone.utc) - timedelta(hours=1)
    if where == "burst":
        bursts = [_burst(t0, bad, gate=1, time_utc_end=None)]
        ledger = _write_ledger(tmp_path / "ledger.json", bursts, {})
    else:
        ledger = _write_ledger(tmp_path / "ledger.json", [], {t0.strftime("%Y-%m-%d"): {"used_seconds": bad}})
    before = ledger.read_bytes()
    with pytest.raises(ValueError):
        zh.charge_if_under_cap(60.0, 2.0, 1800.0, ledger_path=ledger)
    with pytest.raises(ValueError):
        zh.get_daily_usage_seconds(ledger)
    assert ledger.read_bytes() == before


def test_a_ledger_without_a_seconds_value_raises(zb, tmp_path):
    zh = zb.zh
    t0 = datetime.now(timezone.utc)
    ledger = _write_ledger(tmp_path / "ledger.json", [{"id": "x", "time_utc": t0.isoformat(), "utc_date": "2026-12-03"}])
    with pytest.raises(ValueError):
        zh.get_daily_usage_seconds(ledger)


def test_legacy_ungated_entries_count_48h_and_manual_entries_keep_the_30_minute_floor(zb, tmp_path):
    zh = zb.zh
    t0 = datetime(2026, 12, 3, 10, 0, tzinfo=timezone.utc)
    # no gate, no kind: written before the gate existed; floor 48 h
    bursts = [_burst(t0, 600.0, time_utc_end=None)]
    legacy = _write_ledger(tmp_path / "legacy.json", bursts, _date_total(bursts))
    assert zh.get_daily_usage_seconds(legacy, now=t0 + timedelta(hours=72, minutes=4)) == pytest.approx(600.0)
    assert zh.get_daily_usage_seconds(legacy, now=t0 + timedelta(hours=72, minutes=6)) == 0.0
    # record_burst_usage writes kind=manual: floor 30 minutes
    manual = tmp_path / "manual.json"
    zh.record_burst_usage(600.0, ledger_path=manual, now=t0)
    (burst,) = zh.load_ledger(manual)["burst_log"]
    assert burst["kind"] == "manual" and burst["time_utc_end"] is None and "gate" not in burst
    assert zh.get_daily_usage_seconds(manual, now=t0 + timedelta(hours=24, minutes=34)) == pytest.approx(600.0)
    assert zh.get_daily_usage_seconds(manual, now=t0 + timedelta(hours=24, minutes=36)) == 0.0
    assert zh.MAX_QUEUE_WAIT_S == 30 * 60.0 and zh.LEGACY_UNGATED_FLOOR_S == 48 * 3600.0


def test_every_charge_is_taken_at_factor_two_plus_the_lease_overhead(zb, tmp_path):
    zh = zb.zh
    assert zh.ZEROGPU_MAX_SIZE_FACTOR == 2.0 and zh.LEASE_OVERHEAD_S == 60.0
    ledger = tmp_path / "ledger.json"
    rec = zb.guard_and_charge("large", 100, label="x", ledger_path=ledger, call_log=tmp_path / "calls.jsonl")
    assert rec["charge_s"] == 320.0
    assert zb.guard_and_charge("xlarge", 100, label="y", ledger_path=ledger,
                               call_log=tmp_path / "calls.jsonl")["charge_s"] == 320.0
    harvest_ledger = tmp_path / "harvest.json"
    _harvest_once(zh, tmp_path, harvest_ledger, None)  # one 75 s score burst
    assert zh.get_daily_usage_seconds(harvest_ledger) == pytest.approx(270.0)
    plan = zh.harvest_zerogpu_daily(space_id="u/s", model_repo_id="u/m", mode="score", dry_run=True,
                                    items=[{"id": f"d{i}", "text": "x"} for i in range(3)], batch_size=1,
                                    out_dir=tmp_path / "out", ledger_path=tmp_path / "dry.json")
    assert plan["projected_seconds_total"] == pytest.approx(3 * 270.0)


# ------------------------------------------------------------------------------------------------ fakes for run()


class _FakeJob:
    def __init__(self, client, api_name, outcome):
        self.client, self.api_name, self.outcome = client, api_name, outcome
        self.timeout = None
        self.cancelled = False

    def result(self, timeout=None):
        self.timeout = timeout
        if isinstance(self.outcome, BaseException):
            raise self.outcome
        return self.outcome

    def cancel(self):
        self.cancelled = True
        if self.client.cancel_raises:
            raise RuntimeError("cancel failed")
        return True


class _FakeClient:
    """A gradio_client stand-in: ``/info`` answers from ``info``; the bench endpoint answers ``outcome``.
    ``predict`` records the call and raises (it must never be on a live path: it has no timeout)."""

    def __init__(self, zb, outcome=None, *, info_patch=None, cancel_raises=False):
        self.zb = zb
        self.outcome = outcome
        self.info_patch = info_patch or {}
        self.cancel_raises = cancel_raises
        self.predict_calls = 0
        self.submits: list[tuple[tuple, str | None]] = []
        self.jobs: list[_FakeJob] = []

    def good_info(self) -> dict:
        src = self.zb.SPACE_SRC
        return {"gate": 1, "server_time_unix": time.time(),
                "python_files_sha256": {n: self.zb._sha256_file(src / n) for n in ("app.py", "bench_core.py")},
                "endpoint_sizes": {"/bench_large": "large", "/bench_xlarge": "xlarge"}}

    def submit(self, *args, api_name=None, **kwargs):
        self.submits.append((args, api_name))
        if api_name == "/info":
            info = {**self.good_info(), **self.info_patch}
            info = {k: v for k, v in info.items() if v is not _DROP}
            job = _FakeJob(self, api_name, json.dumps(info))
        else:
            job = _FakeJob(self, api_name, self.outcome)
        self.jobs.append(job)
        return job

    def predict(self, *args, **kwargs):
        self.predict_calls += 1
        raise AssertionError("predict() has no timeout and must never be on a live call path")


_DROP = object()


def _run_kwargs(tmp_path, ledger):
    return dict(execute=True, ledger_path=ledger, call_log=tmp_path / "calls.jsonl", results_dir=tmp_path / "res")


@pytest.mark.parametrize("outcome", [TimeoutError("queue timeout"), json.dumps({"metrics": {}, "config": {}})])
def test_bench_run_stamps_the_burst_end_on_success_and_on_error(zb, tmp_path, monkeypatch, outcome):
    ledger = tmp_path / "ledger.json"
    fake = _FakeClient(zb, outcome)
    monkeypatch.setattr(zb, "_client", lambda space_id: fake)
    if isinstance(outcome, BaseException):
        with pytest.raises(RuntimeError):
            zb.run("ns/space", "large", {"label": "t"}, 60, **_run_kwargs(tmp_path, ledger))
    else:
        zb.run("ns/space", "large", {"label": "t"}, 60, **_run_kwargs(tmp_path, ledger))
    (burst,) = zb.zh.load_ledger(ledger)["burst_log"]
    assert datetime.fromisoformat(burst["time_utc_end"]) >= datetime.fromisoformat(burst["time_utc"])
    assert fake.predict_calls == 0
    # the call carries the gate deadline as its last input
    (args, api) = fake.submits[-1]
    assert api == "/bench_large" and args[-1] == pytest.approx(
        datetime.fromisoformat(burst["time_utc"]).timestamp() + 600.0, abs=1e-3)


def test_bench_run_charges_nothing_when_the_client_cannot_be_built(zb, tmp_path, monkeypatch):
    ledger = tmp_path / "ledger.json"

    def boom(space_id):
        raise RuntimeError("no HF token")

    monkeypatch.setattr(zb, "_client", boom)
    with pytest.raises(RuntimeError):
        zb.run("ns/space", "large", {"label": "t"}, 60, **_run_kwargs(tmp_path, ledger))
    assert not ledger.exists() and not (tmp_path / "ledger.json.lock").exists()
    assert not (tmp_path / "calls.jsonl").exists()


@pytest.mark.parametrize("patch", [
    {"gate": 0}, {"gate": _DROP}, {"python_files_sha256": {"app.py": "0" * 64, "bench_core.py": "0" * 64}},
    {"server_time_unix": "SKEW-120S"}, {"server_time_unix": float("nan")},
    {"endpoint_sizes": {"/bench_large": "large", "/bench_xlarge": "tiny"}}, {"endpoint_sizes": {}},
], ids=["no-gate-0", "no-gate-key", "hash-mismatch", "skew-120s", "skew-nan", "unknown-size", "no-sizes"])
def test_verify_space_refuses_before_charging(zb, tmp_path, monkeypatch, patch):
    if patch.get("server_time_unix") == "SKEW-120S":
        patch = {"server_time_unix": time.time() + 120.0}  # evaluated now, not at collection, so long runs cannot erode it
    ledger = tmp_path / "ledger.json"
    fake = _FakeClient(zb, json.dumps({"metrics": {}, "config": {}}), info_patch=patch)
    monkeypatch.setattr(zb, "_client", lambda space_id: fake)
    with pytest.raises(RuntimeError):
        zb.run("ns/space", "large", {"label": "t"}, 60, **_run_kwargs(tmp_path, ledger))
    assert not ledger.exists() and not (tmp_path / "ledger.json.lock").exists()  # the ledger was never touched
    assert not (tmp_path / "calls.jsonl").exists()
    assert [api for _args, api in fake.submits] == ["/info"]  # no bench call was submitted
    assert fake.predict_calls == 0


def test_verify_space_accepts_the_real_sources_and_a_close_clock(zb):
    info = _FakeClient(zb).good_info()
    fake = _FakeClient(zb, info_patch={"server_time_unix": time.time() + 30.0})
    assert zb._verify_space(fake)["gate"] == info["gate"]


def test_a_hanging_call_times_out_cancels_and_stays_bounded_in_the_ledger(zb, tmp_path, monkeypatch):
    ledger = tmp_path / "ledger.json"
    secret = "hf_ThisIsATokenThatMustNeverAppear123"
    fake = _FakeClient(zb, TimeoutError(f"queue timeout for {secret}"), cancel_raises=True)
    monkeypatch.setattr(zb, "_client", lambda space_id: fake)
    with pytest.raises(RuntimeError, match="TimeoutError") as err:
        zb.run("ns/space", "large", {"label": "t"}, 60, **_run_kwargs(tmp_path, ledger))
    job = fake.jobs[-1]
    assert job.cancelled is True  # cancel was tried, and its own failure did not mask the timeout
    assert job.timeout is not None and 1.0 <= job.timeout <= 600.0 + 300.0 + 60.0 + 120.0
    assert err.value.__cause__ is None and err.value.__suppress_context__
    import traceback

    text = "".join(traceback.format_exception(err.value))
    assert secret not in text and secret not in str(err.value)
    (burst,) = zb.zh.load_ledger(ledger)["burst_log"]
    start = datetime.fromisoformat(burst["time_utc"])
    assert datetime.fromisoformat(burst["time_utc_end"]) >= start + timedelta(seconds=960 + burst["seconds"])
    assert fake.predict_calls == 0


def test_submit_and_wait_raises_timeout_from_none_and_never_calls_predict(zb):
    zh = zb.zh
    secret = "hf_AnotherSecretToken99999"
    fake = _FakeClient(zb, TimeoutError(secret))
    with pytest.raises(TimeoutError) as err:
        zh.submit_and_wait(fake, "/x", ("a", 1.0, time.time() + 600.0), not_after_unix=time.time() + 600.0, lease_s=75.0)
    assert err.value.__cause__ is None and err.value.__suppress_context__ and secret not in str(err.value)
    assert fake.jobs[0].cancelled and fake.predict_calls == 0
    # an already-expired deadline still gets a finite timeout of at least one second
    assert zh.result_timeout_seconds(time.time() - 5000.0, 75.0) >= 1.0
    assert zh.result_timeout_seconds(time.time() + 600.0, 75.0) <= 600.0 + 300.0 + 75.0 + 120.0 + 1.0


def test_the_live_paths_never_call_predict(zb):
    root = _HF_CLOUD_DIR
    for name in ("zerogpu_bench.py", "zerogpu_daily_harvest.py"):
        assert ".predict(" not in (root / name).read_text(encoding="utf-8"), name


def test_bench_run_stamps_the_burst_end_even_when_the_call_fails_after_submit(zb, tmp_path, monkeypatch):
    ledger = tmp_path / "ledger.json"
    fake = _FakeClient(zb, RuntimeError("500 from the Space"))
    monkeypatch.setattr(zb, "_client", lambda space_id: fake)
    with pytest.raises(RuntimeError):
        zb.run("ns/space", "large", {"label": "t"}, 60, **_run_kwargs(tmp_path, ledger))
    (burst,) = zb.zh.load_ledger(ledger)["burst_log"]
    assert burst.get("time_utc_end") and burst["gate"] == 1


def test_future_dated_bursts_are_logged_and_still_counted(zb, tmp_path, caplog):
    zh = zb.zh
    ledger = tmp_path / "ledger.json"
    now = datetime.now(timezone.utc)
    zh.record_burst_usage(100.0, ledger_path=ledger, now=now + timedelta(hours=2))
    with caplog.at_level("WARNING"):
        assert zh.get_daily_usage_seconds(ledger, now=now) == pytest.approx(100.0)
    assert any("future-dated" in r.getMessage() for r in caplog.records)


def test_a_past_date_read_does_not_warn_about_current_bursts(zb, tmp_path, caplog):
    zh = zb.zh
    ledger = tmp_path / "ledger.json"
    zh.record_burst_usage(100.0, ledger_path=ledger)
    with caplog.at_level("WARNING"):
        assert zh.get_daily_usage_seconds(ledger, utc_date="2026-12-01") == pytest.approx(100.0)
    assert not any("future-dated" in r.getMessage() for r in caplog.records)


def test_a_failing_end_stamp_never_masks_the_result_or_the_error(zb, tmp_path, monkeypatch):
    zh = zb.zh

    def boom(*a, **k):
        raise PermissionError("antivirus has the ledger open")

    monkeypatch.setattr(zh, "finish_burst", boom)
    ok_ledger = tmp_path / "ok.json"
    monkeypatch.setattr(zb, "_client", lambda space_id: _FakeClient(zb, json.dumps({"metrics": {}, "config": {}})))
    out = zb.run("ns/space", "large", {"label": "t"}, 60, execute=True, ledger_path=ok_ledger,
                 call_log=tmp_path / "calls_ok.jsonl", results_dir=tmp_path / "res")
    assert Path(out["result_file"]).is_file()  # the result is returned and written
    (burst,) = zh.load_ledger(ok_ledger)["burst_log"]
    start = datetime.fromisoformat(burst["time_utc"])
    # the bound written at charge time still holds when the finish stamp fails: 2 x (60 + 60) = 240 s counted
    assert zh.get_daily_usage_seconds(ok_ledger, now=start + timedelta(hours=24, minutes=10)) == pytest.approx(240.0)

    bad_ledger = tmp_path / "bad.json"
    bad_log = tmp_path / "calls_bad.jsonl"
    monkeypatch.setattr(zb, "_client", lambda space_id: _FakeClient(zb, TimeoutError("queue timeout")))
    with pytest.raises(RuntimeError, match="TimeoutError") as err:
        zb.run("ns/space", "large", {"label": "t"}, 60, execute=True, ledger_path=bad_ledger, call_log=bad_log,
               results_dir=tmp_path / "res")
    assert err.value.__cause__ is None  # raised from None: the original may carry text we must not echo
    events = [json.loads(ln) for ln in bad_log.read_text(encoding="utf-8").splitlines()]
    assert "TimeoutError" in events[-1]["error"] and events[-1]["end_stamped"] is False
    (burst,) = zh.load_ledger(bad_ledger)["burst_log"]
    start = datetime.fromisoformat(burst["time_utc"])
    assert zh.get_daily_usage_seconds(bad_ledger, now=start + timedelta(hours=24, minutes=10)) == pytest.approx(240.0)


def test_harvest_survives_a_failing_end_stamp(zb, tmp_path, monkeypatch):
    zh = zb.zh

    def boom(*a, **k):
        raise TimeoutError("ledger lock held")

    monkeypatch.setattr(zh, "finish_burst", boom)
    res = _harvest_once(zh, tmp_path, tmp_path / "ledger.json", None)
    assert res["bursts_completed"] == 1 and res["scored_docs_count"] == 1


def test_burst_seconds_cli_refuses_non_finite():
    import importlib

    zh = _load_module_from_path("_test_zgb_zh_cli", _HF_CLOUD_DIR / "zerogpu_daily_harvest.py")
    for bad in ("nan", "inf", "0", "-3"):
        with pytest.raises(SystemExit):
            zh.main(["--space-id", "u/s", "--model-repo-id", "u/m", "--input-jsonl", "x.jsonl", f"--burst-seconds={bad}"])


# ------------------------------------------------------------------------------------------------------- deploy


class _FakeApi:
    uploads: list[dict] = []

    def repo_exists(self, *a, **k):
        return False

    def create_repo(self, *a, **k):
        return None

    def space_info(self, *a, **k):
        return type("I", (), {"private": True})()

    def upload_folder(self, **kwargs):
        _FakeApi.uploads.append(kwargs)
        return type("C", (), {"oid": "0" * 40})()

    def get_space_runtime(self, *a, **k):
        return type("R", (), {"stage": "BUILDING", "hardware": "zero-a10g", "requested_hardware": "zero-a10g"})()


@pytest.fixture()
def fake_hub(monkeypatch):
    import huggingface_hub

    _FakeApi.uploads = []
    monkeypatch.setattr(huggingface_hub, "HfApi", _FakeApi)
    return _FakeApi


def _make_stage(zb, root):
    (root / "orrery").mkdir(parents=True)
    (root / "data" / "shards").mkdir(parents=True)
    (root / "data" / "tokenizer").mkdir(parents=True)
    for name in zb.SPACE_FILES:
        (root / name).write_text("print('ok')\n", encoding="utf-8")
    (root / "orrery" / "__init__.py").write_text("", encoding="utf-8")
    (root / "data" / "shards" / "val.bin").write_bytes(bytes(range(256)) * 64)
    (root / "data" / "tokenizer" / "tokenizer.json").write_text("{}", encoding="utf-8")
    return root


def test_deploy_uploads_only_the_allow_list_and_never_bytecode_or_stray_files(zb, tmp_path, fake_hub):
    from pathlib import Path as P

    stage = _make_stage(zb, tmp_path / "stage")
    home = str(P.home())
    (stage / "__pycache__").mkdir()
    (stage / "__pycache__" / "app.cpython-313.pyc").write_bytes(b"\x00\x01" + home.encode("utf-8"))
    (stage / "orrery" / "__pycache__").mkdir()
    (stage / "orrery" / "__pycache__" / "x.pyc").write_bytes(home.encode("utf-16-le"))
    (stage / "notes.txt").write_text(f"scratch in {home}\n", encoding="utf-8")
    rels = sorted(str(p.relative_to(stage)).replace("\\", "/") for p in zb.deploy_files(stage))
    assert rels == ["README.md", "app.py", "bench_core.py", "data/shards/val.bin", "data/tokenizer/tokenizer.json",
                    "orrery/__init__.py", "requirements.txt"]
    zb.deploy("ns/space", stage, execute=True)
    (call,) = fake_hub.uploads
    assert call["allow_patterns"] == list(zb.DEPLOY_ALLOW_PATTERNS)
    assert "*.pyc" in call["ignore_patterns"] and "__pycache__/*" in call["ignore_patterns"]


@pytest.mark.parametrize("where", ["app.py", "data/shards/val.bin", "orrery/__init__.py"])
@pytest.mark.parametrize("encoding", ["utf-8", "utf-16-le"])
def test_deploy_refuses_a_file_that_contains_the_home_path(zb, tmp_path, fake_hub, where, encoding):
    from pathlib import Path as P

    stage = _make_stage(zb, tmp_path / "stage")
    with (stage / where).open("ab") as fh:
        fh.write(b"\x00\xff" + str(P.home()).encode(encoding) + b"\x01")
    with pytest.raises(RuntimeError, match="refusing to deploy"):
        zb.deploy("ns/space", stage, execute=True)
    with pytest.raises(RuntimeError, match="refusing to deploy"):
        zb.deploy("ns/space", stage, execute=False)
    assert fake_hub.uploads == []


def test_deploy_refuses_the_user_name_and_host_name(zb, tmp_path, fake_hub):
    import getpass
    import socket

    for needle in (getpass.getuser(), socket.gethostname()):
        stage = _make_stage(zb, tmp_path / f"stage_{abs(hash(needle))}")
        (stage / "bench_core.py").write_bytes(b"x = 1  # " + needle.upper().encode("utf-8") + b"\n")
        with pytest.raises(RuntimeError, match="refusing to deploy"):
            zb.deploy("ns/space", stage)


@pytest.mark.parametrize(
    "payload",
    [
        b"hf_" + b"A1b2" * 10,
        "hf_".encode("utf-16-le") + ("A1b2" * 10).encode("utf-16-le"),
        ("c:" + chr(92) + "users" + chr(92) + "someone").encode(),
        ("D:" + chr(92) + "Users" + chr(92) + "someone").encode("utf-16-le"),
        "d:/USERS/someone".encode("utf-16-le"),
    ],
)
def test_leak_scan_catches_tokens_and_user_paths_in_any_case_and_utf16(zb, tmp_path, payload):
    f = tmp_path / "blob.bin"
    f.write_bytes(b"\x00\x07" * 100 + payload + b"\x01")
    assert zb.scan_for_leaks([f], tmp_path) == ["blob.bin"]
    clean = tmp_path / "clean.bin"
    clean.write_bytes(bytes(range(256)) * 32)
    assert zb.scan_for_leaks([clean], tmp_path) == []


# ------------------------------------------------------------------------- server-side deadline gate (both Spaces)


@pytest.fixture()
def harvest_app():
    return _load_module_from_path("_test_zgb_harvest_app", _HF_CLOUD_DIR / "space_zerogpu" / "app.py")


_BAD_DEADLINES = [
    pytest.param(lambda: time.time() - 1.0, id="past"),
    pytest.param(lambda: float("nan"), id="nan"),
    pytest.param(lambda: float("inf"), id="inf"),
    pytest.param(lambda: float("-inf"), id="-inf"),
    pytest.param(lambda: None, id="none"),
    pytest.param(lambda: "soon", id="string"),
    pytest.param(lambda: True, id="bool"),
    pytest.param(lambda: time.time() + 10_000.0, id="too-far-ahead"),
]


def test_gate_constants_match_the_client(zb, bench_app, harvest_app):
    zh = zb.zh
    for app in (bench_app, harvest_app):
        assert app.GATE_VERSION == zh.GATE_VERSION == 1
        assert app.GATE_WINDOW_S == zh.GATE_WINDOW_S
        assert app.MAX_CLOCK_SKEW_S == zh.MAX_CLOCK_SKEW_S


@pytest.mark.parametrize("make_deadline", _BAD_DEADLINES)
@pytest.mark.parametrize("which", ["bench_large", "bench_xlarge"])
def test_bench_wrappers_refuse_a_bad_deadline_without_calling_the_gpu_function(bench_app, monkeypatch, which, make_deadline):
    assert bench_app.HAS_SPACES is False  # the wrappers, not the spaces decorator, are what is under test
    calls: list[tuple] = []
    monkeypatch.setattr(bench_app, "_bench_large_gpu", lambda *a: calls.append(("large", a)) or "{}")
    monkeypatch.setattr(bench_app, "_bench_xlarge_gpu", lambda *a: calls.append(("xlarge", a)) or "{}")
    with pytest.raises(ValueError):
        getattr(bench_app, which)("{}", 60.0, make_deadline())
    assert calls == []


@pytest.mark.parametrize("which,size", [("bench_large", "large"), ("bench_xlarge", "xlarge")])
def test_bench_wrappers_accept_a_valid_deadline_and_forward_to_the_gpu_function(bench_app, monkeypatch, which, size):
    calls: list[tuple] = []
    monkeypatch.setattr(bench_app, "_bench_large_gpu", lambda *a: calls.append(("large", a)) or "L")
    monkeypatch.setattr(bench_app, "_bench_xlarge_gpu", lambda *a: calls.append(("xlarge", a)) or "X")
    out = getattr(bench_app, which)("{}", 60.0, time.time() + 300.0)
    assert out == ("L" if size == "large" else "X") and calls == [(size, ("{}", 60.0))]


def test_bench_gpu_functions_keep_the_lease_signature(bench_app):
    import inspect

    for name in ("_bench_large_gpu", "_bench_xlarge_gpu"):
        assert list(inspect.signature(getattr(bench_app, name)).parameters) == ["config_json", "duration_s"]
    assert bench_app._lease("{}", 77) == 77  # the spaces decorator calls duration(config_json, duration_s)


def test_bench_info_reports_the_gate_clock_and_sizes(zb, bench_app):
    info = json.loads(bench_app.info())
    assert info["gate"] == 1
    assert abs(info["server_time_unix"] - time.time()) < 30.0
    assert info["endpoint_sizes"] == {"/bench_large": "large", "/bench_xlarge": "xlarge"}
    assert {"app.py", "bench_core.py"} <= set(info["python_files_sha256"])
    # the Space's own reply passes the client's checks (hashes are of this very source tree)
    fake = _FakeClient(zb)
    fake.good_info = lambda: json.loads(bench_app.info())  # the Space's own /info, served through the fake client
    assert zb._verify_space(fake)["gate"] == 1


@pytest.mark.parametrize("make_deadline", _BAD_DEADLINES)
@pytest.mark.parametrize("which", ["rollouts", "score"])
def test_harvest_wrappers_refuse_a_bad_deadline_without_calling_the_gpu_function(harvest_app, monkeypatch, which, make_deadline):
    calls: list[str] = []
    monkeypatch.setattr(harvest_app, "run_v3_batch", lambda *a, **k: calls.append("rollouts") or "{}")
    monkeypatch.setattr(harvest_app, "score_v3_batch", lambda *a, **k: calls.append("score") or "{}")
    with pytest.raises(ValueError):
        if which == "rollouts":
            harvest_app._gradio_batch_rollouts("[]", "u/m", 4, 16, make_deadline())
        else:
            harvest_app._gradio_batch_score("[]", "u/m", 128, make_deadline())
    assert calls == []


def test_harvest_wrappers_accept_a_valid_deadline(harvest_app, monkeypatch):
    calls: list[tuple] = []
    monkeypatch.setattr(harvest_app, "run_v3_batch", lambda *a, **k: calls.append(("rollouts", a, k)) or "R")
    monkeypatch.setattr(harvest_app, "score_v3_batch", lambda *a, **k: calls.append(("score", a, k)) or "S")
    deadline = time.time() + 300.0
    assert harvest_app._gradio_batch_rollouts("[]", "u/m", 4, 16, deadline) == "R"
    assert harvest_app._gradio_batch_score("[]", "u/m", 128, deadline) == "S"
    assert [c[0] for c in calls] == ["rollouts", "score"]


def test_harvest_meta_reports_the_gate_and_passes_the_client_check(zb, harvest_app):
    zh = zb.zh
    meta = harvest_app.zerogpu_meta()
    assert meta["gate"] == 1 and abs(meta["server_time_unix"] - time.time()) < 30.0
    assert set(meta["endpoints"]) == set(zh.ENDPOINT_DURATION_SECONDS)
    zh.check_harvest_meta(meta)
    for patch in ({"gate": 0}, {"server_time_unix": time.time() + 120.0}, {"endpoints": {}},
                  {"endpoints": {n: {"duration": 600, "size": "large"} for n in zh.ENDPOINT_DURATION_SECONDS}},
                  {"endpoints": {n: {"duration": 75, "size": "tiny"} for n in zh.ENDPOINT_DURATION_SECONDS}}):
        with pytest.raises(RuntimeError):
            zh.check_harvest_meta({**meta, **patch})


def test_default_space_caller_checks_meta_first_and_never_uses_predict(zb, harvest_app, tmp_path, monkeypatch):
    import sys
    import types

    zh = zb.zh
    created: list[_HarvestFakeClient] = []

    class _HarvestFakeClient:
        def __init__(self, space_id, token=None):
            self.meta = harvest_app.zerogpu_meta()
            self.submits: list[tuple] = []
            self.predict_calls = 0
            self.jobs: list[_FakeJob] = []
            self.cancel_raises = False
            created.append(self)

        def submit(self, *args, api_name=None, **kw):
            self.submits.append((args, api_name))
            outcome = json.dumps(self.meta) if api_name == "/zerogpu_meta" else json.dumps({"results": []})
            job = _FakeJob(self, api_name, outcome)
            self.jobs.append(job)
            return job

        def predict(self, *a, **k):
            self.predict_calls += 1
            raise AssertionError("predict must not be called")

    monkeypatch.setitem(sys.modules, "gradio_client", types.SimpleNamespace(Client=_HarvestFakeClient))
    call = zh._default_space_caller("u/s", token="tok")
    (client,) = created
    assert [api for _a, api in client.submits] == ["/zerogpu_meta"]
    deadline = time.time() + 600.0
    assert call("/score_v3_batch", ["[]", "u/m", 128, deadline]) == json.dumps({"results": []})
    assert client.submits[-1] == (("[]", "u/m", 128, deadline), "/score_v3_batch")
    assert client.jobs[-1].timeout <= 600.0 + 300.0 + zh.MAX_BURST_SECONDS + 120.0 and client.predict_calls == 0

    # a Space that does not report the gate is refused BEFORE any charge: the ledger is never touched
    ledger = tmp_path / "state" / "ledger.json"

    class _NoGate(_HarvestFakeClient):
        def __init__(self, space_id, token=None):
            super().__init__(space_id, token)
            self.meta = {**self.meta, "gate": 0}

    monkeypatch.setitem(sys.modules, "gradio_client", types.SimpleNamespace(Client=_NoGate))
    with pytest.raises(RuntimeError, match="gate"):
        zh.harvest_zerogpu_daily(space_id="u/s", model_repo_id="u/m", mode="score", items=[{"id": "a", "text": "x"}],
                                 out_dir=tmp_path / "out", ledger_path=ledger, token="tok")
    assert not ledger.exists() and not (ledger.parent / "ledger.json.lock").exists()


def test_default_space_caller_refuses_when_the_meta_call_fails_without_echoing_the_token(zb, tmp_path, monkeypatch):
    import sys
    import types

    secret = "hf_MetaFailureSecret123456"

    class _Broken:
        def __init__(self, space_id, token=None):
            pass

        def submit(self, *a, **k):
            raise ConnectionError(f"cannot reach the Space with {secret}")

    monkeypatch.setitem(sys.modules, "gradio_client", types.SimpleNamespace(Client=_Broken))
    with pytest.raises(RuntimeError) as err:
        zb.zh._default_space_caller("u/s", token="tok")
    assert secret not in str(err.value) and err.value.__cause__ is None


def test_harvest_error_never_carries_the_token_or_a_cause(zb, tmp_path):
    zh = zb.zh
    secret = "hf_HarvestFailureSecret99999"

    def broken(api_name, args):
        raise RuntimeError(f"auth failed with {secret}")

    with pytest.raises(RuntimeError) as err:
        zh.harvest_zerogpu_daily(space_id="u/s", model_repo_id="u/m", mode="score", items=[{"id": "a", "text": "x"}],
                                 out_dir=tmp_path / "out", ledger_path=tmp_path / "ledger.json", space_client=broken)
    import traceback

    assert secret not in "".join(traceback.format_exception(err.value)) and err.value.__cause__ is None


def test_harvest_callers_receive_the_gate_deadline_as_the_last_argument(zb, tmp_path):
    zh = zb.zh
    seen: list[tuple[str, list]] = []

    def caller(api_name, args):
        seen.append((api_name, args))
        return json.dumps({"results": []})

    judge = type("J", (), {"check": lambda self, *a: {"status": "failed"}})()
    zh.harvest_zerogpu_daily(space_id="u/s", model_repo_id="u/m", mode="rollouts", items=[{"id": "a", "prompt": "p"}],
                             out_dir=tmp_path / "out", ledger_path=tmp_path / "l1.json", space_client=caller,
                             judge_pool=judge)
    zh.harvest_zerogpu_daily(space_id="u/s", model_repo_id="u/m", mode="score", items=[{"id": "a", "text": "x"}],
                             out_dir=tmp_path / "out", ledger_path=tmp_path / "l2.json", space_client=caller)
    assert [a for a, _ in seen] == ["/run_v3_batch", "/score_v3_batch"]
    for (_api, args), name in zip(seen, ("l1.json", "l2.json")):
        (burst,) = zh.load_ledger(tmp_path / name)["burst_log"]
        assert args[-1] == pytest.approx(datetime.fromisoformat(burst["time_utc"]).timestamp() + 600.0, abs=1e-3)
        assert burst["gate"] == 1


# --------------------------------------------------------------------------------- kill simulation, S1 and S3


def test_a_process_killed_between_charge_and_submit_leaves_a_counted_bounded_burst(zb, tmp_path):
    import multiprocessing as mp

    zh = zb.zh
    ledger = tmp_path / "state" / "ledger.json"
    ctx = mp.get_context("spawn")
    from orrery.tests import _zgb_mp_worker

    proc = ctx.Process(target=_zgb_mp_worker.charge_then_die, args=(str(_HF_CLOUD_DIR), str(ledger), 60.0, 1800.0))
    proc.start()
    proc.join(timeout=120)
    assert proc.exitcode == 1  # os._exit(1) ran: no finally block, no finish stamp, no submit
    (burst,) = zh.load_ledger(ledger)["burst_log"]
    assert burst["gate"] == 1 and burst["seconds"] == 240.0
    start = datetime.fromisoformat(burst["time_utc"])
    edge = start + timedelta(hours=24, minutes=5, seconds=960 + 240)
    assert zh.get_daily_usage_seconds(ledger, now=start + timedelta(minutes=1)) == pytest.approx(240.0)
    assert zh.get_daily_usage_seconds(ledger, now=edge - timedelta(seconds=1)) == pytest.approx(240.0)
    assert zh.get_daily_usage_seconds(ledger, now=edge + timedelta(seconds=1)) == 0.0


def test_a_missing_ledger_whose_lock_file_exists_is_refused(zb, tmp_path, monkeypatch):
    zh = zb.zh
    monkeypatch.setattr(zh, "LEDGER_MISSING_GRACE_S", 0.1)
    ledger = tmp_path / "state" / "ledger.json"
    zh.charge_if_under_cap(60.0, 2.0, 1800.0, ledger_path=ledger)
    ledger.unlink()  # deleted by hand: reading it as empty would forget the burst
    with pytest.raises(zh.ZeroGPULedgerMissing):
        zh.charge_if_under_cap(60.0, 2.0, 1800.0, ledger_path=ledger)
    with pytest.raises(zh.ZeroGPULedgerMissing):
        zh.get_daily_usage_seconds(ledger)
    with pytest.raises(zh.ZeroGPULedgerMissing):
        zh.record_burst_usage(10.0, ledger_path=ledger)
    assert not ledger.exists()


def test_the_missing_ledger_grace_starts_when_the_ledger_is_first_seen_missing_not_when_the_lock_wait_began(
    zb, tmp_path, monkeypatch
):
    import os

    zh = zb.zh
    ledger = tmp_path / "state" / "ledger.json"
    ledger.parent.mkdir(parents=True)
    lock_file = zh._lock_path(ledger)
    lock_file.write_bytes(b"\x00")  # the creator opened the lock file; its ledger does not exist yet
    monkeypatch.setattr(zh, "LEDGER_MISSING_GRACE_S", 0.5)

    fd = os.open(str(lock_file), os.O_RDWR)
    if os.name == "nt":
        import msvcrt

        os.lseek(fd, 0, os.SEEK_SET)
        msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
    else:
        import fcntl

        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)

    # Deterministic: a fake monotonic clock that only advances inside the waiter's own sleeps, and the "creator" acts
    # from that same sleep hook. No second thread and no real timing, so machine load cannot change the order.
    real_time = time
    state = {"now": 0.0, "released": False, "created": False}

    class FakeTime:
        def monotonic(self) -> float:
            return state["now"]

        def sleep(self, seconds: float) -> None:
            state["now"] += seconds
            if not state["released"] and state["now"] >= 0.9:  # longer than the grace: all of it spent waiting for the lock
                state["released"] = True
                state["release_at"] = state["now"]
                if os.name == "nt":
                    os.lseek(fd, 0, os.SEEK_SET)
                    msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
                else:
                    fcntl.flock(fd, fcntl.LOCK_UN)
                os.close(fd)
            elif state["released"] and not state["created"] and state["now"] >= state["release_at"] + 0.15:
                state["created"] = True  # the creator finishes shortly after the waiter first sees the ledger missing
                zh.save_ledger({"burst_log": []}, ledger)

        def __getattr__(self, name: str):
            return getattr(real_time, name)

    monkeypatch.setattr(zh, "time", FakeTime())
    with zh.ledger_lock(ledger, timeout=10.0):  # used to raise ZeroGPULedgerMissing straight after the lock wait
        assert ledger.is_file()
    assert state["released"] and state["created"]


def test_a_first_use_ledger_is_fine_and_reads_leave_no_files(zb, tmp_path):
    zh = zb.zh
    ledger = tmp_path / "state" / "ledger.json"
    assert zh.get_daily_usage_seconds(ledger) == 0.0
    assert not ledger.exists() and not (tmp_path / "state").exists()  # a read of an unused ledger creates nothing
    with pytest.raises(zh.ZeroGPUQuotaExceeded):  # the very first charge is refused (cap below the charge)
        zh.charge_if_under_cap(600.0, 2.0, 100.0, ledger_path=ledger)
    assert ledger.is_file()  # the lock and the ledger come into being together, so the next call is not refused
    assert zh.load_ledger(ledger)["burst_log"] == []
    zh.charge_if_under_cap(60.0, 2.0, 1800.0, ledger_path=ledger)
    assert len(zh.load_ledger(ledger)["burst_log"]) == 1


def test_ledger_add_cli_records_a_manual_entry(zb, tmp_path, monkeypatch, capsys):
    zh = zb.zh
    ledger = tmp_path / "state" / "ledger.json"
    monkeypatch.setattr(zh, "DEFAULT_LEDGER_PATH", ledger)
    assert zb.main(["ledger", "add", "--seconds", "300"]) == 0
    (burst,) = zh.load_ledger(ledger)["burst_log"]
    assert burst["kind"] == "manual" and burst["seconds"] == 300.0 and "gate" not in burst
    out = json.loads(capsys.readouterr().out)
    assert out["recorded_manual_s"] == 300.0 and out["ledger_used_s"] == 300.0
    for bad in ("nan", "inf", "0", "-3"):
        with pytest.raises(SystemExit):
            zb.main(["ledger", "add", f"--seconds={bad}"])
    assert zb.main(["ledger"]) == 0  # plain `ledger` still prints the status
    assert json.loads(capsys.readouterr().out)["ledger_used_s"] == 300.0


# ------------------------------------------------------------------ review follow-ups (margin, skew, drift, types)


def test_lease_overhead_covers_the_gpu_wait_and_the_bound_includes_clock_skew(zb, tmp_path):
    zh = zb.zh
    assert zh.LEASE_OVERHEAD_S == 60.0 and zh.MAX_CLOCK_SKEW_S == 60.0
    t0 = datetime(2026, 12, 3, 10, 0, tzinfo=timezone.utc)
    rec = zh.charge_if_under_cap(100.0, 2.0, 1800.0, now=t0, ledger_path=tmp_path / "l.json")
    assert datetime.fromisoformat(rec["bound_end_utc"]) == t0 + timedelta(seconds=600 + 60 + 300 + 200)


def test_batch_gpu_decorators_use_the_constant_the_meta_endpoint_reports(zb, harvest_app):
    import re

    src = (_HF_CLOUD_DIR / "space_zerogpu" / "app.py").read_text(encoding="utf-8")
    for fn in ("run_v3_batch", "score_v3_batch"):
        assert re.search(r"@gpu_decorator\(duration=BATCH_GPU_DURATION_S\)\s*\ndef " + fn + r"\(", src), fn
        assert getattr(harvest_app, fn)._zerogpu_duration == harvest_app.BATCH_GPU_DURATION_S
    meta = harvest_app.zerogpu_meta()
    for endpoint, fn in (("/run_v3_batch", "run_v3_batch"), ("/score_v3_batch", "score_v3_batch")):
        assert meta["endpoints"][endpoint]["duration"] == getattr(harvest_app, fn)._zerogpu_duration
        assert meta["endpoints"][endpoint]["duration"] <= zb.zh.ENDPOINT_DURATION_SECONDS[endpoint]


def test_bench_gpu_decorators_take_their_size_from_the_table_the_info_endpoint_reports(bench_app):
    import re

    src = (_HF_CLOUD_DIR / "space_zerogpu_bench" / "app.py").read_text(encoding="utf-8")
    assert not re.search(r'@gpu\("', src)  # no size literal that could drift from endpoint_sizes
    pairs = re.findall(r'@gpu\(ENDPOINT_SIZES\["(/bench_\w+)"\]\)\s*\ndef (_bench_\w+)_gpu\(', src)
    assert sorted(pairs) == [("/bench_large", "_bench_large"), ("/bench_xlarge", "_bench_xlarge")]
    for endpoint, fn in pairs:
        assert endpoint == "/" + fn.lstrip("_")
    assert json.loads(bench_app.info())["endpoint_sizes"] == bench_app.ENDPOINT_SIZES


def test_a_concurrent_futures_timeout_is_handled_like_the_builtin(zb):
    import concurrent.futures

    fake = _FakeClient(zb, concurrent.futures.TimeoutError("queue timeout"))
    with pytest.raises(TimeoutError) as err:
        zb.zh.submit_and_wait(fake, "/x", ("a", time.time() + 600.0), not_after_unix=time.time() + 600.0, lease_s=75.0)
    assert fake.jobs[0].cancelled and err.value.__cause__ is None
    assert "concurrent.futures.TimeoutError" in (_HF_CLOUD_DIR / "zerogpu_daily_harvest.py").read_text(encoding="utf-8")


def test_the_studio_event_is_not_exposed_through_the_api():
    import re

    src = (_HF_CLOUD_DIR / "space_zerogpu" / "app.py").read_text(encoding="utf-8")
    block = re.search(r"\.click\(\s*fn=studio_generate,.*?\n            \)", src, re.S)
    assert block and "api_name=False" in block.group(0)
    # api_name=False hides the endpoint from the generated API; it is not access control, and the comment must not claim so.
    assert "never the API" not in block.group(0) and "NOT access control" in block.group(0)


@pytest.mark.parametrize("gate", [True, 1.0, "1", 2])
def test_only_the_integer_gate_version_gets_the_gated_floor(zb, tmp_path, gate):
    zh = zb.zh
    t0 = datetime(2026, 12, 3, 10, 0, tzinfo=timezone.utc)
    bursts = [_burst(t0, 240.0, gate=gate, time_utc_end=None)]
    ledger = _write_ledger(tmp_path / "ledger.json", bursts, _date_total(bursts))
    after_gated_floor = t0 + timedelta(hours=24, minutes=5, seconds=1200 + 1)
    assert zh.get_daily_usage_seconds(ledger, now=after_gated_floor) == pytest.approx(240.0)  # legacy 48 h floor
    good = [_burst(t0, 240.0, gate=1, time_utc_end=None)]
    ok = _write_ledger(tmp_path / "ok.json", good, _date_total(good))
    assert zh.get_daily_usage_seconds(ok, now=after_gated_floor) == 0.0
