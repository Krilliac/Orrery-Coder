"""Offline tests for the ZeroGPU throughput bench (orrery-zero/hf_cloud/space_zerogpu_bench + zerogpu_bench.py).

Nothing here contacts the Hub or a Space: config validation, argv parity with the paid worker's d1 recipe and
train_lm's parser, and the quota guard (charge before the call, size factor, UTC-day and rolling-24h caps)."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
from pathlib import Path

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
    zb.zh.record_burst_usage(550.0, ledger_path=ledger, now=datetime.now(timezone.utc) - timedelta(hours=3))
    with pytest.raises(zb.zh.ZeroGPUQuotaExceeded):
        zb.guard_and_charge("large", 60, label="x", max_daily_minutes=10, ledger_path=ledger, call_log=log)
    ledger.unlink()
    zb.zh.record_burst_usage(550.0, ledger_path=ledger, now=datetime.now(timezone.utc) - timedelta(hours=25))
    zb.guard_and_charge("large", 60, label="y", max_daily_minutes=10, ledger_path=ledger, call_log=log)


def test_bench_guard_reads_the_shared_ledger_not_its_own_log(zb, tmp_path):
    """One accounting: harvester bursts block the bench, and a bench-only call log entry does not."""
    ledger = tmp_path / "ledger.json"
    log = tmp_path / "calls.jsonl"
    zb.zh.record_burst_usage(550.0, ledger_path=ledger)  # as the daily harvester would
    with pytest.raises(zb.zh.ZeroGPUQuotaExceeded):
        zb.guard_and_charge("large", 60, label="x", max_daily_minutes=10, ledger_path=ledger, call_log=log)
    assert zb.quota_status(ledger_path=ledger, call_log=log)["ledger_used_s"] == 550.0
    ledger.unlink()
    log.write_text(json.dumps({"event": "charge", "time_utc": datetime.now(timezone.utc).isoformat(),
                               "charge_s": 550.0}) + "\n", encoding="utf-8")
    zb.guard_and_charge("large", 60, label="y", max_daily_minutes=10, ledger_path=ledger, call_log=log)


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
    assert zb.zh.effective_daily_cap_seconds() == 36.0 * 60.0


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
    assert zh.get_daily_usage_seconds(ledger, now=probe) == pytest.approx(150.0)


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

    def work():
        n = 0
        for _ in range(10):
            try:
                zh.charge_if_under_cap(50.0, 1.0, 2160.0, ledger_path=ledger)
                n += 1
            except zh.ZeroGPUQuotaExceeded:
                pass
        accepted.append(n)

    threads = [threading.Thread(target=work) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=300)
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
    zh = zb.zh
    ledger = tmp_path / "ledger.json"
    t0 = datetime(2026, 12, 3, 10, 0, tzinfo=timezone.utc)
    rec = zh.charge_if_under_cap(600.0, 1.0, 2160.0, now=t0, ledger_path=ledger)
    # a burst whose real end is 30 minutes after its start is still counted at start + 24 h 10 m
    assert zh.finish_burst(rec["burst_id"], ledger_path=ledger, now=t0 + timedelta(minutes=30)) is True
    assert zh.get_daily_usage_seconds(ledger, now=t0 + timedelta(hours=24, minutes=10)) == pytest.approx(600.0)
    # a late real end (queue + cold start) extends it; an early finish never shortens the provisional floor
    zh.finish_burst(rec["burst_id"], ledger_path=ledger, now=t0 + timedelta(hours=3))
    assert zh.get_daily_usage_seconds(ledger, now=t0 + timedelta(hours=27)) == pytest.approx(600.0)
    assert zh.get_daily_usage_seconds(ledger, now=t0 + timedelta(hours=27, minutes=10)) == 0.0
    assert zh.finish_burst("no-such-burst", ledger_path=ledger) is False


def test_burst_with_no_end_stamp_still_counts_at_start_plus_24h20m(zb, tmp_path):
    """Provisional end on every charge, and a legacy burst with no end counts MAX_QUEUE_WAIT_S longer."""
    zh = zb.zh
    t0 = datetime(2026, 12, 3, 10, 0, tzinfo=timezone.utc)
    at = t0 + timedelta(hours=24, minutes=20)
    legacy = tmp_path / "legacy.json"
    zh.record_burst_usage(600.0, ledger_path=legacy, now=t0)  # no end stamp of any kind
    assert zh.get_daily_usage_seconds(legacy, now=at) == pytest.approx(600.0)
    assert zh.get_daily_usage_seconds(legacy, now=t0 + timedelta(hours=25)) == 0.0
    charged = tmp_path / "charged.json"
    zh.charge_if_under_cap(600.0, 1.0, 2160.0, now=t0, ledger_path=charged)  # finish_burst never ran
    assert zh.get_daily_usage_seconds(charged, now=at) == pytest.approx(600.0)
    assert zh.get_daily_usage_seconds(charged, now=t0 + timedelta(hours=25)) == 0.0


class _FakeClient:
    def __init__(self, outcome):
        self.outcome = outcome

    def predict(self, *args, **kwargs):
        if isinstance(self.outcome, BaseException):
            raise self.outcome
        return self.outcome


@pytest.mark.parametrize("outcome", [TimeoutError("queue timeout"), json.dumps({"metrics": {}, "config": {}})])
def test_bench_run_stamps_the_burst_end_on_success_and_on_error(zb, tmp_path, monkeypatch, outcome):
    ledger = tmp_path / "ledger.json"
    monkeypatch.setattr(zb, "_client", lambda space_id: _FakeClient(outcome))
    kwargs = dict(execute=True, ledger_path=ledger, call_log=tmp_path / "calls.jsonl", results_dir=tmp_path / "res")
    if isinstance(outcome, BaseException):
        with pytest.raises(RuntimeError):
            zb.run("ns/space", "large", {"label": "t"}, 60, **kwargs)
    else:
        zb.run("ns/space", "large", {"label": "t"}, 60, **kwargs)
    (burst,) = zb.zh.load_ledger(ledger)["burst_log"]
    assert datetime.fromisoformat(burst["time_utc_end"]) >= datetime.fromisoformat(burst["time_utc"])


def test_bench_run_stamps_the_burst_end_when_the_client_cannot_be_built(zb, tmp_path, monkeypatch):
    ledger = tmp_path / "ledger.json"

    def boom(space_id):
        raise RuntimeError("no HF token")

    monkeypatch.setattr(zb, "_client", boom)
    with pytest.raises(RuntimeError):
        zb.run("ns/space", "large", {"label": "t"}, 60, execute=True, ledger_path=ledger,
               call_log=tmp_path / "calls.jsonl", results_dir=tmp_path / "res")
    (burst,) = zb.zh.load_ledger(ledger)["burst_log"]
    assert burst.get("time_utc_end")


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
    monkeypatch.setattr(zb, "_client", lambda space_id: _FakeClient(json.dumps({"metrics": {}, "config": {}})))
    out = zb.run("ns/space", "large", {"label": "t"}, 60, execute=True, ledger_path=ok_ledger,
                 call_log=tmp_path / "calls_ok.jsonl", results_dir=tmp_path / "res")
    assert Path(out["result_file"]).is_file()  # the result is returned and written
    (burst,) = zh.load_ledger(ok_ledger)["burst_log"]
    start = datetime.fromisoformat(burst["time_utc"])
    assert zh.get_daily_usage_seconds(ok_ledger, now=start + timedelta(hours=24, minutes=20)) == pytest.approx(60.0)

    bad_ledger = tmp_path / "bad.json"
    bad_log = tmp_path / "calls_bad.jsonl"
    monkeypatch.setattr(zb, "_client", lambda space_id: _FakeClient(TimeoutError("queue timeout")))
    with pytest.raises(RuntimeError, match="TimeoutError") as err:
        zb.run("ns/space", "large", {"label": "t"}, 60, execute=True, ledger_path=bad_ledger, call_log=bad_log,
               results_dir=tmp_path / "res")
    assert isinstance(err.value.__cause__, TimeoutError)  # the real error stays primary, not the PermissionError
    events = [json.loads(ln) for ln in bad_log.read_text(encoding="utf-8").splitlines()]
    assert "TimeoutError" in events[-1]["error"] and events[-1]["end_stamped"] is False
    (burst,) = zh.load_ledger(bad_ledger)["burst_log"]
    start = datetime.fromisoformat(burst["time_utc"])
    assert zh.get_daily_usage_seconds(bad_ledger, now=start + timedelta(hours=24, minutes=20)) == pytest.approx(60.0)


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
