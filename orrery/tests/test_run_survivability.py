"""CPU regressions for run survivability (E6 lane A): non-finite step policy, VRAM/throughput guards, SIGBREAK,
``--resume-state auto``, grad-norm logging and ``--grad-clip``. Nothing touches the GPU or the network."""
from __future__ import annotations

import signal
import time as real_time
import types

import pytest
import torch

import orrery.checkpointing as checkpointing
import orrery.train_lm as train_lm
from orrery.tests.test_training_fixes import (
    _load_state,
    _only_run_dir,
    _patch_training_forward,
    _read_jsonl,
    run_env,  # noqa: F401 - fixture
)

NO_PERIODIC_SAVE = ("--save-state-every", "100", "--save-every-minutes", "0", "--milestone-every", "0")


def _nan_at(*calls: int):
    def hook(n, out):
        if n in calls:
            out.loss = out.loss * float("nan")
        return out

    return hook


def _count_optimizer_steps(monkeypatch):
    calls = {"n": 0}
    orig = torch.optim.AdamW.step

    def spy(self, *a, **k):
        calls["n"] += 1
        return orig(self, *a, **k)

    monkeypatch.setattr(torch.optim.AdamW, "step", spy)
    return calls


def _interrupt_at(monkeypatch, call: int):
    def hook(n, out):
        if n == call:
            raise KeyboardInterrupt
        return out

    _patch_training_forward(monkeypatch, hook)


def _events(run_env, name):
    return [r for r in _read_jsonl(run_env["out"] / "metrics.jsonl") if r.get("event") == name]


# ---------------------------------------------------------------- O04-05: non-finite policy
def test_skip_policy_drops_the_bad_step_and_continues(run_env, monkeypatch):
    _patch_training_forward(monkeypatch, _nan_at(3))
    steps = _count_optimizer_steps(monkeypatch)
    metrics = train_lm.main(run_env["argv"]("--steps", "6", "--nonfinite-policy", "skip", *NO_PERIODIC_SAVE))
    assert metrics["steps_completed"] == 6
    assert metrics["nonfinite_skipped_steps"] == 1
    assert steps["n"] == 5, "the poisoned step must never reach optimizer.step"
    skips = _events(run_env, "nonfinite_skip")
    assert [e["step"] for e in skips] == [3] and skips[0]["consecutive"] == 1
    assert all(r["loss"] == r["loss"] for r in _events(run_env, "train")), "no NaN loss may reach the train log"


def test_skip_resets_consecutive_count_after_a_finite_step(run_env, monkeypatch):
    _patch_training_forward(monkeypatch, _nan_at(2, 3, 5, 6))
    metrics = train_lm.main(
        run_env["argv"]("--steps", "8", "--nonfinite-policy", "skip", "--nonfinite-max-consecutive", "3", *NO_PERIODIC_SAVE)
    )
    assert metrics["steps_completed"] == 8 and metrics["nonfinite_skipped_steps"] == 4
    assert [e["consecutive"] for e in _events(run_env, "nonfinite_skip")] == [1, 2, 1, 2]


def test_skip_policy_max_consecutive_saves_last_finite_state_and_aborts(run_env, monkeypatch):
    _patch_training_forward(monkeypatch, _nan_at(3, 4, 5))
    with pytest.raises(train_lm.NonFiniteStepAbort, match="3 consecutive non-finite steps"):
        train_lm.main(
            run_env["argv"](
                "--steps", "9", "--nonfinite-policy", "skip", "--nonfinite-max-consecutive", "3",
                "--save-state-every", "2", "--save-every-minutes", "0", "--milestone-every", "0",
            )
        )
    state = _load_state(run_env["out"] / "training_state.pt")
    # The two earlier skips consumed their batches (steps 3 and 4 are slots with no update); the third, fatal one is
    # not consumed, so a resume replays it. The weights are untouched since step 2.
    assert state["step"] == 4 and state["tokens_seen"] == 4 * 32
    assert state["loader_state_dict"]["cursor"] == 4 * 32
    at_step_2 = _load_state(_only_run_dir(run_env["out"]) / "state.step000000002.pt")
    for name, value in at_step_2["model_state_dict"].items():
        assert torch.equal(state["model_state_dict"][name], value), name
    assert all(torch.isfinite(t).all() for t in state["model_state_dict"].values() if t.is_floating_point())
    assert [e["step"] for e in _events(run_env, "nonfinite_skip")] == [3, 4, 5]
    assert _events(run_env, "abort")[-1]["reason"] == "nonfinite"


def test_raise_policy_default_saves_last_finite_boundary_before_raising(run_env, monkeypatch):
    _patch_training_forward(monkeypatch, _nan_at(3))
    with pytest.raises(checkpointing.NonFiniteStateError, match="Non-finite training loss"):
        train_lm.main(run_env["argv"]("--steps", "6", *NO_PERIODIC_SAVE))
    state = _load_state(run_env["out"] / "training_state.pt")
    assert state["step"] == 2
    assert all(torch.isfinite(t).all() for t in state["model_state_dict"].values() if t.is_floating_point())


def test_raise_policy_without_saving_still_raises_and_writes_nothing(run_env, monkeypatch):
    _patch_training_forward(monkeypatch, _nan_at(3))
    with pytest.raises(checkpointing.NonFiniteStateError):
        train_lm.main(run_env["argv"]("--steps", "6", "--save-state-every", "0", "--save-every-minutes", "0"))
    assert not (run_env["out"] / "training_state.pt").exists()


def test_no_loss_scaler_exists_so_a_skip_has_no_scale_state_to_restore():
    """bf16 autocast, no GradScaler: there is no loss-scale state a skipped step could corrupt."""
    src = (train_lm.Path(train_lm.__file__)).read_text(encoding="utf-8")
    assert "GradScaler" not in src and "loss_scale" not in src


# ---------------------------------------------------------------- bit identity of the defaults
def test_new_flags_at_their_defaults_do_not_change_the_numerics(run_env, monkeypatch):
    common = ("--steps", "5", "--save-state-every", "5")
    base = train_lm.main(run_env["argv"](*common))
    base_losses = [r["loss"] for r in _events(run_env, "train")]
    ref = _load_state(run_env["out"] / "training_state.pt")
    other = run_env["tmp"] / "explicit"
    explicit = train_lm.main(
        run_env["argv"](
            *common, "--out", str(other), "--nonfinite-policy", "skip", "--nonfinite-max-consecutive", "8",
            "--grad-clip", "1.0", "--toks-collapse-frac", "0.3",
        )
    )
    got = _load_state(other / "training_state.pt")
    assert base_losses and base_losses == [r["loss"] for r in _read_jsonl(other / "metrics.jsonl") if r["event"] == "train"]
    assert base["final_val"]["val_loss"] == explicit["final_val"]["val_loss"]
    for name, value in ref["model_state_dict"].items():
        assert torch.equal(got["model_state_dict"][name], value), name
    assert base["exit_code"] == 0 and base["nonfinite_skipped_steps"] == 0


# ---------------------------------------------------------------- O04-06: grad norm and --grad-clip
def test_train_event_carries_grad_norm_and_clip_fraction(run_env):
    metrics = train_lm.main(run_env["argv"]("--steps", "4", "--save-state-every", "4"))
    events = _events(run_env, "train")
    assert events and all(isinstance(e["grad_norm"], float) and e["grad_norm"] > 0 for e in events)
    assert all(0.0 <= e["clip_frac"] <= 1.0 for e in events)
    assert all(not k.startswith("vram_") for e in events for k in e), "CPU records carry no VRAM fields"
    assert _load_state(run_env["out"] / "training_state.pt")["extra"]["run_config"]["grad_clip"] == 1.0
    assert metrics["grad_clip"] == 1.0


def test_grad_clip_flag_is_applied_and_recorded(run_env):
    train_lm.main(run_env["argv"]("--steps", "3", "--grad-clip", "1e-6", "--save-state-every", "3"))
    assert all(e["clip_frac"] == 1.0 for e in _events(run_env, "train"))
    cfg = _load_state(run_env["out"] / "training_state.pt")["extra"]["run_config"]
    assert cfg["grad_clip"] == 1e-6


def test_changed_grad_clip_is_refused_on_resume_but_policy_change_is_not(run_env, monkeypatch):
    _interrupt_at(monkeypatch, 3)
    with pytest.raises(KeyboardInterrupt):
        train_lm.main(run_env["argv"]("--steps", "4", "--save-state-every", "0"))
    state = run_env["out"] / "training_state.pt"
    with pytest.raises(checkpointing.ResumeMismatchError, match="grad_clip"):
        train_lm.main(run_env["argv"]("--steps", "4", "--resume-state", str(state), "--grad-clip", "0.5"))
    metrics = train_lm.main(
        run_env["argv"]("--steps", "4", "--resume-state", str(state), "--nonfinite-policy", "skip")
    )
    assert metrics["resumed_from_step"] == 2 and metrics["steps_completed"] == 4


@pytest.mark.parametrize("flag,value", [("--grad-clip", "0"), ("--grad-clip", "nan"), ("--toks-collapse-frac", "0"),
                                        ("--nonfinite-max-consecutive", "0"), ("--toks-collapse-windows", "0")])
def test_nonsense_values_are_refused(run_env, flag, value):
    with pytest.raises(ValueError, match=flag):
        train_lm.main(run_env["argv"]("--steps", "2", flag, value))


# ---------------------------------------------------------------- O04-15: SIGBREAK and --resume-state auto
def test_sigbreak_is_registered_with_the_sigterm_handler(run_env, monkeypatch):
    monkeypatch.setattr(signal, "SIGBREAK", 21, raising=False)
    registered: dict[int, object] = {}

    def fake_signal(num, handler):
        registered[int(num)] = handler
        return signal.SIG_DFL

    monkeypatch.setattr(train_lm.signal, "signal", fake_signal)
    monkeypatch.setattr(train_lm.signal, "getsignal", lambda num: signal.SIG_DFL)
    train_lm.main(run_env["argv"]("--steps", "2", "--save-state-every", "0", "--save-every-minutes", "0"))
    assert 21 in registered, "SIGBREAK was not registered"
    assert registered[21] is registered[int(signal.SIGTERM)]


def test_resume_state_auto_starts_fresh_when_nothing_is_saved(run_env):
    metrics = train_lm.main(run_env["argv"]("--steps", "2", "--resume-state", "auto", "--save-state-every", "2"))
    assert metrics["resumed_from_step"] == 0 and metrics["steps_completed"] == 2


def test_resume_state_auto_resumes_the_latest_state(run_env, monkeypatch):
    _interrupt_at(monkeypatch, 3)
    with pytest.raises(KeyboardInterrupt):
        train_lm.main(run_env["argv"]("--steps", "4", "--resume-state", "auto", "--save-state-every", "2"))
    metrics = train_lm.main(run_env["argv"]("--steps", "4", "--resume-state", "auto", "--save-state-every", "2"))
    assert metrics["resumed_from_step"] == 2 and metrics["steps_completed"] == 4


def test_strict_resume_modes_still_refuse_a_missing_state(run_env):
    with pytest.raises(FileNotFoundError):
        train_lm.main(run_env["argv"]("--steps", "2", "--resume-state", "latest", "--save-state-every", "2"))


# ---------------------------------------------------------------- O04-03: VRAM fields, allocator warning, tok/s guard
def test_cuda_memory_fields_cpu_is_empty_and_cuda_lists_every_figure(monkeypatch):
    assert train_lm.cuda_memory_fields(torch.device("cpu")) == {}
    mib = 1024 ** 2
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda d=None: 100 * mib)
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda d=None: 150 * mib)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda d=None: 120 * mib)
    monkeypatch.setattr(torch.cuda, "max_memory_reserved", lambda d=None: 160 * mib)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda d=None: (800 * mib, 1000 * mib))
    assert train_lm.cuda_memory_fields(torch.device("cuda", 0)) == {
        "vram_allocated_mb": 100.0, "vram_reserved_mb": 150.0, "vram_peak_allocated_mb": 120.0,
        "vram_peak_reserved_mb": 160.0, "vram_free_mb": 800.0, "vram_total_mb": 1000.0,
    }


def test_alloc_conf_warning():
    cuda, cpu = torch.device("cuda", 0), torch.device("cpu")
    assert train_lm.alloc_conf_warning(cpu, {}) is None
    assert "expandable_segments" in train_lm.alloc_conf_warning(cuda, {})
    assert "expandable_segments" in train_lm.alloc_conf_warning(cuda, {"PYTORCH_CUDA_ALLOC_CONF": "max_split_size_mb:128"})
    assert train_lm.alloc_conf_warning(cuda, {"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}) is None
    assert train_lm.alloc_conf_warning(cuda, {"PYTORCH_ALLOC_CONF": "max_split_size_mb:64,expandable_segments:True"}) is None


class FakeClock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


def test_collapse_guard_unit_with_a_fake_clock():
    clock, tokens = FakeClock(), 0
    guard = train_lm.ToksCollapseGuard(frac=0.3, windows=3, baseline_windows=3)
    fired = []

    def window(seconds):
        nonlocal tokens
        tokens += 1000
        clock.t += seconds
        fired.append(guard.observe(tokens, clock()))

    guard.observe(tokens, clock())  # origin
    window(50.0)  # cold first window: discarded
    for _ in range(3):
        window(1.0)  # 1000 tok/s baseline
    assert guard.baseline == 1000.0
    window(2.0)  # 500 tok/s: above 0.3x
    window(10.0)  # 100 tok/s: slow 1
    window(10.0)  # slow 2
    assert not any(fired)
    window(10.0)  # slow 3 -> fires once
    assert fired[-1] is True and guard.triggered
    window(10.0)
    assert fired[-1] is False, "one trigger per episode"
    window(1.0)  # recovery re-arms
    assert not guard.triggered and guard.slow_streak == 0


def test_collapse_guard_ignores_a_zero_length_window():
    guard = train_lm.ToksCollapseGuard(frac=0.3, windows=1, baseline_windows=1)
    guard.observe(0, 0.0)
    assert guard.observe(100, 0.0) is False


def _fake_time(monkeypatch, clock):
    shim = types.SimpleNamespace(
        perf_counter=clock, time=real_time.time, monotonic=real_time.monotonic, sleep=real_time.sleep
    )
    monkeypatch.setattr(train_lm, "time", shim)


def _slowing_forward(monkeypatch, clock, slow_from):
    def hook(n, out):
        clock.t += 1.0 if n < slow_from else 60.0
        return out

    _patch_training_forward(monkeypatch, hook)


def test_collapse_guard_warns_only_by_default(run_env, monkeypatch):
    clock = FakeClock()
    _fake_time(monkeypatch, clock)
    _slowing_forward(monkeypatch, clock, slow_from=9)
    metrics = train_lm.main(run_env["argv"]("--steps", "14", "--save-state-every", "100", "--save-every-minutes", "0"))
    assert metrics["steps_completed"] == 14 and metrics["exit_code"] == 0 and not metrics["stopped_by_toks_collapse"]
    events = _events(run_env, "toks_collapse")
    assert len(events) == 1 and events[0]["action"] == "warn"


def test_collapse_exit_saves_and_returns_the_distinct_exit_code(run_env, monkeypatch):
    clock = FakeClock()
    _fake_time(monkeypatch, clock)
    _slowing_forward(monkeypatch, clock, slow_from=9)
    metrics = train_lm.main(
        run_env["argv"]("--steps", "14", "--toks-collapse-exit", "--save-state-every", "100", "--save-every-minutes", "0")
    )
    assert metrics["stopped_by_toks_collapse"] is True
    assert metrics["exit_code"] == train_lm.TOKS_COLLAPSE_EXIT_CODE == 87
    assert metrics["steps_completed"] < 14
    assert metrics["final_state_saved"] is True
    assert _load_state(run_env["out"] / "training_state.pt")["step"] == metrics["steps_completed"]
    assert _events(run_env, "toks_collapse")[0]["action"] == "exit"
