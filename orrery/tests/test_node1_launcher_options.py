"""Node1 launcher: opt-in ROCm env settings and the SDPA known-answer self-check (CPU-testable parts)."""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
LAUNCHER = ROOT / "orrery-zero" / "node1" / "run_node1_zero_ablation.py"


@pytest.fixture(scope="module")
def launcher():
    if not LAUNCHER.is_file():
        pytest.skip("launcher not present")
    spec = importlib.util.spec_from_file_location("run_node1_zero_ablation_under_test", LAUNCHER)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_defaults_keep_aotriton_on_and_nothing_else(launcher):
    # R13 numbers were measured with the flag on; a bare launch must keep it (E4: flash/efficient need it on gfx1200).
    assert launcher.remote_env_lines(launcher.parse_args([])) == ["$env:TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL = '1'"]


def test_no_aotriton_opt_out(launcher):
    assert launcher.remote_env_lines(launcher.parse_args(["--no-aotriton-experimental"])) == []


def test_all_options_become_env_lines(launcher):
    args = launcher.parse_args(
        ["--tunableop-file", r"D:\o'dd path\tune.csv", "--sdpa-selfcheck"]
    )
    lines = launcher.remote_env_lines(args)
    assert "$env:TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL = '1'" in lines
    assert "$env:PYTORCH_TUNABLEOP_ENABLED = '1'" in lines
    assert "$env:PYTORCH_TUNABLEOP_TUNING = '0'" in lines
    assert "$env:PYTORCH_TUNABLEOP_FILENAME = 'D:\\o''dd path\\tune.csv'" in lines  # PS single-quote escaping
    assert "$env:ORRERY_SDPA_SELFCHECK = '1'" in lines


def test_worker_source_has_selfcheck_and_no_hardcoded_aotriton(launcher):
    src = launcher.build_remote_worker_source()
    assert "__SDPA_SELFCHECK_SOURCE__" not in src
    assert "def sdpa_known_answer_selfcheck" in src
    assert "TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=" not in src
    compile(src, "worker", "exec")


def test_selfcheck_passes_on_cpu(launcher):
    info = launcher.sdpa_known_answer_selfcheck("cpu", dtype=torch.float32, rel_tol=1e-4)
    assert info["ok"] and not info["forced_math"] and info["rel_err"] < 1e-4


def test_selfcheck_failure_forces_math(launcher, monkeypatch):
    import torch.backends.cuda as bcuda
    import torch.nn.functional as F

    calls = []
    monkeypatch.setattr(bcuda, "enable_flash_sdp", lambda v: calls.append(("flash", v)))
    monkeypatch.setattr(bcuda, "enable_mem_efficient_sdp", lambda v: calls.append(("mem", v)))
    monkeypatch.setattr(bcuda, "enable_math_sdp", lambda v: calls.append(("math", v)))
    monkeypatch.setattr(bcuda, "enable_cudnn_sdp", lambda v: calls.append(("cudnn", v)))
    real = F.scaled_dot_product_attention
    monkeypatch.setattr(F, "scaled_dot_product_attention", lambda *a, **k: real(*a, **k) * 1.1)
    info = launcher.sdpa_known_answer_selfcheck("cpu", dtype=torch.float32)
    assert not info["ok"] and info["forced_math"]
    assert ("math", True) in calls and ("flash", False) in calls and ("mem", False) in calls


def test_selfcheck_exception_forces_math(launcher, monkeypatch):
    import torch.backends.cuda as bcuda
    import torch.nn.functional as F

    calls = []
    monkeypatch.setattr(bcuda, "enable_math_sdp", lambda v: calls.append(v))
    monkeypatch.setattr(bcuda, "enable_flash_sdp", lambda v: None)
    monkeypatch.setattr(bcuda, "enable_mem_efficient_sdp", lambda v: None)
    monkeypatch.setattr(bcuda, "enable_cudnn_sdp", lambda v: None)

    def boom(*a, **k):
        raise RuntimeError("hip error")

    monkeypatch.setattr(F, "scaled_dot_product_attention", boom)
    info = launcher.sdpa_known_answer_selfcheck("cpu", dtype=torch.float32)
    assert info["forced_math"] and "hip error" in info["reason"] and calls == [True]
