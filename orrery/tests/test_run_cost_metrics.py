"""F141: the run-cost figures reach metrics.jsonl and the console on every run, including ``--no-final-save``."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import orrery.train_lm as train_lm  # noqa: E402
from orrery.tests.test_audit_train import _events  # noqa: E402
from orrery.tests.test_training_fixes import run_env  # noqa: E402,F401  (run_env is a fixture)

COST_KEYS = (
    "peak_vram_allocated_mb",
    "peak_vram_reserved_mb",
    "cold_compile_seconds",
    "engram_step_ms",
    "core_step_ms",
)


def test_no_final_save_run_records_cost_keys_in_metrics_jsonl_and_summary(run_env, capsys):
    metrics = train_lm.main(
        run_env["argv"]("--steps", "2", "--save-state-every", "0", "--no-final-save", "--max-seconds", "600")
    )
    out = capsys.readouterr().out
    assert not (run_env["out"] / "training_metrics.json").exists()  # nothing but the log survives this save mode
    end = _events(run_env["out"], "run_end")[0]
    for key in COST_KEYS:
        assert key in end, f"run_end in metrics.jsonl lacks {key}"
    # CPU documented behaviour: the VRAM peaks are 0.0 (CUDA reports real megabytes, DirectML None)
    assert end["peak_vram_allocated_mb"] == 0.0 and end["peak_vram_reserved_mb"] == 0.0
    assert end["cold_compile_seconds"] == 0.0  # no --compile
    assert end["peak_vram_allocated_mb"] == metrics["peak_vram_allocated_mb"]
    assert end["core_step_ms"] is not None and end["engram_step_ms"] is not None
    lines = [ln for ln in out.splitlines() if ln.startswith("Run summary: ")]
    assert len(lines) == 1
    summary = json.loads(lines[0][len("Run summary: "):])
    for key in COST_KEYS:
        assert key in summary, f"the summary line lacks {key}"
