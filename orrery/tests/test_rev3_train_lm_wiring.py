"""Integration tests for Revision-3 train_lm.py CLI wiring (T1 weight-scale cache + T5 INT8 Muon state)."""
from __future__ import annotations

import math

import pytest

from orrery import train_lm
from orrery.tests.test_training_fixes import run_env  # noqa: F401


def _parse_and_validate(argv: list[str]):
    parser = train_lm.build_arg_parser()
    args = parser.parse_args(argv)
    train_lm._validate_run_args(args)
    return args


def test_t1_fp8_weight_scale_cache_cli_validation(tmp_path) -> None:
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    base = ["--preset", "tiny", "--data-dir", str(data_dir), "--out", str(tmp_path / "out")]

    # Fail closed if --ocp-fp8-cache-weight-scales passed without --ocp-fp8-linear
    with pytest.raises(ValueError, match="--ocp-fp8-cache-weight-scales requires --ocp-fp8-linear"):
        _parse_and_validate(base + ["--ocp-fp8-cache-weight-scales"])

    # Valid when paired with --ocp-fp8-linear
    args = _parse_and_validate(
        base + ["--ocp-fp8-linear", "--ocp-fp8-recipe", "tensorwise", "--ocp-fp8-cache-weight-scales"]
    )
    assert args.ocp_fp8_cache_weight_scales is True
    assert train_lm.lowprec_opts_from_args(args)["ocp_fp8_recipe"] == "tensorwise"


def test_t5_int8_muon_state_cli_validation(tmp_path) -> None:
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    base = ["--preset", "tiny", "--data-dir", str(data_dir), "--out", str(tmp_path / "out")]

    # Valid with --optimizer muon
    args = _parse_and_validate(
        base + ["--optimizer", "muon", "--optim-state-dtype", "int8", "--muon-int8-block-size", "1024"]
    )
    assert train_lm.optim_opts_from_args(args)["optim_state_dtype"] == "int8"
    assert args.muon_int8_block_size == 1024

    # Invalid block size fails closed
    with pytest.raises(ValueError, match="--muon-int8-block-size must be >= 1"):
        _parse_and_validate(
            base + ["--optimizer", "muon", "--optim-state-dtype", "int8", "--muon-int8-block-size", "0"]
        )

    # Non-muon optimizer rejects --optim-state-dtype int8 and --muon-int8-block-size
    with pytest.raises(ValueError, match="--optim-state-dtype"):
        _parse_and_validate(base + ["--optimizer", "adamw", "--optim-state-dtype", "int8"])
    with pytest.raises(ValueError, match="--muon-int8-block-size"):
        _parse_and_validate(base + ["--optimizer", "adamw", "--muon-int8-block-size", "1024"])


def test_train_lm_main_cpu_smoke_with_t1_fp8_cache_and_t5_int8_muon(run_env, monkeypatch) -> None:
    import orrery.lowprec_training as lp

    monkeypatch.setattr(lp, "DEFAULT_OCP_FP8_MIN_DIM", 16)
    metrics = train_lm.main(
        run_env["argv"](
            "--optimizer", "muon",
            "--optim-state-dtype", "int8",
            "--muon-int8-block-size", "1024",
            "--ocp-fp8-linear",
            "--ocp-fp8-recipe", "tensorwise",
            "--ocp-fp8-cache-weight-scales",
            "--grad-accum", "2",
            "--steps", "2",
            "--eval-every", "1",
            "--save-state-every", "0",
        )
    )
    assert metrics["steps_completed"] == 2
    assert math.isfinite(metrics["final_val"]["val_loss"])
