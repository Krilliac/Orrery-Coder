"""Regression tests for Revision-2 P0 audit fixes:
1. Coordinator-owned global-token OCP FP8 -> BF16 decay transition, broadcast & checkpoint persistence.
2. Configurable DiLoCo v2 heartbeat timeout (30 s default vs 6 s) & CLI validation.
3. Playbook CLI flag accuracy against orrery.train_lm parser and INT4 wording.
"""
from __future__ import annotations

import re
import tempfile
from pathlib import Path

import pytest
import torch

from orrery import pp_transport
from orrery.lowprec_training import ocp_fp8_should_decay_tokens
from orrery.sparseloco import (
    DEFAULT_DILOCO_HEARTBEAT_TIMEOUT_S,
    AsymmetricDiLoCoCoordinator,
    AsymmetricDiLoCoWorker,
    diloco_heartbeat_params,
)
from orrery.train_lm import LRSchedule, _validate_run_args, build_arg_parser


def _tiny_model() -> torch.nn.Module:
    torch.manual_seed(0)
    return torch.nn.Sequential(
        torch.nn.Linear(32, 32, bias=False),
        torch.nn.ReLU(),
        torch.nn.Linear(32, 32, bias=False),
    )


def test_ocp_fp8_should_decay_tokens_boundaries():
    assert not ocp_fp8_should_decay_tokens(0, 1000, 0.0)
    assert not ocp_fp8_should_decay_tokens(849, 1000, 0.15)
    assert ocp_fp8_should_decay_tokens(850, 1000, 0.15)
    assert ocp_fp8_should_decay_tokens(1000, 1000, 0.15)
    assert not ocp_fp8_should_decay_tokens(500, 0, 0.15)
    assert ocp_fp8_should_decay_tokens(0, 1000, 1.0)


def test_diloco_heartbeat_params_default_and_bounds():
    iv, missed = diloco_heartbeat_params()
    assert iv * missed == pytest.approx(DEFAULT_DILOCO_HEARTBEAT_TIMEOUT_S)
    assert iv * missed == pytest.approx(30.0)
    assert missed >= 3 and iv > 0.0

    iv2, m2 = diloco_heartbeat_params(9.0)
    assert iv2 * m2 == pytest.approx(9.0)
    assert m2 == 3

    for bad in (0.0, -5.0, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            diloco_heartbeat_params(bad)


def test_diloco_coordinator_global_token_fp8_decay_broadcast_and_resume():
    m_coord = _tiny_model()
    m_work = _tiny_model()
    m_work.load_state_dict(m_coord.state_dict())

    sched = LRSchedule(total=1000, warmup=100, kind="wsd", decay_frac=0.15)
    coord = AsymmetricDiLoCoCoordinator(
        m_coord,
        schedule=sched,
        fp8_decay_to_bf16_frac=0.15,
        total_tokens=1000,
        min_remote_steps=1,
        min_remote_steps_frac=0.0,
    )
    assert coord.fp8_decay_active is False

    # Round 1: global_tokens = 600 < 850 -> still FP8
    with torch.no_grad():
        for p in m_coord.parameters():
            p.add_(0.01)
    rec1 = coord.step_round(m_coord, main_tokens=600, main_steps=5, remote_wait_s=0.0)
    assert rec1["global_tokens_seen"] == 600
    assert rec1["fp8_decay_active"] is False
    assert coord.fp8_decay_active is False

    # Round 2 with live worker over loopback: 600 + 200 (main) + 100 (remote) = 900 >= 850 -> latches BF16!
    key = pp_transport.PreSharedKey(b"\x42" * 32)
    host, port = coord.start_transport("127.0.0.1", 0, key, allowed_peer="127.0.0.1")
    try:
        assert coord._transport_cfg is not None
        assert coord._transport_cfg.heartbeat_interval * coord._transport_cfg.missed_heartbeats == pytest.approx(30.0)

        worker = AsymmetricDiLoCoWorker(host, port, "node1-xt", key, push_codec="dense_int4")
        assert worker.config.heartbeat_interval * worker.config.missed_heartbeats == pytest.approx(30.0)
        try:
            join_info = worker.connect_and_pull(m_work, timeout=10.0)
            assert join_info["fp8_decay_active"] is False
            assert worker.fp8_decay_active is False

            with torch.no_grad():
                for p in m_coord.parameters():
                    p.add_(0.01)
                for p in m_work.parameters():
                    p.add_(0.005)

            import threading

            w_out: dict = {}

            def _run_worker() -> None:
                w_out["rec"] = worker.push_and_pull(m_work, local_steps=2, local_tokens=100, timeout=10.0)

            th = threading.Thread(target=_run_worker)
            th.start()
            rec2 = coord.step_round(m_coord, main_tokens=200, main_steps=5, remote_wait_s=10.0)
            th.join(timeout=15.0)
            assert not th.is_alive()

            assert rec2["remote_participated"] is True
            assert rec2["global_tokens_seen"] == 900
            assert rec2["fp8_decay_active"] is True
            assert coord.fp8_decay_active is True
            assert w_out["rec"]["fp8_decay_active"] is True
            assert worker.fp8_decay_active is True

            # Verify late-joining / reconnecting worker receives fp8_decay_active=True in snapshot!
            worker2 = AsymmetricDiLoCoWorker(host, port, "node1-rejoin", key, push_codec="dense_int4")
            try:
                m_work2 = _tiny_model()
                rejoin = worker2.connect_and_pull(m_work2, timeout=10.0)
                assert rejoin["fp8_decay_active"] is True
                assert worker2.fp8_decay_active is True
            finally:
                worker2.close()

            # Verify state_dict / load_state_dict round-trip persistence on both coordinator and worker
            c_sd = coord.state_dict()
            assert c_sd["fp8_decay_active"] is True
            coord_restored = AsymmetricDiLoCoCoordinator(
                _tiny_model(), schedule=sched, fp8_decay_to_bf16_frac=0.15, total_tokens=1000
            )
            coord_restored.load_state_dict(c_sd)
            assert coord_restored.fp8_decay_active is True

            w_sd = worker.state_dict()
            assert w_sd["fp8_decay_active"] is True
            worker_restored = AsymmetricDiLoCoWorker(host, port, "node1-xt", key)
            worker_restored.load_state_dict(w_sd)
            assert worker_restored.fp8_decay_active is True
        finally:
            worker.close()
    finally:
        coord.stop_transport()


def test_cli_diloco_heartbeat_timeout_and_playbook_flags():
    parser = build_arg_parser()
    with tempfile.NamedTemporaryFile(mode="w", suffix=".psk", delete=False) as tf:
        tf.write("0" * 64 + "\n")
        psk_path = Path(tf.name)
    try:
        args = parser.parse_args([
            "--data-dir", str(psk_path.parent),
            "--diloco-role", "coordinator",
            "--diloco-secret-file", str(psk_path),
            "--diloco-allowed-peer", "10.77.0.2",
        ])
        assert args.diloco_heartbeat_timeout == pytest.approx(30.0)
        _validate_run_args(args)

        bad_args = parser.parse_args([
            "--data-dir", str(psk_path.parent),
            "--diloco-role", "coordinator",
            "--diloco-secret-file", str(psk_path),
            "--diloco-allowed-peer", "10.77.0.2",
            "--diloco-heartbeat-timeout", "0",
        ])
        with pytest.raises(ValueError, match="diloco-heartbeat-timeout"):
            _validate_run_args(bad_args)
    finally:
        psk_path.unlink(missing_ok=True)

    # Audit docs/SPEEDUP-AND-HF-PLAYBOOK.md against train_lm parser (no stale --diloco-v2-* / --out-dir / lossless dense_int4)
    repo_root = Path(__file__).resolve().parents[2]
    playbook = (repo_root / "docs" / "SPEEDUP-AND-HF-PLAYBOOK.md").read_text(encoding="utf-8")
    assert "lossless `dense_int4`" not in playbook
    assert "--diloco-v2-" not in playbook
    assert "--out-dir" not in playbook
    known_flags = set()
    for action in parser._actions:
        known_flags.update(action.option_strings)
    # Check every --flag inside §7.1..§7.3 recipes is recognized by train_lm.py
    sec7 = playbook.split("## 7. Repeatable Copy-Paste Recipes")[1].split("### 7.4")[0]
    for flag in re.findall(r"(?<![A-Za-z0-9-])(--[a-z][a-z0-9-]+)", sec7):
        if flag.endswith("-"):  # prose glob like --ocp-fp8-* / --fp8-*
            continue
        assert flag in known_flags, f"Playbook §7.1-7.3 cites unknown train_lm flag: {flag}"
