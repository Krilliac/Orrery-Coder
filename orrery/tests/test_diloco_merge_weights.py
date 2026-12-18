"""CPU-only tests for the DiLoCo coordinator merge-weight mode (convex vs fednova) and the min-remote-steps gate."""
from __future__ import annotations

import secrets
from pathlib import Path
from typing import Any

import pytest
import torch

from orrery import sparseloco as sl, train_lm
from orrery.tests.test_asymmetric_diloco import _MICRO_PRESET, _make_mini_env, _tiny_train_argv, _TinyTiedModel


def _coord(model: torch.nn.Module, **kw: Any) -> sl.AsymmetricDiLoCoCoordinator:
    base: dict[str, Any] = dict(outer_lr=1.0, outer_momentum=0.5, momentum_dtype="fp32", pull_codec="fp32_exact")
    base.update(kw)
    return sl.AsymmetricDiLoCoCoordinator(model, **base)


def _displace(model: torch.nn.Module, coord: sl.AsymmetricDiLoCoCoordinator, d0: float) -> None:
    with torch.no_grad():
        for k, p in sl.canonical_state_dict(model).items():
            if k in coord.weights and p.is_floating_point():
                p.copy_(coord.weights[k] - d0)


def _remote(coord: sl.AsymmetricDiLoCoCoordinator, d1: float) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    return ({k: torch.full_like(v, d1) for k, v in coord.weights.items()}, {"codec": "fp32_exact", "wire_bytes": 1})


def _round(coord, model, main_tok, main_steps, r_tok, r_steps, d1=0.06):
    return coord.step_round(
        model, main_tokens=main_tok, main_steps=main_steps, remote_push=_remote(coord, d1),
        remote_tokens=r_tok, remote_steps=r_steps, remote_worker_id="n1",
    )


def test_default_is_convex_and_weights_sum_to_one_and_equal_token_shares():
    model = _TinyTiedModel(seed=1)
    coord = _coord(model)
    assert coord.merge_weights == "convex"
    _displace(model, coord, 0.02)
    rec = _round(coord, model, 2500, 25, 1200, 12)
    assert rec["merge_weights"] == "convex"
    assert rec["weight_main"] + rec["weight_remote"] == pytest.approx(1.0, abs=1e-5)
    assert rec["weight_main"] == pytest.approx(2500 / 3700, abs=1e-5)
    assert rec["weight_remote"] == pytest.approx(1200 / 3700, abs=1e-5)


@pytest.mark.parametrize(("r_steps", "expected"), [(12, 25 / 37), (1, 25 / 26)])
def test_fednova_reproduces_old_weights(r_steps: int, expected: float):
    model = _TinyTiedModel(seed=2)
    # min_remote_steps=1 / frac=0 so the 1-step round is not gated and the legacy formula is observable.
    coord = _coord(model, merge_weights="fednova", min_remote_steps=1, min_remote_steps_frac=0.0, delta_norm_gate=0)
    _displace(model, coord, 0.02)
    rec = _round(coord, model, 2500, 25, 100 * r_steps, r_steps)
    assert rec["merge_weights"] == "fednova"
    assert rec["weight_main"] == pytest.approx(expected, abs=1e-5)
    assert rec["weight_remote"] == pytest.approx(expected, abs=1e-5)


def test_gate_skips_one_step_remote_and_matches_solo_round_state():
    m_a, m_b = _TinyTiedModel(seed=3), _TinyTiedModel(seed=3)
    for codec in ("fp32_exact", "int4_g64"):
        ca = _coord(m_a, pull_codec=codec)
        cb = _coord(m_b, pull_codec=codec)
        _displace(m_a, ca, 0.02)
        _displace(m_b, cb, 0.02)
        rec_skip = _round(ca, m_a, 2500, 25, 100, 1)
        rec_solo = cb.step_round(m_b, main_tokens=2500, main_steps=25)
        assert rec_skip["remote_participated"] is False
        assert rec_skip["remote_skipped_reason"] == "too_few_steps"
        assert rec_skip["remote_skipped_steps"] == 1 and rec_skip["remote_skipped_tokens"] == 100
        assert rec_skip["remote_min_steps_required"] == 7  # max(4, ceil(0.25 * 25))
        assert "remote_skipped_reason" not in rec_solo
        assert rec_skip["weight_main"] == rec_solo["weight_main"] == 1.0
        assert rec_skip["weight_remote"] == rec_solo["weight_remote"] == 0.0
        assert rec_skip["global_tokens_seen"] == rec_solo["global_tokens_seen"] == 2500
        assert ca.r_ema == cb.r_ema == 0.0
        assert ca.t_n1_ema == cb.t_n1_ema
        assert ca.remote_sync_rounds == cb.remote_sync_rounds == 0
        assert ca.worker_stats == {}
        for k in ca.weights:
            assert torch.equal(ca.weights[k], cb.weights[k])
            assert torch.equal(ca.momentum[k], cb.momentum[k])
        assert set(ca.outer_ef) == set(cb.outer_ef)
        for k in ca.outer_ef:
            assert torch.equal(ca.outer_ef[k], cb.outer_ef[k])
        # The direct-call pull bundle is still produced so a remote can re-sync (solo has none: no remote supplied).
        assert "_pull_bundle" in rec_skip and "_pull_bundle" not in rec_solo
        m_a, m_b = _TinyTiedModel(seed=3), _TinyTiedModel(seed=3)


def test_gate_threshold_boundary_is_merged_at_or_above():
    # main_steps=40 -> required = max(4, ceil(0.25*40)=10) = 10.
    for r_steps, merged in ((9, False), (10, True), (11, True)):
        model = _TinyTiedModel(seed=4)
        coord = _coord(model, delta_norm_gate=0)
        _displace(model, coord, 0.02)
        rec = _round(coord, model, 4000, 40, 100 * r_steps, r_steps)
        assert rec["remote_participated"] is merged
        assert ("remote_skipped_reason" in rec) is (not merged)
        if merged:
            assert rec["weight_remote"] > 0.0 and coord.remote_sync_rounds == 1 and coord.r_ema > 0.0
    # Absolute floor dominates for tiny main_steps: required = max(4, ceil(0.25*4)=1) = 4.
    model = _TinyTiedModel(seed=4)
    coord = _coord(model)
    _displace(model, coord, 0.02)
    assert _round(coord, model, 400, 4, 300, 3)["remote_participated"] is False
    assert _round(coord, model, 400, 4, 400, 4)["remote_participated"] is True


def test_constructor_validation():
    model = _TinyTiedModel(seed=5)
    with pytest.raises(ValueError):
        _coord(model, merge_weights="bogus")
    with pytest.raises(ValueError):
        _coord(model, min_remote_steps=0)
    with pytest.raises(ValueError):
        _coord(model, min_remote_steps_frac=1.5)
    with pytest.raises(ValueError):
        _coord(model, min_remote_steps_frac=-0.1)


def test_cli_defaults_and_parse():
    parser = train_lm.build_arg_parser()
    a = parser.parse_args([])
    assert (a.diloco_merge_weights, a.diloco_min_remote_steps, a.diloco_min_remote_steps_frac) == ("convex", 4, 0.25)
    b = parser.parse_args(
        ["--diloco-merge-weights", "fednova", "--diloco-min-remote-steps", "7", "--diloco-min-remote-steps-frac", "0.5"]
    )
    assert (b.diloco_merge_weights, b.diloco_min_remote_steps, b.diloco_min_remote_steps_frac) == ("fednova", 7, 0.5)
    with pytest.raises(SystemExit):
        parser.parse_args(["--diloco-merge-weights", "nope"])


class _Captured(Exception):
    pass


def _coord_argv(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *extra: str) -> list[str]:
    monkeypatch.setitem(train_lm.PRESETS, "tiny", dict(_MICRO_PRESET))
    data, tok = _make_mini_env(tmp_path, "mw", n_tokens=4096)
    key_file = tmp_path / "pp.key"
    key_file.write_bytes(secrets.token_bytes(32))
    return _tiny_train_argv(
        data, tok, tmp_path / "out",
        "--total-tokens", "256", "--schedule", "wsd", "--warmup", "1", "--decay-frac", "0.25",
        "--world-size", "2", "--worker-rank", "0", "--worker-weights", "1.0,0.5",
        "--diloco-role", "coordinator", "--diloco-host", "127.0.0.1", "--diloco-port", "0",
        "--diloco-allowed-peer", "127.0.0.1", "--diloco-secret-file", str(key_file),
        "--sync-every", "2", *extra,
    )


@pytest.mark.parametrize(
    ("extra", "expected"),
    [
        ((), ("convex", 4, 0.25)),
        (
            ("--diloco-merge-weights", "fednova", "--diloco-min-remote-steps", "9", "--diloco-min-remote-steps-frac", "0.5"),
            ("fednova", 9, 0.5),
        ),
    ],
)
def test_cli_flags_reach_coordinator_constructor(tmp_path, monkeypatch, extra, expected):
    seen: dict[str, Any] = {}

    def _fake(*args: Any, **kwargs: Any) -> None:
        seen.update(kwargs)
        raise _Captured

    monkeypatch.setattr(train_lm, "AsymmetricDiLoCoCoordinator", _fake)
    with pytest.raises(_Captured):
        train_lm.main(_coord_argv(tmp_path, monkeypatch, *extra))
    assert (seen["merge_weights"], seen["min_remote_steps"], seen["min_remote_steps_frac"]) == expected


@pytest.mark.parametrize(
    "bad",
    [("--diloco-min-remote-steps", "0"), ("--diloco-min-remote-steps-frac", "1.5"), ("--diloco-min-remote-steps-frac", "-0.1")],
)
def test_cli_rejects_invalid_gate_values(tmp_path, monkeypatch, bad):
    with pytest.raises((SystemExit, ValueError)):
        train_lm.main(_coord_argv(tmp_path, monkeypatch, *bad))


def test_gated_live_remote_still_receives_pull_and_stays_in_sync():
    import threading

    from orrery import pp_transport

    key = pp_transport.PreSharedKey(secrets.token_bytes(32))
    cfg = pp_transport.ChannelConfig(
        run_id="test-gate-pull", n_streams=2, recv_timeout=10.0, send_timeout=10.0,
        progress_timeout=10.0, heartbeat_interval=0.5, missed_heartbeats=3,
    )
    main_model = _TinyTiedModel(seed=60)
    node_model = _TinyTiedModel(seed=61)
    coord = sl.AsymmetricDiLoCoCoordinator(main_model, pull_codec="int4_g64", async_pull_tx=False)
    host, port = coord.start_transport("127.0.0.1", 0, key, allowed_peer="127.0.0.1", config=cfg)
    worker = sl.AsymmetricDiLoCoWorker(host, port, "n1-gate", key, config=cfg)
    try:
        worker.connect_and_pull(node_model, timeout=10.0)
        assert coord.notify_sync_soon() is True
        with torch.no_grad():
            for p in main_model.parameters():
                p.sub_(0.01)
            for p in node_model.parameters():
                p.sub_(0.003)
        res: dict[str, Any] = {}
        t = threading.Thread(
            target=lambda: res.setdefault("r", worker.push_and_pull(node_model, local_steps=1, local_tokens=100, timeout=10.0))
        )
        t.start()
        rec = coord.step_round(main_model, main_tokens=500, main_steps=20, remote_wait_s=10.0)
        t.join(timeout=10.0)
        assert not t.is_alive() and "r" in res
        assert rec["remote_participated"] is False and rec["remote_skipped_reason"] == "too_few_steps"
        assert rec["weight_main"] == 1.0 and rec["weight_remote"] == 0.0
        assert rec["pull_wire_bytes"] > 0  # the pull was still built and sent
        assert res["r"]["pulled_version"] == coord.version == 1
        # Worker was reset onto the coordinator's weights: its own 1-step progress is discarded, replica stays in sync.
        for k, ref in coord.weights.items():
            assert torch.allclose(worker.anchor[k], ref, atol=1e-6)
        assert coord.worker_stats == {} and coord.remote_sync_rounds == 0 and coord.r_ema == 0.0
        assert coord.global_tokens_seen == 500
    finally:
        worker.close()
        coord.stop_transport()



@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires a CUDA or ROCm device"))])
def test_round_nonfinite_precheck_preserves_model_and_coordinator(device, monkeypatch):
    model = _TinyTiedModel(seed=919).to(device)
    coord = _coord(model)
    actual = sl.canonical_state_dict(model)
    keys = [k for k, ref in coord.weights.items() if ref.is_floating_point()]
    assert len(keys) >= 2
    first, second = keys[:2]
    with torch.no_grad():
        actual[first].fill_(float("nan"))
        actual[second].fill_(float("inf"))
    snapshot = {k: x.clone() for k, x in actual.items()}
    weights = {k: x.clone() for k, x in coord.weights.items()}
    momentum = {k: x.clone() for k, x in coord.momentum.items()}

    def fail_if_touched():
        pytest.fail("transport was touched before local finiteness validation")

    monkeypatch.setattr(coord, "_join_pull_tx", fail_if_touched)
    with pytest.raises(ValueError) as error:
        coord.step_round(model, main_tokens=25, main_steps=1)
    assert repr(first) in str(error.value)
    assert coord.version == coord.sync_rounds == coord.global_tokens_seen == 0
    assert not coord.history
    for k in snapshot:
        torch.testing.assert_close(actual[k], snapshot[k], rtol=0, atol=0, equal_nan=True)
    for k in weights:
        assert torch.equal(coord.weights[k], weights[k])
    for k in momentum:
        assert torch.equal(coord.momentum[k], momentum[k])


def test_round_timing_separates_host_wait_and_local_apply():
    model = _TinyTiedModel(seed=920)
    coord = _coord(model)
    _displace(model, coord, 0.02)
    rec = coord.step_round(model, main_tokens=25, main_steps=1)
    timers = rec["apply_breakdown_ms"]
    assert timers.keys() == {
        "local_validate", "prior_pull_wait", "peer_receive", "round_prepare", "main_readback_host",
        "outer_math_and_codec", "main_writeback_host", "aliases", "finalize",
    }
    assert timers["peer_receive"] == 0.0  # Solo round never reads a worker socket.
    assert all(ms >= 0 for ms in timers.values())
    assert abs(sum(timers.values()) - rec["apply_ms"]) <= 0.05
    assert rec["global_tokens_seen"] == 25



@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a CUDA or ROCm device")
def test_cuda_validation_reads_one_scalar_for_the_whole_device(monkeypatch):
    tensors = {str(i): torch.ones(32, device="cuda") for i in range(16)}
    reads = []
    original = torch.Tensor.__bool__

    def record_bool(tensor):
        if tensor.device.type == "cuda":
            reads.append(tensor.numel())
        return original(tensor)

    with monkeypatch.context() as m:
        m.setattr(torch.Tensor, "__bool__", record_bool)
        sl._validate_main_finiteness(tensors, tensors)
    assert reads == [1]
