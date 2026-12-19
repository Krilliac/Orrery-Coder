"""CPU regression coverage for borrowed coordinator checkpoint serialization."""
from __future__ import annotations

import io
import threading
from typing import Any

import pytest
import torch

from orrery import sparseloco as sl


def _model() -> torch.nn.Module:
    model = torch.nn.Linear(16, 16, bias=False, device="cpu")
    with torch.no_grad():
        model.weight.copy_(torch.arange(256, dtype=torch.float32).reshape(16, 16) / 1024)
    return model


def _coordinator(model: torch.nn.Module) -> sl.AsymmetricDiLoCoCoordinator:
    return sl.AsymmetricDiLoCoCoordinator(
        model, outer_lr=0.7, outer_momentum=0.65, momentum_dtype="bf16",
        ef_dtype="bf16", pull_codec="int4_g64", small_threshold=1,
        min_remote_steps=1, min_remote_steps_frac=0.0, async_pull_tx=False,
    )


def _displace(model: torch.nn.Module) -> None:
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.add_(torch.arange(parameter.numel()).reshape_as(parameter).float().sin() * 0.01)


def _round(coord: sl.AsymmetricDiLoCoCoordinator, model: torch.nn.Module) -> None:
    _displace(model)
    delta = {
        key: torch.arange(value.numel()).reshape_as(value).float().cos() * 0.003
        for key, value in coord.weights.items()
    }
    coord.step_round(
        model, main_tokens=64, main_steps=2,
        remote_push=(delta, {"codec": "fp32_exact"}),
        remote_tokens=32, remote_steps=1, remote_worker_id="cpu-worker",
    )


def _assert_equal(actual: Any, expected: Any) -> None:
    if isinstance(expected, torch.Tensor):
        assert isinstance(actual, torch.Tensor)
        assert actual.dtype == expected.dtype
        assert actual.device == expected.device
        assert torch.equal(actual, expected)
    elif isinstance(expected, dict):
        assert actual.keys() == expected.keys()
        for key in expected:
            _assert_equal(actual[key], expected[key])
    elif isinstance(expected, (list, tuple)):
        assert len(actual) == len(expected)
        for left, right in zip(actual, expected):
            _assert_equal(left, right)
    else:
        assert actual == expected


_WALL_CLOCK_ROW_KEYS = frozenset({"apply_ms", "apply_breakdown_ms", "remote_delta_norm_s"})


def _without_round_timing(state: dict[str, Any]) -> dict[str, Any]:
    # Wall-clock measurements, not resumable training state.
    return {
        **state,
        "history": [{key: value for key, value in row.items() if key not in _WALL_CLOCK_ROW_KEYS}
                    for row in state["history"]],
    }


@pytest.mark.parametrize("include_round_anchor", [False, True])
@pytest.mark.parametrize("populated", [False, True])
def test_checkpoint_borrows_cpu_storage_with_public_schema_and_independent_public_copies(
    include_round_anchor: bool, populated: bool,
) -> None:
    model = _model()
    coord = _coordinator(model)
    if populated:
        _round(coord, model)
        assert coord.outer_ef
        assert any(torch.count_nonzero(value) for value in coord.outer_ef.values())
    else:
        assert coord.outer_ef == {}
    if include_round_anchor:
        _displace(model)
    public = coord.state_dict(include_round_anchor=include_round_anchor)
    groups = {"momentum": coord.momentum, "outer_ef": coord.outer_ef}
    if include_round_anchor:
        groups["round_anchor"] = coord.weights
    with coord.checkpoint_state(include_round_anchor=include_round_anchor) as borrowed:
        _assert_equal(borrowed, public)
        assert "weights" not in borrowed
        assert ("round_anchor" in borrowed) is include_round_anchor
        for name, live in groups.items():
            for key, value in live.items():
                assert borrowed[name][key].device.type == "cpu"
                assert borrowed[name][key].data_ptr() == value.data_ptr()
                assert public[name][key].data_ptr() != value.data_ptr()
                original = value.clone()
                public[name][key].add_(1)
                assert torch.equal(value, original)
                assert torch.equal(borrowed[name][key], original)


@pytest.mark.parametrize("mid_round", [False, True])
def test_checkpoint_torch_save_load_resumes_exactly_through_next_round(mid_round: bool) -> None:
    model = _model()
    coord = _coordinator(model)
    _round(coord, model)
    assert coord.outer_ef
    if mid_round:
        _displace(model)
        assert not torch.equal(model.weight, coord.weights["weight"])
    expected = coord.state_dict(include_round_anchor=mid_round)
    stream = io.BytesIO()
    with coord.checkpoint_state(include_round_anchor=mid_round) as state:
        torch.save({"model": model.state_dict(), "coordinator": state}, stream)
    stream.seek(0)
    saved = torch.load(stream, map_location="cpu", weights_only=True)
    _assert_equal(saved["coordinator"], expected)
    restored_model = _model()
    restored_model.load_state_dict(saved["model"])
    restored = _coordinator(restored_model)
    restored.load_state_dict(saved["coordinator"], model=restored_model)
    _assert_equal(restored.state_dict(include_round_anchor=True), coord.state_dict(include_round_anchor=True))
    _round(coord, model)
    _round(restored, restored_model)
    _assert_equal(restored_model.state_dict(), model.state_dict())
    _assert_equal(
        _without_round_timing(restored.state_dict(include_round_anchor=True)),
        _without_round_timing(coord.state_dict(include_round_anchor=True)),
    )


def _start_writer(operation):
    done = threading.Event()
    errors: list[BaseException] = []

    def run() -> None:
        try:
            operation()
        except BaseException as exc:
            errors.append(exc)
        finally:
            done.set()

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    return thread, done, errors


@pytest.mark.parametrize("writer", ["step_round", "load_state_dict", "sync_weights_from_model", "reset_global_position"])
def test_checkpoint_blocks_state_writers_but_keeps_transport_lock_available(writer: str) -> None:
    model = _model()
    coord = _coordinator(model)
    _round(coord, model)
    state = coord.state_dict(include_round_anchor=True)
    state["momentum"]["weight"].fill_(0.25)
    _displace(model)
    operations = {
        "step_round": lambda: coord.step_round(model, main_tokens=16, main_steps=1),
        "load_state_dict": lambda: coord.load_state_dict(state, model=model),
        "sync_weights_from_model": lambda: coord.sync_weights_from_model(model),
        "reset_global_position": lambda: coord.reset_global_position(123),
    }
    # Observe an actual unsuccessful acquisition, not a thread that recently started.
    original_gate = coord._checkpoint_writer_gate
    contended = threading.Event()

    class ObservedGate:
        def __enter__(self):
            if not original_gate.acquire(blocking=False):
                contended.set()
                original_gate.acquire()
            return self

        def __exit__(self, *exc_info):
            original_gate.release()

    coord._checkpoint_writer_gate = ObservedGate()
    thread = None
    try:
        with coord.checkpoint_state(include_round_anchor=True) as borrowed:
            before = {group: {key: value.clone() for key, value in borrowed[group].items()}
                      for group in ("momentum", "outer_ef", "round_anchor")}
            acquired = coord.lock.acquire(timeout=1)
            assert acquired, "checkpoint held the transport lock during serialization"
            coord.lock.release()
            thread, done, errors = _start_writer(operations[writer])
            assert contended.wait(3), f"{writer} did not contend for the checkpoint writer gate"
            assert not done.is_set(), f"{writer} mutated state during checkpoint serialization"
            # The queued writer must also leave the transport lock available.
            acquired = coord.lock.acquire(timeout=1)
            assert acquired, "blocked state writer monopolized the transport lock"
            coord.lock.release()
            for group in before:
                _assert_equal(borrowed[group], before[group])
    finally:
        if thread is not None:
            thread.join(timeout=3)
    assert thread is not None and not thread.is_alive(), "writer did not finish after checkpoint release"
    assert done.is_set() and not errors, errors
    if writer == "step_round":
        assert coord.version == state["version"] + 1
    elif writer == "load_state_dict":
        assert torch.equal(coord.momentum["weight"], state["momentum"]["weight"])
    elif writer == "sync_weights_from_model":
        assert torch.equal(coord.weights["weight"], model.weight)
    else:
        assert coord.global_tokens_seen == 123


def test_failed_torch_save_releases_checkpoint_gate_for_writer() -> None:
    class FailingBuffer(io.BytesIO):
        def write(self, data):
            raise OSError("injected checkpoint write failure")

    model = _model()
    coord = _coordinator(model)
    with pytest.raises(OSError, match="injected checkpoint write failure"):
        with coord.checkpoint_state(include_round_anchor=True) as state:
            torch.save(state, FailingBuffer())
    thread, done, errors = _start_writer(lambda: coord.reset_global_position(321))
    thread.join(timeout=3)
    assert not thread.is_alive(), "failed serialization leaked the checkpoint gate"
    assert done.is_set() and not errors, errors
    assert coord.global_tokens_seen == 321
    # A fresh save must also succeed after the failure.
    with coord.checkpoint_state() as state:
        torch.save(state, io.BytesIO())