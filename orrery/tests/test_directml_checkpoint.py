"""Synthetic CPU regressions for portable DirectML checkpoints and RNG encoding."""
from __future__ import annotations

import random
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

import orrery.checkpointing as checkpointing  # noqa: E402
from orrery.tests.tokenizer_fixture import tiny_tokenizer_dir  # noqa: E402


def _draws():
    return random.random(), np.random.uniform(size=8), np.random.normal(size=7), torch.rand(8)


def _assert_draws_equal(actual, expected):
    assert actual[0] == expected[0]
    np.testing.assert_array_equal(actual[1], expected[1])
    np.testing.assert_array_equal(actual[2], expected[2])
    assert torch.equal(actual[3], expected[3])


@pytest.mark.parametrize("legacy_numpy_array", [False, True])
def test_rng_restore_preserves_subsequent_draws_and_gaussian_cache(tmp_path, monkeypatch, legacy_numpy_array):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    original = checkpointing.capture_rng_state()
    try:
        random.seed(912)
        np.random.seed(312)
        torch.manual_seed(512)
        np.random.normal()  # Leave a cached Gaussian in NumPy's MT19937 state.
        captured = checkpointing.capture_rng_state()
        assert isinstance(captured["numpy"][1], list)
        assert all(type(value) is int for value in captured["numpy"][1])
        assert captured["numpy"][3] == 1
        expected = _draws()
        if legacy_numpy_array:
            algorithm, keys, position, has_gauss, cached = captured["numpy"]
            captured["numpy"] = (algorithm, np.asarray(keys, dtype=np.uint32), position, has_gauss, cached)
            path = tmp_path / "legacy-rng.pt"
            torch.save(captured, path)
            original_globals = set(torch.serialization.get_safe_globals())
            captured = checkpointing.load_state_file(path)
            # Torch stores this registry in a set; iteration order is not API.
            assert set(torch.serialization.get_safe_globals()) == original_globals
        else:
            path = tmp_path / "rng.pt"
            torch.save(captured, path)
            captured = torch.load(path, map_location="cpu", weights_only=True)
        checkpointing.restore_rng_state(captured)
        _assert_draws_equal(_draws(), expected)
    finally:
        checkpointing.restore_rng_state(original)


def test_restricted_reader_rejects_unlisted_metadata(tmp_path):
    path = tmp_path / "metadata.pt"
    torch.save({"extra": Path("example")}, path)
    with pytest.raises(checkpointing.UntrustedStatePickleError):
        checkpointing.load_state_file(path)


@pytest.mark.skipif(not hasattr(torch.serialization, "safe_globals"), reason="modern scoped Torch allowlist API")
@pytest.mark.parametrize("entry_kind", ["array_type", "legacy_reconstruct_alias"])
@pytest.mark.parametrize("refused", [False, True])
def test_restricted_reader_preserves_caller_registered_numpy_globals(tmp_path, entry_kind, refused):
    entries = checkpointing._numpy_safe_globals()
    entry = np.ndarray if entry_kind == "array_type" else next(value for value in entries if isinstance(value, tuple))
    baseline = set(torch.serialization.get_safe_globals())
    # Own only registrations absent from the caller's original policy. The
    # outer scope represents a caller that also needs NumPy state support.
    additions = [entry] if entry not in baseline else []
    path = tmp_path / "caller-state.pt"
    payload = {"extra": Path("example")} if refused else {"numpy": np.random.get_state()}
    torch.save(payload, path)
    try:
        with torch.serialization.safe_globals(additions):
            expected = set(torch.serialization.get_safe_globals())
            assert entry in expected
            if refused:
                with pytest.raises(checkpointing.UntrustedStatePickleError):
                    checkpointing.load_state_file(path)
            else:
                loaded = checkpointing.load_state_file(path)
                np.testing.assert_array_equal(loaded["numpy"][1], payload["numpy"][1])
            assert set(torch.serialization.get_safe_globals()) == expected
    finally:
        # A failing regression must not leave a caller-owned registration
        # revoked and affect other tests. Restore only the original membership.
        missing = baseline - set(torch.serialization.get_safe_globals())
        if missing:
            torch.serialization.add_safe_globals(list(missing))
    assert set(torch.serialization.get_safe_globals()) == baseline


class _CpuBackedDirectMLTensor(torch.Tensor):
    """Exercise the portable-storage conversion without allocating a GPU tensor."""

    @property
    def device(self):
        return torch.device("privateuseone", 1)

    def cpu(self):
        return self.as_subclass(torch.Tensor)


@pytest.mark.parametrize("mmap", [False, True])
def test_full_state_with_portable_optimizer_loads_through_restricted_zip(tmp_path, monkeypatch, mmap):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    original = checkpointing.capture_rng_state()
    try:
        torch.manual_seed(31)
        model = torch.nn.Linear(3, 2)
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.003, foreach=False)
        model(torch.ones(2, 3)).square().mean().backward()
        optimizer.step()
        reference = {name: value.detach().clone() for name, value in model.state_dict().items()}
        parameter = next(iter(model.parameters()))
        moment = optimizer.state[parameter]["exp_avg"]
        optimizer.state[parameter]["exp_avg"] = moment.as_subclass(_CpuBackedDirectMLTensor)
        tagged = optimizer.state[parameter]["exp_avg"]
        monkeypatch.setattr(model, "parameters", lambda: iter([SimpleNamespace(device=tagged.device)]))
        manifest = tmp_path / "manifest.json"
        manifest.write_text("{}", encoding="utf-8")
        path = tmp_path / "training.pt"
        loader = SimpleNamespace(state_dict=lambda: {"position": 17})
        checkpointing.save_training_state(
            path, model, optimizer, step=3, tokens_seen=48, loader=loader,
            tokenizer_dir=tiny_tokenizer_dir(), manifest_path=manifest, extra={"history": [{"step": 3}]},
        )
        expected_draws = _draws()
        assert optimizer.state[parameter]["exp_avg"] is tagged
        payload = checkpointing.load_state_file(path, mmap=mmap)
        saved_moment = next(iter(payload["optimizer_state_dict"]["state"].values()))["exp_avg"]
        assert type(saved_moment) is torch.Tensor
        assert saved_moment.device.type == "cpu"
        torch.testing.assert_close(saved_moment, moment)

        restored = torch.nn.Linear(3, 2)
        restored_optimizer = torch.optim.AdamW(restored.parameters(), lr=0.5, foreach=False)
        restored_loader = SimpleNamespace(load_state_dict=lambda state: setattr(restored_loader, "position", state["position"]))
        info = checkpointing.load_training_state(
            path, restored, restored_optimizer, loader=restored_loader,
            tokenizer_dir=tiny_tokenizer_dir(), manifest_path=manifest,
        )
        assert info["step"] == 3 and info["tokens_seen"] == 48
        assert restored_loader.position == 17
        assert restored_optimizer.param_groups[0]["lr"] == 0.003
        for name, value in restored.state_dict().items():
            assert torch.equal(value, reference[name])
        assert all(value.device.type == "cpu" for state in restored_optimizer.state.values() for value in state.values() if isinstance(value, torch.Tensor))
        _assert_draws_equal(_draws(), expected_draws)
    finally:
        checkpointing.restore_rng_state(original)
