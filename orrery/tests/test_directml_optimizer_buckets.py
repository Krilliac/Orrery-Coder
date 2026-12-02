"""Packed DirectML optimizer math checked on CPU without invoking a GPU."""

import copy

import pytest
import torch

from orrery.muon import _DirectMLAdamW
import orrery.muon as muon


@pytest.mark.parametrize("amsgrad", [False, True])
@pytest.mark.parametrize("maximize", [False, True])
def test_packed_adamw_matches_native_with_unused_parameters_and_resume(amsgrad, maximize):
    generator = torch.Generator().manual_seed(101)
    reference = [torch.nn.Parameter(torch.randn(4, 3 + index, generator=generator).t()) for index in range(9)]
    actual = [torch.nn.Parameter(param.detach().clone()) for param in reference]

    def groups(params):
        return [
            {"params": params[:6], "lr": 0.003, "weight_decay": 0.05},
            {"params": params[6:], "lr": 0.001, "weight_decay": 0.0},
        ]

    kwargs = dict(amsgrad=amsgrad, maximize=maximize, betas=(0.8, 0.95), foreach=False, fused=False)
    native = torch.optim.AdamW(groups(reference), **kwargs)
    packed = _DirectMLAdamW(groups(actual), **kwargs)
    for step in range(10):
        for index, (ref, result) in enumerate(zip(reference, actual)):
            unused = (step == 3 and index % 3 == 0) or (index == 5 and step < 2)
            grad = None if unused else torch.randn(ref.shape, generator=generator)
            ref.grad = grad
            result.grad = None if grad is None else grad.clone()
        if step == 5:
            # Native checkpoint moment shapes and per-parameter steps remain usable.
            state = copy.deepcopy(native.state_dict())
            packed = _DirectMLAdamW(groups(actual), **kwargs)
            packed.load_state_dict(state)
            for optimizer in (native, packed):
                optimizer.param_groups[0]["lr"] = 0.0007
        previous_moments = {
            param: {key: value for key, value in state.items() if key != "step"}
            for param, state in packed.state.items()
        }
        native.step()
        packed.step()
        for ref, result in zip(reference, actual):
            torch.testing.assert_close(result, ref, atol=3e-7, rtol=2e-6)
            assert packed.state[result].keys() == native.state[ref].keys()
            for key, expected in native.state[ref].items():
                torch.testing.assert_close(packed.state[result][key], expected, atol=3e-7, rtol=2e-6)
            for key, previous in previous_moments.get(result, {}).items():
                assert packed.state[result][key] is previous


def test_packed_adamw_limits_temporary_buffers_and_leaves_large_weights_scalar(monkeypatch):
    monkeypatch.setattr(muon, "_DIRECTML_PACKED_MAX_ELEMENTS", 64)
    params = [torch.nn.Parameter(torch.ones(size)) for size in [8, 8, 8, 8, 80, 8, 8, 8, 8]]
    optimizer = _DirectMLAdamW(params, foreach=False, fused=False)
    for param in params:
        param.grad = torch.ones_like(param)
    original_cat = torch.cat
    packed_sizes = []

    def bounded_cat(tensors, *args, **kwargs):
        count = sum(tensor.numel() for tensor in tensors)
        packed_sizes.append(count)
        assert count <= 64
        return original_cat(tensors, *args, **kwargs)

    monkeypatch.setattr(torch, "cat", bounded_cat)
    optimizer.step()
    assert packed_sizes == [32] * 8
    assert optimizer.state[params[4]]["exp_avg"].numel() == 80
