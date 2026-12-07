"""Lane O (single-GPU 1B fit): autocast cache off under checkpointing, bucket-capped batched NS, dynamo recompile
limit, selective checkpoint flag plumbing. CPU only."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from orrery import train_lm
from orrery.configuration_orrery import OrreryConfig
from orrery.modeling_orrery import OrreryForCausalLM
from orrery.muon import HybridMuonAdamW
from orrery.train_lm import (
    apply_selective_checkpoint,
    raise_dynamo_recompile_limit,
    resolve_ns_bucket_bytes,
    training_autocast,
)

CPU = torch.device("cpu")


def _tiny_cfg() -> OrreryConfig:
    return OrreryConfig(
        vocab_size=128, hidden_size=64, intermediate_size=128,
        num_prelude_layers=1, num_trunk_layers=2, num_coda_layers=1,
        num_recursions=1, max_recursions=2,
        num_attention_heads=4, num_key_value_heads=2,
        deltanet_heads=4, deltanet_head_dim=16, deltanet_chunk_size=8,
        prelude_layer_types=["deltanet"], trunk_layer_types=["deltanet", "gqa"], coda_layer_types=["gqa"],
        loop_lora_rank=8, use_engram=False, max_position_embeddings=128,
    )


# ---- 1. autocast cache -----------------------------------------------------------------------------------------

def test_cpu_bf16_autocast_same_values_with_cache_on_or_off():
    lin = torch.nn.Linear(8, 8)
    x = torch.randn(2, 8)
    with training_autocast(CPU, cache_enabled=True, cpu_bf16=True):
        a = lin(x)
    with training_autocast(CPU, cache_enabled=False, cpu_bf16=True):
        b = lin(x)
    assert a.dtype == b.dtype == torch.bfloat16
    assert torch.equal(a, b)


def test_cuda_branch_forwards_cache_flag(monkeypatch):
    calls = []
    monkeypatch.setattr(train_lm.torch, "autocast", lambda *a, **k: calls.append((a, k)) or None)
    training_autocast(torch.device("cuda"), cache_enabled=False)
    training_autocast(torch.device("cuda"))
    assert calls[0][1]["cache_enabled"] is False and calls[1][1]["cache_enabled"] is True
    assert calls[0][0] == ("cuda",) and calls[0][1]["dtype"] == torch.bfloat16


@pytest.mark.parametrize("checkpoint", [True, False])
def test_autocast_cache_off_loss_and_grads_match_under_checkpointing(checkpoint):
    torch.manual_seed(7)
    model = OrreryForCausalLM(_tiny_cfg())
    model.train()
    if checkpoint:
        model.activation_checkpointing_enable()
        assert model.model.gradient_checkpointing
    x = torch.randint(3, 120, (2, 16))

    def run(cache: bool):
        model.zero_grad(set_to_none=True)
        with training_autocast(CPU, cache_enabled=cache, cpu_bf16=True):
            loss = model(input_ids=x, labels=x).loss
        loss.backward()
        return loss.detach().clone(), {n: p.grad.detach().clone() for n, p in model.named_parameters() if p.grad is not None}

    l_on, g_on = run(True)
    l_off, g_off = run(False)
    assert torch.allclose(l_on, l_off, rtol=1e-6, atol=1e-6), (l_on, l_off)
    assert g_on.keys() == g_off.keys() and len(g_on) > 10
    worst = max((g_on[n] - g_off[n]).abs().max().item() for n in g_on)
    assert worst <= 1e-6, worst


# ---- 2. bucket-capped batched NS -------------------------------------------------------------------------------

def _muon_params(seed: int):
    g = torch.Generator().manual_seed(seed)
    shapes = [(24, 16)] * 5 + [(16, 24)] * 3 + [(12, 12)] * 2 + [(48, 16)]  # (48,16) is split 3x into (16,16)
    ps = []
    for shp in shapes:
        p = torch.nn.Parameter(torch.randn(*shp, generator=g))
        p.grad = torch.randn(*shp, generator=g)
        ps.append(p)
    return ps


def _opt(params, **kw):
    groups = [{"params": params, "use_muon": True, "lr": 1e-2, "weight_decay": 0.05, "split_dim0": 1}]
    return HybridMuonAdamW(groups, muon_lr=1e-2, **kw)


@pytest.mark.parametrize("extra", [{}, {"normuon": True, "cautious_wd": True}])
@pytest.mark.parametrize("cap", [1, 24 * 16 * 4, 24 * 16 * 4 * 2 + 1, 10**12])
def test_bucket_capped_ns_equals_uncapped_and_unbatched(cap, extra):
    results = {}
    for label, kw in (("uncapped", {}), ("capped", {"ns_bucket_bytes": cap}), ("unbatched", {"batched_ns": False})):
        ps = _muon_params(11)
        opt = _opt(ps, **extra, **kw)
        for _ in range(2):  # second step exercises momentum
            for p in ps:
                p.grad = torch.sin(p.detach() * 3.0)
            opt.step()
        results[label] = [p.detach().clone() for p in ps]
    for a, b in zip(results["uncapped"], results["capped"]):
        assert torch.allclose(a, b, rtol=0, atol=2e-4), (a - b).abs().max()  # same batched math in smaller calls
    for a, b in zip(results["unbatched"], results["capped"]):
        assert torch.allclose(a, b, rtol=1e-5, atol=1e-5)


def test_bucket_cap_actually_splits_the_ns_calls(monkeypatch):
    import orrery.muon as muon

    sizes = []
    real = muon.newton_schulz_5_batched

    def spy(stacked, **kw):
        sizes.append(stacked.shape[0])
        return real(stacked, **kw)

    monkeypatch.setattr(muon, "newton_schulz_5_batched", spy)
    ps = _muon_params(3)
    _opt(ps).step()
    uncapped = sorted(sizes)
    sizes.clear()
    ps = _muon_params(3)
    _opt(ps, ns_bucket_bytes=24 * 16 * 4 * 2).step()  # two (24,16) matrices per call
    assert max(sizes) <= 2 < max(uncapped) and len(sizes) > len(uncapped)


def test_bucket_bytes_validation_and_resolution():
    with pytest.raises(ValueError):
        _opt(_muon_params(1), ns_bucket_bytes=0)
    assert resolve_ns_bucket_bytes(None, 10**6) is None
    assert resolve_ns_bucket_bytes(None, 968_973_331) == 512 * 2**20
    assert resolve_ns_bucket_bytes(0, 10**9) is None
    assert resolve_ns_bucket_bytes(64, 10) == 64 * 2**20
    with pytest.raises(ValueError):
        resolve_ns_bucket_bytes(-1, 10)


def test_from_model_passes_bucket_bytes():
    m = OrreryForCausalLM(_tiny_cfg())
    assert HybridMuonAdamW.from_model(m, ns_bucket_bytes=4096).ns_bucket_bytes == 4096
    assert HybridMuonAdamW.from_model(m).ns_bucket_bytes is None


# ---- 3. dynamo recompile limit ---------------------------------------------------------------------------------

def test_default_limit_leaves_blocks_eager_and_raise_fixes_it():
    dyn = pytest.importorskip("torch._dynamo")
    import torch._dynamo.config as cfg

    class Block(torch.nn.Module):  # one shared forward code object and a Python-int slot_idx guard, like OrreryBlock
        def __init__(self):
            super().__init__()
            self.w = torch.nn.Parameter(torch.ones(2))

        def forward(self, x, slot_idx: int = 0):
            return x * self.w + slot_idx

    def compiled_count(limit: int | None) -> int:
        dyn.reset()
        old = cfg.recompile_limit, cfg.accumulated_recompile_limit
        try:
            cfg.recompile_limit = 8
            cfg.accumulated_recompile_limit = 256
            if limit is not None:
                raise_dynamo_recompile_limit(limit)
            graphs = []

            def backend(gm, example_inputs):
                graphs.append(1)
                return gm.forward

            blocks = [torch.compile(Block(), backend=backend, dynamic=False) for _ in range(20)]
            h = torch.ones(2)
            for i, b in enumerate(blocks):
                h = b(h, slot_idx=i)
            return len(graphs)
        finally:
            cfg.recompile_limit, cfg.accumulated_recompile_limit = old
            dyn.reset()

    assert compiled_count(None) == 8  # RED: blocks 9..20 silently fall back to eager
    assert compiled_count(20) == 20


def test_raise_limit_never_lowers():
    import torch._dynamo.config as cfg

    old = cfg.recompile_limit
    try:
        cfg.recompile_limit = 100
        assert raise_dynamo_recompile_limit(20) == 100 and cfg.recompile_limit == 100
        cfg.recompile_limit = 8
        assert raise_dynamo_recompile_limit(20) == 28 and cfg.recompile_limit == 28
    finally:
        cfg.recompile_limit = old


# ---- 4. selective checkpoint plumbing --------------------------------------------------------------------------

class _FakeInner:
    def __init__(self, n):
        self.prelude, self.trunk, self.coda = [0], list(range(n - 2)), [0]
        self.skip = None

    def set_checkpoint_skip_layers(self, idx):
        self.skip = set(idx)


class _FakeLM(torch.nn.Module):
    def __init__(self, n):
        super().__init__()
        self.model = _FakeInner(n)


def test_selective_checkpoint_every_k():
    m = _FakeLM(8)
    assert apply_selective_checkpoint(m, 4) == [3, 7] and m.model.skip == {3, 7}
    assert apply_selective_checkpoint(m, 1) == [] and m.model.skip == set()
    with pytest.raises(ValueError):
        apply_selective_checkpoint(m, 0)


def test_selective_checkpoint_refuses_without_model_support():
    m = OrreryForCausalLM(_tiny_cfg())
    if hasattr(m.model, "set_checkpoint_skip_layers"):
        pytest.skip("model support has landed")
    with pytest.raises(ValueError, match="set_checkpoint_skip_layers"):
        apply_selective_checkpoint(m, 2)


def test_cli_flags_parse():
    parser = train_lm.build_arg_parser()
    a = parser.parse_args(["--grad-checkpoint", "--grad-checkpoint-every", "4", "--ns-bucket-mib", "256"])
    assert a.grad_checkpoint_every == 4 and a.ns_bucket_mib == 256
