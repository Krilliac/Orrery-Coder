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
    assert resolve_ns_bucket_bytes(None, 968_973_331) == 128 * 2**20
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

    old = cfg.recompile_limit, cfg.accumulated_recompile_limit
    try:
        cfg.recompile_limit = 100
        assert raise_dynamo_recompile_limit(20) == 100 and cfg.recompile_limit == 100
        cfg.recompile_limit = 8
        assert raise_dynamo_recompile_limit(20) == 28 and cfg.recompile_limit == 28
        assert cfg.accumulated_recompile_limit >= 8 * 28
    finally:
        cfg.recompile_limit, cfg.accumulated_recompile_limit = old


def test_block_call_count_uses_max_recursions():
    cfg = _tiny_cfg()  # 1 prelude + 2 trunk + 1 coda, num_recursions 1, max_recursions 2
    m = OrreryForCausalLM(cfg)
    assert train_lm._block_call_count(m) == 1 + 2 * 2 + 1


def test_compile_blocks_raises_limit_with_block_call_count(monkeypatch):
    """The trainer's _compile_blocks (also used by the ladder) raises the limit, so ladder blocks mode with more than
    8 layers no longer leaves blocks 9+ eager."""
    seen = []
    monkeypatch.setattr(train_lm, "raise_dynamo_recompile_limit", lambda n: seen.append(n) or n + 8)
    monkeypatch.setattr(torch, "compile", lambda mod, **kw: mod)
    m = OrreryForCausalLM(_tiny_cfg())
    assert train_lm._compile_blocks(m) == 4
    assert seen == [1 + 2 * 2 + 1]
    ladder = (ROOT / "orrery-zero" / "ladder" / "run_ladder.py").read_text(encoding="utf-8")
    assert "from orrery.train_lm import _compile_blocks" in ladder and "_compile_blocks(model)" in ladder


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


def _args(*extra):
    return train_lm.build_arg_parser().parse_args(list(extra))


@pytest.mark.parametrize("bad", ["0", "-3"])
def test_grad_checkpoint_every_below_one_is_an_error(bad):
    with pytest.raises(ValueError, match="--grad-checkpoint-every must be >= 1"):
        train_lm._validate_run_args(_args("--grad-checkpoint", "--grad-checkpoint-every", bad))
    with pytest.raises(ValueError, match="--grad-checkpoint-every must be >= 1"):
        train_lm._validate_run_args(_args("--grad-checkpoint-every", bad))


def test_grad_checkpoint_every_without_checkpointing_names_the_problem():
    with pytest.raises(ValueError, match=r"--grad-checkpoint-every 3.*needs --grad-checkpoint"):
        train_lm._validate_run_args(_args("--grad-checkpoint-every", "3"))
    train_lm._validate_run_args(_args("--grad-checkpoint-every", "1"))
    train_lm._validate_run_args(_args("--grad-checkpoint", "--grad-checkpoint-every", "3"))


def test_ns_bucket_mib_negative_is_an_error():
    with pytest.raises(ValueError, match="--ns-bucket-mib must be >= 0"):
        train_lm._validate_run_args(_args("--ns-bucket-mib", "-1"))


def test_cli_flags_parse():
    parser = train_lm.build_arg_parser()
    a = parser.parse_args(["--grad-checkpoint", "--grad-checkpoint-every", "4", "--ns-bucket-mib", "256"])
    assert a.grad_checkpoint_every == 4 and a.ns_bucket_mib == 256


# ---- 5. wiring through train_lm.main (CPU, tiny preset) ---------------------------------------------------------

from orrery.tests.test_audit_train import _events  # noqa: E402
from orrery.tests.test_training_fixes import _load_state, run_env  # noqa: E402,F401  (run_env is a fixture)


@pytest.fixture()
def spies(monkeypatch):
    rec = {"autocast": [], "from_model": [], "raise": []}
    real_ac = train_lm.training_autocast

    def ac(device, **kw):
        rec["autocast"].append(kw.get("cache_enabled", True))
        return real_ac(device, **kw)

    monkeypatch.setattr(train_lm, "training_autocast", ac)
    real_fm = HybridMuonAdamW.from_model.__func__

    def fm(cls, model, **kw):
        rec["from_model"].append(kw.get("ns_bucket_bytes", "MISSING"))
        return real_fm(cls, model, **kw)

    monkeypatch.setattr(HybridMuonAdamW, "from_model", classmethod(fm))
    monkeypatch.setattr(train_lm, "raise_dynamo_recompile_limit", lambda n: rec["raise"].append(n) or n + 8)
    return rec


def test_main_checkpointing_turns_autocast_cache_off_and_records_it(run_env, spies, capsys):
    argv = run_env["argv"]("--optimizer", "muon", "--steps", "2", "--save-state-every", "0", "--grad-checkpoint")
    metrics = train_lm.main(argv)
    assert False in spies["autocast"], "the training step must call training_autocast(cache_enabled=False)"
    assert metrics["autocast_cache_enabled"] is False and metrics["grad_checkpoint_every"] == 1
    end = _events(run_env["out"], "run_end")[0]
    assert end["autocast_cache_enabled"] is False and end["grad_checkpoint_every"] == 1
    assert "Run summary" in capsys.readouterr().out


def test_main_without_checkpointing_keeps_autocast_cache(run_env, spies, capsys):
    metrics = train_lm.main(run_env["argv"]("--optimizer", "muon", "--steps", "2", "--save-state-every", "0"))
    assert spies["autocast"] and all(spies["autocast"])
    assert metrics["autocast_cache_enabled"] is True and metrics["grad_checkpoint_every"] is None
    assert '"autocast_cache_enabled": true' in capsys.readouterr().out.split("Run summary:")[1]


def test_main_passes_resolved_ns_bucket_bytes(run_env, spies, monkeypatch):
    out = run_env["argv"]
    m = train_lm.main(out("--optimizer", "muon", "--steps", "1", "--save-state-every", "0"))
    assert spies["from_model"] == [None] and m["ns_bucket_bytes"] is None  # tiny model: auto = uncapped
    monkeypatch.setattr(train_lm, "AUTO_NS_BUCKET_MIN_PARAMS", 0)  # auto engages from any size
    m = train_lm.main(out("--optimizer", "muon", "--steps", "1", "--save-state-every", "0", "--new-run"))
    assert spies["from_model"][-1] == 128 * 2**20 and m["ns_bucket_bytes"] == 128 * 2**20
    end = _events(run_env["out"], "run_end")[-1]
    assert end["ns_bucket_bytes"] == 128 * 2**20
    m = train_lm.main(out("--optimizer", "muon", "--ns-bucket-mib", "1", "--steps", "1", "--save-state-every", "0", "--new-run"))
    assert spies["from_model"][-1] == 2**20 and m["ns_bucket_bytes"] == 2**20
    m = train_lm.main(out("--optimizer", "muon", "--ns-bucket-mib", "0", "--steps", "1", "--save-state-every", "0", "--new-run"))
    assert spies["from_model"][-1] is None and m["ns_bucket_bytes"] is None


@pytest.mark.parametrize("mode", ["blocks", "model"])
def test_main_raises_dynamo_limit_in_compile_mode(run_env, spies, monkeypatch, mode):
    monkeypatch.setattr(train_lm, "_compile_requested", lambda a, d: bool(a.compile))
    monkeypatch.setattr(torch, "compile", lambda mod, **kw: mod)  # no real compile on CPU
    train_lm.main(run_env["argv"]("--steps", "1", "--save-state-every", "0", "--compile", "--compile-mode", mode))
    assert spies["raise"] == [2]  # tiny preset: 0 prelude + 2 trunk x 1 recursion + 0 coda


def test_main_does_not_touch_dynamo_limit_without_compile(run_env, spies):
    train_lm.main(run_env["argv"]("--steps", "1", "--save-state-every", "0"))
    assert spies["raise"] == []


def test_resume_keeps_saved_cap_unless_explicit_and_legacy_state_resumes_uncapped(run_env, spies, monkeypatch):
    argv = run_env["argv"]
    state = run_env["out"] / "training_state.pt"
    train_lm.main(argv("--optimizer", "muon", "--ns-bucket-mib", "1", "--steps", "2", "--save-state-every", "1"))
    assert _load_state(state)["extra"]["ns_bucket_bytes"] == 2**20
    monkeypatch.setattr(train_lm, "AUTO_NS_BUCKET_MIN_PARAMS", 0)  # a fresh run would now auto-cap at 128 MiB
    resume = argv("--optimizer", "muon", "--steps", "2", "--save-state-every", "0", "--resume-state", str(state))
    m = train_lm.main(resume)
    assert spies["from_model"][-1] == 128 * 2**20 and m["ns_bucket_bytes"] == 2**20  # the state's own cap wins
    m = train_lm.main(resume + ["--ns-bucket-mib", "2"])
    assert m["ns_bucket_bytes"] == 2 * 2**20  # explicit flag wins

    real_load = train_lm.load_training_state

    def legacy(*a, validate_extra=None, **kw):  # a state written before ns_bucket_bytes was recorded
        return real_load(*a, validate_extra=lambda e: validate_extra({k: v for k, v in e.items() if k != "ns_bucket_bytes"}), **kw)

    monkeypatch.setattr(train_lm, "load_training_state", legacy)
    m = train_lm.main(resume)
    assert m["ns_bucket_bytes"] is None
