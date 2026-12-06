"""--optim-state-dtype: fp32 default is bit-identical to the pre-flag optimizer; bf16 state, rounding, round trips."""
from __future__ import annotations

import copy
import importlib.util
import io
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

import orrery.muon as muon_mod
from orrery import train_lm
from orrery.modeling_orrery import OrreryForCausalLM
from orrery.muon import HybridMuonAdamW, store_state_
from orrery.tests.test_optimizer_parity import _tiny_cfg
from orrery.tests.test_training_fixes import _load_state, run_env  # noqa: F401  (run_env is a fixture)

_BASELINE = Path(__file__).with_name("_muon_baseline_5fcbcc2.py")


def _load_baseline():
    spec = importlib.util.spec_from_file_location("_muon_baseline_5fcbcc2", _BASELINE)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _train(optimizer_cls, steps: int, seed: int = 11, engram: bool = True, cycle: int = 0, **kwargs):
    torch.manual_seed(seed)
    model = OrreryForCausalLM(_tiny_cfg(use_engram=engram))
    opt = optimizer_cls.from_model(model, adam_lr=2e-3, muon_lr=8e-3, weight_decay=0.05, **kwargs)
    losses = []
    for step in range(steps):
        torch.manual_seed(900 + (step % cycle if cycle else step))
        x = torch.randint(3, 120, (2, 16))
        opt.zero_grad(set_to_none=True)
        loss = model(input_ids=x, labels=x).loss
        loss.backward()
        opt.step()
        losses.append(float(loss.detach()))
    return model, opt, losses


def _state_tensors(opt):
    out = []
    for group in opt.param_groups:
        for p in group["params"]:
            for key, value in sorted(opt.state.get(p, {}).items()):
                out.append((key, value))
    return out


@pytest.mark.parametrize("batched_ns", [False, True])
@pytest.mark.parametrize("extra", [{}, {"normuon": True}, {"normuon": True, "cautious_wd": True}])
def test_fp32_default_is_bit_identical_to_the_frozen_baseline(batched_ns, extra):
    """The shipped default (no --optim-state-dtype) must reproduce commit 5fcbcc2's optimizer exactly: every
    parameter and every state tensor compared with torch.equal after several steps (losses included)."""
    baseline = _load_baseline()
    m_old, o_old, l_old = _train(baseline.HybridMuonAdamW, 5, batched_ns=batched_ns, **extra)
    m_new, o_new, l_new = _train(HybridMuonAdamW, 5, batched_ns=batched_ns, **extra)
    assert l_old == l_new
    for (name, p_old), (_, p_new) in zip(m_old.named_parameters(), m_new.named_parameters()):
        assert torch.equal(p_old, p_new), f"{name} differs from the baseline"
    s_old, s_new = _state_tensors(o_old), _state_tensors(o_new)
    assert [k for k, _ in s_old] == [k for k, _ in s_new] and len(s_old) > 10
    for (key, a), (_, b) in zip(s_old, s_new):
        if isinstance(a, torch.Tensor):
            assert a.dtype == b.dtype and torch.equal(a, b), f"state {key} differs from the baseline"
        else:
            assert a == b
    assert "sr_generator_states" not in o_new.state_dict()  # fp32: the checkpoint layout is unchanged


def test_bf16_state_dtypes_and_footprint():
    _, o32, _ = _train(HybridMuonAdamW, 2, normuon=True)
    _, o16, _ = _train(HybridMuonAdamW, 2, normuon=True, optim_state_dtype="bf16")
    seen = set()
    for group in o16.param_groups:
        for p in group["params"]:
            st = o16.state.get(p, {})
            for key in ("momentum_buffer", "normuon_v", "exp_avg", "exp_avg_sq"):
                if key in st:
                    want = torch.float32 if group.get("sparse_engram") else torch.bfloat16
                    assert st[key].dtype == want, (key, st[key].dtype)
                    seen.add((key, want))
    assert {("momentum_buffer", torch.bfloat16), ("normuon_v", torch.bfloat16),
            ("exp_avg", torch.bfloat16), ("exp_avg_sq", torch.bfloat16)} <= seen
    assert o16.optimizer_state_bytes() < o32.optimizer_state_bytes()
    with pytest.raises(ValueError, match="state dtype"):
        HybridMuonAdamW.from_model(OrreryForCausalLM(_tiny_cfg()), optim_state_dtype="fp16")


def test_stochastic_rounding_is_unbiased_and_lands_on_neighbours():
    gen = torch.Generator().manual_seed(1)
    x = torch.full((200_000,), 1.0 + 2.0 ** -9)  # a quarter of the way from 1.0 to the next bf16 value (1 + 2^-7)
    dst = torch.empty_like(x, dtype=torch.bfloat16)
    store_state_(dst, x, gen)
    values = set(dst.float().unique().tolist())
    assert values == {1.0, 1.0 + 2.0 ** -7}
    assert abs(dst.float().mean().item() - x[0].item()) < 5e-5  # round-to-nearest would give exactly 1.0
    exact = torch.tensor([1.0, -2.5, 2.0 ** -100, 0.0, float("inf"), -float("inf")])
    out = torch.empty(6, dtype=torch.bfloat16)
    store_state_(out, exact, gen)
    assert torch.equal(out.float(), exact)  # bf16-representable values and infinities are never perturbed
    nan = torch.full((4,), float("nan"))
    out_nan = torch.empty(4, dtype=torch.bfloat16)
    store_state_(out_nan, nan, gen)
    assert torch.isnan(out_nan).all()
    assert torch.equal(x, torch.full_like(x, 1.0 + 2.0 ** -9))  # the source is not modified


def test_bf16_state_state_dict_round_trip_resumes_bit_for_bit():
    """Save at step 3, reload into a fresh bf16 optimizer, step on: identical to the uninterrupted run (the
    stochastic-rounding streams travel with the state)."""
    model_a, opt_a, _ = _train(HybridMuonAdamW, 3, optim_state_dtype="bf16", normuon=True)
    buf = io.BytesIO()
    torch.save({"model": model_a.state_dict(), "opt": opt_a.state_dict()}, buf)
    buf.seek(0)
    ckpt = torch.load(buf, weights_only=True)
    model_b = OrreryForCausalLM(_tiny_cfg())
    model_b.load_state_dict(ckpt["model"])
    opt_b = HybridMuonAdamW.from_model(model_b, adam_lr=2e-3, muon_lr=8e-3, weight_decay=0.05,
                                       optim_state_dtype="bf16", normuon=True)
    opt_b.load_state_dict(ckpt["opt"])
    for (ka, a), (kb, b) in zip(_state_tensors(opt_a), _state_tensors(opt_b)):
        if isinstance(a, torch.Tensor):
            assert a.dtype == b.dtype and torch.equal(a, b), ka
    for step in range(3, 5):
        torch.manual_seed(900 + step)
        x = torch.randint(3, 120, (2, 16))
        for model, opt in ((model_a, opt_a), (model_b, opt_b)):
            opt.zero_grad(set_to_none=True)
            model(input_ids=x, labels=x).loss.backward()
            opt.step()
    for (name, pa), (_, pb) in zip(model_a.named_parameters(), model_b.named_parameters()):
        assert torch.equal(pa, pb), name


@pytest.mark.parametrize("src, dst", [("fp32", "bf16"), ("bf16", "fp32")])
def test_state_dict_converts_between_dtypes_and_keeps_training(src, dst):
    model_a, opt_a, _ = _train(HybridMuonAdamW, 3, optim_state_dtype=src, normuon=True)
    sd = copy.deepcopy(opt_a.state_dict())
    model_b = OrreryForCausalLM(_tiny_cfg())
    model_b.load_state_dict(model_a.state_dict())
    opt_b = HybridMuonAdamW.from_model(model_b, adam_lr=2e-3, muon_lr=8e-3, weight_decay=0.05,
                                       optim_state_dtype=dst, normuon=True)
    opt_b.load_state_dict(sd)
    want = torch.bfloat16 if dst == "bf16" else torch.float32
    checked = 0
    for group, group_a in zip(opt_b.param_groups, opt_a.param_groups):
        for p, p_a in zip(group["params"], group_a["params"]):
            for key in ("momentum_buffer", "normuon_v", "exp_avg", "exp_avg_sq"):
                if key in opt_b.state.get(p, {}):
                    if not group.get("sparse_engram"):
                        assert opt_b.state[p][key].dtype == want, (key, opt_b.state[p][key].dtype)
                        checked += 1
                    ref = opt_a.state[p_a][key].float()
                    got = opt_b.state[p][key].float()
                    # fp32 -> bf16 rounds to nearest (relative 2^-8); bf16 -> fp32 is exact
                    tol = 0.0 if dst == "fp32" or group.get("sparse_engram") else 2.0 ** -8
                    assert ((ref - got).abs() <= tol * ref.abs() + 1e-30).all(), key
    assert checked >= 8
    torch.manual_seed(5)
    x = torch.randint(3, 120, (2, 16))
    opt_b.zero_grad(set_to_none=True)
    loss = model_b(input_ids=x, labels=x).loss
    loss.backward()
    opt_b.step()
    assert torch.isfinite(loss)
    assert all(torch.isfinite(p).all() for p in model_b.parameters())


def test_bf16_tracks_fp32_on_the_tiny_model():
    _, _, l32 = _train(HybridMuonAdamW, 40, engram=False, cycle=2, normuon=True)
    _, _, l16 = _train(HybridMuonAdamW, 40, engram=False, cycle=2, normuon=True, optim_state_dtype="bf16")
    assert l32[-1] < l32[0] and l16[-1] < l16[0]
    assert abs(l16[-1] - l32[-1]) < 0.05 * l32[0]


def test_cli_flag_default_refusal_and_resume_dtype_mismatch_by_name(run_env):
    parser = train_lm.build_arg_parser()
    assert parser.parse_args([]).optim_state_dtype == "fp32"
    args = parser.parse_args(["--optim-state-dtype", "bf16"])
    assert train_lm.optim_opts_from_args(args)["optim_state_dtype"] == "bf16"
    train_lm._validate_run_args(args)
    bad = parser.parse_args(["--optimizer", "adamw", "--optim-state-dtype", "bf16"])
    with pytest.raises(Exception, match="--optim-state-dtype"):
        train_lm._validate_run_args(bad)
    with pytest.raises(SystemExit):
        parser.parse_args(["--optim-state-dtype", "fp16"])

    base = ("--total-tokens", "320", "--steps", "2", "--save-state-every", "0", "--optimizer", "muon")
    train_lm.main(run_env["argv"](*base))
    state = run_env["out"] / "training_state.pt"
    fp32_copy = run_env["out"] / "fp32_state.pt"
    fp32_copy.write_bytes(state.read_bytes())
    # fp32 checkpoint resumed under bf16: refused by name ...
    from orrery import checkpointing
    with pytest.raises(checkpointing.ResumeMismatchError, match="optim_opts.optim_state_dtype"):
        train_lm.main(run_env["argv"](*base, "--optim-state-dtype", "bf16", "--resume-state", str(fp32_copy)))
    # ... and, when the mismatch is explicitly allowed, converted and trained on.
    res = train_lm.main(run_env["argv"](
        "--total-tokens", "480", "--steps", "3", "--save-state-every", "0", "--optimizer", "muon",
        "--optim-state-dtype", "bf16", "--allow-resume-mismatch", "--resume-state", str(fp32_copy)))
    assert res["resumed_from_step"] == 2
    bf16_payload = _load_state(state)
    assert bf16_payload["extra"]["run_config"]["optim_opts"]["optim_state_dtype"] == "bf16"
    dtypes = {v.dtype for st in bf16_payload["optimizer_state_dict"]["state"].values()
              for k, v in st.items() if k == "momentum_buffer"}
    assert dtypes == {torch.bfloat16}
    # the reverse: bf16 checkpoint resumed as fp32
    bf16_copy = run_env["out"] / "bf16_state.pt"
    bf16_copy.write_bytes(state.read_bytes())
    with pytest.raises(checkpointing.ResumeMismatchError, match="optim_opts.optim_state_dtype"):
        train_lm.main(run_env["argv"](
            "--total-tokens", "640", "--steps", "4", "--save-state-every", "0", "--optimizer", "muon",
            "--resume-state", str(bf16_copy)))
    res = train_lm.main(run_env["argv"](
        "--total-tokens", "640", "--steps", "4", "--save-state-every", "0", "--optimizer", "muon",
        "--allow-resume-mismatch", "--resume-state", str(bf16_copy)))
    assert res["resumed_from_step"] == 3
    final = _load_state(state)
    assert {v.dtype for st in final["optimizer_state_dict"]["state"].values()
            for k, v in st.items() if k == "momentum_buffer"} == {torch.float32}
