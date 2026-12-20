"""Tests for the training-path precision switches and their defaults.

Covers (all CPU-runnable except where a skip reason says otherwise):
  - SR-BF16 Muon weight-update Triton kernel under TRITON_INTERPRET=1 (skipped when triton is not importable)
  - fused linear cross-entropy precision (--flce-fp32-accum): dispatch, fp32 parity and the default's tolerance
  - turbo4 Newton-Schulz path selection (--muon-ns-turbo4-legacy)
  - SR seed salt (--sr-seed-salt): salt 0 is the original stream, resume of an existing checkpoint still loads
  - defaults: parsing the CLI with no new flags selects exactly the pre-existing code paths
"""
from __future__ import annotations

import copy
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

import orrery.modeling_orrery as mo
import orrery.muon as M
from orrery import train_lm
from orrery.tests.test_training_fixes import _load_state, run_env  # noqa: F401  (run_env is a fixture)
from orrery.train_lm import _validate_run_args, build_arg_parser

REPO_ROOT = Path(__file__).resolve().parents[2]
_HAS_TRITON = importlib.util.find_spec("triton") is not None
_HAS_FLA = importlib.util.find_spec("fla") is not None
_HAS_CUDA = torch.cuda.is_available() and getattr(torch.version, "hip", None) is None


@pytest.fixture(autouse=True)
def _restore_precision_switches():
    ns, flce = M._NS_TURBO4_LEGACY, mo._FLCE_FP32_ACCUM
    cache = dict(mo._FLCE_CACHE)
    yield
    M._NS_TURBO4_LEGACY, mo._FLCE_FP32_ACCUM = ns, flce
    mo._FLCE_CACHE.clear()
    mo._FLCE_CACHE.update(cache)


# --------------------------------------------------------------------------------------------------------------
# (a) SR-BF16 kernel under the Triton interpreter
# --------------------------------------------------------------------------------------------------------------
@pytest.mark.skipif(not _HAS_TRITON, reason="triton is not importable here, so the TRITON_INTERPRET=1 kernel run is skipped")
def test_sr_bf16_kernel_under_triton_interpreter() -> None:
    # Hide every GPU from the worker. ROCm aborts on "-1" in either variable (agent.cpp: "Sequence '-1' ... not
    # recognized") but treats an empty value as no devices; Windows drops empty values, so CUDA keeps "-1".
    hide = "" if getattr(torch.version, "hip", None) else "-1"
    env = dict(os.environ, TRITON_INTERPRET="1", CUDA_VISIBLE_DEVICES=hide, HIP_VISIBLE_DEVICES=hide)
    worker = Path(__file__).with_name("_sr_interp_worker.py")
    proc = subprocess.run(
        [sys.executable, "-I", str(worker), str(REPO_ROOT)],
        env=env, capture_output=True, text=True, timeout=900,
    )
    assert proc.returncode == 0, proc.stderr[-2000:]
    r = json.loads(proc.stdout.strip().splitlines()[-1])
    assert r["unique_seeds"] == r["reps"]
    assert abs(r["mean_bias_ulp"]) < 3e-3, r
    assert abs(r["ref_mean_bias_ulp"]) < 3e-3, r
    assert abs(r["mean_bias_ulp"] - r["ref_mean_bias_ulp"]) < 5e-3, r
    assert r["output_dtype_bf16"] and r["changed_from_input"] and r["outputs_vary_across_seeds"] and r["within_1_ulp"]
    assert r["inf_nan_passthrough"] == [True, True, True, True]
    assert r["noop_preserves"]


def test_muon_triton_kernels_live_in_a_module_without_future_annotations() -> None:
    """TRITON_INTERPRET=1 does not recognise string ``tl.constexpr`` annotations, which the future import makes."""
    src = (REPO_ROOT / "orrery" / "_muon_triton.py").read_text(encoding="utf-8")
    assert not any(line.startswith("from __future__") for line in src.splitlines())
    assert src.count("_tl.constexpr") >= 8
    if _HAS_TRITON:
        assert M._triton_sr_muon_update_kernel is not None


# --------------------------------------------------------------------------------------------------------------
# (b) fused linear cross-entropy
# --------------------------------------------------------------------------------------------------------------
class _FakeFLCE:
    """Stands in for fla's FusedLinearCrossEntropyLoss: records construction kwargs and input dtypes and computes
    the loss in the dtype it is handed (like the real kernel, whose matmul runs in the input dtype)."""

    instances: list["_FakeFLCE"] = []

    def __init__(self, **kw) -> None:
        self.kw = kw
        self.seen: list[tuple[torch.dtype, torch.dtype]] = []
        _FakeFLCE.instances.append(self)

    def __call__(self, h, y, w):
        self.seen.append((h.dtype, w.dtype))
        return F.cross_entropy((h @ w.T).float(), y, ignore_index=-100)


def _flce_inputs(n=128, hdim=64, vocab=512, dtype=torch.float32):
    g = torch.Generator().manual_seed(3)
    h = (torch.randn(n, hdim, generator=g) * 1.5).to(dtype)
    w = (torch.randn(vocab, hdim, generator=g) * 0.2).to(dtype)
    y = torch.randint(0, vocab, (n,), generator=g)
    return h, w, y


def _run_flce(monkeypatch, *, fp32_accum: bool, autocast: bool, n=128):
    monkeypatch.setattr(mo, "_FLA_FLCE", _FakeFLCE)
    monkeypatch.setattr(mo, "_fused_ce_device", lambda t: True)
    monkeypatch.setattr(mo, "_FLCE_CACHE", {})
    monkeypatch.setattr(torch, "is_autocast_enabled", lambda *a, **k: autocast)
    monkeypatch.setattr(torch, "get_autocast_dtype", lambda *a, **k: torch.bfloat16)
    mo.set_flce_fp32_accum(fp32_accum)
    _FakeFLCE.instances = []
    h, w, y = _flce_inputs(n=n)
    h.requires_grad_(True)
    w.requires_grad_(True)
    loss = mo._chunked_lm_loss(h, w, y)
    loss.backward()
    assert len(_FakeFLCE.instances) == 1
    return _FakeFLCE.instances[0], loss.detach(), h.grad, w.grad, (h, w, y)


def test_flce_default_dispatch_is_the_bf16_path_under_bf16_autocast(monkeypatch) -> None:
    fn, *_ = _run_flce(monkeypatch, fp32_accum=False, autocast=True)
    assert fn.kw == {
        "ignore_index": -100, "logit_softcapping": None, "num_chunks": 2, "accumulate_grad_in_fp32": False,
    }
    assert fn.seen == [(torch.bfloat16, torch.bfloat16)]


def test_flce_default_without_autocast_is_unchanged(monkeypatch) -> None:
    fn, *_ = _run_flce(monkeypatch, fp32_accum=False, autocast=False)
    assert fn.kw == {"ignore_index": -100, "logit_softcapping": None, "num_chunks": 2}
    assert fn.seen == [(torch.float32, torch.float32)]


def test_flce_fp32_accum_flag_restores_the_pre_bf16_construction(monkeypatch) -> None:
    for n in (128, 8192):  # the pre-change path always used 8 chunks, whatever the row count
        fn, *_ = _run_flce(monkeypatch, fp32_accum=True, autocast=True, n=n)
        assert fn.kw == {"ignore_index": -100, "logit_softcapping": None, "num_chunks": 8}
        assert fn.seen == [(torch.float32, torch.float32)]


def test_flce_fp32_accum_matches_plain_fp32_reference(monkeypatch) -> None:
    _, loss, dh, dw, (h, w, y) = _run_flce(monkeypatch, fp32_accum=True, autocast=True)
    h_ref = h.detach().clone().requires_grad_(True)
    w_ref = w.detach().clone().requires_grad_(True)
    ref = F.cross_entropy(h_ref @ w_ref.T, y)
    ref.backward()
    torch.testing.assert_close(loss, ref.detach(), rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(dh, h_ref.grad, rtol=1e-5, atol=1e-7)
    torch.testing.assert_close(dw, w_ref.grad, rtol=1e-5, atol=1e-7)


def test_flce_default_bf16_precision_choice_tolerance(monkeypatch) -> None:
    """Pure-torch emulation of the default's precision choice (bf16 h and W): the loss stays within ~1% and the
    gradients keep cosine > 0.99 to the fp32 reference. This documents the tolerance, it does not bound the real
    kernel (whose weight-grad accumulates in bf16 across chunks too; see test_flce_real_fla_* on a CUDA box)."""
    _, loss, dh, dw, (h, w, y) = _run_flce(monkeypatch, fp32_accum=False, autocast=True)
    h_ref = h.detach().clone().requires_grad_(True)
    w_ref = w.detach().clone().requires_grad_(True)
    ref = F.cross_entropy(h_ref @ w_ref.T, y)
    ref.backward()
    assert abs(loss.item() - ref.item()) / ref.item() < 1e-2
    for got, want in ((dh.float(), h_ref.grad), (dw.float(), w_ref.grad)):
        assert F.cosine_similarity(got.flatten(), want.flatten(), dim=0).item() > 0.99


@pytest.mark.skipif(not (_HAS_CUDA and _HAS_FLA), reason="needs a CUDA device and the flash-linear-attention (fla) package")
def test_flce_real_fla_flag_parity_with_fp32_reference() -> None:
    dev = torch.device("cuda")
    h, w, y = (t.to(dev) for t in _flce_inputs(n=512, hdim=256, vocab=4096))
    mo.set_flce_fp32_accum(True)
    mo._FLCE_CACHE.clear()
    h.requires_grad_(True)
    w.requires_grad_(True)
    loss = mo._chunked_lm_loss(h, w, y)
    loss.backward()
    hr, wr = h.detach().clone().requires_grad_(True), w.detach().clone().requires_grad_(True)
    ref = F.cross_entropy(hr @ wr.T, y)
    ref.backward()
    torch.testing.assert_close(loss.detach(), ref.detach(), rtol=1e-3, atol=1e-3)
    assert F.cosine_similarity(w.grad.flatten(), wr.grad.flatten(), dim=0).item() > 0.999


# --------------------------------------------------------------------------------------------------------------
# (c) Newton-Schulz path selection
# --------------------------------------------------------------------------------------------------------------
def test_turbo4_bf16_xspace_decision_table() -> None:
    M.set_ns_turbo4_legacy(False)
    assert M._turbo4_bf16_xspace(False, "cuda") is True  # current default on CUDA
    assert M._turbo4_bf16_xspace(True, "cuda") is False
    assert M._turbo4_bf16_xspace(False, "cpu") is False
    M.set_ns_turbo4_legacy(True)
    assert M._turbo4_bf16_xspace(False, "cuda") is False  # flag selects the previous fp32 path
    assert M._turbo4_bf16_xspace(False, "cpu") is False


@pytest.mark.parametrize("shape", [(64, 256), (256, 64), (96, 96)])
def test_turbo4_flag_path_matches_fp32_gram_reference(shape) -> None:
    g = torch.Generator().manual_seed(11)
    G = torch.randn(*shape, generator=g)
    ref = M._ns_turbo4_single_core(G, steps=4, force_gram=True)
    M.set_ns_turbo4_legacy(True)
    got = M._ns_turbo4_single_core(G, steps=4)
    if max(shape) / min(shape) > 1.5:
        torch.testing.assert_close(got, ref, rtol=1e-4, atol=1e-4)  # rectangular: same Gram-space math
    cos = F.cosine_similarity(got.flatten(), ref.flatten(), dim=0).item()
    assert cos > 0.999
    batched = M._ns_turbo4_batched_core(G.unsqueeze(0).repeat(2, 1, 1), steps=4)
    torch.testing.assert_close(batched[0], got, rtol=1e-4, atol=1e-4)


def _pretend_cuda(monkeypatch) -> None:
    """Make the turbo4 cores see "cpu" as "cuda" for the X-space decision only (the real decision function's rule)."""
    monkeypatch.setattr(M, "_turbo4_bf16_xspace", lambda fg, dt: not fg and not M._NS_TURBO4_LEGACY)


def test_turbo4_cores_take_xspace_by_default_and_honour_the_legacy_flag(monkeypatch) -> None:
    """On CPU the real decision is always False, so the call sites in both cores are exercised by pretending "cpu" is
    "cuda". On CPU the X-space and Gram branches agree to fp32 round-off, so the branch is identified by spying on
    the symmetric matmul: X-space re-forms ``X @ X.T`` from the full [r, c] operand every step, Gram-space only does
    it once (later calls take the small [r, r] Gram matrix)."""
    G = torch.randn(64, 256, generator=torch.Generator().manual_seed(21))
    GB = G.unsqueeze(0).repeat(2, 1, 1)
    ref = M._ns_turbo4_single_core(G, steps=4, force_gram=True)
    ref_b = M._ns_turbo4_batched_core(GB, steps=4, force_gram=True)
    _pretend_cuda(monkeypatch)
    calls: dict[str, int] = {"single": 0, "batched": 0}
    real_sym, real_symb = M.symmul, M.symmul_batched

    def spy_sym(x):
        calls["single"] += int(tuple(x.shape) == (64, 256))
        return real_sym(x)

    def spy_symb(x):
        calls["batched"] += int(tuple(x.shape) == (2, 64, 256))
        return real_symb(x)

    monkeypatch.setattr(M, "symmul", spy_sym)
    monkeypatch.setattr(M, "symmul_batched", spy_symb)

    def counts(legacy: bool, force_gram: bool):
        M.set_ns_turbo4_legacy(legacy)
        calls["single"] = calls["batched"] = 0
        out = M._ns_turbo4_single_core(G, steps=4, force_gram=force_gram)
        out_b = M._ns_turbo4_batched_core(GB, steps=4, force_gram=force_gram)
        return calls["single"], calls["batched"], out, out_b

    s, b, x, xb = counts(legacy=False, force_gram=False)
    assert s == 4 and b == 4, "default must take the bf16 X-space branch (X @ X.T from the full operand each step)"
    assert F.cosine_similarity(x.flatten(), ref.flatten(), dim=0).item() > 0.999
    for legacy, force_gram in ((True, False), (False, True)):
        s, b, x, xb = counts(legacy, force_gram)
        assert s == 1 and b == 1, f"legacy={legacy} force_gram={force_gram} must take the Gram-space branch"
        torch.testing.assert_close(x, ref, rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(xb, ref_b, rtol=1e-4, atol=1e-4)


def test_turbo4_default_cpu_path_is_unchanged_by_the_flag_being_off() -> None:
    G = torch.randn(64, 256, generator=torch.Generator().manual_seed(5))
    M.set_ns_turbo4_legacy(False)
    a = M._ns_turbo4_single_core(G, steps=4)
    M.set_ns_turbo4_legacy(True)
    b = M._ns_turbo4_single_core(G, steps=4)
    assert torch.equal(a, b)  # on CPU both are the fp32 path; the flag only matters on CUDA


# --------------------------------------------------------------------------------------------------------------
# SR seed salt
# --------------------------------------------------------------------------------------------------------------
def _tiny_model():
    return torch.nn.Sequential(torch.nn.Linear(8, 8, bias=False))


def test_sr_seed_salt_zero_is_the_original_stream() -> None:
    opt = M.HybridMuonAdamW.from_model(_tiny_model(), sr_weights=True)
    cpu = torch.device("cpu")
    got = [opt._next_sr_triton_seed(cpu) for _ in range(6)]
    assert got == [((0x0BF16 ^ (c * 2654435761)) & 0x7FFFFFFF) for c in range(6)]
    gen = opt._sr_generator(cpu)
    assert torch.equal(torch.rand(4, generator=gen), torch.rand(4, generator=torch.Generator().manual_seed(0x0BF16)))


def test_sr_seed_salt_changes_stream_and_resume_of_unsalted_checkpoint_loads() -> None:
    cpu = torch.device("cpu")
    base = M.HybridMuonAdamW.from_model(_tiny_model(), sr_weights=True)
    base._sr_generator(cpu).manual_seed(99)
    for _ in range(3):
        base._next_sr_triton_seed(cpu)
    sd = copy.deepcopy(base.state_dict())
    assert "sr_generator_states" in sd

    def resumed(salt: int):
        o = M.HybridMuonAdamW.from_model(_tiny_model(), sr_weights=True, sr_seed_salt=salt)
        o.load_state_dict(copy.deepcopy(sd))  # an existing (salt-less) checkpoint resumes under any salt
        return o

    def draw(o):
        return torch.rand(8, generator=o._sr_generator(cpu))

    plain, plain2, salted, salted2, other = resumed(0), resumed(0), resumed(12345), resumed(12345), resumed(777)
    assert plain._sr_triton_counter == salted._sr_triton_counter == 3
    # salt 0: exactly the restored stream (the checkpoint's own generator continues bit for bit)
    expect = torch.Generator().manual_seed(99)
    assert torch.equal(draw(plain), torch.rand(8, generator=expect))
    assert torch.equal(draw(plain2), torch.rand(8, generator=torch.Generator().manual_seed(99)))
    # salt != 0: the restored generator is re-salted: different from unsalted, reproducible, salt-dependent
    plain3 = resumed(0)
    assert not torch.equal(draw(salted), draw(plain3))
    assert torch.equal(draw(salted2), draw(resumed(12345)))
    assert not torch.equal(draw(resumed(12345)), draw(other))
    # the Triton seed stream follows the salt at once
    assert salted._next_sr_triton_seed(cpu) != plain._next_sr_triton_seed(cpu)
    with pytest.raises(ValueError, match="sr_seed_salt"):
        M.HybridMuonAdamW.from_model(_tiny_model(), sr_weights=True, sr_seed_salt=-1)
    # the salt is not part of the checkpoint format
    assert "sr_seed_salt" not in json.dumps(sd.get("optimizer_options", {}))


# --------------------------------------------------------------------------------------------------------------
# (d) defaults: no new flag => exactly the current code paths
# --------------------------------------------------------------------------------------------------------------
def test_defaults_select_exactly_the_current_paths() -> None:
    args = build_arg_parser().parse_args([])
    assert args.muon_ns_turbo4_legacy is False
    assert args.flce_fp32_accum is False
    assert args.sr_seed_salt == 0
    _validate_run_args(args)
    assert train_lm.precision_path_opts_from_args(args) == {
        "muon_ns_turbo4_legacy": False, "flce_fp32_accum": False, "sr_seed_salt": 0,
    }
    # a bare Namespace (old callers/tests that never heard of the flags) means the same thing
    assert train_lm.precision_path_opts_from_args(type(args)()) == train_lm.precision_path_opts_from_args(args)
    train_lm.apply_precision_path_opts(args)
    assert M._NS_TURBO4_LEGACY is False and mo._FLCE_FP32_ACCUM is False
    # dispatch decisions the defaults take
    assert M._turbo4_bf16_xspace(False, "cuda") is True
    assert M._turbo4_bf16_xspace(False, "cpu") is False
    opt = M.HybridMuonAdamW.from_model(_tiny_model(), sr_weights=True, sr_seed_salt=args.sr_seed_salt)
    assert opt._sr_seed_base == 0x0BF16
    # the precision switches stay out of the optim/lowprec resume-contract dicts (run_config records them separately)
    for d in (train_lm.optim_opts_from_args(args), train_lm.lowprec_opts_from_args(args)):
        assert not {"muon_ns_turbo4_legacy", "flce_fp32_accum", "sr_seed_salt"} & set(d)


def test_new_flags_parse_apply_and_validate() -> None:
    p = build_arg_parser()
    args = p.parse_args(
        ["--muon-ns-mode", "turbo4", "--muon-ns-turbo4-legacy", "--flce-fp32-accum", "--sr-seed-salt", "7", "--sr-bf16-weights"]
    )
    _validate_run_args(args)
    train_lm.apply_precision_path_opts(args)
    assert M._NS_TURBO4_LEGACY is True and mo._FLCE_FP32_ACCUM is True
    assert train_lm.precision_path_opts_from_args(args)["sr_seed_salt"] == 7
    with pytest.raises(ValueError, match="muon-ns-turbo4-legacy"):
        _validate_run_args(p.parse_args(["--muon-ns-turbo4-legacy"]))
    with pytest.raises(ValueError, match="sr-seed-salt"):
        _validate_run_args(p.parse_args(["--sr-seed-salt", "-3"]))
    with pytest.raises(ValueError, match="sr-seed-salt"):
        _validate_run_args(p.parse_args(["--optimizer", "adamw", "--sr-seed-salt", "3"]))
    # the salt needs SR in effect (--sr-bf16-weights or a non-fp32 optimizer state)
    with pytest.raises(ValueError, match="stochastic rounding in effect"):
        _validate_run_args(p.parse_args(["--sr-seed-salt", "3"]))
    _validate_run_args(p.parse_args(["--sr-seed-salt", "3", "--sr-bf16-weights"]))
    _validate_run_args(p.parse_args(["--sr-seed-salt", "3", "--optim-state-dtype", "bf16"]))
    # the NS switch is a muon-optimizer option
    with pytest.raises(ValueError, match="muon-ns-turbo4-legacy"):
        _validate_run_args(p.parse_args(["--optimizer", "adamw", "--muon-ns-turbo4-legacy"]))


def test_precision_path_opts_are_recorded_and_free_on_resume(run_env, monkeypatch) -> None:
    from orrery.tests.test_run_survivability import _interrupt_at

    assert "precision_path_opts" in train_lm.RESUME_FREE_POLICY_KEYS
    _interrupt_at(monkeypatch, 3)
    with pytest.raises(KeyboardInterrupt):
        train_lm.main(run_env["argv"]("--steps", "4", "--save-state-every", "1"))
    state_path = run_env["out"] / "training_state.pt"
    saved = _load_state(state_path)["extra"]["run_config"]
    assert saved["precision_path_opts"] == {
        "muon_ns_turbo4_legacy": False, "flce_fp32_accum": False, "sr_seed_salt": 0,
    }
    # (1) resume with a changed switch: logged and applied, not refused
    m = train_lm.main(
        run_env["argv"]("--steps", "4", "--save-state-every", "1", "--resume-state", str(state_path), "--flce-fp32-accum")
    )
    assert m["steps_completed"] == 4


def test_resume_of_a_state_written_without_precision_path_opts(run_env, monkeypatch) -> None:
    from orrery.tests.test_run_survivability import _interrupt_at

    _interrupt_at(monkeypatch, 3)
    with pytest.raises(KeyboardInterrupt):
        train_lm.main(run_env["argv"]("--steps", "4", "--save-state-every", "1"))
    state_path = run_env["out"] / "training_state.pt"
    state = _load_state(state_path)
    assert state["extra"]["run_config"].pop("precision_path_opts")  # emulate a state from before the key existed
    torch.save(state, state_path)
    m = train_lm.main(run_env["argv"]("--steps", "4", "--save-state-every", "1", "--resume-state", str(state_path)))
    assert m["steps_completed"] == 4
