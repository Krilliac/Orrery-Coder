"""C5-MU: mu-centering / mu-loss (orrery/optim_extras.py) and their train_lm wiring. CPU only."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from orrery import checkpointing, train_lm
from orrery.optim_extras import apply_mu_centering, mu_loss
from orrery.tests.test_training_fixes import _load_state, run_env  # noqa: F401  (run_env is a fixture)


def test_centering_zeroes_row_mean_in_place_and_keeps_centered_rows():
    torch.manual_seed(0)
    w = torch.nn.Parameter(torch.randn(64, 16) + 3.0)
    before = w.detach().clone()
    out = apply_mu_centering(w)
    assert out is w
    assert w.grad_fn is None and w.requires_grad
    assert torch.allclose(w.mean(0), torch.zeros(16), atol=1e-6)
    assert torch.allclose(w.detach(), before - before.mean(0, keepdim=True), atol=1e-6)
    # output softmax over the vocab is invariant to the removed mean for a fixed hidden state h: logits shift by h.mu
    h = torch.randn(5, 16)
    assert torch.allclose(torch.softmax(h @ before.T, -1), torch.softmax(h @ w.detach().T, -1), atol=1e-5)


def test_mu_loss_value_gradient_and_zero_coef():
    torch.manual_seed(1)
    w = torch.randn(32, 8, requires_grad=True)
    loss = mu_loss(w, 1e-2)
    assert loss.item() == pytest.approx(1e-2 * float(w.detach().mean(0).pow(2).sum()), rel=1e-6)
    loss.backward()
    assert torch.allclose(w.grad, (2 * 1e-2 / 32) * w.detach().mean(0, keepdim=True).expand_as(w), atol=1e-8)
    zero = mu_loss(w, 0.0)
    assert zero.item() == 0.0 and not zero.requires_grad
    assert mu_loss(torch.zeros(4, 3), 1.0).item() == 0.0


def test_rejects_non_2d():
    with pytest.raises(ValueError):
        apply_mu_centering(torch.zeros(3))
    with pytest.raises(ValueError):
        mu_loss(torch.zeros(3), 1.0)


def test_cli_defaults_off_and_validation():
    parser = train_lm.build_arg_parser()
    assert train_lm.mu_opts_from_args(parser.parse_args([])) == {"mu_centering": False, "mu_loss_coef": 0.0}
    args = parser.parse_args(["--mu-centering", "--mu-loss-coef", "1e-4"])
    assert train_lm.mu_opts_from_args(args) == {"mu_centering": True, "mu_loss_coef": 1e-4}
    train_lm._validate_run_args(args)
    with pytest.raises(Exception, match="--mu-loss-coef"):
        train_lm._validate_run_args(parser.parse_args(["--mu-loss-coef", "-1"]))


BASE = ("--total-tokens", "320", "--steps", "2", "--save-state-every", "0")


def _load(out: Path) -> tuple[dict, torch.Tensor]:
    payload = _load_state(out / "training_state.pt")
    return payload["extra"]["run_config"], payload["model_state_dict"]["model.embed_tokens.weight"].float()


def _full_state(out: Path) -> dict:
    return _load_state(out / "training_state.pt")["model_state_dict"]


def test_train_lm_default_off_leaves_embedding_uncentered(run_env):
    train_lm.main(run_env["argv"](*BASE))
    cfg, emb = _load(run_env["out"])
    assert cfg["mu_opts"] == {"mu_centering": False, "mu_loss_coef": 0.0}
    assert emb.mean(0).abs().max().item() > 1e-4


def test_train_lm_default_off_is_bit_identical_and_never_calls_optim_extras(run_env, monkeypatch):
    import orrery.optim_extras as oe

    train_lm.main(run_env["argv"](*BASE))
    baseline = _full_state(run_env["out"])

    def _boom(*a, **k):
        raise AssertionError("optim_extras must not be called when the options are off")

    monkeypatch.setattr(oe, "apply_mu_centering", _boom)
    monkeypatch.setattr(oe, "mu_loss", _boom)
    out2 = run_env["tmp"] / "out_patched"
    train_lm.main(run_env["argv"](*BASE, "--out", str(out2)))
    patched = _full_state(out2)
    assert baseline.keys() == patched.keys()
    for k in baseline:
        assert torch.equal(baseline[k], patched[k]), k


def test_train_lm_mu_loss_hook_is_called_per_microbatch_with_tied_embedding(run_env, monkeypatch):
    import orrery.optim_extras as oe

    calls: list[tuple[torch.Tensor, float]] = []
    real = oe.mu_loss

    def spy(emb, coef):
        calls.append((emb, coef))
        return real(emb, coef)

    monkeypatch.setattr(oe, "mu_loss", spy)
    train_lm.main(run_env["argv"]("--total-tokens", "640", "--steps", "2", "--save-state-every", "0",
                                  "--grad-accum", "2", "--mu-loss-coef", "1e-2"))
    assert len(calls) == 2 * 2  # steps x grad_accum
    assert all(c == 1e-2 for _, c in calls)
    assert len({w.data_ptr() for w, _ in calls}) == 1
    assert all(w.requires_grad and w.dim() == 2 for w, _ in calls)


def test_train_lm_large_mu_loss_coef_shrinks_embedding_row_mean_vs_default(run_env):
    train_lm.main(run_env["argv"](*BASE))
    _, base_emb = _load(run_env["out"])
    out2 = run_env["tmp"] / "out_muloss"
    train_lm.main(run_env["argv"](*BASE, "--mu-loss-coef", "1e3", "--out", str(out2)))
    _, mu_emb = _load(out2)
    assert mu_emb.mean(0).norm().item() < base_emb.mean(0).norm().item()


def test_train_lm_top_level_orrery_imports_are_staged_by_the_zerogpu_bench():
    """The ZeroGPU bench Space stages only ORRERY_MODULES; a new top-level ``orrery.X`` import in train_lm breaks it."""
    import ast

    bench = ROOT / "orrery-zero" / "hf_cloud" / "zerogpu_bench.py"
    staged: set[str] = set()
    for node in ast.parse(bench.read_text(encoding="utf-8")).body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "ORRERY_MODULES" for t in node.targets):
            staged = set(ast.literal_eval(node.value))
    assert "train_lm.py" in staged
    assert "_muon_triton.py" in staged, "orrery.muon imports ._muon_triton when triton is importable; stage it"
    needed: set[str] = set()
    for node in ast.parse(Path(train_lm.__file__).read_text(encoding="utf-8")).body:
        # top level only, including try/if blocks that run at import time
        stack = [node]
        while stack:
            n = stack.pop()
            if isinstance(n, (ast.Try, ast.If)):
                stack.extend(n.body + n.orelse + getattr(n, "finalbody", []))
                for h in getattr(n, "handlers", []):
                    stack.extend(h.body)
            elif isinstance(n, ast.ImportFrom) and n.level == 0 and n.module and n.module.split(".")[0] == "orrery":
                parts = n.module.split(".")
                if len(parts) > 1:
                    needed.add(parts[1] + ".py")
                else:
                    needed.update(a.name + ".py" for a in n.names)
            elif isinstance(n, ast.Import):
                needed.update(a.name.split(".")[1] + ".py" for a in n.names if a.name.startswith("orrery."))
    missing = sorted(needed - staged)
    assert not missing, f"train_lm imports modules the ZeroGPU bench does not stage: {missing}"
    assert "optim_extras.py" not in needed


def test_train_lm_centering_zeroes_row_mean_after_step(run_env):
    train_lm.main(run_env["argv"](*BASE, "--mu-centering"))
    cfg, emb = _load(run_env["out"])
    assert cfg["mu_opts"] == {"mu_centering": True, "mu_loss_coef": 0.0}
    assert emb.mean(0).abs().max().item() < 1e-5


def test_train_lm_mu_loss_runs_and_is_recorded(run_env):
    train_lm.main(run_env["argv"](*BASE, "--mu-loss-coef", "1e-2"))
    cfg, emb = _load(run_env["out"])
    assert cfg["mu_opts"] == {"mu_centering": False, "mu_loss_coef": 1e-2}
    assert torch.isfinite(emb).all()


# ---- extra coverage: dtype, idempotence, tied storage, failure paths, cross-lane contract ----


def test_centering_is_idempotent_and_handles_bf16():
    torch.manual_seed(2)
    w = (torch.randn(40, 8) + 2.0).to(torch.bfloat16)
    apply_mu_centering(w)
    once = w.clone()
    assert w.dtype == torch.bfloat16
    assert w.float().mean(0).abs().max().item() < 5e-2  # bf16 rounding bound
    apply_mu_centering(w)
    assert torch.allclose(w.float(), once.float(), atol=5e-2)


def test_centering_on_tied_weight_is_visible_through_the_head():
    emb = torch.nn.Embedding(30, 6)
    head = torch.nn.Linear(6, 30, bias=False)
    head.weight = emb.weight  # tied
    with torch.no_grad():
        emb.weight.add_(5.0)
    apply_mu_centering(emb.weight)
    assert head.weight.data_ptr() == emb.weight.data_ptr()
    assert head.weight.mean(0).abs().max().item() < 1e-5
    assert emb.weight.requires_grad


def test_mu_loss_is_fp32_for_low_precision_input_and_differentiable():
    w = torch.randn(16, 4).to(torch.bfloat16).requires_grad_(True)
    loss = mu_loss(w, 0.5)
    assert loss.dtype == torch.float32 and loss.ndim == 0
    loss.backward()
    assert w.grad is not None and w.grad.dtype == torch.bfloat16
    assert torch.isfinite(w.grad.float()).all()
    assert mu_loss(w.detach(), 0.0).dtype == torch.float32


def test_mu_loss_zero_after_centering_and_scales_linearly_with_coef():
    torch.manual_seed(3)
    w = torch.randn(20, 5) + 1.0
    base = mu_loss(w, 1.0).item()
    assert mu_loss(w, 3.0).item() == pytest.approx(3.0 * base, rel=1e-6)
    apply_mu_centering(w)
    assert mu_loss(w, 1.0).item() < 1e-10


def test_validate_rejects_nan_and_negative_mu_loss_coef_but_accepts_zero():
    parser = train_lm.build_arg_parser()
    train_lm._validate_run_args(parser.parse_args(["--mu-loss-coef", "0"]))
    for bad in ("nan", "-1e-9"):
        with pytest.raises(Exception, match="--mu-loss-coef"):
            train_lm._validate_run_args(parser.parse_args([f"--mu-loss-coef={bad}"]))


def test_mu_opts_from_args_tolerates_missing_attributes():
    import argparse

    assert train_lm.mu_opts_from_args(argparse.Namespace()) == {"mu_centering": False, "mu_loss_coef": 0.0}


@pytest.mark.parametrize("flag", [("--mu-centering",), ("--mu-loss-coef", "1e-3")])
def test_train_lm_refuses_mu_options_on_untied_embeddings(run_env, monkeypatch, flag):
    preset = dict(train_lm.PRESETS["tiny"])
    preset["tie_word_embeddings"] = False
    monkeypatch.setitem(train_lm.PRESETS, "tiny", preset)
    with pytest.raises(ValueError, match="untied"):
        train_lm.main(run_env["argv"](*BASE, *flag))


def test_train_lm_untied_without_mu_options_still_trains(run_env, monkeypatch):
    preset = dict(train_lm.PRESETS["tiny"])
    preset["tie_word_embeddings"] = False
    monkeypatch.setitem(train_lm.PRESETS, "tiny", preset)
    train_lm.main(run_env["argv"](*BASE))
    cfg, _ = _load(run_env["out"])
    assert cfg["mu_opts"] == {"mu_centering": False, "mu_loss_coef": 0.0}


def test_train_lm_both_options_together_and_grad_accum(run_env):
    train_lm.main(run_env["argv"]("--total-tokens", "640", "--steps", "2", "--save-state-every", "0",
                                  "--grad-accum", "2", "--mu-centering", "--mu-loss-coef", "1e-2"))
    cfg, emb = _load(run_env["out"])
    assert cfg["mu_opts"] == {"mu_centering": True, "mu_loss_coef": 1e-2}
    assert torch.isfinite(emb).all()
    assert emb.mean(0).abs().max().item() < 1e-5


# --------------------------------------------------------------------------------------------------------------
# resume: a mu option switched on across a resume is refused by name (mirrors test_muon_options.py)
# --------------------------------------------------------------------------------------------------------------
_MU_BASE = ("--total-tokens", "320", "--steps", "2", "--save-state-every", "0")


def _mu_state(run_env, *, legacy):
    train_lm.main(run_env["argv"](*_MU_BASE))
    payload = _load_state(run_env["out"] / "training_state.pt")
    run_config = payload["extra"]["run_config"]
    assert run_config["mu_opts"] == train_lm.mu_opts_from_args(train_lm.build_arg_parser().parse_args([]))
    if not legacy:
        return run_env["out"] / "training_state.pt"
    del run_config["mu_opts"]
    path = run_env["out"] / "legacy_mu_state.pt"
    torch.save(payload, path)
    return path


@pytest.mark.parametrize(
    "flag, value, key",
    [("--mu-centering", None, "mu_centering"), ("--mu-loss-coef", "1e-4", "mu_loss_coef")],
)
@pytest.mark.parametrize("legacy", [True, False])
def test_resume_refuses_a_mu_option_switched_on(run_env, flag, value, key, legacy):
    state = _mu_state(run_env, legacy=legacy)
    extra = (flag,) if value is None else (flag, value)
    with pytest.raises(checkpointing.ResumeMismatchError, match=f"mu_opts.{key}"):
        train_lm.main(run_env["argv"](*_MU_BASE, *extra, "--resume-state", str(state)))


def test_legacy_state_resumes_with_default_mu_options(run_env):
    state = _mu_state(run_env, legacy=True)
    assert train_lm.main(run_env["argv"](*_MU_BASE, "--resume-state", str(state)))["resumed_from_step"] == 2
