"""CPU tests for ``orrery.nonfinite_diag`` and its ``train_lm`` wiring (``--nonfinite-diagnose``,
``--micro-loss-guard``): which micro-batch went bad, whether it repeats, where it starts, and that finite garbage
is skipped. Nothing touches the GPU or the network."""
from __future__ import annotations

import math

import pytest
import torch
import torch.nn.functional as F
from torch import nn

import orrery.nonfinite_diag as nfd
import orrery.train_lm as train_lm
from orrery.tests.test_run_survivability import NO_PERIODIC_SAVE, _count_optimizer_steps, _events
from orrery.tests.test_training_fixes import _load_state, _patch_training_forward, _read_jsonl, run_env  # noqa: F401 - fixture

pytestmark = pytest.mark.cpu_model


class _Block(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.lin = nn.Linear(dim, dim)
        self.poison = False

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        out = h + torch.tanh(self.lin(h))
        if self.poison:
            out = out.clone()
            out[0, 0, 0] = float("inf")
        return out


class _Backbone(nn.Module):
    def __init__(self, vocab: int, dim: int) -> None:
        super().__init__()
        self.embed_tokens = nn.Embedding(vocab, dim)
        self.trunk = nn.ModuleList([_Block(dim) for _ in range(3)])
        self.norm = nn.LayerNorm(dim)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        h = self.embed_tokens(ids)
        for blk in self.trunk:
            h = blk(h)
        return self.norm(h)


class _ToyLM(nn.Module):
    def __init__(self, vocab: int = 17, dim: int = 8) -> None:
        super().__init__()
        self.model = _Backbone(vocab, dim)
        self.lm_head = nn.Linear(dim, vocab, bias=False)

    def loss(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        logits = self.lm_head(self.model(x))
        return F.cross_entropy(logits[:, :-1].reshape(-1, logits.shape[-1]), y[:, 1:].reshape(-1), ignore_index=-100)


def _toy_batch(vocab: int = 17):
    g = torch.Generator().manual_seed(3)
    x = torch.randint(0, vocab, (2, 12), generator=g)
    y = x.clone()
    y[0, 5] = -100
    return x, y


def test_tracker_keeps_losses_and_cloned_batches():
    tr = nfd.MicroLossTracker(3, torch.device("cpu"), keep_batches=True)
    tr.start_step()
    x, y = _toy_batch()
    for i, v in enumerate((1.5, float("inf"), 0.25)):
        tr.record(i, torch.tensor(v), x, y)
    x.zero_()  # a loader reusing its buffer must not change what was recorded
    assert tr.fetch() == [1.5, math.inf, 0.25]
    assert len(tr.batches) == 3 and int(tr.batches[0][0].sum()) != 0
    stats = nfd.micro_loss_stats(tr.losses)
    assert stats["micro_nonfinite_idx"] == [1] and stats["micro_loss_max"] == 1.5 and stats["micro_worst_idx"][0] == 1
    assert nfd.micro_loss_fields(tr.losses) == {"micro_loss_min": 0.25, "micro_loss_max": 1.5}
    tr.release()
    assert tr.batches == [] and tr.losses is not None, "release drops the inputs, not the fetched losses"
    tr.start_step()
    assert tr.batches == [] and tr.losses is None


def test_micro_loss_guard_flags_only_implausible_finite_losses():
    assert nfd.micro_loss_guard_reason([1.0, 9.9, 2.0], 15.0, 7) is None
    assert nfd.micro_loss_guard_reason([1.0, 160.0, 2.0], 0.0, 7) is None, "0 turns the guard off"
    assert nfd.micro_loss_guard_reason([1.0, float("inf")], 15.0, 7) is None, "non-finite is the other check's job"
    msg = nfd.micro_loss_guard_reason([1.0, 160.0, 2.0], 15.0, 7)
    assert msg is not None and "micro-batch 1" in msg and "step 7" in msg


def test_grad_norm_history_needs_history_before_calling_a_spike():
    hist = nfd.GradNormHistory(window=16, min_history=4)
    assert hist.spike_ratio(5.0) is None
    for v in (0.05, 0.06, 0.05, float("nan"), 0.055):
        hist.accept(v)
    assert hist.spike_ratio(0.55) == pytest.approx(0.55 / 0.0525)
    assert hist.spike_ratio(float("inf")) is None


def test_grad_report_names_only_the_bad_tensor_when_captured_before_the_clip():
    model = _ToyLM()
    x, y = _toy_batch()
    model.loss(x, y).backward()
    ok = nfd.grad_norm_breakdown(model)
    assert ok["grad_nonfinite_params"] == 0 and len(ok["grad_top"]) == 6 and ok["grad_stats"] == "post_clip"
    assert sum(e["share"] for e in nfd.grad_norm_breakdown(model, top=100)["grad_top"]) == pytest.approx(1.0, abs=1e-2)

    model.model.trunk[1].lin.weight.grad[0, 0] = float("nan")
    captured = nfd.capture_grad_norms(model)  # what train_lm takes before clip_grad_norm_
    total = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    assert not math.isfinite(float(total))
    assert all(not torch.isfinite(p.grad).all() for p in model.parameters()), "the clip spread the NaN to every gradient"
    pre = nfd.grad_norm_breakdown(None, captured=captured)
    assert pre["grad_stats"] == "pre_clip" and pre["grad_nonfinite_first"] == ["model.trunk.1.lin.weight"]
    assert pre["grad_nonfinite_params"] == 1 and all(e["norm"] != "nan" for e in pre["grad_top"][1:])
    post = nfd.grad_norm_breakdown(model)
    assert post["grad_stats"] == "post_clip" and post["grad_nonfinite_params"] == post["grad_params"]
    assert "grad_top" not in post and "clip" in post["grad_note"], "post-clip NaN everywhere is reported as such, not as a finding"


def test_param_health_names_the_bad_tensor():
    model = _ToyLM()
    assert nfd.param_health(model)["param_nonfinite_params"] == 0
    with torch.no_grad():
        model.lm_head.weight[2, 3] = float("inf")
        model.model.embed_tokens.weight[1, 1] = 1234.0
    health = nfd.param_health(model)
    assert health["param_nonfinite_first"] == [{"name": "lm_head.weight", "elements": 1}]
    assert health["param_absmax_name"] == "model.embed_tokens.weight" and health["param_absmax"] == 1234.0


def test_reference_ce_matches_plain_cross_entropy():
    model = _ToyLM()
    x, y = _toy_batch()
    ref = nfd.reference_ce(model.model(x), model.lm_head.weight, y, chunk=5)
    assert ref["ref_fp32_ce"] == pytest.approx(float(model.loss(x, y)), abs=1e-5)
    assert ref["ref_logits_nonfinite"] == 0 and ref["ref_logit_min"] < ref["ref_logit_max"]


def test_replay_locates_the_first_bad_block_and_removes_its_hooks():
    model = _ToyLM()
    x, y = _toy_batch()
    clean = nfd.replay_micro_batch(model, model.loss, x, y)
    assert clean["first_bad_module"] is None and clean["hooked_modules"] == 5
    assert clean["replay_loss"] == [pytest.approx(float(model.loss(x, y)))] * 2
    assert clean["ref_fp32_ce"] == pytest.approx(clean["hooked_loss"], abs=1e-5)
    model.model.trunk[1].poison = True
    bad = nfd.replay_micro_batch(model, model.loss, x, y)
    assert bad["first_bad_module"] == "trunk.1" and bad["first_bad_stat"]["nonfinite"] == 1
    assert all(len(m._forward_hooks) == 0 for m in model.modules())


def test_diagnose_step_tells_a_transient_fault_from_a_repeating_one(tmp_path):
    model = _ToyLM()
    x, y = _toy_batch()
    tracker = nfd.MicroLossTracker(2, torch.device("cpu"), keep_batches=True)
    tracker.start_step()
    tracker.record(0, model.loss(x, y), x, y)
    tracker.record(1, torch.tensor(float("inf")), x, y)  # the training pass saw inf; the weights and inputs are fine
    tracker.fetch()
    rec = nfd.diagnose_step(
        model=model, forward_loss=model.loss, tracker=tracker, step_label=9, reason="inf", grad_norm=float("nan"), out_dir=tmp_path
    )
    assert rec["micro_nonfinite_idx"] == [1] and rec["replay_all_finite"] is True
    assert rec["replays"][0]["micro_idx"] == 1 and rec["replays"][0]["first_bad_module"] is None
    dump = torch.load(tmp_path / rec["dump"], weights_only=False)
    assert dump["micro_idx"] == [1] and torch.equal(dump["x"][0], x)

    model.model.trunk[2].poison = True  # now the fault is in the model: every replay repeats it
    rec = nfd.diagnose_step(
        model=model, forward_loss=model.loss, tracker=tracker, step_label=10, reason="inf", grad_norm=1.0, out_dir=None
    )
    assert rec["replay_all_finite"] is False and rec["replays"][0]["first_bad_module"] == "trunk.2"

    def broken(_x, _y):
        raise RuntimeError("boom")

    rec = nfd.diagnose_step(
        model=model, forward_loss=broken, tracker=tracker, step_label=11, reason="inf", grad_norm=1.0, out_dir=None
    )
    assert "boom" in rec["replays"][0]["replay_error"], "a failing replay is reported, never raised"


# ---------------------------------------------------------------- train_lm wiring
def _poison(call: int, fn):
    def hook(n, out):
        if n == call:
            out.loss = fn(out.loss)
        return out

    return hook


def test_diagnose_names_the_bad_micro_batch_and_replays_it(run_env, monkeypatch):
    # Two micro-batches per step: training-forward call 6 is step 3, micro-batch 1. The replays are later calls.
    _patch_training_forward(monkeypatch, _poison(6, lambda loss: loss * float("inf")))
    steps = _count_optimizer_steps(monkeypatch)
    metrics = train_lm.main(
        run_env["argv"]("--steps", "5", "--grad-accum", "2", "--nonfinite-policy", "skip", "--nonfinite-diagnose", *NO_PERIODIC_SAVE)
    )
    assert metrics["steps_completed"] == 5 and metrics["nonfinite_skipped_steps"] == 1 and steps["n"] == 4
    diag = _events(run_env, "nonfinite_diag")
    assert len(diag) == 1 and diag[0]["step"] == 3
    assert diag[0]["micro_nonfinite_idx"] == [1] and diag[0]["micro_count"] == 2
    replay = diag[0]["replays"][0]
    assert replay["micro_idx"] == 1 and len(replay["replay_loss"]) == 2 and diag[0]["replay_all_finite"] is True
    assert replay["first_bad_module"] is None and "replay_error" not in replay
    assert replay["ref_fp32_ce"] == pytest.approx(replay["hooked_loss"], rel=0.05), "fp32 reference agrees with the training path"
    assert (run_env["out"] / diag[0]["dump"]).is_file()
    trains = _events(run_env, "train")
    assert trains and all(r["micro_loss_min"] <= r["micro_loss_max"] for r in trains)


def _poison_ce(call: int, add: float):
    def hook(n, out):
        if n == call:
            out.loss = out.loss + add
            if getattr(out, "ce_loss", None) is not None:
                out.ce_loss = out.ce_loss + add
        return out

    return hook


def test_micro_loss_guard_skips_finite_garbage(run_env, monkeypatch):
    # The tiny model's CE is ~6, so the poisoned micro-batch is ~36: above the limit of 25 as a micro-batch loss, but
    # below it (~18) after the division by --grad-accum 2. The guard must compare the undivided value.
    _patch_training_forward(monkeypatch, _poison_ce(3, 30.0))
    steps = _count_optimizer_steps(monkeypatch)
    metrics = train_lm.main(
        run_env["argv"]("--steps", "5", "--grad-accum", "2", "--nonfinite-policy", "skip", "--micro-loss-guard", "25", *NO_PERIODIC_SAVE)
    )
    assert metrics["nonfinite_skipped_steps"] == 1 and steps["n"] == 4, "the garbage step never reaches optimizer.step"
    skips = _events(run_env, "nonfinite_skip")
    assert [e["step"] for e in skips] == [2] and "Implausible micro-batch loss" in skips[0]["reason"]
    assert _events(run_env, "nonfinite_diag") == [], "no diagnosis without --nonfinite-diagnose"


def test_tracking_does_not_change_training(run_env, tmp_path):
    base = train_lm.main(run_env["argv"]("--steps", "4", "--grad-accum", "2", *NO_PERIODIC_SAVE))
    base_losses = [r["loss"] for r in _events(run_env, "train")]
    other = tmp_path / "tracked"
    tracked = train_lm.main(
        run_env["argv"](
            "--steps", "4", "--grad-accum", "2", "--out", str(other), "--nonfinite-diagnose", "--micro-loss-guard", "100",
            *NO_PERIODIC_SAVE,
        )
    )
    assert base["exit_code"] == 0 and tracked["exit_code"] == 0
    tracked_events = [r for r in _read_jsonl(other / "metrics.jsonl") if r.get("event") == "train"]
    assert base_losses and base_losses == [r["loss"] for r in tracked_events], "tracking must not change a single loss"
    assert all("micro_loss_max" in r for r in tracked_events)


def test_micro_loss_guard_can_end_the_run_through_max_consecutive(run_env, monkeypatch):
    def hook(n, out):
        if n >= 3:
            out.ce_loss = out.ce_loss + 30.0 if getattr(out, "ce_loss", None) is not None else None
            out.loss = out.loss + 30.0
        return out

    _patch_training_forward(monkeypatch, hook)
    with pytest.raises(train_lm.NonFiniteStepAbort, match="Implausible micro-batch loss"):
        train_lm.main(
            run_env["argv"](
                "--steps", "9", "--nonfinite-policy", "skip", "--nonfinite-max-consecutive", "2", "--micro-loss-guard", "25",
                *NO_PERIODIC_SAVE,
            )
        )
    assert [e["step"] for e in _events(run_env, "nonfinite_skip")] == [3, 4]


def test_a_diagnosed_skip_leaves_the_rest_of_the_run_unchanged(run_env, monkeypatch, tmp_path):
    """Same poisoned step with and without --nonfinite-diagnose: the replays must not move any later loss or weight."""
    common = ("--steps", "6", "--grad-accum", "2", "--nonfinite-policy", "skip", "--save-state-every", "6")

    def run(out_dir, *extra):
        with monkeypatch.context() as mp:
            _patch_training_forward(mp, _poison(6, lambda loss: loss * float("inf")))
            args = run_env["argv"](*common, *extra) if out_dir is None else run_env["argv"](*common, "--out", str(out_dir), *extra)
            return train_lm.main(args)

    plain = run(None)
    plain_losses = [r["loss"] for r in _events(run_env, "train")]
    plain_state = _load_state(run_env["out"] / "training_state.pt")
    other = tmp_path / "diagnosed"
    diagnosed = run(other, "--nonfinite-diagnose")
    rows = _read_jsonl(other / "metrics.jsonl")
    assert plain["nonfinite_skipped_steps"] == diagnosed["nonfinite_skipped_steps"] == 1
    assert diagnosed["nonfinite_diagnose"] is True and plain["nonfinite_diagnose"] is False
    assert len([r for r in rows if r.get("event") == "nonfinite_diag"]) == 1
    assert plain_losses and plain_losses == [r["loss"] for r in rows if r.get("event") == "train"]
    got = _load_state(other / "training_state.pt")
    for name, value in plain_state["model_state_dict"].items():
        assert torch.equal(got["model_state_dict"][name], value), name


def test_block_reductions_hold_a_barrier_before_shared_memory_is_reused():
    """Source-level regression for the gfx1200 CE race: a reduction helper that returns ``smem[0]`` directly lets the
    next reduction on the same shared array (CE: max, then sum) overwrite it before every wave has read it."""
    import orrery.fused_rocm_ops as fo

    src = fo._HIP_KERNEL_SOURCE
    assert src.count("block_reduce_") >= 3
    assert "return smem[0];" not in src
    assert src.count("const auto reduced = smem[0];\n    __syncthreads();\n    return reduced;") == 3


# ---------------------------------------------------------------- review round 2: what the guard and the diagnosis read
def test_tracker_keeps_ce_for_the_guard_but_a_nonfinite_full_loss_wins():
    tr = nfd.MicroLossTracker(3, torch.device("cpu"), keep_batches=False)
    tr.start_step()
    x, y = _toy_batch()
    tr.record(0, torch.tensor(40.0), x, y, ce=torch.tensor(1.5))  # a large auxiliary term: the guard sees CE only
    tr.record(1, torch.tensor(float("inf")), x, y, ce=torch.tensor(1.25))  # aux term blew up: still a bad micro-batch
    tr.record(2, torch.tensor(2.0), x, y)  # a model that reports no ce_loss
    assert tr.fetch() == [1.5, math.inf, 2.0]
    assert tr.batches == []


def test_capture_grad_norms_walks_only_the_given_parameters():
    model = _ToyLM()
    x, y = _toy_batch()
    model.loss(x, y).backward()
    keep = {id(model.lm_head.weight), id(model.model.norm.weight)}
    names, norms = nfd.capture_grad_norms(model, only_ids=keep)
    assert names == ["model.norm.weight", "lm_head.weight"] and norms.dtype == torch.float32 and norms.shape == (2,)
    assert float(norms[1]) == pytest.approx(float(model.lm_head.weight.grad.norm()), rel=1e-5)
    assert nfd.capture_grad_norms(model, only_ids=set()) is None


def test_micro_loss_guard_reads_ce_and_ignores_an_auxiliary_term(run_env, monkeypatch):
    """+30 on ``out.loss`` alone (an auxiliary term) is not a CE fault: the guard must stay quiet. A guard that read
    ``out.loss`` would see ~36 > 25 and skip the step."""
    seen = {"ce": 0}

    def hook(n, out):
        if getattr(out, "ce_loss", None) is not None:
            seen["ce"] += 1
        if n == 3:
            out.loss = out.loss + 30.0
        return out

    _patch_training_forward(monkeypatch, hook)
    metrics = train_lm.main(
        run_env["argv"]("--steps", "4", "--grad-accum", "2", "--nonfinite-policy", "skip", "--micro-loss-guard", "25", *NO_PERIODIC_SAVE)
    )
    assert seen["ce"] > 0, "this test needs a model that reports ce_loss"
    assert metrics["nonfinite_skipped_steps"] == 0 and _events(run_env, "nonfinite_skip") == []


def test_an_infinite_full_loss_with_a_finite_ce_still_marks_the_micro_batch(run_env, monkeypatch):
    def hook(n, out):
        if n == 4:  # step 2, micro-batch 1
            assert out.ce_loss is not None and bool(torch.isfinite(out.ce_loss))
            out.loss = out.loss * float("inf")
        return out

    _patch_training_forward(monkeypatch, hook)
    train_lm.main(
        run_env["argv"]("--steps", "3", "--grad-accum", "2", "--nonfinite-policy", "skip", "--nonfinite-diagnose", *NO_PERIODIC_SAVE)
    )
    diag = _events(run_env, "nonfinite_diag")
    assert len(diag) == 1 and diag[0]["step"] == 2 and diag[0]["micro_nonfinite_idx"] == [1]


def _patch_forward_with_model(monkeypatch, hook):
    """Like ``_patch_training_forward`` but the hook also gets the model: ``hook(call_index, model, out)``."""
    orig = train_lm.OrreryForCausalLM.forward
    counter = {"n": 0}

    def wrapped(self, *args, **kwargs):
        out = orig(self, *args, **kwargs)
        if self.training:
            counter["n"] += 1
            hook(counter["n"], self, out)
        return out

    monkeypatch.setattr(train_lm.OrreryForCausalLM, "forward", wrapped)
    return counter


def test_diag_event_names_the_one_poisoned_gradient_from_before_the_clip(run_env, monkeypatch):
    """One parameter gets a NaN gradient; the clip then turns every gradient into NaN. The event must still name
    that one parameter only, which it can only do from the norms captured before the clip."""
    target = {}

    def hook(n, model, out):
        if n == 3:
            name, prm = next((k, v) for k, v in model.named_parameters() if v.requires_grad and v.ndim == 1)
            target["name"] = name
            out.loss = out.loss + prm.sum() * float("nan")

    _patch_forward_with_model(monkeypatch, hook)
    train_lm.main(
        run_env["argv"]("--steps", "4", "--nonfinite-policy", "skip", "--nonfinite-diagnose", *NO_PERIODIC_SAVE)
    )
    diag = _events(run_env, "nonfinite_diag")
    assert len(diag) == 1 and diag[0]["step"] == 3
    assert diag[0]["grad_stats"] == "pre_clip"
    assert diag[0]["grad_nonfinite_params"] == 1 < diag[0]["grad_params"]
    assert diag[0]["grad_nonfinite_first"] == [target["name"]]
    assert all(e["norm"] != "nan" for e in diag[0]["grad_top"][1:]), "the other gradients were finite before the clip"


def test_grad_spike_event_reports_pre_clip_norms(run_env, monkeypatch):
    def hook(n, out):
        if n == 11:  # after the 8 steps of history a spike needs
            out.loss = out.loss * 200.0
        return out

    _patch_training_forward(monkeypatch, hook)
    train_lm.main(run_env["argv"]("--steps", "12", "--nonfinite-diagnose", *NO_PERIODIC_SAVE))
    spikes = _events(run_env, "grad_spike_diag")
    assert len(spikes) == 1 and spikes[0]["step"] == 11 and spikes[0]["ratio"] >= nfd.GRAD_SPIKE_REPORT_FACTOR
    assert spikes[0]["grad_stats"] == "pre_clip" and spikes[0]["grad_nonfinite_params"] == 0
    top_sq = sum(e["norm"] ** 2 for e in spikes[0]["grad_top"])
    assert top_sq > 1.0, "norms from before the clip: after it the whole gradient has norm <= --grad-clip (1.0)"
    assert _events(run_env, "nonfinite_skip") == []
