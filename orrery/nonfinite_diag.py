"""Per-micro-batch loss tracking, a finite-garbage guard and on-the-spot diagnosis for skipped training steps.

``train_lm.py`` accumulates ``--grad-accum`` micro-batches per optimizer step and transfers one loss and one gradient
norm to the host per step, so a non-finite step says nothing about which micro-batch went wrong, whether the fault
repeats with the same weights and inputs, or where in the model it first appears. This module adds that, behind
``--nonfinite-diagnose`` and ``--micro-loss-guard``:

- ``MicroLossTracker`` keeps every micro-batch loss of the current step on the device (no per-micro host sync) and,
  when asked, the micro-batch inputs, so a bad micro-batch can be replayed before the weights change.
- ``micro_loss_guard_reason`` flags a step whose loss is finite but impossible (one micro-batch far above the loss of
  a uniform guess), which the non-finite check alone lets through.
- ``diagnose_step`` runs on a step that is being skipped. It reports the per-micro losses, the gradient and parameter
  state, replays the bad micro-batches with the unchanged weights (same compiled forward as training), and compares the
  training loss path against an fp32 reference loss computed from the final hidden state.
- ``grad_norm_breakdown`` names the parameters that carry a gradient-norm spike.

Nothing here raises into the training loop: every diagnostic is best effort and reports its own failure as text.
"""

from __future__ import annotations

import math
import statistics
import time
from collections import deque
from pathlib import Path
from typing import Any, Callable, Sequence

import torch
import torch.nn.functional as F

# A value past this in an activation is reported as "huge": bf16 and fp32 both overflow near 3.4e38.
HUGE_ABS = 1.0e30
# Gradient-norm spikes at or above this multiple of the recent median get a per-parameter breakdown (report only).
GRAD_SPIKE_REPORT_FACTOR = 6.0


class MicroLossTracker:
    """The micro-batch losses of one optimizer step, kept on the device until the step's single host transfer."""

    def __init__(self, grad_accum: int, device: torch.device, *, keep_batches: bool) -> None:
        self.grad_accum = int(grad_accum)
        self.keep_batches = bool(keep_batches)
        self._buf = torch.zeros(self.grad_accum, device=device, dtype=torch.float32)
        self.batches: list[tuple[torch.Tensor, torch.Tensor]] = []
        self.losses: list[float] | None = None

    def start_step(self) -> None:
        self.batches = []
        self.losses = None

    def record(
        self, micro_idx: int, loss: torch.Tensor, x: torch.Tensor, y: torch.Tensor, ce: torch.Tensor | None = None
    ) -> None:
        """Store the unscaled loss of micro-batch ``micro_idx`` (a device write, no host sync) and its inputs.

        With ``ce`` (the model's pure CE term) that is the value kept, so ``--micro-loss-guard`` bounds CE alone; a
        non-finite full ``loss`` still wins, so a fault in an auxiliary term marks the micro-batch as bad too.
        """
        full = loss.detach().float().reshape(())
        if ce is not None:
            full = torch.where(torch.isfinite(full), ce.detach().float().reshape(()).to(full.device), full)
        self._buf[micro_idx] = full
        if self.keep_batches:
            # Cloned: a loader may hand out the same device buffer again for the next micro-batch.
            self.batches.append((x.detach().clone(), y.detach().clone()))

    def release(self) -> None:
        """Drop the step's micro-batches (kept only until the step is accepted or diagnosed)."""
        self.batches = []

    def fetch(self) -> list[float]:
        """The step's micro-batch losses on the host (one small transfer)."""
        self.losses = [float(v) for v in self._buf.cpu().tolist()]
        return self.losses


def micro_loss_stats(losses: Sequence[float]) -> dict[str, Any]:
    """Count, extremes and the worst indices of one step's micro-batch losses (non-finite ones listed first)."""
    finite = [v for v in losses if math.isfinite(v)]
    bad = [i for i, v in enumerate(losses) if not math.isfinite(v)]
    order = sorted(range(len(losses)), key=lambda i: (math.isfinite(losses[i]), -losses[i] if math.isfinite(losses[i]) else 0.0))
    return {
        "micro_count": len(losses),
        "micro_nonfinite": len(bad),
        "micro_nonfinite_idx": bad[:16],
        "micro_loss_min": round(min(finite), 6) if finite else None,
        "micro_loss_max": round(max(finite), 6) if finite else None,
        "micro_loss_median": round(statistics.median(finite), 6) if finite else None,
        "micro_worst_idx": order[:4],
        "micro_worst_loss": [_json_float(losses[i]) for i in order[:4]],
    }


def micro_loss_guard_reason(losses: Sequence[float] | None, limit: float, step_label: int) -> str | None:
    """Why the step must be skipped for a finite but impossible micro-batch loss, or ``None``.

    ``limit`` <= 0 turns the guard off. A sensible limit sits above ``ln(vocab_size)`` (the loss of a uniform guess):
    a trained model cannot average worse than that over a whole micro-batch, so a higher value is corrupted arithmetic,
    not hard data.
    """
    if not losses or limit <= 0.0:
        return None
    worst_idx, worst = -1, -math.inf
    for i, v in enumerate(losses):
        if math.isfinite(v) and v > worst:
            worst_idx, worst = i, v
    if worst > limit:
        return (
            f"Implausible micro-batch loss ({worst:.4g} > --micro-loss-guard {limit:g}, micro-batch {worst_idx}) "
            f"at step {step_label}"
        )
    return None


class GradNormHistory:
    """Recent accepted gradient norms; says when a new one is a spike worth a per-parameter breakdown."""

    def __init__(self, window: int = 64, min_history: int = 8) -> None:
        self._hist: deque[float] = deque(maxlen=int(window))
        self.min_history = int(min_history)

    def median(self) -> float | None:
        return statistics.median(self._hist) if len(self._hist) >= self.min_history else None

    def spike_ratio(self, grad_norm: float) -> float | None:
        med = self.median()
        if med is None or med <= 0.0 or not math.isfinite(grad_norm):
            return None
        return grad_norm / med

    def accept(self, grad_norm: float) -> None:
        if math.isfinite(grad_norm):
            self._hist.append(float(grad_norm))


def _json_float(v: float) -> float | str:
    return round(v, 6) if math.isfinite(v) else str(v)


def capture_grad_norms(
    model: torch.nn.Module, *, only_ids: set[int] | frozenset[int] | None = None
) -> tuple[list[str], torch.Tensor] | None:
    """Per-parameter gradient norms as one device tensor, with no host sync. Call it BEFORE gradient clipping.

    ``clip_grad_norm_`` multiplies every gradient by ``max_norm / total_norm``: with a NaN total norm that turns
    every gradient into NaN, and with an Inf total norm it zeroes the finite ones. Anything read after the clip
    therefore blames all parameters, or none. A norm is non-finite exactly when its gradient holds a non-finite
    element (or overflows fp32), so the norm alone names the bad parameters.

    ``only_ids`` restricts the walk to those parameters (``id(param)``): the training loop passes its clip set, which
    leaves out a CPU-resident Engram table whose full-table norm would otherwise run on the host every step. The norm
    is taken in fp32 without an fp32 copy of the gradient.
    """
    try:
        names: list[str] = []
        norms: list[torch.Tensor] = []
        dev: torch.device | None = None
        for name, prm in model.named_parameters():
            g = prm.grad
            if g is None or (only_ids is not None and id(prm) not in only_ids):
                continue
            gd = g.detach()
            try:
                n = torch.linalg.vector_norm(gd, dtype=torch.float32 if gd.dtype != torch.float64 else None)
            except (RuntimeError, TypeError):  # a backend without the widened-accumulator path
                n = torch.linalg.vector_norm(gd.float())
            n = n.float().reshape(())
            dev = dev if dev is not None else n.device
            names.append(name)
            norms.append(n.to(dev))
        if not names:
            return None
        return names, torch.stack(norms)
    except Exception:  # noqa: BLE001 - runs every step under --nonfinite-diagnose; a report must not end the run
        return None


def grad_norm_breakdown(
    model: torch.nn.Module | None, top: int = 6, *, captured: tuple[list[str], torch.Tensor] | None = None
) -> dict[str, Any]:
    """Which parameters carry the gradient: the non-finite ones by name and the largest per-parameter norms.

    ``captured`` is ``capture_grad_norms``' result from before the clip (``grad_stats`` = "pre_clip"). Without it the
    current gradients are read (``grad_stats`` = "post_clip"): after a clip with a non-finite total norm those say
    nothing about where the fault was, so the per-parameter fields are then left out.
    """
    stage = "pre_clip"
    if captured is None:
        stage = "post_clip"
        captured = capture_grad_norms(model) if model is not None else None
    if captured is None:
        return {"grad_params": 0, "grad_stats": stage}
    names, norms_t = captured
    vals = [float(v) for v in norms_t.cpu().tolist()]
    nonfinite = [names[i] for i in range(len(names)) if not math.isfinite(vals[i])]
    rec: dict[str, Any] = {"grad_params": len(names), "grad_stats": stage, "grad_nonfinite_params": len(nonfinite)}
    if stage == "post_clip" and len(nonfinite) == len(names):
        rec["grad_note"] = "every gradient is non-finite after the clip: the clip spread a non-finite total norm"
        return rec
    finite_sq = sum(v * v for v in vals if math.isfinite(v))
    order = sorted(range(len(names)), key=lambda i: (math.isfinite(vals[i]), -vals[i] if math.isfinite(vals[i]) else 0.0))
    rec["grad_nonfinite_first"] = nonfinite[:8]
    rec["grad_top"] = [
        {
            "name": names[i],
            "norm": _json_float(vals[i]),
            "share": round(vals[i] * vals[i] / finite_sq, 4) if math.isfinite(vals[i]) and finite_sq > 0 else None,
        }
        for i in order[:top]
    ]
    return rec


def param_health(model: torch.nn.Module) -> dict[str, Any]:
    """Non-finite parameter elements and the largest absolute weight (a corrupted weight shows here, not in the data)."""
    names: list[str] = []
    amax: list[torch.Tensor] = []
    bad: list[torch.Tensor] = []
    for name, prm in model.named_parameters():
        if prm.numel() == 0 or not prm.is_floating_point():
            continue
        pf = prm.detach()
        fin = torch.isfinite(pf)
        names.append(name)
        bad.append((~fin).sum())
        amax.append(torch.where(fin, pf, torch.zeros_like(pf)).abs().max().float())
    if not names:
        return {"params": 0}
    dev = amax[0].device
    amax_v = torch.stack([a.to(dev) for a in amax]).cpu().tolist()
    bad_v = torch.stack([b.to(dev) for b in bad]).cpu().tolist()
    top = max(range(len(names)), key=lambda i: amax_v[i])
    nonfinite = [(names[i], int(bad_v[i])) for i in range(len(names)) if bad_v[i]]
    return {
        "params": len(names),
        "param_nonfinite_params": len(nonfinite),
        "param_nonfinite_first": [{"name": n, "elements": c} for n, c in nonfinite[:6]],
        "param_absmax": _json_float(amax_v[top]),
        "param_absmax_name": names[top],
    }


def _first_tensor(obj: Any) -> torch.Tensor | None:
    if isinstance(obj, torch.Tensor):
        return obj
    if isinstance(obj, (tuple, list)):
        for item in obj:
            t = _first_tensor(item)
            if t is not None:
                return t
    for attr in ("last_hidden_state", "hidden_states"):
        t = getattr(obj, attr, None)
        if isinstance(t, torch.Tensor):
            return t
    return None


def block_level_modules(model: torch.nn.Module) -> list[tuple[str, torch.nn.Module]]:
    """The modules whose outputs localise a fault without touching compiled code: the members of every
    ``nn.ModuleList`` directly under the backbone (the transformer blocks, compiled or not) and the backbone's other
    direct children (embedding, final norm). Hooks on these fire in ``nn.Module.__call__``, outside any compiled
    ``forward``, so adding and removing them never triggers a recompile.
    """
    backbone = getattr(model, "model", None)
    if not isinstance(backbone, torch.nn.Module):
        backbone = model
    out: list[tuple[str, torch.nn.Module]] = []
    for name, child in backbone.named_children():
        if isinstance(child, torch.nn.ModuleList):
            out.extend((f"{name}.{i}", blk) for i, blk in enumerate(child))
        else:
            out.append((name, child))
    return out


def _tensor_stat(t: torch.Tensor) -> torch.Tensor:
    """``[non-finite count, largest finite absolute value]`` of ``t`` as a device tensor (no host sync)."""
    td = t.detach()
    fin = torch.isfinite(td)
    amax = torch.where(fin, td, torch.zeros_like(td)).abs().max().float() if td.numel() else td.new_zeros((), dtype=torch.float32)
    return torch.stack([(~fin).sum().float(), amax])


def reference_ce(hidden: torch.Tensor, lm_weight: torch.Tensor, labels: torch.Tensor, chunk: int = 512) -> dict[str, Any]:
    """Plain fp32 next-token CE from the final hidden state ``[B, T, D]``, plus the logit extremes.

    It applies no logit softcap and no auxiliary term (z-loss, MTP, MoE), so on a model that uses those it is a
    reference for the CE term only, not for the composite training loss.

    ``labels`` follow the training convention: position ``t`` is supervised by ``labels[:, t + 1]`` and ``-100`` is
    ignored. Used only to tell a fault in the training loss path (the result here is finite and ordinary) from one
    upstream of it (the hidden state itself is bad).
    """
    with torch.no_grad():
        h = hidden.detach()[:, :-1, :].reshape(-1, hidden.shape[-1]).float()
        y = labels[:, 1:].reshape(-1).to(h.device)
        w = lm_weight.detach().float()
        total = torch.zeros((), device=h.device, dtype=torch.float64)
        bad = torch.zeros((), device=h.device, dtype=torch.float32)
        lo = torch.full((), math.inf, device=h.device)
        hi = torch.full((), -math.inf, device=h.device)
        for start in range(0, h.shape[0], chunk):
            logits = F.linear(h[start : start + chunk], w)
            bad = bad + (~torch.isfinite(logits)).sum().float()
            lo = torch.minimum(lo, logits.min())
            hi = torch.maximum(hi, logits.max())
            total = total + F.cross_entropy(logits, y[start : start + chunk], ignore_index=-100, reduction="sum").double()
        valid = (y != -100).sum().clamp(min=1)
        vals = torch.stack([(total / valid).float(), bad, lo.float(), hi.float()]).cpu().tolist()
    return {
        "ref_fp32_ce": _json_float(vals[0]),
        "ref_logits_nonfinite": int(vals[1]) if math.isfinite(vals[1]) else str(vals[1]),
        "ref_logit_min": _json_float(vals[2]),
        "ref_logit_max": _json_float(vals[3]),
    }


def replay_micro_batch(
    model: torch.nn.Module,
    forward_loss: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    x: torch.Tensor,
    y: torch.Tensor,
    *,
    plain_replays: int = 2,
    with_hooks: bool = True,
) -> dict[str, Any]:
    """Run one micro-batch again with the current weights: ``plain_replays`` times as training does, then once with
    block-level hooks that record where a non-finite or huge value first appears and an fp32 reference loss."""
    rec: dict[str, Any] = {}
    losses: list[float | str] = []
    for _ in range(max(0, int(plain_replays))):
        losses.append(_json_float(float(forward_loss(x, y).detach().float().cpu())))
    rec["replay_loss"] = losses
    if not with_hooks:
        # Whole-model compile puts the blocks inside the compiled graph, where a hook would force a recompile.
        return rec

    stats: list[tuple[str, torch.Tensor]] = []
    last_hidden: list[torch.Tensor] = []  # the final norm's output when the backbone has a child named "norm"
    norm_seen: list[bool] = []
    handles = []

    def _make_hook(label: str):
        def _hook(_mod, _inp, output):
            t = _first_tensor(output)
            if t is not None and t.is_floating_point():
                stats.append((label, _tensor_stat(t)))
                if t.ndim == 3 and (label == "norm" or not norm_seen):
                    last_hidden[:] = [t.detach()]
                    if label == "norm":
                        norm_seen[:] = [True]

        return _hook

    try:
        for label, mod in block_level_modules(model):
            handles.append(mod.register_forward_hook(_make_hook(label)))
        hooked_loss = forward_loss(x, y)
        rec["hooked_loss"] = _json_float(float(hooked_loss.detach().float().cpu()))
        del hooked_loss  # frees the replay's autograd graph before the fp32 reference below allocates
    finally:
        for hnd in handles:
            hnd.remove()

    if stats:
        table = torch.stack([s for _, s in stats]).cpu().tolist()
        first_bad = next(
            (i for i, (nbad, amax) in enumerate(table) if nbad > 0 or not math.isfinite(amax) or amax > HUGE_ABS), None
        )
        rec["hooked_modules"] = len(table)
        rec["first_bad_module"] = stats[first_bad][0] if first_bad is not None else None
        if first_bad is not None:
            rec["first_bad_stat"] = {"nonfinite": int(table[first_bad][0]), "absmax": _json_float(table[first_bad][1])}
        top = max(range(len(table)), key=lambda i: table[i][1] if math.isfinite(table[i][1]) else math.inf)
        rec["module_absmax"] = {"name": stats[top][0], "absmax": _json_float(table[top][1])}
        rec["final_hidden_absmax"] = _json_float(table[-1][1])
    lm_head = getattr(model, "lm_head", None)
    lm_weight = getattr(lm_head, "weight", None)
    if last_hidden and isinstance(lm_weight, torch.Tensor) and last_hidden[0].shape[-1] == lm_weight.shape[-1]:
        rec.update(reference_ce(last_hidden[0], lm_weight, y))
    return rec


def diagnose_step(
    *,
    model: torch.nn.Module,
    forward_loss: Callable[[torch.Tensor, torch.Tensor], torch.Tensor] | None,
    tracker: MicroLossTracker | None,
    step_label: int,
    reason: str,
    grad_norm: float,
    out_dir: Path | None,
    micro_loss_limit: float = 0.0,
    max_replays: int = 2,
    grad_norms: tuple[list[str], torch.Tensor] | None = None,
    hooked_replay: bool = True,
) -> dict[str, Any]:
    """Everything worth knowing about a step that is about to be skipped, as JSON-ready fields. Never raises."""
    t0 = time.perf_counter()
    rec: dict[str, Any] = {"reason": reason, "grad_norm": _json_float(grad_norm)}
    losses = tracker.losses if tracker is not None else None
    bad_idx: list[int] = []
    try:
        if losses:
            rec.update(micro_loss_stats(losses))
            bad_idx = [i for i, v in enumerate(losses) if not math.isfinite(v)]
            if micro_loss_limit > 0.0:
                bad_idx += [i for i, v in enumerate(losses) if math.isfinite(v) and v > micro_loss_limit]
    except Exception as exc:  # noqa: BLE001 - diagnostics must not end the run
        rec["micro_error"] = f"{type(exc).__name__}: {exc}"
    for label, fn in (
        ("grad", lambda m: grad_norm_breakdown(m, captured=grad_norms)),
        ("param", param_health),
    ):
        try:
            rec.update(fn(model))
        except Exception as exc:  # noqa: BLE001
            rec[f"{label}_error"] = f"{type(exc).__name__}: {exc}"

    batches = tracker.batches if tracker is not None else []
    replays: list[dict[str, Any]] = []
    if forward_loss is not None and batches and bad_idx:
        for idx in bad_idx[: max(0, int(max_replays))]:
            if idx >= len(batches):
                continue
            entry: dict[str, Any] = {"micro_idx": idx, "train_loss": _json_float(losses[idx]) if losses else None}
            failed = False
            try:
                x, y = batches[idx]
                entry.update(replay_micro_batch(model, forward_loss, x, y, with_hooks=hooked_replay))
            except Exception as exc:  # noqa: BLE001
                entry["replay_error"] = f"{type(exc).__name__}: {str(exc)[:300]}"
                failed = True
            if failed and torch.cuda.is_available():
                # Outside the except block: inside it the traceback still pins the tensors of the failed replay.
                torch.cuda.empty_cache()
            replays.append(entry)
    rec["replays"] = replays
    if replays:
        seen = [v for e in replays for v in e.get("replay_loss", [])]
        if seen:
            rec["replay_all_finite"] = all(isinstance(v, float) for v in seen)

    if out_dir is not None and batches and bad_idx:
        try:
            stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
            path = Path(out_dir) / f"nonfinite_diag_step{int(step_label)}_{stamp}.pt"
            keep = [i for i in bad_idx[:4] if i < len(batches)]
            torch.save(
                {
                    "step": int(step_label),
                    "reason": reason,
                    "micro_losses": list(losses or []),
                    "micro_idx": keep,
                    "x": [batches[i][0].cpu() for i in keep],
                    "y": [batches[i][1].cpu() for i in keep],
                },
                path,
            )
            rec["dump"] = path.name
        except Exception as exc:  # noqa: BLE001
            rec["dump_error"] = f"{type(exc).__name__}: {exc}"
    rec["diag_seconds"] = round(time.perf_counter() - t0, 2)
    return rec


def micro_loss_fields(losses: Sequence[float] | None) -> dict[str, Any]:
    """``micro_loss_min`` / ``micro_loss_max`` for a train event (finite values only; empty when there are none)."""
    finite = [v for v in (losses or []) if math.isfinite(v)]
    if not finite:
        return {}
    return {"micro_loss_min": round(min(finite), 6), "micro_loss_max": round(max(finite), 6)}
