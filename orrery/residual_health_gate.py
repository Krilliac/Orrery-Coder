"""Layer B — Forward-Pass Residual Health & Contradiction Gate (Active Self-Repair).

Zero-initialized (`ZeroInitLinear`, exact 0.0 step-0 warm-start diff) sentinel modules
that attach to chosen trunk layers (default L10 / L15 / L19 on 20-layer Orrery 1B, or
scaled indices on smaller models) without modifying base Stage 1 / Stage 2 checkpoints.

Monitors three strictly causal, real internal fault signals:
  1. Hidden-state RMS norm spike & per-channel excess kurtosis spike (activation outliers
     or FP8/INT4 quantization blow-ups, including single-channel spikes up to full FP32/BF16
     range without overflow, upstream blow-ups, and non-finite NaN/Inf recovery).
  2. Repetition-loop / hidden-state attractor collapse (sliding causal cosine similarity
     against recent hidden states over lags `1..window_size`, plus logit entropy & periodic
     n-gram loop detection in `generate_with_health_repair`).
  3. Contradiction / belief-update conflict (`surprise_norm` from `UpdateAwareDeltaCell`,
     normalized against a strictly causal calibrated healthy surprise baseline EMA so clean
     tokens incur zero false triggers).

Two complementary operating modes:
  - **Stage 3.5 Learned Repair (training, `runtime_repair=False`):** passes `[norm(h), fault_features]`
    through a compact gated MLP ending in `ZeroInitLinear` -> exact `0.0` step-0 logit diff,
    strictly causal across tokens, exact `forward` == `forward_step` streaming parity, and
    finite autograd across all parameters.
  - **Runtime Self-Repair (inference, `runtime_repair=True`):** bit-for-bit `0.0` no-op on
    healthy tokens; when a fault crosses threshold, surgically repairs ONLY anomalous tokens:
      (a) NaN/Inf fallback + channel-outlier & inverse-severity radial-RMS clamping,
      (b) positive-projection subspace orthogonalization away from the repeating attractor,
      (c) `needs_refinement` trigger (executes a bounded extra FFN refinement pass on triggered
          tokens only when wired via `ResidualHealthGraft`), and
      (d) `generate_with_health_repair`: latent backtracking that rolls back repeating tokens
          and re-samples with targeted penalty on the looping token subspace + elevated temperature.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from orrery.delta_core import DeltaRMSNorm, ZeroInitLinear
from orrery.update_aware_state import DeltaCellState, UpdateAwareDeltaCell


# ---------------------------------------------------------------------------
# Configuration & Telemetry Data Structures
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ResidualHealthConfig:
    """Thresholds and architecture knobs for `ResidualHealthGate` and `ResidualHealthGraft`."""

    hidden_size: int
    gate_rank: int = 32
    layer_indices: tuple[int, ...] | None = None
    # Outlier detection (RMS ratio vs causal baseline & per-channel excess kurtosis)
    norm_spike_ratio: float = 3.0
    kurtosis_threshold: float = 25.0
    channel_clip_sigma: float = 6.0
    baseline_ema_decay: float = 0.95
    init_baseline_rms: float = 1.0
    # Repetition-loop detection (causal sliding cosine window)
    loop_window: int = 16
    loop_cos_threshold: float = 0.94
    loop_min_consecutive: int = 3
    loop_damp_strength: float = 0.65
    # Contradiction signal from UpdateAwareDeltaCell (ratio vs calibrated causal baseline)
    contradiction_threshold: float = 2.5
    init_baseline_surprise: float = 1.0
    # Refinement & repair controls
    runtime_repair: bool = False
    max_refinement_passes: int = 1
    refinement_blend: float = 0.35
    eps: float = 1e-6

    def __post_init__(self) -> None:
        if self.hidden_size < 4:
            raise ValueError(f"hidden_size must be >= 4, got {self.hidden_size}")
        if self.gate_rank < 1:
            raise ValueError(f"gate_rank must be >= 1, got {self.gate_rank}")
        if not math.isfinite(self.norm_spike_ratio) or self.norm_spike_ratio <= 1.0:
            raise ValueError(f"norm_spike_ratio must be finite and > 1.0, got {self.norm_spike_ratio}")
        if not math.isfinite(self.kurtosis_threshold) or self.kurtosis_threshold <= 0.0:
            raise ValueError(f"kurtosis_threshold must be finite and > 0.0, got {self.kurtosis_threshold}")
        if not math.isfinite(self.channel_clip_sigma) or self.channel_clip_sigma <= 1.0:
            raise ValueError(f"channel_clip_sigma must be finite and > 1.0, got {self.channel_clip_sigma}")
        if not (0.0 <= self.baseline_ema_decay < 1.0):
            raise ValueError(f"baseline_ema_decay must be in [0, 1), got {self.baseline_ema_decay}")
        if not math.isfinite(self.init_baseline_rms) or self.init_baseline_rms <= 0.0:
            raise ValueError(f"init_baseline_rms must be finite and > 0, got {self.init_baseline_rms}")
        if self.loop_window < 1:
            raise ValueError(f"loop_window must be >= 1, got {self.loop_window}")
        if not (0.0 < self.loop_cos_threshold <= 1.0):
            raise ValueError(f"loop_cos_threshold must be in (0, 1], got {self.loop_cos_threshold}")
        if self.loop_min_consecutive < 1:
            raise ValueError(f"loop_min_consecutive must be >= 1, got {self.loop_min_consecutive}")
        if not (0.0 <= self.loop_damp_strength <= 1.0):
            raise ValueError(f"loop_damp_strength must be in [0, 1], got {self.loop_damp_strength}")
        if not math.isfinite(self.contradiction_threshold) or self.contradiction_threshold <= 1.0:
            raise ValueError(f"contradiction_threshold must be finite and > 1.0, got {self.contradiction_threshold}")
        if not math.isfinite(self.init_baseline_surprise) or self.init_baseline_surprise <= 0.0:
            raise ValueError(f"init_baseline_surprise must be finite and > 0, got {self.init_baseline_surprise}")
        if self.max_refinement_passes < 0:
            raise ValueError(f"max_refinement_passes must be >= 0, got {self.max_refinement_passes}")
        if not (0.0 <= self.refinement_blend <= 1.0):
            raise ValueError(f"refinement_blend must be in [0, 1], got {self.refinement_blend}")
        if not math.isfinite(self.eps) or self.eps <= 0.0:
            raise ValueError(f"eps must be finite and > 0.0, got {self.eps}")


def resolve_sentinel_layers(num_trunk_layers: int, explicit: Sequence[int] | None = None) -> tuple[int, ...]:
    """Resolve sentinel layer indices (defaults to L10/L15/L19 on 20-layer Orrery 1B)."""
    if num_trunk_layers < 1:
        raise ValueError(f"num_trunk_layers must be >= 1, got {num_trunk_layers}")
    if explicit is not None:
        if len(explicit) == 0:
            raise ValueError("explicit layer_indices cannot be empty")
        out: list[int] = []
        for idx in explicit:
            iv = int(idx)
            if iv < 0:
                iv = num_trunk_layers + iv
            if iv < 0 or iv >= num_trunk_layers:
                raise ValueError(f"layer index {idx} out of bounds for num_trunk_layers={num_trunk_layers}")
            if iv not in out:
                out.append(iv)
        return tuple(sorted(out))
    if num_trunk_layers == 20:
        return (10, 15, 19)
    cands = [
        min(num_trunk_layers - 1, max(0, int(round(0.50 * num_trunk_layers)))),
        min(num_trunk_layers - 1, max(0, int(round(0.75 * num_trunk_layers)))),
        num_trunk_layers - 1,
    ]
    return tuple(sorted(set(cands)))


@dataclass
class HealthGateState:
    """Strictly causal streaming state for a single `ResidualHealthGate`."""

    baseline_rms: torch.Tensor       # [B] FP32 running healthy RMS norm
    baseline_surprise: torch.Tensor  # [B] FP32 running healthy surprise baseline
    ring_unit_h: torch.Tensor        # [B, W, D] FP32 ring buffer of L2-normalized hidden states
    ring_len: int                    # number of valid entries in ring_unit_h (0..W)
    ring_pos: int                    # next write index in [0, W)
    consec_loop: torch.Tensor        # [B] int64 consecutive high-similarity steps
    steps: int = 0


@dataclass
class HealthTelemetry:
    """Per-token fault diagnostics returned by `ResidualHealthGate`."""

    rms: torch.Tensor                     # [B, T]
    baseline_rms: torch.Tensor            # [B, T] strictly causal pre-token baseline RMS
    norm_ratio: torch.Tensor              # [B, T]
    excess_kurtosis: torch.Tensor         # [B, T]
    loop_cosine: torch.Tensor             # [B, T]
    contradiction_score: torch.Tensor     # [B, T] raw surprise scalar
    contradiction_ratio: torch.Tensor     # [B, T] surprise / causal baseline_surprise
    outlier_triggered: torch.Tensor       # [B, T] bool
    loop_triggered: torch.Tensor          # [B, T] bool
    contradiction_triggered: torch.Tensor # [B, T] bool
    nonfinite_triggered: torch.Tensor     # [B, T] bool
    needs_refinement: torch.Tensor        # [B, T] bool
    repair_applied: torch.Tensor          # [B, T] bool


# ---------------------------------------------------------------------------
# Pure Signal Helpers (Strictly Per-Token along dim=-1, Overflow-Safe)
# ---------------------------------------------------------------------------


def compute_rms_and_excess_kurtosis(
    h: torch.Tensor, *, eps: float = 1e-6
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute overflow-safe per-token `(rms, excess_kurtosis, has_nonfinite)` strictly along `dim=-1`.

    Pre-scales by per-token `abs_max` before squaring or raising to the 4th power so finite FP32/BF16
    spikes up to `~3.4e38` never overflow into `inf / inf = NaN`.
    """
    hf = h.float()
    nonfinite = ~torch.isfinite(hf).all(dim=-1)
    safe = torch.where(torch.isfinite(hf), hf, torch.zeros_like(hf))

    scale = safe.abs().amax(dim=-1, keepdim=True).clamp_min(1.0)
    scaled = safe / scale  # strictly in [-1, 1]
    scale_s = scale.squeeze(-1)
    sqrt_eps_scaled = math.sqrt(eps) / scale_s
    scaled_eps = sqrt_eps_scaled * sqrt_eps_scaled

    rms = scale_s * torch.sqrt(scaled.pow(2).mean(dim=-1) + scaled_eps)

    mean = scaled.mean(dim=-1, keepdim=True)
    centered = scaled - mean  # strictly in [-2, 2]
    var_scaled = centered.pow(2).mean(dim=-1).clamp_min(eps)
    m4_scaled = centered.pow(4).mean(dim=-1)
    excess_kurt = (m4_scaled / (var_scaled * var_scaled)) - 3.0
    excess_kurt = torch.nan_to_num(excess_kurt, nan=0.0, posinf=1e6, neginf=-3.0)
    return rms, excess_kurt, nonfinite


def _true_rms_no_eps(h: torch.Tensor) -> torch.Tensor:
    """Overflow-safe un-epsiloned per-token RMS along `dim=-1` (for zero-vector loop gating)."""
    hf = h.float()
    safe = torch.where(torch.isfinite(hf), hf, torch.zeros_like(hf))
    scale = safe.abs().amax(dim=-1, keepdim=True).clamp_min(1e-30)
    scaled = safe / scale
    return scale.squeeze(-1) * torch.sqrt(scaled.pow(2).mean(dim=-1))


def _collapse_surprise(surprise_norm: torch.Tensor | None, bsz: int, seq_len: int, device: torch.device) -> torch.Tensor:
    """Normalize optional `UpdateAwareDeltaCell` `surprise_norm` into finite FP32 `[B, T]`."""
    if surprise_norm is None:
        return torch.zeros((bsz, seq_len), device=device, dtype=torch.float32)
    sf = surprise_norm.detach().to(device=device, dtype=torch.float32)
    sf = torch.nan_to_num(sf, nan=0.0, posinf=1e4, neginf=0.0)
    if sf.ndim == 1:
        if sf.shape[0] != bsz or seq_len != 1:
            raise ValueError(f"1D surprise_norm shape {tuple(sf.shape)} incompatible with (B={bsz}, T={seq_len})")
        return sf.unsqueeze(1)
    if sf.ndim == 2:
        if sf.shape == (bsz, seq_len):
            return sf
        if seq_len == 1 and sf.shape[0] == bsz:
            # [B, H] from UpdateAwareDeltaCell.forward_step
            return sf.amax(dim=-1, keepdim=True)
        raise ValueError(f"2D surprise_norm shape {tuple(sf.shape)} incompatible with (B={bsz}, T={seq_len})")
    if sf.ndim == 3:
        if sf.shape[0] != bsz or sf.shape[1] != seq_len:
            raise ValueError(f"3D surprise_norm shape {tuple(sf.shape)} incompatible with (B={bsz}, T={seq_len})")
        return sf.amax(dim=-1)
    raise ValueError(f"Unsupported surprise_norm rank {sf.ndim}; expected 1D, 2D, or 3D")


# ---------------------------------------------------------------------------
# Core Module: ResidualHealthGate
# ---------------------------------------------------------------------------


class ResidualHealthGate(nn.Module):
    """Zero-initialized residual health & contradiction sentinel for one trunk layer.

    At step 0 (`ZeroInitLinear` repair head + `runtime_repair=False`), `forward(h_out, h_in)`
    returns `h_out` with **exact `0.0` difference** (`torch.equal(out, h_out)` is `True`).
    """

    def __init__(self, config: ResidualHealthConfig) -> None:
        super().__init__()
        self.config = config
        d = int(config.hidden_size)
        r = int(config.gate_rank)

        self.norm = DeltaRMSNorm(d, eps=config.eps)
        # 4 fault telemetry features: [log1p(norm_ratio), log1p(relu(kurt)), loop_cos, log1p(contradiction_ratio)]
        self.fault_dim = 4
        self.fault_proj = nn.Linear(self.fault_dim, r, bias=True)
        self.hidden_down = nn.Linear(d, r, bias=False)
        self.repair_gate = nn.Linear(r, r, bias=True)
        # ZeroInitLinear guarantees EXACT 0.0 step-0 diff on warm-start!
        self.repair_up = ZeroInitLinear(r, d, bias=False)

        # Calibratable healthy baseline buffers (serialized in state_dict for checkpoints)
        self.register_buffer(
            "calibrated_rms",
            torch.tensor(float(config.init_baseline_rms), dtype=torch.float32),
            persistent=True,
        )
        self.register_buffer(
            "calibrated_surprise",
            torch.tensor(float(config.init_baseline_surprise), dtype=torch.float32),
            persistent=True,
        )
        self.reset_gate_parameters()

    def reset_gate_parameters(self) -> None:
        self.repair_up.reset_parameters()

    @torch.no_grad()
    def set_calibrated_rms(self, value: float) -> None:
        v = float(value)
        if not math.isfinite(v) or v <= 0.0:
            raise ValueError(f"calibrated_rms must be finite and > 0, got {value!r}")
        self.calibrated_rms.fill_(v)

    @torch.no_grad()
    def set_calibrated_surprise(self, value: float) -> None:
        v = float(value)
        if not math.isfinite(v) or v <= 0.0:
            raise ValueError(f"calibrated_surprise must be finite and > 0, got {value!r}")
        self.calibrated_surprise.fill_(v)

    def init_state(
        self,
        batch_size: int,
        *,
        device: torch.device | str | None = None,
    ) -> HealthGateState:
        dev = device if device is not None else self.calibrated_rms.device
        base_rms = torch.full((batch_size,), float(self.calibrated_rms.item()), device=dev, dtype=torch.float32)
        base_surp = torch.full((batch_size,), float(self.calibrated_surprise.item()), device=dev, dtype=torch.float32)
        ring = torch.zeros((batch_size, self.config.loop_window, self.config.hidden_size), device=dev, dtype=torch.float32)
        consec = torch.zeros((batch_size,), device=dev, dtype=torch.long)
        return HealthGateState(
            baseline_rms=base_rms,
            baseline_surprise=base_surp,
            ring_unit_h=ring,
            ring_len=0,
            ring_pos=0,
            consec_loop=consec,
            steps=0,
        )

    def _step_core(
        self,
        h_out_t: torch.Tensor,
        h_in_t: torch.Tensor | None,
        state: HealthGateState,
        surprise_t: torch.Tensor,
        runtime_repair: bool,
    ) -> tuple[torch.Tensor, HealthGateState, dict[str, torch.Tensor]]:
        """Single-token strictly causal step (`h_out_t`: `[B, D]`, `surprise_t`: `[B]`)."""
        cfg = self.config
        orig_dtype = h_out_t.dtype
        bsz, d = h_out_t.shape

        rms, excess_kurt, nonfinite = compute_rms_and_excess_kurtosis(h_out_t, eps=cfg.eps)
        true_rms = _true_rms_no_eps(h_out_t)
        base_rms = state.baseline_rms.clamp_min(cfg.eps)
        norm_ratio = torch.nan_to_num(rms / base_rms, nan=1e4, posinf=1e4, neginf=0.0)

        surprise_clean = torch.nan_to_num(surprise_t.float(), nan=0.0, posinf=1e4, neginf=0.0).clamp_min(0.0)
        base_surp = state.baseline_surprise.clamp_min(cfg.eps)
        contradiction_ratio = torch.nan_to_num(surprise_clean / base_surp, nan=0.0, posinf=1e4, neginf=0.0)

        # Overflow-safe unit direction for loop cosine against strictly past ring buffer
        h_out_f = h_out_t.float()
        h_safe = torch.where(torch.isfinite(h_out_f), h_out_f, torch.zeros_like(h_out_f))
        h_scale = h_safe.abs().amax(dim=-1, keepdim=True).clamp_min(1.0)
        unit_h = F.normalize(h_safe / h_scale, p=2, dim=-1, eps=cfg.eps)  # [B, D]

        if state.ring_len > 0:
            valid_ring = state.ring_unit_h[:, : state.ring_len, :]  # [B, L, D]
            sims = torch.einsum("bd,bld->bl", unit_h, valid_ring)  # [B, L]
            loop_cos, best_idx = sims.max(dim=-1)  # [B], [B]
            gather_idx = best_idx.view(bsz, 1, 1).expand(bsz, 1, d)
            attractor = valid_ring.gather(1, gather_idx).squeeze(1)  # [B, D]
        else:
            loop_cos = torch.zeros((bsz,), device=h_out_t.device, dtype=torch.float32)
            attractor = torch.zeros_like(unit_h)

        # Evaluate energy floor on true un-epsiloned RMS (not epsilon-floored rms >= 1e-3!)
        high_sim = (loop_cos >= cfg.loop_cos_threshold) & (true_rms > 1e-4) & (~nonfinite)
        next_consec = torch.where(high_sim, state.consec_loop + 1, torch.zeros_like(state.consec_loop))

        outlier_trig = nonfinite | (norm_ratio >= cfg.norm_spike_ratio) | (excess_kurt >= cfg.kurtosis_threshold)
        loop_trig = next_consec >= cfg.loop_min_consecutive
        contra_trig = (surprise_clean > 0.0) & (contradiction_ratio >= cfg.contradiction_threshold)
        needs_refine = outlier_trig | loop_trig | contra_trig

        # 1. Runtime deterministic surgical repair (bit-for-bit 0.0 no-op on healthy tokens or when disabled!)
        repaired_h = h_out_t
        repair_applied = torch.zeros((bsz,), device=h_out_t.device, dtype=torch.bool)
        if runtime_repair and bool((outlier_trig | loop_trig).any()):
            h_in_f = h_in_t.float() if h_in_t is not None else torch.zeros_like(h_out_f)
            h_in_safe = torch.where(torch.isfinite(h_in_f), h_in_f, torch.zeros_like(h_in_f))
            # If an upstream non-sentinel layer already blew up h_in, radially cap h_in_safe too.
            rms_cap = (cfg.norm_spike_ratio * base_rms).unsqueeze(-1)
            in_rms_true = _true_rms_no_eps(h_in_safe).unsqueeze(-1).clamp_min(cfg.eps)
            h_in_bounded = torch.where(
                (in_rms_true > rms_cap) & outlier_trig.unsqueeze(-1),
                h_in_safe * (rms_cap / in_rms_true),
                h_in_safe,
            )
            delta = torch.where(torch.isfinite(h_out_f), h_out_f - h_in_safe, torch.zeros_like(h_out_f))

            # (a) Outlier clamping: channel soft-clip (fixes kurtosis spike) + inverse-severity radial RMS cap
            if bool(outlier_trig.any()):
                out_mask = outlier_trig.unsqueeze(-1)  # [B, 1]
                chan_cap = (cfg.channel_clip_sigma * base_rms).unsqueeze(-1)
                delta_chan_clamped = chan_cap * torch.tanh(delta / chan_cap.clamp_min(cfg.eps))
                delta = torch.where(out_mask, delta_chan_clamped, delta)

                cand = h_in_bounded + delta
                cand_rms = _true_rms_no_eps(cand).unsqueeze(-1)
                excess = (cand_rms > rms_cap) & out_mask
                in_rms = _true_rms_no_eps(h_in_bounded).unsqueeze(-1)
                allowed_delta_rms = (rms_cap - in_rms).clamp_min(0.05 * base_rms.unsqueeze(-1))
                delta_rms = _true_rms_no_eps(delta).unsqueeze(-1).clamp_min(cfg.eps)
                radial_scale = (allowed_delta_rms / delta_rms).clamp(max=1.0)
                severity_trust = (cfg.norm_spike_ratio / norm_ratio.clamp_min(cfg.norm_spike_ratio)).unsqueeze(-1)
                delta = torch.where(excess, delta * (radial_scale * severity_trust), delta)

            # (b) Loop subspace orthogonalization: dampen only POSITIVE projection along the repeating attractor
            # (clamping dot >= 0 prevents pushing an already-escaping delta back into the loop).
            if bool(loop_trig.any()) and cfg.loop_damp_strength > 0.0:
                loop_mask = loop_trig.unsqueeze(-1)
                proj_coef = (delta * attractor).sum(dim=-1, keepdim=True).clamp_min(0.0)
                delta_orth = delta - float(cfg.loop_damp_strength) * proj_coef * attractor
                delta = torch.where(loop_mask, delta_orth, delta)

            cand_out = (h_in_bounded + delta).to(orig_dtype)
            active_any = (outlier_trig | loop_trig).unsqueeze(-1)
            repaired_h = torch.where(active_any, cand_out, h_out_t)
            repair_applied = outlier_trig | loop_trig

        # 2. Learned differentiable repair path (exact 0.0 at init via ZeroInitLinear!)
        # Cast to gate weight dtype and scale huge inputs safely so FP32 gates compose cleanly with BF16/FP16 trunks.
        gate_dtype = self.hidden_down.weight.dtype
        mlp_in_h = repaired_h if not bool(nonfinite.any()) else torch.where(
            torch.isfinite(repaired_h), repaired_h, torch.zeros_like(repaired_h)
        )
        # Pre-scale huge finite inputs before DeltaRMSNorm so squaring inside RMSNorm never overflows FP32.
        mlp_f = mlp_in_h.float()
        mlp_scale = mlp_f.abs().amax(dim=-1, keepdim=True).clamp_min(1.0)
        mlp_norm_in = (mlp_f / mlp_scale).to(gate_dtype)

        fault_feats = torch.stack(
            [
                torch.log1p(norm_ratio.clamp(min=0.0, max=1e4)),
                torch.log1p(F.relu(excess_kurt).clamp(max=1e6)),
                torch.nan_to_num(loop_cos, nan=0.0, posinf=1.0, neginf=-1.0).clamp(min=-1.0, max=1.0),
                torch.log1p(contradiction_ratio.clamp(min=0.0, max=1e4)),
            ],
            dim=-1,
        )
        fault_feats = torch.nan_to_num(fault_feats, nan=0.0, posinf=10.0, neginf=0.0).to(gate_dtype)  # [B, 4]
        z = F.silu(self.hidden_down(self.norm(mlp_norm_in)) + self.fault_proj(fault_feats))
        z = z * torch.sigmoid(self.repair_gate(z))
        learned_delta = self.repair_up(z).to(orig_dtype)
        out_t = repaired_h + learned_delta

        # 3. Update strictly causal streaming state (do NOT pollute baselines with outlier/contradiction spikes!)
        with torch.no_grad():
            healthy_rms = ~outlier_trig
            updated_rms = cfg.baseline_ema_decay * state.baseline_rms + (1.0 - cfg.baseline_ema_decay) * rms
            next_base_rms = torch.where(healthy_rms, updated_rms, state.baseline_rms)

            healthy_surp = (surprise_clean > 0.0) & (~contra_trig) & (~nonfinite)
            updated_surp = cfg.baseline_ema_decay * state.baseline_surprise + (1.0 - cfg.baseline_ema_decay) * surprise_clean
            next_base_surp = torch.where(healthy_surp, updated_surp, state.baseline_surprise)

            next_ring = state.ring_unit_h.clone()
            out_f = out_t.detach().float()
            out_safe = torch.where(torch.isfinite(out_f), out_f, torch.zeros_like(out_f))
            out_scale = out_safe.abs().amax(dim=-1, keepdim=True).clamp_min(1.0)
            stored_unit = F.normalize(out_safe / out_scale, p=2, dim=-1, eps=cfg.eps)
            next_ring[:, state.ring_pos, :] = stored_unit
            next_len = min(cfg.loop_window, state.ring_len + 1)
            next_pos = (state.ring_pos + 1) % cfg.loop_window

        next_state = HealthGateState(
            baseline_rms=next_base_rms,
            baseline_surprise=next_base_surp,
            ring_unit_h=next_ring,
            ring_len=next_len,
            ring_pos=next_pos,
            consec_loop=next_consec.detach(),
            steps=state.steps + 1,
        )
        step_tel = {
            "rms": rms.detach(),
            "baseline_rms": base_rms.detach(),
            "norm_ratio": norm_ratio.detach(),
            "excess_kurtosis": excess_kurt.detach(),
            "loop_cosine": loop_cos.detach(),
            "contradiction_score": surprise_clean.detach(),
            "contradiction_ratio": contradiction_ratio.detach(),
            "outlier_triggered": outlier_trig.detach(),
            "loop_triggered": loop_trig.detach(),
            "contradiction_triggered": contra_trig.detach(),
            "nonfinite_triggered": nonfinite.detach(),
            "needs_refinement": needs_refine.detach(),
            "repair_applied": repair_applied.detach(),
        }
        return out_t, next_state, step_tel

    def forward_step(
        self,
        h_out_t: torch.Tensor,
        h_in_t: torch.Tensor | None = None,
        state: HealthGateState | None = None,
        *,
        surprise_norm: torch.Tensor | None = None,
        runtime_repair: bool | None = None,
    ) -> tuple[torch.Tensor, HealthGateState, dict[str, torch.Tensor]]:
        """Single-token streaming forward step (`h_out_t`: `[B, D]`)."""
        if h_out_t.ndim != 2:
            raise ValueError(f"Expected 2D [B, D] tensor, got shape {tuple(h_out_t.shape)}")
        if h_in_t is not None and h_in_t.shape != h_out_t.shape:
            raise ValueError(f"h_in_t shape {tuple(h_in_t.shape)} != h_out_t shape {tuple(h_out_t.shape)}")
        bsz = h_out_t.shape[0]
        cur = state if state is not None else self.init_state(bsz, device=h_out_t.device)
        surp = _collapse_surprise(surprise_norm, bsz, 1, h_out_t.device).squeeze(1)
        do_repair = self.config.runtime_repair if runtime_repair is None else bool(runtime_repair)
        return self._step_core(h_out_t, h_in_t, cur, surp, do_repair)

    def forward(
        self,
        h_out: torch.Tensor,
        h_in: torch.Tensor | None = None,
        state: HealthGateState | None = None,
        *,
        surprise_norm: torch.Tensor | None = None,
        runtime_repair: bool | None = None,
        return_state: bool = False,
        return_telemetry: bool = False,
    ) -> Any:
        """Full-sequence strictly causal forward (`h_out`: `[B, T, D]`). Exact parity with `forward_step`."""
        if h_out.ndim != 3:
            raise ValueError(f"Expected 3D [B, T, D] tensor, got shape {tuple(h_out.shape)}")
        if h_out.shape[1] < 1:
            raise ValueError(f"Sequence length T must be >= 1, got shape {tuple(h_out.shape)}")
        if h_in is not None and h_in.shape != h_out.shape:
            raise ValueError(f"h_in shape {tuple(h_in.shape)} != h_out shape {tuple(h_out.shape)}")
        bsz, seq_len, _ = h_out.shape
        cur = state if state is not None else self.init_state(bsz, device=h_out.device)
        surp = _collapse_surprise(surprise_norm, bsz, seq_len, h_out.device)
        do_repair = self.config.runtime_repair if runtime_repair is None else bool(runtime_repair)

        tels: list[dict[str, torch.Tensor]] = []
        if seq_len == 1:
            hin_0 = h_in[:, 0, :] if h_in is not None else None
            ot, cur, tel_0 = self.forward_step(
                h_out[:, 0, :],
                hin_0,
                cur,
                surprise_norm=surp[:, 0],
                runtime_repair=do_repair,
            )
            out_seq = ot.unsqueeze(1)
            if return_telemetry:
                tels.append(tel_0)
        else:
            outs: list[torch.Tensor] = []
            for t in range(seq_len):
                hin_t = h_in[:, t, :] if h_in is not None else None
                ot, cur, tel_t = self._step_core(h_out[:, t, :], hin_t, cur, surp[:, t], do_repair)
                outs.append(ot)
                if return_telemetry:
                    tels.append(tel_t)
            out_seq = torch.stack(outs, dim=1)
        if not return_state and not return_telemetry:
            return out_seq

        result: dict[str, Any] = {"output": out_seq}
        if return_state:
            result["state"] = cur
        if return_telemetry:
            result["telemetry"] = HealthTelemetry(
                rms=torch.stack([d["rms"] for d in tels], dim=1),
                baseline_rms=torch.stack([d["baseline_rms"] for d in tels], dim=1),
                norm_ratio=torch.stack([d["norm_ratio"] for d in tels], dim=1),
                excess_kurtosis=torch.stack([d["excess_kurtosis"] for d in tels], dim=1),
                loop_cosine=torch.stack([d["loop_cosine"] for d in tels], dim=1),
                contradiction_score=torch.stack([d["contradiction_score"] for d in tels], dim=1),
                contradiction_ratio=torch.stack([d["contradiction_ratio"] for d in tels], dim=1),
                outlier_triggered=torch.stack([d["outlier_triggered"] for d in tels], dim=1),
                loop_triggered=torch.stack([d["loop_triggered"] for d in tels], dim=1),
                contradiction_triggered=torch.stack([d["contradiction_triggered"] for d in tels], dim=1),
                nonfinite_triggered=torch.stack([d["nonfinite_triggered"] for d in tels], dim=1),
                needs_refinement=torch.stack([d["needs_refinement"] for d in tels], dim=1),
                repair_applied=torch.stack([d["repair_applied"] for d in tels], dim=1),
            )
        return result


# ---------------------------------------------------------------------------
# Non-Invasive Graft Onto Any Pretrained OrreryForCausalLM (L10 / L15 / L19)
# ---------------------------------------------------------------------------


class ResidualHealthGraft(nn.Module):
    """Attach zero-init `ResidualHealthGate` sentinels + optional `UpdateAwareDeltaCell` onto an `OrreryForCausalLM`.

    Uses reversible PyTorch forward hooks on `model.model.trunk[layer_idx]` so Stage 1 / Stage 2
    checkpoints require ZERO structural edits, preserve exact `0.0` step-0 warm-start logit diff,
    and can optionally run a bounded extra FFN refinement pass on triggered tokens only.
    When `attach_delta_cell=True`, call `calibrate_baselines(model, clean_batches)` before enabling
    `runtime_repair=True` so per-layer RMS and surprise thresholds match the target checkpoint.
    """

    def __init__(
        self,
        config: ResidualHealthConfig,
        num_trunk_layers: int,
        *,
        attach_delta_cell: bool = False,
        delta_cell_heads: int = 8,
        delta_cell_head_dim: int = 64,
    ) -> None:
        super().__init__()
        self.config = config
        self.num_trunk_layers = int(num_trunk_layers)
        self.layer_indices = resolve_sentinel_layers(self.num_trunk_layers, config.layer_indices)
        self.gates = nn.ModuleDict(
            {str(idx): ResidualHealthGate(config) for idx in self.layer_indices}
        )
        self.delta_cell: UpdateAwareDeltaCell | None = (
            UpdateAwareDeltaCell(
                hidden_size=config.hidden_size,
                num_heads=delta_cell_heads,
                head_dim=delta_cell_head_dim,
            )
            if attach_delta_cell
            else None
        )
        if attach_delta_cell and config.init_baseline_surprise == 1.0:
            # Scale default uncalibrated surprise baseline with sqrt(head_dim) to match cold-start ||v_t||_2
            default_surp = max(1.0, math.sqrt(float(delta_cell_head_dim)))
            for g in self.gates.values():
                g.set_calibrated_surprise(default_surp)
        # Zero-init residual projection for bounded extra refinement passes (0.0 at warm-start!)
        self.refinement_proj = ZeroInitLinear(config.hidden_size, config.hidden_size, bias=False)

        self._handles: list[Any] = []
        self._attached_model: nn.Module | None = None
        self._streaming: bool = False
        self._gate_states: dict[int, HealthGateState] = {}
        self._delta_state: DeltaCellState | None = None
        self._last_surprise: torch.Tensor | None = None
        self.last_telemetry: dict[int, HealthTelemetry] = {}
        self.refinement_passes_executed: int = 0
        self._runtime_repair_override: bool | None = None
        self._in_refinement: bool = False

    def reset_streaming_state(self) -> None:
        """Clear per-sequence streaming states and telemetry buffers."""
        self._gate_states.clear()
        self._delta_state = None
        self._last_surprise = None
        self.last_telemetry.clear()
        self.refinement_passes_executed = 0

    def set_runtime_repair(self, enabled: bool | None) -> None:
        self._runtime_repair_override = None if enabled is None else bool(enabled)

    def set_streaming(self, enabled: bool) -> None:
        """When True, preserve causal states across incremental KV-cached decode steps."""
        self._streaming = bool(enabled)
        if not enabled:
            self.reset_streaming_state()

    @torch.no_grad()
    def calibrate_baselines(self, model: nn.Module, sample_batches: Sequence[torch.Tensor]) -> dict[int, float]:
        """Measure clean token-weighted RMS and surprise in eval mode, restoring runtime state."""
        previous_model = self._attached_model
        previous_override = self._runtime_repair_override
        previous_streaming = self._streaming
        previous_states = dict(self._gate_states)
        previous_delta = self._delta_state
        previous_surprise = self._last_surprise
        previous_telemetry = dict(self.last_telemetry)
        previous_refinements = self.refinement_passes_executed
        previous_in_refinement = self._in_refinement
        training_flags = [(module, module.training) for module in (*model.modules(), *self.modules())]
        rms_sums = {idx: 0.0 for idx in self.layer_indices}
        rms_counts = {idx: 0 for idx in self.layer_indices}
        surprise_maxima = {idx: 0.0 for idx in self.layer_indices}
        try:
            if previous_model is not model:
                self.attach(model)
            self.set_runtime_repair(False)
            self.set_streaming(False)
            self._in_refinement = False
            model.eval()
            self.eval()
            for ids in sample_batches:
                self.reset_streaming_state()
                model(input_ids=ids, use_cache=False)
                for idx in self.layer_indices:
                    tel = self.last_telemetry.get(idx)
                    if tel is None:
                        raise ValueError(f"Calibration did not visit sentinel layer {idx}")
                    if not bool(torch.isfinite(tel.rms).all()) or not bool(torch.isfinite(tel.contradiction_score).all()):
                        raise ValueError(f"Non-finite clean calibration telemetry at layer {idx}")
                    rms_sums[idx] += float(tel.rms.double().sum().item())
                    rms_counts[idx] += int(tel.rms.numel())
                    surprise_maxima[idx] = max(surprise_maxima[idx], float(tel.contradiction_score.max().item()))
            if any(count == 0 for count in rms_counts.values()):
                raise ValueError("Calibration requires at least one non-empty clean batch")
            calibrated = {idx: max(1e-3, rms_sums[idx] / rms_counts[idx]) for idx in self.layer_indices}
            for idx in self.layer_indices:
                self.gates[str(idx)].set_calibrated_rms(calibrated[idx])
                if surprise_maxima[idx] > 0.0:
                    self.gates[str(idx)].set_calibrated_surprise(max(1e-3, surprise_maxima[idx]))
            return calibrated
        finally:
            try:
                if self._attached_model is not previous_model:
                    self.detach()
                    if previous_model is not None:
                        self.attach(previous_model)
            finally:
                self._runtime_repair_override = previous_override
                self._streaming = previous_streaming
                self._gate_states = previous_states
                self._delta_state = previous_delta
                self._last_surprise = previous_surprise
                self.last_telemetry = previous_telemetry
                self.refinement_passes_executed = previous_refinements
                self._in_refinement = previous_in_refinement
                for module, training in training_flags:
                    module.training = training

    def attach(self, model: nn.Module) -> "ResidualHealthGraft":
        """Register forward hooks onto `model.model.trunk[layer_idx]`."""
        if self._handles:
            self.detach()
        trunk = getattr(getattr(model, "model", None), "trunk", None)
        if trunk is None:
            raise ValueError("Expected an OrreryForCausalLM-like model with `model.model.trunk`")
        if len(trunk) != self.num_trunk_layers:
            raise ValueError(
                f"Graft built for num_trunk_layers={self.num_trunk_layers}, got model with {len(trunk)}"
            )
        # The attachment is a back-reference, never a registered child module.
        object.__setattr__(self, "_attached_model", model)
        first_layer = self.layer_indices[0]

        for idx in self.layer_indices:
            block = trunk[idx]

            def _make_hook(layer_i: int, is_first: bool) -> Callable[..., Any]:
                def _hook(_mod: nn.Module, inputs: tuple[Any, ...], output: Any) -> Any:
                    if self._in_refinement:
                        return output
                    h_in = inputs[0] if inputs and isinstance(inputs[0], torch.Tensor) else None
                    is_tuple = isinstance(output, tuple)
                    h_out = output[0] if is_tuple else output
                    if not isinstance(h_out, torch.Tensor) or h_out.ndim != 3 or h_out.shape[1] < 1:
                        return output

                    # Optional UpdateAwareDeltaCell runs on first sentinel layer with NaN-shielded input
                    # so a corrupted token cannot poison fast-weight state S_t or downstream healthy tokens!
                    if is_first and self.delta_cell is not None:
                        st_d = self._delta_state if self._streaming else None
                        dc_dtype = self.delta_cell.q_proj.weight.dtype
                        orig_fin = torch.isfinite(h_out)
                        if bool(orig_fin.all()):
                            h_dc = h_out.to(dc_dtype)
                        else:
                            h_in_fb = (
                                torch.where(torch.isfinite(h_in), h_in, torch.zeros_like(h_in))
                                if h_in is not None and h_in.shape == h_out.shape
                                else torch.zeros_like(h_out)
                            )
                            h_dc = torch.where(orig_fin, h_out, h_in_fb).to(dc_dtype)
                        d_res = self.delta_cell(
                            h_dc, state=st_d, return_state=True, return_telemetry=True
                        )
                        dc_delta = (d_res["output"] - h_dc).to(h_out.dtype)
                        # Preserve non-finite markers on corrupted positions so gate still detects & repairs them
                        h_out = torch.where(orig_fin, h_out + dc_delta, h_out)
                        next_d_st: DeltaCellState = d_res["state"]
                        surp_d: torch.Tensor = d_res["surprise_norm"]
                        if self._streaming:
                            self._delta_state = next_d_st
                            self._last_surprise = surp_d.detach()
                        else:
                            # Detach stored state/telemetry so training graphs are never retained across steps
                            self._delta_state = DeltaCellState(matrix=next_d_st.matrix.detach(), steps=next_d_st.steps)
                            self._last_surprise = surp_d.detach()

                    gate = self.gates[str(layer_i)]
                    st_g = self._gate_states.get(layer_i) if self._streaming else None
                    do_repair = (
                        self.config.runtime_repair
                        if self._runtime_repair_override is None
                        else self._runtime_repair_override
                    )
                    # Shape-guard surprise_norm against sparse-packed AdaptiveMiddleLoop extra passes (T_act != T)
                    surp_for_gate = self._last_surprise
                    if surp_for_gate is not None and (
                        surp_for_gate.shape[0] != h_out.shape[0] or surp_for_gate.shape[1] != h_out.shape[1]
                    ):
                        surp_for_gate = None

                    h_in_for_gate = h_in if (h_in is not None and h_in.shape == h_out.shape) else None
                    res = gate(
                        h_out,
                        h_in_for_gate,
                        state=st_g,
                        surprise_norm=surp_for_gate,
                        runtime_repair=do_repair,
                        return_state=True,
                        return_telemetry=True,
                    )
                    h_fixed = res["output"]
                    tel: HealthTelemetry = res["telemetry"]
                    self._gate_states[layer_i] = res["state"]
                    self.last_telemetry[layer_i] = tel

                    # Optional bounded extra refinement pass through this trunk block's FFN on triggered tokens only
                    if (
                        do_repair
                        and self.config.max_refinement_passes > 0
                        and bool(tel.needs_refinement.any())
                        and hasattr(_mod, "ffn")
                    ):
                        self._in_refinement = True
                        try:
                            mask_3d = tel.needs_refinement.unsqueeze(-1)
                            h_cur = h_fixed
                            # Strictly causal per-token baseline_rms [B, T, 1] (never future end-of-sequence EMA!)
                            base_cap = tel.baseline_rms.unsqueeze(-1).clamp_min(self.config.eps)
                            for _ in range(self.config.max_refinement_passes):
                                ffn_norm = getattr(_mod, "ffn_norm", None) or getattr(_mod, "post_attention_layernorm", None)
                                ffn_in = ffn_norm(h_cur) if ffn_norm is not None else h_cur
                                ffn_out = _mod.ffn(ffn_in)
                                if isinstance(ffn_out, tuple):
                                    ffn_out = ffn_out[0]
                                # OrreryBlock.ffn(ffn_in) already outputs a residual delta (not h_cur + delta).
                                ref_dtype = self.refinement_proj.weight.dtype
                                refine_delta = (
                                    float(self.config.refinement_blend) * ffn_out
                                    + self.refinement_proj(ffn_out.to(ref_dtype)).to(ffn_out.dtype)
                                )
                                refine_rms = _true_rms_no_eps(refine_delta).unsqueeze(-1).clamp_min(self.config.eps)
                                scale = (base_cap / refine_rms).clamp(max=1.0).to(h_cur.dtype)
                                h_cur = torch.where(mask_3d, h_cur + refine_delta * scale, h_cur)
                                self.refinement_passes_executed += 1
                            h_fixed = h_cur
                        finally:
                            self._in_refinement = False

                    if is_tuple:
                        return (h_fixed, *output[1:])
                    return h_fixed

                return _hook

            self._handles.append(block.register_forward_hook(_make_hook(idx, idx == first_layer)))
        return self

    def detach(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()
        object.__setattr__(self, "_attached_model", None)

    def any_fault_triggered(self, *, last_token_only: bool = False) -> dict[str, bool]:
        """Summarize whether any sentinel layer triggered each fault class on the latest pass."""
        out = {"outlier": False, "loop": False, "contradiction": False, "nonfinite": False, "needs_refinement": False}
        for tel in self.last_telemetry.values():
            if last_token_only and tel.outlier_triggered.shape[1] > 0:
                out["outlier"] |= bool(tel.outlier_triggered[:, -1].any())
                out["loop"] |= bool(tel.loop_triggered[:, -1].any())
                out["contradiction"] |= bool(tel.contradiction_triggered[:, -1].any())
                out["nonfinite"] |= bool(tel.nonfinite_triggered[:, -1].any())
                out["needs_refinement"] |= bool(tel.needs_refinement[:, -1].any())
            else:
                out["outlier"] |= bool(tel.outlier_triggered.any())
                out["loop"] |= bool(tel.loop_triggered.any())
                out["contradiction"] |= bool(tel.contradiction_triggered.any())
                out["nonfinite"] |= bool(tel.nonfinite_triggered.any())
                out["needs_refinement"] |= bool(tel.needs_refinement.any())
        return out


def residual_health_checkpoint_state(graft: ResidualHealthGraft) -> dict[str, Any]:
    """Capture the registered graft parameters and calibrated persistent buffers."""
    from dataclasses import asdict

    delta = graft.delta_cell
    return {
        "format_version": 1,
        "config": asdict(graft.config),
        "num_trunk_layers": graft.num_trunk_layers,
        "attach_delta_cell": delta is not None,
        "delta_cell_heads": delta.num_heads if delta is not None else 8,
        "delta_cell_head_dim": delta.head_dim if delta is not None else 64,
        "state_dict": {name: tensor.detach().cpu().clone() for name, tensor in graft.state_dict().items()},
    }


def restore_residual_health_checkpoint(model: nn.Module, state: dict[str, Any]) -> ResidualHealthGraft:
    """Rebuild a checkpoint's graft before attaching its calibrated runtime hooks."""
    if state.get("format_version") != 1:
        raise ValueError("Unsupported residual health checkpoint version")
    config = ResidualHealthConfig(**state["config"])
    with torch.random.fork_rng(devices=[]):
        graft = ResidualHealthGraft(
            config,
            int(state["num_trunk_layers"]),
            attach_delta_cell=bool(state["attach_delta_cell"]),
            delta_cell_heads=int(state["delta_cell_heads"]),
            delta_cell_head_dim=int(state["delta_cell_head_dim"]),
        )
    graft.load_state_dict(state["state_dict"], strict=True)
    parameter = next(model.parameters())
    # Preserve FP32 precision on calibrated_rms / calibrated_surprise when model weights are BF16/FP16.
    graft.to(device=parameter.device)
    for gate in graft.gates.values():
        if gate.calibrated_rms.dtype != torch.float32:
            gate.calibrated_rms.data = gate.calibrated_rms.data.to(dtype=torch.float32)
        if gate.calibrated_surprise.dtype != torch.float32:
            gate.calibrated_surprise.data = gate.calibrated_surprise.data.to(dtype=torch.float32)
    graft.train(model.training)
    graft.attach(model)
    return graft


# ---------------------------------------------------------------------------
# Latent Backtracking & Repetition-Loop Breaking Generation Wrapper
# ---------------------------------------------------------------------------


def detect_periodic_token_loop(
    generated_ids: Sequence[int],
    *,
    min_period: int = 1,
    max_period: int = 16,
    min_repeats: int = 3,
) -> tuple[int, list[int]] | None:
    """Detect a trailing periodic token loop (e.g. `helloworlds-helloworlds-helloworlds-`).

    Returns `(period, looping_token_ids)` when the last `period * min_repeats` tokens consist of
    an exact repeating cycle of length `period`, else `None`.
    """
    n = len(generated_ids)
    for period in range(max(1, min_period), max_period + 1):
        need = period * min_repeats
        if n < need:
            continue
        tail = list(generated_ids[-need:])
        unit = tail[:period]
        if all(tail[i : i + period] == unit for i in range(period, need, period)):
            return period, sorted(set(unit))
    return None


def logit_entropy_nats(logits_1d: torch.Tensor) -> float:
    """Compute Shannon entropy in nats of a 1D next-token logit vector (safe for `-inf` masked vocab)."""
    lf = logits_1d.detach().float()
    log_p = F.log_softmax(lf, dim=-1)
    p = log_p.exp()
    terms = torch.where(p > 0.0, p * log_p, torch.zeros_like(p))
    ent = -terms.sum(dim=-1)
    return float(ent.item()) if torch.isfinite(ent) else 0.0


@dataclass
class SelfRepairGenerationResult:
    """Output & repair audit trace from `generate_with_health_repair`."""

    input_ids: torch.Tensor
    generated_ids: list[int]
    backtrack_events: list[dict[str, Any]] = field(default_factory=list)
    fault_counts: dict[str, int] = field(default_factory=dict)


@torch.no_grad()
def generate_with_health_repair(
    model: nn.Module,
    input_ids: torch.Tensor,
    *,
    graft: ResidualHealthGraft | None = None,
    max_new_tokens: int = 64,
    eos_token_id: int | list[int] | tuple[int, ...] | set[int] | None = None,
    temperature: float = 0.0,
    max_period: int = 16,
    min_loop_repeats: int = 3,
    entropy_collapse_nats: float = 0.05,
    entropy_collapse_steps: int = 6,
    backtrack_tokens: int = 6,
    backtrack_penalty: float = 6.0,
    backtrack_temperature: float = 0.0,
    recovery_steps: int = 6,
    max_backtracks: int = 3,
    seed: int = 20261209,
) -> SelfRepairGenerationResult:
    """Autoregressive decode with live residual health repair & latent backtracking.

    When a periodic token loop, entropy-collapse streak, or hidden-state loop fault from
    `graft` triggers:
      1. Rolls back the last `min(backtrack_tokens, len(generated))` generated tokens,
      2. Re-scores cleanly from the rollback prefix (no stale KV cache!),
      3. Applies `backtrack_penalty` on the looping token subspace + optional elevated
         `backtrack_temperature` for `recovery_steps` tokens to break the attractor.

    Supports `B == 1` inputs (`[1, T]`, `T >= 1`). Strictly deterministic when `temperature == 0.0`
    and `backtrack_temperature == 0.0` (or with seeded `torch.Generator`).
    """
    if input_ids.ndim != 2 or input_ids.shape[0] != 1 or input_ids.shape[1] < 1:
        raise ValueError(f"generate_with_health_repair expects [1, T>=1] input_ids, got {tuple(input_ids.shape)}")
    if max_new_tokens < 1:
        raise ValueError(f"max_new_tokens must be >= 1, got {max_new_tokens}")
    if max_backtracks < 0:
        raise ValueError(f"max_backtracks must be >= 0, got {max_backtracks}")
    if backtrack_tokens < 0:
        raise ValueError(f"backtrack_tokens must be >= 0, got {backtrack_tokens}")
    if recovery_steps < 0:
        raise ValueError(f"recovery_steps must be >= 0, got {recovery_steps}")
    if not math.isfinite(temperature) or temperature < 0.0:
        raise ValueError(f"temperature must be finite and >= 0.0, got {temperature}")
    if not math.isfinite(backtrack_temperature) or backtrack_temperature < 0.0:
        raise ValueError(f"backtrack_temperature must be finite and >= 0.0, got {backtrack_temperature}")
    if not math.isfinite(backtrack_penalty) or backtrack_penalty < 0.0:
        raise ValueError(f"backtrack_penalty must be finite and >= 0.0, got {backtrack_penalty}")

    device = input_ids.device
    prompt_len = int(input_ids.shape[1])
    seq = input_ids.clone()
    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(seed))

    backtrack_events: list[dict[str, Any]] = []
    fault_counts = {"outlier": 0, "loop": 0, "contradiction": 0, "nonfinite": 0, "entropy_collapse": 0, "token_loop": 0}
    penalized_tokens: set[int] = set()
    recovery_remaining = 0
    low_entropy_streak = 0

    eos_set: set[int] = set()
    if eos_token_id is not None:
        if isinstance(eos_token_id, int) and not isinstance(eos_token_id, bool):
            eos_set.add(int(eos_token_id))
        else:
            for tid in eos_token_id:
                if tid is not None and not isinstance(tid, bool):
                    eos_set.add(int(tid))

    prev_streaming = graft._streaming if graft is not None else False
    if graft is not None:
        graft.set_streaming(False)
        graft.reset_streaming_state()

    try:
        # Bound total loop iterations so backtracking cannot run unbounded
        max_total_iters = max_new_tokens + max_backtracks * (backtrack_tokens + 2) + 8
        iters = 0

        while (seq.shape[1] - prompt_len) < max_new_tokens and iters < max_total_iters:
            iters += 1
            if graft is not None:
                graft.reset_streaming_state()
            out = model(input_ids=seq, use_cache=False)
            logits = out.logits[0, -1, :].float()  # [V]
            if not torch.isfinite(logits).all():
                logits = torch.where(torch.isfinite(logits), logits, torch.full_like(logits, -1e4))

            ent = logit_entropy_nats(logits)
            if ent < entropy_collapse_nats:
                low_entropy_streak += 1
            else:
                low_entropy_streak = 0

            graft_flags = graft.any_fault_triggered(last_token_only=True) if graft is not None else {}
            for k in ("outlier", "loop", "contradiction", "nonfinite"):
                if graft_flags.get(k):
                    fault_counts[k] += 1

            # Apply targeted looping-subspace penalty during recovery window
            in_recovery = recovery_remaining > 0
            eff_logits = logits.clone()
            if in_recovery and penalized_tokens:
                for tid in penalized_tokens:
                    if 0 <= tid < eff_logits.shape[0]:
                        eff_logits[tid] -= float(backtrack_penalty)

            eff_temp = float(backtrack_temperature) if (in_recovery and backtrack_temperature > 0.0) else float(temperature)
            if eff_temp > 0.0:
                probs = F.softmax(eff_logits / eff_temp, dim=-1).cpu()
                next_id = int(torch.multinomial(probs, num_samples=1, generator=gen).item())
            else:
                next_id = int(torch.argmax(eff_logits).item())

            if recovery_remaining > 0:
                recovery_remaining -= 1
                if recovery_remaining == 0:
                    penalized_tokens.clear()

            seq = torch.cat([seq, torch.tensor([[next_id]], device=device, dtype=seq.dtype)], dim=1)
            gen_list = seq[0, prompt_len:].tolist()

            if eos_set and next_id in eos_set:
                break

            # Check whether to trigger latent backtracking (allow recovery window to finish before hidden_loop re-fires)
            loop_hit = detect_periodic_token_loop(gen_list, max_period=max_period, min_repeats=min_loop_repeats)
            ent_hit = (not in_recovery) and (low_entropy_streak >= entropy_collapse_steps) and (len(gen_list) >= max(2, backtrack_tokens // 2))
            hidden_loop_hit = (not in_recovery) and bool(graft_flags.get("loop")) and (len(gen_list) >= 3)

            if loop_hit is not None:
                fault_counts["token_loop"] += 1
            if ent_hit:
                fault_counts["entropy_collapse"] += 1

            if (loop_hit is not None or ent_hit or hidden_loop_hit) and len(backtrack_events) < max_backtracks:
                reason = "token_loop" if loop_hit is not None else ("hidden_loop" if hidden_loop_hit else "entropy_collapse")
                if loop_hit is not None:
                    period, loop_toks = loop_hit
                    roll = min(len(gen_list), max(period * 2, backtrack_tokens))
                else:
                    roll = min(len(gen_list), backtrack_tokens)
                    loop_toks = sorted(set(gen_list[-roll:])) if roll > 0 else []
                if roll > 0:
                    seq = seq[:, : seq.shape[1] - roll]
                    penalized_tokens.update(loop_toks)
                    recovery_remaining = max(recovery_remaining, int(recovery_steps))
                    low_entropy_streak = 0
                    backtrack_events.append(
                        {
                            "iter": iters,
                            "reason": reason,
                            "rolled_back": roll,
                            "penalized_tokens": sorted(penalized_tokens),
                        }
                    )
    finally:
        if graft is not None:
            graft.set_streaming(prev_streaming)

    return SelfRepairGenerationResult(
        input_ids=seq,
        generated_ids=seq[0, prompt_len:].tolist(),
        backtrack_events=backtrack_events,
        fault_counts=fault_counts,
    )
