"""Layer 3B — Step-0-Lossless Surprise-Gated Associative Delta-Rule Fast-Weight Cell.

Implements forward-pass update-aware fast state (`UpdateAwareDeltaCell`) for next-gen
Orrery trunks (or step-0-lossless warm-start onto trained checkpoints via `ZeroInitLinear`,
matching `orrery/delta_core.py`):

    v_hat_t = S_{t-1} @ k_hat_t                    (current belief for key k_t)
    e_t     = v_t - v_hat_t                        (surprise / update residual!)
    S_t     = alpha_t * S_{t-1} + beta_t * e_t k_hat_t^T
    y_t     = out_proj(S_t @ q_hat_t)              (ZeroInitLinear -> 0.0 diff at step 0)

Why this enables update-aware reasoning inside the forward pass:
  - Standard additive linear attention (`S_t = S_{t-1} + v_t k_t^T`) *sums* old and new
    values when a variable, file line, or user requirement updates mid-context, smearing
    stale and new facts together.
  - The delta-rule residual `(v_t - S_{t-1} k_hat_t)` explicitly *subtracts* the stale
    stored value along `k_hat_t` before writing `v_t` (exact in-place overwrite when
    `alpha_t = 1, beta_t = 1`) while leaving all orthogonal keys untouched!
  - Exposes exact streaming decode parity (`forward_step` == `forward` to `<1e-5`) and
    per-token `surprise_norm` telemetry so higher layers or `AdaptiveMiddleLoop` can
    detect belief-updating tokens online.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from orrery.delta_core import DeltaRMSNorm, ZeroInitLinear


@dataclass
class DeltaCellState:
    """Recurrent associative fast-weight matrix state `[B, H, Dv, Dk]`."""

    matrix: torch.Tensor
    steps: int = 0


def delta_rule_update_step(
    state: torch.Tensor,
    k_hat: torch.Tensor,
    v: torch.Tensor,
    q_hat: torch.Tensor,
    alpha: torch.Tensor,
    beta: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Single differentiable surprise-gated delta-rule step.

    Args:
        state: `[B, H, Dv, Dk]` fast associative matrix S_{t-1}.
        k_hat: `[B, H, Dk]` L2-normalized write key.
        v:     `[B, H, Dv]` target value to write/update.
        q_hat: `[B, H, Dk]` L2-normalized read query.
        alpha: `[B, H, 1, 1]` retention factor in `(0, 1]`.
        beta:  `[B, H, 1, 1]` surprise write rate in `[0, 1]`.

    Returns:
        `(next_state, read_out [B, H, Dv], surprise_norm [B, H])`.
    """
    # Recall current belief v_hat = S_{t-1} @ k_hat  -> [B, H, Dv]
    v_hat = torch.einsum("bhdk,bhk->bhd", state, k_hat)
    surprise = v - v_hat
    surprise_norm = torch.linalg.vector_norm(surprise, dim=-1)  # [B, H]
    # Exact rank-1 associative overwrite: S_t = alpha * S_{t-1} + beta * (v - S k) k^T
    delta_mat = torch.einsum("bhd,bhk->bhdk", surprise, k_hat)
    next_state = alpha * state + beta * delta_mat
    read_out = torch.einsum("bhdk,bhk->bhd", next_state, q_hat)
    return next_state, read_out, surprise_norm


class UpdateAwareDeltaCell(nn.Module):
    """Step-0-lossless residual module maintaining an associative fast-weight state."""

    def __init__(
        self,
        hidden_size: int,
        num_heads: int = 8,
        head_dim: int = 64,
        *,
        init_alpha_bias: float = 3.0,
        init_beta_bias: float = -1.0,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        if hidden_size < 1 or num_heads < 1 or head_dim < 1:
            raise ValueError("hidden_size, num_heads, and head_dim must be >= 1")
        self.hidden_size = int(hidden_size)
        self.num_heads = int(num_heads)
        self.head_dim = int(head_dim)
        self.inner_dim = self.num_heads * self.head_dim
        self.eps = float(eps)

        self.norm = DeltaRMSNorm(self.hidden_size, eps=eps)
        self.q_proj = nn.Linear(self.hidden_size, self.inner_dim, bias=False)
        self.k_proj = nn.Linear(self.hidden_size, self.inner_dim, bias=False)
        self.v_proj = nn.Linear(self.hidden_size, self.inner_dim, bias=False)
        self.alpha_proj = nn.Linear(self.hidden_size, self.num_heads, bias=True)
        self.beta_proj = nn.Linear(self.hidden_size, self.num_heads, bias=True)
        # ZeroInitLinear guarantees exact 0.0 step-0 residual diff when warm-starting!
        self.out_proj = ZeroInitLinear(self.inner_dim, self.hidden_size, bias=False)

        with torch.no_grad():
            self.alpha_proj.weight.zero_()
            self.alpha_proj.bias.fill_(float(init_alpha_bias))
            self.beta_proj.weight.zero_()
            self.beta_proj.bias.fill_(float(init_beta_bias))

    def init_state(
        self,
        batch_size: int,
        *,
        device: torch.device | str | None = None,
        dtype: torch.dtype = torch.float32,
    ) -> DeltaCellState:
        mat = torch.zeros(
            (batch_size, self.num_heads, self.head_dim, self.head_dim),
            device=device,
            dtype=dtype,
        )
        return DeltaCellState(matrix=mat, steps=0)

    def _project_step(
        self, x_t: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        h = self.norm(x_t)
        bsz = h.shape[0]
        q = self.q_proj(h).view(bsz, self.num_heads, self.head_dim)
        k = self.k_proj(h).view(bsz, self.num_heads, self.head_dim)
        v = self.v_proj(h).view(bsz, self.num_heads, self.head_dim)
        q_hat = F.normalize(q.float(), p=2, dim=-1, eps=self.eps)
        k_hat = F.normalize(k.float(), p=2, dim=-1, eps=self.eps)
        alpha = torch.sigmoid(self.alpha_proj(h).float()).view(bsz, self.num_heads, 1, 1)
        beta = torch.sigmoid(self.beta_proj(h).float()).view(bsz, self.num_heads, 1, 1)
        return q_hat, k_hat, v.float(), alpha, beta

    def forward_step(
        self,
        x_t: torch.Tensor,
        state: DeltaCellState | None = None,
    ) -> tuple[torch.Tensor, DeltaCellState, dict[str, torch.Tensor]]:
        """Single-token streaming forward step (`x_t`: `[B, D]`)."""
        bsz = x_t.shape[0]
        if state is None:
            state = self.init_state(bsz, device=x_t.device, dtype=torch.float32)
        q_hat, k_hat, v_f, alpha, beta = self._project_step(x_t)
        next_mat, read_f, surprise_norm = delta_rule_update_step(
            state.matrix, k_hat, v_f, q_hat, alpha, beta
        )
        read_flat = read_f.to(x_t.dtype).reshape(bsz, self.inner_dim)
        out = x_t + self.out_proj(read_flat)
        next_state = DeltaCellState(matrix=next_mat, steps=state.steps + 1)
        tel = {
            "surprise_norm": surprise_norm,  # [B, H]
            "write_gate": beta.squeeze(-1).squeeze(-1),  # [B, H]
            "retain_gate": alpha.squeeze(-1).squeeze(-1),  # [B, H]
        }
        return out, next_state, tel

    def forward(
        self,
        x: torch.Tensor,
        state: DeltaCellState | None = None,
        *,
        return_state: bool = False,
        return_telemetry: bool = False,
    ) -> Any:
        """Full-sequence causal forward (`x`: `[B, T, D]`). Exact parity with `forward_step`."""
        bsz, seq_len, _ = x.shape
        cur = state if state is not None else self.init_state(bsz, device=x.device, dtype=torch.float32)

        h = self.norm(x)
        q = F.normalize(
            self.q_proj(h).view(bsz, seq_len, self.num_heads, self.head_dim).float(),
            p=2,
            dim=-1,
            eps=self.eps,
        )
        k = F.normalize(
            self.k_proj(h).view(bsz, seq_len, self.num_heads, self.head_dim).float(),
            p=2,
            dim=-1,
            eps=self.eps,
        )
        v = self.v_proj(h).view(bsz, seq_len, self.num_heads, self.head_dim).float()
        alpha = torch.sigmoid(self.alpha_proj(h).float()).view(bsz, seq_len, self.num_heads, 1, 1)
        beta = torch.sigmoid(self.beta_proj(h).float()).view(bsz, seq_len, self.num_heads, 1, 1)

        mat = cur.matrix
        reads: list[torch.Tensor] = []
        surprises: list[torch.Tensor] = []
        for t in range(seq_len):
            mat, rd, sn = delta_rule_update_step(
                mat, k[:, t], v[:, t], q[:, t], alpha[:, t], beta[:, t]
            )
            reads.append(rd)
            if return_telemetry:
                surprises.append(sn)

        read_seq = torch.stack(reads, dim=1).to(x.dtype).reshape(bsz, seq_len, self.inner_dim)
        out = x + self.out_proj(read_seq)
        next_state = DeltaCellState(matrix=mat, steps=cur.steps + seq_len)

        if not return_state and not return_telemetry:
            return out
        extras: dict[str, Any] = {"output": out, "state": next_state}
        if return_telemetry:
            extras["surprise_norm"] = torch.stack(surprises, dim=1)  # [B, T, H]
            extras["write_gate"] = beta.squeeze(-1).squeeze(-1)      # [B, T, H]
            extras["retain_gate"] = alpha.squeeze(-1).squeeze(-1)    # [B, T, H]
        return extras
