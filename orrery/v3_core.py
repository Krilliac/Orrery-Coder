"""Orrery-v3: 5-Pillar Native Span-Editing, Boundary-Deliberation, Line-Critic, Key-Ridge & Hybrid Architecture.

All 5 upgrades remain strictly opt-in and preserve `0.0` exact step-0 logit parity whether
upgrading from a dense Orrery model or an `Orrery-Delta v2` checkpoint:
  1. `SpanDeltaHead`: Extends `DeltaOutputHead` with a causal Markov span-continuation
     pointer (`q_span_cont`/`k_span_cont`) plus O(1) span `(start, end)` pointer heads
     supervised on contiguous context copies (`L >= 3`).
  2. `BoundaryDeliberationLoop`: Statement/AST-boundary latent recurrence loop with
     multi-step (`1..N`) halting gates, boundary boosts, ponder cost regularization, and
     sequence-coherent hybrid GatedDeltaNet + GQA cache handling.
  3. `LineExecutionCritic` + `generate_v3_tree_search`: Extends `MentalCompilerHead`
     with per-line `fault_head` & `noop_head` predictors and short-horizon statement-level
     branching with optional MTP speculative verification (`100%` unassisted neural search).
  4. `KeyRidgeEpisodicVault`: Dual Kernel-Ridge Regression (`W = (K K^T + lambda I)^(-1) V`)
     on CPU FP32 for zero-interference correlated bug->patch associative retrieval.
  5. `build_v3_hybrid_layer_types` / `upgrade_model_to_orrery_v3`: Native `3:1` GatedDeltaNet +
     Sparse Exact-GQA hybrid helpers and lossless model/checkpoint upgrade operator.
"""
from __future__ import annotations

import copy
import importlib
import importlib.util
import math
from pathlib import Path
import sys
from typing import Any, Callable

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import StoppingCriteria, StoppingCriteriaList


def _load_sibling_delta_core():
    """Load sibling `delta_core.py` consistently across package and `trust_remote_code` imports."""
    local_file = Path(__file__).with_name("delta_core.py")
    if local_file.is_file():
        mod_name = f"{__package__}.delta_core" if __package__ else "_orrery_delta_core"
        cached = sys.modules.get(mod_name)
        if cached is not None and getattr(cached, "__file__", None) == str(local_file):
            return cached
        spec = importlib.util.spec_from_file_location(mod_name, local_file)
        if spec is not None and spec.loader is not None:
            mod = importlib.util.module_from_spec(spec)
            sys.modules[mod_name] = mod
            spec.loader.exec_module(mod)
            return mod
    for name in ("orrery.delta_core", "delta_core"):
        try:
            return importlib.import_module(name)
        except ImportError:
            pass
    raise ImportError("v3_core requires sibling delta_core.py")


_dc = _load_sibling_delta_core()
DeltaRMSNorm = _dc.DeltaRMSNorm
ZeroInitLinear = _dc.ZeroInitLinear


# ---------------------------------------------------------------------------
# Pillar 5 Config Helpers: 3:1 GatedDeltaNet + Sparse GQA + v3 Config
# ---------------------------------------------------------------------------


def build_v3_hybrid_layer_types(num_layers: int, ratio: int = 3) -> list[str]:
    """Build a native `ratio:1` (`deltanet` : `gqa`) hybrid stack ending cleanly on `'gqa'`."""
    if num_layers < 1:
        raise ValueError(f"num_layers must be >= 1, got {num_layers}")
    if ratio < 1:
        raise ValueError(f"ratio must be >= 1, got {ratio}")
    stride = ratio + 1
    types = ["gqa" if ((i + 1) % stride == 0) else "deltanet" for i in range(num_layers)]
    types[-1] = "gqa"
    return types


def has_any_v3_pillar(config: Any) -> bool:
    return bool(
        getattr(config, "use_span_delta", False)
        or getattr(config, "use_boundary_deliberation", False)
        or getattr(config, "use_line_critic", False)
        or getattr(config, "use_key_ridge_vault", False)
    )


def normalize_v3_config(config: Any) -> None:
    """Normalize and validate all 5 Orrery-v3 opt-in config attributes in-place."""
    use_span = bool(getattr(config, "use_span_delta", False))
    config.use_span_delta = use_span
    span_max_len = int(getattr(config, "span_max_len", 64) or 64)
    if span_max_len < 2:
        raise ValueError(f"span_max_len must be >= 2, got {span_max_len}")
    config.span_max_len = span_max_len
    if use_span and int(getattr(config, "delta_rank", 0) or 0) == 0:
        config.delta_rank = 64

    use_delib = bool(getattr(config, "use_boundary_deliberation", False))
    config.use_boundary_deliberation = use_delib
    if use_delib:
        steps = int(getattr(config, "deliberation_max_steps", 0) or 0)
        config.deliberation_max_steps = 3 if steps == 0 else max(2, steps)
        if getattr(config, "adaptive_loop_range", None) is None:
            config.adaptive_loop_range = _dc.resolve_adaptive_loop_range(
                int(getattr(config, "num_trunk_layers", 0)), None
            )
        else:
            config.adaptive_loop_range = _dc.resolve_adaptive_loop_range(
                int(getattr(config, "num_trunk_layers", 0)),
                getattr(config, "adaptive_loop_range", None),
            )
        if int(getattr(config, "adaptive_msg_rank", 0) or 0) == 0:
            config.adaptive_msg_rank = 64
        if int(getattr(config, "adaptive_max_passes", 0) or 0) < config.deliberation_max_steps:
            config.adaptive_max_passes = int(config.deliberation_max_steps)
    else:
        config.deliberation_max_steps = int(getattr(config, "deliberation_max_steps", 0) or 0)

    raw_bids = getattr(config, "deliberation_boundary_ids", None)
    config.deliberation_boundary_ids = [int(x) for x in raw_bids] if raw_bids is not None else None
    ponder_w = float(getattr(config, "deliberation_ponder_weight", 0.02))
    if ponder_w < 0.0:
        raise ValueError(f"deliberation_ponder_weight must be >= 0.0, got {ponder_w}")
    config.deliberation_ponder_weight = ponder_w

    use_critic = bool(getattr(config, "use_line_critic", False))
    config.use_line_critic = use_critic
    if use_critic and int(getattr(config, "mental_compiler_hidden_dim", 0) or 0) == 0:
        hs = int(getattr(config, "hidden_size", 576))
        config.mental_compiler_hidden_dim = max(64, min(256, hs // 4))

    c_margin = float(getattr(config, "critic_min_margin", 0.025))
    if c_margin < 0.0:
        raise ValueError(f"critic_min_margin must be >= 0.0, got {c_margin}")
    config.critic_min_margin = c_margin

    c_unc = float(getattr(config, "critic_uncertainty_threshold", 0.88))
    if c_unc < 0.0:
        raise ValueError(f"critic_uncertainty_threshold must be >= 0.0, got {c_unc}")
    config.critic_uncertainty_threshold = c_unc

    c_flt = float(getattr(config, "critic_fault_ceiling", 0.35))
    if c_flt < 0.0:
        raise ValueError(f"critic_fault_ceiling must be >= 0.0, got {c_flt}")
    config.critic_fault_ceiling = c_flt

    config.use_key_ridge_vault = bool(getattr(config, "use_key_ridge_vault", False))
    ridge_lam = float(getattr(config, "key_ridge_lambda", 0.05))
    if ridge_lam <= 0.0:
        raise ValueError(f"key_ridge_lambda must be > 0.0, got {ridge_lam}")
    config.key_ridge_lambda = ridge_lam


# ---------------------------------------------------------------------------
# Pillar 1: SpanDeltaHead (Markov Continuation + O(1) Span Pointer Head)
# ---------------------------------------------------------------------------


class SpanDeltaHead(_dc.DeltaOutputHead):
    """Extends `DeltaOutputHead` with contiguous Markov span continuation + span start/end pointers.

    At step 0 (`span_cont_scale == 0.0` + `super()` zero-inits), `forward_logits` produces
    exact `0.0` max logit diff vs both dense `lm_head` and `DeltaOutputHead`, while retaining
    exact non-zero gradients on `span_cont_scale` and all span heads.
    """

    is_span_delta: bool = True

    def __init__(
        self,
        hidden_size: int,
        delta_rank: int = 64,
        rms_norm_eps: float = 1e-6,
        suppress_context_repeats: bool = False,
        span_max_len: int = 64,
    ):
        self.span_max_len = int(span_max_len)
        # Initialize super AFTER attaching v3 attributes OR register them cleanly after super().__init__!
        # Wait: super().__init__ calls self.reset_delta_parameters(), so declare attrs first if needed or guard.
        super().__init__(
            hidden_size=hidden_size,
            delta_rank=delta_rank,
            rms_norm_eps=rms_norm_eps,
            suppress_context_repeats=suppress_context_repeats,
        )
        self.q_span_cont = nn.Linear(self.hidden_size, self.delta_rank, bias=False)
        self.k_span_cont = nn.Linear(self.hidden_size, self.delta_rank, bias=False)
        self.span_cont_scale = nn.Parameter(torch.zeros(1))

        self.q_span_start = nn.Linear(self.hidden_size, self.delta_rank, bias=False)
        self.k_span_start = nn.Linear(self.hidden_size, self.delta_rank, bias=False)
        self.q_span_end = nn.Linear(self.hidden_size, self.delta_rank, bias=False)
        self.k_span_end = nn.Linear(self.hidden_size, self.delta_rank, bias=False)
        self.span_gate = nn.Linear(self.hidden_size, 1, bias=True)

        self._last_k_cont_all: torch.Tensor | None = None
        self.reset_delta_parameters()

    def reset_delta_parameters(self) -> None:
        super().reset_delta_parameters()
        if hasattr(self, "span_cont_scale") and self.span_cont_scale.device.type != "meta":
            with torch.no_grad():
                self.span_cont_scale.zero_()
        if hasattr(self, "span_gate") and self.span_gate.bias is not None and self.span_gate.bias.device.type != "meta":
            with torch.no_grad():
                self.span_gate.bias.fill_(-2.0)

    def prepare_cont_keys(
        self,
        h_norm: torch.Tensor,
        *,
        cache: Any | None = None,
        use_cache: bool = False,
        past_len: int = 0,
    ) -> torch.Tensor:
        """Project and optionally cache contiguous continuation keys `[B, KV, R]`."""
        k_cont_new = self.k_span_cont(h_norm)
        prev_kc = getattr(cache, "v3_cont_keys", None) if cache is not None else None
        if cache is not None and past_len > 0 and prev_kc is not None:
            k_cont_all = torch.cat([prev_kc.to(device=k_cont_new.device, dtype=k_cont_new.dtype), k_cont_new], dim=1)
        else:
            k_cont_all = k_cont_new
        if use_cache and cache is not None and hasattr(cache, "v3_cont_keys"):
            cache.v3_cont_keys = k_cont_all.detach()
        return k_cont_all

    def prepare_copy_context(
        self,
        h: torch.Tensor,
        input_ids: torch.Tensor | None,
        cur_mask: torch.Tensor | None = None,
        cache: Any | None = None,
        use_cache: bool = False,
    ):
        prev_kc = getattr(cache, "v3_cont_keys", None) if cache is not None else None
        past_len = int(prev_kc.shape[1]) if prev_kc is not None else 0
        h_norm, k_all, ids_all, kv_mask, out_past_len = super().prepare_copy_context(
            h, input_ids, cur_mask=cur_mask, cache=cache, use_cache=use_cache
        )
        eff_past = out_past_len if prev_kc is not None else past_len
        if cache is not None and getattr(cache, "delta_copy_keys", None) is not None and not use_cache:
            # Read-only continuation against prefix cache without mutating cache.v3_cont_keys
            k_cont_all = self.prepare_cont_keys(h_norm, cache=cache, use_cache=False, past_len=eff_past)
        else:
            k_cont_all = self.prepare_cont_keys(h_norm, cache=cache, use_cache=use_cache, past_len=eff_past)
        self._last_k_cont_all = k_cont_all
        return h_norm, k_all, ids_all, kv_mask, out_past_len

    def forward_logits(
        self,
        h_sel: torch.Tensor,
        h_norm_sel: torch.Tensor,
        lm_head_weight: torch.Tensor,
        q_abs_positions: torch.Tensor | None = None,
        k_all: torch.Tensor | None = None,
        ids_all: torch.Tensor | None = None,
        kv_mask: torch.Tensor | None = None,
        softcap: float = 0.0,
        fp32_softcap: bool = False,
        k_cont_all: torch.Tensor | None = None,
    ):
        # Run base copy-pointer + orthogonal mutation BEFORE softcap so continuation bias blends pre-softcap.
        raw_logits, alpha_logits, alpha, attn, copy_vocab, valid_mask = super().forward_logits(
            h_sel,
            h_norm_sel,
            lm_head_weight,
            q_abs_positions=q_abs_positions,
            k_all=k_all,
            ids_all=ids_all,
            kv_mask=kv_mask,
            softcap=0.0,
            fp32_softcap=False,
        )

        kc_eff = k_cont_all
        if kc_eff is None and k_all is not None and self._last_k_cont_all is not None:
            if (
                self._last_k_cont_all.shape[0] == k_all.shape[0]
                and self._last_k_cont_all.shape[1] == k_all.shape[1]
                and self._last_k_cont_all.device == h_norm_sel.device
            ):
                kc_eff = self._last_k_cont_all

        if (
            kc_eff is not None
            and k_all is not None
            and ids_all is not None
            and kv_mask is not None
            and q_abs_positions is not None
            and k_all.shape[1] > 1
            and ids_all.shape[1] == k_all.shape[1]
        ):
            bsz, t_q, _ = h_norm_sel.shape
            kv_len = k_all.shape[1]
            vocab_size = lm_head_weight.shape[0]
            q_idx_safe = q_abs_positions.clamp(0, kv_len - 1)
            cur_tok = ids_all[:, q_idx_safe]  # [B, T_q]
            prev_tok = ids_all[:, :-1]  # [B, KV - 1], predicting token at index p = 1..KV-1
            prev_ok = kv_mask[:, :-1] & kv_mask[:, 1:]
            p_idx = torch.arange(1, kv_len, device=h_norm_sel.device, dtype=torch.long).view(1, 1, kv_len - 1)
            causal_p = p_idx <= q_abs_positions.view(1, t_q, 1)
            match_prev = (prev_tok.unsqueeze(1) == cur_tok.unsqueeze(-1)) & prev_ok.unsqueeze(1) & causal_p
            has_cont = match_prev.any(dim=-1, keepdim=True)
            safe_cont = match_prev | (~has_cont & (p_idx == 1))

            q_c = self.q_span_cont(h_norm_sel)  # [B, T_q, R]
            k_c = kc_eff[:, 1:, :]  # [B, KV - 1, R]
            c_scores = torch.matmul(q_c.float(), k_c.float().transpose(-1, -2)) / math.sqrt(self.delta_rank)
            c_scores = c_scores.masked_fill(~safe_cont, -1e9)
            c_attn = F.softmax(c_scores, dim=-1) * has_cont.to(torch.float32)

            tgt_ids = ids_all[:, 1:].unsqueeze(1).expand(bsz, t_q, kv_len - 1).clamp(0, vocab_size - 1)
            cont_vocab = torch.zeros(bsz, t_q, vocab_size, device=h_norm_sel.device, dtype=torch.float32)
            cont_vocab.scatter_add_(dim=-1, index=tgt_ids, src=c_attn)

            cont_scale = torch.where(
                self.span_cont_scale.float() >= 0.0,
                self.span_cont_scale.float(),
                torch.zeros_like(self.span_cont_scale.float()),
            )
            cont_bias = (cont_scale * (1.0 - alpha) * torch.log1p(12.0 * cont_vocab)).to(raw_logits.dtype)
            raw_logits = raw_logits + cont_bias

        if fp32_softcap:
            raw_logits = raw_logits.float()
        if softcap > 0.0:
            raw_logits = softcap * torch.tanh(raw_logits / softcap)

        return raw_logits, alpha_logits, alpha, attn, copy_vocab, valid_mask

    @torch.no_grad()
    def predict_span(
        self,
        h_q_norm: torch.Tensor,
        h_ctx_norm: torch.Tensor,
        kv_mask: torch.Tensor,
        q_abs_positions: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Predict O(1) span copy gate and `(start_idx, end_idx)` into context buffer."""
        bsz, t_q, _ = h_q_norm.shape
        kv_len = h_ctx_norm.shape[1]
        gate_prob = torch.sigmoid(self.span_gate(h_q_norm).float()).squeeze(-1)  # [B, T_q]
        k_s = self.k_span_start(h_ctx_norm)
        k_e = self.k_span_end(h_ctx_norm)
        q_s = self.q_span_start(h_q_norm)
        q_e = self.q_span_end(h_q_norm)

        k_idx = torch.arange(kv_len, device=h_q_norm.device, dtype=torch.long).view(1, 1, kv_len)
        causal = (k_idx <= q_abs_positions.view(1, t_q, 1)) & kv_mask.view(bsz, 1, kv_len)
        s_logits = (torch.matmul(q_s.float(), k_s.float().transpose(-1, -2)) / math.sqrt(self.delta_rank)).masked_fill(~causal, -1e9)
        start_idx = s_logits.argmax(dim=-1)  # [B, T_q]

        # Constrain predicted end to [start_idx .. min(q_abs, start_idx + span_max_len - 1)]
        ge_start = k_idx >= start_idx.unsqueeze(-1)
        le_max = k_idx <= (start_idx.unsqueeze(-1) + max(0, self.span_max_len - 1))
        end_mask = causal & ge_start & le_max
        has_end = end_mask.any(dim=-1, keepdim=True)
        e_logits = (torch.matmul(q_e.float(), k_e.float().transpose(-1, -2)) / math.sqrt(self.delta_rank)).masked_fill(
            ~(end_mask | (~has_end & causal)), -1e9
        )
        end_idx = e_logits.argmax(dim=-1)  # [B, T_q]
        return {"span_prob": gate_prob, "start_idx": start_idx, "end_idx": end_idx}

    @torch.no_grad()
    def evaluate_proposals(
        self,
        h_q_norm: torch.Tensor,
        h_ctx_norm: torch.Tensor,
        kv_mask: torch.Tensor,
        q_abs_positions: torch.Tensor,
        *,
        enable_span_proposals: bool = False,
        target_start_idx: torch.Tensor | None = None,
        target_end_idx: torch.Tensor | None = None,
        target_gate: torch.Tensor | None = None,
        gate_threshold: float = 0.5,
    ) -> dict[str, Any]:
        """Evaluate opt-in causal span proposals via ``evaluate_span_delta_proposals``."""
        return evaluate_span_delta_proposals(
            self,
            h_q_norm,
            h_ctx_norm,
            kv_mask,
            q_abs_positions,
            enable_span_proposals=enable_span_proposals,
            target_start_idx=target_start_idx,
            target_end_idx=target_end_idx,
            target_gate=target_gate,
            gate_threshold=gate_threshold,
        )

    def compute_span_supervision_loss(
        self,
        h_norm: torch.Tensor,
        ids_all: torch.Tensor | None,
        kv_mask: torch.Tensor | None,
        labels: torch.Tensor,
        diverging_mask: torch.Tensor | None = None,
        min_run_len: int = 3,
    ) -> torch.Tensor:
        """Auto-detect contiguous context-copied runs (`L >= 3`) in labels and supervise span pointers."""
        zero = h_norm.new_zeros((), dtype=torch.float32)
        if ids_all is None or kv_mask is None or labels.shape[1] < min_run_len + 1:
            return zero

        bsz, seq_len, _ = h_norm.shape
        kv_len = min(seq_len, ids_all.shape[1])
        if kv_len < min_run_len + 1:
            return zero

        ids_cpu = ids_all[:, :kv_len].detach().cpu().tolist()
        mask_cpu = kv_mask[:, :kv_len].detach().cpu().tolist()
        lbl_cpu = labels[:, 1:kv_len].detach().cpu().tolist()
        div_cpu = diverging_mask[:, 1:kv_len].detach().cpu().tolist() if diverging_mask is not None else None

        span_gate_targets: list[tuple[int, int, float]] = []
        span_ptrs: list[tuple[int, int, int, int]] = []

        for b in range(bsz):
            seq_ids = ids_cpu[b]
            seq_m = mask_cpu[b]
            y_row = lbl_cpu[b]
            d_row = div_cpu[b] if div_cpu is not None else None
            pos_by_tok: dict[int, list[int]] = {}
            for s_idx, (tok_val, m_val) in enumerate(zip(seq_ids, seq_m)):
                if m_val:
                    pos_by_tok.setdefault(tok_val, []).append(s_idx)
            t = 0
            n_y = len(y_row)
            while t < n_y:
                yt = y_row[t]
                if yt == -100:
                    t += 1
                    continue
                if d_row is not None and d_row[t]:
                    span_gate_targets.append((b, t, 0.0))
                    t += 1
                    continue
                # Look for longest contiguous match `seq_ids[s : s+L] == y_row[t : t+L]` strictly ending <= t
                best_s = -1
                best_l = 0
                max_possible = min(self.span_max_len, n_y - t)
                max_s = t - min_run_len + 1
                if max_possible >= min_run_len and max_s >= 0:
                    for s in pos_by_tok.get(yt, ()):
                        if s > max_s:
                            break
                        l_run = 0
                        while (
                            l_run < max_possible
                            and (s + l_run) <= t
                            and seq_m[s + l_run]
                            and y_row[t + l_run] == seq_ids[s + l_run]
                            and (d_row is None or not d_row[t + l_run])
                        ):
                            l_run += 1
                        if l_run > best_l:
                            best_l = l_run
                            best_s = s
                if best_l >= min_run_len and best_s >= 0:
                    end_s = best_s + best_l - 1
                    span_gate_targets.append((b, t, 1.0))
                    span_ptrs.append((b, t, best_s, end_s))
                    t += best_l
                else:
                    span_gate_targets.append((b, t, 0.0))
                    t += 1

        if not span_gate_targets:
            return zero

        # Compute gate BCE
        g_logits_full = self.span_gate(h_norm[:, : kv_len - 1, :]).squeeze(-1).float()
        b_idx = torch.tensor([x[0] for x in span_gate_targets], device=h_norm.device, dtype=torch.long)
        t_idx = torch.tensor([x[1] for x in span_gate_targets], device=h_norm.device, dtype=torch.long)
        g_tgt = torch.tensor([x[2] for x in span_gate_targets], device=h_norm.device, dtype=torch.float32)
        gate_bce = F.binary_cross_entropy_with_logits(g_logits_full[b_idx, t_idx], g_tgt)

        if not span_ptrs:
            return 0.25 * gate_bce

        pb = torch.tensor([x[0] for x in span_ptrs], device=h_norm.device, dtype=torch.long)
        pt = torch.tensor([x[1] for x in span_ptrs], device=h_norm.device, dtype=torch.long)
        ps = torch.tensor([x[2] for x in span_ptrs], device=h_norm.device, dtype=torch.long)
        pe = torch.tensor([x[3] for x in span_ptrs], device=h_norm.device, dtype=torch.long)

        h_q = h_norm[pb, pt, :]  # [N, H]
        h_ctx = h_norm[:, :kv_len, :]
        k_s = self.k_span_start(h_ctx[pb])  # [N, KV, R]
        k_e = self.k_span_end(h_ctx[pb])  # [N, KV, R]
        q_s = self.q_span_start(h_q).unsqueeze(1)  # [N, 1, R]
        q_e = self.q_span_end(h_q).unsqueeze(1)  # [N, 1, R]

        k_idx = torch.arange(kv_len, device=h_norm.device, dtype=torch.long).unsqueeze(0)
        causal_mask = (k_idx <= pt.unsqueeze(1)) & kv_mask[pb, :kv_len]
        s_logits = (torch.bmm(q_s.float(), k_s.float().transpose(-1, -2)).squeeze(1) / math.sqrt(self.delta_rank))
        s_logits = s_logits.masked_fill(~causal_mask, -1e9)
        s_loss = F.cross_entropy(s_logits, ps)

        end_mask = causal_mask & (k_idx >= ps.unsqueeze(1)) & (k_idx <= (ps.unsqueeze(1) + max(0, self.span_max_len - 1)))
        e_logits = (torch.bmm(q_e.float(), k_e.float().transpose(-1, -2)).squeeze(1) / math.sqrt(self.delta_rank))
        e_logits = e_logits.masked_fill(~end_mask, -1e9)
        e_loss = F.cross_entropy(e_logits, pe)

        return 0.25 * gate_bce + 0.5 * (s_loss + e_loss)


@torch.no_grad()
def evaluate_span_delta_proposals(
    span_head: SpanDeltaHead,
    h_q_norm: torch.Tensor,
    h_ctx_norm: torch.Tensor,
    kv_mask: torch.Tensor,
    q_abs_positions: torch.Tensor,
    *,
    enable_span_proposals: bool = False,
    target_start_idx: torch.Tensor | None = None,
    target_end_idx: torch.Tensor | None = None,
    target_gate: torch.Tensor | None = None,
    gate_threshold: float = 0.5,
) -> dict[str, Any]:
    """Opt-in evaluation helper around ``SpanDeltaHead.predict_span`` with strict causal/shape guards.

    When ``enable_span_proposals`` is ``False``, returns immediately without invoking ``predict_span``
    so disabled evaluation paths remain byte-identical.
    """
    if not enable_span_proposals:
        return {"enabled": False, "proposals_evaluated": 0}
    if not isinstance(span_head, SpanDeltaHead):
        raise TypeError(f"span_head must be a SpanDeltaHead, got {type(span_head).__name__}")
    if not (0.0 <= float(gate_threshold) <= 1.0) or not math.isfinite(float(gate_threshold)):
        raise ValueError(f"gate_threshold must be finite in [0.0, 1.0], got {gate_threshold!r}")
    if h_q_norm.ndim != 3 or h_ctx_norm.ndim != 3:
        raise ValueError(
            f"Expected 3D query/context tensors, got h_q_norm={tuple(h_q_norm.shape)} h_ctx_norm={tuple(h_ctx_norm.shape)}"
        )
    bsz, t_q, h_q = h_q_norm.shape
    bsz_c, kv_len, h_c = h_ctx_norm.shape
    if bsz < 1 or t_q < 1 or kv_len < 1:
        raise ValueError(f"Empty batch/query/context buffer rejected: B={bsz}, T_q={t_q}, KV={kv_len}")
    if bsz != bsz_c or h_q != span_head.hidden_size or h_c != span_head.hidden_size:
        raise ValueError(
            f"Shape mismatch for SpanDeltaHead(hidden_size={span_head.hidden_size}): "
            f"h_q_norm={tuple(h_q_norm.shape)}, h_ctx_norm={tuple(h_ctx_norm.shape)}"
        )
    if kv_mask.ndim != 2 or tuple(kv_mask.shape) != (bsz, kv_len):
        raise ValueError(f"kv_mask must have shape {(bsz, kv_len)}, got {tuple(kv_mask.shape)}")
    mask_bool = kv_mask.to(dtype=torch.bool)
    if q_abs_positions.ndim != 1 or q_abs_positions.shape[0] != t_q:
        raise ValueError(f"q_abs_positions must have shape {(t_q,)}, got {tuple(q_abs_positions.shape)}")
    if q_abs_positions.dtype == torch.bool or q_abs_positions.is_floating_point():
        raise ValueError(f"q_abs_positions must be an integer tensor, got {q_abs_positions.dtype}")
    q_pos = q_abs_positions.to(dtype=torch.long)
    if bool((q_pos < 0).any().item()) or bool((q_pos >= kv_len).any().item()):
        raise ValueError(f"q_abs_positions out of bounds for KV length {kv_len}")

    k_idx = torch.arange(kv_len, device=h_q_norm.device, dtype=torch.long).view(1, 1, kv_len)
    causal_valid = (k_idx <= q_pos.view(1, t_q, 1)) & mask_bool.view(bsz, 1, kv_len)
    if not bool(causal_valid.any(dim=-1).all().item()):
        raise ValueError("One or more queries have zero valid causal keys in kv_mask")

    preds = span_head.predict_span(h_q_norm, h_ctx_norm, mask_bool, q_pos)
    span_prob = preds["span_prob"].float()
    start_idx = preds["start_idx"].to(dtype=torch.long)
    end_idx = preds["end_idx"].to(dtype=torch.long)
    if not bool(torch.isfinite(span_prob).all().item()):
        raise ValueError("SpanDeltaHead.predict_span produced non-finite gate probabilities")
    q_pos_grid = q_pos.view(1, t_q).expand(bsz, t_q)
    if bool((start_idx < 0).any().item()) or bool((start_idx > q_pos_grid).any().item()):
        raise ValueError("Predicted start_idx violates causal query boundary")
    if bool((end_idx < start_idx).any().item()) or bool((end_idx > q_pos_grid).any().item()):
        raise ValueError("Predicted end_idx violates causal/start boundary")

    n_total = int(bsz * t_q)
    span_lens = (end_idx - start_idx + 1).float()
    out: dict[str, Any] = {
        "enabled": True,
        "proposals_evaluated": n_total,
        "mean_gate_prob": float(span_prob.mean().item()),
        "gate_positive_rate": float((span_prob >= float(gate_threshold)).float().mean().item()),
        "mean_span_len": float(span_lens.mean().item()),
    }

    if target_start_idx is not None:
        if tuple(target_start_idx.shape) != (bsz, t_q):
            raise ValueError(f"target_start_idx must have shape {(bsz, t_q)}, got {tuple(target_start_idx.shape)}")
        t_s = target_start_idx.to(device=start_idx.device, dtype=torch.long)
        s_match = start_idx == t_s
        out["start_match_rate"] = float(s_match.float().mean().item())
    else:
        s_match = None

    if target_end_idx is not None:
        if tuple(target_end_idx.shape) != (bsz, t_q):
            raise ValueError(f"target_end_idx must have shape {(bsz, t_q)}, got {tuple(target_end_idx.shape)}")
        t_e = target_end_idx.to(device=end_idx.device, dtype=torch.long)
        e_match = end_idx == t_e
        out["end_match_rate"] = float(e_match.float().mean().item())
        if s_match is not None:
            out["exact_span_match_rate"] = float((s_match & e_match).float().mean().item())

    if target_gate is not None:
        if tuple(target_gate.shape) != (bsz, t_q):
            raise ValueError(f"target_gate must have shape {(bsz, t_q)}, got {tuple(target_gate.shape)}")
        t_g = target_gate.to(device=span_prob.device, dtype=torch.float32)
        if not bool(torch.isfinite(t_g).all().item()):
            raise ValueError("target_gate contains non-finite values")
        out["gate_brier"] = float(((span_prob - t_g) ** 2).mean().item())
        out["gate_accuracy"] = float(((span_prob >= float(gate_threshold)) == (t_g >= 0.5)).float().mean().item())
        out["gate_mean_pred"] = float(span_prob.mean().item())
        out["gate_mean_true"] = float(t_g.mean().item())

    return out


# ---------------------------------------------------------------------------
# Pillar 2: BoundaryDeliberationLoop (ACT Statement-Boundary Recurrence)
# ---------------------------------------------------------------------------


class BoundaryDeliberationLoop(nn.Module):
    """Multi-step latent deliberation at structural/AST boundaries, hybrid-cache safe.

    Preserves `AdaptiveMiddleLoop` parameter names (`surprise_norm`, `surprise_proj`,
    `msg_down`, `msg_up`, `msg_gate`) for step-0-lossless v2 upgrades and uses
    `boundary_msg_up` (`ZeroInitLinear`) for extra steps `p >= 1` + `boundary_boost`
    initialized at `0.0` so both dense AND trained v2 models start at `0.0` logit diff!
    """

    accepts_input_ids: bool = True

    def __init__(
        self,
        hidden_size: int,
        start_idx: int,
        end_idx: int,
        max_passes: int = 3,
        msg_rank: int = 64,
        threshold: float = 0.5,
        rms_norm_eps: float = 1e-6,
        boundary_token_ids: list[int] | None = None,
    ):
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.start_idx = int(start_idx)
        self.end_idx = int(end_idx)
        self.max_passes = max(2, int(max_passes))
        self.msg_rank = int(msg_rank)
        self.threshold = float(threshold)

        self.surprise_norm = DeltaRMSNorm(self.hidden_size, eps=rms_norm_eps)
        self.surprise_proj = nn.Linear(self.hidden_size, 1, bias=True)

        extra_passes = max(1, self.max_passes - 1)
        self.msg_down = nn.Linear(2 * self.hidden_size, self.msg_rank, bias=False)
        self.msg_up = ZeroInitLinear(self.msg_rank, self.hidden_size, bias=False)
        self.boundary_msg_up = ZeroInitLinear(self.msg_rank, self.hidden_size, bias=False)
        self.msg_gate = nn.Parameter(torch.full((extra_passes,), 0.5))

        self.halt_proj = nn.Linear(self.hidden_size, extra_passes, bias=True)
        self.boundary_boost = nn.Parameter(torch.zeros(1))

        if boundary_token_ids:
            b_t = torch.tensor(sorted(set(int(x) for x in boundary_token_ids)), dtype=torch.long)
        else:
            b_t = torch.empty(0, dtype=torch.long)
        self.register_buffer("boundary_token_ids", b_t, persistent=True)

        self.last_ponder_cost: torch.Tensor | None = None
        self.reset_delta_parameters()

    def reset_delta_parameters(self) -> None:
        if self.surprise_proj.bias is not None and self.surprise_proj.bias.device.type != "meta":
            nn.init.zeros_(self.surprise_proj.bias)
        if self.halt_proj.bias is not None and self.halt_proj.bias.device.type != "meta":
            nn.init.constant_(self.halt_proj.bias, -1.0)
        if self.msg_gate.device.type != "meta":
            with torch.no_grad():
                self.msg_gate.fill_(0.5)
        if self.boundary_boost.device.type != "meta":
            with torch.no_grad():
                self.boundary_boost.zero_()
        self.msg_up.reset_parameters()
        self.boundary_msg_up.reset_parameters()

    def _boundary_mask(self, input_ids: torch.Tensor | None, like: torch.Tensor) -> torch.Tensor:
        if input_ids is None or self.boundary_token_ids.numel() == 0:
            return like.new_zeros((like.shape[0], like.shape[1], 1), dtype=torch.float32)
        b_ids = self.boundary_token_ids.to(device=input_ids.device)
        return torch.isin(input_ids, b_ids).unsqueeze(-1).to(torch.float32)

    def compute_surprise(
        self, h0: torch.Tensor, input_ids: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        b_mask = self._boundary_mask(input_ids, h0)
        s_logits = self.surprise_proj(self.surprise_norm(h0)) + (b_mask * self.boundary_boost.float()).to(h0.dtype)
        s_probs = torch.sigmoid(s_logits.float()).to(h0.dtype)
        return s_logits, s_probs

    def inject_message(
        self,
        h0: torch.Tensor,
        hp: torch.Tensor,
        weight_probs: torch.Tensor,
        pass_idx: int,
    ) -> torch.Tensor:
        g = torch.tanh(self.msg_gate[min(pass_idx, self.msg_gate.numel() - 1)].float()).to(h0.dtype)
        msg_in = torch.cat([h0, hp - h0], dim=-1)
        hidden_msg = F.silu(self.msg_down(msg_in))
        if pass_idx == 0:
            msg = self.msg_up(hidden_msg)
        else:
            msg = self.boundary_msg_up(hidden_msg)
        return weight_probs * g * msg

    def forward_middle(
        self,
        x: torch.Tensor,
        middle_blocks: nn.ModuleList | list[nn.Module],
        run_block_fn: Callable[..., tuple[torch.Tensor, torch.Tensor | None]],
        cos: torch.Tensor,
        sin: torch.Tensor,
        cache: Any | None,
        slot_start: int,
        use_cache: bool,
        force_recurrent: bool,
        cur_mask: torch.Tensor | None,
        kv_mask: torch.Tensor | None,
        extra_pass_mask_base: int = 0,
        input_ids: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None, int, torch.Tensor, torch.Tensor]:
        total_aux: torch.Tensor | None = None
        aux_layers = 0
        slot = slot_start

        for block in middle_blocks:
            x, aux = run_block_fn(
                block,
                x,
                cos,
                sin,
                cache,
                slot,
                use_cache,
                force_recurrent,
                cur_mask=cur_mask,
                kv_mask=kv_mask,
            )
            if aux is not None:
                total_aux = aux if total_aux is None else total_aux + aux
                aux_layers += 1
            slot += 1

        h0 = x
        s_logits, s_probs = self.compute_surprise(h0, input_ids=input_ids)
        b_mask = self._boundary_mask(input_ids, h0)
        if self.max_passes <= 1:
            self.last_ponder_cost = None
            return h0, total_aux, aux_layers, s_logits, s_probs

        bsz, seq_len, _ = h0.shape
        extra_passes = self.max_passes - 1
        h_accum = h0
        hp_prev = h0
        has_deltanet = any(getattr(b, "layer_type", "gqa") == "deltanet" for b in middle_blocks)
        self.hybrid_adaptive_skip_disabled = bool(has_deltanet)
        ponder_terms: list[torch.Tensor] = [s_probs.float().squeeze(-1)]
        # A4: Train and eval MUST evaluate the identical forward function.
        # Hybrid (DeltaNet+GQA) blocks require full-sequence coherence and never adaptively skip;
        # pure-GQA blocks skip inactive tokens uniformly in train and eval for any bsz >= 1.
        sparse_route = (not has_deltanet) and (self.threshold > 0.0)

        for p_idx in range(extra_passes):
            pass_slot_start = slot
            slot += len(middle_blocks)
            pass_key = extra_pass_mask_base + p_idx

            if p_idx == 0:
                step_probs = s_probs
            else:
                h_l = self.halt_proj(self.surprise_norm(hp_prev))[..., p_idx : p_idx + 1]
                h_l = h_l + (b_mask * self.boundary_boost.float()).to(h0.dtype)
                step_probs = torch.sigmoid(h_l.float()).to(h0.dtype)
                ponder_terms.append(step_probs.float().squeeze(-1))

            if sparse_route:
                active_full = step_probs.squeeze(-1) >= self.threshold
                if cur_mask is not None:
                    active_full = active_full & cur_mask.bool()
                if not bool(active_full.any()):
                    continue

                if bsz == 1:
                    act_idx = active_full[0].nonzero(as_tuple=True)[0]
                    hp = hp_prev[:, act_idx, :]
                    cos_p = cos[:, act_idx, :] if cos.shape[1] == seq_len else cos
                    sin_p = sin[:, act_idx, :] if sin.shape[1] == seq_len else sin
                    for b_offset, block in enumerate(middle_blocks):
                        hp, aux = run_block_fn(
                            block,
                            hp,
                            cos_p,
                            sin_p,
                            cache,
                            pass_slot_start + b_offset,
                            use_cache,
                            force_recurrent,
                            cur_mask=None,
                            kv_mask=None,
                        )
                        if aux is not None:
                            total_aux = aux if total_aux is None else total_aux + aux
                            aux_layers += 1
                    if use_cache and cache is not None and hasattr(cache, "adaptive_kv_mask"):
                        if int(act_idx.numel()) < seq_len and hasattr(cache, "_adaptive_packed"):
                            cache._adaptive_packed = True
                        prev_p_mask = cache.adaptive_kv_mask.get(pass_key)
                        act_ones = torch.ones(1, int(act_idx.numel()), device=hp.device, dtype=torch.long)
                        cache.adaptive_kv_mask[pass_key] = (
                            torch.cat([prev_p_mask.to(device=hp.device, dtype=torch.long), act_ones], dim=1)
                            if prev_p_mask is not None
                            else act_ones
                        ).detach()
                    delta_act = self.inject_message(h0[:, act_idx, :], hp, step_probs[:, act_idx, :], p_idx)
                    h_accum = h_accum.clone()
                    h_accum[:, act_idx, :] = h_accum[:, act_idx, :] + delta_act
                    hp_next = hp_prev.clone()
                    hp_next[:, act_idx, :] = hp
                    hp_prev = hp_next
                else:
                    counts = active_full.sum(dim=1)
                    max_act = int(counts.max().item())
                    if max_act < seq_len:
                        # Packed token skip across bsz > 1: run only max_act tokens instead of full seq_len.
                        act_mask = (
                            torch.arange(max_act, device=hp_prev.device).unsqueeze(0) < counts.unsqueeze(1)
                        )
                        row_pos = torch.zeros((bsz, max_act), device=hp_prev.device, dtype=torch.long)
                        row_slices: list[torch.Tensor] = []
                        for b in range(bsz):
                            idx_b = active_full[b].nonzero(as_tuple=True)[0]
                            row_slices.append(idx_b)
                            if idx_b.numel() > 0:
                                row_pos[b, : idx_b.numel()] = idx_b
                        pos_h = row_pos.unsqueeze(-1).expand(-1, -1, hp_prev.shape[-1])
                        hp = torch.gather(hp_prev, 1, pos_h)
                        cos_src = cos.expand(bsz, -1, -1) if cos.shape[0] == 1 else cos
                        sin_src = sin.expand(bsz, -1, -1) if sin.shape[0] == 1 else sin
                        if cos_src.shape[1] == seq_len:
                            pos_r = row_pos.unsqueeze(-1).expand(-1, -1, cos_src.shape[-1])
                            cos_p = torch.gather(cos_src, 1, pos_r)
                            sin_p = torch.gather(sin_src, 1, pos_r)
                        else:
                            cos_p, sin_p = cos_src, sin_src

                        act_cur = act_mask.to(dtype=torch.long)
                        prev_p_mask = (
                            cache.adaptive_kv_mask.get(pass_key)
                            if cache is not None and hasattr(cache, "adaptive_kv_mask")
                            else None
                        )
                        act_kv = (
                            torch.cat([prev_p_mask.to(device=act_cur.device, dtype=act_cur.dtype), act_cur], dim=1)
                            if prev_p_mask is not None
                            else act_cur
                        )
                        if use_cache and cache is not None and hasattr(cache, "adaptive_kv_mask"):
                            cache.adaptive_kv_mask[pass_key] = act_kv.detach()

                        for b_offset, block in enumerate(middle_blocks):
                            hp, aux = run_block_fn(
                                block,
                                hp,
                                cos_p,
                                sin_p,
                                cache,
                                pass_slot_start + b_offset,
                                use_cache,
                                force_recurrent,
                                cur_mask=act_cur,
                                kv_mask=act_kv,
                            )
                            if aux is not None:
                                total_aux = aux if total_aux is None else total_aux + aux
                                aux_layers += 1

                        h0_pack = torch.gather(h0, 1, pos_h)
                        sp_pack = torch.gather(step_probs, 1, row_pos.unsqueeze(-1))
                        delta_pack = self.inject_message(h0_pack, hp, sp_pack, p_idx)
                        delta_pack = delta_pack * act_mask.unsqueeze(-1).to(delta_pack.dtype)
                        h_accum = h_accum.clone()
                        h_accum.scatter_add_(1, pos_h, delta_pack)
                        hp_next = hp_prev.clone()
                        for b in range(bsz):
                            idx_b = row_slices[b]
                            if idx_b.numel() > 0:
                                hp_next[b, idx_b, :] = hp[b, : idx_b.numel(), :]
                        hp_prev = hp_next
                    else:
                        act_cur = active_full.to(dtype=torch.long)
                        prev_p_mask = (
                            cache.adaptive_kv_mask.get(pass_key)
                            if cache is not None and hasattr(cache, "adaptive_kv_mask")
                            else None
                        )
                        act_kv = (
                            torch.cat([prev_p_mask.to(device=act_cur.device, dtype=act_cur.dtype), act_cur], dim=1)
                            if prev_p_mask is not None
                            else act_cur
                        )
                        if use_cache and cache is not None and hasattr(cache, "adaptive_kv_mask"):
                            cache.adaptive_kv_mask[pass_key] = act_kv.detach()
                        hp = hp_prev
                        for b_offset, block in enumerate(middle_blocks):
                            hp, aux = run_block_fn(
                                block,
                                hp,
                                cos,
                                sin,
                                cache,
                                pass_slot_start + b_offset,
                                use_cache,
                                force_recurrent,
                                cur_mask=act_cur,
                                kv_mask=act_kv,
                            )
                            if aux is not None:
                                total_aux = aux if total_aux is None else total_aux + aux
                                aux_layers += 1
                        delta = self.inject_message(h0, hp, step_probs, p_idx)
                        act_f = active_full.unsqueeze(-1).to(delta.dtype)
                        h_accum = h_accum + delta * act_f
                        hp_prev = torch.where(active_full.unsqueeze(-1), hp, hp_prev)
            else:
                # Sequence-coherent pass (hybrid DeltaNet+GQA OR threshold<=0):
                # Identical continuous evaluation in both train and eval modes (no adaptive skipping).
                hp = hp_prev
                for b_offset, block in enumerate(middle_blocks):
                    hp, aux = run_block_fn(
                        block,
                        hp,
                        cos,
                        sin,
                        cache,
                        pass_slot_start + b_offset,
                        use_cache,
                        force_recurrent,
                        cur_mask=cur_mask,
                        kv_mask=kv_mask,
                    )
                    if aux is not None:
                        total_aux = aux if total_aux is None else total_aux + aux
                        aux_layers += 1
                delta = self.inject_message(h0, hp, step_probs, p_idx)
                if cur_mask is not None:
                    delta = delta * cur_mask.to(dtype=delta.dtype).unsqueeze(-1)
                h_accum = h_accum + delta
                hp_prev = hp

        stacked_p = torch.stack(ponder_terms, dim=0).mean(dim=0)  # [B, T]
        if cur_mask is not None:
            m = cur_mask.float()
            self.last_ponder_cost = (stacked_p * m).sum() / m.sum().clamp(min=1.0)
        else:
            self.last_ponder_cost = stacked_p.mean()

        return h_accum, total_aux, aux_layers, s_logits, s_probs


# ---------------------------------------------------------------------------
# Pillar 3: LineExecutionCritic & Statement-Level Tree Search + MTP Drafts
# ---------------------------------------------------------------------------


class LineExecutionCritic(_dc.MentalCompilerHead):
    """Per-token / per-statement execution critic predicting pass risk (detached trunk by default)."""

    is_line_critic: bool = True

    def __init__(
        self,
        hidden_size: int,
        hidden_dim: int = 256,
        rms_norm_eps: float = 1e-6,
        *,
        enable_fault_noop_heads: bool = False,
        detach_trunk: bool = True,
    ):
        super().__init__(
            hidden_size=hidden_size,
            hidden_dim=hidden_dim,
            rms_norm_eps=rms_norm_eps,
            detach_trunk=detach_trunk,
        )
        self.enable_fault_noop_heads = bool(enable_fault_noop_heads)
        if self.enable_fault_noop_heads:
            self.fault_head = nn.Linear(self.hidden_dim, 1, bias=True)
            self.noop_head = nn.Linear(self.hidden_dim, 1, bias=True)
            with torch.no_grad():
                nn.init.constant_(self.fault_head.bias, -1.0)
                nn.init.constant_(self.noop_head.bias, -1.0)
        else:
            self.fault_head = None
            self.noop_head = None

    def forward_critic(
        self,
        hidden_states: torch.Tensor,
        *,
        detach_trunk: bool | None = None,
    ) -> dict[str, torch.Tensor]:
        use_detach = self.detach_trunk if detach_trunk is None else bool(detach_trunk)
        h_in = hidden_states.detach() if use_detach else hidden_states
        h = F.silu(self.fc1(self.norm(h_in)))
        pass_logits = self.fc2(h)
        pass_probs = torch.sigmoid(pass_logits.float()).to(hidden_states.dtype)
        if self.fault_head is not None and self.noop_head is not None:
            fault_logits = self.fault_head(h)
            noop_logits = self.noop_head(h)
            fault_probs = torch.sigmoid(fault_logits.float()).to(hidden_states.dtype)
            noop_probs = torch.sigmoid(noop_logits.float()).to(hidden_states.dtype)
            survival = (
                pass_probs.float() * (1.0 - 0.5 * fault_probs.float()) * (1.0 - 0.5 * noop_probs.float())
            ).clamp(0.0, 1.0)
        else:
            fault_logits = pass_logits.new_full(pass_logits.shape, -10.0)
            noop_logits = pass_logits.new_full(pass_logits.shape, -10.0)
            fault_probs = torch.zeros_like(pass_probs)
            noop_probs = torch.zeros_like(pass_probs)
            survival = pass_probs.float().clamp(0.0, 1.0)
        return {
            "pass_logits": pass_logits,
            "pass_probs": pass_probs,
            "fault_logits": fault_logits,
            "fault_probs": fault_probs,
            "noop_logits": noop_logits,
            "noop_probs": noop_probs,
            "survival_scores": survival.to(hidden_states.dtype),
        }


def compute_line_critic_loss(
    critic: LineExecutionCritic,
    hidden_states: torch.Tensor,
    prompt_len: int,
    *,
    passed: float,
    fault_token_pos: int | None = None,
    is_noop: bool = False,
) -> torch.Tensor:
    """Supervise `pass_head`, plus `fault_head` & `noop_head` when opted in."""
    c_out = critic.forward_critic(hidden_states[:, prompt_len - 1 : -1, :])
    pass_l = c_out["pass_logits"][0, :, 0].float()
    if pass_l.numel() == 0:
        return hidden_states.new_zeros((), dtype=torch.float32)

    p_tgt = torch.full_like(pass_l, float(passed))
    loss_pass = 0.4 * F.binary_cross_entropy_with_logits(pass_l, p_tgt) + 0.6 * F.binary_cross_entropy_with_logits(
        pass_l[-min(4, pass_l.numel()) :], p_tgt[-min(4, pass_l.numel()) :]
    )

    if critic.fault_head is None or critic.noop_head is None:
        return loss_pass

    fault_l = c_out["fault_logits"][0, :, 0].float()
    noop_l = c_out["noop_logits"][0, :, 0].float()
    f_tgt = torch.zeros_like(fault_l)
    if float(passed) < 0.5:
        if fault_token_pos is not None:
            rel = max(0, min(int(fault_token_pos), fault_l.numel() - 1))
            f_tgt[rel:] = 1.0
        else:
            f_tgt[-min(8, fault_l.numel()) :] = 1.0
    loss_fault = F.binary_cross_entropy_with_logits(fault_l, f_tgt)

    n_tgt = torch.full_like(noop_l, 1.0 if is_noop else 0.0)
    loss_noop = F.binary_cross_entropy_with_logits(noop_l, n_tgt)

    return loss_pass + 0.5 * loss_fault + 0.3 * loss_noop


class _BoundaryStopCriteria(StoppingCriteria):
    def __init__(self, start_len: int, boundary_ids: set[int]):
        super().__init__()
        self.start_len = int(start_len)
        self.boundary_ids = boundary_ids

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor, **kwargs) -> bool:
        if input_ids.shape[1] <= self.start_len + 1:
            return False
        return int(input_ids[0, -1].item()) in self.boundary_ids


@torch.no_grad()
def _score_segment_critic(
    model: Any,
    full_ids: torch.Tensor,
    seg_start_pos: int,
    eos_set: set[int],
    pad_token_id: int | None,
) -> dict[str, float]:
    critic = getattr(model, "mental_compiler_head", None)
    resp = full_ids[0, seg_start_pos:]
    valid = torch.ones_like(resp, dtype=torch.bool)
    if pad_token_id is not None:
        valid = valid & (resp != int(pad_token_id))
    if eos_set:
        for idx in range(resp.numel()):
            if int(resp[idx].item()) in eos_set:
                if idx + 1 < resp.numel():
                    valid[idx + 1 :] = False
                break
    n_valid = int(valid.sum().item())
    if critic is None or n_valid == 0:
        return {"survival": 0.5, "pass_prob": 0.5, "max_fault": 0.0, "tail_noop": 0.0, "len": n_valid}

    # Prefer LineExecutionCritic.forward_critic when available (single trunk forward pass)
    if getattr(critic, "is_line_critic", False) and hasattr(model, "model"):
        m_out = model.model(input_ids=full_ids, use_cache=False, return_dict=True)
        c_dict = critic.forward_critic(m_out.last_hidden_state[:, seg_start_pos - 1 : seg_start_pos - 1 + resp.numel(), :])
        surv_v = c_dict["survival_scores"][0, :, 0].float()[valid]
        pass_v = c_dict["pass_probs"][0, :, 0].float()[valid]
        flt_v = c_dict["fault_probs"][0, :, 0].float()[valid]
        noop_v = c_dict["noop_probs"][0, :, 0].float()[valid]
        mean_surv = float(0.4 * surv_v.mean().item() + 0.6 * surv_v[-min(4, surv_v.numel()) :].mean().item())
        return {
            "survival": mean_surv,
            "pass_prob": float(pass_v[-min(4, pass_v.numel()) :].mean().item()),
            "max_fault": float(flt_v.max().item()),
            "tail_noop": float(noop_v[-min(4, noop_v.numel()) :].mean().item()),
            "len": n_valid,
        }

    sc = _dc._score_candidate_sequence(model, full_ids, seg_start_pos, pad_token_id=pad_token_id)
    return {
        "survival": float(sc["mc_score"]),
        "pass_prob": float(sc["mc_score"]),
        "max_fault": 0.0,
        "tail_noop": 0.0,
        "len": n_valid,
    }


def _uncached_suffix(prefix_ids: torch.Tensor, past_key_values: Any | None) -> torch.Tensor:
    """Return the tokens of ``prefix_ids`` that the cache does not cover yet (always at least one token).

    ``speculative_mtp_step`` hands back a cache covering every returned token except the last one, so a cache that
    already covers the whole prefix is a caller error: re-feeding the last token would double-count it in the KV
    cache and in every recurrent (DeltaNet / Conv1d / Engram) state.
    """
    past_len = (
        int(past_key_values.get_seq_length())
        if (past_key_values is not None and hasattr(past_key_values, "get_seq_length"))
        else 0
    )
    if past_len >= prefix_ids.shape[1]:
        raise ValueError(
            f"past_key_values covers {past_len} tokens but prefix_ids has only {prefix_ids.shape[1]}; the cache "
            "must cover strictly fewer tokens than the prefix (pass the cache returned by the previous step)."
        )
    return prefix_ids[:, past_len:]


def _normalize_eos_set(eos_token_id: int | list[int] | tuple[int, ...] | set[int] | None) -> set[int]:
    if eos_token_id is None:
        return set()
    if isinstance(eos_token_id, int):
        return {int(eos_token_id)}
    return {int(x) for x in eos_token_id}


def _mtp_logits_from_hidden(
    model: Any,
    h_all: torch.Tensor,
    in_ids: torch.Tensor,
    cache: Any | None,
    *,
    select_last_only: bool,
    cap: float,
) -> torch.Tensor:
    """Compute LM-head (or Delta/SpanDelta head) logits from backbone hidden states, updating copy-context cache."""
    delta_head = getattr(model, "delta_head", None)
    if delta_head is not None:
        h_norm, k_all, ids_all, kv_mask, delta_past = delta_head.prepare_copy_context(
            h_all, in_ids, cache=cache, use_cache=True
        )
        span_kw = (
            {"k_cont_all": getattr(delta_head, "_last_k_cont_all", None)}
            if getattr(delta_head, "is_span_delta", False)
            else {}
        )
        if select_last_only:
            h_sel = h_all[:, -1:, :]
            h_norm_sel = h_norm[:, -1:, :]
            q_abs = torch.tensor([delta_past + in_ids.shape[1] - 1], device=h_all.device, dtype=torch.long)
        else:
            h_sel = h_all
            h_norm_sel = h_norm
            q_abs = delta_past + torch.arange(h_all.shape[1], device=h_all.device, dtype=torch.long)
        logits, *_ = delta_head.forward_logits(
            h_sel,
            h_norm_sel,
            model.lm_head.weight,
            q_abs_positions=q_abs,
            k_all=k_all,
            ids_all=ids_all,
            kv_mask=kv_mask,
            softcap=cap,
            fp32_softcap=True,
            **span_kw,
        )
        return logits

    h_sel = h_all[:, -1:, :] if select_last_only else h_all
    logits = F.linear(h_sel, model.lm_head.weight).float()
    if cap > 0.0:
        logits = cap * torch.tanh(logits / cap)
    return logits


def _mtp_draft_from_hidden(
    model: Any,
    head: nn.Module,
    h_prev: torch.Tensor,
    cur_tok: torch.Tensor,
    *,
    cap: float,
) -> torch.Tensor:
    """Draft the next token from ``head(h_prev, embed(cur_tok))`` aligned with MTP training."""
    emb = model.model.embed_tokens(cur_tok)
    h2 = head(h_prev, emb)
    l2 = F.linear(h2, model.lm_head.weight).float()
    if cap > 0.0:
        l2 = cap * torch.tanh(l2 / cap)
    return l2[:, -1, :].argmax(dim=-1, keepdim=True)


@torch.no_grad()
def speculative_mtp_step(
    model: Any,
    prefix_ids: torch.LongTensor,
    past_key_values: Any | None = None,
    *,
    return_cache: bool = False,
    emit_verifier_tokens: bool = False,
    max_new_tokens: int | None = None,
    eos_token_id: int | list[int] | tuple[int, ...] | set[int] | None = None,
) -> tuple[torch.Tensor, int] | tuple[torch.Tensor, int, Any]:
    """Perform a lossless 2-token MTP speculative greedy step with KV/DeltaNet caching enabled (`use_cache=True`).

    Cache contract (input and output): ``past_key_values`` covers every token of ``prefix_ids`` except the last
    ``>= 1`` tokens, which this step feeds. The returned cache covers every returned token except the last one, so
    it can be passed straight back with the returned ids. The verify pass appends the two draft tokens to the
    cache; they are rolled back (``crop`` for a pure KV cache, a pre-verify snapshot when recurrent DeltaNet /
    Conv1d / Engram state cannot be cropped) so a rejected draft never leaves state behind and an accepted one is
    not fed twice on the next hop.

    When ``emit_verifier_tokens=True``, also emits the verifier's exact greedy correction token ``v2`` on
    rejection (2 tokens emitted) and the verifier's exact greedy bonus token ``v3`` on acceptance (3 tokens
    emitted), respecting ``max_new_tokens`` and ``eos_token_id``.
    """
    if prefix_ids.ndim != 2 or prefix_ids.shape[0] != 1:
        raise ValueError(f"speculative_mtp_step requires shape (1, T), got {tuple(prefix_ids.shape)}")
    if max_new_tokens is not None and int(max_new_tokens) <= 0:
        return (prefix_ids, 0, past_key_values) if return_cache else (prefix_ids, 0)

    eos_set = _normalize_eos_set(eos_token_id)
    mtp_heads = getattr(model, "mtp_heads", None)
    if mtp_heads is None or len(mtp_heads) == 0:
        in_ids = _uncached_suffix(prefix_ids, past_key_values)
        out = model(input_ids=in_ids, past_key_values=past_key_values, logits_to_keep=1, use_cache=True)
        tok1 = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
        next_ids = torch.cat([prefix_ids, tok1], dim=1)
        out_cache = getattr(out, "cache", None) if getattr(out, "cache", None) is not None else out.past_key_values
        return (next_ids, 0, out_cache) if return_cache else (next_ids, 0)

    in_ids = _uncached_suffix(prefix_ids, past_key_values)
    m_out = model.model(
        input_ids=in_ids,
        past_key_values=past_key_values,
        use_cache=True,
        return_dict=True,
    )
    cache = getattr(m_out, "cache", None) if getattr(m_out, "cache", None) is not None else m_out.past_key_values
    h_all = m_out.last_hidden_state
    h_last = h_all[:, -1:, :]
    cap = float(getattr(model.config, "logit_softcap", 0.0))

    l1 = _mtp_logits_from_hidden(model, h_all, in_ids, cache, select_last_only=True, cap=cap)
    tok1 = l1[:, -1, :].argmax(dim=-1, keepdim=True)

    # If the budget or EOS stops immediately after tok1, skip drafting and verifying extra tokens.
    if (max_new_tokens is not None and int(max_new_tokens) == 1) or (
        eos_set and int(tok1[0, 0].item()) in eos_set
    ):
        next_ids = torch.cat([prefix_ids, tok1], dim=1)
        return (next_ids, 0, cache) if return_cache else (next_ids, 0)

    tok2_draft = _mtp_draft_from_hidden(model, mtp_heads[0], h_last, tok1, cap=cap)

    # Verify draft tokens in one 2-token cached step against prefix KV/DeltaNet state. The verify pass mutates the
    # cache in place (it appends both draft tokens), so keep a way back to the "prefix only" state.
    croppable = bool(getattr(cache, "is_croppable", False)) and hasattr(cache, "crop")
    prefix_len = int(prefix_ids.shape[1])
    pre_verify = None if croppable else copy.deepcopy(cache)
    draft_2 = torch.cat([tok1, tok2_draft], dim=1)
    ver_out = model(input_ids=draft_2, past_key_values=cache, logits_to_keep=2, use_cache=True)
    v2 = ver_out.logits[:, 0, :].argmax(dim=-1, keepdim=True)
    ver_cache = (
        getattr(ver_out, "cache", None)
        if getattr(ver_out, "cache", None) is not None
        else ver_out.past_key_values
    )
    accepted = torch.equal(v2, tok2_draft)
    if not emit_verifier_tokens:
        if accepted:
            new_tokens = [tok1, tok2_draft]
            keep = prefix_len + 1
        else:
            new_tokens = [tok1]
            keep = prefix_len
    else:
        if accepted:
            v3 = ver_out.logits[:, 1, :].argmax(dim=-1, keepdim=True)
            cand = [tok1, tok2_draft, v3]
        else:
            cand = [tok1, v2]
        emitted: list[torch.Tensor] = []
        budget = None if max_new_tokens is None else int(max_new_tokens)
        for tok in cand:
            emitted.append(tok)
            if budget is not None and len(emitted) >= budget:
                break
            if eos_set and int(tok[0, 0].item()) in eos_set:
                break
        new_tokens = emitted
        keep = prefix_len + len(new_tokens) - 1

    next_ids = torch.cat([prefix_ids, *new_tokens], dim=1)
    if keep == prefix_len + 2:
        out_cache = ver_cache
    elif croppable:
        # Pure KV state: drop the draft rows that are not part of the returned sequence's "all but last" prefix.
        ver_cache.crop(keep)
        out_cache = ver_cache
    else:
        out_cache = pre_verify
        if keep == prefix_len + 1:
            # The snapshot ends at the prefix; advance it over tok1 only.
            model(input_ids=tok1, past_key_values=out_cache, logits_to_keep=1, use_cache=True)
    if return_cache:
        return next_ids, int(accepted), out_cache
    return next_ids, int(accepted)


@torch.no_grad()
def generate_mtp_speculative(
    model: Any,
    input_ids: torch.LongTensor,
    *,
    max_new_tokens: int,
    eos_token_id: int | list[int] | tuple[int, ...] | set[int] | None = None,
    return_stats: bool = False,
) -> torch.LongTensor | tuple[torch.LongTensor, dict[str, Any]]:
    """Lossless greedy generation with MTP verifier token emission and steady-state hidden-state reuse.

    Runs initial prefill once, then on each steady-state step runs a single 2-token ``model.model`` forward on
    ``[tok_cur, tok_draft]``:
      - On rejection (``v_next != tok_draft``): emits ``v_next`` (verifier correction) and reuses ``h_after_cur``
        paired with ``embed(v_next)`` to draft the next token without an extra trunk call.
      - On acceptance (``v_next == tok_draft``): emits ``[tok_draft, v_bonus]`` (2 newly verified tokens from 1
        target forward!) and reuses ``h_after_draft`` paired with ``embed(v_bonus)`` for the next draft.
    """
    if input_ids.ndim != 2 or input_ids.shape[0] != 1:
        raise ValueError(f"generate_mtp_speculative requires shape (1, T), got {tuple(input_ids.shape)}")
    budget = int(max_new_tokens)
    if budget <= 0:
        stats = {
            "generated_tokens": 0,
            "target_forwards": 0,
            "draft_steps": 0,
            "accepted": 0,
            "rejected": 0,
            "acceptance_rate": 0.0,
            "tokens_per_forward": 0.0,
        }
        return (input_ids.clone(), stats) if return_stats else input_ids.clone()

    eos_set = _normalize_eos_set(eos_token_id)
    was_training = bool(getattr(model, "training", False))
    if was_training:
        model.eval()
    try:
        mtp_heads = getattr(model, "mtp_heads", None)
        cap = float(getattr(model.config, "logit_softcap", 0.0))
        seq = input_ids.clone()
        generated = 0
        target_forwards = 0
        draft_steps = 0
        accepted_cnt = 0
        rejected_cnt = 0

        if mtp_heads is None or len(mtp_heads) == 0:
            cache = None
            cur_in = seq
            while generated < budget:
                out = model(input_ids=cur_in, past_key_values=cache, logits_to_keep=1, use_cache=True)
                target_forwards += 1
                cache = getattr(out, "cache", None) if getattr(out, "cache", None) is not None else out.past_key_values
                tok = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
                seq = torch.cat([seq, tok], dim=1)
                generated += 1
                if eos_set and int(tok[0, 0].item()) in eos_set:
                    break
                cur_in = tok
            stats = {
                "generated_tokens": generated,
                "target_forwards": target_forwards,
                "draft_steps": 0,
                "accepted": 0,
                "rejected": 0,
                "acceptance_rate": 0.0,
                "tokens_per_forward": float(generated) / max(1, target_forwards),
            }
            return (seq, stats) if return_stats else seq

        # Prefill once: produces h_last at position L-1 and greedy tok_cur at position L.
        m_out = model.model(input_ids=seq, use_cache=True, return_dict=True)
        target_forwards += 1
        cache = getattr(m_out, "cache", None) if getattr(m_out, "cache", None) is not None else m_out.past_key_values
        h_all = m_out.last_hidden_state
        h_last = h_all[:, -1:, :]
        l1 = _mtp_logits_from_hidden(model, h_all, seq, cache, select_last_only=True, cap=cap)
        tok_cur = l1[:, -1, :].argmax(dim=-1, keepdim=True)
        seq = torch.cat([seq, tok_cur], dim=1)
        generated += 1

        head0 = mtp_heads[0]
        delta_head = getattr(model, "delta_head", None)
        while generated < budget and not (eos_set and int(tok_cur[0, 0].item()) in eos_set):
            tok_draft = _mtp_draft_from_hidden(model, head0, h_last, tok_cur, cap=cap)
            croppable = bool(getattr(cache, "is_croppable", False)) and hasattr(cache, "crop")
            pre_step = None if croppable else copy.deepcopy(cache)

            draft_2 = torch.cat([tok_cur, tok_draft], dim=1)
            v_out = model.model(input_ids=draft_2, past_key_values=cache, use_cache=True, return_dict=True)
            target_forwards += 1
            draft_steps += 1
            v_cache = getattr(v_out, "cache", None) if getattr(v_out, "cache", None) is not None else v_out.past_key_values
            h_2 = v_out.last_hidden_state
            logits_2 = _mtp_logits_from_hidden(model, h_2, draft_2, v_cache, select_last_only=False, cap=cap)

            v_next = logits_2[:, 0, :].argmax(dim=-1, keepdim=True)
            if torch.equal(v_next, tok_draft):
                accepted_cnt += 1
                seq = torch.cat([seq, tok_draft], dim=1)
                generated += 1
                if generated >= budget or (eos_set and int(tok_draft[0, 0].item()) in eos_set):
                    break
                v_bonus = logits_2[:, 1, :].argmax(dim=-1, keepdim=True)
                seq = torch.cat([seq, v_bonus], dim=1)
                generated += 1
                if generated >= budget or (eos_set and int(v_bonus[0, 0].item()) in eos_set):
                    break
                tok_cur = v_bonus
                h_last = h_2[:, 1:2, :]
                cache = v_cache
            else:
                rejected_cnt += 1
                seq = torch.cat([seq, v_next], dim=1)
                generated += 1
                if generated >= budget or (eos_set and int(v_next[0, 0].item()) in eos_set):
                    break
                keep = int(seq.shape[1]) - 1
                if croppable:
                    v_cache.crop(keep)
                    cache = v_cache
                else:
                    cache = pre_step
                    r_out = model.model(input_ids=tok_cur, past_key_values=cache, use_cache=True, return_dict=True)
                    target_forwards += 1
                    cache = (
                        getattr(r_out, "cache", None)
                        if getattr(r_out, "cache", None) is not None
                        else r_out.past_key_values
                    )
                    if delta_head is not None:
                        delta_head.prepare_copy_context(r_out.last_hidden_state, tok_cur, cache=cache, use_cache=True)
                tok_cur = v_next
                h_last = h_2[:, 0:1, :]

        stats = {
            "generated_tokens": generated,
            "target_forwards": target_forwards,
            "draft_steps": draft_steps,
            "accepted": accepted_cnt,
            "rejected": rejected_cnt,
            "acceptance_rate": float(accepted_cnt) / max(1, draft_steps),
            "tokens_per_forward": float(generated) / max(1, target_forwards),
        }
        return (seq, stats) if return_stats else seq
    finally:
        if was_training:
            model.train()


def generate_v3_tree_search(
    model: Any,
    input_ids: torch.LongTensor,
    attention_mask: torch.Tensor | None = None,
    *,
    k: int = 4,
    max_new_tokens: int = 256,
    temperatures: tuple[float, ...] | list[float] | None = (0.25, 0.45, 0.65),
    top_p: float = 0.9,
    branch_horizon: int = 40,
    newline_token_ids: list[int] | tuple[int, ...] | None = None,
    min_margin: float | None = None,
    uncertainty_threshold: float | None = None,
    fault_ceiling: float | None = None,
    eos_token_id: Any = None,
    pad_token_id: Any = None,
    seed: int = 42,
    return_details: bool = False,
    enable_span_proposals: bool = False,
    span_gate_threshold: float = 0.5,
    **generate_kwargs,
) -> torch.LongTensor | tuple[torch.LongTensor, dict[str, Any]]:
    """100% unassisted statement-level critic tree search for Orrery-v3."""
    if k < 1:
        raise ValueError(f"k must be >= 1, got {k}")
    if pad_token_id is None:
        pad_token_id = getattr(model.config, "pad_token_id", 0)
    if eos_token_id is None:
        eos_token_id = getattr(model.config, "eos_token_id", 2)
    eos_list = [int(e) for e in eos_token_id] if isinstance(eos_token_id, (list, tuple)) else ([int(eos_token_id)] if eos_token_id is not None else [])
    eos_set = set(eos_list)
    pad_fill = 0 if pad_token_id is None else int(pad_token_id)

    eff_margin = float(getattr(model.config, "critic_min_margin", 0.025)) if min_margin is None else float(min_margin)
    eff_unc = float(getattr(model.config, "critic_uncertainty_threshold", 0.88)) if uncertainty_threshold is None else float(uncertainty_threshold)
    eff_fault = float(getattr(model.config, "critic_fault_ceiling", 0.35)) if fault_ceiling is None else float(fault_ceiling)
    nl_set = set(int(x) for x in (newline_token_ids or ()))
    horizon = max(4, int(branch_horizon))

    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            def _attach_span_proposals(
                out_seq: torch.Tensor,
                seq_mask: torch.Tensor,
                details: dict[str, Any],
            ) -> dict[str, Any]:
                if not enable_span_proposals:
                    return details
                delta_head = getattr(model, "delta_head", None)
                if not isinstance(delta_head, SpanDeltaHead) or out_seq.shape[1] < 1:
                    details["span_proposals"] = {"enabled": False, "proposals_evaluated": 0}
                    return details
                out_backbone = model.model(
                    input_ids=out_seq,
                    attention_mask=seq_mask,
                    use_cache=False,
                    return_dict=True,
                )
                h_norm, _k_all, _ids_all, kv_mask, _past = delta_head.prepare_copy_context(
                    out_backbone.last_hidden_state,
                    out_seq,
                    cur_mask=seq_mask,
                    use_cache=False,
                )
                kv_bool = kv_mask.to(dtype=torch.bool)
                q_len = int(h_norm.shape[1])
                q_pos = torch.arange(q_len, device=h_norm.device, dtype=torch.long)
                k_idx = torch.arange(kv_bool.shape[1], device=h_norm.device, dtype=torch.long).view(1, 1, -1)
                causal_valid = (k_idx <= q_pos.view(1, q_len, 1)) & kv_bool.view(kv_bool.shape[0], 1, -1)
                row_has_valid = causal_valid.any(dim=-1)
                if bool(row_has_valid.all().item()):
                    details["span_proposals"] = delta_head.evaluate_proposals(
                        h_norm,
                        h_norm,
                        kv_bool,
                        q_pos,
                        enable_span_proposals=True,
                        gate_threshold=span_gate_threshold,
                    )
                else:
                    valid_q_mask = row_has_valid.all(dim=0)
                    if bool(valid_q_mask.any().item()):
                        valid_q_pos = torch.nonzero(valid_q_mask, as_tuple=False).squeeze(-1)
                        details["span_proposals"] = delta_head.evaluate_proposals(
                            h_norm[:, valid_q_pos, :],
                            h_norm,
                            kv_bool,
                            valid_q_pos,
                            enable_span_proposals=True,
                            gate_threshold=span_gate_threshold,
                        )
                    else:
                        details["span_proposals"] = {"enabled": False, "proposals_evaluated": 0}
                return details

            if max_new_tokens <= 0 or k == 1 or getattr(model, "mental_compiler_head", None) is None:
                seq = model.generate(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    do_sample=False,
                    max_new_tokens=max(1, int(max_new_tokens)) if max_new_tokens > 0 else 1,
                    use_cache=True,
                    eos_token_id=eos_token_id,
                    pad_token_id=pad_token_id,
                )
                if max_new_tokens <= 0:
                    seq = input_ids
                if not return_details:
                    return seq
                seq_mask = torch.ones(seq.shape, dtype=torch.bool, device=seq.device)
                if attention_mask is not None and attention_mask.shape[0] == seq.shape[0]:
                    prefix_len = min(int(attention_mask.shape[1]), int(seq.shape[1]))
                    seq_mask[:, :prefix_len] = attention_mask[:, :prefix_len].to(
                        device=seq.device, dtype=torch.bool
                    )
                details_fb: dict[str, Any] = {"k": 1, "branches": 0, "early_exits": 1}
                return seq, _attach_span_proposals(seq, seq_mask, details_fb)

            bsz = input_ids.shape[0]
            rows_out: list[torch.Tensor] = []
            rows_meta: list[dict[str, Any]] = []
            temp_list = [max(1e-3, float(t)) for t in (temperatures or (0.25, 0.45, 0.65))]
            while len(temp_list) < k - 1:
                temp_list.append(temp_list[-1])
            temp_list = temp_list[: k - 1]

            for b in range(bsz):
                cur_seq = input_ids[b : b + 1]
                prompt_len = int(cur_seq.shape[1])
                remaining = int(max_new_tokens)
                branches_taken = 0
                early_exits = 0
                steps_meta = []

                while remaining > 0:
                    step_budget = min(horizon, remaining)
                    seg_start = int(cur_seq.shape[1])
                    stop_crit = (
                        StoppingCriteriaList([_BoundaryStopCriteria(seg_start, nl_set | eos_set)])
                        if nl_set
                        else None
                    )
                    cand0 = model.generate(
                        input_ids=cur_seq,
                        attention_mask=torch.ones_like(cur_seq),
                        max_new_tokens=step_budget,
                        do_sample=False,
                        use_cache=True,
                        eos_token_id=eos_token_id,
                        pad_token_id=pad_token_id,
                        stopping_criteria=stop_crit,
                    )
                    sc0 = _score_segment_critic(model, cand0, seg_start, eos_set, pad_token_id)
                    need_branch = (
                        sc0["survival"] < eff_unc
                        or sc0["max_fault"] > eff_fault
                        or sc0["tail_noop"] > 0.45
                    )

                    chosen = cand0
                    chosen_idx = 0
                    if not need_branch or k <= 1:
                        early_exits += 1
                    else:
                        branches_taken += 1
                        best_cand = cand0
                        best_sc = sc0["survival"]
                        best_i = 0
                        gen_state = torch.random.get_rng_state()
                        cuda_states = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
                        try:
                            for d_i, td in enumerate(temp_list):
                                s_val = int(seed) + b * 1009 + len(steps_meta) * 97 + d_i
                                torch.manual_seed(s_val)
                                if torch.cuda.is_available():
                                    torch.cuda.manual_seed_all(s_val)
                                alt = model.generate(
                                    input_ids=cur_seq,
                                    attention_mask=torch.ones_like(cur_seq),
                                    max_new_tokens=step_budget,
                                    do_sample=True,
                                    temperature=td,
                                    top_p=float(top_p),
                                    use_cache=True,
                                    eos_token_id=eos_token_id,
                                    pad_token_id=pad_token_id,
                                    stopping_criteria=stop_crit,
                                )
                                if torch.equal(alt, cand0):
                                    continue
                                sca = _score_segment_critic(model, alt, seg_start, eos_set, pad_token_id)
                                if sca["survival"] > best_sc and (sca["survival"] - sc0["survival"]) >= eff_margin:
                                    best_sc = sca["survival"]
                                    best_cand = alt
                                    best_i = d_i + 1
                        finally:
                            torch.random.set_rng_state(gen_state)
                            if cuda_states is not None:
                                torch.cuda.set_rng_state_all(cuda_states)
                        chosen = best_cand
                        chosen_idx = best_i

                    new_toks = chosen[:, seg_start:]
                    if new_toks.numel() == 0:
                        break
                    # Trim after first EOS if present
                    hit_eos = False
                    if eos_set:
                        for ti in range(new_toks.shape[1]):
                            if int(new_toks[0, ti].item()) in eos_set:
                                chosen = chosen[:, : seg_start + ti + 1]
                                hit_eos = True
                                break
                    added = int(chosen.shape[1]) - seg_start
                    cur_seq = chosen
                    remaining -= added
                    steps_meta.append({"seg_len": added, "chosen_idx": chosen_idx, "cand0_survival": sc0["survival"]})
                    if hit_eos or added == 0:
                        break

                rows_out.append(cur_seq[0])
                rows_meta.append({"branches": branches_taken, "early_exits": early_exits, "segments": steps_meta, "generated": int(cur_seq.shape[1] - prompt_len)})

            max_l = max(r.shape[0] for r in rows_out)
            out_batch = input_ids.new_full((bsz, max_l), pad_fill)
            for b, row in enumerate(rows_out):
                out_batch[b, : row.shape[0]] = row
            if not return_details:
                return out_batch
            seq_mask = torch.zeros(out_batch.shape, dtype=torch.bool, device=out_batch.device)
            has_attn_mask = attention_mask is not None and attention_mask.shape[0] == out_batch.shape[0]
            for b, row in enumerate(rows_out):
                seq_mask[b, : row.shape[0]] = True
                if has_attn_mask:
                    prefix_len = min(int(attention_mask.shape[1]), int(row.shape[0]))
                    seq_mask[b, :prefix_len] = attention_mask[b, :prefix_len].to(
                        device=out_batch.device, dtype=torch.bool
                    )
            details_out: dict[str, Any] = rows_meta[0] if bsz == 1 else {"rows": rows_meta}
            return out_batch, _attach_span_proposals(out_batch, seq_mask, details_out)
    finally:
        if was_training:
            model.train()


# ---------------------------------------------------------------------------
# Pillar 4: KeyRidgeEpisodicVault (Dual Kernel-Ridge CPU Associative Memory)
# ---------------------------------------------------------------------------


class KeyRidgeEpisodicVault(_dc.EpisodicVault):
    """Exact Dual Kernel-Ridge Regression (`(K K^T + lambda I)^(-1) V`) on CPU FP32.

    Eliminates softmax cosine interference when related failure signatures share high cosine
    similarity (`0.7..0.95`), while enforcing exact `0.0` drift below `min_similarity`.
    """

    def __init__(self, hidden_size: int, min_similarity: float = 0.72, temperature: float = 16.0, ridge_lambda: float = 0.05):
        self.ridge_lambda = float(ridge_lambda)
        self._dual_weights: torch.Tensor | None = None
        super().__init__(hidden_size=hidden_size, min_similarity=min_similarity, temperature=temperature)

    def _rebuild_cache(self) -> None:
        super()._rebuild_cache()
        if self._key_mat is None or self._val_mat is None:
            self._dual_weights = None
            return
        m = self._key_mat.shape[0]
        gram = torch.matmul(self._key_mat, self._key_mat.t())  # [M, M]
        gram = gram + self.ridge_lambda * torch.eye(m, dtype=torch.float32)
        self._dual_weights = torch.linalg.solve(gram, self._val_mat)  # [M, H]

    def retrieve_delta(self, hidden_states: torch.Tensor) -> torch.Tensor | None:
        if not self.keys or self._key_mat is None or self._dual_weights is None:
            return None
        bsz, seq_len, dim = hidden_states.shape
        q_cpu = F.normalize(
            hidden_states.detach().to(device="cpu", dtype=torch.float32).reshape(-1, dim),
            p=2,
            dim=-1,
            eps=1e-6,
        )
        sims = torch.matmul(q_cpu, self._key_mat.t())  # [N, M]
        max_sim, _ = sims.max(dim=-1, keepdim=True)  # [N, 1]
        gate = F.relu((max_sim - self.min_similarity) / max(1e-4, 1.0 - self.min_similarity)).clamp(max=1.0)
        out = gate * torch.matmul(sims, self._dual_weights)  # [N, D]
        return out.view(bsz, seq_len, dim).to(device=hidden_states.device, dtype=hidden_states.dtype)

    def state_dict(self) -> dict[str, Any]:
        sd = super().state_dict()
        sd["ridge_lambda"] = self.ridge_lambda
        return sd

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.ridge_lambda = float(state.get("ridge_lambda", self.ridge_lambda))
        super().load_state_dict(state)


# ---------------------------------------------------------------------------
# Pillar 5: Lossless Upgrade Operator (Dense or Delta-v2 -> Orrery-v3)
# ---------------------------------------------------------------------------


def upgrade_model_to_orrery_v3(
    base_model: nn.Module,
    *,
    use_span_delta: bool = True,
    span_max_len: int = 64,
    delta_rank: int = 0,
    delta_suppress_context_repeats: bool | None = None,
    use_boundary_deliberation: bool = True,
    deliberation_max_steps: int = 3,
    deliberation_boundary_ids: list[int] | None = None,
    deliberation_ponder_weight: float = 0.02,
    use_pkm_memory: bool = True,
    pkm_subkeys: int = 0,
    pkm_top_k: int = 0,
    pkm_dim: int = 0,
    pkm_device: str = "cpu",
    use_key_ridge_vault: bool = True,
    key_ridge_lambda: float = 0.05,
    use_line_critic: bool = True,
    mental_compiler_hidden_dim: int = 0,
    critic_min_margin: float = 0.025,
    critic_uncertainty_threshold: float = 0.88,
    critic_fault_ceiling: float = 0.35,
    mtp_steps: int | None = None,
) -> nn.Module:
    """Losslessly upgrade a dense OR `Orrery-Delta v2` model to `Orrery-v3` (`0.0` step-0 diff)."""
    cfg_cls = base_model.config.__class__
    model_cls = base_model.__class__

    cfg_dict = base_model.config.to_dict()
    for drop_k in ("num_hidden_layers", "transformers_version", "_name_or_path"):
        cfg_dict.pop(drop_k, None)

    eff_delta_rank = int(delta_rank or cfg_dict.get("delta_rank") or 64)
    eff_suppr = bool(cfg_dict.get("delta_suppress_context_repeats", False)) if delta_suppress_context_repeats is None else bool(delta_suppress_context_repeats)
    eff_pkm_subkeys = int(pkm_subkeys or cfg_dict.get("pkm_subkeys") or 256)
    eff_pkm_topk = int(pkm_top_k or cfg_dict.get("pkm_top_k") or 8)
    eff_pkm_dim = int(pkm_dim or cfg_dict.get("pkm_dim") or 128)
    eff_mc_dim = int(mental_compiler_hidden_dim or cfg_dict.get("mental_compiler_hidden_dim") or 0)
    eff_mtp = int(cfg_dict.get("mtp_steps", 0)) if mtp_steps is None else int(mtp_steps)

    cfg_dict.update(
        use_adaptive_loop=bool(use_boundary_deliberation or cfg_dict.get("use_adaptive_loop", False)),
        adaptive_msg_rank=int(cfg_dict.get("adaptive_msg_rank") or 64),
        adaptive_max_passes=max(int(deliberation_max_steps), int(cfg_dict.get("adaptive_max_passes") or 0)) if use_boundary_deliberation else int(cfg_dict.get("adaptive_max_passes") or 0),
        use_boundary_deliberation=bool(use_boundary_deliberation),
        deliberation_max_steps=int(deliberation_max_steps),
        deliberation_boundary_ids=list(deliberation_boundary_ids) if deliberation_boundary_ids is not None else cfg_dict.get("deliberation_boundary_ids"),
        deliberation_ponder_weight=float(deliberation_ponder_weight),
        use_delta_head=bool(use_span_delta or cfg_dict.get("use_delta_head", False)),
        use_span_delta=bool(use_span_delta),
        span_max_len=int(span_max_len),
        delta_rank=eff_delta_rank,
        delta_suppress_context_repeats=eff_suppr,
        use_pkm_memory=bool(use_pkm_memory),
        pkm_subkeys=eff_pkm_subkeys,
        pkm_top_k=eff_pkm_topk,
        pkm_dim=eff_pkm_dim,
        pkm_device=str(pkm_device),
        use_key_ridge_vault=bool(use_key_ridge_vault),
        key_ridge_lambda=float(key_ridge_lambda),
        use_mental_compiler=bool(use_line_critic or cfg_dict.get("use_mental_compiler", False)),
        use_line_critic=bool(use_line_critic),
        mental_compiler_hidden_dim=eff_mc_dim,
        critic_min_margin=float(critic_min_margin),
        critic_uncertainty_threshold=float(critic_uncertainty_threshold),
        critic_fault_ceiling=float(critic_fault_ceiling),
        mtp_steps=eff_mtp,
    )
    new_cfg = cfg_cls(**cfg_dict)
    upgraded = model_cls(new_cfg)

    src_dtype = next((p.dtype for p in base_model.parameters() if p.is_floating_point()), None)
    if src_dtype is not None and upgraded.dtype != src_dtype:
        upgraded = upgraded.to(dtype=src_dtype)

    base_sd = dict(base_model.state_dict())
    dst_sd = upgraded.state_dict()
    if "model.adaptive_loop.msg_gate" in base_sd and "model.adaptive_loop.msg_gate" in dst_sd:
        src_mg = base_sd["model.adaptive_loop.msg_gate"]
        dst_mg = dst_sd["model.adaptive_loop.msg_gate"]
        if src_mg.shape != dst_mg.shape:
            padded = dst_mg.clone()
            n_copy = min(src_mg.numel(), dst_mg.numel())
            padded[:n_copy] = src_mg[:n_copy].to(dtype=padded.dtype, device=padded.device)
            if dst_mg.numel() > n_copy and n_copy > 0:
                padded[n_copy:] = src_mg[-1].to(dtype=padded.dtype, device=padded.device)
            base_sd["model.adaptive_loop.msg_gate"] = padded

    missing, unexpected = upgraded.load_state_dict(base_sd, strict=False)
    if unexpected:
        raise ValueError(f"Unexpected tensors during Orrery-v3 upgrade: {unexpected}")
    allowed_prefixes = (
        "model.adaptive_loop.",
        "model.pkm.",
        "delta_head.",
        "mental_compiler_head.",
        "mtp_heads.",
    )
    bad_missing = [k for k in missing if not k.startswith(allowed_prefixes)]
    if bad_missing:
        raise ValueError(f"Base weights missing during Orrery-v3 upgrade: {bad_missing}")

    # Preserve existing EpisodicVault entries if base model carried any
    src_pkm = getattr(getattr(base_model, "model", None), "pkm", None)
    dst_pkm = getattr(getattr(upgraded, "model", None), "pkm", None)
    if src_pkm is not None and dst_pkm is not None and len(src_pkm.episodic_vault) > 0:
        dst_pkm.episodic_vault.load_state_dict(src_pkm.episodic_vault.state_dict())

    if hasattr(upgraded, "tie_weights"):
        upgraded.tie_weights()
    if dst_pkm is not None and new_cfg.pkm_device == "cpu":
        dst_pkm.place_table_on_cpu()
    if getattr(upgraded.model, "engram", None) is not None and new_cfg.engram_device == "cpu":
        upgraded.model.engram.place_table_on_cpu()
    if not base_model.training:
        upgraded.eval()
    return upgraded


def _v3_assert_no_symlink_or_reparse_chain(
    raw_path: Path, *, label: str, allowed_root: str | Path | None = None
) -> None:
    """Reject symlinks and Windows reparse points on `raw_path` and its ancestors before `realpath()`."""
    import os
    import stat

    raw_str = str(raw_path)
    if "\x00" in raw_str:
        raise ValueError(f"Unsafe NUL byte in {label}: {raw_path!r}")
    reparse_flag = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x0400)
    seen: set[str] = set()

    def _visit(cand: str) -> None:
        if not cand or cand in seen:
            return
        seen.add(cand)
        try:
            st = os.lstat(cand)
        except FileNotFoundError:
            return
        except OSError as exc:
            raise ValueError(f"Cannot inspect {label} path component {cand}: {exc}") from exc
        if stat.S_ISLNK(st.st_mode):
            raise ValueError(f"Refusing symlink in {label} path component: {cand}")
        if int(getattr(st, "st_file_attributes", 0) or 0) & reparse_flag:
            raise ValueError(f"Refusing reparse point in {label} path component: {cand}")

    if allowed_root is not None:
        root_real = os.path.realpath(str(allowed_root))
        root_pfx = root_real if root_real.endswith(os.sep) else root_real + os.sep
        root_nc = os.path.normcase(root_real)
        root_pfx_nc = os.path.normcase(root_pfx)
        cand_abs = os.path.abspath(raw_str)
        cand_nc = os.path.normcase(cand_abs)
        if (cand_abs != root_real and not cand_abs.startswith(root_pfx)) or (
            cand_nc != root_nc and not cand_nc.startswith(root_pfx_nc)
        ):
            raise ValueError(f"{label} escapes allowed_root: {raw_path}")
        _visit(root_real)
        rel = os.path.relpath(cand_abs, root_real)
        if rel not in ("", "."):
            cur_s = root_real
            for part in Path(rel).parts:
                if part in ("", "."):
                    continue
                if part == "..":
                    raise ValueError(f"{label} escapes allowed_root: {raw_path}")
                cur_s = os.path.join(cur_s, part)
                _visit(cur_s)
        return

    candidates: list[str] = []
    parts = raw_path.parts
    if parts:
        acc = parts[0]
        candidates.append(acc)
        for part in parts[1:]:
            acc = os.path.join(acc, part)
            candidates.append(acc)
    cur = Path(os.path.abspath(raw_str))
    while True:
        candidates.append(str(cur))
        parent = cur.parent
        if parent == cur:
            break
        cur = parent
    for cand in candidates:
        _visit(cand)


_MAX_V3_KWARGS_JSON_CHARS = 16384
_MAX_V3_TOKENIZER_BYTES = 64 * 1024 * 1024


def main(argv: list[str] | tuple[str, ...] | None = None) -> int:
    """Zero-mmap staged CLI wrapping `upgrade_model_to_orrery_v3` with SHA-256 manifest receipt."""
    import argparse
    import hashlib
    import inspect
    import json
    import os
    import secrets
    import shutil
    import stat
    from safetensors.torch import save_file

    parser = argparse.ArgumentParser(
        description="Upgrade an Orrery checkpoint (HF dir or .pt state bundle) to Orrery-v3 (zero mmap)."
    )
    parser.add_argument(
        "--upgrade-checkpoint",
        type=Path,
        required=True,
        help="Source HF checkpoint directory or .pt bundle {'config': dict, 'state_dict': dict}",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="New destination directory (must not exist or overlap source)",
    )
    parser.add_argument(
        "--allowed-root",
        type=Path,
        required=True,
        help="Allowed root directory confining both source and output paths",
    )
    parser.add_argument(
        "--v3-kwargs-json",
        type=str,
        default=None,
        help="Optional JSON object of kwargs for upgrade_model_to_orrery_v3",
    )
    args = parser.parse_args(argv)

    _v3_assert_no_symlink_or_reparse_chain(args.allowed_root, label="allowed_root")
    root_real = os.path.realpath(str(args.allowed_root))
    root_pfx = root_real if root_real.endswith(os.sep) else root_real + os.sep
    root_nc = os.path.normcase(root_real)
    root_pfx_nc = os.path.normcase(root_pfx)

    _v3_assert_no_symlink_or_reparse_chain(args.upgrade_checkpoint, label="upgrade_checkpoint", allowed_root=root_real)
    src_real = os.path.realpath(str(args.upgrade_checkpoint))
    if (
        (src_real != root_real and not src_real.startswith(root_pfx))
        or (
            os.path.normcase(src_real) != root_nc
            and not os.path.normcase(src_real).startswith(root_pfx_nc)
        )
    ):
        raise ValueError(f"upgrade_checkpoint escapes allowed_root: {args.upgrade_checkpoint}")
    if not os.path.exists(src_real):
        raise FileNotFoundError(f"Source checkpoint not found: {args.upgrade_checkpoint}")

    _v3_assert_no_symlink_or_reparse_chain(args.output, label="output", allowed_root=root_real)
    dst_real = os.path.realpath(str(args.output))
    if (
        (dst_real != root_real and not dst_real.startswith(root_pfx))
        or not os.path.normcase(dst_real).startswith(root_pfx_nc)
    ):
        raise ValueError(f"output escapes allowed_root: {args.output}")

    src_nc = os.path.normcase(src_real)
    dst_nc = os.path.normcase(dst_real)
    src_pfx_nc = src_nc if src_nc.endswith(os.sep) else src_nc + os.sep
    dst_pfx_nc = dst_nc if dst_nc.endswith(os.sep) else dst_nc + os.sep
    if dst_nc == src_nc or dst_nc.startswith(src_pfx_nc) or src_nc.startswith(dst_pfx_nc):
        raise ValueError(f"Refusing in-place or overlapping upgrade: src={src_real}, output={dst_real}")
    if os.path.exists(dst_real):
        raise FileExistsError(f"Destination already exists (refusing overwrite): {dst_real}")

    v3_kwargs: dict[str, Any] = {}
    if args.v3_kwargs_json is not None:
        if len(args.v3_kwargs_json) > _MAX_V3_KWARGS_JSON_CHARS:
            raise ValueError(f"--v3-kwargs-json exceeds {_MAX_V3_KWARGS_JSON_CHARS} chars")
        parsed_kw = json.loads(args.v3_kwargs_json)
        if not isinstance(parsed_kw, dict):
            raise ValueError("--v3-kwargs-json must be a JSON object")
        allowed_params = {
            k for k in inspect.signature(upgrade_model_to_orrery_v3).parameters if k != "base_model"
        }
        bad_keys = sorted(set(parsed_kw.keys()) - allowed_params)
        if bad_keys:
            raise ValueError(f"Disallowed --v3-kwargs-json keys: {bad_keys}")
        v3_kwargs = parsed_kw

    dst_parent_real = os.path.realpath(os.path.dirname(dst_real))
    dst_parent_nc = os.path.normcase(dst_parent_real)
    if (dst_parent_real != root_real and not dst_parent_real.startswith(root_pfx)) or (
        dst_parent_nc != root_nc and not dst_parent_nc.startswith(root_pfx_nc)
    ):
        raise ValueError(f"output parent escapes allowed_root: {args.output}")
    os.makedirs(dst_parent_real, exist_ok=True)
    dst_name = os.path.basename(dst_real)
    if dst_name in ("", ".", "..") or any(ch in dst_name for ch in ("/", "\\", ":", "\x00")):
        raise ValueError(f"Unsafe destination directory name: {dst_name!r}")

    stage_raw = os.path.join(dst_parent_real, f".{dst_name}.tmp_v3_{os.getpid()}_{secrets.token_hex(4)}")
    _v3_assert_no_symlink_or_reparse_chain(Path(stage_raw), label="stage_dir", allowed_root=root_real)
    stage_real = os.path.realpath(stage_raw)
    if not stage_real.startswith(root_pfx) or not os.path.normcase(stage_real).startswith(root_pfx_nc):
        raise ValueError(f"Staging directory escapes allowed_root: {stage_raw}")
    if os.path.exists(stage_real):
        raise FileExistsError(f"Staging directory already exists: {stage_real}")

    stage_created = False
    try:
        cfg_mod = (
            importlib.import_module(".configuration_orrery", __package__)
            if __package__
            else importlib.import_module("configuration_orrery")
        )
        mdl_mod = (
            importlib.import_module(".modeling_orrery", __package__)
            if __package__
            else importlib.import_module("modeling_orrery")
        )
        cfg_cls = cfg_mod.OrreryConfig
        model_cls = mdl_mod.OrreryForCausalLM

        src_is_dir = os.path.isdir(src_real)
        if src_is_dir:
            src_pfx = src_real if src_real.endswith(os.sep) else src_real + os.sep
            src_pfx_nc_inner = os.path.normcase(src_pfx)
            for entry_name in sorted(os.listdir(src_real)):
                entry_raw = os.path.join(src_real, entry_name)
                _v3_assert_no_symlink_or_reparse_chain(Path(entry_raw), label=entry_name, allowed_root=src_real)
                entry_real = os.path.realpath(entry_raw)
                if (
                    not entry_real.startswith(src_pfx)
                    or not os.path.normcase(entry_real).startswith(src_pfx_nc_inner)
                    or not entry_real.startswith(root_pfx)
                    or not os.path.normcase(entry_real).startswith(root_pfx_nc)
                ):
                    raise ValueError(f"Source checkpoint entry escapes source directory: {entry_name}")
            idx_path = os.path.join(src_real, "model.safetensors.index.json")
            if os.path.exists(idx_path):
                rflags = os.O_RDONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_NOFOLLOW", 0)
                ifd = os.open(idx_path, rflags)
                try:
                    with os.fdopen(ifd, "rb", closefd=False) as ifh:
                        idx_data = json.loads(ifh.read(16 * 1024 * 1024).decode("utf-8"))
                finally:
                    os.close(ifd)
                wm = idx_data.get("weight_map") if isinstance(idx_data, dict) else None
                if isinstance(wm, dict):
                    for shard_name in sorted(set(str(v) for v in wm.values())):
                        shard_raw = os.path.join(src_real, shard_name)
                        _v3_assert_no_symlink_or_reparse_chain(Path(shard_raw), label=shard_name, allowed_root=src_real)
                        shard_real = os.path.realpath(shard_raw)
                        if (
                            not shard_real.startswith(src_pfx)
                            or not os.path.normcase(shard_real).startswith(src_pfx_nc_inner)
                        ):
                            raise ValueError(f"Index shard escapes source directory: {shard_name}")
            base_model = model_cls.from_pretrained(Path(src_real), local_files_only=True, disable_mmap=True)
        else:
            st_src = os.lstat(src_real)
            if not stat.S_ISREG(st_src.st_mode):
                raise ValueError(f"upgrade_checkpoint is not a regular file or directory: {args.upgrade_checkpoint}")
            if int(st_src.st_size) <= 0:
                raise ValueError(f"upgrade_checkpoint file is empty: {args.upgrade_checkpoint}")
            bundle = torch.load(src_real, map_location="cpu", weights_only=True, mmap=False)
            if not isinstance(bundle, dict) or "config" not in bundle or "state_dict" not in bundle:
                raise ValueError(".pt upgrade bundle must be a dict with 'config' and 'state_dict'")
            base_cfg = cfg_cls(**dict(bundle["config"]))
            base_model = model_cls(base_cfg)
            base_model.load_state_dict(bundle["state_dict"], strict=True)
            base_model.eval()

        upgraded = upgrade_model_to_orrery_v3(base_model, **v3_kwargs)
        os.makedirs(stage_real, exist_ok=False)
        stage_created = True
        upgraded.config.save_pretrained(stage_real)
        sd = {k: v.detach().cpu().contiguous() for k, v in upgraded.state_dict().items()}
        if getattr(upgraded.config, "tie_word_embeddings", True):
            sd.pop("lm_head.weight", None)
        save_file(sd, os.path.join(stage_real, "model.safetensors"), metadata={"format": "pt"})

        if src_is_dir:
            for fname in (
                "tokenizer.json",
                "tokenizer_config.json",
                "special_tokens_map.json",
                "chat_template.jinja",
                "generation_config.json",
            ):
                src_f_raw = os.path.join(src_real, fname)
                if not os.path.exists(src_f_raw):
                    continue
                _v3_assert_no_symlink_or_reparse_chain(Path(src_f_raw), label=fname, allowed_root=src_real)
                src_f_real = os.path.realpath(src_f_raw)
                if not src_f_real.startswith(root_pfx) or not os.path.normcase(src_f_real).startswith(root_pfx_nc):
                    raise ValueError(f"Tokenizer file escapes allowed_root: {fname}")
                rflags = os.O_RDONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_NOFOLLOW", 0)
                rfd = os.open(src_f_real, rflags)
                try:
                    st_tok = os.fstat(rfd)
                    if not stat.S_ISREG(st_tok.st_mode):
                        continue
                    if int(st_tok.st_size) > _MAX_V3_TOKENIZER_BYTES:
                        raise ValueError(f"Tokenizer file {fname} exceeds {_MAX_V3_TOKENIZER_BYTES} bytes")
                    with os.fdopen(rfd, "rb", closefd=False) as rfh:
                        content = rfh.read(_MAX_V3_TOKENIZER_BYTES + 1)
                    if len(content) > _MAX_V3_TOKENIZER_BYTES:
                        raise ValueError(f"Tokenizer file {fname} exceeds {_MAX_V3_TOKENIZER_BYTES} bytes")
                finally:
                    os.close(rfd)
                dst_f_real = os.path.realpath(os.path.join(stage_real, fname))
                if not dst_f_real.startswith(root_pfx) or not os.path.normcase(dst_f_real).startswith(root_pfx_nc):
                    raise ValueError(f"Staged tokenizer file escapes allowed_root: {fname}")
                wflags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0) | getattr(os, "O_NOFOLLOW", 0)
                wfd = os.open(dst_f_real, wflags, 0o600)
                try:
                    with os.fdopen(wfd, "wb") as wfh:
                        wfd = -1
                        wfh.write(content)
                        wfh.flush()
                        os.fsync(wfh.fileno())
                finally:
                    if wfd >= 0:
                        os.close(wfd)

        file_hashes: dict[str, str] = {}
        stage_pfx = stage_real if stage_real.endswith(os.sep) else stage_real + os.sep
        stage_pfx_nc = os.path.normcase(stage_pfx)
        with os.scandir(stage_real) as scan_it:
            entries = sorted(scan_it, key=lambda e: e.name)
        for de in entries:
            entry = de.name
            if entry in (".", "..") or any(ch in entry for ch in ("/", "\\", ":", "\x00")):
                continue
            ep_raw = os.path.join(stage_real, entry)
            _v3_assert_no_symlink_or_reparse_chain(Path(ep_raw), label=entry, allowed_root=stage_real)
            if not de.is_file(follow_symlinks=False):
                continue
            ep_real = os.path.realpath(ep_raw)
            if not ep_real.startswith(stage_pfx) or not os.path.normcase(ep_real).startswith(stage_pfx_nc):
                continue
            h = hashlib.sha256()
            hflags = os.O_RDONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_NOFOLLOW", 0)
            hfd = os.open(ep_real, hflags)
            try:
                if not stat.S_ISREG(os.fstat(hfd).st_mode):
                    continue
                with os.fdopen(hfd, "rb") as hfh:
                    hfd = -1
                    for chunk in iter(lambda: hfh.read(1024 * 1024), b""):
                        h.update(chunk)
            finally:
                if hfd >= 0:
                    os.close(hfd)
            file_hashes[entry] = h.hexdigest()

        manifest = {
            "schema": "orrery-v3-upgrade-v1",
            "src_path": src_real,
            "dst_path": dst_real,
            "src_params": sum(p.numel() for p in base_model.parameters()),
            "dst_params": sum(p.numel() for p in upgraded.parameters()),
            "zero_mmap": True,
            "files_sha256": file_hashes,
        }
        m_real = os.path.realpath(os.path.join(stage_real, "v3_upgrade_manifest.json"))
        if not m_real.startswith(stage_pfx) or not os.path.normcase(m_real).startswith(root_pfx_nc):
            raise ValueError(f"Manifest path escapes allowed_root: {m_real}")
        mflags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0) | getattr(os, "O_NOFOLLOW", 0)
        mfd = os.open(m_real, mflags, 0o600)
        try:
            with os.fdopen(mfd, "w", encoding="utf-8", newline="\n") as mfh:
                mfd = -1
                mfh.write(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
                mfh.flush()
                os.fsync(mfh.fileno())
        finally:
            if mfd >= 0:
                os.close(mfd)
        os.replace(stage_real, dst_real)
        stage_created = False
        print(json.dumps(manifest, indent=2, sort_keys=True))
        return 0
    except BaseException:
        if stage_created and os.path.exists(stage_real):
            shutil.rmtree(stage_real, ignore_errors=True)
        raise


if __name__ == "__main__":
    raise SystemExit(main())
