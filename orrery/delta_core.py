"""Orrery-Delta: 4-Pillar Step-0-Lossless Adaptive Architecture components.

Self-contained implementation designed to drop cleanly into `orrery/` and work
under Hugging Face `AutoModelForCausalLM.from_pretrained(..., trust_remote_code=True)`:
  1. Pillar 1 (`AdaptiveMiddleLoop`): Think-on-demand middle trunk looping with
     supervised token-level surprise gating and closed-at-init low-rank message
     injection (`0.0` step-0 logit diff, strict causality, dynamic decode skip).
  2. Pillar 2 (`DeltaOutputHead`): Contrastive Copy-vs-Change split output head
     with causal context-copy pointer, orthogonal mutation subspace + gate, and
     copy-suppression on context-repeated tokens when `alpha_t > 0.5`.
  3. Pillar 3 (`ProductKeyMicroMemory` + `EpisodicVault`): 3-tier System-RAM
     Product-Key Micro-Memory (`256 x 256 = 65,536` slots on CPU) plus fast-write
     persistent runtime Episodic Vault (`write_verified_episode`).
  4. Pillar 4 (`MentalCompilerHead` + `generate_with_mental_compiler`): Built-in
     WASI-outcome value head and 100% unassisted internal K-draft lookahead.
"""
from __future__ import annotations

import hashlib
import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Callable

import torch
import torch.nn as nn
import torch.nn.functional as F


class DeltaRMSNorm(nn.Module):
    """FP32-accumulating RMSNorm (local to delta_core to avoid circular imports)."""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        xf = x.float()
        inv_rms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (xf * inv_rms).to(orig_dtype) * self.weight


class ZeroInitLinear(nn.Linear):
    """Linear initialized strictly to zero without consuming RNG state."""

    _orrery_zero_init = True

    def reset_parameters(self) -> None:
        nn.init.zeros_(self.weight)
        if self.bias is not None:
            nn.init.zeros_(self.bias)


def resolve_adaptive_loop_range(
    num_trunk_layers: int,
    adaptive_loop_range: tuple[int, int] | list[int] | None,
) -> list[int]:
    """Resolve and validate the half-open `[start, end)` middle trunk slice."""
    if num_trunk_layers < 1:
        raise ValueError("use_adaptive_loop=True requires num_trunk_layers >= 1")
    if adaptive_loop_range is None:
        if num_trunk_layers >= 3:
            start = max(1, round(0.3 * num_trunk_layers))
            end = min(num_trunk_layers - 1, num_trunk_layers - start)
            if end <= start:
                start = max(0, (num_trunk_layers - 1) // 2)
                end = min(num_trunk_layers, start + 1)
            return [int(start), int(end)]
        return [0, int(num_trunk_layers)]

    if not isinstance(adaptive_loop_range, (tuple, list)) or len(adaptive_loop_range) != 2:
        raise ValueError(
            f"adaptive_loop_range must be a 2-element (start, end) range, got {adaptive_loop_range!r}"
        )
    start, end = int(adaptive_loop_range[0]), int(adaptive_loop_range[1])
    if start < 0 or end > num_trunk_layers or start >= end:
        raise ValueError(
            f"adaptive_loop_range=({start}, {end}) out of bounds for num_trunk_layers={num_trunk_layers}"
        )
    return [start, end]


def normalize_delta_config(config: Any) -> None:
    """Normalize and validate all 4 Orrery-Delta opt-in config attributes in-place."""
    use_adaptive = bool(getattr(config, "use_adaptive_loop", False))
    config.use_adaptive_loop = use_adaptive
    if use_adaptive:
        passes = int(getattr(config, "adaptive_max_passes", 0) or 0)
        config.adaptive_max_passes = 2 if passes == 0 else passes
        if config.adaptive_max_passes < 1:
            raise ValueError(
                f"adaptive_max_passes must be >= 1 when use_adaptive_loop=True, got {config.adaptive_max_passes}"
            )
        config.adaptive_loop_range = resolve_adaptive_loop_range(
            int(getattr(config, "num_trunk_layers", 0)),
            getattr(config, "adaptive_loop_range", None),
        )
        msg_rank = int(getattr(config, "adaptive_msg_rank", 64) or 64)
        if msg_rank < 1:
            raise ValueError(f"adaptive_msg_rank must be >= 1, got {msg_rank}")
        config.adaptive_msg_rank = msg_rank
        config.adaptive_threshold = float(getattr(config, "adaptive_threshold", 0.5))
    else:
        config.adaptive_max_passes = int(getattr(config, "adaptive_max_passes", 0) or 0)
        raw_range = getattr(config, "adaptive_loop_range", None)
        config.adaptive_loop_range = list(raw_range) if raw_range is not None else None
        config.adaptive_msg_rank = int(getattr(config, "adaptive_msg_rank", 64) or 64)
        config.adaptive_threshold = float(getattr(config, "adaptive_threshold", 0.5))

    use_delta_head = bool(getattr(config, "use_delta_head", False))
    config.use_delta_head = use_delta_head
    if use_delta_head:
        rank = int(getattr(config, "delta_rank", 0) or 0)
        config.delta_rank = 64 if rank == 0 else rank
        if config.delta_rank < 1:
            raise ValueError(f"delta_rank must be >= 1 when use_delta_head=True, got {config.delta_rank}")
    else:
        config.delta_rank = int(getattr(config, "delta_rank", 0) or 0)
    config.delta_suppress_context_repeats = bool(getattr(config, "delta_suppress_context_repeats", False))

    use_pkm = bool(getattr(config, "use_pkm_memory", False))
    config.use_pkm_memory = use_pkm
    if use_pkm:
        subkeys = int(getattr(config, "pkm_subkeys", 0) or 0)
        top_k = int(getattr(config, "pkm_top_k", 0) or 0)
        dim = int(getattr(config, "pkm_dim", 0) or 0)
        config.pkm_subkeys = 256 if subkeys == 0 else subkeys
        config.pkm_top_k = 8 if top_k == 0 else top_k
        config.pkm_dim = 128 if dim == 0 else dim
        if config.pkm_subkeys < 2:
            raise ValueError(f"pkm_subkeys must be >= 2, got {config.pkm_subkeys}")
        if config.pkm_top_k < 1:
            raise ValueError(f"pkm_top_k must be >= 1, got {config.pkm_top_k}")
        if config.pkm_dim < 2 or config.pkm_dim % 2 != 0:
            raise ValueError(f"pkm_dim must be an even integer >= 2, got {config.pkm_dim}")
    else:
        config.pkm_subkeys = int(getattr(config, "pkm_subkeys", 0) or 0)
        config.pkm_top_k = int(getattr(config, "pkm_top_k", 0) or 0)
        config.pkm_dim = int(getattr(config, "pkm_dim", 0) or 0)
    config.pkm_device = str(getattr(config, "pkm_device", "cpu") or "cpu")
    pkm_layer_idx = getattr(config, "pkm_layer_idx", None)
    config.pkm_layer_idx = int(pkm_layer_idx) if pkm_layer_idx is not None else None

    use_mc = bool(getattr(config, "use_mental_compiler", False))
    config.use_mental_compiler = use_mc
    if use_mc:
        mc_dim = int(getattr(config, "mental_compiler_hidden_dim", 0) or 0)
        if mc_dim == 0:
            hidden_size = int(getattr(config, "hidden_size", 576))
            mc_dim = max(64, min(256, hidden_size // 4))
        if mc_dim < 1:
            raise ValueError(f"mental_compiler_hidden_dim must be >= 1, got {mc_dim}")
        config.mental_compiler_hidden_dim = mc_dim
    else:
        config.mental_compiler_hidden_dim = int(getattr(config, "mental_compiler_hidden_dim", 0) or 0)
    min_margin = float(getattr(config, "mc_min_margin", 0.03))
    if min_margin < 0.0:
        raise ValueError(f"mc_min_margin must be >= 0.0, got {min_margin}")
    config.mc_min_margin = min_margin
    unc_thr = float(getattr(config, "mc_uncertainty_threshold", 1.01))
    if unc_thr < 0.0:
        raise ValueError(f"mc_uncertainty_threshold must be >= 0.0, got {unc_thr}")
    config.mc_uncertainty_threshold = unc_thr


def has_any_delta_pillar(config: Any) -> bool:
    return bool(
        getattr(config, "use_adaptive_loop", False)
        or getattr(config, "use_delta_head", False)
        or getattr(config, "use_pkm_memory", False)
        or getattr(config, "use_mental_compiler", False)
    )


# ---------------------------------------------------------------------------
# Pillar 1: Adaptive "Think-On-Demand" Middle Loop
# ---------------------------------------------------------------------------


class AdaptiveMiddleLoop(nn.Module):
    """Think-on-demand middle trunk controller with step-0 zero residual injection.

    Pass 0 executes `trunk[start:end]` once normally to yield `h^(0)`.
    Extra latent passes `p = 1 .. max_passes - 1` run ONLY when needed:
      - In training (or threshold <= 0): runs all valid tokens and softly scales
        the closed-at-init low-rank message gate `s_t * tanh(g) * MsgGate([h^(0), h^(p) - h^(0)])`.
      - In eval/generation with threshold > 0: routes ONLY tokens with `s_t >= threshold`
        through the middle blocks (`B==1` packed sparse execution or `B>1` masked execution,
        skipping the entire middle trunk whenever `not active.any()`).
    """

    def __init__(
        self,
        hidden_size: int,
        start_idx: int,
        end_idx: int,
        max_passes: int = 2,
        msg_rank: int = 64,
        threshold: float = 0.5,
        rms_norm_eps: float = 1e-6,
    ):
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.start_idx = int(start_idx)
        self.end_idx = int(end_idx)
        self.max_passes = int(max_passes)
        self.msg_rank = int(msg_rank)
        self.threshold = float(threshold)

        self.surprise_norm = DeltaRMSNorm(self.hidden_size, eps=rms_norm_eps)
        self.surprise_proj = nn.Linear(self.hidden_size, 1, bias=True)

        extra_passes = max(1, self.max_passes - 1)
        self.msg_down = nn.Linear(2 * self.hidden_size, self.msg_rank, bias=False)
        self.msg_up = ZeroInitLinear(self.msg_rank, self.hidden_size, bias=False)
        self.msg_gate = nn.Parameter(torch.full((extra_passes,), 0.5))

        self.reset_delta_parameters()

    def reset_delta_parameters(self) -> None:
        if self.surprise_proj.bias is not None and self.surprise_proj.bias.device.type != "meta":
            nn.init.zeros_(self.surprise_proj.bias)
        if self.msg_gate.device.type != "meta":
            with torch.no_grad():
                self.msg_gate.fill_(0.5)
        self.msg_up.reset_parameters()

    def compute_surprise(self, h0: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return `(surprise_logits, surprise_probs)` of shape `[B, T, 1]`."""
        s_logits = self.surprise_proj(self.surprise_norm(h0))
        s_probs = torch.sigmoid(s_logits.float()).to(h0.dtype)
        return s_logits, s_probs

    def inject_message(
        self,
        h0: torch.Tensor,
        hp: torch.Tensor,
        s_probs: torch.Tensor,
        pass_idx: int,
    ) -> torch.Tensor:
        """Compute `s_t * tanh(g) * MsgGate([h0, hp - h0])` (exact 0.0 at init)."""
        g = torch.tanh(self.msg_gate[min(pass_idx, self.msg_gate.numel() - 1)].float()).to(h0.dtype)
        msg_in = torch.cat([h0, hp - h0], dim=-1)
        msg = self.msg_up(F.silu(self.msg_down(msg_in)))
        return s_probs * g * msg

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
    ) -> tuple[torch.Tensor, torch.Tensor | None, int, torch.Tensor, torch.Tensor]:
        """Execute Pass 0 plus up to `max_passes - 1` adaptive middle passes.

        Returns `(hidden_states, total_aux, aux_layers, surprise_logits, surprise_probs)`.
        """
        total_aux: torch.Tensor | None = None
        aux_layers = 0
        slot = slot_start

        # Pass 0: standard full middle pass (exact base trajectory & base KV cache).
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
        s_logits, s_probs = self.compute_surprise(h0)
        if self.max_passes <= 1:
            return h0, total_aux, aux_layers, s_logits, s_probs

        bsz, seq_len, _ = h0.shape
        extra_passes = self.max_passes - 1
        h_accum = h0
        hp_prev = h0

        # Active mask for dynamic token-subset routing during inference.
        # In training (or threshold <= 0), execute all valid tokens continuously with zero sync.
        sparse_route = (not self.training) and (self.threshold > 0.0)
        if sparse_route:
            active_full = s_probs.squeeze(-1) >= self.threshold  # [B, T]
            if cur_mask is not None:
                active_full = active_full & cur_mask.bool()
        else:
            active_full = None

        for p_idx in range(extra_passes):
            pass_slot_start = slot
            slot += len(middle_blocks)
            pass_key = extra_pass_mask_base + p_idx

            if sparse_route:
                assert active_full is not None
                if not bool(active_full.any()):
                    # All tokens skipped extra pass -> zero middle block work & zero cache write.
                    continue

                if bsz == 1:
                    # Single-batch packed token-subset execution: skips easy tokens in prefill AND decode!
                    act_idx = active_full[0].nonzero(as_tuple=True)[0]  # [T_act]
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
                    h0_act = h0[:, act_idx, :]
                    s_act = s_probs[:, act_idx, :]
                    delta_act = self.inject_message(h0_act, hp, s_act, p_idx)
                    h_accum = h_accum.clone()
                    h_accum[:, act_idx, :] = h_accum[:, act_idx, :] + delta_act
                    hp_next = hp_prev.clone()
                    hp_next[:, act_idx, :] = hp
                    hp_prev = hp_next
                else:
                    # Multi-batch: mask inactive tokens causally in attention & state updates.
                    act_cur = active_full.to(dtype=torch.long)  # [B, T]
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
                    delta = self.inject_message(h0, hp, s_probs, p_idx)
                    act_f = active_full.unsqueeze(-1).to(delta.dtype)
                    h_accum = h_accum + delta * act_f
                    hp_prev = torch.where(active_full.unsqueeze(-1), hp, hp_prev)
            else:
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
                delta = self.inject_message(h0, hp, s_probs, p_idx)
                if cur_mask is not None:
                    delta = delta * cur_mask.to(dtype=delta.dtype).unsqueeze(-1)
                h_accum = h_accum + delta
                hp_prev = hp

        return h_accum, total_aux, aux_layers, s_logits, s_probs


# ---------------------------------------------------------------------------
# Pillar 2: Contrastive "Copy vs. Change" Split Output Head
# ---------------------------------------------------------------------------


class DeltaOutputHead(nn.Module):
    """Split Copy-Pointer + Orthogonal Mutation Subspace + Copy-Suppression Output Head.

    At step 0:
      - `mut_up.weight == 0` -> orthogonal mutation hidden delta is strictly `0.0`.
      - `copy_logit_scale == 0.0` and `copy_suppress_scale == 0.0` -> raw logit delta is strictly `0.0`.
      -> Exact `0.0` max logit diff vs base `lm_head(h)`!
    """

    def __init__(
        self,
        hidden_size: int,
        delta_rank: int = 64,
        rms_norm_eps: float = 1e-6,
        suppress_context_repeats: bool = False,
    ):
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.delta_rank = int(delta_rank)
        self.suppress_context_repeats = bool(suppress_context_repeats)

        self.mut_norm = DeltaRMSNorm(self.hidden_size, eps=rms_norm_eps)
        self.q_copy = nn.Linear(self.hidden_size, self.delta_rank, bias=False)
        self.k_copy = nn.Linear(self.hidden_size, self.delta_rank, bias=False)

        self.mutation_gate = nn.Linear(self.hidden_size, 1, bias=True)
        self.mut_down = nn.Linear(self.hidden_size, self.delta_rank, bias=False)
        self.mut_up = ZeroInitLinear(self.delta_rank, self.hidden_size, bias=False)

        self.copy_logit_scale = nn.Parameter(torch.zeros(1))
        self.copy_suppress_scale = nn.Parameter(torch.zeros(1))

        self.reset_delta_parameters()

    def reset_delta_parameters(self) -> None:
        if self.mutation_gate.bias is not None and self.mutation_gate.bias.device.type != "meta":
            nn.init.zeros_(self.mutation_gate.bias)
        if self.copy_logit_scale.device.type != "meta":
            with torch.no_grad():
                self.copy_logit_scale.zero_()
        if self.copy_suppress_scale.device.type != "meta":
            with torch.no_grad():
                self.copy_suppress_scale.zero_()
        self.mut_up.reset_parameters()

    def prepare_copy_context(
        self,
        h: torch.Tensor,
        input_ids: torch.Tensor | None,
        cur_mask: torch.Tensor | None = None,
        cache: Any | None = None,
        use_cache: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None, int]:
        """Compute `k_copy` for `h` and combine with cached prefix copy keys/ids."""
        h_norm = self.mut_norm(h)
        k_new = self.k_copy(h_norm)  # [B, T, R]

        if input_ids is None:
            return h_norm, None, None, None, 0

        bsz, seq_len = input_ids.shape
        mask_new = (
            cur_mask.bool()
            if cur_mask is not None
            else torch.ones(bsz, seq_len, device=input_ids.device, dtype=torch.bool)
        )

        past_len = 0
        if cache is not None and getattr(cache, "delta_copy_keys", None) is not None:
            prev_k = cache.delta_copy_keys.to(device=k_new.device, dtype=k_new.dtype)
            prev_ids = cache.delta_copy_ids.to(device=input_ids.device, dtype=input_ids.dtype)
            past_len = int(prev_k.shape[1])
            k_all = torch.cat([prev_k, k_new], dim=1)
            ids_all = torch.cat([prev_ids, input_ids], dim=1)
            if getattr(cache, "delta_copy_mask", None) is not None:
                prev_m = cache.delta_copy_mask.to(device=mask_new.device, dtype=torch.bool)
                kv_mask = torch.cat([prev_m, mask_new], dim=1)
            else:
                kv_mask = torch.cat(
                    [torch.ones(bsz, past_len, device=mask_new.device, dtype=torch.bool), mask_new],
                    dim=1,
                )
        else:
            k_all = k_new
            ids_all = input_ids
            kv_mask = mask_new

        if use_cache and cache is not None:
            cache.delta_copy_keys = k_all.detach()
            cache.delta_copy_ids = ids_all.detach()
            cache.delta_copy_mask = kv_mask.detach()

        return h_norm, k_all, ids_all, kv_mask, past_len

    def compute_orthogonal_mutation(self, h_norm: torch.Tensor, alpha: torch.Tensor) -> torch.Tensor:
        """Compute gated mutation delta orthogonal to `h_norm` (exact 0.0 when `mut_up == 0`)."""
        mut_raw = self.mut_up(F.silu(self.mut_down(h_norm)))
        # Project out component along normalized h_norm so mutation spans an orthogonal subspace.
        u_h = F.normalize(h_norm.float(), p=2, dim=-1, eps=1e-6)
        proj = (mut_raw.float() * u_h).sum(dim=-1, keepdim=True) * u_h
        mut_orth = (mut_raw.float() - proj).to(h_norm.dtype)
        return alpha.to(mut_orth.dtype) * mut_orth

    def compute_copy_distribution(
        self,
        h_norm_q: torch.Tensor,
        q_abs_positions: torch.Tensor,
        k_all: torch.Tensor,
        ids_all: torch.Tensor,
        kv_mask: torch.Tensor,
        vocab_size: int,
        include_repeat_boost: bool | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor]:
        """Causal pointer attention over `0..t` scattered into vocab space.

        Returns `(attn [B, T_q, KV], copy_vocab [B, T_q, V], repeat_boost | None, causal_mask)`.
        """
        bsz, t_q, _ = h_norm_q.shape
        kv_len = k_all.shape[1]

        q = self.q_copy(h_norm_q)  # [B, T_q, R]
        scores = torch.matmul(q.float(), k_all.float().transpose(-1, -2)) / math.sqrt(self.delta_rank)

        k_idx = torch.arange(kv_len, device=h_norm_q.device, dtype=torch.long).view(1, 1, kv_len)
        causal = k_idx <= q_abs_positions.view(1, t_q, 1)  # [1, T_q, KV]
        valid_mask = causal & kv_mask.view(bsz, 1, kv_len)
        has_any = valid_mask.any(dim=-1, keepdim=True)
        # Guard left-padded / all-False rows so softmax never yields NaN.
        safe_mask = valid_mask | (~has_any & (k_idx == 0))

        scores = scores.masked_fill(~safe_mask, -1e9)
        attn = F.softmax(scores, dim=-1) * has_any.to(torch.float32)  # [B, T_q, KV]

        scatter_idx = ids_all.unsqueeze(1).expand(bsz, t_q, kv_len).clamp(0, vocab_size - 1)
        copy_vocab = torch.zeros(bsz, t_q, vocab_size, device=h_norm_q.device, dtype=torch.float32)
        copy_vocab.scatter_add_(dim=-1, index=scatter_idx, src=attn)

        want_repeat = self.suppress_context_repeats if include_repeat_boost is None else bool(include_repeat_boost)
        repeat_boost: torch.Tensor | None = None
        if want_repeat:
            ctx_counts = torch.zeros(bsz, t_q, vocab_size, device=h_norm_q.device, dtype=torch.float32)
            ctx_counts.scatter_add_(dim=-1, index=scatter_idx, src=valid_mask.to(torch.float32))
            repeat_boost = torch.clamp(ctx_counts - 1.0, min=0.0, max=1.0)
        return attn, copy_vocab, repeat_boost, valid_mask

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
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
        """Compute full `[B, T_q, V]` softcapped logits and diagnostics."""
        alpha_logits = self.mutation_gate(h_norm_sel)  # [B, T_q, 1]
        alpha = torch.sigmoid(alpha_logits.float())  # [B, T_q, 1]
        h_mut = self.compute_orthogonal_mutation(h_norm_sel, alpha).to(h_sel.dtype)

        raw_logits = F.linear(h_sel + h_mut, lm_head_weight)
        attn = None
        copy_vocab = None
        valid_mask = None

        if k_all is not None and ids_all is not None and kv_mask is not None and q_abs_positions is not None:
            vocab_size = lm_head_weight.shape[0]
            attn, copy_vocab, repeat_boost, valid_mask = self.compute_copy_distribution(
                h_norm_sel, q_abs_positions, k_all, ids_all, kv_mask, vocab_size
            )
            copy_scale = torch.where(
                self.copy_logit_scale.float() >= 0.0,
                self.copy_logit_scale.float(),
                torch.zeros_like(self.copy_logit_scale.float()),
            )
            suppr_scale = torch.where(
                self.copy_suppress_scale.float() >= 0.0,
                self.copy_suppress_scale.float(),
                torch.zeros_like(self.copy_suppress_scale.float()),
            )
            copy_term = copy_scale * (1.0 - alpha) * torch.log1p(8.0 * copy_vocab)
            suppr_gate = F.relu(alpha - 0.5) * 2.0
            suppr_vocab = copy_vocab + (
                0.1 * repeat_boost if (self.suppress_context_repeats and repeat_boost is not None) else 0.0
            )
            suppr_term = suppr_scale * suppr_gate * suppr_vocab
            delta_bias = (copy_term - suppr_term).to(raw_logits.dtype)
            raw_logits = raw_logits + delta_bias

        if fp32_softcap:
            raw_logits = raw_logits.float()
        if softcap > 0.0:
            raw_logits = softcap * torch.tanh(raw_logits / softcap)

        return raw_logits, alpha_logits, alpha, attn, copy_vocab, valid_mask

    def subspace_orthogonality_loss(self) -> torch.Tensor:
        """Keep mutation subspace distinct from copy-query subspace."""
        w_q = F.normalize(self.q_copy.weight.float(), p=2, dim=1, eps=1e-6)
        w_m = F.normalize(self.mut_down.weight.float(), p=2, dim=1, eps=1e-6)
        gram = torch.matmul(w_m, w_q.t())
        return (gram * gram).mean()


# ---------------------------------------------------------------------------
# Pillar 3: 3-Tier System-RAM Product-Key Micro-Memory + Self-Writing Episodic Vault
# ---------------------------------------------------------------------------


class EpisodicVault:
    """Inference-only CPU associative memory verified by provenance and checkpoint SHA-256."""

    def __init__(
        self,
        hidden_size: int,
        min_similarity: float = 0.72,
        temperature: float = 16.0,
        checkpoint_sha256: str | None = None,
    ):
        self.hidden_size = int(hidden_size)
        self.min_similarity = float(min_similarity)
        self.temperature = float(temperature)
        self.checkpoint_sha256 = str(checkpoint_sha256) if checkpoint_sha256 else None
        self.keys: list[torch.Tensor] = []  # unit-norm FP32 tensors on CPU [hidden_size]
        self.values: list[torch.Tensor] = []  # FP32 tensors on CPU [hidden_size]
        self.receipts: list[str] = []
        self.metadata: list[dict[str, Any]] = []
        self._receipt_to_idx: dict[str, int] = {}
        self._key_mat: torch.Tensor | None = None
        self._val_mat: torch.Tensor | None = None

    def _compute_vault_sha256(self) -> str:
        h = hashlib.sha256()
        h.update(f"{self.hidden_size}:{self.min_similarity:.8g}:{self.temperature:.8g}".encode("utf-8"))
        for r, k, v in zip(self.receipts, self.keys, self.values):
            h.update(r.encode("utf-8"))
            h.update(k.detach().to(device="cpu", dtype=torch.float32).contiguous().numpy().tobytes())
            h.update(v.detach().to(device="cpu", dtype=torch.float32).contiguous().numpy().tobytes())
        return h.hexdigest()

    def __len__(self) -> int:
        return len(self.keys)

    def _rebuild_cache(self) -> None:
        if not self.keys:
            self._key_mat = None
            self._val_mat = None
        else:
            self._key_mat = torch.stack(self.keys, dim=0)  # [M, D] on CPU
            self._val_mat = torch.stack(self.values, dim=0)  # [M, D] on CPU

    def write(
        self,
        hidden_key: torch.Tensor,
        value_vec: torch.Tensor,
        receipt_sha256: str,
        meta: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        if not isinstance(receipt_sha256, str) or not receipt_sha256.strip():
            raise ValueError("receipt_sha256 must be a non-empty provenance digest string")
        receipt = receipt_sha256.strip()
        k = hidden_key.detach().to(device="cpu", dtype=torch.float32).reshape(-1)
        v = value_vec.detach().to(device="cpu", dtype=torch.float32).reshape(-1)
        if k.numel() != self.hidden_size:
            raise ValueError(f"hidden_key must have {self.hidden_size} elements, got {k.numel()}")
        if v.numel() != self.hidden_size:
            raise ValueError(f"value_vec must have {self.hidden_size} elements, got {v.numel()}")
        k_norm = F.normalize(k, p=2, dim=0, eps=1e-6)
        entry_meta = dict(meta or {})

        if receipt in self._receipt_to_idx:
            idx = self._receipt_to_idx[receipt]
            self.keys[idx] = k_norm
            self.values[idx] = v
            self.metadata[idx] = entry_meta
        else:
            idx = len(self.keys)
            self._receipt_to_idx[receipt] = idx
            self.keys.append(k_norm)
            self.values.append(v)
            self.receipts.append(receipt)
            self.metadata.append(entry_meta)
        self._rebuild_cache()
        return {"index": idx, "vault_size": len(self.keys), "receipt_sha256": receipt}

    def query(self, hidden_key: torch.Tensor, top_k: int = 3) -> list[dict[str, Any]]:
        if not self.keys or self._key_mat is None:
            return []
        q = F.normalize(hidden_key.detach().to(device="cpu", dtype=torch.float32).reshape(-1), p=2, dim=0, eps=1e-6)
        sims = torch.matmul(self._key_mat, q)  # [M]
        k = min(int(top_k), int(sims.numel()))
        vals, idxs = torch.topk(sims, k)
        out = []
        for s_val, i_val in zip(vals.tolist(), idxs.tolist()):
            out.append(
                {
                    "index": int(i_val),
                    "similarity": float(s_val),
                    "receipt_sha256": self.receipts[i_val],
                    "value": self.values[i_val].clone(),
                    "meta": dict(self.metadata[i_val]),
                }
            )
        return out

    def retrieve_delta(self, hidden_states: torch.Tensor) -> torch.Tensor | None:
        """Softly retrieve matching value vectors on CPU for positions exceeding `min_similarity`."""
        if not self.keys or self._key_mat is None or self._val_mat is None:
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
        gate = F.relu((max_sim - self.min_similarity) / max(1e-4, 1.0 - self.min_similarity))
        attn = F.softmax(self.temperature * sims, dim=-1)
        out = gate * torch.matmul(attn, self._val_mat)  # [N, D]
        return out.view(bsz, seq_len, dim).to(device=hidden_states.device, dtype=hidden_states.dtype)

    def state_dict(self, *, checkpoint_sha256: str | None = None) -> dict[str, Any]:
        ckpt_sha = checkpoint_sha256 if checkpoint_sha256 is not None else self.checkpoint_sha256
        return {
            "hidden_size": self.hidden_size,
            "min_similarity": self.min_similarity,
            "temperature": self.temperature,
            "checkpoint_sha256": str(ckpt_sha) if ckpt_sha else None,
            "vault_sha256": self._compute_vault_sha256(),
            "keys": [k.clone() for k in self.keys],
            "values": [v.clone() for v in self.values],
            "receipts": list(self.receipts),
            "metadata": list(self.metadata),
        }

    def load_state_dict(
        self,
        state: dict[str, Any],
        *,
        expected_checkpoint_sha256: str | None = None,
    ) -> None:
        saved_ckpt = state.get("checkpoint_sha256")
        req_ckpt = expected_checkpoint_sha256 if expected_checkpoint_sha256 is not None else self.checkpoint_sha256
        if req_ckpt is not None and saved_ckpt is not None and str(saved_ckpt) != str(req_ckpt):
            raise ValueError(
                f"EpisodicVault checkpoint_sha256 mismatch: vault={saved_ckpt!r}, model={req_ckpt!r}"
            )
        if req_ckpt is not None and not saved_ckpt:
            raise ValueError(
                f"EpisodicVault missing checkpoint_sha256 while model requires {req_ckpt!r}"
            )
        self.hidden_size = int(state.get("hidden_size", self.hidden_size))
        self.min_similarity = float(state.get("min_similarity", self.min_similarity))
        self.temperature = float(state.get("temperature", self.temperature))
        self.checkpoint_sha256 = str(saved_ckpt) if saved_ckpt else req_ckpt
        self.keys = [k.detach().to(device="cpu", dtype=torch.float32) for k in state.get("keys", [])]
        self.values = [v.detach().to(device="cpu", dtype=torch.float32) for v in state.get("values", [])]
        self.receipts = list(state.get("receipts", []))
        self.metadata = list(state.get("metadata", [{} for _ in self.receipts]))
        self._receipt_to_idx = {r: i for i, r in enumerate(self.receipts)}
        expected_vault_sha = state.get("vault_sha256")
        if expected_vault_sha and self._compute_vault_sha256() != str(expected_vault_sha):
            raise ValueError("EpisodicVault vault_sha256 integrity check failed")
        self._rebuild_cache()


class ProductKeyMicroMemory(nn.Module):
    """3-Tier System-RAM Product-Key Micro-Memory + Self-Writing Episodic Vault.

    - `sub_keys_a`, `sub_keys_b` (`256 x 64` each) live on compute device for fast `O(sqrt(N))` lookup.
    - `value_embed` (`65,536 x 128`) stays pinned in Host System RAM (`cpu`) when `pkm_device='cpu'`,
      surviving `.to('cuda')` / `.cuda()` / `.bfloat16()` cleanly with zero VRAM allocation.
    - `val_proj` is zero-initialized (`0.0` step-0 logit diff!).
    - `episodic_vault` stores runtime verified discoveries/repairs without gradient updates.
    """

    def __init__(
        self,
        hidden_size: int,
        subkeys: int = 256,
        top_k: int = 8,
        pkm_dim: int = 128,
        pkm_device: str = "cpu",
        rms_norm_eps: float = 1e-6,
        sparse: bool = True,
    ):
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.subkeys = int(subkeys)
        self.top_k = int(top_k)
        self.pkm_dim = int(pkm_dim)
        if self.pkm_dim % 2 != 0:
            raise ValueError(f"pkm_dim must be even, got {self.pkm_dim}")
        self.sub_dim = self.pkm_dim // 2
        self.num_slots = self.subkeys * self.subkeys
        self.pkm_device = str(pkm_device)
        self.sparse = bool(sparse)

        self.h_norm = DeltaRMSNorm(self.hidden_size, eps=rms_norm_eps)
        self.q_proj = nn.Linear(self.hidden_size, self.pkm_dim, bias=False)
        self.q_norm_a = DeltaRMSNorm(self.sub_dim, eps=rms_norm_eps)
        self.q_norm_b = DeltaRMSNorm(self.sub_dim, eps=rms_norm_eps)
        self.sub_keys_a = nn.Parameter(torch.randn(self.subkeys, self.sub_dim) / math.sqrt(self.sub_dim))
        self.sub_keys_b = nn.Parameter(torch.randn(self.subkeys, self.sub_dim) / math.sqrt(self.sub_dim))

        # Support sparse=True row gradients + dead-slot utilization tracking (A6).
        self.value_embed = nn.Embedding(self.num_slots, self.pkm_dim, sparse=self.sparse)
        self.value_embed.weight._orrery_sparse_embed = self.sparse
        self.val_proj = ZeroInitLinear(self.pkm_dim, self.hidden_size, bias=False)
        self.register_buffer("vault_scale", torch.tensor(1.0, dtype=torch.float32))
        self.register_buffer("slot_hit_counts", torch.zeros(self.num_slots, dtype=torch.int64), persistent=False)

        self.episodic_vault = EpisodicVault(self.hidden_size)
        self._touched_slot_chunks: list[torch.Tensor] = []
        self.reset_delta_parameters()

    def reset_delta_parameters(self) -> None:
        if self.sub_keys_a.device.type != "meta":
            with torch.no_grad():
                nn.init.normal_(self.sub_keys_a, mean=0.0, std=1.0 / math.sqrt(self.sub_dim))
                nn.init.normal_(self.sub_keys_b, mean=0.0, std=1.0 / math.sqrt(self.sub_dim))
        if self.value_embed.weight.device.type != "meta":
            nn.init.normal_(self.value_embed.weight, mean=0.0, std=0.02)
        if self.vault_scale.device.type != "meta":
            with torch.no_grad():
                self.vault_scale.fill_(1.0)
        if self.slot_hit_counts.device.type != "meta":
            with torch.no_grad():
                self.slot_hit_counts.zero_()
        self.val_proj.reset_parameters()

    def dead_slot_stats(self) -> dict[str, int | float]:
        """Report touched vs untouched PKM slot counts and dead-slot fraction."""
        if self.slot_hit_counts.device.type == "meta":
            return {
                "total_slots": self.num_slots,
                "active_slots": 0,
                "dead_slots": self.num_slots,
                "dead_slot_pct": 100.0,
            }
        active = int((self.slot_hit_counts > 0).sum().item())
        dead = max(0, self.num_slots - active)
        return {
            "total_slots": self.num_slots,
            "active_slots": active,
            "dead_slots": dead,
            "dead_slot_pct": round(100.0 * dead / max(1, self.num_slots), 2),
        }

    def place_table_on_cpu(self) -> None:
        """Pin the value table and slot counter on Host System RAM (`cpu`) without disturbing meta tensors."""
        if self.value_embed.weight.device.type not in ("meta", "cpu"):
            self.value_embed = self.value_embed.to(device="cpu")
        if self.slot_hit_counts.device.type not in ("meta", "cpu"):
            self.slot_hit_counts = self.slot_hit_counts.to(device="cpu")

    def pop_touched_slots(self) -> torch.Tensor | None:
        if not self._touched_slot_chunks:
            return None
        idx = torch.unique(torch.cat(self._touched_slot_chunks))
        self._touched_slot_chunks.clear()
        return idx

    def _apply(self, fn, recurse: bool = True):
        if self.pkm_device != "cpu":
            return super()._apply(fn, recurse=recurse)
        saved_ve = self.value_embed
        saved_hits = self._buffers.get("slot_hit_counts")
        self._modules["value_embed"] = None
        if "slot_hit_counts" in self._buffers:
            self._buffers["slot_hit_counts"] = None
        try:
            ret = super()._apply(fn, recurse=recurse)
        finally:
            self._modules["value_embed"] = saved_ve
            if saved_hits is not None:
                self._buffers["slot_hit_counts"] = saved_hits

        if recurse and saved_ve is not None:
            w = saved_ve.weight
            probe = fn(torch.empty(0, device=w.device, dtype=w.dtype))
            if probe.device.type == "meta":
                saved_ve._parameters["weight"] = nn.Parameter(
                    torch.empty_like(w, device="meta", dtype=probe.dtype),
                    requires_grad=w.requires_grad,
                )
                saved_ve._parameters["weight"]._orrery_sparse_embed = self.sparse
                if saved_hits is not None:
                    self._buffers["slot_hit_counts"] = torch.empty_like(saved_hits, device="meta")
            elif w.device.type == "meta":
                saved_ve._parameters["weight"] = nn.Parameter(
                    torch.empty(w.shape, device="cpu", dtype=probe.dtype),
                    requires_grad=w.requires_grad,
                )
                saved_ve._parameters["weight"]._orrery_sparse_embed = self.sparse
                if saved_hits is not None:
                    self._buffers["slot_hit_counts"] = torch.zeros(self.num_slots, device="cpu", dtype=torch.int64)
            else:
                if w.dtype != probe.dtype or w.device.type != "cpu":
                    saved_ve._parameters["weight"] = nn.Parameter(
                        w.data.to(device="cpu", dtype=probe.dtype),
                        requires_grad=w.requires_grad,
                    )
                saved_ve._parameters["weight"]._orrery_sparse_embed = self.sparse
                if w.grad is not None:
                    saved_ve._parameters["weight"].grad = w.grad.to(device="cpu", dtype=probe.dtype)
                if saved_hits is not None and saved_hits.device.type != "cpu":
                    self._buffers["slot_hit_counts"] = saved_hits.to(device="cpu")
        return ret

    def _query_subkeys(self, hidden_states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute `O(sqrt(N))` product-key top-k slot indices `[B, T, K]` and normalized weights `[B, T, K]`."""
        q_a, q_b = self.q_proj(self.h_norm(hidden_states)).chunk(2, dim=-1)
        q_a = self.q_norm_a(q_a).float()
        q_b = self.q_norm_b(q_b).float()

        scores_a = torch.matmul(q_a, self.sub_keys_a.float().t())  # [B, T, S]
        scores_b = torch.matmul(q_b, self.sub_keys_b.float().t())  # [B, T, S]

        k_sub = min(self.subkeys, max(self.top_k, int(math.ceil(math.sqrt(self.top_k))) + 2))
        top_sa, idx_a = torch.topk(scores_a, k_sub, dim=-1)  # [B, T, k_sub]
        top_sb, idx_b = torch.topk(scores_b, k_sub, dim=-1)  # [B, T, k_sub]

        cand_scores = (top_sa.unsqueeze(-1) + top_sb.unsqueeze(-2)).reshape(
            hidden_states.shape[0], hidden_states.shape[1], k_sub * k_sub
        )
        cand_indices = (idx_a.unsqueeze(-1) * self.subkeys + idx_b.unsqueeze(-2)).reshape(
            hidden_states.shape[0], hidden_states.shape[1], k_sub * k_sub
        )
        eff_k = min(self.top_k, cand_scores.shape[-1])
        best_scores, best_pos = torch.topk(cand_scores, eff_k, dim=-1)
        slot_ids = torch.gather(cand_indices, -1, best_pos)
        weights = F.softmax(best_scores.float(), dim=-1)
        return slot_ids, weights

    @torch.no_grad()
    def write_verified_episode(
        self,
        hidden_key: torch.Tensor,
        value_vec: torch.Tensor,
        receipt_sha256: str,
        *,
        blend: float = 0.5,
        meta: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Fast-write a verified discovery/repair into both the CPU Episodic Vault and top-1 PKM slot."""
        if self.training:
            raise RuntimeError(
                "EpisodicVault is inference-only; switch module to eval() before calling write_verified_episode."
            )
        vault_info = self.episodic_vault.write(hidden_key, value_vec, receipt_sha256, meta=meta)

        # Also project key onto sub-keys and blend compressed signal into the nearest Host-RAM PKM slot.
        dev = self.q_proj.weight.device
        dtype = self.q_proj.weight.dtype
        hk = hidden_key.detach().to(device=dev, dtype=dtype).reshape(1, 1, self.hidden_size)
        slot_ids, _ = self._query_subkeys(hk)
        top_slot = int(slot_ids[0, 0, 0].item())

        v_cpu = value_vec.detach().to(device="cpu", dtype=torch.float32).reshape(-1)
        v_slot = v_cpu[: self.pkm_dim] if v_cpu.numel() >= self.pkm_dim else F.pad(v_cpu, (0, self.pkm_dim - v_cpu.numel()))
        if self.value_embed.weight.device.type != "meta":
            tbl_w = self.value_embed.weight
            cur = tbl_w[top_slot].detach().to(device="cpu", dtype=torch.float32)
            updated = (1.0 - float(blend)) * cur + float(blend) * v_slot
            tbl_w.data[top_slot].copy_(updated.to(device=tbl_w.device, dtype=tbl_w.dtype))

        vault_info["pkm_slot_id"] = top_slot
        return vault_info

    def query_episodic_vault(self, hidden_key: torch.Tensor, top_k: int = 3) -> list[dict[str, Any]]:
        return self.episodic_vault.query(hidden_key, top_k=top_k)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        slot_ids, weights = self._query_subkeys(hidden_states)
        table_dev = self.value_embed.weight.device

        if self.training and self.value_embed.weight.requires_grad:
            if attention_mask is not None:
                valid = slot_ids.detach()[attention_mask.to(slot_ids.device).bool()]
                touched = valid.to(table_dev).reshape(-1)
            else:
                touched = slot_ids.detach().to(table_dev).reshape(-1)
            if touched.numel() > 0:
                if table_dev.type == "cpu":
                    self._touched_slot_chunks.append(touched)
                if self.slot_hit_counts.device == table_dev and self.slot_hit_counts.device.type != "meta":
                    with torch.no_grad():
                        self.slot_hit_counts.index_add_(
                            0, touched.long(), torch.ones(touched.numel(), device=table_dev, dtype=torch.int64)
                        )

        fetched = self.value_embed(slot_ids.to(table_dev))  # [B, T, K, pkm_dim]
        if fetched.device != hidden_states.device:
            fetched = fetched.to(
                device=hidden_states.device,
                non_blocking=(table_dev.type == "cpu" and hidden_states.device.type == "cuda"),
            )
        mem_vec = (weights.unsqueeze(-1) * fetched.float()).sum(dim=-2).to(hidden_states.dtype)
        delta = self.val_proj(mem_vec)

        # EpisodicVault is strictly inference-only (never alters training graph or activations).
        if (not self.training) and len(self.episodic_vault) > 0:
            vault_delta = self.episodic_vault.retrieve_delta(hidden_states)
            if vault_delta is not None:
                delta = delta + self.vault_scale.to(device=delta.device, dtype=delta.dtype) * vault_delta

        if attention_mask is not None:
            delta = delta * attention_mask.to(dtype=delta.dtype).unsqueeze(-1)
        return hidden_states + delta


def collect_pkm_dead_slot_stats(module: nn.Module) -> dict[str, Any]:
    """Aggregate ``dead_slot_stats()`` across all ``ProductKeyMicroMemory`` submodules."""
    if not isinstance(module, nn.Module):
        raise TypeError(f"Expected nn.Module, got {type(module).__name__}")
    modules = 0
    skipped_meta = 0
    total_slots = 0
    active_slots = 0
    dead_slots = 0
    per_layer: dict[str, dict[str, int | float]] = {}
    for name, sub in module.named_modules():
        if not isinstance(sub, ProductKeyMicroMemory):
            continue
        if sub.slot_hit_counts.device.type == "meta":
            skipped_meta += 1
            continue
        st = sub.dead_slot_stats()
        sub_total = int(st["total_slots"])
        sub_active = int(st["active_slots"])
        sub_dead = int(st["dead_slots"])
        modules += 1
        total_slots += sub_total
        active_slots += sub_active
        dead_slots += sub_dead
        per_layer[name or "<root>"] = st
    dead_pct = round(100.0 * dead_slots / max(1, total_slots), 2) if modules > 0 else 0.0
    return {
        "modules": modules,
        "skipped_meta_modules": skipped_meta,
        "total_slots": total_slots,
        "active_slots": active_slots,
        "dead_slots": dead_slots,
        "dead_slot_pct": dead_pct,
        "per_layer": per_layer,
    }


def drain_pkm_touched_slots(module: nn.Module) -> dict[str, Any]:
    """Drain ``pop_touched_slots()`` across all materialized ``ProductKeyMicroMemory`` submodules."""
    if not isinstance(module, nn.Module):
        raise TypeError(f"Expected nn.Module, got {type(module).__name__}")
    module_count = 0
    skipped_meta = 0
    touched_module_count = 0
    total_unique_touched_slots = 0
    per_module_touched: dict[str, list[int]] = {}
    for name, sub in module.named_modules():
        if not isinstance(sub, ProductKeyMicroMemory):
            continue
        if sub.slot_hit_counts.device.type == "meta":
            skipped_meta += 1
            continue
        module_count += 1
        idx = sub.pop_touched_slots()
        if idx is not None and int(idx.numel()) > 0:
            touched_list = [int(v) for v in idx.detach().cpu().tolist()]
            touched_module_count += 1
            total_unique_touched_slots += len(touched_list)
        else:
            touched_list = []
        per_module_touched[name or "<root>"] = touched_list
    return {
        "module_count": module_count,
        "skipped_meta_modules": skipped_meta,
        "touched_module_count": touched_module_count,
        "total_unique_touched_slots": total_unique_touched_slots,
        "per_module_touched": per_module_touched,
    }


# ---------------------------------------------------------------------------
# Pillar 4: Built-In "Mental Compiler" WASI Execution Value Head
# ---------------------------------------------------------------------------


class MentalCompilerHead(nn.Module):
    """Lightweight value head trained on detached trunk hidden states with real execution targets."""

    def __init__(
        self,
        hidden_size: int,
        hidden_dim: int = 256,
        rms_norm_eps: float = 1e-6,
        detach_trunk: bool = True,
    ):
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.hidden_dim = int(hidden_dim)
        self.detach_trunk = bool(detach_trunk)
        self.norm = DeltaRMSNorm(self.hidden_size, eps=rms_norm_eps)
        self.fc1 = nn.Linear(self.hidden_size, self.hidden_dim, bias=True)
        self.fc2 = nn.Linear(self.hidden_dim, 1, bias=True)

    def forward(
        self,
        hidden_states: torch.Tensor,
        *,
        detach_trunk: bool | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        use_detach = self.detach_trunk if detach_trunk is None else bool(detach_trunk)
        h_in = hidden_states.detach() if use_detach else hidden_states
        h = self.norm(h_in)
        logits = self.fc2(F.silu(self.fc1(h)))  # [B, T, 1]
        probs = torch.sigmoid(logits.float()).to(hidden_states.dtype)
        return logits, probs


@torch.no_grad()
def _score_candidate_sequence(
    model: Any,
    full_ids: torch.Tensor,
    prompt_len: int,
    pad_token_id: int | None = None,
    eos_token_id: int | None = None,
    include_mutation_bonus: bool = False,
) -> dict[str, float]:
    """Score a generated sequence purely internally with `MentalCompilerHead` (+ optional `mutation_gate`)."""
    out = model(input_ids=full_ids, use_cache=False, return_logits=False, return_dict=True)
    resp_ids = full_ids[:, prompt_len:]
    valid = torch.ones_like(resp_ids, dtype=torch.bool)
    if pad_token_id is not None:
        valid = valid & (resp_ids != int(pad_token_id))
    if eos_token_id is not None:
        # Include first EOS, exclude trailing padding after EOS
        is_eos = resp_ids == int(eos_token_id)
        if bool(is_eos.any()):
            first_eos = int(is_eos[0].nonzero(as_tuple=True)[0][0].item())
            valid[:, first_eos + 1 :] = False

    n_valid = int(valid[0].sum().item())
    mc_scores = getattr(out, "mental_compiler_scores", None)
    mut_scores = getattr(out, "mutation_gate", None)

    mc_mean = 0.5
    mc_tail = 0.5
    if mc_scores is not None and n_valid > 0:
        # Align token predictions: hidden state at index (prompt_len - 1 .. total - 2) predicts resp_ids!
        resp_mc = mc_scores[0, prompt_len - 1 : prompt_len - 1 + resp_ids.shape[1], 0].float()
        resp_mc_v = resp_mc[valid[0]]
        mc_mean = float(resp_mc_v.mean().item())
        mc_tail = float(resp_mc_v[-min(4, resp_mc_v.numel()) :].mean().item())
    mc_score = 0.4 * mc_mean + 0.6 * mc_tail

    mut_bonus = 0.0
    if include_mutation_bonus and mut_scores is not None and n_valid > 0:
        resp_alpha = mut_scores[0, prompt_len - 1 : prompt_len - 1 + resp_ids.shape[1], 0].float()
        resp_alpha_v = resp_alpha[valid[0]]
        active = resp_alpha_v > 0.5
        if bool(active.any()):
            mut_bonus = 0.10 * float(resp_alpha_v[active].mean().item())

    total_score = mc_score + mut_bonus
    return {
        "score": float(total_score),
        "mc_score": float(mc_score),
        "mc_mean": float(mc_mean),
        "mc_tail": float(mc_tail),
        "mut_bonus": float(mut_bonus),
        "resp_len": int(n_valid),
    }


_UNSET = object()


def generate_with_mental_compiler_lookahead(
    model: Any,
    input_ids: torch.LongTensor,
    attention_mask: torch.Tensor | None = None,
    *,
    k: int = 4,
    max_new_tokens: int = 256,
    temperature: float = 0.7,
    temperatures: tuple[float, ...] | list[float] | None = None,
    top_p: float = 0.9,
    min_margin: float | None = None,
    uncertainty_threshold: float | None = None,
    include_mutation_bonus: bool = False,
    eos_token_id: Any = _UNSET,
    pad_token_id: Any = _UNSET,
    seed: int = 42,
    return_details: bool = False,
    **generate_kwargs,
) -> torch.LongTensor | tuple[torch.LongTensor, dict[str, Any]]:
    """100% unassisted K-draft internal lookahead using `MentalCompilerHead`.

    Never calls any external compiler, WASI runtime, or test harness during generation.
    Always runs under `torch.no_grad()` (never `torch.inference_mode()`).
    """
    if k < 1:
        raise ValueError(f"k must be >= 1, got {k}")
    if pad_token_id is _UNSET:
        pad_token_id = getattr(model.config, "pad_token_id", 0)
    if eos_token_id is _UNSET:
        eos_token_id = getattr(model.config, "eos_token_id", 2)
    primary_eos = eos_token_id[0] if isinstance(eos_token_id, (list, tuple)) else eos_token_id
    pad_fill = 0 if pad_token_id is None else int(pad_token_id)
    eff_min_margin = (
        float(getattr(model.config, "mc_min_margin", 0.03))
        if min_margin is None
        else float(min_margin)
    )
    eff_unc_threshold = (
        float(getattr(model.config, "mc_uncertainty_threshold", 1.01))
        if uncertainty_threshold is None
        else float(uncertainty_threshold)
    )

    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            gen_common = dict(generate_kwargs)
            gen_common.setdefault("use_cache", True)
            gen_common["max_new_tokens"] = int(max_new_tokens)
            gen_common["pad_token_id"] = pad_token_id
            gen_common["eos_token_id"] = eos_token_id

            if k == 1 or getattr(model, "mental_compiler_head", None) is None:
                seq = model.generate(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    do_sample=False,
                    **gen_common,
                )
                if not return_details:
                    return seq
                info = _score_candidate_sequence(
                    model, seq[:1], input_ids.shape[1], pad_token_id=pad_token_id, eos_token_id=primary_eos
                )
                return seq, {"k": 1, "selected_index": 0, "candidates": [info]}

            bsz = input_ids.shape[0]
            selected_rows: list[torch.Tensor] = []
            row_details: list[dict[str, Any]] = []

            for b in range(bsz):
                ids_b = input_ids[b : b + 1]
                mask_b = attention_mask[b : b + 1] if attention_mask is not None else None
                prompt_len = int(ids_b.shape[1])

                # Candidate 0: deterministic greedy baseline (evaluated first for early-exit gating)
                greedy_seq = model.generate(
                    input_ids=ids_b,
                    attention_mask=mask_b,
                    do_sample=False,
                    **gen_common,
                )
                cand0_info = _score_candidate_sequence(
                    model,
                    greedy_seq,
                    prompt_len,
                    pad_token_id=pad_token_id,
                    eos_token_id=primary_eos,
                    include_mutation_bonus=include_mutation_bonus,
                )
                cand0_info["draft_index"] = 0
                if cand0_info["mc_score"] >= eff_unc_threshold:
                    selected_rows.append(greedy_seq[0])
                    row_details.append({"selected_index": 0, "early_exit": True, "candidates": [cand0_info]})
                    continue

                candidates: list[torch.Tensor] = [greedy_seq]

                # Candidates 1..k-1: deterministic-seed stochastic lookahead drafts
                if k > 1:
                    if temperatures is not None:
                        temp_list = [max(1e-3, float(t)) for t in temperatures]
                        if not temp_list:
                            temp_list = [max(1e-3, float(temperature))]
                        while len(temp_list) < k - 1:
                            temp_list.append(temp_list[-1])
                        temp_list = temp_list[: k - 1]
                    elif k == 4 and abs(float(temperature) - 0.7) < 1e-6:
                        temp_list = [0.25, 0.45, 0.65]
                    else:
                        temp_list = [max(1e-3, float(temperature))] * (k - 1)

                    eos_list = (
                        [int(e) for e in eos_token_id]
                        if isinstance(eos_token_id, (list, tuple))
                        else ([int(eos_token_id)] if eos_token_id is not None else [])
                    )

                    def _trim_eos(row_t: torch.Tensor) -> torch.Tensor:
                        if eos_list:
                            resp_part = row_t[0, prompt_len:]
                            eos_t = torch.tensor(eos_list, device=resp_part.device, dtype=resp_part.dtype)
                            eos_hits = torch.isin(resp_part, eos_t).nonzero(as_tuple=True)[0]
                            if eos_hits.numel() > 0:
                                row_t = row_t[:, : prompt_len + int(eos_hits[0].item()) + 1]
                        return row_t

                    gen_state = torch.random.get_rng_state()
                    cuda_states = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
                    try:
                        if len(set(temp_list)) == 1:
                            batch_ids = ids_b.expand(k - 1, -1).contiguous()
                            batch_mask = mask_b.expand(k - 1, -1).contiguous() if mask_b is not None else None
                            torch.manual_seed(int(seed) + b * 1009)
                            if torch.cuda.is_available():
                                torch.cuda.manual_seed_all(int(seed) + b * 1009)
                            sampled_batch = model.generate(
                                input_ids=batch_ids,
                                attention_mask=batch_mask,
                                do_sample=True,
                                temperature=temp_list[0],
                                top_p=float(top_p),
                                **gen_common,
                            )
                            for d_i in range(k - 1):
                                candidates.append(_trim_eos(sampled_batch[d_i : d_i + 1]))
                        else:
                            for d_i, temp_d in enumerate(temp_list):
                                torch.manual_seed(int(seed) + b * 1009 + d_i)
                                if torch.cuda.is_available():
                                    torch.cuda.manual_seed_all(int(seed) + b * 1009 + d_i)
                                sampled_one = model.generate(
                                    input_ids=ids_b,
                                    attention_mask=mask_b,
                                    do_sample=True,
                                    temperature=temp_d,
                                    top_p=float(top_p),
                                    **gen_common,
                                )
                                candidates.append(_trim_eos(sampled_one))
                    finally:
                        torch.random.set_rng_state(gen_state)
                        if cuda_states is not None:
                            torch.cuda.set_rng_state_all(cuda_states)

                # Deduplicate exact token sequences before scoring (cand0 already scored above)
                scored: list[dict[str, Any]] = [cand0_info]
                cand0_key = tuple(int(t) for t in greedy_seq[0].tolist())
                seen_keys: dict[tuple[int, ...], dict[str, Any]] = {cand0_key: cand0_info}
                for idx_c in range(1, len(candidates)):
                    cand = candidates[idx_c]
                    key = tuple(int(t) for t in cand[0].tolist())
                    if key in seen_keys:
                        info = dict(seen_keys[key])
                        info["draft_index"] = idx_c
                        info["duplicate_of"] = seen_keys[key]["draft_index"]
                        scored.append(info)
                        continue
                    info = _score_candidate_sequence(
                        model,
                        cand,
                        prompt_len,
                        pad_token_id=pad_token_id,
                        eos_token_id=primary_eos,
                        include_mutation_bonus=include_mutation_bonus,
                    )
                    info["draft_index"] = idx_c
                    seen_keys[key] = info
                    scored.append(info)

                # Margin-protected selection: keep greedy Candidate 0 unless an alternative beats it by min_margin
                best_i = 0
                if len(scored) > 1:
                    best_alt_i = max(range(1, len(scored)), key=lambda i: (scored[i]["score"], -i))
                    diff = scored[best_alt_i]["score"] - scored[0]["score"]
                    if (eff_min_margin > 0.0 and diff >= eff_min_margin) or (eff_min_margin == 0.0 and diff > 0.0):
                        best_i = best_alt_i
                selected_rows.append(candidates[best_i][0])
                row_details.append({"selected_index": best_i, "early_exit": False, "candidates": scored})

            max_len = max(r.shape[0] for r in selected_rows)
            out_batch = input_ids.new_full((bsz, max_len), pad_fill)
            for b, row in enumerate(selected_rows):
                out_batch[b, : row.shape[0]] = row

            if not return_details:
                return out_batch
            details = row_details[0] if bsz == 1 else {"rows": row_details}
            return out_batch, details
    finally:
        if was_training:
            model.train()


# ---------------------------------------------------------------------------
# Lossless Upgrade Operator (Base Dense/MoE -> Orrery-Delta)
# ---------------------------------------------------------------------------


def upgrade_model_to_orrery_delta(
    base_model: nn.Module,
    *,
    use_adaptive_loop: bool = True,
    adaptive_loop_range: tuple[int, int] | list[int] | None = None,
    adaptive_max_passes: int = 2,
    adaptive_msg_rank: int = 64,
    adaptive_threshold: float = 0.5,
    use_delta_head: bool = True,
    delta_rank: int = 64,
    delta_suppress_context_repeats: bool = False,
    use_pkm_memory: bool = True,
    pkm_subkeys: int = 256,
    pkm_top_k: int = 8,
    pkm_dim: int = 128,
    pkm_device: str = "cpu",
    pkm_layer_idx: int | None = None,
    use_mental_compiler: bool = True,
    mental_compiler_hidden_dim: int = 0,
    mc_min_margin: float = 0.03,
    mc_uncertainty_threshold: float = 1.01,
) -> nn.Module:
    """Losslessly upgrade a base `OrreryForCausalLM` to `Orrery-Delta` (`0.0` step-0 logit diff)."""
    cfg_cls = base_model.config.__class__
    model_cls = base_model.__class__

    cfg_dict = base_model.config.to_dict()
    for drop_k in ("num_hidden_layers", "transformers_version", "_name_or_path"):
        cfg_dict.pop(drop_k, None)

    cfg_dict.update(
        use_adaptive_loop=use_adaptive_loop,
        adaptive_loop_range=list(adaptive_loop_range) if adaptive_loop_range is not None else None,
        adaptive_max_passes=adaptive_max_passes,
        adaptive_msg_rank=adaptive_msg_rank,
        adaptive_threshold=adaptive_threshold,
        use_delta_head=use_delta_head,
        delta_rank=delta_rank,
        delta_suppress_context_repeats=bool(delta_suppress_context_repeats),
        use_pkm_memory=use_pkm_memory,
        pkm_subkeys=pkm_subkeys,
        pkm_top_k=pkm_top_k,
        pkm_dim=pkm_dim,
        pkm_device=pkm_device,
        pkm_layer_idx=pkm_layer_idx,
        use_mental_compiler=use_mental_compiler,
        mental_compiler_hidden_dim=mental_compiler_hidden_dim,
        mc_min_margin=float(mc_min_margin),
        mc_uncertainty_threshold=float(mc_uncertainty_threshold),
    )
    new_cfg = cfg_cls(**cfg_dict)
    upgraded = model_cls(new_cfg)

    src_dtype = next((p.dtype for p in base_model.parameters() if p.is_floating_point()), None)
    if src_dtype is not None and upgraded.dtype != src_dtype:
        upgraded = upgraded.to(dtype=src_dtype)

    missing, unexpected = upgraded.load_state_dict(base_model.state_dict(), strict=False)
    if unexpected:
        raise ValueError(f"Unexpected tensors during Orrery-Delta upgrade: {unexpected}")
    allowed_prefixes = (
        "model.adaptive_loop.",
        "model.pkm.",
        "delta_head.",
        "mental_compiler_head.",
    )
    bad_missing = [k for k in missing if not k.startswith(allowed_prefixes)]
    if bad_missing:
        raise ValueError(f"Base weights missing during Orrery-Delta upgrade: {bad_missing}")

    if hasattr(upgraded, "tie_weights"):
        upgraded.tie_weights()
    if getattr(upgraded.model, "pkm", None) is not None and new_cfg.pkm_device == "cpu":
        upgraded.model.pkm.place_table_on_cpu()
    if getattr(upgraded.model, "engram", None) is not None and new_cfg.engram_device == "cpu":
        upgraded.model.engram.place_table_on_cpu()
    if not base_model.training:
        upgraded.eval()
    return upgraded


def upgrade_checkpoint_to_orrery_delta(
    src_dir: str | Path,
    dst_dir: str | Path | None = None,
    model_cls: type | None = None,
    **delta_kwargs,
) -> tuple[nn.Module, dict[str, Any]]:
    """Load an existing Orrery HF directory and losslessly upgrade it to `Orrery-Delta`."""
    src_path = Path(src_dir)
    if model_cls is None:
        import importlib
        if __package__:
            model_cls = importlib.import_module(".modeling_orrery", __package__).OrreryForCausalLM
        else:
            model_cls = importlib.import_module("modeling_orrery").OrreryForCausalLM

    base_model = model_cls.from_pretrained(src_path, local_files_only=True)
    upgraded = upgrade_model_to_orrery_delta(base_model, **delta_kwargs)
    info = {
        "src_dir": str(src_path),
        "src_params": sum(p.numel() for p in base_model.parameters()),
        "dst_params": sum(p.numel() for p in upgraded.parameters()),
        "dst_summary": upgraded.parameter_summary() if hasattr(upgraded, "parameter_summary") else {},
    }
    if dst_dir is not None:
        dst_path = Path(dst_dir)
        dst_path.mkdir(parents=True, exist_ok=True)
        upgraded.save_pretrained(dst_path, safe_serialization=True)
        for fname in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "chat_template.jinja", "generation_config.json"):
            src_f = src_path / fname
            if src_f.is_file():
                (dst_path / fname).write_bytes(src_f.read_bytes())
        info["dst_dir"] = str(dst_path)
    return upgraded, info


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _delta_is_reparse_or_symlink(path: str | Path) -> bool:
    import os as _os
    import stat as _stat

    try:
        st = _os.lstat(path)
    except FileNotFoundError:
        return False
    if _stat.S_ISLNK(st.st_mode):
        return True
    reparse_flag = getattr(_stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x0400)
    return bool(getattr(st, "st_file_attributes", 0) & reparse_flag)


def main(argv: Sequence[str] | None = None) -> int:
    """Staged zero-mmap CLI operator migration wrapping `upgrade_checkpoint_to_orrery_delta`."""
    import argparse
    import json as _json
    import os as _os
    import shutil as _shutil

    parser = argparse.ArgumentParser(description="Migrate an Orrery checkpoint to Orrery-Delta (staged, zero mmap).")
    parser.add_argument("--migrate-checkpoint", type=Path, required=True, help="Source Orrery HF checkpoint directory")
    parser.add_argument("--out", type=Path, required=True, help="New destination directory (must not overlap --migrate-checkpoint)")
    parser.add_argument("--delta-kwargs-json", type=str, default=None, help="Optional JSON object of upgrade_model_to_orrery_delta kwargs")
    args = parser.parse_args(argv)

    src_raw = args.migrate_checkpoint
    dst_raw = args.out
    if _delta_is_reparse_or_symlink(src_raw):
        raise ValueError(f"Refusing symlink/reparse source checkpoint: {src_raw}")
    if _delta_is_reparse_or_symlink(dst_raw):
        raise ValueError(f"Refusing symlink/reparse destination path: {dst_raw}")
    src_res = _os.path.realpath(str(src_raw))
    dst_res = _os.path.realpath(str(dst_raw))
    if not _os.path.isdir(src_res):
        raise FileNotFoundError(f"Source checkpoint directory not found: {src_raw}")
    src_cmp = _os.path.normcase(src_res)
    dst_cmp = _os.path.normcase(dst_res)
    src_pref = src_cmp if src_cmp.endswith(_os.sep) else (src_cmp + _os.sep)
    dst_pref = dst_cmp if dst_cmp.endswith(_os.sep) else (dst_cmp + _os.sep)
    if dst_cmp == src_cmp or dst_cmp.startswith(src_pref) or src_cmp.startswith(dst_pref):
        raise ValueError(f"Refusing in-place or overlapping migration: src={src_res}, out={dst_res}")
    if _os.path.exists(dst_res):
        raise FileExistsError(f"Destination already exists (refusing overwrite): {dst_res}")
    dst_parent_base = _os.path.realpath(str(Path(dst_res).parent))
    dst_parent_pref = dst_parent_base if dst_parent_base.endswith(_os.sep) else (dst_parent_base + _os.sep)
    dst_name = Path(dst_res).name
    if dst_name in ("", ".", "..") or any(ch in dst_name for ch in ("/", "\\", ":", "\x00")):
        raise ValueError(f"Unsafe destination directory name: {dst_name!r}")
    delta_kwargs: dict[str, Any] = {}
    if args.delta_kwargs_json is not None:
        parsed_kw = _json.loads(args.delta_kwargs_json)
        if not isinstance(parsed_kw, dict):
            raise ValueError("--delta-kwargs-json must be a JSON object")
        delta_kwargs = parsed_kw

    _os.makedirs(dst_parent_base, exist_ok=True)
    stage_name = f".{dst_name}.tmp_delta_{_os.getpid()}"
    stage_raw = _os.path.join(dst_parent_base, stage_name)
    if _delta_is_reparse_or_symlink(stage_raw):
        raise ValueError(f"Refusing symlink/reparse staging path: {stage_name!r}")
    stage_res = _os.path.realpath(stage_raw)
    if (
        not stage_res.startswith(dst_parent_pref)
        or not _os.path.normcase(stage_res).startswith(_os.path.normcase(dst_parent_pref))
        or _os.path.normcase(_os.path.dirname(stage_res)) != _os.path.normcase(dst_parent_base)
    ):
        raise ValueError(f"Staging directory resolves outside {dst_parent_base}")
    if _os.path.exists(stage_res):
        raise FileExistsError(f"Staging directory already exists: {stage_res}")

    try:
        import importlib

        model_cls = (
            importlib.import_module(".modeling_orrery", __package__).OrreryForCausalLM
            if __package__
            else importlib.import_module("modeling_orrery").OrreryForCausalLM
        )

        class _NoMmapModelLoader:
            @staticmethod
            def from_pretrained(p, **kw):
                kw.setdefault("disable_mmap", True)
                return model_cls.from_pretrained(p, **kw)

        _upgraded, info = upgrade_checkpoint_to_orrery_delta(
            Path(src_res), Path(stage_res), model_cls=_NoMmapModelLoader, **delta_kwargs
        )
        file_hashes: dict[str, str] = {}
        stage_pref = stage_res if stage_res.endswith(_os.sep) else (stage_res + _os.sep)
        for entry in sorted(_os.listdir(stage_res)):
            if entry in (".", "..") or any(ch in entry for ch in ("/", "\\", ":", "\x00")):
                continue
            ep_raw = _os.path.join(stage_res, entry)
            if _delta_is_reparse_or_symlink(ep_raw):
                raise ValueError(f"Refusing symlink/reparse staged artifact: {entry!r}")
            ep_res = _os.path.realpath(ep_raw)
            if (
                not ep_res.startswith(stage_pref)
                or not _os.path.normcase(ep_res).startswith(_os.path.normcase(stage_pref))
                or not _os.path.isfile(ep_res)
            ):
                continue
            h = hashlib.sha256()
            flags = _os.O_RDONLY | getattr(_os, "O_BINARY", 0) | getattr(_os, "O_NOFOLLOW", 0)
            fd = _os.open(ep_res, flags)
            try:
                with _os.fdopen(fd, "rb") as fh:
                    fd = -1
                    for chunk in iter(lambda: fh.read(1024 * 1024), b""):
                        h.update(chunk)
            finally:
                if fd >= 0:
                    _os.close(fd)
            file_hashes[entry] = h.hexdigest()

        manifest = {
            "schema": "orrery-delta-migration-v1",
            "src_dir": src_res,
            "dst_dir": dst_res,
            "src_params": info["src_params"],
            "dst_params": info["dst_params"],
            "files_sha256": file_hashes,
        }
        m_raw = _os.path.join(stage_res, "delta_migration_manifest.json")
        if _delta_is_reparse_or_symlink(m_raw):
            raise ValueError("Refusing symlink/reparse migration manifest")
        m_res = _os.path.realpath(m_raw)
        if (
            not m_res.startswith(stage_pref)
            or not _os.path.normcase(m_res).startswith(_os.path.normcase(stage_pref))
            or _os.path.normcase(_os.path.dirname(m_res)) != _os.path.normcase(stage_res)
        ):
            raise ValueError(f"Migration manifest resolves outside {stage_res}")
        wflags = _os.O_WRONLY | _os.O_CREAT | _os.O_EXCL | getattr(_os, "O_BINARY", 0) | getattr(_os, "O_NOFOLLOW", 0)
        wfd = _os.open(m_res, wflags, 0o600)
        try:
            with _os.fdopen(wfd, "w", encoding="utf-8", newline="\n") as mfh:
                wfd = -1
                mfh.write(_json.dumps(manifest, indent=2, sort_keys=True) + "\n")
                mfh.flush()
                _os.fsync(mfh.fileno())
        finally:
            if wfd >= 0:
                _os.close(wfd)
        _os.replace(stage_res, dst_res)
        print(_json.dumps(manifest, indent=2, sort_keys=True))
        return 0
    except BaseException:
        if _os.path.exists(stage_res):
            _shutil.rmtree(stage_res, ignore_errors=True)
        raise


if __name__ == "__main__":
    raise SystemExit(main())
