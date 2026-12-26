"""Prompt mode for the Neural Cathedral: run a short prompt through a named checkpoint on the CPU and record
what the model does with it.

The viewer's other panels show statistics of the *weights*. This module is the only part that runs the model. For
one prompt of at most ``MAX_PROMPT_TOKENS`` tokens it records, in a single forward pass:

* ``acts``   SwiGLU activations ``silu(gate(x)) * up(x)``, the tensor that feeds ``down_proj``: [layers, T, intermediate]
* ``attn``   attention weights of every query head: [layers, heads, T, T] (query row, key column)
* ``flow``   RMS of each block input, post-attention and output residual, both realized update RMS values and
             their cosine per position; full-vocabulary output entropy and top-1 probability margin
* ``lens``   logit lens: final RMSNorm then the tied LM head applied to the residual stream entering layer 0 and
             leaving every layer: top-k ids and probabilities per stream and position

Attention weights are not returned by ``scaled_dot_product_attention``, so they are recomputed from the exact q, k
and mask tensors each layer passed to it (float32 softmax of q.k / sqrt(head_dim)). The model's own output is not
changed by any hook.

The forward pass runs in the regime the model trains in: ``packed_doc_mask=True`` when the config has
``intra_doc_mask``, so a ``<|file_sep|>`` (``bos_token_id``) in the prompt starts a new document, attention never
crosses that boundary, and RoPE positions restart there. Document ids and positions reported to the page are read
back from the tensors the model used (the dense mask and the ``RotaryEmbedding`` call), not re-derived.

Generation (optional, ``max_new_tokens`` > 0): the continuation is produced first, on the same CPU model, by
``generate`` (greedy, or temperature / top-p sampling from a seeded generator), and the single traced forward pass
then covers prompt + output, so every output token has activations, attention and a logit lens like a prompt token.
``generate`` runs in the same regime as the trace: with ``intra_doc_mask`` only the last document (from the last
document-start token on) can influence the next token, so that document alone is fed, with a KV cache, on the plain causal
path. That is the same function as the packed-row forward at the last position (tested), at a fraction of the cost.
The document start is ``config.bos_token_id``, which is what the model's mask uses; in the 1B exports that is the
tokenizer's ``<|file_sep|>`` (id 15). A checkpoint where the two differ is reported when it is loaded.
The token at position t is chosen from the logits at position t-1; each output token records that explicitly.

Resource rules (the host also runs training data loading): CPU only, at most ``MAX_THREADS`` torch threads, one
model in memory, loaded on first use and dropped after ``IDLE_UNLOAD_S`` seconds without a request, one run at a
time (a second concurrent run is refused with ``Busy``).

Ownership and threads: ``PromptEngine`` owns the loaded model, the tokenizer and the last run. Every public method
may be called from any HTTP worker thread; ``run`` is serialised by a non-blocking lock, readers take a short
state lock and get immutable ``bytes``/JSON-ready values. ``trace`` is a pure function of (model, ids) and is what
the tests call with a small random model.

Compare checkpoints (``/api/prompt/compare``): the same prompt and one scoring rule are applied to several
checkpoints in training order (``global_tokens``), one after the other, so the page can show at which saved
checkpoint the model first gets the prompt right. Two scoring modes: a teacher-forced next-token ``probe`` (rank and
probability of a target token after the prefix, at the final layer and in the logit lens of every stream) and a
greedy ``generate`` scored by exact match, "contains any of" or a wildcard pattern (``*`` and ``?``, matched by a
small loop in this file: no pattern a request sends is ever compiled as a regular expression). Generated text is
only ever compared as text; it is never executed. The job runs on one worker thread that holds the run lock from start to finish, so a
comparison and a normal run never overlap, and it loads one model at a time: ``_ensure_loaded`` drops the model in
memory before it reads the next. Results are cached in memory per (checkpoint file, precision, scoring spec).
"""
from __future__ import annotations

import collections
import copy
import gc
import inspect
import json
import math
import os
import secrets
import sys
import threading
import time
import traceback
import urllib.parse
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

# Forced, not setdefault: this process must never touch a GPU, whatever the launching shell exported. It only has
# an effect if it runs before torch initialises a device, which is why it sits above the torch import.
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["HIP_VISIBLE_DEVICES"] = "-1"

import numpy as np
import torch

MAX_PROMPT_TOKENS = 512
MAX_PROMPT_CHARS = 32768
MAX_THREADS = 4
IDLE_UNLOAD_S = 300.0
TOP_K = 5
DEFAULT_MAX_NEW_TOKENS = 48    # output tokens generated when a request does not say
MAX_NEW_TOKENS = 256           # hard cap per run; prompt + output also stays within MAX_PROMPT_TOKENS
MAX_TEMPERATURE = 5.0
MIN_TEMPERATURE = 1e-3         # smallest sampling temperature; below it logits / T overflows long before it matters. 0 = greedy
MAX_SEED = 2 ** 32 - 1
FILE_SEP_TOKEN = "<|file_sep|>"   # the document boundary of the tokenizer (id 15 in the 1B exports)
STOP_REASONS = ("eos", "file_sep", "max_new_tokens", "window")
MIN_FREE_RAM_GB = 2.0          # headroom required on top of the model itself before a load is attempted
SCHEMA = "orrery-prompt-run-v1"
PRECISIONS = ("bf16", "fp32")
# bf16 is the dtype the exports are stored in. Measured on the 1B export with 4 threads (Zen 5, AVX512_BF16) it was
# also the lighter choice: about 4.0 GB peak working set (4.9 GB peak commit) over 512-token runs, against 5.5 GB
# peak working set for fp32, and no slower.
DEFAULT_PRECISION = "bf16"

# Compare checkpoints
COMPARE_SCHEMA = "orrery-prompt-compare-v1"
COMPARE_MODES = ("probe", "generate")
COMPARE_RULES = ("exact", "contains", "wildcard")
COMPARE_DEFAULT_NEW_TOKENS = 32   # output tokens per checkpoint when a generated-answer request does not say
COMPARE_MAX_NEW_TOKENS = 64       # hard cap per checkpoint (a comparison repeats the generation for every checkpoint)
COMPARE_MAX_CHECKPOINTS = 64
COMPARE_MAX_ACCEPT = 16           # accepted strings of the "contains" rule
COMPARE_MAX_ANSWER_CHARS = 512    # an expected answer, an accepted string or a typed probe target
COMPARE_MAX_WILDCARD_CHARS = 200  # a wildcard pattern
COMPARE_MAX_SCORED_CHARS = 65536  # an answer longer than this gets no wildcard verdict (64 tokens never come near it)
COMPARE_CACHE_ENTRIES = 256       # finished per-checkpoint results kept in memory (least recently used go first)
MAX_TOKEN_ID = 2 ** 31 - 1


class PromptError(Exception):
    """A request that cannot be served; ``status`` is the HTTP status the route should answer with."""

    def __init__(self, message: str, status: int = 400):
        super().__init__(message)
        self.status = status


class Busy(PromptError):
    def __init__(self, message: str = "a prompt run is already in progress; one run at a time"):
        super().__init__(message, 409)


# --------------------------------------------------------------------------------------------------------------
# Tracing (pure: model + ids in, arrays out)
# --------------------------------------------------------------------------------------------------------------
@dataclass
class Trace:
    """Everything recorded from one forward pass. Arrays are owned by the trace and never aliased by the model."""

    ids: np.ndarray            # [T] int64
    acts: np.ndarray           # [L, T, I] float16: silu(gate) * up, the input of down_proj
    attn: np.ndarray           # [L, H, T, T] float16: attention weight of query i (row) on key j (column)
    entropy: np.ndarray        # [L, H, T] float32: Shannon entropy of each attention row, in bits
    allowed: np.ndarray        # [T, T] bool: the mask the model applied (True = key may be attended)
    doc_ids: np.ndarray        # [T] int64: document index of each token, read back from the mask
    positions: np.ndarray      # [T] int64: the RoPE position the model used for each token
    lens_ids: np.ndarray       # [L+1, T, K] int32: top-k token ids of each residual stream (0 = entering layer 0)
    lens_p: np.ndarray         # [L+1, T, K] float32: their probabilities
    final_p: np.ndarray        # [L+1, T] float32: probability of the model's final top-1 token in each stream
    final_rank: np.ndarray     # [L+1, T] int32: its rank there (0 = top-1)
    logits: np.ndarray | None  # [T, V] float32 model output (kept only when asked for; tests)
    doc_mask_active: bool      # the intra-document path ran (packed_doc_mask=True)
    mask_matches_doc_ids: bool # mask_self_check(): mask, document partition and positions all match the rule
    seconds: dict[str, float]
    residual_flow: np.ndarray | None = None  # [L, T, 6] float32; NaN denotes an unmeasured/undefined scalar
    output_entropy_bits: np.ndarray | None = None  # [T] float32, actual final vocabulary distribution
    top1_margin: np.ndarray | None = None  # [T] float32, top-1 minus top-2 probability
    cplm_copy_gate: np.ndarray | None = None  # [T] float32, effective CPLM pointer copy probability g_t when present
    final_top_ids: np.ndarray | None = None  # [T] int32, actual model top-1 token id (including CPLM pointer mixture)
    final_top_p: np.ndarray | None = None  # [T] float32, actual model top-1 token probability


RESIDUAL_FLOW_FIELDS = ("input_rms", "post_attn_rms", "output_rms", "attn_update_rms", "mlp_update_rms", "update_cosine")


def residual_scalars(before: torch.Tensor, after_attn: torch.Tensor, after: torch.Tensor) -> np.ndarray:
    """Owned float32 [T, 6] scalars from realized residuals [T, D]. Caller owns its hooks and runs serially.

    Detached float64 temporaries keep norm reductions finite for large finite float32 residuals. Only scalar
    vectors survive this call. A zero update has no direction, so its cosine is NaN internally and null in JSON.
    """
    if before.ndim != 2 or before.shape != after_attn.shape or before.shape != after.shape:
        raise PromptError("residual measurements require matching [tokens, hidden] tensors", 500)
    x, y, z = (v.detach().double() for v in (before, after_attn, after))
    da, dm = y - x, z - y
    rms = lambda v: v.square().mean(dim=-1).sqrt()
    na, nm = torch.linalg.vector_norm(da, dim=-1), torch.linalg.vector_norm(dm, dim=-1)
    cosine = torch.full_like(na, float("nan"))
    valid = (na > 0) & (nm > 0)
    cosine[valid] = ((da[valid] / na[valid, None]) * (dm[valid] / nm[valid, None])).sum(-1).clamp(-1, 1)
    return torch.stack((rms(x), rms(y), rms(z), rms(da), rms(dm), cosine), dim=-1).float().cpu().numpy().copy()


def _finite_scalar(value: Any) -> float | None:
    """Convert an optional measurement to JSON without serialising NaN or infinity."""
    if value is None:
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def _trunk(model: torch.nn.Module) -> list[torch.nn.Module]:
    core = model.model
    cfg = model.config
    # One pass through the stack is what the tower draws and what the hooks index by layer. A recursive trunk, U-Net
    # skips or an adaptive loop run blocks more than once or mix streams, so a per-layer picture would be wrong.
    # The model keeps the list of such features itself (split_blockers). resid_dropout is on that list only because
    # of RNG streams across devices; trace() runs in eval mode, where dropout does nothing, so it is not a reason here.
    blockers = [b for b in core.split_blockers() if not b.startswith("resid_dropout")]
    if getattr(cfg, "unet_skips", False) and "unet_skips" not in blockers:
        blockers.append("unet_skips")
    if blockers:
        raise PromptError(f"prompt mode supports one plain pass through the layers only; this model has: {', '.join(blockers)}", 422)
    blocks = [*core.prelude, *core.trunk, *core.coda]
    for i, block in enumerate(blocks):
        if getattr(block, "layer_type", None) != "gqa":
            raise PromptError(f"layer {i} is {getattr(block, 'layer_type', '?')!r}; prompt mode supports GQA layers only", 422)
        ffn = getattr(block.ffn, "ffn", None)
        if ffn is None or not hasattr(ffn, "gate_proj") and not hasattr(ffn, "gate_up_proj"):
            raise PromptError(f"layer {i} has no single SwiGLU MLP; prompt mode supports 1-expert SwiGLU only", 422)
    return blocks


def logit_lens(model: torch.nn.Module, resid: torch.Tensor) -> torch.Tensor:
    """Logits of a residual stream [..., hidden]: final RMSNorm, the (tied) LM head, then the config's soft-cap.

    Applied to the stream leaving the last layer this is the model's own output path, so it reproduces its logits.
    Returns float32.
    """
    core = model.model
    logits = model.lm_head(core.norm(resid)).float()
    cap = float(getattr(model.config, "logit_softcap", 0.0) or 0.0)
    if cap > 0.0:
        logits = cap * torch.tanh(logits / cap)
    return logits


def mask_self_check(allowed: np.ndarray, doc_ids: np.ndarray, positions: np.ndarray, ids: np.ndarray,
                    doc_start_id: int | None, use_doc: bool) -> bool:
    """Whether what the model applied is the rule the page describes. Three independent comparisons:

    * ``allowed`` (the mask tensor) equals causal AND same document for ``doc_ids`` (read back from that mask);
    * the document partition equals the one the token ids define: a new document at every ``doc_start_id`` when the
      intra-document path is on, one document otherwise. Without this a plain causal mask would pass the first
      comparison (it is "causal AND same document" for a single document);
    * the RoPE positions restart at 0 in each of those documents.
    """
    seq = int(ids.shape[0])
    idx = np.arange(seq)
    rule = (idx[:, None] >= idx[None, :]) & (doc_ids[:, None] == doc_ids[None, :])
    if allowed.shape != rule.shape or not bool((rule == allowed).all()):
        return False
    if use_doc and doc_start_id is not None:
        want_docs = np.cumsum(ids == int(doc_start_id))
        want_docs = want_docs - want_docs[0]
    else:
        want_docs = np.zeros(seq, dtype=np.int64)
    if not np.array_equal(doc_ids, want_docs):
        return False
    first = np.r_[True, np.diff(want_docs) != 0]
    want_pos = idx - np.maximum.accumulate(np.where(first, idx, 0))
    return bool(np.array_equal(np.asarray(positions).reshape(-1), want_pos))


@torch.no_grad()
def trace(model: torch.nn.Module, ids: torch.Tensor, *, top_k: int = TOP_K, keep_logits: bool = False) -> Trace:
    """Run ``ids`` ([T] long, on the model's device) through ``model`` once and record activations, attention and
    the logit lens. The model must be in eval mode; it is not modified (hooks are removed before returning).

    Allocations: float16 copies of [L, T, I] and [L, H, T, T]; one [T, V] float32 logits buffer per residual stream
    while the lens runs. Residual-flow hooks retain two [T, D] native-dtype copies for the active block and
    use temporary float64 reductions, then keep only six float32 scalars per layer and position. Output uncertainty
    keeps two float32 scalars per position. Not a hot path: one call per user request.
    """
    if ids.dim() != 1 or ids.numel() < 1:
        raise PromptError("ids must be a non-empty 1-D tensor")
    if model.training:
        raise PromptError("trace needs model.eval()", 500)
    blocks = _trunk(model)
    cfg = model.config
    n_layers, seq = len(blocks), int(ids.numel())
    n_heads, n_kv, head_dim = int(cfg.num_attention_heads), int(cfg.num_key_value_heads), int(cfg.head_dim)
    group = n_heads // n_kv
    use_doc = bool(getattr(cfg, "intra_doc_mask", False))

    acts: list[np.ndarray | None] = [None] * n_layers
    attn: list[np.ndarray | None] = [None] * n_layers
    entropy: list[np.ndarray | None] = [None] * n_layers
    resid: list[torch.Tensor | None] = [None] * (n_layers + 1)
    flow = np.full((n_layers, seq, len(RESIDUAL_FLOW_FIELDS)), np.nan, dtype=np.float32)
    # At most the currently executing block owns hidden-width copies. Trace retains scalar arrays only.
    pending_flow: dict[int, dict[str, torch.Tensor]] = {}
    seen: dict[str, Any] = {"allowed": None, "positions": None}
    handles: list[Any] = []
    patched: list[Any] = []

    def act_hook(layer: int) -> Callable[..., None]:
        def hook(_mod: torch.nn.Module, args: tuple[torch.Tensor, ...]) -> None:
            acts[layer] = args[0][0].float().numpy().astype(np.float16)
        return hook

    def flow_input_hook(layer: int) -> Callable[..., None]:
        def hook(_mod: torch.nn.Module, args: tuple[Any, ...]) -> None:
            pending_flow[layer] = {"input": args[0][0].detach().clone()}
        return hook

    def flow_attn_hook(layer: int) -> Callable[..., None]:
        def hook(_mod: torch.nn.Module, args: tuple[Any, ...]) -> None:
            if layer in pending_flow:
                pending_flow[layer]["post_attn"] = args[0][0].detach().clone()
        return hook

    def resid_hook(layer: int) -> Callable[..., None]:
        def hook(_mod: torch.nn.Module, args: tuple[Any, ...], out: Any) -> None:
            if layer == 0:
                resid[0] = args[0][0].detach().clone()
            resid[layer + 1] = (out[0] if isinstance(out, tuple) else out)[0].detach().clone()
            captured = pending_flow.pop(layer, {})
            if "input" in captured and "post_attn" in captured:
                flow[layer] = residual_scalars(captured["input"], captured["post_attn"], resid[layer + 1])
        return hook

    def rope_hook(_mod: torch.nn.Module, args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
        pos = args[0] if args else kwargs.get("position_ids")
        if pos is not None:
            seen["positions"] = pos.reshape(-1)[-seq:].detach().cpu().numpy().astype(np.int64)
        else:
            start = int(kwargs.get("past_len") or 0)
            seen["positions"] = np.arange(start, start + seq, dtype=np.int64)

    def wrap_sdpa(layer: int, mixer: torch.nn.Module) -> None:
        inner = mixer._sdpa

        def sdpa(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, attn_mask: torch.Tensor | None = None,
                 is_causal: bool = False) -> torch.Tensor:
            t_q, t_k = q.shape[2], k.shape[2]
            if attn_mask is not None:
                allowed = attn_mask.to(torch.bool).expand(1, 1, t_q, t_k)[0, 0]
            elif is_causal:
                allowed = torch.ones(t_q, t_k, dtype=torch.bool).tril()
            else:
                allowed = torch.ones(t_q, t_k, dtype=torch.bool)
            if seen["allowed"] is None:
                seen["allowed"] = allowed.clone()
            kk = k[0].float().repeat_interleave(group, dim=0) if group > 1 else k[0].float()
            scores = torch.matmul(q[0].float(), kk.transpose(-1, -2)) / math.sqrt(head_dim)
            w = torch.softmax(scores.masked_fill(~allowed, float("-inf")), dim=-1)
            ent = -(w * torch.log2(w.clamp_min(1e-30))).sum(dim=-1)
            attn[layer] = w.numpy().astype(np.float16)
            entropy[layer] = ent.numpy().astype(np.float32)
            return inner(q, k, v, attn_mask=attn_mask, is_causal=is_causal)

        mixer._sdpa = sdpa            # instance attribute shadows the bound method; removed in the finally below
        patched.append(mixer)

    t0 = time.perf_counter()
    try:
        for i, block in enumerate(blocks):
            handles.append(block.register_forward_pre_hook(flow_input_hook(i)))
            if isinstance(getattr(block, "ffn_norm", None), torch.nn.Module):
                # OrreryBlock calls this after the attention residual addition on the ordinary CPU path.
                handles.append(block.ffn_norm.register_forward_pre_hook(flow_attn_hook(i)))
            handles.append(block.ffn.ffn.down_proj.register_forward_pre_hook(act_hook(i)))
            handles.append(block.register_forward_hook(resid_hook(i)))
            wrap_sdpa(i, block.mixer)
        handles.append(model.model.rotary_emb.register_forward_pre_hook(rope_hook, with_kwargs=True))
        kwargs: dict[str, Any] = {"packed_doc_mask": True} if use_doc else {}
        out = model(input_ids=ids.unsqueeze(0), **kwargs)
    finally:
        pending_flow.clear()
        for h in handles:
            h.remove()
        for mixer in patched:
            del mixer._sdpa
    t1 = time.perf_counter()

    logits = out.logits[0].float()
    raw_cplm_gate = getattr(out, "cplm_copy_gate", None)
    cplm_gate = (
        raw_cplm_gate[0].detach().float().cpu().numpy().copy()
        if isinstance(raw_cplm_gate, torch.Tensor) and raw_cplm_gate.ndim == 2 and raw_cplm_gate.shape[1] == seq
        else None
    )
    final_ids = logits.argmax(dim=-1)                                      # [T]
    output_p = torch.softmax(logits, dim=-1)
    final_top_ids_np = final_ids.detach().cpu().numpy().astype(np.int32).copy()
    final_top_p_np = output_p.gather(1, final_ids.unsqueeze(1))[:, 0].detach().cpu().numpy().astype(np.float32).copy()
    output_entropy = -(output_p * torch.log2(output_p.clamp_min(1e-30))).sum(dim=-1).numpy().copy()
    output_top = torch.topk(output_p, min(2, output_p.shape[-1]), dim=-1).values
    margin = ((output_top[:, 0] - output_top[:, 1]).numpy().copy() if output_top.shape[-1] == 2
              else np.full(seq, np.nan, dtype=np.float32))
    del output_p, output_top
    lens_ids = np.zeros((n_layers + 1, seq, top_k), dtype=np.int32)
    lens_p = np.zeros((n_layers + 1, seq, top_k), dtype=np.float32)
    final_p = np.zeros((n_layers + 1, seq), dtype=np.float32)
    final_rank = np.zeros((n_layers + 1, seq), dtype=np.int32)
    for s, r in enumerate(resid):
        if r is None:
            raise PromptError(f"residual stream {s} was not captured", 500)
        p = torch.softmax(logit_lens(model, r), dim=-1)                    # [T, V] float32
        top = torch.topk(p, top_k, dim=-1)
        lens_ids[s] = top.indices.numpy()
        lens_p[s] = top.values.numpy()
        fp = p.gather(1, final_ids.unsqueeze(1))                           # [T, 1]
        final_p[s] = fp[:, 0].numpy()
        final_rank[s] = (p > fp).sum(dim=-1).numpy()
    t2 = time.perf_counter()

    if any(a is None for a in acts) or any(a is None for a in attn) or seen["allowed"] is None:
        raise PromptError("a layer was not captured (unexpected attention or MLP path)", 500)
    allowed_np = seen["allowed"].numpy()
    # Document index of each token, from the mask itself: a new document starts wherever the previous key is blocked.
    doc_ids = np.zeros(seq, dtype=np.int64)
    for i in range(1, seq):
        doc_ids[i] = doc_ids[i - 1] + (0 if allowed_np[i, i - 1] else 1)
    positions = seen["positions"] if seen["positions"] is not None else np.arange(seq, dtype=np.int64)
    ids_np = ids.detach().cpu().numpy().astype(np.int64)
    mask_ok = mask_self_check(allowed_np, doc_ids, positions, ids_np, getattr(cfg, "bos_token_id", None), use_doc)
    return Trace(
        ids=ids_np,
        acts=np.stack(acts), attn=np.stack(attn), entropy=np.stack(entropy),
        allowed=allowed_np, doc_ids=doc_ids, positions=positions,
        lens_ids=lens_ids, lens_p=lens_p, final_p=final_p, final_rank=final_rank,
        logits=logits.numpy().copy() if keep_logits else None,
        doc_mask_active=use_doc, mask_matches_doc_ids=mask_ok,
        seconds={"forward": t1 - t0, "lens": t2 - t1},
        residual_flow=flow, output_entropy_bits=output_entropy, top1_margin=margin,
        cplm_copy_gate=cplm_gate, final_top_ids=final_top_ids_np, final_top_p=final_top_p_np,
    )


# --------------------------------------------------------------------------------------------------------------
# Generation (pure: model + ids in, ids and per-step records out)
# --------------------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class GenSettings:
    """Validated generation settings of one request. ``temperature`` 0 is greedy; ``seed`` None lets the server draw one."""

    max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS
    temperature: float = 0.0
    top_p: float = 1.0
    seed: int | None = None

    @property
    def sampled(self) -> bool:
        return self.temperature > 0.0


def _number(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise PromptError(f"{name} must be a finite number")
    try:
        out = float(value)             # a JSON integer too large for a float raises here, not in a range check
    except OverflowError:
        raise PromptError(f"{name} must be a finite number") from None
    if not math.isfinite(out):
        raise PromptError(f"{name} must be a finite number")
    return out


def _p6(value: float | None) -> float | None:
    """A probability for JSON: 6 decimals, except that a positive value too small for that keeps two significant
    digits instead of becoming 0.0 (0.0 is reserved for "excluded", e.g. outside the top-p nucleus)."""
    if value is None:
        return None
    out = round(value, 6)
    return float(f"{value:.1e}") if out == 0.0 and value > 0.0 else out


def _integer(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise PromptError(f"{name} must be an integer")
    return value


def parse_generation(max_new_tokens: Any = None, temperature: Any = None, top_p: Any = None,
                     seed: Any = None) -> GenSettings:
    """Validate the optional generation fields of a run request. ``None`` means "not given" and takes the default;
    anything of the wrong type or out of range raises ``PromptError`` (HTTP 400). Nothing is clamped silently."""
    n = DEFAULT_MAX_NEW_TOKENS if max_new_tokens is None else _integer(max_new_tokens, "max_new_tokens")
    if not 0 <= n <= MAX_NEW_TOKENS:
        raise PromptError(f"max_new_tokens must be in 0..{MAX_NEW_TOKENS}")
    temp = 0.0 if temperature is None else _number(temperature, "temperature")
    if temp != 0.0 and not MIN_TEMPERATURE <= temp <= MAX_TEMPERATURE:
        raise PromptError(f"temperature must be 0 (greedy) or in {MIN_TEMPERATURE:g}..{MAX_TEMPERATURE:g}")
    p = 1.0 if top_p is None else _number(top_p, "top_p")
    if not 0.0 < p <= 1.0:
        raise PromptError("top_p must be greater than 0 and at most 1")
    sd = None if seed is None else _integer(seed, "seed")
    if sd is not None and not 0 <= sd <= MAX_SEED:
        raise PromptError(f"seed must be in 0..{MAX_SEED}")
    return GenSettings(max_new_tokens=n, temperature=temp, top_p=p, seed=sd)


@dataclass
class Generation:
    """The continuation of one prompt. Plain Python values, owned by the caller."""

    ids: list[int]                 # the generated token ids, in order (a stop token is included as the last one)
    steps: list[dict[str, Any]]    # one record per generated token, see generate()
    stop_reason: str | None        # one of STOP_REASONS, or None when nothing was asked for
    decode: str                    # "kv_cache" or "recompute"
    decode_reason: str | None      # why there was no KV cache (None when there was one)
    context_start: int             # index of the first token the model could see at the first step
    seed: int | None               # the seed of the sampling generator (None for greedy)
    seconds: float


def _sampling_dist(logits: torch.Tensor, temperature: float, top_p: float) -> torch.Tensor:
    """The distribution a sampled step draws from: softmax(logits / T), then nucleus truncation to the smallest set of
    most likely tokens whose mass reaches ``top_p`` (the top token always stays), renormalised. [V] float32."""
    p = torch.softmax(logits / temperature, dim=-1)
    if top_p < 1.0:
        sp, si = torch.sort(p, descending=True)
        keep = (torch.cumsum(sp, dim=0) - sp) < top_p
        keep[0] = True       # a top_p below float32's smallest positive value compares as 0 and would keep nothing
        p = torch.zeros_like(p).scatter_(0, si, torch.where(keep, sp, torch.zeros_like(sp)))
        p = p / p.sum()
    return p


def _cache_refusal(model: torch.nn.Module) -> str | None:
    """Why ``model.forward`` cannot be called with a KV cache, read from its signature; None when it can."""
    try:
        params = inspect.signature(model.forward).parameters
    except (TypeError, ValueError):
        return "the model's forward signature cannot be read"
    if any(q.kind is inspect.Parameter.VAR_KEYWORD for q in params.values()):
        return None
    missing = [name for name in ("use_cache", "past_key_values") if name not in params]
    return f"the model's forward has no {' / '.join(missing)}" if missing else None


@torch.no_grad()
def generate(model: torch.nn.Module, ids: torch.Tensor, *, max_new_tokens: int, temperature: float = 0.0,
             top_p: float = 1.0, seed: int | None = None, eos_id: int | None = None,
             file_sep_ids: tuple[int, ...] = (), top_k: int = TOP_K, kv_cache: bool | None = None,
             on_step: Callable[[int], None] | None = None) -> Generation:
    """Continue ``ids`` ([T] long, CPU) by at most ``max_new_tokens`` tokens. The model must be in eval mode; it is
    not modified. Stops after emitting ``eos_id`` ("eos") or one of ``file_sep_ids`` ("file_sep"), else at the cap
    ("max_new_tokens"). The caller applies the window and reports "window" itself.

    Each step record describes the token placed at absolute position ``i``, which was chosen from the model's output
    at position ``from_pos`` = ``i - 1``: ``id``, ``p`` (its probability in the model's own distribution, softmax of
    the logits at temperature 1, which is what the logit lens shows for ``from_pos``), ``rank`` there (0 = top-1),
    ``mode`` ("greedy" or "sampled"), ``p_sampling`` (its probability in the distribution actually drawn from, after
    temperature and top-p; None for greedy) and ``top``: the ``top_k`` most likely tokens of the model's distribution
    at that step, each with ``id``, ``p`` and ``p_sampling``.

    Regime: the same as ``trace``. With ``intra_doc_mask`` the next token depends only on the last document (attention
    never crosses a document start and RoPE positions restart there), so only ``ids[context_start:]`` is fed, on the
    plain causal path, which allows the KV cache. ``kv_cache``: None uses the cache when the model has one and
    otherwise recomputes the whole forward pass per step (much slower; ``decode_reason`` says why, and the page shows
    it); True requires the cache (422 without); False always recomputes. "Has none" means: the forward signature has
    no ``use_cache`` / ``past_key_values``, the model raises ``NotImplementedError`` for them, or it returns no cache.
    Any other exception of the cached forward is a bug and propagates.

    Cost per step: one forward of one token with the cache (prefill: one forward of the context); a full forward of
    the growing sequence without. Allocations: the cache, and a [V] float32 softmax (plus a sort when top_p < 1).
    """
    if ids.dim() != 1 or ids.numel() < 1:
        raise PromptError("ids must be a non-empty 1-D tensor")
    if model.training:
        raise PromptError("generate needs model.eval()", 500)
    _trunk(model)                                      # the same architectures as trace(), refused before any work
    cfg = model.config
    use_doc = bool(getattr(cfg, "intra_doc_mask", False))
    doc_start = getattr(cfg, "bos_token_id", None)
    seq: list[int] = [int(t) for t in ids.tolist()]
    start = 0
    if use_doc and doc_start is not None:
        for i in range(len(seq) - 1, -1, -1):
            if seq[i] == doc_start:
                start = i
                break
    sampled = temperature > 0.0
    if sampled and seed is None:
        seed = secrets.randbits(32)
    rng = torch.Generator(device="cpu").manual_seed(int(seed)) if sampled else None
    stops_file = {int(t) for t in file_sep_ids}
    t0 = time.perf_counter()

    def full_last() -> torch.Tensor:
        kwargs: dict[str, Any] = {"packed_doc_mask": True} if use_doc else {}
        return model(input_ids=torch.tensor([seq], dtype=torch.long), **kwargs).logits[0, -1]

    cache: Any = None
    decode = "recompute"
    decode_reason: str | None = "the caller asked for no cache" if kv_cache is False else None
    logits: torch.Tensor | None = None
    if max_new_tokens > 0 and kv_cache is not False:
        decode_reason = _cache_refusal(model)
        if decode_reason is None:
            try:
                out = model(input_ids=torch.tensor([seq[start:]], dtype=torch.long), use_cache=True, packed_doc_mask=False)
                # Reading out.past_key_values makes transformers log a one-time deprecation line ("use `cache`");
                # it is the name OrreryForCausalLM's output and forward use, so it stays.
                if out.past_key_values is None:
                    decode_reason = "the model returned no cache"
                else:
                    cache, logits, decode = out.past_key_values, out.logits[0, -1], "kv_cache"
            except NotImplementedError:
                decode_reason = "the model raised NotImplementedError for use_cache"
        if decode_reason is not None and kv_cache:
            raise PromptError(f"this model cannot generate with a KV cache: {decode_reason}", 422)
    new_ids: list[int] = []
    steps: list[dict[str, Any]] = []
    stop: str | None = None
    while len(new_ids) < max_new_tokens:
        if logits is None:
            logits = full_last()
        logits = logits.float()
        p_model = torch.softmax(logits, dim=-1)
        if not bool(torch.isfinite(p_model).all()):
            raise PromptError("the model produced non-finite logits while generating", 500)
        p_samp = _sampling_dist(logits, temperature, top_p) if sampled else None
        if p_samp is not None and not (bool(torch.isfinite(p_samp).all()) and float(p_samp.sum()) > 0.0):
            raise PromptError("the sampling distribution is not finite at this temperature", 500)
        nxt = int(torch.multinomial(p_samp, 1, generator=rng)) if p_samp is not None else int(p_model.argmax())
        top = torch.topk(p_model, min(top_k, p_model.numel()))
        pos = len(seq)
        steps.append({
            "i": pos, "from_pos": pos - 1, "id": nxt, "p": float(p_model[nxt]),
            "rank": int((p_model > p_model[nxt]).sum()), "mode": "sampled" if sampled else "greedy",
            "p_sampling": float(p_samp[nxt]) if p_samp is not None else None,
            "top": [{"id": int(t), "p": float(v), "p_sampling": float(p_samp[int(t)]) if p_samp is not None else None}
                    for t, v in zip(top.indices.tolist(), top.values.tolist())],
        })
        seq.append(nxt)
        new_ids.append(nxt)
        if on_step is not None:
            on_step(len(new_ids))
        if eos_id is not None and nxt == eos_id:
            stop = "eos"
            break
        if nxt in stops_file:
            stop = "file_sep"
            break
        if len(new_ids) >= max_new_tokens:
            break
        if cache is not None:
            # A generated document start that is not a stop id begins a new document: nothing before it is visible
            # any more, so the cache starts again from that token (the packed-row forward does the same).
            fresh = use_doc and doc_start is not None and nxt == doc_start
            out = model(input_ids=torch.tensor([[nxt]], dtype=torch.long), past_key_values=None if fresh else cache,
                        use_cache=True, packed_doc_mask=False)
            cache, logits = out.past_key_values, out.logits[0, -1]
        else:
            logits = None
    if stop is None and max_new_tokens > 0:
        stop = "max_new_tokens"
    return Generation(ids=new_ids, steps=steps, stop_reason=stop, decode=decode,
                      decode_reason=None if decode == "kv_cache" else decode_reason, context_start=start,
                      seed=int(seed) if sampled and seed is not None else None, seconds=time.perf_counter() - t0)


def first_top1(final_rank: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """For [S, T] ranks of the final answer per residual stream: the first stream where it is top-1, and the first
    stream from which it stays top-1 to the end. Both are stream indices (0 = entering layer 0, s = after layer s-1),
    or ``-1`` when the final answer never wins any trunk residual stream (e.g. a CPLM pointer-dominated prediction)."""
    is_top = final_rank == 0
    first = np.where(is_top.any(axis=0), is_top.argmax(axis=0), -1)
    # stays top-1 from s: every stream >= s is top-1
    tail = np.flip(np.cumprod(np.flip(is_top, axis=0), axis=0), axis=0).astype(bool)
    stable = np.where(tail.any(axis=0), tail.argmax(axis=0), -1)
    return first.astype(np.int32), stable.astype(np.int32)


# --------------------------------------------------------------------------------------------------------------
# Compare checkpoints (pure: request -> spec, text -> verdict, model + ids -> probe)
# --------------------------------------------------------------------------------------------------------------
def wildcard_search(pattern: str, text: str) -> tuple[int, int] | None:
    """Find ``pattern`` anywhere in ``text``. Returns ``(start, end)`` of a match (``text[start:end]``) or None.

    The whole pattern language: ``*`` matches any run of characters, including none and including line breaks;
    ``?`` matches exactly one character; every other character matches itself, case-sensitively. There are no
    escapes, no classes and no anchors, so ``( + [ \\ . ^ $`` are ordinary characters and a literal ``*`` or ``?``
    cannot be asked for (``?`` matches one, like any character). The match is not anchored: the pattern may match
    any stretch of the text, as if it were written ``*pattern*``. An empty pattern matches at (0, 0).

    Nothing is compiled: no ``re``, no ``regex``, no ``fnmatch``. It is a position-set simulation (which pattern
    positions can be reached after each character), held as the bits of one integer: one pass over the text for
    the end of the earliest-ending match and one pass back for the start of the shortest match that ends there.
    Cost: at most ``2 * len(text)`` steps, each a few operations on integers of ``len(pattern) + 1`` bits, so
    O(len(text) * len(pattern)) bit operations in the worst case and no backtracking for any input. Pure: no
    allocation beyond one small table per distinct pattern character.
    """
    stars = False
    pat: list[str] = []
    for ch in pattern:                      # "**" means what "*" means; without doubles one closure step is enough
        if ch == "*" and stars:
            continue
        stars = ch == "*"
        pat.append(ch)

    def first_end(seq: list[str], chars: str, anchored: bool) -> int | None:
        """Number of characters of ``chars`` read when ``seq`` first matches a stretch ending there; the stretch
        starts anywhere, or at 0 when ``anchored``."""
        m = len(seq)
        star = any_one = 0
        table: dict[str, int] = {}
        for k, ch in enumerate(seq):
            if ch == "*":
                star |= 1 << k
            elif ch == "?":
                any_one |= 1 << k
            else:
                table[ch] = table.get(ch, 0) | (1 << k)
        accept = 1 << m
        state = 1                           # bit k: seq[:k] has been matched by the characters read so far
        state |= (state & star) << 1        # a star may match nothing
        if state & accept:
            return 0
        for j, c in enumerate(chars):
            state = ((state & (table.get(c, 0) | any_one)) << 1) | (state & star)
            if not anchored:
                state |= 1                  # a match may start after any character
            state |= (state & star) << 1
            if state & accept:
                return j + 1
            if not state:
                return None                 # anchored, and no position is reachable any more
        return None

    end = first_end(pat, text, anchored=False)
    if end is None:
        return None
    back = first_end(pat[::-1], text[:end][::-1], anchored=True)
    return (end - back if back is not None else end), end


def check_wildcard(pattern: Any) -> str:
    """Validate the pattern of the "wildcard" rule: a non-empty string of at most ``COMPARE_MAX_WILDCARD_CHARS``
    characters. Every string is a valid pattern (see ``wildcard_search``); nothing is compiled or interpreted here."""
    if not isinstance(pattern, str) or not pattern:
        raise PromptError("pattern must be a non-empty string")
    if len(pattern) > COMPARE_MAX_WILDCARD_CHARS:
        raise PromptError(f"the pattern is {len(pattern)} characters; the limit is {COMPARE_MAX_WILDCARD_CHARS}")
    return pattern


@dataclass(frozen=True)
class CompareSpec:
    """One validated comparison: the pinned prompt and what counts as correct. Immutable, plain values only."""

    mode: str                              # "probe" | "generate"
    text: str | None = None                # the prompt (probe: the prefix), tokenised by each checkpoint's tokenizer
    prefix_ids: tuple[int, ...] | None = None   # probe only: the prefix as token ids instead of text
    target: str | None = None              # probe: the continuation as text (its first token is the target)
    target_id: int | None = None           # probe: the target token id
    rule: str | None = None                # generate: "exact" | "contains" | "wildcard"
    expected: str | None = None            # exact
    accept: tuple[str, ...] = ()           # contains
    pattern: str | None = None             # wildcard
    max_new_tokens: int | None = None      # generate
    source_text: str | None = None         # not used for scoring: the prompt text a prefix_ids probe came from
    source_pos: int | None = None          # not used for scoring: the position of the probed token in that run

    def key(self) -> str:
        """Identity of what is scored (the cache key together with the checkpoint): everything except the notes."""
        return json.dumps([self.mode, self.text, self.prefix_ids, self.target, self.target_id, self.rule,
                           self.expected, self.accept, self.pattern, self.max_new_tokens], ensure_ascii=False)

    def public(self) -> dict[str, Any]:
        out: dict[str, Any] = {"mode": self.mode}
        for name in ("text", "target", "target_id", "rule", "expected", "pattern", "max_new_tokens",
                     "source_text", "source_pos"):
            if getattr(self, name) is not None:
                out[name] = getattr(self, name)
        if self.prefix_ids is not None:
            out["prefix_ids"] = list(self.prefix_ids)
        if self.rule == "contains":
            out["accept"] = list(self.accept)
        if self.mode == "generate":
            out["decoding"] = "greedy"
        return out

    def rule_text(self) -> str:
        """The scoring rule in one sentence, shown with every result."""
        if self.mode == "probe":
            return ("next-token probe (teacher-forced): pass when no token is more likely than the target right "
                    "after the prefix, in the model's final output")
        head = f"generated answer (greedy, at most {self.max_new_tokens} tokens, compared as text, never executed): pass when it "
        if self.rule == "exact":
            return head + "equals the expected text after trimming whitespace at both ends"
        if self.rule == "contains":
            n = len(self.accept)
            return head + (f"contains any of the {n} accepted strings" if n > 1 else "contains the accepted string") + " (case-sensitive)"
        return head + "contains a match of the wildcard pattern anywhere in it (* any run of characters, ? one character, everything else literal, case-sensitive)"


_COMPARE_FIELDS = {
    "probe": ("text", "prefix_ids", "target", "target_id"),
    "generate": ("text", "rule", "expected", "accept", "pattern", "max_new_tokens"),
}
_COMPARE_ALL_FIELDS = ("text", "prefix_ids", "target", "target_id", "rule", "expected", "accept", "pattern",
                       "max_new_tokens", "temperature", "top_p", "seed")


def _answer(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise PromptError(f"{name} must be a non-empty string")
    if len(value) > COMPARE_MAX_ANSWER_CHARS:
        raise PromptError(f"{name} is {len(value)} characters; the limit is {COMPARE_MAX_ANSWER_CHARS}")
    return value


def _prompt_text(value: Any, name: str = "text") -> str:
    if not isinstance(value, str):
        raise PromptError(f"{name} must be a string")
    if not value:
        raise PromptError("the prompt is empty" if name == "text" else f"{name} is empty")
    if len(value) > MAX_PROMPT_CHARS:
        raise PromptError(f"{name} is {len(value)} characters; the limit is {MAX_PROMPT_CHARS}", 413)
    return value


def parse_compare(req: Any) -> CompareSpec:
    """Validate the body of ``POST /api/prompt/compare`` (without its ``checkpoints`` list, which needs the disk).
    Pure and lock-free: every malformed request is refused here (HTTP 400; 413 for an oversized prompt). Nothing is
    compiled or run for it. Nothing is clamped silently, and a field that does not apply to the
    chosen mode is an error (sampling settings included: comparisons are greedy)."""
    if not isinstance(req, dict):
        raise PromptError("body must be a JSON object")
    mode = req.get("mode")
    if not isinstance(mode, str) or mode not in COMPARE_MODES:
        raise PromptError(f"mode must be one of {', '.join(COMPARE_MODES)}")
    allowed = _COMPARE_FIELDS[mode]
    for name in _COMPARE_ALL_FIELDS:
        if name not in allowed and req.get(name) is not None:
            why = " (comparisons are greedy)" if name in ("temperature", "top_p", "seed") else ""
            raise PromptError(f"{name} does not apply to mode {mode!r}{why}")
    source_text = None if req.get("source_text") is None else _prompt_text(req.get("source_text"), "source_text")
    source_pos = None if req.get("source_pos") is None else _integer(req.get("source_pos"), "source_pos")
    if source_pos is not None and not 0 <= source_pos <= MAX_PROMPT_TOKENS:
        raise PromptError(f"source_pos must be in 0..{MAX_PROMPT_TOKENS}")
    if mode == "probe":
        has_text, has_ids = req.get("text") is not None, req.get("prefix_ids") is not None
        if has_text == has_ids:
            raise PromptError("a probe needs exactly one of text (the prefix) and prefix_ids")
        text, prefix = None, None
        if has_text:
            text = _prompt_text(req.get("text"))
        else:
            raw = req.get("prefix_ids")
            if not isinstance(raw, list) or not 1 <= len(raw) <= MAX_PROMPT_TOKENS:
                raise PromptError(f"prefix_ids must be a list of 1..{MAX_PROMPT_TOKENS} token ids")
            prefix = tuple(_integer(t, "prefix_ids[]") for t in raw)
            if any(not 0 <= t <= MAX_TOKEN_ID for t in prefix):
                raise PromptError("prefix_ids must be non-negative token ids")
        has_target, has_tid = req.get("target") is not None, req.get("target_id") is not None
        if has_target == has_tid:
            raise PromptError("a probe needs exactly one of target (text) and target_id")
        target = _answer(req.get("target"), "target") if has_target else None
        target_id = _integer(req.get("target_id"), "target_id") if has_tid else None
        if target_id is not None and not 0 <= target_id <= MAX_TOKEN_ID:
            raise PromptError("target_id must be a non-negative token id")
        return CompareSpec(mode="probe", text=text, prefix_ids=prefix, target=target, target_id=target_id,
                           source_text=source_text, source_pos=source_pos)
    text = _prompt_text(req.get("text"))
    rule = req.get("rule")
    if rule == "regex":
        raise PromptError("rule 'regex' is not supported: this server does not compile regular expressions from a "
                          "request (compiling one can take unbounded time and memory). Use 'wildcard' "
                          "(* any run of characters, ? one character), 'contains' or 'exact'")
    if not isinstance(rule, str) or rule not in COMPARE_RULES:
        raise PromptError(f"rule must be one of {', '.join(COMPARE_RULES)}")
    for name, owner in (("expected", "exact"), ("accept", "contains"), ("pattern", "wildcard")):
        if owner != rule and req.get(name) is not None:
            raise PromptError(f"{name} does not apply to rule {rule!r}")
    n = COMPARE_DEFAULT_NEW_TOKENS if req.get("max_new_tokens") is None else _integer(req.get("max_new_tokens"), "max_new_tokens")
    if not 1 <= n <= COMPARE_MAX_NEW_TOKENS:
        raise PromptError(f"max_new_tokens must be in 1..{COMPARE_MAX_NEW_TOKENS} for a comparison")
    expected: str | None = None
    accept: tuple[str, ...] = ()
    pattern: str | None = None
    if rule == "exact":
        expected = _answer(req.get("expected"), "expected")
    elif rule == "contains":
        raw = req.get("accept")
        if not isinstance(raw, list) or not 1 <= len(raw) <= COMPARE_MAX_ACCEPT:
            raise PromptError(f"accept must be a list of 1..{COMPARE_MAX_ACCEPT} strings")
        accept = tuple(_answer(a, "accept[]") for a in raw)
    else:
        pattern = check_wildcard(req.get("pattern"))
    return CompareSpec(mode="generate", text=text, rule=rule, expected=expected, accept=accept, pattern=pattern,
                       max_new_tokens=n, source_text=source_text, source_pos=source_pos)


def score_text(spec: CompareSpec, text: str) -> tuple[bool, str | None]:
    """Whether a generated answer passes the spec's rule, and what matched (the accepted string or the stretch the
    wildcard pattern matched, cut to ``COMPARE_MAX_ANSWER_CHARS``; None for the exact rule and for a fail). The
    answer is compared as text and nothing else is done with it. An answer longer than
    ``COMPARE_MAX_SCORED_CHARS`` is not searched for a wildcard pattern: ``PromptError`` (422), no verdict."""
    if spec.rule == "exact":
        return text.strip() == (spec.expected or "").strip(), None
    if spec.rule == "contains":
        hit = next((a for a in spec.accept if a in text), None)
        return hit is not None, hit
    if spec.rule == "wildcard":
        if len(text) > COMPARE_MAX_SCORED_CHARS:
            raise PromptError(f"the answer is {len(text)} characters; the wildcard rule scores at most "
                              f"{COMPARE_MAX_SCORED_CHARS}: no verdict", 422)
        span = wildcard_search(spec.pattern or "", text)
        return span is not None, (text[span[0]:span[1]][:COMPARE_MAX_ANSWER_CHARS] if span is not None else None)
    raise PromptError(f"unknown rule {spec.rule!r}", 500)


@torch.no_grad()
def probe(model: torch.nn.Module, ids: torch.Tensor, target_id: int, *, top_k: int = TOP_K) -> dict[str, Any]:
    """Teacher-forced next-token probe: feed the prefix ``ids`` ([T] long, CPU) once and report how the model rates
    ``target_id`` as the token after it. The model must be in eval mode; it is not modified (hooks are removed).

    ``rank`` (0 = no token is more likely; ties share a rank) and ``p`` are read from the model's own output at
    the last position, ``ties`` is the number of other tokens with exactly the target's probability, ``competitor``
    is the most likely token other than the target, ``top`` the ``top_k`` most likely tokens. ``streams`` is the logit lens of the last position for every residual stream (0 = entering
    layer 0, s = after layer s-1), each with the target's rank and probability and that stream's top token.
    ``first_lead_stream`` is the first stream where the target ranks first, ``stable_lead_stream`` the first one
    from which it stays first to the end (None when it does not lead at the end, or never). ``passed`` is
    ``rank == 0``. A stream whose lens is not finite (NaN or inf) has ``finite: False`` and no rank, probability or
    top token: it never counts as leading (a NaN compares false with everything and would otherwise read as rank
    0), and its index is listed in ``nonfinite_streams``. Same regime as ``trace`` (``packed_doc_mask=True`` with ``intra_doc_mask``).

    Cost: one forward pass plus one [V] softmax per stream; only the last position's residuals are kept.
    """
    if ids.dim() != 1 or ids.numel() < 1:
        raise PromptError("ids must be a non-empty 1-D tensor")
    if model.training:
        raise PromptError("probe needs model.eval()", 500)
    blocks = _trunk(model)
    cfg = model.config
    vocab = int(cfg.vocab_size)
    target_id = int(target_id)
    if not 0 <= target_id < vocab:
        raise PromptError(f"target token id {target_id} is outside this checkpoint's vocabulary (0..{vocab - 1})", 422)
    resid: list[torch.Tensor | None] = [None] * (len(blocks) + 1)
    handles: list[Any] = []

    def resid_hook(layer: int) -> Callable[..., None]:
        def hook(_mod: torch.nn.Module, args: tuple[Any, ...], out: Any) -> None:
            if layer == 0:
                resid[0] = args[0][0, -1].detach().clone()
            resid[layer + 1] = (out[0] if isinstance(out, tuple) else out)[0, -1].detach().clone()
        return hook

    t0 = time.perf_counter()
    try:
        for i, block in enumerate(blocks):
            handles.append(block.register_forward_hook(resid_hook(i)))
        kwargs: dict[str, Any] = {"packed_doc_mask": True} if bool(getattr(cfg, "intra_doc_mask", False)) else {}
        out = model(input_ids=ids.unsqueeze(0), **kwargs)
    finally:
        for h in handles:
            h.remove()
    t1 = time.perf_counter()

    def read(p: torch.Tensor) -> tuple[int, float, int, float, int]:
        """Rank and probability of the target in p ([V] float32, finite), the most likely other token, and the
        number of other tokens exactly as likely as the target."""
        pt = p[target_id]
        others = p.clone()
        others[target_id] = -1.0
        comp = int(others.argmax())
        return int((p > pt).sum()), float(pt), comp, float(p[comp]), int((p == pt).sum()) - 1

    p_final = torch.softmax(out.logits[0, -1].float(), dim=-1)
    if not bool(torch.isfinite(p_final).all()):
        raise PromptError("the model produced non-finite logits", 500)
    rank, p_t, comp, comp_p, ties = read(p_final)
    top = torch.topk(p_final, min(top_k, vocab))
    streams: list[dict[str, Any]] = []
    for s, r in enumerate(resid):
        if r is None:
            raise PromptError(f"residual stream {s} was not captured", 500)
        p = torch.softmax(logit_lens(model, r.unsqueeze(0))[0].float(), dim=-1)
        if not bool(torch.isfinite(p).all()):
            streams.append({"stream": s, "after_layer": s - 1, "finite": False, "rank": None, "p": None, "ties": None,
                            "top_id": None, "top_p": None, "competitor_id": None, "competitor_p": None})
            continue
        rk, pt, c, cp, tie = read(p)
        streams.append({"stream": s, "after_layer": s - 1, "finite": True, "rank": rk, "p": pt, "ties": tie,
                        "top_id": int(p.argmax()), "top_p": float(p.max()), "competitor_id": c, "competitor_p": cp})
    leads = [st["finite"] and st["rank"] == 0 for st in streams]
    first_lead = next((i for i, lead in enumerate(leads) if lead), None)
    stable: int | None = None
    for i in range(len(leads) - 1, -1, -1):
        if not leads[i]:
            break
        stable = i
    return {
        "target_id": target_id, "rank": rank, "p": p_t, "ties": ties, "passed": rank == 0,
        "competitor": {"id": comp, "p": comp_p},
        "top": [{"id": int(t), "p": float(v)} for t, v in zip(top.indices.tolist(), top.values.tolist())],
        "streams": streams, "first_lead_stream": first_lead, "stable_lead_stream": stable,
        "nonfinite_streams": [st["stream"] for st in streams if not st["finite"]],
        # the last stream is the model's own output path; a different rank there means the two rounded differently
        # (None when that stream's lens is not finite: nothing to compare)
        "lens_matches_output": streams[-1]["rank"] == rank if streams[-1]["finite"] else None,
        "seconds": {"forward": t1 - t0, "lens": time.perf_counter() - t1},
    }


def compare_order(checkpoints: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Checkpoints in training order: by ``global_tokens`` ascending; those without a token count last, by name."""
    return sorted(checkpoints, key=lambda c: (c.get("global_tokens") is None, c.get("global_tokens") or 0, c["name"]))


class _CompareCancelled(Exception):
    """Raised inside the worker when a cancel arrives during a generation."""


# --------------------------------------------------------------------------------------------------------------
# Checkpoints
# --------------------------------------------------------------------------------------------------------------
def _checkpoint_identity(ck: dict[str, Any]) -> tuple[Any, ...]:
    """Unified file-identity key across discovery, in-memory model reuse and comparison caching."""
    return (
        ck["name"],
        ck["weights_bytes"],
        ck.get("weights_mtime_ns", ck.get("weights_mtime_utc")),
        ck.get("config_bytes"),
        ck.get("config_mtime_ns"),
        ck.get("tokenizer_bytes"),
        ck.get("tokenizer_mtime_ns"),
        ck.get("weights_sha256"),
    )


def discover_checkpoints(exports_dir: Path | None) -> list[dict[str, Any]]:
    """HF exports under ``exports_dir`` (``<name>/hf/{config.json,model.safetensors,tokenizer.json}``), newest
    first. Identity fields come from the export's ``stage_receipt.json`` when it has one; nothing is re-hashed."""
    out: list[dict[str, Any]] = []
    if exports_dir is None or not exports_dir.is_dir():
        return out
    for d in exports_dir.iterdir():
        hf = d / "hf"
        weights = hf / "model.safetensors"
        cfg_file = hf / "config.json"
        tok_file = hf / "tokenizer.json"
        if not (weights.is_file() and cfg_file.is_file() and tok_file.is_file()):
            continue
        receipt: dict[str, Any] = {}
        try:
            receipt = json.loads((d / "stage_receipt.json").read_text(encoding="utf-8"))
        except Exception:
            receipt = {}
        st = weights.stat()
        cfg_st = cfg_file.stat()
        tok_st = tok_file.stat()
        tokens = receipt.get("global_tokens")
        last_eval = receipt.get("last_eval") if isinstance(receipt.get("last_eval"), dict) else {}
        out.append({
            "name": d.name,
            "snapshot_id": "export_" + d.name.replace(".", "_"),
            "global_tokens": tokens if isinstance(tokens, (int, float)) else None,
            "step": receipt.get("step"),
            "val_loss": last_eval.get("val_loss"),
            "weights_bytes": st.st_size,
            "weights_mtime_ns": int(st.st_mtime_ns),
            "weights_mtime_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(st.st_mtime)),
            "config_bytes": int(cfg_st.st_size),
            "config_mtime_ns": int(cfg_st.st_mtime_ns),
            "tokenizer_bytes": int(tok_st.st_size),
            "tokenizer_mtime_ns": int(tok_st.st_mtime_ns),
            "weights_sha256": receipt.get("safetensors_sha256"),
            "sha256_source": "stage_receipt.json (not re-hashed)" if receipt.get("safetensors_sha256") else None,
            "_sort": (float(tokens) if isinstance(tokens, (int, float)) else -1.0, st.st_mtime_ns),
        })
    out.sort(key=lambda c: c["_sort"], reverse=True)
    for c in out:
        del c["_sort"]
    return out


def _import_model_class() -> Any:
    """``OrreryForCausalLM`` from the repository's own ``orrery`` package (never the export's remote code)."""
    try:
        from orrery.modeling_orrery import OrreryForCausalLM
        return OrreryForCausalLM
    except ImportError:
        pass
    roots = [os.environ.get("ORRERY_REPO_ROOT"), *Path(__file__).resolve().parents]
    for root in roots:
        if root and (Path(root) / "orrery" / "modeling_orrery.py").is_file():
            if str(root) not in sys.path:
                sys.path.insert(0, str(root))
            from orrery.modeling_orrery import OrreryForCausalLM
            return OrreryForCausalLM
    raise PromptError(
        "the 'orrery' package is not importable: run the server from the repository or set ORRERY_REPO_ROOT", 503
    )


def _visible(text: str) -> str:
    return text.replace("\r", "␍").replace("\n", "⏎").replace("\t", "⇥").replace(" ", "·")


# --------------------------------------------------------------------------------------------------------------
# Engine (owns the loaded model and the last run)
# --------------------------------------------------------------------------------------------------------------
class PromptEngine:
    def __init__(
        self,
        exports_dir: Path | None,
        *,
        free_ram_gb: Callable[[], float] | None = None,
        idle_unload_s: float = IDLE_UNLOAD_S,
        precision: str | None = None,
    ):
        self.exports_dir = Path(exports_dir).resolve() if exports_dir is not None else None
        self._free_ram_gb = free_ram_gb
        self.idle_unload_s = float(idle_unload_s)
        prec = (precision or os.environ.get("ORRERY_PROMPT_PRECISION") or DEFAULT_PRECISION).lower()
        if prec not in PRECISIONS:
            raise ValueError(f"precision must be one of {PRECISIONS}, got {prec!r}")
        self.precision = prec
        self._run_lock = threading.Lock()      # held for the whole of load + forward: one run at a time
        self._state = threading.Lock()         # guards the fields below
        self._model: Any = None
        self._tok: Any = None
        self._loaded: dict[str, Any] | None = None
        self._last_used = 0.0
        self._run: dict[str, Any] | None = None
        self._busy_since: float | None = None
        self._progress: dict[str, Any] | None = None   # what the run in progress is doing (None when idle)
        self._reaper: threading.Thread | None = None
        # Compare checkpoints. The job dict is JSON-ready and guarded by _state; the worker thread is its only
        # writer once it runs. The cache maps (checkpoint file identity, precision, spec key) to a finished result.
        self._compare: dict[str, Any] | None = None
        self._compare_cancel = threading.Event()
        self._compare_cache: collections.OrderedDict[tuple[Any, ...], dict[str, Any]] = collections.OrderedDict()

    # ---- status -------------------------------------------------------------------------------------------
    def status(self) -> dict[str, Any]:
        with self._state:
            busy = self._busy_since
            return {
                "schema": SCHEMA,
                "available": True,
                "checkpoints": discover_checkpoints(self.exports_dir),
                "limits": {
                    "max_prompt_tokens": MAX_PROMPT_TOKENS, "max_prompt_chars": MAX_PROMPT_CHARS,
                    "max_new_tokens": MAX_NEW_TOKENS, "default_max_new_tokens": DEFAULT_MAX_NEW_TOKENS,
                    "max_temperature": MAX_TEMPERATURE, "min_temperature": MIN_TEMPERATURE,
                    "threads": min(MAX_THREADS, torch.get_num_threads()), "device": "cpu",
                    "precision": self.precision, "idle_unload_s": self.idle_unload_s, "concurrent_runs": 1,
                    "compare": {
                        "modes": list(COMPARE_MODES), "rules": list(COMPARE_RULES),
                        "default_max_new_tokens": COMPARE_DEFAULT_NEW_TOKENS, "max_new_tokens": COMPARE_MAX_NEW_TOKENS,
                        "max_checkpoints": COMPARE_MAX_CHECKPOINTS, "max_accept": COMPARE_MAX_ACCEPT,
                        "max_answer_chars": COMPARE_MAX_ANSWER_CHARS, "max_wildcard_chars": COMPARE_MAX_WILDCARD_CHARS,
                        "regex": False,     # no rule compiles a regular expression from a request
                        "code_execution": False,
                    },
                },
                "loaded": dict(self._loaded) if self._loaded else None,
                "busy": busy is not None,
                "busy_seconds": round(time.time() - busy, 1) if busy is not None else None,
                "progress": dict(self._progress) if busy is not None and self._progress else None,
                "run_id": self._run["meta"]["run_id"] if self._run else None,
                "compare": {"job_id": self._compare["job_id"], "state": self._compare["state"]} if self._compare else None,
            }

    # ---- model lifetime -------------------------------------------------------------------------------------
    def _unload_locked(self) -> None:
        self._model = None
        self._tok = None
        self._loaded = None
        gc.collect()

    def unload(self) -> bool:
        """Drop the model if no run is in progress. Returns whether anything was unloaded."""
        if not self._run_lock.acquire(blocking=False):
            return False
        try:
            with self._state:
                had = self._model is not None
                self._unload_locked()
            return had
        finally:
            self._run_lock.release()

    def _reap(self) -> None:
        while True:
            time.sleep(min(15.0, max(0.05, self.idle_unload_s / 4)))
            with self._state:
                idle = self._model is not None and (time.time() - self._last_used) >= self.idle_unload_s
                if self._model is None:
                    self._reaper = None
                    return
            if idle:
                self.unload()

    def _ensure_loaded(self, name: str) -> float:
        """Load checkpoint ``name`` unless the exact on-disk checkpoint identity is already in memory.
        Returns the load time in seconds (0 if cached). Caller holds ``_run_lock``."""
        ck = next((c for c in discover_checkpoints(self.exports_dir) if c["name"] == name), None)
        if ck is None:
            raise PromptError(f"unknown checkpoint {name!r}", 404)
        if self._loaded is not None and _checkpoint_identity(self._loaded) == _checkpoint_identity(ck):
            return 0.0
        with self._state:
            self._unload_locked()                    # one model at a time: drop the old one before reading the new
        exp_root = os.path.normpath(str(self.exports_dir.resolve()))  # type: ignore[union-attr]
        exp_prefix = exp_root if exp_root.endswith(os.sep) else (exp_root + os.sep)
        hf_str = os.path.normpath(os.path.join(exp_root, str(ck["name"]), "hf"))
        if not hf_str.startswith(exp_prefix):
            raise PromptError(f"unknown checkpoint {name!r}", 404)
        hf = Path(hf_str)
        # bf16 weights on disk: fp32 doubles them in memory; the load itself peaks above the resting size
        need_gb = ck["weights_bytes"] / 1024 ** 3 * (2.6 if self.precision == "fp32" else 1.6) + MIN_FREE_RAM_GB
        if self._free_ram_gb is not None:
            free = float(self._free_ram_gb())
            if free < need_gb:
                raise PromptError(f"not enough free RAM to load {name}: {free:.1f} GB free, {need_gb:.1f} GB needed", 503)
        t0 = time.perf_counter()               # includes the first import of the model code
        cls = _import_model_class()
        from tokenizers import Tokenizer

        try:
            from transformers.utils import logging as hf_logging
            hf_logging.disable_progress_bar()
        except Exception:
            pass
        torch.set_num_threads(min(MAX_THREADS, max(1, os.cpu_count() or 1)))
        dtype = torch.float32 if self.precision == "fp32" else torch.bfloat16
        model = cls.from_pretrained(str(hf), torch_dtype=dtype, local_files_only=True)
        model.eval()
        tok = Tokenizer.from_file(str(hf / "tokenizer.json"))
        tok.no_padding()
        tok.no_truncation()
        dt = time.perf_counter() - t0
        cfg = model.config
        # The model splits documents at config.bos_token_id; the page and the docs call that token <|file_sep|>.
        # They are the same id in the exports this was written for. Say so loudly when a checkpoint differs.
        file_sep = tok.token_to_id(FILE_SEP_TOKEN)
        doc_start = getattr(cfg, "bos_token_id", None)
        sep_ok = file_sep is not None and doc_start is not None and int(file_sep) == int(doc_start)
        if bool(getattr(cfg, "intra_doc_mask", False)) and not sep_ok:
            print(f"[prompt mode] WARNING: checkpoint {name}: config.bos_token_id = {doc_start} but the tokenizer's "
                  f"{FILE_SEP_TOKEN} is {file_sep}. Documents are split at id {doc_start} (the model's rule); "
                  f"a {FILE_SEP_TOKEN} typed in a prompt will not start a new document.", file=sys.stderr, flush=True)
        with self._state:
            self._model, self._tok = model, tok
            self._loaded = {
                **ck, "precision": self.precision, "load_seconds": round(dt, 2),
                "arch": {
                    "layers": len(_trunk(model)), "q_heads": int(cfg.num_attention_heads),
                    "kv_heads": int(cfg.num_key_value_heads), "head_dim": int(cfg.head_dim),
                    "hidden": int(cfg.hidden_size), "intermediate": int(cfg.intermediate_size),
                    "vocab": int(cfg.vocab_size), "intra_doc_mask": bool(getattr(cfg, "intra_doc_mask", False)),
                    "doc_start_id": getattr(cfg, "bos_token_id", None),
                    "file_sep_id": file_sep, "doc_start_is_file_sep": sep_ok,
                    "value_residual": bool(getattr(cfg, "attn_value_residual", False)),
                    "tied_embeddings": model.lm_head.weight is model.model.embed_tokens.weight,
                },
            }
            self._last_used = time.time()
            if self._reaper is None and self.idle_unload_s > 0:
                self._reaper = threading.Thread(target=self._reap, name="prompt-idle-unload", daemon=True)
                self._reaper.start()
        return dt

    # ---- run ------------------------------------------------------------------------------------------------
    def _set_progress(self, phase: str, generated: int = 0, of: int = 0) -> None:
        with self._state:
            self._progress = {"phase": phase, "generated": int(generated), "max_new_tokens": int(of)}

    def run(self, checkpoint: str, text: str, *, max_new_tokens: Any = None, temperature: Any = None,
            top_p: Any = None, seed: Any = None) -> dict[str, Any]:
        """Run ``text`` through ``checkpoint``: generate up to ``max_new_tokens`` output tokens (default
        ``DEFAULT_MAX_NEW_TOKENS``; 0 generates nothing), then trace prompt + output in one forward pass. Returns the
        run's metadata (JSON-ready). One run at a time: raises ``Busy`` while another holds the lock. The idle reaper
        cannot unload the model during a run, however long it generates: ``unload`` needs the same lock."""
        if not isinstance(checkpoint, str) or not isinstance(text, str):
            raise PromptError("body must be {\"checkpoint\": str, \"text\": str}")
        gen_cfg = parse_generation(max_new_tokens, temperature, top_p, seed)
        if not text:
            raise PromptError("the prompt is empty")
        if len(text) > MAX_PROMPT_CHARS:
            raise PromptError(f"the prompt is {len(text)} characters; the limit is {MAX_PROMPT_CHARS}", 413)
        if not self._run_lock.acquire(blocking=False):
            raise Busy()
        try:
            with self._state:
                self._busy_since = time.time()
                self._progress = {"phase": "load", "generated": 0, "max_new_tokens": gen_cfg.max_new_tokens}
            t_start = time.perf_counter()
            load_s = self._ensure_loaded(checkpoint)
            model, tok = self._model, self._tok
            t_tok = time.perf_counter()
            enc = tok.encode(text, add_special_tokens=False)
            ids_full, offsets = list(enc.ids), list(enc.offsets)
            if not ids_full:
                raise PromptError("the prompt tokenised to nothing")
            n_full = len(ids_full)
            ids_list, offsets = ids_full[:MAX_PROMPT_TOKENS], offsets[:MAX_PROMPT_TOKENS]
            tok_s = time.perf_counter() - t_tok
            prompt_len = len(ids_list)
            doc_start = getattr(model.config, "bos_token_id", None)
            use_doc = bool(getattr(model.config, "intra_doc_mask", False))
            eos_id = getattr(model.config, "eos_token_id", None)
            file_sep = tok.token_to_id(FILE_SEP_TOKEN)
            file_sep_ids = tuple(sorted({int(t) for t in (file_sep, doc_start if use_doc else None) if t is not None}))
            # Prompt + output stays within the window the trace is sized for.
            budget = min(gen_cfg.max_new_tokens, MAX_PROMPT_TOKENS - prompt_len)
            gen: Generation | None = None
            if budget > 0:
                self._set_progress("generate", 0, budget)
                gen = generate(
                    model, torch.tensor(ids_list, dtype=torch.long), max_new_tokens=budget,
                    temperature=gen_cfg.temperature, top_p=gen_cfg.top_p, seed=gen_cfg.seed, eos_id=eos_id,
                    file_sep_ids=file_sep_ids, on_step=lambda n: self._set_progress("generate", n, budget),
                )
            out_ids = gen.ids if gen is not None else []
            if gen is None:
                stop_reason = "window" if gen_cfg.max_new_tokens > 0 else None
            elif gen.stop_reason == "max_new_tokens" and budget < gen_cfg.max_new_tokens:
                stop_reason = "window"
            else:
                stop_reason = gen.stop_reason
            self._set_progress("trace", len(out_ids), max(budget, 0))
            t_trace = time.perf_counter()
            tr = trace(model, torch.tensor(ids_list + out_ids, dtype=torch.long))
            trace_s = time.perf_counter() - t_trace
            t_post = time.perf_counter()

            seq = prompt_len + len(out_ids)
            vocab_cache: dict[int, str] = {}

            def tok_text(tid: int) -> str:
                if tid not in vocab_cache:
                    vocab_cache[tid] = _visible(tok.decode([tid], skip_special_tokens=False) or (tok.id_to_token(tid) or ""))
                return vocab_cache[tid]

            tokens = []
            for i, tid in enumerate(ids_list):
                a, b = offsets[i]
                piece = text[a:b] if b > a else (tok.id_to_token(tid) or "")
                tokens.append({
                    "i": i, "id": int(tid), "text": piece, "shown": _visible(piece),
                    "doc": int(tr.doc_ids[i]), "pos": int(tr.positions[i]),
                    "doc_start": doc_start is not None and tid == doc_start,
                })
            # Output tokens: the same fields, plus "gen", the step that chose the token (position i from the model's
            # output at position i - 1). Probabilities are the generation step's own, not re-read from the trace.
            max_dp, top1_same = 0.0, True
            for k, step in enumerate(gen.steps if gen is not None else []):
                i, tid = prompt_len + k, int(step["id"])
                piece = tok.decode([tid], skip_special_tokens=False) or (tok.id_to_token(tid) or "")
                lens_ids, lens_p = tr.lens_ids[-1, i - 1], tr.lens_p[-1, i - 1]
                top1_same = top1_same and int(lens_ids[0]) == int(step["top"][0]["id"])
                for alt in step["top"]:
                    hit = np.nonzero(lens_ids == alt["id"])[0]
                    if hit.size:
                        max_dp = max(max_dp, abs(float(lens_p[hit[0]]) - alt["p"]))
                tokens.append({
                    "i": i, "id": tid, "text": piece, "shown": _visible(piece),
                    "doc": int(tr.doc_ids[i]), "pos": int(tr.positions[i]),
                    "doc_start": doc_start is not None and tid == doc_start,
                    "output": True,
                    "gen": {
                        "from_pos": int(step["from_pos"]), "p": _p6(step["p"]), "rank": int(step["rank"]),
                        "mode": step["mode"],
                        "p_sampling": _p6(step["p_sampling"]),
                        "top": [{"id": int(a["id"]), "text": tok_text(int(a["id"])), "p": _p6(a["p"]),
                                 "p_sampling": _p6(a["p_sampling"]),
                                 "chosen": int(a["id"]) == tid} for a in step["top"]],
                    },
                })
            stop_included = bool(out_ids) and stop_reason in ("eos", "file_sep")
            out_text = tok.decode(out_ids[:-1] if stop_included else out_ids, skip_special_tokens=False) if out_ids else ""
            docs = []
            for d in sorted(set(tr.doc_ids.tolist())):
                members = np.nonzero(tr.doc_ids == d)[0]
                docs.append({"doc": int(d), "start": int(members[0]), "end": int(members[-1]),
                             "pos_first": int(tr.positions[members[0]]), "pos_last": int(tr.positions[members[-1]])})
            # One fixed colour scale per run, so stepping through tokens compares like with like.
            mag = np.abs(tr.acts.astype(np.float32))
            flat = mag.reshape(-1)
            sample = flat if flat.size <= 4_000_000 else flat[:: flat.size // 4_000_000 + 1]
            first, stable = first_top1(tr.final_rank)
            peak_idx = mag.argmax(axis=1)                                                       # [L, I]
            peak = np.take_along_axis(tr.acts, peak_idx[:, None, :], axis=1)[:, 0, :]           # signed value at max |a|
            mean_abs = mag.mean(axis=1).astype(np.float16)
            lens_text = [[[tok_text(int(t)) for t in row] for row in stream] for stream in tr.lens_ids]
            total_s = time.perf_counter() - t_start
            meta = {
                "schema": SCHEMA,
                "run_id": secrets.token_hex(8),
                "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "checkpoint": dict(self._loaded or {}),
                # n_tokens counts everything that was traced (prompt + output); n_tokens_full and truncated are
                # about the prompt alone.
                "n_tokens": seq, "n_tokens_full": n_full, "truncated": n_full > prompt_len,
                "prompt_len": prompt_len, "output_len": len(out_ids), "stop_reason": stop_reason,
                "generation": {
                    "max_new_tokens": gen_cfg.max_new_tokens, "budget": max(budget, 0),
                    "temperature": gen_cfg.temperature, "top_p": gen_cfg.top_p,
                    "seed": gen.seed if gen is not None else (gen_cfg.seed if gen_cfg.sampled else None),
                    "mode": "sampled" if gen_cfg.sampled else "greedy",
                    "decode": gen.decode if gen is not None else None,
                    "decode_reason": gen.decode_reason if gen is not None else None,
                    "context_start": gen.context_start if gen is not None else None,
                    "eos_id": eos_id, "file_sep_ids": list(file_sep_ids),
                    # how far the trace's last-layer lens at t-1 is from the step that chose token t (same model,
                    # same regime; the cached step and the full traced forward can differ in the last bits)
                    "trace_check": {"top1_match": top1_same, "max_abs_dp": round(max_dp, 6)} if out_ids else None,
                },
                "output": {"start": prompt_len, "text": out_text, "ids": [int(t) for t in out_ids],
                           "stop_token_included": stop_included},
                "tokens": tokens, "docs": docs,
                "mask": {
                    "intra_doc_active": tr.doc_mask_active,
                    "regime": "packed_doc_mask=True (the training and validation regime)" if tr.doc_mask_active
                              else "plain causal (config has no intra_doc_mask)",
                    "matches_doc_ids": tr.mask_matches_doc_ids,
                    "doc_start_id": doc_start,
                    "doc_start_token": tok.id_to_token(doc_start) if doc_start is not None else None,
                },
                "shapes": {"layers": int(tr.acts.shape[0]), "intermediate": int(tr.acts.shape[2]),
                           "q_heads": int(tr.attn.shape[1]), "streams": int(tr.lens_ids.shape[0]), "top_k": TOP_K},
                "act_scale": {
                    "p50": float(np.percentile(sample, 50)), "p99": float(np.percentile(sample, 99)),
                    "p999": float(np.percentile(sample, 99.9)), "max": float(flat.max()),
                    "mean_abs_p999": float(np.percentile(mean_abs.astype(np.float32), 99.9)),
                    "sampled": int(sample.size), "of": int(flat.size),
                },
                "timing": {"load_s": round(load_s, 2), "tokenize_s": round(tok_s, 4),
                           "forward_s": round(tr.seconds["forward"], 3), "lens_s": round(tr.seconds["lens"], 3),
                           "generate_s": round(gen.seconds, 3) if gen is not None else 0.0,
                           "trace_s": round(trace_s, 3),
                           "tokens_per_s": round(len(out_ids) / gen.seconds, 2) if gen is not None and gen.seconds > 0 and out_ids else None,
                           "post_s": round(time.perf_counter() - t_post, 3), "total_s": round(total_s, 2),
                           "threads": torch.get_num_threads(), "device": "cpu", "precision": self.precision},
            }
            run = {"meta": meta, "trace": tr, "peak": peak, "mean_abs": mean_abs, "lens_text": lens_text,
                   "first": first, "stable": stable}
            with self._state:
                self._run = run                      # one run kept; the previous one is released here
                self._last_used = time.time()
            return meta
        finally:
            with self._state:
                self._busy_since = None
                self._progress = None
            self._run_lock.release()

    # ---- compare checkpoints ----------------------------------------------------------------------------------
    def _cache_key(self, ck: dict[str, Any], spec_key: str) -> tuple[Any, ...]:
        # the weight/config/tokenizer size and nanosecond mtime are part of the identity: a re-export is never a hit
        return (*_checkpoint_identity(ck), self.precision, spec_key)

    def compare_status(self) -> dict[str, Any]:
        """The current or last comparison (JSON-ready copy), or ``{"job": None}``. Any thread; short state lock."""
        with self._state:
            job = copy.deepcopy(self._compare)
        if job is not None:
            started = job.pop("_started")
            if job["state"] == "running":
                job["elapsed_s"] = round(time.time() - started, 1)
        return {"schema": COMPARE_SCHEMA, "job": job}

    def compare_cancel(self) -> dict[str, Any]:
        """Ask the running comparison to stop. It stops before the next checkpoint (and between two generated
        tokens); a model load or a forward pass in progress finishes first. Finished results are kept. Idempotent."""
        with self._state:
            if self._compare is not None and self._compare["state"] == "running":
                self._compare["cancel_requested"] = True
                self._compare_cancel.set()
        return self.compare_status()

    def compare_start(self, req: Any) -> dict[str, Any]:
        """Start a comparison and return its status at once (the work runs on a worker thread; poll
        ``compare_status``). Everything that can be refused from the request alone is refused before any lock is
        taken. Raises ``Busy`` (409) while a normal run or another comparison is in progress, except when every
        requested result is already cached: that needs no model, so it is answered without the run lock.

        Thread affinity: called from an HTTP worker thread. The run lock is acquired here, so that the 409 is
        immediate, and released by the worker thread when the job ends (``threading.Lock`` allows that)."""
        spec = parse_compare(req)
        names = req.get("checkpoints")
        if names is not None:
            if not isinstance(names, list) or not names or not all(isinstance(n, str) and n for n in names):
                raise PromptError("checkpoints must be a non-empty list of checkpoint names (leave it out for all)")
            if len(set(names)) != len(names):
                raise PromptError("checkpoints lists a name twice")
            if len(names) > COMPARE_MAX_CHECKPOINTS:
                raise PromptError(f"at most {COMPARE_MAX_CHECKPOINTS} checkpoints per comparison")
        found = compare_order(discover_checkpoints(self.exports_dir))
        if not found:
            raise PromptError("no HF export found on the server: nothing to compare", 404)
        if names is None:
            chosen = found
        else:
            known = {c["name"] for c in found}
            missing = [n for n in names if n not in known]
            if missing:
                raise PromptError(f"unknown checkpoint {missing[0]!r}", 404)
            wanted = set(names)
            chosen = [c for c in found if c["name"] in wanted]
        if len(chosen) > COMPARE_MAX_CHECKPOINTS:
            raise PromptError(f"{len(chosen)} checkpoints found; at most {COMPARE_MAX_CHECKPOINTS} per comparison: choose a subset")
        spec_key = spec.key()
        results: list[dict[str, Any]] = []
        with self._state:
            for ck in chosen:
                res: dict[str, Any] = {
                    "name": ck["name"], "snapshot_id": ck["snapshot_id"], "global_tokens": ck["global_tokens"],
                    "step": ck["step"], "val_loss": ck["val_loss"], "state": "pending", "cached": False,
                    "pass": None, "error": None,
                }
                key = self._cache_key(ck, spec_key)
                hit = self._compare_cache.get(key)
                if hit is not None:
                    self._compare_cache.move_to_end(key)
                    res.update(copy.deepcopy(hit))
                    res["cached"] = True
                results.append(res)
        n_cached = sum(1 for r in results if r["cached"])
        job: dict[str, Any] = {
            "job_id": secrets.token_hex(8), "state": "running", "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "spec": spec.public(), "rule_text": spec.rule_text(), "precision": self.precision,
            "total": len(results), "finished": n_cached, "cached": n_cached, "cancel_requested": False,
            "current": None, "error": None, "elapsed_s": 0.0, "results": results, "_started": time.time(),
        }
        if n_cached == len(results):
            job["state"] = "done"
            with self._state:
                if self._compare is not None and self._compare["state"] == "running":
                    raise Busy("a comparison is already in progress; one at a time")
                self._compare = job
            return self.compare_status()
        if not self._run_lock.acquire(blocking=False):
            raise Busy("a prompt run or a comparison is already in progress; one at a time")
        try:
            self._compare_cancel.clear()
            with self._state:
                self._compare = job
                self._busy_since = time.time()
                self._progress = {"phase": "compare", "generated": 0, "max_new_tokens": 0}
            threading.Thread(target=self._compare_worker, args=(job, spec, chosen), name="prompt-compare", daemon=True).start()
        except BaseException:
            with self._state:
                job["state"] = "error"
                job["error"] = "the comparison could not be started"
                self._busy_since = None
                self._progress = None
            self._run_lock.release()
            raise
        return self.compare_status()

    def _compare_worker(self, job: dict[str, Any], spec: CompareSpec, chosen: list[dict[str, Any]]) -> None:
        """The comparison itself: every checkpoint in order, one model in memory at a time. Runs on its own thread
        and owns the run lock (acquired by ``compare_start``) until it returns; it always releases it."""
        t0 = time.perf_counter()
        state, error = "done", None
        spec_key = spec.key()
        try:
            for i, ck in enumerate(chosen):
                res = job["results"][i]
                if res["state"] == "done":
                    continue                                   # served from the cache
                if self._compare_cancel.is_set():
                    state = "cancelled"
                    break
                with self._state:
                    res["state"] = "running"
                    job["current"] = {"index": i, "name": ck["name"], "phase": "load", "generated": 0, "max_new_tokens": 0}
                try:
                    out = self._compare_one(job, ck["name"], spec)
                except _CompareCancelled:
                    with self._state:
                        res["state"] = "pending"
                    state = "cancelled"
                    break
                except PromptError as exc:
                    out = {"state": "error", "pass": None, "error": str(exc)}
                except Exception as exc:                       # one bad checkpoint must not end the comparison
                    print(f"[prompt mode] compare: {ck['name']}: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
                    traceback.print_exception(type(exc), exc, exc.__traceback__, file=sys.stderr)
                    out = {"state": "error", "pass": None,
                           "error": f"internal error ({type(exc).__name__}); the details are in the server log"}
                with self._state:
                    res.update(out)
                    job["finished"] += 1
                    self._last_used = time.time()
                    if out["state"] == "done":
                        self._compare_cache[self._cache_key(ck, spec_key)] = copy.deepcopy(out)
                        while len(self._compare_cache) > COMPARE_CACHE_ENTRIES:
                            self._compare_cache.popitem(last=False)
        except BaseException as exc:                           # never leave the run lock held
            state, error = "error", f"internal error ({type(exc).__name__}); the details are in the server log"
            print(f"[prompt mode] compare failed: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
        finally:
            with self._state:
                for res in job["results"]:
                    if res["state"] in ("pending", "running"):
                        res["state"] = "skipped"
                job["state"], job["error"], job["current"] = state, error, None
                job["elapsed_s"] = round(time.perf_counter() - t0, 2)
                self._busy_since = None
                self._progress = None
            self._run_lock.release()

    def _compare_phase(self, job: dict[str, Any], phase: str, generated: int = 0, of: int = 0) -> None:
        with self._state:
            if job["current"] is not None:
                job["current"].update(phase=phase, generated=int(generated), max_new_tokens=int(of))

    def _compare_one(self, job: dict[str, Any], name: str, spec: CompareSpec) -> dict[str, Any]:
        """Score one checkpoint. Caller holds the run lock. The model is referenced only by this frame's locals, so
        it can be freed as soon as the next ``_ensure_loaded`` drops the engine's reference."""
        t_start = time.perf_counter()
        load_s = self._ensure_loaded(name)       # drops the model in memory before it reads this one
        model, tok = self._model, self._tok
        self._compare_phase(job, "tokenize")
        t_tok = time.perf_counter()
        vocab = int(model.config.vocab_size)
        if spec.prefix_ids is not None:
            ids, n_full = list(spec.prefix_ids), len(spec.prefix_ids)
            if max(ids) >= vocab:
                raise PromptError(f"the prefix has token id {max(ids)}, outside this checkpoint's vocabulary (0..{vocab - 1})", 422)
        else:
            ids_full = list(tok.encode(spec.text, add_special_tokens=False).ids)
            if not ids_full:
                raise PromptError("the prompt tokenised to nothing", 422)
            ids, n_full = ids_full, len(ids_full)
            if n_full > MAX_PROMPT_TOKENS:
                # /run cuts a long prompt and says so. Here the cut would remove the END of the prompt, so the probe
                # would rate the target after a different token and a generated answer would continue different
                # text: a verdict about another question. No verdict for this checkpoint.
                raise PromptError(f"the prompt is {n_full} tokens for this checkpoint's tokenizer; the limit is "
                                  f"{MAX_PROMPT_TOKENS}. It is not cut for a comparison (the cut would remove the end "
                                  "of the prompt): shorten the prompt", 422)
        tok_s = time.perf_counter() - t_tok

        def tok_text(tid: int) -> str:
            return _visible(tok.decode([tid], skip_special_tokens=False) or (tok.id_to_token(tid) or ""))

        prompt = {"prompt_tokens": len(ids), "prompt_tokens_full": n_full, "truncated": n_full > len(ids)}
        timing: dict[str, Any] = {"load_s": round(load_s, 2), "tokenize_s": round(tok_s, 4)}
        if spec.mode == "probe":
            if spec.target_id is not None:
                target_id, n_target = spec.target_id, 1
            else:
                t_ids = list(tok.encode(spec.target, add_special_tokens=False).ids)
                if not t_ids:
                    raise PromptError("the target tokenised to nothing", 422)
                target_id, n_target = int(t_ids[0]), len(t_ids)
            self._compare_phase(job, "probe")
            pr = probe(model, torch.tensor(ids, dtype=torch.long), target_id)
            timing.update(forward_s=round(pr["seconds"]["forward"], 3), lens_s=round(pr["seconds"]["lens"], 3))
            body: dict[str, Any] = {
                **prompt,
                # a typed target of several tokens is scored on its first token only, and the result says so
                "target": {"id": target_id, "text": tok_text(target_id), "n_tokens": n_target, "first_token_only": n_target > 1},
                "rank": pr["rank"], "p": _p6(pr["p"]), "ties": pr["ties"],
                "competitor": {"id": pr["competitor"]["id"], "text": tok_text(pr["competitor"]["id"]), "p": _p6(pr["competitor"]["p"])},
                "top": [{"id": a["id"], "text": tok_text(a["id"]), "p": _p6(a["p"]), "target": a["id"] == target_id} for a in pr["top"]],
                "streams": [{"stream": st["stream"], "after_layer": st["after_layer"], "finite": True, "rank": st["rank"],
                             "p": _p6(st["p"]), "top_id": st["top_id"], "top_text": tok_text(st["top_id"]), "top_p": _p6(st["top_p"])}
                            if st["finite"] else
                            {"stream": st["stream"], "after_layer": st["after_layer"], "finite": False, "rank": None,
                             "p": None, "top_id": None, "top_text": None, "top_p": None}
                            for st in pr["streams"]],
                "first_lead_stream": pr["first_lead_stream"], "stable_lead_stream": pr["stable_lead_stream"],
                "nonfinite_streams": pr["nonfinite_streams"],
                "lens_matches_output": pr["lens_matches_output"],
            }
            passed, key = bool(pr["passed"]), "probe"
        else:
            eos_id = getattr(model.config, "eos_token_id", None)
            doc_start = getattr(model.config, "bos_token_id", None)
            use_doc = bool(getattr(model.config, "intra_doc_mask", False))
            file_sep = tok.token_to_id(FILE_SEP_TOKEN)
            file_sep_ids = tuple(sorted({int(t) for t in (file_sep, doc_start if use_doc else None) if t is not None}))
            want = int(spec.max_new_tokens or COMPARE_DEFAULT_NEW_TOKENS)
            budget = min(want, MAX_PROMPT_TOKENS - len(ids))
            if budget <= 0:
                raise PromptError("the prompt already fills the token window: nothing can be generated", 422)

            def on_step(n: int) -> None:
                if self._compare_cancel.is_set():
                    raise _CompareCancelled()
                self._compare_phase(job, "generate", n, budget)

            self._compare_phase(job, "generate", 0, budget)
            gen = generate(model, torch.tensor(ids, dtype=torch.long), max_new_tokens=budget, eos_id=eos_id,
                           file_sep_ids=file_sep_ids, on_step=on_step)                      # temperature 0: greedy
            stop_reason = "window" if gen.stop_reason == "max_new_tokens" and budget < want else gen.stop_reason
            stop_included = bool(gen.ids) and stop_reason in ("eos", "file_sep")
            text = tok.decode(gen.ids[:-1] if stop_included else gen.ids, skip_special_tokens=False) if gen.ids else ""
            self._compare_phase(job, "score", len(gen.ids), budget)
            t_score = time.perf_counter()
            passed, matched = score_text(spec, text)
            timing.update(generate_s=round(gen.seconds, 3), score_s=round(time.perf_counter() - t_score, 4),
                          tokens_per_s=round(len(gen.ids) / gen.seconds, 2) if gen.seconds > 0 and gen.ids else None)
            body = {**prompt, "text": text, "n_tokens": len(gen.ids), "stop_reason": stop_reason,
                    "stop_token_included": stop_included, "decoding": "greedy", "decode": gen.decode,
                    "decode_reason": gen.decode_reason, "matched": matched}
            key = "generated"
        timing.update(total_s=round(time.perf_counter() - t_start, 2), threads=torch.get_num_threads(), device="cpu",
                      precision=self.precision)
        return {"state": "done", "pass": passed, "error": None, key: body, "timing": timing}

    # ---- readers (immutable results) -------------------------------------------------------------------------
    def _get_run(self, run_id: str) -> dict[str, Any]:
        with self._state:
            run = self._run
        if run is None or run["meta"]["run_id"] != run_id:
            raise PromptError("that run is no longer held by the server (one run is kept); run the prompt again", 410)
        return run

    @staticmethod
    def _index(value: Any, hi: int, name: str) -> int:
        try:
            i = int(value)
        except (TypeError, ValueError):
            raise PromptError(f"{name} must be an integer") from None
        if not 0 <= i < hi:
            raise PromptError(f"{name} must be in 0..{hi - 1}")
        return i

    def acts_bytes(self, run_id: str, scope: str, pos: Any = None) -> bytes:
        """Little-endian float16 [layers, intermediate]. scope ``token``: the signed activation at ``pos``;
        ``peak``: the signed activation of largest magnitude over the prompt; ``mean``: mean |activation|."""
        run = self._get_run(run_id)
        tr: Trace = run["trace"]
        if scope == "token":
            arr = tr.acts[:, self._index(pos, tr.acts.shape[1], "pos"), :]
        elif scope == "peak":
            arr = run["peak"]
        elif scope == "mean":
            arr = run["mean_abs"]
        else:
            raise PromptError("scope must be token, peak or mean")
        return np.ascontiguousarray(arr, dtype="<f2").tobytes()

    def attn_rows_bytes(self, run_id: str, pos: Any) -> bytes:
        """Little-endian float16 [layers, q_heads, T]: where the token at ``pos`` attends, for every query head."""
        tr: Trace = self._get_run(run_id)["trace"]
        return np.ascontiguousarray(tr.attn[:, :, self._index(pos, tr.attn.shape[2], "pos"), :], dtype="<f2").tobytes()

    def attn_head_bytes(self, run_id: str, layer: Any, head: Any) -> bytes:
        """Little-endian float16 [T, T] (query row, key column) of one query head."""
        tr: Trace = self._get_run(run_id)["trace"]
        l = self._index(layer, tr.attn.shape[0], "layer")
        h = self._index(head, tr.attn.shape[1], "head")
        return np.ascontiguousarray(tr.attn[l, h], dtype="<f2").tobytes()

    def token_info(self, run_id: str, pos: Any) -> dict[str, Any]:
        """Owned per-position JSON for attention, logit lens and measured residual flow. Caller may read on any
        HTTP worker thread; completed Trace arrays are immutable and retained by the local run reference.
        """
        run = self._get_run(run_id)
        tr: Trace = run["trace"]
        i = self._index(pos, tr.ids.shape[0], "pos")
        n_allowed = int(tr.allowed[i].sum())
        max_bits = math.log2(n_allowed) if n_allowed > 1 else 0.0
        streams = []
        for s in range(tr.lens_ids.shape[0]):
            streams.append({
                "stream": s, "after_layer": s - 1,
                "top": [{"id": int(tr.lens_ids[s, i, k]), "text": run["lens_text"][s][i][k],
                         "p": round(float(tr.lens_p[s, i, k]), 6)} for k in range(tr.lens_ids.shape[2])],
                "final_p": round(float(tr.final_p[s, i]), 6), "final_rank": int(tr.final_rank[s, i]),
            })
        last = streams[-1]["top"][0]
        if tr.final_top_ids is not None and tr.final_top_p is not None:
            final_id = int(tr.final_top_ids[i])
            final_p_val = round(float(tr.final_top_p[i]), 6)
            if final_id == int(last["id"]):
                final_text = last["text"]
            elif self._tok is not None:
                final_text = _visible(
                    self._tok.decode([final_id], skip_special_tokens=False)
                    or (self._tok.id_to_token(final_id) or str(final_id))
                )
            else:
                final_text = str(final_id)
        else:
            final_id, final_text, final_p_val = int(last["id"]), last["text"], last["p"]
        raw_first = int(run["first"][i])
        raw_stable = int(run["stable"][i])
        first_stream: int | None = raw_first if raw_first >= 0 else None
        stable_stream: int | None = raw_stable if raw_stable >= 0 else None
        final_payload: dict[str, Any] = {
            "id": final_id,
            "text": final_text,
            "p": final_p_val,
            "first_top1_stream": first_stream,
            "stable_top1_stream": stable_stream,
        }
        if tr.cplm_copy_gate is not None:
            final_payload["cplm_override"] = final_id != int(last["id"])
            final_payload["final_stage"] = "cplm_pointer" if final_id != int(last["id"]) else "trunk_and_cplm"
        res_flow_payload: dict[str, Any] = {
            "layers": [
                {name: _finite_scalar(tr.residual_flow[layer, i, column])
                 for column, name in enumerate(RESIDUAL_FLOW_FIELDS)}
                if tr.residual_flow is not None else None
                for layer in range(tr.acts.shape[0])
            ],
            "output_entropy_bits": _finite_scalar(tr.output_entropy_bits[i]) if tr.output_entropy_bits is not None else None,
            "top1_margin": _finite_scalar(tr.top1_margin[i]) if tr.top1_margin is not None else None,
        }
        if tr.cplm_copy_gate is not None:
            res_flow_payload["cplm_copy_gate"] = _finite_scalar(tr.cplm_copy_gate[i])
        return {
            "run_id": run_id, "pos": i,
            "allowed_sources": n_allowed, "entropy_max_bits": round(max_bits, 4),
            "entropy_bits": [[round(float(v), 4) for v in row] for row in tr.entropy[:, :, i]],
            "lens": streams,
            "residual_flow": res_flow_payload,
            "final": final_payload,
        }


# --------------------------------------------------------------------------------------------------------------
# HTTP glue (called by server.py; returns (status, content type, body bytes))
# --------------------------------------------------------------------------------------------------------------
Response = tuple[int, str, bytes]
_JSON = "application/json; charset=utf-8"
_BIN = "application/octet-stream"


def _json(obj: Any, status: int = 200) -> Response:
    return status, _JSON, json.dumps(obj, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def _internal_error(exc: BaseException) -> Response:
    """An unexpected failure. The detail (which can carry local paths) goes to the server's stderr; the page gets
    the exception type only."""
    print(f"[prompt mode] internal error: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
    traceback.print_exception(type(exc), exc, exc.__traceback__, file=sys.stderr)
    return _json({"error": f"internal error ({type(exc).__name__}); the details are in the server log"}, 500)


def handle_get(engine: PromptEngine, path: str, query: str) -> Response:
    q = {k: v[-1] for k, v in urllib.parse.parse_qs(query).items()}
    try:
        if path == "/api/prompt/status":
            return _json(engine.status())
        if path == "/api/prompt/compare/status":
            return _json(engine.compare_status())
        run_id = q.get("run", "")
        if path == "/api/prompt/token":
            return _json(engine.token_info(run_id, q.get("pos")))
        if path == "/api/prompt/acts":
            return 200, _BIN, engine.acts_bytes(run_id, q.get("scope", "token"), q.get("pos"))
        if path == "/api/prompt/attn":
            return 200, _BIN, engine.attn_rows_bytes(run_id, q.get("pos"))
        if path == "/api/prompt/attn_head":
            return 200, _BIN, engine.attn_head_bytes(run_id, q.get("layer"), q.get("head"))
        return _json({"error": f"unknown route {path}"}, 404)
    except PromptError as exc:
        return _json({"error": str(exc)}, exc.status)
    except Exception as exc:
        return _internal_error(exc)


def handle_post(engine: PromptEngine, path: str, body: bytes) -> Response:
    try:
        if path == "/api/prompt/compare/cancel":      # no body to read: the request itself is the instruction
            return _json(engine.compare_cancel())
        if path not in ("/api/prompt/run", "/api/prompt/compare"):
            return _json({"error": f"unknown route {path}"}, 404)
        try:
            req = json.loads(body.decode("utf-8"))
        except (UnicodeDecodeError, ValueError):
            raise PromptError("body must be UTF-8 JSON") from None
        if not isinstance(req, dict):
            raise PromptError("body must be a JSON object")
        if path == "/api/prompt/compare":
            return _json(engine.compare_start(req), 202)
        return _json(engine.run(
            req.get("checkpoint"), req.get("text"), max_new_tokens=req.get("max_new_tokens"),
            temperature=req.get("temperature"), top_p=req.get("top_p"), seed=req.get("seed"),
        ))
    except PromptError as exc:
        return _json({"error": str(exc)}, exc.status)
    except Exception as exc:  # a failed forward must not take the viewer down
        return _internal_error(exc)
