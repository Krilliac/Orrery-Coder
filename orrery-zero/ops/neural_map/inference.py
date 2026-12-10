"""Prompt mode for the Neural Cathedral: run a short prompt through a named checkpoint on the CPU and record
what the model does with it.

The viewer's other panels show statistics of the *weights*. This module is the only part that runs the model. For
one prompt of at most ``MAX_PROMPT_TOKENS`` tokens it records, in a single forward pass:

* ``acts``   SwiGLU activations ``silu(gate(x)) * up(x)``, the tensor that feeds ``down_proj``: [layers, T, intermediate]
* ``attn``   attention weights of every query head: [layers, heads, T, T] (query row, key column)
* ``lens``   logit lens: final RMSNorm then the tied LM head applied to the residual stream entering layer 0 and
             leaving every layer: top-k ids and probabilities per stream and position

Attention weights are not returned by ``scaled_dot_product_attention``, so they are recomputed from the exact q, k
and mask tensors each layer passed to it (float32 softmax of q.k / sqrt(head_dim)). The model's own output is not
changed by any hook.

The forward pass runs in the regime the model trains in: ``packed_doc_mask=True`` when the config has
``intra_doc_mask``, so a ``<|file_sep|>`` (``bos_token_id``) in the prompt starts a new document, attention never
crosses that boundary, and RoPE positions restart there. Document ids and positions reported to the page are read
back from the tensors the model used (the dense mask and the ``RotaryEmbedding`` call), not re-derived.

Resource rules (the host also runs training data loading): CPU only, at most ``MAX_THREADS`` torch threads, one
model in memory, loaded on first use and dropped after ``IDLE_UNLOAD_S`` seconds without a request, one run at a
time (a second concurrent run is refused with ``Busy``).

Ownership and threads: ``PromptEngine`` owns the loaded model, the tokenizer and the last run. Every public method
may be called from any HTTP worker thread; ``run`` is serialised by a non-blocking lock, readers take a short
state lock and get immutable ``bytes``/JSON-ready values. ``trace`` is a pure function of (model, ids) and is what
the tests call with a small random model.
"""
from __future__ import annotations

import gc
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
MIN_FREE_RAM_GB = 2.0          # headroom required on top of the model itself before a load is attempted
SCHEMA = "orrery-prompt-run-v1"
PRECISIONS = ("bf16", "fp32")
# bf16 is the dtype the exports are stored in. Measured on the 1B export with 4 threads (Zen 5, AVX512_BF16) it was
# also the lighter choice: about 4.0 GB peak working set (4.9 GB peak commit) over 512-token runs, against 5.5 GB
# peak working set for fp32, and no slower.
DEFAULT_PRECISION = "bf16"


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
    while the lens runs. Not a hot path: one call per user request.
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
    seen: dict[str, Any] = {"allowed": None, "positions": None}
    handles: list[Any] = []
    patched: list[Any] = []

    def act_hook(layer: int) -> Callable[..., None]:
        def hook(_mod: torch.nn.Module, args: tuple[torch.Tensor, ...]) -> None:
            acts[layer] = args[0][0].float().numpy().astype(np.float16)
        return hook

    def resid_hook(layer: int) -> Callable[..., None]:
        def hook(_mod: torch.nn.Module, args: tuple[Any, ...], out: Any) -> None:
            if layer == 0:
                resid[0] = args[0][0].detach().clone()
            resid[layer + 1] = (out[0] if isinstance(out, tuple) else out)[0].detach().clone()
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
            handles.append(block.ffn.ffn.down_proj.register_forward_pre_hook(act_hook(i)))
            handles.append(block.register_forward_hook(resid_hook(i)))
            wrap_sdpa(i, block.mixer)
        handles.append(model.model.rotary_emb.register_forward_pre_hook(rope_hook, with_kwargs=True))
        kwargs: dict[str, Any] = {"packed_doc_mask": True} if use_doc else {}
        out = model(input_ids=ids.unsqueeze(0), **kwargs)
    finally:
        for h in handles:
            h.remove()
        for mixer in patched:
            del mixer._sdpa
    t1 = time.perf_counter()

    logits = out.logits[0].float()
    final_ids = logits.argmax(dim=-1)                                      # [T]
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
    )


def first_top1(final_rank: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """For [S, T] ranks of the final answer per residual stream: the first stream where it is top-1, and the first
    stream from which it stays top-1 to the end. Both are stream indices (0 = entering layer 0, s = after layer s-1)."""
    is_top = final_rank == 0
    n = is_top.shape[0]
    first = np.where(is_top.any(axis=0), is_top.argmax(axis=0), n - 1)
    # stays top-1 from s: every stream >= s is top-1
    tail = np.flip(np.cumprod(np.flip(is_top, axis=0), axis=0), axis=0).astype(bool)
    stable = np.where(tail.any(axis=0), tail.argmax(axis=0), n - 1)
    return first.astype(np.int32), stable.astype(np.int32)


# --------------------------------------------------------------------------------------------------------------
# Checkpoints
# --------------------------------------------------------------------------------------------------------------
def discover_checkpoints(exports_dir: Path | None) -> list[dict[str, Any]]:
    """HF exports under ``exports_dir`` (``<name>/hf/{config.json,model.safetensors,tokenizer.json}``), newest
    first. Identity fields come from the export's ``stage_receipt.json`` when it has one; nothing is re-hashed."""
    out: list[dict[str, Any]] = []
    if exports_dir is None or not exports_dir.is_dir():
        return out
    for d in exports_dir.iterdir():
        hf = d / "hf"
        weights = hf / "model.safetensors"
        if not (weights.is_file() and (hf / "config.json").is_file() and (hf / "tokenizer.json").is_file()):
            continue
        receipt: dict[str, Any] = {}
        try:
            receipt = json.loads((d / "stage_receipt.json").read_text(encoding="utf-8"))
        except Exception:
            receipt = {}
        st = weights.stat()
        tokens = receipt.get("global_tokens")
        last_eval = receipt.get("last_eval") if isinstance(receipt.get("last_eval"), dict) else {}
        out.append({
            "name": d.name,
            "snapshot_id": "export_" + d.name.replace(".", "_"),
            "global_tokens": tokens if isinstance(tokens, (int, float)) else None,
            "step": receipt.get("step"),
            "val_loss": last_eval.get("val_loss"),
            "weights_bytes": st.st_size,
            "weights_mtime_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(st.st_mtime)),
            "weights_sha256": receipt.get("safetensors_sha256"),
            "sha256_source": "stage_receipt.json (not re-hashed)" if receipt.get("safetensors_sha256") else None,
            "_sort": (float(tokens) if isinstance(tokens, (int, float)) else -1.0, st.st_mtime),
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
        self._reaper: threading.Thread | None = None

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
                    "threads": min(MAX_THREADS, torch.get_num_threads()), "device": "cpu",
                    "precision": self.precision, "idle_unload_s": self.idle_unload_s, "concurrent_runs": 1,
                },
                "loaded": dict(self._loaded) if self._loaded else None,
                "busy": busy is not None,
                "busy_seconds": round(time.time() - busy, 1) if busy is not None else None,
                "run_id": self._run["meta"]["run_id"] if self._run else None,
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
        """Load checkpoint ``name`` unless it is the one in memory. Returns the load time in seconds (0 if cached).
        Caller holds ``_run_lock``."""
        if self._loaded is not None and self._loaded["name"] == name:
            return 0.0
        ck = next((c for c in discover_checkpoints(self.exports_dir) if c["name"] == name), None)
        if ck is None:
            raise PromptError(f"unknown checkpoint {name!r}", 404)
        with self._state:
            self._unload_locked()                    # one model at a time: drop the old one before reading the new
        hf = self.exports_dir / name / "hf"          # type: ignore[operator]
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
    def run(self, checkpoint: str, text: str) -> dict[str, Any]:
        if not isinstance(checkpoint, str) or not isinstance(text, str):
            raise PromptError("body must be {\"checkpoint\": str, \"text\": str}")
        if not text:
            raise PromptError("the prompt is empty")
        if len(text) > MAX_PROMPT_CHARS:
            raise PromptError(f"the prompt is {len(text)} characters; the limit is {MAX_PROMPT_CHARS}", 413)
        if not self._run_lock.acquire(blocking=False):
            raise Busy()
        try:
            with self._state:
                self._busy_since = time.time()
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
            tr = trace(model, torch.tensor(ids_list, dtype=torch.long))
            t_post = time.perf_counter()

            seq = len(ids_list)
            doc_start = getattr(model.config, "bos_token_id", None)
            tokens = []
            for i, tid in enumerate(ids_list):
                a, b = offsets[i]
                piece = text[a:b] if b > a else (tok.id_to_token(tid) or "")
                tokens.append({
                    "i": i, "id": int(tid), "text": piece, "shown": _visible(piece),
                    "doc": int(tr.doc_ids[i]), "pos": int(tr.positions[i]),
                    "doc_start": doc_start is not None and tid == doc_start,
                })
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
            vocab_cache: dict[int, str] = {}

            def tok_text(tid: int) -> str:
                if tid not in vocab_cache:
                    vocab_cache[tid] = _visible(tok.decode([tid], skip_special_tokens=False) or (tok.id_to_token(tid) or ""))
                return vocab_cache[tid]

            lens_text = [[[tok_text(int(t)) for t in row] for row in stream] for stream in tr.lens_ids]
            total_s = time.perf_counter() - t_start
            meta = {
                "schema": SCHEMA,
                "run_id": secrets.token_hex(8),
                "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "checkpoint": dict(self._loaded or {}),
                "n_tokens": seq, "n_tokens_full": n_full, "truncated": n_full > seq,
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
            self._run_lock.release()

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
        """Per-position JSON: attention entropy of every query head and the logit lens of every residual stream."""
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
        return {
            "run_id": run_id, "pos": i,
            "allowed_sources": n_allowed, "entropy_max_bits": round(max_bits, 4),
            "entropy_bits": [[round(float(v), 4) for v in row] for row in tr.entropy[:, :, i]],
            "lens": streams,
            "final": {"id": last["id"], "text": last["text"], "p": last["p"],
                      "first_top1_stream": int(run["first"][i]), "stable_top1_stream": int(run["stable"][i])},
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
        if path != "/api/prompt/run":
            return _json({"error": f"unknown route {path}"}, 404)
        try:
            req = json.loads(body.decode("utf-8"))
        except (UnicodeDecodeError, ValueError):
            raise PromptError("body must be UTF-8 JSON") from None
        if not isinstance(req, dict):
            raise PromptError("body must be a JSON object")
        return _json(engine.run(req.get("checkpoint"), req.get("text")))
    except PromptError as exc:
        return _json({"error": str(exc)}, exc.status)
    except Exception as exc:  # a failed forward must not take the viewer down
        return _internal_error(exc)
