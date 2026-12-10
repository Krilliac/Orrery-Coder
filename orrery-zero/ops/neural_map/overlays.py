"""Model and training-signal overlays for the Neural Cathedral (CPU only, read only on checkpoints).

Everything here is either *measured* (read from a checkpoint, a training state, a metrics log or an evaluation
receipt) or *structural* (computed from the run's configuration). Where a source is absent the result says
``not_recorded`` with a reason; nothing is filled in.

Per-snapshot sidecars are written to ``<run_dir>/neural_map/overlays/``:

  ``<id>.json``     under-trained token scan, optimizer-state summary, FP8 facts of the supplied training state
  ``<id>.opt.f16``  little-endian float16 ``[layers, neurons, 2]``: NorMuon relative step multiplier of each
                    SwiGLU neuron's gate row and up row (see ``optimizer_overlay``)
  ``model_config.json``  the checkpoint ``config.json`` fields the RoPE band is drawn from

Run-level data (schedule, RoPE spectrum, FP8 scaling facts, benchmark receipts) is computed on request by
``handle_get`` from ``metrics.jsonl``, ``cloud_relay/cloud_metrics.jsonl`` and ``--baseline-dir``.

Ownership / threading: every function is a pure function of its arguments except ``sync_overlays`` (writes the
sidecars, atomically, one file at a time) and the small mtime-keyed cache used by ``handle_get`` (guarded by a
lock; the HTTP server is threaded). A training state is opened with ``mmap=True, weights_only=True`` and its
tensors are reduced one at a time; two states are never open together.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import re
import sys
import threading
import time
from pathlib import Path
from typing import Any, Iterable

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
os.environ.setdefault("HIP_VISIBLE_DEVICES", "-1")

import numpy as np

APP_DIR = Path(__file__).resolve().parent
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

OVERLAY_SCHEMA = "orrery-neural-map-overlay-v1"
RUN_OVERLAY_SCHEMA = "orrery-neural-map-run-overlay-v1"
BASELINE_SCHEMA = "orrery-quality-baseline-v1"
OPT_BIN_SUFFIX = ".opt.f16"
NORMUON_EPS = 1e-8          # orrery/muon.py _NORMUON_EPS
DEFAULT_TOP_K = 50          # undertrained_tokens.py --top-k default
LR_MAX_GAP_TOKENS = 40_000_000   # a logged lr_mult older than this (or than 1% of the run) is not "at" a snapshot
_SAFE_ID_RE = re.compile(r"[A-Za-z0-9_.\-]{1,120}")
_HEX64_RE = re.compile(r"[0-9a-f]{64}")


def _not_recorded(reason: str, **extra: Any) -> dict[str, Any]:
    out: dict[str, Any] = {"status": "not_recorded", "reason": reason}
    out.update(extra)
    return out


def _r(value: float, digits: int = 6) -> float | None:
    v = float(value)
    return round(v, digits) if math.isfinite(v) else None


def _sig(value: float, digits: int = 5) -> float | None:
    v = float(value)
    if not math.isfinite(v):
        return None
    return float(f"{v:.{digits}g}")


# ---------------------------------------------------------------------------------------------------------
# RoPE spectrum and the document mask (structural: computed from config.json, nothing learned)
# ---------------------------------------------------------------------------------------------------------
def rope_spectrum(head_dim: int, theta: float, window: int) -> dict[str, Any]:
    """Rotation frequency of every RoPE dimension pair, as ``RotaryEmbedding._inv_freq`` computes it.

    ``inv_freq[i] = theta ** -(2 i / head_dim)`` radians per token for pair ``i`` in ``0 .. head_dim/2 - 1``.
    ``wavelength_tokens[i] = 2 pi / inv_freq[i]`` is the distance over which the pair turns once, and
    ``turns_in_window[i] = window / wavelength_tokens[i]`` the turns it makes across ``window`` tokens.
    """
    head_dim = int(head_dim)
    theta = float(theta)
    if head_dim <= 0 or head_dim % 2:
        raise ValueError(f"head_dim must be a positive even number, got {head_dim}")
    if not (math.isfinite(theta) and theta > 0):
        raise ValueError(f"rope theta must be finite and > 0, got {theta!r}")
    if int(window) <= 0:
        raise ValueError("window must be > 0")
    inv = [theta ** (-(2.0 * i) / head_dim) for i in range(head_dim // 2)]
    wav = [2.0 * math.pi / f for f in inv]
    return {
        "kind": "structural",
        "theta": theta,
        "head_dim": head_dim,
        "pairs": head_dim // 2,
        "window_tokens": int(window),
        "formula": "inv_freq[i] = theta^(-2i/head_dim) rad/token; wavelength = 2*pi / inv_freq",
        "inv_freq": [_sig(f, 8) for f in inv],
        "wavelength_tokens": [_sig(w, 8) for w in wav],
        "turns_in_window": [_sig(int(window) / w, 8) for w in wav],
    }


def load_model_config(run_dir: Path, overlay_dir: Path) -> tuple[dict[str, Any] | None, str | None]:
    """The checkpoint config the structural overlays are drawn from, and where it was read.

    Order: the copy captured at overlay extraction (``overlays/model_config.json``), else the newest
    ``exports/*/hf/config.json`` of the run directory. ``(None, None)`` when neither exists.
    """
    captured = Path(overlay_dir) / "model_config.json"
    candidates: list[Path] = [captured] if captured.is_file() else []
    exports = Path(run_dir) / "exports"
    if exports.is_dir():
        found = [p for p in exports.glob("*/hf/config.json") if p.is_file()]
        candidates.extend(sorted(found, key=lambda p: p.stat().st_mtime, reverse=True))
    for path in candidates:
        try:
            doc = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if isinstance(doc, dict):
            if path == captured and isinstance(doc.get("config"), dict):
                return doc["config"], str(doc.get("source") or "overlays/model_config.json")
            return doc, f"exports/{path.parent.parent.name}/hf/config.json"
    return None, None


MODEL_CONFIG_KEYS = (
    "rope_theta", "head_dim", "num_attention_heads", "num_key_value_heads", "intra_doc_mask",
    "max_position_embeddings", "bos_token_id", "eos_token_id", "hidden_size", "intermediate_size", "vocab_size",
)


def structural_overlay(config: dict[str, Any] | None, source: str | None, *, window: int | None,
                       doc_start_text: str | None) -> dict[str, Any]:
    """RoPE spectrum and the document-mask note for the run's ``config.json`` (or ``not_recorded``)."""
    if not isinstance(config, dict) or config.get("rope_theta") is None or config.get("head_dim") is None:
        return {
            "rope": _not_recorded("no checkpoint config.json with rope_theta and head_dim was found"),
            "mask": _not_recorded("no checkpoint config.json was found"),
        }
    win = int(window) if window else int(config.get("max_position_embeddings") or 2048)
    rope = rope_spectrum(int(config["head_dim"]), float(config["rope_theta"]), win)
    rope["status"] = "ok"
    rope["source"] = source
    rope["window_source"] = "training seq_len (metrics.jsonl run_start)" if window else "config max_position_embeddings"
    doc_id = config.get("bos_token_id")
    mask: dict[str, Any] = {
        "status": "ok",
        "kind": "structural",
        "source": source,
        "intra_doc_mask": bool(config.get("intra_doc_mask")),
        "document_start_id": int(doc_id) if isinstance(doc_id, int) and not isinstance(doc_id, bool) else None,
        "document_start_text": doc_start_text,
    }
    if mask["intra_doc_mask"]:
        mask["note"] = (
            "On packed training rows RoPE positions restart at 0 at every document-start token and a query "
            "attends only to earlier tokens of its own document, so attention is blocked across files. "
            "Generation and unpacked evaluation use running positions and the plain causal mask."
        )
    else:
        mask["note"] = "config.json has intra_doc_mask = false: one causal mask and running positions per row."
    return {"rope": rope, "mask": mask}


# ---------------------------------------------------------------------------------------------------------
# Under-trained tokens (measured: orrery-zero/eval/undertrained_tokens.py on the snapshot's embedding table)
# ---------------------------------------------------------------------------------------------------------
def _import_undertrained():
    """The scan module from ``orrery-zero/eval`` (or ``$ORRERY_REPO/orrery-zero/eval``); None when it is not there."""
    roots = [APP_DIR.parent.parent / "eval"]
    if os.environ.get("ORRERY_REPO"):
        roots.append(Path(os.environ["ORRERY_REPO"]) / "orrery-zero" / "eval")
    for root in roots:
        if (root / "undertrained_tokens.py").is_file():
            if str(root) not in sys.path:
                sys.path.insert(0, str(root))
            import undertrained_tokens  # noqa: PLC0415  (located at run time, not a package)
            return undertrained_tokens
    return None


def token_texts(tok_dir: Path | None, ids: Iterable[int]) -> dict[int, str]:
    """Display text of token ids: tokenizer ``added_tokens`` first, then the extractor's special names, then vocab."""
    import extractor  # noqa: PLC0415

    id_to_tok: dict[int, str] = {}
    added: dict[int, str] = {}
    tpath = Path(tok_dir) / "tokenizer.json" if tok_dir is not None else None
    if tpath is not None and tpath.is_file():
        doc = json.loads(tpath.read_text(encoding="utf-8"))
        for text, tid in ((doc.get("model") or {}).get("vocab") or {}).items():
            id_to_tok[int(tid)] = text
        for item in doc.get("added_tokens") or []:
            added[int(item["id"])] = str(item["content"])
    out: dict[int, str] = {}
    for tid in ids:
        tid = int(tid)
        if tid in added:
            out[tid] = added[tid]
        elif tid in extractor.SPECIAL_NAMES:
            out[tid] = extractor.SPECIAL_NAMES[tid]
        else:
            raw = id_to_tok.get(tid, f"tok_{tid}")
            out[tid] = raw.replace("\u0120", " ").replace("\u010a", "\\n").replace("\u0109", "\\t")[:24]
    return out


def undertrained_overlay(
    embedding: np.ndarray,
    histogram: np.ndarray,
    *,
    fim_rate: float = 0.0,
    top_k: int = DEFAULT_TOP_K,
    basis: np.ndarray | None = None,
    coord_scale: float | None = None,
    texts: dict[int, str] | None = None,
) -> dict[str, Any]:
    """Never-trained and weakly-trained token ids of one embedding table, with positions on the embedding base.

    ``never``: ids with a zero count in the shard token histogram (``never_trained_ids``; with ``fim_rate > 0``
    the loader-inserted FIM ids 10-12 are removed, as the scan does). ``weak``: ids that *do* occur in the
    shards but rank in the top ``top_k`` by cosine similarity to the mean never-trained row (the scan's
    ``top_k`` list minus the never-trained ids). ``cos`` is that cosine (the score shown on hover).
    ``basis`` ``[dim, 3]`` and ``coord_scale`` are the snapshot's PCA basis and its 95th-percentile scale, so
    the markers land on the same coordinates as the embedding base points.
    """
    scan = _import_undertrained()
    if scan is None:
        return _not_recorded("orrery-zero/eval/undertrained_tokens.py was not found next to this viewer")
    emb = np.asarray(embedding)
    hist = np.asarray(histogram)
    if hist.ndim != 1 or emb.ndim != 2 or hist.shape[0] != emb.shape[0]:
        return _not_recorded(
            f"token histogram shape {tuple(hist.shape)} does not match the embedding table {tuple(emb.shape)}"
        )
    never = scan.never_trained_ids(hist, fim_rate)
    if never.size == 0:
        return {
            "status": "ok", "kind": "measured", "never_trained_count": 0, "weak_count": 0, "markers": [],
            "fim_rate": float(fim_rate), "top_k": int(top_k), "vocab": int(emb.shape[0]),
            "note": "the histogram has no zero-count id, so the cosine indicator is undefined",
        }
    cosine = scan.cosine_to_untrained_mean(emb, never)
    never_set = {int(i) for i in never}
    top = scan.top_k_candidates(cosine, int(top_k))
    weak = [i for i in top if i not in never_set]
    flagged = [int(i) for i in never] + weak
    rows = emb[flagged].astype(np.float64)
    norms = np.linalg.norm(rows, axis=1)
    coords = None
    if basis is not None and coord_scale:
        coords = (rows @ np.asarray(basis, dtype=np.float64)) / float(coord_scale)
    rank = {int(i): n + 1 for n, i in enumerate(np.argsort(-cosine, kind="stable")[: max(int(top_k), len(flagged)) * 4])}
    markers: list[dict[str, Any]] = []
    for n, tid in enumerate(flagged):
        item: dict[str, Any] = {
            "id": tid,
            "t": (texts or {}).get(tid, f"tok_{tid}"),
            "k": "never" if tid in never_set else "weak",
            "cos": _r(cosine[tid], 4),
            "count": int(hist[tid]),
            "n": _r(norms[n], 4),
            "rank": rank.get(tid),
        }
        if coords is not None:
            item["x"], item["y"], item["z"] = (_r(coords[n, 0], 4), _r(coords[n, 1], 4), _r(coords[n, 2], 4))
        markers.append(item)
    return {
        "status": "ok",
        "kind": "measured",
        "vocab": int(emb.shape[0]),
        "fim_rate": float(fim_rate),
        "fim_ids_treated_as_trained": bool(fim_rate > 0),
        "top_k": int(top_k),
        "never_trained_count": int(never.size),
        "weak_count": len(weak),
        "top_k_never_trained_hits": sum(1 for i in top if i in never_set),
        "cosine_median_all": _r(float(np.median(cosine)), 4),
        "cosine_median_never": _r(float(np.median(cosine[never])), 4),
        "cosine_min_never": _r(float(cosine[never].min()), 4),
        "definition": {
            "never": "zero count in the shard token histogram",
            "weak": f"non-zero count, but in the top {int(top_k)} by cosine to the mean never-trained embedding row",
            "score": "cosine similarity of the token's embedding row to the mean of the never-trained rows",
        },
        "markers": markers,
    }


# ---------------------------------------------------------------------------------------------------------
# Optimizer state (measured: HybridMuonAdamW state_dict inside a training state)
# ---------------------------------------------------------------------------------------------------------
def _clean_key(key: str) -> str:
    return key.replace("._orig_mod.", ".").removeprefix("_orig_mod.")


def _role_of(name: str) -> tuple[int | None, str]:
    m = re.search(r"\.trunk\.(\d+)\.", name)
    layer = int(m.group(1)) if m else None
    stem = name.rsplit(".", 1)[0] if name.endswith(".weight") else name
    return layer, stem.rsplit(".", 1)[-1]


def _param_pool(name: str, shape: tuple[int, ...]) -> str | None:
    """The ``HybridMuonAdamW.from_model`` group of a parameter: ``muon``, ``adam_decay`` or ``adam_nodecay``.

    None for a sparse Engram table, whose group cannot be told from a state file alone.
    """
    low = name.lower()
    if "engram.table" in low:
        return None
    if "kv_conv" in low or "short_conv" in low or "router" in low:
        return "adam_nodecay"
    plain = "embed" not in low and "lm_head" not in low
    if (len(shape) == 2 and plain and "sub_keys" not in low and "alpha_proj" not in low
            and "beta_proj" not in low and min(shape) >= 32):
        return "muon"
    if len(shape) >= 2 and plain:
        return "adam_decay"
    return "adam_nodecay"


def map_optimizer_params(model_sd: dict[str, Any], opt_sd: dict[str, Any]) -> list[dict[str, Any]] | None:
    """Name every optimizer state entry, or None when the mapping cannot be verified.

    ``HybridMuonAdamW.from_model`` walks ``named_parameters`` once and builds its groups in a fixed order: Muon
    (2-D hidden matrices), AdamW with decay (other tensors of 2 or more dimensions), AdamW without decay (1-D
    tensors, scalars, embeddings); a tied ``lm_head.weight`` is the embedding parameter and has no entry of its
    own. The state is keyed by parameter index in group order, so the names are rebuilt by the same rules
    (``_param_pool``) and then *checked*: the groups must be exactly those non-empty pools, in that order and
    with those sizes, and every entry's buffer shape must equal its parameter's shape. Anything else (a
    separate embedding or head group from ``embed_lr_mult`` / ``lm_head_lr_mult``, an Engram table, frozen
    parameters, persistent buffers in the model state) returns None and the caller reports ``mapping_failed``.
    """
    state = opt_sd.get("state")
    groups = opt_sd.get("param_groups")
    if not isinstance(state, dict) or not isinstance(groups, list):
        return None
    names = [(_clean_key(k), tuple(v.shape)) for k, v in model_sd.items() if hasattr(v, "shape")]

    for drop_head in (True, False):
        pools: dict[str, list[tuple[str, tuple[int, ...]]]] = {"muon": [], "adam_decay": [], "adam_nodecay": []}
        ok = True
        for name, shape in names:
            if drop_head and name == "lm_head.weight":
                continue
            pool = _param_pool(name, shape)
            if pool is None:
                ok = False
                break
            pools[pool].append((name, shape))
        expected = [(key, pools[key]) for key in ("muon", "adam_decay", "adam_nodecay") if pools[key]]
        if not ok or len(expected) != len(groups):
            continue
        out: list[dict[str, Any]] = []
        for group, (key, pool) in zip(groups, expected):
            use_muon = bool(group.get("use_muon", False))
            idxs = list(group.get("params") or [])
            if use_muon != (key == "muon") or group.get("sparse_engram") or len(idxs) != len(pool):
                ok = False
                break
            for idx, (name, shape) in zip(idxs, pool):
                entry = state.get(idx)
                buf = None if entry is None else (entry.get("momentum_buffer") if use_muon else entry.get("exp_avg"))
                if buf is None or tuple(buf.shape) != shape:
                    ok = False
                    break
                out.append({"index": idx, "name": name, "shape": list(shape), "kind": "muon" if use_muon else "adamw"})
            if not ok:
                break
        if ok and len(out) == len(state):
            return out
    return None


def _split_sizes(role: str, rows: int, arch: dict[str, int]) -> tuple[int, ...]:
    """Row blocks NorMuon normalises independently (``_muon_split_sizes`` of the fused projections)."""
    if role == "qkv_proj":
        q = arch["num_q_heads"] * arch["head_dim"]
        kv = arch["num_kv_heads"] * arch["head_dim"]
        if q + 2 * kv == rows:
            return (q, kv, kv)
    if role == "gate_up_proj" and rows % 2 == 0:
        return (rows // 2, rows // 2)
    return (rows,)


def normuon_step_multiplier(v_rows: np.ndarray, sizes: tuple[int, ...]) -> np.ndarray:
    """Relative per-row step multiplier NorMuon applies, from its stored second moment ``normuon_v``.

    The update is ``orth_row / (sqrt(v_row) + eps)``, then each matrix is rescaled to its previous Frobenius
    norm (``normuon_normalize_``). If the rows of the orthogonalised update have equal norms, the net factor on
    row ``j`` is ``inv_j / rms(inv)`` with ``inv = 1 / (sqrt(v) + eps)``, taken over the rows of the same
    matrix block. 1.0 is the block average; the value is a ratio, not a learning rate. Rows whose ``v`` is 0
    (never updated) would divide by ``eps`` alone and are returned as NaN.
    """
    v = np.asarray(v_rows, dtype=np.float64).reshape(-1)
    out = np.full(v.shape, np.nan, dtype=np.float64)
    start = 0
    for size in sizes:
        block = v[start:start + size]
        live = block > 0
        if live.any():
            inv = 1.0 / (np.sqrt(block[live]) + NORMUON_EPS)
            rms = math.sqrt(float(np.mean(inv * inv)))
            vals = np.full(block.shape, np.nan, dtype=np.float64)
            vals[live] = inv / rms
            out[start:start + size] = vals
        start += size
    return out


def _stats(arr: np.ndarray) -> dict[str, Any]:
    a = np.asarray(arr, dtype=np.float64).reshape(-1)
    a = a[np.isfinite(a)]
    if a.size == 0:
        return {"min": None, "p05": None, "median": None, "p95": None, "max": None}
    q = np.percentile(a, [5, 50, 95])
    return {"min": _sig(a.min()), "p05": _sig(q[0]), "median": _sig(q[1]), "p95": _sig(q[2]), "max": _sig(a.max())}


def optimizer_overlay(ckpt: dict[str, Any], arch: dict[str, int] | None = None) -> tuple[dict[str, Any], np.ndarray | None]:
    """Summarise the optimizer state of one training state: ``(summary, per-neuron float16 array or None)``.

    Muon-handled tensors store ``momentum_buffer`` (same shape as the weight) and, with NorMuon, ``normuon_v``
    of shape ``[rows, 1]``: one second moment per *output row*. For ``gate_up_proj`` those rows are the gate and
    up rows of the SwiGLU neurons, so each neuron gets two multipliers (the returned array, ``[layers, neurons,
    2]``, NaN where a row was never updated). For ``qkv_proj`` the rows are head dimensions, summarised per
    head; for ``o_proj`` and ``down_proj`` the rows are residual-stream dimensions, summarised per tensor only.
    AdamW-handled tensors (embedding, norm gains, scalars) store ``exp_avg`` / ``exp_avg_sq``.
    Each tensor is read once; nothing else of the state is touched.
    """
    import torch  # noqa: PLC0415

    opt_sd = ckpt.get("optimizer_state_dict")
    model_sd = ckpt.get("model_state_dict") or ckpt.get("model")
    if not isinstance(opt_sd, dict) or not isinstance(model_sd, dict):
        return _not_recorded("the file has no optimizer_state_dict (weights only)"), None
    options = dict(opt_sd.get("optimizer_options") or {})
    mapping = map_optimizer_params(model_sd, opt_sd)
    if mapping is None:
        return {"status": "mapping_failed",
                "reason": "optimizer state entries could not be matched to parameter names by order and shape"}, None
    state = opt_sd["state"]
    if arch is None:
        import extractor  # noqa: PLC0415

        arch = {"num_layers": extractor.NUM_LAYERS, "intermediate_size": extractor.INTERMEDIATE_SIZE,
                "num_q_heads": extractor.NUM_Q_HEADS, "num_kv_heads": extractor.NUM_KV_HEADS,
                "head_dim": extractor.HEAD_DIM}
    n_layers, n_neurons = int(arch["num_layers"]), int(arch["intermediate_size"])
    neuron = np.full((n_layers, n_neurons, 2), np.nan, dtype=np.float32)
    have_neuron = False
    tensors: list[dict[str, Any]] = []
    layers: dict[int, dict[str, Any]] = {}
    embed_zero_rows: list[int] | None = None
    embed_zero_count: int | None = None

    for item in mapping:
        entry = state[item["index"]]
        layer, role = _role_of(item["name"])
        rec: dict[str, Any] = {"name": item["name"], "layer": layer, "role": role, "kind": item["kind"],
                               "shape": item["shape"]}
        if item["kind"] == "muon":
            mom = entry["momentum_buffer"].detach().to(torch.float32)
            norm = float(torch.linalg.vector_norm(mom))
            rec["momentum_norm"] = _sig(norm)
            rec["momentum_rms"] = _sig(norm / math.sqrt(max(1, mom.numel())))
            del mom
            v_t = entry.get("normuon_v")
            if v_t is not None:
                v = v_t.detach().to(torch.float32).reshape(-1).numpy().astype(np.float64)
                sizes = _split_sizes(role, v.shape[0], arch)
                mult = normuon_step_multiplier(v, sizes)
                rec["normuon_v"] = _stats(v)
                rec["step_mult"] = _stats(mult)
                rec["rows_never_updated"] = int((v <= 0).sum())
                rec["blocks"] = list(sizes)
                lay = layers.setdefault(layer, {}) if layer is not None else None
                if lay is not None and role == "gate_up_proj" and len(sizes) == 2 and sizes[0] == n_neurons and layer < n_layers:
                    neuron[layer, :, 0] = mult[:n_neurons]
                    neuron[layer, :, 1] = mult[n_neurons:]
                    have_neuron = True
                elif lay is not None and role in ("gate_proj", "up_proj") and v.shape[0] == n_neurons and layer < n_layers:
                    neuron[layer, :, 0 if role == "gate_proj" else 1] = mult
                    have_neuron = True
                elif lay is not None and role == "qkv_proj" and len(sizes) == 3:
                    hd, nq, nkv = arch["head_dim"], arch["num_q_heads"], arch["num_kv_heads"]
                    with np.errstate(invalid="ignore"):
                        lay["q_mult"] = [_r(x, 4) for x in np.nanmean(mult[:sizes[0]].reshape(nq, hd), axis=1)]
                        lay["k_mult"] = [_r(x, 4) for x in np.nanmean(mult[sizes[0]:sizes[0] + sizes[1]].reshape(nkv, hd), axis=1)]
                        lay["v_mult"] = [_r(x, 4) for x in np.nanmean(mult[sizes[0] + sizes[1]:].reshape(nkv, hd), axis=1)]
        else:
            m1 = entry["exp_avg"].detach().to(torch.float32)
            rec["exp_avg_norm"] = _sig(float(torch.linalg.vector_norm(m1)))
            del m1
            v2 = entry["exp_avg_sq"].detach().to(torch.float32)
            rec["exp_avg_sq"] = {
                "mean": _sig(float(v2.mean())), "max": _sig(float(v2.max())),
                "rms_grad": _sig(math.sqrt(max(0.0, float(v2.mean())))),
                "zero_frac": _r(float((v2 == 0).float().mean()), 6),
            }
            step = entry.get("step")
            if step is not None:
                rec["adam_step"] = int(step)
            if role == "embed_tokens" and v2.ndim == 2:
                zero_rows = torch.nonzero(v2.sum(dim=1) == 0).reshape(-1)
                embed_zero_count = int(zero_rows.numel())
                embed_zero_rows = [int(i) for i in zero_rows[:512].tolist()]
            del v2
        tensors.append(rec)

    for rec in tensors:
        if rec["layer"] is None or rec["kind"] != "muon":
            continue
        lay = layers.setdefault(rec["layer"], {})
        lay.setdefault("momentum_norm", {})[rec["role"]] = rec["momentum_norm"]
    if have_neuron:
        for l in range(n_layers):
            row = neuron[l]
            if np.isfinite(row).any():
                geo = np.sqrt(row[:, 0].astype(np.float64) * row[:, 1].astype(np.float64))
                layers.setdefault(l, {})["neuron_step_mult"] = _stats(geo)
    all_geo = np.sqrt(neuron[:, :, 0].astype(np.float64) * neuron[:, :, 1].astype(np.float64)) if have_neuron else None
    groups = []
    for g in opt_sd.get("param_groups") or []:
        groups.append({k: (list(v) if isinstance(v, tuple) else v) for k, v in g.items()
                       if k in ("use_muon", "lr", "muon_lr", "weight_decay", "momentum", "nesterov", "ns_steps", "betas", "eps")}
                      | {"params": len(g.get("params") or [])})
    summary: dict[str, Any] = {
        "status": "ok",
        "kind": "measured",
        "optimizer_options": {k: (v if isinstance(v, (bool, int, float, str)) or v is None else str(v)) for k, v in options.items()},
        "normuon": bool(options.get("normuon")),
        "param_groups": groups,
        "state_step": ckpt.get("step"),
        "state_tokens_seen": ckpt.get("tokens_seen"),
        "tensors": tensors,
        "layers": [dict(layer=l, **layers[l]) for l in sorted(k for k in layers if k is not None)],
        "neuron_field": {
            "available": bool(have_neuron),
            "channels": ["gate_row_step_mult", "up_row_step_mult"],
            "lens_value": "sqrt(gate multiplier * up multiplier)",
            "stats": _stats(all_geo) if all_geo is not None else None,
            "definition": (
                "NorMuon relative step multiplier: (1/(sqrt(normuon_v)+eps)) / rms over the rows of the same matrix "
                "block. Exact when the orthogonalised update has equal row norms; 1.0 = block average."
            ),
        },
        "embedding_rows_never_updated": {"count": embed_zero_count, "ids": embed_zero_rows,
                                         "definition": "embedding rows whose AdamW exp_avg_sq is all zero"},
    }
    return summary, (neuron.astype("<f2") if have_neuron else None)


def fp8_state_facts(ckpt: dict[str, Any]) -> dict[str, Any]:
    """What a training state records about FP8: its run_config flags, and whether any scale / amax tensor is stored."""
    hits: list[str] = []
    for container_name in ("model_state_dict", "optimizer_state_dict", "extra"):
        container = ckpt.get(container_name)
        stack: list[tuple[str, Any]] = [(container_name, container)]
        while stack:
            prefix, node = stack.pop()
            if isinstance(node, dict):
                for key, value in node.items():
                    label = f"{prefix}.{key}"
                    low = str(key).lower()
                    if hasattr(value, "shape") and ("amax" in low or "fp8" in low or "_sw_buf" in low or "scale" in low):
                        hits.append(label)
                    elif isinstance(value, dict) and container_name != "optimizer_state_dict":
                        stack.append((label, value))
    run_config = ((ckpt.get("extra") or {}).get("run_config") or {})
    lowprec = dict(run_config.get("lowprec_opts") or {})
    return {
        "scale_tensors_stored": sorted(hits)[:64],
        "scales_stored": bool(hits),
        "lowprec_opts": {k: v for k, v in lowprec.items() if isinstance(v, (bool, int, float, str))},
        "fp8": {k: v for k, v in (run_config.get("fp8") or {}).items() if isinstance(v, (bool, int, float, str))},
        "fim_rate": (run_config.get("data_order") or {}).get("fim_rate"),
        "run_id": (ckpt.get("extra") or {}).get("run_id"),
    }


FP8_STRUCTURAL = {
    "kind": "structural",
    "scales_stored": False,
    "source": "orrery/lowprec_training.py (_compute_fp8_weight_scale, OrreryFP8Linear)",
    "note": (
        "With --ocp-fp8-recipe tensorwise each FP8 matmul computes one scale per tensor on the fly: "
        "scale = amax(|x|) / fp8_max, with fp8_max = 448 for the forward E4M3 operands and 57344 for the backward "
        "E5M2 gradient. The cached weight scales are module buffers registered with persistent=False, so no "
        "scale and no amax history is written to a training state. There is nothing per tensor to show; the "
        "panel shows the precision regime of each snapshot instead."
    ),
    "forward_dtype": "float8_e4m3fn (max 448)",
    "backward_dtype": "float8_e5m2 (max 57344)",
}


# ---------------------------------------------------------------------------------------------------------
# Schedule (structural curve from the run config + measured lr_mult records)
# ---------------------------------------------------------------------------------------------------------
def lr_mult_at(pos: int, cfg: dict[str, Any]) -> float:
    """``orrery.train_lm.LRSchedule.__call__`` for a token-keyed schedule described by ``cfg``."""
    unit = max(1, int(cfg["unit_tokens"]))
    warmup = int(cfg["warmup_tokens"])
    total = int(cfg["total_tokens"])
    stable_end = int(cfg["stable_end_tokens"])
    floor = float(cfg["min_lr_ratio"])
    if pos < warmup:
        return min(1.0, (pos + unit) / max(unit, warmup))
    if cfg["kind"] == "wsd":
        if pos < stable_end:
            return 1.0
        prog = min(1.0, (pos - stable_end) / max(1, total - stable_end))
        return floor + (1.0 - floor) * (1.0 - prog)
    prog = min(1.0, (pos - warmup) / max(1, total - warmup))
    return floor + (1.0 - floor) * 0.5 * (1.0 + math.cos(math.pi * prog))


def schedule_config(run_config: dict[str, Any]) -> dict[str, Any] | None:
    """Token-keyed schedule constants from a ``run_start`` ``run_config`` (None when it has no token schedule)."""
    kind = run_config.get("schedule")
    total = run_config.get("total_tokens")
    if kind not in ("wsd", "cosine") or not total:
        return None
    try:
        unit = int(run_config["seq_len"]) * int(run_config["batch_size"]) * int(run_config.get("grad_accum") or 1)
    except (KeyError, TypeError, ValueError):
        return None
    total = int(total)
    warmup_tokens = run_config.get("warmup_tokens")
    warmup = int(warmup_tokens) if warmup_tokens is not None else int(run_config.get("warmup") or 0) * unit
    decay_frac = float(run_config.get("decay_frac") if run_config.get("decay_frac") is not None else 0.15)
    min_ratio = run_config.get("min_lr_ratio")
    min_ratio = float(min_ratio) if min_ratio is not None else (0.0 if kind == "wsd" else 0.1)
    decay = 0 if decay_frac == 0.0 else max(unit, int(round(total * decay_frac)))
    lowprec = run_config.get("lowprec_opts") or {}
    fp8_on = bool(lowprec.get("ocp_fp8_linear"))
    fp8_frac = float(lowprec.get("fp8_decay_to_bf16_frac") or 0.0)
    fp8_switch = None
    if fp8_on and fp8_frac > 0.0:
        fp8_switch = 0 if fp8_frac >= 1.0 else int(math.floor((1.0 - fp8_frac) * total))
    return {
        "kind": kind,
        "total_tokens": total,
        "unit_tokens": unit,
        "warmup_steps": int(run_config.get("warmup") or 0),
        "warmup_tokens": warmup,
        "stable_end_tokens": max(warmup, total - decay),
        "decay_frac": decay_frac,
        "min_lr_ratio": min_ratio,
        "base_lr": {"muon": run_config.get("muon_lr"), "adam": run_config.get("adam_lr")},
        "optimizer": run_config.get("optimizer"),
        "normuon": bool((run_config.get("optim_opts") or {}).get("normuon")),
        "fp8": {
            "ocp_fp8_linear": fp8_on,
            "recipe": lowprec.get("ocp_fp8_recipe") if fp8_on else None,
            "decay_to_bf16_frac": fp8_frac,
            "switch_tokens": fp8_switch,
            "sr_bf16_weights": bool(lowprec.get("sr_bf16_weights")),
        },
    }


def _thin(points: list[list[float]], cap: int) -> list[list[float]]:
    """Keep every point where the multiplier changes and an even stride of the flat stretches (at most ~cap)."""
    if len(points) <= cap:
        return points
    stride = max(1, len(points) // cap)
    out: list[list[float]] = []
    for i, p in enumerate(points):
        changed = i == 0 or i == len(points) - 1 or p[1] != points[i - 1][1] or p[1] != points[i + 1][1]
        if changed or i % stride == 0:
            out.append(p)
    if len(out) > cap * 3:
        step = max(1, len(out) // (cap * 3))
        out = out[::step] + [out[-1]]
    return out


def _read_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    try:
        with path.open("r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                try:
                    rec = json.loads(line)
                except ValueError:
                    continue
                if isinstance(rec, dict):
                    yield rec
    except OSError:
        return


def schedule_overlay(run_dir: Path, *, max_points: int = 400) -> dict[str, Any]:
    """The configured LR schedule and every recorded ``lr_mult``, keyed on global tokens (files are only read).

    Config: the last ``run_start`` of ``metrics.jsonl``. Recorded local points: ``diloco_sync`` records
    (``global_tokens_seen``, ``lr_mult``). Recorded cloud points: ``train`` records of
    ``cloud_relay/cloud_metrics.jsonl`` (``tokens`` is already global there).
    """
    run_dir = Path(run_dir)
    run_starts: list[dict[str, Any]] = []
    local: list[list[float]] = []
    for rec in _read_jsonl(run_dir / "metrics.jsonl"):
        ev = rec.get("event")
        if ev == "run_start" and isinstance(rec.get("run_config"), dict):
            run_starts.append(rec)
        elif ev == "diloco_sync" and rec.get("global_tokens_seen") and isinstance(rec.get("lr_mult"), (int, float)):
            local.append([int(rec["global_tokens_seen"]), float(rec["lr_mult"])])
    cloud: list[list[float]] = []
    for rec in _read_jsonl(run_dir / "cloud_relay" / "cloud_metrics.jsonl"):
        if rec.get("event") == "train" and rec.get("tokens") and isinstance(rec.get("lr_mult"), (int, float)):
            cloud.append([int(rec["tokens"]), float(rec["lr_mult"])])
    local.sort()
    cloud.sort()
    recorded = {
        "local": {"source": "metrics.jsonl diloco_sync", "count": len(local), "points": _thin(local, max_points)},
        "cloud": {"source": "cloud_relay/cloud_metrics.jsonl train", "count": len(cloud), "points": _thin(cloud, max_points)},
    }
    cfg = schedule_config(run_starts[-1]["run_config"]) if run_starts else None
    last = run_starts[-1] if run_starts else {}
    last_rc = last.get("run_config") or {}
    mc = last_rc.get("model_config")
    run_facts = {
        "run_id": last.get("run_id"),
        "seq_len": last_rc.get("seq_len"),
        "model_config": {k: mc.get(k) for k in MODEL_CONFIG_KEYS if k in mc} if isinstance(mc, dict) else None,
    }
    if cfg is None:
        return {"status": "not_recorded", "reason": "metrics.jsonl has no run_start record with a token-keyed schedule",
                "recorded": recorded, "_all": {"local": local, "cloud": cloud}, "_run": run_facts}
    total, warm, stable = cfg["total_tokens"], cfg["warmup_tokens"], cfg["stable_end_tokens"]
    xs = sorted({0, warm, stable, total, *[int(warm * i / 8) for i in range(9)],
                 *[int(stable + (total - stable) * i / 8) for i in range(9)]})
    curve = [[x, _r(lr_mult_at(min(x, total), cfg), 6)] for x in xs]
    return {
        "status": "ok",
        "kind": "structural curve, measured points",
        "config": cfg,
        "config_source": f"metrics.jsonl run_start {run_starts[-1].get('run_id')} ({len(run_starts)} run_start records)",
        "curve": curve,
        "recorded": recorded,
        "_all": {"local": local, "cloud": cloud},
        "_run": run_facts,
    }


def lr_at_tokens(points: list[list[float]], tokens: int, *, max_gap: int) -> dict[str, Any] | None:
    """The recorded ``lr_mult`` at or just before ``tokens`` (within ``max_gap`` tokens), else None."""
    best = None
    for tok, mult in points:
        if tok <= tokens:
            best = (tok, mult)
        else:
            break
    if best is None or tokens - best[0] > max_gap:
        return None
    return {"lr_mult": best[1], "at_tokens": int(best[0]), "gap_tokens": int(tokens - best[0])}


def precision_regime(global_tokens: int, cfg: dict[str, Any] | None) -> dict[str, Any]:
    """FP8 or BF16 for a snapshot, from the configured switch point (structural)."""
    if cfg is None:
        return _not_recorded("no run_start record: the precision configuration of the run is unknown")
    fp8 = cfg["fp8"]
    if not fp8["ocp_fp8_linear"]:
        regime = "bf16"
        why = "run_config has ocp_fp8_linear = false"
    elif fp8["switch_tokens"] is None:
        regime = "fp8"
        why = "FP8 linears with no scheduled switch (fp8_decay_to_bf16_frac = 0)"
    elif int(global_tokens) >= int(fp8["switch_tokens"]):
        regime = "bf16"
        why = f"at or after the configured switch at {fp8['switch_tokens']:,} tokens"
    else:
        regime = "fp8"
        why = f"before the configured switch at {fp8['switch_tokens']:,} tokens"
    return {"status": "ok", "kind": "structural", "regime": regime, "reason": why, "recipe": fp8["recipe"],
            "switch_tokens": fp8["switch_tokens"]}


# ---------------------------------------------------------------------------------------------------------
# Benchmark receipts (measured: orrery/quality_baseline.py `<label>.baseline.json`)
# ---------------------------------------------------------------------------------------------------------
def summarise_receipt(doc: dict[str, Any], file_name: str) -> dict[str, Any] | None:
    """The fields of one quality-baseline receipt the panel shows; None for another schema."""
    if not isinstance(doc, dict) or doc.get("schema") != BASELINE_SCHEMA:
        return None
    ckpt = doc.get("checkpoint") or {}
    shas = sorted({str(v).lower() for v in (ckpt.get("weights_sha256") or {}).values() if _HEX64_RE.fullmatch(str(v).lower())})
    anchor = doc.get("anchor") or {}
    total = anchor.get("total") or {}
    suites = []
    p1 = doc.get("pass_at_1") or {}
    for name, s in (p1.get("suites") or {}).items():
        if not isinstance(s, dict):
            continue
        rate = s.get("pass_at_1") if isinstance(s.get("pass_at_1"), dict) else {}
        stop = s.get("stop_behavior") if isinstance(s.get("stop_behavior"), dict) else {}
        rep = s.get("repetition") if isinstance(s.get("repetition"), dict) else {}
        suites.append({
            "suite": str(name),
            "language": s.get("language"),
            "status": s.get("status"),
            "valid": s.get("valid") if isinstance(s.get("valid"), bool) else None,
            "validity_reason": s.get("validity_reason"),
            "controls": s.get("controls"),
            "passed": rate.get("passed"), "n": rate.get("n"), "rate": rate.get("rate"),
            "ci_lo": rate.get("ci_lo"), "ci_hi": rate.get("ci_hi"),
            "repetition_rate": rep.get("rate"), "rep4_mean": rep.get("rep4_mean"),
            "eos_rate": stop.get("eos_rate"), "stop_string_rate": stop.get("stop_string_rate"),
            "output_limit_rate": stop.get("output_limit_rate"), "immediate_eos": stop.get("immediate_eos"),
            "ended_by": stop.get("ended_by") if isinstance(stop.get("ended_by"), dict) else None,
        })
    progress = ckpt.get("training_progress") or {}
    return {
        "file": file_name,
        "label": ckpt.get("label"),
        "weights_sha256": shas,
        "step": progress.get("step"),
        "global_tokens": progress.get("global_tokens"),
        "created_utc": doc.get("created_utc"),
        "mode": doc.get("mode"),
        "device": (doc.get("environment") or {}).get("device"),
        "dtype": (doc.get("environment") or {}).get("dtype"),
        "anchor": {
            "bpb": total.get("bpb"), "macro_bpb": total.get("macro_bpb"),
            "languages_scored": total.get("languages_scored"), "scored_tokens": total.get("scored_tokens"),
            "anchor_id": anchor.get("anchor_id"),
        } if total else None,
        "max_new_tokens": p1.get("max_new_tokens"),
        "valid_suites": p1.get("valid_suites"),
        "suites": suites,
    }


def load_receipts(baseline_dir: Path | None) -> list[dict[str, Any]]:
    """Every ``*.baseline.json`` of ``baseline_dir`` (not recursive), newest first; unreadable files are skipped."""
    if baseline_dir is None or not Path(baseline_dir).is_dir():
        return []
    out: list[dict[str, Any]] = []
    for path in sorted(Path(baseline_dir).glob("*.baseline.json"), key=lambda p: p.stat().st_mtime, reverse=True):
        try:
            doc = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        summary = summarise_receipt(doc, path.name)
        if summary is not None:
            out.append(summary)
    return out


def match_receipt(entry: dict[str, Any], sidecar: dict[str, Any] | None, receipts: list[dict[str, Any]]) -> dict[str, Any]:
    """The receipt of a snapshot: by weights SHA-256 first, else by checkpoint label.

    SHA-256: the snapshot's ``identity.weight_sha256`` (HF cloud snapshots) or the ``weights_sha256`` recorded
    in its overlay sidecar (hash of the weight file the overlay was extracted from) equals one of the receipt's
    ``checkpoint.weights_sha256`` values. Label: the receipt's ``checkpoint.label`` equals the snapshot's
    ``tag`` (the export directory name). A label match is weaker and is reported as such.
    """
    if not receipts:
        return {"status": "no_receipts", "reason": "no quality-baseline receipt has been supplied (--baseline-dir)"}
    shas = set()
    ident = entry.get("identity") if isinstance(entry.get("identity"), dict) else {}
    for cand in (ident.get("weight_sha256"), (sidecar or {}).get("weights_sha256")):
        if isinstance(cand, str) and _HEX64_RE.fullmatch(cand.lower()):
            shas.add(cand.lower())
    for rec in receipts:
        if shas & set(rec.get("weights_sha256") or []):
            return {"status": "ok", "kind": "measured", "matched_by": "sha256", "receipt": rec}
    tag = str(entry.get("tag") or "")
    for rec in receipts:
        if tag and rec.get("label") == tag:
            return {"status": "ok", "kind": "measured", "matched_by": "label", "receipt": rec}
    return {"status": "no_receipt_for_snapshot",
            "reason": f"{len(receipts)} receipt(s) loaded, none matches this snapshot's weights SHA-256 or label"}


# ---------------------------------------------------------------------------------------------------------
# Extraction (writes sidecars)
# ---------------------------------------------------------------------------------------------------------
def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _atomic_write(path: Path, data: bytes) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)


def state_consistency(ckpt: dict[str, Any], snap_doc: dict[str, Any]) -> dict[str, Any]:
    """Largest gap between a training state's norm gains / value lambdas and the snapshot's recorded ones."""
    model_sd = {_clean_key(k): v for k, v in (ckpt.get("model_state_dict") or {}).items()}
    diffs: list[float] = []
    gs = snap_doc.get("global_stats") or {}
    if "model.norm.weight" in model_sd and gs.get("final_norm_mean") is not None:
        diffs.append(abs(float(model_sd["model.norm.weight"].float().mean()) - float(gs["final_norm_mean"])))
    for lay in snap_doc.get("layers") or []:
        l = lay.get("layer")
        for key, field in ((f"model.trunk.{l}.attn_norm.weight", "attn_norm_mean"),
                           (f"model.trunk.{l}.ffn_norm.weight", "ffn_norm_mean"),
                           (f"model.trunk.{l}.mixer.value_lam", "value_lam")):
            if key in model_sd and lay.get(field) is not None:
                diffs.append(abs(float(model_sd[key].float().mean()) - float(lay[field])))
    if not diffs:
        return {"compared": 0, "max_abs_diff": None, "consistent": None}
    worst = max(diffs)
    return {"compared": len(diffs), "max_abs_diff": _r(worst, 6), "consistent": bool(worst <= 5e-3)}


def find_snapshots_for_state(ckpt: dict[str, Any], entries: list[dict[str, Any]], handoff: dict[str, Any] | None) -> tuple[list[str], str | None]:
    """Snapshot ids a training state belongs to, and how they were found.

    ``handoff+tokens``: a cloud state counts tokens from the hand-off, so ``handoff global_tokens + tokens_seen``
    equals the snapshot's ``global_tokens`` (an export and the cloud pull of the same checkpoint both match).
    ``step``: a local state's step equals the snapshot's step. ``handoff+step``: the same for cloud steps.
    """
    step = ckpt.get("step")
    tokens = ckpt.get("tokens_seen")
    h_tok = int((handoff or {}).get("global_tokens") or 0)
    h_step = int((handoff or {}).get("step") or 0)
    if handoff and isinstance(tokens, int):
        ids = [str(e["id"]) for e in entries
               if e.get("kind") in ("hf_cloud", "export") and int(e.get("global_tokens") or -1) == h_tok + tokens]
        if ids:
            return ids, "handoff+tokens"
    if isinstance(step, int):
        ids = [str(e["id"]) for e in entries if e.get("kind") != "hf_cloud" and e.get("step") == step]
        if ids:
            return ids, "step"
        if handoff:
            ids = [str(e["id"]) for e in entries if e.get("kind") == "hf_cloud" and e.get("step") == h_step + step]
            if ids:
                return ids, "handoff+step"
    return [], None


def sync_overlays(
    run_dir: Path,
    *,
    out_dir: Path | None = None,
    tok_dir: Path | None = None,
    histogram_path: Path | None = None,
    fim_rate: float = 0.0,
    top_k: int = DEFAULT_TOP_K,
    train_states: list[tuple[str | None, Path]] | None = None,
    only: set[str] | None = None,
    force: bool = False,
    hash_weights: bool = True,
    log=print,
) -> dict[str, Any]:
    """Write the overlay sidecar of every snapshot whose checkpoint is on disk (and whose sidecar is missing).

    ``run_dir`` is where checkpoints are *read* (never written); sidecars go to ``<out_dir>/overlays`` and the
    snapshot list is ``<out_dir>/snapshots/index.json`` (``out_dir`` defaults to ``<run_dir>/neural_map``).
    ``train_states`` is a list of ``(snapshot id or None, path)``; an entry without an id is matched by step or
    by hand-off tokens. A live ``state.step*.pt`` checkpoint is its own training state.
    """
    import extractor  # noqa: PLC0415
    import torch  # noqa: PLC0415

    run_dir = Path(run_dir).resolve()
    nm_dir = Path(out_dir).resolve() if out_dir is not None else run_dir / "neural_map"
    snap_dir = nm_dir / "snapshots"
    ov_dir = nm_dir / "overlays"
    idx_path = snap_dir / "index.json"
    if not idx_path.is_file():
        return {"written": [], "error": "no snapshots/index.json"}
    entries = json.loads(idx_path.read_text(encoding="utf-8")).get("snapshots") or []
    ov_dir.mkdir(parents=True, exist_ok=True)
    sources = {s["id"]: s for s in extractor.discover_sources(run_dir)}

    handoff = None
    hp = run_dir / "cloud_relay" / "handoff_receipt.json"
    if hp.is_file():
        try:
            handoff = json.loads(hp.read_text(encoding="utf-8"))
        except ValueError:
            handoff = None

    histogram = None
    hist_info: dict[str, Any] | None = None
    if histogram_path is not None and Path(histogram_path).is_file():
        histogram = np.load(str(histogram_path), allow_pickle=False)
        hist_info = {"file": Path(histogram_path).name, "parent": Path(histogram_path).parent.name,
                     "sha256": _sha256_file(Path(histogram_path)), "total_tokens": int(np.asarray(histogram).sum())}
    basis_path = nm_dir / "semantic_basis.npy"
    basis = np.load(basis_path).astype(np.float32) if basis_path.is_file() else None
    emb_tokens = extractor.select_embedding_tokens(Path(tok_dir)) if tok_dir is not None else None

    # Resolve supplied training states to snapshot ids (each is opened once here only when it has no id).
    state_for: dict[str, tuple[Path, str]] = {}
    for sid, path in train_states or []:
        path = Path(path)
        if sid is not None:
            state_for[sid] = (path, "explicit")
            continue
        ck = torch.load(str(path), map_location="cpu", mmap=True, weights_only=True)
        ids, how = find_snapshots_for_state(ck, entries, handoff)
        del ck
        gc.collect()
        if not ids:
            log(f"[overlays] {path.name}: no snapshot matches this training state; skipped")
        for found in ids:
            state_for.setdefault(found, (path, str(how)))

    written: list[str] = []
    for entry in entries:
        sid = str(entry.get("id") or "")
        if not _SAFE_ID_RE.fullmatch(sid) or (only and sid not in only):
            continue
        jpath = ov_dir / f"{sid}.json"
        src = sources.get(sid)
        has_weights = src is not None and Path(src["path"]).is_file()
        state_path, state_how = state_for.get(sid, (None, None))
        if state_path is None and has_weights and Path(src["path"]).suffix == ".pt":
            state_path, state_how = Path(src["path"]), "checkpoint file"
        if jpath.is_file() and not force:
            continue
        if not has_weights and state_path is None:
            continue
        t0 = time.perf_counter()
        doc: dict[str, Any] = {
            "schema": OVERLAY_SCHEMA, "id": sid, "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "weights_sha256": None,
        }
        snap_doc: dict[str, Any] = {}
        try:
            snap_doc = json.loads((snap_dir / f"{sid}.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            pass

        # --- under-trained tokens ---
        if not has_weights:
            doc["undertrained"] = _not_recorded("the checkpoint weights of this snapshot are no longer on disk")
        elif histogram is None:
            doc["undertrained"] = _not_recorded("no token histogram was supplied (--token-histogram)")
        elif basis is None or emb_tokens is None:
            doc["undertrained"] = _not_recorded("semantic_basis.npy or the tokenizer directory is missing")
        else:
            wpath = Path(src["path"])
            if hash_weights and wpath.suffix == ".safetensors":
                doc["weights_sha256"] = _sha256_file(wpath)
                cfg_path = wpath.parent / "config.json"
                if cfg_path.is_file() and not (ov_dir / "model_config.json").is_file():
                    try:
                        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
                        kept = {k: cfg.get(k) for k in MODEL_CONFIG_KEYS if k in cfg}
                        _atomic_write(ov_dir / "model_config.json", json.dumps(
                            {"source": f"{src['tag']} config.json", "config": kept}, indent=1).encode("utf-8"))
                    except ValueError:
                        pass
            with extractor.CheckpointReader(wpath) as rdr:
                emb = rdr.get("model.embed_tokens.weight")
                tids = torch.tensor([t["id"] for t in emb_tokens], dtype=torch.long)
                # Same scale as extract_snapshot: 95th percentile of |coords| over the base's token selection.
                scale = float(torch.quantile((emb[tids] @ torch.from_numpy(basis)).abs(), 0.95).clamp(min=1e-6))
                emb_np = emb.numpy()
                first = undertrained_overlay(emb_np, histogram, fim_rate=fim_rate, top_k=top_k)
                ids = [m["id"] for m in first.get("markers") or []]
                ut = undertrained_overlay(emb_np, histogram, fim_rate=fim_rate, top_k=top_k, basis=basis,
                                          coord_scale=scale, texts=token_texts(tok_dir, ids))
                del emb, emb_np
            if ut.get("status") == "ok":
                ut["histogram"] = hist_info
                base_ids = {int(t["id"]) for t in emb_tokens}
                ut["markers_on_base_selection"] = sum(1 for m in ut["markers"] if m["id"] in base_ids)
            doc["undertrained"] = ut

        # --- optimizer state + FP8 facts of the state ---
        if state_path is None:
            doc["optimizer"] = _not_recorded("no optimizer state for this snapshot (HF weights only, no training state supplied)")
            doc["fp8_state"] = _not_recorded("no training state for this snapshot")
        else:
            ck = torch.load(str(state_path), map_location="cpu", mmap=True, weights_only=True)
            try:
                check = state_consistency(ck, snap_doc)
                if check["consistent"] is False:
                    doc["optimizer"] = {"status": "state_mismatch", "check": check,
                                        "reason": "the supplied training state's weights do not match this snapshot"}
                    doc["fp8_state"] = _not_recorded("the supplied training state does not match this snapshot")
                else:
                    summary, neuron = optimizer_overlay(ck)
                    summary["state_file"] = Path(state_path).name
                    summary["matched_by"] = state_how
                    summary["weights_check"] = check
                    if neuron is not None:
                        _atomic_write(ov_dir / f"{sid}{OPT_BIN_SUFFIX}", neuron.tobytes())
                        summary["neuron_field"]["file"] = f"{sid}{OPT_BIN_SUFFIX}"
                        summary["neuron_field"]["shape"] = list(neuron.shape)
                    doc["optimizer"] = summary
                    facts = fp8_state_facts(ck)
                    facts["status"] = "ok"
                    facts["kind"] = "measured"
                    doc["fp8_state"] = facts
            finally:
                del ck
                gc.collect()
        doc["extract_wall_s"] = round(time.perf_counter() - t0, 2)
        _atomic_write(jpath, json.dumps(doc, separators=(",", ":")).encode("utf-8"))
        written.append(sid)
        ut = doc["undertrained"]
        log(f"[overlays] {sid}: undertrained={ut.get('never_trained_count', ut.get('status'))} "
            f"optimizer={doc['optimizer'].get('status')} in {doc['extract_wall_s']}s")
    return {"written": written, "overlay_dir": str(ov_dir)}


# ---------------------------------------------------------------------------------------------------------
# HTTP (GET only; called by server.py)
# ---------------------------------------------------------------------------------------------------------
_CACHE_LOCK = threading.Lock()
_CACHE: dict[str, tuple[Any, Any]] = {}


def _cached(key: str, stamp: Any, build):
    with _CACHE_LOCK:
        hit = _CACHE.get(key)
        if hit is not None and hit[0] == stamp:
            return hit[1]
    value = build()
    with _CACHE_LOCK:
        _CACHE[key] = (stamp, value)
    return value


def _stamp(*paths: Path) -> tuple:
    out = []
    for p in paths:
        try:
            st = Path(p).stat()
            out.append((str(p), st.st_mtime_ns, st.st_size))
        except OSError:
            out.append((str(p), None, None))
    return tuple(out)


def _json(obj: Any, status: int = 200) -> tuple[int, str, bytes]:
    return status, "application/json; charset=utf-8", json.dumps(obj, separators=(",", ":")).encode("utf-8")


def _schedule_cached(run_dir: Path) -> dict[str, Any]:
    paths = (run_dir / "metrics.jsonl", run_dir / "cloud_relay" / "cloud_metrics.jsonl")
    return _cached(f"schedule:{run_dir}", _stamp(*paths), lambda: schedule_overlay(run_dir))


def _receipts_cached(baseline_dir: Path | None) -> list[dict[str, Any]]:
    if baseline_dir is None or not Path(baseline_dir).is_dir():
        return []
    files = sorted(Path(baseline_dir).glob("*.baseline.json"))
    return _cached(f"receipts:{baseline_dir}", _stamp(*files), lambda: load_receipts(baseline_dir))


def _read_index(run_dir: Path) -> list[dict[str, Any]]:
    try:
        doc = json.loads((Path(run_dir) / "neural_map" / "snapshots" / "index.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    return [e for e in (doc.get("snapshots") or []) if isinstance(e, dict)]


def logged_lr(entry: dict[str, Any], sched: dict[str, Any]) -> tuple[dict[str, Any] | None, int]:
    """The ``lr_mult`` record at or just before a snapshot, and the largest gap that still counts as "at" it.

    Cloud snapshots are looked up in the cloud relay log and local ones in ``metrics.jsonl``; an export on
    either side of the hand-off falls back to the other log. The gap limit is ``LR_MAX_GAP_TOKENS`` or 1% of
    the run, whichever is smaller.
    """
    cfg = sched.get("config")
    tokens = int(entry.get("global_tokens") or 0)
    pts = sched.get("_all") or {}
    max_gap = LR_MAX_GAP_TOKENS
    if cfg is not None:
        max_gap = min(max_gap, max(int(cfg["unit_tokens"]), int(cfg["total_tokens"]) // 100))
    cloud_first = entry.get("kind") == "hf_cloud"
    order = ("cloud", "local") if cloud_first else ("local", "cloud")
    for name in order:
        rec = lr_at_tokens(pts.get(name) or [], tokens, max_gap=max_gap)
        if rec is not None:
            return dict(rec, log=name), max_gap
    return None, max_gap


def run_overlay(run_dir: Path, *, tok_dir: Path | None, baseline_dir: Path | None) -> dict[str, Any]:
    """Run-level overlay document: RoPE spectrum, document mask, schedule, FP8 facts, receipt count.

    The model config is the trainer's own (``run_config.model_config`` of the last ``run_start`` record), else a
    checkpoint ``config.json`` (``load_model_config``). When both exist and disagree on ``intra_doc_mask`` the
    mask block says so in ``checkpoint_config_note``: the run_start record is what training used.
    """
    run_dir = Path(run_dir)
    ov_dir = run_dir / "neural_map" / "overlays"
    full = _schedule_cached(run_dir)
    sched = dict(full)
    sched.pop("_all", None)
    run_facts = sched.pop("_run", None) or {}
    snaps: list[dict[str, Any]] = []
    for entry in _read_index(run_dir):
        rec, _ = logged_lr(entry, full)
        snaps.append({
            "id": entry.get("id"), "label": entry.get("label"), "kind": entry.get("kind"),
            "global_tokens": int(entry.get("global_tokens") or 0),
            "lr_mult": rec["lr_mult"] if rec else None, "at_tokens": rec["at_tokens"] if rec else None,
        })
    sched["snapshots"] = snaps
    ckpt_config, ckpt_source = load_model_config(run_dir, ov_dir)
    trained = run_facts.get("model_config")
    if isinstance(trained, dict) and trained.get("rope_theta") is not None and trained.get("head_dim") is not None:
        config, source = trained, f"metrics.jsonl run_start {run_facts.get('run_id')} model_config"
    else:
        config, source = ckpt_config, ckpt_source
    window = run_facts.get("seq_len") if isinstance(run_facts.get("seq_len"), int) else None
    doc_text = None
    cfg = sched.get("config") or {}
    if isinstance(config, dict) and isinstance(config.get("bos_token_id"), int):
        doc_text = token_texts(tok_dir, [config["bos_token_id"]]).get(config["bos_token_id"])
    structural = structural_overlay(config, source, window=window, doc_start_text=doc_text)
    mask = structural["mask"]
    if (config is not ckpt_config and isinstance(ckpt_config, dict) and mask.get("status") == "ok"
            and bool(ckpt_config.get("intra_doc_mask")) != mask["intra_doc_mask"]):
        mask["checkpoint_config_note"] = (
            f"{ckpt_source} records intra_doc_mask = {str(bool(ckpt_config.get('intra_doc_mask'))).lower()} and "
            f"bos_token_id = {ckpt_config.get('bos_token_id')}; the trainer's run_start record is shown here."
        )
    receipts = _receipts_cached(baseline_dir)
    return {
        "schema": RUN_OVERLAY_SCHEMA,
        "rope": structural["rope"],
        "mask": mask,
        "schedule": sched,
        "fp8": dict(FP8_STRUCTURAL, configured=cfg.get("fp8")),
        "benchmark": {"baseline_dir_configured": baseline_dir is not None, "receipts": len(receipts),
                      "matching": "weights SHA-256 first, else checkpoint label = snapshot tag"},
    }


def snapshot_overlay(run_dir: Path, snap_id: str, *, baseline_dir: Path | None) -> dict[str, Any] | None:
    run_dir = Path(run_dir)
    nm_dir = run_dir / "neural_map"
    entry = next((e for e in _read_index(run_dir) if e.get("id") == snap_id), None)
    if entry is None:
        return None
    sidecar: dict[str, Any] | None = None
    spath = nm_dir / "overlays" / f"{snap_id}.json"
    if spath.is_file():
        try:
            sidecar = json.loads(spath.read_text(encoding="utf-8"))
        except ValueError:
            sidecar = None
    none_yet = "no overlay has been extracted for this snapshot (its checkpoint was not on disk, or overlays.py has not run)"
    out: dict[str, Any] = {
        "schema": OVERLAY_SCHEMA,
        "id": snap_id,
        "undertrained": (sidecar or {}).get("undertrained") or _not_recorded(none_yet),
        "optimizer": (sidecar or {}).get("optimizer") or _not_recorded("no optimizer state for this snapshot"),
        "fp8_state": (sidecar or {}).get("fp8_state") or _not_recorded("no training state for this snapshot"),
    }
    sched = _schedule_cached(run_dir)
    cfg = sched.get("config")
    tokens = int(entry.get("global_tokens") or 0)
    out["precision"] = precision_regime(tokens, cfg)
    rec, max_gap = logged_lr(entry, sched)
    lr: dict[str, Any]
    if rec is None:
        lr = _not_recorded(f"no lr_mult record within {max_gap:,} tokens before this snapshot")
    else:
        lr = dict(rec, status="ok", kind="measured")
        base = (cfg or {}).get("base_lr") or {}
        for name in ("muon", "adam"):
            if isinstance(base.get(name), (int, float)):
                lr[f"{name}_lr"] = _sig(base[name] * rec["lr_mult"], 6)
    if cfg is not None:
        lr["scheduled_lr_mult"] = _r(lr_mult_at(min(tokens, cfg["total_tokens"]), cfg), 6)
    out["lr"] = lr
    out["global_tokens"] = tokens
    out["benchmark"] = match_receipt(entry, sidecar, _receipts_cached(baseline_dir))
    return out


def handle_get(path: str, *, run_dir: Path, tok_dir: Path | None = None,
               baseline_dir: Path | None = None) -> tuple[int, str, bytes] | None:
    """Answer an overlay GET route: ``(status, content type, body)``, or None when the path is not ours."""
    if path == "/overlays.mjs":
        fp = APP_DIR / "overlays.mjs"
        if not fp.is_file():
            return _json({"error": "overlays.mjs missing"}, 404)
        return 200, "application/javascript; charset=utf-8", fp.read_bytes()
    if not path.startswith("/api/overlays/"):
        return None
    rest = path[len("/api/overlays/"):]
    if rest == "run":
        return _json(run_overlay(run_dir, tok_dir=tok_dir, baseline_dir=baseline_dir))
    if rest.startswith("snapshot/"):
        sid = rest[len("snapshot/"):]
        if not _SAFE_ID_RE.fullmatch(sid) or ".." in sid:
            return _json({"error": "bad snapshot id"}, 400)
        doc = snapshot_overlay(run_dir, sid, baseline_dir=baseline_dir)
        return _json(doc) if doc is not None else _json({"error": "snapshot not found"}, 404)
    if rest.startswith("opt/"):
        name = rest[len("opt/"):]
        sid = name[: -len(OPT_BIN_SUFFIX)] if name.endswith(OPT_BIN_SUFFIX) else ""
        root = (Path(run_dir) / "neural_map" / "overlays").resolve()
        fp = (root / f"{sid}{OPT_BIN_SUFFIX}").resolve()
        if not sid or not _SAFE_ID_RE.fullmatch(sid) or ".." in sid or not fp.is_file() or not fp.is_relative_to(root):
            return _json({"error": "no optimizer field for this snapshot"}, 404)
        return 200, "application/octet-stream", fp.read_bytes()
    return _json({"error": f"unknown overlay route {path}"}, 404)


def _parse_state_arg(text: str) -> tuple[str | None, Path]:
    if "=" in text and _SAFE_ID_RE.fullmatch(text.split("=", 1)[0]) and not Path(text).exists():
        sid, path = text.split("=", 1)
        return sid, Path(path)
    return None, Path(text)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Extract Neural Cathedral overlay sidecars (CPU only; checkpoints are only read).")
    ap.add_argument("--run-dir", type=Path, required=True, help="run directory the checkpoints are read from")
    ap.add_argument("--out-dir", type=Path, default=None, help="neural_map directory to write to (default <run-dir>/neural_map)")
    ap.add_argument("--tok-dir", type=Path, default=None)
    ap.add_argument("--token-histogram", type=Path, default=None, help="token_histogram.npy of the training shards")
    ap.add_argument("--fim-rate", type=float, default=0.0, help="FIM rate of the run; > 0 treats ids 10-12 as trained")
    ap.add_argument("--top-k", type=int, default=DEFAULT_TOP_K)
    ap.add_argument("--train-state", action="append", default=[], metavar="[ID=]PATH",
                    help="training_state.pt to read optimizer state from; repeatable; ID is a snapshot id")
    ap.add_argument("--only", action="append", default=[], help="limit to these snapshot ids; repeatable")
    ap.add_argument("--no-hash", action="store_true", help="do not hash safetensors weight files")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args(argv)
    tok_dir = args.tok_dir or (Path(os.environ["ORRERY_TOK_DIR"]) if os.environ.get("ORRERY_TOK_DIR") else None)
    res = sync_overlays(
        args.run_dir, out_dir=args.out_dir, tok_dir=tok_dir, histogram_path=args.token_histogram,
        fim_rate=args.fim_rate, top_k=args.top_k, train_states=[_parse_state_arg(s) for s in args.train_state],
        only=set(args.only) or None, force=args.force, hash_weights=not args.no_hash,
    )
    print(f"OVERLAYS_OK written={len(res.get('written') or [])} {res.get('written')}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
