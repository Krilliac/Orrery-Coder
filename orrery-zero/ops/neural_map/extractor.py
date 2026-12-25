"""CPU-only real-weight neural anatomy & circuit telemetry extractor for Orrery 1B.

Reads Orrery 1B checkpoints (both unfused HF `model.safetensors` exports and fused
live `state.step*.pt` checkpoints via `checkpoint_io.open_state`) with ZERO GPU VRAM usage
(`CUDA_VISIBLE_DEVICES=-1`) and extracts:
  - All 112,640 real SwiGLU MLP neurons (20 layers x 5,632): composite L2 energy,
    gate/up cosine specialization, shared semantic angle, and exact inter-checkpoint
    relative plasticity delta ||W(t) - W(t-1)|| / ||W(t-1)||.
  - All 320 Q-heads + 80 KV-heads: Frobenius norms, effective participation rank,
    QK-norm scales, and per-head delta velocity.
  - Real ResFormer Value-Residual (`value_lam`) skip gains (`1 - value_lam`) from L0 -> L1..L19.
  - Real inter-layer Transformer circuit composition scores (normalized Frobenius
    Q-, K-, and V-composition ||W_{Q/K/V}^{l+1} @ W_O^{l}||_F) + 2-hop induction links
    and their formation deltas across checkpoints.
  - Real 3D PCA token embedding constellation (all special tokens + code/syntax/sampled vocab).
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import re
import struct
import sys
import time
from pathlib import Path
from typing import Any

# Strictly CPU-only BEFORE importing torch (empty string for HIP avoids ROCm 7.x HSA agent.cpp '-1' abort)
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["HIP_VISIBLE_DEVICES"] = ""
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")

import numpy as np
import torch
from safetensors import safe_open

APP_DIR = Path(__file__).resolve().parent
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))
from checkpoint_io import open_state

torch.set_num_threads(4)

RUN_DIR = Path(os.environ.get("ORRERY_RUN_DIR") or Path.cwd())
TOK_DIR = Path(os.environ.get("ORRERY_TOK_DIR") or (RUN_DIR / "tokenizer"))
OUT_DIR = RUN_DIR / "neural_map"
SNAP_DIR = OUT_DIR / "snapshots"
BASIS_PATH = OUT_DIR / "semantic_basis.npy"

NUM_LAYERS = 20
HIDDEN_SIZE = 2048
INTERMEDIATE_SIZE = 5632
NUM_Q_HEADS = 16
NUM_KV_HEADS = 4
HEAD_DIM = 128

# Fallback names for the 40 special ids of tokenizer tok32k_ml_v2 (mirrors orrery/formats.py SPECIAL_TOKENS).
# The tokenizer.json added_tokens, when present, take precedence (see select_embedding_tokens).
SPECIAL_NAMES = {
    0: "<pad>", 1: "<bos>", 2: "<eos>", 3: "<unk>",
    4: "<|im_start|>", 5: "<|im_end|>", 6: "<|system|>", 7: "<|user|>",
    8: "<|assistant|>", 9: "<|tool|>", 10: "<|fim_prefix|>", 11: "<|fim_suffix|>",
    12: "<|fim_middle|>", 13: "<|fim_pad|>", 14: "<|repo_name|>", 15: "<|file_sep|>",
    16: "<tool_call>", 17: "</tool_call>", 18: "<tool_response>", 19: "</tool_response>",
    20: "<think>", 21: "</think>",
}
SPECIAL_NAMES.update({22 + i: f"<|reserved_{i}|>" for i in range(18)})

CODE_KEYWORDS = {
    "def", "class", "return", "import", "from", "async", "await", "if", "else",
    "for", "while", "try", "except", "struct", "impl", "fn", "pub", "let", "mut",
    "const", "template", "typename", "void", "int", "float", "bool", "string",
    "function", "export", "SELECT", "WHERE", "git", "cmake", "pytest", "torch",
    "Error", "Exception", "True", "False", "None", "null", "self", "this",
}


_SAFETENSORS_DTYPES = {
    "F32": torch.float32,
    "F16": torch.float16,
    "BF16": torch.bfloat16,
    "F64": torch.float64,
    "I64": torch.int64,
    "I32": torch.int32,
    "I16": torch.int16,
    "I8": torch.int8,
    "U8": torch.uint8,
    "BOOL": torch.bool,
}


class _BoundedSafetensors:
    """Read-only sequential safetensors reader that never mmaps the file (Windows commit-safe)."""

    def __init__(self, path: Path) -> None:
        self._fp = path.open("rb")
        try:
            hdr_len = struct.unpack("<Q", self._fp.read(8))[0]
            hdr = json.loads(self._fp.read(hdr_len).decode("utf-8"))
            self._data_offset = 8 + hdr_len
            self._index: dict[str, tuple[torch.dtype, list[int], int, int]] = {}
            for k, meta in hdr.items():
                if k == "__metadata__":
                    continue
                dtype = _SAFETENSORS_DTYPES[meta["dtype"]]
                start, end = meta["data_offsets"]
                self._index[k] = (dtype, list(meta["shape"]), int(start), int(end))
        except BaseException:
            self._fp.close()
            raise

    def keys(self) -> list[str]:
        return list(self._index.keys())

    def get_tensor(self, key: str) -> torch.Tensor:
        dtype, shape, start, end = self._index[key]
        self._fp.seek(self._data_offset + start)
        raw = bytearray(self._fp.read(end - start))
        if not raw:
            return torch.empty(shape, dtype=dtype)
        return torch.frombuffer(raw, dtype=dtype).reshape(shape)

    def close(self) -> None:
        if self._fp is not None:
            self._fp.close()
            self._fp = None


class _BoundedShardedSafetensors:
    """Read-only sharded safetensors reader (model.safetensors.index.json) keeping <=1 shard file open without mmap."""

    def __init__(self, index_path: Path) -> None:
        ckpt_root = os.path.normpath(str(index_path.parent.resolve()))
        ckpt_prefix = ckpt_root if ckpt_root.endswith(os.sep) else (ckpt_root + os.sep)
        doc = json.loads(index_path.read_text(encoding="utf-8"))
        wm = doc.get("weight_map")
        if not isinstance(wm, dict) or not wm:
            raise ValueError(f"Invalid safetensors index: {index_path}")
        self._weight_map: dict[str, str] = {}
        self._shard_paths: dict[str, Path] = {}
        for k, v in wm.items():
            shard_name = str(v)
            if (
                not shard_name
                or "/" in shard_name
                or "\\" in shard_name
                or ":" in shard_name
                or ".." in shard_name
                or Path(shard_name).name != shard_name
                or not shard_name.endswith(".safetensors")
            ):
                raise ValueError(f"Refusing unsafe shard filename in safetensors index: {shard_name!r}")
            cand_norm = os.path.normpath(os.path.join(ckpt_root, shard_name))
            if not cand_norm.startswith(ckpt_prefix):
                raise ValueError(f"Shard path escapes checkpoint root: {shard_name!r}")
            real_norm = os.path.normpath(os.path.realpath(cand_norm))
            if not real_norm.startswith(ckpt_prefix):
                raise ValueError(f"Shard symlink escapes checkpoint root: {shard_name!r}")
            self._weight_map[str(k)] = shard_name
            self._shard_paths.setdefault(shard_name, Path(real_norm))
        self._cur_shard_name: str | None = None
        self._cur_shard: _BoundedSafetensors | None = None

    def keys(self) -> list[str]:
        return list(self._weight_map.keys())

    def get_tensor(self, key: str) -> torch.Tensor:
        shard_name = self._weight_map[key]
        if self._cur_shard is None or self._cur_shard_name != shard_name:
            old = self._cur_shard
            self._cur_shard = None
            self._cur_shard_name = None
            if old is not None:
                old.close()
            opened = _BoundedSafetensors(self._shard_paths[shard_name])
            self._cur_shard = opened
            self._cur_shard_name = shard_name
        return self._cur_shard.get_tensor(key)

    def close(self) -> None:
        old = self._cur_shard
        self._cur_shard = None
        self._cur_shard_name = None
        if old is not None:
            old.close()


DEFAULT_MOE_EXPERT_LABELS: dict[int, list[str]] = {
    3: ["E0 · Systems", "E1 · Py/TS/Web", "E2 · Agents/Math"],
    4: ["E0 · Systems", "E1 · Py/TS/Web", "E2 · Agents/Math", "E3 · Prose/Conv"],
    6: ["E0 · Systems", "E1 · Py/TS/Web", "E2 · Agents/Math", "E3 · Prose/Conv", "E4 · SWE/CLI", "E5 · Kernels/Cyber"],
}


def _resolve_checkpoint_path(raw: Path) -> tuple[Path, str]:
    p = Path(raw)
    if p.is_dir():
        for cand in (
            p / "model.safetensors.index.json",
            p / "model.safetensors",
            p / "hf" / "model.safetensors.index.json",
            p / "hf" / "model.safetensors",
        ):
            if cand.is_file():
                p = cand
                break
    if p.name.endswith(".safetensors.index.json"):
        return p, "sharded_safetensors"
    if p.suffix == ".safetensors":
        return p, "safetensors"
    return p, "pt"


class CheckpointReader:
    """CPU reader owned by its calling thread and context.

    Bounded reads return independent data after the context closes. Windows training states read one
    tensor at a time without mapping the whole optimizer archive.
    """

    def __init__(self, path: Path) -> None:
        resolved, kind = _resolve_checkpoint_path(path)
        self.path = resolved
        self.kind = kind
        self._sf = None
        self._ckpt = None
        self._state_ctx = None
        self._materialize = None
        self._msd: dict[str, torch.Tensor] | None = None
        self.meta: dict[str, Any] = {}
        self.config_doc: dict[str, Any] = {}
        cfg_cand = self.path.parent / "config.json"
        if cfg_cand.is_file():
            try:
                self.config_doc = json.loads(cfg_cand.read_text(encoding="utf-8"))
            except Exception:
                self.config_doc = {}

    def __enter__(self) -> "CheckpointReader":
        if self.kind == "sharded_safetensors":
            self._sf = _BoundedShardedSafetensors(self.path)
        elif self.kind == "safetensors":
            if os.name == "nt":
                self._sf = _BoundedSafetensors(self.path)
            else:
                self._sf = safe_open(str(self.path), framework="pt", device="cpu")
        else:
            self._state_ctx = open_state(self.path)
            try:
                self._ckpt, self._materialize = self._state_ctx.__enter__()
                raw_sd = self._ckpt.get("model_state_dict") or self._ckpt.get("model") or {}
                self._msd = {
                    k.replace("._orig_mod.", ".").removeprefix("_orig_mod."): v
                    for k, v in raw_sd.items()
                }
                self.meta = {
                    "step": self._ckpt.get("step"),
                    "tokens_seen": self._ckpt.get("tokens_seen"),
                    "extra": self._ckpt.get("extra") or {},
                }
            except BaseException:
                self.__exit__(*sys.exc_info())
                raise
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        state_ctx, self._state_ctx = self._state_ctx, None
        sf, self._sf = self._sf, None
        self._msd = None
        self._ckpt = None
        self.meta = {}
        self._materialize = None
        try:
            if sf is not None and hasattr(sf, "close"):
                sf.close()
            if state_ctx is not None:
                state_ctx.__exit__(exc_type, exc, tb)
        finally:
            gc.collect()

    def keys(self) -> set[str]:
        if self.kind in ("safetensors", "sharded_safetensors"):
            assert self._sf is not None
            return set(self._sf.keys())
        assert self._msd is not None
        return set(self._msd.keys())

    def get(self, key: str) -> torch.Tensor:
        if self.kind in ("safetensors", "sharded_safetensors"):
            assert self._sf is not None
            return self._sf.get_tensor(key).float()
        assert self._msd is not None and self._materialize is not None
        return self._materialize(self._msd[key]).detach().float()

    def get_layer_qkv(self, layer: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        ks = self.keys()
        fused_k = f"model.trunk.{layer}.mixer.qkv_proj.weight"
        if fused_k in ks:
            qkv = self.get(fused_k)
            q = qkv[:2048].contiguous()
            k = qkv[2048:2560].contiguous()
            v = qkv[2560:3072].contiguous()
            del qkv
            return q, k, v
        q = self.get(f"model.trunk.{layer}.mixer.q_proj.weight")
        k = self.get(f"model.trunk.{layer}.mixer.k_proj.weight")
        v = self.get(f"model.trunk.{layer}.mixer.v_proj.weight")
        return q, k, v

    def get_layer_ffn_slot(self, layer: int, prefix: str) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        ks = self.keys()
        base = f"model.trunk.{layer}.{prefix}"
        fused_k = f"{base}.gate_up_proj.weight"
        if fused_k in ks:
            gu = self.get(fused_k)
            half = gu.shape[0] // 2
            gate = gu[:half].contiguous()
            up = gu[half:].contiguous()
            del gu
        else:
            gate = self.get(f"{base}.gate_proj.weight")
            up = self.get(f"{base}.up_proj.weight")
        down = self.get(f"{base}.down_proj.weight")
        return gate, up, down

    def get_layer_mlp(self, layer: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.get_layer_ffn_slot(layer, "ffn.ffn")

    def detect_ffn_topology(self) -> dict[str, Any]:
        ks = self.keys()
        if "model.trunk.0.ffn.ffn.down_proj.weight" in ks:
            return {
                "is_moe": False,
                "has_shared": False,
                "num_experts": 1,
                "top_k": 1,
                "has_router_bias": False,
                "slots": [("mlp", "ffn.ffn", "SwiGLU MLP", -1)],
            }
        has_shared = "model.trunk.0.ffn.shared_expert.down_proj.weight" in ks
        expert_ids = sorted({
            int(m.group(1))
            for k in ks
            for m in (re.match(r"^model\.trunk\.0\.ffn\.experts\.(\d+)\.down_proj\.weight$", k),)
            if m
        })
        if not expert_ids:
            return {
                "is_moe": False,
                "has_shared": False,
                "num_experts": 1,
                "top_k": 1,
                "has_router_bias": False,
                "slots": [("mlp", "ffn.ffn", "SwiGLU MLP", -1)],
            }
        num_experts = len(expert_ids)
        cfg = self.config_doc or {}
        raw_topk = cfg.get("num_experts_per_tok")
        top_k = int(raw_topk) if isinstance(raw_topk, int) and 1 <= raw_topk <= num_experts else min(2, num_experts)
        labels = DEFAULT_MOE_EXPERT_LABELS.get(num_experts) or [f"E{e} · Expert {e}" for e in range(num_experts)]
        slots: list[tuple[str, str, str, int]] = []
        if has_shared:
            slots.append(("shared", "ffn.shared_expert", "Shared Core", -1))
        for idx, e in enumerate(expert_ids):
            lbl = labels[idx] if idx < len(labels) else f"E{e} · Expert {e}"
            slots.append((f"expert_{e}", f"ffn.experts.{e}", lbl, e))
        has_router_bias = "model.trunk.0.ffn.exp_probs_b" in ks
        return {
            "is_moe": True,
            "has_shared": has_shared,
            "num_experts": num_experts,
            "top_k": top_k,
            "has_router_bias": has_router_bias,
            "expert_labels": [s[2] for s in slots],
            "slots": slots,
        }


def load_metrics_index(run_dir: Path, first_save: dict[int, str] | None = None) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Read DiLoCo sync and eval series from metrics.jsonl to map step -> global tokens & eval."""
    syncs: list[dict[str, Any]] = []
    evals: list[dict[str, Any]] = []
    mpath = run_dir / "metrics.jsonl"
    if not mpath.is_file():
        return syncs, evals
    with mpath.open(encoding="utf-8", errors="replace") as stream:
        for line in stream:
            try:
                rec = json.loads(line)
            except ValueError:
                continue
            if not isinstance(rec, dict):
                continue
            ev = rec.get("event")
            if ev == "diloco_sync":
                syncs.append(rec)
            elif ev == "eval":
                evals.append(rec)
            elif ev == "save" and first_save is not None:
                if type(rec.get("step")) is int and isinstance(rec.get("run_id"), str) and rec["run_id"]:
                    first_save.setdefault(rec["step"], rec["run_id"])
    return syncs, evals


def lookup_step_telemetry(
    step: int | None,
    syncs: list[dict[str, Any]],
    evals: list[dict[str, Any]],
    *,
    run_id: str | None = None,
    include_steps: bool = False,
) -> dict[str, Any]:
    """Use only recorded, preceding measurements from the checkpoint's own run.

    This pure CPU helper borrows its input records and returns a new small dictionary. It reads no
    model state. An unidentified series is usable only when it is unambiguous. A prior sync supplies
    committed tokens, without extrapolating the checkpoint's unsynced optimizer steps.
    """
    out: dict[str, Any] = {"global_tokens": None, "val_loss": None, "val_bpb": None, "diloco_version": None}
    if not isinstance(step, int) or isinstance(step, bool) or step < 0:
        return out
    ids = {r.get("run_id") for r in (*syncs, *evals) if r.get("run_id")}
    if run_id is None and len(ids) > 1:
        return out
    selected_id = run_id if run_id is not None else next(iter(ids), None)

    def latest(rows: list[dict[str, Any]], key: str) -> dict[str, Any] | None:
        best = None
        best_step = -1
        for row in rows:
            measured_step = row.get("step")
            value = row.get(key)
            if row.get("run_id") != selected_id:
                continue
            if (not isinstance(measured_step, int) or isinstance(measured_step, bool)
                    or not 0 <= measured_step <= step or isinstance(value, bool)):
                continue
            if key == "global_tokens_seen":
                valid = isinstance(value, int) and value >= 0
            else:
                valid = isinstance(value, (int, float)) and math.isfinite(value) and value >= 0
            if valid and measured_step >= best_step:
                best, best_step = row, measured_step
        return best

    best_sync = latest(syncs, "global_tokens_seen")
    if best_sync is not None:
        out["global_tokens"] = best_sync["global_tokens_seen"]
        out["diloco_version"] = best_sync.get("version")
        if include_steps:
            out["sync_step"] = best_sync["step"]
    best_eval = latest(evals, "val_loss")
    if best_eval is not None:
        out["val_loss"] = round(float(best_eval["val_loss"]), 4)
        if include_steps:
            out["eval_step"] = best_eval["step"]
            targets = best_eval.get("val_tokens")
            if type(targets) is int and targets > 0:
                out["eval_targets"] = targets
        bpb = best_eval.get("val_bpb")
        if isinstance(bpb, (int, float)) and not isinstance(bpb, bool) and math.isfinite(bpb) and bpb >= 0:
            out["val_bpb"] = round(float(bpb), 4)
    return out


def format_snapshot_label(global_tokens: int | None, step: int | None, *, kind: str | None = None) -> str:
    """Uniform 3-decimal token label + step number whenever available (e.g. `1.046B (s6196)` or `2.512B · HF (s12710)`)."""
    tok_s = f"{float(global_tokens) / 1e9:.3f}B" if global_tokens is not None else "tokens unknown"
    if kind == "hf_cloud":
        tok_s = f"{tok_s} · HF"
    return f"{tok_s} (s{int(step)})" if step is not None else tok_s


_HEX40_RE = re.compile(r"[0-9a-f]{40}")
_HEX64_RE = re.compile(r"[0-9a-f]{64}")


def snapshot_identity(meta: dict[str, Any]) -> dict[str, Any]:
    """Artifact binding of an HF cloud checkpoint, read from its ``meta.json`` (never written back).

    ``bound`` needs all three: an immutable Hub revision (a 40-hex commit sha, not a branch name), the SHA-256
    of the weight file that was read, and the step. Checkpoints pulled before the bridge recorded these are
    ``incomplete``; ``missing`` names what is absent.
    """
    rev = str(meta.get("hub_revision") or "").strip().lower()
    sha = str(meta.get("weight_sha256") or "").strip().lower()
    step = meta.get("step")
    missing: list[str] = []
    if not _HEX40_RE.fullmatch(rev):
        missing.append("hub_revision")
    if not _HEX64_RE.fullmatch(sha):
        missing.append("weight_sha256")
    if isinstance(step, bool) or not isinstance(step, int):
        missing.append("step")
    wpath = meta.get("weight_repo_path")
    return {
        "status": "incomplete" if missing else "bound",
        "hub_revision": rev if "hub_revision" not in missing else None,
        "weight_sha256": sha if "weight_sha256" not in missing else None,
        "weight_repo_path": str(wpath) if isinstance(wpath, str) and wpath else None,
        "step": step if "step" not in missing else None,
        "missing": missing,
    }


def snapshot_identity_of_doc(doc: dict[str, Any]) -> dict[str, Any]:
    """Identity of an extracted snapshot JSON, as recorded when it was extracted.

    HF cloud snapshots extracted before the binding existed carry no ``identity`` block and are reported as
    ``incomplete`` (the snapshot file is left as it is). Checkpoints read from the run directory are ``local``:
    they were never downloaded, so there is no Hub revision to bind them to.
    """
    if str(doc.get("kind") or "") != "hf_cloud":
        return {"status": "local", "hub_revision": None, "weight_sha256": None, "weight_repo_path": None,
                "step": doc.get("step"), "missing": []}
    recorded = doc.get("identity")
    if not isinstance(recorded, dict):
        recorded = {}
    return snapshot_identity({
        "hub_revision": recorded.get("hub_revision"),
        "weight_sha256": recorded.get("weight_sha256"),
        "weight_repo_path": recorded.get("weight_repo_path"),
        "step": recorded.get("step") if recorded.get("step") is not None else doc.get("step"),
    })


EDGE_TABLE_SCHEMA = "orrery-edge-table-v1"
EDGE_TABLE_ORDER = (
    "adjacent block first: for each destination layer 1..L-1, Q[dst_q][src_q], then K[dst_kv][src_q], then "
    "V[dst_kv][src_q]; then the 2-hop block: for each destination layer 2..L-1, Q2[dst_q][src_q]"
)


def edge_table_layout() -> dict[str, int]:
    """Sizes of the full edge score table for the current architecture constants.

    Every composition score between a layer's O heads and the next layer's Q / K / V heads (the adjacent
    block: 19 x (16x16 + 4x16 + 4x16) = 7,296 for the 1B model) followed by every 2-hop Q score (18 x 16x16 =
    4,608). Stored as little-endian float32 in ``<id>.edges.f32`` (about 46.5 KiB in all, 28.5 KiB of it adjacent).
    """
    per_adjacent = NUM_Q_HEADS * NUM_Q_HEADS + 2 * NUM_KV_HEADS * NUM_Q_HEADS
    adjacent = max(0, NUM_LAYERS - 1) * per_adjacent
    skip2 = max(0, NUM_LAYERS - 2) * NUM_Q_HEADS * NUM_Q_HEADS
    return {"per_adjacent_layer": per_adjacent, "adjacent_count": adjacent, "skip2_count": skip2, "count": adjacent + skip2}


def edge_table_index(sl: int, sh: int, dl: int, dk: str, dh: int) -> int | None:
    """Row of edge (source layer/head -> destination layer, kind, head) in the full table; None if it has none."""
    if not (0 <= sh < NUM_Q_HEADS) or sl < 0 or dl >= NUM_LAYERS:
        return None
    qq = NUM_Q_HEADS * NUM_Q_HEADS
    kq = NUM_KV_HEADS * NUM_Q_HEADS
    if dk == "Q2":
        if dl != sl + 2 or not (0 <= dh < NUM_Q_HEADS):
            return None
        return edge_table_layout()["adjacent_count"] + (dl - 2) * qq + dh * NUM_Q_HEADS + sh
    if dl != sl + 1:
        return None
    base = (dl - 1) * (qq + 2 * kq)
    if dk == "Q":
        return base + dh * NUM_Q_HEADS + sh if 0 <= dh < NUM_Q_HEADS else None
    if dk in ("K", "V"):
        if not (0 <= dh < NUM_KV_HEADS):
            return None
        return base + qq + (kq if dk == "V" else 0) + dh * NUM_Q_HEADS + sh
    return None


def edge_table_descriptor(snap_id: str, n_bytes: int) -> dict[str, Any]:
    layout = edge_table_layout()
    return {
        "schema": EDGE_TABLE_SCHEMA,
        "file": f"{snap_id}.edges.f32",
        "dtype": "<f4",
        "bytes": int(n_bytes),
        "adjacent_count": layout["adjacent_count"],
        "skip2_count": layout["skip2_count"],
        "num_layers": NUM_LAYERS,
        "num_q_heads": NUM_Q_HEADS,
        "num_kv_heads": NUM_KV_HEADS,
        "order": EDGE_TABLE_ORDER,
    }


def load_edge_table(snap_dir: Path, doc: dict[str, Any]) -> np.ndarray | None:
    """The full edge score table of snapshot ``doc``, or None (an older snapshot, another shape, a bad file).

    The file name is built from the snapshot id, never taken from the descriptor.
    """
    desc = doc.get("edge_table")
    layout = edge_table_layout()
    if not isinstance(desc, dict) or desc.get("schema") != EDGE_TABLE_SCHEMA or desc.get("dtype") != "<f4":
        return None
    if desc.get("adjacent_count") != layout["adjacent_count"] or desc.get("skip2_count") != layout["skip2_count"]:
        return None
    path = Path(snap_dir) / f"{doc.get('id')}.edges.f32"
    try:
        raw = path.read_bytes()
    except OSError:
        return None
    if len(raw) != 4 * layout["count"]:
        return None
    table = np.frombuffer(raw, dtype="<f4")
    return table if bool(np.isfinite(table).all()) else None


def _edge_key(c: dict[str, Any]) -> tuple[int, int, int, str, int]:
    return (int(c["sl"]), int(c["sh"]), int(c["dl"]), str(c["dk"]), int(c["dh"]))


def _recompute_circuit_deltas(
    cur_json: dict[str, Any], prev_json: dict[str, Any] | None, prev_table: np.ndarray | None = None
) -> None:
    """Set each retained circuit's delta ``ds`` against the preceding timeline snapshot (mutates ``cur_json``).

    The prior score comes from the previous snapshot's full edge table when it has one (every edge has a row,
    so every delta is exact), else from its retained top-K list. An edge with no prior score there was simply
    not tracked: it gets ``ds = None`` and ``dstate = "untracked"`` (``"first"`` when there is no previous
    snapshot) and is left out of ``circuit_delta_mean``. Absence from a top-K list is not a score.
    ``global_stats`` also gets the basis, the matched / untracked counts and the churn of the retained set.
    """
    circuits = cur_json.get("circuits") or []
    gs = cur_json.setdefault("global_stats", {})
    prev_map: dict[tuple[int, int, int, str, int], float] = {}
    if prev_json is not None:
        for c in prev_json.get("circuits") or []:
            prev_map[_edge_key(c)] = float(c["s"])
    table = None
    if prev_json is not None and prev_table is not None and int(getattr(prev_table, "size", 0)) == edge_table_layout()["count"]:
        table = prev_table

    adj_deltas: list[float] = []
    matched = 0
    untracked = 0
    cur_keys: set[tuple[int, int, int, str, int]] = set()
    for c in circuits:
        key = _edge_key(c)
        cur_keys.add(key)
        prior: float | None = None
        if table is not None:
            row = edge_table_index(*key)
            if row is not None:
                prior = round(float(table[row]), 5)
        if prior is None:
            prior = prev_map.get(key)
        if prior is None:
            c["ds"] = None
            c["dstate"] = "first" if prev_json is None else "untracked"
            untracked += 1
            continue
        c["ds"] = round(float(c["s"]) - prior, 5)
        c.pop("dstate", None)
        matched += 1
        if c.get("dk") != "Q2":
            adj_deltas.append(c["ds"])

    gs["circuit_delta_mean"] = round(float(np.mean(adj_deltas)), 5) if adj_deltas else None
    gs["circuit_delta_basis"] = "none" if prev_json is None else ("full_table" if table is not None else "retained_topk")
    gs["circuit_delta_matched"] = matched
    gs["circuit_delta_untracked"] = untracked
    gs["circuit_selection_new"] = len(cur_keys - set(prev_map)) if prev_json is not None else 0
    gs["circuit_selection_dropped"] = len(set(prev_map) - cur_keys) if prev_json is not None else 0


def _annotate_gap_metrics(
    cur_json: dict[str, Any],
    prev_json: dict[str, Any] | None,
    *,
    delta_baseline_id: str | None = None,
    delta_baseline_tokens: int | None = None,
    delta_baseline_label: str | None = None,
) -> None:
    """Attach exact token-gap and rate-normalized plasticity (`%/100M tok`) metadata."""
    gs = cur_json.setdefault("global_stats", {})
    base_tok = delta_baseline_tokens if delta_baseline_tokens is not None else (
        prev_json.get("global_tokens") if prev_json is not None else None
    )
    cur_tok = cur_json.get("global_tokens")
    gap = (cur_tok - base_tok) if (cur_tok is not None and base_tok is not None and cur_tok > base_tok) else 0
    cur_json["delta_baseline_id"] = delta_baseline_id or (prev_json.get("id") if prev_json else None)
    cur_json["delta_baseline_label"] = delta_baseline_label or (prev_json.get("label") if prev_json else None)
    cur_json["delta_tokens"] = int(gap)
    gs["delta_tokens"] = int(gap)
    nd_mean = float(gs.get("neuron_delta_mean") or 0.0)
    gs["neuron_delta_per_100m"] = round(nd_mean / (gap / 1e8), 4) if gap > 0 else 0.0


def _matches_saved_run(cached: dict[str, Any], src: dict[str, Any]) -> bool:
    if cached.get("step") != src.get("step"):
        return False
    if cached.get("run_id") is not None:
        return cached["run_id"] == src.get("run_id")
    return bool(src.get("timestamp_utc")) and cached.get("timestamp_utc") == src["timestamp_utc"]


def discover_sources(run_dir: Path) -> list[dict[str, Any]]:
    """Discover all valid export safetensors + live hourly .pt checkpoints, sorted by tokens."""
    first_save: dict[int, str] = {}
    syncs, evals = load_metrics_index(run_dir, first_save)
    found: list[dict[str, Any]] = []

    exports_dir = run_dir / "exports"
    if exports_dir.is_dir():
        for d in sorted(exports_dir.iterdir()):
            if not d.is_dir():
                continue
            sf = None
            for cand in (
                d / "hf" / "model.safetensors",
                d / "hf" / "model.safetensors.index.json",
                d / "model.safetensors",
                d / "model.safetensors.index.json",
            ):
                if cand.is_file():
                    sf = cand
                    break
            if sf is None:
                continue
            rc_path = d / "stage_receipt.json"
            step = None
            gtok = None
            val_loss = None
            val_bpb = None
            ts = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(sf.stat().st_mtime))
            if rc_path.is_file():
                try:
                    rc = json.loads(rc_path.read_text(encoding="utf-8"))
                    step = rc.get("step")
                    gtok = rc.get("global_tokens")
                    le = rc.get("last_eval") or {}
                    val_loss = le.get("val_loss")
                    val_bpb = le.get("val_bpb")
                    ts = rc.get("timestamp_utc") or ts
                except Exception:
                    pass
            m = re.search(r"stage-([0-9.]+)B", d.name)
            if gtok is None and m:
                gtok = int(float(m.group(1)) * 1e9)
            label = format_snapshot_label(int(gtok or 0), step)
            snap_id = f"export_{d.name.replace('.', '_')}"
            found.append({
                "id": snap_id,
                "label": label,
                "tag": d.name,
                "kind": "export",
                "path": sf,
                "step": step,
                "global_tokens": int(gtok or 0),
                "val_loss": round(float(val_loss), 4) if val_loss is not None else None,
                "val_bpb": round(float(val_bpb), 4) if val_bpb is not None else None,
                "timestamp_utc": ts,
                "mtime": sf.stat().st_mtime,
            })

    runs_dir = run_dir / "runs"
    if runs_dir.is_dir():
        now = time.time()
        checkpoints = sorted(runs_dir.rglob("state.step*.pt"), key=lambda p: p.stat().st_mtime)
        for pt in checkpoints:
            st = pt.stat()
            # Skip tiny/incomplete or actively-being-written files (<15s old)
            if st.st_size < 1_000_000_000 or (now - st.st_mtime) < 15.0:
                continue
            m = re.search(r"step(\d+)", pt.name)
            step = int(m.group(1)) if m else None
            if step is None:
                continue
            # Avoid duplicating a step already represented by an export
            if any(x["step"] == step and x["kind"] == "export" for x in found):
                continue
            tel = lookup_step_telemetry(step, syncs, evals, run_id=pt.parent.name, include_steps=True)
            gtok = tel["global_tokens"]
            # Keep the original ID for the first save. A resumed run can repeat a step
            # after the original file rotates out while its cached geometry still exists.
            snap_id = f"pt_step_{step:07d}"
            if first_save.setdefault(step, pt.parent.name) != pt.parent.name:
                snap_id += "_" + hashlib.sha256(pt.parent.name.encode()).hexdigest()[:16]
            found.append({
                "id": snap_id,
                "label": format_snapshot_label(gtok, step),
                "tag": f"step-{step}",
                "kind": "live_pt",
                "run_id": pt.parent.name,
                "path": pt,
                "step": step,
                "global_tokens": gtok,
                "val_loss": tel["val_loss"],
                "val_bpb": tel["val_bpb"],
                "diloco_version": tel["diloco_version"],
                "eval_step": tel.get("eval_step"),
                "eval_targets": tel.get("eval_targets"),
                "sync_step": tel.get("sync_step"),
                "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(st.st_mtime)),
                "mtime": st.st_mtime,
            })

    cloud_ckpts = run_dir / "cloud_relay" / "checkpoints"
    if cloud_ckpts.is_dir():
        for d in sorted(cloud_ckpts.iterdir()):
            meta_p = d / "meta.json"
            if not d.is_dir() or not meta_p.is_file():
                continue
            try:
                meta = json.loads(meta_p.read_text(encoding="utf-8"))
            except Exception:
                continue
            raw_wf = meta.get("weight_file")
            cands = [str(raw_wf)] if isinstance(raw_wf, str) and raw_wf.strip() else ["model.safetensors", "model.safetensors.index.json"]
            d_root = os.path.normpath(str(d.resolve()))
            d_prefix = d_root if d_root.endswith(os.sep) else (d_root + os.sep)
            wpath: Path | None = None
            for wf in cands:
                if "/" in wf or "\\" in wf or ":" in wf or ".." in wf:
                    continue
                cand_norm = os.path.normpath(os.path.join(d_root, wf))
                if not cand_norm.startswith(d_prefix):
                    continue
                real_norm = os.path.normpath(os.path.realpath(cand_norm))
                if real_norm.startswith(d_prefix) and os.path.isfile(real_norm):
                    wpath = Path(real_norm)
                    break
            if wpath is None:
                continue
            step = meta.get("step")
            gtok = int(meta.get("global_tokens") or 0)
            snap_id = str(meta.get("id") or f"hf_{d.name}")
            if any(x["id"] == snap_id for x in found):
                continue
            lbl = f"{gtok / 1e9:.3f}B · HF" + (f" (s{int(step)})" if step is not None else "")
            found.append({
                "id": snap_id,
                "label": lbl,
                "tag": f"hf-{d.name}",
                "kind": "hf_cloud",
                "path": wpath,
                "step": int(step) if step is not None else None,
                "global_tokens": gtok,
                "val_loss": round(float(meta["val_loss"]), 4) if meta.get("val_loss") is not None else None,
                "val_bpb": round(float(meta["val_bpb"]), 4) if meta.get("val_bpb") is not None else None,
                "diloco_version": None,
                "timestamp_utc": meta.get("timestamp_utc") or time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(wpath.stat().st_mtime)),
                "mtime": wpath.stat().st_mtime,
                "identity": snapshot_identity(meta),
            })

    found.sort(key=lambda r: (r["global_tokens"] if r["global_tokens"] is not None else -1, r["step"] or 0, r["mtime"]))
    return found


def load_or_build_semantic_basis(
    sources: list[dict[str, Any]],
    *,
    out_dir: Path | None = None,
) -> np.ndarray:
    """Compute a fixed orthonormal [2048, 3] PCA basis from the latest checkpoint embeddings."""
    target_out = out_dir or OUT_DIR
    basis_path = target_out / "semantic_basis.npy"
    if basis_path.is_file():
        arr = np.load(basis_path)
        if arr.shape == (HIDDEN_SIZE, 3):
            return arr.astype(np.float32)
    ref = sources[-1]["path"]
    with CheckpointReader(ref) as rdr:
        emb = rdr.get("model.embed_tokens.weight")  # [32768, 2048]
        # Subsample 4096 rows deterministically + center for fast SVD
        idx = torch.linspace(0, emb.shape[0] - 1, 4096).long()
        sub = emb[idx]
        sub = sub - sub.mean(dim=0, keepdim=True)
        _, _, vh = torch.linalg.svd(sub, full_matrices=False)
        basis = vh[:3].T.contiguous().numpy().astype(np.float32)  # [2048, 3]
        del emb, sub, vh
    target_out.mkdir(parents=True, exist_ok=True)
    np.save(basis_path, basis)
    return basis


def select_embedding_tokens(tok_dir: Path) -> list[dict[str, Any]]:
    """Build deterministic list of ~960 meaningful tokens for the 3D embedding constellation."""
    tpath = tok_dir / "tokenizer.json"
    id_to_tok: dict[int, str] = {}
    added: dict[int, str] = {}
    if tpath.is_file():
        doc = json.loads(tpath.read_text(encoding="utf-8"))
        vocab = (doc.get("model") or {}).get("vocab") or {}
        for s, i in vocab.items():
            id_to_tok[int(i)] = s
        for a in doc.get("added_tokens") or []:
            id_to_tok[int(a["id"])] = str(a["content"])
            added[int(a["id"])] = str(a["content"])

    def clean_tok(tid: int) -> str:
        if tid in added:  # the checkpoint's own tokenizer is the source of truth for special names
            return added[tid]
        if tid in SPECIAL_NAMES:
            return SPECIAL_NAMES[tid]
        raw = id_to_tok.get(tid, f"tok_{tid}")
        return raw.replace("\u0120", " ").replace("\u010a", "\\n").replace("\u0109", "\\t")[:24]

    chosen: list[dict[str, Any]] = []
    seen: set[int] = set()

    # 1. All special tokens 0..23
    for tid in range(24):
        seen.add(tid)
        chosen.append({"id": tid, "text": clean_tok(tid), "cat": "special"})

    # 2. Code keywords & operators
    for tid in range(24, 32768):
        if len(chosen) >= 240:
            break
        s = clean_tok(tid).strip()
        if s in CODE_KEYWORDS or s in ("->", "=>", "::", "==", "!=", "&&", "||", "[]", "{}", "()", "def ", "fn "):
            if tid not in seen:
                seen.add(tid)
                chosen.append({"id": tid, "text": clean_tok(tid), "cat": "keyword"})

    # 3. Stratified sample across full 32K vocab (total 960 tokens)
    stride = max(1, (32768 - 24) // (960 - len(chosen)))
    for tid in range(24, 32768, stride):
        if len(chosen) >= 960:
            break
        if tid in seen:
            continue
        seen.add(tid)
        txt = clean_tok(tid)
        stripped = txt.strip()
        if any(c in stripped for c in "{}()[]<>=+-*/:;."):
            cat = "syntax"
        elif stripped.isidentifier() and len(stripped) >= 2:
            cat = "ident"
        else:
            cat = "general"
        chosen.append({"id": tid, "text": txt, "cat": cat})

    return chosen


def effective_rank(mat: torch.Tensor) -> float:
    """Participation ratio (tr(G)^2 / tr(G^2)) of a head projection [128, 2048]."""
    g = mat @ mat.T  # [128, 128]
    tr = float(torch.trace(g).item())
    tr2 = float((g * g).sum().item())
    if tr2 <= 1e-18:
        return 0.0
    return round((tr * tr) / tr2, 2)


def extract_snapshot(
    src: dict[str, Any],
    prev_src: dict[str, Any] | None,
    basis_np: np.ndarray,
    emb_tokens: list[dict[str, Any]],
    prev_json: dict[str, Any] | None,
    edge_table_out: list[np.ndarray] | None = None,
) -> tuple[dict[str, Any], bytes]:
    """Extract real layer/head/neuron/circuit/embedding telemetry for one checkpoint.

    When ``edge_table_out`` is given, the full edge score table (float32, ``edge_table_layout()["count"]``
    values) is appended to it. Circuit deltas are set against ``prev_json``'s retained edges here; ``sync_all``
    sets them again from the previous snapshot's full table.
    """
    t0 = time.perf_counter()
    basis = torch.from_numpy(basis_np)  # [2048, 3]
    layers_out: list[dict[str, Any]] = []
    # Keep per-layer head projections briefly ONLY for adjacent-layer circuit composition
    o_heads_prev: torch.Tensor | None = None      # [16, 2048, 128] (layer l-1)
    o_norms_prev: torch.Tensor | None = None      # [16]
    o_heads_prev2: torch.Tensor | None = None     # [16, 2048, 128] (layer l-2)
    o_norms_prev2: torch.Tensor | None = None     # [16]

    # Full score tables, one row block per destination layer (see edge_table_layout).
    adj_blocks: list[torch.Tensor] = []
    skip2_blocks: list[torch.Tensor] = []

    all_adj_circuits: list[dict[str, Any]] = []
    skip2_circuits: list[dict[str, Any]] = []

    prev_ctx = CheckpointReader(prev_src["path"]) if prev_src is not None else None
    with CheckpointReader(src["path"]) as cur:
        if prev_ctx is not None:
            prev_ctx.__enter__()
        try:
            topo = (
                cur.detect_ffn_topology()
                if hasattr(cur, "detect_ffn_topology")
                else {"is_moe": False, "has_shared": False, "num_experts": 1, "top_k": 1, "has_router_bias": False, "slots": [("mlp", "ffn.ffn", "SwiGLU MLP", -1)]}
            )
            is_moe = bool(topo.get("is_moe"))
            slots_spec = list(topo["slots"])
            num_slots = len(slots_spec)
            neuron_bin = np.zeros((NUM_LAYERS, num_slots * INTERMEDIATE_SIZE, 4), dtype=np.float16)
            prev_topo = (
                prev_ctx.detect_ffn_topology()
                if (prev_ctx is not None and hasattr(prev_ctx, "detect_ffn_topology"))
                else None
            )
            prev_matches_moe = prev_topo is not None and bool(prev_topo.get("is_moe")) == is_moe and len(prev_topo.get("slots", [])) == num_slots

            # --- 1. Token embeddings constellation ---
            emb = cur.get("model.embed_tokens.weight")  # [V, 2048]
            vocab_sz = int(emb.shape[0])
            tids = torch.tensor([t["id"] for t in emb_tokens], dtype=torch.long)
            emb_sub = emb[tids]  # [N, 2048]
            emb_norms = torch.linalg.vector_norm(emb_sub, dim=1)
            emb_coords = emb_sub @ basis  # [N, 3]
            # Normalize cloud scale cleanly into ~[-1, 1] per axis using p95
            scale = torch.quantile(emb_coords.abs(), 0.95).clamp(min=1e-6)
            emb_coords = emb_coords / scale

            if prev_ctx is not None:
                p_emb = prev_ctx.get("model.embed_tokens.weight")[tids]
                emb_delta = torch.linalg.vector_norm(emb_sub - p_emb, dim=1) / torch.linalg.vector_norm(p_emb, dim=1).clamp(min=1e-6)
                del p_emb
            else:
                emb_delta = (emb_norms / emb_norms.mean().clamp(min=1e-6) - 1.0).abs().clamp(0.0, 2.0)

            embeddings_out = []
            for i, meta in enumerate(emb_tokens):
                embeddings_out.append({
                    "id": meta["id"],
                    "t": meta["text"],
                    "c": meta["cat"],
                    "x": round(float(emb_coords[i, 0].item()), 4),
                    "y": round(float(emb_coords[i, 1].item()), 4),
                    "z": round(float(emb_coords[i, 2].item()), 4),
                    "n": round(float(emb_norms[i].item()), 4),
                    "d": round(float(emb_delta[i].item()), 4),
                })
            final_norm = cur.get("model.norm.weight")
            final_norm_mean = round(float(final_norm.mean().item()), 4)
            final_norm_std = round(float(final_norm.std().item()), 4)
            del emb, emb_sub, final_norm

            # --- 2. Layer-by-layer extraction (L0 .. L19) ---
            for l in range(NUM_LAYERS):
                q, k, v = cur.get_layer_qkv(l)
                o = cur.get(f"model.trunk.{l}.mixer.o_proj.weight")  # [2048, 2048]
                q_norm_w = cur.get(f"model.trunk.{l}.mixer.q_norm.weight")
                k_norm_w = cur.get(f"model.trunk.{l}.mixer.k_norm.weight")
                attn_norm_w = cur.get(f"model.trunk.{l}.attn_norm.weight")
                ffn_norm_w = cur.get(f"model.trunk.{l}.ffn_norm.weight")

                vlam_key = f"model.trunk.{l}.mixer.value_lam"
                if vlam_key in cur.keys():
                    vlam = float(cur.get(vlam_key).item())
                    vresid_gain = round(1.0 - vlam, 4)
                    vlam = round(vlam, 4)
                else:
                    vlam = None
                    vresid_gain = 1.0 if l == 0 else 0.0

                q_heads_t = q.view(NUM_Q_HEADS, HEAD_DIM, HIDDEN_SIZE)    # [16, 128, 2048]
                k_heads_t = k.view(NUM_KV_HEADS, HEAD_DIM, HIDDEN_SIZE)   # [4, 128, 2048]
                v_heads_t = v.view(NUM_KV_HEADS, HEAD_DIM, HIDDEN_SIZE)   # [4, 128, 2048]
                o_heads_t = o.view(HIDDEN_SIZE, NUM_Q_HEADS, HEAD_DIM).permute(1, 0, 2).contiguous()  # [16, 2048, 128]

                q_frob = torch.linalg.matrix_norm(q_heads_t, dim=(1, 2))
                k_frob = torch.linalg.matrix_norm(k_heads_t, dim=(1, 2))
                v_frob = torch.linalg.matrix_norm(v_heads_t, dim=(1, 2))
                o_frob = torch.linalg.matrix_norm(o_heads_t, dim=(1, 2))

                if prev_ctx is not None:
                    pq, pk, pv = prev_ctx.get_layer_qkv(l)
                    po = prev_ctx.get(f"model.trunk.{l}.mixer.o_proj.weight")
                    pq_h = pq.view(NUM_Q_HEADS, HEAD_DIM, HIDDEN_SIZE)
                    pk_h = pk.view(NUM_KV_HEADS, HEAD_DIM, HIDDEN_SIZE)
                    pv_h = pv.view(NUM_KV_HEADS, HEAD_DIM, HIDDEN_SIZE)
                    po_h = po.view(HIDDEN_SIZE, NUM_Q_HEADS, HEAD_DIM).permute(1, 0, 2)
                    q_delta = torch.linalg.matrix_norm(q_heads_t - pq_h, dim=(1, 2)) / torch.linalg.matrix_norm(pq_h, dim=(1, 2)).clamp(min=1e-6)
                    k_delta = torch.linalg.matrix_norm(k_heads_t - pk_h, dim=(1, 2)) / torch.linalg.matrix_norm(pk_h, dim=(1, 2)).clamp(min=1e-6)
                    v_delta = torch.linalg.matrix_norm(v_heads_t - pv_h, dim=(1, 2)) / torch.linalg.matrix_norm(pv_h, dim=(1, 2)).clamp(min=1e-6)
                    o_delta = torch.linalg.matrix_norm(o_heads_t - po_h, dim=(1, 2)) / torch.linalg.matrix_norm(po_h, dim=(1, 2)).clamp(min=1e-6)
                    del pq, pk, pv, po, pq_h, pk_h, pv_h, po_h
                else:
                    q_delta = torch.zeros(NUM_Q_HEADS)
                    k_delta = torch.zeros(NUM_KV_HEADS)
                    v_delta = torch.zeros(NUM_KV_HEADS)
                    o_delta = torch.zeros(NUM_Q_HEADS)

                # --- Real Inter-Layer Circuit Composition (l-1 -> l) ---
                layer_q_comp_mean = 0.0
                if o_heads_prev is not None and o_norms_prev is not None:
                    # Q-composition: [16, 128, 2048] x [16, 2048, 128] -> Frobenius per (src, dst)
                    # Do batched matmul via reshape: q_flat [2048, 2048] @ o_prev_flat [2048, 2048] -> [16, 128, 16, 128]
                    o_prev_mat = o_heads_prev.permute(1, 0, 2).reshape(HIDDEN_SIZE, NUM_Q_HEADS * HEAD_DIM)
                    # Q-comp
                    prod_q = (q @ o_prev_mat).view(NUM_Q_HEADS, HEAD_DIM, NUM_Q_HEADS, HEAD_DIM)
                    c_q = torch.linalg.vector_norm(prod_q, dim=(1, 3))  # [dst_q=16, src_o=16]
                    denom_q = (q_frob[:, None] * o_norms_prev[None, :]).clamp(min=1e-6)
                    c_q_norm = c_q / denom_q
                    layer_q_comp_mean = round(float(c_q_norm.mean().item()), 5)
                    # K-comp: [4, 128, 16, 128]
                    prod_k = (k @ o_prev_mat).view(NUM_KV_HEADS, HEAD_DIM, NUM_Q_HEADS, HEAD_DIM)
                    c_k_norm = torch.linalg.vector_norm(prod_k, dim=(1, 3)) / (k_frob[:, None] * o_norms_prev[None, :]).clamp(min=1e-6)
                    # V-comp: [4, 128, 16, 128]
                    prod_v = (v @ o_prev_mat).view(NUM_KV_HEADS, HEAD_DIM, NUM_Q_HEADS, HEAD_DIM)
                    c_v_norm = torch.linalg.vector_norm(prod_v, dim=(1, 3)) / (v_frob[:, None] * o_norms_prev[None, :]).clamp(min=1e-6)

                    # Store top links per destination head so EVERY layer has rich, clean wiring
                    for dst_h in range(NUM_Q_HEADS):
                        vals, idxs = torch.topk(c_q_norm[dst_h], k=3)
                        for val_t, src_t in zip(vals.tolist(), idxs.tolist()):
                            sc = round(val_t, 5)
                            all_adj_circuits.append({"sl": l - 1, "sh": int(src_t), "dl": l, "dk": "Q", "dh": dst_h, "s": sc, "ds": None})
                    for dst_kv in range(NUM_KV_HEADS):
                        for dk, mat in (("K", c_k_norm), ("V", c_v_norm)):
                            vals, idxs = torch.topk(mat[dst_kv], k=3)
                            for val_t, src_t in zip(vals.tolist(), idxs.tolist()):
                                sc = round(val_t, 5)
                                all_adj_circuits.append({"sl": l - 1, "sh": int(src_t), "dl": l, "dk": dk, "dh": dst_kv, "s": sc, "ds": None})
                    adj_blocks.append(torch.cat([c_q_norm.reshape(-1), c_k_norm.reshape(-1), c_v_norm.reshape(-1)]))
                    del o_prev_mat, prod_q, prod_k, prod_v

                # 2-hop skip induction circuits (l-2 -> l) — top 4 strongest Q-links per layer
                if o_heads_prev2 is not None and o_norms_prev2 is not None:
                    o_prev2_mat = o_heads_prev2.permute(1, 0, 2).reshape(HIDDEN_SIZE, NUM_Q_HEADS * HEAD_DIM)
                    prod_q2 = (q @ o_prev2_mat).view(NUM_Q_HEADS, HEAD_DIM, NUM_Q_HEADS, HEAD_DIM)
                    c_q2 = torch.linalg.vector_norm(prod_q2, dim=(1, 3)) / (q_frob[:, None] * o_norms_prev2[None, :]).clamp(min=1e-6)
                    flat = c_q2.reshape(-1)
                    vals, idxs = torch.topk(flat, k=4)
                    for val_t, fi in zip(vals.tolist(), idxs.tolist()):
                        dst_h = int(fi) // NUM_Q_HEADS
                        src_h = int(fi) % NUM_Q_HEADS
                        sc = round(val_t, 5)
                        skip2_circuits.append({"sl": l - 2, "sh": src_h, "dl": l, "dk": "Q2", "dh": dst_h, "s": sc, "ds": None})
                    skip2_blocks.append(flat.clone())
                    del o_prev2_mat, prod_q2

                # Head stats
                q_heads_out = []
                for h in range(NUM_Q_HEADS):
                    q_heads_out.append({
                        "h": h,
                        "kv": h // 4,
                        "qn": round(float(q_frob[h].item()), 4),
                        "on": round(float(o_frob[h].item()), 4),
                        "qd": round(float(q_delta[h].item()), 4),
                        "od": round(float(o_delta[h].item()), 4),
                        "rk": effective_rank(q_heads_t[h]),
                    })
                kv_heads_out = []
                for kv_i in range(NUM_KV_HEADS):
                    kv_heads_out.append({
                        "kv": kv_i,
                        "kn": round(float(k_frob[kv_i].item()), 4),
                        "vn": round(float(v_frob[kv_i].item()), 4),
                        "kd": round(float(k_delta[kv_i].item()), 4),
                        "vd": round(float(v_delta[kv_i].item()), 4),
                        "krk": effective_rank(k_heads_t[kv_i]),
                        "vrk": effective_rank(v_heads_t[kv_i]),
                    })

                # Shift O-head history buffers
                o_heads_prev2, o_norms_prev2 = o_heads_prev, o_norms_prev
                o_heads_prev, o_norms_prev = o_heads_t, o_frob
                del q, k, v, o, q_heads_t, k_heads_t, v_heads_t

                # --- Real SwiGLU MLP / FlexOlmo MoE Neurons ---
                moe_layer_doc: dict[str, Any] | None = None
                if not is_moe:
                    gate, up, down = cur.get_layer_mlp(l)  # gate/up [5632, 2048], down [2048, 5632]
                    g_n = torch.linalg.vector_norm(gate, dim=1)          # [5632]
                    u_n = torch.linalg.vector_norm(up, dim=1)            # [5632]
                    d_n = torch.linalg.vector_norm(down, dim=0)          # [5632]
                    energy = (g_n * u_n * d_n).clamp(min=1e-12).pow(1.0 / 3.0).clamp(max=65000.0)
                    gate_up_cos = ((gate * up).sum(dim=1) / (g_n * u_n).clamp(min=1e-6)).clamp(-1.0, 1.0)
                    proj2 = basis[:, :2].T @ down  # [2, 5632]
                    angles = torch.atan2(proj2[1], proj2[0])  # [-pi, pi]

                    if prev_ctx is not None and prev_matches_moe:
                        pg, pu, pd = prev_ctx.get_layer_mlp(l)
                        dg = (torch.linalg.vector_norm(gate - pg, dim=1) / torch.linalg.vector_norm(pg, dim=1).clamp(min=1e-6)).clamp(0.0, 16.0)
                        dd = (torch.linalg.vector_norm(down - pd, dim=0) / torch.linalg.vector_norm(pd, dim=0).clamp(min=1e-6)).clamp(0.0, 16.0)
                        ndelta = 0.5 * (dg + dd)
                        del pg, pu, pd, dg, dd
                    else:
                        med = energy.median().clamp(min=1e-6)
                        ndelta = ((energy - med) / med).abs().clamp(0.0, 2.0)

                    neuron_bin[l, :, 0] = energy.numpy().astype(np.float16)
                    neuron_bin[l, :, 1] = gate_up_cos.numpy().astype(np.float16)
                    neuron_bin[l, :, 2] = angles.numpy().astype(np.float16)
                    neuron_bin[l, :, 3] = ndelta.numpy().astype(np.float16)
                    del gate, up, down, proj2
                else:
                    slot_energies: list[torch.Tensor] = []
                    slot_deltas: list[torch.Tensor] = []
                    slot_coses: list[torch.Tensor] = []
                    slot_gn: list[torch.Tensor] = []
                    slot_un: list[torch.Tensor] = []
                    slot_dn: list[torch.Tensor] = []
                    all_coses: list[torch.Tensor] = []
                    all_gn: list[torch.Tensor] = []
                    all_un: list[torch.Tensor] = []
                    all_dn: list[torch.Tensor] = []
                    slot_docs: list[dict[str, Any]] = []
                    ref_down_scale = 0.25

                    for s_idx, (slot_key, prefix, slot_lbl, exp_idx) in enumerate(slots_spec):
                        gate, up, down = cur.get_layer_ffn_slot(l, prefix)
                        s_gn = torch.linalg.vector_norm(gate, dim=1)
                        s_un = torch.linalg.vector_norm(up, dim=1)
                        s_dn = torch.linalg.vector_norm(down, dim=0)
                        if slot_key == "shared" and float(s_dn.median().item()) > 1e-4:
                            ref_down_scale = float(s_dn.median().item())
                        s_en = (s_gn * s_un * s_dn).clamp(min=1e-12).pow(1.0 / 3.0).clamp(max=65000.0)
                        s_cos = ((gate * up).sum(dim=1) / (s_gn * s_un).clamp(min=1e-6)).clamp(-1.0, 1.0)
                        if float(s_dn.max().item()) <= 1e-7:
                            # Zero-init down_proj seed expert: project gate read rows onto the shared 2D PCA plane
                            # so dormant neurons spread cleanly along the petal launch rim instead of collapsing to 0.
                            proj_read = (gate @ basis[:, :2]).T
                            s_ang = torch.atan2(proj_read[1], proj_read[0])
                        else:
                            proj_write = basis[:, :2].T @ down
                            s_ang = torch.atan2(proj_write[1], proj_write[0])

                        if prev_ctx is not None and prev_matches_moe:
                            pg, pu, pd = prev_ctx.get_layer_ffn_slot(l, prefix)
                            dg = (torch.linalg.vector_norm(gate - pg, dim=1) / torch.linalg.vector_norm(pg, dim=1).clamp(min=1e-6)).clamp(0.0, 16.0)
                            pd_n = torch.linalg.vector_norm(pd, dim=0)
                            d_denom = torch.where(pd_n > 1e-4, pd_n, torch.full_like(pd_n, max(1e-3, ref_down_scale)))
                            dd = (torch.linalg.vector_norm(down - pd, dim=0) / d_denom).clamp(0.0, 4.0)
                            s_del = (0.5 * (dg + dd)).clamp(0.0, 16.0)
                            del pg, pu, pd, dg, pd_n, d_denom, dd
                        else:
                            if float(s_en.max().item()) <= 1e-3:
                                s_del = torch.zeros_like(s_en)
                            else:
                                med = s_en.median().clamp(min=1e-6)
                                s_del = ((s_en - med) / med).abs().clamp(0.0, 2.0)

                        i0 = s_idx * INTERMEDIATE_SIZE
                        i1 = i0 + INTERMEDIATE_SIZE
                        neuron_bin[l, i0:i1, 0] = s_en.numpy().astype(np.float16)
                        neuron_bin[l, i0:i1, 1] = s_cos.numpy().astype(np.float16)
                        neuron_bin[l, i0:i1, 2] = s_ang.numpy().astype(np.float16)
                        neuron_bin[l, i0:i1, 3] = s_del.numpy().astype(np.float16)

                        dn_mean = float(s_dn.mean().item())
                        is_active = dn_mean > 1e-4
                        if is_active:
                            slot_energies.append(s_en)
                            slot_deltas.append(s_del)
                            slot_coses.append(s_cos)
                            slot_gn.append(s_gn)
                            slot_un.append(s_un)
                            slot_dn.append(s_dn)
                        all_coses.append(s_cos)
                        all_gn.append(s_gn)
                        all_un.append(s_un)
                        all_dn.append(s_dn)
                        slot_docs.append({
                            "slot": s_idx,
                            "kind": "shared" if exp_idx < 0 else "routed",
                            "expert_idx": exp_idx,
                            "label": slot_lbl,
                            "active": is_active,
                            "mean_energy": round(float(s_en.mean().item()), 4),
                            "p95_energy": round(float(torch.quantile(s_en, 0.95).item()), 4),
                            "mean_delta": round(float(s_del.mean().item()), 4),
                            "mean_cos": round(float(s_cos.mean().item()), 4),
                            "gate_norm_mean": round(float(s_gn.mean().item()), 4),
                            "up_norm_mean": round(float(s_un.mean().item()), 4),
                            "down_norm_mean": round(dn_mean, 4),
                        })
                        del gate, up, down, s_ang

                    energy = torch.cat(slot_energies) if slot_energies else torch.zeros(INTERMEDIATE_SIZE)
                    ndelta = torch.cat(slot_deltas) if slot_deltas else torch.zeros(INTERMEDIATE_SIZE)
                    gate_up_cos = torch.cat(slot_coses) if slot_coses else torch.cat(all_coses)
                    g_n = torch.cat(slot_gn) if slot_gn else torch.cat(all_gn)
                    u_n = torch.cat(slot_un) if slot_un else torch.cat(all_un)
                    d_n = torch.cat(slot_dn) if slot_dn else torch.cat(all_dn)

                    n_exp = int(topo["num_experts"])
                    r_key = f"model.trunk.{l}.ffn.router.weight"
                    b_key = f"model.trunk.{l}.ffn.exp_probs_b"
                    r_norms: list[float] | None
                    off_cos: float | None
                    r_bias: list[float] | None
                    if r_key in cur.keys():
                        rw = cur.get(r_key)  # [N, 2048]
                        rn = torch.linalg.vector_norm(rw, dim=1)
                        rw_unit = rw / rn[:, None].clamp(min=1e-6)
                        rcos = rw_unit @ rw_unit.T
                        if n_exp > 1:
                            mask_off = ~torch.eye(n_exp, dtype=torch.bool)
                            off_cos = round(float(rcos[mask_off].mean().item()), 4)
                        else:
                            off_cos = 0.0
                        r_norms = [round(float(x), 4) for x in rn.tolist()]
                        del rw, rn, rw_unit, rcos
                    else:
                        r_norms = None
                        off_cos = None
                    if b_key in cur.keys():
                        rb = cur.get(b_key).view(-1)
                        r_bias = [round(float(x), 5) for x in rb.tolist()[:n_exp]]
                        del rb
                    else:
                        r_bias = None

                    moe_layer_doc = {
                        "num_experts": n_exp,
                        "num_experts_per_tok": int(topo["top_k"]),
                        "has_shared_expert": bool(topo["has_shared"]),
                        "router_norms": r_norms,
                        "router_bias": r_bias,
                        "router_cos_offdiag": off_cos,
                        "slots": slot_docs,
                    }

                hist_counts, hist_edges = np.histogram(energy.numpy(), bins=12)
                layer_doc: dict[str, Any] = {
                    "layer": l,
                    "attn_norm_mean": round(float(attn_norm_w.mean().item()), 4),
                    "attn_norm_std": round(float(attn_norm_w.std().item()), 4),
                    "ffn_norm_mean": round(float(ffn_norm_w.mean().item()), 4),
                    "ffn_norm_std": round(float(ffn_norm_w.std().item()), 4),
                    "q_norm_mean": round(float(q_norm_w.mean().item()), 4),
                    "k_norm_mean": round(float(k_norm_w.mean().item()), 4),
                    "value_lam": vlam,
                    "value_resid_gain": vresid_gain,
                    "q_comp_mean": layer_q_comp_mean,
                    "q_heads": q_heads_out,
                    "kv_heads": kv_heads_out,
                    "mlp": {
                        "mean_energy": round(float(energy.mean().item()), 4),
                        "p95_energy": round(float(torch.quantile(energy, 0.95).item()), 4),
                        "max_energy": round(float(energy.max().item()), 4),
                        "mean_delta": round(float(ndelta.mean().item()), 4),
                        "p95_delta": round(float(torch.quantile(ndelta, 0.95).item()), 4),
                        "mean_cos": round(float(gate_up_cos.mean().item()), 4),
                        "pos_cos_pct": round(float((gate_up_cos > 0.1).float().mean().item() * 100.0), 2),
                        # Optional (additive): per-stage mean row/column L2 norms of the three SwiGLU projections.
                        # The viewer scales its gate/up/down ribs by them and falls back to a neutral structural
                        # rendering for snapshots extracted before these fields existed.
                        "gate_norm_mean": round(float(g_n.mean().item()), 4),
                        "up_norm_mean": round(float(u_n.mean().item()), 4),
                        "down_norm_mean": round(float(d_n.mean().item()), 4),
                        "hist": [int(c) for c in hist_counts.tolist()],
                        "hist_range": [round(float(hist_edges[0]), 3), round(float(hist_edges[-1]), 3)],
                    },
                }
                if moe_layer_doc is not None:
                    layer_doc["moe"] = moe_layer_doc
                layers_out.append(layer_doc)
                del g_n, u_n, d_n, energy, gate_up_cos, ndelta
                del q_norm_w, k_norm_w, attn_norm_w, ffn_norm_w
        finally:
            if prev_ctx is not None:
                prev_ctx.__exit__(None, None, None)

    circuits_combined = all_adj_circuits + skip2_circuits
    # Compute global telemetry aggregates across active neurons (excluding only dormant 0-down_proj seed petals so
    # frozen active experts with ΔW == 0 are weighted honestly alongside trained active experts).
    e_raw = neuron_bin[:, :, 0].astype(np.float32)
    d_raw = neuron_bin[:, :, 3].astype(np.float32)
    if is_moe:
        active_mask = e_raw > 1e-3
        has_active = bool(active_mask.any())
        e_all = e_raw[active_mask] if has_active else e_raw
        d_all = d_raw[active_mask] if has_active else d_raw
    else:
        e_all = e_raw
        d_all = d_raw
    c_scores = [c["s"] for c in all_adj_circuits]
    if edge_table_out is not None:
        blocks = adj_blocks + skip2_blocks
        table = (torch.cat(blocks) if blocks else torch.zeros(0)).to(torch.float32).numpy().astype("<f4")
        if table.size != edge_table_layout()["count"]:
            raise RuntimeError(f"edge table has {table.size} scores, expected {edge_table_layout()['count']}")
        edge_table_out.append(table)

    if not is_moe:
        arch_doc: dict[str, Any] = {
            "model": "zero-core-1b-gqa",
            "params": 968973331,
            "num_layers": NUM_LAYERS,
            "hidden_size": HIDDEN_SIZE,
            "intermediate_size": INTERMEDIATE_SIZE,
            "num_q_heads": NUM_Q_HEADS,
            "num_kv_heads": NUM_KV_HEADS,
            "head_dim": HEAD_DIM,
            "vocab_size": vocab_sz,
            "total_mlp_neurons": NUM_LAYERS * INTERMEDIATE_SIZE,
            "total_q_heads": NUM_LAYERS * NUM_Q_HEADS,
            "total_kv_heads": NUM_LAYERS * NUM_KV_HEADS,
            "attn_value_residual": True,
        }
        moe_global_summary = None
    else:
        n_exp = int(topo["num_experts"])
        top_k = int(topo["top_k"])
        has_shared = bool(topo["has_shared"])
        has_rb = bool(topo["has_router_bias"])
        non_ffn = (
            vocab_sz * HIDDEN_SIZE
            + NUM_LAYERS * (
                NUM_Q_HEADS * HEAD_DIM * HIDDEN_SIZE
                + 2 * NUM_KV_HEADS * HEAD_DIM * HIDDEN_SIZE
                + HIDDEN_SIZE * NUM_Q_HEADS * HEAD_DIM
                + 2 * HIDDEN_SIZE
                + 2 * HEAD_DIM
            )
            + HIDDEN_SIZE
            + (NUM_LAYERS - 1)
        )
        per_swiglu = 3 * INTERMEDIATE_SIZE * HIDDEN_SIZE
        router_params = NUM_LAYERS * (n_exp * HIDDEN_SIZE + (n_exp if has_rb else 0))
        total_params = non_ffn + NUM_LAYERS * num_slots * per_swiglu + router_params
        active_slots = (1 if has_shared else 0) + top_k
        active_params = non_ffn + NUM_LAYERS * active_slots * per_swiglu + router_params
        arch_doc = {
            "model": f"orrery-moe-{n_exp}x1",
            "params": int(total_params),
            "active_params": int(active_params),
            "num_layers": NUM_LAYERS,
            "hidden_size": HIDDEN_SIZE,
            "intermediate_size": INTERMEDIATE_SIZE,
            "shared_expert_intermediate_size": INTERMEDIATE_SIZE if has_shared else 0,
            "num_experts": n_exp,
            "num_experts_per_tok": top_k,
            "num_expert_slots": num_slots,
            "has_router_bias": has_rb,
            "expert_labels": list(topo.get("expert_labels") or []),
            "num_q_heads": NUM_Q_HEADS,
            "num_kv_heads": NUM_KV_HEADS,
            "head_dim": HEAD_DIM,
            "vocab_size": vocab_sz,
            "total_mlp_neurons": NUM_LAYERS * num_slots * INTERMEDIATE_SIZE,
            "total_q_heads": NUM_LAYERS * NUM_Q_HEADS,
            "total_kv_heads": NUM_LAYERS * NUM_KV_HEADS,
            "attn_value_residual": True,
        }
        moe_global_summary = []
        for s_idx, (_sk, _pf, s_lbl, exp_idx) in enumerate(slots_spec):
            s_rows = [ly["moe"]["slots"][s_idx] for ly in layers_out if "moe" in ly]
            r_vals = [
                ly["moe"]["router_norms"][exp_idx]
                for ly in layers_out
                if "moe" in ly and isinstance(ly["moe"].get("router_norms"), list) and exp_idx >= 0
            ]
            b_vals = [
                ly["moe"]["router_bias"][exp_idx]
                for ly in layers_out
                if "moe" in ly and isinstance(ly["moe"].get("router_bias"), list) and exp_idx >= 0
            ]
            moe_global_summary.append({
                "slot": s_idx,
                "kind": "shared" if exp_idx < 0 else "routed",
                "expert_idx": exp_idx,
                "label": s_lbl,
                "active": any(r["active"] for r in s_rows),
                "mean_energy": round(float(np.mean([r["mean_energy"] for r in s_rows])), 4) if s_rows else 0.0,
                "mean_delta": round(float(np.mean([r["mean_delta"] for r in s_rows])), 4) if s_rows else 0.0,
                "down_norm_mean": round(float(np.mean([r["down_norm_mean"] for r in s_rows])), 4) if s_rows else 0.0,
                "router_norm_mean": round(float(np.mean(r_vals)), 4) if r_vals else None,
                "router_bias_mean": round(float(np.mean(b_vals)), 5) if b_vals else None,
            })

    has_ffn_baseline = bool(prev_src is not None and prev_matches_moe)
    meta_json = {
        "schema": "orrery-neural-map-v1",
        "id": src["id"],
        **({"run_id": src["run_id"]} if src.get("run_id") else {}),
        "label": src["label"],
        "tag": src["tag"],
        "kind": src["kind"],
        "step": src["step"],
        "global_tokens": src["global_tokens"],
        "val_loss": src["val_loss"],
        "val_bpb": src["val_bpb"],
        "eval_step": src.get("eval_step"),
        "eval_targets": src.get("eval_targets"),
        "sync_step": src.get("sync_step"),
        "timestamp_utc": src["timestamp_utc"],
        "prev_id": prev_src["id"] if has_ffn_baseline and prev_src else None,
        # Which artifact these numbers were read from (HF cloud checkpoints only; see snapshot_identity).
        "identity": src.get("identity") if str(src.get("kind") or "") == "hf_cloud" else None,
        "extract_wall_s": round(time.perf_counter() - t0, 2),
        "arch": arch_doc,
        "global_stats": {
            "final_norm_mean": final_norm_mean,
            "final_norm_std": final_norm_std,
            "neuron_energy_mean": round(float(e_all.mean()), 4),
            "neuron_energy_p95": round(float(np.percentile(e_all, 95)), 4),
            "neuron_energy_p99": round(float(np.percentile(e_all, 99)), 4),
            "neuron_delta_mean": round(float(d_all.mean()), 4),
            "neuron_delta_p95": round(float(np.percentile(d_all, 95)), 4),
            "circuit_mean": round(float(np.mean(c_scores)), 5) if c_scores else 0.0,
            "circuit_max": round(float(np.max(c_scores)), 5) if c_scores else 0.0,
            "value_resid_gains": [ly["value_resid_gain"] for ly in layers_out],
            **({"moe_slots": moe_global_summary} if moe_global_summary is not None else {}),
        },
        "layers": layers_out,
        "circuits": circuits_combined,
        "embeddings": embeddings_out,
    }
    _recompute_circuit_deltas(meta_json, prev_json)
    return meta_json, neuron_bin.tobytes()


def sync_all(
    run_dir: Path = RUN_DIR,
    force: bool = False,
    *,
    tok_dir: Path | None = None,
    out_dir: Path | None = None,
) -> dict[str, Any]:
    """Scan checkpoints, extract missing snapshots on CPU, preserve rotated historical snapshots, and write index.json."""
    run_dir = Path(run_dir).resolve()
    target_out = Path(out_dir).resolve() if out_dir is not None else (run_dir / "neural_map")
    snap_dir = target_out / "snapshots"
    basis_path = target_out / "semantic_basis.npy"
    resolved_tok_dir = (
        Path(tok_dir).resolve()
        if tok_dir is not None
        else Path(os.environ.get("ORRERY_TOK_DIR") or (run_dir / "tokenizer"))
    )

    snap_dir.mkdir(parents=True, exist_ok=True)
    live_sources = discover_sources(run_dir)
    live_by_id = {s["id"]: s for s in live_sources}

    # Preserve ALL previously extracted snapshots (.json + .bin) in snap_dir so checkpoint rotation
    # (`--keep-last 2`) never deletes historical morph points from the timeline on Rescan!
    archived_by_id: dict[str, dict[str, Any]] = {}
    for jf in sorted(snap_dir.glob("*.json")):
        if jf.name in ("index.json", "index.json.tmp") or jf.name.endswith(".tmp"):
            continue
        bf = jf.with_suffix(".bin")
        if not bf.is_file():
            continue
        try:
            doc = json.loads(jf.read_text(encoding="utf-8"))
            sid = str(doc.get("id") or jf.stem)
            if sid not in live_by_id:
                kind = doc.get("kind") or "archived_pt"
                archived_by_id[sid] = {
                    "id": sid,
                    "label": format_snapshot_label(doc.get("global_tokens"), doc.get("step"), kind=kind),
                    "tag": doc.get("tag") or sid,
                    "kind": kind,
                    "path": None,
                    "step": doc.get("step"),
                    "global_tokens": doc.get("global_tokens"),
                    "val_loss": doc.get("val_loss"),
                    "val_bpb": doc.get("val_bpb"),
                    "timestamp_utc": doc.get("timestamp_utc") or "",
                    "mtime": jf.stat().st_mtime,
                }
        except Exception:
            continue

    all_items = list(live_sources) + list(archived_by_id.values())
    all_items.sort(key=lambda r: (r["global_tokens"] if r["global_tokens"] is not None else -1, r["step"] or 0, r.get("mtime") or 0))
    if not all_items:
        return {"snapshots": [], "error": "no checkpoints found"}

    basis = (
        load_or_build_semantic_basis(live_sources, out_dir=target_out)
        if live_sources
        else np.load(basis_path).astype(np.float32)
    )
    emb_tokens = select_embedding_tokens(resolved_tok_dir)

    index_entries: list[dict[str, Any]] = []
    seen_json_by_id: dict[str, dict[str, Any]] = {}
    prev_live_src: dict[str, Any] | None = None
    prev_json: dict[str, Any] | None = None
    prev_table: np.ndarray | None = None   # full edge table of prev_json (None for snapshots older than the table)

    for src in all_items:
        jpath = snap_dir / f"{src['id']}.json"
        bpath = snap_dir / f"{src['id']}.bin"
        epath = snap_dir / f"{src['id']}.edges.f32"
        cur_table: np.ndarray | None = None
        has_live_file = src.get("path") is not None and Path(src["path"]).is_file()
        need = (force and has_live_file) or (not jpath.is_file()) or (not bpath.is_file())

        cached = None
        if not need and has_live_file and src.get("kind") == "live_pt" and src.get("run_id"):
            cached = json.loads(jpath.read_text(encoding="utf-8"))
            # Legacy snapshots had no run id. Only upgrade them in place when the
            # original step and recorded checkpoint timestamp still match.
            need = not _matches_saved_run(cached, src)
        if need and has_live_file:
            print(f"[neural-map] Extracting {src['id']} ({src['label']}) from {src['path'].name}...", flush=True)
            tables: list[np.ndarray] = []
            cur_json, bin_bytes = extract_snapshot(src, prev_live_src, basis, emb_tokens, prev_json, edge_table_out=tables)
            cur_table = tables[0]
            edge_bytes = cur_table.tobytes()
            cur_json["edge_table"] = edge_table_descriptor(src["id"], len(edge_bytes))
            tmp_e = epath.with_suffix(".f32.tmp")
            tmp_e.write_bytes(edge_bytes)
            os.replace(tmp_e, epath)
            tmp_b = bpath.with_suffix(".bin.tmp")
            tmp_j = jpath.with_suffix(".json.tmp")
            tmp_b.write_bytes(bin_bytes)
            tmp_j.write_text(json.dumps(cur_json, separators=(",", ":"), allow_nan=False), encoding="utf-8")
            os.replace(tmp_b, bpath)
            os.replace(tmp_j, jpath)
            print(
                f"  done in {cur_json['extract_wall_s']}s | bin={len(bin_bytes):,}B "
                f"json={jpath.stat().st_size:,}B | energy_mean={cur_json['global_stats']['neuron_energy_mean']} "
                f"circuit_mean={cur_json['global_stats']['circuit_mean']}",
                flush=True,
            )
        else:
            cur_json = cached or json.loads(jpath.read_text(encoding="utf-8"))
            cur_table = load_edge_table(snap_dir, cur_json)  # None for a snapshot extracted before the table existed
        on_disk = json.dumps([cur_json.get("label"), cur_json.get("circuits"), cur_json.get("global_stats"),
                              cur_json.get("global_tokens"), cur_json.get("val_loss"), cur_json.get("val_bpb"),
                              cur_json.get("diloco_version"), cur_json.get("run_id"), cur_json.get("eval_step"),
                              cur_json.get("eval_targets"), cur_json.get("sync_step")], sort_keys=True)
        if has_live_file and src.get("kind") == "live_pt":
            # Historical measurements can be corrected without re-reading the checkpoint weights.
            for key in ("global_tokens", "val_loss", "val_bpb", "diloco_version", "run_id",
                        "eval_step", "eval_targets", "sync_step"):
                cur_json[key] = src.get(key)

        # Normalize label, recompute exact circuit deltas against visible preceding snapshot,
        # and annotate exact weight-delta baseline & token-rate normalized plasticity.
        norm_label = format_snapshot_label(
            cur_json.get("global_tokens"),
            cur_json.get("step"),
            kind=cur_json.get("kind"),
        )
        cur_json["label"] = norm_label

        def _same_ffn_shape(a_doc: dict[str, Any] | None, b_doc: dict[str, Any] | None) -> bool:
            if not a_doc or not b_doc:
                return False
            aa = a_doc.get("arch") or {}
            ba = b_doc.get("arch") or {}
            return int(aa.get("num_expert_slots") or 1) == int(ba.get("num_expert_slots") or 1) and int(aa.get("num_experts") or 1) == int(ba.get("num_experts") or 1)

        # Identify true weight-delta baseline (only when FFN topology matches, never attributing single-snapshot spread across Dense<->MoE)
        orig_prev_id = cur_json.get("prev_id")
        base_doc = seen_json_by_id.get(orig_prev_id) if orig_prev_id else (prev_json if _same_ffn_shape(cur_json, prev_json) else None)
        if base_doc is not None and not _same_ffn_shape(cur_json, base_doc):
            base_doc = None
        if base_doc is None and orig_prev_id is not None and prev_json is not None and _same_ffn_shape(cur_json, prev_json):
            base_doc = prev_json

        _recompute_circuit_deltas(cur_json, prev_json, prev_table)
        _annotate_gap_metrics(
            cur_json,
            base_doc,
            delta_baseline_id=base_doc.get("id") if base_doc else None,
            delta_baseline_tokens=base_doc.get("global_tokens") if base_doc else None,
            delta_baseline_label=base_doc.get("label") if base_doc else None,
        )
        cur_json["timeline_prev_id"] = prev_json.get("id") if prev_json else None
        # Rewrite the snapshot only when its label, circuit deltas or aggregates actually changed.
        if on_disk != json.dumps([cur_json.get("label"), cur_json.get("circuits"), cur_json.get("global_stats"),
                                  cur_json.get("global_tokens"), cur_json.get("val_loss"), cur_json.get("val_bpb"),
                                  cur_json.get("diloco_version"), cur_json.get("run_id"), cur_json.get("eval_step"),
                              cur_json.get("eval_targets"), cur_json.get("sync_step")], sort_keys=True):
            tmp_j = jpath.with_suffix(".json.tmp")
            tmp_j.write_text(json.dumps(cur_json, separators=(",", ":"), allow_nan=False), encoding="utf-8")
            os.replace(tmp_j, jpath)

        seen_json_by_id[cur_json["id"]] = cur_json
        index_entries.append({
            "id": cur_json["id"],
            "label": cur_json["label"],
            "tag": cur_json["tag"],
            "kind": cur_json["kind"],
            "step": cur_json["step"],
            "global_tokens": cur_json["global_tokens"],
            "val_loss": cur_json["val_loss"],
            "val_bpb": cur_json["val_bpb"],
            "timestamp_utc": cur_json["timestamp_utc"],
            "prev_id": cur_json.get("prev_id"),
            "timeline_prev_id": cur_json.get("timeline_prev_id"),
            "delta_baseline_id": cur_json.get("delta_baseline_id"),
            "delta_baseline_label": cur_json.get("delta_baseline_label"),
            "delta_tokens": cur_json.get("delta_tokens", 0),
            "identity": snapshot_identity_of_doc(cur_json),
            "global_stats": cur_json["global_stats"],
            "json_url": f"/api/snapshot/{cur_json['id']}.json",
            "bin_url": f"/api/snapshot/{cur_json['id']}.bin",
        })
        if has_live_file:
            prev_live_src = src
        prev_json = cur_json
        prev_table = cur_table

    index_doc = {
        "updated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "count": len(index_entries),
        "snapshots": index_entries,
    }
    tmp_idx = snap_dir / "index.json.tmp"
    tmp_idx.write_text(json.dumps(index_doc, indent=2), encoding="utf-8")
    os.replace(tmp_idx, snap_dir / "index.json")
    return index_doc


def main() -> int:
    ap = argparse.ArgumentParser(description="Extract real Orrery 1B 3D neural map telemetry (CPU-only).")
    ap.add_argument("--run-dir", type=Path, default=RUN_DIR)
    ap.add_argument("--tok-dir", type=Path, default=None)
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    idx = sync_all(args.run_dir, force=args.force, tok_dir=args.tok_dir, out_dir=args.out_dir)
    print(f"EXTRACTOR_OK count={idx.get('count')} snapshots={[s['label'] for s in idx.get('snapshots', [])]}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
