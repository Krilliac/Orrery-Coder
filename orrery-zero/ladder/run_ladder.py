"""Orrery-Zero experiment-ladder runner: one receipt per (rung, seed), resumable, with a KEEP/DROP/TIE summary.

Measurement hygiene (the numbers from this runner decide the architecture):

* Training is timed in segments that are closed by ``cuda.synchronize`` only at eval boundaries and at the
  warm-up boundary. There is no per-step host sync: the per-step loss is written into a device buffer and read
  back every LOG_EVERY (50) steps and at the end. Evaluation and the first ``warmup_steps`` steps (compile,
  autotune, allocator and optimizer-state warm-up) are NOT in ``warm_tok_s``. ``compile_seconds_est`` is the
  warm-up time minus what the same number of steady steps would have cost.
* Peak VRAM is ``max_memory_allocated`` over the steady training segments only (the peak counter is reset when a
  steady segment opens and read when it closes, before any eval).
* Data order depends on the seed (``PinnedShardLoader(randomize_first_epoch=True, epoch_seed=seed)``); the val
  shard is always read from offset 0 so every run scores the same tokens.
* Evaluation runs in ``model.eval()`` under ``torch.no_grad`` with the SAME bf16 autocast path as training and
  with the blocks UNcompiled (compiled blocks are swapped for their ``_orig_mod`` for the duration of the eval so a
  ragged held-out document length cannot trigger recompiles). Held-out bits per byte are scored at the trained
  window: ``score_bpb(max_seq_len=seq_len, exact_window=True, strict_window=True)``.
* Bytes for the val-shard bpb come from a token-id -> UTF-8 byte-length table built once from the byte-level BPE
  vocabulary (special/added special tokens count 0 bytes). The table is cross-checked against ``len(text.encode())``
  on a few strings before it is used. The loss of special tokens (BOS/EOS boundaries) is part of the val-shard NLL
  and carries 0 bytes; the held-out documents (``score_bpb``) score only text tokens.
* A receipt is skipped on re-invocation only if its status is MEASURED and its ``spec_hash`` (run spec + data
  manifest + tokenizer + held-out content + scorer hashes) matches the one computed now; a MEASURED receipt for a different spec is STALE and
  stops the run instead of being silently reused (``--force`` re-runs it).

Usage::

    python run_ladder.py --rungs rungs.json --only Q0 Q4 --seeds 1337 2027
    python run_ladder.py --rungs rungs.json --list
    python run_ladder.py --rungs rungs.json --summarize [--metric auto|val|heldout|lang_macro|lang_macro_disjoint] [--json]
    python run_ladder.py --rungs rungs.json --summarize --metric lang_macro_disjoint --allow-incomplete-provenance
    python run_ladder.py --rungs rungs.json --heldout-lang-dir <corpus_ml/split/heldout> [--heldout-lang-tokens 200000]

Per-language held-out bpb (optional, off unless ``heldout_lang_dir`` / ``--heldout-lang-dir`` is set): the final eval of
a quality rung also scores ``<lang>.jsonl`` files of that directory (documents formatted exactly as the multi-language
shard builder formats them, same tokenizer, main-head CE only, trained window), ~``heldout_lang_tokens`` scored tokens
per language, documents picked by a seeded content hash so every run scores the same ones. ``--summarize`` then also
knows ``lang_macro`` and ``lang_macro_disjoint``. The latter scores held-out repositories absent from the known training
inventory. Receipts report training occurrences with unknown repository and their source-text UTF-8 bytes, overall and
by language. Summaries require complete training provenance by default. ``--allow-incomplete-provenance`` labels
provenance-override scores and comparisons. For legacy shards, factory/derive_training_repositories.py can recover exact
counts in a manifest-bound sidecar. Both metrics share one scoring pass. Empty held-out language files are listed
separately, and held-out documents with unknown repository identity contribute only to the ordinary metric.

``compile_mode="blocks"`` compiles each transformer block. Historical ``compile_mode="model"`` has exactly the same
meaning in ladder receipts. ``train_lm.py`` uses its own ``model`` mode for whole-model compilation.
"""

from __future__ import annotations

import argparse
import ast
import contextlib
import copy
import functools
import gc
import hashlib
import importlib
import json
import math
import os
import platform
import re
import statistics
import subprocess
import sys
import time
import traceback
from importlib.util import resolve_name
from pathlib import Path
from typing import Any, Iterator, Sequence

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
for _p in (str(REPO_ROOT),):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from orrery.artifact_paths import portable_value, resolve_work_root
from orrery.bpb import (  # noqa: E402,F401  (re-exported: moved to orrery/bpb.py, plan C5-B)
    SPECIAL_SAMPLE_TEXTS,
    _bytes_to_unicode,
    bpb,
    build_byte_length_table,
    check_byte_length_table,
)

WORK_ROOT = resolve_work_root(REPO_ROOT)

DEFAULT_DATA_DIR = WORK_ROOT / "orrery-zero" / "pretrain_shards"
DEFAULT_TOKENIZER_DIR = WORK_ROOT / "orrery-zero" / "tokenizer" / "tok32k_code_v2"
DEFAULT_OUT_DIR = WORK_ROOT / "orrery-zero" / "ladder_runs"
DEFAULT_RUNGS = HERE / "rungs.json"

RECEIPT_SCHEMA = "orrery-ladder-receipt-v1"
RUNGS_SCHEMA = "orrery-ladder-rungs-v1"

# Every run field with its default. rungs.json "defaults" and each rung's "run" override these (dicts are merged).
RUN_DEFAULTS: dict[str, Any] = {
    "preset": "zero-core-62m-gqa",
    "config_overrides": {},
    "loader_opts": {"doc_shuffle": False, "fim_rate": 0.0},
    "muon_lr": 2e-3,
    "adam_lr": 6e-4,
    "weight_decay": 0.05,
    "optim_opts": {},  # training-dynamics options, see OPTIM_OPT_DEFAULTS; {} = the baseline optimizer and loss
    "seq_len": 2048,
    "batch_size": 8,
    "grad_accum": 2,
    "tokens": 50_000_000,
    "compile_mode": "model",  # legacy name for transformer-block compilation; "blocks" is the explicit alias
    "tf32": True,
    "attn_backend": "auto",
    "deltanet_backend": "auto",
    "intra_doc_backend": "auto",  # intra-document mask path: auto | flex | sdpa (plan 2f); hashed only when not "auto"
    "eval": "full",  # "none" = throughput rung: train CE only, no val / held-out passes
    "warmup_steps": 3,  # steps excluded from warm tok/s and peak VRAM (compile + allocator + optimizer state)
    "eval_points": 4,  # cheap intermediate evals at i/(n+1) of the run, plus the final full eval
    "val_tokens": 1_000_000,  # final val-shard bpb: at least this many scored tokens
    "val_tokens_mid": 262_144,
    "heldout_docs_mid": 64,  # intermediate evals score only the primary held-out set, this many docs
    "heldout_lang_dir": None,  # dir of <lang>.jsonl held-out files: per-language bpb in the final eval (None = off)
    "heldout_lang_tokens": 200_000,  # scored tokens per language (only used when heldout_lang_dir is set)
    "tail_evals": None,  # {"count": K, "every_steps": E}: full evals at the last K points (E steps apart, the final one included)
    "save_checkpoints": None,  # {"final": bool, "tail": bool}: save_pretrained into <out>/ckpt/<rung>__s<seed>/
    "recall_probes": None,  # synthetic recall probes (eval/recall_probes.py): None = off, else a config dict, see RECALL_PROBE_KEYS
    "seed": 1337,
    "rung": "adhoc",
}
RUN_KEYS = tuple(RUN_DEFAULTS)
LANG_EVAL_KEYS = ("heldout_lang_dir", "heldout_lang_tokens")
# The ONLY spec fields the command line may override (--heldout-lang-dir / --heldout-lang-tokens). A receipt records the
# ones it was launched with under ``cli_overrides`` and the staleness check re-applies exactly those (allow list).
CLI_OVERRIDE_KEYS = LANG_EVAL_KEYS
RECALL_EVAL_KEYS = ("recall_probes",)
# Checkpoint / tail-eval seam (plan C5-CK): both None = off, and then absent from the spec hash.
CKPT_SPEC_KEYS = ("tail_evals", "save_checkpoints")
INTRA_DOC_BACKEND_DEFAULT = "auto"
INTRA_DOC_BACKENDS = ("auto", "flex", "sdpa")
TAIL_EVAL_KEYS = ("count", "every_steps")
SAVE_CHECKPOINT_KEYS = ("final", "tail")
# ``recall_probes`` config keys with their defaults (the resolved config, not the sparse spec value, is what a run uses).
RECALL_PROBE_DEFAULTS: dict[str, Any] = {
    "seed": 1337,
    "kinds": ["mqar_py", "kv_json", "kv_en"],
    "n_values": [4, 16, 64],
    "fills": [0, 512, "fill"],
    "items_per_cell": 4,
    "mid_per_cell": 1,  # the cheap subset scored at intermediate eval points: first k items of every cell
    "margin": 16,
    "batch_size": 4,
}
RECALL_PROBE_KEYS = tuple(RECALL_PROBE_DEFAULTS)
# Known ``optim_opts`` keys with their off/baseline values. ``normuon`` .. ``lm_head_lr_mult`` are keyword arguments of
# ``HybridMuonAdamW.from_model``; ``z_loss_coef`` is applied to the model (OrreryForCausalLM.z_loss_coef). All are
# export-free: they only change how weights are trained, never the exported Qwen3 inference graph.
OPTIM_OPT_DEFAULTS: dict[str, Any] = {
    "normuon": False,
    "normuon_beta2": 0.95,
    "ns_coeffs": "default",
    "cautious_wd": False,
    "z_loss_coef": 0.0,
    "embed_lr_mult": 1.0,
    "lm_head_lr_mult": 1.0,
    "mu_centering": False,  # C5-MU: subtract the mean embedding row after every opt.step() (tied embeddings only)
    "mu_loss_coef": 0.0,  # C5-MU: add coef * ||mean embedding row||^2 to the loss (tied embeddings only)
}
OPTIM_OPT_KEYS = tuple(OPTIM_OPT_DEFAULTS)
# Keys that are NOT keyword arguments of ``HybridMuonAdamW.from_model``: applied to the model or the training step.
NON_OPTIMIZER_OPT_KEYS = ("z_loss_coef", "mu_centering", "mu_loss_coef")
# Keys that stay out of the spec hash while at their default, so receipts measured before they existed keep their hash.
HASH_NEUTRAL_OPT_KEYS = ("mu_centering", "mu_loss_coef")
NS_COEFF_CHOICES = ("default", "polar_express")
LOADER_KEYS = ("doc_shuffle", "fim_rate", "fim_spm_rate", "bos_id", "fim_ids", "randomize_first_epoch")
COMPILE_MODES = ("blocks", "model", "none")
EVAL_MODES = ("full", "none")
LOG_EVERY = 50
EVAL_BATCH_SIZE = 8  # val-shard eval batch: fixed, so the scored windows never depend on the TRAINING batch_size
LAST_N = 50
WARMUP_FRAC = 0.05
DECAY_FRAC = 0.15
# spec fields that must be identical between a candidate and its baseline for a quality comparison / a throughput one
QUALITY_INVARIANT_SPEC = ("seq_len", "tokens", "eval", "val_tokens", "tf32")
THROUGHPUT_INVARIANT_SPEC = (
    "preset", "config_overrides", "loader_opts", "seq_len", "batch_size", "grad_accum", "tokens", "tf32", "attn_backend",
    "deltanet_backend", "eval",
)
# spec fields a throughput rung with ``allow_arch_change`` may differ in from its baseline (the architecture under test)
ARCH_SPEC_FIELDS = ("preset", "config_overrides")
ENV_INVARIANT = ("torch", "triton", "fla", "device_name")


# --------------------------------------------------------------------------------------------------------------
# rungs.json handling
# --------------------------------------------------------------------------------------------------------------
def _merge(base: dict[str, Any], over: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(base)
    for key, val in over.items():
        if isinstance(val, dict) and isinstance(out.get(key), dict):
            out[key] = _merge(out[key], val)
        else:
            out[key] = copy.deepcopy(val)
    return out


def load_rungs(path: Path) -> dict[str, Any]:
    doc = json.loads(Path(path).read_text(encoding="utf-8"))
    if doc.get("schema") != RUNGS_SCHEMA:
        raise ValueError(f"{path}: schema must be {RUNGS_SCHEMA!r}, got {doc.get('schema')!r}")
    ids = [r["id"] for r in doc["rungs"]]
    if len(set(ids)) != len(ids):
        dup = sorted({i for i in ids if ids.count(i) > 1})
        raise ValueError(f"{path}: duplicate rung ids {dup}")
    if doc.get("baseline") not in ids:
        raise ValueError(f"{path}: baseline {doc.get('baseline')!r} is not a rung id")
    for rung in doc["rungs"]:
        unknown = set(rung.get("run", {})) - set(RUN_KEYS)
        if unknown:
            raise ValueError(f"{path}: rung {rung['id']} has unknown run fields {sorted(unknown)}")
        cmp_to = rung.get("compare_to")
        if cmp_to is not None and cmp_to not in ids:
            raise ValueError(f"{path}: rung {rung['id']} compare_to {cmp_to!r} is not a rung id")
    unknown = set(doc.get("defaults", {})) - set(RUN_KEYS) - {"seeds"}
    if unknown:
        raise ValueError(f"{path}: defaults has unknown fields {sorted(unknown)}")
    return doc


def compile_scope(mode: str) -> str:
    """Ladder's legacy ``model`` mode has always compiled individual transformer blocks."""
    return "transformer-blocks" if mode in ("blocks", "model") else "eager"


def validate_spec(spec: dict[str, Any]) -> None:
    if spec["compile_mode"] not in COMPILE_MODES:
        raise ValueError(f"{spec['rung']}: compile_mode must be one of {COMPILE_MODES}, got {spec['compile_mode']!r}")
    if spec["eval"] not in EVAL_MODES:
        raise ValueError(f"{spec['rung']}: eval must be one of {EVAL_MODES}, got {spec['eval']!r}")
    bad = set(spec["loader_opts"]) - set(LOADER_KEYS)
    if bad:
        raise ValueError(f"{spec['rung']}: unknown loader_opts {sorted(bad)}")
    if spec["loader_opts"].get("randomize_first_epoch", True) is not True:
        raise ValueError(f"{spec['rung']}: randomize_first_epoch must stay True (the seed must change the data order)")
    for key in ("seq_len", "batch_size", "grad_accum", "tokens", "warmup_steps"):
        if int(spec[key]) < 1:
            raise ValueError(f"{spec['rung']}: {key} must be >= 1, got {spec[key]!r}")
    for key in ("muon_lr", "adam_lr", "weight_decay"):
        if not (float(spec[key]) >= 0.0):
            raise ValueError(f"{spec['rung']}: {key} must be >= 0, got {spec[key]!r}")
    if int(spec["eval_points"]) < 0:
        raise ValueError(f"{spec['rung']}: eval_points must be >= 0")
    lang_dir = spec.get("heldout_lang_dir")
    if lang_dir is not None:
        if not isinstance(lang_dir, str) or not lang_dir:
            raise ValueError(f"{spec['rung']}: heldout_lang_dir must be a non-empty path string or null, got {lang_dir!r}")
        if spec["eval"] != "full":
            raise ValueError(f"{spec['rung']}: heldout_lang_dir needs eval='full' (throughput rungs run no evaluation)")
        if int(spec.get("heldout_lang_tokens", 0)) < 2:
            raise ValueError(f"{spec['rung']}: heldout_lang_tokens must be >= 2, got {spec.get('heldout_lang_tokens')!r}")
    if spec.get("intra_doc_backend", INTRA_DOC_BACKEND_DEFAULT) not in INTRA_DOC_BACKENDS:
        raise ValueError(
            f"{spec['rung']}: intra_doc_backend must be one of {list(INTRA_DOC_BACKENDS)}, got {spec.get('intra_doc_backend')!r}"
        )
    validate_recall_probes(spec)
    validate_checkpoint_options(spec)
    validate_optim_opts(spec["rung"], spec["optim_opts"])


def validate_checkpoint_options(spec: dict[str, Any]) -> None:
    """``tail_evals`` / ``save_checkpoints`` (plan C5-CK): unknown keys and wrong types are errors, never silently off."""
    rung = spec["rung"]
    tail, save = spec.get("tail_evals"), spec.get("save_checkpoints")
    if tail is not None:
        if not isinstance(tail, dict) or set(tail) != set(TAIL_EVAL_KEYS):
            raise ValueError(f"{rung}: tail_evals must be an object with exactly {list(TAIL_EVAL_KEYS)}, got {tail!r}")
        for key in TAIL_EVAL_KEYS:
            if isinstance(tail[key], bool) or not isinstance(tail[key], int) or tail[key] < 1:
                raise ValueError(f"{rung}: tail_evals.{key} must be an integer >= 1, got {tail[key]!r}")
        if spec["eval"] != "full":
            raise ValueError(f"{rung}: tail_evals needs eval='full' (throughput rungs run no evaluation)")
    if save is not None:
        if not isinstance(save, dict) or not save or set(save) - set(SAVE_CHECKPOINT_KEYS):
            raise ValueError(f"{rung}: save_checkpoints must be a non-empty object with keys from {list(SAVE_CHECKPOINT_KEYS)}, got {save!r}")
        for key, val in save.items():
            if not isinstance(val, bool):
                raise ValueError(f"{rung}: save_checkpoints.{key} must be a boolean, got {val!r}")
        if save.get("tail") and tail is None:
            raise ValueError(f"{rung}: save_checkpoints.tail needs tail_evals (it saves at the tail eval points)")


def tail_eval_steps(total_steps: int, count: int, every_steps: int) -> list[int]:
    """Steps of the last ``count`` evals, ``every_steps`` apart, ending at ``total_steps`` (the final eval, included)."""
    steps = [total_steps - every_steps * i for i in range(int(count) - 1, -1, -1)]
    if steps[0] < 1:
        raise ValueError(
            f"tail_evals count={count} every_steps={every_steps} starts at step {steps[0]} of a {total_steps}-step run"
        )
    return steps


def save_run_checkpoint(model: Any, path: Path) -> dict[str, Any]:
    """``save_pretrained`` of the current weights (blocks swapped back to eager, so no ``_orig_mod`` keys); returns the
    record that goes into the receipt. Weights keep the training dtype (fp32 master weights under bf16 autocast)."""
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    with eager_blocks(model):
        model.save_pretrained(path, safe_serialization=True)
    weights = path / "model.safetensors"
    return {"weights_sha256": _sha256_file(weights) if weights.is_file() else None,
            "weights_bytes": weights.stat().st_size if weights.is_file() else None}


_RECALL_PROBES_MODULE = "recall_probes"
_RESTAMP_MODULE = "restamp_tokenizer"


def _recall_probes_module():
    """``orrery-zero/eval/recall_probes.py`` (a bare-name module, like run_e1_harness)."""
    eval_dir = REPO_ROOT / "orrery-zero" / "eval"
    if str(eval_dir) not in sys.path:
        sys.path.insert(0, str(eval_dir))
    # A variable module name keeps this out of code_hashes()'s import closure (it only follows constant names): the
    # probe generator is hashed into evaluation_identity only when a spec turns the probes on (generator_sha256).
    return importlib.import_module(_RECALL_PROBES_MODULE)


def recall_probe_config(spec: dict[str, Any]) -> dict[str, Any] | None:
    """The resolved ``recall_probes`` config of a spec (defaults filled in), or None when the probes are off."""
    cfg = spec.get("recall_probes")
    return None if cfg is None else {**copy.deepcopy(RECALL_PROBE_DEFAULTS), **cfg}


def validate_recall_probes(spec: dict[str, Any]) -> None:
    cfg = spec.get("recall_probes")
    if cfg is None:
        return
    rung = spec["rung"]
    if not isinstance(cfg, dict):
        raise ValueError(f"{rung}: recall_probes must be an object or null, got {type(cfg).__name__}")
    bad = set(cfg) - set(RECALL_PROBE_KEYS)
    if bad:
        raise ValueError(f"{rung}: unknown recall_probes keys {sorted(bad)}; known: {list(RECALL_PROBE_KEYS)}")
    if spec["eval"] != "full":
        raise ValueError(f"{rung}: recall_probes needs eval='full' (throughput rungs run no evaluation)")
    full = recall_probe_config(spec)
    for key in ("items_per_cell", "mid_per_cell", "batch_size", "seed", "margin"):
        if isinstance(full[key], bool) or not isinstance(full[key], int):
            raise ValueError(f"{rung}: recall_probes.{key} must be an integer, got {full[key]!r}")
    for key in ("items_per_cell", "mid_per_cell", "batch_size"):
        if full[key] < 1:
            raise ValueError(f"{rung}: recall_probes.{key} must be >= 1, got {full[key]!r}")
    if full["margin"] < 0:
        raise ValueError(f"{rung}: recall_probes.margin must be >= 0")
    for key in ("kinds", "n_values", "fills"):
        if not isinstance(full[key], list) or not full[key]:
            raise ValueError(f"{rung}: recall_probes.{key} must be a non-empty list, got {full[key]!r}")
    _rp = _recall_probes_module()
    unknown = [k for k in full["kinds"] if k not in _rp.KINDS]
    if unknown:
        raise ValueError(f"{rung}: unknown recall_probes.kinds {unknown}; known: {list(_rp.KINDS)}")
    if any(isinstance(n, bool) or not isinstance(n, int) or n < 2 for n in full["n_values"]):
        raise ValueError(f"{rung}: recall_probes.n_values must be integers >= 2, got {full['n_values']!r}")
    if any(f != "fill" and (isinstance(f, bool) or not isinstance(f, int) or f < 0) for f in full["fills"]):
        raise ValueError(f"{rung}: recall_probes.fills must be non-negative integers or 'fill', got {full['fills']!r}")


def validate_optim_opts(rung: str, opts: Any) -> None:
    """Reject unknown keys (a misspelt option would silently run as the baseline) and out-of-range values."""
    if not isinstance(opts, dict):
        raise ValueError(f"{rung}: optim_opts must be an object, got {type(opts).__name__}")
    bad = set(opts) - set(OPTIM_OPT_KEYS)
    if bad:
        raise ValueError(f"{rung}: unknown optim_opts {sorted(bad)}; known: {list(OPTIM_OPT_KEYS)}")
    for key in ("normuon", "cautious_wd", "mu_centering"):
        if key in opts and not isinstance(opts[key], bool):
            raise ValueError(f"{rung}: optim_opts.{key} must be a boolean, got {opts[key]!r}")
    if "ns_coeffs" in opts and opts["ns_coeffs"] not in NS_COEFF_CHOICES:
        raise ValueError(f"{rung}: optim_opts.ns_coeffs must be one of {NS_COEFF_CHOICES}, got {opts['ns_coeffs']!r}")
    for key in ("normuon_beta2", "z_loss_coef", "embed_lr_mult", "lm_head_lr_mult", "mu_loss_coef"):
        if key in opts and (isinstance(opts[key], bool) or not isinstance(opts[key], (int, float))):
            raise ValueError(f"{rung}: optim_opts.{key} must be a number, got {opts[key]!r}")
    if "normuon_beta2" in opts and not (0.0 <= float(opts["normuon_beta2"]) < 1.0):
        raise ValueError(f"{rung}: optim_opts.normuon_beta2 must be in [0, 1), got {opts['normuon_beta2']!r}")
    if "z_loss_coef" in opts and not (float(opts["z_loss_coef"]) >= 0.0):
        raise ValueError(f"{rung}: optim_opts.z_loss_coef must be >= 0, got {opts['z_loss_coef']!r}")
    if "mu_loss_coef" in opts and not (float(opts["mu_loss_coef"]) >= 0.0 and math.isfinite(float(opts["mu_loss_coef"]))):
        raise ValueError(f"{rung}: optim_opts.mu_loss_coef must be a finite number >= 0, got {opts['mu_loss_coef']!r}")
    for key in ("embed_lr_mult", "lm_head_lr_mult"):
        if key in opts and not (float(opts[key]) > 0.0):
            raise ValueError(f"{rung}: optim_opts.{key} must be > 0, got {opts[key]!r}")


def expand_runs(
    doc: dict[str, Any], only: Sequence[str] | None = None, seeds: Sequence[int] | None = None
) -> list[tuple[dict[str, Any], dict[str, Any]]]:
    """Return ``[(spec, meta)]`` for the selected rungs. ``only`` matches a rung id or its ``group``."""
    rungs = doc["rungs"]
    if only:
        known = {r["id"] for r in rungs} | {r.get("group") for r in rungs if r.get("group")}
        missing = [o for o in only if o not in known]
        if missing:
            raise ValueError(f"unknown rung id(s)/group(s) {missing}; known ids: {sorted(r['id'] for r in rungs)}")
        rungs = [r for r in rungs if r["id"] in only or r.get("group") in only]
    default_seeds = list(doc.get("defaults", {}).get("seeds", [RUN_DEFAULTS["seed"]]))
    base = _merge(RUN_DEFAULTS, {k: v for k, v in doc.get("defaults", {}).items() if k != "seeds"})
    out: list[tuple[dict[str, Any], dict[str, Any]]] = []
    for rung in rungs:
        meta = {
            "rung": rung["id"],
            "group": rung.get("group", rung["id"]),
            "kind": rung.get("kind", "quality"),
            "export_cost": bool(rung.get("export_cost", False)),
            "compare_to": rung.get("compare_to", None if rung["id"] == doc["baseline"] else doc["baseline"]),
            "description": rung.get("description", ""),
            "adopt_min_gain": float(rung.get("adopt_min_gain", 0.20)),
            "loss_tol": float(rung.get("loss_tol", 0.02)),
        }
        for seed in (list(seeds) if seeds else list(rung.get("seeds", default_seeds))):
            spec = _merge(base, rung.get("run", {}))
            spec["rung"] = rung["id"]
            spec["seed"] = int(seed)
            validate_spec(spec)
            out.append((spec, meta))
    return out


def resolve_lang_dir(lang_dir: str | Path) -> Path:
    """The directory a spec's ``heldout_lang_dir`` names. A relative path (as written in rungs.json, and hashed as
    written so receipts are portable across checkouts) is relative to the data root; the receipt records the resolved one."""
    p = Path(lang_dir)
    return p if p.is_absolute() else (WORK_ROOT / p).resolve()


def lang_heldout_problems(runs: Sequence[tuple[dict[str, Any], dict[str, Any]]], tokenizer_dir: Path) -> list[str]:
    """Preflight of the per-language held-out evaluation, before any training: every distinct ``heldout_lang_dir`` must
    be a directory with ``<lang>.jsonl`` files, and the shard tokenizer must encode ``<|file_sep|>`` as one special token
    (the old code-only tokenizer/shards cannot be paired with the multi-language held-out sets). Returns messages naming
    the rungs; empty when everything is usable (or no run sets the option)."""
    by_dir: dict[str, list[str]] = {}
    for spec, _meta in runs:
        if spec.get("heldout_lang_dir") is not None:
            by_dir.setdefault(str(resolve_lang_dir(spec["heldout_lang_dir"])), []).append(spec["rung"])
    if not by_dir:
        return []
    problems: list[str] = []
    for d, rungs in sorted(by_dir.items()):
        try:
            discover_lang_heldout(Path(d))
        except (FileNotFoundError, ValueError) as exc:
            problems.append(f"rung(s) {sorted(set(rungs))}: {exc}")
    all_rungs = sorted({r for rs in by_dir.values() for r in rs})
    try:
        from orrery import formats
        from tokenizers import Tokenizer

        tok = Tokenizer.from_file(str(Path(tokenizer_dir) / "tokenizer.json"))
        sep = tok.token_to_id(formats.FILE_SEP)
        ids = tok.encode(formats.FILE_SEP, add_special_tokens=False).ids
        if sep is None or ids != [sep]:
            problems.append(
                f"rung(s) {all_rungs}: heldout_lang_dir needs a tokenizer that encodes {formats.FILE_SEP} as a single "
                f"special token; {tokenizer_dir} gives {ids} (old code-only shards/tokenizer: use the multi-language ones)"
            )
    except (OSError, ValueError) as exc:
        problems.append(f"rung(s) {all_rungs}: cannot read the tokenizer in {tokenizer_dir} ({exc})")
    return problems


def receipt_path(out_dir: Path, rung: str, seed: int) -> Path:
    return Path(out_dir) / f"{rung}__s{int(seed)}.json"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


# The runner that is executing, hashed once at import. Hashing __file__ when each receipt is written
# records whatever is on disk at that moment: an edit during a multi-hour ladder stamped every later
# receipt with code that never ran in that process, and split one run's receipts into "incomparable" sets.
RUNNER_SOURCE = Path(__file__).read_bytes()
RUNNER_SHA256 = hashlib.sha256(RUNNER_SOURCE).hexdigest()


def data_fingerprint(data_dir: Path, tokenizer_dir: Path, heldout_dir: Path | None = None, *,
                     heldout: dict[str, Path] | None = None) -> dict[str, Any]:
    """Identity of the manifest, tokenizer and ordinary held-out file contents."""
    if heldout is None:
        heldout, _primary = discover_heldout(data_dir, heldout_dir)
    return {
        "manifest_sha256": _sha256_file(Path(data_dir) / "manifest.json"),
        "tokenizer_json_sha256": _sha256_file(Path(tokenizer_dir) / "tokenizer.json"),
        "heldout_sha256": {name: _sha256_file(path) for name, path in heldout.items()},
        "training_repositories_sha256": (_sha256_file(Path(data_dir) / "training_repositories.json")
            if (Path(data_dir) / "training_repositories.json").is_file() else None),
    }


def _hash_view(spec: dict[str, Any]) -> dict[str, Any]:
    """``spec`` without the per-language held-out keys when that evaluation is off (hash / diff identity)."""
    out = dict(spec)
    if spec.get("heldout_lang_dir") is None:
        out = {k: v for k, v in out.items() if k not in LANG_EVAL_KEYS}
    if spec.get("recall_probes") is None:
        out = {k: v for k, v in out.items() if k not in RECALL_EVAL_KEYS}
    out = {k: v for k, v in out.items() if not (k in CKPT_SPEC_KEYS and v is None)}
    if out.get("intra_doc_backend", INTRA_DOC_BACKEND_DEFAULT) == INTRA_DOC_BACKEND_DEFAULT:
        out.pop("intra_doc_backend", None)
    opts = out.get("optim_opts")
    if isinstance(opts, dict) and any(k in opts and opts[k] == OPTIM_OPT_DEFAULTS[k] for k in HASH_NEUTRAL_OPT_KEYS):
        out["optim_opts"] = {k: v for k, v in opts.items() if not (k in HASH_NEUTRAL_OPT_KEYS and v == OPTIM_OPT_DEFAULTS[k])}
    return out


def spec_hash(spec: dict[str, Any], fingerprint: dict[str, Any], device_type: str | None = None,
              identity: dict[str, Any] | None = None) -> str:
    """Identity of a run: spec + data fingerprint + device type (cpu fp32 and cuda bf16 are different measurements).

    Current reuse includes source hashes and held-out content. Per-language options are omitted when their evaluation
    is disabled, and empty ``optim_opts`` is canonicalized to the baseline. ``identity`` can supply the provenance
    recorded by a receipt so offline summaries can validate its spec without consulting current source or data files.
    """
    hashed = {k: v for k, v in _hash_view(spec).items() if not (k == "optim_opts" and not v)}
    if identity is None:
        identity = evaluation_identity(spec)
    hashed = portable_value(hashed, WORK_ROOT)
    blob = json.dumps(
        {"schema": RECEIPT_SCHEMA, "spec": hashed, "data": fingerprint, "device_type": device_type,
         "evaluation_identity": identity},
        sort_keys=True,
        default=str,
    )
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def evaluation_identity(spec: dict[str, Any]) -> dict[str, Any]:
    """Current scorer source and held-out content, rehashed for each reuse decision."""
    heldout_lang = None
    if spec.get("heldout_lang_dir") is not None:
        try:
            files = discover_lang_heldout(resolve_lang_dir(spec["heldout_lang_dir"]))
            heldout_lang = {lang: _sha256_file(path) for lang, path in files.items()}
        except (FileNotFoundError, ValueError) as exc:
            # Listing and the ordinary preflight must still explain a missing input before training.
            heldout_lang = {"unavailable": str(exc)}
    identity = {"code_sha256": code_hashes(), "runner_sha256": RUNNER_SHA256, "heldout_lang_sha256": heldout_lang}
    cfg = recall_probe_config(spec)
    if cfg is not None:  # only when set: a run without probes keeps its historical identity
        gen = REPO_ROOT / "orrery-zero" / "eval" / "recall_probes.py"
        identity["recall_probes"] = {"config": cfg, "seq_len": int(spec["seq_len"]), "generator_sha256": _sha256_file(gen)}
    return identity


def receipt_state(path: Path, expected_hash: str) -> str:
    """MISSING | MEASURED | FAILED | STALE (MEASURED for a different spec/data) | CORRUPT."""
    if not Path(path).is_file():
        return "MISSING"
    try:
        rec = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return "CORRUPT"
    if rec.get("status") != "MEASURED":
        return "FAILED"
    return "MEASURED" if rec.get("spec_hash") == expected_hash else "STALE"


def write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


# --------------------------------------------------------------------------------------------------------------
# tokenizer byte lengths, unigram floor
# --------------------------------------------------------------------------------------------------------------
def unigram_entropy_nats(counts: Any) -> float:
    """Empirical unigram cross-entropy (nats/token) of a token histogram: the in-sample unigram floor."""
    import torch

    c = counts.to(dtype=torch.float64)
    total = float(c.sum())
    if total <= 0:
        raise ValueError("empty token histogram")
    p = c[c > 0] / total
    return float(-(p * torch.log(p)).sum())


# --------------------------------------------------------------------------------------------------------------
# environment / provenance
# --------------------------------------------------------------------------------------------------------------
# Bare imports come from these directories when the ladder and its helpers add them to sys.path.
LOCAL_IMPORT_ROOTS = ("", "orrery-zero/eval", "orrery-zero/factory", "orrery-round12/corpus")
# These helpers load source by file path, so there is no module name to discover at the import site.
FILE_IMPORTS = {
    "orrery/v3_core.py": "orrery/delta_core.py",
    "orrery/wasi_factory.py": "orrery-round13/data/build_r13_datasets.py",
}


@functools.lru_cache(maxsize=128)
def _import_names(source: bytes, package: str) -> tuple[str, ...]:
    """Parse nested and lazy imports from a snapshot of a module's source."""
    names: set[str] = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            names.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            name = node.module or ""
            if node.level:
                name = resolve_name("." * node.level + name, package)
            names.add(name)
            names.update(f"{name}.{alias.name}" for alias in node.names if alias.name != "*")
        elif (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
              and isinstance(node.func.value, ast.Name) and node.func.value.id == "importlib"
              and node.func.attr == "import_module" and node.args
              and isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, str)):
            names.add(resolve_name(node.args[0].value, package))
    return tuple(sorted(names))


def _local_import_files(name: str) -> Iterator[Path]:
    """Find source and package initializers without importing anything."""
    parts = name.split(".")
    for root in LOCAL_IMPORT_ROOTS:
        base = REPO_ROOT / root
        for part in parts:
            base = base / part
            if not base.is_dir():
                module = base.with_suffix(".py")
                if module.is_file():
                    yield module
                break
            init = base / "__init__.py"
            if init.is_file():
                yield init


def code_hashes() -> dict[str, str]:
    """Hash the repo-local import closure of training and scoring without loading model dependencies."""
    runner = Path(__file__).resolve()
    pending = [runner]
    out: dict[str, str] = {}
    resolved: dict[str, tuple[Path, ...]] = {}
    while pending:
        path = pending.pop()
        rel = path.relative_to(REPO_ROOT).as_posix()
        if rel in out:
            continue
        source = RUNNER_SOURCE if path == runner else path.read_bytes()
        out[rel] = hashlib.sha256(source).hexdigest()
        package = ".".join(path.parent.relative_to(REPO_ROOT).parts)
        for name in _import_names(source, package):
            if name not in resolved:
                resolved[name] = tuple(_local_import_files(name))
            pending.extend(resolved[name])
        if rel in FILE_IMPORTS:
            pending.append(REPO_ROOT / FILE_IMPORTS[rel])
    return dict(sorted(out.items()))


def git_info(code_sha256: dict[str, str] | None = None) -> dict[str, Any]:
    """HEAD, dirty flag, diff --stat and untracked count of the worktree, recomputed on every call."""

    def run(*args: str) -> str | None:
        try:
            res = subprocess.run(["git", *args], cwd=REPO_ROOT, capture_output=True, text=True, timeout=60)
        except (OSError, subprocess.SubprocessError):
            return None
        return res.stdout if res.returncode == 0 else None

    head = run("rev-parse", "HEAD")
    stat = run("diff", "--stat", "HEAD")
    untracked = run("ls-files", "--others", "--exclude-standard")
    return {
        "commit": head.strip() if head else None,
        "dirty": bool(stat.strip()) if stat is not None else None,
        "diff_stat": (stat.strip()[-4000:] if stat else ""),
        "untracked_files": len([x for x in untracked.splitlines() if x.strip()]) if untracked is not None else None,
        "code_sha256": code_hashes() if code_sha256 is None else code_sha256,
    }


def _dist_version(*names: str) -> str | None:
    from importlib import metadata

    for name in names:
        try:
            return metadata.version(name)
        except metadata.PackageNotFoundError:
            continue
    return None


def env_info(device: Any) -> dict[str, Any]:
    import torch

    info: dict[str, Any] = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "triton": _dist_version("triton", "triton-windows"),
        "fla": _dist_version("flash-linear-attention", "fla-core"),
        "transformers": _dist_version("transformers"),
        "device": str(device),
        "runner_sha256": RUNNER_SHA256,
    }
    if device.type == "cuda":
        props = torch.cuda.get_device_properties(device)
        info["device_name"] = props.name
        info["device_total_vram_mb"] = round(props.total_memory / (1024 * 1024), 1)
        info["device_capability"] = list(torch.cuda.get_device_capability(device))
    return info


# --------------------------------------------------------------------------------------------------------------
# data context
# --------------------------------------------------------------------------------------------------------------
class DataContext:
    """Verified shards, tokenizer, byte table and held-out sets shared by all runs of one invocation (read-only)."""

    def __init__(
        self,
        data_dir: Path,
        tokenizer_dir: Path,
        heldout_dir: Path | None = None,
        verify: bool = True,
    ) -> None:
        from transformers import PreTrainedTokenizerFast

        from orrery.data_pipeline import manifest_train_shards, verify_manifest

        self.data_dir = Path(data_dir)
        self.tokenizer_dir = Path(tokenizer_dir)
        self.tok = PreTrainedTokenizerFast.from_pretrained(str(self.tokenizer_dir), local_files_only=True)
        if verify:
            self.manifest = verify_manifest(self.data_dir, tokenizer_dir=self.tokenizer_dir, use_cache=True)
        else:
            self.manifest = json.loads((self.data_dir / "manifest.json").read_text(encoding="utf-8"))
        infos = manifest_train_shards(self.manifest)
        self.train_shards = [self.data_dir / info["filename"] for info in infos]
        self.train_sha256 = [str(info["sha256"]) for info in infos]
        val_info = self.manifest["shards"]["val"]
        self.val_shard = self.data_dir / val_info["filename"]
        self.val_sha256 = str(val_info["sha256"])
        self.verified = bool(verify)
        self.heldout, self.heldout_primary = discover_heldout(self.data_dir, heldout_dir, manifest=self.manifest)
        self.fingerprint = data_fingerprint(self.data_dir, self.tokenizer_dir, heldout=self.heldout)
        self.heldout_sha256 = self.fingerprint["heldout_sha256"]
        self.byte_table = build_byte_length_table(self.tok)
        check_byte_length_table(self.tok, self.byte_table)
        self.doc_start_id, self.doc_start_kind = resolve_doc_start(self.manifest, self.tok)


def resolve_doc_start(manifest: dict[str, Any], tokenizer: Any) -> tuple[int | None, str]:
    """``orrery.data_pipeline.resolve_doc_start`` (imported lazily: that module pulls in torch/transformers)."""
    from orrery.data_pipeline import resolve_doc_start as _resolve

    return _resolve(manifest, tokenizer)


def _split_heldout_location(directory: Path) -> tuple[Path, dict[str, Any] | None]:
    """Resolve the logical split/heldout location through its parent split manifest."""
    from orrery.dataset_files import split_generation_dir

    manifest_path = directory.parent / "split_manifest.json"
    if directory.name == "heldout" and manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if "generation_dir" in manifest:
            return split_generation_dir(directory.parent, manifest) / "heldout", manifest
    return directory, None


def _ordinary_heldout_path(directory: Path, manifest: dict[str, Any], name: str) -> Path | None:
    from orrery.dataset_files import heldout_filename

    logical_name = f"heldout_{name}.jsonl"
    try:
        path = directory / heldout_filename(manifest, logical_name)
    except KeyError:
        return None
    if path.is_file():
        return path
    if "heldout_files" in manifest:
        raise FileNotFoundError(f"missing manifest-declared held-out {name!r} at {path}")
    return None


def discover_heldout(data_dir: Path, heldout_dir: Path | None = None, *,
                     manifest: dict[str, Any] | None = None) -> tuple[dict[str, Path], str | None]:
    """Held-out jsonl sets: ``clean`` (+ ``overlap``) when produced for THESE shards, else ``repo_split``.

    Searched, in order: ``heldout_dir`` (explicit, trusted), ``data_dir``, and a sibling ``heldout_split`` directory
    only if its ``heldout_overlap_summary.json`` says it was split from ``data_dir/heldout_repo_split.jsonl``
    (a split made against a different train set would silently misreport overlap).
    """
    data_dir = Path(data_dir)
    data_manifest = data_dir / "manifest.json"
    if manifest is None:
        manifest = json.loads(data_manifest.read_text(encoding="utf-8")) if data_manifest.is_file() else {}
    candidates: list[Path] = []
    if heldout_dir is not None:
        candidates.append(Path(heldout_dir))
    else:
        candidates.append(data_dir)
        sibling = data_dir.parent / "heldout_split"
        summary = sibling / "heldout_overlap_summary.json"
        if summary.is_file():
            try:
                provenance = json.loads(summary.read_text(encoding="utf-8"))
                src = provenance.get("heldout_jsonl", "")
                original = data_dir / "heldout_repo_split.jsonl"
                if "heldout_sha256" in provenance:
                    src = str(original) if original.is_file() and _sha256_file(original) == provenance["heldout_sha256"] else ""
            except (OSError, ValueError):
                src = ""
            repo_split = _ordinary_heldout_path(data_dir, manifest, "repo_split")
            if src and repo_split is not None and Path(src).resolve() == repo_split.resolve():
                candidates.append(sibling)
    for cand in candidates:
        directory, split_manifest = _split_heldout_location(cand)
        candidate_manifest = directory / "manifest.json"
        if cand == data_dir:
            held_manifest = manifest
        elif split_manifest is not None:
            held_manifest = split_manifest
        else:
            held_manifest = json.loads(candidate_manifest.read_text(encoding="utf-8")) if candidate_manifest.is_file() else {}
        clean = _ordinary_heldout_path(directory, held_manifest, "clean")
        if clean is not None:
            sets = {"clean": clean}
            overlap = _ordinary_heldout_path(directory, held_manifest, "overlap")
            if overlap is not None:
                sets["overlap"] = overlap
            return sets, "clean"
    repo_split = _ordinary_heldout_path(data_dir, manifest, "repo_split")
    if repo_split is not None:
        return {"repo_split": repo_split}, "repo_split"
    return {}, None


# --------------------------------------------------------------------------------------------------------------
# model / eval helpers
# --------------------------------------------------------------------------------------------------------------
def _amp(device: Any):
    import torch

    return torch.autocast("cuda", dtype=torch.bfloat16) if device.type == "cuda" else contextlib.nullcontext()


_MISSING = object()


def build_config(spec: dict[str, Any], ctx: DataContext):
    from orrery.configuration_orrery import OrreryConfig
    from orrery.train_lm import PRESETS

    if spec["preset"] not in PRESETS:
        raise ValueError(f"unknown preset {spec['preset']!r}")
    kw = dict(PRESETS[spec["preset"]])
    tok = ctx.tok
    kw.update(
        vocab_size=len(tok),
        bos_token_id=tok.bos_token_id,
        eos_token_id=tok.eos_token_id,
        pad_token_id=tok.pad_token_id,
    )
    kw["max_position_embeddings"] = max(int(kw.get("max_position_embeddings", 2048)), int(spec["seq_len"]))
    kw.update(copy.deepcopy(spec["config_overrides"]))
    if kw.get("intra_doc_mask") and "bos_token_id" not in spec["config_overrides"]:
        # the mask opens a document at every config.bos_token_id: for file_sep shards that is the <|file_sep|> id
        start = getattr(ctx, "doc_start_id", tok.bos_token_id)
        if start is None:
            raise ValueError("intra_doc_mask needs a document-start token: these shards have none (literal-bytes file_sep header)")
        kw["bos_token_id"] = int(start)
    cfg = OrreryConfig(**kw)
    # OrreryConfig (a PretrainedConfig) stores unknown kwargs as plain attributes: a misspelt flag would run as the
    # baseline. So every override key must be a real config field, and its value must survive normalisation.
    known = set(OrreryConfig().to_dict())
    for key, want in spec["config_overrides"].items():
        got = getattr(cfg, key, _MISSING)
        if key not in known:
            raise ValueError(f"config override {key!r} is not an OrreryConfig field; misspelt flag?")
        if (list(got) if isinstance(got, tuple) else got) != want:
            raise ValueError(f"config override {key}={want!r} was not applied (config has {got!r})")
    if int(cfg.max_position_embeddings) < int(spec["seq_len"]):
        raise ValueError(f"max_position_embeddings {cfg.max_position_embeddings} < seq_len {spec['seq_len']}")
    if bool(cfg.use_adaptive_loop):
        raise ValueError(
            "the ladder trains and scores pure CE (return_pure_ce=True): use_adaptive_loop must be False, "
            "otherwise auxiliary loss terms would be silently dropped"
        )
    if int(cfg.mtp_steps) < 0 or float(cfg.mtp_loss_weight) < 0.0:
        raise ValueError(f"mtp_steps must be >= 0 and mtp_loss_weight >= 0, got {cfg.mtp_steps}, {cfg.mtp_loss_weight}")
    if int(cfg.num_experts) < 1:
        raise ValueError(f"num_experts must be >= 1, got {cfg.num_experts}")
    # num_experts > 1 is allowed: the MoE load-balancing term (the one auxiliary loss the ladder keeps) is added to the
    # TRAINING loss in run_one (see moe_aux_in_loss); every reported number is the main-head CE alone.
    # mtp_steps > 0 is allowed: run_one then trains on the model's full loss (CE + mtp_loss_weight * MTP, plus the MoE
    # balance term when present) and reports the main-head CE and the MTP term separately.
    return cfg


def check_fim_sentinels(tokenizer: Any, fim_ids: Sequence[int] | None) -> None:
    """FIM writes three sentinel ids into the token stream; they must be reserved tokens, not ordinary text."""
    from orrery.train_lm import _FIM_DEFAULT_IDS

    from orrery import formats

    ids = list(fim_ids) if fim_ids is not None else list(_FIM_DEFAULT_IDS)
    toks = tokenizer.convert_ids_to_tokens(ids)
    runtime_fim = [formats.FIM_PREFIX, formats.FIM_SUFFIX, formats.FIM_MIDDLE]  # the multi-language tokenizers' ids 10..12
    if toks != runtime_fim and not all(isinstance(t, str) and t.startswith("<|reserved_") for t in toks):
        raise ValueError(
            f"fim_rate > 0 writes the sentinel ids {tuple(ids)}, which must be reserved special tokens "
            f"(<|reserved_N|>) or the runtime FIM tokens {runtime_fim}; they are {toks} in this tokenizer, "
            "so FIM would corrupt ordinary text"
        )


def moe_aux_in_loss(cfg: Any, model: Any) -> bool:
    """True when the training loss must include the MoE load-balancing term (num_experts > 1, a trainable router)."""
    return int(cfg.num_experts) > 1 and float(getattr(cfg, "router_aux_loss_coef", 0.0)) > 0.0 and bool(model.model.router_requires_grad())


def count_params(model: Any) -> dict[str, int]:
    total = sum(p.numel() for p in model.parameters())
    emb = sum(p.numel() for n, p in model.named_parameters() if n.endswith("embed_tokens.weight") or n.startswith("lm_head") or ".value_embeds." in f".{n}.")
    return {"total": int(total), "non_embedding": int(total - emb), "embedding": int(emb)}


@contextlib.contextmanager
def eager_blocks(model: Any) -> Iterator[None]:
    """Temporarily replace torch.compile'd blocks by their ``_orig_mod`` (no-op for an uncompiled model)."""
    swapped: list[tuple[Any, int, Any]] = []
    for grp in (model.model.prelude, model.model.trunk, model.model.coda):
        for i in range(len(grp)):
            blk = grp[i]
            orig = getattr(blk, "_orig_mod", None)
            if orig is not None:
                grp[i] = orig
                swapped.append((grp, i, blk))
    try:
        yield
    finally:
        for grp, i, blk in swapped:
            grp[i] = blk


def eval_val_shard(
    model: Any,
    ctx: DataContext,
    *,
    seq_len: int,
    batch_size: int,
    min_tokens: int,
    device: Any,
    want_unigram: bool,
    packed_doc_mask: bool | None = None,
) -> dict[str, Any]:
    """Bits per byte of the val shard at window ``seq_len``, over >= ``min_tokens`` scored tokens.

    The val shard packs several documents per row. A model trained with ``intra_doc_mask`` is scored with the same
    packed-document attention (``packed_doc_mask=True`` into the model forward), else the eval would run outside the
    training regime (O07-10). ``packed_doc_mask=None`` follows the model's ``config.intra_doc_mask``; the choice is
    returned as ``val_packed_doc_mask``. A model without the mask gets no extra forward kwarg.

    Rows are consecutive ``seq_len`` windows from offset 0 (identical for every run). Each row scores
    ``seq_len - 1`` next-token predictions. NLL, bytes and the unigram histogram accumulate on the device; the
    only host read is the final ``.item()`` batch. The caller has put the model in eval mode.
    """
    import torch

    from orrery.data_pipeline import PinnedShardLoader

    if packed_doc_mask is None:
        packed_doc_mask = bool(getattr(getattr(model, "config", None), "intra_doc_mask", False))
    fwd_kw: dict[str, Any] = {"packed_doc_mask": True} if packed_doc_mask else {}
    per_batch = int(batch_size) * (int(seq_len) - 1)
    n_batches = max(1, math.ceil(int(min_tokens) / per_batch))
    loader = PinnedShardLoader(
        ctx.val_shard, seq_len=int(seq_len), batch_size=int(batch_size), allow_epochs=False, known_sha256=[ctx.val_sha256]
    )
    try:
        if n_batches * int(batch_size) * int(seq_len) > loader.shard_len:
            raise ValueError(
                f"val shard has {loader.shard_len:,} tokens; {n_batches} batches of {batch_size}x{seq_len} "
                f"({n_batches * batch_size * seq_len:,}) are needed for >= {min_tokens:,} scored tokens"
            )
        table = ctx.byte_table.to(device)
        vocab = int(ctx.byte_table.numel())
        nll = torch.zeros((), dtype=torch.float64, device=device)
        nbytes = torch.zeros((), dtype=torch.int64, device=device)
        counts = torch.zeros(vocab, dtype=torch.int64, device=device) if want_unigram else None
        with torch.no_grad():
            for _ in range(n_batches):
                x, y = loader.next_batch(device)
                with _amp(device):
                    loss = model(input_ids=x, labels=y, use_cache=False, return_pure_ce=True, **fwd_kw).loss
                nll += loss.detach().double() * per_batch
                tgt = x[:, 1:]
                nbytes += table[tgt].sum()
                if counts is not None:
                    counts += torch.bincount(tgt.reshape(-1), minlength=vocab)[:vocab]
        n_tok = n_batches * per_batch
        nll_f = float(nll.item())
        bytes_i = int(nbytes.item())
    finally:
        loader.close()
    out: dict[str, Any] = {
        "val_bpb": nll_f / (max(1, bytes_i) * math.log(2.0)),
        "val_ce_nats": nll_f / n_tok,
        "val_tokens_scored": n_tok,
        "val_bytes": bytes_i,
        "val_windows": n_batches * int(batch_size),
        "window": int(seq_len),
        "val_packed_doc_mask": bool(packed_doc_mask),
    }
    if counts is not None:
        h = unigram_entropy_nats(counts.cpu())
        out["unigram_ce_nats"] = h
        out["unigram_bpb"] = h * n_tok / (max(1, bytes_i) * math.log(2.0))
    return out


def build_recall_items(ctx: DataContext, spec: dict[str, Any]) -> list[Any]:
    """The probe set of a spec (empty list is never returned: an over-window grid raises before training starts)."""
    cfg = recall_probe_config(spec)
    assert cfg is not None
    return _recall_probes_module().generate_probe_set(
        ctx.tok, seed=cfg["seed"], kinds=cfg["kinds"], n_values=cfg["n_values"], fills=cfg["fills"],
        items_per_cell=cfg["items_per_cell"], window=int(spec["seq_len"]), margin=cfg["margin"],
        doc_start_id=ctx.doc_start_id,
    )


def eval_recall(model: Any, items: Sequence[Any], spec: dict[str, Any], device: Any, *, full: bool) -> dict[str, Any]:
    """Score the probe set (``full``) or its cheap per-cell subset at the trained window; main-head logits only."""
    rp = _recall_probes_module()
    cfg = recall_probe_config(spec)
    assert cfg is not None
    chosen = list(items) if full else rp.subset_per_cell(items, cfg["mid_per_cell"])
    res = rp.score_recall_probes(
        model, chosen, device=device, window=int(spec["seq_len"]), batch_size=cfg["batch_size"],
        amp=lambda: _amp(device), bootstrap=1000 if full else 0, ci_seed=int(spec["seed"]),
    )
    res["subset"] = not full
    return res


def eval_heldout(
    model: Any,
    ctx: DataContext,
    *,
    seq_len: int,
    device: Any,
    names: Sequence[str],
    max_docs: int | None,
) -> dict[str, dict[str, Any]]:
    """``score_bpb`` per held-out set at the TRAINED window (exact_window: the model sees ``seq_len`` tokens)."""
    eval_dir = REPO_ROOT / "orrery-zero" / "eval"
    if str(eval_dir) not in sys.path:
        sys.path.insert(0, str(eval_dir))
    from run_e1_harness import score_bpb

    out: dict[str, dict[str, Any]] = {}
    for name in names:
        with _amp(device):
            res = score_bpb(
                model,
                ctx.tok,
                ctx.heldout[name],
                device=device,
                max_seq_len=int(seq_len),
                max_docs=max_docs,
                exact_window=True,
                strict_window=True,
                manifest=ctx.manifest,
            )
        out[name] = {
            "bpb": float(res["bpb"]),
            "mean_ce_nats": float(res["mean_ce_nats"]),
            "docs_scored": int(res["docs_scored"]),
            "tokens_scored": int(res["total_scored_tokens"]),
            "utf8_bytes": int(res["total_utf8_bytes"]),
            "max_seq_len": int(res["max_seq_len"]),
            "max_input_len_used": int(res["max_input_len_used"]),
            "window_clamped": bool(res["window_clamped"]),
        }
    return out


# --------------------------------------------------------------------------------------------------------------
# per-language held-out bpb (multi-language corpus)
# --------------------------------------------------------------------------------------------------------------
LANG_DOC_FORMAT = "<|file_sep|>{path}\\n{code}<eos>"


def _shard_builder():
    """The multi-language shard builder module (its ``encode_documents`` is THE document encoder for the shards)."""
    factory = REPO_ROOT / "orrery-zero" / "factory"
    if str(factory) not in sys.path:
        sys.path.insert(0, str(factory))
    import build_multilang_shards

    return build_multilang_shards


def discover_lang_heldout(lang_dir: Path) -> dict[str, Path]:
    """Discover only manifest-declared languages, excluding stale files from earlier builds."""
    from orrery.dataset_files import heldout_filename, validate_language

    logical_dir = Path(lang_dir)
    d, split_manifest = _split_heldout_location(logical_dir)
    if not d.is_dir():
        raise FileNotFoundError(f"heldout_lang_dir {logical_dir} is not a directory")
    manifest_paths = (d / "manifest.json", d / "split_manifest.json", d.parent / "split_manifest.json", d.parent / "manifest.json")
    manifests = [split_manifest] if split_manifest is not None else (
        json.loads(path.read_text(encoding="utf-8")) for path in manifest_paths if path.is_file()
    )
    names, heldout_names = None, {}
    for manifest in manifests:
        declared_files = manifest.get("heldout_files", manifest.get("heldout_files_sha256")) or {}
        heldout_names = {name[len("heldout_"):-len(".jsonl")]: name for name in declared_files
                         if name.startswith("heldout_") and name.endswith(".jsonl")
                         and name not in ("heldout_clean.jsonl", "heldout_overlap.jsonl", "heldout_repo_split.jsonl")}
        names = manifest.get("languages") or heldout_names or (manifest.get("mix") or {}).get("per_language")
        if names:
            break
    if not isinstance(names, (list, dict)) or not names:
        raise FileNotFoundError(f"no <lang>.jsonl language manifest in {logical_dir} or its parent")
    files = {}
    for lang in sorted(validate_language(lang) for lang in names):
        logical_name = f"heldout_{lang}.jsonl"
        if "heldout_files" in manifest:
            try:
                candidates = (d / heldout_filename(manifest, logical_name),)
            except KeyError:
                candidates = ()
        elif lang in heldout_names:
            candidates = (d / logical_name,)
        else:
            candidates = (d / f"{lang}.jsonl", d / logical_name)
        path = next((candidate for candidate in candidates if candidate.is_file()), None)
        if path is None:
            raise FileNotFoundError(f"missing manifest-declared held-out language {lang!r} in {logical_dir}")
        files[lang] = path
    return files


def training_repository_provenance(ctx: DataContext) -> tuple[set[str] | None, dict[str, Any]]:
    """Known training repositories and unknown source-text coverage across all training languages."""
    from orrery.dataset_files import repository_id

    manifest = getattr(ctx, "manifest", {})
    repos = manifest.get("training_repositories")
    counts = manifest.get("unknown_training_provenance")
    if counts is None and getattr(ctx, "data_dir", None) is not None:
        sidecar = Path(ctx.data_dir) / "training_repositories.json"
        if sidecar.is_file():
            metadata = json.loads(sidecar.read_text(encoding="utf-8"))
            if metadata.get("manifest_sha256") != _sha256_file(Path(ctx.data_dir) / "manifest.json"):
                raise ValueError(f"{sidecar}: training repository metadata belongs to a different manifest")
            if repos is None:
                repos = metadata.get("training_repositories")
            counts = metadata.get("unknown_training_provenance")
    unavailable = {"docs": None, "utf8_bytes": None, "per_language": None}
    if repos is None:
        return None, unavailable
    if not isinstance(repos, list) or any(not isinstance(repo, str) for repo in repos):
        raise ValueError("training_repositories must be a list of repository names")
    normalized = {repository_id(repo) for repo in repos}
    known = {name for name in normalized if name is not None}
    languages = manifest.get("languages")
    mix_languages = (manifest.get("mix") or {}).get("per_language", {})
    if counts is None:
        # A legacy inventory retained the sentinel only once, regardless of its frequency.
        if None in normalized:
            return known, unavailable
        return known, {"docs": 0, "utf8_bytes": 0, "per_language": {
            lang: {"docs": 0, "utf8_bytes": 0} for lang in (languages or mix_languages)
        }}
    per_lang = counts.get("per_language") if isinstance(counts, dict) else None
    if not isinstance(per_lang, dict):
        raise ValueError("unknown_training_provenance requires per-language counts")
    # Older manifests only name the sampled languages in the mix. Replay may also
    # account for declared languages that contributed no documents.
    if not set(languages or mix_languages).issubset(per_lang):
        raise ValueError("unknown_training_provenance has incomplete per-language coverage")
    for key in ("docs", "utf8_bytes"):
        values = [part.get(key) if isinstance(part, dict) else None for part in per_lang.values()]
        if (type(counts.get(key)) is not int or any(type(v) is not int or v < 0 for v in values)
                or counts[key] != sum(values)):
            raise ValueError(f"unknown_training_provenance has inconsistent {key}")
    if any(part["docs"] == 0 and part["utf8_bytes"] for part in per_lang.values()):
        raise ValueError("unknown_training_provenance has per-language bytes without documents")
    if counts["docs"] == 0 and None in normalized:
        raise ValueError("unknown training provenance contradicts zero unknown documents")
    return known, counts


def training_repositories(ctx: DataContext) -> set[str] | None:
    """Global known repositories emitted into training, if an inventory is available."""
    return training_repository_provenance(ctx)[0]


def lang_doc_window_plan(n_tokens: int, window: int) -> list[tuple[int, int, int]]:
    """``(begin, end, pos)`` windows covering the predictions of positions ``1..n_tokens-1`` of one document.

    The model input of a window is ``seq[begin:end]`` (at most ``window`` tokens: the trained window); only positions
    ``pos..end-1`` are scored. After the first window each new window advances by ``window // 2`` tokens, so every
    scored token but those of the first window sees at least ``window // 2`` tokens of context.
    """
    if window < 4:
        raise ValueError(f"window must be >= 4, got {window}")
    stride = max(1, window // 2)
    plan: list[tuple[int, int, int]] = []
    pos = 1
    while pos < n_tokens:
        end = min(n_tokens, window) if pos == 1 else min(n_tokens, pos + stride)
        plan.append((max(0, end - window), end, pos))
        pos = end
    return plan


def select_lang_docs(ctx: DataContext, path: Path, budget_tokens: int) -> dict[str, Any]:
    """Deterministically pick and encode held-out documents of one language until ``budget_tokens`` are scorable.

    Order: sha256 of ``repo | path | text length`` (independent of file order, seed, model and run). A document
    contributes ``len - 1`` scored tokens (its first token is only context); one that alone is more than a quarter
    of the budget is skipped so a single huge file cannot be the language. Encoding is the shard builder's
    ``encode_documents`` (header ``<|file_sep|>{path}\\n`` + code + ``<eos>``, no BOS, special-token look-alikes in the
    text stay data); a tokenizer without a ``<|file_sep|>`` token gets the header as literal bytes, as the builder does.
    """
    import numpy as np

    sb = _shard_builder()
    from orrery import formats
    from orrery.dataset_files import repository_id

    tok = ctx.tok
    if int(tok.eos_token_id) != int(formats.EOS_ID):
        raise ValueError(f"tokenizer eos id {tok.eos_token_id} != {formats.EOS_ID}: not the shard-builder document format")
    sep_id = sb.file_sep_token_id(tok)
    rows: list[tuple[str, str, str, str | None]] = []
    input_rows = 0
    with Path(path).open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            input_rows += 1
            row = json.loads(line)
            text = row.get("text")
            if not isinstance(text, str) or not text:
                continue
            key = hashlib.sha256(f"{row.get('repo', '')}|{row.get('path', '')}|{len(text)}".encode("utf-8")).hexdigest()
            rows.append((key, str(row.get("path") or ""), text, repository_id(row.get("repo"))))
    rows.sort(key=lambda r: r[0])
    cap = max(1, int(budget_tokens) // 4)
    docs: list[Any] = []
    repos: list[str | None] = []
    scored = skipped_long = 0
    for lo in range(0, len(rows), 32):
        if scored >= budget_tokens:
            break
        batch_rows = rows[lo : lo + 32]
        batch = [(p, t) for _k, p, t, _repo in batch_rows]
        for arr, (_key, _path, _text, repo) in zip(sb.encode_documents(tok, batch, sep_id), batch_rows, strict=True):
            if scored >= budget_tokens:
                break
            n = int(arr.size) - 1
            if n < 1:
                continue
            if n > cap:
                skipped_long += 1
                continue
            docs.append(np.asarray(arr, dtype=np.int64))
            repos.append(repo)
            scored += n
    return {
        "docs": docs,
        "repos": repos,
        "input_rows": input_rows,
        "scored_tokens": scored,
        "docs_available": len(rows),
        "docs_skipped_long": skipped_long,
        "budget_reached": scored >= budget_tokens,
        "file_sep_encoding": "special-token-id" if sep_id is not None else "literal-bytes",
    }


def eval_lang_heldout(
    model: Any,
    ctx: DataContext,
    *,
    lang_dir: Path,
    seq_len: int,
    tokens_per_lang: int,
    device: Any,
    batch_size: int = EVAL_BATCH_SIZE,
) -> dict[str, Any]:
    """Per-language held-out bits per byte at the trained window, main-head CE only (``return_pure_ce=True``).

    Rows are ``seq_len``-token windows of one document each, right-padded (causal model: padding cannot influence
    earlier positions) and labelled ``-100`` on padding and on already scored positions, so the model's mean CE times
    its count of valid labels is the window's NLL. Bytes are the byte-length table summed over the scored target tokens
    (header path bytes and code bytes count, ``<eos>`` is 0), the same denominator as the val shard. The caller has put
    the model in eval mode and swapped in uncompiled blocks.
    """
    import torch

    files = discover_lang_heldout(Path(lang_dir))
    train_repos, unknown_training = training_repository_provenance(ctx)
    table = ctx.byte_table.to(device)
    pad_id = int(ctx.tok.pad_token_id) if ctx.tok.pad_token_id is not None else 0
    win = int(seq_len)
    langs: dict[str, dict[str, Any]] = {}
    empty_languages: dict[str, dict[str, str]] = {}
    for lang, path in files.items():
        sel = select_lang_docs(ctx, path, int(tokens_per_lang))
        if not sel["input_rows"]:
            empty_languages[lang] = {"sha256": _sha256_file(path), "reason": "empty held-out file"}
            continue
        if not sel["docs"]:
            raise ValueError(f"{path}: no scoreable held-out document (budget {tokens_per_lang} tokens)")
        windows: list[tuple[int, int, int, int]] = []
        for di, arr in enumerate(sel["docs"]):
            windows.extend((di, b, e, p) for b, e, p in lang_doc_window_plan(int(arr.size), win))
        is_disjoint = [train_repos is not None and repo is not None and repo not in train_repos for repo in sel["repos"]]
        windows.sort(key=lambda w: (is_disjoint[w[0]], -(w[2] - w[1]), w[0], w[1]))  # similar lengths together: little padding
        nll = torch.zeros((), dtype=torch.float64, device=device)
        n_scored = 0
        nbytes = 0
        disjoint_nll = torch.zeros((), dtype=torch.float64, device=device)
        disjoint_tokens = disjoint_bytes = 0
        # Homogeneous batches let one forward contribute to both metrics using the model's pure CE.
        chunks = []
        for disjoint in (False, True):
            group = [w for w in windows if is_disjoint[w[0]] == disjoint]
            chunks.extend(group[lo : lo + int(batch_size)] for lo in range(0, len(group), int(batch_size)))
        for chunk in chunks:
            width = max(e - b for _di, b, e, _p in chunk)
            inp = torch.full((len(chunk), width), pad_id, dtype=torch.long)
            lab = torch.full((len(chunk), width), -100, dtype=torch.long)
            for r, (di, b, e, p) in enumerate(chunk):
                ids = torch.from_numpy(sel["docs"][di][b:e])
                inp[r, : e - b] = ids
                lab[r, p - b : e - b] = ids[p - b :]
            inp, lab = inp.to(device), lab.to(device)
            n_valid = int((lab[:, 1:] != -100).sum().item())
            with torch.no_grad():
                with _amp(device):
                    loss = model(input_ids=inp, labels=lab, use_cache=False, return_pure_ce=True).loss
                nll += loss.detach().double() * n_valid
                batch_bytes = int(table[lab[:, 1:].clamp(min=0)][lab[:, 1:] != -100].sum().item())
                nbytes += batch_bytes
                if is_disjoint[chunk[0][0]]:
                    disjoint_nll += loss.detach().double() * n_valid
                    disjoint_tokens += n_valid
                    disjoint_bytes += batch_bytes
            n_scored += n_valid
        nll_f = float(nll.item())
        langs[lang] = {
            "bpb": nll_f / (max(1, nbytes) * math.log(2.0)),
            "mean_ce_nats": nll_f / max(1, n_scored),
            "docs_scored": len(sel["docs"]),
            "unknown_repository_docs_scored": sel["repos"].count(None),
            "tokens_scored": n_scored,
            "utf8_bytes": nbytes,
            "budget_tokens": int(tokens_per_lang),
            "budget_reached": bool(sel["budget_reached"]),
            "docs_available": int(sel["docs_available"]),
            "docs_skipped_long": int(sel["docs_skipped_long"]),
            "file_sep_encoding": sel["file_sep_encoding"],
            "sha256": _sha256_file(path),
            "windows": len(windows),
            "disjoint_bpb": (float(disjoint_nll.item()) / (disjoint_bytes * math.log(2.0))
                if disjoint_bytes else None),
            "disjoint_docs_scored": sum(is_disjoint) if train_repos is not None else None,
            "disjoint_tokens_scored": disjoint_tokens if train_repos is not None else None,
            "disjoint_utf8_bytes": disjoint_bytes if train_repos is not None else None,
        }
    tot_nll = sum(v["mean_ce_nats"] * v["tokens_scored"] for v in langs.values())
    tot_bytes = sum(v["utf8_bytes"] for v in langs.values())
    return {
        "dir": str(Path(lang_dir)),
        "format": LANG_DOC_FORMAT,
        "window": win,
        "tokens_per_lang": int(tokens_per_lang),
        "langs": langs,
        "empty_languages": empty_languages,
        "unknown_repository_docs_scored": sum(v["unknown_repository_docs_scored"] for v in langs.values()),
        "macro_bpb": statistics.fmean(v["bpb"] for v in langs.values()) if langs else None,
        "micro_bpb": tot_nll / (max(1, tot_bytes) * math.log(2.0)) if langs else None,
        "macro_disjoint_bpb": (statistics.fmean(v["disjoint_bpb"] for v in langs.values() if v["disjoint_bpb"] is not None)
            if any(v["disjoint_bpb"] is not None for v in langs.values()) else None),
        "disjoint_languages_scored": [lang for lang, value in langs.items() if value["disjoint_bpb"] is not None],
        "disjoint_docs_scored": sum(v["disjoint_docs_scored"] for v in langs.values()) if train_repos is not None else None,
        "disjoint_utf8_bytes": sum(v["disjoint_utf8_bytes"] for v in langs.values()) if train_repos is not None else None,
        "training_provenance_complete": train_repos is not None and unknown_training["docs"] == 0,
        "unknown_training_provenance": unknown_training,
        "training_repositories_sha256": (hashlib.sha256(json.dumps(sorted(train_repos)).encode("utf-8")).hexdigest()
            if train_repos is not None else None),
        "disjoint_unavailable": ("derive training_repositories.json for this legacy dataset" if train_repos is None else None),
    }


class _SegmentTimer:
    """Times training in segments; syncs the device only when a segment opens or closes."""

    def __init__(self, device: Any, warmup_steps: int) -> None:
        self.device = device
        self.warmup_steps = int(warmup_steps)
        self.cat: str | None = None
        self.t0 = 0.0
        self.n = 0
        self.seconds = {"warm": 0.0, "steady": 0.0}
        self.steps = {"warm": 0, "steady": 0}
        self.peak_bytes = 0

    def _sync(self) -> None:
        if self.device.type == "cuda":
            import torch

            torch.cuda.synchronize(self.device)

    def before_step(self, step_idx: int) -> None:
        cat = "warm" if step_idx < self.warmup_steps else "steady"
        if self.cat == cat:
            return
        self.close()
        self._sync()
        if cat == "steady" and self.device.type == "cuda":
            import torch

            torch.cuda.reset_peak_memory_stats(self.device)
        self.cat, self.n, self.t0 = cat, 0, time.perf_counter()

    def after_step(self) -> None:
        self.n += 1

    def close(self) -> None:
        if self.cat is None:
            return
        self._sync()
        dt = time.perf_counter() - self.t0
        self.seconds[self.cat] += dt
        self.steps[self.cat] += self.n
        if self.cat == "steady" and self.device.type == "cuda":
            import torch

            self.peak_bytes = max(self.peak_bytes, int(torch.cuda.max_memory_allocated(self.device)))
        self.cat = None


def intermediate_eval_steps(total_steps: int, eval_points: int) -> list[int]:
    if total_steps < 2 or eval_points < 1:
        return []
    pts = {round(total_steps * i / (eval_points + 1)) for i in range(1, eval_points + 1)}
    return sorted(s for s in pts if 1 <= s < total_steps)


# --------------------------------------------------------------------------------------------------------------
# one run
# --------------------------------------------------------------------------------------------------------------
def run_one(
    spec: dict[str, Any], ctx: DataContext, device: Any, log: Any = print, ckpt_dir: Path | None = None
) -> dict[str, Any]:
    """Train + evaluate one (rung, seed). Returns the receipt body (raises on any failure).

    ``ckpt_dir`` is where ``save_checkpoints`` writes (``execute_run`` passes ``<out>/ckpt/<rung>__s<seed>``).
    """
    import torch

    from orrery.data_pipeline import PinnedShardLoader
    from orrery.modeling_orrery import (
        OrreryForCausalLM,
        configure_intra_doc_backend,
        reset_resolved_deltanet_backends,
        resolved_deltanet_backends,
        set_attention_backend,
        set_deltanet_backend,
    )
    from orrery.muon import HybridMuonAdamW
    from orrery.train_lm import _compile_blocks, make_lr_schedule

    t_run = time.perf_counter()
    seed = int(spec["seed"])
    seq_len, bsz, accum = int(spec["seq_len"]), int(spec["batch_size"]), int(spec["grad_accum"])
    tokens_per_step = seq_len * bsz * accum
    total_steps = max(1, math.ceil(int(spec["tokens"]) / tokens_per_step))
    tokens_run = total_steps * tokens_per_step
    do_eval = spec["eval"] == "full"
    save_opts = spec.get("save_checkpoints") or {}
    tail_opts = spec.get("tail_evals")
    tail_steps = tail_eval_steps(total_steps, tail_opts["count"], tail_opts["every_steps"]) if tail_opts else []
    tail_set = set(tail_steps)
    if (save_opts.get("final") or save_opts.get("tail")) and ckpt_dir is None:
        raise ValueError("save_checkpoints is set but run_one got no ckpt_dir")
    saved: list[dict[str, Any]] = []

    def checkpoint(step: int, kind: str) -> None:
        name = "final" if kind == "final" else f"step_{step:08d}"
        rec = save_run_checkpoint(model, Path(ckpt_dir) / name)
        saved.append({"step": step, "kind": kind, "path": f"ckpt/{Path(ckpt_dir).name}/{name}", **rec})
        log(f"[{spec['rung']} s{seed}] saved {kind} checkpoint at step {step} -> {name}")

    prev_tf32 = (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32)
    torch.backends.cuda.matmul.allow_tf32 = bool(spec["tf32"])
    torch.backends.cudnn.allow_tf32 = bool(spec["tf32"])
    model = opt = train_loader = None
    compiled = False
    try:
        cfg = build_config(spec, ctx)
        torch.manual_seed(seed)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(seed)
        model = OrreryForCausalLM(cfg).to(device=device)
        params = count_params(model)
        moe_aux = moe_aux_in_loss(cfg, model)
        pkm_mod = getattr(model.model, "pkm", None)
        n_attn = set_attention_backend(model, spec["attn_backend"])
        n_dn = set_deltanet_backend(model, spec["deltanet_backend"])
        intra_doc_info = configure_intra_doc_backend(
            model, spec["intra_doc_backend"], device, check_shape=(int(spec["batch_size"]), int(spec["seq_len"]))
        )
        model.train()
        optim_opts = {**OPTIM_OPT_DEFAULTS, **spec["optim_opts"]}
        model.z_loss_coef = float(optim_opts["z_loss_coef"])
        mu_centering = bool(optim_opts["mu_centering"])
        mu_loss_coef = float(optim_opts["mu_loss_coef"])
        apply_mu_centering = mu_loss = None
        if mu_centering or mu_loss_coef > 0.0:
            if not getattr(model.config, "tie_word_embeddings", False):
                raise ValueError(
                    "optim_opts.mu_centering / mu_loss_coef act on the tied embedding; this model has untied embeddings"
                )
            from orrery.optim_extras import apply_mu_centering, mu_loss
        opt = HybridMuonAdamW.from_model(
            model,
            adam_lr=float(spec["adam_lr"]),
            muon_lr=float(spec["muon_lr"]),
            weight_decay=float(spec["weight_decay"]),
            **{k: v for k, v in optim_opts.items() if k not in NON_OPTIMIZER_OPT_KEYS},
        )
        base_lrs = [float(g["lr"]) for g in opt.param_groups]
        if compile_scope(spec["compile_mode"]) == "transformer-blocks" and device.type == "cuda":
            _compile_blocks(model)  # the trainer's helper: torch.compile(dynamic=False) per block, in place, and it raises the dynamo recompile limit to the block-call count (the default 8 would leave blocks 9+ eager)
            compiled = True

        warmup = max(1, round(WARMUP_FRAC * total_steps))
        sched = make_lr_schedule("wsd", steps=total_steps, warmup=warmup, decay_frac=DECAY_FRAC, min_lr_ratio=0.0)

        loader_kw = {k: v for k, v in spec["loader_opts"].items() if k != "randomize_first_epoch"}
        needs_boundaries = bool(loader_kw.get("doc_shuffle", False)) or float(loader_kw.get("fim_rate", 0.0)) > 0.0
        if needs_boundaries and "bos_id" not in loader_kw and ctx.doc_start_id is None:
            raise ValueError(
                "doc_shuffle / fim_rate split documents at a start token, but these shards have none "
                f"(document start: {ctx.doc_start_kind}); rebuild them with a tokenizer that has <|file_sep|>"
            )
        loader_kw.setdefault("bos_id", int(ctx.doc_start_id if ctx.doc_start_id is not None else ctx.tok.bos_token_id))
        if float(loader_kw.get("fim_rate", 0.0)) > 0.0:
            check_fim_sentinels(ctx.tok, loader_kw.get("fim_ids"))
        train_loader = PinnedShardLoader(
            ctx.train_shards,
            seq_len=seq_len,
            batch_size=bsz,
            allow_epochs=True,
            epoch_seed=seed,
            randomize_first_epoch=True,
            known_sha256=ctx.train_sha256,
            **loader_kw,
        )

        recall_items = build_recall_items(ctx, spec) if (do_eval and recall_probe_config(spec) is not None) else None
        reset_resolved_deltanet_backends()
        mids = intermediate_eval_steps(total_steps, int(spec["eval_points"])) if do_eval else []
        mids = [m for m in mids if m not in tail_set]  # a tail point is a full eval and replaces a cheap one at that step
        loss_buf = torch.zeros(total_steps, dtype=torch.float32, device=device)  # main-head CE only, MTP excluded
        use_mtp = int(cfg.mtp_steps) > 0
        mtp_buf = torch.zeros(total_steps, dtype=torch.float32, device=device) if use_mtp else None
        timer = _SegmentTimer(device, int(spec["warmup_steps"]))
        curve: list[dict[str, Any]] = []
        eval_seconds = 0.0
        lr_sets = ctx.heldout_primary

        def recent_train_ce(upto: int) -> float:
            return float(loss_buf[max(0, upto - LAST_N) : upto].mean().item())

        def recent_train_mtp(upto: int) -> float:
            return float(mtp_buf[max(0, upto - LAST_N) : upto].mean().item())

        train_backends: dict[str, Any] = {}

        def run_eval(step: int, full: bool) -> dict[str, Any]:
            nonlocal eval_seconds
            if not train_backends:  # snapshot before any eval: evals run eager blocks and would mix in per-call counts
                train_backends.update(copy.deepcopy(resolved_deltanet_backends()))
                train_backends["_snapshot"] = True
            t0 = time.perf_counter()
            opt.zero_grad(set_to_none=True)
            point: dict[str, Any] = {
                "step": step,
                "tokens_seen": step * tokens_per_step,
                "full": full,
                "train_ce_recent": recent_train_ce(step),
            }
            if use_mtp:
                point["train_mtp_recent"] = recent_train_mtp(step)
            model.eval()
            try:
                with eager_blocks(model), torch.no_grad():
                    point.update(
                        eval_val_shard(
                            model,
                            ctx,
                            seq_len=seq_len,
                            batch_size=EVAL_BATCH_SIZE,
                            min_tokens=int(spec["val_tokens"] if full else spec["val_tokens_mid"]),
                            device=device,
                            want_unigram=full,
                        )
                    )
                    names = list(ctx.heldout) if full else ([lr_sets] if lr_sets else [])
                    point["heldout"] = eval_heldout(
                        model,
                        ctx,
                        seq_len=seq_len,
                        device=device,
                        names=names,
                        max_docs=None if full else int(spec["heldout_docs_mid"]),
                    )
                    if recall_items is not None:
                        point["recall"] = eval_recall(model, recall_items, spec, device, full=full)
                    if full and spec.get("heldout_lang_dir") is not None:
                        point["heldout_lang"] = eval_lang_heldout(
                            model,
                            ctx,
                            lang_dir=resolve_lang_dir(spec["heldout_lang_dir"]),
                            seq_len=seq_len,
                            tokens_per_lang=int(spec["heldout_lang_tokens"]),
                            device=device,
                        )
            finally:
                model.train()
            point["eval_seconds"] = time.perf_counter() - t0
            eval_seconds += point["eval_seconds"]
            return point

        log(
            f"[{spec['rung']} s{seed}] params={params['total']:,} (non-emb {params['non_embedding']:,}) "
            f"steps={total_steps} tokens={tokens_run:,} compiled={compiled}"
        )
        for step in range(total_steps):
            mult = sched(step)
            for grp, base in zip(opt.param_groups, base_lrs):
                grp["lr"] = base * mult
            timer.before_step(step)
            opt.zero_grad(set_to_none=True)
            step_loss = torch.zeros((), dtype=torch.float32, device=device)
            step_mtp = torch.zeros((), dtype=torch.float32, device=device)
            for _ in range(accum):
                x, y = train_loader.next_batch(device)
                with _amp(device):
                    if use_mtp:
                        # Training-only MTP: backprop CE + mtp_loss_weight * MTP, but log the main-head CE (the
                        # quantity every other rung reports) and the MTP term separately. Never both in one number.
                        # The non-pure loss already carries the z-loss and (router grads on) the MoE balance term.
                        out = model(input_ids=x, labels=y, use_cache=False)
                        if out.mtp_loss is None or out.ce_loss is None:
                            raise RuntimeError("mtp_steps > 0 but the model returned no mtp_loss / ce_loss")
                        loss = out.loss / float(accum)
                        ce_part = out.ce_loss.detach().float() / float(accum)
                        step_mtp += out.mtp_loss.detach().float() / float(accum)
                    else:
                        out = model(input_ids=x, labels=y, use_cache=False, return_pure_ce=True)
                        ce = out.ce_loss / float(accum)  # pure main-head CE (``out.loss`` also carries the optional z-loss)
                        loss = out.loss / float(accum)
                        # MoE: the router balance term is the one auxiliary loss a pure-CE run keeps in the objective;
                        # the reported train CE (step_loss) and every eval number stay main-head CE only.
                        if moe_aux:
                            loss = loss + out.aux_loss / float(accum)
                        ce_part = ce.detach().float()
                if mu_loss_coef > 0.0:  # C5-MU: added to the backprop loss only, never to the reported CE
                    loss = loss + mu_loss(model.get_input_embeddings().weight, mu_loss_coef) / float(accum)
                loss.backward()
                step_loss += ce_part
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            if mu_centering:  # C5-MU: after the optimizer step, under no_grad inside apply_mu_centering
                apply_mu_centering(model.get_input_embeddings().weight)
            if pkm_mod is not None:
                pkm_mod.pop_touched_slots()  # a host-RAM PKM table records every touched slot; nothing else drains it
            loss_buf[step] = step_loss
            if use_mtp:
                mtp_buf[step] = step_mtp
            timer.after_step()
            done = step + 1
            if done % LOG_EVERY == 0:
                recent = recent_train_ce(done)
                if not math.isfinite(recent):
                    raise RuntimeError(f"non-finite training loss near step {done}")
                mtp_txt = f" train_mtp(last {LAST_N})={recent_train_mtp(done):.4f}" if use_mtp else ""
                log(
                    f"[{spec['rung']} s{seed}] step {done}/{total_steps} train_ce(last {LAST_N})={recent:.4f}"
                    f"{mtp_txt} lr_mult={mult:.3f}"
                )
            if done in mids:
                timer.close()
                curve.append(run_eval(done, full=False))
            elif done in tail_set and done != total_steps:
                timer.close()
                point = run_eval(done, full=True)
                point["tail"] = True
                curve.append(point)
                if save_opts.get("tail"):
                    checkpoint(done, "tail")
        timer.close()
        if not train_backends:
            train_backends.update(copy.deepcopy(resolved_deltanet_backends()))
            train_backends["_snapshot"] = True
        if not bool(torch.isfinite(loss_buf).all().item()):
            raise RuntimeError("non-finite training loss in the loss buffer")
        if use_mtp and not bool(torch.isfinite(mtp_buf).all().item()):
            raise RuntimeError("non-finite MTP loss in the MTP buffer")
        train_ce_last = recent_train_ce(total_steps)
        if do_eval:
            curve.append(run_eval(total_steps, full=True))
            if tail_opts:
                curve[-1]["tail"] = True
        if save_opts.get("final"):
            checkpoint(total_steps, "final")
        elif save_opts.get("tail") and total_steps in tail_set:
            checkpoint(total_steps, "tail")
        final: dict[str, Any] = {"train_ce_last50": train_ce_last, "train_ce_window": min(LAST_N, total_steps)}
        if use_mtp:
            final["train_mtp_last50"] = recent_train_mtp(total_steps)
            final["mtp_steps"] = int(cfg.mtp_steps)
            final["mtp_loss_weight"] = float(cfg.mtp_loss_weight)
        if do_eval:
            fin = curve[-1]
            ho = fin["heldout"]
            final.update(
                {k: fin[k] for k in ("val_bpb", "val_ce_nats", "val_tokens_scored", "val_bytes", "unigram_ce_nats", "unigram_bpb")}
            )
            final["heldout"] = ho
            if "heldout_lang" in fin:
                final["heldout_lang"] = fin["heldout_lang"]
                final["heldout_lang_macro_bpb"] = fin["heldout_lang"]["macro_bpb"]
                final["heldout_lang_macro_disjoint_bpb"] = fin["heldout_lang"]["macro_disjoint_bpb"]
            if "recall" in fin:
                final["recall"] = fin["recall"]
                final["recall_gain_macro"] = fin["recall"]["macro"]["recall_gain"]
            if tail_opts:
                final["tail_evals"] = [
                    {
                        "step": p["step"], "tokens_seen": p["tokens_seen"], "val_bpb": p["val_bpb"],
                        "heldout_primary_bpb": (p["heldout"].get(ctx.heldout_primary) or {}).get("bpb") if ctx.heldout_primary else None,
                        "lang_macro_bpb": (p.get("heldout_lang") or {}).get("macro_bpb"),
                        "recall_gain_macro": ((p.get("recall") or {}).get("macro") or {}).get("recall_gain"),
                    }
                    for p in curve if p.get("tail")
                ]
            final["heldout_primary_name"] = ctx.heldout_primary
            final["heldout_primary_bpb"] = ho[ctx.heldout_primary]["bpb"] if ctx.heldout_primary else None
            final["gap_val_minus_train_ce"] = fin["val_ce_nats"] - train_ce_last
            final["eval_window"] = seq_len
            final["heldout_window_ok"] = all(v["max_seq_len"] == seq_len and not v["window_clamped"] for v in ho.values())
            for key in ("val_bpb", "val_ce_nats", "unigram_ce_nats"):
                if not math.isfinite(final[key]):
                    raise RuntimeError(f"non-finite {key}")
            if int(final["val_tokens_scored"]) < int(spec["val_tokens"]):
                raise RuntimeError(f"scored only {final['val_tokens_scored']} val tokens (< {spec['val_tokens']})")

        steady_steps, warm_steps = timer.steps["steady"], timer.steps["warm"]
        steady_sec = timer.seconds["steady"]
        step_sec = steady_sec / steady_steps if steady_steps else None
        train_block = {
            "steps": total_steps,
            "tokens": tokens_run,
            "tokens_per_step": tokens_per_step,
            "train_epochs_equiv": tokens_run / max(1, train_loader.shard_len),
            "wall_seconds": time.perf_counter() - t_run,
            "train_seconds_total": timer.seconds["warm"] + steady_sec,
            "warmup_steps": warm_steps,
            "warmup_seconds": timer.seconds["warm"],
            "steady_steps": steady_steps,
            "steady_seconds": steady_sec,
            "warm_tok_s": (steady_steps * tokens_per_step / steady_sec) if steady_steps and steady_sec > 0 else None,
            "compile_seconds_est": max(0.0, timer.seconds["warm"] - warm_steps * step_sec) if step_sec is not None else None,
            "peak_vram_alloc_mb": round(timer.peak_bytes / (1024 * 1024), 2) if device.type == "cuda" else None,
            "eval_seconds": eval_seconds,
            "compiled": compiled,
            "compile_requested": spec["compile_mode"],
            "compile_scope": compile_scope(spec["compile_mode"]) if compiled else "eager",
            "compile_scope_requested": compile_scope(spec["compile_mode"]),
            "warmup_frac": WARMUP_FRAC,
            "decay_frac": DECAY_FRAC,
            "schedule": "wsd",
            "precision": "bf16-autocast" if device.type == "cuda" else "fp32 (cpu)",
            "tf32": bool(spec["tf32"]),
            "mu_centering": mu_centering,
            "mu_loss_coef": mu_loss_coef,
            "attn_backend": spec["attn_backend"],
            "attention_modules": n_attn,
            "deltanet_backend": spec["deltanet_backend"],
            "deltanet_modules": n_dn,
            "intra_doc_backend": spec["intra_doc_backend"],
            "intra_doc_backend_resolved": intra_doc_info["resolved"],
            "intra_doc_selfcheck": intra_doc_info["selfcheck"],
            "intra_doc_fallback_reason": intra_doc_info["fallback_reason"],
            "resolved_deltanet_backends": {k: v for k, v in train_backends.items() if k != "_snapshot"},
            "resolved_deltanet_backends_after_eval": copy.deepcopy(resolved_deltanet_backends()),
        }
        model_block: dict[str, Any] = {
            "params_total": params["total"],
            "params_non_embedding": params["non_embedding"],
            "params_embedding": params["embedding"],
            "config": json.loads(json.dumps(cfg.to_dict(), default=str)),
        }
        if int(cfg.num_experts) > 1 or bool(cfg.use_pkm_memory):  # sparse layers: params a token reads != params stored
            model_block["params_active_per_token"] = int(model.parameter_summary()["active_params_per_token"])
            model_block["moe_aux_in_loss"] = bool(moe_aux)
        if saved:
            final["checkpoints"] = saved
        return {
            "model": model_block,
            "train": train_block,
            "curve": curve,
            "final": final,
        }
    finally:
        torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = prev_tf32
        if train_loader is not None:
            train_loader.close()
        model = opt = train_loader = None
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
        if compiled:
            torch._dynamo.reset()


def _assert_finite(obj: Any, where: str) -> None:
    """Raise if any float in a receipt body is NaN/inf (a MEASURED receipt must never hold one)."""
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise RuntimeError(f"non-finite value at {where}")
    elif isinstance(obj, dict):
        for k, v in obj.items():
            _assert_finite(v, f"{where}.{k}")
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            _assert_finite(v, f"{where}[{i}]")


def execute_run(
    spec: dict[str, Any], meta: dict[str, Any], ctx: DataContext, device: Any, out_dir: Path, log: Any = print
) -> dict[str, Any]:
    """Run one spec and write its receipt (MEASURED, or FAILED with the error). Never raises for a run failure."""
    started = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    identity = evaluation_identity(spec)
    receipt: dict[str, Any] = {
        "schema": RECEIPT_SCHEMA,
        "rung": spec["rung"],
        "seed": int(spec["seed"]),
        "kind": meta["kind"],
        "export_cost": meta["export_cost"],
        "compare_to": meta["compare_to"],
        "description": meta["description"],
        "started": started,
        "spec": spec,
        "cli_overrides": dict(meta.get("cli_overrides") or {}),
        "heldout_lang_dir_resolved": (
            str(resolve_lang_dir(spec["heldout_lang_dir"])) if spec.get("heldout_lang_dir") is not None else None
        ),
        "spec_hash": spec_hash(spec, ctx.fingerprint, device.type, identity),
        "reuse_identity": identity,
        "data": {
            "data_dir": str(ctx.data_dir),
            "tokenizer_dir": str(ctx.tokenizer_dir),
            "manifest_verified": ctx.verified,
            **ctx.fingerprint,
            "train_shards": [p.name for p in ctx.train_shards],
            "val_shard": ctx.val_shard.name,
            "val_sha256": ctx.val_sha256,
            "train_sha256": ctx.train_sha256,
            "heldout_sets": {n: {"path": str(p), "sha256": ctx.heldout_sha256[n]} for n, p in ctx.heldout.items()},
            "heldout_primary": ctx.heldout_primary,
            "doc_start_id": ctx.doc_start_id,
            "doc_start_kind": ctx.doc_start_kind,
        },
        "env": env_info(device),
        "git": git_info(identity["code_sha256"]),
    }
    try:
        body = run_one(spec, ctx, device, log=log,
                       ckpt_dir=Path(out_dir) / "ckpt" / f"{spec['rung']}__s{int(spec['seed'])}")
        _assert_finite(body, "receipt")
        receipt.update(body)
        receipt["status"] = "MEASURED"
        receipt["error"] = None
    except Exception as exc:  # noqa: BLE001 - a failed rung must leave a FAILED receipt and let the ladder continue
        receipt["status"] = "FAILED"
        receipt["error"] = {"type": type(exc).__name__, "message": str(exc), "traceback": traceback.format_exc()[-6000:]}
        log(f"[{spec['rung']} s{spec['seed']}] FAILED: {type(exc).__name__}: {exc}")
    receipt["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    receipt = portable_value(receipt, WORK_ROOT)
    write_json_atomic(receipt_path(out_dir, spec["rung"], spec["seed"]), receipt)
    return receipt


# --------------------------------------------------------------------------------------------------------------
# summarize
# --------------------------------------------------------------------------------------------------------------
def load_receipts(out_dir: Path) -> dict[str, dict[int, dict[str, Any]]]:
    """``{rung: {seed: receipt}}`` for every receipt file under ``out_dir``, whatever its status.

    A MEASURED receipt is the parsed file. A FAILED one (any status other than MEASURED) is the parsed file too. A file
    that cannot be read or parsed is returned as ``{"status": "CORRUPT", "rung", "seed", "error"}`` with rung and seed
    taken from its ``<rung>__s<seed>.json`` name (a file whose name does not parse is skipped). Callers that need only
    measurements filter on ``rec["status"] == "MEASURED"`` (see ``measured_only``).
    """
    found: dict[str, dict[int, dict[str, Any]]] = {}
    for path in sorted(Path(out_dir).glob("*__s*.json")):
        stem_rung, _sep, stem_seed = path.stem.rpartition("__s")
        try:
            name_seed: int | None = int(stem_seed)
        except ValueError:
            name_seed = None
        try:
            rec = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(rec, dict):
                raise ValueError("receipt is not a JSON object")
        except (OSError, ValueError) as exc:
            if not stem_rung or name_seed is None:
                continue
            found.setdefault(stem_rung, {})[name_seed] = {
                "status": "CORRUPT", "rung": stem_rung, "seed": name_seed, "error": str(exc)[:200],
            }
            continue
        rung = rec.get("rung", stem_rung)
        seed = rec.get("seed", name_seed)
        if not rung or seed is None:
            continue
        if rec.get("status") != "MEASURED":
            rec = {**rec, "status": str(rec.get("status") or "FAILED")}
        try:
            found.setdefault(str(rung), {})[int(seed)] = rec
        except (TypeError, ValueError):
            continue
    return found


def measured_only(receipts: dict[str, dict[int, dict[str, Any]]]) -> dict[str, dict[int, dict[str, Any]]]:
    """The MEASURED part of ``load_receipts`` output (rungs without one are dropped)."""
    out = {r: {s: x for s, x in seeds.items() if x.get("status") == "MEASURED"} for r, seeds in receipts.items()}
    return {r: seeds for r, seeds in out.items() if seeds}


def failed_receipts(receipts: dict[str, dict[int, dict[str, Any]]], rung: str | None) -> dict[int, str]:
    """``{seed: status}`` of the FAILED / CORRUPT receipts of ``rung`` in ``load_receipts`` output."""
    if not rung:
        return {}
    return {s: str(x.get("status")) for s, x in sorted((receipts.get(rung) or {}).items()) if x.get("status") != "MEASURED"}


def receipt_metric(rec: dict[str, Any], metric: str) -> float | None:
    final = rec.get("final") or {}
    if metric == "val":
        v = final.get("val_bpb")
    elif metric == "heldout":
        v = final.get("heldout_primary_bpb")
    elif metric == "lang_macro":
        v = final.get("heldout_lang_macro_bpb")
    elif metric == "lang_macro_disjoint":
        v = final.get("heldout_lang_macro_disjoint_bpb")
    elif metric == "recall":
        # lower-is-better like every other metric: the NEGATED macro recall gain, so ``decide`` gain = cand - base recall_gain
        g = final.get("recall_gain_macro")
        v = None if g is None else -float(g)
    else:
        raise ValueError(f"metric must be val, heldout, lang_macro, lang_macro_disjoint or recall, got {metric!r}")
    return None if v is None else float(v)


def receipt_lang_bpb(rec: dict[str, Any], metric: str = "lang_macro") -> dict[str, float]:
    """``{lang: bpb}`` of a receipt's per-language held-out eval (empty when it has none)."""
    langs = _dig(rec, "final.heldout_lang.langs")
    if not isinstance(langs, dict):
        return {}
    key = "disjoint_bpb" if metric == "lang_macro_disjoint" else "bpb"
    return {str(k): float(v[key]) for k, v in langs.items() if isinstance(v, dict) and v.get(key) is not None}


def lang_paired_gains(
    base_recs: dict[int, dict[str, Any]], cand_recs: dict[int, dict[str, Any]], metric: str = "lang_macro"
) -> dict[str, Any] | None:
    """Per-language paired gain (baseline bpb - candidate bpb, positive = better) over the shared seeds.

    ``None`` unless every shared seed of both arms carries the same non-empty language set. ``gains`` is the mean over
    seeds per language, ``per_seed`` the individual paired gains, ``improved`` the languages whose mean gain is > 0.
    """
    seeds = sorted(set(base_recs) & set(cand_recs))
    if not seeds:
        return None
    base_l = {s: receipt_lang_bpb(base_recs[s], metric) for s in seeds}
    cand_l = {s: receipt_lang_bpb(cand_recs[s], metric) for s in seeds}
    langs = set(base_l[seeds[0]])
    if not langs or any(set(d) != langs for d in (*base_l.values(), *cand_l.values())):
        return None
    per_seed = {lang: {s: base_l[s][lang] - cand_l[s][lang] for s in seeds} for lang in sorted(langs)}
    gains = {lang: statistics.fmean(v.values()) for lang, v in per_seed.items()}
    improved = sorted(lang for lang, g in gains.items() if g > 0.0)
    return {
        "seeds": seeds,
        "gains": gains,
        "per_seed": per_seed,
        "improved": improved,
        "languages": len(gains),
        "n_improved": len(improved),
    }


# Absolute floor of the decision bar, in metric units (bpb / nats). The module has no documented metric noise floor
# (rungs.json only says "three seeds give the noise floor"), so this is the smallest difference worth a verdict for the
# loss-type metrics the ladder compares: seed-to-seed spread of a trained arm is of order 1e-2, float noise is 1e-7.
DEFAULT_NOISE_FLOOR = 0.003
# The range of n paired differences is a poor noise estimate at small n, so the bar scales it. Multipliers are set so that
# for equal arms (null, iid normal paired differences) the false-KEEP rate per side stays small: n=2 ~5% (a plain 1x range
# gives 14.8%; atan(1/(2m))/pi = 5% gives m = 3.16), n=3 ~2% (m = 1.5). For n = 4..12 each multiplier is the 99th percentile
# of mean/range under the null, rounded up to 2 decimals (derive_spread_mult in test_evalfix.py regenerates the table with a
# fixed seed and 200k draws and the test pins it): the false-KEEP rate is ~1.0% at n=4 and 5, 0.84% at n=6, and from n=7 the
# all-seeds-agree rule alone caps it below 1% (P(all gains > 0) = 2^-n: 1.56% at n=6, 0.78% at n=7). A range-only bar with a
# fixed multiplier loses power as n grows (the range grows like sqrt(2 ln n)); the table shrinks the multiplier with n and
# keeps power up to about n=7. Beyond n=7 the power for 1 sigma / 2 sigma effects falls slightly: that is the safe side.
# n > 12 uses the n=12 value (conservative: the null quantile keeps falling).
SPREAD_MULT_BY_N = {
    2: 3.16, 3: 1.5, 4: 1.04, 5: 0.69, 6: 0.53, 7: 0.44, 8: 0.37, 9: 0.33, 10: 0.29, 11: 0.27, 12: 0.25,
}


def spread_mult(n: int) -> float:
    """The range multiplier of the decision bar for ``n`` paired seeds (n > 12 reuses the n=12 value)."""
    if n in SPREAD_MULT_BY_N:
        return SPREAD_MULT_BY_N[n]
    return SPREAD_MULT_BY_N[max(SPREAD_MULT_BY_N)] if n > max(SPREAD_MULT_BY_N) else 1.0


def _failed_labels(failed_seeds: Any) -> list[str]:
    if not failed_seeds:
        return []
    if isinstance(failed_seeds, dict):
        return [f"{k} {v}" for k, v in failed_seeds.items()]
    return [str(x) for x in failed_seeds]


def _incomplete(dec: dict[str, Any], labels: Sequence[str]) -> dict[str, Any]:
    """Replace the verdict of ``dec`` by INCOMPLETE(failed seeds: ...); the verdict it would have had stays in ``would_be``."""
    if dec["decision"] in ("STALE", "INCOMPARABLE"):
        dec["failed_seeds"] = list(labels)
        return dec
    dec.setdefault("would_be", dec["decision"])
    dec["failed_seeds"] = list(labels)
    dec["decision"] = f"INCOMPLETE(failed seeds: {', '.join(labels)})"
    dec["verdict"] = "INCOMPLETE"
    files = ", ".join(f"{m[1]}__s{m[2]}.json" for lab in labels if (m := re.match(r"(\S+) s(\d+)", lab)))
    clear = f"; delete or rerun {files} to clear it" if files else ""
    dec["reason"] = f"{len(labels)} FAILED/CORRUPT seed(s) in the comparison: {', '.join(labels)} (would be {dec['would_be']}: {dec['reason']}){clear}"
    return dec


def decide(
    base: dict[int, float],
    cand: dict[int, float],
    *,
    export_cost: bool = False,
    toks_cost: float | None = None,
    noise_floor: float = DEFAULT_NOISE_FLOOR,
    failed_seeds: Any = None,
) -> dict[str, Any]:
    """The ladder rule on lower-is-better values keyed by seed, over PAIRED differences.

    gain_s = base[s] - cand[s] on the seeds both rungs share (the seed fixes the data order); seeds that are not shared
    are ignored and listed in ``unshared_seeds``. spread = max(gain) - min(gain) (= |g1 - g2| for two seeds);
    bar = max(spread_mult(n) x spread, ``noise_floor``); when the change costs GGUF export or more than 10% tok/s the KEEP
    bar is max(spread_mult(n) x spread, 2 x ``noise_floor``): the same false-KEEP control as a plain arm plus a doubled floor. KEEP: every gain > 0 and mean gain > bar. DROP: every gain < 0 and -mean gain > the plain bar. TIE
    otherwise. Fewer than 2 shared seeds: INSUFFICIENT. Exactly 2: the verdict reads ``KEEP(provisional n=2)`` /
    ``DROP(provisional n=2)`` (``verdict`` holds the bare token, ``provisional`` is True). Any FAILED / CORRUPT seed named in
    ``failed_seeds`` (labels or {label: status}) turns every verdict into ``INCOMPLETE(failed seeds: ...)``.

    Measured false-decision rates for EQUAL arms under unit seed noise (triage O07-01, 20000 draws): the old unpaired
    marginal-range rule gave 10.6% false KEEP and 10.6% false DROP per arm at n=2 (rho 0), 2.4% at n=3, and let a zero
    spread KEEP 1e-7 noise. The paired range rule at a plain 1x multiplier gives 14.8% per side at n=2 (worse), 4.1% at
    n=3, 1.1% at n=4; the multipliers in ``SPREAD_MULT_BY_N`` bring that to about 5% / 2% / 1% per side (n=2 / 3 / 4..5; at n >= 6 the table
    holds the rate at or below 1%), and the floor
    stops zero-spread noise. n=2 stays PROVISIONAL: confirm with a third seed.
    """
    common = sorted(set(base) & set(cand))
    gains = {s: base[s] - cand[s] for s in common}
    spread = (max(gains.values()) - min(gains.values())) if gains else 0.0
    mult = spread_mult(len(common))
    costly = bool(export_cost) or (toks_cost is not None and toks_cost > 0.10)
    drop_bar = max(mult * spread, float(noise_floor))
    # the cost premium is an effect-size premium (twice the floor), not a noise premium: a costly arm gets the same false-KEEP
    # control as a plain one (mult x spread) and must also clear 2 x floor. Doubling the spread term as well made a costly arm
    # need 6.32x the paired range at n=2 (it turned the C1 KEEP into TIE) and left no power at larger n
    bar = max(mult * spread, 2.0 * float(noise_floor)) if costly else drop_bar
    out: dict[str, Any] = {
        "seeds_paired": common,
        "n_paired": len(common),
        "unshared_seeds": {"baseline": sorted(set(base) - set(cand)), "candidate": sorted(set(cand) - set(base))},
        "spread": spread,
        "noise_floor": float(noise_floor),
        "bar": bar,
        "costly": costly,
        "toks_cost": toks_cost,
        "gains": gains,
        "mean_gain": None,
        "decision": "INSUFFICIENT",
        "verdict": "INSUFFICIENT",
        "provisional": False,
        "reason": "",
    }
    if len(common) < 2:
        out["reason"] = f"needs >= 2 seeds shared with the baseline (have {len(common)})"
    else:
        vals = list(gains.values())
        mean_gain = statistics.fmean(vals)
        out["mean_gain"] = mean_gain
        verdict = "TIE"
        if mean_gain > bar and all(g > 0 for g in vals):
            verdict = "KEEP"
            out["reason"] = f"mean gain {mean_gain:.5f} > bar {bar:.5f}, all {len(vals)} paired seeds agree"
        elif -mean_gain > drop_bar and all(g < 0 for g in vals):
            verdict = "DROP"
            out["reason"] = f"mean gain {mean_gain:.5f} < -bar {-drop_bar:.5f}, all {len(vals)} paired seeds agree"
        elif mean_gain > bar:
            out["reason"] = "mean gain above the bar but the paired seeds disagree in sign"
        elif mean_gain > drop_bar and costly:
            out["reason"] = f"gain {mean_gain:.5f} clears the bar but not the costly bar {bar:.5f} (export / tok/s cost: at least 2x floor)"
        else:
            out["reason"] = f"|mean gain| {abs(mean_gain):.5f} within the bar {bar:.5f} (paired spread {spread:.5f}, floor {noise_floor})"
        out["verdict"] = verdict
        out["provisional"] = verdict in ("KEEP", "DROP") and len(common) == 2
        out["decision"] = f"{verdict}(provisional n=2)" if out["provisional"] else verdict
    labels = _failed_labels(failed_seeds)
    if labels:
        _incomplete(out, labels)
    return out


def decide_throughput(
    base_tps: float | None, cand_tps: float | None, base_ce: float | None, cand_ce: float | None, min_gain: float, loss_tol: float
) -> dict[str, Any]:
    out: dict[str, Any] = {"tps_gain": None, "ce_delta": None, "decision": "INSUFFICIENT", "reason": ""}
    if not base_tps or not cand_tps:
        out["reason"] = "missing warm tok/s"
        return out
    out["tps_gain"] = cand_tps / base_tps - 1.0
    if base_ce is not None and cand_ce is not None:
        out["ce_delta"] = cand_ce - base_ce
    else:
        out["reason"] = "no shared seeds: the loss check has no paired train CE (missing on the baseline or the candidate)"
        return out
    if abs(out["ce_delta"]) > loss_tol:
        out["decision"] = "REJECT"
        out["reason"] = f"train CE differs by {out['ce_delta']:+.4f} (> {loss_tol})"
    elif out["tps_gain"] >= min_gain:
        out["decision"] = "ADOPT"
        out["reason"] = f"tok/s {out['tps_gain']:+.1%} >= {min_gain:.0%}, loss within {loss_tol}"
    else:
        out["decision"] = "TIE"
        out["reason"] = f"tok/s {out['tps_gain']:+.1%} < {min_gain:.0%}"
    return out


def _mean(values: Sequence[float | None]) -> float | None:
    vals = [v for v in values if v is not None]
    return statistics.fmean(vals) if vals else None


def _tps_agg(kind: str, values: Sequence[float | None]) -> float | None:
    """Throughput rungs report the MEDIAN of their runs (plan C13-C: speed metrics are median of 3 with min/max);
    other rungs keep the mean. With 1-2 runs the median equals the mean."""
    vals = [v for v in values if v is not None]
    if kind == "throughput":
        return statistics.median(vals) if vals else None
    return _mean(vals)


def _dig(obj: Any, path: str) -> Any:
    for part in path.split("."):
        if not isinstance(obj, dict) or part not in obj:
            return None
        obj = obj[part]
    return obj


def _device_type(rec: dict[str, Any]) -> str | None:
    dev = _dig(rec, "env.device")
    return str(dev).split(":")[0] if dev else None


def _cli_value_ok(key: str, value: Any) -> bool:
    """True when ``value`` is one ``apply_lang_cli`` could have produced for ``key`` (never None; str dir, int tokens)."""
    if key == "heldout_lang_dir":
        return isinstance(value, str)
    if key == "heldout_lang_tokens":
        return isinstance(value, int) and not isinstance(value, bool)
    return False


def receipt_cli_overrides(spec: dict[str, Any], rec: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
    """``(overrides, problems)``: the spec fields ``rec`` took from the command line, validated against the allow list.

    ``spec`` is the rung's spec as today's rungs.json expands it. A receipt written since F139 records them under
    ``cli_overrides`` (``{}`` = none): every key must be in ``CLI_OVERRIDE_KEYS`` and carry the value of the receipt's own
    spec, else ``problems`` is non-empty (the receipt is then STALE). A legacy receipt has no ``cli_overrides`` key; for
    it the overrides are inferred ONLY for allow-listed fields whose recorded value differs from rungs.json. Any other
    differing field is not inferred, stays in the spec diff and keeps the receipt STALE.
    """
    old = rec.get("spec") or {}
    recorded = rec.get("cli_overrides")
    if recorded is None:
        current = {k: portable_value(spec.get(k), WORK_ROOT) for k in CLI_OVERRIDE_KEYS}
        return {k: old[k] for k in CLI_OVERRIDE_KEYS if k in old and _cli_value_ok(k, old[k])
                 and old[k] != spec.get(k) and old[k] != current[k]}, []
    if not isinstance(recorded, dict):
        return {}, [f"cli_overrides is not an object ({recorded!r})"]
    problems = [f"cli_overrides names {k!r}, which is not an allow-listed run-time override {list(CLI_OVERRIDE_KEYS)}"
                for k in sorted(recorded) if k not in CLI_OVERRIDE_KEYS]
    problems += [f"cli_overrides[{k!r}]={v!r} disagrees with the receipt's spec value {old.get(k)!r}"
                 for k, v in sorted(recorded.items()) if k in CLI_OVERRIDE_KEYS and old.get(k) != v]
    problems += [f"cli_overrides[{k!r}]={v!r} is not a value the command line can produce"
                 for k, v in sorted(recorded.items()) if k in CLI_OVERRIDE_KEYS and not _cli_value_ok(k, v)]
    return ({} if problems else dict(recorded)), problems


def stale_reasons(rungs_doc: dict[str, Any], rec: dict[str, Any]) -> list[str]:
    """Why ``rec`` is no longer the receipt of the run that today's rungs.json describes (empty = current).

    The expected spec_hash is recomputed from the CURRENT rungs.json plus the receipt's recorded command-line overrides
    (``receipt_cli_overrides``), the data fingerprint and the device type the receipt itself recorded, so a changed default
    / rung field marks it stale without needing the data directory.
    """
    rid, seed = str(rec.get("rung")), int(rec.get("seed", -1))
    try:
        specs = [sp for sp, _m in expand_runs(rungs_doc, [rid], [seed]) if sp["rung"] == rid]
    except (ValueError, KeyError) as exc:
        return [f"{rid} s{seed}: not expandable from the current rungs.json ({exc})"]
    if not specs:
        return [f"{rid} s{seed}: rung is not in the current rungs.json"]
    spec = specs[0]
    old_spec = rec.get("spec") or {}
    overrides, problems = receipt_cli_overrides(spec, rec)
    if problems:
        return [f"{rid} s{seed}: {p}" for p in problems]
    # command-line overrides (allow-listed run-time fields only): rungs.json plus the receipt's recorded overrides is the
    # spec that run had; the hash below must still match exactly, and the data identity of both arms is compared in
    # _incomparable
    spec = {**spec, **overrides}
    data = rec.get("data") or {}
    fp = {k: data.get(k) for k in ("manifest_sha256", "tokenizer_json_sha256")}
    fp.update({k: data[k] for k in ("heldout_sha256", "training_repositories_sha256") if k in data})
    if rec.get("reuse_identity") is not None:
        expected = spec_hash(spec, fp, _device_type(rec), rec["reuse_identity"])
    else:
        # Historical summaries use the receipt's recorded inputs. Reuse still requires today's full identity.
        hashed = {k: v for k, v in _hash_view(spec).items() if not (k == "optim_opts" and not v)}
        blob = json.dumps({"schema": RECEIPT_SCHEMA, "spec": hashed, "data": fp, "device_type": _device_type(rec)},
                          sort_keys=True, default=str)
        expected = hashlib.sha256(blob.encode("utf-8")).hexdigest()
    if rec.get("spec_hash") == expected:
        return []
    old = rec.get("spec") or {}
    diff = sorted(k for k in set(_hash_view(spec)) | set(_hash_view(old)) if spec.get(k) != old.get(k))
    why = f"spec fields changed: {diff}" if diff else "data fingerprint / device type changed or missing"
    return [f"{rid} s{seed}: spec_hash differs from the current rungs.json ({why})"]


def load_restamp_records(paths: Sequence[Path]) -> list[dict[str, Any]]:
    """Read ``restamp.json`` records (C5-T0 schema ``orrery-tokenizer-restamp-v1``) for ``--restamp-json``."""
    factory = REPO_ROOT / "orrery-zero" / "factory"
    if str(factory) not in sys.path:
        sys.path.insert(0, str(factory))
    restamp_tokenizer = importlib.import_module(_RESTAMP_MODULE)  # variable name: not part of the hashed import closure

    return [restamp_tokenizer.load_restamp(p) for p in paths]


def restamp_aliased(a: dict[str, Any], b: dict[str, Any], restamps: Sequence[dict[str, Any]]) -> bool:
    """True iff receipts ``a`` and ``b`` differ in ``data.manifest_sha256`` / ``data.tokenizer_json_sha256`` exactly as a
    recorded restamp says (equal train/val sha256 included). Unrecorded or partial differences return False."""
    if not restamps:
        return False
    factory = REPO_ROOT / "orrery-zero" / "factory"
    if str(factory) not in sys.path:
        sys.path.insert(0, str(factory))
    restamp_tokenizer = importlib.import_module(_RESTAMP_MODULE)  # variable name: not part of the hashed import closure

    da, db = a.get("data") or {}, b.get("data") or {}
    return any(restamp_tokenizer.restamp_alias(r, da, db) for r in restamps)


def _incomparable(
    a: dict[str, Any], b: dict[str, Any], kind: str, use: str | None, check_code: bool, window_ok: bool = False,
    restamps: Sequence[dict[str, Any]] = (), arch_ok: bool = False,
) -> list[str]:
    """Fields on which receipts ``a`` and ``b`` differ although a bpb / tok/s comparison needs them equal.

    Required fields that are missing from either receipt also count (identity unknown = not comparable).
    ``window_ok`` (a rung that deliberately changes ``seq_len``) drops the trained-window equality from the held-out and
    per-language checks: those score the same documents and bytes whatever the window, so bpb stays comparable; the
    val-shard comparison still needs equal scored-token counts and so stays incomparable across windows.
    """
    out: list[str] = []

    def need(label: str, va: Any, vb: Any, required: bool = True) -> None:
        if (va is None or vb is None) and required:
            out.append(f"{label}: missing ({va!r} vs {vb!r})")
        elif va != vb:
            out.append(f"{label}: {va!r} vs {vb!r}")

    aliased = restamp_aliased(a, b, restamps)  # C5-RA: only the two restamped shas may differ, as recorded
    for key in ("data.manifest_sha256", "data.tokenizer_json_sha256", "data.val_sha256", "data.val_shard", "data.train_sha256"):
        if aliased and key in ("data.manifest_sha256", "data.tokenizer_json_sha256"):
            continue
        need(key, _dig(a, key), _dig(b, key))
    need("device type", _device_type(a), _device_type(b))
    need("train.precision", _dig(a, "train.precision"), _dig(b, "train.precision"))
    for key in ENV_INVARIANT:
        need(f"env.{key}", _dig(a, f"env.{key}"), _dig(b, f"env.{key}"), required=False)
    sa, sb = a.get("spec") or {}, b.get("spec") or {}
    # F139: both arms must have run with the same command-line overrides and the same data identity, whatever the metric
    va, vb = _hash_view(sa), _hash_view(sb)
    for key in CLI_OVERRIDE_KEYS:
        need(f"spec.{key} (CLI-overridable)", va.get(key), vb.get(key), required=False)
    if a.get("cli_overrides") is not None and b.get("cli_overrides") is not None:
        need("cli_overrides", a["cli_overrides"], b["cli_overrides"])
    need("data.heldout_sha256", _dig(a, "data.heldout_sha256"), _dig(b, "data.heldout_sha256"), required=False)
    need("data.training_repositories_sha256", _dig(a, "data.training_repositories_sha256"),
         _dig(b, "data.training_repositories_sha256"), required=False)
    langs_a = {n: (v or {}).get("sha256") for n, v in (_dig(a, "final.heldout_lang.langs") or {}).items()}
    langs_b = {n: (v or {}).get("sha256") for n, v in (_dig(b, "final.heldout_lang.langs") or {}).items()}
    need("final.heldout_lang per-language sha256", langs_a or None, langs_b or None, required=False)
    for key in THROUGHPUT_INVARIANT_SPEC if kind == "throughput" else QUALITY_INVARIANT_SPEC:
        if window_ok and key == "seq_len" and kind != "throughput":
            continue
        if arch_ok and kind == "throughput" and key in ARCH_SPEC_FIELDS:
            continue  # a throughput rung that measures another architecture (T5h, T_*_mtp1) differs here by design
        need(f"spec.{key}", sa.get(key), sb.get(key))
    if check_code:
        need("env.runner_sha256", _dig(a, "env.runner_sha256"), _dig(b, "env.runner_sha256"))
        ca, cb = _dig(a, "git.code_sha256"), _dig(b, "git.code_sha256")
        if not isinstance(ca, dict) or not isinstance(cb, dict):
            out.append("git.code_sha256: missing")
        else:
            for rel in sorted(ca.keys() | cb.keys()):
                if ca.get(rel) != cb.get(rel):
                    out.append(f"git.code_sha256[{rel}]: {str(ca.get(rel))[:12]} vs {str(cb.get(rel))[:12]}")
    if kind != "throughput" and use is not None:
        if use == "val":
            need("final.val_tokens_scored", _dig(a, "final.val_tokens_scored"), _dig(b, "final.val_tokens_scored"))
            ca_, cb_ = (a.get("curve") or [None])[-1], (b.get("curve") or [None])[-1]
            need("val windows scored", (ca_ or {}).get("val_windows"), (cb_ or {}).get("val_windows"))
            # an unmasked baseline (cross-document attention in the val windows) never compares with a doc-masked candidate;
            # recorded only in the last curve entry, absent in pre-O07 receipts (None reads as False: both were scored unmasked)
            need("val doc mask", bool((ca_ or {}).get("val_packed_doc_mask")), bool((cb_ or {}).get("val_packed_doc_mask")), required=False)
        elif use in ("lang_macro", "lang_macro_disjoint"):
            la, lb = _dig(a, "final.heldout_lang"), _dig(b, "final.heldout_lang")
            for key in ("tokens_per_lang", "format") if window_ok else ("window", "tokens_per_lang", "format"):
                need(f"heldout_lang.{key}", (la or {}).get(key), (lb or {}).get(key))
            if use == "lang_macro_disjoint":
                need("training repository set", (la or {}).get("training_repositories_sha256"), (lb or {}).get("training_repositories_sha256"))
                need("disjoint scored languages", (la or {}).get("disjoint_languages_scored"), (lb or {}).get("disjoint_languages_scored"))
            ka, kb = sorted((la or {}).get("langs") or {}), sorted((lb or {}).get("langs") or {})
            need("heldout_lang languages", ka or None, kb or None)
            if ka and ka == kb:
                for lang in ka:
                    for key in (("sha256", "disjoint_tokens_scored", "disjoint_docs_scored", "disjoint_utf8_bytes")
                                if use == "lang_macro_disjoint" else ("sha256", "tokens_scored", "docs_scored", "utf8_bytes")):
                        need(f"heldout_lang[{lang}].{key}", la["langs"][lang].get(key), lb["langs"][lang].get(key))
        elif use == "recall":
            for key in ("probe_set_hash", "window"):
                need(f"final.recall.{key}", _dig(a, f"final.recall.{key}"), _dig(b, f"final.recall.{key}"))
            need("final.recall.n_items", _dig(a, "final.recall.n_items"), _dig(b, "final.recall.n_items"))
        else:
            na, nb = _dig(a, "final.heldout_primary_name"), _dig(b, "final.heldout_primary_name")
            need("final.heldout_primary_name", na, nb)
            if na is not None and na == nb:
                need(f"held-out set {na!r} sha256", _dig(a, f"data.heldout_sets.{na}.sha256"), _dig(b, f"data.heldout_sets.{na}.sha256"))
                for key in ("tokens_scored", "docs_scored") if window_ok else ("tokens_scored", "docs_scored", "max_seq_len"):
                    need(f"held-out {na!r} {key}", _dig(a, f"final.heldout.{na}.{key}"), _dig(b, f"final.heldout.{na}.{key}"))
    return out


def _blocked(kind_decision: str, reasons: Sequence[str]) -> dict[str, Any]:
    shown = list(reasons)
    return {
        "decision": kind_decision,
        "reason": "; ".join(shown[:6]) + (f"; (+{len(shown) - 6} more)" if len(shown) > 6 else ""),
        "mismatches": shown,
        "seeds_paired": [],
        "spread": None,
        "bar": None,
        "costly": False,
        "toks_cost": None,
        "gains": {},
        "mean_gain": None,
        "tps_gain": None,
        "ce_delta": None,
    }


class IncompleteTrainingProvenance(ValueError):
    """A repository-disjoint summary requires every contributing receipt to record complete provenance."""


def _incomplete_disjoint_receipts(recs: dict[int, dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {"rung": rec["rung"], "seed": seed,
         "unknown_training_provenance": _dig(rec, "final.heldout_lang.unknown_training_provenance")}
        for seed, rec in sorted(recs.items())
        if _dig(rec, "final.heldout_lang.training_provenance_complete") is not True
    ]


def _format_incomplete_receipts(receipts: Sequence[dict[str, Any]]) -> str:
    details = []
    for rec in receipts:
        label = f"{rec['rung']} s{rec['seed']}"
        counts = rec["unknown_training_provenance"]
        if isinstance(counts, dict) and counts.get("docs") is not None and counts.get("utf8_bytes") is not None:
            label += f" ({counts['docs']} docs, {counts['utf8_bytes']} UTF-8 bytes with unknown provenance)"
        details.append(label)
    return ", ".join(details)


def summarize(
    rungs_doc: dict[str, Any], out_dir: Path, metric: str = "auto", ignore_code_drift: bool = False,
    *, only: Sequence[str] | None = None, allow_incomplete_provenance: bool = False,
    restamps: Sequence[dict[str, Any]] = (),
) -> list[dict[str, Any]]:
    """One row per rung that has receipts (MEASURED, FAILED or CORRUPT): per-seed metrics, delta vs ``compare_to`` and a decision.

    A FAILED / CORRUPT receipt of ANY seed of the rung or its baseline turns the verdict into INCOMPLETE, also a seed that
    is not on the rung's seed list (a stray ``<rung>__s<seed>.json`` FAILED receipt blocks KEEP for good): delete that
    receipt file (named in the INCOMPLETE reason, ``<out-dir>/<rung>__s<seed>.json``) or rerun the seed to clear it.

    A candidate is only judged against its baseline when every receipt involved is (1) current for today's
    rungs.json (else decision STALE) and (2) comparable with the baseline: same data fingerprint, same val shard,
    same held-out file (sha256, not just name), same device type / precision / library versions, same code files and
    the same comparison-invariant spec fields (else decision INCOMPARABLE). Never KEEP/DROP/TIE across a mismatch.
    Disjoint scores and comparisons require complete training provenance unless explicitly enabled as provenance-override.
    ``restamps`` (``--restamp-json``): a pair whose manifest / tokenizer sha differ only as a restamp.json records (equal
    train / val sha256) is comparable and the decision is flagged ``restamp_alias``; any unrecorded change still refuses.
    """
    all_receipts = load_receipts(out_dir)
    receipts = measured_only(all_receipts)
    selected = set(only or ())
    rows: list[dict[str, Any]] = []
    for rung in rungs_doc["rungs"]:
        rid = rung["id"]
        if selected and rid not in selected and rung.get("group") not in selected:
            continue
        recs = receipts.get(rid)
        failed = failed_receipts(all_receipts, rid)
        if not recs and not failed:
            continue
        kind = rung.get("kind", "quality")
        cmp_to = rung.get("compare_to", None if rid == rungs_doc["baseline"] else rungs_doc["baseline"])
        has_cmp = bool(cmp_to) and cmp_to != rid
        failed_labels = [f"{rid} s{s} {st}" for s, st in failed.items()] + (
            [f"{cmp_to} s{s} {st}" for s, st in failed_receipts(all_receipts, cmp_to).items()] if has_cmp else []
        )
        if not recs:  # every seed of this arm FAILED / CORRUPT: still a row, never a silent omission
            row = {
                "rung": rid, "kind": kind, "compare_to": cmp_to, "export_cost": bool(rung.get("export_cost", False)),
                "seeds": [], "failed_seeds": failed, "val_bpb": {}, "heldout_bpb": {}, "lang_macro_bpb": {},
                "lang_macro_disjoint_bpb": {}, "recall_neg_gain": {}, "recall_gain_macro": {}, "heldout_name": [],
                "train_ce_last50": {}, "warm_tok_s": None, "warm_tok_s_min": None, "warm_tok_s_max": None,
                "peak_vram_mb": None, "compile_seconds": None, "params_total": None, "stale": [],
                "decision": _incomplete(_blocked("INSUFFICIENT", ["no MEASURED receipt"]), failed_labels) if has_cmp else None,
            }
            rows.append(row)
            continue
        base_recs = receipts.get(cmp_to) if cmp_to and cmp_to != rid else None
        incomplete = _incomplete_disjoint_receipts(recs)
        comparison_incomplete = incomplete + _incomplete_disjoint_receipts(base_recs or {})
        use_disjoint = metric == "lang_macro_disjoint" and kind != "throughput"
        if use_disjoint and comparison_incomplete and not allow_incomplete_provenance:
            raise IncompleteTrainingProvenance(
                "lang_macro_disjoint requires complete training provenance for "
                f"{_format_incomplete_receipts(comparison_incomplete)}. "
                "Pass --allow-incomplete-provenance to display provenance-override results."
            )
        export_cost = bool(rung.get("export_cost", False))
        window_ok = bool(rung.get("allow_window_change", False))
        arch_ok = bool(rung.get("allow_arch_change", False))
        seeds = sorted(recs)
        row: dict[str, Any] = {
            "rung": rid,
            "kind": kind,
            "compare_to": cmp_to,
            "export_cost": export_cost,
            "seeds": seeds,
            "failed_seeds": failed,
            "val_bpb": {s: receipt_metric(recs[s], "val") for s in seeds},
            "heldout_bpb": {s: receipt_metric(recs[s], "heldout") for s in seeds},
            "lang_macro_bpb": {s: receipt_metric(recs[s], "lang_macro") for s in seeds},
            "lang_macro_disjoint_bpb": {s: receipt_metric(recs[s], "lang_macro_disjoint") for s in seeds},
            "recall_neg_gain": {s: receipt_metric(recs[s], "recall") for s in seeds},
            "recall_gain_macro": {s: (recs[s].get("final") or {}).get("recall_gain_macro") for s in seeds},
            "heldout_name": sorted({str((recs[s].get("final") or {}).get("heldout_primary_name")) for s in seeds}),
            "train_ce_last50": {s: (recs[s].get("final") or {}).get("train_ce_last50") for s in seeds},
            "warm_tok_s": _tps_agg(kind, [(recs[s].get("train") or {}).get("warm_tok_s") for s in seeds]),
            "warm_tok_s_min": min([v for v in ((recs[s].get("train") or {}).get("warm_tok_s") for s in seeds) if v is not None], default=None),
            "warm_tok_s_max": max([v for v in ((recs[s].get("train") or {}).get("warm_tok_s") for s in seeds) if v is not None], default=None),
            "peak_vram_mb": _mean([(recs[s].get("train") or {}).get("peak_vram_alloc_mb") for s in seeds]),
            "compile_seconds": _mean([(recs[s].get("train") or {}).get("compile_seconds_est") for s in seeds]),
            "params_total": recs[seeds[0]]["model"]["params_total"],
            "stale": [r for s in seeds for r in stale_reasons(rungs_doc, recs[s])],
            "decision": None,
        }
        has_disjoint = any(v is not None for v in row["lang_macro_disjoint_bpb"].values())
        if (has_disjoint or use_disjoint) and incomplete:
            row["lang_macro_disjoint_provenance"] = {
                "status": "incomplete", "overridden": allow_incomplete_provenance, "receipts": incomplete,
            }
            if not allow_incomplete_provenance:
                row["lang_macro_disjoint_bpb"] = dict.fromkeys(seeds)
        if base_recs:
            stale = row["stale"] + [r for s in sorted(base_recs) for r in stale_reasons(rungs_doc, base_recs[s])]
            base_ref = base_recs[min(base_recs)]
            base_tps = _tps_agg(kind, [(base_recs[s].get("train") or {}).get("warm_tok_s") for s in base_recs])
            if kind == "throughput":
                bs = sorted(set(base_recs) & set(recs))
                if stale:
                    row["decision"] = _blocked("STALE", stale)
                else:
                    bad = [
                        f"{c} s{s} vs {cmp_to} s{min(base_recs)}: {m}"
                        for c, group in ((rid, recs), (cmp_to, base_recs))
                        for s, rec in sorted(group.items())
                        if rec is not base_ref
                        for m in _incomparable(base_ref, rec, kind, None, not ignore_code_drift, restamps=restamps, arch_ok=arch_ok)
                    ]
                    row["decision"] = (
                        _blocked("INCOMPARABLE", bad)
                        if bad
                        else decide_throughput(
                            base_tps,
                            row["warm_tok_s"],
                            _mean([(base_recs[s].get("final") or {}).get("train_ce_last50") for s in bs]),
                            _mean([(recs[s].get("final") or {}).get("train_ce_last50") for s in bs]),
                            float(rung.get("adopt_min_gain", 0.20)),
                            float(rung.get("loss_tol", 0.02)),
                        )
                    )
                    if row["decision"]["decision"] not in ("STALE", "INCOMPARABLE") and any(
                        restamp_aliased(base_ref, rec, restamps) for group in (recs, base_recs) for rec in group.values()
                        if rec is not base_ref
                    ):
                        row["decision"]["restamp_alias"] = True
            else:
                names = {str((base_recs[s].get("final") or {}).get("heldout_primary_name")) for s in base_recs} | set(
                    row["heldout_name"]
                )
                use = metric
                if metric == "auto":
                    both = all(receipt_metric(r, "heldout") is not None for r in [*recs.values(), *base_recs.values()])
                    use = "heldout" if both and len(names) == 1 else "val"

                def mismatches(which: str) -> list[str]:
                    return [
                        f"{c} s{s} vs {cmp_to} s{min(base_recs)}: {m}"
                        for c, group in ((rid, recs), (cmp_to, base_recs))
                        for s, rec in sorted(group.items())
                        if rec is not base_ref
                        for m in _incomparable(base_ref, rec, kind, which, not ignore_code_drift, window_ok, restamps)
                    ]

                if stale:
                    dec = _blocked("STALE", stale)
                else:
                    bad = mismatches(use)
                    dec = _blocked("INCOMPARABLE", bad) if bad else None
                label_disjoint_comparison = use_disjoint or (dec is None and has_disjoint)
                if dec is None:
                    key = {"heldout": "heldout_bpb", "lang_macro": "lang_macro_bpb", "lang_macro_disjoint": "lang_macro_disjoint_bpb",
                           "recall": "recall_neg_gain"}.get(use, "val_bpb")
                    base_vals = {s: v for s, v in ((s, receipt_metric(base_recs[s], use)) for s in base_recs) if v is not None}
                    cand_vals = {s: v for s, v in row[key].items() if v is not None}
                    toks_cost = None
                    if base_tps and row["warm_tok_s"]:
                        toks_cost = 1.0 - row["warm_tok_s"] / base_tps
                    dec = decide(base_vals, cand_vals, export_cost=export_cost, toks_cost=toks_cost, failed_seeds=failed_labels)
                    both_seeds = sorted(set(base_recs) & set(recs))
                    dec["metric_gain"] = {}
                    has_lang = any(v is not None for v in row["lang_macro_bpb"].values())
                    show_disjoint = has_disjoint and (allow_incomplete_provenance or not comparison_incomplete)
                    has_recall = any(v is not None for v in row["recall_neg_gain"].values())
                    for m in ("val", "heldout", *(("lang_macro",) if has_lang else ()),
                              *(("lang_macro_disjoint",) if show_disjoint else ()), *(("recall",) if has_recall else ())):
                        if m != use and mismatches(m):
                            dec["metric_gain"][m] = None  # the other metric is not comparable: show nothing, not a wrong delta
                            continue
                        pairs = [
                            (receipt_metric(base_recs[s], m), receipt_metric(recs[s], m)) for s in both_seeds
                        ]
                        pairs = [(x, y) for x, y in pairs if x is not None and y is not None]
                        dec["metric_gain"][m] = statistics.fmean(x - y for x, y in pairs) if pairs and len(pairs) == len(both_seeds) else None
                    lang_metric = "lang_macro_disjoint" if use == "lang_macro_disjoint" else "lang_macro"
                    if has_lang and not mismatches(lang_metric):
                        dec["lang_deltas"] = lang_paired_gains(base_recs, recs, lang_metric)
                if dec["decision"] not in ("STALE", "INCOMPARABLE") and any(
                    restamp_aliased(base_ref, rec, restamps) for group in (recs, base_recs) for rec in group.values()
                    if rec is not base_ref
                ):
                    dec["restamp_alias"] = True
                if comparison_incomplete and label_disjoint_comparison:
                    dec["lang_macro_disjoint_provenance"] = {
                        "status": "incomplete", "overridden": allow_incomplete_provenance,
                        "receipts": comparison_incomplete,
                    }
                dec["metric"] = use
                row["decision"] = dec
        if has_cmp and failed_labels:  # a FAILED / CORRUPT seed on either side blocks KEEP / ADOPT (survivor bias)
            if row["decision"] is None:
                row["decision"] = _blocked("INSUFFICIENT", ["no comparison receipts (the baseline has no MEASURED seed)"])
            if not str(row["decision"]["decision"]).startswith("INCOMPLETE"):
                _incomplete(row["decision"], failed_labels)
        rows.append(row)
    return rows


def _fmt_seeds(vals: dict[int, float | None], digits: int = 4) -> str:
    return " ".join(f"s{s}={v:.{digits}f}" if v is not None else f"s{s}=-" for s, v in sorted(vals.items()))


def format_summary(rows: Sequence[dict[str, Any]]) -> str:
    lines: list[str] = []
    for row in rows:
        v = [x for x in row["val_bpb"].values() if x is not None]
        h = [x for x in row["heldout_bpb"].values() if x is not None]
        params = f"{row['params_total']:,}" if row["params_total"] is not None else "-"
        lines.append(f"== {row['rung']}  ({row['kind']}, vs {row['compare_to'] or '-'}{', export_cost' if row['export_cost'] else ''}) params={params}")
        if row.get("failed_seeds"):
            fl = ", ".join(f"{row['rung']} s{sd} {st}" for sd, st in sorted(row["failed_seeds"].items()))
            lines.append(f"   failed seeds: {len(row['failed_seeds'])} ({fl}); measured seeds: {row['seeds'] or 'none'}; "
                         f"a FAILED receipt stays INCOMPLETE until its file <out-dir>/{row['rung']}__s<seed>.json is deleted or rerun")
        lines.append(f"   val bpb      mean={statistics.fmean(v):.4f}  {_fmt_seeds(row['val_bpb'])}" if v else "   val bpb      -")
        name = "/".join(row["heldout_name"])
        lines.append(f"   heldout[{name}] bpb mean={statistics.fmean(h):.4f}  {_fmt_seeds(row['heldout_bpb'])}" if h else "   heldout bpb  -")
        dm = [x for x in (row.get("lang_macro_disjoint_bpb") or {}).values() if x is not None]
        if dm:
            lines.append(f"   lang_macro_disjoint bpb mean={statistics.fmean(dm):.4f}  {_fmt_seeds(row['lang_macro_disjoint_bpb'])}")
        if provenance := row.get("lang_macro_disjoint_provenance"):
            status = "scores withheld"
            if provenance["overridden"]:
                status = "scores provenance-override" if dm else "provenance override active"
            lines.append(f"   lang_macro_disjoint {status} (incomplete training provenance for "
                         f"{_format_incomplete_receipts(provenance['receipts'])})")
        rg = [x for x in (row.get("recall_gain_macro") or {}).values() if x is not None]
        if rg:
            lines.append(f"   recall_gain macro mean={statistics.fmean(rg):+.4f} nats (higher = better)  "
                         f"{_fmt_seeds(row['recall_gain_macro'])}")
        lm = [x for x in (row.get("lang_macro_bpb") or {}).values() if x is not None]
        if lm:
            lines.append(f"   lang_macro bpb mean={statistics.fmean(lm):.4f}  {_fmt_seeds(row['lang_macro_bpb'])}")
        tc = [x for x in row["train_ce_last50"].values() if x is not None]
        tps = f"{row['warm_tok_s']:,.0f}" if row["warm_tok_s"] else "-"
        if row["warm_tok_s"] and row.get("kind") == "throughput" and len(row["seeds"]) > 1:
            tps += f" (median of {len(row['seeds'])}, min {row['warm_tok_s_min']:,.0f} max {row['warm_tok_s_max']:,.0f})"
        vram = f"{row['peak_vram_mb']:,.0f} MiB" if row["peak_vram_mb"] else "-"
        comp = f"{row['compile_seconds']:.1f}s" if row["compile_seconds"] is not None else "-"
        lines.append(
            f"   train CE(last50)={statistics.fmean(tc):.4f}  warm tok/s={tps}  peak VRAM={vram}  compile~{comp}"
            if tc
            else f"   warm tok/s={tps}  peak VRAM={vram}  compile~{comp}"
        )
        for why in row.get("stale", []):
            lines.append(f"   STALE receipt: {why}")
        dec = row["decision"]
        if dec and (provenance := dec.get("lang_macro_disjoint_provenance")):
            status = "withheld"
            if provenance["overridden"]:
                status = "provenance override active" if dec["decision"] in ("STALE", "INCOMPARABLE") else "provenance-override"
            lines.append(f"   lang_macro_disjoint comparison {status} (incomplete training provenance for "
                         f"{_format_incomplete_receipts(provenance['receipts'])})")
        if dec is None:
            lines.append("   decision: (baseline / no comparison receipts)")
        elif row["kind"] == "throughput":
            gain = f"{dec['tps_gain']:+.1%}" if dec["tps_gain"] is not None else "-"
            lines.append(f"   decision: {dec['decision']}  tok/s {gain} vs {row['compare_to']}  ({dec['reason']})"
                         + ("  (restamp alias)" if dec.get("restamp_alias") else ""))
        elif dec["decision"] in ("STALE", "INCOMPARABLE"):
            lines.append(f"   decision: {dec['decision']} vs {row['compare_to']}  (no KEEP/DROP/TIE: {dec['reason']})")
        else:
            gm = f"{dec['mean_gain']:+.5f}" if dec["mean_gain"] is not None else "-"
            tcst = f"{dec['toks_cost']:+.1%}" if dec["toks_cost"] is not None else "n/a"
            sp = f"{dec['spread']:.5f}" if dec["spread"] is not None else "-"
            br = f"{dec['bar']:.5f}" if dec["bar"] is not None else "-"
            lines.append(
                f"   delta vs {row['compare_to']} [{dec.get('metric', '?')}]: mean gain {gm} (positive = better)  "
                f"paired spread={sp}  bar={br}{' (costly: 2x floor min)' if dec['costly'] else ''}  tok/s cost={tcst}"
            )
            un = dec.get("unshared_seeds") or {}
            if un.get("baseline") or un.get("candidate"):
                lines.append(f"   unshared seeds ignored: baseline {un.get('baseline') or '-'}  candidate {un.get('candidate') or '-'}")
            lines.append(f"   decision: {dec['decision']}  ({dec['reason']})  paired seeds={dec['seeds_paired']}"
                         + ("  (restamp alias)" if dec.get("restamp_alias") else ""))
            mg = dec.get("metric_gain") or {}
            lines.append(
                "   mean gain vs baseline (positive = better): "
                + "  ".join(f"{k} {'nats' if k == 'recall' else 'bpb'} {v:+.5f}" if v is not None
                            else f"{k} {'nats' if k == 'recall' else 'bpb'} n/a" for k, v in mg.items())
            )
            ld = dec.get("lang_deltas")
            if ld:
                lines.append(
                    f"   per-language paired gain vs {row['compare_to']} (positive = better; mean over seeds {ld['seeds']}): "
                    f"{ld['n_improved']}/{ld['languages']} languages improved"
                )
                items = [f"{lang}={g:+.4f}" for lang, g in sorted(ld["gains"].items())]
                for lo in range(0, len(items), 6):
                    lines.append("      " + "  ".join(items[lo : lo + 6]))
    return "\n".join(lines) if lines else "(no MEASURED receipts found)"


# --------------------------------------------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------------------------------------------
def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rungs", type=Path, default=DEFAULT_RUNGS)
    ap.add_argument("--only", nargs="+", default=None, help="rung ids or groups to run/list/summarize")
    ap.add_argument("--seeds", type=int, nargs="+", default=None, help="override the seeds of the selected rungs")
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR, help="shard dir with manifest.json")
    ap.add_argument("--tokenizer-dir", type=Path, default=DEFAULT_TOKENIZER_DIR)
    ap.add_argument("--heldout-dir", type=Path, default=None, help="dir with heldout_clean.jsonl / heldout_overlap.jsonl")
    ap.add_argument(
        "--heldout-lang-dir", type=Path, default=None,
        help="dir of <lang>.jsonl held-out files: also score per-language bpb in the final eval of every quality rung "
        "(sets the run key heldout_lang_dir; default off)",
    )
    ap.add_argument(
        "--heldout-lang-tokens", type=int, default=None,
        help=f"scored tokens per language for --heldout-lang-dir (run key heldout_lang_tokens, default {RUN_DEFAULTS['heldout_lang_tokens']:,})",
    )
    ap.add_argument("--device", default="auto")
    ap.add_argument("--no-verify", action="store_true", help="skip shard sha256 verification (the manifest is still read)")
    ap.add_argument("--force", action="store_true", help="re-run runs whose MEASURED receipt exists (also STALE ones)")
    ap.add_argument("--list", action="store_true", help="print the selected runs and their receipt state, then exit")
    ap.add_argument("--summarize", action="store_true", help="print the per-rung table and KEEP/DROP/TIE decisions")
    ap.add_argument("--metric", choices=("auto", "val", "heldout", "lang_macro", "lang_macro_disjoint", "recall"), default="auto")
    ap.add_argument(
        "--allow-incomplete-provenance", action="store_true",
        help="with --summarize: display provenance-override repository-disjoint results from incomplete or legacy provenance",
    )
    ap.add_argument(
        "--ignore-code-drift", action="store_true",
        help="with --summarize: do not require identical runner / model / data / optimizer source hashes between arms",
    )
    ap.add_argument(
        "--restamp-json", type=Path, action="append", default=[], metavar="PATH",
        help="with --summarize (repeatable): a restamp.json (or the dir holding it, orrery-tokenizer-restamp-v1). Receipts whose "
        "manifest / tokenizer sha differ only as recorded there (equal train / val sha256) pair up; the summary prints (restamp alias)",
    )
    ap.add_argument("--json", action="store_true", help="with --summarize: print machine-readable rows")
    return ap.parse_args(argv)


def apply_lang_cli(
    runs: list[tuple[dict[str, Any], dict[str, Any]]], lang_dir: Path | None, lang_tokens: int | None
) -> list[tuple[dict[str, Any], dict[str, Any]]]:
    """Fold ``--heldout-lang-dir`` / ``--heldout-lang-tokens`` into the specs of the quality rungs that run a full eval.

    The overrides land in the spec (so they are in the receipt and in its spec_hash) and are listed in the run's
    ``meta["cli_overrides"]`` (written to the receipt as ``cli_overrides``); throughput / eval-less rungs are left alone.
    With neither option given the runs are returned unchanged.
    """
    if lang_dir is None and lang_tokens is None:
        return runs
    out = []
    for spec, meta in runs:
        if meta["kind"] == "quality" and spec["eval"] == "full":
            spec = copy.deepcopy(spec)
            applied: dict[str, Any] = {}
            if lang_dir is not None:
                spec["heldout_lang_dir"] = applied["heldout_lang_dir"] = str(Path(lang_dir).resolve())
            if lang_tokens is not None:
                spec["heldout_lang_tokens"] = applied["heldout_lang_tokens"] = int(lang_tokens)
            validate_spec(spec)
            meta = {**meta, "cli_overrides": applied}
        out.append((spec, meta))
    return out


def resolve_device(arg: str, *, for_listing: bool = False) -> Any:
    """``auto`` means cuda:0 and NEVER falls back to cpu (a cpu fp32 number is not a ladder measurement): cpu only
    when asked for explicitly. ``for_listing`` skips the availability check (--list only needs the device type)."""
    import torch

    device = torch.device("cuda:0" if arg == "auto" else arg)
    if device.type == "cuda" and not for_listing and not torch.cuda.is_available():
        raise RuntimeError(
            f"requested {device} ({'auto' if arg == 'auto' else 'explicit'}) but CUDA is unavailable; "
            "pass --device cpu explicitly to run the ladder on the CPU (fp32, not comparable with CUDA bf16 receipts)"
        )
    return device


def main(argv: Sequence[str] | None = None) -> int:
    # Ladders run for hours with stdout redirected to a log file, where Python block-buffers: a run's
    # step lines then sit unwritten for many minutes and a healthy run reads as a stalled one.
    for stream in (sys.stdout, sys.stderr):
        with contextlib.suppress(AttributeError, ValueError):
            stream.reconfigure(line_buffering=True)
    args = parse_args(argv)
    doc = load_rungs(args.rungs)

    if args.summarize:
        try:
            rows = summarize(doc, args.out_dir, args.metric, ignore_code_drift=args.ignore_code_drift, only=args.only,
                             allow_incomplete_provenance=args.allow_incomplete_provenance,
                             restamps=load_restamp_records(args.restamp_json))
        except IncompleteTrainingProvenance as exc:
            print(exc, file=sys.stderr)
            return 2
        print(json.dumps(rows, indent=2, default=str) if args.json else format_summary(rows))
        return 0

    runs = apply_lang_cli(expand_runs(doc, args.only, args.seeds), args.heldout_lang_dir, args.heldout_lang_tokens)
    device = resolve_device(args.device, for_listing=args.list)
    fingerprint = data_fingerprint(args.data_dir, args.tokenizer_dir, args.heldout_dir)
    plan: list[tuple[dict[str, Any], dict[str, Any], str, Path]] = []
    for spec, meta in runs:
        path = receipt_path(args.out_dir, spec["rung"], spec["seed"])
        plan.append((spec, meta, receipt_state(path, spec_hash(spec, fingerprint, device.type)), path))

    if args.list:
        for spec, meta, state, path in plan:
            bad = lang_heldout_problems([(spec, meta)], args.tokenizer_dir)
            note = "  [PREFLIGHT FAIL: " + "; ".join(bad) + "]" if bad else ""
            print(f"{state:9s} {spec['rung']:28s} seed={spec['seed']:<6d} {path.name}{note}")
        return 0

    stale = [p for _s, _m, st, p in plan if st == "STALE"]
    if stale and not args.force:
        print(
            "STALE receipts (MEASURED, but the run spec or data manifest changed since); refusing to reuse or "
            "overwrite them silently. Re-run with --force or move them aside:\n  " + "\n  ".join(str(p) for p in stale),
            file=sys.stderr,
        )
        return 2

    todo = [(s, m) for s, m, st, _p in plan if args.force or st != "MEASURED"]
    skipped = len(plan) - len(todo)
    print(f"{len(plan)} run(s) selected: {skipped} already MEASURED (skipped), {len(todo)} to run", flush=True)
    if not todo:
        return 0

    problems = lang_heldout_problems(todo, args.tokenizer_dir)
    if problems:
        print("per-language held-out preflight failed (nothing was run):\n  " + "\n  ".join(problems), file=sys.stderr)
        return 2

    ctx = DataContext(args.data_dir, args.tokenizer_dir, args.heldout_dir, verify=not args.no_verify)
    print(f"device={device} heldout={list(ctx.heldout)} primary={ctx.heldout_primary}", flush=True)

    failed = 0
    for spec, meta in todo:
        rec = execute_run(spec, meta, ctx, device, args.out_dir)
        if rec["status"] != "MEASURED":
            failed += 1
        else:
            tr, fin = rec["train"], rec["final"]
            tps = f"{tr['warm_tok_s']:,.0f}" if tr["warm_tok_s"] else "-"
            lang_macro = fin.get("heldout_lang_macro_bpb")
            print(
                f"[{spec['rung']} s{spec['seed']}] MEASURED warm tok/s={tps} "
                f"val_bpb={format(fin['val_bpb'], '.4f') if 'val_bpb' in fin else '- (no eval for this rung kind)'} "
                f"heldout[{fin.get('heldout_primary_name')}]={fin.get('heldout_primary_bpb')}"
                + (f" lang_macro={lang_macro:.4f}" if lang_macro is not None else ""),
                flush=True,
            )
    print(f"done: {len(todo) - failed} MEASURED, {failed} FAILED", flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
