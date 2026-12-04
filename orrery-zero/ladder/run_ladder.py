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
  manifest + tokenizer hash) matches the one computed now; a MEASURED receipt for a different spec is STALE and
  stops the run instead of being silently reused (``--force`` re-runs it).

Usage::

    python run_ladder.py --rungs rungs.json --only Q0 Q4 --seeds 1337 2027
    python run_ladder.py --rungs rungs.json --list
    python run_ladder.py --rungs rungs.json --summarize [--metric auto|val|heldout|lang_macro] [--json]
    python run_ladder.py --rungs rungs.json --heldout-lang-dir <corpus_ml/split/heldout> [--heldout-lang-tokens 200000]

Per-language held-out bpb (optional, off unless ``heldout_lang_dir`` / ``--heldout-lang-dir`` is set): the final eval of
a quality rung also scores ``<lang>.jsonl`` files of that directory (documents formatted exactly as the multi-language
shard builder formats them, same tokenizer, main-head CE only, trained window), ~``heldout_lang_tokens`` scored tokens
per language, documents picked by a seeded content hash so every run scores the same ones. ``--summarize`` then also
knows the metric ``lang_macro`` (macro-mean bpb over languages) and prints per-language paired gains.
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import gc
import hashlib
import json
import math
import os
import platform
import statistics
import subprocess
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Iterator, Sequence

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
WORK_ROOT = REPO_ROOT.parent.parent if REPO_ROOT.parent.name == "publish-orrery" else REPO_ROOT.parent
if os.environ.get("ORRERY_WORK_ROOT"):  # worktrees nested deeper (e.g. publish-orrery/lanes/<lane>) point at the data root
    WORK_ROOT = Path(os.environ["ORRERY_WORK_ROOT"])
for _p in (str(REPO_ROOT),):
    if _p not in sys.path:
        sys.path.insert(0, _p)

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
    "compile_mode": "model",  # "model": torch.compile each transformer block (as train_lm.py); "none": eager
    "tf32": True,
    "attn_backend": "auto",
    "deltanet_backend": "auto",
    "eval": "full",  # "none" = throughput rung: train CE only, no val / held-out passes
    "warmup_steps": 3,  # steps excluded from warm tok/s and peak VRAM (compile + allocator + optimizer state)
    "eval_points": 4,  # cheap intermediate evals at i/(n+1) of the run, plus the final full eval
    "val_tokens": 1_000_000,  # final val-shard bpb: at least this many scored tokens
    "val_tokens_mid": 262_144,
    "heldout_docs_mid": 64,  # intermediate evals score only the primary held-out set, this many docs
    "heldout_lang_dir": None,  # dir of <lang>.jsonl held-out files: per-language bpb in the final eval (None = off)
    "heldout_lang_tokens": 200_000,  # scored tokens per language (only used when heldout_lang_dir is set)
    "seed": 1337,
    "rung": "adhoc",
}
RUN_KEYS = tuple(RUN_DEFAULTS)
LANG_EVAL_KEYS = ("heldout_lang_dir", "heldout_lang_tokens")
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
}
OPTIM_OPT_KEYS = tuple(OPTIM_OPT_DEFAULTS)
NS_COEFF_CHOICES = ("default", "polar_express")
LOADER_KEYS = ("doc_shuffle", "fim_rate", "fim_spm_rate", "bos_id", "fim_ids", "randomize_first_epoch")
COMPILE_MODES = ("model", "none")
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
ENV_INVARIANT = ("torch", "triton", "fla", "device_name")
SPECIAL_SAMPLE_TEXTS = (
    "def foo(x):\n    return x + 1\n",
    "# h\u00e9llo \u4e16\u754c \U0001f600\nclass A:\n\tpass\n",
    "    ".join(["alpha_beta", "GammaDelta", "0x1F", "\r\n"]),
)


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
    validate_optim_opts(spec["rung"], spec["optim_opts"])


def validate_optim_opts(rung: str, opts: Any) -> None:
    """Reject unknown keys (a misspelt option would silently run as the baseline) and out-of-range values."""
    if not isinstance(opts, dict):
        raise ValueError(f"{rung}: optim_opts must be an object, got {type(opts).__name__}")
    bad = set(opts) - set(OPTIM_OPT_KEYS)
    if bad:
        raise ValueError(f"{rung}: unknown optim_opts {sorted(bad)}; known: {list(OPTIM_OPT_KEYS)}")
    for key in ("normuon", "cautious_wd"):
        if key in opts and not isinstance(opts[key], bool):
            raise ValueError(f"{rung}: optim_opts.{key} must be a boolean, got {opts[key]!r}")
    if "ns_coeffs" in opts and opts["ns_coeffs"] not in NS_COEFF_CHOICES:
        raise ValueError(f"{rung}: optim_opts.ns_coeffs must be one of {NS_COEFF_CHOICES}, got {opts['ns_coeffs']!r}")
    for key in ("normuon_beta2", "z_loss_coef", "embed_lr_mult", "lm_head_lr_mult"):
        if key in opts and (isinstance(opts[key], bool) or not isinstance(opts[key], (int, float))):
            raise ValueError(f"{rung}: optim_opts.{key} must be a number, got {opts[key]!r}")
    if "normuon_beta2" in opts and not (0.0 <= float(opts["normuon_beta2"]) < 1.0):
        raise ValueError(f"{rung}: optim_opts.normuon_beta2 must be in [0, 1), got {opts['normuon_beta2']!r}")
    if "z_loss_coef" in opts and not (float(opts["z_loss_coef"]) >= 0.0):
        raise ValueError(f"{rung}: optim_opts.z_loss_coef must be >= 0, got {opts['z_loss_coef']!r}")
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
        except FileNotFoundError as exc:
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
RUNNER_SHA256 = _sha256_file(Path(__file__).resolve())


def data_fingerprint(data_dir: Path, tokenizer_dir: Path) -> dict[str, str]:
    """Cheap identity of the data a run trains on: manifest.json and tokenizer.json digests (no shard hashing)."""
    return {
        "manifest_sha256": _sha256_file(Path(data_dir) / "manifest.json"),
        "tokenizer_json_sha256": _sha256_file(Path(tokenizer_dir) / "tokenizer.json"),
    }


def _hash_view(spec: dict[str, Any]) -> dict[str, Any]:
    """``spec`` without the per-language held-out keys when that evaluation is off (hash / diff identity)."""
    if spec.get("heldout_lang_dir") is None:
        return {k: v for k, v in spec.items() if k not in LANG_EVAL_KEYS}
    return dict(spec)


def spec_hash(spec: dict[str, Any], fingerprint: dict[str, str], device_type: str | None = None) -> str:
    """Identity of a run: spec + data fingerprint + device type (cpu fp32 and cuda bf16 are different measurements).

    The per-language held-out keys are part of the identity only when that evaluation is on, and an empty ``optim_opts``
    (the baseline optimizer) is left out, so receipts measured before either option existed keep their hash (and stay
    MEASURED instead of turning STALE).
    """
    hashed = {k: v for k, v in _hash_view(spec).items() if not (k == "optim_opts" and not v)}
    blob = json.dumps(
        {"schema": RECEIPT_SCHEMA, "spec": hashed, "data": fingerprint, "device_type": device_type},
        sort_keys=True,
        default=str,
    )
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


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
def _bytes_to_unicode() -> dict[int, str]:
    """The GPT-2 byte-level BPE alphabet (what the `tokenizers` ByteLevel pre-tokenizer uses)."""
    keep = list(range(ord("!"), ord("~") + 1)) + list(range(0xA1, 0xAC + 1)) + list(range(0xAE, 0xFF + 1))
    chars = keep[:]
    extra = 0
    for b in range(256):
        if b not in keep:
            keep.append(b)
            chars.append(256 + extra)
            extra += 1
    return {b: chr(c) for b, c in zip(keep, chars)}


def build_byte_length_table(tokenizer: Any):
    """``int64[vocab]``: UTF-8 bytes each token id contributes to the decoded text; special tokens are 0.

    Raises ``ValueError`` if a non-special token contains a character outside the byte-level alphabet (then the
    tokenizer is not byte-level BPE and a per-token byte count cannot be read off the vocabulary).
    """
    import torch

    u2b = {ch: b for b, ch in _bytes_to_unicode().items()}
    vocab = tokenizer.get_vocab()
    added = dict(getattr(tokenizer, "added_tokens_decoder", {}) or {})
    special_ids = {int(i) for i, tok in added.items() if getattr(tok, "special", False)}
    special_ids |= {int(i) for i in getattr(tokenizer, "all_special_ids", [])}
    size = max(len(tokenizer), max(vocab.values()) + 1)
    table = torch.zeros(size, dtype=torch.int64)
    for tok_str, tid in vocab.items():
        tid = int(tid)
        if tid in special_ids:
            continue
        if tid in added:  # a non-special added token is literal text
            table[tid] = len(str(added[tid].content).encode("utf-8"))
            continue
        if not all(ch in u2b for ch in tok_str):
            raise ValueError(f"token id {tid} ({tok_str!r}) is outside the byte-level alphabet; not a byte-level BPE vocab")
        table[tid] = len(tok_str)  # one alphabet character per byte
    return table


def check_byte_length_table(tokenizer: Any, table: Any, texts: Sequence[str] = SPECIAL_SAMPLE_TEXTS) -> None:
    """Fail loudly unless summing the table over an encoding reproduces ``len(text.encode('utf-8'))``."""
    for text in texts:
        ids = tokenizer.encode(text, add_special_tokens=False)
        got = int(sum(int(table[i]) for i in ids))
        want = len(text.encode("utf-8"))
        if got != want:
            raise ValueError(f"byte-length table mismatch on {text!r}: table says {got} bytes, UTF-8 is {want}")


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
_HASH_CACHE: dict[str, str] = {}
# Source files whose content decides what a run measures (their sha256 goes into every receipt).
CODE_FILES = (
    "orrery/modeling_orrery.py",
    "orrery/configuration_orrery.py",
    "orrery/data_pipeline.py",
    "orrery/muon.py",
    "orrery/train_lm.py",
    "orrery/delta_core.py",
    "orrery/fused_deltanet.py",
    "orrery-zero/eval/run_e1_harness.py",
)


def code_hashes() -> dict[str, str | None]:
    """sha256 of the imported model / data / optimizer / scoring sources, recomputed per receipt (never cached)."""
    out: dict[str, str | None] = {}
    for rel in CODE_FILES:
        path = REPO_ROOT / rel
        out[rel] = _sha256_file(path) if path.is_file() else None
    return out


def git_info() -> dict[str, Any]:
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
        "code_sha256": code_hashes(),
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
        self.fingerprint = data_fingerprint(self.data_dir, self.tokenizer_dir)
        self.byte_table = build_byte_length_table(self.tok)
        check_byte_length_table(self.tok, self.byte_table)
        self.doc_start_id, self.doc_start_kind = resolve_doc_start(self.manifest, self.tok)
        self.heldout, self.heldout_primary = discover_heldout(self.data_dir, heldout_dir)
        self.heldout_sha256 = {name: _cached_sha256(path) for name, path in self.heldout.items()}


def resolve_doc_start(manifest: dict[str, Any], tokenizer: Any) -> tuple[int | None, str]:
    """``(token id, kind)`` of the token that opens a document in these shards.

    Code shards open documents with ``<bos>``. The multi-language shards (``document_format`` starting with
    ``<|file_sep|>``) have no BOS: a document opens with the ``<|file_sep|>`` id, or, when the tokenizer has no such
    token (header encoded as literal bytes), with nothing a loader could split on (id ``None``).
    """
    fmt = manifest.get("document_format")
    if isinstance(fmt, str) and fmt.startswith("<|file_sep|>"):
        sep = manifest.get("file_sep_token_id")
        return (int(sep), "file_sep") if sep is not None else (None, "file_sep-literal")
    bos = getattr(tokenizer, "bos_token_id", None)
    return (int(bos), "bos") if bos is not None else (None, "none")


def _cached_sha256(path: Path) -> str:
    key = str(Path(path).resolve())
    if key not in _HASH_CACHE:
        _HASH_CACHE[key] = _sha256_file(Path(path))
    return _HASH_CACHE[key]


def discover_heldout(data_dir: Path, heldout_dir: Path | None = None) -> tuple[dict[str, Path], str | None]:
    """Held-out jsonl sets: ``clean`` (+ ``overlap``) when produced for THESE shards, else ``repo_split``.

    Searched, in order: ``heldout_dir`` (explicit, trusted), ``data_dir``, and a sibling ``heldout_split`` directory
    only if its ``heldout_overlap_summary.json`` says it was split from ``data_dir/heldout_repo_split.jsonl``
    (a split made against a different train set would silently misreport overlap).
    """
    data_dir = Path(data_dir)
    candidates: list[Path] = []
    if heldout_dir is not None:
        candidates.append(Path(heldout_dir))
    else:
        candidates.append(data_dir)
        sibling = data_dir.parent / "heldout_split"
        summary = sibling / "heldout_overlap_summary.json"
        if summary.is_file():
            try:
                src = json.loads(summary.read_text(encoding="utf-8")).get("heldout_jsonl", "")
            except (OSError, ValueError):
                src = ""
            if src and os.path.normcase(str(Path(src).resolve())) == os.path.normcase(
                str((data_dir / "heldout_repo_split.jsonl").resolve())
            ):
                candidates.append(sibling)
    for cand in candidates:
        clean = cand / "heldout_clean.jsonl"
        if clean.is_file():
            sets = {"clean": clean}
            overlap = cand / "heldout_overlap.jsonl"
            if overlap.is_file():
                sets["overlap"] = overlap
            return sets, "clean"
    repo_split = data_dir / "heldout_repo_split.jsonl"
    if repo_split.is_file():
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
) -> dict[str, Any]:
    """Bits per byte of the val shard at window ``seq_len``, over >= ``min_tokens`` scored tokens.

    Rows are consecutive ``seq_len`` windows from offset 0 (identical for every run). Each row scores
    ``seq_len - 1`` next-token predictions. NLL, bytes and the unigram histogram accumulate on the device; the
    only host read is the final ``.item()`` batch. The caller has put the model in eval mode.
    """
    import torch

    from orrery.data_pipeline import PinnedShardLoader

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
                    loss = model(input_ids=x, labels=y, use_cache=False, return_pure_ce=True).loss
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
    }
    if counts is not None:
        h = unigram_entropy_nats(counts.cpu())
        out["unigram_ce_nats"] = h
        out["unigram_bpb"] = h * n_tok / (max(1, bytes_i) * math.log(2.0))
    return out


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
    """``{lang: file}`` of a held-out directory (``<lang>.jsonl`` or ``heldout_<lang>.jsonl``); the combined sets
    ``heldout_clean`` / ``heldout_overlap`` / ``heldout_repo_split`` are not languages."""
    d = Path(lang_dir)
    if not d.is_dir():
        raise FileNotFoundError(f"heldout_lang_dir {d} is not a directory")
    files: dict[str, Path] = {}
    for p in sorted(d.glob("*.jsonl")):
        stem = p.stem
        if stem.startswith("heldout_"):  # the shard dir keeps copies as heldout_<lang>.jsonl next to the combined sets
            stem = stem[len("heldout_") :]
            if stem in ("clean", "overlap", "repo_split"):
                continue
        files[stem] = p
    if not files:
        raise FileNotFoundError(f"no <lang>.jsonl held-out files in {d}")
    return dict(sorted(files.items()))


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

    tok = ctx.tok
    if int(tok.eos_token_id) != int(formats.EOS_ID):
        raise ValueError(f"tokenizer eos id {tok.eos_token_id} != {formats.EOS_ID}: not the shard-builder document format")
    sep_id = sb.file_sep_token_id(tok)
    rows: list[tuple[str, str, str]] = []
    with Path(path).open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            text = row.get("text")
            if not isinstance(text, str) or not text:
                continue
            key = hashlib.sha256(f"{row.get('repo', '')}|{row.get('path', '')}|{len(text)}".encode("utf-8")).hexdigest()
            rows.append((key, str(row.get("path") or ""), text))
    rows.sort(key=lambda r: r[0])
    cap = max(1, int(budget_tokens) // 4)
    docs: list[Any] = []
    scored = skipped_long = 0
    for lo in range(0, len(rows), 32):
        if scored >= budget_tokens:
            break
        batch = [(p, t) for _k, p, t in rows[lo : lo + 32]]
        for arr in sb.encode_documents(tok, batch, sep_id):
            if scored >= budget_tokens:
                break
            n = int(arr.size) - 1
            if n < 1:
                continue
            if n > cap:
                skipped_long += 1
                continue
            docs.append(np.asarray(arr, dtype=np.int64))
            scored += n
    return {
        "docs": docs,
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
    table = ctx.byte_table.to(device)
    pad_id = int(ctx.tok.pad_token_id) if ctx.tok.pad_token_id is not None else 0
    win = int(seq_len)
    langs: dict[str, dict[str, Any]] = {}
    for lang, path in files.items():
        sel = select_lang_docs(ctx, path, int(tokens_per_lang))
        if not sel["docs"]:
            raise ValueError(f"{path}: no scoreable held-out document (budget {tokens_per_lang} tokens)")
        windows: list[tuple[int, int, int, int]] = []
        for di, arr in enumerate(sel["docs"]):
            windows.extend((di, b, e, p) for b, e, p in lang_doc_window_plan(int(arr.size), win))
        windows.sort(key=lambda w: (-(w[2] - w[1]), w[0], w[1]))  # similar lengths together: little padding
        nll = torch.zeros((), dtype=torch.float64, device=device)
        n_scored = 0
        nbytes = 0
        for lo in range(0, len(windows), int(batch_size)):
            chunk = windows[lo : lo + int(batch_size)]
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
                nbytes += int(table[lab[:, 1:].clamp(min=0)][lab[:, 1:] != -100].sum().item())
            n_scored += n_valid
        nll_f = float(nll.item())
        langs[lang] = {
            "bpb": nll_f / (max(1, nbytes) * math.log(2.0)),
            "mean_ce_nats": nll_f / max(1, n_scored),
            "docs_scored": len(sel["docs"]),
            "tokens_scored": n_scored,
            "utf8_bytes": nbytes,
            "budget_tokens": int(tokens_per_lang),
            "budget_reached": bool(sel["budget_reached"]),
            "docs_available": int(sel["docs_available"]),
            "docs_skipped_long": int(sel["docs_skipped_long"]),
            "file_sep_encoding": sel["file_sep_encoding"],
            "sha256": _cached_sha256(path),
            "windows": len(windows),
        }
    tot_nll = sum(v["mean_ce_nats"] * v["tokens_scored"] for v in langs.values())
    tot_bytes = sum(v["utf8_bytes"] for v in langs.values())
    return {
        "dir": str(Path(lang_dir)),
        "format": LANG_DOC_FORMAT,
        "window": win,
        "tokens_per_lang": int(tokens_per_lang),
        "langs": langs,
        "macro_bpb": statistics.fmean(v["bpb"] for v in langs.values()),
        "micro_bpb": tot_nll / (max(1, tot_bytes) * math.log(2.0)),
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
def run_one(spec: dict[str, Any], ctx: DataContext, device: Any, log: Any = print) -> dict[str, Any]:
    """Train + evaluate one (rung, seed). Returns the receipt body (raises on any failure)."""
    import torch

    from orrery.data_pipeline import PinnedShardLoader
    from orrery.modeling_orrery import (
        OrreryForCausalLM,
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
        model.train()
        optim_opts = {**OPTIM_OPT_DEFAULTS, **spec["optim_opts"]}
        model.z_loss_coef = float(optim_opts["z_loss_coef"])
        opt = HybridMuonAdamW.from_model(
            model,
            adam_lr=float(spec["adam_lr"]),
            muon_lr=float(spec["muon_lr"]),
            weight_decay=float(spec["weight_decay"]),
            **{k: v for k, v in optim_opts.items() if k != "z_loss_coef"},
        )
        base_lrs = [float(g["lr"]) for g in opt.param_groups]
        if spec["compile_mode"] == "model" and device.type == "cuda":
            _compile_blocks(model)  # the trainer's own helper: torch.compile(dynamic=False) per block, in place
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

        reset_resolved_deltanet_backends()
        mids = intermediate_eval_steps(total_steps, int(spec["eval_points"])) if do_eval else []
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
                loss.backward()
                step_loss += ce_part
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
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
            "warmup_frac": WARMUP_FRAC,
            "decay_frac": DECAY_FRAC,
            "schedule": "wsd",
            "precision": "bf16-autocast" if device.type == "cuda" else "fp32 (cpu)",
            "tf32": bool(spec["tf32"]),
            "attn_backend": spec["attn_backend"],
            "attention_modules": n_attn,
            "deltanet_backend": spec["deltanet_backend"],
            "deltanet_modules": n_dn,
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
        del model, opt, train_loader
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
        "heldout_lang_dir_resolved": (
            str(resolve_lang_dir(spec["heldout_lang_dir"])) if spec.get("heldout_lang_dir") is not None else None
        ),
        "spec_hash": spec_hash(spec, ctx.fingerprint, device.type),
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
        "git": git_info(),
    }
    try:
        body = run_one(spec, ctx, device, log=log)
        _assert_finite(body, "receipt")
        receipt.update(body)
        receipt["status"] = "MEASURED"
        receipt["error"] = None
    except Exception as exc:  # noqa: BLE001 - a failed rung must leave a FAILED receipt and let the ladder continue
        receipt["status"] = "FAILED"
        receipt["error"] = {"type": type(exc).__name__, "message": str(exc), "traceback": traceback.format_exc()[-6000:]}
        log(f"[{spec['rung']} s{spec['seed']}] FAILED: {type(exc).__name__}: {exc}")
    receipt["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    write_json_atomic(receipt_path(out_dir, spec["rung"], spec["seed"]), receipt)
    return receipt


# --------------------------------------------------------------------------------------------------------------
# summarize
# --------------------------------------------------------------------------------------------------------------
def load_receipts(out_dir: Path) -> dict[str, dict[int, dict[str, Any]]]:
    """``{rung: {seed: receipt}}`` for MEASURED receipts under ``out_dir``."""
    found: dict[str, dict[int, dict[str, Any]]] = {}
    for path in sorted(Path(out_dir).glob("*__s*.json")):
        try:
            rec = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if rec.get("status") == "MEASURED" and "rung" in rec and "seed" in rec:
            found.setdefault(str(rec["rung"]), {})[int(rec["seed"])] = rec
    return found


def receipt_metric(rec: dict[str, Any], metric: str) -> float | None:
    final = rec.get("final") or {}
    if metric == "val":
        v = final.get("val_bpb")
    elif metric == "heldout":
        v = final.get("heldout_primary_bpb")
    elif metric == "lang_macro":
        v = final.get("heldout_lang_macro_bpb")
    else:
        raise ValueError(f"metric must be val, heldout or lang_macro, got {metric!r}")
    return None if v is None else float(v)


def receipt_lang_bpb(rec: dict[str, Any]) -> dict[str, float]:
    """``{lang: bpb}`` of a receipt's per-language held-out eval (empty when it has none)."""
    langs = _dig(rec, "final.heldout_lang.langs")
    if not isinstance(langs, dict):
        return {}
    return {str(k): float(v["bpb"]) for k, v in langs.items() if isinstance(v, dict) and v.get("bpb") is not None}


def lang_paired_gains(
    base_recs: dict[int, dict[str, Any]], cand_recs: dict[int, dict[str, Any]]
) -> dict[str, Any] | None:
    """Per-language paired gain (baseline bpb - candidate bpb, positive = better) over the shared seeds.

    ``None`` unless every shared seed of both arms carries the same non-empty language set. ``gains`` is the mean over
    seeds per language, ``per_seed`` the individual paired gains, ``improved`` the languages whose mean gain is > 0.
    """
    seeds = sorted(set(base_recs) & set(cand_recs))
    if not seeds:
        return None
    base_l = {s: receipt_lang_bpb(base_recs[s]) for s in seeds}
    cand_l = {s: receipt_lang_bpb(cand_recs[s]) for s in seeds}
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


def decide(
    base: dict[int, float],
    cand: dict[int, float],
    *,
    export_cost: bool = False,
    toks_cost: float | None = None,
) -> dict[str, Any]:
    """The ladder rule on lower-is-better values keyed by seed.

    gain_s = base[s] - cand[s] on the seeds both rungs share (paired: the seed fixes the data order).
    spread = max(range of all baseline seeds, range of all candidate seeds) (= max(|s1-s2|) for two seeds).
    KEEP: mean gain > bar and every paired gain > 0, bar = spread, or 2 x spread when the change costs GGUF export or
    more than 10% tok/s. DROP: mean gain < -spread (clearly worse than noise). TIE otherwise.
    """
    common = sorted(set(base) & set(cand))
    spread = max(
        (max(base.values()) - min(base.values())) if base else 0.0,
        (max(cand.values()) - min(cand.values())) if cand else 0.0,
    )
    costly = bool(export_cost) or (toks_cost is not None and toks_cost > 0.10)
    bar = spread * (2.0 if costly else 1.0)
    out: dict[str, Any] = {
        "seeds_paired": common,
        "spread": spread,
        "bar": bar,
        "costly": costly,
        "toks_cost": toks_cost,
        "gains": {s: base[s] - cand[s] for s in common},
        "mean_gain": None,
        "decision": "INSUFFICIENT",
        "reason": "",
    }
    if len(common) < 2:
        out["reason"] = f"needs >= 2 seeds shared with the baseline (have {len(common)})"
        return out
    gains = [base[s] - cand[s] for s in common]
    mean_gain = statistics.fmean(gains)
    out["mean_gain"] = mean_gain
    if mean_gain > bar and all(g > 0 for g in gains):
        out["decision"] = "KEEP"
        out["reason"] = f"mean gain {mean_gain:.5f} > bar {bar:.5f}, all {len(gains)} paired seeds agree"
    elif mean_gain < -spread:
        out["decision"] = "DROP"
        out["reason"] = f"mean gain {mean_gain:.5f} < -spread {-spread:.5f}"
    else:
        out["decision"] = "TIE"
        if mean_gain > bar and not all(g > 0 for g in gains):
            out["reason"] = "mean gain above the bar but the paired seeds disagree in sign"
        elif mean_gain > spread and costly:
            out["reason"] = f"gain {mean_gain:.5f} clears the spread but not the 2x bar {bar:.5f} (export / tok/s cost)"
        else:
            out["reason"] = f"|mean gain| {abs(mean_gain):.5f} within the bar {bar:.5f}"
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
    if out["ce_delta"] is not None and abs(out["ce_delta"]) > loss_tol:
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


def _dig(obj: Any, path: str) -> Any:
    for part in path.split("."):
        if not isinstance(obj, dict) or part not in obj:
            return None
        obj = obj[part]
    return obj


def _device_type(rec: dict[str, Any]) -> str | None:
    dev = _dig(rec, "env.device")
    return str(dev).split(":")[0] if dev else None


def stale_reasons(rungs_doc: dict[str, Any], rec: dict[str, Any]) -> list[str]:
    """Why ``rec`` is no longer the receipt of the run that today's rungs.json describes (empty = current).

    The expected spec_hash is recomputed from the CURRENT rungs.json plus the data fingerprint and device type the
    receipt itself recorded, so a changed default / rung field marks it stale without needing the data directory.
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
    if spec.get("heldout_lang_dir") is None and old_spec.get("heldout_lang_dir") is not None:
        # per-language eval switched on from the command line (--heldout-lang-dir): the receipt's own setting stands;
        # the language sets it scored are compared by sha256 / token counts in _incomparable
        spec = {**spec, **{k: old_spec[k] for k in LANG_EVAL_KEYS if k in old_spec}}
    data = rec.get("data") or {}
    fp = {k: data.get(k) for k in ("manifest_sha256", "tokenizer_json_sha256")}
    if rec.get("spec_hash") == spec_hash(spec, fp, _device_type(rec)):
        return []
    old = rec.get("spec") or {}
    diff = sorted(k for k in set(_hash_view(spec)) | set(_hash_view(old)) if spec.get(k) != old.get(k))
    why = f"spec fields changed: {diff}" if diff else "data fingerprint / device type changed or missing"
    return [f"{rid} s{seed}: spec_hash differs from the current rungs.json ({why})"]


def _incomparable(
    a: dict[str, Any], b: dict[str, Any], kind: str, use: str | None, check_code: bool, window_ok: bool = False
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

    for key in ("data.manifest_sha256", "data.tokenizer_json_sha256", "data.val_sha256", "data.val_shard", "data.train_sha256"):
        need(key, _dig(a, key), _dig(b, key))
    need("device type", _device_type(a), _device_type(b))
    need("train.precision", _dig(a, "train.precision"), _dig(b, "train.precision"))
    for key in ENV_INVARIANT:
        need(f"env.{key}", _dig(a, f"env.{key}"), _dig(b, f"env.{key}"), required=False)
    sa, sb = a.get("spec") or {}, b.get("spec") or {}
    for key in THROUGHPUT_INVARIANT_SPEC if kind == "throughput" else QUALITY_INVARIANT_SPEC:
        if window_ok and key == "seq_len" and kind != "throughput":
            continue
        need(f"spec.{key}", sa.get(key), sb.get(key))
    if check_code:
        need("env.runner_sha256", _dig(a, "env.runner_sha256"), _dig(b, "env.runner_sha256"))
        ca, cb = _dig(a, "git.code_sha256"), _dig(b, "git.code_sha256")
        if not isinstance(ca, dict) or not isinstance(cb, dict):
            out.append("git.code_sha256: missing")
        else:
            for rel in CODE_FILES:
                if ca.get(rel) != cb.get(rel):
                    out.append(f"git.code_sha256[{rel}]: {str(ca.get(rel))[:12]} vs {str(cb.get(rel))[:12]}")
    if kind != "throughput" and use is not None:
        if use == "val":
            need("final.val_tokens_scored", _dig(a, "final.val_tokens_scored"), _dig(b, "final.val_tokens_scored"))
            ca_, cb_ = (a.get("curve") or [None])[-1], (b.get("curve") or [None])[-1]
            need("val windows scored", (ca_ or {}).get("val_windows"), (cb_ or {}).get("val_windows"))
        elif use == "lang_macro":
            la, lb = _dig(a, "final.heldout_lang"), _dig(b, "final.heldout_lang")
            for key in ("tokens_per_lang", "format") if window_ok else ("window", "tokens_per_lang", "format"):
                need(f"heldout_lang.{key}", (la or {}).get(key), (lb or {}).get(key))
            ka, kb = sorted((la or {}).get("langs") or {}), sorted((lb or {}).get("langs") or {})
            need("heldout_lang languages", ka or None, kb or None)
            if ka and ka == kb:
                for lang in ka:
                    for key in ("sha256", "tokens_scored", "docs_scored", "utf8_bytes"):
                        need(f"heldout_lang[{lang}].{key}", la["langs"][lang].get(key), lb["langs"][lang].get(key))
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


def summarize(
    rungs_doc: dict[str, Any], out_dir: Path, metric: str = "auto", ignore_code_drift: bool = False
) -> list[dict[str, Any]]:
    """One row per rung with measured receipts: per-seed metrics, delta vs ``compare_to`` and a decision.

    A candidate is only judged against its baseline when every receipt involved is (1) current for today's
    rungs.json (else decision STALE) and (2) comparable with the baseline: same data fingerprint, same val shard,
    same held-out file (sha256, not just name), same device type / precision / library versions, same code files and
    the same comparison-invariant spec fields (else decision INCOMPARABLE). Never KEEP/DROP/TIE across a mismatch.
    """
    receipts = load_receipts(out_dir)
    rows: list[dict[str, Any]] = []
    for rung in rungs_doc["rungs"]:
        rid = rung["id"]
        recs = receipts.get(rid)
        if not recs:
            continue
        kind = rung.get("kind", "quality")
        cmp_to = rung.get("compare_to", None if rid == rungs_doc["baseline"] else rungs_doc["baseline"])
        export_cost = bool(rung.get("export_cost", False))
        window_ok = bool(rung.get("allow_window_change", False))
        seeds = sorted(recs)
        row: dict[str, Any] = {
            "rung": rid,
            "kind": kind,
            "compare_to": cmp_to,
            "export_cost": export_cost,
            "seeds": seeds,
            "val_bpb": {s: receipt_metric(recs[s], "val") for s in seeds},
            "heldout_bpb": {s: receipt_metric(recs[s], "heldout") for s in seeds},
            "lang_macro_bpb": {s: receipt_metric(recs[s], "lang_macro") for s in seeds},
            "heldout_name": sorted({str((recs[s].get("final") or {}).get("heldout_primary_name")) for s in seeds}),
            "train_ce_last50": {s: (recs[s].get("final") or {}).get("train_ce_last50") for s in seeds},
            "warm_tok_s": _mean([(recs[s].get("train") or {}).get("warm_tok_s") for s in seeds]),
            "peak_vram_mb": _mean([(recs[s].get("train") or {}).get("peak_vram_alloc_mb") for s in seeds]),
            "compile_seconds": _mean([(recs[s].get("train") or {}).get("compile_seconds_est") for s in seeds]),
            "params_total": recs[seeds[0]]["model"]["params_total"],
            "stale": [r for s in seeds for r in stale_reasons(rungs_doc, recs[s])],
            "decision": None,
        }
        base_recs = receipts.get(cmp_to) if cmp_to else None
        if cmp_to and base_recs and cmp_to != rid:
            stale = row["stale"] + [r for s in sorted(base_recs) for r in stale_reasons(rungs_doc, base_recs[s])]
            base_ref = base_recs[min(base_recs)]
            base_tps = _mean([(base_recs[s].get("train") or {}).get("warm_tok_s") for s in base_recs])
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
                        for m in _incomparable(base_ref, rec, kind, None, not ignore_code_drift)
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
                        for m in _incomparable(base_ref, rec, kind, which, not ignore_code_drift, window_ok)
                    ]

                if stale:
                    dec = _blocked("STALE", stale)
                else:
                    bad = mismatches(use)
                    dec = _blocked("INCOMPARABLE", bad) if bad else None
                if dec is None:
                    key = {"heldout": "heldout_bpb", "lang_macro": "lang_macro_bpb"}.get(use, "val_bpb")
                    base_vals = {s: v for s, v in ((s, receipt_metric(base_recs[s], use)) for s in base_recs) if v is not None}
                    cand_vals = {s: v for s, v in row[key].items() if v is not None}
                    toks_cost = None
                    if base_tps and row["warm_tok_s"]:
                        toks_cost = 1.0 - row["warm_tok_s"] / base_tps
                    dec = decide(base_vals, cand_vals, export_cost=export_cost, toks_cost=toks_cost)
                    both_seeds = sorted(set(base_recs) & set(recs))
                    dec["metric_gain"] = {}
                    has_lang = any(v is not None for v in row["lang_macro_bpb"].values())
                    for m in ("val", "heldout", *(("lang_macro",) if has_lang else ())):
                        if m != use and mismatches(m):
                            dec["metric_gain"][m] = None  # the other metric is not comparable: show nothing, not a wrong delta
                            continue
                        pairs = [
                            (receipt_metric(base_recs[s], m), receipt_metric(recs[s], m)) for s in both_seeds
                        ]
                        pairs = [(x, y) for x, y in pairs if x is not None and y is not None]
                        dec["metric_gain"][m] = statistics.fmean(x - y for x, y in pairs) if pairs and len(pairs) == len(both_seeds) else None
                    if has_lang and not mismatches("lang_macro"):
                        dec["lang_deltas"] = lang_paired_gains(base_recs, recs)
                dec["metric"] = use
                row["decision"] = dec
        rows.append(row)
    return rows


def _fmt_seeds(vals: dict[int, float | None], digits: int = 4) -> str:
    return " ".join(f"s{s}={v:.{digits}f}" if v is not None else f"s{s}=-" for s, v in sorted(vals.items()))


def format_summary(rows: Sequence[dict[str, Any]]) -> str:
    lines: list[str] = []
    for row in rows:
        v = [x for x in row["val_bpb"].values() if x is not None]
        h = [x for x in row["heldout_bpb"].values() if x is not None]
        lines.append(f"== {row['rung']}  ({row['kind']}, vs {row['compare_to'] or '-'}{', export_cost' if row['export_cost'] else ''}) params={row['params_total']:,}")
        lines.append(f"   val bpb      mean={statistics.fmean(v):.4f}  {_fmt_seeds(row['val_bpb'])}" if v else "   val bpb      -")
        name = "/".join(row["heldout_name"])
        lines.append(f"   heldout[{name}] bpb mean={statistics.fmean(h):.4f}  {_fmt_seeds(row['heldout_bpb'])}" if h else "   heldout bpb  -")
        lm = [x for x in (row.get("lang_macro_bpb") or {}).values() if x is not None]
        if lm:
            lines.append(f"   lang_macro bpb mean={statistics.fmean(lm):.4f}  {_fmt_seeds(row['lang_macro_bpb'])}")
        tc = [x for x in row["train_ce_last50"].values() if x is not None]
        tps = f"{row['warm_tok_s']:,.0f}" if row["warm_tok_s"] else "-"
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
        if dec is None:
            lines.append("   decision: (baseline / no comparison receipts)")
        elif row["kind"] == "throughput":
            gain = f"{dec['tps_gain']:+.1%}" if dec["tps_gain"] is not None else "-"
            lines.append(f"   decision: {dec['decision']}  tok/s {gain} vs {row['compare_to']}  ({dec['reason']})")
        elif dec["decision"] in ("STALE", "INCOMPARABLE"):
            lines.append(f"   decision: {dec['decision']} vs {row['compare_to']}  (no KEEP/DROP/TIE: {dec['reason']})")
        else:
            gm = f"{dec['mean_gain']:+.5f}" if dec["mean_gain"] is not None else "-"
            tcst = f"{dec['toks_cost']:+.1%}" if dec["toks_cost"] is not None else "n/a"
            lines.append(
                f"   delta vs {row['compare_to']} [{dec.get('metric', '?')}]: mean gain {gm} (positive = better)  "
                f"spread={dec['spread']:.5f}  bar={dec['bar']:.5f}{' (2x)' if dec['costly'] else ''}  tok/s cost={tcst}"
            )
            lines.append(f"   decision: {dec['decision']}  ({dec['reason']})  paired seeds={dec['seeds_paired']}")
            mg = dec.get("metric_gain") or {}
            lines.append(
                "   mean gain vs baseline (positive = better): "
                + "  ".join(f"{k} bpb {v:+.5f}" if v is not None else f"{k} bpb n/a" for k, v in mg.items())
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
    ap.add_argument("--metric", choices=("auto", "val", "heldout", "lang_macro"), default="auto")
    ap.add_argument(
        "--ignore-code-drift", action="store_true",
        help="with --summarize: do not require identical runner / model / data / optimizer source hashes between arms",
    )
    ap.add_argument("--json", action="store_true", help="with --summarize: print machine-readable rows")
    return ap.parse_args(argv)


def apply_lang_cli(
    runs: list[tuple[dict[str, Any], dict[str, Any]]], lang_dir: Path | None, lang_tokens: int | None
) -> list[tuple[dict[str, Any], dict[str, Any]]]:
    """Fold ``--heldout-lang-dir`` / ``--heldout-lang-tokens`` into the specs of the quality rungs that run a full eval.

    The overrides land in the spec (so they are in the receipt and in its spec_hash); throughput / eval-less rungs are
    left alone. With neither option given the runs are returned unchanged.
    """
    if lang_dir is None and lang_tokens is None:
        return runs
    out = []
    for spec, meta in runs:
        if meta["kind"] == "quality" and spec["eval"] == "full":
            spec = copy.deepcopy(spec)
            if lang_dir is not None:
                spec["heldout_lang_dir"] = str(Path(lang_dir).resolve())
            if lang_tokens is not None:
                spec["heldout_lang_tokens"] = int(lang_tokens)
            validate_spec(spec)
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
        rows = summarize(doc, args.out_dir, args.metric, ignore_code_drift=args.ignore_code_drift)
        if args.only:
            keep = {r["id"] for r in doc["rungs"] if r["id"] in args.only or r.get("group") in args.only}
            rows = [r for r in rows if r["rung"] in keep]
        print(json.dumps(rows, indent=2, default=str) if args.json else format_summary(rows))
        return 0

    runs = apply_lang_cli(expand_runs(doc, args.only, args.seeds), args.heldout_lang_dir, args.heldout_lang_tokens)
    device = resolve_device(args.device, for_listing=args.list)
    fingerprint = data_fingerprint(args.data_dir, args.tokenizer_dir)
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
            print(
                f"[{spec['rung']} s{spec['seed']}] MEASURED warm tok/s={tps} "
                f"val_bpb={format(fin['val_bpb'], '.4f') if 'val_bpb' in fin else '- (no eval for this rung kind)'} "
                f"heldout[{fin.get('heldout_primary_name')}]={fin.get('heldout_primary_bpb')}"
                + (f" lang_macro={fin['heldout_lang_macro_bpb']:.4f}" if "heldout_lang_macro_bpb" in fin else ""),
                flush=True,
            )
    print(f"done: {len(todo) - failed} MEASURED, {failed} FAILED", flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
