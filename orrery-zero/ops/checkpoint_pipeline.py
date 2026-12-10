"""CPU-only milestone export -> GGUF -> Faithful CPU Orrery + Sonder-Inference smoke test -> Private HF stage upload pipeline.

Safety invariants:
- Strictly CPU-only (sets CUDA_VISIBLE_DEVICES="" for child checks, touches 0 MB of RTX 5070 Ti VRAM;
  100% safe to run while 2-GPU Stage 1 training is active).
- Architecture-faithful verification for `attn_value_residual=True`:
  1. Always runs a 100% faithful CPU PyTorch `OrreryForCausalLM` forward + greedy generation check
     (checks finite logits & generates code completions across 4 prompts with 0 MB GPU VRAM).
  2. Never silently feeds an extension GGUF (`qwen3.attention.value_residual=true`) into stock Ollama /
     unpatched llama.cpp (which would fail or silently drop value-residual blending).
  3. Automatically detects a `value_residual`-capable `sonder-infer.exe` (`SI patch 0004`) if present and
     runs a CPU-only `--backend llamacpp` GGUF load + smoke check against it.
- Private HF upload is fail-closed: creates/verifies ``private=True`` BEFORE uploading any file, uses
  ``HF_HUB_DISABLE_XET=1``, and never uploads PSK files, logs, or user-profile paths.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

# Force strictly CPU-only execution before importing torch
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["HIP_VISIBLE_DEVICES"] = "-1"

REPO_ROOT = Path(os.environ.get("ORRERY_REPO_ROOT") or Path(__file__).resolve().parents[2])
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizerFast
    from orrery.modeling_orrery import OrreryForCausalLM

DEFAULT_RUN_DIR = Path(os.environ.get("ORRERY_RUN_DIR") or Path.cwd())
DEFAULT_TOK_DIR = Path(os.environ.get("ORRERY_TOK_DIR") or (DEFAULT_RUN_DIR / "tokenizer"))
DEFAULT_HF_REPO = os.environ.get("ORRERY_HF_REPO", "")
DEFAULT_STAGE_TOKENS_B = (0.5, 1.0, 2.5, 5.0, 7.5, 10.0, 12.75, 15.0)

SONDER_INFER_CANDIDATES: tuple[Path, ...] = tuple(
    Path(p) for p in (os.environ.get("ORRERY_SONDER_INFER_BIN", ""),) if p.strip()
)

SMOKE_PROMPTS: tuple[tuple[str, str], ...] = (
    ("python_fib", 'def fibonacci(n: int) -> int:\n    """Return the nth Fibonacci number."""\n'),
    ("rust_binary_search", "pub fn binary_search(slice: &[i32], target: i32) -> Option<usize> {\n"),
    ("cpp_clamp", "template <typename T>\nconstexpr T clamp_val(T v, T lo, T hi) {\n"),
    ("bash_backup", "#!/usr/bin/env bash\nset -euo pipefail\n# Archive directory $1 to $2\n"),
)


# HF export precision (review F03-B). Weight matrices are stored as BF16 (half the size of the float32 master weights).
# Tensors the trainer keeps in float32 for precision keep their training-state dtype: every 1-D tensor (RMSNorm and
# QK-norm gains, value-residual lambdas, other gates and biases) and the 2-D control weights that
# ``orrery.lowprec_training.verify_fp32_guards`` audits as float32 (MoE routers, DeltaNet alpha/beta, attention gates,
# MTP heads). Embeddings are converted to BF16 like the other matrices (the GGUF stores them at the weight type
# anyway). Every tensor's training dtype and stored dtype are recorded in the export's ``precision`` manifest.
EXPORT_PRECISION_POLICY = "orrery-hf-export-precision-v1"
EXPORT_MATRIX_DTYPE = "bfloat16"
_PROTECTED_2D_TAGS: tuple[str, ...] = ("router", "alpha_proj", "beta_proj", "attn_gate", "mtp_heads")
_SAFETENSORS_DTYPES = {"F64": "float64", "F32": "float32", "F16": "float16", "BF16": "bfloat16"}
NATIVE_PARITY_NOT_RUN = {
    "status": "not run",
    "reason": "this pipeline runs no full-logit or cached-decode parity check of the GGUF in a native runtime against "
              "the PyTorch model; the Sonder-Inference smoke (when available) only checks that the GGUF loads and generates",
}


def is_precision_protected(name: str, tensor: Any) -> bool:
    """True when the HF export keeps ``tensor``'s training-state dtype (see ``EXPORT_PRECISION_POLICY``)."""
    return int(tensor.ndim) <= 1 or any(tag in name for tag in _PROTECTED_2D_TAGS)


def _dtype_name(dtype: Any) -> str:
    return str(dtype).removeprefix("torch.")


def _stored_hf_dtypes(hf_dir: Path) -> dict[str, str]:
    """{tensor name: dtype} of every tensor in the safetensors file(s) ``save_pretrained`` wrote (header only)."""
    from safetensors import safe_open

    out: dict[str, str] = {}
    for shard in sorted(hf_dir.glob("*.safetensors")):
        with safe_open(str(shard), framework="pt", device="cpu") as fh:
            for key in fh.keys():
                raw = fh.get_slice(key).get_dtype()
                out[key] = _SAFETENSORS_DTYPES.get(raw, raw.lower())
    if not out:
        raise RuntimeError(f"HF export wrote no safetensors file in {hf_dir}")
    return out


def export_precision_record(training_dtypes: dict[str, Any], hf_dir: Path, outtype: str) -> dict[str, Any]:
    """The export's precision manifest: per stored tensor its training-state dtype, HF dtype and whether it was
    converted, plus the list of converted tensors. Raises when a stored tensor has no training-state source."""
    stored = _stored_hf_dtypes(hf_dir)
    unknown = sorted(set(stored) - set(training_dtypes))
    if unknown:
        raise RuntimeError(f"HF export stored tensors with no training-state source: {unknown[:5]}")
    tensors = {}
    for name in sorted(stored):
        train = _dtype_name(training_dtypes[name])
        tensors[name] = {"training_dtype": train, "hf_dtype": stored[name], "converted": train != stored[name]}
    return {
        "policy": EXPORT_PRECISION_POLICY,
        "rule": f"matrices -> {EXPORT_MATRIX_DTYPE}; 1-D tensors (norm gains, QK-norm gains, value-residual lambdas) "
                f"and float32-guarded control weights ({', '.join(_PROTECTED_2D_TAGS)}) keep their training-state dtype",
        "tensors": tensors,
        "converted": sorted(n for n, r in tensors.items() if r["converted"]),
        "gguf_outtype": outtype,
        "gguf_note": f"the GGUF stores 2-D weights as {outtype} and norm gains, QK-norm gains, value-residual lambdas "
                     "and MoE routers as F32, each from the HF values above",
    }


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def find_value_residual_sonder_infer(explicit: Path | None = None) -> Path | None:
    """Return a sonder-infer.exe binary verified to carry SI patch 0004 (`value_residual`), else None."""
    cands = ([explicit] if explicit else []) + list(SONDER_INFER_CANDIDATES)
    for c in cands:
        if c is None or not c.is_file():
            continue
        try:
            # Check binary or adjacent llama.dll for the exact GGUF extension key string
            search_files = [c]
            for dll in c.parent.glob("*.dll"):
                if "llama" in dll.name.lower() or "sonder" in dll.name.lower():
                    search_files.append(dll)
            for f in search_files:
                data = f.read_bytes()
                if b"attn_v_residual" in data or b"value_residual" in data:
                    return c
        except Exception:
            continue
    return None


def find_latest_state(run_dir: Path) -> Path | None:
    latest = run_dir / "latest.json"
    if latest.is_file():
        try:
            meta = json.loads(latest.read_text(encoding="utf-8"))
            for key in ("state_path", "latest_state", "path"):
                v = meta.get(key)
                if v and Path(v).is_file():
                    return Path(v)
        except Exception:
            pass
    pts = sorted(run_dir.glob("runs/**/*.pt"), key=lambda p: p.stat().st_mtime, reverse=True)
    if pts:
        return pts[0]
    fallback = run_dir / "training_state.pt"
    return fallback if fallback.is_file() else None


def read_latest_metrics(run_dir: Path) -> dict[str, Any]:
    out: dict[str, Any] = {}
    mpath = run_dir / "metrics.jsonl"
    if not mpath.is_file():
        return out
    for line in mpath.read_text(encoding="utf-8", errors="replace").splitlines():
        try:
            rec = json.loads(line)
        except Exception:
            continue
        ev = rec.get("event")
        if ev == "train":
            out["last_train"] = rec
        elif ev == "eval":
            out["last_eval"] = rec
        elif ev == "diloco_sync":
            out["last_diloco_sync"] = rec
    return out


def export_state_to_hf_and_gguf(
    state_path: Path,
    tok_dir: Path,
    export_dir: Path,
    stage_label: str,
    outtype: str = "f16",
    with_gguf: bool = True,
) -> tuple[dict[str, Any], "OrreryForCausalLM", "PreTrainedTokenizerFast"]:
    """Export a training state to ``<export_dir>/hf`` (HF safetensors), a GGUF of ``outtype`` and a runtime note.

    Returns ``(info, model, tok)``. ``info`` holds the paths, hashes, counts and the ``precision`` manifest
    (``export_precision_record``). ``model`` is the CPU model that was saved, in the export's MIXED precision: BF16
    matrices with float32 precision-protected tensors (``EXPORT_PRECISION_POLICY``). It cannot run a forward pass
    as-is (a float32 RMSNorm output meets a BF16 Linear); cast it to one dtype first. ``test_faithful_cpu_pytorch``
    casts it to float32, which holds every exported value exactly. The caller owns ``model`` and should drop it
    after the smoke (about 4 GB of float32 weights at 1B once cast).

    With ``with_gguf=False`` only the HF directory is written: no GGUF and no runtime note, and ``info`` has no
    ``gguf_*`` or ``runtime_note`` entries (the HF-only quality-baseline export uses this).
    """
    import torch
    from transformers import PreTrainedTokenizerFast
    from orrery.configuration_orrery import OrreryConfig
    from orrery.export_gguf import export_orrery_to_gguf
    from orrery.modeling_orrery import OrreryForCausalLM, unfuse_projection_state_dict
    from orrery.train_lm import copy_remote_code, scrub_release_files

    export_dir.mkdir(parents=True, exist_ok=True)
    hf_dir = export_dir / "hf"
    gguf_path = export_dir / f"orrery-1b-optb-{stage_label}-{outtype}.gguf"

    print(f"[export] Loading CPU state (mmap=True): {state_path.name}", flush=True)
    payload = torch.load(state_path, map_location="cpu", weights_only=True, mmap=True)
    extra = payload.get("extra") or {}
    run_cfg = extra.get("run_config") or {}

    raw_sd = (
        payload.get("model_state_dict")
        or payload.get("model_state")
        or payload.get("model")
        or payload.get("state_dict")
    )
    if not isinstance(raw_sd, dict):
        raise RuntimeError(f"State file missing model_state_dict: {state_path} (keys={sorted(payload.keys())})")

    # Strip _orig_mod. / compile prefixes while keeping only model tensors (mmap avoids paging optimizer state!).
    # Matrices become BF16; precision-protected tensors keep their training-state dtype (EXPORT_PRECISION_POLICY).
    clean_sd: dict[str, torch.Tensor] = {}
    training_meta: dict[str, torch.Tensor] = {}  # shape + training dtype only (meta tensors), for the manifest
    matrix_dtype = getattr(torch, EXPORT_MATRIX_DTYPE)
    for k, v in raw_sd.items():
        if not isinstance(v, torch.Tensor):
            continue
        nk = k.replace("._orig_mod.", ".").removeprefix("_orig_mod.")
        target = v.dtype if not v.is_floating_point() or is_precision_protected(nk, v) else matrix_dtype
        clean_sd[nk] = v.detach().to(device="cpu", dtype=target).clone()
        training_meta[nk] = torch.empty(v.shape, dtype=v.dtype, device="meta")

    # Reconstruct exact OrreryConfig from preset + saved architecture overrides + detected value_lam
    from orrery import train_lm as _train_lm
    preset_name = extra.get("preset") or run_cfg.get("preset")
    cfg_kwargs: dict[str, Any] = {}
    if preset_name and preset_name in _train_lm.PRESETS:
        cfg_kwargs.update(_train_lm.PRESETS[preset_name])
    arch_dict = (
        run_cfg.get("model_config")
        or payload.get("model_config")
        or payload.get("config")
        or run_cfg.get("architecture")
        or {}
    )
    cfg_kwargs.update({k: v for k, v in arch_dict.items() if not str(k).startswith("__")})
    if any(k.endswith(".value_lam") or ".value_lam" in k for k in clean_sd):
        cfg_kwargs["attn_value_residual"] = True
    cfg_kwargs["fused_projections"] = False
    config = OrreryConfig(**cfg_kwargs)

    if any(".qkv_proj." in k or ".gate_up_proj." in k for k in clean_sd):
        clean_sd = unfuse_projection_state_dict(clean_sd, config)
        training_meta = unfuse_projection_state_dict(training_meta, config)

    if getattr(config, "tie_word_embeddings", True) and "model.embed_tokens.weight" in clean_sd:
        clean_sd["lm_head.weight"] = clean_sd["model.embed_tokens.weight"]
        training_meta["lm_head.weight"] = training_meta["model.embed_tokens.weight"]
    training_dtypes = {k: t.dtype for k, t in training_meta.items()}
    del training_meta

    # Give every parameter its export dtype before loading, so load_state_dict copies values without a cast (a tied
    # lm_head shares the embedding Parameter and follows it). Non-persistent buffers (RoPE caches) stay float32.
    model = OrreryForCausalLM(config)
    with torch.no_grad():
        for name, prm in model.named_parameters():
            if prm.is_floating_point():
                src = clean_sd.get(name)
                prm.data = prm.data.to(src.dtype if src is not None and src.is_floating_point() else matrix_dtype)
    missing, unexpected = model.load_state_dict(clean_sd, strict=False)
    model.eval()
    param_count = sum(p.numel() for p in model.parameters())
    print(f"[export] Loaded CPU HF model (params={param_count:,}, missing={len(missing)}, unexpected={len(unexpected)})", flush=True)
    if missing:
        raise RuntimeError(f"Checkpoint export missing {len(missing)} required tensor(s): {missing[:5]}")
    if unexpected:
        print(f"  unexpected[:5]: {unexpected[:5]}", flush=True)

    # Extract clean token/step metadata BEFORE releasing payload
    step = int(payload.get("step", 0))
    tokens = int(payload.get("tokens_seen", payload.get("tokens", 0)))
    coord_st = extra.get("diloco_coordinator_state") or payload.get("diloco_coordinator_state") or {}
    global_tokens = int(coord_st.get("global_tokens_seen", tokens))
    del payload, raw_sd, clean_sd

    if hf_dir.exists():
        shutil.rmtree(hf_dir)
    hf_dir.mkdir(parents=True)
    model.save_pretrained(hf_dir, safe_serialization=True)
    precision = export_precision_record(training_dtypes, hf_dir, outtype)
    tok = PreTrainedTokenizerFast.from_pretrained(str(tok_dir))
    tok.save_pretrained(hf_dir)
    scrub_release_files(hf_dir)
    copy_remote_code(hf_dir)

    attn_vr = bool(getattr(config, "attn_value_residual", False))
    runtime_note = export_dir / "RUNTIME_NOTE.txt"
    if with_gguf:
        print(f"[export] Exporting GGUF ({outtype}) -> {gguf_path.name}", flush=True)
        export_orrery_to_gguf(
            ckpt_dir=hf_dir,
            out_path=gguf_path,
            outtype=outtype,
            model_name=f"Orrery-1B-OptB-{stage_label}",
            write_modelfile=False,
        )
        runtime_note.write_text(
            f"Model: zero-core-1b-gqa ({stage_label})\n"
            f"GGUF file: {gguf_path.name}\n"
            f"attn_value_residual: {attn_vr}\n"
            f"GGUF extension required: {'qwen3.attention.value_residual (Sonder-Inference SI patch 0004)' if attn_vr else 'stock qwen3'}\n"
            f"Warning: Do NOT load attn_value_residual=True GGUFs into unpatched stock llama.cpp / stock Ollama;\n"
            f"use Sonder-Inference (`sonder-infer --backend llamacpp`) or HF PyTorch `OrreryForCausalLM`.\n",
            encoding="utf-8",
        )

    info = {
        "stage_label": stage_label,
        "state_file": state_path.name,
        "params": param_count,
        "step": step,
        "main_tokens": tokens,
        "global_tokens": global_tokens,
        "attn_value_residual": attn_vr,
        "hf_dir": str(hf_dir),
        "precision": precision,
    }
    if with_gguf:
        info.update({
            "gguf_path": str(gguf_path),
            "gguf_bytes": gguf_path.stat().st_size,
            "gguf_sha256": sha256_file(gguf_path),
            "runtime_note": str(runtime_note),
        })
    return info, model, tok


def test_faithful_cpu_pytorch(
    model: "OrreryForCausalLM",
    tok: "PreTrainedTokenizerFast",
    *,
    max_new_tokens: int = 48,
) -> dict[str, Any]:
    """100% architecture-faithful CPU PyTorch OrreryForCausalLM generation + finite-logit check (0 MB VRAM).

    Casts ``model`` IN PLACE to float32 on CPU: the mixed BF16 / float32 export becomes one dtype without changing any
    exported value (BF16 and float32 are both exact in float32), so the smoke runs the exported precision. Measured
    2026-12-10 on a random-weight ``zero-core-1b-gqa`` (935M parameters, value residual on) on this CPU: about 5 GB
    working set and about 6 s per 48-token prompt in float32 (about 1 s less in BF16)."""
    import torch

    with torch.no_grad():
        return _run_faithful_cpu_pytorch(model, tok, max_new_tokens=max_new_tokens)


def _run_faithful_cpu_pytorch(
    model: "OrreryForCausalLM",
    tok: "PreTrainedTokenizerFast",
    *,
    max_new_tokens: int = 48,
) -> dict[str, Any]:
    import torch
    model = model.to(device="cpu", dtype=torch.float32)
    model.eval()
    results: dict[str, Any] = {
        "engine": "pytorch_cpu_orrery",
        "faithful_value_residual": bool(getattr(model.config, "attn_value_residual", False)),
        # every exported value, unchanged: BF16 matrices and float32 norms / lambdas, all held in float32
        "param_dtype": "float32 (from mixed export)",
        "gpu_vram_mb": 0,
        "all_finite": True,
        "prompts": [],
    }
    eos_id = tok.eos_token_id
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else eos_id

    for pname, prompt in SMOKE_PROMPTS:
        t0 = time.perf_counter()
        enc = tok(prompt, return_tensors="pt", add_special_tokens=False)
        input_ids = enc["input_ids"]
        # First check exact forward logits finiteness & top-1 sanity
        out = model(input_ids=input_ids, use_cache=False)
        last_logits = out.logits[0, -1].float()
        finite = bool(torch.isfinite(last_logits).all().item())
        if not finite:
            results["all_finite"] = False
        top1_id = int(last_logits.argmax().item())
        top1_logit = round(float(last_logits[top1_id].item()), 4)

        gen_ids = model.generate(
            input_ids=input_ids,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            use_cache=True,
            eos_token_id=eos_id,
            pad_token_id=pad_id,
        )
        new_ids = gen_ids[0, input_ids.shape[1] :].tolist()
        completion = tok.decode(new_ids, skip_special_tokens=False)
        dt = round(time.perf_counter() - t0, 2)
        results["prompts"].append({
            "name": pname,
            "finite_logits": finite,
            "top1_token_id": top1_id,
            "top1_logit": top1_logit,
            "generated_tokens": len(new_ids),
            "tok_per_s": round(len(new_ids) / max(dt, 1e-6), 2),
            "wall_s": dt,
            "sample": completion[:320],
        })
    results["ok"] = bool(results["all_finite"] and len(results["prompts"]) == len(SMOKE_PROMPTS))
    return results


def test_sonder_infer_cpu(
    gguf_path: Path,
    sonder_infer_bin: Path | None,
    *,
    max_tokens: int = 32,
) -> dict[str, Any]:
    """Run CPU-only Sonder-Inference (`SI patch 0004`) GGUF smoke test if binary supports value_residual."""
    resolved = find_value_residual_sonder_infer(sonder_infer_bin)
    if resolved is None:
        return {
            "engine": "sonder_infer_cpu",
            "available": False,
            "reason": "No value_residual-enabled sonder-infer.exe (SI patch 0004 / SONDER_WITH_LLAMA_CPP=ON) found; refused unfaithful stock Ollama fallback.",
        }

    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = "-1"
    env["HIP_VISIBLE_DEVICES"] = "-1"
    prompt = SMOKE_PROMPTS[0][1]
    t0 = time.perf_counter()
    # Try standard sonder-infer generate CLI on CPU (--n-gpu-layers 0)
    cmd = [
        str(resolved),
        "generate",
        "--backend", "llamacpp",
        "--n-gpu-layers", "0",
        "--model", str(gguf_path),
        "--prompt", prompt,
        "--max-tokens", str(max_tokens),
        "--temperature", "0",
    ]
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=180, env=env)
        dt = round(time.perf_counter() - t0, 2)
        return {
            "engine": "sonder_infer_cpu",
            "available": True,
            "binary": resolved.name,
            "rc": p.returncode,
            "wall_s": dt,
            "ok": p.returncode == 0,
            "sample": (p.stdout or "").strip()[:320],
            "stderr_tail": (p.stderr or "").strip()[-320:] if p.returncode != 0 else "",
        }
    except Exception as exc:
        return {
            "engine": "sonder_infer_cpu",
            "available": True,
            "binary": resolved.name,
            "ok": False,
            "error": str(exc),
        }


def build_stage_receipt(
    export_info: dict[str, Any],
    cpu_smoke: dict[str, Any],
    si_smoke: dict[str, Any],
    metrics_info: dict[str, Any],
) -> dict[str, Any]:
    """The stage receipt uploaded beside the GGUF (pure). It states what the upload is (a private archival backup, not
    a certified runtime release), that native parity was not run, and the export's per-tensor precision manifest."""
    return {
        "schema": "orrery-stage-receipt-v3",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "model": "zero-core-1b-gqa",
        "release_status": "private archival backup, not a certified runtime release",
        "params": int(export_info.get("params") or 0),
        "attn_value_residual": export_info["attn_value_residual"],
        "gguf_extension": "qwen3.attention.value_residual" if export_info["attn_value_residual"] else "qwen3",
        "stage_label": export_info["stage_label"],
        "step": export_info["step"],
        "main_tokens": export_info["main_tokens"],
        "global_tokens": export_info["global_tokens"],
        "gguf_file": Path(export_info["gguf_path"]).name,
        "gguf_bytes": export_info["gguf_bytes"],
        "gguf_sha256": export_info["gguf_sha256"],
        "precision": export_info.get("precision"),
        "last_eval": {
            k: metrics_info.get("last_eval", {}).get(k)
            for k in ("step", "tokens", "val_loss", "val_bpb", "val_ppl")
            if k in metrics_info.get("last_eval", {})
        },
        "faithful_cpu_smoke": cpu_smoke,
        "sonder_infer_cpu_smoke": si_smoke,
        "native_parity": dict(NATIVE_PARITY_NOT_RUN),
    }


def upload_stage_to_private_hf(
    repo_id: str,
    export_info: dict[str, Any],
    cpu_smoke: dict[str, Any],
    si_smoke: dict[str, Any],
    metrics_info: dict[str, Any],
    include_hf_weights: bool = True,
) -> dict[str, Any]:
    if not str(repo_id or "").strip():
        raise ValueError("REFUSING UPLOAD: --hf-repo / ORRERY_HF_REPO must be non-empty.")
    if not cpu_smoke.get("skipped") and not cpu_smoke.get("ok"):
        raise RuntimeError(f"REFUSING UPLOAD: faithful CPU PyTorch smoke test failed: {cpu_smoke}")
    os.environ["HF_HUB_DISABLE_XET"] = "1"
    from huggingface_hub import HfApi

    api = HfApi()
    api.create_repo(repo_id=repo_id, repo_type="model", private=True, exist_ok=True)
    info = api.repo_info(repo_id=repo_id, repo_type="model")
    if not getattr(info, "private", False):
        raise RuntimeError(f"REFUSING UPLOAD: HF repo {repo_id} is NOT private!")

    stage_label = export_info["stage_label"]
    stage_prefix = f"1b/{stage_label}"
    export_dir = Path(export_info["gguf_path"]).parent
    gguf_path = Path(export_info["gguf_path"])

    receipt = build_stage_receipt(export_info, cpu_smoke, si_smoke, metrics_info)
    receipt_path = export_dir / "stage_receipt.json"
    receipt_path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")

    uploaded: list[str] = []
    for local_p, rel in [
        (gguf_path, f"{stage_prefix}/{gguf_path.name}"),
        (export_dir / "RUNTIME_NOTE.txt", f"{stage_prefix}/RUNTIME_NOTE.txt"),
        (receipt_path, f"{stage_prefix}/stage_receipt.json"),
    ]:
        api.upload_file(
            path_or_fileobj=str(local_p),
            path_in_repo=rel,
            repo_id=repo_id,
            repo_type="model",
            commit_message=f"Upload {stage_prefix} ({local_p.name})",
        )
        uploaded.append(rel)

    if include_hf_weights:
        hf_dir = Path(export_info["hf_dir"])
        api.upload_folder(
            folder_path=str(hf_dir),
            path_in_repo=f"{stage_prefix}/hf",
            repo_id=repo_id,
            repo_type="model",
            commit_message=f"Upload {stage_prefix} HF weights & tokenizer",
        )
        uploaded.append(f"{stage_prefix}/hf/")

    return {"repo_id": repo_id, "private": True, "stage_prefix": stage_prefix, "uploaded": uploaded}


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Export Orrery checkpoint to HF+GGUF, run faithful CPU Orrery/Sonder smoke test, upload to private HF."
    )
    ap.add_argument("--run-dir", type=Path, default=DEFAULT_RUN_DIR)
    ap.add_argument("--tok-dir", type=Path, default=None)
    ap.add_argument("--state", type=Path, default=None, help="Explicit .pt state path (default: latest in run-dir)")
    ap.add_argument("--stage-label", type=str, default=None, help="e.g. stage-0.50B (default: derived from global_tokens)")
    ap.add_argument("--outtype", choices=("f16", "bf16", "f32"), default="f16")
    ap.add_argument("--max-new-tokens", type=int, default=48)
    ap.add_argument("--sonder-infer-bin", type=Path, default=None)
    ap.add_argument("--hf-repo", type=str, default=DEFAULT_HF_REPO)
    ap.add_argument("--skip-smoke", action="store_true")
    ap.add_argument("--skip-upload", action="store_true")
    ap.add_argument("--gguf-only-upload", action="store_true")
    args = ap.parse_args()

    state_path = args.state or find_latest_state(args.run_dir)
    if state_path is None or not state_path.is_file():
        print(f"NO_STATE_FOUND in {args.run_dir}", flush=True)
        return 2

    metrics_info = read_latest_metrics(args.run_dir)
    if args.stage_label:
        stage_label = args.stage_label
    else:
        lt = metrics_info.get("last_train") or {}
        ds = metrics_info.get("last_diloco_sync") or {}
        gtok = int(ds.get("global_tokens_seen") or lt.get("tokens") or 0)
        stage_label = f"stage-{gtok / 1e9:05.2f}B"

    resolved_tok_dir = (
        args.tok_dir
        if args.tok_dir is not None
        else (Path(os.environ["ORRERY_TOK_DIR"]) if os.environ.get("ORRERY_TOK_DIR") else (args.run_dir / "tokenizer"))
    )
    export_dir = args.run_dir / "exports" / f"1b-{stage_label}"
    export_info, model, tok = export_state_to_hf_and_gguf(
        state_path, resolved_tok_dir, export_dir, stage_label, outtype=args.outtype
    )
    if args.skip_smoke:
        cpu_smoke: dict[str, Any] = {"skipped": True}
        si_smoke: dict[str, Any] = {"skipped": True}
    else:
        print("[smoke] Running faithful CPU PyTorch OrreryForCausalLM smoke (0 MB VRAM)...", flush=True)
        cpu_smoke = test_faithful_cpu_pytorch(model, tok, max_new_tokens=args.max_new_tokens)
        print(f"[smoke] CPU PyTorch ok={cpu_smoke.get('ok')} finite={cpu_smoke.get('all_finite')}", flush=True)
        si_smoke = test_sonder_infer_cpu(
            Path(export_info["gguf_path"]), args.sonder_infer_bin, max_tokens=min(32, args.max_new_tokens)
        )
        print(f"[smoke] Sonder-Inference available={si_smoke.get('available')} ok={si_smoke.get('ok')}", flush=True)

    # Release CPU model before upload
    del model

    upload_info = (
        {"skipped": True}
        if args.skip_upload
        else upload_stage_to_private_hf(
            args.hf_repo,
            export_info,
            cpu_smoke,
            si_smoke,
            metrics_info,
            include_hf_weights=not args.gguf_only_upload,
        )
    )

    summary = {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "export": export_info,
        "faithful_cpu_smoke": cpu_smoke,
        "sonder_infer_cpu_smoke": si_smoke,
        "hf_upload": upload_info,
    }
    log_path = args.run_dir / "sonder_eval_log.jsonl"
    with log_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(summary) + "\n")
    print(
        "PIPELINE_OK:",
        json.dumps({
            "stage": stage_label,
            "global_tokens": export_info["global_tokens"],
            "gguf_mb": round(export_info["gguf_bytes"] / 1e6, 1),
            "cpu_smoke_ok": cpu_smoke.get("ok"),
            "sonder_infer_ok": si_smoke.get("ok"),
            "hf_repo": upload_info.get("repo_id"),
            "hf_prefix": upload_info.get("stage_prefix"),
        }),
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
