#!/usr/bin/env python3
"""Portable interactive code-completion console for Orrery Zero 1B (GQA).

Supports CPU, GPU (CUDA / ROCm / MPS), and hybrid GPU+CPU placement (--device both)
with full ResFormer value-residual (attn_ctx.v_first) routing.

Examples:
    python console.py --device cpu
    python console.py --device gpu
    python console.py --device both --gpu-layers auto
    python console.py --model ./orrery/checkpoints/stage1-12b-step-49256 --device cpu --smoke
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import os
from pathlib import Path
import sys
import time
from typing import Any

DEFAULT_REPO = "krill156/orrery-zero-1b-gqa"
DEFAULT_REVISION = "6a7f0b5e93ddd54d1a29ab8b39879f5463c58bcb"
DEFAULT_SUBFOLDER = "checkpoints/stage1-12b-step-49256"
DEFAULT_SYSTEM_PROMPT = "You are Orrery, a helpful local coding assistant."
SMOKE_PROMPT = "<|file_sep|>math_utils.py\ndef square(n: int) -> int:\n    "
_IM_END_TOKEN = "<|im_end|>"
_EXACT_RAW_SUFFIXES = ("<|fim_middle|>",)

_DEVICE_CHOICES = ("auto", "cpu", "gpu", "cuda", "mps", "both", "hybrid")
_HYBRID_TENSOR_KWARGS = ("hidden_states", "cos", "sin", "cur_mask", "kv_mask", "value_embed", "v_first_in")
_FULL_GPU_MIN_FREE_BYTES = int(2.5 * 1024**3)
_HYBRID_MIN_FREE_BYTES = 512 * 1024**2
_HYBRID_RESERVE_BYTES = 512 * 1024**2


def parse_early_device(argv: list[str]) -> str:
    """Read --device before importing torch so CPU mode hides GPUs cleanly."""
    for i, tok in enumerate(argv):
        if tok == "--device" and i + 1 < len(argv):
            return argv[i + 1].strip().lower()
        if tok.startswith("--device="):
            return tok.split("=", 1)[1].strip().lower()
    return "auto"


def hide_gpus_in_env(env: dict[str, str] | None = None) -> None:
    """Hide CUDA/ROCm devices from PyTorch before torch is imported."""
    target = os.environ if env is None else env
    target["CUDA_VISIBLE_DEVICES"] = ""
    target["HIP_VISIBLE_DEVICES"] = ""
    target["ROCR_VISIBLE_DEVICES"] = ""


def format_prompt(
    body: str,
    cur_file: str,
    raw_mode: bool,
    *,
    chat_mode: bool = False,
    system_prompt: str | None = None,
    history: list[tuple[str, str]] | None = None,
) -> str:
    """Format a prompt for base code completion, raw mode, or multi-turn ChatML."""
    if chat_mode:
        parts: list[str] = []
        if system_prompt:
            parts.append(f"<|im_start|>system\n{system_prompt}<|im_end|>\n")
        for user_msg, assistant_msg in history or ():
            parts.append(f"<|im_start|>user\n{user_msg}<|im_end|>\n")
            parts.append(f"<|im_start|>assistant\n{assistant_msg}<|im_end|>\n")
        parts.append(f"<|im_start|>user\n{body.strip()}<|im_end|>\n<|im_start|>assistant\n")
        return "".join(parts)
    if raw_mode:
        return body
    return f"<|file_sep|>{cur_file}\n{body}"


def join_interactive_lines(lines: list[str], *, raw_mode: bool) -> str:
    """Join interactive REPL lines, avoiding a forced trailing newline after FIM sentinels."""
    joined = "\n".join(lines)
    if raw_mode and any(joined.endswith(sfx) for sfx in _EXACT_RAW_SUFFIXES):
        return joined
    return joined + "\n"


def resolve_eos_token_ids(tokenizer: Any, model: Any | None = None) -> int | list[int] | None:
    """Collect all valid stop token IDs (tokenizer EOS, generation_config EOS, and <|im_end|>)."""
    ids: list[int] = []

    def _add(val: Any) -> None:
        if val is None:
            return
        if isinstance(val, (list, tuple)):
            for item in val:
                _add(item)
            return
        try:
            ival = int(val)
        except (TypeError, ValueError):
            return
        if ival >= 0 and ival not in ids:
            ids.append(ival)

    _add(getattr(tokenizer, "eos_token_id", None))
    gen_cfg = getattr(model, "generation_config", None) if model is not None else None
    _add(getattr(gen_cfg, "eos_token_id", None))

    unk_id = getattr(tokenizer, "unk_token_id", None)
    conv = getattr(tokenizer, "convert_tokens_to_ids", None)
    if callable(conv):
        try:
            im_end_id = conv(_IM_END_TOKEN)
            if isinstance(im_end_id, int) and im_end_id >= 0 and im_end_id != unk_id:
                _add(im_end_id)
        except Exception:
            pass
    else:
        enc = getattr(tokenizer, "encode", None)
        if callable(enc):
            try:
                toks = enc(_IM_END_TOKEN, add_special_tokens=False)
                if isinstance(toks, list) and len(toks) == 1 and toks[0] != unk_id:
                    _add(toks[0])
            except Exception:
                pass

    if not ids:
        return None
    return ids[0] if len(ids) == 1 else ids


def strip_stop_suffix(text: str) -> str:
    """Remove trailing <|im_end|> / <eos> markers when recording assistant chat turns."""
    out = text
    while True:
        trimmed = out.rstrip()
        changed = False
        for marker in (_IM_END_TOKEN, "<eos>"):
            if trimmed.endswith(marker):
                out = trimmed[: -len(marker)]
                changed = True
                break
        if not changed:
            return out.strip()


def _looks_like_checkpoint_dir(path: Path) -> bool:
    return path.is_dir() and (path / "config.json").is_file() and (path / "model.safetensors").is_file()


def discover_local_model_dir(
    *,
    cwd: Path | None = None,
    script_dir: Path | None = None,
    subfolder: str = DEFAULT_SUBFOLDER,
) -> Path | None:
    """Find an already-downloaded checkpoint near cwd or this script."""
    cur = Path.cwd() if cwd is None else cwd
    here = Path(__file__).resolve().parent if script_dir is None else script_dir
    sub = Path(subfolder) if subfolder else Path()
    candidates = [
        cur / sub,
        cur / "orrery" / sub,
        here / sub,
        here / "orrery" / sub,
        cur,
        here,
    ]
    seen: set[Path] = set()
    for cand in candidates:
        resolved = cand.resolve()
        if resolved in seen:
            continue
        seen.add(resolved)
        if _looks_like_checkpoint_dir(resolved):
            return resolved
    return None


def resolve_model_dir(
    model_arg: str | None,
    *,
    revision: str,
    subfolder: str,
    local_files_only: bool = False,
) -> Path:
    """Resolve a local checkpoint folder or download it cleanly from Hugging Face."""
    if model_arg:
        p = Path(model_arg).expanduser()
        if p.exists():
            if _looks_like_checkpoint_dir(p):
                return p.resolve()
            if subfolder and _looks_like_checkpoint_dir(p / subfolder):
                return (p / subfolder).resolve()
            raise FileNotFoundError(f"Directory exists but lacks config.json + model.safetensors: {p}")
        repo_id = model_arg
    else:
        found = discover_local_model_dir(subfolder=subfolder)
        if found is not None:
            return found
        repo_id = DEFAULT_REPO

    if local_files_only:
        raise FileNotFoundError(
            f"No local checkpoint found for {repo_id!r} (subfolder={subfolder!r}). "
            f"Pass --model <path> or remove --local-files-only."
        )

    from huggingface_hub import snapshot_download

    clean_sub = subfolder.strip("/\\")
    allow_patterns = [f"{clean_sub}/*"] if clean_sub else None
    print(
        f"Downloading {repo_id}@{revision[:12]}"
        + (f" ({clean_sub}/*)" if clean_sub else "")
        + "...",
        flush=True,
    )
    snap_root = Path(
        snapshot_download(
            repo_id=repo_id,
            revision=revision,
            allow_patterns=allow_patterns,
        )
    )
    target = snap_root / clean_sub if clean_sub else snap_root
    if not _looks_like_checkpoint_dir(target):
        raise FileNotFoundError(f"Downloaded snapshot lacks config.json + model.safetensors: {target}")
    return target.resolve()


@dataclass
class HybridPlacement:
    """Tracks hybrid GPU+CPU placement and registered PyTorch hook handles."""

    gpu_device: Any
    gpu_layers: int
    total_layers: int
    handles: list[Any]

    def remove_hooks(self) -> None:
        for h in self.handles:
            h.remove()
        self.handles.clear()


def _move_tensor_to(value: Any, device: Any) -> Any:
    if hasattr(value, "device") and hasattr(value, "to") and value.device != device:
        return value.to(device)
    return value


def _make_block_pre_hook(target_device: Any):
    def _pre_hook(_module: Any, args: tuple[Any, ...], kwargs: dict[str, Any]):
        new_args = args
        if args and _move_tensor_to(args[0], target_device) is not args[0]:
            new_args = (_move_tensor_to(args[0], target_device),) + args[1:]
        new_kwargs = kwargs
        copied = False
        for key in _HYBRID_TENSOR_KWARGS:
            if key in kwargs and kwargs[key] is not None:
                moved = _move_tensor_to(kwargs[key], target_device)
                if moved is not kwargs[key]:
                    if not copied:
                        new_kwargs = dict(kwargs)
                        copied = True
                    new_kwargs[key] = moved
        attn_ctx = kwargs.get("attn_ctx")
        if attn_ctx is not None and getattr(attn_ctx, "v_first", None) is not None:
            moved_vf = _move_tensor_to(attn_ctx.v_first, target_device)
            if moved_vf is not attn_ctx.v_first:
                attn_ctx.v_first = moved_vf
        return new_args, new_kwargs

    return _pre_hook


def _make_norm_pre_hook(target_device: Any):
    def _pre_hook(_module: Any, args: tuple[Any, ...], kwargs: dict[str, Any]):
        new_args = args
        if args:
            moved = _move_tensor_to(args[0], target_device)
            if moved is not args[0]:
                new_args = (moved,) + args[1:]
        return new_args, kwargs

    return _pre_hook


def estimate_gpu_layers(model: Any, gpu_device: Any, free_bytes: int | None) -> int:
    """Choose how many trunk layers fit on gpu_device with >= 512 MiB headroom."""
    inner = getattr(model, "model", model)
    trunk = getattr(inner, "trunk", None)
    if trunk is None or len(trunk) < 2:
        raise ValueError("Hybrid placement requires a model with at least 2 trunk layers.")
    n_layers = len(trunk)
    if gpu_device.type == "mps" or free_bytes is None:
        return max(1, n_layers // 2)
    usable = max(0, free_bytes - _HYBRID_RESERVE_BYTES)
    per_layer_bytes = max(
        1,
        sum(p.numel() * p.element_size() for p in trunk[0].parameters()),
    )
    # Leave modest room for activations / KV cache alongside weights.
    est = int(usable // max(1, int(per_layer_bytes * 1.15)))
    return max(1, min(n_layers - 1, est))


def place_hybrid(model: Any, gpu_device: Any, gpu_layers: int) -> HybridPlacement:
    """Place trunk[:gpu_layers] on gpu_device and embeddings/tail/norm/lm_head on CPU."""
    import torch

    cpu = torch.device("cpu")
    inner = getattr(model, "model", model)
    trunk = getattr(inner, "trunk", None)
    if trunk is None or len(trunk) == 0:
        raise ValueError("Model has no trunk layers for hybrid placement.")
    n_layers = len(trunk)
    if not (0 <= gpu_layers <= n_layers):
        raise ValueError(f"--gpu-layers must be in [0, {n_layers}], got {gpu_layers}")

    model.to(cpu)
    for i in range(gpu_layers):
        trunk[i].to(gpu_device)

    handles: list[Any] = []
    for i, block in enumerate(trunk):
        target = gpu_device if i < gpu_layers else cpu
        handles.append(block.register_forward_pre_hook(_make_block_pre_hook(target), with_kwargs=True))
    norm = getattr(inner, "norm", None)
    if norm is not None:
        handles.append(norm.register_forward_pre_hook(_make_norm_pre_hook(cpu), with_kwargs=True))

    return HybridPlacement(
        gpu_device=gpu_device,
        gpu_layers=gpu_layers,
        total_layers=n_layers,
        handles=handles,
    )


def _gpu_install_hint() -> str:
    return (
        "No GPU backend is available in this PyTorch installation.\n"
        "  - Use CPU mode:              python console.py --device cpu\n"
        "  - NVIDIA CUDA wheel install: pip install --upgrade torch --index-url https://download.pytorch.org/whl/cu128\n"
        "  - AMD ROCm wheel install:    see https://pytorch.org/get-started/locally/ for your ROCm version"
    )


def _probe_gpu(torch_mod: Any, gpu_index: int) -> tuple[Any | None, int | None]:
    if torch_mod.cuda.is_available():
        count = torch_mod.cuda.device_count()
        if gpu_index < 0 or gpu_index >= count:
            raise ValueError(f"--gpu-index {gpu_index} out of range (found {count} CUDA/ROCm device(s)).")
        dev = torch_mod.device(f"cuda:{gpu_index}")
        try:
            free_b, _total_b = torch_mod.cuda.mem_get_info(gpu_index)
            return dev, int(free_b)
        except Exception:
            return dev, None
    mps = getattr(torch_mod.backends, "mps", None)
    if mps is not None and mps.is_available():
        return torch_mod.device("mps"), None
    return None, None


def choose_dtype(torch_mod: Any, requested: str, mode: str, gpu_dev: Any | None) -> Any:
    if requested == "bf16":
        return torch_mod.bfloat16
    if requested == "fp16":
        return torch_mod.float16
    if requested == "fp32":
        return torch_mod.float32
    if mode == "gpu" and gpu_dev is not None and gpu_dev.type == "mps":
        return torch_mod.float16
    return torch_mod.bfloat16


def resolve_execution_mode(
    torch_mod: Any,
    requested_device: str,
    gpu_index: int,
) -> tuple[str, Any | None, int | None]:
    """Resolve user --device into ('cpu'|'gpu'|'both', gpu_device, free_vram_bytes)."""
    req = requested_device.lower()
    if req == "cpu":
        return "cpu", None, None

    gpu_dev, free_b = _probe_gpu(torch_mod, gpu_index)
    if req in ("gpu", "cuda"):
        if gpu_dev is None or (req == "cuda" and gpu_dev.type != "cuda"):
            raise RuntimeError(_gpu_install_hint())
        return "gpu", gpu_dev, free_b
    if req == "mps":
        if gpu_dev is None or gpu_dev.type != "mps":
            raise RuntimeError("MPS is not available on this system. Use --device cpu or --device auto.")
        return "gpu", gpu_dev, free_b
    if req in ("both", "hybrid"):
        if gpu_dev is None:
            print("Notice: no GPU detected; --device both is falling back to CPU.", flush=True)
            return "cpu", None, None
        return "both", gpu_dev, free_b
    if req == "auto":
        if gpu_dev is None:
            return "cpu", None, None
        if gpu_dev.type == "mps":
            return "gpu", gpu_dev, None
        if free_b is None or free_b >= _FULL_GPU_MIN_FREE_BYTES:
            return "gpu", gpu_dev, free_b
        if free_b >= _HYBRID_MIN_FREE_BYTES:
            return "both", gpu_dev, free_b
        return "cpu", None, free_b
    raise ValueError(f"Unknown --device {requested_device!r}; expected one of {_DEVICE_CHOICES}")


def load_model_and_tokenizer(
    model_dir: Path,
    *,
    dtype: Any,
    trust_remote_code: bool,
    low_cpu_mem_usage: bool = True,
) -> tuple[Any, Any]:
    if trust_remote_code:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
        model = AutoModelForCausalLM.from_pretrained(
            str(model_dir),
            trust_remote_code=True,
            dtype=dtype,
            low_cpu_mem_usage=low_cpu_mem_usage,
            local_files_only=True,
        ).eval()
        return tokenizer, model

    from transformers import PreTrainedTokenizerFast
    from orrery.modeling_orrery import OrreryForCausalLM

    tokenizer = PreTrainedTokenizerFast.from_pretrained(str(model_dir), local_files_only=True)
    model = OrreryForCausalLM.from_pretrained(
        str(model_dir),
        dtype=dtype,
        low_cpu_mem_usage=low_cpu_mem_usage,
        local_files_only=True,
    ).eval()
    return tokenizer, model


def read_multiline_block(first_line: str, read_fn) -> list[str] | None:
    """Collect a multi-line code block, preserving blank lines until '.' or '/go'."""
    lines = [first_line]
    while True:
        try:
            nxt = read_fn("... ")
        except (EOFError, KeyboardInterrupt):
            print()
            break
        marker = nxt.strip()
        if marker in (".", "/go"):
            break
        if marker == "/clear":
            return None
        lines.append(nxt)
    return lines


def run_completion(
    torch_mod: Any,
    tokenizer: Any,
    model: Any,
    prompt: str,
    *,
    max_new_tokens: int,
    temperature: float,
    repetition_penalty: float = 1.0,
    stream: bool,
    skip_special_tokens: bool = False,
) -> tuple[str, int, float]:
    from transformers import TextStreamer

    inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
    input_device = model.get_input_embeddings().weight.device
    inputs = {k: v.to(input_device) for k, v in inputs.items()}
    prompt_len = int(inputs["input_ids"].shape[1])

    gen_kwargs: dict[str, Any] = {
        "max_new_tokens": max_new_tokens,
        "eos_token_id": resolve_eos_token_ids(tokenizer, model),
        "pad_token_id": tokenizer.pad_token_id,
    }
    if repetition_penalty > 1.0:
        gen_kwargs["repetition_penalty"] = repetition_penalty
    if temperature > 0.0:
        gen_kwargs["do_sample"] = True
        gen_kwargs["temperature"] = temperature
        gen_kwargs["top_p"] = 0.95
    else:
        gen_kwargs["do_sample"] = False
    if stream:
        gen_kwargs["streamer"] = TextStreamer(tokenizer, skip_prompt=True, skip_special_tokens=skip_special_tokens)

    t0 = time.perf_counter()
    with torch_mod.inference_mode():
        out = model.generate(**inputs, **gen_kwargs)
    elapsed = time.perf_counter() - t0
    new_ids = out[0, prompt_len:].cpu()
    n_new = int(new_ids.shape[0])
    return tokenizer.decode(new_ids, skip_special_tokens=skip_special_tokens), n_new, elapsed


def print_banner(
    model_dir: Path,
    placement_desc: str,
    cur_file: str,
    max_tokens: int,
    temp: float,
    rep_penalty: float,
    raw_mode: bool,
    chat_mode: bool = False,
) -> None:
    print()
    print("=" * 74)
    print("Orrery Zero 1B (GQA) — Interactive Code & Chat Console")
    print(f"Model:     {model_dir}")
    print(f"Placement: {placement_desc}")
    print("=" * 74)
    if chat_mode:
        hdr = "CHAT (ChatML multi-turn, stops on <|im_end|> / <eos>)"
    elif raw_mode:
        hdr = "OFF (raw prompt, stops on <|im_end|> / <eos>)"
    else:
        hdr = f"<|file_sep|>{cur_file}\\n"
    print(f"Mode: {hdr} | max_tokens={max_tokens} | temp={temp} | rep={rep_penalty}")
    print("Commands: /chat | /code | /reset | /system <msg> | /file <path> | /tokens <n> | /temp <f> | /rep <f> | /raw | /help | /quit")
    print("Paste/type input (blank lines kept); submit with /go or . on its own line (/clear cancels).")
    print()


def build_parser() -> argparse.ArgumentParser:
    default_threads = min(8, os.cpu_count() or 4)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=None, help="Local checkpoint directory or HF repo id (auto-discovers locally first)")
    ap.add_argument("--revision", default=DEFAULT_REVISION, help=f"HF revision when downloading (default: {DEFAULT_REVISION[:12]})")
    ap.add_argument("--subfolder", default=DEFAULT_SUBFOLDER, help=f"HF subfolder when downloading (default: {DEFAULT_SUBFOLDER})")
    ap.add_argument("--local-files-only", action="store_true", help="Never download from Hugging Face")
    ap.add_argument("--device", choices=_DEVICE_CHOICES, default="auto", help="Execution mode: auto, cpu, gpu, cuda, mps, both, hybrid")
    ap.add_argument("--gpu-index", type=int, default=0, help="GPU index for gpu/cuda/both modes")
    ap.add_argument("--gpu-layers", default="auto", help="For --device both: number of trunk layers on GPU or 'auto'")
    ap.add_argument("--dtype", choices=("auto", "bf16", "fp16", "fp32"), default="auto", help="Model weight precision")
    ap.add_argument("--threads", type=int, default=default_threads, help=f"CPU threads (default: {default_threads})")
    ap.add_argument("--max-new-tokens", type=int, default=96, help="Maximum new tokens per completion")
    ap.add_argument("--temperature", type=float, default=0.0, help="0.0 = greedy; >0 = sampling")
    ap.add_argument("--repetition-penalty", type=float, default=1.0, help="Repetition penalty >= 1.0 (default: 1.0 = off)")
    ap.add_argument("--file", default="main.py", dest="file_header", help="Default <|file_sep|> filename header")
    ap.add_argument("--raw", action="store_true", help="Disable automatic <|file_sep|>{file}\\n prefix")
    ap.add_argument("--chat", action="store_true", help="Start in interactive ChatML mode (multi-turn, stops on <|im_end|>)")
    ap.add_argument("--system", default=DEFAULT_SYSTEM_PROMPT, help="System prompt for --chat / /chat mode")
    ap.add_argument("--prompt", default=None, help="Run a single completion and exit")
    ap.add_argument("--smoke", action="store_true", help="Run the math_utils.py def square smoke check and exit")
    ap.add_argument("--no-startup-smoke", action="store_true", help="Skip startup smoke completion in interactive mode")
    ap.add_argument("--show-special-tokens", action="store_true", help="Keep special tokens visible in --chat output (useful for leak audits)")
    ap.add_argument("--no-trust-remote-code", action="store_true", help="Use in-repo orrery.modeling_orrery instead of checkpoint .py files")
    return ap


def main(argv: list[str] | None = None) -> int:
    raw_argv = sys.argv[1:] if argv is None else list(argv)
    if parse_early_device(raw_argv) == "cpu":
        hide_gpus_in_env()

    args = build_parser().parse_args(raw_argv)
    if args.max_new_tokens < 1:
        raise SystemExit("--max-new-tokens must be >= 1")
    if args.temperature < 0.0:
        raise SystemExit("--temperature must be >= 0")
    if args.repetition_penalty < 1.0:
        raise SystemExit("--repetition-penalty must be >= 1.0")

    import torch

    torch.set_num_threads(max(1, args.threads))
    mode, gpu_dev, free_b = resolve_execution_mode(torch, args.device, args.gpu_index)
    dtype = choose_dtype(torch, args.dtype, mode, gpu_dev)

    model_dir = resolve_model_dir(
        args.model,
        revision=args.revision,
        subfolder=args.subfolder,
        local_files_only=args.local_files_only,
    )

    t0 = time.perf_counter()
    print(f"Loading {model_dir} (mode={mode}, dtype={dtype}, threads={args.threads})...", flush=True)
    tokenizer, model = load_model_and_tokenizer(
        model_dir,
        dtype=dtype,
        trust_remote_code=not args.no_trust_remote_code,
    )

    if mode == "cpu":
        model.to(torch.device("cpu"))
        placement_desc = f"CPU ({dtype}, threads={args.threads})"
    elif mode == "gpu":
        assert gpu_dev is not None
        model.to(gpu_dev)
        free_note = f", free={free_b / 1024**3:.1f} GiB" if free_b is not None else ""
        placement_desc = f"{gpu_dev} ({dtype}{free_note})"
    else:
        assert gpu_dev is not None
        if args.gpu_layers == "auto":
            n_gpu = estimate_gpu_layers(model, gpu_dev, free_b)
        else:
            n_gpu = int(args.gpu_layers)
        placement = place_hybrid(model, gpu_dev, n_gpu)
        placement_desc = (
            f"HYBRID ({placement.gpu_layers}/{placement.total_layers} layers on {gpu_dev}, "
            f"rest + embed/norm/lm_head on CPU, {dtype})"
        )

    print(f"Loaded in {time.perf_counter() - t0:.1f}s -> {placement_desc}", flush=True)

    if args.smoke:
        print("\n--- Smoke completion ---", flush=True)
        print(SMOKE_PROMPT, end="", flush=True)
        text, n_new, dt = run_completion(
            torch, tokenizer, model, SMOKE_PROMPT, max_new_tokens=32, temperature=0.0, stream=False
        )
        print(text, flush=True)
        print(f"[smoke: {n_new} tok in {dt:.2f}s = {n_new / max(dt, 1e-6):.2f} tok/s]", flush=True)
        if n_new == 0 or not text.strip():
            print("ERROR: empty smoke completion", file=sys.stderr)
            return 2
        return 0

    if args.prompt is not None:
        prompt = format_prompt(
            args.prompt,
            args.file_header,
            args.raw,
            chat_mode=args.chat,
            system_prompt=args.system,
        )
        _, n_new, dt = run_completion(
            torch,
            tokenizer,
            model,
            prompt,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            repetition_penalty=args.repetition_penalty,
            stream=True,
            skip_special_tokens=args.chat and not args.show_special_tokens,
        )
        print(f"\n[{n_new} tok in {dt:.2f}s = {n_new / max(dt, 1e-6):.2f} tok/s]", flush=True)
        return 0

    if not args.no_startup_smoke:
        print("\n--- Startup smoke completion ---", flush=True)
        print(SMOKE_PROMPT, end="", flush=True)
        _, n_new, dt = run_completion(
            torch, tokenizer, model, SMOKE_PROMPT, max_new_tokens=32, temperature=0.0, stream=True
        )
        print(f"\n[smoke: {n_new} tok in {dt:.2f}s = {n_new / max(dt, 1e-6):.2f} tok/s]", flush=True)

    cur_file = args.file_header
    max_tokens = args.max_new_tokens
    temp = args.temperature
    rep_penalty = args.repetition_penalty
    raw_mode = args.raw
    chat_mode = args.chat
    system_prompt = args.system
    chat_history: list[tuple[str, str]] = []
    print_banner(model_dir, placement_desc, cur_file, max_tokens, temp, rep_penalty, raw_mode, chat_mode=chat_mode)

    while True:
        prompt_label = "chat" if chat_mode else ("raw" if raw_mode else cur_file)
        try:
            first = input(f"[{prompt_label}]> ")
        except (EOFError, KeyboardInterrupt):
            print("\nExiting.")
            return 0

        cmd = first.strip()
        if cmd in ("/quit", "/exit"):
            return 0
        if cmd == "/chat":
            chat_mode = True
            raw_mode = False
            print(
                f"Chat mode ON (multi-turn ChatML, stops on <|im_end|>). "
                f"Submit with . or /go (/reset clears history, /code returns to {cur_file})."
            )
            continue
        if cmd == "/code":
            chat_mode = False
            raw_mode = False
            print(f"Code mode ON (header: <|file_sep|>{cur_file}\\n).")
            continue
        if cmd == "/reset":
            chat_history.clear()
            print("Chat history cleared.")
            continue
        if cmd.startswith("/system "):
            system_prompt = cmd[8:].strip()
            print(f"system_prompt = {system_prompt!r}")
            continue
        if cmd.startswith("/file "):
            val = cmd[6:].strip()
            if val:
                cur_file = val
                raw_mode = False
                chat_mode = False
                print(f"File header set to: <|file_sep|>{cur_file}\\n")
            continue
        if cmd.startswith("/tokens "):
            try:
                max_tokens = max(1, int(cmd[8:].strip()))
                print(f"max_tokens = {max_tokens}")
            except ValueError:
                print("Usage: /tokens <positive integer>")
            continue
        if cmd.startswith("/temp "):
            try:
                temp = max(0.0, float(cmd[6:].strip()))
                print(f"temp = {temp} ({'greedy' if temp == 0.0 else 'sampling'})")
            except ValueError:
                print("Usage: /temp <float >= 0>")
            continue
        if cmd.startswith("/rep "):
            try:
                val = float(cmd[5:].strip())
                if val < 1.0:
                    raise ValueError
                rep_penalty = val
                print(f"repetition_penalty = {rep_penalty} ({'off' if rep_penalty == 1.0 else 'on'})")
            except ValueError:
                print("Usage: /rep <float >= 1.0>")
            continue
        if cmd == "/raw":
            raw_mode = not raw_mode
            if raw_mode:
                chat_mode = False
            print(f"raw_mode = {raw_mode}")
            continue
        if cmd == "/help":
            print_banner(model_dir, placement_desc, cur_file, max_tokens, temp, rep_penalty, raw_mode, chat_mode=chat_mode)
            continue
        if not first:
            continue

        lines = read_multiline_block(first, input)
        if lines is None:
            print("Draft cleared.")
            continue

        body = join_interactive_lines(lines, raw_mode=raw_mode)
        prompt = format_prompt(
            body,
            cur_file,
            raw_mode,
            chat_mode=chat_mode,
            system_prompt=system_prompt,
            history=chat_history,
        )
        print("\n--- Completion ---", flush=True)
        text, n_new, dt = run_completion(
            torch,
            tokenizer,
            model,
            prompt,
            max_new_tokens=max_tokens,
            temperature=temp,
            repetition_penalty=rep_penalty,
            stream=True,
            skip_special_tokens=chat_mode,
        )
        if chat_mode:
            chat_history.append((body.strip(), strip_stop_suffix(text)))
        print(f"\n[{n_new} tok in {dt:.2f}s = {n_new / max(dt, 1e-6):.2f} tok/s]\n", flush=True)


if __name__ == "__main__":
    raise SystemExit(main())
