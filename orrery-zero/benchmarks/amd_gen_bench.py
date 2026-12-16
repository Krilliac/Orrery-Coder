"""Repeatable AMD Radeon RX 9060 XT 16 GB (gfx1200, ROCm) inference (prefill pp)
and autoregressive generation (decode tg) benchmark harness for Orrery-Coder.

Measures warm steady-state median:
  - Prefill (pp tok/s, TTFT ms) at prompt lengths L in (128, 1024, 1984)
  - Single-stream decode (B=1, L=128/1024, N=128..256 tokens): tg tok/s, TTFT, TPOT, % of 305.9 GB/s GDDR6 roof
  - Batched decode (B in 4, 8, 16): aggregate tg tok/s, per-stream tok/s, TPOT, peak VRAM
  - End-to-end model.generate() parity & speed (matching chat.py / coder_chat.py)
  - Quality & correctness gate: greedy token-ID match, max/mean logit diff, KL divergence, code PPL
  - Optional torch.profiler breakdown (HIP/CUDA + CPU time) for prefill and decode

Optionally acquires an atomic GPU directory lock (`--lock-dir` or `ORRERY_GPU_LOCK_DIR`) around GPU execution.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import gc
import json
import math
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import sys
import time
from typing import Any

import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from orrery.modeling_orrery import (  # noqa: E402
    OrreryForCausalLM,
    set_attention_backend,
)

MEASURED_GDDR6_BW_GBS = 305.9
SPEC_GDDR6_BW_GBS = 322.05


def _pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False


def _lock_is_stale(lock_dir: Path, stale_seconds: int = 1200) -> bool:
    owner_file = lock_dir / "owner.txt"
    try:
        st = lock_dir.stat()
        age = time.time() - st.st_mtime
        if age > stale_seconds:
            return True
        if owner_file.is_file():
            txt = owner_file.read_text(encoding="utf-8", errors="ignore")
            for line in txt.splitlines():
                if line.startswith("pid="):
                    pid = int(line.split("=", 1)[1].strip())
                    if not _pid_alive(pid):
                        return True
    except Exception:
        return False
    return False


@contextmanager
def gpu_bench_lock(
    lock_dir: Path,
    owner: str = "amd-gen-opt",
    poll_s: float = 5.0,
    max_wait_s: float = 1800.0,
):
    """Atomic directory lock for serialized shared-GPU benchmarking."""
    lock_dir.parent.mkdir(parents=True, exist_ok=True)
    deadline = time.monotonic() + max_wait_s
    acquired = False
    while True:
        try:
            os.mkdir(lock_dir)
            acquired = True
            break
        except FileExistsError:
            if _lock_is_stale(lock_dir):
                try:
                    shutil.rmtree(lock_dir, ignore_errors=True)
                    continue
                except OSError:
                    pass
            if time.monotonic() >= deadline:
                raise TimeoutError(f"Timed out waiting for GPU lock {lock_dir}")
            time.sleep(poll_s)
    try:
        owner_file = lock_dir / "owner.txt"
        owner_file.write_text(
            f"owner={owner}\npid={os.getpid()}\ntimestamp={datetime.now(timezone.utc).isoformat()}\n",
            encoding="utf-8",
        )
        yield
    finally:
        if acquired:
            shutil.rmtree(lock_dir, ignore_errors=True)


def query_amd_smi() -> dict[str, Any]:
    amd_smi = shutil.which("amd-smi")
    if amd_smi is None:
        cand = Path(sys.executable).parent / "amd-smi"
        if cand.is_file():
            amd_smi = str(cand)
    if amd_smi is None:
        return {"error": "amd-smi not found"}
    try:
        raw = subprocess.check_output(
            [amd_smi, "metric", "-g", "0", "-p", "-t", "-c", "-m", "--json"],
            text=True,
            timeout=5,
        )
        doc = json.loads(raw)
        g = doc["gpu_data"][0]

        def _val(obj: Any, *keys: str) -> Any:
            cur = obj
            for k in keys:
                if not isinstance(cur, dict):
                    return None
                cur = cur.get(k)
            if isinstance(cur, dict) and "value" in cur:
                return cur["value"]
            return cur

        return {
            "gpu_idx": g.get("gpu", 0),
            "board_vram_used_mib": _val(g, "mem_usage", "used_vram"),
            "board_vram_total_mib": _val(g, "mem_usage", "total_vram"),
            "sclk_mhz": _val(g, "clock", "gfx_0", "clk"),
            "mclk_mhz": _val(g, "clock", "mem_0", "clk"),
            "power_w": _val(g, "power", "socket_power"),
            "temp_edge_c": _val(g, "temperature", "edge"),
            "temp_hotspot_c": _val(g, "temperature", "hotspot"),
            "temp_mem_c": _val(g, "temperature", "mem"),
        }
    except Exception as exc:
        return {"error": str(exc)[:160]}


def query_egpu_guard_status() -> str:
    guard_bin = Path(os.environ.get("ORRERY_EGPU_GUARD_BIN", "/usr/local/sbin/node1-egpu-guard"))
    if not guard_bin.is_file():
        return "n/a"
    try:
        out = subprocess.check_output(
            ["sudo", "-n", str(guard_bin), "status"],
            text=True,
            timeout=5,
            stderr=subprocess.STDOUT,
        )
        return out.strip()
    except Exception as exc:
        return f"error: {exc}"


def cleanup_cuda(*, empty_cache: bool = True) -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        if empty_cache:
            torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


def resident_weight_bytes(model: torch.nn.Module) -> int:
    """Actual GPU bytes read per decode step for parameters + active quantized decode weight buffers.

    Excludes `embed_tokens.weight` (decode reads only 1 token row, ~4 KB/step, not the full table) while
    always counting `lm_head` (including when tied in BF16 via `remove_duplicate=False`), and excludes
    auxiliary prefill-only shadow buffers.
    """
    seen: set[int] = set()
    total = 0
    # Note: on ROCm/Triton INT4 (`OrreryInt4Linear` with `w_packed.numel() <= 1`), `w_raw_u8`/`w_scale`/`w_zero`
    # ARE the active decode weights! Only skip them when `w_packed` is populated (NVIDIA tinygemm layout).
    int4_prefill_shadow_ptrs: set[int] = set()
    for mod in model.modules():
        w_packed = getattr(mod, "w_packed", None)
        w_raw = getattr(mod, "w_raw_u8", None)
        if isinstance(w_packed, torch.Tensor) and w_packed.numel() > 1 and isinstance(w_raw, torch.Tensor) and w_raw.numel() > 0:
            for attr in ("w_raw_u8", "w_scale", "w_zero"):
                t = getattr(mod, attr, None)
                if isinstance(t, torch.Tensor) and t.numel() > 0 and t.device.type == "cuda":
                    int4_prefill_shadow_ptrs.add(t.untyped_storage().data_ptr())

    skip_suffixes = ("w_s_blk", "_amax_i32")
    for name, tensor in list(model.named_parameters(remove_duplicate=False)) + list(model.named_buffers()):
        if not isinstance(tensor, torch.Tensor) or tensor.device.type != "cuda" or tensor.numel() == 0:
            continue
        if name.endswith("embed_tokens.weight"):
            continue
        leaf = name.rsplit(".", 1)[-1]
        if leaf in skip_suffixes:
            continue
        if leaf in ("w_packed", "scale_and_zero") and tensor.numel() <= 1:
            continue
        try:
            ptr = tensor.untyped_storage().data_ptr()
        except Exception:
            continue
        if ptr in int4_prefill_shadow_ptrs:
            continue
        if ptr not in seen:
            seen.add(ptr)
            total += tensor.numel() * tensor.element_size()
    return total


def build_code_prompt_tokens(
    checkpoint_dir: Path,
    length: int,
    batch_size: int = 1,
    device: torch.device | str = "cuda",
) -> torch.Tensor:
    """Build deterministic realistic code token IDs using the checkpoint's tokenizer."""
    from transformers import PreTrainedTokenizerFast

    tok_path = checkpoint_dir / "tokenizer.json"
    if tok_path.is_file():
        tok = PreTrainedTokenizerFast.from_pretrained(checkpoint_dir, local_files_only=True)
        src = (REPO_ROOT / "orrery" / "modeling_orrery.py").read_text(encoding="utf-8")
        ids = tok.encode(src[: max(24000, length * 12)], add_special_tokens=False)
        if len(ids) < length + batch_size * 16:
            ids = ids * ((length + batch_size * 16) // max(1, len(ids)) + 2)
        rows = [ids[i * 13 : i * 13 + length] for i in range(batch_size)]
        return torch.tensor(rows, dtype=torch.long, device=device)
    gen = torch.Generator(device="cpu").manual_seed(12345)
    return torch.randint(10, 30000, (batch_size, length), generator=gen, dtype=torch.long).to(device)


def build_parity_prompts(checkpoint_dir: Path, device: torch.device) -> list[torch.Tensor]:
    """Three deterministic real code prompts for greedy token-ID & logit parity checks."""
    from transformers import PreTrainedTokenizerFast

    prompts = [
        'def binary_search(arr: list[int], target: int) -> int:\n    """Return index of target in sorted arr, or -1."""\n',
        "class LRUCache:\n    def __init__(self, capacity: int):\n        self.capacity = capacity\n",
        "# Implement a fast topological sort using Kahn's algorithm\ndef topo_sort(num_nodes: int, edges: list[tuple[int, int]]) -> list[int]:\n",
    ]
    tok_path = checkpoint_dir / "tokenizer.json"
    if tok_path.is_file():
        tok = PreTrainedTokenizerFast.from_pretrained(checkpoint_dir, local_files_only=True)
        return [torch.tensor([tok.encode(p, add_special_tokens=True)], dtype=torch.long, device=device) for p in prompts]
    gen = torch.Generator(device="cpu").manual_seed(999)
    return [torch.randint(10, 30000, (1, 32 + 16 * i), generator=gen, dtype=torch.long).to(device) for i in range(3)]


@torch.inference_mode()
def evaluate_code_ppl(
    model: OrreryForCausalLM,
    checkpoint_dir: Path,
    device: torch.device,
    seq_len: int = 1024,
    num_chunks: int = 2,
    engine: Any = None,
) -> dict[str, Any]:
    tokens = build_code_prompt_tokens(checkpoint_dir, seq_len * num_chunks + 1, batch_size=1, device=device)[0]
    total_nll = 0.0
    total_tok = 0
    for c in range(num_chunks):
        chunk = tokens[c * seq_len : (c + 1) * seq_len + 1].unsqueeze(0)
        x = chunk[:, :-1]
        y = chunk[:, 1:]
        if engine is not None:
            logits, _ = engine.prefill(x, logits_to_keep=0)
            logits = logits.float()
        else:
            out = model(input_ids=x, use_cache=False)
            logits = out.logits.float()
        nll = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1), reduction="sum")
        total_nll += float(nll.item())
        total_tok += int(y.numel())
    mean_ce = total_nll / max(1, total_tok)
    return {
        "eval_tokens": total_tok,
        "mean_ce": round(mean_ce, 6),
        "ppl": round(math.exp(min(mean_ce, 20.0)), 4),
    }


def _extract_cache(out: Any) -> Any:
    c = getattr(out, "cache", None)
    return c if c is not None else getattr(out, "past_key_values", None)


@torch.inference_mode()
def bench_prefill_eager(
    model: OrreryForCausalLM,
    input_ids: torch.Tensor,
    *,
    pass_mask: bool = False,
    logits_to_keep: int = 1,
    warmup: int = 2,
    iters: int = 5,
) -> dict[str, Any]:
    bsz, seq_len = int(input_ids.shape[0]), int(input_ids.shape[1])
    attn_mask = torch.ones_like(input_ids) if pass_mask else None
    cleanup_cuda(empty_cache=False)
    for _ in range(warmup):
        out = model(input_ids=input_ids, attention_mask=attn_mask, use_cache=True, logits_to_keep=logits_to_keep)
        del out
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

    times_ms: list[float] = []
    for _ in range(iters):
        ev0 = torch.cuda.Event(enable_timing=True)
        ev1 = torch.cuda.Event(enable_timing=True)
        ev0.record()
        out = model(input_ids=input_ids, attention_mask=attn_mask, use_cache=True, logits_to_keep=logits_to_keep)
        ev1.record()
        torch.cuda.synchronize()
        times_ms.append(float(ev0.elapsed_time(ev1)))
        del out
    med_ms = float(statistics.median(times_ms))
    tok_s = (bsz * seq_len * 1000.0) / max(med_ms, 1e-6)
    return {
        "batch_size": bsz,
        "prompt_len": seq_len,
        "prefill_ms": round(med_ms, 3),
        "pp_tok_s": round(tok_s, 1),
        "peak_alloc_mib": round(torch.cuda.max_memory_allocated() / (1024.0**2), 1),
        "peak_reserved_mib": round(torch.cuda.max_memory_reserved() / (1024.0**2), 1),
        "samples_ms": [round(t, 3) for t in times_ms],
    }


@torch.inference_mode()
def bench_decode_eager(
    model: OrreryForCausalLM,
    input_ids: torch.Tensor,
    *,
    gen_tokens: int = 128,
    pass_mask: bool = False,
    logits_to_keep: int = 1,
    warmup: int = 1,
    iters: int = 3,
    weight_bytes: int = 0,
    measured_bw_gbs: float = MEASURED_GDDR6_BW_GBS,
) -> dict[str, Any]:
    bsz, prompt_len = int(input_ids.shape[0]), int(input_ids.shape[1])
    cfg = model.config
    kv_bytes_per_tok_per_batch = (
        2
        * int(cfg.num_hidden_layers)
        * int(cfg.num_key_value_heads)
        * int(cfg.head_dim)
        * 2
    )

    def _run_once() -> tuple[float, float, torch.Tensor]:
        attn_mask = torch.ones_like(input_ids) if pass_mask else None
        ev_p0 = torch.cuda.Event(enable_timing=True)
        ev_p1 = torch.cuda.Event(enable_timing=True)
        ev_d1 = torch.cuda.Event(enable_timing=True)

        ev_p0.record()
        out = model(input_ids=input_ids, attention_mask=attn_mask, use_cache=True, logits_to_keep=logits_to_keep)
        cache = _extract_cache(out)
        next_tok = out.logits[:, -1:, :].argmax(dim=-1)
        ev_p1.record()

        generated = [next_tok]
        cur_mask = attn_mask
        for _ in range(gen_tokens - 1):
            if cur_mask is not None:
                cur_mask = torch.cat([cur_mask, cur_mask.new_ones(bsz, 1)], dim=1)
            out = model(
                input_ids=next_tok,
                attention_mask=cur_mask,
                past_key_values=cache,
                use_cache=True,
                logits_to_keep=logits_to_keep,
            )
            cache = _extract_cache(out)
            next_tok = out.logits[:, -1:, :].argmax(dim=-1)
            generated.append(next_tok)
        ev_d1.record()
        torch.cuda.synchronize()
        ttft_ms = float(ev_p0.elapsed_time(ev_p1))
        decode_ms = float(ev_p1.elapsed_time(ev_d1))
        toks = torch.cat(generated, dim=1)
        del cache, out
        return ttft_ms, decode_ms, toks

    cleanup_cuda(empty_cache=False)
    for _ in range(warmup):
        _run_once()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

    ttfts: list[float] = []
    decode_ms_list: list[float] = []
    last_toks = None
    for _ in range(iters):
        t_p, t_d, toks = _run_once()
        ttfts.append(t_p)
        decode_ms_list.append(t_d)
        last_toks = toks

    decode_steps = max(1, gen_tokens - 1)
    med_ttft = float(statistics.median(ttfts))
    med_dec_ms = float(statistics.median(decode_ms_list))
    tpot_ms = med_dec_ms / decode_steps
    per_stream_tg = (decode_steps * 1000.0) / max(med_dec_ms, 1e-6)
    agg_tg = bsz * per_stream_tg

    avg_kv_len = prompt_len + decode_steps / 2.0
    kv_read_bytes = bsz * avg_kv_len * kv_bytes_per_tok_per_batch
    bytes_per_step = weight_bytes + kv_read_bytes
    achieved_bw_gbs = (bytes_per_step / 1e9) / (tpot_ms / 1000.0) if tpot_ms > 0 else 0.0

    smi = query_amd_smi()
    return {
        "batch_size": bsz,
        "prompt_len": prompt_len,
        "gen_tokens": gen_tokens,
        "ttft_ms": round(med_ttft, 3),
        "decode_total_ms": round(med_dec_ms, 3),
        "tpot_ms": round(tpot_ms, 4),
        "tg_tok_s_per_stream": round(per_stream_tg, 2),
        "tg_tok_s_agg": round(agg_tg, 2),
        "achieved_bw_gbs": round(achieved_bw_gbs, 1),
        "pct_spec_322_bw": round(100.0 * achieved_bw_gbs / SPEC_GDDR6_BW_GBS, 2),
        "pct_measured_305_9_roof": round(100.0 * achieved_bw_gbs / max(measured_bw_gbs, 1.0), 2),
        "peak_alloc_mib": round(torch.cuda.max_memory_allocated() / (1024.0**2), 1),
        "peak_reserved_mib": round(torch.cuda.max_memory_reserved() / (1024.0**2), 1),
        "smi": smi,
        "sample_first_8_ids": last_toks[0, :8].tolist() if last_toks is not None else [],
    }


@torch.inference_mode()
def bench_prefill_fast(
    engine: Any,
    input_ids: torch.Tensor,
    *,
    pass_mask: bool = False,
    logits_to_keep: int = 1,
    warmup: int = 2,
    iters: int = 5,
) -> dict[str, Any]:
    bsz, seq_len = int(input_ids.shape[0]), int(input_ids.shape[1])
    attn_mask = torch.ones_like(input_ids) if pass_mask else None
    cleanup_cuda(empty_cache=False)
    for _ in range(warmup):
        out, _ = engine.prefill(input_ids, attention_mask=attn_mask, logits_to_keep=logits_to_keep)
        del out
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

    times_ms: list[float] = []
    for _ in range(iters):
        ev0 = torch.cuda.Event(enable_timing=True)
        ev1 = torch.cuda.Event(enable_timing=True)
        ev0.record()
        out, _ = engine.prefill(input_ids, attention_mask=attn_mask, logits_to_keep=logits_to_keep)
        ev1.record()
        torch.cuda.synchronize()
        times_ms.append(float(ev0.elapsed_time(ev1)))
        del out
    med_ms = float(statistics.median(times_ms))
    tok_s = (bsz * seq_len * 1000.0) / max(med_ms, 1e-6)
    return {
        "batch_size": bsz,
        "prompt_len": seq_len,
        "prefill_ms": round(med_ms, 3),
        "pp_tok_s": round(tok_s, 1),
        "peak_alloc_mib": round(torch.cuda.max_memory_allocated() / (1024.0**2), 1),
        "peak_reserved_mib": round(torch.cuda.max_memory_reserved() / (1024.0**2), 1),
        "samples_ms": [round(t, 3) for t in times_ms],
    }


@torch.inference_mode()
def bench_decode_fast(
    engine: Any,
    input_ids: torch.Tensor,
    *,
    gen_tokens: int = 128,
    pass_mask: bool = False,
    warmup: int = 2,
    iters: int = 5,
    weight_bytes: int = 0,
    measured_bw_gbs: float = MEASURED_GDDR6_BW_GBS,
) -> dict[str, Any]:
    bsz, prompt_len = int(input_ids.shape[0]), int(input_ids.shape[1])
    attn_mask = torch.ones_like(input_ids) if pass_mask else None
    cfg = engine.cfg
    kv_bytes_per_tok_per_batch = (
        2
        * int(cfg.num_hidden_layers)
        * int(cfg.num_key_value_heads)
        * int(cfg.head_dim)
        * 2
    )
    cleanup_cuda(empty_cache=False)
    for _ in range(warmup):
        _, _, _ = engine.generate_tokens(input_ids, attention_mask=attn_mask, max_new_tokens=gen_tokens)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

    ttfts: list[float] = []
    decode_ms_list: list[float] = []
    last_full = None
    for _ in range(iters):
        full_ids, ttft_ms, dec_ms = engine.generate_tokens(
            input_ids, attention_mask=attn_mask, max_new_tokens=gen_tokens
        )
        ttfts.append(ttft_ms)
        decode_ms_list.append(dec_ms)
        last_full = full_ids

    decode_steps = max(1, gen_tokens - 1)
    med_ttft = float(statistics.median(ttfts))
    med_dec_ms = float(statistics.median(decode_ms_list))
    tpot_ms = med_dec_ms / decode_steps
    per_stream_tg = (decode_steps * 1000.0) / max(med_dec_ms, 1e-6)
    agg_tg = bsz * per_stream_tg

    avg_kv_len = prompt_len + decode_steps / 2.0
    kv_read_bytes = bsz * avg_kv_len * kv_bytes_per_tok_per_batch
    bytes_per_step = weight_bytes + kv_read_bytes
    achieved_bw_gbs = (bytes_per_step / 1e9) / (tpot_ms / 1000.0) if tpot_ms > 0 else 0.0

    smi = query_amd_smi()
    return {
        "batch_size": bsz,
        "prompt_len": prompt_len,
        "gen_tokens": gen_tokens,
        "ttft_ms": round(med_ttft, 3),
        "decode_total_ms": round(med_dec_ms, 3),
        "tpot_ms": round(tpot_ms, 4),
        "tg_tok_s_per_stream": round(per_stream_tg, 2),
        "tg_tok_s_agg": round(agg_tg, 2),
        "achieved_bw_gbs": round(achieved_bw_gbs, 1),
        "pct_spec_322_bw": round(100.0 * achieved_bw_gbs / SPEC_GDDR6_BW_GBS, 2),
        "pct_measured_305_9_roof": round(100.0 * achieved_bw_gbs / max(measured_bw_gbs, 1.0), 2),
        "peak_alloc_mib": round(torch.cuda.max_memory_allocated() / (1024.0**2), 1),
        "peak_reserved_mib": round(torch.cuda.max_memory_reserved() / (1024.0**2), 1),
        "smi": smi,
        "sample_first_8_ids": last_full[0, prompt_len : prompt_len + 8].tolist() if last_full is not None else [],
    }


@torch.inference_mode()
def bench_hf_generate(
    model: OrreryForCausalLM,
    input_ids: torch.Tensor,
    *,
    gen_tokens: int = 128,
    pass_mask: bool = True,
    logits_to_keep: int | None = None,
    warmup: int = 1,
    iters: int = 3,
) -> dict[str, Any]:
    bsz, prompt_len = int(input_ids.shape[0]), int(input_ids.shape[1])
    attn_mask = torch.ones_like(input_ids) if pass_mask else None
    gen_kwargs: dict[str, Any] = dict(
        max_new_tokens=gen_tokens,
        min_new_tokens=gen_tokens,
        do_sample=False,
        use_cache=True,
        eos_token_id=None,
        pad_token_id=int(getattr(model.config, "pad_token_id", 0) or 0),
    )
    if logits_to_keep is not None:
        gen_kwargs["logits_to_keep"] = logits_to_keep

    def _call():
        if attn_mask is not None:
            return model.generate(input_ids=input_ids, attention_mask=attn_mask, **gen_kwargs)
        return model.generate(input_ids=input_ids, **gen_kwargs)

    cleanup_cuda(empty_cache=False)
    for _ in range(warmup):
        _ = _call()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

    wall_ms: list[float] = []
    out_ids = None
    for _ in range(iters):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        out_ids = _call()
        torch.cuda.synchronize()
        wall_ms.append((time.perf_counter() - t0) * 1000.0)

    med_ms = float(statistics.median(wall_ms))
    new_toks = int(out_ids.shape[1] - prompt_len) if out_ids is not None else gen_tokens
    return {
        "batch_size": bsz,
        "prompt_len": prompt_len,
        "gen_tokens": new_toks,
        "e2e_wall_ms": round(med_ms, 3),
        "e2e_tok_s_agg": round((bsz * new_toks * 1000.0) / max(med_ms, 1e-6), 2),
        "peak_alloc_mib": round(torch.cuda.max_memory_allocated() / (1024.0**2), 1),
        "sample_first_8_ids": out_ids[0, prompt_len : prompt_len + 8].tolist() if out_ids is not None else [],
    }


@torch.inference_mode()
def collect_parity_signature(
    model: OrreryForCausalLM,
    checkpoint_dir: Path,
    device: torch.device,
    *,
    gen_tokens: int = 64,
    logits_out_pt: Path | None = None,
) -> dict[str, Any]:
    prompts = build_parity_prompts(checkpoint_dir, device)
    results = []
    first_logits = []
    for idx, ids in enumerate(prompts):
        out = model(input_ids=ids, use_cache=True, logits_to_keep=1)
        cache = _extract_cache(out)
        l0 = out.logits[:, -1, :].float().cpu()
        first_logits.append(l0)
        tok = out.logits[:, -1:, :].argmax(dim=-1)
        gen = [int(tok.item())]
        for _ in range(gen_tokens - 1):
            out = model(input_ids=tok, past_key_values=cache, use_cache=True, logits_to_keep=1)
            cache = _extract_cache(out)
            tok = out.logits[:, -1:, :].argmax(dim=-1)
            gen.append(int(tok.item()))
        results.append({
            "prompt_idx": idx,
            "prompt_len": int(ids.shape[1]),
            "greedy_ids": gen,
        })
    if logits_out_pt is not None:
        logits_out_pt.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"first_logits": first_logits}, logits_out_pt)
    return {"prompts": results, "logits_pt": str(logits_out_pt) if logits_out_pt else None}


@torch.inference_mode()
def collect_parity_signature_fast(
    engine: Any,
    checkpoint_dir: Path,
    device: torch.device,
    *,
    gen_tokens: int = 64,
    logits_out_pt: Path | None = None,
) -> dict[str, Any]:
    prompts = build_parity_prompts(checkpoint_dir, device)
    results = []
    first_logits = []
    for idx, ids in enumerate(prompts):
        l_pref, _ = engine.prefill(ids, logits_to_keep=1)
        first_logits.append(l_pref[:, -1, :].float().cpu())
        full_ids, _, _ = engine.generate_tokens(ids, max_new_tokens=gen_tokens)
        gen = full_ids[0, ids.shape[1] :].tolist()
        results.append({
            "prompt_idx": idx,
            "prompt_len": int(ids.shape[1]),
            "greedy_ids": gen,
        })
    if logits_out_pt is not None:
        logits_out_pt.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"first_logits": first_logits}, logits_out_pt)
    return {"prompts": results, "logits_pt": str(logits_out_pt) if logits_out_pt else None}


def compare_parity(
    cand_sig: dict[str, Any],
    ref_sig: dict[str, Any],
    cand_logits_pt: Path | None,
    ref_logits_pt: Path | None,
) -> dict[str, Any]:
    per_prompt = []
    total_match = 0
    total_toks = 0
    for cp, rp in zip(cand_sig["prompts"], ref_sig["prompts"], strict=True):
        cids, rids = cp["greedy_ids"], rp["greedy_ids"]
        matches = sum(1 for a, b in zip(cids, rids) if a == b)
        first_diff = next((i for i, (a, b) in enumerate(zip(cids, rids)) if a != b), None)
        total_match += matches
        total_toks += len(rids)
        per_prompt.append({
            "prompt_idx": cp["prompt_idx"],
            "exact_match": cids == rids,
            "matches": matches,
            "total": len(rids),
            "first_diff_pos": first_diff,
        })
    out: dict[str, Any] = {
        "greedy_exact_all": total_match == total_toks,
        "greedy_match_count": total_match,
        "greedy_total": total_toks,
        "greedy_agreement_pct": round(100.0 * total_match / max(1, total_toks), 2),
        "per_prompt": per_prompt,
    }
    if cand_logits_pt and ref_logits_pt and cand_logits_pt.is_file() and ref_logits_pt.is_file():
        cl = torch.load(cand_logits_pt, map_location="cpu", weights_only=True)["first_logits"]
        rl = torch.load(ref_logits_pt, map_location="cpu", weights_only=True)["first_logits"]
        max_diffs = []
        mean_diffs = []
        kls = []
        for a, b in zip(cl, rl, strict=True):
            diff = (a - b).abs()
            max_diffs.append(float(diff.max().item()))
            mean_diffs.append(float(diff.mean().item()))
            p = F.softmax(b, dim=-1)
            log_p = F.log_softmax(b, dim=-1)
            log_q = F.log_softmax(a, dim=-1)
            kl = float((p * (log_p - log_q)).sum(dim=-1).mean().item())
            kls.append(kl)
        out["max_logit_diff"] = round(max(max_diffs), 6)
        out["mean_logit_diff"] = round(statistics.mean(mean_diffs), 6)
        out["mean_kl_div"] = round(statistics.mean(kls), 6)
    return out


@torch.inference_mode()
def run_profile_breakdown(
    model: OrreryForCausalLM,
    checkpoint_dir: Path,
    device: torch.device,
    out_txt: Path,
    *,
    pass_mask: bool = False,
) -> dict[str, Any]:
    from torch.profiler import ProfilerActivity, profile

    ids_prefill = build_code_prompt_tokens(checkpoint_dir, 1024, batch_size=1, device=device)
    ids_dec = build_code_prompt_tokens(checkpoint_dir, 128, batch_size=1, device=device)
    mask_prefill = torch.ones_like(ids_prefill) if pass_mask else None
    mask_dec = torch.ones_like(ids_dec) if pass_mask else None

    _ = model(input_ids=ids_prefill, attention_mask=mask_prefill, use_cache=True, logits_to_keep=1)
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], record_shapes=True) as prof_pp:
        _ = model(input_ids=ids_prefill, attention_mask=mask_prefill, use_cache=True, logits_to_keep=1)
        torch.cuda.synchronize()

    out = model(input_ids=ids_dec, attention_mask=mask_dec, use_cache=True, logits_to_keep=1)
    cache = _extract_cache(out)
    tok = out.logits[:, -1:, :].argmax(dim=-1)
    cm = mask_dec
    for _ in range(4):
        if cm is not None:
            cm = torch.cat([cm, cm.new_ones(1, 1)], dim=1)
        out = model(input_ids=tok, attention_mask=cm, past_key_values=cache, use_cache=True, logits_to_keep=1)
        cache = _extract_cache(out)
        tok = out.logits[:, -1:, :].argmax(dim=-1)
    torch.cuda.synchronize()

    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], record_shapes=True) as prof_tg:
        for _ in range(16):
            if cm is not None:
                cm = torch.cat([cm, cm.new_ones(1, 1)], dim=1)
            out = model(input_ids=tok, attention_mask=cm, past_key_values=cache, use_cache=True, logits_to_keep=1)
            cache = _extract_cache(out)
            tok = out.logits[:, -1:, :].argmax(dim=-1)
        torch.cuda.synchronize()

    pp_cuda = prof_pp.key_averages().table(sort_by="self_cuda_time_total", row_limit=25)
    tg_cuda = prof_tg.key_averages().table(sort_by="self_cuda_time_total", row_limit=30)
    tg_cpu = prof_tg.key_averages().table(sort_by="self_cpu_time_total", row_limit=30)
    out_txt.parent.mkdir(parents=True, exist_ok=True)
    out_txt.write_text(
        f"=== PREFILL (B=1, L=1024, pass_mask={pass_mask}) GPU TOP 25 ===\n{pp_cuda}\n\n"
        f"=== DECODE (B=1, L=128, 16 steps, pass_mask={pass_mask}) GPU TOP 30 ===\n{tg_cuda}\n\n"
        f"=== DECODE (B=1, L=128, 16 steps, pass_mask={pass_mask}) CPU TOP 30 ===\n{tg_cpu}\n",
        encoding="utf-8",
    )
    return {"profile_txt": str(out_txt)}


@torch.inference_mode()
def run_profile_breakdown_fast(
    engine: Any,
    checkpoint_dir: Path,
    device: torch.device,
    out_txt: Path,
) -> dict[str, Any]:
    from torch.profiler import ProfilerActivity, profile

    ids_prefill = build_code_prompt_tokens(checkpoint_dir, 1024, batch_size=1, device=device)
    ids_dec = build_code_prompt_tokens(checkpoint_dir, 128, batch_size=1, device=device)
    _ = engine.prefill(ids_prefill, logits_to_keep=1)
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], record_shapes=True) as prof_pp:
        _ = engine.prefill(ids_prefill, logits_to_keep=1)
        torch.cuda.synchronize()

    prev_cg = engine.use_cuda_graph
    engine.use_cuda_graph = False
    engine._graphs.clear()
    logits, cache = engine.prefill(ids_dec, logits_to_keep=1)
    tok = logits[:, -1:, :].argmax(dim=-1)
    for _ in range(4):
        tok, _ = engine.decode_step(tok, cache)
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], record_shapes=True) as prof_tg:
        for _ in range(16):
            tok, _ = engine.decode_step(tok, cache)
        torch.cuda.synchronize()
    engine.use_cuda_graph = prev_cg
    engine._graphs.clear()

    pp_cuda = prof_pp.key_averages().table(sort_by="self_cuda_time_total", row_limit=25)
    tg_cuda = prof_tg.key_averages().table(sort_by="self_cuda_time_total", row_limit=30)
    out_txt.parent.mkdir(parents=True, exist_ok=True)
    out_txt.write_text(
        f"=== FAST ENGINE PREFILL (B=1, L=1024) GPU TOP 25 ===\n{pp_cuda}\n\n"
        f"=== FAST ENGINE DECODE KERNELS (B=1, L=128, 16 steps) GPU TOP 30 ===\n{tg_cuda}\n",
        encoding="utf-8",
    )
    return {"profile_txt": str(out_txt)}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    env_ckpt = os.environ.get("ORRERY_CHECKPOINT_DIR")
    p.add_argument(
        "--checkpoint",
        type=Path,
        default=Path(env_ckpt) if env_ckpt else None,
        help="Path to Orrery release checkpoint dir (or set ORRERY_CHECKPOINT_DIR)",
    )
    p.add_argument("--mode", default="baseline")
    p.add_argument("--engine", choices=("eager", "fast"), default="eager")
    p.add_argument("--no-cuda-graph", action="store_true")
    p.add_argument("--no-triton-bf16-gemv", action="store_true")
    p.add_argument("--num-splits", type=int, default=None)
    p.add_argument("--dtype", choices=("bf16", "fp16", "fp32", "fp8_tw", "mxfp8", "int4", "nvfp4", "nvfp4_w4a4"), default="bf16")
    p.add_argument("--quantize-lm-head", action="store_true")
    p.add_argument("--attn-backend", choices=("auto", "cudnn", "efficient", "math"), default="auto")
    p.add_argument("--fuse-projections", action="store_true")
    p.add_argument("--pass-mask", action="store_true")
    p.add_argument("--tunableop-csv", type=Path, default=None, help="Explicit TunableOp CSV loaded via load_rocm_tunableop_csv()")
    p.add_argument("--gen-tokens", type=int, default=128)
    p.add_argument("--prefill-lens", type=int, nargs="+", default=[128, 1024, 1984])
    p.add_argument("--decode-batches", type=int, nargs="+", default=[1, 4, 8, 16])
    p.add_argument("--warmup", type=int, default=2)
    p.add_argument("--iters", type=int, default=5)
    p.add_argument("--decode-iters", type=int, default=3)
    p.add_argument("--measured-bw-gbs", type=float, default=MEASURED_GDDR6_BW_GBS)
    p.add_argument("--out-json", type=Path, required=True)
    p.add_argument("--profile-txt", type=Path, default=None)
    p.add_argument("--save-ref-logits", type=Path, default=None)
    p.add_argument("--compare-ref-json", type=Path, default=None)
    p.add_argument("--compare-ref-logits", type=Path, default=None)
    p.add_argument("--eval-ppl", action="store_true")
    env_lock = os.environ.get("ORRERY_GPU_LOCK_DIR")
    p.add_argument(
        "--lock-dir",
        type=Path,
        default=Path(env_lock) if env_lock else None,
        help="Optional atomic GPU lock directory (or set ORRERY_GPU_LOCK_DIR)",
    )
    p.add_argument("--no-lock", action="store_true")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.checkpoint is None:
        raise ValueError("Pass --checkpoint <release_dir> or set ORRERY_CHECKPOINT_DIR")
    args.checkpoint = args.checkpoint.expanduser().resolve()
    if not torch.cuda.is_available():
        raise RuntimeError("ROCm/CUDA GPU required")
    device = torch.device("cuda:0")
    props = torch.cuda.get_device_properties(0)
    arch = getattr(props, "gcnArchName", "")
    if torch.version.hip is not None and "gfx1200" not in str(arch):
        raise RuntimeError(f"Expected RX 9060 XT gfx1200 on cuda:0, got {props.name} ({arch}). Pin HIP_VISIBLE_DEVICES=0!")

    def _execute() -> dict[str, Any]:
        tunable_loaded = 0
        if args.tunableop_csv is not None and hasattr(torch.cuda, "tunable"):
            from orrery.low_precision import load_rocm_tunableop_csv

            csv_path = args.tunableop_csv.expanduser().resolve()
            if not csv_path.is_file():
                raise FileNotFoundError(f"TunableOp CSV not found: {csv_path}")
            tunable_loaded = load_rocm_tunableop_csv(csv_path)
            if tunable_loaded <= 0:
                raise RuntimeError(f"TunableOp load_rocm_tunableop_csv({csv_path}) loaded 0 results!")
            print(f"[tunableop] loaded {tunable_loaded} tuned ops from {csv_path}", flush=True)

        torch.manual_seed(42)
        load_dtype = (
            torch.bfloat16
            if args.dtype in ("bf16", "fp8_tw", "mxfp8", "int4", "nvfp4", "nvfp4_w4a4")
            else (torch.float16 if args.dtype == "fp16" else torch.float32)
        )
        t_load0 = time.perf_counter()
        model = OrreryForCausalLM.from_pretrained(args.checkpoint, local_files_only=True, dtype=load_dtype)
        model.to(device)
        model.tie_weights()
        model.eval()
        set_attention_backend(model, args.attn_backend)
        if args.fuse_projections or args.engine == "fast":
            model.fuse_projections()
        quant_info = None
        if args.dtype in ("fp8_tw", "mxfp8", "int4", "nvfp4", "nvfp4_w4a4"):
            from orrery.low_precision import quantize_model_for_inference

            quant_info = quantize_model_for_inference(
                model, args.dtype, quantize_lm_head=args.quantize_lm_head
            )
        torch.cuda.synchronize()
        load_s = time.perf_counter() - t_load0

        engine = None
        if args.engine == "fast":
            from orrery.low_precision import OrreryFastInferenceEngine

            engine = OrreryFastInferenceEngine(
                model,
                max_seq_len=max(2304, max(args.prefill_lens) + args.gen_tokens + 64),
                use_cuda_graph=(not args.no_cuda_graph),
                num_splits=args.num_splits,
            )
            if args.no_triton_bf16_gemv:
                engine.use_triton_bf16_gemv = False

        w_bytes = resident_weight_bytes(model)
        param_summary = model.parameter_summary()

        report: dict[str, Any] = {
            "schema": "orrery-amd-gen-bench-v1",
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "mode": args.mode,
            "engine": args.engine,
            "cuda_graph": bool(args.engine == "fast" and not args.no_cuda_graph),
            "use_triton_bf16_gemv": bool(engine.use_triton_bf16_gemv) if engine is not None else False,
            "tunableop_loaded": tunable_loaded,
            "checkpoint": str(args.checkpoint),
            "dtype": args.dtype,
            "quant_info": quant_info,
            "quantize_lm_head": bool(args.quantize_lm_head),
            "attn_backend": args.attn_backend,
            "fuse_projections": bool(args.fuse_projections or args.engine == "fast"),
            "pass_mask": bool(args.pass_mask),
            "torch_version": torch.__version__,
            "hip_version": torch.version.hip,
            "device_name": props.name,
            "gcn_arch": str(arch),
            "measured_bw_roof_gbs": float(args.measured_bw_gbs),
            "load_seconds": round(load_s, 3),
            "total_params": int(param_summary["total_params"]),
            "resident_weight_bytes": int(w_bytes),
            "resident_weight_gb": round(w_bytes / 1e9, 4),
            "egpu_guard_pre": query_egpu_guard_status(),
            "smi_pre": query_amd_smi(),
            "prefill": {},
            "decode": {},
            "hf_generate": {},
        }

        for L in args.prefill_lens:
            ids = build_code_prompt_tokens(args.checkpoint, L, batch_size=1, device=device)
            if engine is not None:
                res = bench_prefill_fast(
                    engine, ids, pass_mask=args.pass_mask, logits_to_keep=1, warmup=args.warmup, iters=args.iters
                )
            else:
                res = bench_prefill_eager(
                    model, ids, pass_mask=args.pass_mask, logits_to_keep=1, warmup=args.warmup, iters=args.iters
                )
            report["prefill"][f"B1_L{L}"] = res
            print(f"[pp] B1_L{L}: {res['pp_tok_s']} tok/s ({res['prefill_ms']} ms) peak={res['peak_alloc_mib']} MiB", flush=True)

        for B in args.decode_batches:
            prompt_lens = [128, 1024] if B == 1 else [128]
            for L in prompt_lens:
                ids = build_code_prompt_tokens(args.checkpoint, L, batch_size=B, device=device)
                if engine is not None:
                    res = bench_decode_fast(
                        engine,
                        ids,
                        gen_tokens=args.gen_tokens,
                        pass_mask=args.pass_mask,
                        warmup=2,
                        iters=max(args.decode_iters, 5),
                        weight_bytes=w_bytes,
                        measured_bw_gbs=args.measured_bw_gbs,
                    )
                else:
                    res = bench_decode_eager(
                        model,
                        ids,
                        gen_tokens=args.gen_tokens,
                        pass_mask=args.pass_mask,
                        logits_to_keep=1,
                        warmup=1,
                        iters=args.decode_iters,
                        weight_bytes=w_bytes,
                        measured_bw_gbs=args.measured_bw_gbs,
                    )
                key = f"B{B}_L{L}_N{args.gen_tokens}"
                report["decode"][key] = res
                print(
                    f"[tg] {key}: agg={res['tg_tok_s_agg']} tok/s (1x={res['tg_tok_s_per_stream']}) "
                    f"TTFT={res['ttft_ms']}ms TPOT={res['tpot_ms']}ms BW={res['achieved_bw_gbs']} GB/s "
                    f"({res['pct_measured_305_9_roof']}% roof) peak={res['peak_alloc_mib']} MiB "
                    f"pwr={res['smi'].get('power_w')}W",
                    flush=True,
                )

        if engine is not None:
            model._fast_inference_engine = engine
        ids_e2e = build_code_prompt_tokens(args.checkpoint, 128, batch_size=1, device=device)
        e2e_default = bench_hf_generate(
            model,
            ids_e2e,
            gen_tokens=args.gen_tokens,
            pass_mask=True,
            logits_to_keep=None,
            warmup=1,
            iters=max(args.decode_iters, 5) if engine is not None else args.decode_iters,
        )
        report["hf_generate"][f"B1_L128_N{args.gen_tokens}_mask_default"] = e2e_default
        print(
            f"[hf_generate] B1_L128_N{args.gen_tokens} (mask=True, default): "
            f"{e2e_default['e2e_tok_s_agg']} tok/s ({e2e_default['e2e_wall_ms']} ms)",
            flush=True,
        )

        logits_pt = args.save_ref_logits or args.out_json.with_suffix(".logits.pt")
        if engine is not None:
            sig = collect_parity_signature_fast(engine, args.checkpoint, device, gen_tokens=64, logits_out_pt=logits_pt)
        else:
            sig = collect_parity_signature(model, args.checkpoint, device, gen_tokens=64, logits_out_pt=logits_pt)
        report["parity_signature"] = sig
        if args.compare_ref_json and args.compare_ref_json.is_file():
            ref_doc = json.loads(args.compare_ref_json.read_text(encoding="utf-8"))
            ref_lpt = args.compare_ref_logits or (
                Path(ref_doc["parity_signature"]["logits_pt"])
                if ref_doc.get("parity_signature", {}).get("logits_pt")
                else None
            )
            report["parity_vs_ref"] = compare_parity(sig, ref_doc["parity_signature"], logits_pt, ref_lpt)
            print(f"[parity] vs ref: {json.dumps(report['parity_vs_ref'])}", flush=True)

        if args.eval_ppl:
            report["code_ppl"] = evaluate_code_ppl(model, args.checkpoint, device, engine=engine)
            print(f"[ppl] {report['code_ppl']}", flush=True)

        if args.profile_txt is not None:
            if engine is not None:
                report["profile"] = run_profile_breakdown_fast(engine, args.checkpoint, device, args.profile_txt)
            else:
                report["profile"] = run_profile_breakdown(model, args.checkpoint, device, args.profile_txt, pass_mask=args.pass_mask)
            print(f"[profile] saved to {args.profile_txt}", flush=True)

        report["egpu_guard_post"] = query_egpu_guard_status()
        del engine, model
        cleanup_cuda()
        return report

    if args.no_lock or args.lock_dir is None:
        report = _execute()
    else:
        with gpu_bench_lock(args.lock_dir):
            report = _execute()

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[done] wrote {args.out_json}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
