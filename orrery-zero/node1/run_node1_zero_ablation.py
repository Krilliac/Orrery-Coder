"""Orchestrate Node1 RX 9060 XT Orrery-Zero Phase 1 HIP verification & matched hybrid ablation:
  1. Verify RX 9060 XT health & idle state via SSH.
  2. Upload full `orrery/` package + `orrery/tests/test_fused_deltanet.py` to Node1 workspace
     `<node1-workspace>\\orrery-zero-node`.
  3. Run `pytest -q orrery/tests/test_fused_deltanet.py` on Node1 RX 9060 XT (`HIP_VISIBLE_DEVICES=1`).
  4. Run matched-scale 50-step ablation (`seed=120203`, `lr=3e-4`, `job_c_data.json`):
       - `arm5_v3_gqa`    : 5-pillar Orrery-v3 on 16-layer GQA trunk + `mtp_steps=2`
       - `arm6_v3_hybrid` : Native 3:1 GatedDeltaNet (12) + Sparse GQA (4) 16k trunk + 5 v3 pillars
         + `mtp_steps=2` using native `gfx1200` fused HIP kernels (`fused_deltanet_hip.py`)
     plus 16k-context KV-cache & prefill scaling benchmark (`2048, 4096, 8192, 16384`).
  5. Compare against Round 13 (`orrery-round13/node1/ABLATION-V3-RESULT.json`), save
     `orrery-zero/node1/ABLATION-ZERO-HYBRID-RESULT.json`, and verify RX 9060 XT healthy & idle.
"""
from __future__ import annotations

import argparse
import base64
from datetime import datetime, timezone
import inspect
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time
import zipfile

HERE = Path(__file__).resolve().parent
OZERO = HERE.parent
REPO = OZERO.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from orrery.artifact_paths import resolve_work_root  # noqa: E402

WORK = resolve_work_root(REPO, outside=REPO.parent.parent)

REMOTE_BASE = os.environ.get("ORRERY_NODE1_WORKSPACE") or r"C:\orrery-node1"
REMOTE_ROOT = REMOTE_BASE + r"\orrery-zero-node"
REMOTE_R13 = REMOTE_BASE + r"\orrery-round13-node"
REMOTE_R12 = REMOTE_BASE + r"\orrery-round12-node"
REMOTE_PY = os.environ.get("ORRERY_NODE1_PYTHON") or r"C:\orrery-node1\venv\Scripts\python.exe"
OPTIONS = ["-o", "BatchMode=yes", "-o", "IdentitiesOnly=yes", "-o", "StrictHostKeyChecking=yes"]
SSH_OPTS = [*OPTIONS, "-o", "ConnectTimeout=15", "-o", "ServerAliveInterval=20"]


def run_remote_ps(script: str, timeout: int = 2400) -> str:
    bootstrap = "& ([ScriptBlock]::Create([Console]::In.ReadToEnd()))"
    encoded = base64.b64encode(bootstrap.encode("utf-16-le")).decode()
    cmd = ["ssh", "-T", *SSH_OPTS, "node1", f"powershell -NoProfile -NonInteractive -EncodedCommand {encoded}"]
    payload = "$ErrorActionPreference='Stop';$ProgressPreference='SilentlyContinue'\n" + script
    proc = subprocess.run(cmd, input=payload, text=True, encoding="utf-8", capture_output=True, timeout=timeout)
    if proc.returncode != 0:
        raise RuntimeError(f"SSH failed ({proc.returncode}): {(proc.stderr + proc.stdout)[-3000:]}")
    return proc.stdout


def scp_to_node(files: list[Path], remote_dir: str, timeout: int = 600) -> None:
    if not files:
        return
    target = "node1:" + remote_dir.replace("\\", "/") + "/"
    cmd = ["scp", "-q", *OPTIONS, *[str(f) for f in files], target]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    if proc.returncode != 0:
        raise RuntimeError(f"SCP upload failed ({proc.returncode}): {proc.stderr[-2000:]}")


def scp_from_node(remote_path: str, local_path: Path, timeout: int = 300) -> None:
    local_path.parent.mkdir(parents=True, exist_ok=True)
    src = "node1:" + remote_path.replace("\\", "/")
    cmd = ["scp", "-q", *OPTIONS, src, str(local_path)]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    if proc.returncode != 0:
        raise RuntimeError(f"SCP download failed ({proc.returncode}): {proc.stderr[-2000:]}")


def check_node1_health(min_free_vram_gb: float = 12.0) -> dict:
    script = rf"""
$cards = @(Get-CimInstance Win32_VideoController | Select-Object Name, ConfigManagerErrorCode)
$rx = @($cards | Where-Object {{ $_.Name -like '*RX 9060 XT*' }})
if ($rx.Count -ne 1 -or $rx[0].ConfigManagerErrorCode -ne 0) {{ throw "RX 9060 XT unhealthy or missing" }}
$workers = @(Get-CimInstance Win32_Process -Filter "Name='python.exe'" | Where-Object {{ $_.CommandLine -match 'orrery-round1[123]-node|orrery-zero-node|run_ablation|rx_r13|test_fused_deltanet' }} | Select-Object ProcessId, CommandLine)
if ($workers.Count -gt 0) {{ throw ("Lingering Node1 workers: " + ($workers | ConvertTo-Json -Compress)) }}
$disk = Get-PSDrive C | Select-Object Free, Used
$env:HIP_VISIBLE_DEVICES = '1'
$vramJson = & '{REMOTE_PY}' -c "import torch,json; free,total=torch.cuda.mem_get_info(); print(json.dumps({{'name':torch.cuda.get_device_name(0),'free':free,'total':total}}))"
@{{
  gpu = $cards
  disk_free_gb = [math]::Round($disk.Free / 1GB, 2)
  vram = (ConvertFrom-Json $vramJson)
}} | ConvertTo-Json -Depth 5 -Compress
"""
    raw = run_remote_ps(script, timeout=60).strip()
    info = json.loads(raw.splitlines()[-1])
    free_gb = info["vram"]["free"] / (1024**3)
    if free_gb < min_free_vram_gb:
        raise RuntimeError(f"Node1 VRAM free {free_gb:.2f} GiB < {min_free_vram_gb}")
    return info


def sdpa_known_answer_selfcheck(device="cuda", *, dtype=None, rel_tol: float = 2e-2, seed: int = 0) -> dict:
    """Plain causal attention on a fixed small batch: default SDPA dispatch vs a float32 CPU reference.

    The reference is computed by hand (softmax(QK^T/sqrt(d) + causal mask) V on the CPU in float32), so it does not
    depend on any SDPA kernel. If the default dispatch (flash / mem-efficient / cuDNN, whichever PyTorch picks) errors
    or differs by more than ``rel_tol`` (max |a-b| / max |ref|), SDPA is forced to the math kernel for the rest of the
    process. Returns ``{"ok", "forced_math", "rel_err", "reason", "device", "dtype"}``. Needs no Node1 specifics; the
    worker runs the same source on the GPU.
    """
    import torch
    import torch.nn.functional as F

    dtype = dtype if dtype is not None else torch.bfloat16
    info: dict = {"ok": False, "forced_math": False, "rel_err": None, "reason": None, "device": str(device), "dtype": str(dtype)}
    try:
        gen = torch.Generator(device="cpu").manual_seed(seed)
        b, h, t, d = 2, 4, 128, 64
        q, k, v = (torch.randn(b, h, t, d, generator=gen) for _ in range(3))
        scores = (q @ k.transpose(-1, -2)) / (d**0.5)
        causal = torch.ones(t, t, dtype=torch.bool).tril()
        ref = torch.softmax(scores.masked_fill(~causal, float("-inf")), dim=-1) @ v
        got = F.scaled_dot_product_attention(
            q.to(device=device, dtype=dtype), k.to(device=device, dtype=dtype), v.to(device=device, dtype=dtype), is_causal=True
        )
        rel = float((got.float().cpu() - ref).abs().max() / ref.abs().max().clamp_min(1e-12))
        info["rel_err"] = rel if math.isfinite(rel) else None  # keep the JSON strict (no NaN/Infinity tokens)
        info["ok"] = bool(torch.isfinite(got).all()) and rel <= rel_tol
        if not info["ok"]:
            info["reason"] = f"relative error {rel:.4g} > {rel_tol:g}"
    except Exception as exc:
        info["reason"] = f"{type(exc).__name__}: {exc}"[:500]
    if not info["ok"]:
        import torch.backends.cuda as bcuda

        bcuda.enable_flash_sdp(False)
        bcuda.enable_mem_efficient_sdp(False)
        bcuda.enable_math_sdp(True)
        if hasattr(bcuda, "enable_cudnn_sdp"):
            bcuda.enable_cudnn_sdp(False)
        info["forced_math"] = True
    return info


def remote_env_lines(args: argparse.Namespace) -> list[str]:
    """PowerShell ``$env:`` assignments for the opt-in ROCm/SDPA settings, built only from ``args``."""

    def ps(name: str, value: str) -> str:
        return "$env:" + name + " = '" + str(value).replace("'", "''") + "'"

    lines: list[str] = []
    if args.aotriton_experimental:
        lines.append(ps("TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL", "1"))
    if args.tunableop_file:
        lines.append(ps("PYTORCH_TUNABLEOP_ENABLED", "1"))
        lines.append(ps("PYTORCH_TUNABLEOP_TUNING", "0"))
        lines.append(ps("PYTORCH_TUNABLEOP_FILENAME", args.tunableop_file))
    if args.sdpa_selfcheck:
        lines.append(ps("ORRERY_SDPA_SELFCHECK", "1"))
    return lines


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument(
        "--aotriton-experimental",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="set TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1 for the remote run (default: on; required for flash/"
        "efficient SDPA on gfx1200, and the R13 numbers were measured with it). --no-aotriton-experimental "
        "leaves it unset: SDPA then falls back to the math kernel and the R13 comparison is not like-for-like",
    )
    ap.add_argument(
        "--tunableop-file",
        default=None,
        help="remote path of a TunableOp results file (PyTorch may insert the device ordinal into the name actually "
        "read, e.g. tune.csv -> tune0.csv): sets PYTORCH_TUNABLEOP_ENABLED=1, PYTORCH_TUNABLEOP_TUNING=0 "
        "(replay only, no tuning) and PYTORCH_TUNABLEOP_FILENAME to this path",
    )
    ap.add_argument(
        "--sdpa-selfcheck",
        action="store_true",
        help="before the arms, check default SDPA against a known-answer plain-causal reference and force the math "
        "kernel if it fails; the result is recorded in the result JSON",
    )
    return ap.parse_args(argv)


def build_remote_worker_source() -> str:
    return _WORKER_SOURCE.replace("__SDPA_SELFCHECK_SOURCE__", inspect.getsource(sdpa_known_answer_selfcheck))


_WORKER_SOURCE = r'''"""Matched-scale s135m Orrery-Zero fused-HIP ablation + 16k scaling benchmark on RX 9060 XT."""
from __future__ import annotations

from datetime import datetime, timezone
import gc
import hashlib
import importlib.util
import json
import math
import math
import os
from pathlib import Path
import statistics
import sys
import time
import traceback

os.environ.update(
    HIP_VISIBLE_DEVICES="1",
    OMP_NUM_THREADS="2",
    MKL_NUM_THREADS="2",
    OPENBLAS_NUM_THREADS="2",
    HF_HUB_OFFLINE="1",
    TOKENIZERS_PARALLELISM="false",
)

HERE = Path(__file__).resolve().parent
R12_ABL_DIR = HERE.parent / "orrery-round12-node" / "ablation_4way"
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import torch
from torch.nn import functional as F
from transformers import PreTrainedTokenizerFast

from orrery import fused_deltanet_hip
from orrery.configuration_orrery import OrreryConfig
from orrery.modeling_orrery import OrreryForCausalLM, set_attention_backend
from orrery.v3_core import build_v3_hybrid_layer_types, compute_line_critic_loss

__SDPA_SELFCHECK_SOURCE__

spec_r12 = importlib.util.spec_from_file_location("r12_run_ablation", R12_ABL_DIR / "run_ablation.py")
r12_mod = importlib.util.module_from_spec(spec_r12)
spec_r12.loader.exec_module(r12_mod)


def save_json(path: Path, data: dict) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, default=str) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def build_v3_s135m_config(arm: str, vocab_size: int, pad_id: int, eos_id: int, boundary_ids: list[int]) -> OrreryConfig:
    hidden_size = 768
    inter = 2304
    heads = 12
    kv_heads = 4
    layers = 16
    layer_types = build_v3_hybrid_layer_types(layers, ratio=3) if arm == "arm6_v3_hybrid" else (["gqa"] * layers)
    return OrreryConfig(
        vocab_size=vocab_size,
        hidden_size=hidden_size,
        intermediate_size=inter,
        num_prelude_layers=0,
        num_trunk_layers=layers,
        num_coda_layers=0,
        num_recursions=1,
        num_attention_heads=heads,
        num_key_value_heads=kv_heads,
        head_dim=hidden_size // heads,
        deltanet_heads=heads,
        deltanet_head_dim=hidden_size // heads,
        deltanet_chunk_size=64,
        trunk_layer_types=layer_types,
        max_position_embeddings=16384 if arm == "arm6_v3_hybrid" else 2048,
        rope_theta=10000.0,
        rms_norm_eps=1e-6,
        initializer_range=0.02,
        residual_init="scaled",
        logit_softcap=30.0,
        use_chunked_ce=True,
        chunked_ce_size=256,
        mtp_steps=2,
        mtp_loss_weight=0.15,
        tie_word_embeddings=True,
        bos_token_id=1,
        eos_token_id=eos_id,
        pad_token_id=pad_id,
        use_span_delta=True,
        span_max_len=64,
        delta_rank=64,
        use_boundary_deliberation=True,
        adaptive_loop_range=(5, 11),
        deliberation_max_steps=3,
        adaptive_msg_rank=64,
        adaptive_threshold=0.5,
        deliberation_boundary_ids=boundary_ids,
        deliberation_ponder_weight=0.015,
        use_pkm_memory=True,
        pkm_subkeys=256,
        pkm_top_k=8,
        pkm_dim=128,
        pkm_device="cpu",
        use_key_ridge_vault=True,
        key_ridge_lambda=0.02,
        use_line_critic=True,
        mental_compiler_hidden_dim=256,
    )


def eval_v3_tree_and_critic(model: OrreryForCausalLM, tok, data: dict, nl_ids: list[int], device: torch.device) -> dict:
    from orrery.tool_protocol import parse_action

    dev_rows = data["dev_rows"]
    pad_id = int(data["pad_token_id"])
    eos_id = int(data["eos_token_id"])
    im_end_id = int(data["im_end_token_id"])
    stop_ids = [eos_id, im_end_id]

    all_edits = list(data["gen_edit_indices"])
    edit_indices = (all_edits[:6] + all_edits[24:26])[:8]

    valid_json = 0
    changed_edits = 0
    noop_edits = 0
    exact_old = 0
    exact_match = 0
    total_branches = 0
    total_early = 0
    for idx in edit_indices:
        r = dev_rows[idx]
        p_ids = torch.tensor([r["prompt_ids"]], dtype=torch.long, device=device)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
            seq, det = model.generate_v3(
                input_ids=p_ids,
                k=4,
                max_new_tokens=84,
                branch_horizon=28,
                newline_token_ids=nl_ids,
                eos_token_id=stop_ids,
                pad_token_id=pad_id,
                return_details=True,
            )
        total_branches += int(det.get("branches", 0))
        total_early += int(det.get("early_exits", 0))
        gen_ids = [int(t) for t in seq[0, len(r["prompt_ids"]) :].tolist() if t not in (pad_id, eos_id, im_end_id)]
        out_txt = tok.decode(gen_ids, skip_special_tokens=True).strip()
        try:
            act = parse_action(out_txt)
            valid_json += 1
            if act["tool"] == "edit":
                old_s = act["args"].get("old")
                new_s = act["args"].get("new")
                if old_s != new_s:
                    changed_edits += 1
                else:
                    noop_edits += 1
                if old_s == r.get("old_line"):
                    exact_old += 1
                    if new_s == r.get("new_line"):
                        exact_match += 1
        except ValueError:
            pass

    n_ed = max(1, len(edit_indices))
    dim = int(model.config.hidden_size)
    gen = torch.Generator().manual_seed(303)
    base_d = torch.randn(dim, generator=gen)
    o1 = torch.randn(dim, generator=gen)
    o2 = torch.randn(dim, generator=gen)
    k1 = F.normalize(base_d + 0.35 * o1, dim=0)
    k2 = F.normalize(base_d + 0.35 * o2, dim=0)
    v1 = F.normalize(torch.randn(dim, generator=gen), dim=0) * 2.0
    v2 = F.normalize(torch.randn(dim, generator=gen), dim=0) * 2.0
    vault = model.model.pkm.episodic_vault
    vault.write(k1, v1, "zero_v3_probe_1")
    vault.write(k2, v2, "zero_v3_probe_2")
    kr_ret = vault.retrieve_delta(k1.view(1, 1, dim))[0, 0]
    kr_rel_err = round(float(((kr_ret - v1).norm() / v1.norm()).item()), 4)

    return {
        "v3_tree_k4": {
            "edit_total": len(edit_indices),
            "edit_valid_json": valid_json,
            "edit_changed": changed_edits,
            "edit_noop": noop_edits,
            "edit_exact_old": exact_old,
            "edit_exact_match": exact_match,
            "changed_rate": round(changed_edits / n_ed, 4),
            "noop_rate": round(noop_edits / n_ed, 4),
            "total_branches": total_branches,
            "total_early_exits": total_early,
        },
        "key_ridge_correlated_rel_err": kr_rel_err,
    }


def benchmark_16k_scaling(data: dict, nl_ids: list[int], device: torch.device, *, warmup: int = 2, iters: int = 5) -> list[dict]:
    results = []
    vocab = int(data["vocab_size"])
    pad_id = int(data["pad_token_id"])
    eos_id = int(data["eos_token_id"])
    seqs = [2048, 4096, 8192, 16384]

    torch.cuda.set_per_process_memory_fraction(0.88, 0)
    try:
        for arm in ("arm1_dense_16k", "arm6_v3_hybrid_16k"):
            if arm == "arm1_dense_16k":
                cfg = OrreryConfig(
                    vocab_size=vocab,
                    hidden_size=768,
                    intermediate_size=2304,
                    num_prelude_layers=0,
                    num_trunk_layers=16,
                    num_coda_layers=0,
                    num_recursions=1,
                    num_attention_heads=12,
                    num_key_value_heads=4,
                    head_dim=64,
                    trunk_layer_types=["gqa"] * 16,
                    max_position_embeddings=16384,
                    logit_softcap=30.0,
                    use_chunked_ce=True,
                    tie_word_embeddings=True,
                    bos_token_id=1,
                    eos_token_id=eos_id,
                    pad_token_id=pad_id,
                )
            else:
                cfg = build_v3_s135m_config("arm6_v3_hybrid", vocab, pad_id, eos_id, nl_ids)

            model = OrreryForCausalLM(cfg).to(device=device, dtype=torch.bfloat16)
            model.eval()
            set_attention_backend(model, "auto")
            # Warmup once so one-time kernel/HIP init doesn't skew 2k measurement
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
                _ = model(input_ids=torch.randint(3, vocab - 1, (1, 256), device=device), use_cache=True, logits_to_keep=1, return_dict=True)
            torch.cuda.synchronize()
            for slen in seqs:
                gc.collect()
                torch.cuda.empty_cache()
                x = torch.randint(3, vocab - 1, (1, slen), device=device)
                status = "ok"
                kv_mb = 0.0
                delta_mb = 0.0
                peak_gb = 0.0
                dt_ms = 0.0
                min_ms = 0.0
                times_ms: list[float] = []
                try:
                    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
                        for _ in range(max(1, int(warmup))):
                            _ = model(input_ids=x, use_cache=True, logits_to_keep=1, return_dict=True)
                        torch.cuda.synchronize()
                        torch.cuda.reset_peak_memory_stats()
                        out = None
                        for _ in range(max(5, int(iters))):
                            torch.cuda.synchronize()
                            t0 = time.perf_counter()
                            out = model(input_ids=x, use_cache=True, logits_to_keep=1, return_dict=True)
                            torch.cuda.synchronize()
                            times_ms.append(round((time.perf_counter() - t0) * 1000.0, 2))
                    dt_ms = round(float(statistics.median(times_ms)), 2)
                    min_ms = round(float(min(times_ms)), 2)
                    c = out.past_key_values
                    kv_bytes = sum(k.numel() * k.element_size() + v.numel() * v.element_size() for k, v in c.kv_cache.values())
                    dn_bytes = sum(s.numel() * s.element_size() for s in c.delta_state.values()) + sum(cv.numel() * cv.element_size() for cv in c.conv_state.values())
                    kv_mb = round(kv_bytes / (1024**2), 2)
                    delta_mb = round(dn_bytes / (1024**2), 2)
                    peak_gb = round(torch.cuda.max_memory_allocated() / (1024**3), 3)
                    del out, c
                except Exception as exc:
                    status = f"error:{type(exc).__name__}"
                results.append({
                    "arm": arm,
                    "seq_len": slen,
                    "status": status,
                    "iters": len(times_ms),
                    "warmup": int(warmup),
                    "prefill_ms": dt_ms,
                    "prefill_median_ms": dt_ms,
                    "prefill_min_ms": min_ms,
                    "prefill_times_ms": times_ms,
                    "kv_cache_mb": kv_mb,
                    "deltanet_state_mb": delta_mb,
                    "total_cache_mb": round(kv_mb + delta_mb, 2),
                    "peak_vram_gb": peak_gb,
                })
            del model
            gc.collect()
            torch.cuda.empty_cache()
    finally:
        torch.cuda.set_per_process_memory_fraction(0.98, 0)
    return results


class SparsePkmCpuAdam:
    """Sparse-COO and dense row-only Adam optimizer for CPU-resident PKM value table."""

    def __init__(self, param: torch.nn.Parameter, pkm_module, lr: float, betas=(0.9, 0.95), eps: float = 1e-8):
        self.param = param
        self.pkm = pkm_module
        self.lr = float(lr)
        self.beta1, self.beta2 = float(betas[0]), float(betas[1])
        self.eps = float(eps)
        self.step_count = 0
        self.exp_avg = torch.zeros_like(param.data, device="cpu", dtype=torch.float32)
        self.exp_avg_sq = torch.zeros_like(param.data, device="cpu", dtype=torch.float32)

    def zero_grad(self) -> None:
        self.param.grad = None

    def set_lr(self, lr: float) -> None:
        self.lr = float(lr)

    @torch.no_grad()
    def step(self) -> int:
        grad = self.param.grad
        touched = self.pkm.pop_touched_slots()
        if grad is None:
            return 0
        if grad.is_sparse:
            c = grad.coalesce()
            idx = c.indices()[0].to(device="cpu", dtype=torch.long)
            if idx.numel() == 0:
                return 0
            g = c.values().to(device="cpu", dtype=torch.float32)
        else:
            if touched is None or touched.numel() == 0:
                return 0
            idx = touched.to(device="cpu", dtype=torch.long)
            g = grad.index_select(0, idx).float()
        if not bool(torch.isfinite(g).all()):
            raise RuntimeError("Non-finite gradient in CPU PKM value_embed")

        self.step_count += 1
        b1, b2 = self.beta1, self.beta2
        m = self.exp_avg.index_select(0, idx).mul_(b1).add_(g, alpha=1.0 - b1)
        v = self.exp_avg_sq.index_select(0, idx).mul_(b2).addcmul_(g, g, value=1.0 - b2)
        self.exp_avg.index_copy_(0, idx, m)
        self.exp_avg_sq.index_copy_(0, idx, v)

        bc1 = 1.0 - b1 ** self.step_count
        bc2 = 1.0 - b2 ** self.step_count
        step_size = self.lr * math.sqrt(bc2) / bc1
        denom = v.sqrt().add_(self.eps)
        upd = m.div(denom).mul_(step_size).to(self.param.data.dtype)
        updated_w = self.param.data.index_select(0, idx) - upd
        self.param.data.index_copy_(0, idx, updated_w)
        return int(idx.numel())


def run_v3_arm(arm: str, data: dict, tok, nl_ids: list[int], steps: int, lr: float, seed: int, device: torch.device) -> dict:
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    vocab = int(data["vocab_size"])
    pad_id = int(data["pad_token_id"])
    eos_id = int(data["eos_token_id"])
    cfg = build_v3_s135m_config(arm, vocab, pad_id, eos_id, nl_ids)
    model = OrreryForCausalLM(cfg).to(device)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    set_attention_backend(model, "auto")
    param_summary = model.parameter_summary()
    assert model.model.pkm.value_embed.weight.device.type == "cpu"

    gpu_params = [p for p in model.parameters() if p.requires_grad and p.device.type != "cpu"]
    cpu_params = [p for p in model.parameters() if p.requires_grad and p.device.type == "cpu"]
    opt = torch.optim.AdamW(gpu_params, lr=lr, betas=(0.9, 0.95), weight_decay=0.05)
    cpu_opt = SparsePkmCpuAdam(cpu_params[0], model.model.pkm, lr=lr * 2.0, betas=(0.9, 0.95))

    train_rows = data["train_rows"]
    schedule = data["schedule"][:steps]
    grad_accum = int(data["grad_accum"])
    warmup = min(24, max(2, steps // 8))

    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

    t_start = time.monotonic()
    total_raw_tokens = 0
    total_sup_tokens = 0
    steady_tokens = 0
    steady_seconds = 0.0
    step_curve = []
    grad_seen_tensors = set()

    hip_calls = {"wy_fwd": 0, "scan_fwd": 0, "scan_bwd": 0, "wy_bwd": 0}
    orig_fns = (
        fused_deltanet_hip.wy_solve_fwd_hip,
        fused_deltanet_hip.inter_chunk_scan_fwd_hip,
        fused_deltanet_hip.inter_chunk_scan_bwd_hip,
        fused_deltanet_hip.wy_solve_bwd_hip,
    )

    def _wrap_counter(key, fn):
        def _inner(*a, **kw):
            hip_calls[key] += 1
            return fn(*a, **kw)
        return _inner

    if arm == "arm6_v3_hybrid":
        fused_deltanet_hip.wy_solve_fwd_hip = _wrap_counter("wy_fwd", orig_fns[0])
        fused_deltanet_hip.inter_chunk_scan_fwd_hip = _wrap_counter("scan_fwd", orig_fns[1])
        fused_deltanet_hip.inter_chunk_scan_bwd_hip = _wrap_counter("scan_bwd", orig_fns[2])
        fused_deltanet_hip.wy_solve_bwd_hip = _wrap_counter("wy_bwd", orig_fns[3])

    try:
        for step_idx, step_mbs in enumerate(schedule, start=1):
            step_t0 = time.monotonic()
            model.train()
            if step_idx <= warmup:
                lr_mult = step_idx / max(1, warmup)
            else:
                prog = (step_idx - warmup) / max(1, steps - warmup)
                lr_mult = 0.10 + 0.90 * 0.5 * (1.0 + math.cos(math.pi * prog))
            cur_lr = lr * lr_mult
            for g in opt.param_groups:
                g["lr"] = cur_lr
            cpu_opt.set_lr(cur_lr * 2.0)

            opt.zero_grad(set_to_none=True)
            cpu_opt.zero_grad()
            s_ce = 0.0
            s_tot = 0.0
            mb_tokens = 0

            for mb_indices in step_mbs:
                rows = [train_rows[i] for i in mb_indices]
                batch = r12_mod.collate_microbatch(rows, pad_id, device, include_delta_targets=True)
                with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
                    out = model(
                        input_ids=batch["input_ids"],
                        attention_mask=batch["attention_mask"],
                        labels=batch["labels"],
                        use_cache=False,
                        diverging_mask=batch["diverging_mask"],
                        mental_compiler_targets=batch["mental_compiler_targets"],
                        return_dict=True,
                    )
                    loss = out.loss
                    ce_val = float(out.ce_loss.detach().item())

                    neg_row = next((r for r in rows if r.get("negatives")), None)
                    if neg_row is not None:
                        neg = neg_row["negatives"][0]
                        first = int(neg_row["answer_start"])
                        neg_ids = neg_row["input_ids"][:first] + neg["bad_response_ids"]
                        neg_t = torch.tensor([neg_ids], dtype=torch.long, device=device)
                        h_neg = model.model(input_ids=neg_t, use_cache=False, return_dict=True).last_hidden_state
                        lc_loss = compute_line_critic_loss(
                            model.mental_compiler_head,
                            h_neg,
                            prompt_len=first,
                            passed=0.0,
                            fault_token_pos=int(neg["first_d"]),
                            is_noop=(neg.get("kind") == "noop_copy"),
                        )
                        loss = loss + 0.10 * lc_loss

                (loss / grad_accum).backward()
                s_ce += ce_val / grad_accum
                s_tot += float(loss.detach().item()) / grad_accum
                mb_tokens += batch["raw_tokens"]
                total_raw_tokens += batch["raw_tokens"]
                total_sup_tokens += batch["supervised_tokens"]

            if step_idx in (1, 2, 10, 50, steps):
                for n, p in model.named_parameters():
                    if p.grad is not None:
                        gd = p.grad.detach()
                        g_abs = gd.coalesce().values().abs().sum().item() if gd.is_sparse else gd.abs().sum().item()
                        if float(g_abs) > 0.0:
                            grad_seen_tensors.add(n)

            grad_norm = float(torch.nn.utils.clip_grad_norm_(gpu_params, 1.0, error_if_nonfinite=True))
            opt.step()
            cpu_opt.step()
            torch.cuda.synchronize()
            step_dt = time.monotonic() - step_t0
            if step_idx > 1:
                steady_tokens += mb_tokens
                steady_seconds += step_dt

            if step_idx == 1 or step_idx % 50 == 0 or step_idx == steps:
                pt = {
                    "step": step_idx,
                    "lr": round(cur_lr, 7),
                    "ce_loss": round(s_ce, 4),
                    "total_loss": round(s_tot, 4),
                    "grad_norm": round(grad_norm, 3),
                    "elapsed_s": round(time.monotonic() - t_start, 2),
                    "peak_alloc_gb": round(torch.cuda.max_memory_allocated() / (1024**3), 3),
                }
                step_curve.append(pt)
                print(json.dumps({"arm": arm, **pt}), flush=True)
    finally:
        (
            fused_deltanet_hip.wy_solve_fwd_hip,
            fused_deltanet_hip.inter_chunk_scan_fwd_hip,
            fused_deltanet_hip.inter_chunk_scan_bwd_hip,
            fused_deltanet_hip.wy_solve_bwd_hip,
        ) = orig_fns

    train_seconds = time.monotonic() - t_start
    peak_alloc = int(torch.cuda.max_memory_allocated())
    peak_reserved = int(torch.cuda.max_memory_reserved())

    t_eval0 = time.monotonic()
    r12_mod._TOKENIZER = tok
    heldout = r12_mod.eval_heldout(model, arm, data, device)
    v3_extra = eval_v3_tree_and_critic(model, tok, data, nl_ids, device)
    eval_seconds = time.monotonic() - t_eval0

    total_trainable = sum(1 for p in model.parameters() if p.requires_grad)
    res = {
        "arm": arm,
        "scale": "s135m",
        "steps": steps,
        "trunk_layer_types": list(cfg.trunk_layer_types),
        "param_summary": param_summary,
        "trainable_tensors": total_trainable,
        "nonzero_grad_tensors_observed": len(grad_seen_tensors),
        "train_seconds": round(train_seconds, 2),
        "eval_seconds": round(eval_seconds, 2),
        "overall_tokens_per_second": round(total_raw_tokens / max(1e-6, train_seconds), 2),
        "steady_state_tokens_per_second": round(steady_tokens / max(1e-6, steady_seconds), 2),
        "peak_allocated_gb": round(peak_alloc / (1024**3), 3),
        "peak_reserved_gb": round(peak_reserved / (1024**3), 3),
        "step_curve": step_curve,
        "hip_modules_loaded": len(fused_deltanet_hip._LOADED_MODULES),
        "hip_kernel_calls": hip_calls,
        **heldout,
        **v3_extra,
    }
    del opt, cpu_opt, model
    gc.collect()
    torch.cuda.empty_cache()
    return res


def main() -> int:
    t0 = time.monotonic()
    tok = PreTrainedTokenizerFast.from_pretrained(HERE / "tokenizer", local_files_only=True)
    nl_ids = sorted(set(x for s in ("\n", "\n\n", ":\n", "    ") for x in tok.encode(s, add_special_tokens=False)))
    data_path = R12_ABL_DIR / "job_c_data.json"
    data = json.loads(data_path.read_text(encoding="utf-8"))
    with data_path.open("rb") as f:
        data_sha = hashlib.file_digest(f, "sha256").hexdigest()

    device = torch.device("cuda")
    started = datetime.now(timezone.utc).isoformat()
    arms = {}
    err = None
    scaling = []
    sdpa_selfcheck = None
    if os.environ.get("ORRERY_SDPA_SELFCHECK") == "1":
        sdpa_selfcheck = sdpa_known_answer_selfcheck(device)
        print("[Node1-Zero] SDPA self-check:", json.dumps(sdpa_selfcheck), flush=True)
    try:
        scaling = benchmark_16k_scaling(data, nl_ids, device)
        save_json(HERE / "ABLATION-ZERO-HYBRID-RESULT.json", {"partial": True, "context_16k_scaling": scaling, "arms": arms})
        for arm, arm_steps in (("arm5_v3_gqa", 50), ("arm6_v3_hybrid", 50)):
            arms[arm] = run_v3_arm(arm, data, tok, nl_ids, steps=arm_steps, lr=3e-4, seed=120203, device=device)
            save_json(HERE / "ABLATION-ZERO-HYBRID-RESULT.json", {"partial": True, "context_16k_scaling": scaling, "arms": arms})
        # Verify native HIP kernels actually executed during arm6_v3_hybrid
        assert arms["arm6_v3_hybrid"]["hip_modules_loaded"] > 0, "fused_deltanet_hip was never loaded!"
        hc = arms["arm6_v3_hybrid"]["hip_kernel_calls"]
        assert all(hc[k] > 0 for k in ("wy_fwd", "scan_fwd", "scan_bwd", "wy_bwd")), f"Missing HIP kernel calls: {hc}"
    except Exception:
        err = traceback.format_exc()
        print(err, flush=True)

    comp = []
    for a, r in arms.items():
        ge = r["greedy_eval"]
        v3t = r["v3_tree_k4"]
        mc = r.get("mental_compiler_eval") or {}
        ps = r["param_summary"]
        comp.append({
            "arm": a,
            "steps": r["steps"],
            "active_params": ps["active_params_per_token"],
            "total_params": ps["total_params"],
            "peak_allocated_gb": r["peak_allocated_gb"],
            "tok_per_sec": r["steady_state_tokens_per_second"],
            "train_seconds": r["train_seconds"],
            "step50_ce_loss": next((p["ce_loss"] for p in r["step_curve"] if p["step"] == 50), None),
            "heldout_overall_ce": r["heldout_overall_ce"],
            "diverging_token_acc": r["diverging_token_acc"],
            "noop_preference_rate": r["noop_preference_rate"],
            "greedy_noop_rate": ge["noop_rate"],
            "v3_tree_noop_rate": v3t["noop_rate"],
            "mental_compiler_pair_acc": mc.get("pair_acc"),
            "key_ridge_correlated_rel_err": r["key_ridge_correlated_rel_err"],
        })

    out_payload = {
        "schema": "orrery-zero-ablation-hybrid-v1",
        "completed": (err is None and len(arms) == 2),
        "error": err,
        "started_utc": started,
        "ended_utc": datetime.now(timezone.utc).isoformat(),
        "total_seconds": round(time.monotonic() - t0, 2),
        "device": torch.cuda.get_device_name(0),
        "arch": torch.cuda.get_device_properties(0).gcnArchName,
        "torch": torch.__version__,
        "hip": getattr(torch.version, "hip", None),
        "seed": 120203,
        "lr": 3e-4,
        "steps": 50,
        "steps_by_arm": {"arm5_v3_gqa": 50, "arm6_v3_hybrid": 50},
        "data_sha256": data_sha,
        "hip_cache_dir": str(fused_deltanet_hip.get_hip_cache_dir()),
        "sdpa_selfcheck": sdpa_selfcheck,
        "rocm_env": {k: os.environ.get(k) for k in (
            "TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL", "PYTORCH_TUNABLEOP_ENABLED",
            "PYTORCH_TUNABLEOP_TUNING", "PYTORCH_TUNABLEOP_FILENAME")},
        "comparison": comp,
        "context_16k_scaling": scaling,
        "arms": arms,
    }
    save_json(HERE / "ABLATION-ZERO-HYBRID-RESULT.json", out_payload)
    print(json.dumps({"completed": out_payload["completed"], "comparison": comp, "context_16k_scaling": scaling}, indent=2), flush=True)
    gc.collect()
    torch.cuda.empty_cache()
    sys.stdout.flush()
    sys.stderr.flush()
    return 0 if out_payload["completed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
'''


def compute_r13_comparison(zero_payload: dict, r13_path: Path) -> dict:
    if not r13_path.is_file():
        return {"r13_baseline_found": False}
    r13 = json.loads(r13_path.read_text(encoding="utf-8"))
    r13_comp = {c["arm"]: c for c in r13.get("comparison", [])}
    z_comp = {c["arm"]: c for c in zero_payload.get("comparison", [])}
    r13_scale = {(x["arm"], x["seq_len"]): x for x in r13.get("context_16k_scaling", [])}
    z_scale = {(x["arm"], x["seq_len"]): x for x in zero_payload.get("context_16k_scaling", [])}

    r13_h = r13_comp.get("arm6_v3_hybrid", {})
    z_h = z_comp.get("arm6_v3_hybrid", {})
    r13_g = r13_comp.get("arm5_v3_gqa", {})
    z_g = z_comp.get("arm5_v3_gqa", {})

    r13_16k = r13_scale.get(("arm6_v3_hybrid_16k", 16384), {})
    z_16k = z_scale.get(("arm6_v3_hybrid_16k", 16384), {})

    out = {
        "r13_baseline_found": True,
        "r13_result_path": str(r13_path),
        "r13_hybrid_tok_per_sec": r13_h.get("tok_per_sec"),
        "zero_hybrid_tok_per_sec": z_h.get("tok_per_sec"),
        "hybrid_tok_per_sec_speedup": (
            round(float(z_h["tok_per_sec"]) / float(r13_h["tok_per_sec"]), 3)
            if r13_h.get("tok_per_sec") and z_h.get("tok_per_sec")
            else None
        ),
        "r13_hybrid_train_seconds": r13_h.get("train_seconds"),
        "zero_hybrid_train_seconds": z_h.get("train_seconds"),
        "hybrid_train_time_speedup": (
            round(float(r13_h["train_seconds"]) / float(z_h["train_seconds"]), 3)
            if r13_h.get("train_seconds") and z_h.get("train_seconds")
            else None
        ),
        "r13_hybrid_step50_ce": r13_h.get("step50_ce_loss"),
        "zero_hybrid_step50_ce": z_h.get("step50_ce_loss"),
        "r13_hybrid_heldout_ce": r13_h.get("heldout_overall_ce"),
        "zero_hybrid_heldout_ce": z_h.get("heldout_overall_ce"),
        "r13_gqa_tok_per_sec": r13_g.get("tok_per_sec"),
        "zero_gqa_tok_per_sec": z_g.get("tok_per_sec"),
        "r13_16k_hybrid_prefill_ms": r13_16k.get("prefill_ms"),
        "zero_16k_hybrid_prefill_ms": z_16k.get("prefill_ms"),
        "prefill_16k_speedup": (
            round(float(r13_16k["prefill_ms"]) / float(z_16k["prefill_ms"]), 3)
            if r13_16k.get("prefill_ms") and z_16k.get("prefill_ms")
            else None
        ),
        "scaling_vs_r13": [],
    }
    for slen in (2048, 4096, 8192, 16384):
        a = r13_scale.get(("arm6_v3_hybrid_16k", slen), {})
        b = z_scale.get(("arm6_v3_hybrid_16k", slen), {})
        if a and b:
            out["scaling_vs_r13"].append({
                "seq_len": slen,
                "r13_prefill_ms": a.get("prefill_ms"),
                "zero_prefill_ms": b.get("prefill_ms"),
                "speedup": round(float(a["prefill_ms"]) / float(b["prefill_ms"]), 3) if b.get("prefill_ms") else None,
                "zero_total_cache_mb": b.get("total_cache_mb"),
            })
    return out


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    t0 = time.monotonic()
    print("[Node1-Zero] Checking RX 9060 XT health...", flush=True)
    pre = check_node1_health()
    print("[Node1-Zero] Health OK:", json.dumps(pre), flush=True)

    run_remote_ps(rf"""
New-Item -ItemType Directory -Force -Path '{REMOTE_ROOT}\orrery\tests' | Out-Null
New-Item -ItemType Directory -Force -Path '{REMOTE_ROOT}\tokenizer' | Out-Null
if (-not (Test-Path '{REMOTE_ROOT}\tokenizer\tokenizer.json') -and (Test-Path '{REMOTE_R13}\tokenizer\tokenizer.json')) {{
  Copy-Item -Force '{REMOTE_R13}\tokenizer\*' '{REMOTE_ROOT}\tokenizer\'
}}
""")

    orrery_files = sorted(f for f in (REPO / "orrery").glob("*.py") if f.is_file())
    test_files = [
        REPO / "orrery" / "tests" / name
        for name in ("__init__.py", "test_fused_deltanet.py", "tokenizer_fixture.py")
        if (REPO / "orrery" / "tests" / name).is_file()
    ]
    scp_to_node(orrery_files, REMOTE_ROOT + r"\orrery")
    scp_to_node(test_files, REMOTE_ROOT + r"\orrery\tests")

    with tempfile.TemporaryDirectory() as td:
        worker_py = Path(td) / "run_ablation_zero.py"
        worker_py.write_text(build_remote_worker_source(), encoding="utf-8", newline="\n")
        scp_to_node([worker_py], REMOTE_ROOT)

    # Ensure pytest is reachable on Node1 without mutating the Node1 venv\venv (stage pure-Python pytest deps outside REPO if needed)
    has_pytest = run_remote_ps(rf"""
$env:PYTHONPATH = '{REMOTE_ROOT};{REMOTE_ROOT}\_pytest_deps'
$ErrorActionPreference = 'Continue'
& '{REMOTE_PY}' -c "import pytest; print(pytest.__version__)" 2>$null
if ($LASTEXITCODE -eq 0) {{ Write-Output 'OK' }} else {{ Write-Output 'MISSING' }}
""", timeout=60).strip().splitlines()[-1].strip()
    if has_pytest != "OK":
        site_roots = [
            Path(sys.executable).resolve().parent.parent / "Lib" / "site-packages",
            Path.home() / "Desktop/astra_construct0/.venv-cuda/Lib/site-packages",
        ]
        sp = next((p for p in site_roots if (p / "pytest").is_dir() and (p / "pluggy").is_dir() and (p / "iniconfig").is_dir()), None)
        if sp is None:
            raise RuntimeError("pytest missing on Node1 and local pure-Python pytest packages not found")
        with tempfile.TemporaryDirectory() as td:
            zpath = Path(td) / "pytest_deps.zip"
            with zipfile.ZipFile(zpath, "w", compression=zipfile.ZIP_DEFLATED) as zf:
                for pkg in ("pytest", "_pytest", "pluggy", "iniconfig"):
                    for f in (sp / pkg).rglob("*"):
                        if f.is_file() and "__pycache__" not in f.parts:
                            zf.write(f, f.relative_to(sp))
                if (sp / "py.py").is_file():
                    zf.write(sp / "py.py", "py.py")
            scp_to_node([zpath], REMOTE_ROOT)
        run_remote_ps(rf"""
New-Item -ItemType Directory -Force -Path '{REMOTE_ROOT}\_pytest_deps' | Out-Null
Expand-Archive -Force -Path '{REMOTE_ROOT}\pytest_deps.zip' -DestinationPath '{REMOTE_ROOT}\_pytest_deps'
Remove-Item -Force '{REMOTE_ROOT}\pytest_deps.zip'
""", timeout=120)

    print("[Node1-Zero] Running pytest on orrery/tests/test_fused_deltanet.py on RX 9060 XT...", flush=True)
    pytest_out = run_remote_ps(rf"""
$env:HIP_VISIBLE_DEVICES = '1'
$env:PYTHONPATH = '{REMOTE_ROOT};{REMOTE_ROOT}\_pytest_deps'
Set-Location '{REMOTE_ROOT}'
$ErrorActionPreference = 'Continue'
cmd.exe /c "`"{REMOTE_PY}`" -m pytest -q orrery/tests/test_fused_deltanet.py > `"{REMOTE_ROOT}\pytest_fused_deltanet.log`" 2>&1"
$ec = $LASTEXITCODE
$ErrorActionPreference = 'Stop'
if (Test-Path '{REMOTE_ROOT}\pytest_fused_deltanet.log') {{ Get-Content '{REMOTE_ROOT}\pytest_fused_deltanet.log' -Tail 60 }}
if ($ec -ne 0) {{ throw "test_fused_deltanet.py exited with $ec" }}
""", timeout=1200)
    print(pytest_out[-1500:], flush=True)
    pytest_summary = ""
    for line in reversed(pytest_out.splitlines()):
        s = line.strip()
        if re.search(r"\bpassed\b", s):
            pytest_summary = s
            break

    remote_env = "\n".join(remote_env_lines(args))
    print("[Node1-Zero] Running matched 50-step arm5_v3_gqa + arm6_v3_hybrid + 16k scaling benchmark...", flush=True)
    run_out = run_remote_ps(rf"""
$env:HIP_VISIBLE_DEVICES = '1'
{remote_env}
Set-Location '{REMOTE_ROOT}'
$ErrorActionPreference = 'Continue'
cmd.exe /c "`"{REMOTE_PY}`" -u `"{REMOTE_ROOT}\run_ablation_zero.py`" > `"{REMOTE_ROOT}\run_ablation_zero.log`" 2>&1"
$ec = $LASTEXITCODE
$ErrorActionPreference = 'Stop'
if (Test-Path '{REMOTE_ROOT}\run_ablation_zero.log') {{ Get-Content '{REMOTE_ROOT}\run_ablation_zero.log' -Tail 40 }}
if ($ec -ne 0) {{ throw "run_ablation_zero exited with $ec" }}
""", timeout=3000)
    print(run_out[-1500:], flush=True)

    result_path = HERE / "ABLATION-ZERO-HYBRID-RESULT.json"
    scp_from_node(REMOTE_ROOT + r"\ABLATION-ZERO-HYBRID-RESULT.json", result_path)
    payload = json.loads(result_path.read_text(encoding="utf-8"))
    payload["test_fused_deltanet_pytest"] = {
        "passed": True,
        "summary": pytest_summary,
        "tail": pytest_out.splitlines()[-15:],
    }
    r13_path = REPO / "orrery-round13" / "node1" / "ABLATION-V3-RESULT.json"
    payload["vs_round13"] = compute_r13_comparison(payload, r13_path)

    post = check_node1_health()
    payload["post_health"] = {
        "rx_9060_xt_healthy_idle": True,
        "vram_free_gb": round(post["vram"]["free"] / (1024**3), 2),
        "disk_free_gb": post.get("disk_free_gb"),
    }
    payload["orchestrator_elapsed_seconds"] = round(time.monotonic() - t0, 2)
    sys.path.insert(0, str(REPO))
    from orrery.artifact_paths import portable_value

    payload = portable_value(payload, WORK)
    result_path.write_text(json.dumps(payload, indent=2, default=str) + "\n", encoding="utf-8")

    print(json.dumps({
        "node1_zero_done": True,
        "pytest_summary": pytest_summary,
        "vs_round13": payload["vs_round13"],
        "post_health": payload["post_health"],
        "result_file": str(result_path),
    }, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
