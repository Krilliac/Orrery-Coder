"""Orchestrate Node1 RX 9060 XT Orrery-v3 Shootout (300-step s135m + 16k hybrid scaling):
  1. Upload v3-patched orrery/ package & tokenizer to Node1.
  2. Run matched-scale 300-step ablation (`seed=120203`, `lr=3e-4`, `job_c_data.json`):
       - arm5_v3_gqa    : 5-pillar Orrery-v3 on 16-layer GQA trunk + mtp_steps=2
       - arm6_v3_hybrid : Native 3:1 GatedDeltaNet (12) + Sparse GQA (4) 16k trunk + 5 v3 pillars + mtp_steps=2
  3. Run 16k-context KV-cache VRAM & prefill scaling benchmark (`2k, 4k, 8k, 16k`) comparing arm1_dense vs arm6_v3_hybrid.
  4. Fetch R13/node1/ABLATION-V3-RESULT.json and verify RX 9060 XT healthy & idle.
"""
from __future__ import annotations

import base64
from datetime import datetime, timezone
import gc
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

HERE = Path(__file__).resolve().parent
R13 = HERE.parent
WORK = R13.parent
REPO = WORK / "publish-orrery" / "repository"

REMOTE_ROOT = r"C:\NewBuild\workspaces\orrery-ensemble-r06\orrery-round13-node"
REMOTE_R12 = r"C:\NewBuild\workspaces\orrery-ensemble-r06\orrery-round12-node"
REMOTE_PY = r"C:\rocmbench\venv\Scripts\python.exe"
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
$workers = @(Get-CimInstance Win32_Process -Filter "Name='python.exe'" | Where-Object {{ $_.CommandLine -match 'orrery-round1[123]-node|run_ablation|rx_r13' }} | Select-Object ProcessId, CommandLine)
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


def write_ablation_v3_script(stage_dir: Path) -> Path:
    stage_dir.mkdir(parents=True, exist_ok=True)
    out = stage_dir / "run_ablation_v3.py"
    out.write_text(
        r'''"""Matched-scale s135m Orrery-v3 ablation + 16k hybrid KV scaling benchmark on RX 9060 XT."""
from __future__ import annotations

from collections import defaultdict
from datetime import datetime, timezone
import gc
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import sys
import time
import traceback

os.environ.update(
    HIP_VISIBLE_DEVICES="1",
    TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL="1",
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

from orrery.configuration_orrery import OrreryConfig
from orrery.modeling_orrery import OrreryForCausalLM, set_attention_backend
from orrery.v3_core import build_v3_hybrid_layer_types, compute_line_critic_loss

spec = importlib.util.spec_from_file_location("r12_run_ablation", R12_ABL_DIR / "run_ablation.py")
r12_mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(r12_mod)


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
    # Correlated KeyRidge interference vs cosine check on model's live vault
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
    vault.write(k1, v1, "r13_v3_probe_1")
    vault.write(k2, v2, "r13_v3_probe_2")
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


def benchmark_16k_scaling(data: dict, nl_ids: list[int], device: torch.device) -> list[dict]:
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
            for slen in seqs:
                gc.collect()
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
                x = torch.randint(3, vocab - 1, (1, slen), device=device)
                t0 = time.monotonic()
                status = "ok"
                kv_mb = 0.0
                delta_mb = 0.0
                peak_gb = 0.0
                dt_ms = 0.0
                try:
                    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
                        out = model(input_ids=x, use_cache=True, logits_to_keep=1, return_dict=True)
                    torch.cuda.synchronize()
                    dt_ms = round((time.monotonic() - t0) * 1000.0, 2)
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
                    "prefill_ms": dt_ms,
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
    cpu_opt = r12_mod.SparseCpuAdam(cpu_params[0], model.model.pkm, lr=lr * 2.0, betas=(0.9, 0.95))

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
                if p.grad is not None and float(p.grad.detach().abs().sum().item()) > 0.0:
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
    try:
        scaling = benchmark_16k_scaling(data, nl_ids, device)
        save_json(HERE / "ABLATION-V3-RESULT.json", {"partial": True, "context_16k_scaling": scaling, "arms": arms})
        for arm, arm_steps in (("arm5_v3_gqa", 50), ("arm6_v3_hybrid", 50)):
            arms[arm] = run_v3_arm(arm, data, tok, nl_ids, steps=arm_steps, lr=3e-4, seed=120203, device=device)
            save_json(HERE / "ABLATION-V3-RESULT.json", {"partial": True, "context_16k_scaling": scaling, "arms": arms})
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
        "schema": "orrery-r13-ablation-v3-v1",
        "completed": (err is None and len(arms) == 2),
        "error": err,
        "started_utc": started,
        "ended_utc": datetime.now(timezone.utc).isoformat(),
        "total_seconds": round(time.monotonic() - t0, 2),
        "device": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "hip": getattr(torch.version, "hip", None),
        "seed": 120203,
        "lr": 3e-4,
        "steps": 50,
        "steps_by_arm": {"arm5_v3_gqa": 50, "arm6_v3_hybrid": 50},
        "data_sha256": data_sha,
        "comparison": comp,
        "context_16k_scaling": scaling,
        "arms": arms,
    }
    save_json(HERE / "ABLATION-V3-RESULT.json", out_payload)
    print(json.dumps({"completed": out_payload["completed"], "comparison": comp, "context_16k_scaling": scaling}, indent=2), flush=True)
    return 0 if out_payload["completed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
''',
        encoding="utf-8",
        newline="\n",
    )
    return out


def main() -> int:
    t0 = time.monotonic()
    stage_dir = HERE / "_v3_upload_stage"
    ablation_v3_py = write_ablation_v3_script(stage_dir)
    print("[Node1-v3] Checking GPU health...", flush=True)
    print("[Node1-v3] Health OK:", json.dumps(check_node1_health()), flush=True)

    run_remote_ps(rf"""
New-Item -ItemType Directory -Force -Path '{REMOTE_ROOT}\orrery' | Out-Null
New-Item -ItemType Directory -Force -Path '{REMOTE_ROOT}\tokenizer' | Out-Null
""")
    orrery_files = sorted(f for f in (REPO / "orrery").glob("*.py") if f.is_file())
    tok_src = WORK / "orrery-round12/rtx/selected-1b"
    tok_files = [tok_src / fn for fn in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json") if (tok_src / fn).is_file()]
    scp_to_node(orrery_files, REMOTE_ROOT + r"\orrery")
    scp_to_node(tok_files, REMOTE_ROOT + r"\tokenizer")
    scp_to_node([ablation_v3_py], REMOTE_ROOT)

    print("[Node1-v3] Running matched 50-step arm5_v3_gqa + arm6_v3_hybrid + 16k scaling benchmark...", flush=True)
    out = run_remote_ps(rf"""
$env:HIP_VISIBLE_DEVICES = '1'
$env:TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL = '1'
Set-Location '{REMOTE_ROOT}'
$ErrorActionPreference = 'Continue'
cmd.exe /c "`"{REMOTE_PY}`" -u `"{REMOTE_ROOT}\run_ablation_v3.py`" > `"{REMOTE_ROOT}\run_ablation_v3.log`" 2>&1"
$ec = $LASTEXITCODE
$ErrorActionPreference = 'Stop'
if (Test-Path '{REMOTE_ROOT}\run_ablation_v3.log') {{ Get-Content '{REMOTE_ROOT}\run_ablation_v3.log' -Tail 30 }}
if ($ec -ne 0) {{ throw "run_ablation_v3 exited with $ec" }}
""", timeout=3000)
    print(out[-1500:], flush=True)
    scp_from_node(REMOTE_ROOT + r"\ABLATION-V3-RESULT.json", HERE / "ABLATION-V3-RESULT.json")

    post = check_node1_health()
    print(json.dumps({
        "node1_v3_done": True,
        "elapsed_seconds": round(time.monotonic() - t0, 1),
        "post_health_vram_free_gb": round(post["vram"]["free"] / (1024**3), 2),
        "result_file": str(HERE / "ABLATION-V3-RESULT.json"),
    }, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
