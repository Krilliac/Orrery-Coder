"""Orchestrate Dual-GPU Wave 1 jobs on Node1 (AMD RX 9060 XT 16 GB via SSH node1):
  1. Upload updated Orrery-Delta v2 package files to Node1.
  2. Job 1: Run 300-step s135m arm4_delta_v2 ablation on job_c_data.json -> ABLATION-V2-RESULT.json.
  3. Job 2: Upload selected-1b + tokenized R13 coding SFT subset, train Rank-64 all-linear LoRA
     (rx_r13_lora.safetensors) on RX 9060 XT with ROCm-safe B=1 microbatching, fetch adapter + receipt,
     verify RX 9060 XT GPU health, and clean temporary Node1 shards.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
R13 = HERE.parent
WORK = R13.parent
REPO = WORK / "publish-orrery" / "repository"
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from transformers import PreTrainedTokenizerFast  # noqa: E402
from orrery.posttrain_code import configure_chat_tokenizer, encode_conversation, encode_pair  # noqa: E402
from orrery.tool_protocol import parse_action  # noqa: E402

REMOTE_ROOT = r"C:\NewBuild\workspaces\orrery-ensemble-r06\orrery-round13-node"
REMOTE_R12 = r"C:\NewBuild\workspaces\orrery-ensemble-r06\orrery-round12-node"
REMOTE_PY = r"C:\rocmbench\venv\Scripts\python.exe"
OPTIONS = ["-o", "BatchMode=yes", "-o", "IdentitiesOnly=yes", "-o", "StrictHostKeyChecking=yes"]
SSH_OPTS = [*OPTIONS, "-o", "ConnectTimeout=15", "-o", "ServerAliveInterval=20"]


def run_remote_ps(script: str, timeout: int = 1800) -> str:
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


def prepare_node1_sft_payload(out_path: Path, tok_dir: Path, max_train: int = 1600, max_dev: int = 160) -> dict:
    tok = configure_chat_tokenizer(PreTrainedTokenizerFast.from_pretrained(tok_dir, local_files_only=True), True)
    rng = random.Random(13906)

    def _encode_file(p: Path, is_train: bool):
        buckets: dict[str, list[dict]] = {"synth": [], "mt": [], "se": [], "other": []}
        with p.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                fmt = r.get("target_format", "tool")
                is_tool = fmt == "tool"
                try:
                    if "messages" in r:
                        item = encode_conversation(tok, r["messages"], r["response"], 1024, tool_mode=is_tool)
                    else:
                        item = encode_pair(tok, r["prompt"], r["response"], 1024, tool_mode=is_tool)
                except Exception:
                    continue
                if item is None:
                    continue
                first = next(i for i, x in enumerate(item["labels"]) if x != -100)
                entry = {
                    "id": r.get("id", ""),
                    "category": r.get("category", ""),
                    "stage": r.get("stage", ""),
                    "input_ids": item["input_ids"],
                    "labels": item["labels"],
                    "answer_start": first,
                }
                cat = str(r.get("category", ""))
                if cat == "python_synthesis":
                    buckets["synth"].append(entry)
                elif cat.startswith("mt_"):
                    buckets["mt"].append(entry)
                elif not cat.startswith("qa_"):
                    buckets["se"].append(entry)
                else:
                    buckets["other"].append(entry)
        for lst in buckets.values():
            rng.shuffle(lst)
        if is_train:
            picked = buckets["synth"][:650] + buckets["mt"][:550] + buckets["se"][:300] + buckets["other"][:100]
            rng.shuffle(picked)
            return picked[:max_train]
        picked = buckets["synth"][:45] + buckets["mt"][:55] + buckets["se"][:40] + buckets["other"][:20]
        return picked[:max_dev]

    train_items = _encode_file(R13 / "data/sft_mix/train.jsonl", True)
    dev_items = _encode_file(R13 / "data/sft_mix/dev.jsonl", False)
    payload = {"train": train_items, "dev": dev_items, "pad_token_id": int(tok.pad_token_id)}
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload), encoding="utf-8")
    return {"train_count": len(train_items), "dev_count": len(dev_items)}


def write_remote_scripts(local_stage_dir: Path) -> tuple[Path, Path]:
    local_stage_dir.mkdir(parents=True, exist_ok=True)

    # 1. Ablation v2 wrapper reusing R12 run_ablation.py with patched orrery_delta_v2!
    ablation_v2 = local_stage_dir / "run_ablation_v2.py"
    ablation_v2.write_text(
        r'''"""Run arm4_delta_v2 (300 steps) using Orrery-Delta v2 on Node1 RX 9060 XT."""
from __future__ import annotations
import importlib.util
import json
import os
from pathlib import Path
import sys
import time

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
import orrery  # from HERE/orrery (Orrery-Delta v2!)

spec = importlib.util.spec_from_file_location("r12_run_ablation", R12_ABL_DIR / "run_ablation.py")
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

# Verify patched Delta v2 is imported!
from orrery.configuration_orrery import OrreryConfig
test_cfg = OrreryConfig()
assert hasattr(test_cfg, "delta_suppress_context_repeats") and test_cfg.delta_suppress_context_repeats is False
assert hasattr(test_cfg, "mc_min_margin") and abs(test_cfg.mc_min_margin - 0.03) < 1e-6

out_path = HERE / "ABLATION-V2-RESULT.json"
sys.argv = [
    "run_ablation.py",
    "--data", str(R12_ABL_DIR / "job_c_data.json"),
    "--tokenizer", str(HERE / "selected-1b"),
    "--out", str(out_path),
    "--scale", "s135m",
    "--steps", "300",
    "--lr", "3e-4",
    "--seed", "120203",
    "--arms", "arm4_delta",
]
mod.main()
payload = json.loads(out_path.read_text(encoding="utf-8"))
payload["schema"] = "orrery-r13-ablation-v2-v1"
payload["delta_v2_config"] = {
    "delta_suppress_context_repeats": test_cfg.delta_suppress_context_repeats,
    "mc_min_margin": test_cfg.mc_min_margin,
    "mc_uncertainty_threshold": test_cfg.mc_uncertainty_threshold,
}
out_path.write_text(json.dumps(payload, indent=2, default=str) + "\n", encoding="utf-8")
if not payload.get("completed"):
    raise RuntimeError(f"arm4_delta_v2 failed: {payload.get('error')}")
res = payload["arms"]["arm4_delta"]
print(json.dumps({"arm4_delta_v2_ce": res["heldout_overall_ce"], "mc_lookahead": res.get("mc_lookahead_eval_k4")}), flush=True)
''',
        encoding="utf-8",
        newline="\n",
    )

    # 2. Rank-64 all-linear specialist LoRA on selected-1b (RX 9060 XT B=1 ROCm-safe)
    rx_lora = local_stage_dir / "train_rx_lora.py"
    rx_lora.write_text(
        r'''"""Train Rank-64 all-linear LoRA on RX 9060 XT (B=1 ROCm-safe microbatching)."""
from __future__ import annotations
import json
import math
import os
from pathlib import Path
import random
import sys
import time

os.environ.update(
    HIP_VISIBLE_DEVICES="1",
    OMP_NUM_THREADS="2",
    MKL_NUM_THREADS="2",
    OPENBLAS_NUM_THREADS="2",
    HF_HUB_OFFLINE="1",
    TOKENIZERS_PARALLELISM="false",
)

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import save_file
from orrery.modeling_orrery import OrreryForCausalLM, set_attention_backend

TARGET_PROJECTIONS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


class LowRankAdapter(nn.Module):
    def __init__(self, base: nn.Linear, rank: int = 64):
        super().__init__()
        self.in_features, self.out_features = base.in_features, base.out_features
        self.weight, self.bias = base.weight, base.bias
        self.lora_A = nn.Parameter(torch.empty(rank, self.in_features, device=base.weight.device, dtype=torch.float32))
        self.lora_B = nn.Parameter(torch.zeros(self.out_features, rank, device=base.weight.device, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        self.rank = rank
        self.scale = 1.0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base = F.linear(x, self.weight, self.bias)
        delta = F.linear(F.linear(x, self.lora_A.to(x.dtype)), self.lora_B.to(x.dtype))
        return base + delta.to(base.dtype) * self.scale


def eval_dev(model, dev_items, cap: float, device: torch.device) -> float:
    was_train = model.training
    model.eval()
    nll_sum = 0.0
    tok_sum = 0
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
        for r in dev_items:
            ids = torch.tensor([r["input_ids"]], dtype=torch.long, device=device)
            first = int(r["answer_start"])
            h = model.model(input_ids=ids, use_cache=False).last_hidden_state[0, first - 1 : -1]
            logits = F.linear(h, model.lm_head.weight).float()
            if cap > 0:
                logits = cap * torch.tanh(logits / cap)
            targets = ids[0, first:]
            nll_sum += float(F.cross_entropy(logits, targets, reduction="sum").item())
            tok_sum += int(targets.numel())
    model.train(was_train)
    return round(nll_sum / max(1, tok_sum), 5)


def main() -> None:
    t0 = time.monotonic()
    rng = random.Random(13907)
    torch.manual_seed(13907)
    torch.cuda.manual_seed_all(13907)

    model_dir = HERE / "selected-1b"
    payload = json.loads((HERE / "node1_sft_data.json").read_text(encoding="utf-8"))
    train_items = payload["train"]
    dev_items = payload["dev"]

    device = torch.device("cuda")
    model = OrreryForCausalLM.from_pretrained(model_dir, local_files_only=True, dtype=torch.float32).to(device)
    model.tie_weights()
    model.requires_grad_(False)
    set_attention_backend(model, "auto")
    cap = float(model.config.logit_softcap)
    assert abs(cap - 30.0) < 1e-6

    rank = 64
    wrapped = 0
    for name, layer in list(model.named_modules()):
        if name.startswith("model.trunk.") and name.rsplit(".", 1)[-1] in TARGET_PROJECTIONS and isinstance(layer, nn.Linear):
            owner, leaf = name.rsplit(".", 1)
            setattr(model.get_submodule(owner), leaf, LowRankAdapter(layer, rank=rank))
            wrapped += 1
    assert wrapped == 140, f"Expected 140 wrapped layers, got {wrapped}"
    params = {n: p for n, p in model.named_parameters() if p.requires_grad}
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    lr = 2.0e-5
    grad_accum = 8
    target_steps = 300
    max_minutes = 14.0
    opt = torch.optim.AdamW(list(params.values()), lr=lr, betas=(0.9, 0.95), weight_decay=0.02)

    base_ce = eval_dev(model, dev_items, cap, device)
    print(json.dumps({"rx_stage": "baseline", "dev_ce": base_ce, "wrapped": wrapped}), flush=True)

    torch.cuda.reset_peak_memory_stats()
    warmup = 24
    last_step = 0
    curve = []
    recent = []
    for step in range(1, target_steps + 1):
        if (time.monotonic() - t0) / 60.0 >= max_minutes:
            break
        lr_mult = (step / warmup) if step <= warmup else (0.10 + 0.90 * 0.5 * (1.0 + math.cos(math.pi * (step - warmup) / max(1, target_steps - warmup))))
        opt.param_groups[0]["lr"] = lr * lr_mult
        model.train()
        opt.zero_grad(set_to_none=True)
        step_loss = 0.0
        for _ in range(grad_accum):
            r = rng.choice(train_items)
            ids = torch.tensor([r["input_ids"]], dtype=torch.long, device=device)
            first = int(r["answer_start"])
            with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
                h = model.model(input_ids=ids, use_cache=False).last_hidden_state[0, first - 1 : -1]
                logits = F.linear(h, model.lm_head.weight).float()
                if cap > 0:
                    logits = cap * torch.tanh(logits / cap)
                loss = F.cross_entropy(logits, ids[0, first:]) / float(grad_accum)
            loss.backward()
            step_loss += float(loss.detach().item())
        gnorm = float(torch.nn.utils.clip_grad_norm_(list(params.values()), 1.0, error_if_nonfinite=True))
        opt.step()
        last_step = step
        recent.append(step_loss)
        if step == 1 or step % 50 == 0:
            row = {
                "step": step,
                "loss": round(sum(recent) / len(recent), 4),
                "grad_norm": round(gnorm, 3),
                "elapsed_s": round(time.monotonic() - t0, 1),
            }
            recent.clear()
            if step % 100 == 0:
                row["dev_ce"] = eval_dev(model, dev_items, cap, device)
            curve.append(row)
            print(json.dumps(row), flush=True)

    opt.zero_grad(set_to_none=True)
    final_ce = eval_dev(model, dev_items, cap, device)
    lora_path = HERE / "rx_r13_lora.safetensors"
    save_file({n: p.detach().cpu().contiguous() for n, p in params.items()}, str(lora_path), metadata={"format": "pt", "rank": "64"})
    receipt = {
        "schema": "orrery-r13-rx-lora-receipt-v1",
        "rank": rank,
        "scale": 1.0,
        "wrapped": wrapped,
        "tensors": len(params),
        "trainable_params": sum(p.numel() for p in params.values()),
        "steps": last_step,
        "baseline_dev_ce": base_ce,
        "final_dev_ce": final_ce,
        "elapsed_seconds": round(time.monotonic() - t0, 2),
        "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
        "curve": curve,
    }
    (HERE / "RX-R13-RECEIPT.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"rx_stage": "done", "baseline_dev_ce": base_ce, "final_dev_ce": final_ce}), flush=True)


if __name__ == "__main__":
    main()
''',
        encoding="utf-8",
        newline="\n",
    )
    return ablation_v2, rx_lora


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-upload", action="store_true")
    args = ap.parse_args()

    t0 = time.monotonic()
    out_dir = R13 / "node1"
    stage_dir = out_dir / "_upload_stage"
    model_src = WORK / "orrery-round12/rtx/selected-1b"

    print("[Node1] Checking GPU health...", flush=True)
    health = check_node1_health()
    print("[Node1] Health OK:", json.dumps(health), flush=True)

    ablation_v2_py, rx_lora_py = write_remote_scripts(stage_dir)
    if not args.skip_upload:
        # Prepare local SFT payload & remote runner scripts
        sft_payload_path = stage_dir / "node1_sft_data.json"
        sft_info = prepare_node1_sft_payload(sft_payload_path, model_src)
        print("[Node1] Prepared SFT payload:", json.dumps(sft_info), flush=True)

        # Create remote workspace & orrery package
        run_remote_ps(rf"""
New-Item -ItemType Directory -Force -Path '{REMOTE_ROOT}\orrery' | Out-Null
New-Item -ItemType Directory -Force -Path '{REMOTE_ROOT}\selected-1b' | Out-Null
""")

        orrery_files = sorted(f for f in (REPO / "orrery").glob("*.py") if f.is_file())
        scp_to_node(orrery_files, REMOTE_ROOT + r"\orrery")
        scp_to_node([ablation_v2_py, rx_lora_py, sft_payload_path], REMOTE_ROOT)

        # Upload selected-1b shards in clean batches
        model_files = sorted(f for f in model_src.iterdir() if f.is_file())
        print(f"[Node1] Uploading {len(model_files)} selected-1b files over 10.77.0.2...", flush=True)
        for i in range(0, len(model_files), 8):
            scp_to_node(model_files[i : i + 8], REMOTE_ROOT + r"\selected-1b", timeout=600)
    else:
        scp_to_node([ablation_v2_py, rx_lora_py], REMOTE_ROOT)

    # Run Job 1: arm4_delta_v2 (300 steps s135m ablation)
    print("[Node1] Running Job 1: arm4_delta_v2 (300 steps)...", flush=True)
    out1 = run_remote_ps(rf"""
$env:HIP_VISIBLE_DEVICES = '1'
Set-Location '{REMOTE_ROOT}'
& '{REMOTE_PY}' -u '{REMOTE_ROOT}\run_ablation_v2.py'
if ($LASTEXITCODE -ne 0) {{ throw "run_ablation_v2 exited with $LASTEXITCODE" }}
""", timeout=900)
    print(out1[-1200:], flush=True)
    scp_from_node(REMOTE_ROOT + r"\ABLATION-V2-RESULT.json", out_dir / "ABLATION-V2-RESULT.json")

    # Run Job 2: rx_r13_lora Rank-64 all-linear specialist
    print("[Node1] Running Job 2: rx_r13_lora Rank-64 (<= 14 min)...", flush=True)
    out2 = run_remote_ps(rf"""
$env:HIP_VISIBLE_DEVICES = '1'
Set-Location '{REMOTE_ROOT}'
& '{REMOTE_PY}' -u '{REMOTE_ROOT}\train_rx_lora.py'
if ($LASTEXITCODE -ne 0) {{ throw "train_rx_lora exited with $LASTEXITCODE" }}
""", timeout=1200)
    print(out2[-1200:], flush=True)
    scp_from_node(REMOTE_ROOT + r"\rx_r13_lora.safetensors", out_dir / "rx_r13_lora.safetensors")
    scp_from_node(REMOTE_ROOT + r"\RX-R13-RECEIPT.json", out_dir / "RX-R13-RECEIPT.json")

    # Clean large uploaded selected-1b shards on Node1 & verify GPU healthy
    run_remote_ps(rf"""
Remove-Item -LiteralPath '{REMOTE_ROOT}\selected-1b' -Recurse -Force -ErrorAction SilentlyContinue
""")
    post_health = check_node1_health()
    print(json.dumps({
        "node1_wave1_done": True,
        "elapsed_seconds": round(time.monotonic() - t0, 1),
        "post_health_vram_free_gb": round(post_health["vram"]["free"] / (1024**3), 2),
        "ablation_v2_file": str(out_dir / "ABLATION-V2-RESULT.json"),
        "rx_lora_file": str(out_dir / "rx_r13_lora.safetensors"),
    }, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
