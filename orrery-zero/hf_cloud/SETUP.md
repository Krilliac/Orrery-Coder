# Orrery-Zero Hugging Face Pro Cloud Burst Setup (`hf_cloud`)

Turnkey guide for running Orrery-Zero training bursts on Hugging Face Jobs (including `rtx-pro-6000` 96 GB GDDR7 Blackwell and `1x`–`8x` multi-GPU DDP) using `orrery_cloud_train.py` and `hf_jobs_burst.py`.

## 1. Three-Step Account, Token & Billing Setup

1. **Confirm HF Pro & Jobs Billing:**
   - Ensure your Hugging Face account has **HF Pro** active (`$2.00/mo` included inference/Jobs credits; current active credit ceiling `--credit-cap-usd 1.77` by default after `$0.23` used, max `38.6m` on `rtx-pro-6000`) and a payment method configured under `https://huggingface.co/settings/billing` before running bursts above your active credit cap (override with `--credit-cap-usd` or `--force-high-cost`).
2. **Create a Scoped Fine-Grained Token:**
   - Go to `https://huggingface.co/settings/tokens` and create a token with **Read** + **Write** access to your personal repos and **Jobs** permissions (never commit tokens into git or pass raw tokens in job `env` or CLI args).
3. **Authenticate Locally in PowerShell:**
   ```powershell
   $env:HF_TOKEN = "hf_YOUR_TOKEN_HERE"
   # OR store persistently in ~/.cache/huggingface/token via:
   C:\Users\Nathan\Desktop\astra_construct0\.venv-cuda\Scripts\hf.exe auth login
   ```

## 2. Flavor & Budget Quick Reference

Recommended default flavor: **`rtx-pro-6000`** (`$2.75/hr`, `23 vCPU`, `256 GB RAM`, `96 GB GDDR7 VRAM`).
The `free-credit-smoke` profile defaults to `rtx-pro-6000` for `35m` (`$1.6042`, staying safely within the default `$1.77` remaining Pro credit ceiling out of `$2.00/mo`; raise via `--credit-cap-usd <usd>`). All `19` live HF flavors are defined in `hf_jobs_burst.py` (`GPU_BURST_CATALOG`).

## 3. Copy-Paste PowerShell Workflow

Set convenience paths once per PowerShell session:

```powershell
$PY = "C:\Users\Nathan\Desktop\astra_construct0\.venv-cuda\Scripts\python.exe"
$REPO = "C:\Users\Nathan\Documents\Codex\2026-12-01\https-chatgpt-com-share-6b0f0f01-e980\publish-orrery\repository"
$WORK = "C:\Users\Nathan\Documents\Codex\2026-12-01\https-chatgpt-com-share-6b0f0f01-e980"
$USER = "YOUR_HF_USERNAME"
Set-Location $REPO
```

### Step A — `preflight` (Auth, `hf_xet`, Decontamination Proof & Pricing)

```powershell
& $PY orrery-zero/hf_cloud/orrery_cloud_train.py preflight
```

### Step B — `stage` (Dry-Run First, Then Upload Private Bundle)

```powershell
# 1. Dry-run (default): verifies DECONTAMINATION-PROOF-ZERO.json (blocked_hits == 0)
& $PY orrery-zero/hf_cloud/orrery_cloud_train.py stage `
  --staging-repo "$USER/orrery-zero-staging" `
  --checkpoint-repo "$USER/orrery-zero-checkpoints" `
  --data-dir "$WORK\orrery-zero\data" `
  --tokenizer "$WORK\orrery-round12\rtx\selected-1b\tokenizer.json"

# 2. Execute private staging upload (requires HF auth)
& $PY orrery-zero/hf_cloud/orrery_cloud_train.py stage `
  --staging-repo "$USER/orrery-zero-staging" `
  --checkpoint-repo "$USER/orrery-zero-checkpoints" `
  --data-dir "$WORK\orrery-zero\data" `
  --tokenizer "$WORK\orrery-round12\rtx\selected-1b\tokenizer.json" `
  --execute
```

### Step C — `launch` (Dry-Run Default, Then `--execute`)

```powershell
# 1. Quick profile dry-run (35m RTX PRO 6000 = $1.6042 <= $1.77 default remaining Pro credit cap)
& $PY orrery-zero/hf_cloud/orrery_cloud_train.py launch --profile free-credit-smoke

# 1b. Explicit staging/checkpoint dry-run
& $PY orrery-zero/hf_cloud/orrery_cloud_train.py launch `
  --staging-repo "$USER/orrery-zero-staging" `
  --checkpoint-repo "$USER/orrery-zero-checkpoints" `
  --profile free-credit-smoke `
  --steps 200

# 2. Submit job to HF Jobs (passes HF_TOKEN securely in-memory via secrets={...})
& $PY orrery-zero/hf_cloud/orrery_cloud_train.py launch `
  --staging-repo "$USER/orrery-zero-staging" `
  --checkpoint-repo "$USER/orrery-zero-checkpoints" `
  --profile free-credit-smoke `
  --steps 200 `
  --execute

# Optional high-cost multi-GPU override (e.g. 2x RTX PRO 6000 for 4.5B/9B bursts):
& $PY orrery-zero/hf_cloud/orrery_cloud_train.py launch `
  --staging-repo "$USER/orrery-zero-staging" `
  --checkpoint-repo "$USER/orrery-zero-checkpoints" `
  --profile max-9b-fp8 `
  --flavor rtx-pro-6000x2 `
  --max-minutes 60 `
  --force-high-cost `
  --execute
```

### Step D — `status`, `logs`, `cancel`, `pull`

```powershell
# List active/recent orrery-zero jobs (or pass --job-id <id>)
& $PY orrery-zero/hf_cloud/orrery_cloud_train.py status

# Tail live container logs (any hf_* tokens are automatically redacted)
& $PY orrery-zero/hf_cloud/orrery_cloud_train.py logs --job-id <JOB_ID> --tail 100 --follow

# Cancel a job early if needed
& $PY orrery-zero/hf_cloud/orrery_cloud_train.py cancel --job-id <JOB_ID>

# Pull trained weights + CLOUD-TRAIN-RECEIPT.json OUTSIDE REPO under WORK/orrery-zero/checkpoints/
& $PY orrery-zero/hf_cloud/orrery_cloud_train.py pull `
  --checkpoint-repo "$USER/orrery-zero-checkpoints" `
  --run-name rtx-pro-6000-smoke
```

## 4. Daily `$0-GPU` ZeroGPU Space Harvest (`zerogpu_daily_harvest.py`)

Uses your HF Pro `40m/day` free ZeroGPU quota (default `--max-daily-minutes 36.0` cap with UTC ledger tracking at `WORK/orrery-zero/hf_cloud_state/zerogpu_ledger.json`) against a deployed `space_zerogpu` Space (`run_v3_batch` / `score_v3_batch`):

```powershell
# 1. Dry-run (default): checks daily 36m quota & planned <=60-75s ZeroGPU bursts
& $PY orrery-zero/hf_cloud/zerogpu_daily_harvest.py `
  --space-id "$USER/orrery-zero-studio" `
  --model-repo-id "$USER/orrery-zero-checkpoints" `
  --mode rollouts `
  --input-jsonl "$WORK\orrery-zero\data\rl_pools\se_pool.jsonl"

# 2. Execute rollouts -> local CPU WasiJudgePool grading -> DPO + critic JSONL under WORK/orrery-zero/harvest/
& $PY orrery-zero/hf_cloud/zerogpu_daily_harvest.py `
  --space-id "$USER/orrery-zero-studio" `
  --model-repo-id "$USER/orrery-zero-checkpoints" `
  --mode rollouts `
  --input-jsonl "$WORK\orrery-zero\data\rl_pools\se_pool.jsonl" `
  --k 4 `
  --execute

# 3. Document perplexity/quality filtering (`score` mode)
& $PY orrery-zero/hf_cloud/zerogpu_daily_harvest.py `
  --space-id "$USER/orrery-zero-studio" `
  --model-repo-id "$USER/orrery-zero-checkpoints" `
  --mode score `
  --input-jsonl "$WORK\orrery-zero\data\raw_docs.jsonl" `
  --execute
```
