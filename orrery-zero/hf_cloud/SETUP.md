# Orrery-Zero Hugging Face Pro Cloud Burst Setup (`hf_cloud`)

Turnkey guide for running **single-GPU** Orrery-Zero training bursts on Hugging Face Jobs using `orrery_cloud_train.py` (bootstrapping `orrery/train_lm.py`) and `hf_jobs_burst.py`.

## 1. Three-Step Account, Token & Billing Setup

1. **Confirm HF Pro & Jobs Billing:**
   - Ensure your Hugging Face account has **HF Pro** active (`$2.00/mo` included inference/Jobs credits; current active credit ceiling `--credit-cap-usd 1.77` by default after `$0.23` used, max `38.6m` on `rtx-pro-6000`) and a payment method configured under `https://huggingface.co/settings/billing` before running bursts above your active credit cap (override with `--credit-cap-usd` or `--force-high-cost`).
   - Wait to fund paid bursts until `preflight --run-checks` (`T3`) and `--calibrate-minutes` (`B6`) receipts are generated on hardware.
2. **Create a Scoped Fine-Grained Token:**
   - Go to `https://huggingface.co/settings/tokens` and create a token with **Read** + **Write** access to your personal repos and **Jobs** permissions (never commit tokens into git or pass raw tokens in job `env` or CLI args).
3. **Authenticate Locally in PowerShell:**
   ```powershell
   $env:HF_TOKEN = "hf_YOUR_TOKEN_HERE"
   # OR store persistently in ~/.cache/huggingface/token via:
   & "$env:USERPROFILE\Desktop\astra_construct0\.venv-cuda\Scripts\hf.exe" auth login   # path to hf.exe in your venv
   ```

## 2. Flavor & Honest FLOP-Grounded Budget Quick Reference

Recommended default flavor: **`rtx-pro-6000`** (`$2.75/hr`, `23 vCPU`, `256 GB RAM`, `96 GB GDDR7 VRAM`).
- **`free-credit-smoke`** uses `zero-core-smoke-60m` (`39.33M` dense-GQA core) on `rtx-pro-6000` for `35m` (`$1.6042 <= $1.77` remaining Pro credit cap).
- **FLOP-grounded throughput projection (`[PROJECTED until calibrated via --calibrate-minutes]`):** training costs ~`6 x active_params` FLOPs/token; scaling from the RTX 5070 Ti `4.4k-5.4k tok/s` measurement (`~35 TFLOPS` on bare 1B), one `rtx-pro-6000` (`~2.4-2.7x` 5070 Ti) yields roughly **`12-15k tok/s`** at 1B class. Ten hours (`$27.50`) buys **`~0.43-0.54B tokens`** (NOT `2-3.5B` tokens), so target a `<= 350M` core (`zero-core-350m-gqa`, e.g. `20+ tokens/param` budget discipline) rather than an undertrained `1.5B` run. Multi-GPU (`2x`/`4x`/`8x`) profiles stay disabled until verified on real multi-GPU hardware. All `19` HF hardware flavors remain priced in `hf_jobs_burst.py` (`GPU_BURST_CATALOG`).

## 3. Copy-Paste PowerShell Workflow

Set convenience paths once per PowerShell session:

```powershell
$PY = "$env:USERPROFILE\Desktop\astra_construct0\.venv-cuda\Scripts\python.exe"   # your CUDA venv's python.exe
$REPO = "<path-to-your-checkout>\publish-orrery\repository"
$WORK = "<path-to-your-working-folder>"
$USER = "YOUR_HF_USERNAME"
Set-Location $REPO
```

### Step A — `preflight` (Auth, `hf_xet`, Decontamination Proof, Pricing & Optional `--run-checks`)

```powershell
# Metadata + auth + pricing inspection:
& $PY orrery-zero/hf_cloud/orrery_cloud_train.py preflight

# Full 6-gate T3 verification (init CE, 1-batch overfit CE<0.05, grad norms, resume<=1e-5, tok/s, held-out eval):
& $PY orrery-zero/hf_cloud/orrery_cloud_train.py preflight --run-checks --preset zero-core-smoke-60m --device cuda
```

### Step B — `stage` (Dry-Run First; Verified Tokenizer + Manifest SHA-256 Required)

```powershell
# 1. Dry-run (default): verifies proof (blocked_hits == 0) AND tokenizer SHA-256 == manifest.json
& $PY orrery-zero/hf_cloud/orrery_cloud_train.py stage `
  --staging-repo "$USER/orrery-zero-staging" `
  --checkpoint-repo "$USER/orrery-zero-checkpoints" `
  --data-dir "$WORK\orrery-zero\pretrain_shards" `
  --tokenizer "$WORK\orrery-zero\tokenizer\tok32k_code_v2"

# 2. Execute private staging upload (requires HF auth)
& $PY orrery-zero/hf_cloud/orrery_cloud_train.py stage `
  --staging-repo "$USER/orrery-zero-staging" `
  --checkpoint-repo "$USER/orrery-zero-checkpoints" `
  --data-dir "$WORK\orrery-zero\pretrain_shards" `
  --tokenizer "$WORK\orrery-zero\tokenizer\tok32k_code_v2" `
  --execute
```

### Step C — `launch` (Dry-Run Default, Calibration & LR Sweep, Then `--execute`)

```powershell
# 1. Quick profile dry-run (35m RTX PRO 6000 on zero-core-smoke-60m = $1.6042 <= $1.77 default cap)
& $PY orrery-zero/hf_cloud/orrery_cloud_train.py launch --profile free-credit-smoke

# 2. 5-minute calibration burst + LR sweep (records measured tok/s, tokens/$, implied TFLOPS receipt)
& $PY orrery-zero/hf_cloud/orrery_cloud_train.py launch `
  --staging-repo "$USER/orrery-zero-staging" `
  --checkpoint-repo "$USER/orrery-zero-checkpoints" `
  --profile core-150m-gqa `
  --calibrate-minutes 5 `
  --lr-sweep `
  --job-token-env ORRERY_JOB_HF_TOKEN `
  --execute
```

`--execute` refuses unless the job gets a credential decision. Pass `--job-token-env NAME` (the name of an environment variable holding a fine-grained token: read on the staging repo, read and write on the checkpoint repo) so the container never sees your login token. Before the ledger entry and the submit, the launcher checks that the checkpoint repo exists and is private, with both your login token and the job token (read access only; write access cannot be probed cheaply and is checked by the job's first upload). `--allow-owner-token-in-job` instead hands the job your login token as `HF_TOKEN` (it can write to every repo you own and start paid jobs); use it only when you accept that. The first burst of a run, when the checkpoint repo does not exist yet, needs `--fresh-run`; later bursts refuse a missing checkpoint repo as a likely typo. On that first burst there is nothing to read yet, so the job token's ability to create the checkpoint repo is not probed: if it cannot, the job fails at its first upload. The launcher also refuses a `--job-token-env` token identical to your login token (pass `--allow-owner-token-in-job` to accept that) and checks that the job token can read the staging dataset repo.

### Step C2 - 1B calibration on `h200` / `rtx-pro-6000` (D1 recipe, shard subset, spend ledger)

```powershell
# Stage the first 20 train shards (+ val, tokenizer, derived manifest). The proof must be bound to the data
# (data_manifest_sha256 equal to the source manifest SHA-256, or per-file SHA-256 entries covering every shard).
# With no bound proof, a throughput-only calibration may use --calibration-no-proof (bundle marked not-attested).
& $PY orrery-zero/hf_cloud/orrery_cloud_train.py stage `
  --staging-repo "$USER/orrery-zero-calib-staging" --data-dir $DATA --tokenizer $TOK `
  --max-train-shards 20 --calibration-no-proof

# 12 minute job, 5 minute measured window, microbatch 4 x accum 4 (32k tokens/step), no --compile, fresh repos.
& $PY orrery-zero/hf_cloud/orrery_cloud_train.py launch --profile core-1b-gqa --preset zero-core-1b-gqa `
  --flavor h200 --max-minutes 12 --calibrate-minutes 5 --no-compile --recipe d1 --total-tokens 100000000 `
  --staging-repo "$USER/orrery-zero-calib-staging" --checkpoint-repo "$USER/orrery-zero-calib-ckpt-h200-<run id>"
```

- A calibration (`--calibrate-minutes`) never resumes, saves no training state, uploads no weights and no `latest.json`. It runs `train_lm` with `--no-final-save` (allowed only with `--max-seconds`), so no release weights and no deadline/signal state are written locally either, prints one `ORRERY_CALIBRATION_RECEIPT {...}` line when training stops, then uploads only the small receipts. If less than min(120 s, the requested window) of clock is left when the worker is ready, it prints a receipt with `"insufficient_window": true` and exits at once. Without `--staging-repo`/`--checkpoint-repo` it uses `<ns>/orrery-zero-calib-staging` and `<ns>/orrery-zero-calib-ckpt-<flavor>-<UTC run id>`, and refuses a checkpoint repo that already holds files (a read-only list call).
- Data floor: pass `--calibration-data-dir $DATA` (and the same `--max-train-shards`) to `launch`. Its staged train tokens must reach 300k tok/s x window (90M for 5 minutes, i.e. at least 12 of the clean v2 shards) or the launch is refused in dry-run and `--execute`; `--execute` without the data dir is refused too. `--allow-epochs` accepts a smaller set. The calibration worker always passes `--allow-epochs` to `train_lm`, so a window never dies on `EpochWrapError`. `--calibrate-minutes` must be a positive finite number.
- The measured window starts when the worker starts. The job timeout stays the money cap; the training clock stops 90 s before it.
- `--max-train-shards N` writes a derived `data/manifest.json` (kept shards, recomputed train token count and doc range, a `subset` record with the source manifest SHA-256; the 2M-entry `training_repositories` list is replaced by a digest and count). Held-out `*.jsonl` files are not staged in subset mode. The worker downloads only the files the manifest lists, plus code, tokenizer and proof. For a subset, the worker trusts the derived manifest's own `subset.source_manifest_sha256` (it cannot see the source manifest) and still hashes every staged shard.
- `--recipe d1` pins `--normuon --normuon-beta2=0.95 --attn-value-residual --intra-doc-mask --doc-shuffle`, `--muon-lr 0.001 --lr 6e-4 --seq-len 2048 --warmup 20`, and refuses a different explicit value for any of those four. `--train-flag=--grad-checkpoint` / `--train-flag=--no-batched-ns` add allowlisted flags (see `TRAIN_FLAG_ALLOWLIST`); anything else is refused by the controller and again by the worker.
- The calibration receipt records tokens/s, warm tokens/s, peak VRAM (allocated/reserved), the recipe, the train flags and the decontamination status.
- `launch` keeps a local spend ledger outside the repo (default `<work root>/orrery-zero/hf_cloud_state/hf_jobs_spend_ledger.json`, or `--spend-ledger`, or `ORRERY_HF_SPEND_LEDGER`, which prints a warning). The work root is `ORRERY_WORK_ROOT` or the folder that contains `publish-orrery`. A pending entry is written before the job is submitted and counts even if the submit raises; a lock file guards check, write and submit, and a malformed ledger or a held lock refuses the launch (remove a stale `.lock` by hand). A launch whose estimate plus recorded spend exceeds `--credit-cap-usd` is refused. `--force-high-cost` bypasses only the per-job checks; the cumulative cap needs `--override-cumulative-cap`. Every launch result prints the ledger path. `--execute` is refused while `ORRERY_HF_SPEND_LEDGER` is set unless `--spend-ledger-override` is passed. `reconcile [--spend-ledger P]` lists jobs (read-only), marks pending entries with their job id and stage, and never deletes an entry or lowers recorded spend.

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

Uses your HF Pro `40m/day` free ZeroGPU quota (default `--max-daily-minutes 30.0` cap with rolling-24h ledger tracking at `WORK/orrery-zero/hf_cloud_state/zerogpu_ledger.json`) against a deployed `space_zerogpu` Space (`run_v3_batch` / `score_v3_batch`). Every burst is charged `(lease + 60 s) x 2.0` (the 60 s covers quota that HF may bill while a call waits for a GPU) and sent with a `not_after` deadline that the Space's server-side gate (`_check_gate`) enforces; redeploy the Space (it must report `gate >= 1` on `/zerogpu_meta`) before running `--execute`. Record usage made elsewhere (browser, other Spaces) with `zerogpu_bench.py ledger add --seconds N`. Browser use of the Studio tab is not in the ledger (its endpoint is UI-only, `api_name=False`, and carries no deadline gate), so log it with `ledger add`:

```powershell
# 1. Dry-run (default): checks daily 30m quota & planned <=60-75s ZeroGPU bursts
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
