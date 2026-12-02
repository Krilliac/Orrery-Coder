#!/bin/bash
# Supervised long run with automatic resume.
# usage: supervise.sh NAME train_lm-args...
#   env: WT       frozen code worktree (default astra_wt/orrery-exp2 @91a7421f)
#        RETRIES  max relaunches after a failure (default 6)
#        STATE_EVERY  save a resumable training state every N optimizer steps (default 1000)
#        PY       interpreter (default the .venv-cuda python)
#        VERIFY_FIRST  --verify-data mode for the first attempt (default cached; 'full' re-hashes every
#                 shard once). Resumes always use 'cached' so a retry does not re-hash ~20 GB.
# Layout: exp_runs/NAME/{args.txt,log.txt,metrics.jsonl,gpu.csv,supervise.log,out/,DONE}
# First attempt starts a new run; every later attempt resumes from <out>/latest.json.
# If two consecutive attempts die without advancing the saved step, the next attempt switches
# --attn-backend to 'efficient' (P-22: a cuDNN SDPA failure is fatal in-process). If an attempt
# still makes no progress after that, the supervisor stops instead of looping.
W=C:/Users/Nathan/Desktop/astra_wt
WT=${WT:-$W/orrery-exp2}
RETRIES=${RETRIES:-6}
STATE_EVERY=${STATE_EVERY:-1000}
COMPILE=${COMPILE:-1}   # 0 only for CPU smoke tests
PY=${PY:-C:/Users/Nathan/Desktop/astra_construct0/.venv-cuda/Scripts/python.exe}
N=$1; shift
D=$W/exp_runs/$N
export PYTHONPATH=$WT PYTHONUNBUFFERED=1 PYTHONIOENCODING=utf-8 TRITON_DEFAULT_FP_FUSION=1

log() { echo "$(date '+%F %T') $*" | tee -a "$D/supervise.log"; }
saved_step() {  # newest saved step from latest.json (empty if none; '?' if the file exists but is unreadable)
  [ -f "$D/out/latest.json" ] || return 0
  "$PY" -I -c "import json,sys; d=json.load(open(sys.argv[1])); print(d.get('step') if d.get('step') is not None else '?')" "$D/out/latest.json" 2>/dev/null || echo '?'
}
# An unreadable latest.json must never restart from step 0: '?' still resumes with 'latest', and
# train_lm refuses loudly on an unusable latest.json, so the run stalls and stops instead.

if [ -f "$D/DONE" ]; then echo "skip $N (done)"; exit 0; fi
mkdir -p "$D"
if [ ! -f "$D/args.txt" ]; then
  echo "$@" > "$D/args.txt"
  echo "WT=$WT $(git -C "$WT" rev-parse HEAD 2>/dev/null) STATE_EVERY=$STATE_EVERY VERIFY_FIRST=${VERIFY_FIRST:-cached}" >> "$D/args.txt"
fi
nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used,power.draw,clocks.sm --format=csv,noheader -l 5 >> "$D/gpu.csv" 2>/dev/null &
SP=$!
trap 'kill $SP 2>/dev/null' EXIT

COMMON=(--data-dir $W/data/shards_v1 --tokenizer-dir $W/data/tok32k_v1 $( [ "$COMPILE" = 1 ] && echo --compile)
        --log-every 25 --save-state-every "$STATE_EVERY" --save-every-minutes 0 --keep-last 2 --skip-samples
        --metrics-jsonl "$D/metrics.jsonl" --out "$D/out")
attempt=0; stalls=0; fallback=0; last_saved=$(saved_step)
cd "$WT"
while :; do
  extra=()
  if [ -n "$last_saved" ]; then extra+=(--resume-state latest); else extra+=(--new-run); fi
  if [ $attempt -eq 0 ] && [ -z "$last_saved" ]; then extra+=(--verify-data "${VERIFY_FIRST:-cached}"); else extra+=(--verify-data cached); fi
  [ $fallback -eq 1 ] && extra+=(--attn-backend efficient)  # later flag wins in argparse
  log "attempt $attempt start (saved_step=${last_saved:-none} fallback=$fallback)"
  "$PY" -m orrery.train_lm "${COMMON[@]}" "$@" "${extra[@]}" >> "$D/log.txt" 2>&1
  RC=$?
  echo "exit=$RC" >> "$D/log.txt"
  if [ $RC -eq 0 ]; then touch "$D/DONE"; log "attempt $attempt finished OK"; break; fi
  now_saved=$(saved_step)
  log "attempt $attempt failed rc=$RC saved_step=${now_saved:-none} (was ${last_saved:-none})"
  if [ "$now_saved" = "$last_saved" ]; then stalls=$((stalls+1)); else stalls=0; fi
  if [ $stalls -ge 2 ] && [ $fallback -eq 0 ]; then fallback=1; stalls=0; log "no progress twice: switching to --attn-backend efficient"
  elif [ $stalls -ge 2 ]; then log "no progress after fallback: giving up"; exit 1; fi
  last_saved=$now_saved
  attempt=$((attempt+1))
  if [ $attempt -gt "$RETRIES" ]; then log "retry budget ($RETRIES) exhausted"; exit 1; fi
  sleep 60   # let the driver/GPU settle and other tenants release memory
done
find "$D/out" -name '*.safetensors' -size +50M -newer "$D/args.txt" -print >> "$D/supervise.log" 2>/dev/null
exit 0
