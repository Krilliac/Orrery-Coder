#!/bin/bash
# Orrery Stage 2: full import gate over the prefiltered Stack v3 shards (GCE startup script, CPU only).
# Design, costs and launch commands: orrery-zero/factory/import_external/docs/gcp_full_gate.md.
#
# One script, two roles (instance metadata "role"):
#   phase_a  this VM's share of the prefiltered files (size-balanced over vm-count VMs), split into row-group tasks run
#            by "parallel" gate-shards processes; each finished task is uploaded to gs://BUCKET/RUN/phase_a/<task>/out/
#            (DONE last). Then gs://BUCKET/RUN/vm/<index>.DONE (or .FAILED) and power off.
#   merge    every Phase A task output -> merge-shards (global Phase B/C) -> gs://BUCKET/RUN/family/, then
#            gs://BUCKET/RUN/merge.DONE (or merge.FAILED) and power off.
# Idempotent: a rerun after a spot preemption (STOP) or a restart resumes. Local journals resume a task mid-way; tasks
# already in the bucket are restored instead of recomputed; a merge already published is not redone.
#
# Metadata (required): role, bucket, run, revision. phase_a also: vm-index, vm-count.
# Metadata (optional): parallel (default: min(vCPUs, RAM GB / mem-per-worker-gb)), mem-per-worker-gb (default 5),
#   task-rows (20000), gate-args (extra gate flags, e.g. the --ack-anomaly pairs), expect-shards (8192),
#   v4 (gs:// dir of the v4 index; default gs://BUCKET/import_state/import_state_v4_rebuilt_2026-12-10/v4idx),
#   stats (default gs://BUCKET/stackv3_prefilter/job/stats.jsonl), inputs (default gs://BUCKET/stackv3_prefilter/out),
#   keep-running (1: do not power off at the end, for debugging).
set -uo pipefail
MD=http://metadata.google.internal/computeMetadata/v1/instance/attributes
md() { curl -sf -H "Metadata-Flavor: Google" "$MD/$1" || printf '%s' "${2-}"; }
ROLE=$(md role); BUCKET=$(md bucket); RUN=$(md run); REV=$(md revision)
[ -n "$ROLE" ] && [ -n "$BUCKET" ] && [ -n "$RUN" ] && [ -n "$REV" ] || { echo "missing role/bucket/run/revision metadata"; exit 1; }
G="gs://$BUCKET/$RUN"
V4=$(md v4 "gs://$BUCKET/import_state/import_state_v4_rebuilt_2026-12-10/v4idx")
STATS=$(md stats "gs://$BUCKET/stackv3_prefilter/job/stats.jsonl")
INPUTS=$(md inputs "gs://$BUCKET/stackv3_prefilter/out")
EXPECT=$(md expect-shards 8192)
GATE_ARGS=$(md gate-args "")
KEEP=$(md keep-running 0)
W=/data; mkdir -p $W/logs; cd $W
exec > >(tee -a $W/logs/startup.out) 2>&1  # every later line (apt, pip, gcloud errors) goes to a file that push_logs uploads
export PATH="$PATH:/snap/bin"
TAG="$ROLE$( [ "$ROLE" = phase_a ] && printf '%s' "-$(md vm-index)")"
log() { echo "[$(date -u +%FT%TZ)] $*" | tee -a $W/logs/run.log; }
push_logs() { sleep 1; gcloud storage cp -q $W/logs/* "$G/logs/$TAG/" >/dev/null 2>&1 || true; }
if ! command -v gcloud >/dev/null 2>&1; then  # Google-provided Ubuntu images are documented to ship it; install if this one does not
  log "gcloud not found: installing google-cloud-cli"
  snap install google-cloud-cli --classic || { apt-get update -qq && apt-get install -y -qq google-cloud-cli; }
  command -v gcloud >/dev/null 2>&1 || { log "cannot install gcloud: no marker can be written, see the serial console"; \
    [ "$KEEP" = 1 ] || poweroff; exit 1; }
fi
finish() {  # $1: marker object, $2: text. Always ends the script; powers off unless keep-running=1.
  log "$2"; push_logs
  printf '%s\n' "$2" | gcloud storage cp - "$1" >/dev/null 2>&1 || log "cannot write $1"
  [ "$KEEP" = 1 ] || poweroff
  exit 0
}
if [ "$ROLE" = phase_a ]; then FAILMARK="$G/vm/$(md vm-index).FAILED"; else FAILMARK="$G/merge.FAILED"; fi
fail() { finish "$FAILMARK" "$*"; }

# ---- environment: Python venv (CPU torch), bundle, v4 index
if [ ! -x /opt/v/bin/python ] || [ ! -f /opt/v/.ok ]; then
  apt-get update -qq && apt-get install -y -qq python3-venv git time >/dev/null || fail "apt-get failed"
  python3 -m venv /opt/v
fi
mkdir -p /opt/gate
if [ ! -f /opt/gate/bundle/BUNDLE.json ]; then
  gcloud storage cp "$G/bundle/gate_bundle.tar.gz" /opt/gate/ || fail "cannot read the bundle"
  tar -xzf /opt/gate/gate_bundle.tar.gz -C /opt/gate
fi
B=/opt/gate/bundle; C=$B/code; PY=/opt/v/bin/python
if [ ! -f /opt/v/.ok ]; then
  # torch from the CPU index (no CUDA wheels), then the rest at the versions the bundle was packed with
  TORCH=$($PY -c "import json;print(json.load(open('$B/BUNDLE.json'))['third_party'].get('torch',''))" | sed 's/+.*//')
  /opt/v/bin/pip install -q --upgrade pip >/dev/null
  /opt/v/bin/pip install -q "torch==${TORCH:-2.14.1}" --index-url https://download.pytorch.org/whl/cpu || fail "torch install failed"
  $PY - "$B/BUNDLE.json" > /opt/gate/requirements.txt <<'PYEOF'
import json, sys
tp = json.load(open(sys.argv[1]))["third_party"]
skip = {"torch", "triton", "triton-windows", "pywin32", "colorama", "nvidia-ml-py"}
for name, ver in tp.items():
    if name.lower() not in skip and not name.lower().startswith("nvidia-"):
        print(f"{name}=={ver}")
PYEOF
  # --no-deps: exactly the distributions the gate loaded when the bundle was packed (a resolver could swap the CPU torch)
  /opt/v/bin/pip install -q --no-deps -r /opt/gate/requirements.txt || fail "requirements install failed: $(tr '\n' ' ' < /opt/gate/requirements.txt)"
  /opt/v/bin/pip check >> $W/logs/run.log 2>&1 || log "pip check reports unmet declared dependencies (logged); the gate's own imports decide"
  touch /opt/v/.ok
fi
mkdir -p $W/v4idx
gcloud storage rsync -r "$V4" $W/v4idx >/dev/null || fail "cannot read the v4 index $V4"
$PY -I $C/orrery-zero/ops/gcp/gate_job.py verify --bundle $B --v4-index $W/v4idx >> $W/logs/run.log 2>&1 \
  || fail "bundle or v4 index verification failed"
eval "$($PY -I $C/orrery-zero/ops/gcp/gate_job.py env --bundle $B)"
export CUDA_VISIBLE_DEVICES=-1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
GATE="$PY -I -W error:ExclusionRegistry:RuntimeWarning $C/orrery-zero/factory/import_external/run_import_gate.py"
COMMON="--source stack_v3_train_fresh --input-layout file_rows --revision $REV --v4-index $W/v4idx --eval-freeze $B/eval_freeze.json --accept-stand-in-freeze $GATE_ARGS"
gcloud storage cp "$STATS" $W/stats.jsonl >/dev/null || fail "cannot read $STATS"

# ------------------------------------------------------------------ phase A
if [ "$ROLE" = phase_a ]; then
  I=$(md vm-index); N=$(md vm-count)
  CPUS=$(nproc); MEMGB=$(awk '/MemTotal/ {print int($2/1048576)}' /proc/meminfo); PER=$(md mem-per-worker-gb 5)
  P=$(md parallel $(( CPUS < MEMGB / PER ? CPUS : MEMGB / PER )))
  TROWS=$(md task-rows 20000)
  $PY -I $C/orrery-zero/ops/gcp/gate_job.py vm-files --stats $W/stats.jsonl --vm "$I" --vms "$N" --expect "$EXPECT" > $W/files.txt \
    || fail "vm-files failed"
  log "phase_a vm $I/$N: $(wc -l < $W/files.txt) files, $P workers, task-rows $TROWS"
  # restore this VM's tasks that are already in the bucket (a VM recreated after a deletion)
  gcloud storage ls "$G/phase_a/*/out/DONE" 2>/dev/null | sed "s#^$G/phase_a/##; s#/out/DONE\$##" | sort > $W/bucket_done.txt
  while read -r name; do
    grep "^$name\.u" $W/bucket_done.txt | while read -r task; do
      [ -f "$W/work/$task/out/DONE" ] && continue
      mkdir -p "$W/work/$task" && gcloud storage cp -r "$G/phase_a/$task/out" "$W/work/$task/" >/dev/null \
        && echo "$task" >> $W/uploaded.txt
    done
  done < $W/files.txt
  # inputs: <W>/in/<name>/<name>.parquet (the file name is the row-id prefix, as in one run over all files side by side)
  fetch() {
    local d="$W/in/$1"; [ -f "$d/$1.parquet" ] && return 0
    mkdir -p "$d" && gcloud storage cp -q "$INPUTS/$1.parquet" "$d/.part" && mv "$d/.part" "$d/$1.parquet"
  }
  export -f fetch; export W INPUTS
  xargs -a $W/files.txt -P 16 -I{} bash -c 'fetch "$@" || echo "{}" >> '"$W"'/fetch_failed.txt' _ {}
  if [ -s $W/fetch_failed.txt ]; then fail "download failed: $(head -3 $W/fetch_failed.txt | tr '\n' ' ')"; fi
  touch $W/uploaded.txt
  upload_done() {  # every finished task not yet in the bucket: its files first, DONE last
    for f in $W/work/*/out/DONE; do
      [ -f "$f" ] || continue
      t=$(basename "$(dirname "$(dirname "$f")")")
      grep -qx "$t" $W/uploaded.txt && continue
      gcloud storage cp -q $W/work/$t/out/survivors.jsonl.gz $W/work/$t/out/rejects.jsonl.gz $W/work/$t/out/signatures.u32 \
          $W/work/$t/out/shard.json "$G/phase_a/$t/out/" \
        && gcloud storage cp -q $W/work/$t/out/DONE "$G/phase_a/$t/out/DONE" && echo "$t" >> $W/uploaded.txt
    done
  }
  ( while sleep 120; do upload_done; push_logs; done ) & UPL=$!
  pids=()
  for w in $(seq 0 $((P - 1))); do
    $GATE gate-shards $COMMON --inputs-root $W/in --work $W/work --worker $w --workers $P --task-rows $TROWS \
      > $W/logs/w$w.log 2>&1 & pids+=($!)
  done
  fails=0; for p in "${pids[@]}"; do wait "$p" || fails=$((fails + 1)); done
  kill $UPL 2>/dev/null; upload_done
  ntasks=$(ls -d $W/work/*/out/DONE 2>/dev/null | wc -l); nup=$(sort -u $W/uploaded.txt | wc -l)
  if [ "$fails" -gt 0 ] || [ "$nup" -lt "$ntasks" ]; then
    fail "$fails worker(s) failed; $nup of $ntasks finished tasks uploaded; logs in $G/logs/$TAG/"
  fi
  finish "$G/vm/$I.DONE" "$(date -u +%FT%TZ) $ntasks tasks"
fi

# ------------------------------------------------------------------ merge
if [ "$ROLE" = merge ]; then
  if gcloud storage ls "$G/merge.DONE" >/dev/null 2>&1; then finish "$G/merge.rerun" "already merged: nothing to do"; fi
  gcloud storage ls "$G/phase_a/*/out/DONE" > $W/done_listing.txt || fail "cannot list Phase A outputs"
  $PY -I $C/orrery-zero/ops/gcp/gate_job.py shard-list --stats $W/stats.jsonl --done-listing $W/done_listing.txt \
      --out $W/shard_list.txt >> $W/logs/run.log 2>&1 || fail "Phase A incomplete (see run.log)"
  mkdir -p $W/shards
  gcloud storage rsync -r "$G/phase_a" $W/shards >/dev/null || fail "cannot download Phase A outputs"
  log "merge: $(wc -l < $W/shard_list.txt) tasks"
  ( while sleep 300; do push_logs; done ) & PL=$!
  /usr/bin/time -v $GATE merge-shards $COMMON --shards-root $W/shards --shard-list $W/shard_list.txt \
      --merge-work $W/merge --out $W/out > $W/logs/merge.log 2>&1
  rc=$?; kill $PL 2>/dev/null
  [ "$rc" = 0 ] || fail "merge-shards exit $rc (see $G/logs/$TAG/merge.log)"
  gcloud storage rsync -r $W/out "$G/family" >/dev/null || fail "family upload failed"
  finish "$G/merge.DONE" "$(date -u +%FT%TZ) $(tail -n 3 $W/logs/merge.log | tr '\n' ' ')"
fi
fail "unknown role $ROLE"
