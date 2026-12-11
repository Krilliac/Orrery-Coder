#!/bin/bash
# Orrery Stage 2: full import gate over the prefiltered Stack v3 shards (GCE startup script, CPU only).
# Design, costs and launch commands: orrery-zero/factory/import_external/docs/gcp_full_gate.md.
#
# One script, two roles (instance metadata "role"):
#   phase_a  (writes gs://BUCKET/RUN/plan/<index>.txt, its planned task names, before any worker starts) this VM's share of the prefiltered files (size-balanced over vm-count VMs), split into row-group tasks run
#            by "parallel" gate-shards processes; finished tasks are uploaded in batches to
#            gs://BUCKET/RUN/phase_a/<task>/out/ (every pass: all outputs in one call, then all DONE markers in one call).
#            Then gs://BUCKET/RUN/vm/<index>.DONE (or .FAILED) and power off.
#   merge    every Phase A task output -> merge-shards (global Phase B/C) -> gs://BUCKET/RUN/family/, then
#            gs://BUCKET/RUN/merge.DONE (or merge.FAILED) and power off.
# Idempotent: a rerun after a spot preemption (STOP) or a restart resumes. Local journals resume a task mid-way; tasks
# already in the bucket are restored (and verified) instead of recomputed; a merge already published is not redone.
# Every line of output goes to /data/logs/startup.out, which is uploaded to gs://BUCKET/RUN/logs/<role>/ with the other logs.
#
# Metadata (required): role, bucket, run, revision. phase_a also: vm-index, vm-count. merge also: vm-count.
# Metadata (optional): allow-commits (merge: sha1;sha2, other commits whose Phase A shards are accepted; recorded in the report),
#   parallel (default: min(vCPUs, RAM GB / mem-per-worker-gb)), mem-per-worker-gb (default 5),
#   task-rows (20000), gate-args (extra gate flags, e.g. the --ack-anomaly pairs), expect-shards (8192),
#   v4 (gs:// dir of the v4 index; default gs://BUCKET/import_state/import_state_v4_rebuilt_2026-12-10/v4idx),
#   stats (default gs://BUCKET/stackv3_prefilter/job/stats.jsonl), inputs (default gs://BUCKET/stackv3_prefilter/out),
#   keep-running (1: do not power off at the end, for debugging).
set -uo pipefail
MD=http://metadata.google.internal/computeMetadata/v1/instance/attributes
MDCURL=(curl -sf --retry 5 --retry-delay 2 --retry-all-errors -H "Metadata-Flavor: Google")
md() { "${MDCURL[@]}" "$MD/$1" || printf '%s' "${2-}"; }
KEEP=$(md keep-running 0)
die_early() { echo "$*"; [ "$KEEP" = 1 ] || poweroff; exit 1; }  # before any marker can be named
ROLE=$(md role); BUCKET=$(md bucket); RUN=$(md run); REV=$(md revision)
[ -n "$ROLE" ] && [ -n "$BUCKET" ] && [ -n "$RUN" ] && [ -n "$REV" ] || die_early "missing role/bucket/run/revision metadata"
if [ "$ROLE" = phase_a ]; then
  I=$("${MDCURL[@]}" "$MD/vm-index") && N=$("${MDCURL[@]}" "$MD/vm-count") && [ -n "$I" ] && [ -n "$N" ] \
    || die_early "phase_a needs the vm-index and vm-count metadata (metadata server unreachable or keys missing)"
fi
G="gs://$BUCKET/$RUN"
V4=$(md v4 "gs://$BUCKET/import_state/import_state_v4_rebuilt_2026-12-10/v4idx")
STATS=$(md stats "gs://$BUCKET/stackv3_prefilter/job/stats.jsonl")
INPUTS=$(md inputs "gs://$BUCKET/stackv3_prefilter/out")
EXPECT=$(md expect-shards 8192)
GATE_ARGS=$(md gate-args "")
ALLOW_COMMITS=$(md allow-commits "")  # merge only: "sha1;sha2" (see the merge step)
W=/data; mkdir -p $W/logs; cd $W
exec > >(tee -a $W/logs/startup.out) 2>&1  # every later line (apt, pip, gcloud errors) goes to a file that push_logs uploads
export PATH="$PATH:/snap/bin"
TAG="$ROLE$( [ "$ROLE" = phase_a ] && printf '%s' "-$I")"
log() { echo "[$(date -u +%FT%TZ)] $*" | tee -a $W/logs/run.log; }
push_logs() { sleep 1; gcloud storage cp -q $W/logs/* "$G/logs/$TAG/" >/dev/null 2>&1 || true; }
if ! command -v gcloud >/dev/null 2>&1; then  # Google-provided Ubuntu images are documented to ship it; install if this one does not
  log "gcloud not found: installing google-cloud-cli"
  snap install google-cloud-cli --classic || { apt-get update -qq && apt-get install -y -qq google-cloud-cli; }
  command -v gcloud >/dev/null 2>&1 || { log "cannot install gcloud: no marker can be written, see the serial console"; \
    [ "$KEEP" = 1 ] || poweroff; exit 1; }
fi
if [ "$ROLE" = phase_a ]; then FAILMARK="$G/vm/$I.FAILED"; DONEMARK="$G/vm/$I.DONE"
else FAILMARK="$G/merge.FAILED"; DONEMARK="$G/merge.DONE"; fi
finish() {  # $1: marker object, $2: text. Always ends the script; powers off unless keep-running=1.
  log "$2"; push_logs
  printf '%s\n' "$2" | gcloud storage cp - "$1" >/dev/null 2>&1 || log "cannot write $1"
  # the opposite marker of an earlier attempt is stale now
  if [ "$1" = "$FAILMARK" ]; then gcloud storage rm "$DONEMARK" >/dev/null 2>&1 || true
  else gcloud storage rm "$FAILMARK" >/dev/null 2>&1 || true; fi
  [ "$KEEP" = 1 ] || poweroff
  exit 0
}
fail() { finish "$FAILMARK" "$*"; }

# ---- environment: Python venv (CPU torch), bundle, v4 index. /opt/v/.ok is written only after everything verified.
if [ ! -x /opt/v/bin/python ] || [ ! -f /opt/v/.ok ]; then
  apt-get update -qq && apt-get install -y -qq python3-venv git time >/dev/null || fail "apt-get failed"
  python3 -m venv /opt/v || fail "python3 -m venv failed"
fi
mkdir -p /opt/gate
# The bundle in the bucket is the authority: a VM restarted after the bundle was repacked must not keep running the cached one.
# /opt/gate/bundle.sha holds the sha256 of the bucket's BUNDLE.json the cached bundle was fetched with; any difference (or no
# stamp, or no cached bundle) re-fetches. The new bundle is unpacked beside the old one and swapped in with one rename; the
# venv marker is dropped so the pinned packages are rechecked, and `gate_job verify` below checks the result either way.
BSHA=$(gcloud storage cat "$G/bundle/BUNDLE.json" | sha256sum | cut -d' ' -f1) || fail "cannot read $G/bundle/BUNDLE.json"
[ -n "$BSHA" ] || fail "empty $G/bundle/BUNDLE.json"
if [ ! -f /opt/gate/bundle/BUNDLE.json ] || [ "$(cat /opt/gate/bundle.sha 2>/dev/null)" != "$BSHA" ]; then
  gcloud storage cp "$G/bundle/gate_bundle.tar.gz" /opt/gate/ || fail "cannot read the bundle"
  rm -rf /opt/gate/unpack /opt/gate/bundle.old; mkdir -p /opt/gate/unpack
  tar -xzf /opt/gate/gate_bundle.tar.gz -C /opt/gate/unpack || fail "cannot unpack the bundle"
  [ -f /opt/gate/unpack/bundle/BUNDLE.json ] || fail "the bundle archive has no bundle/BUNDLE.json"
  # the tarball and the uploaded BUNDLE.json must be the same pack (pack copies one file to both); the old bundle and its
  # stamp stay untouched when they are not
  USHA=$(sha256sum /opt/gate/unpack/bundle/BUNDLE.json | cut -d' ' -f1)
  [ "$USHA" = "$BSHA" ] || fail "gate_bundle.tar.gz holds a BUNDLE.json (sha256 $USHA) that is not the uploaded BUNDLE.json ($BSHA): upload both files from one pack"
  if [ -e /opt/gate/bundle ]; then
    mv -T /opt/gate/bundle /opt/gate/bundle.old || fail "cannot move the cached bundle aside"
  fi
  if [ -e /opt/gate/bundle ] || ! mv -T /opt/gate/unpack/bundle /opt/gate/bundle; then
    [ -e /opt/gate/bundle.old ] && [ ! -e /opt/gate/bundle ] && mv -T /opt/gate/bundle.old /opt/gate/bundle  # put the old one back
    fail "cannot move the new bundle into place"
  fi
  rm -rf /opt/gate/bundle.old; rm -f /opt/v/.ok
  printf '%s\n' "$BSHA" > /opt/gate/bundle.sha
  BSRC=fetched
else BSRC=cached; fi
log "bundle $BSRC: BUNDLE.json sha256 $BSHA, commit $(/opt/v/bin/python -c "import json;print(json.load(open('/opt/gate/bundle/BUNDLE.json'))['commit'])" 2>/dev/null || python3 -c "import json;print(json.load(open('/opt/gate/bundle/BUNDLE.json'))['commit'])")"
B=/opt/gate/bundle; C=$B/code; PY=/opt/v/bin/python
if [ ! -f /opt/v/.ok ]; then
  # torch from the CPU index (no CUDA wheels), then the rest at the versions the bundle was packed with
  TORCH=$($PY -c "import json;print(json.load(open('$B/BUNDLE.json'))['third_party'].get('torch',''))" | sed 's/+.*//') \
    || fail "cannot read BUNDLE.json"
  /opt/v/bin/pip install -q --upgrade pip >/dev/null || fail "pip upgrade failed"
  /opt/v/bin/pip install -q "torch==${TORCH:-2.14.1}" --index-url https://download.pytorch.org/whl/cpu || fail "torch install failed"
  $PY - "$B/BUNDLE.json" > /opt/gate/requirements.txt <<'PYEOF' || fail "cannot build the requirements list from BUNDLE.json"
import json, sys
tp = json.load(open(sys.argv[1]))["third_party"]
skip = {"torch", "triton", "triton-windows", "pywin32", "colorama", "nvidia-ml-py"}
for name, ver in tp.items():
    if name.lower() not in skip and not name.lower().startswith("nvidia-"):
        print(f"{name}=={ver}")
PYEOF
  [ -s /opt/gate/requirements.txt ] || fail "the requirements list is empty (BUNDLE.json third_party)"
  # --no-deps: exactly the distributions the gate loaded when the bundle was packed (a resolver could swap the CPU torch)
  /opt/v/bin/pip install -q --no-deps -r /opt/gate/requirements.txt || fail "requirements install failed: $(tr '\n' ' ' < /opt/gate/requirements.txt)"
  /opt/v/bin/pip check >> $W/logs/run.log 2>&1 || log "pip check reports unmet declared dependencies (logged); the gate's own imports decide"
fi
mkdir -p $W/v4idx
gcloud storage rsync -r "$V4" $W/v4idx >/dev/null || fail "cannot read the v4 index $V4"
$PY -I $C/orrery-zero/ops/gcp/gate_job.py verify --bundle $B --v4-index $W/v4idx >> $W/logs/run.log 2>&1 \
  || fail "bundle or v4 index verification failed"
if [ ! -f /opt/v/.ok ]; then  # installed only counts once the bundle verifies and the gate's main imports work
  $PY -I -c "import numpy, pyarrow, torch, tree_sitter" >> $W/logs/run.log 2>&1 || fail "python imports failed (see run.log)"
  touch /opt/v/.ok
fi
ENVSH=$($PY -I $C/orrery-zero/ops/gcp/gate_job.py env --bundle $B) || fail "gate_job env failed"
eval "$ENVSH"
export CUDA_VISIBLE_DEVICES=-1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
COMMIT=$($PY -I -c "import json,sys;print(json.load(open(sys.argv[1]))['commit'])" $B/BUNDLE.json) || fail "no commit in BUNDLE.json"
GATE=("$PY" -I -W error:ExclusionRegistry:RuntimeWarning "$C/orrery-zero/factory/import_external/run_import_gate.py")
read -ra GARR <<< "$GATE_ARGS"  # the owner's extra flags, split on spaces (--ack-anomaly gate=reason pairs)
COMMON=(--source stack_v3_train_fresh --input-layout file_rows --revision "$REV" --v4-index $W/v4idx
        --eval-freeze $B/eval_freeze.json --accept-stand-in-freeze --code-commit "$COMMIT" "${GARR[@]}")
gcloud storage cp "$STATS" $W/stats.jsonl >/dev/null || fail "cannot read $STATS"

# ------------------------------------------------------------------ phase A
if [ "$ROLE" = phase_a ]; then
  CPUS=$(nproc); MEMGB=$(awk '/MemTotal/ {print int($2/1048576)}' /proc/meminfo); PER=$(md mem-per-worker-gb 5)
  P=$(md parallel $(( CPUS < MEMGB / PER ? CPUS : MEMGB / PER )))
  TROWS=$(md task-rows 20000)
  $PY -I $C/orrery-zero/ops/gcp/gate_job.py vm-files --stats $W/stats.jsonl --vm "$I" --vms "$N" --expect "$EXPECT" > $W/files.txt \
    || fail "vm-files failed"
  log "phase_a vm $I/$N: $(wc -l < $W/files.txt) files, $P workers, task-rows $TROWS"
  touch $W/uploaded.txt
  # restore this VM's tasks that are already in the bucket (a VM recreated after a deletion): one rsync, then verify them all
  gcloud storage ls "$G/phase_a/*/out/DONE" 2>/dev/null | sed "s#^$G/phase_a/##; s#/out/DONE\$##" | sort > $W/bucket_done.txt
  awk 'NR==FNR {f[$0]=1; next} {n=$0; sub(/\.u[0-9]+-[0-9]+$/, "", n); if (n in f) print $0}' $W/files.txt $W/bucket_done.txt > $W/restore_tasks.txt
  if [ -s $W/restore_tasks.txt ]; then
    rm -rf $W/restore; mkdir -p $W/restore $W/work
    gcloud storage rsync -r "$G/phase_a" $W/restore >/dev/null || fail "cannot restore finished tasks from $G/phase_a"
    while read -r t; do
      [ -f "$W/work/$t/out/DONE" ] || { rm -rf "$W/work/$t"; mv "$W/restore/$t" "$W/work/$t"; }
    done < $W/restore_tasks.txt
    rm -rf $W/restore
    # only tasks that verify count as uploaded; a damaged one is removed so its worker recomputes it
    $PY -I $C/orrery-zero/ops/gcp/gate_job.py verify-shards --root $W/work --tasks $W/restore_tasks.txt > $W/restored_ok.txt 2>> $W/logs/run.log \
      || fail "verify-shards failed"
    cat $W/restored_ok.txt >> $W/uploaded.txt
    sort $W/restore_tasks.txt | comm -23 - <(sort $W/restored_ok.txt) | while read -r t; do rm -rf "$W/work/$t"; done
    log "restored $(wc -l < $W/restored_ok.txt) of $(wc -l < $W/restore_tasks.txt) tasks from the bucket"
  fi
  # inputs: <W>/in/<name>/<name>.parquet (the file name is the row-id prefix, as in one run over all files side by side)
  fetch() {
    local d="$W/in/$1"; [ -f "$d/$1.parquet" ] && return 0
    mkdir -p "$d" && gcloud storage cp -q "$INPUTS/$1.parquet" "$d/.part" && mv "$d/.part" "$d/$1.parquet"
  }
  export -f fetch; export W INPUTS
  rm -f $W/fetch_failed.txt
  xargs -a $W/files.txt -P 16 -I{} bash -c 'fetch "$@" || echo "{}" >> '"$W"'/fetch_failed.txt' _ {}
  if [ -s $W/fetch_failed.txt ]; then fail "download failed: $(head -3 $W/fetch_failed.txt | tr '\n' ' ')"; fi
  # the plan every worker below computes, recorded before any of them runs: sorted, so byte-identical on a rerun (the merge
  # refuses a Phase A whose planned tasks are not all finished)
  $PY -I $C/orrery-zero/ops/gcp/gate_job.py plan-tasks --inputs-root $W/in --task-rows "$TROWS" --source stack_v3_train_fresh \
      --revision "$REV" --input-layout file_rows --out $W/planned_tasks.txt >> $W/logs/run.log 2>&1 || fail "plan-tasks failed (see run.log)"
  gcloud storage cp -q $W/planned_tasks.txt "$G/plan/$I.txt" >/dev/null || fail "cannot upload the task plan to $G/plan/$I.txt"
  upload_done() {
    # every finished task not yet in the bucket, in two gcloud calls: all outputs (DONE excluded), then the DONE markers.
    # A DONE goes up only after the outputs call succeeded; a failed pass is retried by the next one.
    ls -d $W/work/*/out/DONE 2>/dev/null | awk -F/ '{print $(NF-2)}' | sort > $W/finished.txt
    sort -u $W/uploaded.txt > $W/uploaded_sorted.txt
    comm -23 $W/finished.txt $W/uploaded_sorted.txt > $W/pending.txt
    [ -s $W/pending.txt ] || return 0
    rm -rf $W/up; mkdir -p $W/up
    while read -r t; do
      mkdir -p "$W/up/$t/out" && cp -al "$W/work/$t/out/." "$W/up/$t/out/" || { log "cannot stage task $t for upload"; return 1; }
    done < $W/pending.txt
    gcloud storage rsync -r --exclude='.*DONE$' $W/up "$G/phase_a" >/dev/null || { log "upload of task outputs failed (retry next pass)"; return 1; }
    gcloud storage rsync -r $W/up "$G/phase_a" >/dev/null || { log "upload of DONE markers failed (retry next pass)"; return 1; }
    cat $W/pending.txt >> $W/uploaded.txt
    log "uploaded $(wc -l < $W/pending.txt) tasks"
    rm -rf $W/up
  }
  rm -f $W/stop_upload
  ( while true; do  # an upload pass every 2 minutes until the stop flag appears (checked every second)
      for _ in $(seq 120); do [ -f $W/stop_upload ] && break; sleep 1; done
      [ -f $W/stop_upload ] && break
      upload_done; push_logs
    done ) & UPL=$!
  pids=()
  for w in $(seq 0 $((P - 1))); do
    "${GATE[@]}" gate-shards "${COMMON[@]}" --inputs-root $W/in --work $W/work --worker $w --workers $P --task-rows $TROWS \
      > $W/logs/w$w.log 2>&1 & pids+=($!)
  done
  fails=0; for p in "${pids[@]}"; do wait "$p" || fails=$((fails + 1)); done
  touch $W/stop_upload; wait $UPL  # lets a pass in flight finish
  upload_done
  ls -d $W/work/*/out/DONE 2>/dev/null | awk -F/ '{print $(NF-2)}' | sort > $W/finished.txt
  sort -u $W/uploaded.txt > $W/uploaded_sorted.txt
  ntasks=$(wc -l < $W/finished.txt); comm -23 $W/finished.txt $W/uploaded_sorted.txt > $W/not_uploaded.txt
  if [ "$fails" -gt 0 ] || [ -s $W/not_uploaded.txt ]; then
    fail "$fails worker(s) failed; $(wc -l < $W/not_uploaded.txt) of $ntasks finished tasks not uploaded (first: $(head -2 $W/not_uploaded.txt | tr '\n' ' ')); logs in $G/logs/$TAG/"
  fi
  finish "$G/vm/$I.DONE" "$(date -u +%FT%TZ) $ntasks tasks"
fi

# ------------------------------------------------------------------ merge
if [ "$ROLE" = merge ]; then
  if gcloud storage ls "$G/merge.DONE" >/dev/null 2>&1; then finish "$G/merge.rerun" "already merged: nothing to do"; fi
  gcloud storage ls "$G/phase_a/*/out/DONE" > $W/done_listing.txt || fail "cannot list Phase A outputs"
  # one plan per Phase A VM (vm-count metadata, required here); a missing one fails the merge, there is no weaker fallback
  NVM=$("${MDCURL[@]}" "$MD/vm-count") && [ -n "$NVM" ] || fail "merge needs the vm-count metadata (to check every Phase A plan)"
  rm -rf $W/plan; mkdir -p $W/plan
  gcloud storage cp -q "$G/plan/*.txt" $W/plan/ >/dev/null 2>&1 || fail "cannot download the Phase A task plans from $G/plan/"
  [ "$(ls $W/plan | wc -l)" = "$NVM" ] || fail "expected $NVM Phase A task plans in $G/plan/, found $(ls $W/plan | wc -l)"
  cat $W/plan/*.txt | LC_ALL=C sort > $W/planned_tasks.txt
  $PY -I $C/orrery-zero/ops/gcp/gate_job.py shard-list --stats $W/stats.jsonl --done-listing $W/done_listing.txt \
      --planned-tasks $W/planned_tasks.txt --out $W/shard_list.txt >> $W/logs/run.log 2>&1 || fail "Phase A incomplete (see run.log)"
  mkdir -p $W/shards
  gcloud storage rsync -r "$G/phase_a" $W/shards >/dev/null || fail "cannot download Phase A outputs"
  log "merge: $(wc -l < $W/shard_list.txt) tasks"
  ( while sleep 300; do push_logs; done ) & PL=$!
  ALLOW=(); IFS=';' read -ra _AC <<< "$ALLOW_COMMITS"
  for c in "${_AC[@]}"; do [ -n "$c" ] && ALLOW+=(--allow-code-commit "$c"); done
  [ "${#ALLOW[@]}" -gt 0 ] && log "merge accepts shards gated by other commits: ${ALLOW_COMMITS} (own commit $COMMIT)"
  /usr/bin/time -v "${GATE[@]}" merge-shards "${COMMON[@]}" "${ALLOW[@]}" --shards-root $W/shards --shard-list $W/shard_list.txt \
      --merge-work $W/merge --out $W/out > $W/logs/merge.log 2>&1
  rc=$?; kill $PL 2>/dev/null
  [ "$rc" = 0 ] || fail "merge-shards exit $rc (see $G/logs/$TAG/merge.log)"
  gcloud storage rsync -r $W/out "$G/family" >/dev/null || fail "family upload failed"
  finish "$G/merge.DONE" "$(date -u +%FT%TZ) $(tail -n 3 $W/logs/merge.log | tr '\n' ' ')"
fi
fail "unknown role $ROLE"
