#!/bin/bash
# Orrery Stage 2: Stack v3 prefilter worker, NEW-LANGUAGES pass (assembly, HLSL, GLSL, CUDA, WGSL, XML, TOML; writes only under stackv3_prefilter_newlangs/) (GCE startup script). Idempotent: rerun after a spot preemption
# resumes, skipping shards whose output already exists in the bucket. Powers off when all shards are done.
set -uo pipefail
MD=http://metadata.google.internal/computeMetadata/v1/instance/attributes
BUCKET=$(curl -s -H "Metadata-Flavor: Google" $MD/bucket)
PAR=$(curl -sf -H "Metadata-Flavor: Google" $MD/parallel || echo 16)
DS=https://huggingface.co/datasets/HuggingFaceCode/stack-v3-train/resolve/main
W=/work; mkdir -p $W/in $W/out; cd $W
log() { echo "[$(date -u +%FT%TZ)] $*" | tee -a $W/run.log; }

if [ ! -x /opt/v/bin/python ]; then
  apt-get update -qq && apt-get install -y -qq python3-venv >/dev/null
  python3 -m venv /opt/v && { /opt/v/bin/pip install -q pyarrow==26.0.1 || /opt/v/bin/pip install -q pyarrow; }
fi
gcloud storage cp "gs://$BUCKET/stackv3_prefilter_newlangs/job/prefilter.py" "gs://$BUCKET/stackv3_prefilter_newlangs/job/shards.txt" $W/ || { log "cannot read job files"; exit 1; }
gcloud storage ls "gs://$BUCKET/stackv3_prefilter_newlangs/out/" 2>/dev/null | sed 's#.*/##' | sed 's/\.parquet$//' | sort > $W/done.txt
log "start: $(wc -l < $W/shards.txt) shards, $(wc -l < $W/done.txt) already done, parallel=$PAR"

one() {
  rel="$1"; name=$(basename "$rel" .snappy.parquet)
  grep -qx "$name" $W/done.txt && return 0
  for a in 1 2 3 4 5 6; do
    if curl -sfL --retry 3 --retry-delay 5 -o "$W/in/$name.parquet" "$DS/$rel"; then break; fi
    sleep $((a * 20)); rm -f "$W/in/$name.parquet"
  done
  [ -s "$W/in/$name.parquet" ] || { echo "{\"shard\":\"$name\",\"error\":\"download\"}" >> $W/stats.jsonl; return 0; }
  if s=$(/opt/v/bin/python -I $W/prefilter.py "$W/in/$name.parquet" "$W/out/$name.parquet" 2>$W/out/$name.err); then
    gcloud storage cp -q "$W/out/$name.parquet" "gs://$BUCKET/stackv3_prefilter_newlangs/out/$name.parquet" \
      && echo "{\"shard\":\"$name\",$(echo "$s" | sed 's/^{//')" >> $W/stats.jsonl
  else
    echo "{\"shard\":\"$name\",\"error\":\"$(tail -c 200 $W/out/$name.err | tr -d '\"\n')\"}" >> $W/stats.jsonl
  fi
  rm -f "$W/in/$name.parquet" "$W/out/$name.parquet" "$W/out/$name.err"
}
export -f one log; export W DS BUCKET

( while sleep 600; do gcloud storage cp -q $W/stats.jsonl $W/run.log "gs://$BUCKET/stackv3_prefilter_newlangs/job/" 2>/dev/null; done ) &
xargs -a $W/shards.txt -P "$PAR" -I{} bash -c 'one "$@"' _ {}
gcloud storage cp -q $W/stats.jsonl $W/run.log "gs://$BUCKET/stackv3_prefilter_newlangs/job/"
n=$(gcloud storage ls "gs://$BUCKET/stackv3_prefilter_newlangs/out/" | wc -l)
log "finished pass: $n outputs"
if [ "$n" -ge "$(wc -l < $W/shards.txt)" ]; then
  echo "done $(date -u +%FT%TZ) $n" | gcloud storage cp - "gs://$BUCKET/stackv3_prefilter_newlangs/job/DONE"
  poweroff
fi
