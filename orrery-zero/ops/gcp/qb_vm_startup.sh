#!/usr/bin/env bash
# GCE startup script for the quality baseline on a disposable, credential-free CPU VM (Ubuntu 22.04/24.04).
# Design, launch commands and the security reasoning: orrery-zero/ops/gcp/README.md. Pass it with
# --metadata-from-file=startup-script=orrery-zero/ops/gcp/qb_vm_startup.sh (qb_gcp.py launch prints the whole command).
#
# The VM has NO service account and NO scopes, so it cannot talk to GCS with credentials. Everything crosses the
# boundary through short-lived V4 signed URLs that the operator put in the instance metadata:
#   qb-get-urls   JSON {name: signed GET url}  repo.bundle, common.tar, ckpt-<label>.tar
#   qb-sha256     JSON {name: sha256}          every downloaded part is verified before it is used (fail closed)
#   qb-put-urls   JSON {name: signed PUT url}  one URL per output object this script may write (nothing else is writable)
# Other metadata (all strings): qb-run, qb-bucket (log lines only), qb-mode (quick|full), qb-checkpoints (labels, space or
# comma separated), qb-full-checkpoints (optional: after the quick phase, a full phase on this subset), qb-parallel
# (concurrent processes, default all), qb-threads (total torch threads, default nproc, split evenly), qb-extra-args
# (appended to every quality_baseline run), qb-fim-rate (undertrained-token scan, default 0), qb-poweroff (1),
# qb-max-hours (watchdog, default 40).
#
# Model-generated code runs natively, so as an unprivileged user (qb) with no sudo, in a VM that holds no credentials.
# Output objects: <mode>.<label>.out.tgz (receipts, samples), <mode>.<label>.log, <mode>.<label>.status,
# undertrained.<label>.json, vm.log, then DONE or FAILED. Each is uploaded as soon as its process finishes.
#
# Test hooks (not used on GCE): QB_METADATA_BASE (a file:// directory with one file per key), QB_WORKDIR, QB_RUN_AS (empty
# = run as the current user), QB_SKIP_SETUP=1, QB_RUN_CMD (replaces the quality_baseline_vm.sh run command).
set -uo pipefail

MD_BASE="${QB_METADATA_BASE:-http://metadata.google.internal/computeMetadata/v1/instance/attributes}"
WORK="${QB_WORKDIR:-/var/lib/qb}"
RUN_AS="${QB_RUN_AS-qb}"
VENV="${QB_VENV:-$WORK/venv}"
export PYTHONDONTWRITEBYTECODE=1 DEBIAN_FRONTEND=noninteractive
mkdir -p "$WORK/up" "$WORK/logs"
VMLOG="$WORK/vm.log"
: > "$VMLOG"
FAILED_REASONS=()

log() { printf '[%s] %s\n' "$(date -u +%FT%TZ)" "$*" | tee -a "$VMLOG" >&2; }
md() { curl -fsS -H 'Metadata-Flavor: Google' "$MD_BASE/$1" 2>/dev/null || true; }
jget() {  # jget <json text> <key>: the string value, empty when absent
    python3 -c 'import json,sys
d=json.loads(sys.argv[1] or "{}")
v=d.get(sys.argv[2])
print("" if v is None else v)' "$1" "$2"
}

RUN="$(md qb-run)"; BUCKET="$(md qb-bucket)"; MODE="$(md qb-mode)"
CKPTS="$(md qb-checkpoints | tr ',' ' ')"; FULL_CKPTS="$(md qb-full-checkpoints | tr ',' ' ')"
PARALLEL="$(md qb-parallel)"; THREADS_TOTAL="$(md qb-threads)"; EXTRA="$(md qb-extra-args)"
FIM="$(md qb-fim-rate)"; POWEROFF="$(md qb-poweroff)"; MAXH="$(md qb-max-hours)"
GET_URLS="$(md qb-get-urls)"; PUT_URLS="$(md qb-put-urls)"; SHA256S="$(md qb-sha256)"
: "${MODE:=quick}" "${POWEROFF:=1}" "${MAXH:=40}" "${FIM:=0}"
: "${THREADS_TOTAL:=$(nproc)}"

put() {  # put <object name> <file>: PUT through the signed URL for that exact name
    local name="$1" file="$2" url
    url="$(jget "$PUT_URLS" "$name")"
    [ -n "$url" ] || { echo "[$(date -u +%FT%TZ)] no signed PUT url for $name" >> "$VMLOG"; return 1; }
    curl -fsS --retry 5 --retry-delay 10 --retry-all-errors -o /dev/null -T "$file" "$url" \
        || { echo "[$(date -u +%FT%TZ)] upload of $name failed" >> "$VMLOG"; return 1; }
}

finish() {  # finish <FAILED|DONE>: last upload, then power off
    local marker="$1"
    log "finishing: $marker"
    put vm.log "$VMLOG" || true
    printf '{"run":"%s","marker":"%s","utc":"%s","reasons":"%s"}\n' "$RUN" "$marker" "$(date -u +%FT%TZ)" \
        "${FAILED_REASONS[*]:-}" > "$WORK/marker.json"
    put "$marker" "$WORK/marker.json" || true
    if [ "$POWEROFF" = 1 ]; then shutdown -h now || poweroff -f; fi
    [ "$marker" = DONE ] && exit 0 || exit 1
}
fail() { FAILED_REASONS+=("$*"); log "FAIL: $*"; finish FAILED; }

# watchdog: a stuck run must not keep billing
( sleep $((MAXH * 3600)); FAILED_REASONS+=("watchdog: exceeded ${MAXH}h"); log "watchdog fired"; \
  put vm.log "$VMLOG" || true; printf '{"run":"%s","marker":"FAILED","reasons":"watchdog"}\n' "$RUN" > "$WORK/wd.json"; \
  put FAILED "$WORK/wd.json" || true; [ "$POWEROFF" = 1 ] && { shutdown -h now || poweroff -f; } ) &
WATCHDOG=$!

log "run=$RUN bucket=$BUCKET mode=$MODE checkpoints='$CKPTS' full='$FULL_CKPTS' threads=$THREADS_TOTAL parallel='${PARALLEL}'"
[ -n "$RUN" ] && [ -n "$CKPTS" ] || fail "metadata qb-run / qb-checkpoints missing"
case "$MODE" in quick|full) ;; *) fail "qb-mode must be quick or full, got '$MODE'" ;; esac
[ -n "$GET_URLS" ] && [ -n "$PUT_URLS" ] && [ -n "$SHA256S" ] || fail "metadata qb-get-urls / qb-put-urls / qb-sha256 missing"
for c in $FULL_CKPTS; do case " $CKPTS " in *" $c "*) ;; *) fail "qb-full-checkpoints entry $c is not in qb-checkpoints" ;; esac; done

fetch() {  # fetch <part name> <dest file>: signed GET, then sha256 check
    local name="$1" dest="$2" url want got
    url="$(jget "$GET_URLS" "$name")"; want="$(jget "$SHA256S" "$name")"
    [ -n "$url" ] && [ -n "$want" ] || { log "no url or sha256 for $name"; return 1; }
    curl -fsS --retry 5 --retry-delay 10 --retry-all-errors -o "$dest" "$url" || { log "download of $name failed"; return 1; }
    got="$(sha256sum "$dest" | cut -d' ' -f1)"
    [ "$got" = "$want" ] || { log "sha256 mismatch for $name: $got != $want"; return 1; }
    log "fetched $name ($(stat -c %s "$dest") bytes, sha256 ok)"
}

# 1. the repository (a git bundle, so receipts record the exact commit) and the package manager bits it needs
command -v git >/dev/null 2>&1 || { apt-get update -qq && apt-get install -y -qq git; } || fail "could not install git"
fetch repo.bundle "$WORK/repo.bundle" || fail "repo.bundle"
REPO="$WORK/repo"
rm -rf "$REPO"
git clone -q "$WORK/repo.bundle" "$REPO" || fail "git clone of repo.bundle"
log "repository at $(git -C "$REPO" rev-parse HEAD)"

# 2. the inputs download while the toolchains install
BUNDLE_ROOT="$WORK/extract"
rm -rf "$BUNDLE_ROOT"; mkdir -p "$BUNDLE_ROOT" "$WORK/parts"
(
    for part in common $CKPTS; do
        name="$part.tar"; [ "$part" != common ] && name="ckpt-$part.tar"
        fetch "$name" "$WORK/parts/$name" || exit 1
        tar -C "$BUNDLE_ROOT" --no-same-owner -xf "$WORK/parts/$name" || { log "extract of $name failed"; exit 1; }
        rm -f "$WORK/parts/$name"
    done
) &
DL=$!
if [ "${QB_SKIP_SETUP:-0}" != 1 ]; then
    QB_VENV="$VENV" bash "$REPO/orrery-zero/ops/quality_baseline_vm.sh" setup >> "$VMLOG" 2>&1 || fail "setup"
    log "setup done"
fi
wait "$DL" || fail "downloading or extracting the bundle"
BUNDLE="$BUNDLE_ROOT/bundle"
[ -d "$BUNDLE/checkpoints" ] || fail "bundle has no checkpoints directory"
for c in $CKPTS; do ls "$BUNDLE/checkpoints/$c"/*/config.json >/dev/null 2>&1 || fail "checkpoint $c is not in the bundle"; done

# 3. an unprivileged user runs everything that executes model output; the repo, venv and bundle stay root-owned
OUT="$WORK/out"; mkdir -p "$OUT"
if [ -n "$RUN_AS" ]; then
    id "$RUN_AS" >/dev/null 2>&1 || useradd -m -s /bin/bash "$RUN_AS"
    chmod -R a+rX "$REPO" "$BUNDLE_ROOT" "$VENV" 2>/dev/null || true
    chown "$RUN_AS" "$OUT"
    chmod 755 "$WORK"
    # the repo stays root-owned (generated code cannot edit it); let git in the receipts read it as qb
    git config --system --add safe.directory "$REPO"
fi
as_user() { if [ -n "$RUN_AS" ]; then runuser -u "$RUN_AS" -- env "$@"; else env "$@"; fi; }
USER_HOME="$([ -n "$RUN_AS" ] && getent passwd "$RUN_AS" | cut -d: -f6 || echo "$WORK/home")"
mkdir -p "$USER_HOME"; [ -n "$RUN_AS" ] && chown "$RUN_AS" "$USER_HOME"

# 4. the under-trained-token scan: reads only the embedding table, seconds per checkpoint
if [ -f "$BUNDLE/token_histogram.npy" ]; then
    for c in $CKPTS; do
        ck="$(dirname "$(ls "$BUNDLE/checkpoints/$c"/*/config.json | head -n1)")"
        mkdir -p "$OUT/undertrained"
        if as_user HOME="$USER_HOME" CUDA_VISIBLE_DEVICES=-1 PYTHONDONTWRITEBYTECODE=1 "$VENV/bin/python" \
              "$REPO/orrery-zero/eval/undertrained_tokens.py" --checkpoint "$ck" --histogram "$BUNDLE/token_histogram.npy" \
              --fim-rate "$FIM" --out "$OUT/undertrained/$c.json" >> "$VMLOG" 2>&1; then
            put "undertrained.$c.json" "$OUT/undertrained/$c.json" || true
        else
            FAILED_REASONS+=("undertrained scan $c"); log "undertrained scan failed for $c"
        fi
    done
else
    log "no token_histogram.npy in the bundle: the under-trained-token scan is skipped"
fi

# heartbeat: running logs and the VM log go out every 5 minutes
( while true; do sleep 300; put vm.log "$VMLOG" || true
    for f in "$WORK"/logs/*.log; do [ -f "$f" ] && put "$(basename "$f")" "$f" || true; done; done ) &
HEARTBEAT=$!

# 5. one quality_baseline process per checkpoint, threads split evenly
run_phase() {  # run_phase <mode> <labels...>
    local mode="$1"; shift
    local labels=("$@") n="${#labels[@]}" par="${PARALLEL:-$n}"
    [ "$par" -gt "$n" ] && par="$n"
    [ "$par" -ge 1 ] || par=1
    local threads=$(( THREADS_TOTAL / par )); [ "$threads" -ge 1 ] || threads=1
    log "phase $mode: ${labels[*]} ($par at a time, $threads threads each)"
    declare -A pid_label=()
    local next=0 running=0 done_pid label rc
    while [ "$next" -lt "$n" ] || [ "$running" -gt 0 ]; do
        while [ "$next" -lt "$n" ] && [ "$running" -lt "$par" ]; do
            label="${labels[$next]}"; next=$((next + 1))
            mkdir -p "$OUT/$mode/$label"
            [ -n "$RUN_AS" ] && chown -R "$RUN_AS" "$OUT/$mode"
            if [ -n "${QB_RUN_CMD:-}" ]; then
                # shellcheck disable=SC2086
                ( cd "$REPO" && as_user HOME="$USER_HOME" QB_ONLY="$label" QB_THREADS="$threads" bash -c "$QB_RUN_CMD" _ \
                    "$BUNDLE" "$OUT/$mode/$label" "--$mode" $EXTRA ) > "$WORK/logs/$mode.$label.log" 2>&1 &
            else
                # shellcheck disable=SC2086
                ( cd "$REPO" && as_user HOME="$USER_HOME" ORRERY_QB_DISPOSABLE_VM=1 QB_VENV="$VENV" QB_ONLY="$label" \
                    QB_THREADS="$threads" CUDA_VISIBLE_DEVICES=-1 \
                    ORRERY_MULTILANG_CACHE_DIR="$USER_HOME/cache/$mode-$label" \
                    QB_EXECUTION_ENVIRONMENT=disposable-gcp-vm \
                    bash "$REPO/orrery-zero/ops/quality_baseline_vm.sh" run "$BUNDLE" "$OUT/$mode/$label" "--$mode" $EXTRA ) \
                    > "$WORK/logs/$mode.$label.log" 2>&1 &
            fi
            pid_label[$!]="$label"; running=$((running + 1))
            log "started $mode $label (pid $!)"
        done
        wait -n -p done_pid; rc=$?
        label="${pid_label[$done_pid]:-}"; running=$((running - 1))
        [ -n "$label" ] || continue
        log "finished $mode $label exit=$rc"
        printf '{"label":"%s","mode":"%s","exit_code":%d,"utc":"%s"}\n' "$label" "$mode" "$rc" "$(date -u +%FT%TZ)" \
            > "$WORK/up/$mode.$label.status"
        tar -C "$OUT/$mode" -czf "$WORK/up/$mode.$label.out.tgz" "$label" || FAILED_REASONS+=("tar $mode $label")
        put "$mode.$label.out.tgz" "$WORK/up/$mode.$label.out.tgz" || FAILED_REASONS+=("upload $mode.$label.out.tgz")
        put "$mode.$label.log" "$WORK/logs/$mode.$label.log" || true
        put "$mode.$label.status" "$WORK/up/$mode.$label.status" || true
        [ "$rc" -eq 0 ] || FAILED_REASONS+=("$mode $label exit $rc")
    done
}

run_phase "$MODE" $CKPTS
if [ "$MODE" = quick ] && [ -n "$FULL_CKPTS" ]; then run_phase full $FULL_CKPTS; fi

kill "$HEARTBEAT" "$WATCHDOG" 2>/dev/null || true
for f in "$WORK"/logs/*.log; do [ -f "$f" ] && put "$(basename "$f")" "$f" || true; done
if [ "${#FAILED_REASONS[@]}" -eq 0 ]; then finish DONE; else finish FAILED; fi
