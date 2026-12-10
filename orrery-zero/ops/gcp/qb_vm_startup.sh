#!/usr/bin/env bash
# GCE startup script for the quality baseline on a disposable, credential-free CPU VM (Ubuntu 22.04/24.04).
# Design, launch commands and the security reasoning: orrery-zero/ops/gcp/README.md. Pass it with
# --metadata-from-file=startup-script=... (qb_gcp.py launch prints the whole command).
#
# The VM has NO service account and NO scopes. Everything crosses the boundary through V4 signed URLs that the operator
# put in the instance metadata (12 h at most, a limit of signing through impersonation):
#   qb-get-urls   JSON {name: signed GET url}   repo.bundle, common.tar, ckpt-<label>.tar (used at boot only)
#   qb-sha256     JSON {name: sha256}           every downloaded part is verified before it is used (fail closed)
#   qb-put-urls   JSON {name: signed POST url}  one resumable-session start URL per output object
# Runs take longer than 12 h, so the signed URLs are used ONCE, at boot, as root: for every output name a resumable upload
# session is opened (headers x-goog-resumable: start, x-goog-if-generation-match: 0, x-goog-content-length-range: 0,<cap>).
# A session URI is its own capability (about a week) and is kept root-only; each output object is later written once, by one
# PUT to its session. Objects are therefore write-once: vm.log and each <mode>.<label>.log are uploaded once at the end, and
# progress goes out as numbered objects progress.NN.txt (one per hour).
# Other metadata: qb-run, qb-bucket (log lines only), qb-mode (quick|full), qb-checkpoints (labels), qb-full-checkpoints
# (optional: after quick, full on this subset), qb-parallel, qb-threads (total torch threads, split evenly), qb-extra-args,
# qb-fim-rate, qb-poweroff (1), qb-max-hours (watchdog, default 40), qb-max-object-bytes (default 536870912).
#
# Isolation of model-generated code (it runs natively): one unprivileged user per checkpoint (qb1..qbN, private homes and
# output dirs, nothing shared), /proc mounted hidepid=invisible, and iptables/ip6tables owner rules that reject every packet of
# those uids except loopback (so neither the metadata server nor storage.googleapis.com is reachable). All of it is verified
# before any such code runs, each negative probe after a positive control (root reaches the probe, runuser works, the user can
# run curl), and the metadata server must list no service account (404 or empty); any failed or inconclusive check stops the
# run (FAILED). Private TMPDIR per user; the users are in cron.deny/at.deny. Root keeps egress for the uploads. No URL is ever put in
# an argument vector: curl gets it on stdin (-K -), JSON travels in environment variables.
#
# Output objects: <mode>.<label>.out.tgz, <mode>.<label>.log, <mode>.<label>.status, undertrained.<label>.json,
# progress.NN.txt, vm.log, then DONE or FAILED.
#
# Test hooks (not used on GCE): QB_METADATA_BASE (file:// directory, one file per key), QB_WORKDIR, QB_SECRETS_DIR,
# QB_RUN_AS= (empty: no users, no isolation, run as the current user), QB_RUN_AS=<prefix> (default qb), QB_SKIP_SETUP=1,
# QB_RUN_CMD (replaces the quality_baseline_vm.sh run command), QB_PROBE_URLS (the egress probes: root must reach each, the
# run users none; default the metadata server and storage.googleapis.com).
set -uo pipefail

MD_BASE="${QB_METADATA_BASE:-http://metadata.google.internal/computeMetadata/v1/instance/attributes}"
WORK="${QB_WORKDIR:-/var/lib/qb}"
SECRETS="${QB_SECRETS_DIR:-/run/qb-secrets}"
PREFIX="${QB_RUN_AS-qb}"
VENV="${QB_VENV:-$WORK/venv}"
SAFE_PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
NAME_RE='^[A-Za-z0-9][A-Za-z0-9._-]*$'
export PYTHONDONTWRITEBYTECODE=1 DEBIAN_FRONTEND=noninteractive
declare -A USER_OF=()
umask 077
mkdir -p "$WORK/up" "$WORK/logs" "$SECRETS/sessions"
chmod 700 "$SECRETS"
VMLOG="$WORK/vm.log"
: > "$VMLOG"   # root-only (umask 077): the run users have no reason to read it
umask 022
FAILED_REASONS=()

log() { printf '[%s] %s\n' "$(date -u +%FT%TZ)" "$*" | tee -a "$VMLOG" >&2; }
md() { curl -fsS -H 'Metadata-Flavor: Google' "$MD_BASE/$1" 2>/dev/null || true; }
jget() {  # jget <json> <key>: the JSON travels in the environment, never in argv
    QB_J="$1" python3 -c 'import json,os,sys
d=json.loads(os.environ.get("QB_J") or "{}")
v=d.get(sys.argv[1])
print("" if v is None else v)' "$2"
}
jkeys() { QB_J="$1" python3 -c 'import json,os
print("\n".join(json.loads(os.environ.get("QB_J") or "{}")))'; }
jmarker() {  # jmarker k v [k v ...]: a JSON object of strings, properly escaped
    python3 -c 'import json,sys; a=sys.argv[1:]; print(json.dumps(dict(zip(a[0::2], a[1::2]))))' "$@"
}
curlu() {  # curlu <url> <curl args...>: the URL goes through stdin (-K -)
    local url="$1"; shift
    case "$url" in *'"'*|*'\'*|*$'\n'*) return 2 ;; esac
    printf 'url = "%s"\n' "$url" | curl -K - "$@"
}

RUN="$(md qb-run)"; BUCKET="$(md qb-bucket)"; MODE="$(md qb-mode)"
CKPTS="$(md qb-checkpoints | tr ',' ' ')"; FULL_CKPTS="$(md qb-full-checkpoints | tr ',' ' ')"
PARALLEL="$(md qb-parallel)"; THREADS_TOTAL="$(md qb-threads)"; EXTRA="$(md qb-extra-args)"
FIM="$(md qb-fim-rate)"; POWEROFF="$(md qb-poweroff)"; MAXH="$(md qb-max-hours)"; MAX_OBJ="$(md qb-max-object-bytes)"
GET_URLS="$(md qb-get-urls)"; PUT_URLS="$(md qb-put-urls)"; SHA256S="$(md qb-sha256)"
: "${MODE:=quick}" "${POWEROFF:=1}" "${MAXH:=40}" "${FIM:=0}" "${MAX_OBJ:=536870912}"
: "${THREADS_TOTAL:=$(nproc)}"

put() {  # put <object name> <file>: one PUT to the object's resumable session (write-once)
    local name="$1" file="$2" sess
    sess="$(cat "$SECRETS/sessions/$name" 2>/dev/null)"
    [ -n "$sess" ] || { echo "[$(date -u +%FT%TZ)] no upload session for $name" >> "$VMLOG"; return 1; }
    curlu "$sess" -fsS --retry 5 --retry-delay 10 --retry-all-errors -o /dev/null -T "$file" \
        || { echo "[$(date -u +%FT%TZ)] upload of $name failed" >> "$VMLOG"; return 1; }
}

open_session() {  # open_session <name>: POST the signed start URL, keep the Location (the session URI) root-only
    local name="$1" url loc
    url="$(jget "$PUT_URLS" "$name")"
    [ -n "$url" ] || return 1
    loc="$(curlu "$url" -fsS --retry 3 --retry-delay 5 --retry-all-errors -X POST -d '' -D - -o /dev/null \
            -H 'Content-Type:' -H 'x-goog-resumable: start' -H "x-goog-content-length-range: 0,$MAX_OBJ" \
            -H 'x-goog-if-generation-match: 0' | tr -d '\r' | awk 'tolower($1)=="location:"{print $2; exit}')"
    [ -n "$loc" ] || return 1
    ( umask 077; printf '%s' "$loc" > "$SECRETS/sessions/$name" )
}

stop_bg() {  # stop_bg <pid...>: a background loop and its current child (its sleep), so nothing outlives the script
    local pid kids
    for pid in "$@"; do
        [ -n "$pid" ] || continue
        kids="$(pgrep -P "$pid" 2>/dev/null)"
        kill "$pid" 2>/dev/null
        # shellcheck disable=SC2086
        [ -n "$kids" ] && kill $kids 2>/dev/null
    done
    return 0
}

finish() {  # finish <FAILED|DONE>: last uploads, then power off
    local marker="$1" u
    log "finishing: $marker"
    for u in "${USER_OF[@]}"; do [ -n "$u" ] && { pkill -KILL -u "$u" 2>/dev/null || true; }; done
    stop_bg "${HEARTBEAT:-}" "${WATCHDOG:-}"
    put vm.log "$VMLOG" || true
    jmarker run "$RUN" marker "$marker" utc "$(date -u +%FT%TZ)" reasons "${FAILED_REASONS[*]:-}" > "$WORK/marker.json"
    put "$marker" "$WORK/marker.json" || true
    if [ "$POWEROFF" = 1 ]; then shutdown -h now || poweroff -f; fi
    [ "$marker" = DONE ] && exit 0 || exit 1
}
fail() { FAILED_REASONS+=("$*"); log "FAIL: $*"; finish FAILED; }

log "run=$RUN bucket=$BUCKET mode=$MODE checkpoints='$CKPTS' full='$FULL_CKPTS' threads=$THREADS_TOTAL parallel='${PARALLEL}'"
[[ "$RUN" =~ $NAME_RE ]] || fail "qb-run is not a safe name"
[ -n "$CKPTS" ] || fail "metadata qb-checkpoints missing"
for c in $CKPTS $FULL_CKPTS; do [[ "$c" =~ $NAME_RE ]] || fail "unsafe checkpoint label"; done
case "$MODE" in quick|full) ;; *) fail "qb-mode must be quick or full, got '$MODE'" ;; esac
[ -n "$GET_URLS" ] && [ -n "$PUT_URLS" ] && [ -n "$SHA256S" ] || fail "metadata qb-get-urls / qb-put-urls / qb-sha256 missing"
for c in $FULL_CKPTS; do case " $CKPTS " in *" $c "*) ;; *) fail "qb-full-checkpoints entry $c is not in qb-checkpoints" ;; esac; done

# 0. every output object gets its resumable session now, while the signed URLs are fresh (root, before any untrusted code)
nsess=0
for name in $(jkeys "$PUT_URLS"); do
    [[ "$name" =~ $NAME_RE ]] || fail "unsafe output name in qb-put-urls"
    open_session "$name" || fail "could not open an upload session for $name"
    nsess=$((nsess + 1))
done
log "opened $nsess upload sessions"

# numbers from the metadata are checked before any arithmetic uses them (bash arithmetic would evaluate an expression)
for v in "$MAXH" "$MAX_OBJ" "$THREADS_TOTAL" "${PARALLEL:-1}"; do [[ "$v" =~ ^[0-9]{1,12}$ ]] || fail "non-numeric metadata value"; done
[ "$MAXH" -ge 1 ] || fail "qb-max-hours must be at least 1"

# watchdog: a stuck run must not keep billing (it fires one hour before --max-run-duration)
( sleep $((MAXH * 3600)); FAILED_REASONS+=("watchdog: exceeded ${MAXH}h"); log "watchdog fired"
  jmarker run "$RUN" marker FAILED reasons watchdog > "$WORK/wd.json"
  put vm.log "$VMLOG" || true; put FAILED "$WORK/wd.json" || true
  if [ "$POWEROFF" = 1 ]; then shutdown -h now || poweroff -f; fi ) &
WATCHDOG=$!

fetch() {  # fetch <part name> <dest file>: signed GET, then sha256 check
    local name="$1" dest="$2" url want got
    url="$(jget "$GET_URLS" "$name")"; want="$(jget "$SHA256S" "$name")"
    [ -n "$url" ] && [ -n "$want" ] || { log "no url or sha256 for $name"; return 1; }
    curlu "$url" -fsS --retry 5 --retry-delay 10 --retry-all-errors -o "$dest" || { log "download of $name failed"; return 1; }
    got="$(sha256sum "$dest" | cut -d' ' -f1)"
    [ "$got" = "$want" ] || { log "sha256 mismatch for $name: $got != $want"; return 1; }
    log "fetched $name ($(stat -c %s "$dest") bytes, sha256 ok)"
}

# 1. the repository (a git bundle, so receipts record the exact commit)
command -v git >/dev/null 2>&1 || { apt-get update -qq && apt-get install -y -qq git; } || fail "could not install git"
fetch repo.bundle "$WORK/repo.bundle" || fail "repo.bundle"
REPO="$WORK/repo"
rm -rf "$REPO"
git clone -q "$WORK/repo.bundle" "$REPO" || fail "git clone of repo.bundle"
log "repository at $(git -C "$REPO" rev-parse HEAD): $(git -C "$REPO" log -1 --format=%s)"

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

# 3. one user per checkpoint, then the isolation, then the output directories, all before any untrusted code runs
i=0
for c in $CKPTS; do i=$((i + 1)); USER_OF[$c]="${PREFIX:+$PREFIX$i}"; done
OUT="$WORK/out"; mkdir -p "$OUT"
PROBES="${QB_PROBE_URLS:-http://169.254.169.254/computeMetadata/v1/ https://storage.googleapis.com/}"
probe() { curl -sS --max-time 8 -o /dev/null -H 'Metadata-Flavor: Google' "$1"; }  # any HTTP answer is exit 0 (no -f)
if [ -n "$PREFIX" ]; then
    [ "$(id -u)" = 0 ] || fail "isolation needs root"
    for c in $CKPTS; do
        u="${USER_OF[$c]}"
        id "$u" >/dev/null 2>&1 || useradd -m -s /bin/bash "$u" || fail "useradd $u"
        chmod 700 "$(getent passwd "$u" | cut -d: -f6)"
        for f in /etc/cron.deny /etc/at.deny; do grep -qx "$u" "$f" 2>/dev/null || echo "$u" >> "$f"; done  # no jobs that outlive pkill
    done
    chmod -R a+rX "$REPO" "$BUNDLE_ROOT" "$VENV" 2>/dev/null || true
    chmod 755 "$WORK"
    git config --system --add safe.directory "$REPO"

    command -v iptables >/dev/null 2>&1 && command -v ip6tables >/dev/null 2>&1 || fail "isolation: iptables/ip6tables missing"
    for c in $CKPTS; do
        uid="$(id -u "${USER_OF[$c]}")"
        for ipt in iptables ip6tables; do
            # inserted at the top in reverse order: DNS on lo rejected, lo accepted, everything else rejected
            "$ipt" -I OUTPUT 1 -m owner --uid-owner "$uid" -m comment --comment qb-isolation -j REJECT \
                && "$ipt" -I OUTPUT 1 -o lo -m owner --uid-owner "$uid" -m comment --comment qb-isolation -j ACCEPT \
                && "$ipt" -I OUTPUT 1 -o lo -p tcp --dport 53 -m owner --uid-owner "$uid" -m comment --comment qb-isolation -j REJECT \
                && "$ipt" -I OUTPUT 1 -o lo -p udp --dport 53 -m owner --uid-owner "$uid" -m comment --comment qb-isolation -j REJECT \
                || fail "isolation: could not install $ipt rules for uid $uid"
            [ "$("$ipt" -S OUTPUT | grep -c -- "--uid-owner $uid ")" -ge 4 ] || fail "isolation: $ipt rules for uid $uid not present"
        done
    done
    mount -o remount,hidepid=invisible /proc || fail "isolation: could not remount /proc with hidepid=invisible"
    awk '$2 == "/proc" && $3 == "proc"' /proc/mounts | tail -n 1 | grep -Eq 'hidepid=(invisible|2)' || fail "isolation: /proc is not mounted hidepid=invisible"

    # positive controls first: without them each negative check below could pass for the wrong reason (no network, no curl,
    # a broken runuser). Root must reach every probe (root keeps egress for the uploads) and read /proc/1/cmdline.
    for p in $PROBES; do probe "$p" 2>/dev/null || fail "isolation control: root cannot reach $p"; done
    [ -n "$(tr -d '\0' < /proc/1/cmdline 2>/dev/null)" ] || fail "isolation control: root cannot read /proc/1/cmdline"
    for c in $CKPTS; do
        u="${USER_OF[$c]}"
        [ "$(runuser -u "$u" -- id -u 2>/dev/null)" = "$(id -u "$u")" ] || fail "isolation control: runuser -u $u does not work"
        runuser -u "$u" -- cat /proc/self/cmdline >/dev/null 2>&1 || fail "isolation control: $u cannot read its own /proc entry"
        runuser -u "$u" -- curl --version >/dev/null 2>&1 || fail "isolation control: $u cannot run curl"
        if runuser -u "$u" -- cat /proc/1/cmdline >/dev/null 2>&1; then fail "isolation: $u can read /proc/1/cmdline"; fi
        for p in $PROBES; do
            runuser -u "$u" -- curl -sS --max-time 8 -o /dev/null -H 'Metadata-Flavor: Google' "$p" >/dev/null 2>&1; rc=$?
            # 6: no name resolution, 7: connection refused (REJECT), 28: timeout; anything else is not proof of a block
            case "$rc" in
                6|7|28) ;;
                0) fail "isolation: $u reaches $p" ;;
                *) fail "isolation: probe of $p as $u is inconclusive (curl exit $rc)" ;;
            esac
        done
    done
    log "isolation verified for ${#USER_OF[@]} users (iptables, ip6tables, hidepid, probes: $PROBES)"
fi
# the VM has no service account: the listing is 404 or empty, anything else (a token source, an unreachable server) fails closed
SA_URL="${MD_BASE%/attributes}/service-accounts/"
case "$SA_URL" in
    file://*) sa_dir="${SA_URL#file://}"
              [ ! -e "$sa_dir" ] || [ -z "$(ls -A "$sa_dir" 2>/dev/null)" ] || fail "isolation: the metadata server lists service accounts" ;;
    *) sa_out="$(curl -sS --max-time 8 -H 'Metadata-Flavor: Google' -w '\n%{http_code}' "$SA_URL" 2>/dev/null)"; sa_rc=$?
       sa_code="${sa_out##*$'\n'}"; sa_body="${sa_out%$'\n'*}"; sa_body="${sa_body//[[:space:]]/}"
       { [ "$sa_rc" -eq 0 ] && { [ "$sa_code" = 404 ] || { [ "$sa_code" = 200 ] && [ -z "$sa_body" ]; }; }; } \
           || fail "isolation: service-accounts/ answered HTTP $sa_code (curl exit $sa_rc), expected 404 or empty" ;;
esac
log "metadata service-accounts/: none"

user_home() { if [ -n "$PREFIX" ]; then getent passwd "${USER_OF[$1]}" | cut -d: -f6; else echo "$WORK/home"; fi; }
mkout() {  # mkout <dir> <label>: a directory only that label's user can use (root-owned in the no-users test mode)
    if [ -n "$PREFIX" ]; then install -d -o "${USER_OF[$2]}" -m 700 "$1"; else install -d -m 700 "$1"; fi
}
mkdir -p "$OUT/undertrained" "$OUT/$MODE" "$WORK/home"
[ -n "$FULL_CKPTS" ] && mkdir -p "$OUT/full"
for c in $CKPTS; do
    mkout "$OUT/undertrained/$c" "$c"; mkout "$OUT/$MODE/$c" "$c"
    mkout "$(user_home "$c")/tmp" "$c"   # a private TMPDIR: no shared /tmp paths between checkpoints' tools
done
for c in $FULL_CKPTS; do mkout "$OUT/full/$c" "$c"; done

as_user() {  # as_user <label> <env args...>: a clean environment, as that label's user
    local label="$1"; shift
    if [ -n "$PREFIX" ]; then
        runuser -u "${USER_OF[$label]}" -- env -i PATH="$SAFE_PATH" LANG=C.UTF-8 TMPDIR="$(user_home "$label")/tmp" "$@"
    else
        env -i PATH="$PATH" LANG=C.UTF-8 TMPDIR="$WORK/home/tmp" "$@"
    fi
}
kill_user() {  # kill_user <label>: SIGKILL every process of that user until none is left (a forking process can race one pkill)
    [ -n "$PREFIX" ] || return 0
    local u="${USER_OF[$1]}" k
    for k in 1 2 3 4 5 6 7 8 9 10; do
        pkill -KILL -u "$u" 2>/dev/null
        pgrep -u "$u" >/dev/null 2>&1 || return 0
        sleep 0.5
    done
    log "processes of $u survived 10 rounds of pkill -KILL"; return 1
}

# 4. the under-trained-token scan: reads only the embedding table, seconds per checkpoint
if [ -f "$BUNDLE/token_histogram.npy" ]; then
    for c in $CKPTS; do
        ck="$(dirname "$(ls "$BUNDLE/checkpoints/$c"/*/config.json | head -n1)")"
        if as_user "$c" HOME="$(user_home "$c")" CUDA_VISIBLE_DEVICES=-1 PYTHONDONTWRITEBYTECODE=1 "$VENV/bin/python" \
              "$REPO/orrery-zero/eval/undertrained_tokens.py" --checkpoint "$ck" --histogram "$BUNDLE/token_histogram.npy" \
              --fim-rate "$FIM" --out "$OUT/undertrained/$c/report.json" >> "$VMLOG" 2>&1; then
            kill_user "$c" || FAILED_REASONS+=("$c: processes survived pkill")
            put "undertrained.$c.json" "$OUT/undertrained/$c/report.json" || true
        else
            kill_user "$c"; FAILED_REASONS+=("undertrained scan $c"); log "undertrained scan failed for $c"
        fi
    done
else
    log "no token_histogram.npy in the bundle: the under-trained-token scan is skipped"
fi

# hourly progress: numbered, write-once objects
( n=0; while [ "$n" -lt $((MAXH + 2)) ]; do
    sleep 3600
    f="$WORK/up/progress.$(printf '%02d' "$n").txt"
    { date -u +%FT%TZ; tail -n 100 "$VMLOG"; for l in "$WORK"/logs/*.log; do [ -f "$l" ] && { echo "== $(basename "$l")"; tail -n 20 "$l"; }; done; } > "$f"
    put "progress.$(printf '%02d' "$n").txt" "$f" || true
    n=$((n + 1))
done ) &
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
    local next=0 running=0 done_pid label rc home
    while [ "$next" -lt "$n" ] || [ "$running" -gt 0 ]; do
        while [ "$next" -lt "$n" ] && [ "$running" -lt "$par" ]; do
            label="${labels[$next]}"; next=$((next + 1)); home="$(user_home "$label")"
            if [ -n "${QB_RUN_CMD:-}" ]; then
                # shellcheck disable=SC2086
                ( cd "$REPO" && as_user "$label" HOME="$home" QB_ONLY="$label" QB_THREADS="$threads" bash -c "$QB_RUN_CMD" _ \
                    "$BUNDLE" "$OUT/$mode/$label" "--$mode" $EXTRA ) > "$WORK/logs/$mode.$label.log" 2>&1 &
            else
                # shellcheck disable=SC2086
                ( cd "$REPO" && as_user "$label" HOME="$home" ORRERY_QB_DISPOSABLE_VM=1 QB_VENV="$VENV" QB_ONLY="$label" \
                    QB_THREADS="$threads" CUDA_VISIBLE_DEVICES=-1 \
                    ORRERY_MULTILANG_CACHE_DIR="$home/cache/$mode-$label" \
                    QB_EXECUTION_ENVIRONMENT=disposable-gcp-vm \
                    bash "$REPO/orrery-zero/ops/quality_baseline_vm.sh" run "$BUNDLE" "$OUT/$mode/$label" "--$mode" $EXTRA ) \
                    > "$WORK/logs/$mode.$label.log" 2>&1 &
            fi
            pid_label[$!]="$label"; running=$((running + 1))
            log "started $mode $label (pid $!)"
        done
        wait -n -p done_pid; rc=$?
        label="${pid_label[$done_pid]:-}"
        [ -n "$label" ] || continue
        running=$((running - 1))
        # nothing of that user may still run (or write) while its output is archived
        kill_user "$label" || FAILED_REASONS+=("$label: processes survived pkill")
        log "finished $mode $label exit=$rc"
        jmarker label "$label" mode "$mode" exit_code "$rc" utc "$(date -u +%FT%TZ)" > "$WORK/up/$mode.$label.status"
        tar -C "$OUT/$mode" -czf "$WORK/up/$mode.$label.out.tgz" "$label" || FAILED_REASONS+=("tar $mode $label")
        put "$mode.$label.out.tgz" "$WORK/up/$mode.$label.out.tgz" || FAILED_REASONS+=("upload $mode.$label.out.tgz")
        put "$mode.$label.log" "$WORK/logs/$mode.$label.log" || true
        put "$mode.$label.status" "$WORK/up/$mode.$label.status" || true
        [ "$rc" -eq 0 ] || FAILED_REASONS+=("$mode $label exit $rc")
    done
}

run_phase "$MODE" $CKPTS
if [ "$MODE" = quick ] && [ -n "$FULL_CKPTS" ]; then run_phase full $FULL_CKPTS; fi

if [ "${#FAILED_REASONS[@]}" -eq 0 ]; then finish DONE; else finish FAILED; fi
