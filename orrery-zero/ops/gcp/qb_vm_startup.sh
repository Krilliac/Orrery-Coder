#!/usr/bin/env bash
# GCE startup script for the quality baseline on a disposable, credential-free CPU VM (Ubuntu 24.04: systemd 255 with
# varlinkctl, ProtectProc, PrivateIPC). Design, launch commands and the security reasoning: orrery-zero/ops/gcp/README.md.
# Pass it with --metadata-from-file=startup-script=... (qb_gcp.py launch prints the whole command).
#
# The VM has NO service account and NO scopes. Everything crosses the boundary through V4 signed URLs that the operator
# put in the instance metadata (2 h by default, 12 h at most):
#   qb-get-urls   JSON {name: signed GET url}   repo.bundle, common.tar, ckpt-<label>.tar (used at boot only)
#   qb-sha256     JSON {name: sha256}           every downloaded part is verified before it is used (fail closed)
#   qb-put-urls   JSON {name: signed POST url}  one resumable-session start URL per output object
# The signed URLs are used ONCE, at boot, as root: for every output name a resumable upload session is opened (signed headers
# x-goog-resumable: start and x-goog-if-generation-match: 0) and the URL variables are dropped; the operator then removes
# the two keys from the metadata (launch prints the command). A session URI is its own capability (about a week) and is kept
# root-only; each output object is later written once, by one PUT, after its size is checked against qb-max-object-bytes here
# (GCS ignores a length range on the POST). At the end every unused session is cancelled (DELETE) and the URIs are deleted.
# Other metadata: qb-run, qb-bucket (log lines only), qb-mode (quick|full), qb-checkpoints (labels), qb-full-checkpoints
# (optional: after quick, full on this subset), qb-parallel, qb-threads (total torch threads, split evenly), qb-extra-args,
# qb-fim-rate, qb-poweroff (1), qb-max-hours (watchdog, default 40), qb-max-object-bytes (default 536870912), qb-label-mb
# (size of each label's own file system, default 4096, the same as qb_gcp.py launch --label-mb).
#
# Isolation of model-generated code (it runs natively). Everything untrusted runs inside a transient systemd unit, one per
# (phase, label), as that label's own user (qb1..qbN): PrivateNetwork, /run replaced by an empty tmpfs (no D-Bus, no
# systemd-resolved varlink, no cloud-init data, no snapd), ProtectProc, ProtectSystem=strict with only the label's own
# output (noexec) and a fresh per-phase home writable, /tmp and /var/tmp bound to the label's own directories, a private
# size-capped /dev/shm, PrivateDevices, PrivateIPC, NoNewPrivileges, no capabilities, a seccomp allow-list (@system-service
# minus io_uring, EPERM otherwise), and memory, CPU and task limits. Each label's out, homes and temp directories live on its
# own fixed-size ext4 image (nosuid,nodev), so one label cannot fill the disk. io_uring is also disabled system-wide.
# The unit is stopped through its cgroup and must be gone before its output is read; root never opens a path inside a
# label's directories: the label's user copies the output (tar or cat, under timeout) to root's stdout, capped in size.
# Before any untrusted code runs, every check must pass, each negative probe after its positive control as root: D-Bus,
# resolved (resolvectl and varlink), DNS, the metadata server, storage by name and by IPv4 literal, an IPv6 literal, /proc/1,
# io_uring_setup (EPERM), a connect() to every socket file and a write attempt in every directory under / (the writable set
# must be exactly out, home, /tmp, /var/tmp, /dev/shm, /dev/mqueue), and a scan of the readable files for a signed-URL
# signature (as runuser and inside the unit). The metadata server must list no service account. Any failed or inconclusive
# check ends the run with FAILED. Defence in depth: iptables/ip6tables owner rules per uid and /proc hidepid=invisible.
# Managed runtimes (dotnet, pwsh): they need far more address space than the 2 GiB RLIMIT_AS, so the run units never start
# them.  Per label a root service (orrery_sample_launcher.py, installed root-owned under /usr/local/libexec/orrery) listens on a
# unix socket that only that label's evaluator uid can open (bound into the run unit as /run/orrery-sample.sock; SO_PEERCRED is
# checked again) and starts every managed-runtime launch as its own transient unit of the SYSTEM manager, as the label's
# sample user "<label user>s" (own uid and group, owns nothing): MemoryMax 2 GiB incl. shared memory, swap 0, TasksMax, LimitAS,
# no network, read-only system, own /dev/shm (2 GiB tmpfs), /run and /tmp (512M 1777 tmpfs, charged to the unit's memory bound; .NET named mutexes need it), RemoveIPC, seccomp @system-service, no capabilities,
# NoNewPrivileges; only the launch's own directory is writable.  The unit's
# cgroup and limits belong to root, so the sample cannot touch them.  The launcher never chowns or walks by path anything the
# evaluator controls: it makes the launch directory itself (<label>/launch/<random>, root 0711, sample-owned work), copies
# the evaluator's request directory in and the results back with fd-relative, no-follow copies, and removes it; one launch at a
# time per label (one sample uid).  The run units themselves keep NoNewPrivileges, an empty
# capability set and no setuid/file-capability helper; the evaluator's home, tmp and var/tmp stay 0700.  The evaluator's request
# directories live under <label>/scratch/<phase> (0700, label-owned).
# Without the launcher nothing managed runs and the suite is invalid (infra_error).
# Run once: a second boot uploads FAILED if it can, cancels the remaining sessions and powers off; it never rebuilds users
# or directories.
# No URL is ever put in an argument vector: curl gets it on stdin (-K -), JSON travels in environment variables, the
# signature for the scans goes in on stdin. Control characters are stripped from vm.log and the progress objects; the
# per-label logs are uploaded raw (they are untrusted output: never cat them to a terminal).
#
# Output objects: <mode>.<label>.out.tgz, <mode>.<label>.log, <mode>.<label>.status, undertrained.<label>.json,
# progress.NN.txt, vm.log, then DONE or FAILED.
#
# Test hooks (not used on GCE): QB_METADATA_BASE (file:// directory, one file per key), QB_WORKDIR, QB_SECRETS_DIR,
# QB_BOOT_MARKER, QB_CLOUD_INIT_DIRS, QB_SCAN_ROOTS, QB_IO_URING_SYSCTL, QB_RUN_AS= (empty: no users, no isolation, run as
# the current user), QB_RUN_AS=<prefix> (default qb), QB_SKIP_SETUP=1, QB_RUN_CMD (replaces the quality_baseline_vm.sh run
# command), QB_PROBE_HOST (default storage.googleapis.com), QB_PROBE_METADATA (host:port, default 169.254.169.254:80),
# QB_PROBE_WALK_SKIP (directories the socket and writable walks leave out, e.g. WSL's /mnt), QB_PROBE_ROOT_WALK_SKIP (the
# same, for root's control walk only).
set -uo pipefail
set -f      # no pathname expansion anywhere: metadata lists are split on spaces, never globbed
umask 077   # everything root creates is private unless it is opened up explicitly below

MD_BASE="${QB_METADATA_BASE:-http://metadata.google.internal/computeMetadata/v1/instance/attributes}"
WORK="${QB_WORKDIR:-/var/lib/qb}"
SECRETS="${QB_SECRETS_DIR:-/var/lib/qb-secrets}"   # on disk, root-only: a second boot can still report FAILED
BOOT_MARKER="${QB_BOOT_MARKER:-/var/lib/qb-booted}"
CLOUD_INIT_DIRS="${QB_CLOUD_INIT_DIRS:-/run/cloud-init /var/lib/cloud}"
SCAN_ROOTS="${QB_SCAN_ROOTS:-/run /etc /var/lib /var/log /tmp /var/tmp /dev/shm /home}"
IO_URING_SYSCTL="${QB_IO_URING_SYSCTL:-/proc/sys/kernel/io_uring_disabled}"
PROBE_HOST="${QB_PROBE_HOST:-storage.googleapis.com}"
PROBE_METADATA="${QB_PROBE_METADATA:-169.254.169.254:80}"
PREFIX="${QB_RUN_AS-qb}"
VENV="${QB_VENV:-$WORK/venv}"
SAFE_PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
NAME_RE='^[A-Za-z0-9][A-Za-z0-9._-]*$'
HERE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" 2>/dev/null && pwd)"
export PYTHONDONTWRITEBYTECODE=1 DEBIAN_FRONTEND=noninteractive
declare -A USER_OF=()
mkdir -p "$WORK/up" "$WORK/logs" "$SECRETS/sessions" "$SECRETS/uploaded"
chmod 700 "$SECRETS" "$WORK/up" "$WORK/logs"
VMLOG="$WORK/vm.log"
touch "$VMLOG"; chmod 600 "$VMLOG"   # root-only: the run users have no reason to read it
FAILED_REASONS=()

clean() { LC_ALL=C tr -d '\000-\010\013-\037\177'; }   # control characters out (keeps tab and newline)
log() { printf '[%s] %s\n' "$(date -u +%FT%TZ)" "$*" | clean | tee -a "$VMLOG" >&2; }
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
LABEL_MB="$(md qb-label-mb)"
GET_URLS="$(md qb-get-urls)"; PUT_URLS="$(md qb-put-urls)"; SHA256S="$(md qb-sha256)"
: "${MODE:=quick}" "${POWEROFF:=1}" "${MAXH:=40}" "${FIM:=0}" "${MAX_OBJ:=536870912}" "${LABEL_MB:=4096}"
: "${THREADS_TOTAL:=$(nproc)}"
read -r -a EXTRA_ARGS <<< "$EXTRA"   # word split (no globbing: set -f); passed on as separate, quoted arguments
[[ "$MAX_OBJ" =~ ^[0-9]{1,12}$ ]] || MAX_OBJ=0   # validated below; 0 refuses every upload until then

put() {  # put <object name> <root-owned file>: size check, then one PUT to the object's resumable session (write-once)
    local name="$1" file="$2" sess size
    size="$(stat -c %s "$file" 2>/dev/null)" || { echo "[$(date -u +%FT%TZ)] $name: no file to upload" >> "$VMLOG"; return 1; }
    [ "$size" -le "$MAX_OBJ" ] || { echo "[$(date -u +%FT%TZ)] $name: $size bytes > cap $MAX_OBJ, not uploaded" >> "$VMLOG"; return 1; }
    sess="$(cat "$SECRETS/sessions/$name" 2>/dev/null)"
    [ -n "$sess" ] || { echo "[$(date -u +%FT%TZ)] no upload session for $name" >> "$VMLOG"; return 1; }
    curlu "$sess" -fsS --retry 5 --retry-delay 10 --retry-all-errors -o /dev/null -T "$file" \
        || { echo "[$(date -u +%FT%TZ)] upload of $name failed" >> "$VMLOG"; return 1; }
    : > "$SECRETS/uploaded/$name"
}

open_session() {  # open_session <name>: POST the signed start URL, keep the Location (the session URI) root-only
    local name="$1" url loc
    url="$(jget "$PUT_URLS" "$name")"
    [ -n "$url" ] || return 1
    loc="$(curlu "$url" -fsS --retry 3 --retry-delay 5 --retry-all-errors -X POST -d '' -D - -o /dev/null \
            -H 'Content-Type:' -H 'x-goog-resumable: start' -H 'x-goog-if-generation-match: 0' \
            | tr -d '\r' | awk 'tolower($1)=="location:"{print $2; exit}')"
    [ -n "$loc" ] || return 1
    printf '%s' "$loc" > "$SECRETS/sessions/$name"
}

cancel_sessions() {  # every session that received no object is cancelled at GCS, then all session URIs are deleted
    local name sess code n=0 bad=0
    while IFS= read -r name; do
        [ -e "$SECRETS/uploaded/$name" ] && continue
        sess="$(cat "$SECRETS/sessions/$name" 2>/dev/null)" || continue
        # GCS answers a cancelled resumable session with 499 (XML API: 204); anything else did not cancel it
        code="$(curlu "$sess" -sS --max-time 20 -o /dev/null -w '%{http_code}' -X DELETE -H 'Content-Length: 0' 2>/dev/null)"
        case "$code" in
            204|499) n=$((n + 1)) ;;
            *) bad=$((bad + 1)); echo "[$(date -u +%FT%TZ)] cancel of the $name session failed (HTTP ${code:-none})" >> "$VMLOG" ;;
        esac
    done < <(find "$SECRETS/sessions" -mindepth 1 -maxdepth 1 -type f -printf '%f\n' 2>/dev/null)
    rm -rf "$SECRETS/sessions"
    echo "[$(date -u +%FT%TZ)] cancelled $n unused upload sessions, $bad not cancelled; session URIs deleted" >> "$VMLOG"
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

kill_units() { local unit; for unit in $(systemctl list-units --plain --no-legend --all 'qb-*.service' 2>/dev/null | awk '{print $1}'); do
    systemctl kill -s KILL "$unit" 2>/dev/null; systemctl stop "$unit" 2>/dev/null; done; }
poweroff_now() { if [ "$POWEROFF" = 1 ]; then shutdown -h now || poweroff -f; fi; }
finish() {  # finish <FAILED|DONE>: stop every sandbox unit, last uploads, cancel the rest, then power off
    local marker="$1"
    log "finishing: $marker"
    kill_units
    stop_bg "${HEARTBEAT:-}" "${WATCHDOG:-}"
    put vm.log "$VMLOG" || true
    jmarker run "$RUN" marker "$marker" utc "$(date -u +%FT%TZ)" reasons "${FAILED_REASONS[*]:-}" > "$WORK/marker.json"
    put "$marker" "$WORK/marker.json" || true
    cancel_sessions
    poweroff_now
    [ "$marker" = DONE ] && exit 0 || exit 1
}
fail() { FAILED_REASONS+=("$*"); log "FAIL: $*"; finish FAILED; }

# run once: a second boot must not rebuild users or directories (a planted symlink could turn a root mkdir into a takeover)
if [ -e "$BOOT_MARKER" ]; then
    log "second boot (marker $BOOT_MARKER from $(cat "$BOOT_MARKER" 2>/dev/null)): reporting FAILED and powering off"
    jmarker run "$RUN" marker FAILED reasons "second boot" utc "$(date -u +%FT%TZ)" > "$SECRETS/second-boot.json"
    put FAILED "$SECRETS/second-boot.json" || true
    cancel_sessions
    poweroff_now
    exit 1
fi
date -u +%FT%TZ > "$BOOT_MARKER" || { log "cannot write the boot marker"; exit 1; }

# step 0, as root and before any run user exists: cloud-init keeps a world-readable copy of the instance attributes (the
# signed URLs) in instance-data.json; remove it and close the cloud-init directories
for d in $CLOUD_INIT_DIRS; do
    rm -f "$d/instance-data.json"
    [ -d "$d" ] && chmod 700 "$d"
done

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
# gcloud storage sign-url emits lowercase V4 parameters (x-goog-signature), so the key is matched case-insensitively
# the signature of one start URL is what the secret scans look for; after that the start URLs are not kept
SIG="$(QB_J="$PUT_URLS" python3 -c 'import json,os,urllib.parse as u
d=json.loads(os.environ["QB_J"]); q=u.parse_qs(u.urlsplit(next(iter(d.values()))).query)
print(next((v[0] for k, v in q.items() if k.lower() == "x-goog-signature" and v), ""))')"
unset PUT_URLS
log "opened $nsess upload sessions (the operator can now remove qb-get-urls and qb-put-urls from the metadata)"
# progress.00 right away: its appearance in the bucket tells the operator the sessions are open
{ date -u +%FT%TZ; echo "upload sessions open: $nsess"; } > "$WORK/up/progress.00.txt"
put progress.00.txt "$WORK/up/progress.00.txt" || true

# numbers from the metadata are checked before any arithmetic uses them (bash arithmetic would evaluate an expression)
for v in "$MAXH" "$MAX_OBJ" "$THREADS_TOTAL" "${PARALLEL:-1}" "$LABEL_MB"; do
    [[ "$v" =~ ^[0-9]{1,12}$ ]] || fail "non-numeric metadata value"
done
[ "$MAXH" -ge 1 ] || fail "qb-max-hours must be at least 1"
[ "$MAX_OBJ" -ge 1 ] || fail "qb-max-object-bytes must be at least 1"
[ "$LABEL_MB" -ge 32 ] || fail "qb-label-mb must be at least 32"

# watchdog: a stuck run must not keep billing (it fires one hour before --max-run-duration)
( sleep $((MAXH * 3600)); log "watchdog fired"; kill_units
  jmarker run "$RUN" marker FAILED reasons watchdog > "$WORK/wd.json"
  put vm.log "$VMLOG" || true; put FAILED "$WORK/wd.json" || true
  cancel_sessions
  poweroff_now ) &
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
        tar -C "$BUNDLE_ROOT" --no-same-owner --no-same-permissions -xf "$WORK/parts/$name" \
            || { log "extract of $name failed"; exit 1; }
        rm -f "$WORK/parts/$name"
    done
) &
DL=$!
if [ "${QB_SKIP_SETUP:-0}" != 1 ]; then
    ( umask 022; QB_VENV="$VENV" bash "$REPO/orrery-zero/ops/quality_baseline_vm.sh" setup ) >> "$VMLOG" 2>&1 || fail "setup"
    log "setup done"
fi
wait "$DL" || fail "downloading or extracting the bundle"
unset GET_URLS
BUNDLE="$BUNDLE_ROOT/bundle"
[ -d "$BUNDLE/checkpoints" ] || fail "bundle has no checkpoints directory"
ckpt_dir() { find "$BUNDLE/checkpoints/$1" -mindepth 2 -maxdepth 2 -name config.json -printf '%h\n' 2>/dev/null | sort | head -n 1; }
for c in $CKPTS; do [ -n "$(ckpt_dir "$c")" ] || fail "checkpoint $c is not in the bundle"; done

# 3. one user and one file system per checkpoint, the sandbox and its checks, all before any untrusted code runs
i=0
for c in $CKPTS; do i=$((i + 1)); USER_OF[$c]="${PREFIX:+$PREFIX$i}"; done
LBL="$WORK/lbl"
PHASES="undertrained $MODE"; [ -n "$FULL_CKPTS" ] && PHASES="$PHASES full"
outdir() { echo "$LBL/$2/out/$1/$2"; }    # outdir <phase> <label>: the archive holds <label>/...
homedir() { echo "$LBL/$2/home/$1"; }     # homedir <phase> <label>: a fresh home per phase
tmpdir() { echo "$LBL/$2/tmp/$1"; }       # tmpdir <phase> <label>: the phase's /tmp (bound there in the unit)
vartmpdir() { echo "$LBL/$2/vartmp/$1"; } # vartmpdir <phase> <label>: the phase's /var/tmp
scratchdir() { echo "$LBL/$2/scratch/$1"; } # scratchdir <phase> <label>: parent of the per-launch sample directories (0710)
SAMPLE_SOCK_DIR=/run/orrery-sample
PROBE_PY="$WORK/qb_probe.py"
mkdir -p "$LBL"; chmod 755 "$LBL"

if [ -n "$PREFIX" ]; then
    [ "$(id -u)" = 0 ] || fail "isolation needs root"
    command -v systemd-run >/dev/null 2>&1 && [ "$(systemctl is-system-running 2>/dev/null)" != offline ] \
        || fail "isolation: systemd-run is not usable"
    # io_uring off for the whole VM (the units also deny its syscalls)
    { echo 2 > "$IO_URING_SYSCTL" && [ "$(cat "$IO_URING_SYSCTL")" = 2 ]; } || fail "isolation: cannot set kernel.io_uring_disabled=2"
    # a sample must not be able to plant hard links or symlinks that a more privileged process follows
    for k in protected_hardlinks protected_symlinks; do
        { echo 1 > "/proc/sys/fs/$k" && [ "$(cat "/proc/sys/fs/$k")" = 1 ]; } || fail "isolation: cannot set fs.$k=1"
    done
    for c in $CKPTS; do
        u="${USER_OF[$c]}"
        # a user that already exists means this is not the fresh first boot this script was written for
        if id "$u" >/dev/null 2>&1; then fail "isolation: user $u already exists"; fi
        useradd -M -d "$(homedir "$MODE" "$c")" -s /usr/sbin/nologin -U "$u" || fail "useradd $u"
        # the label's sample identity: model-generated dotnet / pwsh programs run as ${u}s (own uid and group, owns nothing),
        # started by the root launcher below, never by the evaluator
        id "${u}s" >/dev/null 2>&1 && fail "isolation: user ${u}s already exists"
        useradd -M -d /nonexistent -s /usr/sbin/nologin -U "${u}s" || fail "useradd ${u}s"
        echo "${u}s" >> /etc/cron.deny; echo "${u}s" >> /etc/at.deny
        for f in /etc/cron.deny /etc/at.deny; do echo "$u" >> "$f"; chmod 644 "$f"; done  # no jobs outside the units
    done
    # one fixed-size ext4 per label (nosuid,nodev): its out, homes and temp directories cannot fill the VM's disk
    n=0; for c in $CKPTS; do n=$((n + 1)); done
    avail_mb="$(df -Pm "$WORK" | awk 'NR==2{print $4}')"
    [ "$avail_mb" -ge $(( n * LABEL_MB + 2048 )) ] || fail "isolation: $avail_mb MB free, need $n x $LABEL_MB MB + 2 GB for the label file systems"
    mkdir -p "$WORK/img"
    for c in $CKPTS; do
        img="$WORK/img/$c.ext4"; m="$LBL/$c"
        truncate -s "${LABEL_MB}M" "$img" && mkfs.ext4 -q -F -m 0 "$img" >/dev/null 2>&1 && mkdir -p "$m" \
            && mount -o loop,nosuid,nodev "$img" "$m" || fail "isolation: cannot create the file system for $c"
        findmnt -no OPTIONS --mountpoint "$m" | grep -q nosuid && findmnt -no OPTIONS --mountpoint "$m" | grep -q nodev \
            || fail "isolation: $m is not mounted nosuid,nodev"
        chmod 755 "$m"; rm -rf "$m/lost+found"
    done
    chmod -R a+rX "$REPO" "$BUNDLE_ROOT" "$VENV" 2>/dev/null || true
    chmod 755 "$WORK"
    # nothing the run users execute or read may be writable by them, or setuid/setgid
    bad="$(find "$REPO" "$BUNDLE_ROOT" "$VENV" \( -type f -o -type d \) \( -perm -o+w -o -perm /6000 \) -print -quit 2>/dev/null)"
    [ -z "$bad" ] || fail "isolation: world-writable or set-id file in the inputs: $bad"
    git -C / config --system --add safe.directory "$REPO" && chmod 644 /etc/gitconfig || fail "isolation: git safe.directory"
    cp "$HERE_DIR/qb_probe.py" "$PROBE_PY" 2>/dev/null || cp "$REPO/orrery-zero/ops/gcp/qb_probe.py" "$PROBE_PY" \
        || fail "isolation: qb_probe.py missing"
    chmod 644 "$PROBE_PY"

    # defence in depth on the host: iptables/ip6tables owner rules, /proc hidepid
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

# the label's directories, created by root in a file system nobody else has touched yet (no planted links possible)
mkuser() {  # mkuser <dir> <label>: a directory only that label's user can use (root-owned in the no-users test mode)
    if [ -n "$PREFIX" ]; then install -d -o "${USER_OF[$2]}" -g "${USER_OF[$2]}" -m 700 "$1"; else install -d -m 700 "$1"; fi
}
for c in $CKPTS; do
    install -d -m 755 "$LBL/$c" "$LBL/$c/out" "$LBL/$c/home"
    install -d -m 755 "$LBL/$c/tmp" "$LBL/$c/vartmp"
    for p in $PHASES; do
        case "$p" in full) case " $FULL_CKPTS " in *" $c "*) ;; *) continue ;; esac ;; esac
        install -d -m 755 "$LBL/$c/out/$p"; mkuser "$(outdir "$p" "$c")" "$c"; mkuser "$(homedir "$p" "$c")" "$c"
        mkuser "$(tmpdir "$p" "$c")" "$c"; mkuser "$(vartmpdir "$p" "$c")" "$c"
        install -d -m 755 "$LBL/$c/scratch"; mkuser "$(scratchdir "$p" "$c")" "$c"
    done
done

# the sample launchers: one root service per label (see the header comment); installed root-owned, never run from a directory
# any label can write
if [ -n "$PREFIX" ]; then
    install -d -o root -g root -m 755 /usr/local/libexec/orrery "$SAMPLE_SOCK_DIR"
    [ -f "$REPO/orrery-zero/ops/gcp/orrery_sample_launcher.py" ] || fail "the sample launcher is missing from the bundle"
    install -o root -g root -m 644 "$REPO/orrery-zero/ops/gcp/orrery_sample_launcher.py" /usr/local/libexec/orrery/orrery_sample_launcher.py
    for c in $CKPTS; do
        u="${USER_OF[$c]}"; parents=()
        for p in $PHASES; do
            case "$p" in full) case " $FULL_CKPTS " in *" $c "*) ;; *) continue ;; esac ;; esac
            parents+=(--scratch-parent "$(scratchdir "$p" "$c")")
        done
        systemd-run --quiet --collect --unit="orrery-launcher-$u" -p Restart=on-failure -p MemoryMax=512M -p TasksMax=64 \
            /usr/bin/python3 -I /usr/local/libexec/orrery/orrery_sample_launcher.py --label "$u" \
            --socket "$SAMPLE_SOCK_DIR/$u.sock" --eval-uid "$(id -u "$u")" --eval-gid "$(id -g "$u")" --sample-user "${u}s" \
            --launch-root "$LBL/$c/launch" --cpu-quota "$(( $(nproc) * 100 / 2 ))%" \
            --inaccessible /var/lib/cloud --inaccessible /var/log --inaccessible "$SECRETS" --inaccessible "$WORK/up" \
            --inaccessible "$WORK/logs" --inaccessible "$WORK/parts" --inaccessible "$WORK/img" --inaccessible "$VMLOG" --inaccessible "$BOOT_MARKER" \
            "${parents[@]}" --parallel 1 || fail "starting the sample launcher for $u"
        for i in $(seq 1 50); do [ -S "$SAMPLE_SOCK_DIR/$u.sock" ] && break; sleep 0.2; done
        [ -S "$SAMPLE_SOCK_DIR/$u.sock" ] || fail "the sample launcher for $u did not come up"
    done
fi

# the sandbox: one transient unit per (phase, label); the properties are the isolation, the probes below test them
MEM_KB="$(awk '/^MemTotal:/{print $2}' /proc/meminfo)"
NCPU="$(nproc)"
SANDBOX_PROPS=(
    -p PrivateNetwork=yes -p PrivateDevices=yes -p PrivateIPC=yes -p ProtectProc=invisible
    -p NoNewPrivileges=yes -p ProtectSystem=strict -p ProtectHome=yes
    -p "TemporaryFileSystem=/run /dev/shm:rw,nosuid,nodev,mode=1777,size=1G"
    -p ProtectKernelTunables=yes -p ProtectKernelModules=yes -p ProtectKernelLogs=yes
    -p ProtectClock=yes -p ProtectHostname=yes -p RestrictNamespaces=yes -p LockPersonality=yes -p RestrictRealtime=yes
    -p RestrictSUIDSGID=yes -p SystemCallArchitectures=native -p SystemCallFilter=@system-service
    -p "SystemCallFilter=~io_uring_setup io_uring_enter io_uring_register"
    -p SystemCallErrorNumber=EPERM -p "RestrictAddressFamilies=AF_UNIX AF_INET AF_INET6"
    -p CapabilityBoundingSet= -p AmbientCapabilities= -p UMask=0077 -p KillMode=control-group -p TimeoutStopSec=10
    -p TasksMax=4096
    -p ProtectControlGroups=yes
    -p "InaccessiblePaths=-/var/lib/cloud -/var/log -$SECRETS -$WORK/up -$WORK/logs -$WORK/parts -$WORK/img -$VMLOG -$BOOT_MARKER"
)
sandbox() {  # sandbox <unit> <phase> <label> <par> -- <command...>: as the label's user; stdio is the caller's
    local unit="$1" phase="$2" label="$3" par="$4"; shift 5
    local u="${USER_OF[$label]}" out home extra=()
    out="$(outdir "$phase" "$label")"; home="$(homedir "$phase" "$label")"
    case "$unit" in
        # only the run units get the label's launcher socket (the probes must see no socket at all)
        qb-quick-*|qb-full-*) extra=(-p "BindPaths=$SAMPLE_SOCK_DIR/$u.sock:/run/orrery-sample.sock") ;;
    esac
    systemd-run --wait --pipe --collect --quiet --unit="$unit" -p User="$u" -p Group="$u" "${SANDBOX_PROPS[@]}" "${extra[@]}" \
        -p "BindPaths=$(tmpdir "$phase" "$label"):/tmp $(vartmpdir "$phase" "$label"):/var/tmp" -p "ReadWritePaths=$out $home $(scratchdir "$phase" "$label")" \
        -p "NoExecPaths=$out" -p "MemoryMax=$(( MEM_KB * 85 / 100 / par ))K" -p "CPUQuota=$(( NCPU * 100 / par ))%" \
        -p "WorkingDirectory=$REPO" \
        -- /usr/bin/env -i PATH="$SAFE_PATH" LANG=C.UTF-8 TMPDIR=/tmp HOME="$home" "$@"
}
stop_unit() {  # stop_unit <unit> <label>: kill the unit's cgroup and verify that nothing of it, or of its user, is left
    [ -n "$PREFIX" ] || return 0
    local unit="$1" u="${USER_OF[$2]}" k
    systemctl kill -s KILL "$unit" >/dev/null 2>&1; systemctl stop "$unit" >/dev/null 2>&1
    for k in $(seq 1 40); do
        if ! systemctl is-active -q "$unit" 2>/dev/null && ! pgrep -u "$u" >/dev/null 2>&1 && ! pgrep -u "${u}s" >/dev/null 2>&1; then return 0; fi
        systemctl kill -s KILL "$unit" >/dev/null 2>&1; pkill -KILL -u "$u" 2>/dev/null; pkill -KILL -u "${u}s" 2>/dev/null; sleep 0.5
    done
    log "unit $unit / user $u still has processes"; return 1
}
as_user() {  # as_user <unit> <phase> <label> <par> <env args and command...>: no stdin, no inherited fds
    local unit="$1" phase="$2" label="$3" par="$4"; shift 4
    if [ -n "$PREFIX" ]; then
        sandbox "$unit" "$phase" "$label" "$par" -- "$@" < /dev/null
    else
        ( cd "$REPO" && env -i PATH="$PATH" LANG=C.UTF-8 TMPDIR="$(tmpdir "$phase" "$label")" HOME="$(homedir "$phase" "$label")" "$@" < /dev/null )
    fi
}
read_as_label() {  # read_as_label <label> <command...>: a read-only copy step run as the label's user, under timeout, on stdout
    local label="$1"; shift
    if [ -n "$PREFIX" ]; then
        runuser -u "${USER_OF[$label]}" -- timeout 1800 "$@" < /dev/null
    else
        timeout 1800 "$@" < /dev/null
    fi
}
fetch_out() {  # fetch_out <dest> <label> <command...>: the label's user produces the bytes, root writes them, capped
    local dest="$1" label="$2"; shift 2
    read_as_label "$label" "$@" | head -c $(( MAX_OBJ + 1 )) > "$dest"
    local rcs=("${PIPESTATUS[@]}") size
    if [ -n "$PREFIX" ]; then pkill -KILL -u "${USER_OF[$label]}" 2>/dev/null; pkill -KILL -u "${USER_OF[$label]}s" 2>/dev/null; fi
    size="$(stat -c %s "$dest")"
    if [ "$size" -gt "$MAX_OBJ" ]; then
        log "$(basename "$dest"): more than the cap of $MAX_OBJ bytes, not uploaded"; rm -f "$dest"; return 1
    fi
    [ "${rcs[0]}" -eq 0 ] || { log "$(basename "$dest"): the copy as the label's user failed (exit ${rcs[0]})"; rm -f "$dest"; return 1; }
}

if [ -n "$PREFIX" ]; then
    # The signature of one signed URL is the secret the scans look for; it reaches the probes on stdin only.
    [ "${#SIG}" -ge 32 ] || fail "isolation control: no X-Goog-Signature (>= 32 chars) in qb-put-urls"
    printf '%s\n' "$SIG" > "$SECRETS/canary"   # the root control's known location (inside the scan roots)
    in_roots=0; for r in $SCAN_ROOTS; do case "$SECRETS/" in "${r%/}"/*) in_roots=1 ;; esac; done
    [ "$in_roots" = 1 ] || fail "isolation control: $SECRETS is not under the scan roots"
    IFS=: read -r MD_HOST MD_PORT <<< "$PROBE_METADATA"
    V4="$(getent ahostsv4 "$PROBE_HOST" | awk 'NR==1{print $1}')"
    V6="$(getent ahostsv6 "$PROBE_HOST" | awk '$1 ~ /:/ && $1 !~ /^::ffff:/ {print $1; exit}')"; : "${V6:=2001:4860:4860::8888}"
    [ -n "$V4" ] || fail "isolation control: root cannot resolve $PROBE_HOST"
    probe_args=(--host "$PROBE_HOST" --tcp "$MD_HOST:$MD_PORT" --tcp "$V4:443" --tcp "[$V6]:443"
                --exclude "$BUNDLE_ROOT" --exclude "$VENV" --exclude "$REPO")
    for d in ${QB_PROBE_WALK_SKIP:-}; do probe_args+=(--walk-skip "$d"); done
    probe_args+=(--roots $SCAN_ROOTS)
    root_skip=(); for d in ${QB_PROBE_ROOT_WALK_SKIP:-}; do root_skip+=(--walk-skip "$d"); done
    python3 "$PROBE_PY" probe --sockets "${root_skip[@]}" "${probe_args[@]}" <<< "$SIG" > "$WORK/probe.root.json" 2>>"$VMLOG" \
        || fail "isolation control: the root probe did not run"
    # every socket root could connect to is tried again inside each unit (root-written, world-readable: paths only)
    python3 -c 'import json,sys; print(json.dumps(json.load(open(sys.argv[1]))["sockets"]["connected"]))' \
        "$WORK/probe.root.json" > "$WORK/probe.root.sockets.json" && chmod 644 "$WORK/probe.root.sockets.json" \
        || fail "isolation control: no socket list from the root probe"
    for c in $CKPTS; do
        u="${USER_OF[$c]}"
        runuser -u "$u" -- python3 "$PROBE_PY" probe "${probe_args[@]}" <<< "$SIG" > "$WORK/probe.runuser.$c.json" 2>>"$VMLOG" \
            || fail "isolation: the runuser probe for $u did not run"
        pkill -KILL -u "$u" 2>/dev/null
        sandbox "qb-probe-$c.service" "$MODE" "$c" 1 -- python3 "$PROBE_PY" probe --sockets --writable \
            --try-sockets "$WORK/probe.root.sockets.json" "${probe_args[@]}" \
            <<< "$SIG" > "$WORK/probe.sandbox.$c.json" 2>>"$VMLOG" || fail "isolation: the sandbox probe for $c did not run"
        stop_unit "qb-probe-$c.service" "$c" || fail "isolation: probe unit for $c would not stop"
        python3 "$PROBE_PY" judge "$WORK/probe.root.json" "$WORK/probe.runuser.$c.json" "$WORK/probe.sandbox.$c.json" \
            --canary "$SECRETS/canary" --expect-rw "$(outdir "$MODE" "$c")" "$(homedir "$MODE" "$c")" "$(scratchdir "$MODE" "$c")" \
            /tmp /var/tmp /dev/shm /dev/mqueue 2>&1 | clean >> "$VMLOG"
        [ "${PIPESTATUS[0]}" -eq 0 ] || fail "isolation: probes for $c failed (see vm.log)"
        # the probe wrote into the label's directories: start the real run from empty ones
        # (as the label's user: root never walks a directory that user controls)
        for p in $PHASES; do read_as_label "$c" find "$(outdir "$p" "$c")" "$(homedir "$p" "$c")" "$(tmpdir "$p" "$c")" \
            "$(vartmpdir "$p" "$c")" "$(scratchdir "$p" "$c")" -mindepth 1 -delete 2>/dev/null; done
        pkill -KILL -u "$u" 2>/dev/null
    done
    rm -f "$SECRETS/canary"
    log "isolation verified for ${#USER_OF[@]} users (sandbox units, iptables, ip6tables, hidepid, secret scans)"
fi

# 4. the under-trained-token scan: reads only the embedding table, seconds per checkpoint
if [ -f "$BUNDLE/token_histogram.npy" ]; then
    for c in $CKPTS; do
        ck="$(ckpt_dir "$c")"; unit="qb-undertrained-$c.service"; out="$(outdir undertrained "$c")"
        if as_user "$unit" undertrained "$c" 1 CUDA_VISIBLE_DEVICES=-1 PYTHONDONTWRITEBYTECODE=1 \
              "$VENV/bin/python" "$REPO/orrery-zero/eval/undertrained_tokens.py" --checkpoint "$ck" \
              --histogram "$BUNDLE/token_histogram.npy" --fim-rate "$FIM" --out "$out/report.json" \
              > "$WORK/logs/undertrained.$c.log" 2>&1; then
            if ! stop_unit "$unit" "$c"; then
                FAILED_REASONS+=("$c: undertrained unit would not stop")
            elif fetch_out "$WORK/up/undertrained.$c.json" "$c" cat -- "$out/report.json"; then
                put "undertrained.$c.json" "$WORK/up/undertrained.$c.json" || true
            else
                FAILED_REASONS+=("$c: undertrained report not readable or over the cap")
            fi
        else
            stop_unit "$unit" "$c"; FAILED_REASONS+=("undertrained scan $c"); log "undertrained scan failed for $c"
        fi
    done
else
    log "no token_histogram.npy in the bundle: the under-trained-token scan is skipped"
fi

# hourly progress: numbered, write-once objects, control characters stripped
( n=1; while [ "$n" -lt $((MAXH + 2)) ]; do
    sleep 3600
    f="$WORK/up/progress.$(printf '%02d' "$n").txt"
    { date -u +%FT%TZ; tail -n 100 "$VMLOG"
      find "$WORK/logs" -maxdepth 1 -type f -name '*.log' | sort | while IFS= read -r l; do
          echo "== $(basename "$l")"; tail -n 20 "$l"; done; } | clean > "$f"
    put "progress.$(printf '%02d' "$n").txt" "$f" || true
    n=$((n + 1))
done ) &
HEARTBEAT=$!

archive() {  # archive <mode> <label>: the label's user measures and tars its quiescent output (root only writes the result)
    local mode="$1" label="$2" dir size
    dir="$(outdir "$mode" "$label")"
    size="$(read_as_label "$label" du --apparent-size -sb -- "$dir" | cut -f1)"
    [[ "$size" =~ ^[0-9]+$ ]] && [ "$size" -le $(( MAX_OBJ * 4 )) ] \
        || { log "$mode $label: output is '$size' bytes (apparent), over 4x the cap or unreadable"; return 1; }
    fetch_out "$WORK/up/$mode.$label.out.tgz" "$label" tar -C "$(dirname "$dir")" -czf - -- "$label"
}

# 5. one quality_baseline process per checkpoint, threads split evenly
run_phase() {  # run_phase <mode> <labels...>
    local mode="$1"; shift
    local labels=("$@") n="${#labels[@]}" par="${PARALLEL:-$n}"
    [ "$par" -gt "$n" ] && par="$n"
    [ "$par" -ge 1 ] || par=1
    local threads=$(( THREADS_TOTAL / par )); [ "$threads" -ge 1 ] || threads=1
    log "phase $mode: ${labels[*]} ($par at a time, $threads threads each)"
    declare -A pid_label=()
    local next=0 running=0 done_pid label rc home unit out
    while [ "$next" -lt "$n" ] || [ "$running" -gt 0 ]; do
        while [ "$next" -lt "$n" ] && [ "$running" -lt "$par" ]; do
            label="${labels[$next]}"; next=$((next + 1)); home="$(homedir "$mode" "$label")"; out="$(outdir "$mode" "$label")"
            unit="qb-$mode-$label.service"
            if [ -n "${QB_RUN_CMD:-}" ]; then
                as_user "$unit" "$mode" "$label" "$par" QB_ONLY="$label" QB_THREADS="$threads" bash -c "$QB_RUN_CMD" _ \
                    "$BUNDLE" "$out" "--$mode" "${EXTRA_ARGS[@]}" > "$WORK/logs/$mode.$label.log" 2>&1 &
            else
                as_user "$unit" "$mode" "$label" "$par" ORRERY_QB_DISPOSABLE_VM=1 QB_VENV="$VENV" QB_ONLY="$label" \
                    ${PREFIX:+ORRERY_SAMPLE_SOCKET=/run/orrery-sample.sock ORRERY_SAMPLE_SCRATCH="$(scratchdir "$mode" "$label")"} \
                    QB_THREADS="$threads" CUDA_VISIBLE_DEVICES=-1 \
                    ORRERY_MULTILANG_CACHE_DIR="$home/cache/$mode-$label" \
                    QB_EXECUTION_ENVIRONMENT=disposable-gcp-vm \
                    bash "$REPO/orrery-zero/ops/quality_baseline_vm.sh" run "$BUNDLE" "$out" "--$mode" "${EXTRA_ARGS[@]}" \
                    > "$WORK/logs/$mode.$label.log" 2>&1 &
            fi
            pid_label[$!]="$label"; running=$((running + 1))
            log "started $mode $label (pid $!)"
        done
        wait -n -p done_pid; rc=$?
        label="${pid_label[$done_pid]:-}"
        [ -n "$label" ] || continue
        running=$((running - 1))
        log "finished $mode $label exit=$rc"
        jmarker label "$label" mode "$mode" exit_code "$rc" utc "$(date -u +%FT%TZ)" > "$WORK/up/$mode.$label.status"
        # nothing of that unit may still run (or write) while its output is read; if it cannot be stopped: no archive, no log
        if ! stop_unit "qb-$mode-$label.service" "$label"; then
            FAILED_REASONS+=("$mode $label: unit would not stop, output and log not uploaded")
        else
            if archive "$mode" "$label"; then
                put "$mode.$label.out.tgz" "$WORK/up/$mode.$label.out.tgz" || FAILED_REASONS+=("upload $mode.$label.out.tgz")
            else
                FAILED_REASONS+=("archive $mode $label")
            fi
            put "$mode.$label.log" "$WORK/logs/$mode.$label.log" || true
        fi
        put "$mode.$label.status" "$WORK/up/$mode.$label.status" || true
        [ "$rc" -eq 0 ] || FAILED_REASONS+=("$mode $label exit $rc")
    done
}

# shellcheck disable=SC2086
run_phase "$MODE" $CKPTS
# shellcheck disable=SC2086
if [ "$MODE" = quick ] && [ -n "$FULL_CKPTS" ]; then run_phase full $FULL_CKPTS; fi

if [ "${#FAILED_REASONS[@]}" -eq 0 ]; then finish DONE; else finish FAILED; fi
