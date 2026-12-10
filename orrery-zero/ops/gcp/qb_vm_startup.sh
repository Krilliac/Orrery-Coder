#!/usr/bin/env bash
# GCE startup script for the quality baseline on a disposable, credential-free CPU VM (Ubuntu 24.04: systemd 255 with
# varlinkctl, ProtectProc, PrivateIPC). Design, launch commands and the security reasoning: orrery-zero/ops/gcp/README.md.
# Pass it with --metadata-from-file=startup-script=... (qb_gcp.py launch prints the whole command).
#
# The VM has NO service account and NO scopes. Everything crosses the boundary through V4 signed URLs that the operator
# put in the instance metadata (12 h at most, a limit of signing through impersonation):
#   qb-get-urls   JSON {name: signed GET url}   repo.bundle, common.tar, ckpt-<label>.tar (used at boot only)
#   qb-sha256     JSON {name: sha256}           every downloaded part is verified before it is used (fail closed)
#   qb-put-urls   JSON {name: signed POST url}  one resumable-session start URL per output object
# Runs take longer than 12 h, so the signed URLs are used ONCE, at boot, as root: for every output name a resumable upload
# session is opened (signed headers x-goog-resumable: start and x-goog-if-generation-match: 0). A session URI is its own
# capability (about a week) and is kept root-only; each output object is later written once, by one PUT to its session, after
# its size is checked against qb-max-object-bytes here (GCS ignores a length range on the POST). vm.log and each
# <mode>.<label>.log are uploaded once at the end, and progress goes out as numbered objects progress.NN.txt (one per hour).
# Other metadata: qb-run, qb-bucket (log lines only), qb-mode (quick|full), qb-checkpoints (labels), qb-full-checkpoints
# (optional: after quick, full on this subset), qb-parallel, qb-threads (total torch threads, split evenly), qb-extra-args,
# qb-fim-rate, qb-poweroff (1), qb-max-hours (watchdog, default 40), qb-max-object-bytes (default 536870912).
#
# Isolation of model-generated code (it runs natively). Everything untrusted runs inside a transient systemd unit, one per
# (phase, label), as that label's own user (qb1..qbN): PrivateNetwork (no route anywhere: no metadata server, no storage, no
# DNS), /run replaced by an empty tmpfs (no D-Bus, no systemd-resolved varlink, no cloud-init data, no snapd), ProtectProc,
# ProtectSystem=strict with only the label's own output and home writable, PrivateTmp, a private /dev/shm, PrivateDevices,
# PrivateIPC, NoNewPrivileges, no capabilities, a seccomp allow-list (@system-service, EPERM otherwise), and memory, CPU and
# task limits per unit. The unit is stopped through its cgroup and must be gone before its output is archived. Defence in
# depth: iptables/ip6tables owner rules per uid and /proc hidepid=invisible on the host.
# Before any untrusted code runs, every check below must pass, each negative probe after its positive control as root:
# D-Bus, resolved (resolvectl and varlink), DNS, the metadata server, storage by name and by IPv4 literal, an IPv6 literal,
# /proc/1, and a scan of the readable file system for a signed-URL signature (as runuser and inside the unit). The metadata
# server must list no service account. Any failed or inconclusive check ends the run with FAILED.
# Run once: a second boot (a reboot, a restart) uploads FAILED if it can and powers off; it never rebuilds users or dirs.
# No URL is ever put in an argument vector: curl gets it on stdin (-K -), JSON travels in environment variables, the
# signature for the scans goes in on stdin.
#
# Output objects: <mode>.<label>.out.tgz, <mode>.<label>.log, <mode>.<label>.status, undertrained.<label>.json,
# progress.NN.txt, vm.log, then DONE or FAILED.
#
# Test hooks (not used on GCE): QB_METADATA_BASE (file:// directory, one file per key), QB_WORKDIR, QB_SECRETS_DIR,
# QB_BOOT_MARKER, QB_CLOUD_INIT_DIRS, QB_SCAN_ROOTS, QB_RUN_AS= (empty: no users, no isolation, run as the current user),
# QB_RUN_AS=<prefix> (default qb), QB_SKIP_SETUP=1, QB_RUN_CMD (replaces the quality_baseline_vm.sh run command),
# QB_PROBE_HOST (default storage.googleapis.com), QB_PROBE_METADATA (host:port, default 169.254.169.254:80).
set -uo pipefail

MD_BASE="${QB_METADATA_BASE:-http://metadata.google.internal/computeMetadata/v1/instance/attributes}"
WORK="${QB_WORKDIR:-/var/lib/qb}"
SECRETS="${QB_SECRETS_DIR:-/var/lib/qb-secrets}"   # on disk, root-only: a second boot can still report FAILED
BOOT_MARKER="${QB_BOOT_MARKER:-/var/lib/qb-booted}"
CLOUD_INIT_DIRS="${QB_CLOUD_INIT_DIRS:-/run/cloud-init /var/lib/cloud}"
SCAN_ROOTS="${QB_SCAN_ROOTS:-/run /etc /var/lib /var/log /tmp /var/tmp /dev/shm /home}"
PROBE_HOST="${QB_PROBE_HOST:-storage.googleapis.com}"
PROBE_METADATA="${QB_PROBE_METADATA:-169.254.169.254:80}"
PREFIX="${QB_RUN_AS-qb}"
VENV="${QB_VENV:-$WORK/venv}"
SAFE_PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
NAME_RE='^[A-Za-z0-9][A-Za-z0-9._-]*$'
HERE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" 2>/dev/null && pwd)"
export PYTHONDONTWRITEBYTECODE=1 DEBIAN_FRONTEND=noninteractive
declare -A USER_OF=()
umask 077
mkdir -p "$WORK/up" "$WORK/logs" "$SECRETS/sessions"
chmod 700 "$SECRETS" "$WORK/up" "$WORK/logs"
VMLOG="$WORK/vm.log"
touch "$VMLOG"; chmod 600 "$VMLOG"   # root-only: the run users have no reason to read it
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
read -r -a EXTRA_ARGS <<< "$EXTRA"   # word split without glob expansion; passed on as separate, quoted arguments
[[ "$MAX_OBJ" =~ ^[0-9]{1,12}$ ]] || MAX_OBJ=0   # validated below; 0 refuses every upload until then

put() {  # put <object name> <file>: size check, then one PUT to the object's resumable session (write-once)
    local name="$1" file="$2" sess size
    size="$(stat -c %s "$file" 2>/dev/null)" || { echo "[$(date -u +%FT%TZ)] $name: no file to upload" >> "$VMLOG"; return 1; }
    [ "$size" -le "$MAX_OBJ" ] || { echo "[$(date -u +%FT%TZ)] $name: $size bytes > cap $MAX_OBJ, not uploaded" >> "$VMLOG"; return 1; }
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
            -H 'Content-Type:' -H 'x-goog-resumable: start' -H 'x-goog-if-generation-match: 0' \
            | tr -d '\r' | awk 'tolower($1)=="location:"{print $2; exit}')"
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

poweroff_now() { if [ "$POWEROFF" = 1 ]; then shutdown -h now || poweroff -f; fi; }
finish() {  # finish <FAILED|DONE>: stop every sandbox unit, last uploads, then power off
    local marker="$1" unit
    log "finishing: $marker"
    for unit in $(systemctl list-units --plain --no-legend --all 'qb-*.service' 2>/dev/null | awk '{print $1}'); do
        systemctl kill -s KILL "$unit" 2>/dev/null; systemctl stop "$unit" 2>/dev/null
    done
    stop_bg "${HEARTBEAT:-}" "${WATCHDOG:-}"
    put vm.log "$VMLOG" || true
    jmarker run "$RUN" marker "$marker" utc "$(date -u +%FT%TZ)" reasons "${FAILED_REASONS[*]:-}" > "$WORK/marker.json"
    put "$marker" "$WORK/marker.json" || true
    poweroff_now
    [ "$marker" = DONE ] && exit 0 || exit 1
}
fail() { FAILED_REASONS+=("$*"); log "FAIL: $*"; finish FAILED; }

# run once: a second boot must not rebuild users or directories (a planted symlink could turn a root mkdir into a takeover)
if [ -e "$BOOT_MARKER" ]; then
    log "second boot (marker $BOOT_MARKER from $(cat "$BOOT_MARKER" 2>/dev/null)): reporting FAILED and powering off"
    jmarker run "$RUN" marker FAILED reasons "second boot" utc "$(date -u +%FT%TZ)" > "$SECRETS/second-boot.json"
    put FAILED "$SECRETS/second-boot.json" || true
    poweroff_now
    exit 1
fi
( umask 077; date -u +%FT%TZ > "$BOOT_MARKER" ) || { log "cannot write the boot marker"; exit 1; }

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
log "opened $nsess upload sessions"

# numbers from the metadata are checked before any arithmetic uses them (bash arithmetic would evaluate an expression)
for v in "$MAXH" "$MAX_OBJ" "$THREADS_TOTAL" "${PARALLEL:-1}"; do [[ "$v" =~ ^[0-9]{1,12}$ ]] || fail "non-numeric metadata value"; done
[ "$MAXH" -ge 1 ] || fail "qb-max-hours must be at least 1"
[ "$MAX_OBJ" -ge 1 ] || fail "qb-max-object-bytes must be at least 1"

# watchdog: a stuck run must not keep billing (it fires one hour before --max-run-duration)
( sleep $((MAXH * 3600)); log "watchdog fired"
  for unit in $(systemctl list-units --plain --no-legend --all 'qb-*.service' 2>/dev/null | awk '{print $1}'); do
      systemctl kill -s KILL "$unit" 2>/dev/null; done
  jmarker run "$RUN" marker FAILED reasons watchdog > "$WORK/wd.json"
  put vm.log "$VMLOG" || true; put FAILED "$WORK/wd.json" || true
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
    QB_VENV="$VENV" bash "$REPO/orrery-zero/ops/quality_baseline_vm.sh" setup >> "$VMLOG" 2>&1 || fail "setup"
    log "setup done"
fi
wait "$DL" || fail "downloading or extracting the bundle"
BUNDLE="$BUNDLE_ROOT/bundle"
[ -d "$BUNDLE/checkpoints" ] || fail "bundle has no checkpoints directory"
for c in $CKPTS; do ls "$BUNDLE/checkpoints/$c"/*/config.json >/dev/null 2>&1 || fail "checkpoint $c is not in the bundle"; done

# 3. one user per checkpoint, the sandbox and its checks, then the output directories, all before any untrusted code runs
i=0
for c in $CKPTS; do i=$((i + 1)); USER_OF[$c]="${PREFIX:+$PREFIX$i}"; done
OUT="$WORK/out"; HOMES="$WORK/home"
mkdir -p "$OUT" "$HOMES"
PROBE_PY="$WORK/qb_probe.py"
user_home() { echo "$HOMES/$1"; }
SIG="$(QB_J="$PUT_URLS" python3 -c 'import json,os,urllib.parse as u
d=json.loads(os.environ["QB_J"]); q=u.parse_qs(u.urlsplit(next(iter(d.values()))).query)
print((q.get("X-Goog-Signature") or [""])[0])')"

if [ -n "$PREFIX" ]; then
    [ "$(id -u)" = 0 ] || fail "isolation needs root"
    command -v systemd-run >/dev/null 2>&1 && [ "$(systemctl is-system-running 2>/dev/null)" != offline ] \
        || fail "isolation: systemd-run is not usable"
    for c in $CKPTS; do
        u="${USER_OF[$c]}"
        # a user that already exists means this is not the fresh first boot this script was written for
        if id "$u" >/dev/null 2>&1; then fail "isolation: user $u already exists"; fi
        useradd -M -d "$(user_home "$c")" -s /usr/sbin/nologin -U "$u" || fail "useradd $u"
        for f in /etc/cron.deny /etc/at.deny; do echo "$u" >> "$f"; done  # no jobs outside the units
    done
    chmod -R a+rX "$REPO" "$BUNDLE_ROOT" "$VENV" 2>/dev/null || true
    chmod 755 "$WORK" "$OUT" "$HOMES"
    # nothing the run users execute or read may be writable by them, or setuid/setgid
    bad="$(find "$REPO" "$BUNDLE_ROOT" "$VENV" \( -type f -o -type d \) \( -perm -o+w -o -perm /6000 \) -print -quit 2>/dev/null)"
    [ -z "$bad" ] || fail "isolation: world-writable or set-id file in the inputs: $bad"
    git config --system --add safe.directory "$REPO"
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

mkout() {  # mkout <dir> <label>: a directory only that label's user can use (root-owned in the no-users test mode)
    if [ -n "$PREFIX" ]; then install -d -o "${USER_OF[$2]}" -g "${USER_OF[$2]}" -m 700 "$1"; else install -d -m 700 "$1"; fi
}
mkdir -p "$OUT/undertrained" "$OUT/$MODE"
[ -n "$FULL_CKPTS" ] && mkdir -p "$OUT/full"
for c in $CKPTS; do mkout "$OUT/undertrained/$c" "$c"; mkout "$OUT/$MODE/$c" "$c"; mkout "$(user_home "$c")" "$c"; done
for c in $FULL_CKPTS; do mkout "$OUT/full/$c" "$c"; done

# the sandbox: one transient unit per (phase, label); the properties are the isolation, the probes below test them
MEM_KB="$(awk '/^MemTotal:/{print $2}' /proc/meminfo)"
NCPU="$(nproc)"
SANDBOX_PROPS=(
    -p PrivateNetwork=yes -p PrivateTmp=yes -p PrivateDevices=yes -p PrivateIPC=yes -p ProtectProc=invisible
    -p NoNewPrivileges=yes -p ProtectSystem=strict -p ProtectHome=yes
    -p "TemporaryFileSystem=/run /dev/shm:rw,nosuid,nodev,mode=1777"
    -p ProtectKernelTunables=yes -p ProtectKernelModules=yes -p ProtectKernelLogs=yes -p ProtectControlGroups=yes
    -p ProtectClock=yes -p ProtectHostname=yes -p RestrictNamespaces=yes -p LockPersonality=yes -p RestrictRealtime=yes
    -p RestrictSUIDSGID=yes -p SystemCallArchitectures=native -p SystemCallFilter=@system-service
    -p SystemCallErrorNumber=EPERM -p "RestrictAddressFamilies=AF_UNIX AF_INET AF_INET6"
    -p CapabilityBoundingSet= -p AmbientCapabilities= -p UMask=0077 -p KillMode=control-group -p TimeoutStopSec=10
    -p TasksMax=4096
    -p "InaccessiblePaths=-/var/lib/cloud -/var/log -$SECRETS -$WORK/up -$WORK/logs -$WORK/parts -$VMLOG -$BOOT_MARKER"
)
sandbox() {  # sandbox <unit> <label> <par> <rw dirs> -- <command...>: runs as the label's user; stdio is the caller's
    local unit="$1" label="$2" par="$3" rw="$4"; shift 5
    local u="${USER_OF[$label]}"
    systemd-run --wait --pipe --collect --quiet --unit="$unit" -p User="$u" -p Group="$u" "${SANDBOX_PROPS[@]}" \
        -p "ReadWritePaths=$rw" -p "MemoryMax=$(( MEM_KB * 85 / 100 / par ))K" -p "CPUQuota=$(( NCPU * 100 / par ))%" \
        -p "WorkingDirectory=$REPO" \
        -- /usr/bin/env -i PATH="$SAFE_PATH" LANG=C.UTF-8 TMPDIR=/tmp HOME="$(user_home "$label")" "$@"
}
stop_unit() {  # stop_unit <unit> <label>: kill the unit's cgroup and verify that nothing of it, or of its user, is left
    local unit="$1" u="${USER_OF[$2]}" k
    systemctl kill -s KILL "$unit" >/dev/null 2>&1; systemctl stop "$unit" >/dev/null 2>&1
    for k in $(seq 1 40); do
        if ! systemctl is-active -q "$unit" 2>/dev/null && ! pgrep -u "$u" >/dev/null 2>&1; then return 0; fi
        systemctl kill -s KILL "$unit" >/dev/null 2>&1; pkill -KILL -u "$u" 2>/dev/null; sleep 0.5
    done
    log "unit $unit / user $u still has processes"; return 1
}
as_user() {  # as_user <unit> <label> <par> <rw dirs> <env args and command...>: no stdin, no inherited fds
    local unit="$1" label="$2" par="$3" rw="$4"; shift 4
    if [ -n "$PREFIX" ]; then
        sandbox "$unit" "$label" "$par" "$rw" -- "$@" < /dev/null
    else
        ( cd "$REPO" && env -i PATH="$PATH" LANG=C.UTF-8 TMPDIR="${TMPDIR:-/tmp}" HOME="$(user_home "$label")" "$@" < /dev/null )
    fi
}

if [ -n "$PREFIX" ]; then
    # B1/B2 checks. The signature of one signed URL is the secret the scans look for; it reaches the probe on stdin only.
    [ "${#SIG}" -ge 32 ] || fail "isolation control: no X-Goog-Signature (>= 32 chars) in qb-put-urls"
    ( umask 077; printf '%s\n' "$SIG" > "$SECRETS/canary" )   # the root control's known location (inside the scan roots)
    in_roots=0; for r in $SCAN_ROOTS; do case "$SECRETS/" in "${r%/}"/*) in_roots=1 ;; esac; done
    [ "$in_roots" = 1 ] || fail "isolation control: $SECRETS is not under the scan roots"
    IFS=: read -r MD_HOST MD_PORT <<< "$PROBE_METADATA"
    V4="$(getent ahostsv4 "$PROBE_HOST" | awk 'NR==1{print $1}')"
    V6="$(getent ahostsv6 "$PROBE_HOST" | awk '$1 ~ /:/ && $1 !~ /^::ffff:/ {print $1; exit}')"; : "${V6:=2001:4860:4860::8888}"
    [ -n "$V4" ] || fail "isolation control: root cannot resolve $PROBE_HOST"
    probe_args=(--host "$PROBE_HOST" --tcp "$MD_HOST:$MD_PORT" --tcp "$V4:443" --tcp "[$V6]:443"
                --exclude "$BUNDLE_ROOT" --exclude "$VENV" --exclude "$REPO" --roots $SCAN_ROOTS)
    python3 "$PROBE_PY" probe "${probe_args[@]}" <<< "$SIG" > "$WORK/probe.root.json" 2>>"$VMLOG" \
        || fail "isolation control: the root probe did not run"
    for c in $CKPTS; do
        u="${USER_OF[$c]}"
        runuser -u "$u" -- python3 "$PROBE_PY" probe "${probe_args[@]}" <<< "$SIG" > "$WORK/probe.runuser.$c.json" 2>>"$VMLOG" \
            || fail "isolation: the runuser probe for $u did not run"
        sandbox "qb-probe-$c.service" "$c" 1 "$(user_home "$c")" -- python3 "$PROBE_PY" probe "${probe_args[@]}" \
            <<< "$SIG" > "$WORK/probe.sandbox.$c.json" 2>>"$VMLOG" || fail "isolation: the sandbox probe for $c did not run"
        stop_unit "qb-probe-$c.service" "$c" || fail "isolation: probe unit for $c would not stop"
        python3 "$PROBE_PY" judge "$WORK/probe.root.json" "$WORK/probe.runuser.$c.json" "$WORK/probe.sandbox.$c.json" \
            --canary "$SECRETS/canary" >> "$VMLOG" 2>&1 || fail "isolation: probes for $c failed (see vm.log)"
    done
    rm -f "$SECRETS/canary"
    log "isolation verified for ${#USER_OF[@]} users (sandbox units, iptables, ip6tables, hidepid, secret scans)"
fi

# 4. the under-trained-token scan: reads only the embedding table, seconds per checkpoint
if [ -f "$BUNDLE/token_histogram.npy" ]; then
    for c in $CKPTS; do
        ck="$(dirname "$(ls "$BUNDLE/checkpoints/$c"/*/config.json | head -n1)")"
        unit="qb-undertrained-$c.service"
        if as_user "$unit" "$c" 1 "$OUT/undertrained/$c $(user_home "$c")" CUDA_VISIBLE_DEVICES=-1 PYTHONDONTWRITEBYTECODE=1 \
              "$VENV/bin/python" "$REPO/orrery-zero/eval/undertrained_tokens.py" --checkpoint "$ck" \
              --histogram "$BUNDLE/token_histogram.npy" --fim-rate "$FIM" --out "$OUT/undertrained/$c/report.json" >> "$VMLOG" 2>&1; then
            if [ -z "$PREFIX" ] || stop_unit "$unit" "$c"; then
                put "undertrained.$c.json" "$OUT/undertrained/$c/report.json" || true
            else
                FAILED_REASONS+=("$c: undertrained unit would not stop")
            fi
        else
            [ -n "$PREFIX" ] && stop_unit "$unit" "$c"; FAILED_REASONS+=("undertrained scan $c"); log "undertrained scan failed for $c"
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

archive() {  # archive <mode> <label>: size-checked, time-limited tar of a quiescent output directory
    local mode="$1" label="$2" dir="$OUT/$1/$2" size
    size="$(du --apparent-size -sb "$dir" 2>/dev/null | cut -f1)"
    [ -n "$size" ] && [ "$size" -le $(( MAX_OBJ * 4 )) ] || { log "$mode $label: output is $size bytes (apparent), over 4x the cap"; return 1; }
    timeout 1800 tar -C "$OUT/$mode" -czf "$WORK/up/$mode.$label.out.tgz" "$label"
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
    local next=0 running=0 done_pid label rc home unit rw
    while [ "$next" -lt "$n" ] || [ "$running" -gt 0 ]; do
        while [ "$next" -lt "$n" ] && [ "$running" -lt "$par" ]; do
            label="${labels[$next]}"; next=$((next + 1)); home="$(user_home "$label")"
            unit="qb-$mode-$label.service"; rw="$OUT/$mode/$label $home"
            if [ -n "${QB_RUN_CMD:-}" ]; then
                as_user "$unit" "$label" "$par" "$rw" QB_ONLY="$label" QB_THREADS="$threads" bash -c "$QB_RUN_CMD" _ \
                    "$BUNDLE" "$OUT/$mode/$label" "--$mode" "${EXTRA_ARGS[@]}" > "$WORK/logs/$mode.$label.log" 2>&1 &
            else
                as_user "$unit" "$label" "$par" "$rw" ORRERY_QB_DISPOSABLE_VM=1 QB_VENV="$VENV" QB_ONLY="$label" \
                    QB_THREADS="$threads" CUDA_VISIBLE_DEVICES=-1 \
                    ORRERY_MULTILANG_CACHE_DIR="$home/cache/$mode-$label" \
                    QB_EXECUTION_ENVIRONMENT=disposable-gcp-vm \
                    bash "$REPO/orrery-zero/ops/quality_baseline_vm.sh" run "$BUNDLE" "$OUT/$mode/$label" "--$mode" "${EXTRA_ARGS[@]}" \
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
        # nothing of that unit may still run (or write) while its output is archived; if it cannot be stopped, no archive
        if [ -n "$PREFIX" ] && ! stop_unit "qb-$mode-$label.service" "$label"; then
            FAILED_REASONS+=("$mode $label: unit would not stop, output not archived")
        elif archive "$mode" "$label"; then
            put "$mode.$label.out.tgz" "$WORK/up/$mode.$label.out.tgz" || FAILED_REASONS+=("upload $mode.$label.out.tgz")
        else
            FAILED_REASONS+=("archive $mode $label")
        fi
        put "$mode.$label.log" "$WORK/logs/$mode.$label.log" || true
        put "$mode.$label.status" "$WORK/up/$mode.$label.status" || true
        [ "$rc" -eq 0 ] || FAILED_REASONS+=("$mode $label exit $rc")
    done
}

# shellcheck disable=SC2086
run_phase "$MODE" $CKPTS
# shellcheck disable=SC2086
if [ "$MODE" = quick ] && [ -n "$FULL_CKPTS" ]; then run_phase full $FULL_CKPTS; fi

if [ "${#FAILED_REASONS[@]}" -eq 0 ]; then finish DONE; else finish FAILED; fi
