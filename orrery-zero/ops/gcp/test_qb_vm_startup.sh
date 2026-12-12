#!/usr/bin/env bash
# Offline test of qb_vm_startup.sh. GET urls are file:// URLs; the output "bucket" is a small local HTTP server that speaks
# the resumable-upload protocol (POST start with the signed headers -> Location, PUT to the session). Setup is skipped and the
# quality_baseline run is a stub. Needs bash, curl, python3, git, tar. Cases 1-7 need no privileges. Cases 8-15 (one user per
# checkpoint inside systemd-run sandbox units on its own loop ext4, the probes with their root controls, iptables, hidepid,
# io_uring, socket files, writable directories, the secret scans) need root, a running systemd and outbound network, e.g.
#   wsl -d Ubuntu-24.04 -u root -- bash orrery-zero/ops/gcp/test_qb_vm_startup.sh
# As root the test runs itself in a new mount namespace with its own /proc instance (so the hidepid remount touches nothing
# else) in which every mount is private except the work dir: that one is a shared bind mount, so the label file systems the
# script mounts there are also seen by systemd's units. The work dir is under /var/lib (ProtectHome hides /home). The users,
# groups, mounts, iptables rules, cron/at deny entries and units it creates are removed on exit, also on INT/TERM/HUP.
# kernel.io_uring_disabled is not touched: the script writes a stand-in file, so the units' seccomp filter is what is tested.
set -euo pipefail
# Test-owned resources must be absent before namespace setup or cleanup traps are installed.
TEST_USERS="qbt1 qbt2"
TEST_RUN_UNITS=(qb-quick-ckA.service qb-quick-ckB.service qb-full-ckA.service
                qb-undertrained-ckA.service qb-undertrained-ckB.service)
TEST_UNIT_PATTERNS=("${TEST_RUN_UNITS[@]}" orrery-launcher-qbt1.service orrery-launcher-qbt2.service
                    'orrery-sample-qbt1-*.service' 'orrery-sample-qbt2-*.service')
qb_test_units() {
    local unit
    while read -r unit _; do
        case "$unit" in
            qb-quick-ckA.service|qb-quick-ckB.service|qb-full-ckA.service|qb-undertrained-ckA.service|qb-undertrained-ckB.service|orrery-launcher-qbt1.service|orrery-launcher-qbt2.service|orrery-sample-qbt1-*.service|orrery-sample-qbt2-*.service)
                printf '%s\n' "$unit" ;;
        esac
    done < <(systemctl list-units --plain --no-legend --all "${TEST_UNIT_PATTERNS[@]}" 2>/dev/null || true)
}
qb_test_require_absent_paths() {
    local path
    for path in "$@"; do
        if [ -e "$path" ] || [ -L "$path" ]; then
            echo "refusing to run as root: $path already exists; this test creates and removes it" >&2
            return 1
        fi
    done
}
qb_test_preflight() {
    [ "$(id -u)" = 0 ] || return 0
    qb_test_require_absent_paths /usr/local/libexec/orrery /run/orrery-sample || return 1
    local user units
    for user in $TEST_USERS $(for user in $TEST_USERS; do echo "${user}s"; done); do
        if id "$user" >/dev/null 2>&1 || getent group "$user" >/dev/null 2>&1; then
            echo "refusing to run as root: test account or group $user already exists" >&2
            return 1
        fi
    done
    units="$(qb_test_units)"
    if [ -n "$units" ]; then
        echo "refusing to run as root: test units already exist: $units" >&2
        return 1
    fi
}
# Resolve paths only after preflight has accepted ownership.
qb_test_preflight || exit 1
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ME="$HERE/$(basename "${BASH_SOURCE[0]}")"
if [ "$(id -u)" = 0 ] && [ -z "${QB_TEST_IN_NS:-}" ] && command -v unshare >/dev/null 2>&1; then
    T="$(mktemp -d -p /var/lib qb-test.XXXXXX)"
    mount --bind "$T" "$T" && mount --make-shared "$T"
    rc=0
    QB_TEST_IN_NS=1 QB_TEST_T="$T" unshare --mount --propagation unchanged bash -c '
        findmnt -rn -o TARGET | while read -r m; do
            case "$m" in "$QB_TEST_T"|"$QB_TEST_T"/*) ;; *) mount --make-private "$m" 2>/dev/null ;; esac; done
        mount -t proc proc /proc && exec bash "$0" "$@"' "$ME" "$@" || rc=$?
    umount -l "$T" 2>/dev/null; rm -rf "$T"
    exit "$rc"
fi
if [ -n "${QB_TEST_T:-}" ]; then T="$QB_TEST_T"; elif [ "$(id -u)" = 0 ]; then T="$(mktemp -d -p /var/lib qb-test.XXXXXX)"; else T="$(mktemp -d)"; fi
SRV=""
GITCONFIG_BEFORE="$( [ -e /etc/gitconfig ] && echo yes; true)"
DENY_BEFORE="$(for f in /etc/cron.deny /etc/at.deny; do [ -e "$f" ] && printf '%s ' "$f"; done; true)"
drop_rules() {
    for ipt in iptables ip6tables; do
        command -v "$ipt" >/dev/null 2>&1 || continue
        "$ipt" -S OUTPUT 2>/dev/null | grep qb-isolation | sed 's/^-A/-D/' | while read -r r; do eval "$ipt $r" || true; done || true
    done
}
stop_units() {  # only units whose absence was confirmed before this test took ownership
    local unit
    for unit in $(qb_test_units); do
        systemctl stop "$unit" 2>/dev/null || true
        systemctl kill -s KILL "$unit" 2>/dev/null || true
        systemctl reset-failed "$unit" 2>/dev/null || true
    done
    # both paths were absent at start (checked above), so whatever is there now was created by this test
    rm -rf /run/orrery-sample /usr/local/libexec/orrery
    return 0
}
drop_users() {
    # the label users and the sample users the script creates for them (<label user>s)
    for u in $TEST_USERS $(for x in $TEST_USERS; do echo "${x}s"; done); do
        pkill -KILL -u "$u" 2>/dev/null || true
        id "$u" >/dev/null 2>&1 && { userdel "$u" >/dev/null 2>&1 || true; }
        getent group "$u" >/dev/null 2>&1 && { groupdel "$u" >/dev/null 2>&1 || true; }
        for f in /etc/cron.deny /etc/at.deny; do [ -f "$f" ] && sed -i "/^$u\$/d" "$f"; done
    done
    return 0
}
drop_mounts() {  # the label file systems (deepest first); the loop devices go with them (autoclear)
    findmnt -rn -o TARGET | awk -v t="$T/" 'index($0, t) == 1' | sort -r | while read -r m; do umount "$m" || umount -l "$m"; done
    return 0
}
cleanup() {
    trap - EXIT INT TERM HUP
    set +e
    [ -n "$SRV" ] && kill "$SRV" 2>/dev/null || true
    if [ "$(id -u)" = 0 ]; then
        stop_units
        drop_rules
        drop_users
        drop_mounts
        for f in /etc/cron.deny /etc/at.deny; do  # a deny file this test created (it did not exist before) goes again
            case " $DENY_BEFORE " in *" $f "*) ;; *) [ -f "$f" ] && [ ! -s "$f" ] && rm -f "$f" ;; esac
        done
        git -C / config --system --unset-all safe.directory "^$T/" 2>/dev/null
        if [ -z "$GITCONFIG_BEFORE" ] && [ -f /etc/gitconfig ] && [ -z "$(git -C / config --system --list 2>/dev/null)" ]; then
            rm -f /etc/gitconfig
        fi
    fi
    if [ -n "${QB_TEST_T:-}" ]; then find "$T" -mindepth 1 -maxdepth 1 -exec rm -rf {} +; else rm -rf "$T"; fi
}
trap cleanup EXIT
trap 'exit 130' INT TERM HUP
MD="$T/md/attributes"   # the same layout as the metadata server: attributes/<key> and service-accounts/
mkdir -p "$MD" "$T/parts" "$T/out" "$T/venv/bin"
chmod 755 "$T"

# a tiny stand-in repository: the test is about the driver, not the code under test
export GIT_AUTHOR_NAME=t GIT_AUTHOR_EMAIL=t@invalid GIT_COMMITTER_NAME=t GIT_COMMITTER_EMAIL=t@invalid
git init -q "$T/mini"
printf 'x\n' > "$T/mini/file.txt"
# the startup script installs the sample launcher from the repository bundle and fails closed without it
mkdir -p "$T/mini/orrery-zero/ops/gcp"
cp "$HERE/orrery_sample_launcher.py" "$T/mini/orrery-zero/ops/gcp/orrery_sample_launcher.py"
(cd "$T/mini" && git add file.txt orrery-zero/ops/gcp/orrery_sample_launcher.py && git commit -q -m init && git bundle create "$T/parts/repo.bundle" HEAD >/dev/null 2>&1)

cat > "$T/mock_gcs.py" <<'PY'
import http.server, json, os, sys
out, hdrlog = sys.argv[1], sys.argv[2]
seen = set()
class H(http.server.BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def do_POST(self):
        name = self.path.split("/start/")[1].split("?")[0]
        h = {k.lower(): v for k, v in self.headers.items()}
        ok = h.get("x-goog-resumable") == "start" and h.get("x-goog-if-generation-match") == "0" \
            and "x-goog-content-length-range" not in h
        open(hdrlog, "a").write(json.dumps({"name": name, "ok": ok}) + "\n")
        if not ok or name in seen:
            self.send_response(412 if name in seen else 400); self.send_header("Content-Length", "0"); self.end_headers(); return
        seen.add(name)
        self.send_response(200)
        self.send_header("Location", f"http://127.0.0.1:{self.server.server_port}/session/{name}")
        self.send_header("Content-Length", "0"); self.end_headers()
    def do_DELETE(self):
        open(os.path.join(os.path.dirname(out), "deletes.log"), "a").write(self.path.split("/session/")[1] + "\n")
        st = os.path.join(os.path.dirname(out), "delete_status")  # 204 as the XML API answers, unless a test overrides it
        self.send_response(int(open(st).read()) if os.path.exists(st) else 204)
        self.send_header("Content-Length", "0"); self.end_headers()
    def do_PUT(self):
        name = self.path.split("/session/")[1]
        n = int(self.headers.get("Content-Length", "0"))
        open(os.path.join(out, name), "wb").write(self.rfile.read(n))
        self.send_response(200); self.send_header("Content-Length", "0"); self.end_headers()
srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
open(os.path.join(os.path.dirname(out), "port"), "w").write(str(srv.server_port))
srv.serve_forever()
PY
start_srv() {
    rm -f "$T/port"
    python3 "$T/mock_gcs.py" "$T/out" "$T/starts.log" &
    SRV=$!
    for _ in $(seq 1 50); do [ -f "$T/port" ] && break; sleep 0.1; done
    PORT="$(cat "$T/port")"
}

printf '#!/bin/sh\nwhile [ $# -gt 0 ]; do [ "$1" = --out ] && out="$2"; shift; done\necho "{\\"ok\\":1,\\"user\\":\\"$(id -un)\\"}" > "$out"\n' > "$T/venv/bin/python"
chmod 755 "$T/venv/bin/python"

make_meta() {  # the signatures are long and random: the secret scans look for one of them
    python3 - "$T" "$PORT" <<'PY'
import hashlib, io, json, secrets, sys, tarfile
t, port = sys.argv[1], sys.argv[2]
def add(tf, name, data=b"{}"):
    ti = tarfile.TarInfo(name); ti.size = len(data); tf.addfile(ti, io.BytesIO(data))
with tarfile.open(f"{t}/parts/common.tar", "w") as tf:
    add(tf, "bundle/evalsets/manifest.json")
    add(tf, "bundle/token_histogram.npy", b"hist")
for label in ("ckA", "ckB"):
    with tarfile.open(f"{t}/parts/ckpt-{label}.tar", "w") as tf:
        add(tf, f"bundle/checkpoints/{label}/hf/config.json")
names = ["repo.bundle", "common.tar", "ckpt-ckA.tar", "ckpt-ckB.tar"]
sha = {n: hashlib.sha256(open(f"{t}/parts/{n}", "rb").read()).hexdigest() for n in names}
get = {n: f"file://{t}/parts/{n}" for n in names}
outs = ["vm.log", "DONE", "FAILED", "progress.00.txt", "undertrained.ckA.json", "undertrained.ckB.json"]
for m, ls in (("quick", ("ckA", "ckB")), ("full", ("ckA",))):
    for l in ls:
        outs += [f"{m}.{l}.out.tgz", f"{m}.{l}.log", f"{m}.{l}.status"]
put = {n: f"http://127.0.0.1:{port}/start/{n}?x-goog-algorithm=GOOG4-RSA-SHA256&x-goog-expires=60&x-goog-signature={secrets.token_hex(64)}" for n in outs}
meta = {"qb-run": "t1", "qb-bucket": "b", "qb-mode": "quick", "qb-checkpoints": "ckA ckB", "qb-full-checkpoints": "ckA",
        "qb-parallel": "2", "qb-threads": "8", "qb-poweroff": "0", "qb-extra-args": "--limit-per-suite 2 *", "qb-label-mb": "64",
        "qb-get-urls": json.dumps(get), "qb-put-urls": json.dumps(put), "qb-sha256": json.dumps(sha)}
for k, v in meta.items():
    open(f"{t}/md/attributes/{k}", "w").write(v)
PY
}

STUB='echo "only=$QB_ONLY threads=$QB_THREADS args=${*:3} user=$(id -un) owner=$(stat -c %U "$2")" > "$2/result.txt"'
run_vm() {  # run_vm <QB_RUN_AS value>
    QB_METADATA_BASE="file://$MD" QB_WORKDIR="$T/work" QB_SECRETS_DIR="$T/secrets" QB_BOOT_MARKER="$T/booted" \
        QB_CLOUD_INIT_DIRS="$T/ci-run $T/ci-lib" QB_SCAN_ROOTS="/run /etc /var/lib /var/log /var/tmp /dev/shm" \
        QB_RUN_AS="$1" QB_SKIP_SETUP=1 QB_VENV="$T/venv" QB_RUN_CMD="$STUB; ${STUB_TAIL:-}exit ${STUB_EXIT:-0}" \
        QB_PROBE_METADATA="${PROBE_METADATA_UNDER_TEST:-1.1.1.1:443}" QB_IO_URING_SYSCTL="$T/io_uring_disabled" \
        QB_PROBE_WALK_SKIP="/mnt /usr/lib/wsl /snap" QB_PROBE_ROOT_WALK_SKIP="/tmp /home /root /var/lib/docker /usr /opt" \
        bash "$HERE/qb_vm_startup.sh" > "$T/stdout.txt" 2>&1
}
reset() {
    [ -n "$SRV" ] && kill "$SRV" 2>/dev/null || true
    if [ "$(id -u)" = 0 ]; then stop_units; drop_mounts; fi
    rm -rf "$T/out" "$T/work" "$T/secrets" "$T/starts.log" "$T/deletes.log" "$T/delete_status" "$T/md" "$T/booted" "$T/leak.txt" "$T"/ci-*
    echo 0 > "$T/io_uring_disabled"
    # the stand-in metadata server is root-only, like the real one (the scans would rightly flag a readable copy)
    mkdir -p "$T/out" "$T/ci-run" "$T/ci-lib" "$MD"; chmod 755 "$T/ci-run" "$T/ci-lib"; chmod 700 "$T/md"
    if [ "$(id -u)" = 0 ]; then stop_units; drop_rules; drop_users; fi
    start_srv; make_meta
    # what cloud-init leaves on a GCE VM: the attributes, signed URLs included, in a world-readable file
    cp "$MD/qb-put-urls" "$T/ci-run/instance-data.json"; chmod 644 "$T/ci-run/instance-data.json"
}
need() { for f in "$@"; do [ -f "$T/out/$f" ] || { cat "$T/stdout.txt"; echo "FAIL: missing $f"; exit 1; }; done; }
expect_failed() {  # expect_failed <case> <reason regex>
    [ -f "$T/out/FAILED" ] && [ ! -f "$T/out/DONE" ] && ! ls "$T/out"/*.out.tgz >/dev/null 2>&1 \
        || { cat "$T/stdout.txt"; echo "FAIL: $1 should stop with FAILED before running anything"; exit 1; }
    grep -Eq "$2" "$T/work/vm.log" || { cat "$T/work/vm.log"; echo "FAIL: $1 reason (want /$2/)"; exit 1; }
}
reset

# 1. no users: DONE, one tgz per (mode, label), threads split 8 / 2, the histogram scan, resumable headers, quoted extra args
run_vm "" || { cat "$T/stdout.txt"; echo "FAIL: run 1 exited non-zero"; exit 1; }
need DONE vm.log quick.ckA.out.tgz quick.ckB.out.tgz full.ckA.out.tgz quick.ckA.status full.ckA.log undertrained.ckA.json undertrained.ckB.json
[ ! -f "$T/out/FAILED" ] || { echo "FAIL: FAILED marker present"; exit 1; }
tar -xzOf "$T/out/quick.ckA.out.tgz" ckA/result.txt | grep -qF "only=ckA threads=4 args=--quick --limit-per-suite 2 *" \
    || { tar -xzOf "$T/out/quick.ckA.out.tgz" ckA/result.txt; echo "FAIL: quick args/threads (or the * was glob-expanded)"; exit 1; }
tar -xzOf "$T/out/full.ckA.out.tgz" ckA/result.txt | grep -q "threads=8 args=--full" || { echo "FAIL: full phase threads"; exit 1; }
if grep -q '"ok": false' "$T/starts.log"; then cat "$T/starts.log"; echo "FAIL: a session start had the wrong headers"; exit 1; fi
[ "$(wc -l < "$T/starts.log")" -ge 15 ] || { echo "FAIL: sessions were not opened for every output"; exit 1; }
[ ! -e "$T/ci-run/instance-data.json" ] && [ "$(stat -c %a "$T/ci-run")" = 700 ] && [ "$(stat -c %a "$T/ci-lib")" = 700 ] \
    || { echo "FAIL: cloud-init data not removed / dirs not closed"; exit 1; }
# the unused sessions (FAILED here) are cancelled at the end and no session URI is left on disk
grep -qx FAILED "$T/deletes.log" && ! grep -qx DONE "$T/deletes.log" && [ ! -e "$T/secrets/sessions" ] \
    || { cat "$T/deletes.log"; echo "FAIL: unused sessions not cancelled / session URIs left"; exit 1; }
grep -q "upload sessions open" "$T/out/progress.00.txt" || { echo "FAIL: progress.00 not written after the sessions opened"; exit 1; }
if LC_ALL=C grep -q '[[:cntrl:]]' <(tr -d '\n\t' < "$T/work/vm.log"); then echo "FAIL: control characters in vm.log"; exit 1; fi
echo "ok 1: DONE, receipts and histogram scan through resumable sessions, threads split, cloud-init data removed, unused sessions cancelled"

# 2. a second boot reports FAILED (while it still has a session: a first boot that died) and does nothing else
if run_vm ""; then echo "FAIL: a second boot should exit non-zero"; exit 1; fi
[ ! -f "$T/out/FAILED" ] && grep -q "second boot" "$T/work/vm.log" || { echo "FAIL: second boot after a finished run"; exit 1; }
mkdir -p "$T/secrets/sessions"; printf 'http://127.0.0.1:%s/session/FAILED' "$PORT" > "$T/secrets/sessions/FAILED"
if run_vm ""; then echo "FAIL: a second boot should exit non-zero"; exit 1; fi
[ -f "$T/out/FAILED" ] && grep -q "second boot" "$T/out/FAILED" && grep -q "second boot" "$T/work/vm.log" \
    && [ ! -e "$T/secrets/sessions" ] || { cat "$T/stdout.txt"; echo "FAIL: second boot not reported / sessions left"; exit 1; }
echo "ok 2: a second boot uploads FAILED if it still can, and stops"

# 3. a failing run: FAILED marker, receipts still uploaded
reset
echo 500 > "$T/delete_status"   # a cancel GCS does not confirm is logged, not counted
if STUB_EXIT=4 run_vm ""; then echo "FAIL: run 3 should exit non-zero"; exit 1; fi
grep -q "cancel of the DONE session failed (HTTP 500)" "$T/work/vm.log" && grep -q "cancelled 0 unused upload sessions" "$T/work/vm.log" \
    || { cat "$T/work/vm.log"; echo "FAIL: run 3 counted an unconfirmed cancel"; exit 1; }
[ -f "$T/out/FAILED" ] && [ ! -f "$T/out/DONE" ] && [ -f "$T/out/quick.ckA.out.tgz" ] || { echo "FAIL: run 3 markers"; exit 1; }
grep -qx DONE "$T/deletes.log" || { echo "FAIL: run 3 did not cancel the DONE session"; exit 1; }
echo "ok 3: FAILED marker, receipts still uploaded"

# 4. a corrupted part: fail closed before anything runs
reset
echo junk >> "$T/parts/ckpt-ckB.tar"
if run_vm ""; then echo "FAIL: run 4 should exit non-zero"; exit 1; fi
expect_failed "run 4" "sha256 mismatch"
echo "ok 4: sha256 mismatch stops the run"

# 5. a hostile label is refused before anything is downloaded
reset
printf 'ckA ../evil' > "$MD/qb-checkpoints"
if run_vm ""; then echo "FAIL: run 5 should exit non-zero"; exit 1; fi
grep -q "unsafe checkpoint label" "$T/work/vm.log" || { echo "FAIL: run 5 reason"; exit 1; }
echo "ok 5: unsafe labels refused"

# 6. a service account on the VM, or an arithmetic expression in a number: fail closed before anything runs
reset
mkdir -p "$T/md/service-accounts/default"; echo sa@x > "$T/md/service-accounts/default/email"
if run_vm ""; then echo "FAIL: run 6a should exit non-zero"; exit 1; fi
expect_failed "run 6a" "lists service accounts"
reset
printf 'x[$(touch %s/pwned)]' "$T" > "$MD/qb-parallel"
if run_vm ""; then echo "FAIL: run 6b should exit non-zero"; exit 1; fi
expect_failed "run 6b" "non-numeric metadata value"
[ ! -e "$T/pwned" ] || { echo "FAIL: run 6b evaluated the metadata value"; exit 1; }
echo "ok 6: a listed service account and a non-numeric value stop the run"

# 7. the size cap is enforced on the VM: an archive over qb-max-object-bytes is not uploaded, the rest is
reset
printf 2000 > "$MD/qb-max-object-bytes"
if STUB_TAIL='head -c 5000 /dev/urandom > "$2/blob"; ' run_vm ""; then echo "FAIL: run 7 should exit non-zero"; exit 1; fi
[ -f "$T/out/FAILED" ] && [ ! -f "$T/out/quick.ckA.out.tgz" ] && [ -f "$T/out/quick.ckA.status" ] \
    && grep -q "quick.ckA.out.tgz: more than the cap of 2000 bytes, not uploaded" "$T/work/vm.log" \
    || { cat "$T/work/vm.log"; echo "FAIL: run 7 size cap"; exit 1; }
echo "ok 7: an over-cap output is not uploaded"

# 8-15. as root: sandbox units, probes with controls, users, ownership, iptables, hidepid, secret scans
if [ "$(id -u)" = 0 ] && command -v iptables >/dev/null 2>&1 && command -v systemd-run >/dev/null 2>&1 \
        && [ "$(systemctl is-system-running 2>/dev/null)" != offline ]; then
    reset
    run_vm qbt || { cat "$T/work/vm.log"; echo "FAIL: run 8 exited non-zero"; exit 1; }
    need DONE quick.ckA.out.tgz quick.ckB.out.tgz full.ckA.out.tgz undertrained.ckA.json undertrained.ckB.json
    tar -xzOf "$T/out/quick.ckA.out.tgz" ckA/result.txt | grep -q "user=qbt1 owner=qbt1" || { echo "FAIL: ckA not run as qbt1"; exit 1; }
    tar -xzOf "$T/out/quick.ckB.out.tgz" ckB/result.txt | grep -q "user=qbt2 owner=qbt2" || { echo "FAIL: ckB not run as qbt2"; exit 1; }
    tar -xzOf "$T/out/full.ckA.out.tgz" ckA/result.txt | grep -q "user=qbt1 owner=qbt1" || { echo "FAIL: full ckA not run as qbt1"; exit 1; }
    grep -q '"user":"qbt1"' "$T/out/undertrained.ckA.json" && grep -q '"user":"qbt2"' "$T/out/undertrained.ckB.json" \
        || { echo "FAIL: histogram scan not run as the label's user"; exit 1; }
    for d in ckA/out/undertrained/ckA:qbt1 ckB/out/undertrained/ckB:qbt2 ckA/out/quick/ckA:qbt1 ckB/out/quick/ckB:qbt2 \
             ckA/out/full/ckA:qbt1 ckA/home/quick:qbt1 ckA/home/full:qbt1 ckA/home/undertrained:qbt1 ckB/tmp/quick:qbt2 ckB/vartmp/quick:qbt2 ckA/tmp/full:qbt1 ckA/vartmp/undertrained:qbt1; do
        [ "$(stat -c '%U %a' "$T/work/lbl/${d%%:*}")" = "${d##*:} 700" ] || { echo "FAIL: ownership of ${d%%:*}"; exit 1; }
    done
    # each label on its own fixed-size ext4, nosuid,nodev; io_uring off
    for c in ckA ckB; do
        [ "$(findmnt -no FSTYPE --mountpoint "$T/work/lbl/$c")" = ext4 ] && findmnt -no OPTIONS --mountpoint "$T/work/lbl/$c" \
            | grep -q 'nosuid.*nodev' || { findmnt -R "$T"; echo "FAIL: $c is not on its own nosuid,nodev ext4"; exit 1; }
    done
    [ "$(cat "$T/io_uring_disabled")" = 2 ] || { echo "FAIL: io_uring_disabled not set to 2"; exit 1; }
    [ ! -e "$T/secrets/sessions" ] || { echo "FAIL: session URIs left"; exit 1; }
    for want in "sandbox: io_uring_setup refused (EPERM; root: ok)" "control: root connects to socket files" \
                "sandbox: no socket file accepts a connection" "sandbox: writable directories are exactly the expected ones" \
                "sandbox: each of root's" \
                "sandbox: /tmp is on the label's own file system" "sandbox: /var/tmp is on the label's own file system"; do
        [ "$(grep -cF "ok   $want" "$T/work/vm.log")" = 2 ] || { cat "$T/work/vm.log"; echo "FAIL: judge line '$want' (twice)"; exit 1; }
    done
    [ "$(stat -c '%U %a' "$T/work/vm.log")" = "root 600" ] || { echo "FAIL: vm.log must be root-only"; exit 1; }
    grep -q "judge: 0 failure(s)" "$T/work/vm.log" && [ "$(grep -c '^ok   sandbox' "$T/work/vm.log")" -ge 20 ] \
        || { cat "$T/work/vm.log"; echo "FAIL: the probe judge did not pass with every sandbox check"; exit 1; }
    for ipt in iptables ip6tables; do for u in $TEST_USERS; do
        [ "$("$ipt" -S OUTPUT | grep -c -- "--uid-owner $(id -u "$u") .*qb-isolation")" -ge 4 ] || { echo "FAIL: $ipt rules for $u"; exit 1; }
    done; done
    if runuser -u qbt1 -- cat /proc/1/cmdline >/dev/null 2>&1; then echo "FAIL: hidepid"; exit 1; fi
    [ "$(stat -c %a "$T/secrets")" = 700 ] || { echo "FAIL: secrets dir mode"; exit 1; }
    [ -z "$(systemctl list-units --plain --no-legend --all "${TEST_RUN_UNITS[@]}" 2>/dev/null)" ] || { echo "FAIL: units left behind"; exit 1; }
    pgrep -u qbt1 >/dev/null 2>&1 && { echo "FAIL: qbt1 processes outlived the run"; exit 1; }
    echo "ok 8: sandbox units per label (runs and histogram scan), judge passed with root controls, ownership, rules, hidepid"

    # 9. a reference unit as qbt1 with PrivateNetwork: the connect fails with ENETUNREACH (101), not some other error
    out="$(systemd-run --wait --pipe --collect --quiet -p User=qbt1 -p PrivateNetwork=yes -p TemporaryFileSystem=/run \
        -- /usr/bin/python3 -c 'import socket
s=socket.socket(); s.settimeout(5)
try: s.connect(("1.1.1.1",443)); print("OPEN")
except OSError as e: print(e.errno)' 2>&1 </dev/null)"
    [ "$out" = 101 ] || { echo "FAIL: the reference unit got '$out', want 101 (ENETUNREACH)"; exit 1; }
    echo "ok 9: a unit with PrivateNetwork gets ENETUNREACH (errno 101)"

    # 10. the root control fails closed: a probe root cannot reach proves nothing about the sandbox
    reset
    PROBE_METADATA_UNDER_TEST="127.0.0.1:9" run_vm qbt && { echo "FAIL: run 10 should exit non-zero"; exit 1; }
    expect_failed "run 10" "FAIL control: root reaches 127.0.0.1:9"
    echo "ok 10: an unreachable control probe stops the run"

    # 11. the secret scan detects a readable copy: a world-readable file with the signature stops the run
    reset
    cp "$MD/qb-put-urls" "$T/leak.txt"; chmod 644 "$T/leak.txt"
    run_vm qbt && { echo "FAIL: run 11 should exit non-zero"; exit 1; }
    expect_failed "run 11" "FAIL (runuser|sandbox): secret not readable anywhere"
    echo "ok 11: a readable copy of a signed URL stops the run"

    # 12. users that already exist (a second boot, a prepared image) stop the run before anything is created for them
    reset
    useradd -M -s /usr/sbin/nologin -U qbt1
    run_vm qbt && { echo "FAIL: run 12 should exit non-zero"; exit 1; }
    expect_failed "run 12" "user qbt1 already exists"
    echo "ok 12: pre-existing run users are refused"

    # 13. a host socket file the sandbox can reach (a listening socket outside /run) stops the run
    reset
    python3 -c 'import os, socket, sys, time
s = socket.socket(socket.AF_UNIX); s.bind(sys.argv[1]); os.chmod(sys.argv[1], 0o666); s.listen(8); time.sleep(600)' "$T/plant.sock" &
    PLANT=$!
    for _ in $(seq 1 50); do [ -S "$T/plant.sock" ] && break; sleep 0.1; done
    run_vm qbt && { kill "$PLANT"; echo "FAIL: run 13 should exit non-zero"; exit 1; }
    kill "$PLANT" 2>/dev/null; rm -f "$T/plant.sock"
    expect_failed "run 13" "FAIL sandbox: no socket file accepts a connection .*plant.sock"
    grep -q "FAIL sandbox: each of root's .*plant.sock.*'ok'" "$T/work/vm.log" \
        || { cat "$T/work/vm.log"; echo "FAIL: run 13: root's socket list not retried in the unit"; exit 1; }
    echo "ok 13: a reachable host socket file stops the run"

    # 14. the signature lookup ignores the case of the parameter name (gcloud emits lowercase; run 8 already uses it)
    reset
    sed -i 's/x-goog-signature=/X-Goog-Signature=/g' "$MD/qb-put-urls"
    grep -q 'X-Goog-Signature=' "$MD/qb-put-urls" || { echo "FAIL: run 14 setup"; exit 1; }
    run_vm qbt || { cat "$T/work/vm.log"; echo "FAIL: run 14 (mixed-case signature name) exited non-zero"; exit 1; }
    need DONE
    echo "ok 14: X-Goog-Signature in any case gets past the signature check"

    # 15. a start URL with no signature at all still fails closed
    reset
    sed -i 's/x-goog-signature=/x-goog-other=/g' "$MD/qb-put-urls"
    run_vm qbt && { echo "FAIL: run 15 should exit non-zero"; exit 1; }
    expect_failed "run 15" "isolation control: no X-Goog-Signature"
    echo "ok 15: no signature in qb-put-urls stops the run"
else
    echo "skip 8-15: needs root, iptables and a running systemd (try: wsl -d Ubuntu-24.04 -u root)"
fi
echo "ALL OK"
