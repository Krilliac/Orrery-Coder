#!/usr/bin/env bash
# Offline test of qb_vm_startup.sh. GET urls are file:// URLs; the output "bucket" is a small local HTTP server that speaks
# the resumable-upload protocol (POST start with the signed headers -> Location, PUT to the session). Setup is skipped and the
# quality_baseline run is a stub. Needs bash, curl, python3, git, tar. The last case (one user per checkpoint, iptables,
# hidepid, ownership) runs only as root, e.g. `wsl -d <distro> -u root -- bash orrery-zero/ops/gcp/test_qb_vm_startup.sh`.
# As root the test re-executes itself in new mount and pid namespaces (unshare --mount-proc), so the hidepid remount touches
# only that private /proc; the users, iptables rules and cron/at deny entries it creates are removed on exit. The root case
# needs outbound network (root must reach QB_TEST_PROBE, default https://storage.googleapis.com/).
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [ "$(id -u)" = 0 ] && [ -z "${QB_TEST_IN_NS:-}" ] && command -v unshare >/dev/null 2>&1; then
    exec env QB_TEST_IN_NS=1 unshare --mount --pid --fork --mount-proc bash "$HERE/$(basename "${BASH_SOURCE[0]}")" "$@"
fi
PROBE="${QB_TEST_PROBE:-https://storage.googleapis.com/}"
T="$(mktemp -d)"
SRV=""
DENY_BEFORE="$(for f in /etc/cron.deny /etc/at.deny; do [ -e "$f" ] && printf '%s ' "$f"; done; true)"
cleanup() {
    [ -n "$SRV" ] && kill "$SRV" 2>/dev/null || true
    if [ "$(id -u)" = 0 ]; then
        for ipt in iptables ip6tables; do
            command -v "$ipt" >/dev/null 2>&1 || continue
            "$ipt" -S OUTPUT 2>/dev/null | grep qb-isolation | sed 's/^-A/-D/' | while read -r r; do eval "$ipt $r" || true; done || true
        done
        [ -n "${QB_TEST_IN_NS:-}" ] || mount -o remount,hidepid=off /proc 2>/dev/null || true
        for u in qbt1 qbt2; do
            pkill -KILL -u "$u" 2>/dev/null || true
            id "$u" >/dev/null 2>&1 && { userdel -r "$u" >/dev/null 2>&1 || true; }
            for f in /etc/cron.deny /etc/at.deny; do [ -f "$f" ] && sed -i "/^$u\$/d" "$f"; done
        done
        for f in /etc/cron.deny /etc/at.deny; do  # a deny file this test created (it did not exist before) goes again
            case " $DENY_BEFORE " in *" $f "*) ;; *) [ -f "$f" ] && [ ! -s "$f" ] && rm -f "$f" ;; esac
        done
    fi
    rm -rf "$T"
}
trap cleanup EXIT
MD="$T/md/attributes"   # the same layout as the metadata server: attributes/<key> and service-accounts/
mkdir -p "$MD" "$T/parts" "$T/out" "$T/venv/bin"
chmod 755 "$T"

# a tiny stand-in repository: the test is about the driver, not the code under test
export GIT_AUTHOR_NAME=t GIT_AUTHOR_EMAIL=t@invalid GIT_COMMITTER_NAME=t GIT_COMMITTER_EMAIL=t@invalid
git init -q "$T/mini"
printf 'x\n' > "$T/mini/file.txt"
(cd "$T/mini" && git add file.txt && git commit -q -m init && git bundle create "$T/parts/repo.bundle" HEAD >/dev/null 2>&1)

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
            and h.get("x-goog-content-length-range", "").startswith("0,")
        open(hdrlog, "a").write(json.dumps({"name": name, "ok": ok}) + "\n")
        if not ok or name in seen:
            self.send_response(412 if name in seen else 400); self.send_header("Content-Length", "0"); self.end_headers(); return
        seen.add(name)
        self.send_response(200)
        self.send_header("Location", f"http://127.0.0.1:{self.server.server_port}/session/{name}")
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
start_srv

printf '#!/bin/sh\nwhile [ $# -gt 0 ]; do [ "$1" = --out ] && out="$2"; shift; done\necho "{\\"ok\\":1,\\"user\\":\\"$(id -un)\\"}" > "$out"\n' > "$T/venv/bin/python"
chmod 755 "$T/venv/bin/python"

make_meta() {  # make_meta <ckB tar is intact: 1|0>
    python3 - "$T" "$PORT" <<'PY'
import hashlib, io, json, sys, tarfile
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
put = {n: f"http://127.0.0.1:{port}/start/{n}?X-Goog-Signature=abc" for n in outs}
meta = {"qb-run": "t1", "qb-bucket": "b", "qb-mode": "quick", "qb-checkpoints": "ckA ckB", "qb-full-checkpoints": "ckA",
        "qb-parallel": "2", "qb-threads": "8", "qb-poweroff": "0", "qb-extra-args": "--limit-per-suite 2",
        "qb-get-urls": json.dumps(get), "qb-put-urls": json.dumps(put), "qb-sha256": json.dumps(sha)}
for k, v in meta.items():
    open(f"{t}/md/attributes/{k}", "w").write(v)
PY
}
make_meta

STUB='echo "only=$QB_ONLY threads=$QB_THREADS args=${*:3} user=$(id -un) owner=$(stat -c %U "$2")" > "$2/result.txt"'
run_vm() {  # run_vm <QB_RUN_AS value>
    QB_METADATA_BASE="file://$MD" QB_WORKDIR="$T/work" QB_SECRETS_DIR="$T/secrets" QB_RUN_AS="$1" QB_SKIP_SETUP=1 \
        QB_VENV="$T/venv" QB_RUN_CMD="$STUB; exit ${STUB_EXIT:-0}" QB_PROBE_URLS="${PROBES_UNDER_TEST:-$PROBE}" \
        bash "$HERE/qb_vm_startup.sh" > "$T/stdout.txt" 2>&1
}
drop_rules() {
    for ipt in iptables ip6tables; do
        command -v "$ipt" >/dev/null 2>&1 || continue
        "$ipt" -S OUTPUT 2>/dev/null | grep qb-isolation | sed 's/^-A/-D/' | while read -r r; do eval "$ipt $r" || true; done || true
    done
}
reset() {
    kill "$SRV" 2>/dev/null || true
    rm -rf "$T/out" "$T/work" "$T/secrets" "$T/starts.log" "$T/md/service-accounts"; mkdir -p "$T/out"
    if [ "$(id -u)" = 0 ]; then drop_rules; fi
    start_srv; make_meta
}
expect_failed() {  # expect_failed <case> <reason regex>
    [ -f "$T/out/FAILED" ] && [ ! -f "$T/out/DONE" ] && ! ls "$T/out"/*.out.tgz >/dev/null 2>&1 \
        || { cat "$T/stdout.txt"; echo "FAIL: $1 should stop with FAILED before running anything"; exit 1; }
    grep -Eq "$2" "$T/work/vm.log" || { cat "$T/work/vm.log"; echo "FAIL: $1 reason (want /$2/)"; exit 1; }
}
need() { for f in "$@"; do [ -f "$T/out/$f" ] || { cat "$T/stdout.txt"; echo "FAIL: missing $f"; exit 1; }; done; }

# 1. no users: DONE, one tgz per (mode, label), threads split 8 / 2, the histogram scan, resumable headers
run_vm "" || { cat "$T/stdout.txt"; echo "FAIL: run 1 exited non-zero"; exit 1; }
need DONE vm.log quick.ckA.out.tgz quick.ckB.out.tgz full.ckA.out.tgz quick.ckA.status full.ckA.log undertrained.ckA.json undertrained.ckB.json
[ ! -f "$T/out/FAILED" ] || { echo "FAIL: FAILED marker present"; exit 1; }
tar -xzOf "$T/out/quick.ckA.out.tgz" ckA/result.txt | grep -q "only=ckA threads=4 args=--quick --limit-per-suite 2" \
    || { tar -xzOf "$T/out/quick.ckA.out.tgz" ckA/result.txt; echo "FAIL: quick args/threads"; exit 1; }
tar -xzOf "$T/out/full.ckA.out.tgz" ckA/result.txt | grep -q "threads=8 args=--full" || { echo "FAIL: full phase threads"; exit 1; }
if grep -q '"ok": false' "$T/starts.log"; then cat "$T/starts.log"; echo "FAIL: a session start lacked a signed header"; exit 1; fi
[ "$(wc -l < "$T/starts.log")" -ge 15 ] || { echo "FAIL: sessions were not opened for every output"; exit 1; }
echo "ok 1: DONE, receipts and histogram scan uploaded through resumable sessions, threads split"

# 2. a failing run: FAILED marker, receipts still uploaded
reset
if STUB_EXIT=4 run_vm ""; then echo "FAIL: run 2 should exit non-zero"; exit 1; fi
[ -f "$T/out/FAILED" ] && [ ! -f "$T/out/DONE" ] && [ -f "$T/out/quick.ckA.out.tgz" ] || { echo "FAIL: run 2 markers"; exit 1; }
echo "ok 2: FAILED marker, receipts still uploaded"

# 3. a corrupted part: fail closed before anything runs
reset
echo junk >> "$T/parts/ckpt-ckB.tar"
if run_vm ""; then echo "FAIL: run 3 should exit non-zero"; exit 1; fi
[ -f "$T/out/FAILED" ] && [ ! -f "$T/out/quick.ckA.out.tgz" ] || { echo "FAIL: run 3 should stop before running"; exit 1; }
grep -q "sha256 mismatch" "$T/work/vm.log" || { echo "FAIL: no sha mismatch in the log"; exit 1; }
echo "ok 3: sha256 mismatch stops the run"

# 4. a hostile label is refused before anything is downloaded
reset
printf 'ckA ../evil' > "$MD/qb-checkpoints"
if run_vm ""; then echo "FAIL: run 4 should exit non-zero"; exit 1; fi
grep -q "unsafe checkpoint label" "$T/work/vm.log" || { echo "FAIL: run 4 reason"; exit 1; }
echo "ok 4: unsafe labels refused"

# 5. a service account on the VM (a token source next to untrusted code): fail closed before anything runs
reset
mkdir -p "$T/md/service-accounts/default"; echo sa@x > "$T/md/service-accounts/default/email"
if run_vm ""; then echo "FAIL: run 5 should exit non-zero"; exit 1; fi
expect_failed "run 5" "lists service accounts"
echo "ok 5: a listed service account stops the run"

# 6. an arithmetic expression in a numeric metadata value is refused (bash arithmetic would evaluate it)
reset
printf 'x[$(touch %s/pwned)]' "$T" > "$MD/qb-parallel"
if run_vm ""; then echo "FAIL: run 6 should exit non-zero"; exit 1; fi
expect_failed "run 6" "non-numeric metadata value"
[ ! -e "$T/pwned" ] || { echo "FAIL: run 6 evaluated the metadata value"; exit 1; }
echo "ok 6: non-numeric metadata refused"

# 7-9. as root: one user per checkpoint, output dirs owned by them, iptables owner rules, hidepid, probes with controls
if [ "$(id -u)" = 0 ] && command -v iptables >/dev/null 2>&1 && command -v ip6tables >/dev/null 2>&1; then
    reset
    run_vm qbt || { cat "$T/stdout.txt"; echo "FAIL: run 7 exited non-zero"; exit 1; }
    need DONE quick.ckA.out.tgz quick.ckB.out.tgz full.ckA.out.tgz undertrained.ckA.json undertrained.ckB.json
    tar -xzOf "$T/out/quick.ckA.out.tgz" ckA/result.txt | grep -q "user=qbt1 owner=qbt1" || { echo "FAIL: ckA not run as qbt1"; exit 1; }
    tar -xzOf "$T/out/quick.ckB.out.tgz" ckB/result.txt | grep -q "user=qbt2 owner=qbt2" || { echo "FAIL: ckB not run as qbt2"; exit 1; }
    tar -xzOf "$T/out/full.ckA.out.tgz" ckA/result.txt | grep -q "user=qbt1 owner=qbt1" || { echo "FAIL: full ckA not run as qbt1"; exit 1; }
    grep -q '"user":"qbt1"' "$T/out/undertrained.ckA.json" && grep -q '"user":"qbt2"' "$T/out/undertrained.ckB.json" \
        || { cat "$T/out/undertrained.ckA.json"; echo "FAIL: histogram scan not run as the label's user"; exit 1; }
    [ "$(stat -c '%U %a' "$T/work/out/undertrained/ckA")" = "qbt1 700" ] || { echo "FAIL: undertrained dir ownership"; exit 1; }
    [ "$(stat -c '%U %a' "$T/work/out/undertrained/ckB")" = "qbt2 700" ] || { echo "FAIL: undertrained ckB dir ownership"; exit 1; }
    [ "$(stat -c '%U %a' "$T/work/out/quick/ckA")" = "qbt1 700" ] || { echo "FAIL: quick ckA dir ownership"; exit 1; }
    [ "$(stat -c '%U %a' "$T/work/out/quick/ckB")" = "qbt2 700" ] || { echo "FAIL: quick ckB dir ownership"; exit 1; }
    [ "$(stat -c '%U %a' "$T/work/out/full/ckA")" = "qbt1 700" ] || { echo "FAIL: full dir ownership"; exit 1; }
    [ "$(stat -c '%U %a' "$T/work/vm.log")" = "root 600" ] || { echo "FAIL: vm.log must be root-only"; exit 1; }
    for ipt in iptables ip6tables; do
        for u in qbt1 qbt2; do
            [ "$("$ipt" -S OUTPUT | grep -c -- "--uid-owner $(id -u "$u") .*qb-isolation")" -ge 4 ] \
                || { "$ipt" -S OUTPUT; echo "FAIL: $ipt owner rules missing for $u"; exit 1; }
        done
    done
    if runuser -u qbt1 -- cat /proc/1/cmdline >/dev/null 2>&1; then echo "FAIL: hidepid"; exit 1; fi
    if runuser -u qbt2 -- curl -sS --max-time 8 -o /dev/null "$PROBE" 2>/dev/null; then echo "FAIL: qbt2 reaches $PROBE"; exit 1; fi
    curl -sS --max-time 8 -o /dev/null "$PROBE" || { echo "FAIL: root lost egress"; exit 1; }
    [ "$(stat -c %a "$T/secrets")" = 700 ] || { echo "FAIL: secrets dir mode"; exit 1; }
    if runuser -u qbt1 -- ls "$T/secrets" >/dev/null 2>&1; then echo "FAIL: qbt1 can read the sessions"; exit 1; fi
    grep -qx qbt1 /etc/cron.deny || { echo "FAIL: qbt1 not in cron.deny"; exit 1; }
    pgrep -u qbt1 >/dev/null 2>&1 && { echo "FAIL: qbt1 processes outlived the run"; exit 1; }
    echo "ok 7: per-checkpoint users (runs and histogram scan), ownership, iptables/ip6tables rules, hidepid, probes, root egress"

    # 8. the root control fails closed: a probe root cannot reach proves nothing about the run users
    reset
    PROBES_UNDER_TEST="http://127.0.0.1:9/" run_vm qbt && { echo "FAIL: run 8 should exit non-zero"; exit 1; }
    expect_failed "run 8" "isolation control: root cannot reach"
    echo "ok 8: an unreachable control probe stops the run"

    # 9. the negative check really detects reachability: loopback is allowed for the run users, so this probe must fail the run
    reset
    PROBES_UNDER_TEST="http://127.0.0.1:$PORT/" run_vm qbt && { echo "FAIL: run 9 should exit non-zero"; exit 1; }
    expect_failed "run 9" "isolation: qbt1 reaches"
    echo "ok 9: a reachable probe stops the run"
else
    echo "skip 7-9: needs root with iptables (try: wsl -u root)"
fi
echo "ALL OK"
