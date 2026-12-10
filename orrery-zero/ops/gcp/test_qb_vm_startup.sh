#!/usr/bin/env bash
# Offline test of qb_vm_startup.sh: metadata and every signed URL are file:// URLs (curl reads and writes them), setup is
# skipped, the quality_baseline run is a stub. Needs bash, curl, python3, git, tar. Run it from anywhere:
#   bash orrery-zero/ops/gcp/test_qb_vm_startup.sh
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/../../.." && pwd)"
T="$(mktemp -d)"
trap 'rm -rf "$T"' EXIT
mkdir -p "$T/meta" "$T/parts" "$T/out"

# a tiny stand-in repository: the test is about the driver, not the code under test
export GIT_AUTHOR_NAME=t GIT_AUTHOR_EMAIL=t@invalid GIT_COMMITTER_NAME=t GIT_COMMITTER_EMAIL=t@invalid
git init -q "$T/mini"
printf 'x\n' > "$T/mini/file.txt"
(cd "$T/mini" && git add file.txt && git commit -q -m init && git bundle create "$T/parts/repo.bundle" HEAD >/dev/null 2>&1)
python3 - "$T" <<'PY'
import hashlib, io, json, sys, tarfile
t = sys.argv[1]
def add(tf, name, data=b"{}"):
    ti = tarfile.TarInfo(name); ti.size = len(data); tf.addfile(ti, io.BytesIO(data))
with tarfile.open(f"{t}/parts/common.tar", "w") as tf:
    add(tf, "bundle/checkpoints/.keep", b"")  # directory placeholder
    add(tf, "bundle/evalsets/manifest.json")
for label in ("ckA", "ckB"):
    with tarfile.open(f"{t}/parts/ckpt-{label}.tar", "w") as tf:
        add(tf, f"bundle/checkpoints/{label}/hf/config.json")
names = ["repo.bundle", "common.tar", "ckpt-ckA.tar", "ckpt-ckB.tar"]
sha = {n: hashlib.sha256(open(f"{t}/parts/{n}", "rb").read()).hexdigest() for n in names}
get = {n: f"file://{t}/parts/{n}" for n in names}
outs = ["vm.log", "DONE", "FAILED"]
for m, ls in (("quick", ("ckA", "ckB")), ("full", ("ckA",))):
    for l in ls:
        outs += [f"{m}.{l}.out.tgz", f"{m}.{l}.log", f"{m}.{l}.status"]
put = {n: f"file://{t}/out/{n}" for n in outs}
meta = {"qb-run": "t1", "qb-bucket": "b", "qb-mode": "quick", "qb-checkpoints": "ckA ckB", "qb-full-checkpoints": "ckA",
        "qb-parallel": "2", "qb-threads": "8", "qb-poweroff": "0", "qb-extra-args": "--limit-per-suite 2",
        "qb-get-urls": json.dumps(get), "qb-put-urls": json.dumps(put), "qb-sha256": json.dumps(sha)}
for k, v in meta.items():
    open(f"{t}/meta/{k}", "w").write(v)
PY

run_vm() {
    QB_METADATA_BASE="file://$T/meta" QB_WORKDIR="$T/work" QB_RUN_AS= QB_SKIP_SETUP=1 \
        QB_RUN_CMD='echo "only=$QB_ONLY threads=$QB_THREADS args=${*:3}" > "$2/result.txt"; exit "${STUB_EXIT:-0}"' \
        bash "$HERE/qb_vm_startup.sh" > "$T/stdout.txt" 2>&1
}

# 1. everything passes: DONE, one tgz per (mode, label), threads split 8 / 2
run_vm || { cat "$T/stdout.txt"; echo "FAIL: run 1 exited non-zero"; exit 1; }
for f in DONE vm.log quick.ckA.out.tgz quick.ckB.out.tgz full.ckA.out.tgz quick.ckA.status full.ckA.log; do
    [ -f "$T/out/$f" ] || { cat "$T/stdout.txt"; echo "FAIL: missing $f"; exit 1; }
done
[ ! -f "$T/out/FAILED" ] || { echo "FAIL: FAILED marker present"; exit 1; }
tar -xzOf "$T/out/quick.ckA.out.tgz" ckA/result.txt | grep -q "only=ckA threads=4 args=--quick --limit-per-suite 2" \
    || { tar -xzOf "$T/out/quick.ckA.out.tgz" ckA/result.txt; echo "FAIL: quick args/threads"; exit 1; }
tar -xzOf "$T/out/full.ckA.out.tgz" ckA/result.txt | grep -q "threads=8 args=--full" || { echo "FAIL: full phase threads"; exit 1; }
echo "ok 1: DONE, receipts uploaded, threads split"

# 2. a failing run: FAILED marker, receipts still uploaded
rm -rf "$T/out" "$T/work"; mkdir -p "$T/out"
STUB_EXIT=4 run_vm && { echo "FAIL: run 2 should exit non-zero"; exit 1; }
[ -f "$T/out/FAILED" ] && [ ! -f "$T/out/DONE" ] && [ -f "$T/out/quick.ckA.out.tgz" ] || { echo "FAIL: run 2 markers"; exit 1; }
echo "ok 2: FAILED marker, receipts still uploaded"

# 3. a corrupted part: fail closed before anything runs
rm -rf "$T/out" "$T/work"; mkdir -p "$T/out"
echo junk >> "$T/parts/ckpt-ckB.tar"
run_vm && { echo "FAIL: run 3 should exit non-zero"; exit 1; }
[ -f "$T/out/FAILED" ] && [ ! -f "$T/out/quick.ckA.out.tgz" ] || { echo "FAIL: run 3 should stop before running"; exit 1; }
grep -q "sha256 mismatch" "$T/work/vm.log" || { echo "FAIL: no sha mismatch in the log"; exit 1; }
echo "ok 3: sha256 mismatch stops the run"
echo "ALL OK"
