"""Operator-side helper for the GCP quality-baseline run (see README.md in this directory).

Runs on the operator's machine, never on the VM. It creates no GCP resource by itself: ``bundle`` is local, ``sign``
calls ``gcloud storage sign-url`` (a local signing call through the IAM API, no resource), and ``upload``, ``launch`` and
``fetch`` PRINT the gcloud commands unless ``--execute`` is given.

    bundle   build the local bundle directory: repo.bundle (git bundle of a ref), common.tar, ckpt-<label>.tar per
             checkpoint (via quality_baseline_vm.sh pack-parts) and bundle.sha256.json
    upload   copy the bundle directory to gs://BUCKET/RUN/bundle/
    launch   sign the URLs, write the metadata files and print (or run) the ``gcloud compute instances create`` command
    fetch    copy gs://BUCKET/RUN/out/ to a local directory

Credentials: the signer is an account you control (``--signer``, a service account you may impersonate; it needs
``roles/iam.serviceAccountTokenCreator`` for you and object access on the bucket for itself). Its key never exists and
nothing it can do leaves your machine: the VM only ever sees URLs that name one object, one verb and expire.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shlex
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Sequence

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[2]
VM_SCRIPT = REPO_ROOT / "orrery-zero" / "ops" / "quality_baseline_vm.sh"
STARTUP = HERE / "qb_vm_startup.sh"
GCLOUD = os.environ.get("GCLOUD", "gcloud")
MAX_SIGN_SECONDS = 7 * 24 * 3600  # V4 signed URLs live at most 7 days
MODES = ("quick", "full")


def find_bash() -> str:
    """A POSIX bash: $QB_BASH, else Git for Windows' bash next to git (``C:\Windows\System32\bash.exe`` is WSL and cannot
    read Windows paths), else the first bash on PATH."""
    if os.environ.get("QB_BASH"):
        return os.environ["QB_BASH"]
    git = shutil.which("git")
    if os.name == "nt" and git:
        for rel in ("bin/bash.exe", "../bin/bash.exe", "../../bin/bash.exe"):
            cand = (Path(git).parent / rel).resolve()
            if cand.is_file():
                return str(cand)
    return shutil.which("bash") or "bash"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def part_names(labels: Sequence[str]) -> list[str]:
    return ["repo.bundle", "common.tar", *[f"ckpt-{x}.tar" for x in labels]]


def output_names(labels: Sequence[str], full_labels: Sequence[str], mode: str) -> list[str]:
    """Every object name the VM may write: the exact set that gets a signed PUT URL."""
    names = ["vm.log", "DONE", "FAILED"]
    phases = [(mode, list(labels))]
    if mode == "quick" and full_labels:
        phases.append(("full", list(full_labels)))
    for m, ls in phases:
        for label in ls:
            names += [f"{m}.{label}.out.tgz", f"{m}.{label}.log", f"{m}.{label}.status"]
    names += [f"undertrained.{label}.json" for label in labels]
    return names


def quote(arg: str) -> str:
    """Quoted for both bash and PowerShell: double quotes only when needed (no embedded quotes are ever passed)."""
    return arg if arg and all(c.isalnum() or c in "-_./:=,@%+^" for c in arg) else '"' + arg.replace('"', '\\"') + '"'


def sign_urls(gs_urls: Sequence[str], verb: str, duration_s: int, signer: str, runner=subprocess.run) -> dict[str, str]:
    """{gs url: signed url} through one ``gcloud storage sign-url`` call (the signing is done by IAM for ``signer``)."""
    if not 0 < duration_s <= MAX_SIGN_SECONDS:
        raise SystemExit(f"signed URLs live at most 7 days, got {duration_s}s")
    cmd = [GCLOUD, "storage", "sign-url", *gs_urls, f"--duration={duration_s}s", f"--http-verb={verb}",
           f"--impersonate-service-account={signer}", "--format=json"]
    proc = runner(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise SystemExit(f"gcloud storage sign-url failed ({proc.returncode}); the signer needs "
                         f"roles/iam.serviceAccountTokenCreator for you:\n{proc.stderr.strip()[-600:]}")
    rows = json.loads(proc.stdout)
    out = {r["resource"]: r["signed_url"] for r in rows}
    missing = [u for u in gs_urls if u not in out]
    if missing:
        raise SystemExit(f"sign-url returned no URL for {missing[:3]}")
    return out


def cmd_bundle(args: argparse.Namespace) -> int:
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    status = subprocess.run(["git", "-C", str(REPO_ROOT), "status", "--porcelain", "--untracked-files=no"],
                            capture_output=True, text=True, check=True).stdout.strip()
    if status and not args.allow_dirty:
        raise SystemExit("the working tree has uncommitted changes; the VM runs a git bundle of a commit. Commit first "
                         "(or --allow-dirty to bundle the last commit anyway; receipts then say what the commit was)")
    subprocess.run(["git", "-C", str(REPO_ROOT), "bundle", "create", str(out / "repo.bundle"), args.ref], check=True)
    env = dict(os.environ, EVALSETS=str(args.evalsets), ANCHOR=str(args.anchor), SCRATCH=str(args.scratch), WORK=str(args.work))
    for key, val in (("TRAINING_MANIFEST", args.training_manifest), ("TOKEN_HISTOGRAM", args.token_histogram)):
        if val:
            env[key] = str(val)
    subprocess.run([find_bash(), str(VM_SCRIPT), "pack-parts", str(out), *[str(c) for c in args.checkpoints]], env=env, check=True)
    labels = [Path(c).resolve().parent.name for c in args.checkpoints]
    sums = {n: sha256_file(out / n) for n in part_names(labels)}
    (out / "bundle.sha256.json").write_text(json.dumps(sums, indent=2) + "\n", encoding="utf-8")
    for n in part_names(labels):
        print(f"{(out / n).stat().st_size / 1e6:10.1f} MB  {n}  {sums[n][:16]}")
    return 0


def cmd_upload(args: argparse.Namespace) -> int:
    cmd = [GCLOUD, "storage", "cp", "--no-clobber", *[str(p) for p in sorted(args.bundle_dir.glob("*")) if p.is_file()],
           f"gs://{args.bucket}/{args.run}/bundle/"]
    print(" ".join(quote(c) for c in cmd))
    if args.execute:
        return subprocess.run(cmd, check=False).returncode
    return 0


def cmd_fetch(args: argparse.Namespace) -> int:
    cmd = [GCLOUD, "storage", "cp", "--recursive", f"gs://{args.bucket}/{args.run}/out/*", str(args.dest)]
    print(" ".join(quote(c) for c in cmd))
    if args.execute:
        args.dest.mkdir(parents=True, exist_ok=True)
        return subprocess.run(cmd, check=False).returncode
    return 0


def cmd_launch(args: argparse.Namespace) -> int:
    labels = list(args.checkpoints)
    full_labels = list(args.full_checkpoints or [])
    sums = json.loads((args.bundle_dir / "bundle.sha256.json").read_text(encoding="utf-8"))
    for n in part_names(labels):
        if n not in sums:
            raise SystemExit(f"{n} is not in bundle.sha256.json: build the bundle with this checkpoint first")
    if args.mode == "full" and full_labels:
        raise SystemExit("--full-checkpoints only applies after a quick phase (--mode quick)")
    duration = int(args.url_hours * 3600)
    base = f"gs://{args.bucket}/{args.run}"
    get = sign_urls([f"{base}/bundle/{n}" for n in part_names(labels)], "GET", duration, args.signer)
    names = output_names(labels, full_labels, args.mode)
    put = sign_urls([f"{base}/out/{n}" for n in names], "PUT", duration, args.signer)
    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    meta_dir = args.bundle_dir / f"launch-{args.instance}-{stamp}"
    meta_dir.mkdir(parents=True)
    values = {
        "qb-get-urls": json.dumps({n: get[f"{base}/bundle/{n}"] for n in part_names(labels)}),
        "qb-put-urls": json.dumps({n: put[f"{base}/out/{n}"] for n in names}),
        "qb-sha256": json.dumps({n: sums[n] for n in part_names(labels)}),
        "qb-run": args.run, "qb-bucket": args.bucket, "qb-mode": args.mode, "qb-checkpoints": " ".join(labels),
        "qb-full-checkpoints": " ".join(full_labels), "qb-parallel": str(args.parallel or len(labels)),
        "qb-threads": str(args.threads or ""), "qb-extra-args": args.extra_args or "", "qb-fim-rate": str(args.fim_rate),
        "qb-poweroff": "1", "qb-max-hours": str(args.max_hours),
    }
    values = {k: v for k, v in values.items() if v != ""}
    files = {}
    for key, value in values.items():
        p = meta_dir / f"{key}.txt"
        p.write_text(value, encoding="utf-8", newline="")
        files[key] = p
    cmd = [GCLOUD, "compute", "instances", "create", args.instance, f"--project={args.project}", f"--zone={args.zone}",
           f"--machine-type={args.machine_type}", "--image-family=ubuntu-2404-lts-amd64", "--image-project=ubuntu-os-cloud",
           f"--boot-disk-size={args.disk_gb}GB", "--boot-disk-type=pd-balanced", "--no-service-account", "--no-scopes",
           "--shielded-secure-boot", "--shielded-vtpm", "--shielded-integrity-monitoring",
           f"--max-run-duration={int(args.max_hours)}h", "--instance-termination-action=DELETE",
           "--metadata=block-project-ssh-keys=TRUE,enable-oslogin=FALSE",
           "--metadata-from-file=" + ",".join([f"startup-script={STARTUP}", *[f"{k}={v}" for k, v in files.items()]])]
    print(f"# signed URLs valid {args.url_hours} h; metadata files in {meta_dir} (they hold the URLs: do not share or commit)")
    print(" ".join(quote(c) for c in cmd))
    if args.execute:
        return subprocess.run(cmd, check=False).returncode
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("bundle")
    b.add_argument("--out", type=Path, required=True)
    b.add_argument("--ref", default="HEAD")
    b.add_argument("--allow-dirty", action="store_true")
    b.add_argument("--evalsets", type=Path, required=True)
    b.add_argument("--anchor", type=Path, required=True)
    b.add_argument("--scratch", type=Path, required=True)
    b.add_argument("--work", type=Path, required=True)
    b.add_argument("--training-manifest", type=Path)
    b.add_argument("--token-histogram", type=Path)
    b.add_argument("--checkpoints", type=Path, nargs="+", required=True, help="the <export>/hf directories")
    for name in ("upload", "fetch", "launch"):
        p = sub.add_parser(name)
        p.add_argument("--bucket", required=True)
        p.add_argument("--run", required=True)
        p.add_argument("--execute", action="store_true", help="run the command instead of printing it")
        if name == "upload":
            p.add_argument("--bundle-dir", type=Path, required=True)
        if name == "fetch":
            p.add_argument("--dest", type=Path, required=True)
        if name == "launch":
            p.add_argument("--bundle-dir", type=Path, required=True)
            p.add_argument("--project", required=True)
            p.add_argument("--zone", default="us-central1-a")
            p.add_argument("--instance", required=True)
            p.add_argument("--machine-type", default="n2-standard-16")
            p.add_argument("--disk-gb", type=int, default=60)
            p.add_argument("--signer", required=True, help="service account that signs (you need TokenCreator on it)")
            p.add_argument("--url-hours", type=float, default=48.0)
            p.add_argument("--mode", choices=MODES, default="quick")
            p.add_argument("--checkpoints", nargs="+", required=True, help="labels (the export directory names)")
            p.add_argument("--full-checkpoints", nargs="*", default=[], help="labels to run --full after the quick phase")
            p.add_argument("--parallel", type=int, default=0)
            p.add_argument("--threads", type=int, default=0, help="total torch threads (default: nproc of the VM)")
            p.add_argument("--extra-args", default="")
            p.add_argument("--fim-rate", type=float, default=0.0)
            p.add_argument("--max-hours", type=int, default=40)
    return ap


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return {"bundle": cmd_bundle, "upload": cmd_upload, "fetch": cmd_fetch, "launch": cmd_launch}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
