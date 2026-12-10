"""Operator-side helper for the GCP quality-baseline run (see README.md in this directory).

Runs on the operator's machine, never on the VM. It creates no GCP resource by itself: ``bundle`` is local, ``launch`` calls
``gcloud storage sign-url`` (a signing call through the IAM API, no resource) and read-only ``gcloud storage`` lookups, and
``upload``, ``launch`` and ``fetch`` PRINT the gcloud commands unless ``--execute`` is given.

    bundle   build the local bundle directory: repo.bundle (a single-commit git bundle of a ref: no history is shipped),
             common.tar, ckpt-<label>.tar per checkpoint (via quality_baseline_vm.sh pack-parts) and bundle.sha256.json
    upload   copy the bundle directory to gs://BUCKET/qb/RUN/bundle/ (refuses a gs://BUCKET/qb/RUN/ that already holds objects)
    launch   sign the URLs, write the metadata files and print (or run) the ``gcloud compute instances create`` command
    fetch    copy gs://BUCKET/qb/RUN/out/ to a local directory and unpack every *.out.tgz safely (tarfile filter "data")

Signing: ``gcloud storage sign-url --impersonate-service-account`` (the signer needs roles/iam.serviceAccountTokenCreator for
you); such URLs live at most 12 hours (2 by default), so the GET URLs (bundle) are only good for the boot, and every output object is
signed as a resumable-upload START (POST with x-goog-resumable: start); the VM opens the sessions once, at boot, and the
session URIs (valid about a week) carry the later uploads. Once the VM has opened them, remove the two URL keys from the
instance metadata (``launch`` prints the command).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
from pathlib import Path
from typing import Any, Callable, Sequence

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[2]
VM_SCRIPT = REPO_ROOT / "orrery-zero" / "ops" / "quality_baseline_vm.sh"
STARTUP = HERE / "qb_vm_startup.sh"
GCLOUD = os.environ.get("GCLOUD") or shutil.which("gcloud") or "gcloud"
MAX_SIGN_HOURS = 12  # impersonated signing: the system-managed key may not outlive 12 h
MAX_RUN_HOURS = 90  # progress objects are numbered with two digits
NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
OBJECT_PREFIX = "qb"  # every object lives under gs://BUCKET/qb/<run>/ (the signer's IAM condition names this prefix)
MODES = ("quick", "full")
CMD_SAFE_RE = re.compile(r"^[A-Za-z0-9._-]+$")
# GCE names (they also pass through cmd.exe on Windows, so nothing outside these sets is accepted)
GCE_RES = {
    "instance": re.compile(r"^[a-z]([-a-z0-9]{0,61}[a-z0-9])?$"),
    "zone": re.compile(r"^[a-z]+-[a-z]+[0-9]+-[a-z]$"),
    "project": re.compile(r"^[a-z][-a-z0-9]{4,28}[a-z0-9]$"),
    "machine_type": re.compile(r"^[a-z0-9][-a-z0-9]{0,62}$"),
    "bucket": re.compile(r"^[a-z0-9][-a-z0-9._]{1,61}[a-z0-9]$"),
    "region": re.compile(r"^[a-z0-9-]+$"),
    "signer": re.compile(r"^[a-z][-a-z0-9]{4,28}[a-z0-9]@[a-z][-a-z0-9]{4,28}[a-z0-9][.]iam[.]gserviceaccount[.]com$"),
}
SIGNED_HEADERS = {"x-goog-resumable": "start", "x-goog-if-generation-match": "0"}  # GCS ignores a length range on POST
MAX_EXTRACT_MEMBERS = 200_000
MAX_EXTRACT_BYTES = 8 * 1024 ** 3
CMD_UNSAFE_PATH_CHARS = ',^&|<>%"'
# Windows device names (with or without an extension): a member called NUL.txt or COM1 would not become a file there
WINDOWS_RESERVED = frozenset({"CON", "PRN", "AUX", "NUL", "CONIN$", "CONOUT$",
                              *[f"{d}{n}" for d in ("COM", "LPT") for n in "0123456789\u00b9\u00b2\u00b3"]})


def check_gce(kind: str, value: str | None) -> str | None:
    if value is not None and not GCE_RES[kind].fullmatch(value):
        raise SystemExit(f"--{kind.replace('_', '-')} {value!r} must match {GCE_RES[kind].pattern}")
    return value


def check_cmd_path(p: Path | str) -> Path:
    """A local path that goes into a gcloud argument: on Windows gcloud.cmd hands it to cmd.exe unquoted."""
    if any(ch in str(p) for ch in CMD_UNSAFE_PATH_CHARS):
        raise SystemExit(f"{p}: the path holds a character gcloud or cmd.exe would interpret ({CMD_UNSAFE_PATH_CHARS}); "
                         "use another directory")
    return Path(p)


def windows_unsafe(part: str) -> bool:
    """A path component Windows would not store as written: a device name, or a trailing dot or space."""
    return part.endswith((".", " ")) or part.split(".", 1)[0].rstrip(" ").upper() in WINDOWS_RESERVED


def check_name(kind: str, value: str) -> str:
    if not NAME_RE.fullmatch(value) or ".." in value:
        raise SystemExit(f"{kind} {value!r} must match {NAME_RE.pattern} and not contain '..'")
    return value


def run_base(bucket: str, run: str) -> str:
    return f"gs://{check_gce('bucket', bucket)}/{OBJECT_PREFIX}/{check_name('run name', run)}"


def find_bash() -> str:
    """A POSIX bash: $QB_BASH, else Git for Windows' bash next to git (the System32 bash.exe is WSL and cannot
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


def output_names(labels: Sequence[str], full_labels: Sequence[str], mode: str, max_hours: int = 40) -> list[str]:
    """Every object name the VM may write: the exact set that gets a signed session-start URL (all of them write-once)."""
    names = ["vm.log", "DONE", "FAILED", *[f"progress.{n:02d}.txt" for n in range(max_hours + 2)]]
    phases = [(mode, list(labels))]
    if mode == "quick" and full_labels:
        phases.append(("full", list(full_labels)))
    for m, ls in phases:
        for label in ls:
            names += [f"{m}.{label}.out.tgz", f"{m}.{label}.log", f"{m}.{label}.status"]
    names += [f"undertrained.{label}.json" for label in labels]
    return names


def printable(cmd: Sequence[str]) -> str:
    """The command as text: bash quoting, plus a PowerShell form on Windows."""
    text = " ".join(shlex.quote(c) for c in cmd)
    if os.name == "nt":
        ps = "& " + " ".join("'" + c.replace("'", "''") + "'" for c in cmd)
        return f"{text}\n# PowerShell:\n{ps}"
    return text


def bucket_region(bucket: str, runner: Callable[..., Any] = subprocess.run) -> str:
    """The bucket's location, read once under the operator's own credentials (it is the signature's region)."""
    proc = runner([GCLOUD, "storage", "buckets", "describe", f"gs://{bucket}", "--format=value(location)"],
                  capture_output=True, text=True, check=False)
    if proc.returncode != 0 or not proc.stdout.strip():
        raise SystemExit(f"could not read the location of gs://{bucket}:\n{proc.stderr.strip()[-800:]}")
    region = proc.stdout.strip().lower()
    if not GCE_RES["region"].fullmatch(region):
        raise SystemExit(f"gs://{bucket} reports the location {region!r}, which is not a plain region name")
    return region


def sign_urls(gs_urls: Sequence[str], verb: str, duration_s: int, signer: str, region: str,
              headers: dict[str, str] | None = None, runner: Callable[..., Any] = subprocess.run) -> dict[str, str]:
    """{gs url: signed url} through one ``gcloud storage sign-url`` call (the signing is done by IAM for ``signer``)."""
    if not 0 < duration_s <= MAX_SIGN_HOURS * 3600:
        raise SystemExit(f"impersonated signed URLs live at most {MAX_SIGN_HOURS} h, got {duration_s}s")
    cmd = [GCLOUD, "storage", "sign-url", *gs_urls, f"--duration={duration_s}s", f"--http-verb={verb}", f"--region={region}",
           f"--impersonate-service-account={signer}", "--format=json"]
    if headers:
        # plain KEY=VALUE,... only: gcloud.cmd passes %* through cmd.exe unquoted, which eats '^' (so gcloud's '^:^'
        # delimiter escape cannot be used) and would act on & | < > %
        for k, v in headers.items():
            if not CMD_SAFE_RE.fullmatch(k) or not CMD_SAFE_RE.fullmatch(v):
                raise SystemExit(f"signed header {k}={v} is not cmd.exe-safe")
        cmd.append("--headers=" + ",".join(f"{k}={v}" for k, v in headers.items()))
    proc = runner(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise SystemExit(f"gcloud storage sign-url failed ({proc.returncode}):\n{proc.stderr.strip()[-1500:]}")
    rows = json.loads(proc.stdout)
    out = {r["resource"]: r["signed_url"] for r in rows}
    missing = [u for u in gs_urls if u not in out]
    if missing:
        raise SystemExit(f"sign-url returned no URL for {missing[:3]}")
    return out


def single_commit_bundle(out: Path, ref: str, repo: Path | None = None) -> str:
    """A git bundle with ONE parentless commit whose tree is exactly ``ref``'s tree object: the same blobs and the same modes,
    because nothing is checked out and re-added (an extract-and-``git add`` on Windows drops executable bits and may convert
    line endings). No history leaves the machine; the commit message names the source commit. The commit is made in a
    temporary bare repository that borrows the source objects through ``objects/info/alternates``, so the source repository
    gets no new object or ref. Returns the source commit id."""
    repo = Path(repo or REPO_ROOT)
    env = dict(os.environ, GIT_AUTHOR_NAME="qb", GIT_AUTHOR_EMAIL="qb@invalid", GIT_COMMITTER_NAME="qb",
               GIT_COMMITTER_EMAIL="qb@invalid", GIT_AUTHOR_DATE="2000-01-01T00:00:00Z", GIT_COMMITTER_DATE="2000-01-01T00:00:00Z")

    def git(cwd: Path, *args: str) -> str:
        proc = subprocess.run(["git", "-C", str(cwd), *args], capture_output=True, text=True, check=False, env=env)
        if proc.returncode != 0:
            raise SystemExit(f"git {' '.join(args[:2])} failed ({proc.returncode}):\n{proc.stderr.strip()[-800:]}")
        return proc.stdout.strip()

    src = git(repo, "rev-parse", f"{ref}^{{commit}}")
    tree = git(repo, "rev-parse", f"{src}^{{tree}}")
    objects = Path(git(repo, "rev-parse", "--git-path", "objects"))
    if not objects.is_absolute():
        objects = repo / objects
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td) / "one.git"
        git(Path(td), "init", "-q", "--bare", str(tmp))
        (tmp / "objects" / "info").mkdir(parents=True, exist_ok=True)
        # newline="\n": git reads a CR as part of the path
        (tmp / "objects" / "info" / "alternates").write_text(objects.resolve().as_posix() + "\n", encoding="utf-8", newline="\n")
        commit = git(tmp, "commit-tree", tree, "-m", f"qb source {src}")
        git(tmp, "update-ref", "HEAD", commit)
        if git(tmp, "rev-parse", f"{commit}^{{tree}}") != tree or git(tmp, "rev-list", "--count", commit) != "1":
            raise SystemExit("the bundle commit is not a single commit of the source tree")
        git(tmp, "bundle", "create", str(out), "HEAD")
    return src


def safe_extract(tgz: Path, dest: Path, max_members: int = MAX_EXTRACT_MEMBERS, max_bytes: int = MAX_EXTRACT_BYTES) -> Path:
    """Unpack one output archive into a NEW, empty directory. The archive was written by code that ran model output, and the
    tarfile 'data' filter alone has had bypasses (CVE-2025-4517, -4330, -4138 in Python <= 3.12.10), so every member is
    checked first, independently of the Python version: regular files and directories only (no symlinks, hard links,
    devices or FIFOs), a relative POSIX path without '..', '.', empty or drive components, Windows device names (NUL, CON,
    COM1, ... with or without an extension) or components ending in a dot or a space, at most ``max_members``
    members and ``max_bytes`` in total. Only then is the vetted list extracted, with the 'data' filter on top."""
    dest = Path(dest)
    if dest.exists() and any(dest.iterdir()):
        raise SystemExit(f"{dest} is not empty; refusing to unpack into it")
    with tarfile.open(tgz, "r:gz") as tf:
        members, total = [], 0
        for m in tf:  # streamed: the member count is capped before the whole index is held
            if len(members) >= max_members:
                raise SystemExit(f"{tgz.name}: more than {max_members} members")
            name = m.name.rstrip("/") if m.isdir() else m.name
            parts = name.split("/")
            bad_path = (not name or name.startswith("/") or "\\" in name or ":" in name
                        or any(x in ("", ".", "..") or windows_unsafe(x) for x in parts))
            if not (m.isreg() or m.isdir()) or bad_path:
                raise SystemExit(f"{tgz.name}: refusing member {m.name!r} (type {m.type!r})")
            total += max(m.size, 0)
            if total > max_bytes:
                raise SystemExit(f"{tgz.name}: more than {max_bytes} bytes")
            members.append(m)
        dest.mkdir(parents=True, exist_ok=True)
        tf.extractall(dest, members=members, filter="data")
    return dest


def cmd_bundle(args: argparse.Namespace) -> int:
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    labels = [check_name("checkpoint label", Path(c).resolve().parent.name) for c in args.checkpoints]
    status = subprocess.run(["git", "-C", str(REPO_ROOT), "status", "--porcelain", "--untracked-files=no"],
                            capture_output=True, text=True, check=True).stdout.strip()
    if status and not args.allow_dirty:
        raise SystemExit("the working tree has uncommitted changes; the VM runs a bundle of a commit's tree. Commit first "
                         "(or --allow-dirty to bundle the last commit anyway)")
    src = single_commit_bundle(out / "repo.bundle", args.ref)
    env = dict(os.environ, EVALSETS=str(args.evalsets), ANCHOR=str(args.anchor), SCRATCH=str(args.scratch), WORK=str(args.work))
    for key, val in (("TRAINING_MANIFEST", args.training_manifest), ("TOKEN_HISTOGRAM", args.token_histogram)):
        if val:
            env[key] = str(val)
    subprocess.run([find_bash(), str(VM_SCRIPT), "pack-parts", str(out), *[str(c) for c in args.checkpoints]], env=env, check=True)
    sums = {n: sha256_file(out / n) for n in part_names(labels)}
    (out / "bundle.sha256.json").write_text(json.dumps(sums, indent=2) + "\n", encoding="utf-8")
    print(f"source commit {src} (the VM's receipts show the single bundle commit; its message names this id)")
    for n in part_names(labels):
        print(f"{(out / n).stat().st_size / 1e6:10.1f} MB  {n}  {sums[n][:16]}")
    return 0


def prefix_has_objects(prefix: str, runner: Callable[..., Any] = subprocess.run) -> bool:
    """Whether ``prefix`` (a gs:// "directory") holds anything, read under the operator's credentials. Fails closed: only
    gcloud's own "matched no objects" counts as empty; any other error (auth, a mistyped bucket) stops the command."""
    proc = runner([GCLOUD, "storage", "ls", prefix], capture_output=True, text=True, check=False)
    if proc.returncode == 0:
        return bool(proc.stdout.strip())
    if "matched no objects" in (proc.stderr or ""):
        return False
    raise SystemExit(f"could not list {prefix} ({proc.returncode}); refusing to continue:\n{(proc.stderr or '').strip()[-800:]}")


def cmd_upload(args: argparse.Namespace) -> int:
    base = run_base(args.bucket, args.run)
    if prefix_has_objects(f"{base}/"):
        raise SystemExit(f"{base}/ already holds objects; every run gets a new, empty prefix (pick a new --run)")
    # exactly the parts bundle.sha256.json names, plus that file: nothing else in the directory (e.g. a launch-* metadata
    # directory with live signed URLs, or a stray file) is ever uploaded
    sums = json.loads((args.bundle_dir / "bundle.sha256.json").read_text(encoding="utf-8"))
    labels = sorted(n.removeprefix("ckpt-").removesuffix(".tar") for n in sums if n.startswith("ckpt-") and n.endswith(".tar"))
    names = part_names([check_name("checkpoint label", x) for x in labels])
    if sorted(sums) != sorted(names):
        raise SystemExit(f"bundle.sha256.json names {sorted(sums)}, expected {sorted(names)}")
    files = [str(check_cmd_path(args.bundle_dir / n)) for n in [*names, "bundle.sha256.json"]]
    missing = [f for f in files if not Path(f).is_file()]
    if missing:
        raise SystemExit(f"missing bundle files: {missing}")
    cmd = [GCLOUD, "storage", "cp", "--no-clobber", *files, f"{base}/bundle/"]
    print(printable(cmd))
    if args.execute:
        return subprocess.run(cmd, check=False).returncode
    return 0


def cmd_fetch(args: argparse.Namespace) -> int:
    for kind in ("instance", "zone", "project"):
        check_gce(kind, getattr(args, kind))
    raw = check_cmd_path(args.dest / "raw")
    cmd = [GCLOUD, "storage", "cp", "--recursive", f"{run_base(args.bucket, args.run)}/out/*", str(raw)]
    print(printable(cmd))
    print(f"# afterwards every *.out.tgz is unpacked with tarfile filter 'data' into {args.dest / 'extracted'}/<name>/ "
          "(never untar them by hand: they come from a VM that ran model-generated code)")
    delete = [GCLOUD, "compute", "instances", "delete", args.instance or "<instance>", "--zone", args.zone or "<zone>",
              "--project", args.project or "<project>"]
    print("# the VM is NOT deleted when it powers itself off (it is only stopped, and its disk is billed until deleted):\n#   "
          + " ".join(shlex.quote(c) for c in delete))
    if not args.execute:
        return 0
    if raw.exists() and any(raw.iterdir()):
        raise SystemExit(f"{raw} is not empty; fetch into a new --dest")
    raw.mkdir(parents=True, exist_ok=True)
    rc = subprocess.run(cmd, check=False).returncode
    if rc != 0:
        return rc
    markers = {m for m in ("DONE", "FAILED") if (raw / m).exists()}
    if markers == {"DONE", "FAILED"}:
        raise SystemExit(f"{raw} holds both DONE and FAILED: the run's outputs are not trustworthy; nothing was unpacked")
    print(f"# run marker: {', '.join(sorted(markers)) or 'none (the run has not finished)'}")
    for tgz in sorted(raw.rglob("*.out.tgz")):
        print("unpacked", safe_extract(tgz, args.dest / "extracted" / tgz.name.removesuffix(".out.tgz")))
    return 0


def out_prefix_has_objects(base: str, runner: Callable[..., Any] = subprocess.run) -> bool:
    return prefix_has_objects(f"{base}/out/", runner)


def instance_create_command(args: argparse.Namespace, files: dict[str, Path]) -> list[str]:
    """The ``gcloud compute instances create`` argument vector (built here so a test can pass it through a .cmd shim)."""
    for p in [STARTUP, *files.values()]:
        check_cmd_path(p)
    return [GCLOUD, "compute", "instances", "create", args.instance, f"--project={args.project}", f"--zone={args.zone}",
            f"--machine-type={args.machine_type}", "--image-family=ubuntu-2404-lts-amd64", "--image-project=ubuntu-os-cloud",
            f"--boot-disk-size={args.disk_gb}GB", "--boot-disk-type=pd-balanced", "--no-service-account", "--no-scopes",
            "--shielded-secure-boot", "--shielded-vtpm", "--shielded-integrity-monitoring",
            # the in-VM watchdog fires at max_hours; the platform limit one hour later is only the backstop. A crashed guest
            # is not restarted (the startup script also refuses a second boot)
            f"--max-run-duration={args.max_hours + 1}h", "--instance-termination-action=DELETE", "--no-restart-on-failure",
            "--metadata=block-project-ssh-keys=TRUE,enable-oslogin=FALSE",
            "--metadata-from-file=" + ",".join([f"startup-script={STARTUP}", *[f"{k}={v}" for k, v in files.items()]])]


def cmd_launch(args: argparse.Namespace) -> int:
    for kind in ("instance", "zone", "project", "machine_type", "bucket", "signer"):
        check_gce(kind, getattr(args, kind))
    labels = [check_name("checkpoint label", x) for x in args.checkpoints]
    full_labels = [check_name("checkpoint label", x) for x in (args.full_checkpoints or [])]
    base = run_base(args.bucket, args.run)
    if not 1 <= args.max_hours <= MAX_RUN_HOURS:
        raise SystemExit(f"--max-hours must be 1..{MAX_RUN_HOURS}")
    if not 0 < args.url_hours <= MAX_SIGN_HOURS:
        raise SystemExit(f"--url-hours must be 1..{MAX_SIGN_HOURS}")
    if args.label_mb < 32 or len(labels) * args.label_mb + 2048 > args.disk_gb * 1024 // 2:
        raise SystemExit(f"--label-mb {args.label_mb} x {len(labels)} labels (+2 GB) must fit in half of --disk-gb {args.disk_gb}")
    sums = json.loads((args.bundle_dir / "bundle.sha256.json").read_text(encoding="utf-8"))
    for n in part_names(labels):
        if n not in sums:
            raise SystemExit(f"{n} is not in bundle.sha256.json: build the bundle with this checkpoint first")
    if args.mode == "full" and full_labels:
        raise SystemExit("--full-checkpoints only applies after a quick phase (--mode quick)")
    if out_prefix_has_objects(base):
        raise SystemExit(f"{base}/out/ already holds objects; use a new --run (outputs are write-once)")
    region = bucket_region(args.bucket)
    duration = int(args.url_hours * 3600)
    get = sign_urls([f"{base}/bundle/{n}" for n in part_names(labels)], "GET", duration, args.signer, region)
    names = output_names(labels, full_labels, args.mode, args.max_hours)
    # the size cap is enforced on the VM before every upload (GCS ignores x-goog-content-length-range on a POST)
    put = sign_urls([f"{base}/out/{n}" for n in names], "POST", duration, args.signer, region, headers=dict(SIGNED_HEADERS))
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
        "qb-poweroff": "1", "qb-max-hours": str(args.max_hours), "qb-max-object-bytes": str(args.max_object_mb * 1024 * 1024),
        "qb-label-mb": str(args.label_mb),
    }
    files = {}
    for key, value in ((k, v) for k, v in values.items() if v != ""):
        p = meta_dir / f"{key}.txt"
        p.write_text(value, encoding="utf-8", newline="")
        files[key] = p
    cmd = instance_create_command(args, files)
    print(f"# signed URLs valid {args.url_hours} h (the VM opens its upload sessions at boot); metadata files: {meta_dir}")
    print(printable(cmd))
    remove = [GCLOUD, "compute", "instances", "remove-metadata", args.instance, "--keys=qb-get-urls,qb-put-urls",
              f"--zone={args.zone}", f"--project={args.project}"]
    print(f"# as soon as {base}/out/progress.00.txt exists (the VM writes it right after opening its upload sessions,\n"
          "# a few minutes after boot), remove the signed URLs from the instance metadata; the VM no longer needs them, and\n"
          f"# until then they stay valid for {args.url_hours} h:\n"
          f"#   gcloud storage ls {base}/out/progress.00.txt\n#   " + " ".join(shlex.quote(c) for c in remove))
    print("# after the run: delete the VM yourself (a guest shutdown only stops it), then disable the signer service account:\n"
          f"#   gcloud compute instances delete {args.instance} --zone {args.zone} --project {args.project}\n"
          f"#   gcloud iam service-accounts disable {args.signer}")
    if not args.execute:
        print(f"# WARNING: {meta_dir} holds LIVE signed URLs (readable by anything that can read that directory) until they\n"
              f"#   expire in {args.url_hours} h: keep it private and delete it as soon as the instance is created")
        return 0
    try:
        return subprocess.run(cmd, check=False).returncode
    finally:
        shutil.rmtree(meta_dir, ignore_errors=True)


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
            for opt in ("--instance", "--zone", "--project"):
                p.add_argument(opt, help="only used to print the instance delete command")
        if name == "launch":
            p.add_argument("--bundle-dir", type=Path, required=True)
            p.add_argument("--project", required=True)
            p.add_argument("--zone", default="us-central1-a")
            p.add_argument("--instance", required=True)
            p.add_argument("--machine-type", default="n2-standard-16")
            p.add_argument("--disk-gb", type=int, default=60)
            p.add_argument("--signer", required=True, help="service account that signs (you need TokenCreator on it)")
            p.add_argument("--url-hours", type=float, default=2.0, help=f"signed URL lifetime, 1..{MAX_SIGN_HOURS} (the VM "
                           "uses them only at boot)")
            p.add_argument("--mode", choices=MODES, default="quick")
            p.add_argument("--checkpoints", nargs="+", required=True, help="labels (the export directory names)")
            p.add_argument("--full-checkpoints", nargs="*", default=[], help="labels to run --full after the quick phase")
            p.add_argument("--parallel", type=int, default=0)
            p.add_argument("--threads", type=int, default=0, help="total torch threads (default: nproc of the VM)")
            p.add_argument("--extra-args", default="")
            p.add_argument("--fim-rate", type=float, default=0.0)
            p.add_argument("--max-hours", type=int, default=40, help="in-VM watchdog; the platform limit is this plus 1 h")
            p.add_argument("--max-object-mb", type=int, default=512, help="size cap of every uploaded object, enforced on the VM")
            p.add_argument("--label-mb", type=int, default=4096,
                           help="size of each checkpoint's own file system on the VM (its output, homes and temp directories)")
    return ap


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return {"bundle": cmd_bundle, "upload": cmd_upload, "fetch": cmd_fetch, "launch": cmd_launch}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
