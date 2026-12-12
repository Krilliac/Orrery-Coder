#!/usr/bin/env python3
"""CI diagnostic (run as root): `dotnet restore` in a unit built from the launcher's OWN property list, then the same unit
with one property removed at a time, and once under strace without seccomp.  Prints, per variant, the exit status and the
first exception line, so a failure of the real units can be attributed to one property.  Not used in production."""
import importlib.util, os, pwd, re, shutil, subprocess, sys, types, secrets

LAUNCHER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "gcp", "orrery_sample_launcher.py")
spec = importlib.util.spec_from_file_location("launcher", LAUNCHER); L = importlib.util.module_from_spec(spec); spec.loader.exec_module(L)
user, dotnet, root = sys.argv[1], sys.argv[2], sys.argv[3]
pw = pwd.getpwnam(user)
CSPROJ = '<Project Sdk="Microsoft.NET.Sdk"><PropertyGroup><OutputType>Exe</OutputType><TargetFramework>net8.0</TargetFramework></PropertyGroup></Project>'


def run(name, drop=(), strace=False, extra_env=None):
    launch = os.path.join(root, secrets.token_hex(6)); os.makedirs(launch, mode=0o711)
    work, tmp = os.path.join(launch, "work"), os.path.join(launch, "tmp")
    for d in (work, tmp):
        os.mkdir(d, 0o700); os.chown(d, pw.pw_uid, pw.pw_gid)
    open(os.path.join(work, "app.csproj"), "w").write(CSPROJ); os.chown(os.path.join(work, "app.csproj"), pw.pw_uid, pw.pw_gid)
    args = types.SimpleNamespace(sample_user=user, cpu_quota="100%", inaccessible=[])
    props = [p for p in L.fixed_properties(args, work, tmp, 120) if not any(p.startswith(f"--property={k}=") for k in drop)]
    env = {"HOME": tmp, "DOTNET_CLI_HOME": tmp, "DOTNET_SKIP_FIRST_TIME_EXPERIENCE": "1", "DOTNET_NOLOGO": "1",
           "DOTNET_CLI_TELEMETRY_OPTOUT": "1", "DOTNET_GCHeapHardLimit": "0x40000000", "DOTNET_gcConcurrent": "0", **(extra_env or {})}
    cmd = ["/usr/bin/env", "--ignore-signal=XFSZ"]
    if strace:
        cmd += ["strace", "-f", "-o", os.path.join(tmp, "st.txt"), "-e", "trace=%file,%ipc,mmap,ftruncate,fallocate,flock,fcntl"]
    cmd += [dotnet, "restore", "app.csproj", "-nologo"]
    full = ["systemd-run", "--quiet", "--wait", "--pipe", "--collect", f"--unit=orrery-diag-{secrets.token_hex(4)}", *props,
            *[f"--setenv={k}={v}" for k, v in env.items()], "--", *cmd]
    r = subprocess.run(full, capture_output=True, text=True, timeout=300)
    out = (r.stdout + r.stderr)
    first = next((ln for ln in out.splitlines() if re.search(r"Exception|error|Restored|rror:", ln)), out.strip()[-120:])
    print(f"DIAG {name}: exit={r.returncode} | {first[:200]}", flush=True)
    if strace:
        try:
            st = open(os.path.join(tmp, "st.txt"), errors="replace").read().splitlines()
        except OSError as exc:
            print("DIAG   no strace output:", exc); st = []
        bad = [ln for ln in st if "= -1" in ln]
        mutex = [i for i, ln in enumerate(st) if "NuGet-Migrations" in ln or "/.dotnet/" in ln or "lockfiles" in ln]
        print(f"DIAG   strace lines={len(st)} failing={len(bad)}")
        for ln in bad[-25:]:
            print("DIAG   FAIL", ln[:230])
        for i in mutex[-12:]:
            print("DIAG   MUTEX", st[i][:230])
    shutil.rmtree(launch, ignore_errors=True)


run("launcher-equivalent")
for k in ("SystemCallFilter", "ProtectProc", "PrivateDevices", "PrivateIPC", "TemporaryFileSystem", "ProtectSystem", "UMask",
          "RestrictAddressFamilies", "LimitDATA", "LimitAS", "PrivateNetwork"):
    run(f"without {k}", drop=(k,))
run("without SystemCallFilter, under strace", drop=("SystemCallFilter",), strace=True)
run("with TMPDIR=/tmp explicit", extra_env={"TMPDIR": "/tmp"})
