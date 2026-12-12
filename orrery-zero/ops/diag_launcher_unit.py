#!/usr/bin/env python3
"""CI diagnostic (run as root).  Bisects which property of the launcher's sample unit makes `dotnet restore` fail (the
NuGet-Migrations named-mutex IOException), from the bottom up: bare units first, then one property group added at a time to
the working bare unit, then the launcher's full unit with a pre-initialised dotnet home, and finally strace over everything.
Not used in production."""
import importlib.util, os, pwd, re, secrets, shutil, subprocess, sys, types

LAUNCHER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "gcp", "orrery_sample_launcher.py")
spec = importlib.util.spec_from_file_location("launcher", LAUNCHER); L = importlib.util.module_from_spec(spec); spec.loader.exec_module(L)
user, dotnet, root = sys.argv[1], sys.argv[2], sys.argv[3]
pw = pwd.getpwnam(user)
CSPROJ = '<Project Sdk="Microsoft.NET.Sdk"><PropertyGroup><OutputType>Exe</OutputType><TargetFramework>net8.0</TargetFramework></PropertyGroup></Project>'
MUTEX_CS = 'class P { static void Main() { var m = new System.Threading.Mutex(false, "orrery-probe-mutex"); m.WaitOne(); m.ReleaseMutex(); System.Console.WriteLine("MUTEX_OK"); } }\n'
SDK = subprocess.run([dotnet, "--version"], capture_output=True, text=True).stdout.strip() or "8.0.428"
ENVBASE = {"DOTNET_SKIP_FIRST_TIME_EXPERIENCE": "1", "DOTNET_NOLOGO": "1", "DOTNET_CLI_TELEMETRY_OPTOUT": "1",
           "DOTNET_GENERATE_ASPNET_CERTIFICATE": "false", "DOTNET_GCHeapHardLimit": "0x40000000", "DOTNET_gcConcurrent": "0"}
GROUPS = {
    "user": ("User", "Group"),
    "rlimits+xfsz-wrapper": ("LimitFSIZE", "LimitCPU", "LimitAS", "LimitDATA", "LimitCORE"),
    "memory/tasks/cpu/oom/runtime": ("MemoryMax", "MemorySwapMax", "TasksMax", "CPUQuota", "OOMPolicy", "RuntimeMaxSec", "KillMode", "TimeoutStopSec"),
    "nnp+caps+restrict": ("NoNewPrivileges", "CapabilityBoundingSet", "AmbientCapabilities", "RestrictSUIDSGID", "LockPersonality",
                          "RestrictRealtime", "RestrictNamespaces", "RemoveIPC"),
    "seccomp": ("SystemCallFilter", "SystemCallArchitectures", "SystemCallErrorNumber"),
    "namespaces": ("PrivateNetwork", "PrivateDevices", "PrivateIPC", "TemporaryFileSystem", "ProtectProc", "ProtectControlGroups",
                   "ProtectKernelTunables", "ProtectKernelModules", "ProtectKernelLogs", "ProtectClock", "ProtectHostname",
                   "RestrictAddressFamilies"),
    "paths": ("ProtectSystem", "ProtectHome", "BindPaths", "ReadWritePaths", "UMask"),
}


def mk(prefix="d"):
    launch = os.path.join(root, prefix + secrets.token_hex(5)); os.makedirs(launch, mode=0o711)
    work, tmp = os.path.join(launch, "work"), os.path.join(launch, "tmp")
    for d in (work, tmp):
        os.mkdir(d, 0o700); os.chown(d, pw.pw_uid, pw.pw_gid)
    return launch, work, tmp


def all_props(work, tmp):
    args = types.SimpleNamespace(sample_user=user, cpu_quota="100%", inaccessible=[])
    return L.fixed_properties(args, work, 120)


def old_style(props, work, tmp):
    """The previous launcher unit: /tmp is a bind of the launch's own tmp dir (mode 0700) instead of a private 1777 tmpfs."""
    out = [p for p in props if not p.startswith(("--property=TemporaryFileSystem=", "--property=ReadWritePaths="))]
    return out + ["--property=TemporaryFileSystem=/run /dev/shm:rw,nosuid,nodev,mode=1777,size=2G",
                  f"--property=BindPaths={tmp}:/tmp", f"--property=ReadWritePaths={work} {tmp}"]


def pick(props, keys):
    return [p for p in props if any(p.startswith(f"--property={k}=") for k in keys)]


def unit(work, tmp, props, argv, as_user=True, wrapper=False, env=None, strace=None, home=None):
    h = home or tmp
    e = {**ENVBASE, "HOME": h, "DOTNET_CLI_HOME": h, **(env or {})}
    cmd = (["/usr/bin/env", "--ignore-signal=XFSZ"] if wrapper else [])
    if strace:
        cmd += ["strace", "-f", "-s", "200", "-tt", "-o", strace, "-e", "trace=all"]
    cmd += argv
    pre = [f"--property=WorkingDirectory={work}", f"--property=ReadWritePaths={work} {tmp}"] if not any("WorkingDirectory" in p for p in props) else []
    ident = [f"--property=User={user}", f"--property=Group={user}"] if as_user and not pick(props, ("User",)) else []
    full = ["systemd-run", "--quiet", "--wait", "--pipe", "--collect", f"--unit=orrery-diag-{secrets.token_hex(4)}",
            *props, *ident, *pre, *[f"--setenv={k}={v}" for k, v in e.items()], "--", *cmd]
    return subprocess.run(full, capture_output=True, text=True, timeout=300)


def first_line(r):
    out = r.stdout + r.stderr
    return next((ln for ln in out.splitlines() if re.search(r"Exception|error|Restored|rror:|MUTEX_OK", ln)), out.strip()[-120:])[:170]


def restore(name, props=(), as_user=True, wrapper=False, strace=None, prep=None, runner_owned=False):
    launch, work, tmp = mk()
    open(os.path.join(work, "app.csproj"), "w").write(CSPROJ)
    if as_user and not runner_owned:
        os.chown(os.path.join(work, "app.csproj"), pw.pw_uid, pw.pw_gid)
    if prep:
        prep(tmp)
    r = unit(work, tmp, list(props), [dotnet, "restore", "app.csproj", "-nologo"], as_user, wrapper, strace=strace)
    print(f"DIAG {name}: exit={r.returncode} | {first_line(r)}", flush=True)
    return launch, work, tmp, r


def clean(launch):
    shutil.rmtree(launch, ignore_errors=True)


def precreate(tmp):
    for d in (os.path.join(tmp, ".local", "share", "NuGet", "Migrations"), os.path.join(tmp, ".dotnet")):
        os.makedirs(d, exist_ok=True)
    open(os.path.join(tmp, ".local", "share", "NuGet", "Migrations", "1"), "w").close()
    for f in (f"{SDK}.dotnetFirstUseSentinel", f"{SDK}.toolpath.sentinel", f"{SDK}.aspNetCertificateSentinel"):
        open(os.path.join(tmp, ".dotnet", f), "w").close()
    for base, dirs, files in os.walk(tmp):
        for n in dirs + files + [""]:
            os.chown(os.path.join(base, n), pw.pw_uid, pw.pw_gid)
    os.chown(tmp, pw.pw_uid, pw.pw_gid)


# 1. bare units
for name, kw in (("(a) bare, User=sample", dict(as_user=True)), ("(b) bare, root", dict(as_user=False)),):
    launch, *_ = restore(name, **kw); clean(launch)
# (c) the runner user, no User= : run this script's own sudo caller (SUDO_UID) via a unit with User=<that uid>
if os.environ.get("SUDO_USER"):
    launch, work, tmp = mk()
    open(os.path.join(work, "app.csproj"), "w").write(CSPROJ)
    for d in (launch, work, tmp):
        os.chown(d, int(os.environ["SUDO_UID"]), int(os.environ["SUDO_GID"]))
    os.chown(os.path.join(work, "app.csproj"), int(os.environ["SUDO_UID"]), int(os.environ["SUDO_GID"]))
    r = subprocess.run(["systemd-run", "--quiet", "--wait", "--pipe", "--collect", f"--property=User={os.environ['SUDO_USER']}",
                        f"--property=WorkingDirectory={work}", f"--setenv=HOME={tmp}", f"--setenv=DOTNET_CLI_HOME={tmp}",
                        *[f"--setenv={k}={v}" for k, v in ENVBASE.items()], "--", dotnet, "restore", "app.csproj", "-nologo"],
                       capture_output=True, text=True)
    print(f"DIAG (c) bare, runner user: exit={r.returncode} | {first_line(r)}", flush=True)
    clean(launch)

# 2. add-one groups on top of (a)
for gname, keys in GROUPS.items():
    launch, work, tmp = mk()
    props = pick(all_props(work, tmp), keys)
    if gname == "paths":  # ReadWritePaths etc. refer to this launch's own dirs
        pass
    shutil.rmtree(launch)
    launch, work, tmp = mk()
    props = pick(all_props(work, tmp), keys)
    open(os.path.join(work, "app.csproj"), "w").write(CSPROJ); os.chown(os.path.join(work, "app.csproj"), pw.pw_uid, pw.pw_gid)
    r = unit(work, tmp, props, [dotnet, "restore", "app.csproj", "-nologo"], wrapper=(gname.startswith("rlimits")))
    print(f"DIAG +{gname}: exit={r.returncode} | {first_line(r)}", flush=True)
    clean(launch)

# 3. /tmp variants.  Each prints the temp root's ownership/mode as the unit sees it, then restore + build + a named-Mutex program.
STAT = ["/bin/sh", "-c", "echo TMPDIR=$TMPDIR; stat -c '%a %U %n' /tmp /tmp/.dotnet /tmp/.dotnet/shm /tmp/.dotnet/lockfiles 2>&1"]


def variant(label, build_props, tmp_mode=None, home_in_tmp=True, prep=None):
    launch, work, tmp = mk()
    props = build_props(work, tmp)
    if tmp_mode is not None:
        os.chmod(tmp, tmp_mode)
    if prep:
        prep(tmp)
    home = "/tmp" if home_in_tmp else tmp
    open(os.path.join(work, "app.csproj"), "w").write(CSPROJ); os.chown(os.path.join(work, "app.csproj"), pw.pw_uid, pw.pw_gid)
    r = unit(work, tmp, props, STAT, wrapper=True, home=home)
    print(f"DIAG {label}: stat before: " + " ; ".join((r.stdout + r.stderr).strip().splitlines()), flush=True)
    r = unit(work, tmp, props, [dotnet, "restore", "app.csproj", "-nologo"], wrapper=True, home=home)
    print(f"DIAG {label}: restore exit={r.returncode} | {first_line(r)}", flush=True)
    if r.returncode == 0:
        open(os.path.join(work, "Program.cs"), "w").write(MUTEX_CS); os.chown(os.path.join(work, "Program.cs"), pw.pw_uid, pw.pw_gid)
        for step, argv in (("build", [dotnet, "build", "app.csproj", "--no-restore", "-nologo", "-v", "q", "-nodeReuse:false",
                                      "-p:UseSharedCompilation=false", "-o", os.path.join(work, "out")]),
                           ("run named Mutex", [dotnet, os.path.join(work, "out", "app.dll")])):
            r = unit(work, tmp, props, argv, wrapper=True, home=home)
            print(f"DIAG {label}:   {step}: exit={r.returncode} | {first_line(r)}", flush=True)
            if r.returncode:
                break
    clean(launch)


variant("launcher unit, old (bind /tmp, mode 0700)", lambda w, t: old_style(all_props(w, t), w, t), home_in_tmp=False)
variant("(i) launcher unit, bind /tmp mode 1777", lambda w, t: old_style(all_props(w, t), w, t), tmp_mode=0o1777, home_in_tmp=False)
variant("(ii) launcher unit, TemporaryFileSystem /tmp 1777 (the shipped unit)", all_props)
variant("(iii) bare sample unit, PrivateTmp=yes", lambda w, t: ["--property=PrivateTmp=yes"], home_in_tmp=True)

# 4. strace (no seccomp, so ptrace works) of the full launcher unit: everything before the first .pdb lookup
launch, work, tmp = mk()
props = [p for p in all_props(work, tmp) if not p.startswith("--property=SystemCallFilter=")]
open(os.path.join(work, "app.csproj"), "w").write(CSPROJ); os.chown(os.path.join(work, "app.csproj"), pw.pw_uid, pw.pw_gid)
st = os.path.join(tmp, "st.txt")
r = unit(work, tmp, props, [dotnet, "restore", "app.csproj", "-nologo"], wrapper=True, strace=st)
print(f"DIAG strace run: exit={r.returncode} | {first_line(r)}")
try:
    lines = open(st, errors="replace").read().splitlines()
except OSError as exc:
    lines = []; print("DIAG   no strace output:", exc)
print(f"DIAG   strace lines={len(lines)}")
idx = next((i for i, ln in enumerate(lines) if "NuGet/Migrations" in ln), None)
if idx is None:
    idx = next((i for i, ln in enumerate(lines) if ".pdb" in ln), len(lines))
for ln in lines[max(0, idx - 60):idx + 25]:
    print("DIAG   |", ln[:250])
for ln in [x for x in lines if re.search(r"shm|lockfiles|NuGet-Migrations|futex.*EPERM|= -1 E(PERM|ACCES|NXIO|NOSYS)", x)][-40:]:
    print("DIAG   ~", ln[:250])
clean(launch)
