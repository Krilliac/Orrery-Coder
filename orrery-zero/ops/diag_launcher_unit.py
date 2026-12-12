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


def unit(work, tmp, props, argv, as_user=True, wrapper=False, env=None, strace=None, home=None, uname=None):
    h = home or tmp
    e = {**ENVBASE, "HOME": h, "DOTNET_CLI_HOME": h, **(env or {})}
    cmd = (["/usr/bin/env", "--ignore-signal=XFSZ"] if wrapper else [])
    if strace:
        cmd += ["strace", "-f", "-s", "200", "-tt", "-o", strace, "-e", "trace=all"]
    cmd += argv
    pre = [f"--property=WorkingDirectory={work}", f"--property=ReadWritePaths={work} {tmp}"] if not any("WorkingDirectory" in p for p in props) else []
    ident = [f"--property=User={uname or user}", f"--property=Group={uname or user}"] if as_user and not pick(props, ("User",)) else []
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

# 3. the shipped unit (tmpfs /tmp), for the record
STAT = ["/bin/sh", "-c", "echo TMPDIR=$TMPDIR; stat -c '%a %U %n' /tmp /tmp/.dotnet /tmp/.dotnet/shm /tmp/.dotnet/lockfiles 2>&1"]
launch, work, tmp = mk()
props = all_props(work, tmp)
open(os.path.join(work, "app.csproj"), "w").write(CSPROJ); os.chown(os.path.join(work, "app.csproj"), pw.pw_uid, pw.pw_gid)
r = unit(work, tmp, props, STAT, wrapper=True, home="/tmp")
print("DIAG shipped unit stat: " + " ; ".join((r.stdout + r.stderr).strip().splitlines()), flush=True)
r = unit(work, tmp, props, [dotnet, "restore", "app.csproj", "-nologo"], wrapper=True, home="/tmp")
print(f"DIAG shipped unit: restore exit={r.returncode} | {first_line(r)}", flush=True)
clean(launch)


def sh(label, cmd, limit=60):
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    out = (r.stdout + r.stderr).strip().splitlines()
    print(f"DIAG [{label}] exit={r.returncode}", flush=True)
    for ln in out[:limit]:
        print("DIAG    ", ln[:220], flush=True)
    return r


def owned_dir(uid, gid, prefix="w"):
    launch, work, tmp = mk(prefix)
    for d in (launch, work, tmp):
        os.chown(d, uid, gid)
    return launch, work, tmp


# 4. what is special about the sample uid?  identity, and permissions on the SDK
runner = os.environ.get("SUDO_USER") or "runner"
sh("id sample", ["id", user]); sh("passwd sample", ["getent", "passwd", user]); sh("group sample", ["getent", "group", user])
sh("id runner", ["id", runner]); sh("passwd runner", ["getent", "passwd", runner])
sh("ls dotnet", ["ls", "-la", dotnet, os.path.dirname(dotnet)], 30)
sh("namei dotnet", ["namei", "-l", dotnet])
sh("ls runtime", ["sh", "-c", f"ls -la {os.path.dirname(dotnet)}/shared/Microsoft.NETCore.App/*/ | head -15"])
sh("not other-readable", ["sh", "-c", f"find {os.path.dirname(dotnet)} ! -perm -o+r | head -20"])
sh("not other-executable dirs", ["sh", "-c", f"find {os.path.dirname(dotnet)} -type d ! -perm -o+x | head -20"])
sh("not other-executable dotnet/host files", ["sh", "-c", f"find {os.path.dirname(dotnet)} -maxdepth 1 -type f ! -perm -o+x | head -10"])


def sudo_restore(label, uname, extra_env=None):
    pwu = pwd.getpwnam(uname)
    launch, work, tmp = owned_dir(pwu.pw_uid, pwu.pw_gid)
    open(os.path.join(work, "app.csproj"), "w").write(CSPROJ); os.chown(os.path.join(work, "app.csproj"), pwu.pw_uid, pwu.pw_gid)
    env = ["env", "-i", f"HOME={tmp}", f"DOTNET_CLI_HOME={tmp}", "PATH=/usr/bin:/bin", *[f"{k}={v}" for k, v in ENVBASE.items()]]
    r = subprocess.run(["runuser", "-u", uname, "--", *env, "sh", "-c", f"cd {work} && {dotnet} restore app.csproj -nologo"],
                       capture_output=True, text=True, timeout=300)
    print(f"DIAG {label}: exit={r.returncode} | {first_line(r)}", flush=True)
    clean(launch)


# 5. no systemd at all
sudo_restore("(5a) no systemd, runuser as sample user", user)
sudo_restore("(5b) no systemd, runuser as runner user", runner)

# 6. a second, normal user (home dir, login shell)
if subprocess.run(["id", "orrerynormal"], capture_output=True).returncode:
    sh("useradd normal", ["useradd", "-m", "-s", "/bin/bash", "orrerynormal"])
sudo_restore("(6a) no systemd, normal user", "orrerynormal")
pn = pwd.getpwnam("orrerynormal")
launch, work, tmp = owned_dir(pn.pw_uid, pn.pw_gid)
open(os.path.join(work, "app.csproj"), "w").write(CSPROJ); os.chown(os.path.join(work, "app.csproj"), pn.pw_uid, pn.pw_gid)
r = unit(work, tmp, [], [dotnet, "restore", "app.csproj", "-nologo"], uname="orrerynormal")
print(f"DIAG (6b) bare unit, normal user: exit={r.returncode} | {first_line(r)}", flush=True)
clean(launch)

# 7. a named mutex alone: build as the runner user, run the built dll as the sample user
rp = pwd.getpwnam(runner) if os.environ.get("SUDO_USER") else None
if rp:
    launch, work, tmp = owned_dir(rp.pw_uid, rp.pw_gid)
    for n, c in (("app.csproj", CSPROJ), ("Program.cs", MUTEX_CS)):
        open(os.path.join(work, n), "w").write(c); os.chown(os.path.join(work, n), rp.pw_uid, rp.pw_gid)
    env = ["env", "-i", f"HOME={tmp}", f"DOTNET_CLI_HOME={tmp}", "PATH=/usr/bin:/bin", *[f"{k}={v}" for k, v in ENVBASE.items()]]
    b = subprocess.run(["runuser", "-u", runner, "--", *env, "sh", "-c",
                        f"cd {work} && {dotnet} build app.csproj -nologo -v q -nodeReuse:false -p:UseSharedCompilation=false -o {work}/out"],
                       capture_output=True, text=True, timeout=300)
    print(f"DIAG (7) build as runner: exit={b.returncode} | {first_line(b)}", flush=True)
    dll = os.path.join(work, "out", "app.dll")
    subprocess.run(["chmod", "-R", "a+rX", launch])
    if os.path.exists(dll):
        sdir = owned_dir(pw.pw_uid, pw.pw_gid, "m")
        for who, argv in (("runner", ["runuser", "-u", runner, "--", *env, dotnet, dll]),
                          ("sample, runuser", ["runuser", "-u", user, "--", "env", "-i", f"HOME={sdir[2]}", f"DOTNET_CLI_HOME={sdir[2]}",
                                               "PATH=/usr/bin:/bin", *[f"{k}={v}" for k, v in ENVBASE.items()], dotnet, dll])):
            r = subprocess.run(argv, capture_output=True, text=True, timeout=120)
            print(f"DIAG (7) run built dll as {who}: exit={r.returncode} | {first_line(r)}", flush=True)
        r = unit(sdir[1], sdir[2], [], [dotnet, dll], home=sdir[2])
        print(f"DIAG (7) run built dll as sample, bare unit: exit={r.returncode} | {first_line(r)}", flush=True)
        clean(sdir[0])
    clean(launch)

# 8. full strace of the bare sample unit, written into the unit's writable work dir
launch, work, tmp = mk()
open(os.path.join(work, "app.csproj"), "w").write(CSPROJ); os.chown(os.path.join(work, "app.csproj"), pw.pw_uid, pw.pw_gid)
st = os.path.join(work, "st.txt")
r = unit(work, tmp, [], [dotnet, "restore", "app.csproj", "-nologo"], strace=st)
print(f"DIAG (8) strace bare sample unit: exit={r.returncode} | {first_line(r)}", flush=True)
try:
    lines = open(st, errors="replace").read().splitlines()
except OSError as exc:
    lines = []; print("DIAG   no strace output:", exc)
print(f"DIAG   strace lines={len(lines)}")
idx = next((i for i, ln in enumerate(lines) if re.search(r"\.pdb|Exception", ln)), None)
if idx is None:
    idx = next((i for i, ln in enumerate(lines) if "NuGet" in ln and "Migrations" in ln), len(lines))
for ln in lines[max(0, idx - 80):idx + 5]:
    print("DIAG   |", ln[:250])
for ln in [x for x in lines if re.search(r"shm|lockfiles|NuGet-Migrations|\.dotnet|= -1 E(PERM|ACCES|NXIO|NOSYS|ROFS)", x)][-40:]:
    print("DIAG   ~", ln[:250])
clean(launch)
