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


# 4. build the named-Mutex probe once as the runner user, then run the built dll as accounts that differ by one useradd attribute
runner = os.environ.get("SUDO_USER") or "runner"
rp = pwd.getpwnam(runner)
launch, work, tmp = owned_dir(rp.pw_uid, rp.pw_gid)
for n, c_ in (("app.csproj", CSPROJ), ("Program.cs", MUTEX_CS)):
    open(os.path.join(work, n), "w").write(c_); os.chown(os.path.join(work, n), rp.pw_uid, rp.pw_gid)
BASEENV = ["env", "-i", "PATH=/usr/bin:/bin", *[f"{k}={v}" for k, v in ENVBASE.items()]]
b_ = subprocess.run(["runuser", "-u", runner, "--", *BASEENV, f"HOME={tmp}", f"DOTNET_CLI_HOME={tmp}", "sh", "-c",
                     f"cd {work} && {dotnet} build app.csproj -nologo -v q -nodeReuse:false -p:UseSharedCompilation=false -o {work}/out"],
                    capture_output=True, text=True, timeout=300)
print(f"DIAG build as runner: exit={b_.returncode} | {first_line(b_)}", flush=True)
subprocess.run(["chmod", "-R", "a+rX", launch])
DLL = os.path.join(work, "out", "app.dll")


def run_dll(label, uname, extra=(), show_env=False):
    pu = pwd.getpwnam(uname)
    d = owned_dir(pu.pw_uid, pu.pw_gid, "m")
    env = ["env", "-i", "PATH=/usr/bin:/bin", *[f"{k}={v}" for k, v in ENVBASE.items()], f"HOME={d[2]}", f"DOTNET_CLI_HOME={d[2]}", *extra]
    r = subprocess.run(["runuser", "-u", uname, "--", *env, dotnet, DLL], capture_output=True, text=True, timeout=120)
    print(f"DIAG {label}: uid={pu.pw_uid} home={pu.pw_dir} shell={pu.pw_shell} -> exit={r.returncode} | {first_line(r)}", flush=True)
    if show_env:
        e = subprocess.run(["runuser", "-u", uname, "--", *env, "env"], capture_output=True, text=True)
        print(f"DIAG    env[{label}]: " + " ".join(sorted(e.stdout.split())), flush=True)
    clean(d[0])
    return r.returncode


os.makedirs("/var/lib/orrery-samplehome/oq_f", mode=0o755, exist_ok=True)
MATRIX = (("oq_base", ["-m", "-s", "/bin/bash"]),
          ("oq_a", ["-M", "-s", "/bin/bash"]),
          ("oq_b", ["-M", "-d", "/nonexistent", "-s", "/bin/bash"]),
          ("oq_c", ["-m", "-s", "/usr/sbin/nologin"]),
          ("oq_d", ["-m", "-s", "/bin/bash", "-U"]),
          ("oq_e", ["-M", "-d", "/nonexistent", "-s", "/usr/sbin/nologin", "-U"]),
          ("oq_f", ["-M", "-d", "/var/lib/orrery-samplehome/oq_f", "-s", "/usr/sbin/nologin", "-U"]))
for name, flags in MATRIX:
    if subprocess.run(["id", name], capture_output=True).returncode == 0:
        subprocess.run(["userdel", "-r", name], capture_output=True)
    u = subprocess.run(["useradd", *flags, name], capture_output=True, text=True)
    if u.returncode:
        print(f"DIAG useradd {name} {flags}: FAILED {u.stderr.strip()}", flush=True); continue
    print(f"DIAG useradd {' '.join(flags)} {name}", flush=True)
    run_dll(f"mutex as {name}", name)
run_dll("mutex as the real sample user", user)

# 5. environment: the same dll as the sample user and as the normal user, with and without the login variables
if subprocess.run(["id", "orrerynormal"], capture_output=True).returncode:
    sh("useradd normal", ["useradd", "-m", "-s", "/bin/bash", "orrerynormal"])
for who in (user, "orrerynormal"):
    run_dll(f"{who}: HOME only", who, show_env=True)
    run_dll(f"{who}: HOME+USER+LOGNAME+SHELL", who, extra=(f"USER={who}", f"LOGNAME={who}", "SHELL=/bin/bash"), show_env=True)
    run_dll(f"{who}: HOME+USER+LOGNAME+SHELL+TMPDIR=/tmp+XDG", who,
            extra=(f"USER={who}", f"LOGNAME={who}", "SHELL=/bin/bash", "TMPDIR=/tmp", "XDG_RUNTIME_DIR=/tmp"))
clean(launch)
