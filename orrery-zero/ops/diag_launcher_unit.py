#!/usr/bin/env python3
"""CI regression check (run as root): `dotnet restore`, build and a named-Mutex program must work in the launcher's full sample
unit, for a user with no home (-M -d /nonexistent).  .NET 8 on Linux keeps named-mutex state in a per-user location tied to the
passwd home unless XDG_RUNTIME_DIR is set; TMPDIR alone does not help (CI runs 48926685649, 48929313358, 48930073682), so the
launcher sets XDG_RUNTIME_DIR=/tmp (and TMPDIR=/tmp).  Each case runs in a fresh unit (its own tmpfs /tmp) and prints a DIAG line;
exits 1 when the case the launcher ships, (3) both, fails.
usage: diag_launcher_unit.py <sample-user> <dotnet> <scratch-root>"""
import importlib.util, os, pwd, re, secrets, shutil, subprocess, sys, types

LAUNCHER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "gcp", "orrery_sample_launcher.py")
spec = importlib.util.spec_from_file_location("launcher", LAUNCHER); L = importlib.util.module_from_spec(spec); spec.loader.exec_module(L)
user, dotnet, root = sys.argv[1], sys.argv[2], sys.argv[3]
pw = pwd.getpwnam(user)
CSPROJ = '<Project Sdk="Microsoft.NET.Sdk"><PropertyGroup><OutputType>Exe</OutputType><TargetFramework>net8.0</TargetFramework></PropertyGroup></Project>'
MUTEX_CS = 'class P { static void Main() { var m = new System.Threading.Mutex(false, "orrery-probe-mutex"); m.WaitOne(); m.ReleaseMutex(); System.Console.WriteLine("MUTEX_OK"); } }\n'
BASE = {"DOTNET_SKIP_FIRST_TIME_EXPERIENCE": "1", "DOTNET_NOLOGO": "1", "DOTNET_CLI_TELEMETRY_OPTOUT": "1",
        "DOTNET_GENERATE_ASPNET_CERTIFICATE": "false", "DOTNET_GCHeapHardLimit": "0x40000000", "DOTNET_gcConcurrent": "0",
        "HOME": "/tmp", "DOTNET_CLI_HOME": "/tmp"}


def first_line(r):
    out = r.stdout + r.stderr
    return next((ln for ln in out.splitlines() if re.search(r"Exception|error|Restored|rror:|MUTEX_OK", ln)), out.strip()[-120:])[:170]


def case(label, extra):
    launch = os.path.join(root, "d" + secrets.token_hex(5)); os.makedirs(launch, mode=0o711)
    work = os.path.join(launch, "work"); os.mkdir(work, 0o700); os.chown(work, pw.pw_uid, pw.pw_gid)
    for n, c in (("app.csproj", CSPROJ), ("Program.cs", MUTEX_CS)):
        open(os.path.join(work, n), "w").write(c); os.chown(os.path.join(work, n), pw.pw_uid, pw.pw_gid)
    props = L.fixed_properties(types.SimpleNamespace(sample_user=user, cpu_quota="100%", inaccessible=[]), work, 120)
    env = {**BASE, **extra}
    ok = True
    for step, argv in (("restore", [dotnet, "restore", "app.csproj", "-nologo"]),
                       ("build", [dotnet, "build", "app.csproj", "--no-restore", "-nologo", "-v", "q", "-nodeReuse:false",
                                  "-p:UseSharedCompilation=false", "-o", os.path.join(work, "out")]),
                       ("run Mutex", [dotnet, os.path.join(work, "out", "app.dll")])):
        full = ["systemd-run", "--quiet", "--wait", "--pipe", "--collect", f"--unit=orrery-diag-{secrets.token_hex(4)}", *props,
                *[f"--setenv={k}={v}" for k, v in env.items()], "--", "/usr/bin/env", "--ignore-signal=XFSZ", *argv]
        r = subprocess.run(full, capture_output=True, text=True, timeout=300)
        print(f"DIAG {label}: {step} exit={r.returncode} | {first_line(r)}", flush=True)
        if r.returncode:
            ok = False; break
    shutil.rmtree(launch, ignore_errors=True)
    return ok


res = {}
for label, extra in (("(0) neither", {}), ("(1) TMPDIR only", {"TMPDIR": "/tmp"}),
                     ("(2) XDG_RUNTIME_DIR only", {"XDG_RUNTIME_DIR": "/tmp"}),
                     ("(3) both", {"TMPDIR": "/tmp", "XDG_RUNTIME_DIR": "/tmp"})):
    res[label] = case(label, extra)
print("DIAG summary:", res)
EXIT = 0 if res["(3) both"] else 1

# the empty-body PowerShell items that unexpectedly passed on Linux (CI run 48930270568): rc/stdout/stderr, three times each
pwsh = shutil.which("pwsh")
if pwsh:
    import json, tempfile
    suite = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "eval", "multilang", "powershell_suite.jsonl")
    for line in open(suite, encoding="utf-8"):
        row = json.loads(line)
        if row["name"].split("_")[2] not in ("31", "32"):
            continue
        for how, body in (("empty", "    return $null"), ("canonical", row["canonical"])):
            for i in range(3):
                with tempfile.TemporaryDirectory() as td:
                    f = os.path.join(td, "task.ps1")
                    open(f, "w", encoding="utf-8-sig", newline="\r\n").write(row["prompt"] + body + "\n" + row["tests"])
                    r = subprocess.run([pwsh, "-NoProfile", "-NonInteractive", "-File", f], capture_output=True, text=True, timeout=120, cwd=td)
                    print(f"DIAG ps1 {row['name']} {how} #{i}: rc={r.returncode} out={r.stdout.strip()[:100]!r} err={r.stderr.strip()[:160]!r}", flush=True)
sys.exit(EXIT)
