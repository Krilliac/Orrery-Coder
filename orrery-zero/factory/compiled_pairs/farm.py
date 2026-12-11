"""Compile farm: compile source units to assembly and validate error mutations. COMPILE ONLY, never executes a build output.

Runs on Linux (WSL or a VM), stdlib only. ``python3 farm.py --in units.jsonl --out results.jsonl [--workers N]``.

Input, one JSON object per line: ``{"id", "lang" ("c"|"cpp"|"rust"), "text", "repo", "path", "sha1", "license", "source"}``.
Output, one object per unit: its static verdict, every compile variant (raw assembly, return code, seconds), a demangle map for
C++ names, and every validated mutation with the exact diagnostic each compiler printed.

Sandbox, for EVERY process that touches a unit (compilers and ``c++filt``), fail closed:
  * ``bwrap --unshare-all --die-with-parent --new-session --cap-drop ALL --clearenv``: new user, pid, ipc, uts, cgroup and
    network namespaces (no network at all), no inherited environment;
  * the only filesystem it sees: ``/usr`` read-only (the toolchain; ``/bin /lib /lib64 /sbin`` are symlinks into it),
    ``/stubs`` read-only, ``/in`` (the one source file) read-only, ``/out`` (a fresh empty host directory, the only writable
    place that outlives the process), a private ``/tmp`` tmpfs, ``/dev`` (no ``/proc``: its mountinfo would show host paths); for Rust the rustc sysroot read-only at
    ``/opt/rust``. No ``/home``, ``/mnt``, ``/run`` (so no WSL interop socket and no Windows drive), ``/root``, ``/etc``;
  * ``prlimit`` (CPU, address space, file size, open files, processes, no core) and ``timeout -k`` inside bwrap;
  * ``-nostdinc -isystem /stubs`` for C and C++, and ``-ffile-prefix-map=/in=.`` / ``--remap-path-prefix /in=.`` so even the
    sandbox path ``/in`` never reaches an output.
``check_isolation`` runs probes inside the sandbox and refuses to start if bwrap is missing or a probe finds a host path.
Nothing here ever runs ``a.out`` or links: the only products are ``.s`` text files and ``.rmeta`` metadata.
"""
from __future__ import annotations

import argparse
import collections
import concurrent.futures as cf
import json
import os
import re
import selectors
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Optional

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from compiled_pairs import bpf_filter, mutations, noise, units  # noqa: E402

STUBS = HERE / "stubs"
OPTS = ("O0", "O2", "Os")
SANDBOX_STUBS, SANDBOX_IN, SANDBOX_OUT, SANDBOX_RUST = "/stubs", "/in", "/out", "/opt/rust"
# Warnings that older compilers only warn about and newer ones (gcc 14, clang 16) reject: make them errors everywhere so
# a "does it compile" verdict does not depend on the compiler version.
C_STRICT = ["-Werror=implicit-function-declaration", "-Werror=implicit-int", "-Werror=int-conversion",
            "-Werror=incompatible-pointer-types", "-Werror=return-type"]
MAX_TOTAL_AS = 12 << 30  # default: workers x the largest per-process address-space cap stays at or under this (--max-total-as-gib)
STDERR_CAP = 256 * 1024          # bytes of compiler stderr kept; the rest is read and discarded
DISCARD_KILL = 64 * 1024 * 1024  # a process that prints more than this to stdout+stderr is killed
MAX_ASM_BYTES = 4 << 20          # an assembly output larger than this is not read into memory

LIMITS = {
    "c": {"timeout": 20, "as_bytes": 2 << 30},
    "cpp": {"timeout": 30, "as_bytes": 3 << 30},
    "rust": {"timeout": 60, "as_bytes": 4 << 30},
}
# Paths that must not exist inside the sandbox (probed by check_isolation).
FORBIDDEN_IN_SANDBOX = ("/home", "/mnt", "/run", "/root", "/etc/passwd", "/var", "/media", "/srv")
# Directories that may exist but must be empty inside (WSL mounts GPU driver libraries under /usr/lib/wsl).
EMPTY_IN_SANDBOX = ("/usr/lib/wsl",)


class FarmError(RuntimeError):
    pass


def max_workers(requested: int, total_as: int = MAX_TOTAL_AS) -> int:
    """Largest worker count <= ``requested`` for which workers x the biggest RLIMIT_AS cap fits ``total_as``."""
    biggest = max(v["as_bytes"] for v in LIMITS.values())
    return max(1, min(requested, total_as // biggest))


def _wsl_dir_present() -> bool:
    return Path("/usr/lib/wsl").is_dir()


def sandbox_prefix(timeout: int, as_bytes: int, indir: Path, outdir: Path, rust_sysroot: Optional[str] = None,
                   seccomp_fd: Optional[int] = None) -> list[str]:
    """argv prefix that runs the rest of the command inside the sandbox. Pure (no I/O): tested without bwrap."""
    cmd = ["bwrap", "--unshare-all", "--die-with-parent", "--new-session", "--cap-drop", "ALL", "--clearenv",
           "--setenv", "PATH", "/usr/bin:/bin", "--setenv", "LC_ALL", "C", "--setenv", "HOME", SANDBOX_OUT,
           "--setenv", "SOURCE_DATE_EPOCH", "0",
           "--ro-bind", "/usr", "/usr", *(["--tmpfs", "/usr/lib/wsl"] if _wsl_dir_present() else []), "--symlink", "usr/bin", "/bin", "--symlink", "usr/lib", "/lib",
           "--symlink", "usr/lib64", "/lib64", "--symlink", "usr/sbin", "/sbin",
           "--hostname", "sandbox", "--dev", "/dev", "--tmpfs", "/tmp",
           "--ro-bind", str(STUBS), SANDBOX_STUBS, "--ro-bind", str(indir), SANDBOX_IN, "--bind", str(outdir), SANDBOX_OUT,
           "--chdir", SANDBOX_OUT]
    if seccomp_fd is not None:
        cmd += ["--seccomp", str(seccomp_fd)]
    if rust_sysroot:
        # No /proc in the sandbox (its mountinfo would show host paths), so ld.so cannot resolve rustc's $ORIGIN rpath: say where
        # the libraries are instead. rustc is also told its sysroot explicitly (see rust_cmd).
        cmd += ["--ro-bind", rust_sysroot, SANDBOX_RUST, "--setenv", "LD_LIBRARY_PATH", f"{SANDBOX_RUST}/lib"]
    cmd += ["--", "prlimit", f"--cpu={timeout + 5}", f"--as={as_bytes}", "--fsize=67108864", "--nofile=256", "--nproc=512",
            "--core=0", "timeout", "-k", "2", str(timeout)]
    return cmd


def _seccomp_memfd() -> int:
    """An inheritable memfd holding the BPF program, positioned at 0 for ``bwrap --seccomp FD``. Caller closes it."""
    fd = os.memfd_create("seccomp", 0)
    os.write(fd, bpf_filter.build_filter())
    os.lseek(fd, 0, os.SEEK_SET)
    os.set_inheritable(fd, True)
    return fd


def _spawn(argv: list[str], stdin_text: Optional[str], timeout: float, pass_fds: tuple[int, ...] = ()) -> tuple[int, bytes, bytes]:
    """Run ``argv`` with stdout and stderr read in bounded memory: each keeps at most STDERR_CAP bytes (more is read and discarded
    so the child never blocks), and a child that writes more than DISCARD_KILL bytes is killed. -> (returncode, stdout, stderr);
    returncode 124 on wall-clock timeout, 125 when killed for output volume."""
    with tempfile.TemporaryFile() as stdin_file:
        if stdin_text is not None:
            stdin_file.write(stdin_text.encode("utf-8", "replace"))
            stdin_file.seek(0)
        p = subprocess.Popen(argv, stdin=stdin_file if stdin_text is not None else subprocess.DEVNULL, stdout=subprocess.PIPE,
                             stderr=subprocess.PIPE, pass_fds=pass_fds)
        kept = {"out": bytearray(), "err": bytearray()}
        total, rc_override = 0, None
        sel = selectors.DefaultSelector()
        assert p.stdout is not None and p.stderr is not None
        sel.register(p.stdout, selectors.EVENT_READ, "out")
        sel.register(p.stderr, selectors.EVENT_READ, "err")
        deadline = time.monotonic() + timeout
        try:
            while sel.get_map():
                left = deadline - time.monotonic()
                if left <= 0:
                    rc_override = 124
                    break
                for key, _ in sel.select(min(left, 1.0)):
                    chunk = os.read(key.fileobj.fileno(), 65536)  # type: ignore[union-attr]
                    if not chunk:
                        sel.unregister(key.fileobj)
                        continue
                    total += len(chunk)
                    buf = kept[key.data]
                    if len(buf) < STDERR_CAP:
                        buf += chunk[:STDERR_CAP - len(buf)]
                    if total > DISCARD_KILL:
                        rc_override = 125
                        break
                if rc_override:
                    break
        finally:
            if rc_override:
                p.kill()
            sel.close()
            try:
                rc = p.wait(timeout=10)
            except subprocess.TimeoutExpired:
                p.kill()
                rc = p.wait()
            p.stdout.close()
            p.stderr.close()
    return rc_override or rc, bytes(kept["out"]), bytes(kept["err"])


def check_isolation(rust_sysroot: Optional[str] = None) -> None:
    """Fail closed. bwrap must exist and work; none of the host locations in FORBIDDEN_IN_SANDBOX may be visible inside; the WSL
    driver directory must be empty; there is no /proc and the hostname is ``sandbox``; the network namespace holds only loopback; and
    the seccomp filter must be ACTIVE (``unshare -U`` fails inside, and, as a control, works in a sandbox built without the filter)."""
    if not shutil.which("bwrap"):
        raise FarmError("bwrap is not installed: refusing to compile untrusted sources without a filesystem sandbox")
    with tempfile.TemporaryDirectory(prefix="farm_probe_") as d:
        indir, outdir = Path(d) / "in", Path(d) / "out"
        indir.mkdir()
        outdir.mkdir()
        probes = " && ".join([f"test ! -e {p}" for p in FORBIDDEN_IN_SANDBOX]
                             + [f'test -z "$(ls -A {p} 2>/dev/null)"' for p in EMPTY_IN_SANDBOX]
                             + ["test ! -e /proc/self", 'test "$(hostname)" = sandbox',
                                "command -v unshare >/dev/null", "! unshare -U true 2>/dev/null"])
        fd = _seccomp_memfd()
        try:
            rc, _o, err = _spawn(sandbox_prefix(10, 1 << 30, indir, outdir, rust_sysroot, fd) + ["sh", "-c", probes], None, 30, (fd,))
            if rc != 0:
                raise FarmError("sandbox probe failed (bwrap unusable, a host path is visible, /usr/lib/wsl is not empty, /proc is present, "
                                f"the hostname leaks, or the seccomp filter is not active): rc={rc} {err.decode('utf-8', 'replace').strip()[:300]}")
        except OSError as exc:
            raise FarmError(f"cannot run bwrap: {exc}") from exc
        finally:
            os.close(fd)
        # control: without the filter the same unshare must work, otherwise the check above proves nothing
        rc, _o, err = _spawn(sandbox_prefix(10, 1 << 30, indir, outdir, rust_sysroot) + ["unshare", "-U", "true"], None, 30)
        if rc != 0:
            raise FarmError("cannot verify the seccomp filter: `unshare -U` also fails in a sandbox built without it "
                            f"({err.decode('utf-8', 'replace').strip()[:200]})")
        # The network probe needs /proc/net/dev, so it gets a throwaway sandbox WITH /proc; no unit ever runs there.
        net = sandbox_prefix(10, 1 << 30, indir, outdir, rust_sysroot)
        net[net.index("--dev"):net.index("--dev")] = ["--proc", "/proc"]
        rc, out, err = _spawn(net + ["cat", "/proc/net/dev"], None, 30)
        if rc != 0:
            raise FarmError(f"sandbox probe failed (network probe): rc={rc} {err.decode('utf-8', 'replace').strip()[:300]}")
        ifaces = [ln.split(":")[0].strip() for ln in out.decode("utf-8", "replace").splitlines()[2:] if ":" in ln]
        if any(i != "lo" for i in ifaces):
            raise FarmError(f"network namespace is not isolated, interfaces: {ifaces}")


def tool_path(name: str) -> Optional[str]:
    return shutil.which(name)


def rustc_sysroot() -> Optional[str]:
    """Host path of the rustc sysroot (bound read-only at /opt/rust). Asked of the rustup proxy on the host, which is a
    trusted tool run on no unit input."""
    rc = shutil.which("rustc")
    if not rc:
        return None
    try:
        r = subprocess.run([rc, "--print", "sysroot"], capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.TimeoutExpired):
        return None
    p = Path(r.stdout.strip())
    return str(p) if (p / "bin" / "rustc").is_file() else None


def rustc_is_nightly(sysroot: str) -> bool:
    """Computed once per run (a host process on the trusted rustc, no unit input)."""
    try:
        r = subprocess.run([str(Path(sysroot) / "bin" / "rustc"), "-vV"], capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.TimeoutExpired):
        return False
    return "nightly" in r.stdout or "-dev" in r.stdout


def run(cmd: list[str], indir: Path, outdir: Path, lang: str, rust_sysroot: Optional[str] = None,
        stdin: Optional[str] = None) -> tuple[int, str, str, float]:
    """-> (returncode, stdout, stderr, seconds); 124 on timeout, 125 when killed for output volume, 127 when the sandbox could not
    start. stdout and stderr are capped at STDERR_CAP bytes each."""
    lim = LIMITS[lang]
    t0 = time.monotonic()
    try:
        fd = _seccomp_memfd()
    except OSError as exc:
        return 127, "", f"seccomp filter unavailable: {exc}", time.monotonic() - t0
    try:
        argv = sandbox_prefix(lim["timeout"], lim["as_bytes"], indir, outdir, rust_sysroot, fd) + cmd
        rc, out, err = _spawn(argv, stdin, lim["timeout"] + 15, (fd,))
        return rc, out.decode("utf-8", "replace"), err.decode("utf-8", "replace"), time.monotonic() - t0
    except OSError as exc:
        return 127, "", f"sandbox launch failed: {exc}", time.monotonic() - t0
    finally:
        os.close(fd)


def c_cmd(compiler: str, arch: str, lang: str, opt: str, name: str, out: Optional[str], mode: str) -> list[str]:
    """Command line as seen INSIDE the sandbox (``/in/<name>``, ``/out/<out>``, ``/stubs``)."""
    tool = ("g++" if lang == "cpp" else "gcc") if compiler == "gcc" else ("clang++" if lang == "cpp" else "clang")
    cmd = [tool]
    if compiler == "clang":
        cmd.append("--target=x86_64-linux-gnu" if arch == "x86_64" else "--target=aarch64-linux-gnu")
    cmd += ["-x", "c++" if lang == "cpp" else "c", "-std=gnu++17" if lang == "cpp" else "-std=gnu11"]
    if lang == "cpp":
        cmd += ["-fno-exceptions", "-fno-rtti"]
    cmd += ["-nostdinc", "-isystem", SANDBOX_STUBS, f"-{opt}", "-fno-asynchronous-unwind-tables", "-fno-stack-protector", "-fno-ident",
            f"-ffile-prefix-map={SANDBOX_IN}=.", "-fdiagnostics-color=never"]
    cmd.append("-fmax-errors=20" if compiler == "gcc" else "-ferror-limit=20")  # (-w is not used: it also silences -Werror=<warning>)
    if lang == "c":
        cmd += C_STRICT
    if arch == "x86_64":
        cmd.append("-fcf-protection=none")
    cmd += ["-fsyntax-only"] if mode == "check" else ["-S", "-o", f"{SANDBOX_OUT}/{out}"]
    cmd.append(f"{SANDBOX_IN}/{name}")
    return cmd


def rust_cmd(opt: str, name: str, out: str, mode: str, crate_type: str, legacy_mangling: bool = False) -> list[str]:
    lvl = {"O0": "0", "O2": "2", "Os": "s"}[opt]
    cmd = [f"{SANDBOX_RUST}/bin/rustc", "--edition", "2021", "--crate-type", crate_type, "--crate-name", "unit", "--cap-lints", "allow",
           "-C", f"opt-level={lvl}", "-C", "debuginfo=0", "-C", "force-unwind-tables=no", "-C", "codegen-units=1", "--color", "never",
           "--sysroot", SANDBOX_RUST, "--remap-path-prefix", f"{SANDBOX_IN}=.", "--remap-path-prefix", f"{SANDBOX_RUST}=/rustc"]
    if legacy_mangling:  # v0 is the default on recent nightlies; the legacy scheme is what noise.demangle_rust_legacy decodes
        cmd += ["-Z", "unstable-options", "-C", "symbol-mangling-version=legacy"]
    cmd += ["--emit=metadata"] if mode == "check" else ["--emit=asm"]
    cmd += ["-o", f"{SANDBOX_OUT}/{out}", f"{SANDBOX_IN}/{name}"]
    return cmd


def _demangle(asm: str, empty_in: Path, scratch_out: Path) -> dict[str, str]:
    """Itanium names through ``c++filt`` INSIDE the sandbox; any failure yields an empty map for this unit only."""
    syms = noise.mangled_symbols(asm)
    if not syms:
        return {}
    try:
        rc, out, _err, _t = run(["c++filt"], empty_in, scratch_out, "cpp", None, stdin="\n".join(syms))
    except Exception:  # noqa: BLE001  one unit must never abort the farm
        return {}
    if rc != 0:
        return {}
    return {s: d for s, d in zip(syms, out.split("\n")) if d and d != s}


def _safe_name(path: str, lang: str) -> str:
    base = re.sub(r"[^\w.\-]", "_", Path(path).name) or "unit"
    ext = {"c": ".c", "cpp": ".cpp", "rust": ".rs"}[lang]
    return base if base.endswith(ext) or lang == "cpp" and base.endswith((".cc", ".cxx", ".cpp")) else base + ext


def _stage(work: Path, name: str, text: str) -> tuple[Path, Path]:
    """Fresh host ``in/`` (one source file) and empty ``out/``. The sandbox mounts ``in/`` read-only, so the host modes are
    only tidiness, not the boundary."""
    indir, outdir = work / "in", work / "out"
    indir.mkdir(parents=True)
    outdir.mkdir()
    src = indir / name
    src.write_text(units.normalize_newlines(text), encoding="utf-8", newline="\n")
    os.utime(src, (0, 0))  # __TIMESTAMP__ (also reachable by token pasting) must not embed the run's clock
    return indir, outdir


def zero_stub_times() -> None:
    """The bind-mounted stub headers are read by the compilers too: give them mtime 0 as well (once per run)."""
    stubs = Path(__file__).resolve().parent / "stubs"
    for p in stubs.rglob("*"):
        if p.is_file():
            os.utime(p, (0, 0))


def process_unit(u: dict[str, Any], rust_sysroot: Optional[str], legacy: bool, tools: dict[str, bool], max_mutations: int,
                 seed: int) -> dict[str, Any]:
    lang = u["lang"]
    u = {**u, "text": units.normalize_newlines(u["text"])}
    res: dict[str, Any] = {k: u.get(k) for k in ("id", "lang", "repo", "path", "sha1", "license", "source")}
    res["variants"], res["mutations"], res["reject"], res["mutants_rejected_static"] = [], [], None, 0
    why = units.reject_reason(u["text"], lang)
    if why:
        res["reject"] = f"static:{why}"
        return res
    work = Path(tempfile.mkdtemp(prefix="farm_"))
    try:
        name = _safe_name(u["path"], lang)
        indir, outdir = _stage(work / "base", name, u["text"])
        crate = units.rust_crate_type(u["text"]) if lang == "rust" else ""
        rs = rust_sysroot if lang == "rust" else None

        if lang == "rust":
            matrix = [("x86_64", "rustc", o) for o in OPTS]
        else:
            matrix = [(a, c, o) for c in ("gcc", "clang") for a, ok in (("x86_64", True), ("aarch64", c == "clang")) if ok
                      for o in OPTS if tools[c]]
        base_ok: dict[str, bool] = {}
        for arch, comp, opt in matrix:
            outname = f"{arch}.{comp}.{opt}.s"
            cmd = rust_cmd(opt, name, outname, "asm", crate, legacy) if lang == "rust" else c_cmd(comp, arch, lang, opt, name, outname, "asm")
            rc, _so, err, secs = run(cmd, indir, outdir, lang, rs)
            out = outdir / outname
            v: dict[str, Any] = {"arch": arch, "compiler": comp, "opt": opt, "ok": rc == 0 and out.is_file(), "rc": rc, "secs": round(secs, 3)}
            if v["ok"] and out.stat().st_size > MAX_ASM_BYTES:
                v["ok"], v["stderr"] = False, f"assembly larger than {MAX_ASM_BYTES} bytes, skipped"
                out.unlink()
            if v["ok"]:
                v["asm"] = out.read_text(encoding="utf-8", errors="replace")
                v["demangle"] = _demangle(v["asm"], indir, outdir) if lang == "cpp" else {}
                out.unlink()
            elif "stderr" not in v:
                v["stderr"] = noise.clean_diagnostic(err)
            res["variants"].append(v)
            if arch == "x86_64" and opt == "O0":
                base_ok[comp] = v["ok"]
        if not any(base_ok.values()):
            res["reject"] = "compile_fail"
            return res
        # error-fix candidates: only compilers on which the original compiles
        comps = [c for c, ok in base_ok.items() if ok]
        for cand in mutations.candidates(u["text"], "rust" if lang == "rust" else "c", seed)[:max_mutations or None]:
            if units.reject_reason(cand.text, lang):  # a mutant is new text: the whole static filter applies to it again
                res["mutants_rejected_static"] += 1
                continue
            mi, mo = _stage(work / f"m_{cand.kind}", name, cand.text)
            diags: dict[str, str] = {}
            capped = False
            for comp in comps:
                cmd = (rust_cmd("O0", name, "m.rmeta", "check", crate, legacy) if lang == "rust"
                       else c_cmd(comp, "x86_64", lang, "O0", name, None, "check"))
                rc, _so, err, _ = run(cmd, mi, mo, lang, rs)
                if rc == 125:  # output volume cap hit: the diagnostic is truncated and flooded, so the mutant is unusable
                    capped = True
                    break
                if rc not in (0, 124, 127) and noise.error_count(err) >= 1:
                    diags[comp] = noise.clean_diagnostic(err)
            if capped:
                res["mutants_rejected_static"] += 1
                continue
            res["mutations"].append({"kind": cand.kind, "line": cand.line, "before": cand.before, "after": cand.after,
                                     "text": cand.text, "diags": diags, "compiled_anyway": [c for c in comps if c not in diags]})
        return res
    finally:
        shutil.rmtree(work, ignore_errors=True)


def _safe_process(u: dict[str, Any], *args: Any) -> dict[str, Any]:
    try:
        return process_unit(u, *args)
    except Exception as exc:  # noqa: BLE001  one unit must never abort the farm
        return {**{k: u.get(k) for k in ("id", "lang", "repo", "path", "sha1", "license", "source")},
                "variants": [], "mutations": [], "reject": f"farm_error:{type(exc).__name__}", "mutants_rejected_static": 0}


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--in", dest="inp", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--workers", type=int, default=1, help="parallel units (default 1; capped by --max-total-as-gib)")
    ap.add_argument("--max-total-as-gib", type=int, default=MAX_TOTAL_AS >> 30,
                    help="workers x the largest per-process address-space cap must fit this; raise it on a big VM (default 12)")
    ap.add_argument("--memory-max", default=None, help="e.g. 8G: re-exec under `systemd-run --user --scope -p MemoryMax=...` "
                                                      "when available (fails open with a warning)")
    ap.add_argument("--max-mutations", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    if a.memory_max and not os.environ.get("FARM_IN_SCOPE"):
        if shutil.which("systemd-run"):
            probe = subprocess.run(["systemd-run", "--user", "--scope", "-q", "-p", f"MemoryMax={a.memory_max}", "true"],
                                   capture_output=True, timeout=30)
            if probe.returncode == 0:
                os.environ["FARM_IN_SCOPE"] = "1"
                os.execvp("systemd-run", ["systemd-run", "--user", "--scope", "-q", "-p", f"MemoryMax={a.memory_max}",
                                          sys.executable, *sys.argv])
        print("WARNING: --memory-max requested but systemd-run --user --scope is unavailable; continuing without a cgroup cap "
              "(per-process RLIMIT_AS caps still apply)", file=sys.stderr)
    sysroot = rustc_sysroot()
    check_isolation(sysroot)
    zero_stub_times()
    tools = {"gcc": bool(tool_path("gcc")), "clang": bool(tool_path("clang"))}
    legacy = bool(sysroot) and rustc_is_nightly(sysroot)  # once per run
    workers = max_workers(a.workers, a.max_total_as_gib << 30)
    print(json.dumps({"tools": tools, "rust_sysroot": bool(sysroot), "legacy_mangling": legacy, "workers": workers,
                      "isolation": "bwrap --unshare-all, ro /usr /stubs /in, rw /out, no /home /mnt /run"}), file=sys.stderr)
    rows = [json.loads(ln) for ln in a.inp.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if any(r["lang"] == "rust" for r in rows) and not sysroot:
        raise FarmError("rust units given but no rustc found")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    # Bounded in flight (2 x workers) and each result is written as it completes: memory does not grow with the unit count.
    done_n = 0
    pending: set[cf.Future] = set()
    it = iter(rows)
    with cf.ThreadPoolExecutor(max_workers=workers) as ex, open(a.out, "w", encoding="utf-8") as fh:
        def top_up() -> None:
            while len(pending) < 2 * workers:
                r = next(it, None)
                if r is None:
                    return
                pending.add(ex.submit(_safe_process, r, sysroot, legacy, tools, a.max_mutations, a.seed))
        top_up()
        while pending:
            finished, _ = cf.wait(pending, return_when=cf.FIRST_COMPLETED)
            for f in finished:
                pending.discard(f)
                fh.write(json.dumps(f.result(), ensure_ascii=False) + "\n")
                fh.flush()
                done_n += 1
                if done_n % 10 == 0:
                    print(f"{done_n}/{len(rows)}", file=sys.stderr)
            top_up()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
