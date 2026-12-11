"""Compile farm: compile source units to assembly and validate error mutations. COMPILE ONLY, never executes a build output.

Runs on Linux (WSL or a VM), stdlib only. ``python3 farm.py --in units.jsonl --out results.jsonl [--workers N]``.

Input, one JSON object per line: ``{"id", "lang" ("c"|"cpp"|"rust"), "text", "repo", "path", "sha1", "license", "source"}``.
Output, one object per unit: its static verdict, every compile variant (raw assembly, return code, seconds), a demangle map for
C++ names, and every validated mutation with the exact diagnostic each compiler printed.

Sandbox, per compiler process (fail closed: the farm refuses to start when the isolation check fails):
  * ``unshare -rn``  new user + network namespace: no network at all (only a down loopback), no host uid;
  * ``prlimit``      CPU seconds, address space, output file size, open files, processes;
  * ``timeout -k``   wall clock, then SIGKILL;
  * ``env -i``       empty environment (no tokens or host paths leak into ``env!``-like constructs);
  * the unit lives in a read-only directory (0555 / 0444) named ``in/``; the compiler writes only to its own ``out/``;
  * ``-nostdinc -isystem stubs/`` for C and C++: the host's headers are not on the include path, so no host path is reachable.
This prototype does not mount a read-only bind of the source or drop to a seccomp profile; the production design (DESIGN.md
section 6) runs the same commands inside a container with a read-only root, tmpfs for out/, no capabilities, and no network.
Nothing here ever runs ``a.out`` or links: the only products are ``.s`` text files and ``.rmeta`` metadata.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Optional

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from compiled_pairs import mutations, noise, units  # noqa: E402

STUBS = HERE / "stubs"
OPTS = ("O0", "O2", "Os")
SAFE_ENV = "PATH=/usr/local/bin:/usr/bin:/bin"
# Warnings that older compilers only warn about and newer ones (gcc 14, clang 16) reject: make them errors everywhere so
# a "does it compile" verdict does not depend on the compiler version.
C_STRICT = ["-Werror=implicit-function-declaration", "-Werror=implicit-int", "-Werror=int-conversion",
            "-Werror=incompatible-pointer-types", "-Werror=return-type"]

LIMITS = {
    "c": {"timeout": 20, "as_bytes": 2 << 30},
    "cpp": {"timeout": 30, "as_bytes": 3 << 30},
    "rust": {"timeout": 60, "as_bytes": 8 << 30},
}


class FarmError(RuntimeError):
    pass


def sandbox_prefix(timeout: int, as_bytes: int) -> list[str]:
    return ["unshare", "-rn", "prlimit", f"--cpu={timeout + 5}", f"--as={as_bytes}", "--fsize=67108864", "--nofile=256",
            "--nproc=512", "--core=0", "timeout", "-k", "2", str(timeout), "env", "-i", SAFE_ENV, "LC_ALL=C"]


def check_isolation() -> None:
    """Fail closed: the sandbox wrapper must work and the namespace must hold no interface but loopback."""
    try:
        r = subprocess.run(["unshare", "-rn", "cat", "/proc/net/dev"], capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise FarmError(f"cannot run unshare: {exc}") from exc
    if r.returncode != 0:
        raise FarmError(f"unshare -rn failed: {r.stderr.strip()}")
    ifaces = [ln.split(":")[0].strip() for ln in r.stdout.splitlines()[2:] if ":" in ln]
    if any(i != "lo" for i in ifaces):
        raise FarmError(f"network namespace is not isolated, interfaces: {ifaces}")
    p = subprocess.run(["unshare", "-rn", "prlimit", "--cpu=5", "true"], capture_output=True, text=True, timeout=10)
    if p.returncode != 0:
        raise FarmError(f"prlimit failed: {p.stderr.strip()}")


def tool_path(name: str) -> Optional[str]:
    return shutil.which(name)


def rustc_real() -> Optional[str]:
    """The rustc binary itself (not the rustup proxy, which needs HOME and the network-capable rustup)."""
    rc = shutil.which("rustc")
    if not rc:
        return None
    try:
        r = subprocess.run([rc, "--print", "sysroot"], capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.TimeoutExpired):
        return None
    cand = Path(r.stdout.strip()) / "bin" / "rustc"
    return str(cand) if cand.is_file() else None


def run(cmd: list[str], cwd: Path, lang: str) -> tuple[int, str, float]:
    lim = LIMITS[lang]
    t0 = time.monotonic()
    try:
        r = subprocess.run(sandbox_prefix(lim["timeout"], lim["as_bytes"]) + cmd, cwd=str(cwd), capture_output=True, text=True,
                           errors="replace", timeout=lim["timeout"] + 15)
        return r.returncode, r.stderr[:20000], time.monotonic() - t0
    except subprocess.TimeoutExpired:
        return 124, "timeout", time.monotonic() - t0


def c_cmd(compiler: str, arch: str, lang: str, opt: str, src: Path, out: Path, mode: str) -> list[str]:
    tool = tool_path("g++" if compiler == "gcc" and lang == "cpp" else "gcc" if compiler == "gcc" else "clang++" if lang == "cpp" else "clang")
    assert tool
    cmd = [tool]
    if compiler == "clang":
        cmd.append("--target=x86_64-linux-gnu" if arch == "x86_64" else "--target=aarch64-linux-gnu")
    cmd += ["-x", "c++" if lang == "cpp" else "c", "-std=gnu++17" if lang == "cpp" else "-std=gnu11"]
    if lang == "cpp":
        cmd += ["-fno-exceptions", "-fno-rtti"]
    cmd += ["-nostdinc", "-isystem", str(STUBS), f"-{opt}", "-fno-asynchronous-unwind-tables", "-fno-stack-protector", "-fno-ident",
            "-fdiagnostics-color=never"]
    if lang == "c":
        cmd += C_STRICT
    if arch == "x86_64":
        cmd.append("-fcf-protection=none")
    cmd += ["-fsyntax-only"] if mode == "check" else ["-S", "-o", str(out)]
    cmd.append(str(src))
    return cmd


def rustc_is_nightly(rustc: str) -> bool:
    try:
        r = subprocess.run([rustc, "-vV"], capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.TimeoutExpired):
        return False
    return "nightly" in r.stdout or "dev" in r.stdout.split("release:")[-1].split("\n")[0]


def rust_cmd(rustc: str, opt: str, src: Path, out: Path, mode: str, crate_type: str, legacy_mangling: bool = False) -> list[str]:
    lvl = {"O0": "0", "O2": "2", "Os": "s"}[opt]
    cmd = [rustc, "--edition", "2021", "--crate-type", crate_type, "--crate-name", "unit", "--cap-lints", "allow", "-C", f"opt-level={lvl}",
           "-C", "debuginfo=0", "-C", "force-unwind-tables=no", "-C", "codegen-units=1", "--color", "never"]
    if legacy_mangling:  # v0 is the default on recent nightlies; the legacy scheme is what noise.demangle_rust_legacy decodes
        cmd += ["-Z", "unstable-options", "-C", "symbol-mangling-version=legacy"]
    cmd += ["--emit=metadata"] if mode == "check" else ["--emit=asm"]
    cmd += ["-o", str(out), str(src)]
    return cmd


def _demangle(asm: str) -> dict[str, str]:
    syms = noise.mangled_symbols(asm)
    if not syms or not shutil.which("c++filt"):
        return {}
    r = subprocess.run(["c++filt"], input="\n".join(syms), capture_output=True, text=True, timeout=30)
    out = r.stdout.split("\n")
    return {s: d for s, d in zip(syms, out) if d and d != s}


def _safe_name(path: str, lang: str) -> str:
    base = re.sub(r"[^\w.\-]", "_", Path(path).name) or "unit"
    ext = {"c": ".c", "cpp": ".cpp", "rust": ".rs"}[lang]
    return base if base.endswith(ext) or lang == "cpp" and base.endswith((".cc", ".cxx", ".cpp")) else base + ext


def process_unit(u: dict[str, Any], rustc: Optional[str], tools: dict[str, bool], max_mutations: int, seed: int) -> dict[str, Any]:
    lang = u["lang"]
    res: dict[str, Any] = {k: u.get(k) for k in ("id", "lang", "repo", "path", "sha1", "license", "source")}
    res["variants"], res["mutations"], res["reject"] = [], [], None
    why = units.reject_reason(u["text"], lang)
    if why:
        res["reject"] = f"static:{why}"
        return res
    work = Path(tempfile.mkdtemp(prefix="farm_"))
    try:
        indir, outdir = work / "in", work / "out"
        indir.mkdir()
        outdir.mkdir()
        name = _safe_name(u["path"], lang)
        src = indir / name
        src.write_text(u["text"].replace("\r\n", "\n"), encoding="utf-8")
        os.chmod(src, 0o444)
        os.chmod(indir, 0o555)
        crate = units.rust_crate_type(u["text"]) if lang == "rust" else ""
        legacy = bool(rustc) and rustc_is_nightly(rustc)

        if lang == "rust":
            matrix = [("x86_64", "rustc", o) for o in OPTS]
        else:
            matrix = [(a, c, o) for c in ("gcc", "clang") for a, ok in (("x86_64", True), ("aarch64", c == "clang" and tools["clang"])) if ok
                      for o in OPTS if tools[c]]
        base_ok: dict[str, bool] = {}
        for arch, comp, opt in matrix:
            out = outdir / f"{arch}.{comp}.{opt}.s"
            cmd = rust_cmd(rustc, opt, src, out, "asm", crate, legacy) if lang == "rust" else c_cmd(comp, arch, lang, opt, src, out, "asm")  # type: ignore[arg-type]
            rc, err, secs = run(cmd, outdir, lang)
            v: dict[str, Any] = {"arch": arch, "compiler": comp, "opt": opt, "ok": rc == 0 and out.is_file(), "rc": rc, "secs": round(secs, 3)}
            if v["ok"]:
                v["asm"] = out.read_text(encoding="utf-8", errors="replace")
                v["demangle"] = _demangle(v["asm"]) if lang == "cpp" else {}
                out.unlink()
            else:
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
            mdir = work / f"m_{cand.kind}"
            (mdir / "in").mkdir(parents=True)
            (mdir / "out").mkdir()
            msrc = mdir / "in" / name
            msrc.write_text(cand.text, encoding="utf-8")
            os.chmod(msrc, 0o444)
            os.chmod(mdir / "in", 0o555)
            diags: dict[str, str] = {}
            for comp in comps:
                cmd = (rust_cmd(rustc, "O0", msrc, mdir / "out" / "m.rmeta", "check", crate, legacy) if lang == "rust"  # type: ignore[arg-type]
                       else c_cmd(comp, "x86_64", lang, "O0", msrc, mdir / "out" / "m.s", "check"))
                rc, err, _ = run(cmd, mdir / "out", lang)
                if rc not in (0, 124) and noise.error_count(err) >= 1:
                    diags[comp] = noise.clean_diagnostic(err)
            res["mutations"].append({"kind": cand.kind, "line": cand.line, "before": cand.before, "after": cand.after,
                                     "text": cand.text, "diags": diags, "compiled_anyway": [c for c in comps if c not in diags]})
        return res
    finally:
        try:
            for p in work.rglob("*"):
                if p.is_dir():
                    os.chmod(p, 0o755)
        except OSError:
            pass
        shutil.rmtree(work, ignore_errors=True)


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--in", dest="inp", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--max-mutations", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    check_isolation()
    tools = {"gcc": bool(tool_path("gcc")), "clang": bool(tool_path("clang"))}
    rustc = rustc_real()
    print(json.dumps({"tools": tools, "rustc": rustc, "isolation": "unshare -rn + prlimit + timeout + env -i"}), file=sys.stderr)
    rows = [json.loads(ln) for ln in a.inp.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if any(r["lang"] == "rust" for r in rows) and not rustc:
        raise FarmError("rust units given but no rustc found")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with cf.ThreadPoolExecutor(max_workers=max(1, a.workers)) as ex, open(a.out, "w", encoding="utf-8") as fh:
        futs = [ex.submit(process_unit, r, rustc, tools, a.max_mutations, a.seed) for r in rows]
        for i, f in enumerate(futs, 1):
            fh.write(json.dumps(f.result(), ensure_ascii=False) + "\n")
            if i % 10 == 0:
                print(f"{i}/{len(rows)}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
