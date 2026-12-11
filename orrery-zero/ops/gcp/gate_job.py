#!/usr/bin/env python3
"""Glue for the Stage 2 full import gate on Google Cloud (design: orrery-zero/factory/import_external/docs/gcp_full_gate.md).

No gcloud calls and no network here: gate_vm_startup.sh moves the files; this script decides and verifies.

  pack        (owner's machine) build the job bundle from a committed checkout plus every eval / exclusion file the gate
              opens, found by running the gate's own ``canary`` command under an audit hook
  verify      (VM) check an unpacked bundle against its BUNDLE.json
  env         (VM) shell exports that point the gate's data roots at the unpacked bundle
  vm-files    (VM) this VM's prefiltered input files: size-balanced over the VMs by the prefilter's kept-file counts
  verify-shards (VM) which of a list of task directories hold a complete, intact Phase A output (restored from the bucket)
  plan-tasks  (Phase A VM) this VM's planned task names (the workers' own plan), uploaded to <run>/plan/<vm>.txt
  shard-list  (merge VM) the merge's shard list from the listing of Phase A DONE markers; refuses an input file without a
              single finished task and, with --planned-tasks, any planned task without a DONE marker
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import shutil
import site
import subprocess
import sys
import sysconfig
import tarfile
import tempfile
from pathlib import Path
from typing import Any, Iterable, Optional

BUNDLE_SCHEMA = "orrery-gate-bundle-v1"
BUNDLE_JSON = "BUNDLE.json"
BUNDLE_TAR = "gate_bundle.tar.gz"
REPO = Path(__file__).resolve().parents[3]
FACTORY = REPO / "orrery-zero" / "factory"
# data roots of the gate: environment variable -> bundle directory name. ORRERY_WORK_ROOT feeds the historical exclusion
# registry (orrery-round12/corpus/exclusions.py); the other three are the eval freeze's roots (decon._resolve).
ROOT_ENVS = {"ORRERY_PUBLIC_EVAL_ROOT": "evalsets", "ORRERY_EVAL_SCRATCH_ROOT": "scratch",
             "ORRERY_EVAL_WORK_ROOT": "evalwork", "ORRERY_WORK_ROOT": "workroot"}


class JobError(RuntimeError):
    pass


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _under(p: Path, root: Path) -> bool:
    try:
        p.relative_to(root)
        return True
    except ValueError:
        return False


def _git(*args: str) -> bytes:
    return subprocess.run(["git", "-C", str(REPO), *args], check=True, capture_output=True).stdout


# ------------------------------------------------------------------ pack


def _opened_files(gate_args: list[str]) -> tuple[set[Path], int]:
    """Runs ``run_import_gate.py <gate_args>`` in this process with an audit hook and returns every regular file it opened
    (and the gate's exit code). The hook only records; it never blocks."""
    seen: set[str] = set()

    def hook(event: str, args: tuple[Any, ...]) -> None:
        if event == "open" and args and isinstance(args[0], (str, bytes, os.PathLike)):
            seen.add(os.fsdecode(args[0]))
    sys.addaudithook(hook)  # cannot be removed again: pack is a one-shot process
    if str(FACTORY) not in sys.path:
        sys.path.insert(0, str(FACTORY))
    from import_external.cli import main  # noqa: E402  (after the hook, so module-level opens are seen too)
    code = main(gate_args)
    files = set()
    for s in seen:
        p = Path(s)
        if not p.is_absolute():
            p = Path.cwd() / p
        if p.is_file():
            files.add(p.resolve())
    return files, code


def _third_party(prefixes: Iterable[Path]) -> dict[str, str]:
    """Distributions (name -> version) of the third-party modules loaded in this process."""
    import importlib.metadata as md
    owners = md.packages_distributions()
    out: dict[str, str] = {}
    for name, mod in list(sys.modules.items()):
        f = getattr(mod, "__file__", None)
        if "." in name or not f or not any(_under(Path(f).resolve(), p) for p in prefixes):
            continue
        for dist in owners.get(name, []):
            try:
                out[dist] = md.version(dist)
            except md.PackageNotFoundError:
                pass
    return dict(sorted(out.items(), key=lambda kv: kv[0].lower()))


def _arg(gate_args: list[str], flag: str) -> Optional[str]:
    for i, a in enumerate(gate_args):
        if a == flag and i + 1 < len(gate_args):
            return gate_args[i + 1]
        if a.startswith(flag + "="):
            return a.split("=", 1)[1]
    return None


def cmd_pack(a: argparse.Namespace) -> int:
    gate_args = list(a.gate_args)
    if gate_args[:1] == ["--"]:
        gate_args = gate_args[1:]
    if gate_args[:1] != ["canary"]:
        raise JobError("pass the gate's canary command after --: -- canary --source ... --input ... --eval-freeze ...")
    for flag in ("--eval-freeze", "--v4-index", "--input", "--revision", "--source"):
        if not _arg(gate_args, flag):
            raise JobError(f"the canary command needs {flag}")
    if _git("status", "--porcelain", "--untracked-files=no").strip() and not a.allow_dirty:
        raise JobError("the checkout has uncommitted changes to tracked files: commit first (the VMs run the commit)")
    out = Path(a.out)
    if out.exists() and any(out.iterdir()):
        raise JobError(f"{out} is not empty")
    commit = _git("rev-parse", "HEAD").decode().strip()
    freeze_path = Path(_arg(gate_args, "--eval-freeze")).resolve()
    v4_dir = Path(_arg(gate_args, "--v4-index")).resolve()
    input_dir = Path(_arg(gate_args, "--input")).resolve()
    roots: dict[str, Path] = {}  # bundle directory name -> local directory (two variables naming one directory share it)
    env_root: dict[str, str] = {}
    for env, name in ROOT_ENVS.items():
        if os.environ.get(env):
            d = Path(os.environ[env]).resolve()
            name = next((n for n, r in roots.items() if r == d), name)
            roots[name] = d
            env_root[env] = name
    if "ORRERY_WORK_ROOT" not in env_root:
        raise JobError("set ORRERY_WORK_ROOT to the workspace holding the historical exclusion manifests: without it the "
                       "VMs would run with whatever the repo layout resolves to")

    opened, code = _opened_files(gate_args)
    if code != 0:
        raise JobError(f"the canary command failed (exit {code}): the bundle would not reproduce a working gate")
    py_prefixes = {Path(p).resolve() for p in (sys.prefix, sys.base_prefix, sys.exec_prefix, sysconfig.get_paths()["stdlib"],
                                               *site.getsitepackages(), site.getusersitepackages()) if p}
    tracked = set(_git("ls-files", "-z").decode("utf-8").split("\0"))
    repo = REPO.resolve()
    by_root: dict[str, dict[str, Path]] = {}
    overlay: dict[str, Path] = {}
    foreign: list[str] = []
    ignored = {"freeze": 0, "v4": 0, "input": 0, "python": 0, "git": 0, "bytecode": 0}
    for p in sorted(opened):
        if p == freeze_path:
            ignored["freeze"] += 1
            continue
        if _under(p, v4_dir):
            ignored["v4"] += 1  # uploaded separately; V4Index verifies every file against its manifest on load
            continue
        if _under(p, input_dir):
            ignored["input"] += 1
            continue
        # the longest matching data root wins (roots may nest); the repo counts as a root too
        cands = [(len(r.parts), n, r) for n, r in roots.items() if _under(p, r)]
        if _under(p, repo):
            cands.append((len(repo.parts), "", repo))
        if cands:
            _n, name, r = max(cands)
            rel = p.relative_to(r).as_posix()
            if name == "":
                if rel.startswith(".git/"):
                    ignored["git"] += 1
                elif "__pycache__/" in rel or rel.endswith((".pyc", ".pyo")):
                    ignored["bytecode"] += 1  # compiled by the packing run itself; the VM compiles its own
                elif rel not in tracked:
                    overlay[rel] = p  # opened but untracked: git archive would not carry it
                continue
            by_root.setdefault(name, {})[rel] = p
            continue
        if any(_under(p, pp) for pp in py_prefixes):
            ignored["python"] += 1
            continue
        foreign.append(str(p))
    if foreign:
        raise JobError(f"the gate opened {len(foreign)} file(s) outside every known root (set the matching ORRERY_* "
                       f"variable or move them): {foreign[:10]}")

    with tempfile.TemporaryDirectory() as td:
        stage = Path(td) / "bundle"
        (stage / "code").mkdir(parents=True)
        with tarfile.open(fileobj=io.BytesIO(_git("archive", "--format=tar", commit))) as tf:
            tf.extractall(stage / "code", filter="data")
        for rel, p in overlay.items():
            dst = stage / "code" / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(p, dst)
        for name, files in by_root.items():
            for rel, p in files.items():
                dst = stage / "roots" / name / rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(p, dst)
        shutil.copy2(freeze_path, stage / "eval_freeze.json")
        files = {q.relative_to(stage).as_posix(): _sha256(q) for q in sorted(stage.rglob("*")) if q.is_file()}
        freeze = json.loads(freeze_path.read_text(encoding="utf-8"))
        v4_manifest = v4_dir / "V4-INDEX-MANIFEST.json"
        meta = {
            "schema": BUNDLE_SCHEMA, "commit": commit, "dirty_tracked_files": bool(a.allow_dirty),
            "source": _arg(gate_args, "--source"), "revision": _arg(gate_args, "--revision"),
            "input_layout": _arg(gate_args, "--input-layout") or "default",
            "eval_freeze_sha256": freeze["eval_freeze_sha256"], "stand_in": freeze.get("stand_in") or {},
            "v4_index_manifest_sha256": _sha256(v4_manifest) if v4_manifest.is_file() else None,
            "roots": dict(sorted(env_root.items())),
            "root_files": {n: len(f) for n, f in sorted(by_root.items())}, "code_overlay": sorted(overlay),
            "opened_ignored": ignored, "python": sys.version.split()[0], "third_party": _third_party(py_prefixes),
            "files": files,
        }
        for name in env_root.values():
            (stage / "roots" / name).mkdir(parents=True, exist_ok=True)  # every exported root exists (resolve_work_root)
        (stage / BUNDLE_JSON).write_text(json.dumps(meta, indent=1, sort_keys=True) + "\n", encoding="utf-8")
        out.mkdir(parents=True, exist_ok=True)
        with tarfile.open(out / BUNDLE_TAR, "w:gz") as tf:
            tf.add(stage, arcname="bundle")
        shutil.copy2(stage / BUNDLE_JSON, out / BUNDLE_JSON)
    print(json.dumps({k: meta[k] for k in ("commit", "eval_freeze_sha256", "v4_index_manifest_sha256", "root_files",
                                           "code_overlay", "opened_ignored")}, indent=1, sort_keys=True))
    print(f"files: {len(files)}; bundle: {out / BUNDLE_TAR} ({(out / BUNDLE_TAR).stat().st_size} bytes)")
    return 0


# ------------------------------------------------------------------ VM side


def _bundle_meta(bundle: Path) -> dict[str, Any]:
    meta = json.loads((bundle / BUNDLE_JSON).read_text(encoding="utf-8"))
    if meta.get("schema") != BUNDLE_SCHEMA:
        raise JobError(f"{bundle}: schema {meta.get('schema')!r}")
    return meta


def cmd_verify(a: argparse.Namespace) -> int:
    bundle = Path(a.bundle)
    meta = _bundle_meta(bundle)
    bad = [rel for rel, sha in meta["files"].items() if not (bundle / rel).is_file() or _sha256(bundle / rel) != sha]
    if bad:
        raise JobError(f"{len(bad)} bundle file(s) missing or changed: {bad[:5]}")
    if a.v4_index:
        want = meta.get("v4_index_manifest_sha256")
        got = _sha256(Path(a.v4_index) / "V4-INDEX-MANIFEST.json")
        if want != got:
            raise JobError(f"v4 index manifest sha256 {got} is not the packed {want}")
    print(f"bundle ok: commit {meta['commit']}, {len(meta['files'])} files, freeze {meta['eval_freeze_sha256'][:12]}")
    return 0


def cmd_env(a: argparse.Namespace) -> int:
    bundle = Path(a.bundle).resolve()
    meta = _bundle_meta(bundle)
    for env, name in sorted(meta["roots"].items()):
        print(f"export {env}='{bundle / 'roots' / name}'")
    return 0


def _prefilter_sizes(stats: Path) -> dict[str, int]:
    sizes: dict[str, int] = {}
    errors = []
    for line in stats.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if "error" in r:
            errors.append(r.get("shard"))
            continue
        if r["shard"] in sizes:
            raise JobError(f"{stats}: shard {r['shard']} listed twice")
        sizes[r["shard"]] = int(r["kept_files"])
    if errors:
        raise JobError(f"{stats}: {len(errors)} prefilter shard(s) failed, first {errors[:3]}: rerun the prefilter first")
    return sizes


def cmd_vm_files(a: argparse.Namespace) -> int:
    if str(FACTORY) not in sys.path:
        sys.path.insert(0, str(FACTORY))
    from import_external.sharded import assign
    sizes = _prefilter_sizes(Path(a.stats))
    if a.expect and len(sizes) != a.expect:
        raise JobError(f"{a.stats}: {len(sizes)} shards, expected {a.expect}")
    for name in assign(sizes, a.vm, a.vms):
        print(name)
    return 0


def cmd_plan_tasks(a: argparse.Namespace) -> int:
    """(Phase A VM, before any worker starts) this VM's planned task names, sorted, one per line: the same ``planned_tasks``
    call, ``--task-rows`` and inputs as the ``gate-shards`` workers. Byte-identical on every rerun."""
    if str(FACTORY) not in sys.path:
        sys.path.insert(0, str(FACTORY))
    from import_external.cli import SOURCES_DIR, make_adapter
    from import_external.sharded import planned_tasks
    from import_external.spec import load_source
    from import_external.spec import SpecError
    try:
        spec = load_source(SOURCES_DIR / f"{a.source}.json", revision=a.revision)
    except (SpecError, OSError) as exc:
        raise JobError(f"cannot load source {a.source}: {exc}") from exc
    names = sorted(planned_tasks(lambda d: make_adapter(spec, d, a.input_layout), Path(a.inputs_root), a.task_rows))
    if not names:
        raise JobError(f"{a.inputs_root}: no tasks planned")
    Path(a.out).write_text("".join(n + "\n" for n in names), encoding="utf-8", newline="\n")
    print(f"{len(names)} planned tasks -> {a.out}")
    return 0


def cmd_shard_list(a: argparse.Namespace) -> int:
    sizes = _prefilter_sizes(Path(a.stats))
    tasks: dict[str, list[str]] = {}
    for line in Path(a.done_listing).read_text(encoding="utf-8").splitlines():
        line = line.strip().rstrip("/")
        if not line:
            continue
        parts = line.split("/")
        if len(parts) < 3 or parts[-1] != "DONE" or parts[-2] != "out":
            raise JobError(f"not a Phase A DONE marker: {line}")
        task = parts[-3]
        stem = task.rsplit(".u", 1)[0]
        if stem not in sizes:
            raise JobError(f"task {task} belongs to no prefiltered input file")
        tasks.setdefault(stem, []).append(task)
    missing = sorted(set(sizes) - set(tasks))
    if missing:
        raise JobError(f"{len(missing)} input file(s) without any finished task, first {missing[:3]}: Phase A is not done")
    if getattr(a, "planned_tasks", None):
        # The planned task names (one per line; the names ``plan_tasks`` + ``task_name`` give, e.g. from the
        # workers' ``worker W/N`` plan) must all have a DONE marker: a file with 2 of its 3 tasks done fails here.
        planned = {ln.strip() for ln in Path(a.planned_tasks).read_text(encoding="utf-8").splitlines() if ln.strip()}
        if not planned:
            raise JobError(f"{a.planned_tasks}: no planned tasks listed")
        unplanned_files = sorted(set(sizes) - {t.rsplit(".u", 1)[0] for t in planned})
        if unplanned_files:  # a Phase A VM's plan file is missing
            raise JobError(f"{len(unplanned_files)} input file(s) have no planned task, first {unplanned_files[:3]}: "
                           f"a Phase A plan is missing")
        done = {t for ts in tasks.values() for t in ts}
        unplanned = sorted(done - planned)
        if unplanned:
            raise JobError(f"{len(unplanned)} finished task(s) not in the planned list, first {unplanned[:3]}")
        absent = sorted(planned - done)
        if absent:
            raise JobError(f"{len(absent)} of {len(planned)} planned task(s) have no DONE marker, first {absent[:5]}: "
                           f"Phase A is not done")
    names = sorted(f"{t}/out" for ts in tasks.values() for t in ts)
    Path(a.out).write_text("".join(n + "\n" for n in names), encoding="utf-8", newline="\n")
    print(f"{len(names)} tasks over {len(tasks)} input files -> {a.out}")
    return 0


def cmd_verify_shards(a: argparse.Namespace) -> int:
    """Prints the names (from --tasks) whose ``<root>/<name>/out`` is a complete Phase A output (DONE matches shard.json and
    every file matches its sha256); the others go to stderr with the reason. One process for any number of tasks."""
    if str(FACTORY) not in sys.path:
        sys.path.insert(0, str(FACTORY))
    from import_external.sharded import ShardError, verify_shard_output
    for line in Path(a.tasks).read_text(encoding="utf-8").splitlines():
        name = line.strip()
        if not name:
            continue
        try:
            verify_shard_output(Path(a.root) / name / "out")
            print(name)
        except (ShardError, OSError, ValueError, KeyError) as exc:
            print(f"not verified: {name}: {exc}", file=sys.stderr)
    return 0


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("pack")
    p.add_argument("--out", required=True, help="empty or new directory for gate_bundle.tar.gz and BUNDLE.json")
    p.add_argument("--allow-dirty", action="store_true", help="pack although tracked files differ from HEAD (rehearsal only)")
    p.add_argument("gate_args", nargs=argparse.REMAINDER, help="-- canary --source ... (the gate's own arguments)")
    p = sub.add_parser("verify")
    p.add_argument("--bundle", required=True)
    p.add_argument("--v4-index", help="also check the v4 index manifest is the packed one")
    p = sub.add_parser("env")
    p.add_argument("--bundle", required=True)
    p = sub.add_parser("vm-files")
    p.add_argument("--stats", required=True, help="the prefilter's stats.jsonl")
    p.add_argument("--vm", type=int, required=True)
    p.add_argument("--vms", type=int, required=True)
    p.add_argument("--expect", type=int, default=0, help="refuse unless the prefilter lists exactly this many shards")
    p = sub.add_parser("verify-shards")
    p.add_argument("--root", required=True, help="directory of task directories <name>/out")
    p.add_argument("--tasks", required=True, help="file with one task name per line")
    p = sub.add_parser("plan-tasks")
    p.add_argument("--inputs-root", required=True)
    p.add_argument("--task-rows", type=int, required=True)
    p.add_argument("--source", required=True)
    p.add_argument("--revision", required=True)
    p.add_argument("--input-layout", required=True)
    p.add_argument("--out", required=True)
    p = sub.add_parser("shard-list")
    p.add_argument("--stats", required=True)
    p.add_argument("--done-listing", required=True, help="output of: gcloud storage ls 'gs://B/RUN/phase_a/*/out/DONE'")
    p.add_argument("--planned-tasks", help="file with one planned task name per line (shard.uAAAAA-BBBBB); when given, "
                                           "every one of them must have finished, not just one task per input file")
    p.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    try:
        return {"pack": cmd_pack, "verify": cmd_verify, "env": cmd_env, "vm-files": cmd_vm_files,
                "shard-list": cmd_shard_list, "plan-tasks": cmd_plan_tasks, "verify-shards": cmd_verify_shards}[a.cmd](a)
    except JobError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
