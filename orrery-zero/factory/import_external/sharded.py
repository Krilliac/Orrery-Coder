"""Sharded run of one source: Phase A per input shard (in parallel, on many machines), then one global Phase B / C.

The result is the one a single ``run`` over all shards produces, file for file (only the generation id differs, and the
report and manifest gain a ``sharded`` section). The only state Phase A carries from one row to the next is the in-run exact
dedup (``RunContext.run_k2``: the first row of the run with a K2 digest that ends KEEP wins, every later row with that
digest is dropped ``exact_dedup:dup_in_run``) and the set of repositories flagged by a decon hit. Every other gate judges a
row on its own. So each shard runs Phase A with its own ``run_k2`` (``gate_shard``), and ``merge_shards`` replays the
in-run dedup across shards in the order a single run reads them (shards sorted by their input path, then row order):

* a row that passed the exact-dedup gate in its shard (KEEP, QUARANTINE, or dropped by a later gate) whose K2 is held by a
  KEEP row of an earlier shard becomes ``exact_dedup:dup_in_run``, as in the single run, where it never reached the later
  gates; a row that the replay leaves alone keeps its shard verdict (its later gates do not depend on other rows);
* the counters of each such row are re-booked from its recorded gate outcomes (``_outcome_counters``);
* a decon hit of a row that became a duplicate no longer flags its repository;
* survivors, rejects and signatures are concatenated into one ``UnitJournal`` with global ``seq`` and dense ``sig_idx``,
  and ``runner.finish_run`` runs the unchanged Phase B (near duplicates within the import, problem and repo caps, decon
  repositories) and Phase C (writer, report, manifest) over it.

Only ``first_fail`` mode without sampling or ``--max-rows`` is sharded (both would be per-shard quotas, not global ones).

Shard output (``<work>/<shard>/out``): ``survivors.jsonl.gz``, ``rejects.jsonl.gz``, ``signatures.u32``, ``shard.json``
(identity, counters, units, adapter stats, canary report, sha256 of every file) and ``DONE`` (sha256 of shard.json), written
last. A shard without a valid ``DONE`` is redone; Phase A inside a shard also resumes per input unit (``UnitJournal``).

Ownership and threads: everything here runs on the calling thread; a worker process owns its gate setup (``GateSetup``) and
its shard directories. Two workers must not be given the same shard directory (the journal lock is not taken here; the
partition in ``assign`` is disjoint by construction).
"""
from __future__ import annotations

import gzip
import hashlib
import heapq
from collections import Counter
import json
import os
import shutil
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterator, Optional

import numpy as np

from . import EXIT_LOCK, EXIT_USAGE, RUN_ORDER, gate_bit, reuse
from .framework import GateChain, GateCounters, GateResult, Row, RowOutcome, Verdict, _GateStat
from .pipeline import GateConfig
from .runner import (Job, RunOptions, RunResult, _identity, finish_run, make_context, phase_a, preflight_problems)
from .spec import SourceSpec
from .state import GateOutDirLock, JOURNAL_VERSION, STAGE_FILES, UnitJournal
from .writer import cleanup_unpublished

SHARD_SCHEMA = "orrery-import-shard-v1"
DONE = "DONE"
SHARD_JSON = "shard.json"
OUT_FILES = ("survivors.jsonl.gz", "rejects.jsonl.gz", "signatures.u32")
SIG_BYTES = 128 * 4
_BEFORE_DEDUP = RUN_ORDER[:RUN_ORDER.index("exact_dedup")]
_BEFORE_DEDUP_MASK = sum(1 << gate_bit(g) for g in _BEFORE_DEDUP)
_DEDUP_BIT = gate_bit("exact_dedup")


class ShardError(RuntimeError):
    """A shard output is missing, incomplete, from another configuration, or inconsistent."""


def sharded_option_problems(cfg: GateConfig, opts: RunOptions) -> list[str]:
    """Options a sharded run cannot reproduce exactly (they are per-run quotas or a different chain mode)."""
    out = []
    if cfg.audit_all:
        out.append("--audit-all-gates (sharded runs are first_fail only)")
    if opts.sample_rows:
        out.append("--sample-rows (the sample quota is global)")
    if opts.max_rows is not None:
        out.append("--max-rows (a global row limit)")
    return out


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def _gzip_prefix(src: Path, size: int, dst: Path) -> None:
    """The first ``size`` bytes (the journal's committed part) of ``src`` -> deterministic gzip ``dst`` (mtime 0)."""
    tmp = dst.with_name(dst.name + ".tmp")
    with open(src, "rb") as fi, open(tmp, "wb") as raw, gzip.GzipFile(fileobj=raw, mode="wb", mtime=0, compresslevel=6) as gz:
        remaining = size
        while remaining > 0:
            chunk = fi.read(min(1 << 22, remaining))
            if not chunk:
                raise ShardError(f"{src} is shorter than its committed size {size}")
            gz.write(chunk)
            remaining -= len(chunk)
    os.replace(tmp, dst)


def shard_done(out_dir: Path) -> bool:
    """True when ``out_dir`` holds a complete shard output (DONE names shard.json, every listed file matches)."""
    try:
        verify_shard_output(out_dir)
        return True
    except ShardError:
        return False


def verify_shard_output(out_dir: Path) -> dict[str, Any]:
    out_dir = Path(out_dir)
    done, meta_p = out_dir / DONE, out_dir / SHARD_JSON
    if not done.is_file() or not meta_p.is_file():
        raise ShardError(f"{out_dir}: no {DONE} marker or {SHARD_JSON}")
    if done.read_text(encoding="utf-8").strip() != _sha256(meta_p):
        raise ShardError(f"{out_dir}: {DONE} does not match {SHARD_JSON}")
    meta = json.loads(meta_p.read_text(encoding="utf-8"))
    if meta.get("schema") != SHARD_SCHEMA:
        raise ShardError(f"{out_dir}: unknown shard schema {meta.get('schema')!r}")
    for name, want in meta["files"].items():
        p = out_dir / name
        if not p.is_file() or _sha256(p) != want:
            raise ShardError(f"{out_dir}: {name} is missing or does not match its sha256")
    return meta


@dataclass
class GateSetup:
    """Everything a worker loads once and reuses for every shard: the source, the gate configuration and options (with
    the v4 index, decon suite and parsers), the chain and the canary report. Not shared between processes."""
    spec: SourceSpec
    cfg: GateConfig
    opts: RunOptions
    chain: GateChain
    hasher: Any
    canary_report: dict[str, Any]
    mode: str = "first_fail"
    code_commit: str = ""  # commit of the code that gates (the job bundle's); recorded in shard.json, checked at merge
    # merge only: further commits whose shards the merge accepts besides ``code_commit`` (recorded in the report); every
    # other identity check stays strict. Never covers a shard that recorded no commit.
    allow_commits: tuple[str, ...] = ()


class _UnitSubset:
    """An adapter restricted to some of its units (a shard task covers some row groups of one input file); everything
    else is the wrapped adapter's."""

    def __init__(self, adapter: Any, units: list[str]):
        self._adapter, self._units = adapter, list(units)

    def units(self) -> list[str]:
        return list(self._units)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._adapter, name)


def unit_order(unit: str) -> tuple[str, int]:
    """(input file, row group) of a unit id ``<rel>#<n>``: the order in which a single run reads units."""
    rel, _, n = unit.rpartition("#")
    return rel, int(n) if n.isdigit() else -1


def adapter_stats(adapter_factory: Callable[[Path], Any], shard_input: Path, units: list[str]) -> dict[str, int]:
    """The adapter's counters over the shard's units from a fresh adapter (a resumed Phase A only saw part of them)."""
    ad = adapter_factory(shard_input)
    for unit in units:
        for _row in ad.rows(unit):
            pass
    return dict(getattr(ad, "stats", {}) or {})


def gate_shard(setup: GateSetup, adapter_factory: Callable[[Path], Any], shard_input: Path, shard_work: Path,
               *, units: Optional[list[str]] = None, log: Callable[[str], None] = lambda _m: None) -> dict[str, Any]:
    """Phase A over one shard: ``units`` (default: all) of the one input file in ``shard_input``. The file's path relative
    to that directory is the row-id prefix, as in a single run over all files side by side. Resumes a partial journal under
    ``shard_work/journal``; writes ``shard_work/out`` and returns its ``shard.json`` data. An already complete output is
    verified and returned as is."""
    out_dir = Path(shard_work) / "out"
    if shard_done(out_dir):
        return verify_shard_output(out_dir)
    problems = preflight_problems(setup.cfg, setup.opts) + sharded_option_problems(setup.cfg, setup.opts)
    if problems:
        raise ShardError("refusing to run: " + "; ".join(problems))
    adapter = adapter_factory(Path(shard_input))
    all_units = list(adapter.units())
    rels = sorted({unit_order(u)[0] for u in all_units})
    if len(rels) != 1:
        raise ShardError(f"{shard_input}: a shard must hold exactly one input file, found {rels}")
    mine = sorted(all_units if units is None else units, key=unit_order)
    if not mine or len(set(mine)) != len(mine) or not set(mine) <= set(all_units):
        raise ShardError(f"{shard_input}: units {mine[:3]} are empty, repeated or not units of {rels[0]}")
    job = Job(setup.spec, _UnitSubset(adapter, mine), Path(shard_work))
    ident = {**_identity(job, setup.cfg, setup.opts, setup.mode), "shard": rels[0], "shard_units": mine}
    jdir = Path(shard_work) / "journal"
    jdir.mkdir(parents=True, exist_ok=True)
    journal = UnitJournal(jdir, ident)
    t0 = time.time()
    counters = phase_a(job, setup.cfg, setup.opts, setup.chain, make_context(job, setup.cfg, setup.opts), setup.hasher,
                       journal, setup.mode)
    seconds = round(time.time() - t0, 1)
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True)
    sizes = journal.data["sizes"]
    _gzip_prefix(journal.stage / "survivors.jsonl", sizes["survivors.jsonl"], out_dir / "survivors.jsonl.gz")
    _gzip_prefix(journal.stage / "rejects.jsonl", sizes["rejects.jsonl"], out_dir / "rejects.jsonl.gz")
    with open(journal.stage / "signatures.u32", "rb") as fh:
        (out_dir / "signatures.u32").write_bytes(fh.read(sizes["signatures.u32"]))
    meta = {"schema": SHARD_SCHEMA, "shard": rels[0], "identity": ident, "units": journal.data["units"],
            "file_units": len(all_units), "counters": counters.to_json(), "rows_seen": journal.data["rows_seen"],
            "kept_sigs": journal.data["kept_sigs"], "extra": journal.data["extra"], "sizes": dict(sizes),
            "adapter_stats": adapter_stats(adapter_factory, shard_input, mine), "canaries": setup.canary_report,
            "phase_a_seconds": seconds, "code_commit": setup.code_commit,
            "files": {n: _sha256(out_dir / n) for n in OUT_FILES}}
    if meta["units"] != mine:
        raise ShardError(f"{shard_input}: Phase A committed units {meta['units'][:3]}... instead of {mine[:3]}...")
    reuse.atomic_write_json(out_dir / SHARD_JSON, meta)
    tmp_done = out_dir / (DONE + ".tmp")  # DONE appears complete or not at all (no torn marker after a crash)
    tmp_done.write_text(_sha256(out_dir / SHARD_JSON) + "\n", encoding="utf-8", newline="\n")
    os.replace(tmp_done, out_dir / DONE)
    shutil.rmtree(jdir, ignore_errors=True)  # the output is complete; the journal is no longer needed
    log(f"{rels[0]} {mine[0].rpartition('#')[2]}..{mine[-1].rpartition('#')[2]}: {meta['rows_seen']} rows, "
        f"{meta['kept_sigs']} kept in Phase A, {seconds}s")
    return meta


def plan_tasks(adapter: Any, max_rows: int) -> list[tuple[list[str], int]]:
    """Split the units of one input file into contiguous runs of at most ``max_rows`` rows (a unit larger than that is a
    task of its own) -> [(units, rows)]. Needs ``adapter.unit_rows(unit)``; without it the whole file is one task of
    unknown size (0)."""
    units = sorted(adapter.units(), key=unit_order)
    rows_of = getattr(adapter, "unit_rows", None)
    if not callable(rows_of):
        return [(units, 0)] if units else []
    out: list[tuple[list[str], int]] = []
    cur: list[str] = []
    n = 0
    for u in units:
        r = int(rows_of(u))
        if cur and n + r > max_rows:
            out.append((cur, n))
            cur, n = [], 0
        cur.append(u)
        n += r
    if cur:
        out.append((cur, n))
    return out


def task_name(shard: str, units: list[str]) -> str:
    """Directory / object name of a task: ``<shard>.u<first>-<last>`` (row-group numbers)."""
    first, last = unit_order(units[0])[1], unit_order(units[-1])[1]
    return f"{shard}.u{first:05d}-{last:05d}"


def planned_tasks(adapter_factory: Callable[[Path], Any], inputs_root: Path, task_rows: int
                  ) -> dict[str, tuple[str, list[str], int]]:
    """Every task of the input directories under ``inputs_root`` -> {task name: (input dir name, units, rows)}. The one
    place the plan is computed: ``gate-shards`` workers assign from it and Phase A records it (``plan-tasks``) for the merge."""
    tasks: dict[str, tuple[str, list[str], int]] = {}
    for d in sorted(p for p in Path(inputs_root).iterdir() if p.is_dir()):
        for units, rows in plan_tasks(adapter_factory(d), task_rows):
            tasks[task_name(d.name, units)] = (d.name, units, rows)
    return tasks


def assign(tasks: dict[str, int], worker: int, workers: int) -> list[str]:
    """Static, disjoint, size-balanced partition of ``{task name: size}``: tasks in descending size (then name) go to the
    worker with the smallest total so far (ties: lowest index). Every worker computes the same plan from the same input."""
    if workers < 1 or not 0 <= worker < workers:
        raise ValueError(f"worker {worker} of {workers}")
    load = [(0, w) for w in range(workers)]
    heapq.heapify(load)
    mine: list[str] = []
    for name, size in sorted(tasks.items(), key=lambda t: (-int(t[1]), t[0])):
        total, w = heapq.heappop(load)
        if w == worker:
            mine.append(name)
        heapq.heappush(load, (total + int(size), w))
    return sorted(mine)


# ------------------------------------------------------------------ merge


def _iter_gz_jsonl(p: Path) -> Iterator[dict[str, Any]]:
    with gzip.open(p, "rb") as fh:
        for line in fh:
            if line.strip():
                yield json.loads(line)


def _results_of(rec: dict[str, Any]) -> list[GateResult]:
    """The evaluated gate results of a recorded row, rebuilt from its bitmasks and non-KEEP reasons (first_fail mode)."""
    ev, ok = int(rec["gates_evaluated"]), int(rec["pass_bits"])
    bad = {g: (v, r) for g, v, r in rec.get("audit") or []}
    out = []
    for g in RUN_ORDER:
        b = gate_bit(g)
        if not (ev >> b) & 1:
            continue
        if (ok >> b) & 1:
            out.append(GateResult(g, Verdict.KEEP))
        elif g in bad:
            v, r = bad[g]
            out.append(GateResult(g, Verdict[v], r or None))
        else:
            raise ShardError(f"{rec['row_id']}: gate {g} evaluated, not passed, and no reason recorded")
    return out


def _outcome_counters(source: str, rec: dict[str, Any], results: list[GateResult], verdict: Verdict,
                      gate: Optional[str], reason: Optional[str]) -> GateCounters:
    c = GateCounters()
    row = Row(row_id=rec["row_id"], source=source, lang=rec["lang"], utf8_bytes_meta=int(rec["bytes"]))
    c.record(row, RowOutcome(verdict, reason, gate, results, 0, 0, []), "first_fail")
    return c


def _add(dst: GateCounters, src: GateCounters, sign: int) -> None:
    for key, o in src.rows.items():
        t = dst._row(*key)
        for k in ("rows_in", "kept", "kept_bytes", "quarantined_bytes", "dropped_bytes"):
            t[k] += sign * o[k]
        for k in ("quarantined", "dropped"):
            for r, n in o[k].items():
                t[k][r] += sign * n
    for key, o in src.gates.items():
        s = dst._gate(*key)
        s.seen += sign * o.seen
        s.passed += sign * o.passed
        s.dropped_bytes += sign * o.dropped_bytes
        s.would_fail += sign * o.would_fail
        for r, n in o.quarantined.items():
            s.quarantined[r] += sign * n
        for r, n in o.dropped.items():
            s.dropped[r] += sign * n


def _prune(c: GateCounters) -> None:
    """Drop zero entries left by re-booking, so the counters equal those a single run builds (it never writes a zero)."""
    for t in c.rows.values():
        for k in ("quarantined", "dropped"):
            for r in [r for r, n in t[k].items() if n == 0]:
                del t[k][r]
    for key in list(c.gates):
        s: _GateStat = c.gates[key]
        for d in (s.quarantined, s.dropped):
            for r in [r for r, n in d.items() if n == 0]:
                del d[r]
        if s.seen == 0:
            if s.passed or s.dropped_bytes or s.would_fail or s.quarantined or s.dropped:
                raise ShardError(f"counter re-booking left gate {key} with no rows seen but non-zero counts")
            del c.gates[key]
    for t in c.rows.values():
        for k, v in t.items():
            if isinstance(v, int) and v < 0:
                raise ShardError(f"counter re-booking went negative: {k}")


def _rows_in_order(shard_dir: Path) -> Iterator[tuple[str, dict[str, Any]]]:
    """('s', survivor) / ('r', reject) records of one shard in row order (both files are already in ``seq`` order)."""
    def tagged(kind: str, name: str) -> Iterator[tuple[int, str, dict[str, Any]]]:
        last = -1
        for rec in _iter_gz_jsonl(shard_dir / name):
            if "seq" not in rec:
                raise ShardError(f"{shard_dir}/{name}: records carry no seq (written by an older gate)")
            if rec["seq"] <= last:
                raise ShardError(f"{shard_dir}/{name}: seq not increasing at {rec['row_id']}")
            last = rec["seq"]
            yield rec["seq"], kind, rec
    for _seq, kind, rec in heapq.merge(tagged("s", "survivors.jsonl.gz"), tagged("r", "rejects.jsonl.gz"),
                                       key=lambda t: t[0]):
        yield kind, rec


def _passed_dedup(rec: dict[str, Any]) -> bool:
    return bool((int(rec["pass_bits"]) >> _DEDUP_BIT) & 1)


def plan_cross_shard_dups(shard_dirs: list[Path]) -> dict[int, set[int]]:
    """Replay of the in-run exact dedup across shards, in shard order. Returns ``{shard index: {seq of every row that a
    single run drops as exact_dedup:dup_in_run but its shard did not}}``. Holds one entry per K2 digest of a KEEP row."""
    held: set[bytes] = set()
    out: dict[int, set[int]] = {}
    for si, d in enumerate(shard_dirs):
        mine: set[int] = set()
        new_held: list[bytes] = []
        for kind, rec in _rows_in_order(d):
            if kind == "r" and rec.get("k2") is None:
                continue  # dropped before or at the exact-dedup gate: no K2 entered the run state
            if not _passed_dedup(rec):
                continue
            k2h = rec["upstream"].get("k2") if kind == "s" else rec["k2"]
            if not k2h:
                continue
            digest = bytes.fromhex(k2h)
            if digest in held:
                mine.add(int(rec["seq"]))
            elif kind == "s" and rec["verdict"] == int(Verdict.KEEP):
                new_held.append(digest)  # the shard's own run_k2 already dropped any later copy inside this shard
        held.update(new_held)
        if mine:
            out[si] = mine
    return out


def _dup_reject(rec: dict[str, Any], seq: int) -> dict[str, Any]:
    """The reject record a single run writes for a row its exact-dedup gate drops as dup_in_run."""
    return {"row_id": rec["row_id"], "lang": rec["lang"], "gate": "exact_dedup", "reason": "dup_in_run",
            "bytes": rec["bytes"], "pass_bits": int(rec["pass_bits"]) & _BEFORE_DEDUP_MASK, "seq": seq}


def build_merged_journal(spec: SourceSpec, shard_dirs: list[Path], metas: list[dict[str, Any]], merge_dir: Path,
                         identity: dict[str, Any]) -> tuple[UnitJournal, GateCounters, int]:
    """One ``UnitJournal`` equal to the one a single run over every shard leaves after Phase A. Returns (journal,
    counters, number of cross-shard duplicates)."""
    dups = plan_cross_shard_dups(shard_dirs)
    stage = Path(merge_dir) / "stage"
    if Path(merge_dir).exists():
        shutil.rmtree(merge_dir)
    stage.mkdir(parents=True)
    counters = GateCounters()
    decon_repos: set[str] = set()
    units: list[str] = []
    seq_base = 0
    sig_out = 0
    n_dups = 0
    with open(stage / "survivors.jsonl", "wb") as fs, open(stage / "rejects.jsonl", "wb") as fr, \
            open(stage / "signatures.u32", "wb") as fg:
        for si, (d, meta) in enumerate(zip(shard_dirs, metas)):
            redo = dups.get(si, set())
            counters.merge(GateCounters.from_json(meta["counters"]))
            sigs = np.frombuffer((d / "signatures.u32").read_bytes(), dtype=np.uint32).reshape(-1, 128)
            if len(sigs) != int(meta["kept_sigs"]):
                raise ShardError(f"{d}: {len(sigs)} signatures but shard.json says {meta['kept_sigs']}")
            flagged_all: set[str] = set()  # every repository the shard flagged, for the consistency check
            for kind, rec in _rows_in_order(d):
                seq = int(rec["seq"])
                gseq = seq_base + seq
                if kind == "r" and rec.get("decon_repo"):
                    flagged_all.add(rec["decon_repo"])
                if seq in redo:
                    n_dups += 1
                    results = _results_of(rec)
                    old = _outcome_counters(spec.name, rec, results, Verdict(int(rec["verdict"])) if kind == "s"
                                            else Verdict.DROP, rec["gate"], rec["reason"])
                    kept = [r for r in results if r.gate in _BEFORE_DEDUP]
                    new = _outcome_counters(spec.name, rec, kept + [GateResult("exact_dedup", Verdict.DROP, "dup_in_run")],
                                            Verdict.DROP, "exact_dedup", "dup_in_run")
                    _add(counters, old, -1)
                    _add(counters, new, +1)
                    fr.write((json.dumps(_dup_reject(rec, gseq), sort_keys=True) + "\n").encode("utf-8"))
                    continue
                rec["seq"] = gseq
                if kind == "r":
                    if rec.get("decon_repo"):  # a row that became a duplicate (above) never reached the decon gate
                        decon_repos.add(rec["decon_repo"])
                    fr.write((json.dumps(rec, sort_keys=True) + "\n").encode("utf-8"))
                    continue
                if rec["sig_idx"] is not None:
                    fg.write(sigs[int(rec["sig_idx"])].tobytes())
                    rec["sig_idx"] = sig_out
                    sig_out += 1
                fs.write((json.dumps(rec, sort_keys=True, default=str) + "\n").encode("utf-8"))
            if flagged_all != set(meta["extra"].get("decon_repos", [])):
                raise ShardError(f"{d}: the decon repositories of its rejects differ from shard.json")
            units.extend(meta["units"])
            seq_base += int(meta["rows_seen"])
        sizes = {"survivors.jsonl": fs.tell(), "rejects.jsonl": fr.tell(), "signatures.u32": fg.tell()}
    _prune(counters)
    counters.invariant()
    data = {"version": JOURNAL_VERSION, "identity": identity, "units": units, "sizes": sizes, "counters": counters.to_json(),
            "rows_seen": seq_base, "kept_sigs": sig_out,
            "extra": {"sample_counts": {}, "decon_repos": sorted(decon_repos)}, "phase_a_done": True}
    if set(sizes) != set(STAGE_FILES):  # the journal format changed under this module
        raise ShardError(f"merged journal files {sorted(sizes)} differ from the journal's {sorted(STAGE_FILES)}")
    reuse.atomic_write_json(Path(merge_dir) / "state.json", data)
    return UnitJournal(Path(merge_dir), identity), counters, n_dups


def merge_shards(setup: GateSetup, layout_adapter: Any, shards_root: Path, shard_names: list[str], out_root: Path,
                 merge_dir: Path, *, log: Callable[[str], None] = lambda _m: None) -> RunResult:
    """Global Phase B / C over complete shard outputs ``<shards_root>/<name>/`` (``shard.json``, ``DONE``, ...). Every
    name in ``shard_names`` must be present and complete and gated under this run's identity; the family is published
    under ``out_root`` exactly as ``run`` would publish it."""
    problems = preflight_problems(setup.cfg, setup.opts) + sharded_option_problems(setup.cfg, setup.opts)
    if problems:
        return RunResult(EXIT_USAGE, "refusing to run: " + "; ".join(problems))
    if not shard_names or len(set(shard_names)) != len(shard_names):
        return RunResult(EXIT_USAGE, "the shard list is empty or names a shard twice")
    job = Job(setup.spec, layout_adapter, Path(out_root))
    base_ident = _identity(job, setup.cfg, setup.opts, setup.mode)
    metas: list[dict[str, Any]] = []
    missing: list[str] = []
    for name in shard_names:
        try:
            metas.append(verify_shard_output(Path(shards_root) / name))
        except ShardError as exc:
            missing.append(f"{name} ({exc})")
    if missing:
        return RunResult(EXIT_USAGE, f"{len(missing)} shard(s) missing or incomplete, first: {missing[:3]}")
    for name, meta in zip(shard_names, metas):
        want = {**base_ident, "shard": meta["shard"], "shard_units": meta["units"]}
        if meta["identity"] != want:
            diff = sorted(k for k in set(want) | set(meta["identity"]) if want.get(k) != meta["identity"].get(k))
            return RunResult(EXIT_USAGE, f"shard {name} was gated under another identity (differs in {diff})")
        if setup.code_commit and meta.get("code_commit") not in {setup.code_commit, *setup.allow_commits}:
            return RunResult(EXIT_USAGE, f"shard {name} was gated by code commit {meta.get('code_commit') or '(none)'}, "
                                         f"this merge runs {setup.code_commit}"
                                         + (f" and accepts {sorted(setup.allow_commits)}" if setup.allow_commits else ""))
        if meta["canaries"].get("survivors"):
            return RunResult(EXIT_USAGE, f"shard {name}: canaries survived {meta['canaries']['survivors']}")
    # every unit of every input file exactly once (a file may be split over several shards by row group)
    covered: dict[str, list[str]] = {}
    totals: dict[str, int] = {}
    for meta in metas:
        covered.setdefault(meta["shard"], []).extend(meta["units"])
        if totals.setdefault(meta["shard"], int(meta["file_units"])) != int(meta["file_units"]):
            return RunResult(EXIT_USAGE, f"{meta['shard']}: shards disagree on its number of units")
    for rel, us in covered.items():
        if len(us) != len(set(us)) or len(us) != totals[rel]:
            return RunResult(EXIT_USAGE, f"{rel}: shards cover {len(set(us))} distinct of {totals[rel]} units "
                                         f"({len(us) - len(set(us))} repeated)")
    rels = sorted(covered)
    # the order a single run reads them: input files in sorted path order, then row groups
    order = sorted(range(len(metas)), key=lambda i: unit_order(metas[i]["units"][0]))
    dirs = [Path(shards_root) / shard_names[i] for i in order]
    metas = [metas[i] for i in order]
    family_dir = job.family_dir
    family_dir.mkdir(parents=True, exist_ok=True)
    try:
        lock = GateOutDirLock(family_dir)
        lock.__enter__()
    except Exception as exc:  # LockError / LockSetupError
        return RunResult(EXIT_LOCK, f"{setup.spec.name}: {exc}")
    try:
        cleanup_unpublished(family_dir)
        t0 = time.time()
        journal, counters, n_dups = build_merged_journal(setup.spec, dirs, metas, Path(merge_dir), base_ident)
        log(f"merged {len(dirs)} shards: {journal.data['rows_seen']} rows, {journal.data['kept_sigs']} kept before Phase B, "
            f"{n_dups} cross-shard exact duplicates ({round(time.time() - t0, 1)}s)")
        stats: dict[str, int] = {}
        for m in metas:
            for k, v in (m.get("adapter_stats") or {}).items():
                stats[k] = stats.get(k, 0) + int(v)
        listing = "\n".join(rels) + "\n"
        extra = {setup.spec.name: {"sharded": {
            "shards": len(dirs), "input_files": len(rels), "input_layout": (layout_adapter.identity() or {}).get("input_layout", "default")
            if callable(getattr(layout_adapter, "identity", None)) else "default",
            "code_commit": setup.code_commit, "allowed_code_commits": sorted(set(setup.allow_commits)),
            "shards_by_code_commit": dict(sorted(Counter(str(m.get("code_commit") or "") for m in metas).items())),
            "cross_shard_exact_dups": n_dups, "shard_list_sha256": hashlib.sha256(listing.encode("utf-8")).hexdigest(),
            "adapter_stats": dict(sorted(stats.items())),
            "phase_a_seconds_total": round(sum(float(m.get("phase_a_seconds", 0)) for m in metas), 1)}}}
        entries = [{"job": job, "spec": setup.spec, "journal": journal, "counters": counters}]
        return finish_run(entries, setup.cfg, setup.opts, setup.mode, {setup.spec.name: setup.canary_report},
                          report_extra=extra)
    finally:
        lock.__exit__(None, None, None)
