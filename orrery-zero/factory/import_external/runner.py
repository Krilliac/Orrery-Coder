"""Run driver: canaries, Phase A (streaming, resumable), Phase B (global dedup/caps), Phase C (write + publish)."""
from __future__ import annotations

import hashlib
import itertools
import json
import math
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Optional

import numpy as np

from . import (EXIT_ANOMALY, EXIT_CANARY_SURVIVED, EXIT_EVAL_FREEZE, EXIT_LOCK, EXIT_OK, EXIT_USAGE, GATE_IDS,
               GATE_VERSION, gate_bit, reuse)
from .canary import CanarySurvived, CanaryUnavailable, canary_rows, decon_canaries, run_canaries, runtime_canaries
from .caps import apply_problem_cap, repo_cap_drops
from .dates import DateResolver, build_default_date_resolver
from .dedup import SortedDigestIndex, V4Index, calibrate_near_dup_pairs, canon_repo, row_signature
from .decon import DeconSuite
from .framework import GateChain, GateCounters, Row, RunContext, Verdict, find_anomalies
from .intake import SchemaError
from .langscope import canonical_from_label, canonical_from_path
from .minhash import DEFAULT_SEED, LSHBandIndex, MinHasher, best_match, cluster_pairs
from .parsing import ParserRegistry
from .pipeline import GateConfig, build_chain
from .provenance import text_sha256
from .spec import SourceSpec
from .state import GateOutDirLock, StateError, UnitJournal
from .writer import FamilyWriter, WriterError, cleanup_unpublished, publish_manifest

MINHASH_BYTES = 128 * 4

# Gates a published (KEEP) row must have evaluated. prefetch_dedup only applies to pointer rows and meta_size needs a
# size from metadata or text; every other gate always judges a row that has text. A row that reaches publication
# without the bit of one of these gates (gate disabled, index missing, skipped) is a protection that did not run.
OPTIONAL_PUBLISH_GATES = frozenset({"prefetch_dedup", "meta_size"})
REQUIRED_PUBLISH_GATES: tuple[str, ...] = tuple(g for g in GATE_IDS if g not in OPTIONAL_PUBLISH_GATES)
REQUIRED_PUBLISH_MASK = sum(1 << gate_bit(g) for g in REQUIRED_PUBLISH_GATES)


def missing_required_gates(gates_evaluated: int, pass_bits: int) -> list[str]:
    return [g for g in REQUIRED_PUBLISH_GATES
            if not ((gates_evaluated >> gate_bit(g)) & 1 and (pass_bits >> gate_bit(g)) & 1)]


@dataclass
class Job:
    spec: SourceSpec
    adapter: Any
    out_root: Path

    @property
    def family_dir(self) -> Path:
        return Path(self.out_root) / self.spec.family.value / self.spec.name / GATE_VERSION


@dataclass
class RunOptions:
    seed: int = 1337
    sample_rows: Optional[int] = None
    sample_rate: Optional[float] = None   # None: derived from the adapter's row estimate (see effective_sample_rate)
    max_rows: Optional[int] = None
    ack: dict[str, str] = field(default_factory=dict)
    canaries: bool = True
    against_family: list[Path] = field(default_factory=list)
    v4_index: Optional[V4Index] = None
    decon: Optional[DeconSuite] = None
    parsers: Optional[ParserRegistry] = None
    anomaly_min_rows: int = 50
    eval_freeze_sha256: Optional[str] = None
    # ``{eval id: reason}`` when the eval freeze holds stand-in files (see decon.freeze_evals); every artefact of the run
    # then says so (NON-CANONICAL EVAL FREEZE).
    stand_in_freeze: dict[str, str] = field(default_factory=dict)
    gharchive_index_path: Optional[Path] = None
    gharchive_allowed_root: Optional[Path] = None
    gharchive_expected_version: Optional[str | int] = None
    gharchive_expected_dataset_id: Optional[str] = None
    # Production default. When True the run refuses to start without the v4 index and the decon suite, with a
    # required gate disabled, and refuses to publish a row that skipped a required gate. Only tests that exercise a
    # single gate in isolation switch it off; the CLI cannot.
    enforce_required_gates: bool = True
    # Optional bounded calibration pass comparing MinHash estimates against exact_jaccard.
    near_dup_calibration_pairs: Optional[list[tuple[str, str]]] = None
    near_dup_calibration_max_pairs: int = 256


@dataclass
class RunResult:
    exit_code: int
    message: str = ""
    published: list[Path] = field(default_factory=list)
    reports: dict[str, Any] = field(default_factory=dict)
    anomalies: dict[str, Any] = field(default_factory=dict)


def _seeded(seed: int, *parts: str) -> int:
    return reuse.build_multilang_shards()._seeded_key(seed, *parts)


def load_prior_k2(dirs: Iterable[Path]) -> Optional[SortedDigestIndex]:
    arrs = []
    for d in dirs:
        mp = Path(d) / "FAMILY-MANIFEST.json"
        if not mp.is_file():
            raise StateError(f"{d} is not a published family (no FAMILY-MANIFEST.json)")
        gen = json.loads(mp.read_text(encoding="utf-8"))["generation"]
        arrs.append(np.asarray(SortedDigestIndex.load(Path(d) / gen / "k2_kept.npy").arr))
    if not arrs:
        return None
    return SortedDigestIndex(np.unique(np.concatenate(arrs)))


def _prior_signatures(dirs: Iterable[Path]) -> np.ndarray:
    parts = []
    for d in dirs:
        gen = json.loads((Path(d) / "FAMILY-MANIFEST.json").read_text(encoding="utf-8"))["generation"]
        parts.append(np.load(Path(d) / gen / "signatures.npy"))
    return np.concatenate(parts) if parts else np.zeros((0, 128), dtype=np.uint32)


SAMPLE_OVERSAMPLE = 3.0


def effective_sample_rate(job: "Job", opts: "RunOptions") -> float:
    """Seeded thinning rate of the S13 sample. An explicit ``sample_rate`` wins. Otherwise it is
    ``SAMPLE_OVERSAMPLE * sample_rows / estimated_rows`` when the adapter can estimate its size, so the sample is spread
    over the whole input by the seeded row hash and the per-language quota only trims it; an adapter without an estimate
    gets 1.0, which makes the sample the first rows of each language in unit order (reported as ``prefix``)."""
    if opts.sample_rate is not None:
        return float(opts.sample_rate)
    est = getattr(job.adapter, "estimated_rows", None)
    n = est() if callable(est) else None
    if opts.sample_rows and n:
        return min(1.0, SAMPLE_OVERSAMPLE * opts.sample_rows / float(n))
    return 1.0


def sample_stratum(row: Row) -> str:
    """Language of a row for the sample quota, resolved the way the language gate will resolve it (``row.lang`` is None
    for sources that carry no language column, which would otherwise put the whole sample in one bucket)."""
    return canonical_from_label(row.lang) or canonical_from_path(row.path) or "_"


def build_canaries(spec: SourceSpec, opts: "RunOptions") -> list[tuple[Row, str]]:
    """Every canary a run must pass: the synthetic set, the v4-index-sampled dedup/overlap set, and the eval-seeded
    decontamination set. Raises ``CanaryUnavailable`` when a protection that is present cannot be proven."""
    cs = canary_rows(spec)
    if opts.v4_index is not None:
        cs += runtime_canaries(opts.v4_index, spec)
    if opts.decon is not None:
        cs += decon_canaries(spec, opts.decon)
    return cs


def make_context(job: Job, cfg: GateConfig, opts: RunOptions) -> RunContext:
    providers = job.adapter.date_providers() if hasattr(job.adapter, "date_providers") else []
    date_resolver, gh_meta = build_default_date_resolver(
        providers,
        gharchive_index_path=opts.gharchive_index_path,
        gharchive_allowed_root=opts.gharchive_allowed_root,
        gharchive_expected_version=opts.gharchive_expected_version,
        gharchive_expected_dataset_id=opts.gharchive_expected_dataset_id,
    )
    ctx = RunContext(
        spec=job.spec, seed=opts.seed, licence_policy=cfg.licence_policy, language_policy=cfg.language_policy,
        date_resolver=date_resolver, parsers=opts.parsers or ParserRegistry(), v4_index=opts.v4_index, decon=opts.decon,
        fetcher=job.adapter.fetcher() if hasattr(job.adapter, "fetcher") else None,
        prior_k2=load_prior_k2(opts.against_family))
    if hasattr(ctx, "extra") and isinstance(ctx.extra, dict):
        ctx.extra["gharchive"] = gh_meta
    elif hasattr(ctx, "audit") and isinstance(ctx.audit, dict):
        ctx.audit["gharchive"] = gh_meta
    elif hasattr(ctx, "metadata") and isinstance(ctx.metadata, dict):
        ctx.metadata["gharchive"] = gh_meta
    return ctx


def _clean_upstream(up: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in up.items() if not k.startswith("_")}


def _stage_row(row: Row, out: Any, sig_idx: Optional[int], seq: int) -> dict[str, Any]:
    return {"row_id": row.row_id, "lang": row.lang, "path": row.path, "repo": row.repo, "config": row.config,
            "text": row.text, "verdict": int(out.verdict), "reason": out.reason, "gate": out.gate,
            "tags": sorted(row.tags), "upstream": _clean_upstream(row.upstream), "licence_meta": row.licence_meta,
            "raw_k1": row.raw_k1.hex() if row.raw_k1 else None, "gates_evaluated": out.gates_evaluated,
            "pass_bits": out.pass_bits, "bytes": row.text_bytes(), "sig_idx": sig_idx, "seq": seq,
            "audit": [(g, v.name, r) for g, v, r in out.all_reasons]}


EXACT_DEDUP_BIT = gate_bit("exact_dedup")


def _reject_record(row: Row, out: Any, seq: int, decon_repo: Optional[str]) -> dict[str, Any]:
    """Journal record of a dropped row. ``seq`` is the row's position in the journal (survivors share the counter). A row
    that passed the exact-dedup gate also records its K2 digest and its gate outcomes, and a row whose decon hit flags its
    repository records the repository key: a sharded run (``sharded.py``) needs exactly these to replay the in-run exact
    dedup across shards. The published rejects files carry only row_id, lang, reason and bytes (``FamilyWriter``)."""
    rec: dict[str, Any] = {"row_id": row.row_id, "lang": row.lang, "gate": out.gate, "reason": out.reason,
                           "bytes": row.text_bytes(), "pass_bits": out.pass_bits, "seq": seq}
    if (out.pass_bits >> EXACT_DEDUP_BIT) & 1 and row.upstream.get("k2"):
        rec.update(k2=row.upstream["k2"], gates_evaluated=out.gates_evaluated,
                   audit=[(g, v.name, r) for g, v, r in out.all_reasons])
    if decon_repo is not None:
        rec["decon_repo"] = decon_repo
    return rec


def _spec_policy_identity(spec: SourceSpec) -> dict[str, Any]:
    """Recency-window date policy, licence narrowing and repo blocklist of a source: part of a run's identity so a changed
    policy never resumes an old journal. Empty (and left out of the identity) for sources that use none of them."""
    out: dict[str, Any] = {}
    dp = spec.date_policy
    if dp.mode == "window":
        out["date_window"] = [dp.not_before.isoformat(), dp.not_after.isoformat() if dp.not_after else None, dp.allow_undated]
    if spec.licence_allow is not None:
        out["licence_allow"] = sorted(spec.licence_allow)
    if spec.decon_blocklist:
        out["decon_blocklist"] = [list(e) for e in spec.decon_blocklist]
    ac = {k: v for k, v in spec.adapter_config.items() if not str(k).startswith("_")}  # "_" keys are notes, not settings
    if ac:  # field names, repo pins/globs/licences: a changed adapter setting never resumes an old journal
        eff = _effective_adapter_config(spec, ac)  # merged with the adapter's defaults: a changed default changes the identity
        out["adapter_config_sha256"] = hashlib.sha256(json.dumps(eff, sort_keys=True).encode("utf-8")).hexdigest()
    return out


def _effective_adapter_config(spec: SourceSpec, ac: dict[str, Any]) -> dict[str, Any]:
    """The adapter's settings as it will use them: the source's keys over the adapter's ``DEFAULT_CONFIG``. Adapters
    without defaults are hashed as written."""
    if spec.name == "stack_v3_train_fresh":
        from .adapters.stack_v3_train import _merged
        return _merged(ac)
    return ac


def decon_blocklist_report(counters: GateCounters, spec: SourceSpec) -> dict[str, int]:
    """Rows the repo/path blocklist stopped (before the decon gate), by pattern name, from the path_blocklist counters."""
    out: dict[str, int] = defaultdict(int)
    for (src, _lang, gate), st in counters.gates.items():
        if src == spec.name and gate == "path_blocklist":
            for reason, n in st.dropped.items():
                if reason.startswith("decon_blocklist:"):
                    out[reason.split(":", 1)[1]] += n
    return {name: out.get(name, 0) for name, _rx, _scope in spec.decon_blocklist}


def _identity(job: Job, cfg: GateConfig, opts: RunOptions, mode: str) -> dict[str, Any]:
    ident = _identity_base(job, cfg, opts, mode)
    extra = _spec_policy_identity(job.spec)
    if extra:
        ident["spec_policy"] = extra
    adapter_ident = getattr(job.adapter, "identity", None)  # e.g. an input layout; absent for most adapters
    if callable(adapter_ident) and adapter_ident():
        ident["adapter"] = adapter_ident()
    return ident


def _identity_base(job: Job, cfg: GateConfig, opts: RunOptions, mode: str) -> dict[str, Any]:
    return {"source": job.spec.name, "revision": job.spec.revision, "gate_version": GATE_VERSION, "gate_config": cfg.sha256(),
            "seed": opts.seed, "mode": mode, "sample_rows": opts.sample_rows, "sample_rate": effective_sample_rate(job, opts),
            "max_rows": opts.max_rows, "v4_index": opts.v4_index.sha256 if opts.v4_index else None,
            "eval_freeze": opts.eval_freeze_sha256}


def kept_info(journal: UnitJournal) -> dict[int, tuple[Optional[str], int]]:
    """``{sig_idx: (lang, bytes)}`` of every kept survivor: what Phase B bookkeeping needs, never the text."""
    return {int(rec["sig_idx"]): (rec["lang"], int(rec["bytes"]))
            for rec in journal.iter_jsonl("survivors.jsonl") if rec["verdict"] == 0}


def phase_a(job: Job, cfg: GateConfig, opts: RunOptions, chain: GateChain, ctx: RunContext,
            hasher: MinHasher, journal: UnitJournal, mode: str) -> GateCounters:
    counters = GateCounters.from_json(journal.data["counters"]) if journal.data["counters"] else GateCounters()
    # rebuild in-run exact-dedup state from rows committed before a resume
    for rec in journal.iter_jsonl("survivors.jsonl"):
        if rec["verdict"] == int(Verdict.KEEP) and rec["upstream"].get("k2"):
            ctx.run_k2[bytes.fromhex(rec["upstream"]["k2"])] = rec["row_id"]
    quota = None
    rate = effective_sample_rate(job, opts)
    if opts.sample_rows:
        quota = math.ceil(opts.sample_rows / max(1, len(job.spec.languages)))
    sample_counts: dict[str, int] = dict(journal.data["extra"].get("sample_counts", {}))
    rows_seen = journal.data["rows_seen"]
    kept_sigs = journal.data["kept_sigs"]
    for unit in job.adapter.units():
        if unit in journal.done_units:
            continue
        if opts.max_rows is not None and rows_seen >= opts.max_rows:
            break
        survivors: list[str] = []
        rejects: list[str] = []
        sigs: list[bytes] = []
        decon_repos: set[str] = set(journal.data["extra"].get("decon_repos", []))
        for row in job.adapter.rows(unit):  # SchemaError propagates: the whole unit is refused
            if opts.max_rows is not None and rows_seen >= opts.max_rows:
                break
            if quota is not None:
                lang_key = sample_stratum(row)
                if sample_counts.get(lang_key, 0) >= quota or \
                        _seeded(opts.seed, "sample", row.row_id) / float(1 << 64) >= rate:
                    continue
                sample_counts[lang_key] = sample_counts.get(lang_key, 0) + 1
            seq = rows_seen
            rows_seen += 1
            out = chain.run(row, ctx, "all" if mode == "all" else "first_fail")
            counters.record(row, out, mode)
            if out.verdict is Verdict.DROP:
                flagged = None
                if out.gate == "decon" and row.upstream.get("decon_repo_like") and row.repo:
                    flagged = f"{job.spec.name}\x1f{canon_repo(row.repo) or row.repo}"
                    decon_repos.add(flagged)
                rejects.append(json.dumps(_reject_record(row, out, seq, flagged), sort_keys=True))
                continue
            sig_idx = None
            if out.verdict is Verdict.KEEP:
                sigs.append(row_signature(row, hasher).tobytes())
                sig_idx = kept_sigs
                kept_sigs += 1
            survivors.append(json.dumps(_stage_row(row, out, sig_idx, seq), sort_keys=True, default=str))
        journal.commit(unit, survivors=survivors, rejects=rejects, signatures=b"".join(sigs), counters=counters.to_json(),
                       rows_seen=rows_seen, kept_sigs=kept_sigs,
                       extra={"sample_counts": sample_counts, "decon_repos": sorted(decon_repos)})
    counters.invariant()
    journal.finish_phase_a()
    return counters


def _load_sigs(journal: UnitJournal) -> np.ndarray:
    size = journal.data["sizes"]["signatures.u32"]
    raw = (journal.stage / "signatures.u32").read_bytes()[:size]
    return np.frombuffer(raw, dtype=np.uint32).reshape(-1, 128) if raw else np.zeros((0, 128), dtype=np.uint32)


def phase_b(entries: list[dict[str, Any]], cfg: GateConfig, opts: RunOptions,
            lsh_stats: Optional[dict[str, int]] = None) -> dict[int, dict[int, tuple[str, str]]]:
    """Global decisions over kept rows of every job. Returns {job_idx: {sig_idx: (gate, reason)}}."""
    drops: dict[int, dict[int, tuple[str, str]]] = {i: {} for i in range(len(entries))}
    flat: list[tuple[int, int, dict[str, Any]]] = []  # (job_idx, sig_idx, meta)
    mats = []
    for ji, e in enumerate(entries):
        sigs = _load_sigs(e["journal"])
        mats.append(sigs)
        for rec in e["journal"].iter_jsonl("survivors.jsonl"):
            if rec["verdict"] == int(Verdict.KEEP):
                # only what the decisions below read: at corpus scale (millions of kept rows) the full upstream dict
                # of every row would dominate memory
                up = rec["upstream"]
                meta = {"row_id": rec["row_id"], "lang": rec["lang"], "repo": rec["repo"], "bytes": rec["bytes"],
                        "upstream": {k: up[k] for k in ("date_bound", "problem_key") if k in up}}
                flat.append((ji, rec["sig_idx"], meta))
    if not flat:
        return drops
    offsets = np.cumsum([0] + [len(m) for m in mats])
    all_sigs = np.concatenate(mats)
    gidx = {(ji, si): int(offsets[ji] + si) for ji, si, _ in flat}
    dropped_g: set[int] = set()

    def mark(ji: int, si: int, gate: str, reason: str) -> None:
        drops[ji][si] = (gate, reason)
        dropped_g.add(gidx[(ji, si)])

    # B1: near duplicates within the import set (winner: source priority, older provable date, seeded hash)
    meta_by_g = {gidx[(ji, si)]: (ji, si, m) for ji, si, m in flat}
    order = sorted(meta_by_g)
    for cluster in cluster_pairs(all_sigs[order], cfg.near_dup_threshold, lsh_stats):
        gs = [order[c] for c in cluster]

        def key(g: int) -> tuple[Any, ...]:
            ji, _si, m = meta_by_g[g]
            return (entries[ji]["spec"].priority, m["upstream"].get("date_bound") or "9999", _seeded(opts.seed, "b1", m["row_id"]))

        gs.sort(key=key)
        for g in gs[1:]:
            ji, si, _m = meta_by_g[g]
            mark(ji, si, "near_dup_import", "near_dup_import")
    # B1b: near duplicates of published families (published rows always win)
    prior = _prior_signatures(opts.against_family)
    if len(prior):
        idx = LSHBandIndex.build(prior)
        for g, (ji, si, _m) in meta_by_g.items():
            if g in dropped_g:
                continue
            _i, j = best_match(all_sigs[g], idx, prior)
            if j >= cfg.near_dup_threshold:
                mark(ji, si, "near_dup_import", "near_dup_prior_family")
    # B2: problem identity cap across sources, then per-repo cap per (source, language)
    items = [(g, m["upstream"].get("problem_key"), m["row_id"]) for g, (ji, si, m) in meta_by_g.items() if g not in dropped_g]
    for g in apply_problem_cap(items, cfg.problem_cap, seed=opts.seed):
        ji, si, _m = meta_by_g[g]
        mark(ji, si, "caps", "problem_cap")
    groups: dict[tuple[int, str], list[tuple[int, str, int, str]]] = defaultdict(list)
    for g, (ji, si, m) in meta_by_g.items():
        if g not in dropped_g:
            groups[(ji, m["lang"])].append((g, m["repo"] or "unknown", int(m["bytes"]), m["row_id"]))
    for (ji, lang), docs in sorted(groups.items()):
        for g in repo_cap_drops(docs, frac=cfg.repo_cap_frac, seed=opts.seed, lang=lang):
            _ji, si, _m = meta_by_g[g]
            mark(_ji, si, "caps", "repo_cap")
    # repos of eval/exercise style that triggered a decon hit are dropped whole
    flagged = {r for e in entries for r in e["journal"].data["extra"].get("decon_repos", [])}
    for g, (ji, si, m) in meta_by_g.items():
        if g not in dropped_g and f"{entries[ji]['spec'].name}\x1f{canon_repo(m['repo']) or m['repo']}" in flagged:
            mark(ji, si, "decon", "decon:repo")
    return drops


def _report_md(spec: SourceSpec, report: dict[str, Any]) -> str:
    lines = [f"# GATE-REPORT {spec.name} ({GATE_VERSION})", ""]
    if report.get("non_canonical_eval_freeze"):
        lines += ["**NON-CANONICAL EVAL FREEZE**: stand-in eval file(s) were frozen instead of the canonical ones: "
                  f"{json.dumps(report['non_canonical_eval_freeze'], sort_keys=True)}. Decontamination against those evals is "
                  "not proven; do not build a training family from this run.", ""]
    lines += [f"revision `{spec.revision}`  mode `{report['mode']}`", "",
             "| gate | seen | first-fail dropped | quarantined | would also fail |", "|---|---|---|---|---|"]
    for g in GATE_IDS:
        t = report["per_gate"].get(g)
        if t:
            lines.append(f"| {g} | {t['seen']} | {t['dropped']} | {t['quarantined']} | {t['would_fail']} |")
    lines += ["", f"phase B drops: {json.dumps(report['phase_b'], sort_keys=True)}",
              f"anomalies: {json.dumps(report['anomalies'], sort_keys=True)}", f"acks: {json.dumps(report['acks'], sort_keys=True)}",
              f"canaries: {report['canaries'].get('total', 0)} run, survivors {report['canaries'].get('survivors', [])}", ""]
    if "decon_blocklist_blocked" in report:
        lines.insert(-1, f"decon blocklist (repo/path, before the decon gate): "
                         f"{json.dumps(report['decon_blocklist_blocked'], sort_keys=True)}")
    if "sharded" in report:
        sh = report["sharded"]
        lines.insert(-1, f"sharded run: {sh['shards']} shards (Phase A per shard, one global Phase B), input layout "
                         f"`{sh['input_layout']}`, cross-shard exact duplicates {sh['cross_shard_exact_dups']}, "
                         f"shard list sha256 `{sh['shard_list_sha256']}`")
        if sh.get("allowed_code_commits"):
            lines.insert(-1, f"mixed-commit merge: merge commit `{sh.get('code_commit')}`, allowed {sh['allowed_code_commits']}, "
                             f"shards by commit {json.dumps(sh.get('shards_by_code_commit', {}), sort_keys=True)}")
    return "\n".join(lines)


def preflight_problems(cfg: GateConfig, opts: RunOptions) -> list[str]:
    """Why a production run must not start (empty when it may, or when required gates are not enforced)."""
    problems: list[str] = []
    if not opts.enforce_required_gates:
        return problems
    if opts.v4_index is None:
        problems.append("no v4 index (exact dedup, held-out overlap and near-duplicate protection cannot run)")
    if opts.v4_index is not None and opts.v4_index.heldout_docs == 0:
        problems.append("the v4 index has no held-out documents (held-out overlap protection would pass everything)")
    if opts.decon is None:
        problems.append("no eval freeze / decontamination suite")
    off = sorted(set(REQUIRED_PUBLISH_GATES) & set(cfg.disabled))
    if off:
        problems.append(f"required gates disabled: {off}")
    return problems


def run_import(jobs: list[Job], cfg: GateConfig, opts: RunOptions) -> RunResult:
    mode = "all" if cfg.audit_all else "first_fail"
    problems = preflight_problems(cfg, opts)
    if problems:
        return RunResult(EXIT_USAGE, "refusing to run: " + "; ".join(problems))
    hasher = opts.v4_index.hasher if opts.v4_index else MinHasher(DEFAULT_SEED)
    locks: list[GateOutDirLock] = []
    entries: list[dict[str, Any]] = []
    try:
        for job in jobs:
            job.family_dir.mkdir(parents=True, exist_ok=True)
            try:
                lock = GateOutDirLock(job.family_dir)
                lock.__enter__()
            except Exception as exc:  # LockError / LockSetupError
                return RunResult(EXIT_LOCK, f"{job.spec.name}: {exc}")
            locks.append(lock)
            cleanup_unpublished(job.family_dir)
        # canaries first: a survivor stops the run before any row is read
        canary_reports: dict[str, Any] = {}
        ctxs: list[RunContext] = []
        chains: list[GateChain] = []
        for job in jobs:
            ctx = make_context(job, cfg, opts)
            chain = build_chain(cfg, path_blocklist=getattr(job.adapter, "path_blocklist", ()))
            ctxs.append(ctx)
            chains.append(chain)
            if opts.canaries:
                try:
                    canary_reports[job.spec.name] = run_canaries(chain, ctx, build_canaries(job.spec, opts))
                except CanaryUnavailable as exc:
                    return RunResult(EXIT_USAGE, f"{job.spec.name}: refusing to run, protections cannot be proven: {exc}")
                except CanarySurvived as exc:
                    return RunResult(EXIT_CANARY_SURVIVED, str(exc))
            else:
                canary_reports[job.spec.name] = {"total": 0, "survivors": []}
        for job, ctx, chain in zip(jobs, ctxs, chains):
            journal = UnitJournal(job.family_dir, _identity(job, cfg, opts, mode))
            try:
                counters = phase_a(job, cfg, opts, chain, ctx, hasher, journal, mode)
            except SchemaError as exc:
                return RunResult(EXIT_USAGE, f"{job.spec.name}: schema error: {exc}")
            entries.append({"job": job, "spec": job.spec, "journal": journal, "counters": counters})
        return finish_run(entries, cfg, opts, mode, canary_reports)
    finally:
        for lock in locks:
            lock.__exit__(None, None, None)


def finish_run(entries: list[dict[str, Any]], cfg: GateConfig, opts: RunOptions, mode: str,
               canary_reports: dict[str, Any], *, report_extra: Optional[dict[str, dict[str, Any]]] = None) -> RunResult:
    """Phase B (global decisions over the kept rows of every entry), anomaly judgement, then Phase C (write and publish).

    ``entries`` hold ``job``, ``spec``, ``journal`` (anything with ``data``, ``stage``, ``iter_jsonl`` and ``discard``
    like ``UnitJournal``) and the Phase A ``counters``. The caller holds the output locks. ``report_extra`` adds keys
    per source to GATE-REPORT and FAMILY-MANIFEST (a sharded run records its shards there)."""
    result = RunResult(EXIT_OK)
    report_extra = report_extra or {}
    lsh_stats: dict[str, int] = {}
    drops = phase_b(entries, cfg, opts, lsh_stats)
    lsh_calibration: Optional[dict[str, Any]] = None
    if opts.near_dup_calibration_pairs:
        cal_hasher = opts.v4_index.hasher if opts.v4_index else MinHasher(DEFAULT_SEED)
        lsh_calibration = calibrate_near_dup_pairs(
            opts.near_dup_calibration_pairs,
            cal_hasher,
            threshold=cfg.near_dup_threshold,
            max_pairs=opts.near_dup_calibration_max_pairs,
        )
    # book Phase B drops, then judge anomalies per job
    any_anomaly = False
    for ji, e in enumerate(entries):
        counters: GateCounters = e["counters"]
        phase_b_counts: dict[str, int] = defaultdict(int)
        info = kept_info(e["journal"])
        for si, (gate, reason) in sorted(drops[ji].items()):
            lang, nbytes = info[si]
            counters.reclassify_kept_as_dropped(e["spec"].name, lang or "_unknown", gate, reason, nbytes)
            phase_b_counts[f"{gate}:{reason}"] += 1
        counters.invariant()
        e["phase_b"] = dict(phase_b_counts)
        active = [g for g in GATE_IDS if g not in cfg.disabled]
        anomalies = find_anomalies(counters, e["spec"].name, e["spec"].expected_zero_gates, active, opts.anomaly_min_rows)
        unacked = [a for a in anomalies if a["gate"] not in opts.ack]
        e["anomalies"] = anomalies
        if unacked:
            any_anomaly = True
            result.anomalies[e["spec"].name] = unacked
    if any_anomaly:
        result.exit_code = EXIT_ANOMALY
        result.message = f"gate anomalies not acknowledged: {json.dumps(result.anomalies, sort_keys=True)}"
        return result
    if opts.enforce_required_gates:  # before anything is written: no partial publication across jobs
        for e in entries:
            for rec in e["journal"].iter_jsonl("survivors.jsonl"):
                if rec["verdict"] == int(Verdict.KEEP):
                    gone = missing_required_gates(int(rec["gates_evaluated"]), int(rec["pass_bits"]))
                    if gone:
                        return RunResult(EXIT_USAGE, f"{e['spec'].name}: row {rec['row_id']} reached publication without "
                                                     f"evaluating required gates {gone}; nothing published")
    for ji, e in enumerate(entries):
        job: Job = e["job"]
        spec = e["spec"]
        counters = e["counters"]
        report = {"mode": mode, "gate_version": GATE_VERSION, "source": spec.name, "counters": counters.to_json(),
                  "per_gate": counters.per_gate_totals(spec.name), "phase_b": e["phase_b"],
                  "anomalies": e["anomalies"], "acks": {a["gate"]: opts.ack[a["gate"]] for a in e["anomalies"]},
                  "canaries": canary_reports[spec.name], "unverified_fields": list(spec.unverified_fields),
                  "lsh": {
                      "phase_b": lsh_stats,
                      "v4": opts.v4_index.lsh_report() if opts.v4_index else None,
                      **({"calibration": lsh_calibration} if lsh_calibration is not None else {}),
                  },
                  "sample": {"rows": opts.sample_rows, "rate": effective_sample_rate(job, opts),
                             "mode": ("seeded" if effective_sample_rate(job, opts) < 1.0 else "prefix")
                             if opts.sample_rows else None}}
        if spec.decon_blocklist:
            report["decon_blocklist_blocked"] = decon_blocklist_report(counters, spec)
        if opts.stand_in_freeze:
            report["non_canonical_eval_freeze"] = dict(sorted(opts.stand_in_freeze.items()))
        extra_keys = dict(report_extra.get(spec.name, {}))
        report.update(extra_keys)
        comment_map = cfg.language_policy.get("starpii_comment_map")
        w = FamilyWriter(job.family_dir, spec, gate_config_sha256=cfg.sha256(),
                         v4_index_sha256=opts.v4_index.sha256 if opts.v4_index else None,
                         eval_freeze_sha256=opts.eval_freeze_sha256, comment_map=comment_map,
                         required_gates=REQUIRED_PUBLISH_GATES if opts.enforce_required_gates else ())
        sigs = _load_sigs(e["journal"])
        b_rejects = []
        try:
            for rec in e["journal"].iter_jsonl("survivors.jsonl"):
                if rec["verdict"] == int(Verdict.QUARANTINE):
                    w.add_quarantined(rec)
                elif rec["verdict"] == int(Verdict.KEEP):
                    d = drops[ji].get(rec["sig_idx"])
                    if d:
                        b_rejects.append({"row_id": rec["row_id"], "lang": rec["lang"], "gate": d[0], "reason": d[1],
                                          "bytes": rec["bytes"]})
                    else:
                        w.add_kept(rec, sigs[rec["sig_idx"]])
        except WriterError as exc:
            w.abort()
            return RunResult(EXIT_USAGE, f"{spec.name}: {exc}")
        w.write_rejects(itertools.chain(e["journal"].iter_jsonl("rejects.jsonl"), b_rejects))
        report["date_buckets"] = dict(sorted(w.date_buckets.items()))
        gen = w.finish(report=report, report_md=_report_md(spec, report), canary_report=canary_reports[spec.name])
        publish_manifest(job.family_dir, gen, spec, extra={
            "gate_config_sha256": cfg.sha256(), "eval_freeze_sha256": opts.eval_freeze_sha256,
            "v4_index_sha256": opts.v4_index.sha256 if opts.v4_index else None, "seed": opts.seed, "mode": mode,
            "anomaly_acks": report["acks"], "counters": report["counters"]["rows"].get(spec.name, {}),
            "required_gates": list(REQUIRED_PUBLISH_GATES) if opts.enforce_required_gates else None,
            **({"non_canonical_eval_freeze": report["non_canonical_eval_freeze"]} if opts.stand_in_freeze else {}),
            **extra_keys})
        e["journal"].discard()
        cleanup_unpublished(job.family_dir)  # the manifest now names the new generation: drop the superseded one
        result.published.append(job.family_dir)
        result.reports[spec.name] = report
    return result
