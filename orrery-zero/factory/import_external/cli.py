"""Command line: ``python -I orrery-zero/factory/import_external/run_import_gate.py <cmd>``.

Exit codes: 0 ok, 2 usage/schema/config, 3 source blocked or gated, 4 low disk, 5 lock held, 6 canary survived,
7 gate anomaly not acknowledged, 8 eval freeze missing or mismatched.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Optional, Sequence

from . import (EXIT_ANOMALY, EXIT_BLOCKED, EXIT_CANARY_SURVIVED, EXIT_EVAL_FREEZE, EXIT_OK, EXIT_USAGE, GATE_VERSION, reuse)
from .adapters.base import SchemaError
from .canary import CanarySurvived
from .decon import DeconSuite, EvalFreezeError, freeze_evals, verify_freeze
from .dedup import V4Index, V4IndexError, build_v4_index
from .intake import SchemaError as _SchemaError  # noqa: F401
from .licence import LicencePolicy, SourceBlocked
from .mixcap import MixCapError, check_plan, plan_budgets
from .notices import NoticeError, write_notices
from .parsing import ParserRegistry, ParserUnavailable, calibrate
from .pipeline import CONFIG_DIR, GateConfig
from .runner import Job, RunOptions, run_import
from .spec import CONFIG_DIR as _SPEC_CFG, SpecError, load_source
from .state import StateError
from .tokens import TokenError, build_shards, token_report

REPO_ROOT = reuse.REPO_ROOT
SOURCES_DIR = CONFIG_DIR / "sources"


def default_imports_root() -> Path:
    from orrery.artifact_paths import resolve_work_root
    return resolve_work_root(REPO_ROOT) / "corpus_imports"


INPUT_LAYOUTS = ("default", "file_rows")


def _commit_arg(value: str) -> str:
    if not re.fullmatch(r"[0-9a-f]{40}", value):  # shard.json records the full sha, and the comparison is exact
        raise argparse.ArgumentTypeError(f"not a full commit sha (40 lowercase hex digits): {value!r}")
    return value


def make_adapter(spec: Any, input_path: Path, layout: str = "default"):
    """The adapter of ``spec`` over ``input_path``. ``layout`` ``file_rows`` selects the prefiltered one-row-per-file
    reader of Stack v3 (``StackV3FileRowsAdapter``); no other source has a second layout."""
    n = spec.name
    if layout not in INPUT_LAYOUTS:
        raise SpecError(f"unknown input layout {layout!r}")
    if layout == "file_rows":
        if n != "stack_v3_train_fresh":
            raise SpecError(f"input layout file_rows exists only for stack_v3_train_fresh, not {n!r}")
        from .adapters.stack_v3_train import StackV3FileRowsAdapter
        return StackV3FileRowsAdapter(input_path, name=n, config=spec.adapter_config, languages=spec.languages)
    if n == "opc_annealing_human":
        from .adapters.opc_annealing_human import OpcAnnealingHumanAdapter
        return OpcAnnealingHumanAdapter(input_path)
    if n == "stack_edu":
        from .adapters.stack_edu import StackEduAdapter
        return StackEduAdapter(input_path)
    if n in ("ultradata_stack_v3_l2", "ultradata_stack_v3_l2_fresh"):
        from .adapters.ultradata_stack_v3_l2 import UltraDataStackV3L2Adapter
        return UltraDataStackV3L2Adapter(input_path, name=n)
    if n == "stack_v3_train_fresh":
        from .adapters.stack_v3_train import StackV3TrainAdapter
        return StackV3TrainAdapter(input_path, name=n, config=spec.adapter_config, languages=spec.languages)
    if n == "official_docs_fresh":
        from .adapters.docs_repos import DocsReposAdapter
        return DocsReposAdapter(input_path, name=n, config=spec.adapter_config, revision=spec.revision)
    if n == "midtool_code":
        from .adapters.midtool_code import MidtoolCodeAdapter
        return MidtoolCodeAdapter(input_path)
    if n == "tldr_pages":
        from .adapters.tldr_pages import TldrPagesAdapter
        return TldrPagesAdapter(input_path, spec.revision, spec.date_policy.cutoff)
    raise SpecError(f"no adapter for source {n!r}")


def _parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="run_import_gate", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("build-v4-index")
    p.add_argument("--v4-raw", type=Path, required=True)
    p.add_argument("--v4-heldout", type=Path, nargs="*", default=[], help="held-out jsonl files")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=1, help="processes for MinHash signatures (same index as 1; ~20 ms per row)")
    p.add_argument("--dedup-file", type=Path, help="dedup_sha1.bin kept outside --v4-raw (default: <v4-raw>/dedup_sha1.bin)")
    p = sub.add_parser("rebuild-v4-digests", help="recompute dedup_sha1.bin from the sha1 field of a split v4 corpus")
    p.add_argument("--split-dir", type=Path, required=True, help="the train/ directory holding <lang>.jsonl")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--verify-every", type=int, default=20)
    p.add_argument("--strict", action="store_true", help="fail on any stored-vs-recomputed digest mismatch")
    p = sub.add_parser("freeze-evals")
    p.add_argument("--allow-stand-in", action="append", default=[], metavar="ID_OR_PATH=REASON",
                   help="the frozen file for this eval is a stand-in, not the canonical file: the freeze is marked "
                        "stand_in and every run / family built on it is NON-CANONICAL")
    p.add_argument("--registry", type=Path, default=CONFIG_DIR / "eval_registry.json")
    p.add_argument("--out", type=Path, required=True)
    p = sub.add_parser("calibrate")
    p.add_argument("--v4-raw", type=Path, required=True)
    p.add_argument("--sample-per-lang", type=int, default=2000)
    p.add_argument("--out", type=Path, default=CONFIG_DIR / "language_policy.json")
    for name in ("run", "canary", "gate-shards", "merge-shards"):
        p = sub.add_parser(name)
        p.add_argument("--source", required=True)
        if name in ("run", "canary"):
            p.add_argument("--input", type=Path, required=True)
        elif name == "gate-shards":
            p.add_argument("--inputs-root", type=Path, required=True,
                           help="one sub-directory per input file, each holding exactly that file")
            p.add_argument("--work", type=Path, required=True,
                           help="per-task journal and output: <work>/<file dir>.u<first>-<last>/out")
            p.add_argument("--code-commit", default="", help="commit of the code that gates: recorded in every shard.json")
            p.add_argument("--worker", type=int, default=0, help="this worker's index (static size-balanced partition)")
            p.add_argument("--workers", type=int, default=1)
            p.add_argument("--task-rows", type=int, default=20000,
                           help="split an input file into tasks of contiguous row groups of at most this many rows")
        else:
            p.add_argument("--code-commit", default="", help="refuse a shard that was gated by a different commit")
            p.add_argument("--allow-code-commit", action="append", default=[], type=_commit_arg, metavar="SHA",
                           help="also accept shards gated by this commit (repeatable); recorded in the report. Only for "
                                "a rerun whose already-finished tasks cannot be affected by the code change")
            p.add_argument("--shards-root", type=Path, required=True, help="<shards-root>/<shard>/{shard.json,DONE,...}")
            p.add_argument("--shard-list", type=Path, required=True,
                           help="every shard name the family must contain, one per line (all must be complete)")
            p.add_argument("--merge-work", type=Path, required=True, help="scratch for the merged journal (removed after publication)")
        p.add_argument("--input-layout", choices=INPUT_LAYOUTS, default="default",
                       help="file_rows: Stack v3 after the Stage 2 prefilter (one parquet row per file)")
        p.add_argument("--revision", required=True)
        p.add_argument("--v4-index", type=Path, required=True,
                       help="v4 index built by build-v4-index (exact dedup, held-out and near-duplicate protection need it)")
        p.add_argument("--eval-freeze", type=Path, required=True)
        p.add_argument("--eval-registry", type=Path, default=CONFIG_DIR / "eval_registry.json")
        p.add_argument("--out", type=Path)
        p.add_argument("--against-family", type=Path, action="append", default=[])
        p.add_argument("--sample-rows", type=int)
        p.add_argument("--sample-rate", type=float, default=None,
                       help="seeded row thinning rate of the sample; default: derived from the input size so the sample spans the input")
        p.add_argument("--audit-all-gates", action="store_true")
        p.add_argument("--seed", type=int, default=1337)
        p.add_argument("--max-rows", type=int)
        p.add_argument("--ack-anomaly", action="append", default=[], metavar="GATE=REASON")
        p.add_argument("--accept-stand-in-freeze", action="store_true",
                       help="run although the eval freeze holds stand-in eval files (the report is marked NON-CANONICAL EVAL FREEZE)")
        p.add_argument("--ack-unavailable", action="store_true",
                       help="run although the eval freeze lists unavailable evals (never silent: the list is always printed)")
    for name in ("tokens", "shards"):
        p = sub.add_parser(name)
        p.add_argument("--accept-stand-in-freeze", action="store_true",
                       help="build from a family whose eval freeze held stand-in files (NON-CANONICAL)")
        p.add_argument("--family", type=Path, required=True)
        p.add_argument("--tokenizer-dir", type=Path, required=True)
        if name == "tokens":
            p.add_argument("--v4-manifest", type=Path)
            p.add_argument("--mix-caps", type=Path, default=CONFIG_DIR / "mix_caps.json")
        else:
            p.add_argument("--val-frac", type=float, default=0.01)
            p.add_argument("--shard-tokens", type=int, default=4_000_000)
    p = sub.add_parser("docs-revision", help="print the 40-hex revision of the docs source (sha1 of its slug=pin lines)")
    p.add_argument("--source", default="official_docs_fresh")
    p = sub.add_parser("repo-docs", help="pack kept file rows of a published family into repo-level documents")
    p.add_argument("--accept-stand-in-freeze", action="store_true",
                   help="pack a family whose eval freeze held stand-in files (NON-CANONICAL)")
    p.add_argument("--family", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--budget-tokens", type=int, default=4096)
    p.add_argument("--min-files", type=int, default=2)
    p.add_argument("--tokenizer-dir", type=Path, help="count real tokens (default: conservative byte estimate)")
    p = sub.add_parser("notices")
    p.add_argument("--imports", type=Path)
    p.add_argument("--out", type=Path, default=REPO_ROOT / "notices" / "imports")
    p.add_argument("--allow-unverified", action="store_true")
    p = sub.add_parser("mixcap")
    p.add_argument("action", choices=("check", "plan"))
    p.add_argument("--caps", type=Path, default=CONFIG_DIR / "mix_caps.json")
    p.add_argument("--imports", type=Path)
    p.add_argument("--plan", type=Path)
    p.add_argument("--v4-manifest", type=Path)
    p = sub.add_parser("report")
    p.add_argument("--imports", type=Path)
    return ap


def _sample_v4(raw: Path, per_lang: int) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    for p in sorted(raw.glob("*.jsonl")):
        texts: list[str] = []
        with open(p, "rb") as fh:
            for line in fh:
                if line.strip():
                    texts.append(json.loads(line)["text"])
                    if len(texts) >= per_lang:
                        break
        out[p.stem] = texts
    return out


def powershell_grammar_needed(language_policy: dict[str, Any], spec: Any = None) -> bool:
    """True when a PowerShell parse mode other than not_applicable / tag_only is in effect: the policy's powershell key
    (falling back to ``parse_default``) or the source's ``parse_overrides`` entry for powershell."""
    parse = language_policy.get("parse", {})
    modes = [parse.get("powershell") or language_policy.get("parse_default", "tag_only")]
    override = spec.parse_overrides.get("powershell") if spec is not None else None
    if override:
        modes.append(override)
    return any(m not in ("not_applicable", "tag_only") for m in modes)


def _cmd_run(a: argparse.Namespace) -> int:
    spec, cfg, opts, out_root = _prepare_run(a)
    if a.cmd in ("gate-shards", "merge-shards"):
        return _cmd_sharded(a, spec, cfg, opts, out_root)
    job = Job(spec, make_adapter(spec, a.input, a.input_layout), out_root)
    if a.cmd == "canary":
        from .canary import CanaryUnavailable, run_canaries
        from .pipeline import build_chain
        from .runner import build_canaries, make_context
        chain = build_chain(cfg, path_blocklist=getattr(job.adapter, "path_blocklist", ()))
        try:
            rep = run_canaries(chain, make_context(job, cfg, opts), build_canaries(spec, opts))
        except CanaryUnavailable as exc:
            print(f"error: protections cannot be proven: {exc}", file=sys.stderr)
            return EXIT_USAGE
        print(json.dumps(rep, indent=2, sort_keys=True))
        return EXIT_OK
    res = run_import([job], cfg, opts)
    stats = getattr(job.adapter, "stats", None)
    if stats:  # adapter-side counters (for example the share of files stamped in the date window) are never silent
        print(f"adapter stats: {json.dumps(stats, sort_keys=True)}", file=sys.stderr)
    print(res.message or f"published {[str(p) for p in res.published]}")
    return res.exit_code


def _cmd_sharded(a: argparse.Namespace, spec: Any, cfg: GateConfig, opts: RunOptions, out_root: Path) -> int:
    """gate-shards: Phase A of this worker's shards. merge-shards: the global Phase B / C over every shard output."""
    from .canary import CanaryUnavailable, run_canaries
    from .pipeline import build_chain
    from .runner import build_canaries, make_context
    from .sharded import GateSetup, ShardError, assign, gate_shard, merge_shards, planned_tasks
    layout_adapter = make_adapter(spec, Path(a.shards_root if a.cmd == "merge-shards" else a.inputs_root) / "_none_",
                                  a.input_layout)
    chain = build_chain(cfg, path_blocklist=getattr(layout_adapter, "path_blocklist", ()))
    job = Job(spec, layout_adapter, out_root)
    try:
        canaries = run_canaries(chain, make_context(job, cfg, opts), build_canaries(spec, opts))
    except CanaryUnavailable as exc:
        print(f"error: protections cannot be proven: {exc}", file=sys.stderr)
        return EXIT_USAGE
    from .minhash import DEFAULT_SEED, MinHasher
    hasher = opts.v4_index.hasher if opts.v4_index else MinHasher(DEFAULT_SEED)  # as run_import
    setup = GateSetup(spec=spec, cfg=cfg, opts=opts, chain=chain, hasher=hasher, canary_report=canaries,
                        code_commit=a.code_commit, allow_commits=tuple(getattr(a, "allow_code_commit", None) or ()))

    def log(msg: str) -> None:
        print(msg, file=sys.stderr, flush=True)

    if a.cmd == "merge-shards":
        names = [ln.strip() for ln in a.shard_list.read_text(encoding="utf-8").splitlines() if ln.strip()]
        res = merge_shards(setup, layout_adapter, a.shards_root, names, out_root, a.merge_work, log=log)
        print(res.message or f"published {[str(p) for p in res.published]}")
        return res.exit_code
    def factory(d: Path) -> Any:
        return make_adapter(spec, d, a.input_layout)

    tasks = planned_tasks(factory, a.inputs_root, a.task_rows)  # task name -> (input dir name, units, rows)
    mine = assign({n: t[2] for n, t in tasks.items()}, a.worker, a.workers)
    log(f"worker {a.worker}/{a.workers}: {len(mine)} of {len(tasks)} tasks, {sum(tasks[n][2] for n in mine)} rows")
    failed = []
    for name in mine:  # one failed task never stops the others; it stays without DONE and the merge refuses it
        d, units, _rows = tasks[name]
        try:
            gate_shard(setup, factory, a.inputs_root / d, a.work / name, units=units, log=log)
        except Exception as exc:  # noqa: BLE001 - ShardError/SchemaError/StateError/OSError/ValueError and anything
            # unexpected (RecursionError, MemoryError...): the task stays without DONE and the worker goes on. Not
            # BaseException: KeyboardInterrupt / SystemExit still stop the worker.
            failed.append(name)
            print(f"error: {name}: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
    if failed:
        print(f"{len(failed)} task(s) failed: {failed[:10]}", file=sys.stderr)
        return EXIT_USAGE
    return EXIT_OK


def _prepare_run(a: argparse.Namespace) -> tuple[Any, GateConfig, RunOptions, Path]:
    """Source, gate configuration and options of a run (shared by run, canary, gate-shards and merge-shards): verifies
    the eval freeze (stand-in and unavailable evals need their flags), loads the v4 index and the decon suite."""
    spec = load_source(SOURCES_DIR / f"{a.source}.json", revision=a.revision)
    try:
        freeze = json.loads(a.eval_freeze.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise EvalFreezeError(f"eval freeze file unreadable: {a.eval_freeze}: {exc}") from exc
    unavailable = freeze.get("unavailable") or {}
    if unavailable:  # a missing eval is a recorded decision: always shown, and the run needs an explicit acknowledgement
        print(f"eval freeze lists {len(unavailable)} unavailable eval(s):", file=sys.stderr)
        for key, reason in sorted(unavailable.items()):
            print(f"  unavailable {key}: {reason}", file=sys.stderr)
        if not a.ack_unavailable:
            raise EvalFreezeError(f"the eval freeze has {len(unavailable)} unavailable eval(s) (listed above): decontamination "
                                  f"would run without them; pass --ack-unavailable to accept that")
    stand_in = dict(freeze.get("stand_in") or {})
    if stand_in:
        print(f"NON-CANONICAL EVAL FREEZE: stand-in eval file(s): {json.dumps(stand_in, sort_keys=True)}", file=sys.stderr)
        if a.cmd in ("run", "gate-shards", "merge-shards") and not a.accept_stand_in_freeze:
            raise EvalFreezeError("the eval freeze holds stand-in eval file(s) (listed above), so decontamination is not proven "
                                  "canonical; pass --accept-stand-in-freeze to publish a run marked NON-CANONICAL EVAL FREEZE")
    cfg = GateConfig.load(CONFIG_DIR, audit_all=a.audit_all_gates)
    # PowerShell is checked by tree-sitter-pwsh (never the pwsh worker). When the effective mode is stricter than tag_only,
    # a missing grammar package is an error naming it, not a skipped check. tag_only (the shipped default) tags without it.
    need_ps = powershell_grammar_needed(cfg.language_policy, spec)
    parsers = ParserRegistry().with_tree_sitter(require=("powershell",) if need_ps else ())
    suite = DeconSuite.from_freeze(freeze, a.eval_registry, parsers=parsers)  # verifies the freeze, fails closed
    v4 = V4Index(a.v4_index)
    acks = {}
    for item in a.ack_anomaly:
        g, _, why = item.partition("=")
        if not g or not why:
            raise SpecError(f"--ack-anomaly needs GATE=REASON, got {item!r}")
        acks[g] = why
    opts = RunOptions(seed=a.seed, sample_rows=a.sample_rows, sample_rate=a.sample_rate, max_rows=a.max_rows, ack=acks,
                      against_family=list(a.against_family), v4_index=v4, decon=suite, parsers=parsers,
                      eval_freeze_sha256=freeze["eval_freeze_sha256"], stand_in_freeze=stand_in)
    return spec, cfg, opts, (a.out or default_imports_root())


def _refuse_stand_in_family(family: Path, accepted: bool) -> None:
    """A family published from a run whose eval freeze held stand-in files carries ``non_canonical_eval_freeze`` in its
    FAMILY-MANIFEST.json; building tokens, shards or repo documents from it needs ``--accept-stand-in-freeze``."""
    mp = Path(family) / "FAMILY-MANIFEST.json"
    if not mp.is_file():
        return  # the command's own check reports an unpublished family
    nc = json.loads(mp.read_text(encoding="utf-8")).get("non_canonical_eval_freeze")
    if nc:
        print(f"NON-CANONICAL EVAL FREEZE: {family} was gated against stand-in eval file(s): {json.dumps(nc, sort_keys=True)}",
              file=sys.stderr)
        if not accepted:
            raise EvalFreezeError("this family was published with a stand-in eval freeze; pass --accept-stand-in-freeze to use it")


def main(argv: Optional[Sequence[str]] = None) -> int:
    a = _parser().parse_args(argv)
    try:
        if a.cmd == "build-v4-index":
            if not a.v4_heldout:
                print("warning: no --v4-heldout files: the index will have no held-out protection and `run` will refuse it",
                      file=sys.stderr)
            m = build_v4_index(a.v4_raw, a.out, a.v4_heldout, log=print, dedup_path=a.dedup_file, workers=a.workers)
            print(f"v4 index: {m['rows']} rows, sha256 {m['v4_index_sha256']}")
        elif a.cmd == "rebuild-v4-digests":
            from .v4_digests import rebuild_v4_digests
            st = rebuild_v4_digests(a.split_dir, a.out, verify_every=a.verify_every, strict=a.strict, log=print)
            print(f"{st['digests']} digests for {st['rows']} rows; verified {st['verified']}, "
                  f"mismatched {st['mismatched']} (examples {st['mismatch_examples']}), skipped {st['skipped_redacted']} redacted; {a.out}")
        elif a.cmd == "freeze-evals":
            stand = {}
            for item in a.allow_stand_in:
                k, _, why = item.partition("=")
                if not k or not why.strip():
                    raise SpecError(f"--allow-stand-in needs ID_OR_PATH=REASON, got {item!r}")
                stand[k] = why
            fr = freeze_evals(a.registry, a.out, stand_ins=stand or None)
            print(f"eval freeze {fr['eval_freeze_sha256']} ({len(fr['entries'])} files)"
                  + (f"; NON-CANONICAL, stand-in: {sorted(fr['stand_in'])}" if fr.get("stand_in") else ""))
        elif a.cmd == "calibrate":
            samples = _sample_v4(a.v4_raw, a.sample_per_lang)
            cal = calibrate(samples, ParserRegistry().with_tree_sitter(require=("powershell",) if "powershell" in samples else ()))
            cur = json.loads(a.out.read_text(encoding="utf-8")) if a.out.exists() else {}
            cur["parse"] = {**cur.get("parse", {}), **cal["parse"], "markdown": "not_applicable"}
            cur["calibrated_from"] = {"v4_raw": a.v4_raw.name, "sample_per_lang": a.sample_per_lang, "rates": cal["rates"]}
            reuse.atomic_write_json(a.out, cur)
            print(json.dumps(cal["parse"], sort_keys=True))
        elif a.cmd in ("run", "canary", "gate-shards", "merge-shards"):
            return _cmd_run(a)
        elif a.cmd == "docs-revision":
            from .adapters.docs_repos import docs_manifest_revision, parse_repos
            raw = json.loads((SOURCES_DIR / f"{a.source}.json").read_text(encoding="utf-8"))
            print(docs_manifest_revision(parse_repos(raw.get("adapter", {}))))
        elif a.cmd == "repo-docs":
            _refuse_stand_in_family(a.family, a.accept_stand_in_freeze)
            from .repo_docs import iter_generation_records, pack_records, token_counter_from_tokenizer
            counter = token_counter_from_tokenizer(a.tokenizer_dir) if a.tokenizer_dir else None
            kw = {"count_tokens": counter} if counter else {}
            st = pack_records(iter_generation_records(a.family), a.out, budget_tokens=a.budget_tokens,
                              min_files=a.min_files, source=a.family.name, **kw)
            print(json.dumps(st, sort_keys=True))
        elif a.cmd == "tokens":
            _refuse_stand_in_family(a.family, a.accept_stand_in_freeze)
            caps = json.loads(a.mix_caps.read_text(encoding="utf-8")) if a.mix_caps and a.mix_caps.exists() else None
            rep = token_report(a.family, a.tokenizer_dir, v4_manifest=a.v4_manifest, mix_caps=caps)
            print(f"{rep['kept_tokens_total']} kept tokens, {rep['quarantine_tokens_total']} quarantine tokens")
        elif a.cmd == "shards":
            _refuse_stand_in_family(a.family, a.accept_stand_in_freeze)
            m = build_shards(a.family, a.tokenizer_dir, val_frac=a.val_frac, shard_tokens=a.shard_tokens)
            print(f"{m['token_counts']['train']} train tokens in {len(m['shards']['train_shards'])} shards")
        elif a.cmd == "notices":
            r = write_notices(a.imports or default_imports_root(), a.out, allow_unverified=a.allow_unverified)
            print(f"notices for {r['sources']}")
        elif a.cmd == "mixcap":
            caps = json.loads(a.caps.read_text(encoding="utf-8"))
            if a.action == "check":
                plan = json.loads(a.plan.read_text(encoding="utf-8"))
                errs = check_plan(plan, caps)
                for e in errs:
                    print("VIOLATION", e)
                return EXIT_USAGE if errs else EXIT_OK
            root = a.imports or default_imports_root()
            reports = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(Path(root).glob(f"*/*/{GATE_VERSION}/TOKEN-REPORT.json"))]
            base = a.v4_manifest or (Path(caps["base_v4_manifest"]) if caps.get("base_v4_manifest") else None)
            if base is None:
                raise MixCapError("no base v4 manifest: pass --v4-manifest or set base_v4_manifest in mix_caps.json")
            v4m = json.loads(Path(base).read_text(encoding="utf-8"))
            v4 = {l: int(d["actual_train_tokens"]) for l, d in v4m["mix"]["per_language"].items()}
            pri = {p.parent.parent.name: json.loads((SOURCES_DIR / f"{p.parent.parent.name}.json").read_text())["priority"]
                   for p in Path(root).glob(f"*/*/{GATE_VERSION}/TOKEN-REPORT.json")}
            plan = plan_budgets(reports, caps, v4, pri)
            (a.plan or Path("plan.json")).write_text(json.dumps(plan, indent=2, sort_keys=True), encoding="utf-8", newline="\n")
            print(f"planned human_model_selected {plan['hms_planned_total']} of requested {plan['hms_requested_total']} "
                  f"(ceiling {plan['hms_ceiling_total']})")
            return EXIT_USAGE if plan["violations"] else EXIT_OK
        elif a.cmd == "report":
            root = a.imports or default_imports_root()
            agg = {p.parent.parent.name: json.loads(p.read_text(encoding="utf-8"))["per_gate"]
                   for p in sorted(Path(root).glob(f"*/*/{GATE_VERSION}/*/GATE-REPORT.json"))}
            print(json.dumps(agg, indent=2, sort_keys=True))
        return EXIT_OK
    except CanarySurvived as exc:
        print(f"canary: {exc}", file=sys.stderr)
        return EXIT_CANARY_SURVIVED
    except SourceBlocked as exc:
        print(f"blocked: {exc}", file=sys.stderr)
        return EXIT_BLOCKED
    except EvalFreezeError as exc:
        print(f"eval freeze: {exc}", file=sys.stderr)
        return EXIT_EVAL_FREEZE
    except (SpecError, SchemaError, V4IndexError, NoticeError, MixCapError, TokenError, StateError, ParserUnavailable, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_USAGE


if __name__ == "__main__":
    raise SystemExit(main())
