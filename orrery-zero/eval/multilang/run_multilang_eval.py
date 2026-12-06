"""Executed multi-language code eval (MultiPL-E HumanEval translations + hand-written PowerShell/Bash suites).

Native execution in all modes requires explicit --allow-unsandboxed-exec; the isolated alternative is
--isolation windows-sandbox|wsl|auto (or ORRERY_EXEC_ISOLATION), documented in orrery-zero/exec_isolation/README.md.

Modes
  * model eval:   --checkpoint CKPT --langs cpp js ...        (generates with per-problem stop tokens, executes)
  * oracle eval:  --oracle-file completions.jsonl --langs cpp   (no model; rows {"name":..., "completion":...};
                  only problems named in the file are run -- exercises the pipeline end to end)
  * self-check:   --self-check                                  (runs the canonical solutions of the hand suites and
                  requires every one to pass, plus a negative control with empty completions that must all fail)

Language keys: MultiPL-E datasets are read from ``--data-dir`` (``fetch_multipl_e.py`` output): cpp cs js ts rs sh
lua java go php rb (aliases accepted, e.g. csharp, bash).  The hand suites are ``powershell_suite`` (alias ps1,
powershell) and ``bash_suite``.  A language with no toolchain, no dataset, or zero executed problems is reported as
SKIPPED with a reason and never gets a rate.

Program assembly (as in MultiPL-E): ``prompt + completion_truncated_at_first_stop_token + "\\n" + tests``.
Generated code is untrusted; see executors.py for the (non-)sandbox caveats.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

HERE = Path(__file__).resolve().parent
EVAL_DIR = HERE.parent
REPO_ROOT = HERE.parents[2]
for _p in (str(HERE), str(EVAL_DIR), str(REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from orrery.artifact_paths import resolve_work_root  # noqa: E402
WORK_ROOT = resolve_work_root(REPO_ROOT)
DEFAULT_DATA_DIR = WORK_ROOT / "orrery-zero" / "eval_data" / "multipl_e"
import executors as ex  # noqa: E402
from orrery.execution_guard import require_execution_permission  # noqa: E402
from orrery.artifact_paths import portable_value  # noqa: E402

SUITES = {
    "powershell_suite": ("ps1", HERE / "powershell_suite.jsonl"),
    "bash_suite": ("sh", HERE / "bash_suite.jsonl"),
}
STATUSES = ("pass", "fail", "compile_error", "timeout", "skipped")


# --------------------------------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------------------------------
def pass_at_k(n: int, c: int, k: int) -> float:
    """Unbiased pass@k estimator (Chen et al. 2021): 1 - C(n-c, k) / C(n, k).  Same formula as run_e1_harness."""
    if k <= 0 or n <= 0 or c <= 0:
        return 0.0
    if n - c < k:
        return 1.0
    return float(1.0 - math.comb(n - c, k) / math.comb(n, k))


def truncate_at_stop(text: str, stop_tokens: Sequence[str]) -> str:
    cut = len(text)
    for s in stop_tokens:
        if not s:
            continue
        i = text.find(s)
        if 0 <= i < cut:
            cut = i
    return text[:cut]


def assemble_program(problem: dict, completion: str) -> str:
    completion = truncate_at_stop(completion.replace("\r\n", "\n"), problem.get("stop_tokens") or [])
    return problem["prompt"] + completion + "\n" + problem["tests"]


def resolve_target(name: str) -> tuple:
    """Map a CLI language name to (report_key, exec_lang, dataset_path_or_None, note)."""
    key = name.strip().lower()
    if key in SUITES:
        lang, path = SUITES[key]
        return key, lang, path, None
    if key in ("ps1", "powershell", "pwsh"):
        lang, path = SUITES["powershell_suite"]
        return "powershell_suite", lang, path, "MultiPL-E has no PowerShell split; using the hand-written suite"
    lang = ex.normalize_lang(key)
    return lang, lang, None, None  # dataset path resolved against --data-dir


def load_problems(path: Path) -> list:
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def _status_bucket(status: str) -> str:
    return "skipped" if status == ex.STATUS_SKIPPED else status


# --------------------------------------------------------------------------------------------------
# generation (lazy torch import; reuses the E1 harness loaders)
# --------------------------------------------------------------------------------------------------
def build_generator(args: argparse.Namespace) -> tuple:
    import torch
    import run_e1_harness as H  # reuse device/dtype resolution and checkpoint loading
    from orrery.document_prompts import resolve_checkpoint_doc_start
    from transformers import StoppingCriteria, StoppingCriteriaList

    device = H.resolve_device(args.device)
    dtype = H.resolve_dtype(args.dtype, device)
    model, tok, meta = H.load_eval_model_and_tokenizer(
        args.checkpoint, tokenizer_dir=args.tokenizer_dir, device=device, dtype=dtype,
        trust_remote_code=args.trust_remote_code, local_files_only=args.local_files_only)
    manifest = json.loads(args.data_manifest.read_text(encoding="utf-8")) if args.data_manifest is not None else None
    doc_start = resolve_checkpoint_doc_start(tok, model.config, manifest=manifest, recorded=meta.get("document_start"))
    if doc_start is not None:
        meta.update(doc_start_id=doc_start[0], doc_start_kind=doc_start[1])
    sampling = args.temperature > 0
    n = args.n_samples
    if n > 1 and not sampling:
        raise SystemExit("--n-samples > 1 requires --temperature > 0")

    class StopOnTokens(StoppingCriteria):
        def __init__(self, prompt_len: int, stops: Sequence[str]) -> None:
            self.prompt_len, self.stops = prompt_len, [s for s in stops if s]

        def __call__(self, input_ids, scores, **kwargs) -> bool:
            if input_ids.shape[1] <= self.prompt_len + 1 or not self.stops:
                return False
            eos = getattr(tok, "eos_token_id", None)
            for row in range(input_ids.shape[0]):
                gen = input_ids[row, self.prompt_len:]
                if eos is not None and bool((gen == eos).any()):
                    continue
                text = tok.decode(gen.tolist(), skip_special_tokens=False)
                if any(s in text for s in self.stops):
                    continue
                return False
            return True

    def generate(prompt: str, stops: Sequence[str], index: int, *, path: str = "") -> list:
        ids, mask = H.generation_inputs(tok, prompt, device=device, doc_start=doc_start, path=path)
        plen = int(ids.shape[1])
        ctx = int(getattr(getattr(model, "config", None), "max_position_embeddings", 2048) or 2048)
        new = max(8, min(args.max_new_tokens, max(8, ctx - plen)))
        kw: dict = {"input_ids": ids, "attention_mask": mask, "max_new_tokens": new, "use_cache": True,
                    "pad_token_id": tok.pad_token_id, "stopping_criteria": StoppingCriteriaList([StopOnTokens(plen, stops)])}
        if getattr(tok, "eos_token_id", None) is not None:
            kw["eos_token_id"] = tok.eos_token_id
        if sampling:
            kw.update(do_sample=True, temperature=float(args.temperature), top_p=float(args.top_p), num_return_sequences=n)
        else:
            kw["do_sample"] = False
        torch.manual_seed(args.seed + index)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(args.seed + index)
        with torch.no_grad():
            seq = model.generate(**kw)
        return [tok.decode(seq[r, plen:].tolist(), skip_special_tokens=True) for r in range(seq.shape[0])]

    return generate, meta


# --------------------------------------------------------------------------------------------------
# evaluation core
# --------------------------------------------------------------------------------------------------
def empty_counts() -> dict:
    return {s: 0 for s in STATUSES}


def summarize_language(report_key: str, exec_lang: str, problems: list, per_problem: list, n: int,
                       note: Optional[str], tool: ex.Toolchain, ks: Sequence[int]) -> dict:
    counts = empty_counts()
    for rec in per_problem:
        for s in rec["statuses"]:
            counts[_status_bucket(s)] += 1
    executed_problems = [r for r in per_problem if any(s != ex.STATUS_SKIPPED for s in r["statuses"])]
    entry: dict = {"language": report_key, "exec_language": exec_lang, "toolchain": tool.version,
                   "problems_loaded": len(problems), "problems_executed": len(executed_problems), "counts": counts}
    if note:
        entry["note"] = note
    if not executed_problems:
        entry["status"] = "SKIPPED"
        entry["reason"] = tool.version if not tool.available else "no problems executed"
        return entry
    entry["status"] = "ok"
    entry["samples_per_problem"] = n
    pk = {}
    for k in ks:
        if k <= n:
            vals = [pass_at_k(n, sum(1 for s in r["statuses"] if s == "pass"), k) for r in executed_problems]
            pk[f"pass@{k}"] = round(sum(vals) / len(vals), 6)
    entry["pass_at_k"] = pk
    entry["pass_at_1"] = pk.get("pass@1")
    return entry


def evaluate_language(target: str, *, data_dir: Path, limit: Optional[int], n: int, tool_timeout: float,
                      compile_timeout: float, workers: int, completions_for: Callable[[dict, int], Optional[list]],
                      only_names: Optional[set], ks: Sequence[int], dump: Optional[list],
                      allow_unsandboxed_exec: bool = False) -> dict:
    report_key, exec_lang, path, note = resolve_target(target)
    tool = ex.execution_toolchains(allow_unsandboxed_exec=allow_unsandboxed_exec)[exec_lang]
    if path is None:
        path = data_dir / f"{exec_lang}.jsonl"
    if not path.is_file():
        return {"language": report_key, "status": "SKIPPED", "reason": f"dataset file missing: {path}",
                "counts": empty_counts(), "problems_loaded": 0, "problems_executed": 0}
    problems = load_problems(path)
    if only_names is not None:
        problems = [p for p in problems if p["name"] in only_names]
    if limit is not None:
        problems = problems[:limit]
    for p in problems:  # refuse before anything else, so a missing harness is never hidden behind a skipped toolchain
        if not isinstance(p.get("tests"), str) or not p["tests"].strip():
            raise ValueError("evaluation problem requires a nonempty trusted test harness")
    if not tool.available:
        per = [{"name": p["name"], "statuses": [ex.STATUS_SKIPPED]} for p in problems]
        return summarize_language(report_key, exec_lang, problems, per, n, note, tool, ks)

    jobs = []  # (problem_idx, sample_idx, program)
    for pi, p in enumerate(problems):
        comps = completions_for(p, pi)
        for si, c in enumerate(comps or []):
            jobs.append((pi, si, p["name"], c, assemble_program(p, c)))

    def run(job):
        pi, si, name, completion, program = job
        return job, ex.run_program(exec_lang, program, timeout=tool_timeout, compile_timeout=compile_timeout,
                                  allow_unsandboxed_exec=allow_unsandboxed_exec)

    statuses: list = [[] for _ in problems]
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        for job, res in pool.map(run, jobs):
            pi, si, name, completion, _ = job
            statuses[pi].append(res.status)
            if dump is not None:
                dump.append({"language": report_key, "name": name, "sample": si, "status": res.status,
                             "seconds": round(res.seconds, 3), "completion": completion,
                             "stderr_tail": res.stderr_tail[-500:]})
    per = [{"name": p["name"], "statuses": statuses[i] or [ex.STATUS_SKIPPED]} for i, p in enumerate(problems)]
    return summarize_language(report_key, exec_lang, problems, per, n, note, tool, ks)


def run_self_check(workers: int, run_timeout: float, compile_timeout: float, *, allow_unsandboxed_exec: bool = False) -> dict:
    """Canonical solutions must all pass; empty completions (negative control) must all fail."""
    out: dict = {"suites": {}, "ok": True}
    for key, (lang, path) in SUITES.items():
        problems = load_problems(path)
        tool = ex.execution_toolchains(allow_unsandboxed_exec=allow_unsandboxed_exec)[lang]
        if not tool.available:
            out["suites"][key] = {"status": "SKIPPED", "reason": tool.version}
            out["ok"] = False
            continue

        def run(item):
            mode, p = item
            comp = p["canonical"] if mode == "canonical" else ""
            return mode, p["name"], ex.run_program(lang, assemble_program(p, comp), timeout=run_timeout,
                                                   compile_timeout=compile_timeout, allow_unsandboxed_exec=allow_unsandboxed_exec)

        items = [(m, p) for m in ("canonical", "negative_control") for p in problems]
        with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
            results = list(pool.map(run, items))
        canon = [r for r in results if r[0] == "canonical"]
        neg = [r for r in results if r[0] == "negative_control"]
        canon_pass = sum(1 for _, _, r in canon if r.passed)
        neg_fail = sum(1 for _, _, r in neg if not r.passed)
        failed = [{"name": n, "status": r.status, "stderr": r.stderr_tail[-200:]} for _, n, r in canon if not r.passed]
        survivors = [n for _, n, r in neg if r.passed]
        out["suites"][key] = {"status": "ok", "tasks": len(problems), "canonical_pass": canon_pass,
                              "canonical_failed": failed, "negative_control_fail": neg_fail,
                              "negative_control_survivors": survivors}
        if canon_pass != len(problems):
            out["ok"] = False
    return out


# --------------------------------------------------------------------------------------------------
def parse_args(argv: Optional[list] = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", default=None, help="HF id / Orrery release dir / .pt state (see run_e1_harness)")
    ap.add_argument("--tokenizer-dir", type=Path, default=None)
    ap.add_argument("--data-manifest", type=Path, default=None, help="Training document format for model prompts")
    ap.add_argument("--langs", nargs="+", default=["cpp", "cs", "js", "ts", "rs", "sh", "powershell_suite", "bash_suite"])
    ap.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    ap.add_argument("--n-samples", type=int, default=1, help="1 with temperature 0 = greedy pass@1")
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--max-new-tokens", type=int, default=384)
    ap.add_argument("--limit", type=int, default=None, help="first N problems per language")
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--dtype", default="auto")
    ap.add_argument("--trust-remote-code", action="store_true")
    ap.add_argument("--local-files-only", action="store_true")
    ap.add_argument("--workers", type=int, default=4, help="parallel executions")
    ap.add_argument("--timeout", type=float, default=ex.DEFAULT_RUN_TIMEOUT)
    ap.add_argument("--compile-timeout", type=float, default=ex.DEFAULT_COMPILE_TIMEOUT)
    ap.add_argument("--oracle-file", type=Path, default=None, help="jsonl {name, completion}; skips the model")
    ap.add_argument("--allow-unsandboxed-exec", action="store_true")
    ap.add_argument("--isolation", choices=("windows-sandbox", "wsl", "auto"), default=None,
                    help="run samples in an isolation backend (sets ORRERY_EXEC_ISOLATION); see exec_isolation/README.md")
    ap.add_argument("--self-check", action="store_true", help="run canonical solutions of the hand suites (needs 200/200)")
    ap.add_argument("--dump-samples", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=Path("multilang_report.json"))
    return ap.parse_args(argv)


def main(argv: Optional[list] = None) -> dict:
    args = parse_args(argv)
    if args.isolation:
        os.environ["ORRERY_EXEC_ISOLATION"] = args.isolation
    if os.environ.get("ORRERY_EXEC_ISOLATION") and args.workers != 1:
        print("note: an isolation backend serves one job at a time; using --workers 1")
        args.workers = 1
    if args.allow_unsandboxed_exec:
        require_execution_permission(True)
    toolchains = {k: {"available": t.available, "version": t.version}
                  for k, t in ex.execution_toolchains(allow_unsandboxed_exec=bool(args.allow_unsandboxed_exec)).items()}
    report: dict = {"schema": "orrery-multilang-eval-v1", "toolchains": toolchains, "created_unix": int(time.time())}

    if args.self_check:
        sc = run_self_check(args.workers, args.timeout, args.compile_timeout, allow_unsandboxed_exec=args.allow_unsandboxed_exec)
        report.update(mode="self-check", self_check=sc)
        for key, s in sc["suites"].items():
            if s["status"] == "ok":
                print(f"{key}: canonical {s['canonical_pass']}/{s['tasks']} pass; negative control "
                      f"{s['negative_control_fail']}/{s['tasks']} fail")
                for f in s["canonical_failed"]:
                    print("  CANONICAL FAIL", f["name"], f["status"], f["stderr"].strip()[:160])
            else:
                print(f"{key}: SKIPPED ({s['reason']})")
        total = sum(s.get("canonical_pass", 0) for s in sc["suites"].values())
        count = sum(s.get("tasks", 0) for s in sc["suites"].values())
        print(f"self-check total: {total}/{count}")
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(portable_value(report, REPO_ROOT), indent=2) + "\n", encoding="utf-8")
        if not sc["ok"]:
            raise SystemExit(1)
        return report

    only_names: Optional[set] = None
    oracle: dict = {}
    generate = None
    if args.oracle_file is not None:
        for row in load_problems(args.oracle_file):
            oracle[row["name"]] = row["completion"]
        only_names = set(oracle)
        report["mode"] = "oracle"
    else:
        if not args.checkpoint:
            raise SystemExit("--checkpoint is required unless --oracle-file or --self-check is used")
        generate, meta = build_generator(args)
        report.update(mode="model", checkpoint=args.checkpoint, model_meta={k: str(v) for k, v in meta.items()},
                      temperature=args.temperature, n_samples=args.n_samples, max_new_tokens=args.max_new_tokens)

    n = 1 if oracle else args.n_samples
    dump: Optional[list] = [] if args.dump_samples else None
    ks = (1, 10, 100)
    results = {}
    for target in args.langs:
        _, exec_lang, _, _ = resolve_target(target)

        def completions_for(problem: dict, index: int, extension: str = exec_lang) -> Optional[list]:
            name = problem["name"]
            if oracle:
                return [oracle[name]]
            return generate(problem["prompt"], problem.get("stop_tokens") or [], index, path=f"{name}.{extension}")

        entry = evaluate_language(target, data_dir=args.data_dir, limit=args.limit, n=n, tool_timeout=args.timeout,
                                  compile_timeout=args.compile_timeout, workers=args.workers,
                                  completions_for=completions_for, only_names=only_names, ks=ks, dump=dump,
                                  allow_unsandboxed_exec=args.allow_unsandboxed_exec)
        results[entry["language"]] = entry
        c = entry["counts"]
        head = (f"{entry['language']}: SKIPPED ({entry['reason']})" if entry["status"] == "SKIPPED"
                else f"{entry['language']}: pass@1={entry['pass_at_1']:.4f} over {entry['problems_executed']} problems")
        print(f"{head}  counts={json.dumps(c)}")
    report["results"] = results
    from orrery.exec_isolation import isolation_counters
    counters = isolation_counters()  # not_quiet_samples / untrusted_tooluse_samples etc. of the isolation sessions that ran this eval
    if counters:
        report["isolation"] = counters
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(portable_value(report, REPO_ROOT), indent=2) + "\n", encoding="utf-8")
    if dump is not None:
        args.dump_samples.parent.mkdir(parents=True, exist_ok=True)
        with open(args.dump_samples, "w", encoding="utf-8") as f:
            for r in dump:
                f.write(json.dumps(r) + "\n")
    return report


if __name__ == "__main__":
    main()
