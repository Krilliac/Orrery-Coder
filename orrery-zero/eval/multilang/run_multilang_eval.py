"""Executed multi-language code eval (MultiPL-E HumanEval translations + hand-written PowerShell/Bash suites).

Native execution in all modes requires explicit --allow-unsandboxed-exec; the isolated alternative is
--isolation windows-sandbox|wsl|auto (or ORRERY_EXEC_ISOLATION), documented in orrery-zero/exec_isolation/README.md.

Modes
  * model eval:   --checkpoint CKPT --langs cpp js ...        (generates with per-problem stop tokens, executes)
  * server eval:  --backend llamacpp-server --server-url URL --tokenizer-dir DIR --langs ...   (same as model eval, but
                  the completions come from a running llama-server /completion; prompts are tokenized here, exactly as
                  on the HF path, and sent as token ids with cache_prompt=false; the server's reported prompt-token
                  count must equal what was sent, else AntiCacheViolation and the run is void)
  * oracle eval:  --oracle-file completions.jsonl --langs cpp   (no model; rows {"name":..., "completion":...};
                  only problems named in the file are run -- exercises the pipeline end to end)
  * self-check:   --self-check                                  (runs the canonical solutions of the hand suites and
                  requires every one to pass, plus a negative control with empty completions that must all fail;
                  exits non-zero on a canonical failure OR a negative-control survivor)

Oracle rows may carry a ``language`` field ({"language": "cpp", "name":..., "completion":...}); rows without one are
only accepted when a single language is run (MultiPL-E uses the same problem names in every language).

Infrastructure failures (process launch refused, transient isolation backend errors) are reported as ``infra_error``,
never as a model failure.  Their problems are counted as failures in the rate (a lower bound, so a flaky backend can never
raise a score; the executed-only rate is recorded next to it as ``pass_at_k_executed_only``), the entry carries
``infra_incomplete``, a run of consecutive infra errors stops the language early, and ``main`` exits 2 after writing the
report unless ``--allow-infra-errors`` is given.  Problems with skipped samples (a toolchain that came back mid-run) are
kept in the denominator the same way (``skipped_incomplete``, ``problems_skipped``) and trip the same exit.  A sandbox
``untrusted_result`` (hostile or unstoppable sample output) is the sample's own failure, never infra.  A backend that overruns the wall limit is a ``timeout`` (a model
failure), and refusals that no retry can change (permission, untrusted input with VM reuse, bad timeouts) abort the run.
The report and ``--dump-samples`` file are rewritten after every language, and ``--completions-cache`` makes model
generation resumable.

Oracle files are external completions, i.e. model input: they run in the same containment as model samples.  Only the
self-check canonical and negative-control runs are trusted by default; ``--trusted-oracle`` declares an oracle file
repo-authored (the only way it may share a reused VM under ``trusted_input_batching``).

Language keys: MultiPL-E datasets are read from ``--data-dir`` (``fetch_multipl_e.py`` output): cpp cs js ts rs sh
lua java go php rb (aliases accepted, e.g. csharp, bash).  The hand suites are ``powershell_suite`` (alias ps1,
powershell) and ``bash_suite``.  A language with no toolchain, no dataset, or zero executed problems is reported as
SKIPPED with a reason and never gets a rate.

Program assembly (as in MultiPL-E): ``prompt + completion_truncated_at_first_stop_token + "\\n" + tests``.
Generated code is untrusted; see executors.py for the (non-)sandbox caveats.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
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
STATUSES = ("pass", "fail", "compile_error", "timeout", "skipped", "infra_error", "over_window")
STATUS_OVER_WINDOW = "over_window"
# Completion placeholder (JSON null, so it survives the completions cache) for a sample whose prompt left no position to
# generate in: nothing is generated or executed; the sample is an ``over_window`` failure that stays in the denominator.
OVER_WINDOW = None
# Generation-budget policy version, part of every completions-cache key. "strict-v1" = min(requested, remaining) with no
# 8-token floor and over_window for a full window; caches written under the old floor ("max(8, ...)") have no such key
# component, so they are never reused (their completions were generated with a different budget).
BUDGET_POLICY = "strict-v1"
OVER_WINDOW_DENOMINATOR = ("counted as a failure in pass@k (the problem stays in the denominator, never executed); "
                           "listed in 'names'")
INFRA_RETRIES = 2  # extra attempts for one sample after the backend raised
INFRA_RETRY_DELAY_S = 1.0
MAX_CONSECUTIVE_INFRA = 5  # then the rest of the language is marked infra_error: a dead backend fails fast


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


def load_oracle(path: Path, targets: Sequence[str]) -> dict:
    """Oracle completions keyed by ``(exec_lang or None, name)``.

    MultiPL-E reuses problem names across languages, so a row either names its ``language`` or the run must be
    single-language.  Duplicate keys are refused instead of silently overwriting each other.
    """
    exec_langs = []
    for target in targets:
        lang = resolve_target(target)[1]
        if lang not in exec_langs:
            exec_langs.append(lang)
    oracle: dict = {}
    for row in load_problems(path):
        raw = row.get("language")
        if raw is None:
            if len(exec_langs) != 1:
                raise ValueError("oracle rows without a 'language' field are only accepted for a single --langs entry "
                                 "(problem names repeat across languages)")
            lang = None
        else:
            lang = resolve_target(str(raw))[1]
        key = (lang, row["name"])
        if key in oracle:
            raise ValueError(f"duplicate oracle row for language={lang!r} name={row['name']!r}")
        oracle[key] = row["completion"]
    return oracle


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def dataset_provenance(path: Path, lang: str, data_dir: Optional[Path]) -> tuple:
    """``(info, error)`` for one dataset file.

    ``info`` always carries the file's sha256.  For a MultiPL-E file (``data_dir`` given) the sha256 is compared with the
    fetch manifest: a manifest that exists but has no entry for ``lang``, or an entry with a different digest, is an
    error (the file is stale or edited).  Without a manifest the file is accepted but recorded ``verified: False``.
    """
    info = {"path": str(path), "sha256": sha256_file(path), "revision": None, "verified": False}
    if data_dir is None:
        return info, None
    manifest_path = Path(data_dir) / "manifest.json"
    if not manifest_path.is_file():
        return info, None
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        files = manifest.get("files") or {}
    except (OSError, ValueError, AttributeError):
        return info, f"{manifest_path} is unreadable"
    info["revision"] = manifest.get("revision")
    entry = files.get(lang) if isinstance(files, dict) else None
    if not isinstance(entry, dict) or not entry.get("sha256"):
        return info, f"{manifest_path} has no recorded sha256 for {lang!r} (stale file or failed fetch)"
    if entry["sha256"] != info["sha256"]:
        return info, f"sha256 of {path.name} differs from {manifest_path.name} (edited or from another revision)"
    info["verified"] = True
    return info, None


def path_fingerprint(value: Any) -> Optional[str]:
    """Cheap identity of a checkpoint / tokenizer path: size and mtime of the file, or of every file under a directory.

    Returns None for a value that is not an existing path (a hub id), so a resumed run never reuses completions
    that were generated by a different file written to the same path.
    """
    if value is None:
        return None
    path = Path(str(value))
    try:
        if path.is_file():
            st = path.stat()
            return f"file:{st.st_size}:{st.st_mtime_ns}"
        if path.is_dir():
            h = hashlib.sha256()
            for f in sorted(p for p in path.rglob("*") if p.is_file()):
                st = f.stat()
                h.update(f"{f.relative_to(path).as_posix()}:{st.st_size}:{st.st_mtime_ns}\n".encode("utf-8"))
            return "dir:" + h.hexdigest()
    except OSError as exc:
        return f"unreadable:{type(exc).__name__}"
    return None


class CompletionCache:
    """Append-only JSONL cache of generated completions, so a crashed model eval resumes without regenerating.

    A row is keyed by the generation settings (``context``), the language, the problem name and the prompt digest.
    Not thread safe by itself: generation is serial in ``main``.
    """

    def __init__(self, path: Optional[Path], context: dict) -> None:
        self.path = path
        self._context = dict(context)
        self._rows: dict = {}
        if path is not None and Path(path).is_file():
            with open(path, encoding="utf-8") as f:
                for line in f:
                    try:
                        row = json.loads(line)
                        self._rows[row["key"]] = list(row["completions"])
                    except (ValueError, KeyError, TypeError):
                        continue  # a torn last line from a crash

    def key(self, lang: str, problem: dict) -> str:
        digest = hashlib.sha256(str(problem.get("prompt", "")).encode("utf-8")).hexdigest()
        return json.dumps({**self._context, "lang": lang, "name": problem["name"], "prompt_sha256": digest},
                          sort_keys=True, default=str)

    def get(self, lang: str, problem: dict) -> Optional[list]:
        return self._rows.get(self.key(lang, problem))

    def put(self, lang: str, problem: dict, completions: list) -> None:
        key = self.key(lang, problem)
        self._rows[key] = list(completions)
        if self.path is not None:
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
            with open(self.path, "a", encoding="utf-8", newline="\n") as f:
                f.write(json.dumps({"key": key, "completions": list(completions)}) + "\n")
                f.flush()


def _status_bucket(status: str) -> str:
    return "skipped" if status == ex.STATUS_SKIPPED else status


# --------------------------------------------------------------------------------------------------
# generation (lazy torch import; reuses the E1 harness loaders)
# --------------------------------------------------------------------------------------------------
class AntiCacheViolation(RuntimeError):
    """The server's reported prompt-token count differs from the prompt that was sent: prompt caching or a hidden
    prompt rewrite made the run unreliable, so every result of that run is void (C13-C)."""


def reported_prompt_tokens(response: dict) -> int:
    """Prompt tokens a llama-server ``/completion`` response says it actually PROCESSED: ``timings.prompt_n``.

    UNVERIFIED against the pinned Sonder-Inference runtime. ``timings.prompt_n`` is documented for upstream llama.cpp
    master, and the installed Ollama llama-server build (commit 52f6e0247) reported it equal to the sent prompt length
    in test_quant_gate_real_export.py. Per the llama.cpp server README ``timings.prompt_n`` is the number of prompt tokens
    processed, while the top-level ``tokens_evaluated`` is the TOTAL prompt length even when a cached prefix was reused
    (total context = prompt_n + cache_n + predicted_n). So ``tokens_evaluated`` alone cannot detect caching and is never
    accepted as the count: ``timings.prompt_n`` is required (a response without it raises, so an unknown runtime fails
    closed). A missing ``timings.cache_n`` / ``tokens_cached`` is read as 0; a non-integer or non-zero one voids the run,
    because cache_prompt=false must reuse nothing. ``tokens_evaluated``, when present, is a cross-check: it must equal
    ``prompt_n`` (``cache_n`` is 0 by then).
    """
    timings = response.get("timings")
    if not isinstance(timings, dict) or isinstance(timings.get("prompt_n"), bool) or not isinstance(timings.get("prompt_n"), int):
        raise AntiCacheViolation("server response reports no timings.prompt_n (tokens_evaluated alone cannot detect prompt caching)")
    prompt_n = int(timings["prompt_n"])
    cache_n = timings.get("cache_n", 0)
    cached = response.get("tokens_cached", 0)
    for name, val in (("timings.cache_n", cache_n), ("tokens_cached", cached)):
        if not isinstance(val, int) or isinstance(val, bool):
            raise AntiCacheViolation(f"server response has a non-integer {name}")
    if cache_n != 0:
        raise AntiCacheViolation(f"server reused {cache_n} cached prompt tokens (timings.cache_n) with cache_prompt=false")
    evaluated = response.get("tokens_evaluated")
    if isinstance(evaluated, int) and not isinstance(evaluated, bool) and evaluated != prompt_n:
        raise AntiCacheViolation(f"server reports conflicting prompt-token counts: timings.prompt_n={prompt_n}, tokens_evaluated={evaluated}")
    return prompt_n


class LlamaServerClient:
    """Minimal blocking client for llama-server ``/completion`` (http/https only, no proxies, one request at a time)."""

    def __init__(self, base_url: str, *, timeout: float = 600.0) -> None:
        parsed = urllib.parse.urlparse(base_url)
        if parsed.scheme not in ("http", "https") or not parsed.netloc:
            raise ValueError(f"--server-url must be an http(s) URL, got {base_url!r}")
        self.base_url = base_url.rstrip("/")
        self.timeout = float(timeout)
        self._opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def post(self, path: str, payload: dict) -> dict:
        req = urllib.request.Request(self.base_url + path, data=json.dumps(payload).encode("utf-8"),
                                     headers={"Content-Type": "application/json"}, method="POST")
        with self._opener.open(req, timeout=self.timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def complete(self, prompt_ids: Sequence[int], *, n_predict: int, stops: Sequence[str], seed: int,
                 temperature: float, top_p: float) -> dict:
        """One completion. Raises ``AntiCacheViolation`` unless the server evaluated exactly ``len(prompt_ids)`` tokens."""
        ids = [int(t) for t in prompt_ids]
        response = self.post("/completion", {
            "prompt": ids, "n_predict": int(n_predict), "stop": [s for s in stops if s], "cache_prompt": False,
            "seed": int(seed), "temperature": float(temperature), "top_p": float(top_p), "stream": False})
        reported = reported_prompt_tokens(response)
        if reported != len(ids):
            raise AntiCacheViolation(f"sent {len(ids)} prompt tokens but the server evaluated {reported}")
        if not isinstance(response.get("content"), str):
            raise AntiCacheViolation("server response has no text 'content'")
        return response


def load_recorded_document_start(path: Optional[Path]) -> Optional[dict]:
    """The ``document_start`` record (``{"id", "kind"}``) from a checkpoint ``config.json`` (file, or a directory holding one)."""
    if path is None:
        return None
    p = Path(path)
    if p.is_dir():
        p = p / "config.json"
    if not p.is_file():
        raise SystemExit(f"--checkpoint-config {p} does not exist")
    record = json.loads(p.read_text(encoding="utf-8")).get("document_start")
    if record is None:
        return None
    if not isinstance(record, dict) or "id" not in record or "kind" not in record:
        raise SystemExit(f"{p}: document_start must be an object with 'id' and 'kind'")
    return record


def resolve_server_doc_start(tok: Any, args: argparse.Namespace) -> Optional[tuple]:
    """Document opener for the server backend, resolved like the HF path: manifest, else the checkpoint config record,
    else the tokenizer mark. ``None`` means plain ``tok(prompt)`` prompts."""
    manifest = json.loads(args.data_manifest.read_text(encoding="utf-8")) if args.data_manifest is not None else None
    recorded = load_recorded_document_start(getattr(args, "checkpoint_config", None))
    from orrery.document_prompts import resolve_checkpoint_doc_start
    return resolve_checkpoint_doc_start(tok, None, manifest=manifest, recorded=recorded)


def build_server_generator(args: argparse.Namespace) -> tuple:
    """Generator with the same ``generate(prompt, stops, index, *, path)`` shape as the HF path, backed by llama-server."""
    from orrery.document_prompts import encode_document_prompt
    from run_e1_harness import plan_new_tokens as _plan
    from transformers import PreTrainedTokenizerFast

    def plan_new_tokens(window: Optional[int], plen: int, requested: int) -> int:
        # Without --context-window the server enforces its own n_ctx, so only the request itself is bounded here.
        return _plan(window, plen, requested) if window else _plan(plen + int(requested), plen, requested)

    if not args.server_url:
        raise SystemExit("--backend llamacpp-server requires --server-url")
    if not args.tokenizer_dir:
        raise SystemExit("--backend llamacpp-server requires --tokenizer-dir (prompts are tokenized here, as on the HF path)")
    tok = PreTrainedTokenizerFast.from_pretrained(str(args.tokenizer_dir), local_files_only=True)
    doc_start = resolve_server_doc_start(tok, args)
    sampling = args.temperature > 0
    n = args.n_samples
    if n > 1 and not sampling:
        raise SystemExit("--n-samples > 1 requires --temperature > 0")
    client = LlamaServerClient(args.server_url, timeout=float(getattr(args, "server_timeout", 600.0)))
    meta: dict = {"backend": "llamacpp-server", "server_url": args.server_url, "cache_prompt": False}
    meta.update(doc_start_id=doc_start[0] if doc_start is not None else None,
                doc_start_kind=doc_start[1] if doc_start is not None else "plain")

    def generate(prompt: str, stops: Sequence[str], index: int, *, path: str = "") -> list:
        if doc_start is not None:
            ids = encode_document_prompt(tok, prompt, doc_start, path=path)
        else:
            ids = tok(prompt, add_special_tokens=True)["input_ids"]
        new = plan_new_tokens(getattr(args, "context_window", None), len(ids), args.max_new_tokens)
        if new == 0:
            return [OVER_WINDOW] * n
        out = []
        for k in range(n):
            seed = args.seed + index + k * 1_000_003
            out.append(client.complete(ids, n_predict=new, stops=stops, seed=seed,
                                       temperature=float(args.temperature), top_p=float(args.top_p))["content"])
        return out

    return generate, meta


def build_generator(args: argparse.Namespace) -> tuple:
    if getattr(args, "backend", "hf") == "llamacpp-server":
        return build_server_generator(args)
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
        if getattr(args, "context_window", None):  # an explicit evaluated window never exceeds the model's own context
            ctx = min(ctx, int(args.context_window))
        new = H.plan_new_tokens(ctx, plen, args.max_new_tokens)
        if new == 0:
            return [OVER_WINDOW] * n
        kw: dict = {"input_ids": ids, "attention_mask": mask, "max_new_tokens": new, "use_cache": True,
                    "pad_token_id": tok.pad_token_id, "stopping_criteria": StoppingCriteriaList([StopOnTokens(plen, stops)])}
        if getattr(tok, "eos_token_id", None) is not None:
            kw["eos_token_id"] = tok.eos_token_id
        if not sampling:
            kw["do_sample"] = False
            torch.manual_seed(args.seed + index)
            if device.type == "cuda":
                torch.cuda.manual_seed_all(args.seed + index)
            with torch.no_grad():
                seq = model.generate(**kw)
            return [tok.decode(seq[r, plen:].tolist(), skip_special_tokens=True) for r in range(seq.shape[0])]
        # Sampling: the n samples are drawn in chunks so the KV cache never holds more than --sample-batch sequences.
        batch = max(1, int(args.sample_batch))
        out: list = []
        for start in range(0, n, batch):
            kw.update(do_sample=True, temperature=float(args.temperature), top_p=float(args.top_p),
                      num_return_sequences=min(batch, n - start))
            seed = args.seed + index + start * 1_000_003
            torch.manual_seed(seed)
            if device.type == "cuda":
                torch.cuda.manual_seed_all(seed)
            with torch.no_grad():
                seq = model.generate(**kw)
            out.extend(tok.decode(seq[r, plen:].tolist(), skip_special_tokens=True) for r in range(seq.shape[0]))
        return out

    return generate, meta


# --------------------------------------------------------------------------------------------------
# evaluation core
# --------------------------------------------------------------------------------------------------
def empty_counts() -> dict:
    return {s: 0 for s in STATUSES}


def summarize_language(report_key: str, exec_lang: str, problems: list, per_problem: list, n: int,
                       note: Optional[str], tool: ex.Toolchain, ks: Sequence[int], *, skip_reasons: Sequence[str] = (),
                       infra_reasons: Sequence[str] = (), dataset: Optional[dict] = None,
                       pwsh_crash_banner_fails: int = 0) -> dict:
    counts = empty_counts()
    for rec in per_problem:
        for s in rec["statuses"]:
            counts[_status_bucket(s)] += 1
    lost = (ex.STATUS_SKIPPED, ex.STATUS_INFRA_ERROR)
    # A problem is scored only when every one of its samples really ran; skipped or infra-failed samples are not model results.
    executed_problems = [r for r in per_problem if r["statuses"] and not any(s in lost for s in r["statuses"])]
    infra_problems = [r for r in per_problem if any(s == ex.STATUS_INFRA_ERROR for s in r["statuses"])]
    # Problems with a skipped sample (e.g. the C# restore failed for a while) are not model results either, but dropping
    # them would score a silent subset; they stay in the denominator like infra problems.
    skipped_problems = [r for r in per_problem if any(s == ex.STATUS_SKIPPED for s in r["statuses"])
                        and not any(s == ex.STATUS_INFRA_ERROR for s in r["statuses"])]
    entry: dict = {"language": report_key, "exec_language": exec_lang, "toolchain": tool.version,
                   "problems_loaded": len(problems), "problems_executed": len(executed_problems), "counts": counts}
    if dataset is not None:
        entry["dataset"] = dataset
    if exec_lang == "ps1":
        # Informational only: fails whose stderr carried pwsh's crash banner (a real intermittent pwsh crash is scored as the
        # sample's fail).  It never feeds counts, pass@k or any infra decision.
        entry["pwsh_crash_banner_fails"] = pwsh_crash_banner_fails
    over_names = [r["name"] for r in per_problem if STATUS_OVER_WINDOW in r["statuses"]]
    if over_names:
        entry["over_window"] = {"problems": len(over_names), "names": over_names, "denominator": OVER_WINDOW_DENOMINATOR}
    if note:
        entry["note"] = note
    if infra_problems:
        entry["problems_infra_error"] = len(infra_problems)
        entry["infra_error_reason"] = next((r for r in infra_reasons if r), "infrastructure failure (no detail)")
    if skipped_problems and executed_problems:
        entry["problems_skipped"] = len(skipped_problems)
        entry["skipped_incomplete"] = True
        entry["skipped_reason"] = next((r for r in skip_reasons if r), "toolchain unavailable for some samples")
    if not executed_problems:
        if infra_problems:
            entry["status"] = "INFRA_ERROR"
            entry["reason"] = entry["infra_error_reason"]
        else:
            entry["status"] = "SKIPPED"
            entry["reason"] = (tool.version if not tool.available
                               else next((r for r in skip_reasons if r), "no problems executed"))
        return entry
    entry["status"] = "ok"
    entry["samples_per_problem"] = n
    # Conservative: a problem whose samples hit an infrastructure error stays in the denominator, scored only on the
    # samples that really passed, so infrastructure trouble can lower a rate but never raise it.
    scored = executed_problems + infra_problems + skipped_problems
    pk, executed_only = {}, {}
    for k in ks:
        if k <= n:
            vals = [pass_at_k(n, sum(1 for s in r["statuses"] if s == "pass"), k) for r in scored]
            pk[f"pass@{k}"] = round(sum(vals) / len(vals), 6)
            only = [pass_at_k(n, sum(1 for s in r["statuses"] if s == "pass"), k) for r in executed_problems]
            executed_only[f"pass@{k}"] = round(sum(only) / len(only), 6)
    entry["pass_at_k"] = pk
    entry["pass_at_1"] = pk.get("pass@1")
    if infra_problems:
        entry["infra_incomplete"] = True
    if infra_problems or skipped_problems:
        entry["problems_scored"] = len(scored)
        entry["pass_at_k_executed_only"] = executed_only
    return entry


def run_sample(lang: str, program: str, *, tool_timeout: float, compile_timeout: float, allow_unsandboxed_exec: bool,
               trusted_input: bool, retries: int = INFRA_RETRIES) -> ex.ExecResult:
    """Execute one program.

    * A backend that overruns the wall limit used the sample's whole budget: ``timeout``, a model failure, no retry.
    * Deterministic refusals (``ConfigurationRefused``, ``ValueError`` for bad timeouts) propagate at once; retrying them
      only burns budget and would hide a configuration or programming error as ``infra_error``.
    * Any other backend failure is retried, then returned as ``infra_error`` instead of raised.
    """
    reason = ""
    for attempt in range(retries + 1):
        if attempt:
            time.sleep(INFRA_RETRY_DELAY_S * attempt)
        try:
            return ex.run_program(lang, program, timeout=tool_timeout, compile_timeout=compile_timeout,
                                  allow_unsandboxed_exec=allow_unsandboxed_exec, trusted_input=trusted_input)
        except ex.BackendWallExceeded as exc:
            return ex.ExecResult(False, ex.STATUS_TIMEOUT, "", f"[isolation wall limit] {str(exc)[:300]}",
                                 float(exc.seconds))
        except (ex.ConfigurationRefused, ValueError):
            raise
        except Exception as exc:  # noqa: BLE001 - KeyboardInterrupt/SystemExit still propagate
            reason = f"{type(exc).__name__}: {str(exc)[:300]}"
    return ex.ExecResult(False, ex.STATUS_INFRA_ERROR, "", reason, 0.0)


def evaluate_language(target: str, *, data_dir: Path, limit: Optional[int], n: int, tool_timeout: float,
                      compile_timeout: float, workers: int, completions_for: Callable[[dict, int], Optional[list]],
                      only_names: Optional[set], ks: Sequence[int], dump: Optional[list],
                      allow_unsandboxed_exec: bool = False, trusted_input: bool = False,
                      max_consecutive_infra: int = MAX_CONSECUTIVE_INFRA) -> dict:
    report_key, exec_lang, path, note = resolve_target(target)
    tool = ex.execution_toolchains(allow_unsandboxed_exec=allow_unsandboxed_exec)[exec_lang]
    from_data_dir = path is None
    if from_data_dir:
        path = data_dir / f"{exec_lang}.jsonl"
    if not path.is_file():
        return {"language": report_key, "status": "SKIPPED", "reason": f"dataset file missing: {path}",
                "counts": empty_counts(), "problems_loaded": 0, "problems_executed": 0}
    dataset, integrity_error = dataset_provenance(path, exec_lang, data_dir if from_data_dir else None)
    if integrity_error:
        return {"language": report_key, "status": "SKIPPED", "reason": f"dataset integrity: {integrity_error}",
                "counts": empty_counts(), "problems_loaded": 0, "problems_executed": 0, "dataset": dataset}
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
        return summarize_language(report_key, exec_lang, problems, per, n, note, tool, ks, dataset=dataset)

    jobs = []  # (problem_idx, sample_idx, program)
    for pi, p in enumerate(problems):
        comps = completions_for(p, pi)
        for si, c in enumerate(comps or []):
            jobs.append((pi, si, p["name"], c, "" if c is OVER_WINDOW else assemble_program(p, c)))

    abort = threading.Event()
    streak = {"n": 0}
    streak_lock = threading.Lock()

    def run(job):
        pi, si, name, completion, program = job
        if abort.is_set():
            return job, ex.ExecResult(False, ex.STATUS_INFRA_ERROR, "",
                                      f"not run: {max_consecutive_infra} consecutive infrastructure errors", 0.0)
        if completion is OVER_WINDOW:
            return job, ex.ExecResult(False, STATUS_OVER_WINDOW, "", "prompt leaves no position inside the evaluation window", 0.0)
        res = run_sample(exec_lang, program, tool_timeout=tool_timeout, compile_timeout=compile_timeout,
                         allow_unsandboxed_exec=allow_unsandboxed_exec, trusted_input=trusted_input)
        with streak_lock:  # counted as samples finish, so a dead backend stops the queue without waiting for the reader
            streak["n"] = streak["n"] + 1 if res.status == ex.STATUS_INFRA_ERROR else 0
            if max_consecutive_infra > 0 and streak["n"] >= max_consecutive_infra:
                abort.set()
        return job, res

    statuses: list = [[] for _ in problems]
    skip_reasons: list = []
    infra_reasons: list = []
    banner_fails = 0
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        for job, res in pool.map(run, jobs):
            pi, si, name, completion, _ = job
            statuses[pi].append(res.status)
            if res.status == ex.STATUS_SKIPPED:
                skip_reasons.append(res.stderr_tail)
            if res.status == ex.STATUS_INFRA_ERROR:
                infra_reasons.append(res.stderr_tail)
            if exec_lang == "ps1" and ex.is_pwsh_crash_banner_fail(res):
                banner_fails += 1
            if dump is not None:
                dump.append({"language": report_key, "name": name, "sample": si, "status": res.status,
                             "seconds": round(res.seconds, 3), "completion": completion,
                             "stderr_tail": res.stderr_tail[-500:]})
    per = [{"name": p["name"], "statuses": statuses[i] or [ex.STATUS_SKIPPED]} for i, p in enumerate(problems)]
    return summarize_language(report_key, exec_lang, problems, per, n, note, tool, ks, skip_reasons=skip_reasons,
                              infra_reasons=infra_reasons, dataset=dataset,
                              pwsh_crash_banner_fails=banner_fails)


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
            return mode, p["name"], run_sample(lang, assemble_program(p, comp), tool_timeout=run_timeout,
                                               compile_timeout=compile_timeout,
                                               allow_unsandboxed_exec=allow_unsandboxed_exec, trusted_input=True)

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
                              "negative_control_survivors": survivors, "sha256": sha256_file(path)}
        if canon_pass != len(problems) or survivors:
            out["ok"] = False
    return out


# --------------------------------------------------------------------------------------------------
def _positive_int(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError(f"must be >= 1, got {value}")
    return value


def parse_args(argv: Optional[list] = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", default=None, help="HF id / Orrery release dir / .pt state (see run_e1_harness)")
    ap.add_argument("--backend", choices=("hf", "llamacpp-server"), default="hf",
                    help="where completions come from: the in-process HF path, or a running llama-server (needs --server-url "
                         "and --tokenizer-dir; --checkpoint is then not used)")
    ap.add_argument("--server-url", default=None, help="llama-server base URL, e.g. http://127.0.0.1:8080")
    ap.add_argument("--server-timeout", type=float, default=600.0, help="seconds per /completion request")
    ap.add_argument("--tokenizer-dir", type=Path, default=None)
    ap.add_argument("--data-manifest", type=Path, default=None, help="Training document format for model prompts")
    ap.add_argument("--checkpoint-config", type=Path, default=None,
                    help="llamacpp-server backend: the checkpoint's config.json (or its directory) whose document_start record "
                         "frames prompts exactly as on the HF path")
    ap.add_argument("--langs", nargs="+", default=["cpp", "cs", "js", "ts", "rs", "sh", "powershell_suite", "bash_suite"])
    ap.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    ap.add_argument("--n-samples", type=int, default=1, help="1 with temperature 0 = greedy pass@1")
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--max-new-tokens", type=_positive_int, default=384)
    ap.add_argument("--context-window", type=int, default=None,
                    help="evaluated window in tokens (prompt + new); a prompt that fills it is reported over_window and not "
                         "generated. HF default: the model's max_position_embeddings; the server backend then relies on its n_ctx")
    ap.add_argument("--limit", type=int, default=None, help="first N problems per language")
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--dtype", default="auto")
    ap.add_argument("--trust-remote-code", action="store_true")
    ap.add_argument("--local-files-only", action="store_true")
    ap.add_argument("--workers", type=int, default=4, help="parallel executions")
    ap.add_argument("--timeout", type=float, default=ex.DEFAULT_RUN_TIMEOUT)
    ap.add_argument("--compile-timeout", type=float, default=ex.DEFAULT_COMPILE_TIMEOUT)
    ap.add_argument("--oracle-file", type=Path, default=None,
                    help="jsonl {name, completion[, language]}; skips the model. Rows without 'language' need a single --langs entry")
    ap.add_argument("--sample-batch", type=int, default=20,
                    help="sequences per model.generate call when sampling (bounds KV-cache memory for large --n-samples)")
    ap.add_argument("--completions-cache", type=Path, default=None,
                    help="append-only jsonl of generated completions; reruns with the same settings reuse them (resume)")
    ap.add_argument("--max-infra-errors", type=int, default=MAX_CONSECUTIVE_INFRA,
                    help="consecutive infrastructure errors that stop a language early (0 = never)")
    ap.add_argument("--allow-infra-errors", action="store_true",
                    help="exit 0 even when a language ended infra_error or lost problems to infrastructure errors "
                         "(default: exit 2 after writing the report)")
    ap.add_argument("--trusted-oracle", action="store_true",
                    help="declare the --oracle-file repo-authored (not model output), so it may run in a reused VM "
                         "(trusted_input_batching); without it oracle rows get the same containment as model samples")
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
                for name in s["negative_control_survivors"]:
                    print("  NEGATIVE CONTROL SURVIVOR", name)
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

    oracle: dict = {}
    oracle_mode = args.oracle_file is not None
    generate = None
    cache: Optional[CompletionCache] = None
    if oracle_mode:
        oracle = load_oracle(args.oracle_file, args.langs)
        report["mode"] = "oracle"
    else:
        serving = args.backend == "llamacpp-server"
        if not serving and not args.checkpoint:
            raise SystemExit("--checkpoint is required unless --oracle-file, --self-check or --backend llamacpp-server is used")
        generate, meta = build_generator(args)
        report.update(mode="model", checkpoint=args.checkpoint, model_meta={k: str(v) for k, v in meta.items()},
                      temperature=args.temperature, n_samples=args.n_samples, max_new_tokens=args.max_new_tokens)
        context = {
            "checkpoint": args.checkpoint, "tokenizer_dir": args.tokenizer_dir, "data_manifest": args.data_manifest,
            "checkpoint_fingerprint": path_fingerprint(args.checkpoint),
            "tokenizer_fingerprint": path_fingerprint(args.tokenizer_dir),
            "data_manifest_fingerprint": path_fingerprint(args.data_manifest),
            "seed": args.seed, "temperature": args.temperature, "top_p": args.top_p, "n_samples": args.n_samples,
            "max_new_tokens": args.max_new_tokens, "sample_batch": args.sample_batch,
            "budget": BUDGET_POLICY}
        if args.context_window:  # part of the generation settings, so a cache made under another window is not reused
            context["context_window"] = args.context_window
        if serving:  # a server's model is not identified by a path: a cache from another server must not be reused
            context.update(backend=args.backend, server_url=args.server_url)
            cache = CompletionCache(None, context)
            if args.completions_cache is not None:
                raise SystemExit("--completions-cache is not supported with --backend llamacpp-server (the served model is not identified)")
        else:
            cache = CompletionCache(args.completions_cache, context)

    n = 1 if oracle_mode else args.n_samples
    dump: Optional[list] = [] if args.dump_samples else None
    ks = (1, 10, 100)
    results = {}
    report["complete"] = False

    def write_report() -> None:
        revisions = sorted({str(e["dataset"]["revision"]) for e in results.values()
                            if e.get("dataset", {}).get("revision")})
        report["dataset_revisions"] = revisions
        report["results"] = results
        from orrery.exec_isolation import isolation_counters
        counters = isolation_counters()  # not_quiet_samples / untrusted_tooluse_samples etc. of the isolation sessions that ran this eval
        if counters:
            report["isolation"] = counters
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(portable_value(report, REPO_ROOT), indent=2) + "\n", encoding="utf-8")

    def flush_dump(first: bool) -> None:
        if dump is None:
            return
        args.dump_samples.parent.mkdir(parents=True, exist_ok=True)
        with open(args.dump_samples, "w" if first else "a", encoding="utf-8") as f:
            for r in dump:
                f.write(json.dumps(r) + "\n")
        dump.clear()

    flush_dump(True)
    try:
        for target in args.langs:
            _, exec_lang, _, _ = resolve_target(target)
            only_names = {name for (lang, name) in oracle if lang in (None, exec_lang)} if oracle_mode else None

            def completions_for(problem: dict, index: int, extension: str = exec_lang) -> Optional[list]:
                name = problem["name"]
                if oracle_mode:
                    key = (extension, name) if (extension, name) in oracle else (None, name)
                    return [oracle[key]]
                cached = cache.get(extension, problem)
                if cached is not None:
                    return cached
                fresh = generate(problem["prompt"], problem.get("stop_tokens") or [], index, path=f"{name}.{extension}")
                cache.put(extension, problem, fresh)
                return fresh

            entry = evaluate_language(target, data_dir=args.data_dir, limit=args.limit, n=n, tool_timeout=args.timeout,
                                      compile_timeout=args.compile_timeout, workers=args.workers,
                                      completions_for=completions_for, only_names=only_names, ks=ks, dump=dump,
                                      allow_unsandboxed_exec=args.allow_unsandboxed_exec, trusted_input=oracle_mode and bool(args.trusted_oracle),
                                      max_consecutive_infra=args.max_infra_errors)
            results[entry["language"]] = entry
            c = entry["counts"]
            head = (f"{entry['language']}: {entry['status']} ({entry['reason']})" if entry["status"] != "ok"
                    else f"{entry['language']}: pass@1={entry['pass_at_1']:.4f} over {entry['problems_executed']} problems")
            if entry.get("problems_infra_error") and entry["status"] == "ok":
                head += f"  WARNING {entry['problems_infra_error']} problems excluded: infra_error ({entry['infra_error_reason']})"
            if entry.get("over_window"):
                head += (f"  WARNING {entry['over_window']['problems']} problems over_window (prompt fills the evaluation window): "
                         "counted as failures, not generated")
            if entry.get("skipped_incomplete"):
                head += (f"  WARNING {entry['problems_skipped']} problems not fully run: skipped, counted as failures "
                         f"({entry['skipped_reason']})")
            print(f"{head}  counts={json.dumps(c)}")
            write_report()
            flush_dump(False)
    except BaseException as exc:
        report["aborted"] = type(exc).__name__
        write_report()
        flush_dump(False)
        raise
    report["complete"] = True
    infra_languages = sorted(k for k, e in results.items()
                             if e.get("status") == "INFRA_ERROR" or e.get("problems_infra_error")
                             or e.get("skipped_incomplete"))
    report["infra_error_languages"] = infra_languages
    write_report()
    if infra_languages and not args.allow_infra_errors:
        print(f"FAILED: infrastructure errors or skipped samples in {', '.join(infra_languages)}; the rates above are lower bounds or absent "
              "(rerun, or pass --allow-infra-errors to accept)", file=sys.stderr)
        raise SystemExit(2)
    return report


if __name__ == "__main__":
    main()
