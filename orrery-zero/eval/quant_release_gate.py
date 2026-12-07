"""C13-B: quantized-release gate (row C13(b): a quant broke arithmetic while chat looked fine).

Protocol (C2-C5-C13 plan section 2e). One unquantized (bf16/f16/f32) GGUF is the reference; every quantized GGUF (Q8_0, Q4_K_M, ...) is
judged against it on the SAME ``llama-server`` binary, greedy (temperature 0), ``cache_prompt=false``, prompts sent as
token ids with the server's reported prompt-token count checked against what was sent (a mismatch voids the run).
Probes: arithmetic exact match (``arith_probes``, 300 items) and pass@1 on ``bash_suite``, ``powershell_suite`` and
MBPP-sanitized. The code suites execute model output, so they run only through an ``orrery/exec_isolation`` backend
(``--isolation`` / ``ORRERY_EXEC_ISOLATION``); the gate refuses to start a code suite without one, and there is no
native-execution opt-in.
An optional HF-bf16 vs GGUF-bf16 sanity pass separates an export bug from quantization loss: when it disagrees, the
whole gate is void and no quant gets a PASS.

Refusal rule (proposed thresholds, constants below): REFUSE a quant when arithmetic exact match drops by more than
2 points versus the reference, or any code suite shows a McNemar-significant (exact two-sided p < 0.05) NET LOSS of
paired items. Q4_K_M can REFUSE while Q8_0 PASSes: the receipt is per quant.

Output: ``quant_gate.json`` (schema ``orrery-quant-gate-v1``), every quant keyed by the sha256 of its GGUF. A run is
release-grade only with no ``--limit``, at least ``QUANT_GATE_MIN_ARITH_ITEMS`` arithmetic items, every suite in
``QUANT_GATE_REQUIRED_SUITES`` and an approved isolation backend (constants and the check shared with ``push_to_hf``);
anything less sets ``dry_run`` and lists ``release_shortfalls``. ``push_to_hf`` refuses a quantized GGUF unless that
receipt is ``complete``, ``dry_run`` is false, it re-derives no shortfall itself, and the quant's verdict is PASS.
``runtime`` records, for llama-server and (with ``--llama-quantize``) llama-quantize: the binary's sha256, its
``--version`` output and the sha256 of every shared library beside it (in the Ollama layout ``llama-server.exe`` is a
~24 KB stub importing ``libllama-server-impl.dll``, which imports ``libllama.dll`` and the ggml DLLs, so the binary hash
alone says little).

Ownership / threading: one llama-server child process at a time, owned by ``serve_gguf`` and always terminated;
generation is serial; sample execution is parallel inside ``rme.evaluate_language`` (``--workers``, forced to 1 with an
isolation backend). Generated code only ever runs through ``executors.run_program`` with ``allow_unsandboxed_exec=False``
and ``trusted_input=False``, i.e. inside the selected isolation backend or not at all.
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import math
import os
import re
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Iterator, Optional, Sequence

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
for _p in (str(HERE / "multilang"), str(HERE), str(REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import arith_probes as arith  # noqa: E402
import run_multilang_eval as rme  # noqa: E402
from orrery import execution_guard  # noqa: E402
from orrery.push_to_hf import (  # noqa: E402
    QUANT_GATE_MIN_ARITH_ITEMS, QUANT_GATE_REQUIRED_SUITES, QUANT_GATE_SCHEMA, quant_gate_release_shortfalls)

SCHEMA = QUANT_GATE_SCHEMA
ARITH_MAX_DROP_POINTS = 2.0  # proposed in the plan
ALPHA = 0.05  # proposed in the plan
SUITES = QUANT_GATE_REQUIRED_SUITES  # a release run needs all of them (push_to_hf checks the same tuple)
ARITH_MIN_ITEMS = QUANT_GATE_MIN_ARITH_ITEMS
VERSION_OUTPUT_LIMIT = 4096  # characters of ``--version`` output kept in the receipt
DEFAULT_MAX_NEW_TOKENS = 384

Results = dict[str, dict[str, bool]]  # {"arithmetic": {item id: ok}, "<suite>": {item id: ok}}


class ArmVoid(RuntimeError):
    """An arm could not be measured (infrastructure error, skipped toolchain, short suite): not a model result."""


# --------------------------------------------------------------------------------------------------
# statistics and comparison (pure)
# --------------------------------------------------------------------------------------------------
def mcnemar_exact_p(b: int, c: int) -> float:
    """Exact two-sided McNemar p-value from the discordant counts (b: reference-only passes, c: other-only passes)."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2.0**n
    return min(1.0, 2.0 * tail)


def _rate(results: dict[str, bool]) -> float:
    return sum(results.values()) / len(results) if results else 0.0


def compare(ref: Results, other: Results, *, max_drop_points: float = ARITH_MAX_DROP_POINTS, alpha: float = ALPHA,
            symmetric: bool = False) -> dict[str, Any]:
    """Judge ``other`` against ``ref`` on the same items.

    One-sided (default): arithmetic drop > ``max_drop_points`` or a significant net loss on any suite fails.
    ``symmetric`` (the HF-vs-GGUF export sanity pass): a difference in either direction beyond the same limits fails.
    Raises ValueError when the two arms did not run the same items (an arm that skipped items cannot be compared).
    """
    if set(ref) != set(other):
        raise ValueError(f"arms ran different probe sets: {sorted(set(ref) ^ set(other))}")
    reasons: list[str] = []
    out: dict[str, Any] = {}
    for name in sorted(ref):
        if set(ref[name]) != set(other[name]):
            raise ValueError(f"{name}: arms ran different items")
        if not ref[name]:
            raise ValueError(f"{name}: no items")
        r_rate, o_rate = _rate(ref[name]), _rate(other[name])
        if name == "arithmetic":
            drop = round((r_rate - o_rate) * 100.0, 9)  # rounded so exactly 2.0 points is not tripped by float noise
            bad = abs(drop) > max_drop_points if symmetric else drop > max_drop_points
            out[name] = {"n": len(ref[name]), "ref_em": r_rate, "other_em": o_rate, "drop_points": drop,
                         "max_drop_points": max_drop_points, "fails": bad}
            if bad:
                reasons.append(f"arithmetic exact match {r_rate:.4f} -> {o_rate:.4f} ({drop:+.2f} points drop, limit {max_drop_points})")
            continue
        b = sum(1 for k, v in ref[name].items() if v and not other[name][k])
        c = sum(1 for k, v in ref[name].items() if not v and other[name][k])
        p = mcnemar_exact_p(b, c)
        net_loss = b > c and p < alpha
        net_gain = c > b and p < alpha
        bad = net_loss or (symmetric and net_gain)
        out[name] = {"n": len(ref[name]), "ref_pass_at_1": r_rate, "other_pass_at_1": o_rate, "ref_only_pass": b,
                     "other_only_pass": c, "mcnemar_p": p, "alpha": alpha, "fails": bad}
        if bad:
            reasons.append(f"{name}: {b} paired items lost vs {c} gained (McNemar p={p:.4g} < {alpha})")
    return {"ok": not reasons, "reasons": reasons, "comparisons": out}


# --------------------------------------------------------------------------------------------------
# arm evaluation
# --------------------------------------------------------------------------------------------------
Generate = Callable[..., list]  # generate(prompt, stops, index, *, path="") -> [completion]


def arithmetic_results(generate: Generate, items: Sequence[dict[str, Any]]) -> dict[str, bool]:
    completions = [generate(it["prompt"], list(arith.STOPS), i, path="arith_probe.py")[0] for i, it in enumerate(items)]
    return arith.score(items, completions)


def multilang_suite(target: str, *, limit: Optional[int], tool_timeout: float, compile_timeout: float,
                    workers: int) -> Callable[[Generate], dict[str, bool]]:
    """bash_suite / powershell_suite through the multilang evaluator; per-problem pass from its sample dump.

    Samples are model output: they run only inside the selected isolation backend (never natively)."""
    _, exec_lang, _, _ = rme.resolve_target(target)

    def run(generate: Generate) -> dict[str, bool]:
        dump: list = []

        def completions_for(problem: dict, index: int) -> list:
            return generate(problem["prompt"], problem.get("stop_tokens") or [], index, path=f"{problem['name']}.{exec_lang}")

        entry = rme.evaluate_language(
            target, data_dir=Path("."), limit=limit, n=1, tool_timeout=tool_timeout, compile_timeout=compile_timeout,
            workers=workers, completions_for=completions_for, only_names=None, ks=(1,), dump=dump,
            allow_unsandboxed_exec=False, trusted_input=False)
        if entry.get("status") != "ok" or entry.get("problems_infra_error") or entry.get("skipped_incomplete"):
            raise ArmVoid(f"{target}: not fully executed ({entry.get('status')}: {entry.get('reason') or entry.get('infra_error_reason') or entry.get('skipped_reason')})")
        results = {row["name"]: row["status"] == "pass" for row in dump}
        if len(results) != entry["problems_loaded"] or not results:
            raise ArmVoid(f"{target}: {len(results)} of {entry['problems_loaded']} problems produced a result")
        return results

    return run


def mbpp_suite(*, cache_path: Optional[Path], limit: Optional[int], tool_timeout: float, compile_timeout: float,
               workers: int) -> Callable[[Generate], dict[str, bool]]:
    """MBPP-sanitized pass@1: candidates are assembled as in the E1 harness and run as Python through ``executors``,
    inside the selected isolation backend only (with none selected, ``run_program`` refuses: ``ConfigurationRefused``)."""

    def run(generate: Generate) -> dict[str, bool]:
        import run_e1_harness as H

        kwargs: dict[str, Any] = {"allow_download": False}
        tasks = H.load_mbpp_sanitized_tasks(**({"cache_path": cache_path} if cache_path else {}), **kwargs)
        if limit is not None:
            tasks = tasks[:limit]
        programs = []
        for i, task in enumerate(tasks):
            completion = generate(H.generation_prompt(task), list(H.STOP_MARKERS), i, path=f"{task['id']}.py")[0]
            source = H.assemble_candidate_source(task, completion)
            programs.append("\n".join(task["imports"]) + "\n" + source + "\n\n" + "\n".join(task["tests"]) + "\n")

        def execute(program: str):
            return rme.run_sample("py", program, tool_timeout=tool_timeout, compile_timeout=compile_timeout,
                                  allow_unsandboxed_exec=False, trusted_input=False)

        with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
            outcomes = list(pool.map(execute, programs))
        bad = [t["id"] for t, r in zip(tasks, outcomes) if r.status in (rme.ex.STATUS_INFRA_ERROR, rme.ex.STATUS_SKIPPED)]
        if bad:
            raise ArmVoid(f"mbpp_sanitized: {len(bad)} samples not executed (infra error or skipped toolchain), e.g. {bad[0]}")
        return {t["id"]: bool(r.passed) for t, r in zip(tasks, outcomes)}

    return run


def evaluate_arm(generate: Generate, *, items: Sequence[dict[str, Any]],
                 suites: dict[str, Callable[[Generate], dict[str, bool]]]) -> Results:
    results: Results = {"arithmetic": arithmetic_results(generate, items)}
    for name, run in suites.items():
        results[name] = run(generate)
    return results


# --------------------------------------------------------------------------------------------------
# gate orchestration (pure given the evaluators)
# --------------------------------------------------------------------------------------------------
def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def arm_summary(results: Results) -> dict[str, Any]:
    return {name: {"n": len(r), "rate": _rate(r)} for name, r in sorted(results.items())}


def run_gate(reference: dict[str, Any], quants: Sequence[dict[str, Any]], evaluate: Callable[[dict[str, Any]], Results], *,
             sanity: Optional[Callable[[], Results]] = None, protocol: dict[str, Any],
             runtime: Optional[dict[str, Any]] = None) -> dict[str, Any]:
    """Evaluate the reference and every quant and build the receipt.

    ``reference`` / each quant: ``{"name", "gguf_name", "gguf_sha256"}``. ``evaluate(arm)`` returns ``Results`` or raises
    ``ArmVoid`` / ``rme.AntiCacheViolation``; ``sanity()`` returns the HF-bf16 ``Results`` (optional). ``dry_run`` is set
    whenever ``protocol`` is not release-grade (``release_shortfalls`` says why), not only for ``--limit``.
    """
    shortfalls = quant_gate_release_shortfalls(protocol)
    receipt: dict[str, Any] = {
        "schema": SCHEMA, "status": "complete", "void_reasons": [], "dry_run": bool(shortfalls),
        "release_shortfalls": shortfalls,
        "created_unix": int(time.time()), "protocol": protocol, "runtime": runtime or {},
        "reference": {k: reference[k] for k in ("name", "gguf_name", "gguf_sha256")},
        "arms": {}, "quants": {}, "sanity": None,
    }
    void = receipt["void_reasons"]

    def measure(label: str, run: Callable[[], Results]) -> Optional[Results]:
        try:
            return run()
        except (ArmVoid, rme.AntiCacheViolation) as exc:
            void.append(f"{label}: {type(exc).__name__}: {exc}")
            return None

    ref_results = measure(reference["name"], lambda: evaluate(reference))
    if ref_results is not None:
        receipt["arms"][reference["name"]] = arm_summary(ref_results)
    measured: dict[str, Optional[Results]] = {}
    for q in quants:
        res = measure(q["name"], lambda q=q: evaluate(q))
        measured[q["name"]] = res
        if res is not None:
            receipt["arms"][q["name"]] = arm_summary(res)
    if sanity is not None and ref_results is not None:
        hf = measure("hf-bf16 sanity", sanity)
        if hf is not None:
            cmp = compare(hf, ref_results, symmetric=True)
            receipt["sanity"] = {"ok": cmp["ok"], "reasons": cmp["reasons"], "comparisons": cmp["comparisons"],
                                 "arm": arm_summary(hf)}
            if not cmp["ok"]:
                void.append("sanity: HF-bf16 and the bf16 GGUF disagree (export bug suspected, not quantization loss): "
                            + "; ".join(cmp["reasons"]))
    for q in quants:
        res = measured[q["name"]]
        entry: dict[str, Any] = {"gguf_name": q["gguf_name"], "gguf_sha256": q["gguf_sha256"], "verdict": "VOID",
                                 "reasons": [], "comparisons": {}}
        if ref_results is not None and res is not None:
            cmp = compare(ref_results, res)
            entry.update(verdict="PASS" if cmp["ok"] else "REFUSE", reasons=cmp["reasons"], comparisons=cmp["comparisons"])
        receipt["quants"][q["name"]] = entry
    if void:
        receipt["status"] = "void"
        for entry in receipt["quants"].values():
            entry["verdict"] = "VOID"
    receipt["publishable"] = sorted(n for n, e in receipt["quants"].items() if e["verdict"] == "PASS")
    return receipt


# --------------------------------------------------------------------------------------------------
# llama-server lifecycle
# --------------------------------------------------------------------------------------------------
def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def server_command(binary: Path, gguf: Path, port: int, *, ctx_size: int, n_gpu_layers: int) -> list[str]:
    """Argument vector for one llama-server instance: loopback only, one slot, no web UI dependency."""
    return [str(binary), "-m", str(gguf), "--host", "127.0.0.1", "--port", str(port), "-c", str(ctx_size),
            "-ngl", str(n_gpu_layers), "-np", "1"]


def wait_healthy(url: str, proc: Optional[subprocess.Popen], timeout: float, *, poll: float = 0.5) -> None:
    """Block until ``GET <url>/health`` answers 200; raise if the child exits or the deadline passes."""
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    deadline = time.monotonic() + timeout
    while True:
        if proc is not None and proc.poll() is not None:
            raise RuntimeError(f"llama-server exited with code {proc.returncode} before becoming healthy")
        try:
            with opener.open(url.rstrip("/") + "/health", timeout=5) as resp:
                if resp.status == 200:
                    return
        except (urllib.error.URLError, OSError, ValueError):
            pass
        if time.monotonic() >= deadline:
            raise TimeoutError(f"llama-server at {url} not healthy after {timeout:.0f}s")
        time.sleep(poll)


@contextlib.contextmanager
def serve_gguf(binary: Path, gguf: Path, *, ctx_size: int, n_gpu_layers: int, startup_timeout: float) -> Iterator[str]:
    """Run ``binary`` on ``gguf`` for the duration of the block and yield its base URL; always terminates the child."""
    port = free_port()
    proc = subprocess.Popen(server_command(binary, gguf, port, ctx_size=ctx_size, n_gpu_layers=n_gpu_layers),
                            stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        url = f"http://127.0.0.1:{port}"
        wait_healthy(url, proc, startup_timeout)
        yield url
    finally:
        proc.terminate()
        try:
            proc.wait(15)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(15)


# --------------------------------------------------------------------------------------------------
# runtime fingerprint
# --------------------------------------------------------------------------------------------------
def _is_shared_library(name: str) -> bool:
    low = name.lower()
    return low.endswith((".dll", ".so", ".dylib")) or ".so." in low


def scrub_local_paths(text: str, binary: Path) -> str:
    """``text`` with the binary's directory and the home directory replaced (``<bin_dir>``, ``~``): receipts carry no local paths.

    Matching is case-insensitive on Windows and covers both separator spellings."""
    flags = re.IGNORECASE if sys.platform == "win32" else 0
    for root, label in ((Path(binary).resolve().parent, "<bin_dir>"), (Path(binary).parent, "<bin_dir>"), (Path.home(), "~")):
        for spelled in {str(root), root.as_posix()}:
            if len(spelled) > 3:  # never scrub a bare drive or "/"
                text = re.sub(re.escape(spelled), lambda _m, label=label: label, text, flags=flags)
    return text


def binary_version(binary: Path, *, timeout: float = 60.0) -> dict[str, Any]:
    """``binary --version``: return code and combined output (scrubbed, at most ``VERSION_OUTPUT_LIMIT`` characters).

    A binary that cannot be started records the error instead; the version is evidence, not a gate condition."""
    try:
        proc = subprocess.run([str(binary), "--version"], stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, timeout=timeout, check=False)
    except (OSError, subprocess.SubprocessError) as exc:
        return {"returncode": None, "error": scrub_local_paths(f"{type(exc).__name__}: {exc}", binary)}
    text = scrub_local_paths(proc.stdout.decode("utf-8", errors="replace").strip(), binary)
    return {"returncode": proc.returncode, "output": text[:VERSION_OUTPUT_LIMIT], "truncated": len(text) > VERSION_OUTPUT_LIMIT}


def binary_fingerprint(binary: Path, *, library_cache: Optional[dict[Path, dict[str, str]]] = None) -> dict[str, Any]:
    """sha256 of ``binary``, its ``--version`` output and the sha256 of every shared library in the same directory.

    Only the binary's own directory is hashed (not subdirectories such as Ollama's ``cuda_v12`` GPU backends).
    ``library_cache`` (keyed by resolved directory) avoids hashing one directory twice when both binaries share it."""
    binary = Path(binary)
    folder = binary.resolve().parent
    libs = library_cache.get(folder) if library_cache is not None else None
    if libs is None:
        libs = {f.name: sha256_file(f) for f in sorted(folder.iterdir()) if f.is_file() and _is_shared_library(f.name)}
        if library_cache is not None:
            library_cache[folder] = libs
    return {"name": binary.name, "sha256": sha256_file(binary), "version": binary_version(binary), "libraries": dict(libs)}


# --------------------------------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------------------------------
def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--reference-gguf", type=Path, required=True, help="unquantized (bf16/f16/f32) GGUF")
    ap.add_argument("--quant", action="append", required=True, metavar="NAME=PATH",
                    help="a quantized GGUF to judge, e.g. Q8_0=model-q8_0.gguf (repeatable)")
    ap.add_argument("--llama-server", type=Path, required=True, help="the ONE llama-server binary used for every arm")
    ap.add_argument("--llama-quantize", type=Path, default=None,
                    help="the llama-quantize that made the quants: its hash, --version and sibling libraries go in the receipt")
    ap.add_argument("--tokenizer-dir", type=Path, required=True)
    ap.add_argument("--data-manifest", type=Path, default=None)
    ap.add_argument("--checkpoint-config", type=Path, default=None,
                    help="config.json (or directory) of the checkpoint the GGUFs were exported from; its document_start "
                         "record frames GGUF prompts exactly as on the HF path. Defaults to --hf-checkpoint when that is a directory")
    ap.add_argument("--hf-checkpoint", default=None, help="optional: HF bf16 checkpoint for the export-vs-quant sanity pass")
    ap.add_argument("--hf-device", default="auto")
    ap.add_argument("--hf-dtype", default="bfloat16")
    ap.add_argument("--suites", nargs="*", default=list(SUITES), choices=SUITES,
                    help="code suites to run (default: all, which a release needs; none = arithmetic only, a dry run). "
                         "Code suites need an isolation backend")
    ap.add_argument("--arith-items", type=int, default=ARITH_MIN_ITEMS,
                    help=f"arithmetic probe count; fewer than {ARITH_MIN_ITEMS} makes the receipt a dry run")
    ap.add_argument("--arith-seed", type=int, default=0)
    ap.add_argument("--mbpp-cache", type=Path, default=None, help="local MBPP-sanitized jsonl (never downloaded here)")
    ap.add_argument("--limit", type=int, default=None, help="first N problems per code suite and N arithmetic items: DRY RUN receipt")
    ap.add_argument("--max-new-tokens", type=int, default=DEFAULT_MAX_NEW_TOKENS)
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--ctx-size", type=int, default=4096)
    ap.add_argument("--n-gpu-layers", type=int, default=0)
    ap.add_argument("--startup-timeout", type=float, default=600.0)
    ap.add_argument("--server-timeout", type=float, default=600.0)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--timeout", type=float, default=rme.ex.DEFAULT_RUN_TIMEOUT)
    ap.add_argument("--compile-timeout", type=float, default=rme.ex.DEFAULT_COMPILE_TIMEOUT)
    ap.add_argument("--isolation", choices=("windows-sandbox", "wsl", "auto"), default=None,
                    help="sets ORRERY_EXEC_ISOLATION for the generated-code runs (see exec_isolation/README.md); "
                         "required (here or in the environment) whenever a code suite runs")
    ap.add_argument("--items-out", type=Path, default=None, help="also write every arm's per-item results here")
    ap.add_argument("--out", type=Path, default=Path("quant_gate.json"))
    return ap.parse_args(argv)


def _split_quants(specs: Sequence[str]) -> list[tuple[str, Path]]:
    out: list[tuple[str, Path]] = []
    for spec in specs:
        name, sep, path = spec.partition("=")
        if not sep or not name or not path:
            raise SystemExit(f"--quant expects NAME=PATH, got {spec!r}")
        out.append((name, Path(path)))
    if len({n for n, _ in out}) != len(out):
        raise SystemExit("--quant names must be unique")
    return out


def main(argv: Optional[Sequence[str]] = None, *, serve: Callable[..., Any] = serve_gguf) -> dict[str, Any]:
    """Run the gate. ``serve`` is the llama-server launcher (tests inject a fake)."""
    from orrery.push_to_hf import verify_gguf_artifact

    args = parse_args(argv)
    if args.isolation:
        os.environ["ORRERY_EXEC_ISOLATION"] = args.isolation
    if args.suites:  # model-generated code: an isolation backend or nothing (there is no native opt-in)
        try:
            backend = execution_guard.selected_execution_backend()
        except execution_guard.ExecutionRefused as exc:
            raise SystemExit(f"code suites {args.suites} need an isolation backend: {exc}") from None
        if backend is None:
            raise SystemExit(f"code suites {args.suites} execute model-generated code, which never runs natively: pass "
                             "--isolation windows-sandbox|wsl|auto (or set ORRERY_EXEC_ISOLATION), or run arithmetic only "
                             "with an empty --suites (a dry run)")
    if os.environ.get("ORRERY_EXEC_ISOLATION") and args.workers != 1:
        print("note: an isolation backend serves one job at a time; using --workers 1")
        args.workers = 1
    if args.llama_quantize is not None and not args.llama_quantize.is_file():
        raise SystemExit(f"--llama-quantize {args.llama_quantize.name} does not exist")
    named = _split_quants(args.quant)
    if not args.reference_gguf.is_file() or any(not p.is_file() for _, p in named):
        raise SystemExit("a GGUF path does not exist")
    if verify_gguf_artifact(args.reference_gguf)["quantized"]:
        raise SystemExit(f"--reference-gguf {args.reference_gguf.name} is quantized; the reference must be bf16/f16/f32")
    for name, path in named:
        if not verify_gguf_artifact(path)["quantized"]:
            raise SystemExit(f"--quant {name}={path.name} is not quantized; judging an unquantized file proves nothing")

    if args.checkpoint_config is None and args.hf_checkpoint and Path(args.hf_checkpoint).is_dir():
        args.checkpoint_config = Path(args.hf_checkpoint)
    from transformers import PreTrainedTokenizerFast
    doc_start = rme.resolve_server_doc_start(
        PreTrainedTokenizerFast.from_pretrained(str(args.tokenizer_dir), local_files_only=True), args)
    if doc_start is None and args.data_manifest is None and args.checkpoint_config is None:
        raise SystemExit("cannot determine the prompt document format: pass --data-manifest or --checkpoint-config "
                         "(or --hf-checkpoint as a directory) so GGUF prompts match the HF path")

    items = arith.build_items(args.arith_seed, args.arith_items if args.limit is None else min(args.limit, args.arith_items))
    suites: dict[str, Callable[[Generate], dict[str, bool]]] = {}
    common = dict(limit=args.limit, tool_timeout=args.timeout, compile_timeout=args.compile_timeout, workers=args.workers)
    for name in args.suites:
        suites[name] = (mbpp_suite(cache_path=args.mbpp_cache, **common) if name == "mbpp_sanitized"
                        else multilang_suite(name, **common))

    def arm_spec(name: str, path: Path) -> dict[str, Any]:
        return {"name": name, "gguf_name": path.name, "gguf_sha256": sha256_file(path), "path": path}

    reference = arm_spec("reference", args.reference_gguf)
    quants = [arm_spec(n, p) for n, p in named]
    if "reference" in {q["name"] for q in quants}:
        raise SystemExit("the quant name 'reference' is reserved")
    items_dump: dict[str, Any] = {}

    def server_args() -> SimpleNamespace:
        return SimpleNamespace(backend="llamacpp-server", server_url=None, tokenizer_dir=args.tokenizer_dir,
                               data_manifest=args.data_manifest, checkpoint_config=args.checkpoint_config,
                               temperature=0.0, top_p=1.0, n_samples=1, seed=args.seed, max_new_tokens=args.max_new_tokens, server_timeout=args.server_timeout)

    def evaluate(arm: dict[str, Any]) -> Results:
        with serve(args.llama_server, arm["path"], ctx_size=args.ctx_size, n_gpu_layers=args.n_gpu_layers,
                   startup_timeout=args.startup_timeout) as url:
            sa = server_args()
            sa.server_url = url
            generate, _ = rme.build_server_generator(sa)
            results = evaluate_arm(generate, items=items, suites=suites)
        items_dump[arm["name"]] = results
        return results

    sanity = None
    if args.hf_checkpoint:
        def sanity() -> Results:  # noqa: F811 - conditional definition
            hf_args = SimpleNamespace(backend="hf", checkpoint=args.hf_checkpoint, tokenizer_dir=args.tokenizer_dir,
                                      data_manifest=args.data_manifest, device=args.hf_device, dtype=args.hf_dtype,
                                      trust_remote_code=False, local_files_only=True, temperature=0.0, top_p=1.0,
                                      n_samples=1, seed=args.seed, max_new_tokens=args.max_new_tokens, sample_batch=1)
            generate, _ = rme.build_generator(hf_args)
            results = evaluate_arm(generate, items=items, suites=suites)
            items_dump["hf-bf16"] = results
            return results

    protocol = {
        "temperature": 0.0, "cache_prompt": False, "prompt_transport": "token ids (client-side tokenization)",
        "doc_start": {"id": doc_start[0], "kind": doc_start[1]} if doc_start is not None else {"id": None, "kind": "plain"},
        "arith_items": len(items), "arith_seed": args.arith_seed, "suites": list(args.suites), "limit": args.limit,
        "arith_max_drop_points": ARITH_MAX_DROP_POINTS, "alpha": ALPHA, "max_new_tokens": args.max_new_tokens,
        "seed": args.seed, "isolation": (os.environ.get("ORRERY_EXEC_ISOLATION") or "").strip() or None,
    }
    library_cache: dict[Path, dict[str, str]] = {}
    runtime = {
        "llama_server": binary_fingerprint(args.llama_server, library_cache=library_cache),
        "llama_quantize": (binary_fingerprint(args.llama_quantize, library_cache=library_cache)
                           if args.llama_quantize is not None else None),
    }
    by_name = {a["name"]: a for a in (reference, *quants)}

    def strip(arm: dict[str, Any]) -> dict[str, Any]:  # receipts carry names and hashes, never local paths
        return {k: v for k, v in arm.items() if k != "path"}

    receipt = run_gate(strip(reference), [strip(q) for q in quants], lambda arm: evaluate(by_name[arm["name"]]),
                       sanity=sanity, protocol=protocol, runtime=runtime)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    if args.items_out:
        args.items_out.write_text(json.dumps(items_dump, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    for name, e in receipt["quants"].items():
        print(f"{name}: {e['verdict']}" + (f" ({'; '.join(e['reasons'])})" if e["reasons"] else ""))
    if receipt["status"] != "complete":
        print("VOID: " + " | ".join(receipt["void_reasons"]), file=sys.stderr)
    return receipt


def exit_code(receipt: dict[str, Any]) -> int:
    """0 = every quant PASS, 1 = at least one REFUSE, 2 = void (nothing may be published from this run)."""
    if receipt["status"] != "complete":
        return 2
    return 0 if all(e["verdict"] == "PASS" for e in receipt["quants"].values()) else 1


if __name__ == "__main__":
    sys.exit(exit_code(main()))
