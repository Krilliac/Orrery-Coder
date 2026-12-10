"""C13-B: quantized-release gate (row C13(b): a quant broke arithmetic while chat looked fine).

Protocol (C2-C5-C13 plan section 2e). One unquantized (bf16/f16/f32) GGUF is the reference; every quantized GGUF
(Q8_0, Q4_K_M, ...) is judged against it on the SAME ``llama-server`` binary, greedy (temperature 0),
``cache_prompt=false``, prompts sent as token ids with the server's reported prompt-token count checked against what
was sent (a mismatch voids the run). Probes: arithmetic exact match (``arith_probes``, 300 items) and pass@1 on
``bash_suite``, ``powershell_suite`` and MBPP-sanitized. The code suites execute model output, so they run only
through an ``orrery/exec_isolation`` backend (``--isolation`` / ``ORRERY_EXEC_ISOLATION``, set for this run only);
the gate refuses to start a code suite without one, and there is no native-execution opt-in.

Export checks, both enabled by ``--hf-checkpoint`` (a release needs it): the HF sanity pass (the HF model vs the
reference GGUF on the same probes; a disagreement voids the gate) and the numeric check (llama-server's top-5
next-token log-probabilities for the reference GGUF vs a float32 PyTorch model each of whose parameters was first
rounded to the type the reference GGUF stores it as: matrices to the weight type, the F32 norm gains, Q/K norms and
value-residual lambdas left at their float32 values; ``round_weights_to_gguf``), on ``NUMERIC_PROMPTS``; each
prompt's largest gap divided by that prompt's PyTorch logit std must be within
``quant_gate_protocol.NUMERIC_NORMALIZED_TOLERANCE`` for the weight type, and the top-1 tokens must agree; a miss voids
the gate). The numeric check runs first, before any arm, on CPU unless ``--hf-device`` is given; a
miss or any exception inside it voids the run with zero arms measured. MBPP-sanitized is loaded once up front and must
have exactly 257 tasks (its sha256 goes in the receipt); a missing or wrong-sized file voids the run before any arm. A
reference that scores below ``REFERENCE_FLOOR`` on every probe is vacuous and voids the gate too. Every code suite at 0%
on both arms (the probe-H shape of a broken executor) adds a ``warnings`` entry; it does not void. So does a numeric
check run on a llama-server version or commit other than the one the numeric band was calibrated on, with
``--n-gpu-layers`` above 0, or at a ctx other than the calibration ctx (``QP.NUMERIC_CALIBRATION``: commit 52f6e0247,
ctx 512, CPU).

Release precondition (not enforced by code). Before the FIRST real release, re-check the band: run
``calibrate_quant_numeric.py`` on a trained Orrery checkpoint (not the random-weight test model) with the release
llama-server build, at the release ctx (``--ctx-size`` of the gate, 4096), and confirm each weight type's tolerance
still sits inside its honest/bug bounds. Known margin risk: an honest bf16 export whose output rows reach about 6x the
median row norm measured a normalized gap of 0.036 against the 0.0264 bf16 tolerance (the gate fails closed: it voids,
it never passes a bad export). Real models measured so far have max/median output-row norm of about 2-2.4, where the
honest gap stays well inside the band.

Refusal rule (``orrery/quant_gate_protocol.py``): REFUSE a quant when arithmetic exact match drops by more than 2
points versus the reference, or any code suite shows a McNemar-significant (exact two-sided p < 0.05) NET LOSS of
paired items. Q4_K_M can REFUSE while Q8_0 PASSes: the receipt is per quant.

Output: ``quant_gate.json`` (schema ``orrery-quant-gate-v2``), every quant keyed by the sha256 of its GGUF, with the
counts behind every comparison, the protocol actually run, the checkpoint fingerprint (config + weights sha256), and
``runtime``: for llama-server and (with ``--llama-quantize``) llama-quantize the binary's sha256, its ``--version``
output and the sha256 of every shared library beside it, including subdirectories when ``--n-gpu-layers`` > 0 (in the
Ollama layout ``llama-server.exe`` is a ~24 KB stub importing ``libllama-server-impl.dll``, which imports
``libllama.dll`` and the ggml DLLs; the GPU backends live in ``cuda_v12`` etc.). Any difference from
``RELEASE_PROTOCOL`` sets ``dry_run`` and lists it in ``release_shortfalls``; ``push_to_hf`` refuses such a receipt.
Receipts carry no local paths.

Ownership / threading: one llama-server child process at a time, owned by ``serve_gguf`` and always terminated;
generation is serial; sample execution is parallel inside ``rme.evaluate_language`` (``--workers``, forced to 1 with an
isolation backend). Generated code only ever runs through ``executors.run_program`` with ``allow_unsandboxed_exec=False``
and ``trusted_input=False``, i.e. inside the selected isolation backend or not at all. ``main`` changes
``ORRERY_EXEC_ISOLATION`` only for its own duration (restored on exit), so two gates must not run concurrently in one
process.
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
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
from typing import Any, Callable, Iterator, Mapping, Optional, Sequence

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
for _p in (str(HERE / "multilang"), str(HERE), str(REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import arith_probes as arith  # noqa: E402
import run_multilang_eval as rme  # noqa: E402
from orrery import execution_guard  # noqa: E402
from orrery import quant_gate_protocol as QP  # noqa: E402
from orrery.push_to_hf import verify_gguf_artifact  # noqa: E402

SCHEMA = QP.SCHEMA
ARITH_MAX_DROP_POINTS = QP.RELEASE_PROTOCOL["arith_max_drop_points"]
ALPHA = QP.RELEASE_PROTOCOL["alpha"]
SUITES = QP.REQUIRED_SUITES
ARITH_MIN_ITEMS = QP.RELEASE_PROTOCOL["arith_items"]
DEFAULT_MAX_NEW_TOKENS = QP.RELEASE_PROTOCOL["max_new_tokens"]
REFERENCE_FLOOR = QP.REFERENCE_FLOOR
mcnemar_exact_p = QP.mcnemar_exact_p
VERSION_OUTPUT_LIMIT = 4096  # characters of ``--version`` output kept in the receipt
ISOLATION_ENV = "ORRERY_EXEC_ISOLATION"
# Generation settings: used for every arm AND recorded in the protocol from these same names.
GEN_TEMPERATURE, GEN_TOP_P, GEN_N_SAMPLES, GEN_CACHE_PROMPT = 0.0, 1.0, 1, False
PROMPT_TRANSPORT = "token ids (client-side tokenization)"
PROMPT_TEMPLATE = "orrery-document-prompt-v1"  # orrery.document_prompts.encode_document_prompt framing
NUMERIC_TOP_K = QP.NUMERIC_TOP_K
# torch dtype attribute for each unquantized GGUF weight kind (the numeric reference rounds its weights to it)
WEIGHT_KIND_TORCH_DTYPE = {"bf16": "bfloat16", "f16": "float16", "f32": "float32"}
# kind of each unquantized ggml tensor type (ggml.h: F32 = 0, F16 = 1, BF16 = 30)
GGML_TYPE_KIND = {0: "f32", 1: "f16", 30: "bf16"}


def _numeric_prompts() -> tuple[str, ...]:
    """Prompt set ``orrery-numeric-v1``: 5 short prompts and 4 long ones (389-476 tokens with the Orrery tokenizer) so
    rotary position handling at long range is exercised. A test pins its sha256 (changing it needs a new set id)."""
    short = ("def add(a, b):\n    return", "assert 347 + 589 == ", "for i in range(10):", "The quick brown fox",
             "import os\nimport sys\n")
    py = "import math\n\n\nclass Ledger:\n    \"\"\"Running totals per account.\"\"\"\n\n    def __init__(self):\n        self.totals = {}\n\n" + "".join(
        f"    def apply_{i}(self, account, amount):\n        value = self.totals.get(account, 0) + amount * {i + 1} - {i * i}\n"
        f"        self.totals[account] = round(math.sqrt(abs(value)) + value, 3)\n        return self.totals[account]\n\n"
        for i in range(2))
    sh = "#!/usr/bin/env bash\nset -euo pipefail\n\n" + "".join(
        f"step_{i}() {{\n  local dir=\"build/part_{i}\"\n  mkdir -p \"$dir\"\n  for f in src/*.c; do\n"
        f"    gcc -O{i % 3} -c \"$f\" -o \"$dir/$(basename \"$f\" .c).o\"\n  done\n  echo \"step {i} done\"\n}}\n\n" for i in range(3))
    ps = "param([string]$Root = '.')\n\n" + "".join(
        f"function Get-Report{i} {{\n    param([int]$Limit = {10 * (i + 1)})\n    Get-ChildItem -Path $Root -Filter '*.log' |\n"
        f"        Where-Object {{ $_.Length -gt {i * 512} }} |\n        Select-Object -First $Limit Name, Length\n}}\n\n" for i in range(2))
    prose = " ".join(
        f"Section {i}: the scheduler assigns each job to the queue with the fewest pending tasks, and when two queues tie it"
        f" prefers the one whose last job finished earliest, which keeps latency bounded under load {i}." for i in range(3))
    return short + (py, sh, ps, prose)


NUMERIC_PROMPTS = _numeric_prompts()

Results = dict[str, dict[str, bool]]  # {"arithmetic": {item id: ok}, "<suite>": {item id: ok}}


class ArmVoid(RuntimeError):
    """An arm could not be measured (infrastructure error, skipped toolchain, short suite): not a model result."""


class PreflightVoid(RuntimeError):
    """An input every arm needs is unusable (missing or wrong-sized dataset): the run is void before any arm."""


def scrub_message(text: str) -> str:
    """``text`` with the repository root and the home directory replaced (``<repo>``, ``~``): void reasons carry
    dataset paths and exception text, and receipts carry no local paths. Case-insensitive on Windows."""
    flags = re.IGNORECASE if sys.platform == "win32" else 0
    for root, label in ((REPO_ROOT, "<repo>"), (Path.home(), "~")):
        for spelled in {str(root), root.as_posix()}:
            if len(spelled) > 3:
                text = re.sub(re.escape(spelled), lambda _m, label=label: label, text, flags=flags)
    return text


# --------------------------------------------------------------------------------------------------
# statistics and comparison (pure; the judges live in orrery.quant_gate_protocol and are shared with push_to_hf)
# --------------------------------------------------------------------------------------------------
def _rate(results: dict[str, bool]) -> float:
    return sum(results.values()) / len(results) if results else 0.0


def compare(ref: Results, other: Results, *, max_drop_points: float = ARITH_MAX_DROP_POINTS, alpha: float = ALPHA,
            symmetric: bool = False) -> dict[str, Any]:
    """Judge ``other`` against ``ref`` on the same items; every comparison records the counts it was judged on.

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
        n, rp, op = len(ref[name]), sum(ref[name].values()), sum(other[name].values())
        if name == "arithmetic":
            drop, bad = QP.judge_arithmetic(n, rp, op, max_drop_points=max_drop_points, symmetric=symmetric)
            out[name] = {"n": n, "ref_pass": rp, "other_pass": op, "ref_em": rp / n, "other_em": op / n,
                         "drop_points": drop, "max_drop_points": max_drop_points, "fails": bad}
            if bad:
                reasons.append(f"arithmetic exact match {rp / n:.4f} -> {op / n:.4f} ({drop:+.2f} points drop, limit {max_drop_points})")
            continue
        b = sum(1 for k, v in ref[name].items() if v and not other[name][k])
        c = sum(1 for k, v in ref[name].items() if not v and other[name][k])
        p, bad = QP.judge_suite(b, c, alpha=alpha, symmetric=symmetric)
        out[name] = {"n": n, "ref_pass": rp, "other_pass": op, "ref_pass_at_1": rp / n, "other_pass_at_1": op / n,
                     "ref_only_pass": b, "other_only_pass": c, "mcnemar_p": p, "alpha": alpha, "fails": bad}
        if bad:
            reasons.append(f"{name}: {b} paired items lost vs {c} gained (McNemar p={p:.4g} < {alpha})")
    return {"ok": not reasons, "reasons": reasons, "comparisons": out}


# --------------------------------------------------------------------------------------------------
# arm evaluation
# --------------------------------------------------------------------------------------------------
Generate = Callable[..., list]  # generate(prompt, stops, index, *, path="") -> [completion]


def arithmetic_results(generate: Generate, items: Sequence[dict[str, Any]]) -> dict[str, bool]:
    # None = over_window (the prompt filled the evaluation window; nothing was generated): an empty answer, i.e. a failure
    completions = [generate(it["prompt"], list(arith.STOPS), i, path="arith_probe.py")[0] or "" for i, it in enumerate(items)]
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


def load_mbpp_tasks(cache_path: Optional[Path]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """(tasks, dataset record) for MBPP-sanitized from the local cache (never downloaded here).

    The file must hold exactly ``QP.SUITE_SIZES["mbpp_sanitized"]`` (257) tasks; the record is its sha256 and task count.
    Raises ``PreflightVoid`` for a missing, unreadable or wrong-sized file: ``main`` loads it before any arm runs."""
    import run_e1_harness as H

    path = Path(cache_path) if cache_path else Path(H.DEFAULT_MBPP_CACHE_PATH)
    expected = QP.SUITE_SIZES["mbpp_sanitized"]
    if not path.is_file():
        raise PreflightVoid(f"mbpp_sanitized: no local MBPP-sanitized cache at {path.name} (pass --mbpp-cache; never downloaded here)")
    try:
        digest = sha256_file(path)
        tasks = H.load_mbpp_sanitized_tasks(cache_path=path, allow_download=False)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise PreflightVoid(f"mbpp_sanitized: cannot load {path.name}: {type(exc).__name__}: {exc}") from None
    if len(tasks) != expected:
        raise PreflightVoid(f"mbpp_sanitized: {path.name} has {len(tasks)} tasks, a release run needs exactly {expected}")
    return tasks, {"sha256": digest, "n_tasks": len(tasks)}


def mbpp_suite(*, tasks: Sequence[dict[str, Any]], limit: Optional[int], tool_timeout: float, compile_timeout: float,
               workers: int) -> Callable[[Generate], dict[str, bool]]:
    """MBPP-sanitized pass@1 on ``tasks`` (loaded once, up front, by ``load_mbpp_tasks``): candidates are assembled as in
    the E1 harness and run as Python through ``executors``, inside the selected isolation backend only (with none
    selected, ``run_program`` refuses: ``ConfigurationRefused``)."""
    tasks = list(tasks if limit is None else tasks[:limit])

    def run(generate: Generate) -> dict[str, bool]:
        import run_e1_harness as H

        programs = []
        for i, task in enumerate(tasks):
            completion = generate(H.generation_prompt(task), list(H.STOP_MARKERS), i, path=f"{task['id']}.py")[0]
            source = H.assemble_candidate_source(task, completion or "")  # None = over_window: empty completion, a failure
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


def _finish(receipt: dict[str, Any]) -> dict[str, Any]:
    if receipt["void_reasons"]:
        receipt["status"] = "void"
        for entry in receipt["quants"].values():
            entry["verdict"] = "VOID"
    receipt["publishable"] = sorted(n for n, e in receipt["quants"].items() if e["verdict"] == "PASS")
    return receipt


def _all_code_suites_zero(results: Results) -> bool:
    code = [name for name in results if name != "arithmetic"]
    return bool(code) and all(not any(results[name].values()) for name in code)


def run_gate(reference: dict[str, Any], quants: Sequence[dict[str, Any]], evaluate: Callable[[dict[str, Any]], Results], *,
             sanity: Optional[Callable[[], Results]] = None, numeric: Optional[Callable[[], dict[str, Any]]] = None,
             protocol: dict[str, Any], runtime: Optional[dict[str, Any]] = None,
             checkpoint: Optional[dict[str, Any]] = None, preflight_void: Sequence[str] = (),
             datasets: Optional[dict[str, Any]] = None) -> dict[str, Any]:
    """Run the numeric check, then evaluate the reference and every quant, and build the receipt.

    ``reference`` / each quant: ``{"name", "gguf_name", "gguf_sha256"}``. ``evaluate(arm)`` returns ``Results`` or raises
    ``ArmVoid`` / ``rme.AntiCacheViolation``; ``sanity()`` returns the HF ``Results``; ``numeric()`` returns the numeric
    check record (``{"ok": bool, ...}``). ``preflight_void``: reasons found before the run (an unusable dataset);
    ``datasets``: what the arms will read (recorded as given). Void (no quant may PASS) on: a preflight reason, a numeric
    check that fails or raises anything, an arm that could not be measured, a failed sanity pass, or a reference below
    ``REFERENCE_FLOOR`` on every probe. A preflight reason or a numeric void ends the run before any arm is evaluated.
    ``dry_run`` is set whenever ``protocol`` differs from ``RELEASE_PROTOCOL`` (``release_shortfalls`` lists how).
    Every code suite at 0% on both the reference and a quant adds a ``warnings`` entry (not a void), and so does a
    numeric check that ran away from the build and settings its band was calibrated on (``QP.calibration_warnings``).
    """
    shortfalls = QP.release_shortfalls(protocol)
    receipt: dict[str, Any] = {
        "schema": SCHEMA, "status": "complete", "void_reasons": [], "warnings": [], "dry_run": bool(shortfalls),
        "release_shortfalls": shortfalls,
        "created_unix": int(time.time()), "protocol": protocol, "runtime": runtime or {}, "checkpoint": checkpoint,
        "reference": {k: reference[k] for k in ("name", "gguf_name", "gguf_sha256")}, "datasets": datasets or {},
        "arms": {}, "quants": {q["name"]: {"gguf_name": q["gguf_name"], "gguf_sha256": q["gguf_sha256"], "verdict": "VOID",
                                           "reasons": [], "comparisons": {}} for q in quants},
        "sanity": None, "numeric_check": None,
    }
    void = receipt["void_reasons"]
    void.extend(scrub_message(str(reason)) for reason in preflight_void)
    if not void and numeric is not None:
        try:
            check = numeric()
        except Exception as exc:  # noqa: BLE001 - any failure to measure (weight_kind, OOM, server) is a void, not a crash
            void.append(scrub_message(f"numeric check: {type(exc).__name__}: {exc}"))
        else:
            receipt["numeric_check"] = check
            receipt["warnings"].extend(QP.calibration_warnings(
                runtime, ctx_size=protocol.get("ctx_size"), n_gpu_layers=runtime.get("n_gpu_layers") if runtime else None))
            if not isinstance(check, dict) or check.get("ok") is not True:
                got = check if isinstance(check, dict) else {}
                void.append(f"numeric check: llama-server and the float32 PyTorch model disagree on the reference GGUF "
                            f"(max normalized gap {got.get('max_normalized_gap')} > {got.get('tolerance')}, top-1 "
                            f"{[p.get('top1_agree') for p in got.get('prompts') or [] if isinstance(p, dict)]}, ok {got.get('ok')!r})")
    if void:
        return _finish(receipt)

    def measure(label: str, run: Callable[[], Any]) -> Any:
        try:
            return run()
        except (ArmVoid, rme.AntiCacheViolation) as exc:
            void.append(scrub_message(f"{label}: {type(exc).__name__}: {exc}"))
            return None

    ref_results = measure(reference["name"], lambda: evaluate(reference))
    if ref_results is not None:
        receipt["arms"][reference["name"]] = arm_summary(ref_results)
        if max(_rate(r) for r in ref_results.values()) < REFERENCE_FLOOR:
            rates = {k: round(_rate(v), 4) for k, v in sorted(ref_results.items())}
            void.append(f"vacuous reference: below {REFERENCE_FLOOR} on every probe ({rates}); nothing can be learned from it")
    measured: dict[str, Optional[Results]] = {}
    for q in quants:
        res = measure(q["name"], lambda q=q: evaluate(q))
        measured[q["name"]] = res
        if res is not None:
            receipt["arms"][q["name"]] = arm_summary(res)
            if ref_results is not None and _all_code_suites_zero(ref_results) and _all_code_suites_zero(res):
                receipt["warnings"].append(
                    f"{q['name']}: every code suite scored 0% on both the reference and this quant; the paired tests "
                    "cannot see a loss there (a broken executor or toolchain looks like this): check the isolation backend")
    if sanity is not None and ref_results is not None:
        hf = measure("hf sanity", sanity)
        if hf is not None:
            cmp = compare(hf, ref_results, symmetric=True)
            receipt["sanity"] = {"ok": cmp["ok"], "reasons": cmp["reasons"], "comparisons": cmp["comparisons"],
                                 "arm": arm_summary(hf)}
            if not cmp["ok"]:
                void.append("sanity: the HF model and the reference GGUF disagree (export bug suspected, not quantization loss): "
                            + "; ".join(cmp["reasons"]))
    for q in quants:
        res = measured[q["name"]]
        if ref_results is not None and res is not None:
            cmp = compare(ref_results, res)
            receipt["quants"][q["name"]].update(verdict="PASS" if cmp["ok"] else "REFUSE", reasons=cmp["reasons"],
                                                comparisons=cmp["comparisons"])
    return _finish(receipt)


# --------------------------------------------------------------------------------------------------
# numeric export check
# --------------------------------------------------------------------------------------------------
def server_top_logprobs(url: str, ids: Sequence[int], k: int = NUMERIC_TOP_K, *, timeout: float = 600.0) -> list[tuple[int, float]]:
    """Next-token (id, logprob) pairs, best first, from one llama-server ``/completion`` with ``n_probs`` (greedy, no
    prompt cache; raises ``AntiCacheViolation`` unless every prompt token was evaluated)."""
    ids = [int(t) for t in ids]
    resp = rme.LlamaServerClient(url, timeout=timeout).post(
        "/completion", {"prompt": ids, "n_predict": 1, "n_probs": int(k), "temperature": GEN_TEMPERATURE,
                        "cache_prompt": GEN_CACHE_PROMPT})
    if rme.reported_prompt_tokens(resp) != len(ids):
        raise rme.AntiCacheViolation(f"numeric check: sent {len(ids)} prompt tokens, the server evaluated another count")
    probs = resp.get("completion_probabilities")
    if not isinstance(probs, list) or not probs or not isinstance(probs[0], dict) or not isinstance(probs[0].get("top_logprobs"), list):
        raise ArmVoid("numeric check: the server reports no completion_probabilities[0].top_logprobs (n_probs unsupported?)")
    return [(int(t["id"]), float(t["logprob"])) for t in probs[0]["top_logprobs"]]


def prompts_sha256(prompts: Sequence[str]) -> str:
    return hashlib.sha256(json.dumps(list(prompts)).encode("utf-8")).hexdigest()


def weight_kind(weight_types: Sequence[int]) -> str:
    """'bf16' / 'f16' / 'f32' for an unquantized GGUF from its 2-D tensor ggml types (the loosest type present wins)."""
    types = set(weight_types)
    if 30 in types:
        return "bf16"
    if 1 in types:
        return "f16"
    if types <= {0}:
        return "f32"
    raise ValueError(f"no numeric tolerance for reference weight types {sorted(types)}")


def reference_precision_map(model: Any, tensor_types: Mapping[str, int], *,
                            loop_cond_folded: bool = False) -> tuple[dict[str, str], list[str]]:
    """``({parameter name: kind}, [parameters with no GGUF tensor])`` for the numeric reference ``model``.

    Each floating parameter is mapped through the export schema (``export_gguf.gguf_tensor_names``, from
    ``model.config``) to the GGUF tensor(s) written from it, and its kind is the ggml type those tensors are actually
    stored as in ``tensor_types`` (``{GGUF tensor name: ggml type}`` read from the reference GGUF): matrices at the
    export's weight type, norm gains / Q-K norms / value-residual lambdas / MoE routers at F32. Tied parameters appear
    once (``named_parameters`` de-duplicates). Fails closed (ValueError) when a parameter has no place in the schema,
    a mapped tensor is missing, a fused parameter's slices disagree, a type is not F32 / F16 / BF16, or a GGUF tensor
    (other than the synthesized MoE ``exp_probs_b.bias``) is written from no parameter. Pure; reads nothing."""
    from orrery.export_gguf import gguf_tensor_names

    cfg = model.config.to_dict()
    kinds: dict[str, str] = {}
    not_stored: list[str] = []
    covered: set[str] = set()
    for name, prm in model.named_parameters():
        if not prm.is_floating_point():
            continue
        targets = gguf_tensor_names(name, cfg, loop_cond_folded=loop_cond_folded)
        if not targets:
            not_stored.append(name)
            continue
        missing = [t for t in targets if t not in tensor_types]
        if missing:
            raise ValueError(f"reference parameter {name} maps to {missing}, which the reference GGUF does not contain")
        found = {GGML_TYPE_KIND.get(int(tensor_types[t])) for t in targets}
        if None in found:
            raise ValueError(f"reference parameter {name} is stored as ggml type(s) {sorted({tensor_types[t] for t in targets})}"
                             "; the numeric reference mirrors only F32 / F16 / BF16 tensors")
        if len(found) != 1:
            raise ValueError(f"reference parameter {name} is split across tensors of different types {sorted(found)}")
        kinds[name] = found.pop()
        covered.update(targets)
    orphans = sorted(t for t in tensor_types if t not in covered and not t.endswith(".exp_probs_b.bias"))
    if orphans:
        raise ValueError(f"reference GGUF tensors {orphans[:8]} are written from no parameter of the reference model")
    return kinds, not_stored


def round_weights_to_gguf(model: Any, gguf_path: Path) -> dict[str, Any]:
    """Round every floating parameter of the float32 ``model`` in place to the type the GGUF at ``gguf_path`` stores it
    as, and back to float32 (per tensor: ``reference_precision_map`` on the GGUF's own tensor table).

    The numeric reference then holds exactly the values the export stores, so the check sees only compute error: a
    BF16 export's matrices are BF16-rounded while its F32 norm gains, Q/K norms and lambdas keep their float32 values.
    Parameters with no tensor of their own (folded ``loop_cond``) stay float32; with a folded ``loop_cond`` the stored
    ``token_embd.weight`` is the rounded fold, which no per-parameter rounding reproduces exactly (recorded as
    ``loop_cond_folded``). Returns the record the receipt keeps: ``policy`` (``QP.NUMERIC_REFERENCE_ROUNDING``),
    ``rounded_to`` (the loosest kind applied: what ``reference_weights_rounded_to`` records), ``kind_counts``,
    ``tensor_kinds`` ({parameter: kind}), ``not_stored`` and ``loop_cond_folded``. Raises ValueError (see
    ``reference_precision_map``) rather than compare against a guessed reference."""
    import torch
    from orrery.export_gguf import read_gguf_header

    header = read_gguf_header(Path(gguf_path))
    types = {name: int(t["type"]) for name, t in header["tensors"].items()}
    folded = bool(header["metadata"].get("orrery.loop_cond_folded", False))
    kinds, not_stored = reference_precision_map(model, types, loop_cond_folded=folded)
    params = dict(model.named_parameters())
    with torch.no_grad():
        for name, kind in kinds.items():
            prm = params[name]
            prm.data = prm.data.to(getattr(torch, WEIGHT_KIND_TORCH_DTYPE[kind])).to(torch.float32)
        for name in not_stored:
            params[name].data = params[name].data.to(torch.float32)
    counts = {k: sum(1 for v in kinds.values() if v == k) for k in sorted(set(kinds.values()))}
    rounded_to = next((k for k in ("bf16", "f16", "f32") if k in counts), None)
    if rounded_to is None:
        raise ValueError("the reference model has no parameter stored in the reference GGUF")
    return {"policy": QP.NUMERIC_REFERENCE_ROUNDING, "rounded_to": rounded_to, "kind_counts": counts,
            "tensor_kinds": dict(sorted(kinds.items())), "not_stored": sorted(not_stored), "loop_cond_folded": folded}


def numeric_check(url: str, model: Any, tok: Any, *, tolerance: float, prompts: Sequence[str] = NUMERIC_PROMPTS,
                  k: int = NUMERIC_TOP_K) -> dict[str, Any]:
    """Compare llama-server's top-``k`` next-token logprobs with ``model``'s (float32 PyTorch) on ``prompts``.

    Per prompt the record keeps the server's top-``k`` (id, logprob), PyTorch's top-``k``, PyTorch's logprob at each of
    the server's ids and PyTorch's logit std over the vocabulary; the gap, normalized gap and top-1 agreement are derived
    from those by ``QP.numeric_prompt_figures`` (the checker derives them again). ``ok`` when the largest normalized gap
    is within ``tolerance`` and every top-1 agrees: top-1 alone is not enough, a layer-order bug can keep it. The model
    is borrowed (no grad); the caller rounds its weights (``round_weights_to_gguf``) before the call.
    """
    import torch

    records, figures = [], []
    for prompt in prompts:
        ids = tok(prompt, add_special_tokens=False)["input_ids"]
        server = server_top_logprobs(url, ids, k)
        with torch.no_grad():
            logits = model(torch.tensor([ids], device=model.device)).logits[0, -1].float().cpu()
        ref = torch.log_softmax(logits, dim=-1)
        top = torch.topk(ref, k)
        entry = {"prompt_index": len(records), "n_tokens": len(ids), "server_top": [[int(i), float(lp)] for i, lp in server],
                 "torch_top": [[int(i), float(lp)] for lp, i in zip(top.values.tolist(), top.indices.tolist())],
                 "torch_at_server_top": [float(ref[i]) for i, _ in server],
                 "logit_std": float(logits.std(correction=0))}
        fig = QP.numeric_prompt_figures(entry, k)
        if fig is None:
            raise ArmVoid(f"numeric check: unusable figures for a prompt ({len(server)} server pairs, logit std "
                          f"{entry['logit_std']})")
        entry.update(fig)
        records.append(entry)
        figures.append(fig)
    worst, ok = QP.judge_numeric(figures, tolerance)
    return {"prompt_set": QP.NUMERIC_PROMPT_SET, "prompts_sha256": prompts_sha256(prompts), "top_k": k,
            "metric": QP.NUMERIC_METRIC, "tolerance": tolerance, "prompts": records,
            "max_gap": max(f["gap"] for f in figures), "max_normalized_gap": worst, "ok": ok}


# --------------------------------------------------------------------------------------------------
# llama-server lifecycle
# --------------------------------------------------------------------------------------------------
def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def server_command(binary: Path, gguf: Path, port: int, *, ctx_size: int, n_gpu_layers: int,
                   extra_args: Sequence[str] = ()) -> list[str]:
    """Argument vector for one llama-server instance: loopback only, one slot, no web UI dependency."""
    return [str(binary), "-m", str(gguf), "--host", "127.0.0.1", "--port", str(port), "-c", str(ctx_size),
            "-ngl", str(n_gpu_layers), "-np", "1", *map(str, extra_args)]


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
def serve_gguf(binary: Path, gguf: Path, *, ctx_size: int, n_gpu_layers: int, startup_timeout: float,
               extra_args: Sequence[str] = ()) -> Iterator[str]:
    """Run ``binary`` on ``gguf`` for the duration of the block and yield its base URL; always terminates the child.

    ``extra_args`` is appended to the command line (tests use it to inject a deliberately wrong RoPE base)."""
    port = free_port()
    proc = subprocess.Popen(server_command(binary, gguf, port, ctx_size=ctx_size, n_gpu_layers=n_gpu_layers,
                                           extra_args=extra_args),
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
# runtime fingerprint and isolation record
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


def binary_fingerprint(binary: Path, *, library_cache: Optional[dict[tuple[Path, bool], dict[str, str]]] = None,
                       recursive: bool = False) -> dict[str, Any]:
    """sha256 of ``binary``, its ``--version`` output and the sha256 of every shared library beside it.

    ``recursive`` (set when layers are offloaded to a GPU) also hashes libraries in subdirectories, such as Ollama's
    ``cuda_v12`` / ``vulkan`` GPU backends; keys are paths relative to the binary's directory, in POSIX spelling.
    ``library_cache`` avoids hashing one directory twice when both binaries share it."""
    binary = Path(binary)
    folder = binary.resolve().parent
    key = (folder, recursive)
    libs = library_cache.get(key) if library_cache is not None else None
    if libs is None:
        found = folder.rglob("*") if recursive else folder.iterdir()
        libs = {f.relative_to(folder).as_posix(): sha256_file(f)
                for f in sorted(found) if f.is_file() and _is_shared_library(f.name)}
        if library_cache is not None:
            library_cache[key] = libs
    return {"name": binary.name, "sha256": sha256_file(binary), "version": binary_version(binary), "libraries": dict(libs),
            "libraries_scope": "recursive" if recursive else "binary directory"}


def resolve_isolation(selection: Optional[str], suites: Sequence[str]) -> dict[str, Optional[str]]:
    """The backend each code suite actually runs on. ``auto`` sends ps1/cs to windows-sandbox and everything else to
    wsl (orrery/exec_isolation/auto.py decides by ``langspec.NEEDS_WINDOWS_LANGS``); a named backend runs every suite."""
    selected = (selection or "").strip() or None
    if selected == "auto":
        from orrery.exec_isolation.langspec import NEEDS_WINDOWS_LANGS
        return {s: "windows-sandbox" if QP.SUITE_EXEC_LANG[s] in NEEDS_WINDOWS_LANGS else "wsl" for s in suites}
    return {s: selected for s in suites}


@contextlib.contextmanager
def scoped_env(name: str, value: Optional[str]) -> Iterator[None]:
    """Set ``name`` to ``value`` (when not None) for the block and restore the previous state afterwards."""
    before = os.environ.get(name)
    if value is not None:
        os.environ[name] = value
    try:
        yield
    finally:
        if before is None:
            os.environ.pop(name, None)
        else:
            os.environ[name] = before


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
    ap.add_argument("--hf-checkpoint", default=None,
                    help="the HF release directory the GGUFs were exported from: sanity pass, numeric check and the "
                         "checkpoint fingerprint push_to_hf compares with --dir (a release needs it)")
    ap.add_argument("--hf-device", default=None,
                    help="torch device for the HF models (default: cpu for the float32 numeric reference, auto for the "
                         "sanity arm)")
    ap.add_argument("--hf-dtype", default="bfloat16", help="dtype of the HF sanity arm (the numeric check always uses float32)")
    ap.add_argument("--suites", nargs="*", default=list(SUITES), choices=SUITES,
                    help="code suites to run (default: all, which a release needs; none = arithmetic only, a dry run). "
                         "Code suites need an isolation backend")
    ap.add_argument("--arith-items", type=int, default=ARITH_MIN_ITEMS)
    ap.add_argument("--arith-seed", type=int, default=QP.RELEASE_PROTOCOL["arith_seed"])
    ap.add_argument("--mbpp-cache", type=Path, default=None, help="local MBPP-sanitized jsonl (never downloaded here)")
    ap.add_argument("--limit", type=int, default=None, help="first N problems per code suite and N arithmetic items: DRY RUN receipt")
    ap.add_argument("--max-new-tokens", type=int, default=DEFAULT_MAX_NEW_TOKENS)
    ap.add_argument("--seed", type=int, default=QP.RELEASE_PROTOCOL["seed"])
    ap.add_argument("--ctx-size", type=int, default=QP.RELEASE_PROTOCOL["ctx_size"])
    ap.add_argument("--n-gpu-layers", type=int, default=0)
    ap.add_argument("--startup-timeout", type=float, default=600.0)
    ap.add_argument("--server-timeout", type=float, default=600.0)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--timeout", type=float, default=rme.ex.DEFAULT_RUN_TIMEOUT)
    ap.add_argument("--compile-timeout", type=float, default=rme.ex.DEFAULT_COMPILE_TIMEOUT)
    ap.add_argument("--isolation", choices=sorted(execution_guard.ISOLATION_BACKENDS), default=None,
                    help="ORRERY_EXEC_ISOLATION for this run's generated-code jobs (see exec_isolation/README.md); "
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
    """Run the gate. ``serve`` is the llama-server launcher (tests inject a fake). ``--isolation`` applies to this call only."""
    args = parse_args(argv)
    with scoped_env(ISOLATION_ENV, args.isolation):
        return _run(args, serve)


def _run(args: argparse.Namespace, serve: Callable[..., Any]) -> dict[str, Any]:
    if args.suites:  # model-generated code: an isolation backend or nothing (there is no native opt-in)
        try:
            backend = execution_guard.selected_execution_backend()
        except execution_guard.ExecutionRefused as exc:
            raise SystemExit(f"code suites {args.suites} need an isolation backend: {exc}") from None
        if backend is None:
            raise SystemExit(f"code suites {args.suites} execute model-generated code, which never runs natively: pass "
                             "--isolation windows-sandbox|wsl|auto (or set ORRERY_EXEC_ISOLATION), or run arithmetic only "
                             "with an empty --suites (a dry run)")
    if os.environ.get(ISOLATION_ENV) and args.workers != 1:
        print("note: an isolation backend serves one job at a time; using --workers 1")
        args.workers = 1
    if args.llama_quantize is not None and not args.llama_quantize.is_file():
        raise SystemExit(f"--llama-quantize {args.llama_quantize.name} does not exist")
    named = _split_quants(args.quant)
    if not args.reference_gguf.is_file() or any(not p.is_file() for _, p in named):
        raise SystemExit("a GGUF path does not exist")
    ref_info = verify_gguf_artifact(args.reference_gguf)
    if ref_info["quantized"]:
        raise SystemExit(f"--reference-gguf {args.reference_gguf.name} is quantized; the reference must be bf16/f16/f32")
    for name, path in named:
        if not verify_gguf_artifact(path)["quantized"]:
            raise SystemExit(f"--quant {name}={path.name} is not quantized; judging an unquantized file proves nothing")

    if args.checkpoint_config is None and args.hf_checkpoint and Path(args.hf_checkpoint).is_dir():
        args.checkpoint_config = Path(args.hf_checkpoint)
    from transformers import PreTrainedTokenizerFast
    tok = PreTrainedTokenizerFast.from_pretrained(str(args.tokenizer_dir), local_files_only=True)
    doc_start = rme.resolve_server_doc_start(tok, args)
    if doc_start is None and args.data_manifest is None and args.checkpoint_config is None:
        raise SystemExit("cannot determine the prompt document format: pass --data-manifest or --checkpoint-config "
                         "(or --hf-checkpoint as a directory) so GGUF prompts match the HF path")

    items = arith.build_items(args.arith_seed, args.arith_items if args.limit is None else min(args.limit, args.arith_items))
    preflight_void: list[str] = []
    datasets: dict[str, Any] = {}
    mbpp_tasks: Optional[list[dict[str, Any]]] = None
    if "mbpp_sanitized" in args.suites:  # loaded once, before any arm: a bad file voids the run up front
        try:
            mbpp_tasks, datasets["mbpp_sanitized"] = load_mbpp_tasks(args.mbpp_cache)
        except PreflightVoid as exc:
            preflight_void.append(str(exc))
    suites: dict[str, Callable[[Generate], dict[str, bool]]] = {}
    common = dict(limit=args.limit, tool_timeout=args.timeout, compile_timeout=args.compile_timeout, workers=args.workers)
    for name in args.suites:
        if name == "mbpp_sanitized":
            if mbpp_tasks is not None:  # else the run is void before any arm
                suites[name] = mbpp_suite(tasks=mbpp_tasks, **common)
        else:
            suites[name] = multilang_suite(name, **common)

    def arm_spec(name: str, path: Path) -> dict[str, Any]:
        return {"name": name, "gguf_name": path.name, "gguf_sha256": sha256_file(path), "path": path}

    reference = arm_spec("reference", args.reference_gguf)
    quants = [arm_spec(n, p) for n, p in named]
    if "reference" in {q["name"] for q in quants}:
        raise SystemExit("the quant name 'reference' is reserved")
    items_dump: dict[str, Any] = {}

    def serve_arm(path: Path):
        return serve(args.llama_server, path, ctx_size=args.ctx_size, n_gpu_layers=args.n_gpu_layers,
                     startup_timeout=args.startup_timeout)

    def evaluate(arm: dict[str, Any]) -> Results:
        with serve_arm(arm["path"]) as url:
            sa = SimpleNamespace(backend="llamacpp-server", server_url=url, tokenizer_dir=args.tokenizer_dir,
                                 data_manifest=args.data_manifest, checkpoint_config=args.checkpoint_config,
                                 temperature=GEN_TEMPERATURE, top_p=GEN_TOP_P, n_samples=GEN_N_SAMPLES, seed=args.seed,
                                 max_new_tokens=args.max_new_tokens, server_timeout=args.server_timeout)
            generate, _ = rme.build_server_generator(sa)
            results = evaluate_arm(generate, items=items, suites=suites)
        items_dump[arm["name"]] = results
        return results

    sanity = numeric = None
    if args.hf_checkpoint:
        def sanity() -> Results:  # noqa: F811 - conditional definition
            hf_args = SimpleNamespace(backend="hf", checkpoint=args.hf_checkpoint, tokenizer_dir=args.tokenizer_dir,
                                      data_manifest=args.data_manifest, device=args.hf_device or "auto", dtype=args.hf_dtype,
                                      trust_remote_code=False, local_files_only=True, temperature=GEN_TEMPERATURE,
                                      top_p=GEN_TOP_P, n_samples=GEN_N_SAMPLES, seed=args.seed,
                                      max_new_tokens=args.max_new_tokens, sample_batch=1)
            generate, _ = rme.build_generator(hf_args)
            results = evaluate_arm(generate, items=items, suites=suites)
            items_dump["hf"] = results
            return results

        def numeric() -> dict[str, Any]:  # noqa: F811 - conditional definition
            import torch
            import run_e1_harness as H

            kind = weight_kind(ref_info["weight_types"])
            device = H.resolve_device(args.hf_device or "cpu")
            model, _, _ = H.load_eval_model_and_tokenizer(
                args.hf_checkpoint, tokenizer_dir=args.tokenizer_dir, device=device,
                dtype=torch.float32, trust_remote_code=False, local_files_only=True)
            try:
                precision = round_weights_to_gguf(model, args.reference_gguf)
                with serve_arm(args.reference_gguf) as url:
                    record = numeric_check(url, model.eval(), tok, tolerance=QP.NUMERIC_NORMALIZED_TOLERANCE[kind])
            finally:
                del model
            return dict(record, weight_kind=kind, reference_weights_rounded_to=precision["rounded_to"],
                        reference_rounding=precision["policy"],
                        reference_precision={k: v for k, v in precision.items() if k not in ("policy", "rounded_to")},
                        reference_dtype=QP.NUMERIC_REFERENCE_DTYPE, reference_device=str(device),
                        hf_dtype=args.hf_dtype, n_gpu_layers=args.n_gpu_layers)

    protocol = {
        "limit": args.limit, "arith_items": len(items), "arith_seed": args.arith_seed, "suites": list(args.suites),
        "max_new_tokens": args.max_new_tokens, "timeout": args.timeout, "compile_timeout": args.compile_timeout,
        "ctx_size": args.ctx_size, "temperature": GEN_TEMPERATURE, "top_p": GEN_TOP_P, "n_samples": GEN_N_SAMPLES,
        "seed": args.seed, "cache_prompt": GEN_CACHE_PROMPT, "prompt_transport": PROMPT_TRANSPORT,
        "prompt_template": PROMPT_TEMPLATE, "isolation": resolve_isolation(os.environ.get(ISOLATION_ENV), args.suites),
        "sanity_pass": sanity is not None, "numeric_check": QP.NUMERIC_PROMPT_SET if numeric is not None else None,
        "arith_max_drop_points": ARITH_MAX_DROP_POINTS, "alpha": ALPHA, "reference_floor": REFERENCE_FLOOR,
    }
    library_cache: dict[tuple[Path, bool], dict[str, str]] = {}
    gpu = args.n_gpu_layers > 0
    runtime = {
        "llama_server": binary_fingerprint(args.llama_server, library_cache=library_cache, recursive=gpu),
        "llama_quantize": (binary_fingerprint(args.llama_quantize, library_cache=library_cache, recursive=gpu)
                           if args.llama_quantize is not None else None),
        "n_gpu_layers": args.n_gpu_layers,
    }
    checkpoint = (QP.checkpoint_fingerprint(Path(args.hf_checkpoint))
                  if args.hf_checkpoint and Path(args.hf_checkpoint).is_dir() else None)
    by_name = {a["name"]: a for a in (reference, *quants)}

    def strip(arm: dict[str, Any]) -> dict[str, Any]:  # receipts carry names and hashes, never local paths
        return {k: v for k, v in arm.items() if k != "path"}

    receipt = run_gate(strip(reference), [strip(q) for q in quants], lambda arm: evaluate(by_name[arm["name"]]),
                       sanity=sanity, numeric=numeric, protocol=protocol, runtime=runtime, checkpoint=checkpoint,
                       preflight_void=preflight_void, datasets=datasets)
    receipt["doc_start"] = {"id": doc_start[0], "kind": doc_start[1]} if doc_start is not None else {"id": None, "kind": "plain"}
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
