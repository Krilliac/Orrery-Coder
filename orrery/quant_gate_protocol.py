"""The quantized-release gate contract, shared by the writer and the checker.

``orrery-zero/eval/quant_release_gate.py`` writes ``quant_gate.json``; ``orrery/push_to_hf.py`` checks it before a
quantized GGUF may be uploaded. Both import this module, so the release protocol, the statistics and the evidence
rules exist once.

Release protocol (allowlist). ``RELEASE_PROTOCOL`` holds every knob that can change a score or a verdict. The gate
records the protocol it actually ran; ``release_shortfalls`` lists every key whose recorded value differs from
``RELEASE_PROTOCOL``, every missing key and every unexpected key. One rule, no per-axis code: a new knob that is added
to the gate but not here shows up as an unexpected key, and a knob added here but not recorded shows up as missing.

Evidence. ``receipt_evidence_gaps`` re-derives the verdict from the receipt's own counts (the same ``judge_*``
functions the gate uses), checks the item counts against the protocol and the suite sizes, requires both arms, a
passing HF sanity pass, no void reasons, a non-vacuous reference, the MBPP-sanitized file's hash and size, and a
numeric check that ``numeric_check_gaps`` re-judges from its recorded per-prompt (id, logprob) pairs and logit spreads
against this module's tolerance (a receipt without those fields is refused). ``push_to_hf`` also requires that the
receipt names the checkpoint being pushed.

What this does NOT defend against: the receipt is unauthenticated JSON. Anyone who can write the file can write a
self-consistent forged one, and nothing here can tell. The checks catch stale, reduced, hand-edited-by-mistake and
mismatched receipts, not a deliberate forger. Signing would be needed for that, and there is none.

Pure Python, no I/O except ``checkpoint_fingerprint`` (reads files). Thread-safe: module state is immutable.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import stat
import sys
from pathlib import Path
from types import MappingProxyType
from typing import Any, Mapping, Sequence

from orrery.path_confinement import (
    REPARSE_FLAG,
    assert_no_symlink_or_reparse_chain,
    reanchor_under_root,
    resolve_root_dir,
)

SCHEMA = "orrery-quant-gate-v2"
FILENAME = "quant_gate.json"
REQUIRED_SUITES = ("bash_suite", "powershell_suite", "mbpp_sanitized")
# Problems per suite in a full run: bash_suite.jsonl / powershell_suite.jsonl have 100 rows each (a test pins this to
# the files), MBPP-sanitized test split has 257 (run_e1_harness refuses fewer).
SUITE_SIZES = MappingProxyType({"bash_suite": 100, "powershell_suite": 100, "mbpp_sanitized": 257})
SUITE_EXEC_LANG = MappingProxyType({"bash_suite": "sh", "powershell_suite": "ps1", "mbpp_sanitized": "py"})
# Backends a code suite may have actually run on. "auto" is resolved per suite before it is recorded.
RESOLVED_ISOLATION = ("windows-sandbox", "wsl")
# What --isolation / ORRERY_EXEC_ISOLATION may name for a release (a test pins this to execution_guard's registry).
SELECTABLE_ISOLATION = frozenset({"windows-sandbox", "wsl", "auto"})
# Below this exact-match / pass@1 on EVERY probe the reference is vacuous (random or broken weights, a truncated
# decode): nothing can be learned from a quant compared against it, so the run is void. 5% is far below any
# checkpoint worth quantizing and far above the 0% a broken pipeline produces.
REFERENCE_FLOOR = 0.05
NUMERIC_PROMPT_SET = "orrery-numeric-v1"
# sha256 of json.dumps(quant_release_gate.NUMERIC_PROMPTS): the set id names exactly these prompts (a test pins it).
NUMERIC_PROMPTS_SHA256 = "6c1a3c8a0d3c74600fd5f23b2454d79f2d14c4b10a896ed0cbed95b17531291a"
NUMERIC_PROMPT_COUNT = 9
# UTF-8 byte length of each prompt of the set (a test pins them to quant_release_gate.NUMERIC_PROMPTS). A tokenizer run
# with add_special_tokens=False cannot emit more tokens than bytes, so a record's n_tokens above this is impossible.
# The exact token counts are NOT pinned: they depend on the tokenizer, which the gate takes from --tokenizer-dir (the
# release tokenizer is not fixed by this repo; the test tokenizer gives different counts than the Orrery one), so only
# this tokenizer-independent bound and n_tokens >= 1 can be checked.
NUMERIC_PROMPT_MAX_TOKENS = (25, 20, 19, 19, 21, 535, 525, 418, 614)
NUMERIC_TOP_K = 5
# The numeric check's metric. Per prompt: gap = max |llama-server logprob - PyTorch logprob| over the server's top-k next
# tokens; normalized gap = gap / the PyTorch next-token logit standard deviation over the whole vocabulary (population
# std). The PyTorch reference runs in float32 on weights first rounded, tensor by tensor, to the type the reference GGUF
# stores each one as (``NUMERIC_REFERENCE_ROUNDING``: matrices to the weight type and back; the F32 norm gains, Q/K
# norms, value-residual lambdas and MoE routers keep their float32 values), so only compute error is left. The check
# passes when the largest normalized gap is within the tolerance and every prompt's top-1 token agrees.
NUMERIC_METRIC = "orrery-numeric-normalized-v1"
NUMERIC_REFERENCE_DTYPE = "float32"
# How the reference weights were rounded: per tensor, to the ggml type the reference GGUF records for the tensor(s)
# written from that parameter (quant_release_gate.round_weights_to_gguf). Receipts from the earlier rule (every floating
# parameter rounded to the weight type, which mis-rounded the F32-stored norms and lambdas) lack it and are refused.
NUMERIC_REFERENCE_ROUNDING = "per-tensor-gguf-type-v1"
# Max normalized gap allowed, by the reference GGUF's weight type. Measured 2026-12-07 by
# orrery-zero/eval/calibrate_quant_numeric.py: the random-weight test checkpoint with its final norm scaled by s (logit
# std ~0.25 / ~2 / ~4 at s = 1 / 8 / 16), export_gguf.py, the installed Ollama llama-server on CPU (-ngl 0), the 9
# prompts of the set. Max normalized gap over the prompts (raw max gap in brackets):
#   type  s   honest            RoPE base x1.1    trunk layers 0/1 swapped
#   bf16  1   0.00751 (0.0018)  0.05787 (0.0144)  3.857 (0.897)
#   bf16  8   0.01202 (0.0229)  0.06573 (0.1288)  4.162 (7.741)
#   bf16  16  0.01202 (0.0457)  0.06573 (0.2576)  4.166 (15.50)
#   f16   1   0.00034 (0.0001)  0.06077 (0.0151)  3.858 (0.897)
#   f16   8   0.00050 (0.0010)  0.06583 (0.1290)  4.164 (7.748)
#   f16   16  0.00050 (0.0020)  0.06583 (0.2580)  4.169 (15.51)
#   f32   1   0.00041 (0.0001)  0.06078 (0.0151)  3.859 (0.897)
#   f32   8   0.00072 (0.0014)  0.06590 (0.1291)  4.165 (7.748)
#   f32   16  0.00072 (0.0027)  0.06589 (0.2583)  4.169 (15.51)
# Rule: tolerance >= 2x the worst honest gap and <= 0.5x the smallest bug gap over all scales; the value is the
# geometric mean of the two bounds. bf16 [0.02404, 0.02893] -> 0.0264 (2.2x the worst honest gap, 1/2.2 of RoPE x1.1;
# the narrowest band); f16 [0.00101, 0.03039] -> 0.0055; f32 [0.00144, 0.03039] -> 0.0066.
# The band was calibrated on llama.cpp commit 52f6e0247 (``llama-server --version``: "version: 1.0.0-dev (build 1,
# commit 52f6e0247)", the Ollama build), ctx 512, CPU, -ngl 0 (``NUMERIC_CALIBRATION`` below; the gate adds a receipt
# warning when a run differs from any of those). calibrate_quant_numeric.py records the build's hashes and version.
# UNVERIFIED: a real trained checkpoint, GPU offload (n_gpu_layers > 0) and other llama-server builds; the receipt
# records every per-prompt figure so a miss can be re-examined.
NUMERIC_NORMALIZED_TOLERANCE = MappingProxyType({"f32": 0.0066, "f16": 0.0055, "bf16": 0.0264})
NUMERIC_CALIBRATION = MappingProxyType({
    "llama_cpp_commit": "52f6e0247", "llama_server_version": "version: 1.0.0-dev (build 1, commit 52f6e0247)",
    "ctx_size": 512, "n_gpu_layers": 0, "device": "cpu"})
_COMMIT_IN_VERSION = (re.compile(r"\bcommit\s+([0-9a-f]{7,40})\b"), re.compile(r"\(([0-9a-f]{7,40})\)"))


def calibration_warnings(runtime: Any, *, ctx_size: Any, n_gpu_layers: Any) -> list[str]:
    """Receipt warnings (not voids) for a numeric check run away from the build and settings the band was calibrated on.

    ``runtime``: the receipt's ``runtime`` section (``runtime["llama_server"]["version"]["output"]`` is the server's
    ``--version`` text). A different llama-server version line or commit, an unreadable version, ``n_gpu_layers`` above
    0 or a ctx other than ``NUMERIC_CALIBRATION["ctx_size"]`` each add one entry. Empty when the run matches."""
    cal = NUMERIC_CALIBRATION
    out: list[str] = []
    server = runtime.get("llama_server") if isinstance(runtime, dict) else None
    version = server.get("version") if isinstance(server, dict) else None
    text = version.get("output") if isinstance(version, dict) else None
    if not isinstance(text, str) or not text.strip():
        out.append("numeric band: the llama-server version was not recorded, so the build cannot be compared with the "
                   f"calibration build (commit {cal['llama_cpp_commit']})")
    else:
        commit = next((m.group(1) for rx in _COMMIT_IN_VERSION if (m := rx.search(text))), None)
        if commit is None:
            out.append(f"numeric band: no commit found in the llama-server version output; the band was calibrated on "
                       f"commit {cal['llama_cpp_commit']}")
        elif not (commit.startswith(cal["llama_cpp_commit"]) or cal["llama_cpp_commit"].startswith(commit)):
            out.append(f"numeric band: llama-server commit {commit} differs from the calibration build "
                       f"{cal['llama_cpp_commit']}")
        first = text.strip().splitlines()[0].strip()
        if first != cal["llama_server_version"]:
            out.append(f"numeric band: llama-server version {first!r} differs from the calibration build "
                       f"{cal['llama_server_version']!r}")
    if not (type(n_gpu_layers) is int and n_gpu_layers == cal["n_gpu_layers"]):
        out.append(f"numeric band: n_gpu_layers is {n_gpu_layers!r}; the band was calibrated with -ngl {cal['n_gpu_layers']} (CPU)")
    if not (type(ctx_size) is int and ctx_size == cal["ctx_size"]):
        out.append(f"numeric band: ctx_size is {ctx_size!r}; the band was calibrated at ctx {cal['ctx_size']}")
    return out


class OneOf(tuple):
    """A ``RELEASE_PROTOCOL`` value that accepts any one of its members (a string)."""


RELEASE_PROTOCOL: Mapping[str, Any] = MappingProxyType({
    "limit": None,
    "arith_items": 300,
    "arith_seed": 0,
    "suites": REQUIRED_SUITES,
    "max_new_tokens": 384,
    "timeout": 15.0,  # executors.DEFAULT_RUN_TIMEOUT (a test pins the two together)
    "compile_timeout": 60.0,  # executors.DEFAULT_COMPILE_TIMEOUT
    "ctx_size": 4096,
    "temperature": 0.0,
    "top_p": 1.0,
    "n_samples": 1,
    "seed": 1337,
    "cache_prompt": False,
    "prompt_transport": "token ids (client-side tokenization)",
    "prompt_template": "orrery-document-prompt-v1",
    "isolation": MappingProxyType({s: OneOf(RESOLVED_ISOLATION) for s in REQUIRED_SUITES}),
    "sanity_pass": True,
    "numeric_check": NUMERIC_PROMPT_SET,
    "arith_max_drop_points": 2.0,
    "alpha": 0.05,
    "reference_floor": REFERENCE_FLOOR,
})


def _matches(expected: Any, value: Any) -> bool:
    if isinstance(expected, OneOf):
        return type(value) is str and value in expected
    if isinstance(expected, Mapping):
        return isinstance(value, dict) and set(value) == set(expected) and all(_matches(expected[k], value[k]) for k in expected)
    if isinstance(expected, (tuple, list)):
        return isinstance(value, (list, tuple)) and len(value) == len(expected) and all(
            _matches(e, v) for e, v in zip(expected, value))
    if expected is None or isinstance(expected, bool):
        return value is expected
    if isinstance(expected, (int, float)):
        return type(value) in (int, float) and value == expected
    return type(value) is type(expected) and value == expected


def _finite(x: Any) -> bool:
    return type(x) in (int, float) and math.isfinite(x)


def _close(recorded: Any, derived: float) -> bool:
    return _finite(recorded) and math.isclose(recorded, derived, rel_tol=1e-9, abs_tol=1e-12)


def _plain(value: Any) -> Any:
    if isinstance(value, OneOf):
        return "one of " + "/".join(value)
    if isinstance(value, Mapping):
        return {k: _plain(v) for k, v in value.items()}
    if isinstance(value, tuple):
        return [_plain(v) for v in value]
    return value


def release_shortfalls(protocol: Any) -> list[str]:
    """Every way ``protocol`` differs from ``RELEASE_PROTOCOL`` (missing, different or unexpected keys); empty = release-grade."""
    if not isinstance(protocol, dict):
        return ["the receipt has no protocol section"]
    out = []
    for key, expected in RELEASE_PROTOCOL.items():
        if key not in protocol:
            out.append(f"{key}: missing (release: {_plain(expected)!r})")
        elif not _matches(expected, protocol[key]):
            out.append(f"{key}: recorded {protocol[key]!r}, release {_plain(expected)!r}")
    out.extend(f"{key}: unexpected protocol key" for key in sorted(set(protocol) - set(RELEASE_PROTOCOL)))
    return out


# ------------------------------------------------------------------------------------------------------------------
# statistics: the gate decides with these, the checker re-derives with these
# ------------------------------------------------------------------------------------------------------------------
def mcnemar_exact_p(b: int, c: int) -> float:
    """Exact two-sided McNemar p-value from the discordant counts (b: reference-only passes, c: other-only passes)."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2.0**n
    return min(1.0, 2.0 * tail)


def judge_arithmetic(n: int, ref_pass: int, other_pass: int, *, max_drop_points: float,
                     symmetric: bool = False) -> tuple[float, bool]:
    """(drop in points, fails): fails when the drop exceeds ``max_drop_points`` (either direction if ``symmetric``)."""
    drop = round((ref_pass - other_pass) * 100.0 / n, 9)  # rounded so exactly 2.0 points is not tripped by float noise
    return drop, (abs(drop) > max_drop_points if symmetric else drop > max_drop_points)


def judge_suite(b: int, c: int, *, alpha: float, symmetric: bool = False) -> tuple[float, bool]:
    """(McNemar p, fails): fails on a significant net loss (or, ``symmetric``, a significant net gain too)."""
    p = mcnemar_exact_p(b, c)
    return p, ((b > c and p < alpha) or (symmetric and c > b and p < alpha))


def _pairs(value: Any, k: int) -> bool:
    """``value`` is ``k`` (token id, logprob) pairs: an int id (not a bool) and a finite number each."""
    return (isinstance(value, list) and len(value) == k and all(
        isinstance(p, (list, tuple)) and len(p) == 2 and type(p[0]) is int and p[0] >= 0 and _finite(p[1]) for p in value))


def numeric_prompt_figures(entry: Any, k: int = NUMERIC_TOP_K) -> dict[str, Any] | None:
    """Gap, normalized gap and top-1 agreement for one prompt, derived from its recorded fields; None when malformed.

    ``entry``: ``server_top`` (the server's top-``k`` (id, logprob), best first), ``torch_top`` (PyTorch's top-``k``,
    best first), ``torch_at_server_top`` (PyTorch's logprob at each of the server's ids, same order) and ``logit_std``
    (PyTorch's next-token logit std over the vocabulary, > 0). The gate fills its record with this function's output,
    so a checker calling it again on the receipt gets the same numbers."""
    if not isinstance(entry, dict):
        return None
    server, torch_top, at_server, std = (entry.get("server_top"), entry.get("torch_top"), entry.get("torch_at_server_top"),
                                         entry.get("logit_std"))
    if not (_pairs(server, k) and _pairs(torch_top, k) and isinstance(at_server, list) and len(at_server) == k
            and all(_finite(x) for x in at_server) and _finite(std) and std > 0):
        return None
    gap = max(abs(float(p[1]) - float(t)) for p, t in zip(server, at_server))
    return {"gap": gap, "normalized_gap": gap / float(std), "top1_agree": server[0][0] == torch_top[0][0]}


def judge_numeric(figures: list[dict[str, Any]], tolerance: float) -> tuple[float, bool]:
    """(largest normalized gap, ok): ok when it is within ``tolerance`` and every prompt's top-1 agrees.

    "Within" is inclusive: a normalized gap exactly equal to the tolerance passes (``<=``). The band is a closed
    interval chosen as a geometric mean with a 2x margin each side, so nothing depends on the boundary; the choice is
    pinned by a test so a change to ``<`` is deliberate."""
    worst = max(f["normalized_gap"] for f in figures)
    return worst, worst <= tolerance and all(f["top1_agree"] for f in figures)


def _prompt_consistency_gaps(i: int, entry: dict[str, Any]) -> list[str]:
    """Internal-consistency problems of one prompt record whose pairs are well formed (``numeric_prompt_figures`` passed)."""
    out: list[str] = []
    server, torch_top, at_server = entry["server_top"], entry["torch_top"], entry["torch_at_server_top"]
    if len({p[0] for p in server}) != len(server):
        out.append(f"numeric check: prompt {i}'s server top-k ids are not unique")
    if len({p[0] for p in torch_top}) != len(torch_top):
        out.append(f"numeric check: prompt {i}'s PyTorch top-k ids are not unique")
    if any(p[1] > 0 for p in server) or any(p[1] > 0 for p in torch_top) or any(x > 0 for x in at_server):
        out.append(f"numeric check: prompt {i} has a logprob above 0")
    torch_by_id = {p[0]: p[1] for p in torch_top}
    for (sid, _), at in zip(server, at_server):
        if sid in torch_by_id and not math.isclose(torch_by_id[sid], at, rel_tol=1e-6, abs_tol=1e-6):
            out.append(f"numeric check: prompt {i}'s PyTorch logprob for token {sid} is {at!r} in torch_at_server_top but "
                       f"{torch_by_id[sid]!r} in torch_top")
    n_tokens = entry.get("n_tokens")
    if not (type(n_tokens) is int and 1 <= n_tokens <= NUMERIC_PROMPT_MAX_TOKENS[i]):
        out.append(f"numeric check: prompt {i}'s n_tokens {n_tokens!r} is not between 1 and its {NUMERIC_PROMPT_MAX_TOKENS[i]} bytes")
    return out


def numeric_check_gaps(numeric: Any) -> list[str]:
    """Every way a recorded numeric check fails to show a pass; empty = it passes when judged again from its fields.

    Does not trust the recorded ``ok``, ``tolerance`` or derived figures: the tolerance comes from
    ``NUMERIC_NORMALIZED_TOLERANCE`` for the recorded weight type, and every gap is derived again from the pairs."""
    if not isinstance(numeric, dict):
        return [f"numeric check: none recorded (prompt set {NUMERIC_PROMPT_SET})"]
    out: list[str] = []
    fixed = {"prompt_set": NUMERIC_PROMPT_SET, "prompts_sha256": NUMERIC_PROMPTS_SHA256, "metric": NUMERIC_METRIC,
             "top_k": NUMERIC_TOP_K, "reference_dtype": NUMERIC_REFERENCE_DTYPE,
             "reference_rounding": NUMERIC_REFERENCE_ROUNDING}
    out.extend(f"numeric check: {key} is {numeric.get(key)!r}, not {want!r}" for key, want in fixed.items()
               if not _matches(want, numeric.get(key)))
    kind = numeric.get("weight_kind")
    tolerance = NUMERIC_NORMALIZED_TOLERANCE.get(kind) if type(kind) is str else None
    if tolerance is None:
        return out + [f"numeric check: no tolerance for weight_kind {kind!r}"]
    if numeric.get("reference_weights_rounded_to") != kind:
        out.append(f"numeric check: reference_weights_rounded_to is {numeric.get('reference_weights_rounded_to')!r}, not {kind!r}")
    if not _matches(tolerance, numeric.get("tolerance")):
        out.append(f"numeric check: recorded tolerance {numeric.get('tolerance')!r}, release {tolerance!r} for {kind}")
    if not (type(numeric.get("hf_dtype")) is str and numeric["hf_dtype"]):
        out.append("numeric check: hf_dtype not recorded")
    if not (type(numeric.get("n_gpu_layers")) is int and numeric["n_gpu_layers"] >= 0):
        out.append("numeric check: n_gpu_layers not recorded")
    prompts = numeric.get("prompts")
    if not isinstance(prompts, list) or len(prompts) != NUMERIC_PROMPT_COUNT:
        return out + [f"numeric check: per-prompt records missing or extra (need exactly {NUMERIC_PROMPT_COUNT})"]
    figures = []
    seen: dict[str, int] = {}
    for i, entry in enumerate(prompts):
        fig = numeric_prompt_figures(entry)
        if fig is None:
            out.append(f"numeric check: prompt {i} has malformed or missing (id, logprob) pairs or logit_std")
            continue
        if type(entry.get("prompt_index")) is not int or entry["prompt_index"] != i:
            out.append(f"numeric check: record {i} has prompt_index {entry.get('prompt_index')!r}, not {i} "
                       "(prompts duplicated or out of order)")
        content = repr((entry["server_top"], entry["torch_top"], entry["logit_std"]))
        if content in seen:
            out.append(f"numeric check: prompt {i} repeats the figures of prompt {seen[content]} (a duplicated record)")
        seen.setdefault(content, i)
        out.extend(_prompt_consistency_gaps(i, entry))
        if not (_close(entry.get("gap"), fig["gap"]) and _close(entry.get("normalized_gap"), fig["normalized_gap"])
                and entry.get("top1_agree") is fig["top1_agree"]):
            out.append(f"numeric check: prompt {i}'s recorded gap / normalized gap / top-1 do not match its pairs")
        figures.append(fig)
    if len(figures) == NUMERIC_PROMPT_COUNT:
        worst, ok = judge_numeric(figures, tolerance)
        if not ok:
            out.append(f"numeric check: fails when judged again (max normalized gap {worst:.6g}, tolerance {tolerance} "
                       f"for {kind}, top-1 agreement {[f['top1_agree'] for f in figures]})")
        if not _close(numeric.get("max_normalized_gap"), worst):
            out.append("numeric check: recorded max_normalized_gap does not match the prompts")
    if numeric.get("ok") is not True:
        out.append("numeric check: ok is not true")
    return out


# ------------------------------------------------------------------------------------------------------------------
# checkpoint identity
# ------------------------------------------------------------------------------------------------------------------
def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        while block := f.read(1 << 20):
            h.update(block)
    return h.hexdigest()


def checkpoint_fingerprint(folder: Path) -> dict[str, Any] | None:
    """sha256 of ``config.json`` and of the ``*.safetensors`` weights (by file name) in ``folder``; None when either is absent."""
    folder = Path(folder)
    config = folder / "config.json"
    weights = sorted(p for p in folder.glob("*.safetensors") if p.is_file())
    if not folder.is_dir() or not config.is_file() or not weights:
        return None
    per_file = {p.name: _sha256(p) for p in weights}
    combined = hashlib.sha256("".join(f"{k}\0{v}\n" for k, v in sorted(per_file.items())).encode("utf-8")).hexdigest()
    return {"config_sha256": _sha256(config), "weights_sha256": combined, "weights": per_file}


# ------------------------------------------------------------------------------------------------------------------
# evidence
# ------------------------------------------------------------------------------------------------------------------
_HEX64 = re.compile(r"[0-9a-f]{64}")


def _count(x: Any) -> bool:
    return type(x) is int and x >= 0


def _rate_matches(arm: Any, probe: str, n: int, passes: int) -> bool:
    entry = arm.get(probe) if isinstance(arm, dict) else None
    return (isinstance(entry, dict) and entry.get("n") == n and type(entry.get("rate")) in (int, float)
            and abs(entry["rate"] - passes / n) < 1e-9)


def receipt_evidence_gaps(receipt: dict[str, Any], quant_name: str, entry: dict[str, Any]) -> list[str]:
    """Every way the receipt's own evidence fails to support a PASS for ``entry`` (named ``quant_name``); empty = supported.

    Does not trust ``verdict`` or any recorded ``fails``: each comparison is judged again from its counts.
    ``release_shortfalls`` is a separate check (the protocol); this one is about the measurements.
    """
    gaps: list[str] = []
    if receipt.get("void_reasons") != []:
        gaps.append(f"void_reasons is {receipt.get('void_reasons')!r}, not an empty list")
    sanity = receipt.get("sanity")
    if not isinstance(sanity, dict) or sanity.get("ok") is not True:
        gaps.append("no passing HF sanity pass (sanity.ok is not true)")
    gaps.extend(numeric_check_gaps(receipt.get("numeric_check")))
    datasets = receipt.get("datasets")
    mbpp = datasets.get("mbpp_sanitized") if isinstance(datasets, dict) else None
    if not (isinstance(mbpp, dict) and _matches(SUITE_SIZES["mbpp_sanitized"], mbpp.get("n_tasks"))
            and type(mbpp.get("sha256")) is str and _HEX64.fullmatch(mbpp["sha256"])):
        gaps.append(f"no MBPP-sanitized dataset record (sha256 and n_tasks={SUITE_SIZES['mbpp_sanitized']})")
    reference = receipt.get("reference")
    if not isinstance(reference, dict) or type(reference.get("gguf_sha256")) is not str or not _HEX64.fullmatch(reference["gguf_sha256"]):
        gaps.append("no reference GGUF recorded")
    arms = receipt.get("arms") if isinstance(receipt.get("arms"), dict) else {}
    ref_arm, quant_arm = arms.get("reference"), arms.get(quant_name)
    if not isinstance(ref_arm, dict) or not isinstance(quant_arm, dict):
        gaps.append(f"arms 'reference' and {quant_name!r} are not both recorded")
    cmp = entry.get("comparisons")
    if not isinstance(cmp, dict) or set(cmp) != {"arithmetic", *REQUIRED_SUITES}:
        gaps.append(f"comparisons cover {sorted(cmp) if isinstance(cmp, dict) else cmp!r}, not arithmetic + {list(REQUIRED_SUITES)}")
        return gaps
    expected_n = {"arithmetic": RELEASE_PROTOCOL["arith_items"], **SUITE_SIZES}
    ref_rates = []
    for probe, n_expected in expected_n.items():
        c = cmp[probe]
        if not isinstance(c, dict):
            gaps.append(f"{probe}: no comparison")
            continue
        n, rp, op = c.get("n"), c.get("ref_pass"), c.get("other_pass")
        if n != n_expected or not (_count(rp) and _count(op) and rp <= n and op <= n):
            gaps.append(f"{probe}: judged on n={n!r} with ref_pass={rp!r} other_pass={op!r} (a full run has n={n_expected})")
            continue
        if probe == "arithmetic":
            _, fails = judge_arithmetic(n, rp, op, max_drop_points=RELEASE_PROTOCOL["arith_max_drop_points"])
        else:
            b, cc = c.get("ref_only_pass"), c.get("other_only_pass")
            if not (_count(b) and _count(cc) and b <= rp and cc <= n - rp and op == rp - b + cc):
                gaps.append(f"{probe}: discordant counts b={b!r} c={cc!r} do not fit ref_pass={rp} other_pass={op}")
                continue
            _, fails = judge_suite(b, cc, alpha=RELEASE_PROTOCOL["alpha"])
        if fails or c.get("fails") is not False:
            gaps.append(f"{probe}: the recorded counts fail the release rule")
        if isinstance(ref_arm, dict) and isinstance(quant_arm, dict) and not (
                _rate_matches(ref_arm, probe, n, rp) and _rate_matches(quant_arm, probe, n, op)):
            gaps.append(f"{probe}: arm summaries do not match the comparison counts")
        ref_rates.append(rp / n)
    if ref_rates and max(ref_rates) < REFERENCE_FLOOR:
        gaps.append(f"vacuous reference: below {REFERENCE_FLOOR} on every probe")
    return gaps


_MAX_MAPPING_DEPTH = 64
_MAX_RECEIPT_FILE_BYTES = 4 * 1024 * 1024
_READ_FLAGS = os.O_RDONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_NOFOLLOW", 0)
_HOST_PATH_RE = re.compile(
    r"[A-Za-z]:[\\/][^\s'\"`,;)]*|/(?:home|users|tmp|var|etc|mnt|opt)/[^\s'\"`,;)]*",
    re.IGNORECASE,
)


def _sanitize_cli_error(msg: str) -> str:
    """Scrub raw host paths from CLI stderr ValueError messages."""
    flat = " ".join(str(msg).splitlines())
    return _HOST_PATH_RE.sub("<path>", flat)


def _unique_json_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in pairs:
        if k in out:
            raise ValueError(f"Duplicate JSON key: {k!r}")
        out[k] = v
    return out


def _strict_json_loads(raw: bytes | str) -> Any:
    try:
        return json.loads(
            raw,
            object_pairs_hook=_unique_json_pairs,
            parse_constant=lambda c: (_ for _ in ()).throw(ValueError(f"Non-finite JSON constant: {c}")),
        )
    except (json.JSONDecodeError, RecursionError, UnicodeDecodeError) as exc:
        raise ValueError(f"Invalid quant-gate receipt JSON: {exc}") from exc


def _normalize_mappings(value: Any, _seen: set[int] | None = None, _depth: int = 0) -> Any:
    """Recursively convert ``Mapping`` objects to plain ``dict`` while guarding nesting depth and cycles."""
    if _depth > _MAX_MAPPING_DEPTH:
        raise ValueError("quant-gate receipt container nesting exceeds maximum depth")
    if isinstance(value, (Mapping, list, tuple)):
        seen = set() if _seen is None else _seen
        obj_id = id(value)
        if obj_id in seen:
            raise ValueError("Cyclic container detected in quant-gate receipt")
        seen.add(obj_id)
        try:
            if isinstance(value, Mapping):
                return {k: _normalize_mappings(v, seen, _depth + 1) for k, v in value.items()}
            if isinstance(value, list):
                return [_normalize_mappings(item, seen, _depth + 1) for item in value]
            return tuple(_normalize_mappings(item, seen, _depth + 1) for item in value)
        finally:
            seen.discard(obj_id)
    return value


def summarize_quant_gate_calibration(receipt: Mapping[str, Any]) -> dict[str, Any]:
    """Summarize numeric-band calibration alignment and structured warnings for a quant-gate receipt."""
    if not isinstance(receipt, Mapping):
        raise ValueError("receipt must be a mapping")
    norm = _normalize_mappings(receipt)
    runtime = norm.get("runtime")
    numeric = norm.get("numeric_check")
    protocol = norm.get("protocol")
    ctx_size: Any = None
    if isinstance(numeric, dict) and "ctx_size" in numeric:
        ctx_size = numeric.get("ctx_size")
    elif isinstance(protocol, dict):
        ctx_size = protocol.get("ctx_size")
    n_gpu_layers: Any = numeric.get("n_gpu_layers") if isinstance(numeric, dict) else None
    warnings = calibration_warnings(runtime, ctx_size=ctx_size, n_gpu_layers=n_gpu_layers)
    return {
        "schema": "orrery-quant-gate-calibration-summary-v1",
        "ctx_size": ctx_size,
        "n_gpu_layers": n_gpu_layers,
        "calibration_target": dict(NUMERIC_CALIBRATION),
        "matches_calibration": len(warnings) == 0,
        "warnings": warnings,
    }


def validate_quant_gate_receipt(
    receipt: Mapping[str, Any],
    *,
    quant_name: str | None = None,
) -> dict[str, Any]:
    """Validate protocol, numeric check, optional quant evidence, and calibration warnings for a receipt."""
    if not isinstance(receipt, Mapping):
        raise ValueError("receipt must be a mapping")
    receipt_dict = _normalize_mappings(receipt)
    protocol_shortfalls = release_shortfalls(receipt_dict.get("protocol"))
    numeric_gaps = numeric_check_gaps(receipt_dict.get("numeric_check"))
    calibration = summarize_quant_gate_calibration(receipt_dict)
    evidence_gaps: list[str] = []
    if quant_name is not None:
        quants = receipt_dict.get("quants")
        entry = quants.get(quant_name) if isinstance(quants, dict) else None
        if isinstance(entry, dict):
            evidence_gaps = receipt_evidence_gaps(receipt_dict, quant_name, entry)
        else:
            evidence_gaps = [f"quant {quant_name!r} missing from receipt"]
    return {
        "valid": not protocol_shortfalls and not numeric_gaps and not evidence_gaps,
        "protocol_shortfalls": protocol_shortfalls,
        "numeric_gaps": numeric_gaps,
        "evidence_gaps": evidence_gaps,
        "calibration": calibration,
        "warnings": list(calibration["warnings"]),
    }


def validate_quant_gate_receipt_file(
    receipt_path: Path | str,
    *,
    allowed_root: Path | str,
    quant_name: str | None = None,
) -> dict[str, Any]:
    """Confined zero-mmap loader and validator for a ``quant_gate.json`` receipt file."""
    root_real, root_pfx, root_nc, root_pfx_nc = resolve_root_dir(allowed_root, label="allowed_root")
    cand_cased = reanchor_under_root(
        receipt_path,
        root_real,
        root_pfx,
        root_nc,
        root_pfx_nc,
        label="quant-gate receipt",
        allow_root=False,
    )
    assert_no_symlink_or_reparse_chain(cand_cased, label="quant-gate receipt", allowed_root=root_real)
    resolved = os.path.realpath(cand_cased)
    if not resolved.startswith(root_pfx):
        raise ValueError("quant-gate receipt resolves outside allowed_root")
    if not os.path.normcase(resolved).startswith(root_pfx_nc):
        raise ValueError("quant-gate receipt resolves outside allowed_root")
    if not os.path.lexists(resolved):
        raise FileNotFoundError("Missing quant-gate receipt")
    st_before = os.lstat(resolved)
    if stat.S_ISLNK(st_before.st_mode) or (int(getattr(st_before, "st_file_attributes", 0) or 0) & REPARSE_FLAG):
        raise ValueError("Refusing symlink/reparse quant-gate receipt")
    if not stat.S_ISREG(st_before.st_mode):
        raise ValueError("quant-gate receipt must be a regular file")
    fd = os.open(resolved, _READ_FLAGS)
    try:
        st_open = os.fstat(fd)
        if not stat.S_ISREG(st_open.st_mode) or (st_open.st_dev, st_open.st_ino, st_open.st_size) != (
            st_before.st_dev,
            st_before.st_ino,
            st_before.st_size,
        ):
            raise ValueError("quant-gate receipt changed during open")
        size = int(st_open.st_size)
        if size <= 0 or size > _MAX_RECEIPT_FILE_BYTES:
            raise ValueError(f"quant-gate receipt size {size} out of bounds (1..{_MAX_RECEIPT_FILE_BYTES})")
        with os.fdopen(fd, "rb", closefd=False) as fh:
            raw = fh.read(size + 1)
        if len(raw) != size:
            raise ValueError("quant-gate receipt size changed during read")
    finally:
        os.close(fd)
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError(f"Invalid UTF-8 in quant-gate receipt: {exc}") from exc
    doc = _strict_json_loads(text)
    if not isinstance(doc, Mapping):
        raise ValueError("quant-gate receipt JSON root must be an object")
    return validate_quant_gate_receipt(doc, quant_name=quant_name)


def main(argv: Sequence[str] | None = None) -> int:
    """Confined CLI for validating a ``quant_gate.json`` receipt file (zero mmap)."""
    parser = argparse.ArgumentParser(description="Validate a confined quant_gate.json receipt file.")
    parser.add_argument("--validate-receipt", type=Path, required=True, help="Path to quant_gate.json receipt file")
    parser.add_argument("--allowed-root", type=Path, required=True, help="Allowed root confinement directory")
    parser.add_argument("--quant", type=str, default=None, help="Optional quant name to validate evidence for")
    args = parser.parse_args(argv)
    raw_target = str(args.validate_receipt).replace("\\", "/").rsplit("/", 1)[-1]
    target_label = _sanitize_cli_error(raw_target) or "quant_gate.json"
    try:
        result = validate_quant_gate_receipt_file(
            args.validate_receipt,
            allowed_root=args.allowed_root,
            quant_name=args.quant,
        )
    except OSError as exc:
        msg = _sanitize_cli_error(exc.strerror or type(exc).__name__)
        print(f"error ({target_label}): {msg}", file=sys.stderr)
        return 2
    except ValueError as exc:
        print(f"error ({target_label}): {_sanitize_cli_error(str(exc))}", file=sys.stderr)
        return 2
    print(json.dumps(result, sort_keys=True, separators=(",", ":"), allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
