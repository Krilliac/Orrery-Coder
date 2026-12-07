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
passing HF sanity pass, a passing numeric check, no void reasons, a non-vacuous reference, and that the receipt names
the checkpoint being pushed.

What this does NOT defend against: the receipt is unauthenticated JSON. Anyone who can write the file can write a
self-consistent forged one, and nothing here can tell. The checks catch stale, reduced, hand-edited-by-mistake and
mismatched receipts, not a deliberate forger. Signing would be needed for that, and there is none.

Pure Python, no I/O except ``checkpoint_fingerprint`` (reads files). Thread-safe: module state is immutable.
"""
from __future__ import annotations

import hashlib
import math
from pathlib import Path
from types import MappingProxyType
from typing import Any, Mapping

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
# Max |llama-server logprob - float32 PyTorch logprob| over the server's top-5 next tokens, for the reference GGUF, by
# its weight type. Measured 2026-12-06 on the random-weight test fixture with the installed Ollama llama-server
# (commit 52f6e0247) over the 9 prompts of the set (5 short, 4 of 389-476 tokens): f32 <= 0.0001, f16 <= 0.0002,
# bf16 <= 0.0032. Errors the check must catch, same prompts: RoPE base x1.1 0.013-0.015, RoPE base x2 0.030-0.031,
# a trunk-layer swap 0.90. Each tolerance is ~2x (bf16) to 5x (f32/f16) the measured noise and below the RoPE x1.1 gap.
# UNVERIFIED on a trained checkpoint: peakier distributions may need a wider band (the receipt records every gap).
NUMERIC_TOLERANCE = MappingProxyType({"f32": 0.0005, "f16": 0.001, "bf16": 0.006})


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
    numeric = receipt.get("numeric_check")
    if (not isinstance(numeric, dict) or numeric.get("ok") is not True or numeric.get("prompt_set") != NUMERIC_PROMPT_SET
            or numeric.get("prompts_sha256") != NUMERIC_PROMPTS_SHA256):
        gaps.append(f"no passing numeric check on prompt set {NUMERIC_PROMPT_SET}")
    reference = receipt.get("reference")
    if not isinstance(reference, dict) or not isinstance(reference.get("gguf_sha256"), str) or len(reference["gguf_sha256"]) != 64:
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
