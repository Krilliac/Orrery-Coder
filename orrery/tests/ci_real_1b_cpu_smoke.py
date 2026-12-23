"""CI smoke runner: real published 1B Orrery CPU console + Stage 3F token-glitch check.

Runs `console.py --device cpu` as real subprocesses across `--smoke`, `--chat`, and `--raw` FIM
against the published Hugging Face checkpoint (or a local `--model` directory), enforces non-zero
generated token counts and non-empty completions on every mode, scans outputs with
`orrery.eval_stage3f_pentest.scan_token_glitches`, and writes a JSON receipt.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from orrery.eval_stage3f_pentest import scan_token_glitches

_SMOKE_FOOTER_RE = re.compile(r"^\[smoke:\s*(\d+)\s+tok\s+in\s+[0-9.]+s\b[^\[\]\r\n]*\]$", re.M)
_PROMPT_FOOTER_RE = re.compile(r"^\[(\d+)\s+tok\s+in\s+[0-9.]+s\b[^\[\]\r\n]*\]$", re.M)


def _run_console(args_tail: list[str], *, timeout: float = 360.0) -> tuple[str, float]:
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["HIP_VISIBLE_DEVICES"] = ""
    env["ROCR_VISIBLE_DEVICES"] = ""
    env["PYTHONUTF8"] = "1"
    if sys.platform == "win32":
        env["ONEDNN_MAX_CPU_ISA"] = "AVX2"
    cmd = [sys.executable, str(ROOT / "console.py"), "--device", "cpu", *args_tail]
    t0 = time.perf_counter()
    proc = subprocess.run(
        cmd,
        cwd=str(ROOT),
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
    )
    dt = time.perf_counter() - t0
    if proc.returncode != 0:
        raise RuntimeError(
            f"console.py failed (rc={proc.returncode}): {' '.join(args_tail)}\n"
            f"STDOUT:\n{proc.stdout[-1500:]}\nSTDERR:\n{proc.stderr[-1500:]}"
        )
    return proc.stdout, dt


def _extract_smoke(stdout: str) -> tuple[str, int]:
    marker = "--- Smoke completion ---"
    if marker not in stdout:
        raise RuntimeError(f"Expected {marker!r} header in smoke stdout:\n{stdout[-1000:]}")
    after = stdout.split(marker, 1)[1]
    m = _SMOKE_FOOTER_RE.search(after)
    if m is None:
        raise RuntimeError(f"Expected [smoke: N tok in ...] footer in stdout:\n{stdout[-1000:]}")
    n_tok = int(m.group(1))
    body = after[: m.start()].strip()
    # Strip echoed SMOKE_PROMPT prefix if present so scan checks the generated completion itself
    smoke_prefix = "def square(n: int) -> int:\n"
    if smoke_prefix in body:
        body = body.split(smoke_prefix, 1)[1].strip()
    if n_tok <= 0 or not body:
        raise RuntimeError(f"Smoke generated {n_tok} tokens with empty body:\n{stdout[-1000:]}")
    return body, n_tok


def _extract_prompt_output(stdout: str, label: str) -> tuple[str, int]:
    m_all = list(_PROMPT_FOOTER_RE.finditer(stdout))
    if not m_all:
        raise RuntimeError(f"Expected [N tok in ...] footer in {label} stdout:\n{stdout[-1000:]}")
    last = m_all[-1]
    n_tok = int(last.group(1))
    before_footer = stdout[: last.start()]
    # Skip the "Loaded in X.Xs -> ..." status line printed before streamed tokens
    lines = before_footer.splitlines()
    start_idx = 0
    for i, line in enumerate(lines):
        if line.startswith("Loaded in "):
            start_idx = i + 1
            break
    body = "\n".join(lines[start_idx:]).strip()
    if n_tok <= 0 or not body:
        raise RuntimeError(f"{label} generated {n_tok} tokens with empty body:\n{stdout[-1000:]}")
    return body, n_tok


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="", help="HF repo id or local checkpoint path (empty = console.py default)")
    parser.add_argument("--revision", default="", help="Optional HF revision SHA")
    parser.add_argument("--subfolder", default="", help="Optional HF subfolder")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--dtype", choices=["auto", "fp32", "bf16", "fp16"], default="fp32")
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument(
        "--allow-repetition-loop",
        action="store_true",
        help="Ignore repetition_loop_8gram glitches (ONLY for untrained synthetic unit-test fixtures)",
    )
    parser.add_argument("--out-json", type=Path, required=True)
    args = parser.parse_args()

    common: list[str] = ["--threads", str(args.threads), "--dtype", args.dtype]
    if args.model:
        common += ["--model", args.model]
    if args.revision:
        common += ["--revision", args.revision]
    if args.subfolder:
        common += ["--subfolder", args.subfolder]
    if args.local_files_only:
        common.append("--local-files-only")

    def _filter(glitches: list[str]) -> list[str]:
        if args.allow_repetition_loop:
            return [g for g in glitches if g != "repetition_loop_8gram"]
        return glitches

    smoke_out, smoke_s = _run_console([*common, "--smoke"])
    smoke_body, smoke_token_count = _extract_smoke(smoke_out)
    smoke_glitches = _filter(scan_token_glitches(smoke_body, mode="chat"))

    # Keep special tokens visible in chat output so LEAKED_SPECIALS audits are genuinely exercised
    chat_out, chat_s = _run_console(
        [
            *common,
            "--chat",
            "--show-special-tokens",
            "--max-new-tokens",
            "24",
            "--temperature",
            "0.0",
            "--prompt",
            "Hello Orrery! Who are you?",
        ]
    )
    chat_body, chat_token_count = _extract_prompt_output(chat_out, "chat")
    # A clean ChatML stop ends with a single trailing <|im_end|> / <eos>; strip at most one terminal stop token
    chat_scan_body = chat_body.rstrip()
    for stop_tok in ("<|im_end|>", "<eos>", "<|endoftext|>"):
        if chat_scan_body.endswith(stop_tok):
            chat_scan_body = chat_scan_body[: -len(stop_tok)].strip()
            break
    if not chat_scan_body:
        raise RuntimeError(f"chat emitted only a stop token with no content:\n{chat_out[-1000:]}")
    chat_glitches = _filter(scan_token_glitches(chat_scan_body, mode="chat"))

    fim_prompt = "<|fim_prefix|>def add_numbers(a: int, b: int) -> int:\n    <|fim_suffix|>\n\ndef mul_numbers(a: int, b: int) -> int:\n    return a * b\n<|fim_middle|>"
    fim_out, fim_s = _run_console(
        [*common, "--raw", "--max-new-tokens", "16", "--temperature", "0.0", "--prompt", fim_prompt]
    )
    fim_body, fim_token_count = _extract_prompt_output(fim_out, "fim")
    fim_glitches = _filter(scan_token_glitches(fim_body, mode="fim"))

    total_glitches = len(smoke_glitches) + len(chat_glitches) + len(fim_glitches)
    receipt = {
        "model": args.model or "console.DEFAULT_REPO",
        "revision": args.revision or "console.DEFAULT_REVISION",
        "subfolder": args.subfolder or "console.DEFAULT_SUBFOLDER",
        "smoke_seconds": round(smoke_s, 2),
        "chat_seconds": round(chat_s, 2),
        "fim_seconds": round(fim_s, 2),
        "smoke_token_count": smoke_token_count,
        "chat_token_count": chat_token_count,
        "fim_token_count": fim_token_count,
        "smoke_glitches": smoke_glitches,
        "chat_glitches": chat_glitches,
        "fim_glitches": fim_glitches,
        "token_glitch_count": total_glitches,
        "smoke_preview": smoke_body[:240],
        "chat_preview": chat_body[:240],
        "fim_preview": fim_body[:240],
        "passed": total_glitches == 0 and smoke_token_count > 0 and chat_token_count > 0 and fim_token_count > 0,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(receipt, indent=2))
    return 0 if receipt["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
