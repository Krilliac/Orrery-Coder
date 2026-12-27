"""Zero-mmap streaming MoE training-log EVAL step trajectory & sub-family BPB velocity analyzer.

Pure-stdlib, CPU-only, path-confined library and CLI for inspecting live or archived
Orrery training logs (never reads ``.pt`` checkpoints, never uses ``eval()``, never uses ``mmap``).

Supports exact Orrery ``train_lm.py`` log formats:
  - Progress lines:
    ``step <N>/<TOTAL> | seq=<S> | ... | tok=<TOK> | <TPS> tok/s | wall=<W>s``
  - Eval lines:
    ``EVAL step <N> (wall=<W>s): {...}``
"""
from __future__ import annotations

import argparse
import ast
import json
import math
import os
import stat
import sys
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

EVAL_TRAJECTORY_SCHEMA = "orrery_eval_trajectory_v1"
MAX_DICT_PAYLOAD_CHARS = 65_536
MAX_LINE_CHARS = 131_072
MAX_LOG_BYTES = 256 * 1024 * 1024
MAX_REJECTED_REASONS = 32

_REPARSE_FLAG = int(getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x0400))
_READ_FLAGS = os.O_RDONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_NOFOLLOW", 0)

def _parse_eval_prefix_linear(line: str) -> tuple[str, str, str] | None:
    """Parse ``EVAL step <N> (wall=<W>s): <payload>`` in strictly O(n) linear time (zero regex)."""
    s = line.lstrip(" \t")
    if not s.startswith("EVAL"):
        return None
    colon_idx = s.find(":")
    if colon_idx < 0:
        return None
    header = s[:colon_idx].strip()
    payload = s[colon_idx + 1 :]
    if "\r" in payload:
        payload = payload.rstrip("\r\n")
    elif payload.endswith("\n"):
        payload = payload[:-1]
    if "\n" in payload or "\r" in payload:
        return None
    # Expected header tokens: ["EVAL", "step", "<digits>", "(wall=<num>s)"]
    toks = header.split()
    if len(toks) != 4 or toks[0] != "EVAL" or toks[1] != "step":
        return None
    step_tok = toks[2]
    if not step_tok or not step_tok.isascii() or not step_tok.isdigit():
        return None
    wall_tok = toks[3]
    if not (wall_tok.startswith("(wall=") and wall_tok.endswith("s)")):
        return None
    wall_num = wall_tok[6:-2]
    if not wall_num or not all(ch.isdigit() or ch == "." for ch in wall_num) or wall_num == ".":
        return None
    return step_tok, wall_num, payload


def _parse_progress_line_linear(line: str) -> tuple[int, int, int, int, float | None, float | None] | None:
    """Parse an Orrery training progress line in strictly O(n) linear time (zero regex backtracking)."""
    idx = line.find("step ")
    if idx < 0:
        return None
    parts = [p.strip() for p in line[idx:].split("|")]
    if len(parts) < 4:
        return None
    head_fields = parts[0].split()
    if len(head_fields) != 2 or head_fields[0] != "step" or "/" not in head_fields[1]:
        return None
    s_cur, s_tot = head_fields[1].split("/", 1)
    if not (s_cur.isdigit() and s_tot.isdigit()):
        return None
    seq_val: int | None = None
    tok_val: int | None = None
    tps_val: float | None = None
    wall_val: float | None = None
    for part in parts[1:]:
        if part.startswith("seq="):
            sv = part[4:].strip()
            if sv.isdigit():
                seq_val = int(sv)
        elif part.startswith("tok="):
            tv = part[4:].strip().replace(",", "")
            if tv.isdigit():
                tok_val = int(tv)
        elif part.endswith(" tok/s"):
            rv = part[:-6].strip().replace(",", "")
            try:
                tps_val = _finite_float_or_none(float(rv))
            except ValueError:
                return None
        elif part.startswith("wall=") and part.endswith("s"):
            wv = part[5:-1].strip()
            try:
                wall_val = _finite_float_or_none(float(wv))
            except ValueError:
                return None
    if seq_val is None or tok_val is None or tps_val is None or wall_val is None:
        return None
    return int(s_cur), int(s_tot), seq_val, tok_val, tps_val, wall_val


def _finite_float_or_none(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    fv = float(value)
    if not math.isfinite(fv):
        return None
    return fv


def _strict_int_or_none(value: Any) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return int(value)


def _round_or_none(value: float | None, digits: int = 6) -> float | None:
    if value is None or not math.isfinite(value):
        return None
    return round(value, digits)


def _safe_parse_eval_dict(payload_text: str) -> tuple[dict[str, Any] | None, str | None]:
    """Parse an ``EVAL step`` dict literal safely with ``ast.literal_eval`` (bounded, zero ``eval()``)."""
    stripped = payload_text.strip()
    if len(stripped) > MAX_DICT_PAYLOAD_CHARS:
        return None, "payload_too_large"
    if not (stripped.startswith("{") and stripped.endswith("}")):
        return None, "not_a_dict_literal"
    try:
        parsed = ast.literal_eval(stripped)
    except (SyntaxError, ValueError, TypeError, MemoryError, RecursionError):
        return None, "malformed_dict_literal"
    if not isinstance(parsed, dict):
        return None, "not_a_dict"
    return parsed, None


def _confine_and_open_log(log_path: Path | str, *, allowed_root: Path | str) -> tuple[int, int]:
    """Strictly confine ``log_path`` inside ``allowed_root`` and open without symlinks or ``mmap``."""
    raw_root = str(allowed_root)
    raw_log = str(log_path)
    if "\x00" in raw_root or "\x00" in raw_log:
        raise ValueError("NUL byte in path")
    if ".." in Path(raw_root).parts or ".." in Path(raw_log).parts:
        raise ValueError("Parent traversal '..' not allowed")

    root_cand = Path(os.path.abspath(raw_root))
    for comp in (*reversed(root_cand.parents), root_cand):
        comp_s = str(comp)
        if os.path.lexists(comp_s):
            st_c = os.lstat(comp_s)
            if stat.S_ISLNK(st_c.st_mode) or (int(getattr(st_c, "st_file_attributes", 0) or 0) & _REPARSE_FLAG):
                raise ValueError("Refusing symlink/reparse in allowed_root")
    root_real = os.path.realpath(str(root_cand))
    if not os.path.isdir(root_real):
        raise ValueError("allowed_root must be an existing directory")
    root_pfx = root_real if root_real.endswith(os.sep) else (root_real + os.sep)
    root_nc = os.path.normcase(root_real)
    root_pfx_nc = os.path.normcase(root_pfx)

    cand_abs = os.path.abspath(raw_log)
    cand_nc = os.path.normcase(cand_abs)
    if (cand_abs != root_real and not cand_abs.startswith(root_pfx)) or (
        cand_nc != root_nc and not cand_nc.startswith(root_pfx_nc)
    ):
        raise ValueError("log_path escapes allowed_root")

    rel = os.path.relpath(cand_abs, root_real)
    if rel not in ("", "."):
        cur = root_real
        for part in Path(rel).parts:
            if part == "..":
                raise ValueError("log_path escapes allowed_root")
            if part in ("", "."):
                continue
            cur = os.path.join(cur, part)
            cur_abs = os.path.abspath(cur)
            if (cur_abs != root_real and not cur_abs.startswith(root_pfx)) or (
                os.path.normcase(cur_abs) != root_nc and not os.path.normcase(cur_abs).startswith(root_pfx_nc)
            ):
                raise ValueError("log_path escapes allowed_root")
            if os.path.lexists(cur_abs):
                st_cur = os.lstat(cur_abs)
                if stat.S_ISLNK(st_cur.st_mode) or (
                    int(getattr(st_cur, "st_file_attributes", 0) or 0) & _REPARSE_FLAG
                ):
                    raise ValueError("Refusing symlink/reparse in log_path")

    target_real = os.path.realpath(cand_abs)
    if not target_real.startswith(root_pfx) or not os.path.normcase(target_real).startswith(root_pfx_nc):
        raise ValueError("log_path resolves outside allowed_root")
    if not os.path.lexists(target_real):
        raise FileNotFoundError("Training log file does not exist")
    st_before = os.lstat(target_real)
    if stat.S_ISLNK(st_before.st_mode) or (int(getattr(st_before, "st_file_attributes", 0) or 0) & _REPARSE_FLAG):
        raise ValueError("Refusing symlink/reparse log_path")
    if not stat.S_ISREG(st_before.st_mode):
        raise ValueError("log_path must be a regular file")

    fd = os.open(target_real, _READ_FLAGS)
    try:
        st_open = os.fstat(fd)
        if not stat.S_ISREG(st_open.st_mode) or (st_open.st_dev, st_open.st_ino, st_open.st_size) != (
            st_before.st_dev,
            st_before.st_ino,
            st_before.st_size,
        ):
            raise ValueError("log_path changed during open")
        size = int(st_open.st_size)
        if size > MAX_LOG_BYTES:
            raise ValueError(f"log_path exceeds {MAX_LOG_BYTES} byte cap")
        return fd, size
    except Exception:
        os.close(fd)
        raise


def analyze_eval_trajectory_lines(
    lines: Iterable[str],
    *,
    tokens_per_step: int | None = None,
) -> dict[str, Any]:
    """Stream Orrery training-log lines and compute overall + per-sub-family BPB trajectory metrics."""
    if tokens_per_step is not None:
        if isinstance(tokens_per_step, bool) or not isinstance(tokens_per_step, int) or tokens_per_step <= 0:
            raise ValueError("tokens_per_step must be a positive integer")

    progress_tokens_by_step: dict[int, int] = {}
    first_progress: tuple[int, int] | None = None
    last_progress: tuple[int, int] | None = None
    latest_step: int | None = None
    total_steps: int | None = None
    latest_seq_len: int | None = None
    latest_tokens: int | None = None
    latest_tok_per_s: float | None = None
    latest_wall_s: float | None = None

    raw_evals: list[dict[str, Any]] = []
    rejected_eval_lines = 0
    rejected_eval_reasons: list[dict[str, Any]] = []

    for lineno, line in enumerate(lines, 1):
        if len(line) > MAX_LINE_CHARS:
            line_lstrip = line[:64].lstrip()
            head_toks = line_lstrip.split()
            if line_lstrip.startswith("EVAL") and len(head_toks) >= 2 and head_toks[1] == "step":
                rejected_eval_lines += 1
                if len(rejected_eval_reasons) < MAX_REJECTED_REASONS:
                    rejected_eval_reasons.append({"line": lineno, "reason": "line_too_large"})
            continue

        m_eval = _parse_eval_prefix_linear(line)
        if m_eval is not None:
            step_str, wall_str, payload_text = m_eval
            try:
                step = int(step_str)
            except ValueError:
                rejected_eval_lines += 1
                if len(rejected_eval_reasons) < MAX_REJECTED_REASONS:
                    rejected_eval_reasons.append({"line": lineno, "reason": "invalid_step"})
                continue
            try:
                wall_s = _finite_float_or_none(float(wall_str))
            except ValueError:
                wall_s = None
            if wall_s is None:
                rejected_eval_lines += 1
                if len(rejected_eval_reasons) < MAX_REJECTED_REASONS:
                    rejected_eval_reasons.append({"line": lineno, "reason": "invalid_wall_time"})
                continue
            parsed, err = _safe_parse_eval_dict(payload_text)
            if err is not None or parsed is None:
                rejected_eval_lines += 1
                if len(rejected_eval_reasons) < MAX_REJECTED_REASONS:
                    rejected_eval_reasons.append({"line": lineno, "reason": err or "parse_error"})
                continue
            raw_evals.append({"step": step, "wall_s": wall_s, "data": parsed})
            continue

        prog = _parse_progress_line_linear(line)
        if prog is not None:
            step, tot, seq, tok, tps, wall = prog
            progress_tokens_by_step[step] = tok
            if first_progress is None:
                first_progress = (step, tok)
            last_progress = (step, tok)
            latest_step = step
            total_steps = tot
            latest_seq_len = seq
            latest_tokens = tok
            latest_tok_per_s = tps
            latest_wall_s = wall

    inferred_tps: int | None = tokens_per_step
    if inferred_tps is None and first_progress is not None and last_progress is not None:
        s0, t0 = first_progress
        s1, t1 = last_progress
        if s1 > s0 and t1 > t0:
            inferred_tps = (t1 - t0) // (s1 - s0)
        elif s1 > 0 and t1 > 0:
            inferred_tps = t1 // s1

    # Keep chronological order by step; if the same step appears multiple times, keep the latest entry.
    dedup_by_step: dict[int, dict[str, Any]] = {}
    for item in raw_evals:
        dedup_by_step[item["step"]] = item
    ordered_evals = [dedup_by_step[k] for k in sorted(dedup_by_step)]

    eval_points: list[dict[str, Any]] = []
    family_series: dict[str, list[dict[str, Any]]] = {}
    running_min_bpb = math.inf
    initial_bpb: float | None = None
    prev_point: dict[str, Any] | None = None

    for item in ordered_evals:
        step = item["step"]
        wall_s = item["wall_s"]
        data = item["data"]
        val_bpb = _finite_float_or_none(data.get("val_bpb"))
        val_loss = _finite_float_or_none(data.get("val_loss"))
        val_ppl = _finite_float_or_none(data.get("val_ppl"))
        est_tok = progress_tokens_by_step.get(step)
        if est_tok is None and inferred_tps is not None:
            est_tok = step * inferred_tps

        if val_bpb is not None and initial_bpb is None:
            initial_bpb = val_bpb

        delta_prev: float | None = None
        delta_init: float | None = None
        bpb_per_1k: float | None = None
        bpb_per_100m: float | None = None
        is_atl = False

        if val_bpb is not None:
            if val_bpb <= running_min_bpb + 1e-12:
                running_min_bpb = min(running_min_bpb, val_bpb)
                is_atl = True
            if initial_bpb is not None:
                delta_init = _round_or_none(val_bpb - initial_bpb)
            if prev_point is not None and prev_point["val_bpb"] is not None:
                d_bpb = val_bpb - prev_point["val_bpb"]
                delta_prev = _round_or_none(d_bpb)
                d_step = step - prev_point["step"]
                if d_step > 0:
                    bpb_per_1k = _round_or_none((d_bpb / d_step) * 1000.0)
                if est_tok is not None and prev_point["estimated_tokens"] is not None:
                    d_tok = est_tok - prev_point["estimated_tokens"]
                    if d_tok > 0:
                        bpb_per_100m = _round_or_none((d_bpb / d_tok) * 100_000_000.0)

        point: dict[str, Any] = {
            "step": step,
            "wall_s": _round_or_none(wall_s, 3),
            "estimated_tokens": est_tok,
            "val_bpb": _round_or_none(val_bpb),
            "val_loss": _round_or_none(val_loss),
            "val_ppl": _round_or_none(val_ppl, 4),
            "delta_bpb_prev": delta_prev,
            "delta_bpb_initial": delta_init,
            "bpb_per_1k_steps": bpb_per_1k,
            "bpb_per_100m_tokens": bpb_per_100m,
            "is_all_time_low": is_atl,
        }
        eval_points.append(point)
        prev_point = {
            "step": step,
            "estimated_tokens": est_tok,
            "val_bpb": val_bpb,
        }

        fam_map = data.get("family_val_loss")
        if isinstance(fam_map, dict):
            for fam_name, fam_vals in fam_map.items():
                if not isinstance(fam_name, str) or not isinstance(fam_vals, dict):
                    continue
                f_bpb = _finite_float_or_none(fam_vals.get("val_bpb"))
                if f_bpb is None:
                    continue
                family_series.setdefault(fam_name, []).append({
                    "step": step,
                    "val_bpb": f_bpb,
                    "val_loss": _finite_float_or_none(fam_vals.get("val_loss")),
                    "val_ppl": _finite_float_or_none(fam_vals.get("val_ppl")),
                    "val_tokens": _strict_int_or_none(fam_vals.get("val_tokens")),
                    "val_bytes": _strict_int_or_none(fam_vals.get("val_bytes")),
                })

    families_summary: dict[str, dict[str, Any]] = {}
    families_at_atl = 0
    for fam_name in sorted(family_series):
        pts = family_series[fam_name]
        bpbs = [p["val_bpb"] for p in pts]
        best_idx = min(range(len(pts)), key=lambda i: (pts[i]["val_bpb"], pts[i]["step"]))
        best_pt = pts[best_idx]
        first_pt = pts[0]
        last_pt = pts[-1]
        prev_pt = pts[-2] if len(pts) >= 2 else None
        d_prev = (last_pt["val_bpb"] - prev_pt["val_bpb"]) if prev_pt is not None else None
        d_init = last_pt["val_bpb"] - first_pt["val_bpb"]
        vel_1k = (
            (d_prev / (last_pt["step"] - prev_pt["step"])) * 1000.0
            if prev_pt is not None and d_prev is not None and last_pt["step"] > prev_pt["step"]
            else None
        )
        at_atl = bool(last_pt["val_bpb"] <= best_pt["val_bpb"] + 1e-12)
        if at_atl:
            families_at_atl += 1
        families_summary[fam_name] = {
            "initial_bpb": _round_or_none(first_pt["val_bpb"]),
            "latest_bpb": _round_or_none(last_pt["val_bpb"]),
            "best_bpb": _round_or_none(best_pt["val_bpb"]),
            "best_step": best_pt["step"],
            "delta_prev_bpb": _round_or_none(d_prev),
            "delta_initial_bpb": _round_or_none(d_init),
            "velocity_bpb_per_1k_steps": _round_or_none(vel_1k),
            "at_all_time_low": at_atl,
            "eval_count": len(pts),
            "latest_val_loss": _round_or_none(last_pt["val_loss"]),
            "latest_val_ppl": _round_or_none(last_pt["val_ppl"], 4),
            "latest_val_tokens": last_pt["val_tokens"],
            "latest_val_bytes": last_pt["val_bytes"],
        }

    total_families = len(families_summary)
    if eval_points:
        lp = eval_points[-1]
        parts = [f"EVAL step {lp['step']}"]
        if lp["val_bpb"] is not None:
            parts.append(f"val_bpb={lp['val_bpb']:.4f}")
        if lp["val_ppl"] is not None:
            parts.append(f"val_ppl={lp['val_ppl']:.2f}")
        if lp["delta_bpb_prev"] is not None:
            parts.append(f"delta_prev={lp['delta_bpb_prev']:+.4f} bpb")
        if lp["bpb_per_1k_steps"] is not None:
            parts.append(f"velocity={lp['bpb_per_1k_steps']:+.4f} bpb/1k steps")
        if lp["bpb_per_100m_tokens"] is not None:
            parts.append(f"({lp['bpb_per_100m_tokens']:+.4f} bpb/100M tok)")
        headline = ", ".join(parts)
        if total_families > 0:
            headline += f"; {families_at_atl}/{total_families} sub-families at all-time lows."
        else:
            headline += "."
    else:
        headline = "No valid EVAL step entries found in training log."

    return {
        "schema": EVAL_TRAJECTORY_SCHEMA,
        "eval_count": len(eval_points),
        "rejected_eval_lines": rejected_eval_lines,
        "rejected_eval_reasons": rejected_eval_reasons,
        "tokens_per_step": inferred_tps,
        "latest_step": latest_step,
        "total_steps": total_steps,
        "latest_seq_len": latest_seq_len,
        "latest_tokens": latest_tokens,
        "latest_tok_per_s": _round_or_none(latest_tok_per_s, 1),
        "latest_wall_s": _round_or_none(latest_wall_s, 1),
        "overall_delta_bpb_prev": eval_points[-1]["delta_bpb_prev"] if eval_points else None,
        "overall_delta_bpb_initial": eval_points[-1]["delta_bpb_initial"] if eval_points else None,
        "overall_bpb_per_1k_steps": eval_points[-1]["bpb_per_1k_steps"] if eval_points else None,
        "overall_bpb_per_100m_tokens": eval_points[-1]["bpb_per_100m_tokens"] if eval_points else None,
        "eval_points": eval_points,
        "families": families_summary,
        "families_at_all_time_low_count": families_at_atl,
        "total_families": total_families,
        "headline": headline,
    }


def analyze_eval_trajectory(
    log_path: Path | str,
    *,
    allowed_root: Path | str,
    tokens_per_step: int | None = None,
) -> dict[str, Any]:
    """Stream a confined training log file (zero ``mmap``, zero ``.pt`` access) and analyze EVAL trajectories."""
    fd, _size = _confine_and_open_log(log_path, allowed_root=allowed_root)
    try:
        with os.fdopen(fd, "r", encoding="utf-8", errors="replace", closefd=False) as fh:
            def _iter_bounded() -> Iterable[str]:
                while True:
                    line = fh.readline(MAX_LINE_CHARS + 2)
                    if not line:
                        break
                    if len(line) > MAX_LINE_CHARS and not line.endswith("\n"):
                        # Drain remainder of oversized line in bounded chunks so we stay aligned on line boundaries.
                        while True:
                            chunk = fh.readline(MAX_LINE_CHARS)
                            if not chunk or chunk.endswith("\n"):
                                break
                    yield line

            return analyze_eval_trajectory_lines(_iter_bounded(), tokens_per_step=tokens_per_step)
    finally:
        os.close(fd)


def format_eval_trajectory_text(report: Mapping[str, Any]) -> str:
    """Render a compact plain-text report for ``orrery.eval_trajectory``."""
    lines = [str(report.get("headline", ""))]
    if report.get("eval_count", 0):
        lines.append(
            f"eval_count={report.get('eval_count')} "
            f"rejected={report.get('rejected_eval_lines', 0)} "
            f"tokens_per_step={report.get('tokens_per_step')} "
            f"families_at_atl={report.get('families_at_all_time_low_count')}/{report.get('total_families')}"
        )
    for pt in report.get("eval_points", ()):
        lines.append(
            f"  step={pt['step']} wall={pt['wall_s']}s tok={pt['estimated_tokens']} "
            f"bpb={pt['val_bpb']} ppl={pt['val_ppl']} "
            f"delta_prev={pt['delta_bpb_prev']} per_1k={pt['bpb_per_1k_steps']} "
            f"per_100m={pt['bpb_per_100m_tokens']} atl={pt['is_all_time_low']}"
        )
    fams = report.get("families") or {}
    if isinstance(fams, Mapping) and fams:
        lines.append("families:")
        for name, info in sorted(fams.items()):
            lines.append(
                f"  {name}: latest={info['latest_bpb']} best={info['best_bpb']}@{info['best_step']} "
                f"delta_prev={info['delta_prev_bpb']} vel_1k={info['velocity_bpb_per_1k_steps']} "
                f"atl={info['at_all_time_low']}"
            )
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    """Confined CLI for streaming Orrery training-log EVAL step trajectory analysis."""
    parser = argparse.ArgumentParser(
        description="Zero-mmap streaming MoE training-log EVAL step trajectory & sub-family BPB velocity analyzer."
    )
    parser.add_argument("--log", type=Path, required=True, help="Training log path to stream")
    parser.add_argument("--allowed-root", type=Path, required=True, help="Root confinement directory")
    parser.add_argument("--tokens-per-step", type=int, default=None, help="Optional explicit tokens per step override")
    parser.add_argument("--format", choices=("json", "text"), default="json", help="Output format")
    args = parser.parse_args(argv)

    try:
        report = analyze_eval_trajectory(
            args.log,
            allowed_root=args.allowed_root,
            tokens_per_step=args.tokens_per_step,
        )
    except OSError as exc:
        msg = exc.strerror or type(exc).__name__
        print(f"error ({os.path.basename(str(args.log))}): {msg}", file=sys.stderr)
        return 2
    except ValueError as exc:
        msg = " ".join(str(exc).splitlines())
        print(f"error ({os.path.basename(str(args.log))}): {msg}", file=sys.stderr)
        return 2

    if args.format == "text":
        print(format_eval_trajectory_text(report), end="")
    else:
        print(json.dumps(report, indent=2, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
