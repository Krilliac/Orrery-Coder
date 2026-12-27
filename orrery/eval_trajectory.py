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
EVAL_COMPARISON_SCHEMA = "orrery_eval_trajectory_comparison_v1"
MAX_DICT_PAYLOAD_CHARS = 65_536
MAX_LINE_CHARS = 131_072
MAX_LOG_BYTES = 256 * 1024 * 1024
MAX_REJECTED_REASONS = 32
MAX_COMPARE_RUNS = 16
ANNEAL_STATUSES = (
    "insufficient_evals",
    "hold_constant_lr",
    "approaching_anneal_window",
    "ready_for_cosine_anneal",
    "actively_annealing",
)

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


_MAX_INT_DIGITS = 18


def _parse_progress_line_with_lr_mult(
    line: str,
) -> tuple[int, int, int, int, float | None, float | None, float | None] | None:
    """Parse an Orrery training progress line including optional ``lr_mult=`` in O(n) linear time (zero regex)."""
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
    if not (
        s_cur.isascii()
        and s_tot.isascii()
        and s_cur.isdigit()
        and s_tot.isdigit()
        and len(s_cur) <= _MAX_INT_DIGITS
        and len(s_tot) <= _MAX_INT_DIGITS
    ):
        return None
    seq_val: int | None = None
    tok_val: int | None = None
    tps_val: float | None = None
    wall_val: float | None = None
    lr_mult_val: float | None = None
    for part in parts[1:]:
        if part.startswith("seq="):
            sv = part[4:].strip()
            if sv.isascii() and sv.isdigit() and len(sv) <= _MAX_INT_DIGITS:
                seq_val = int(sv)
        elif part.startswith("tok="):
            tv = part[4:].strip().replace(",", "")
            if tv.isascii() and tv.isdigit() and len(tv) <= _MAX_INT_DIGITS:
                tok_val = int(tv)
        elif part.startswith("lr_mult="):
            lv = part[8:].strip()
            if lv and "_" not in lv:
                try:
                    parsed_lr = _finite_float_or_none(float(lv))
                except (ValueError, OverflowError):
                    parsed_lr = None
                if parsed_lr is not None and parsed_lr >= 0.0:
                    lr_mult_val = 0.0 if parsed_lr == 0.0 else parsed_lr
                else:
                    lr_mult_val = None
            else:
                lr_mult_val = None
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
    return int(s_cur), int(s_tot), seq_val, tok_val, tps_val, wall_val, lr_mult_val


def _parse_progress_line_linear(line: str) -> tuple[int, int, int, int, float | None, float | None] | None:
    """Parse an Orrery training progress line in strictly O(n) linear time (zero regex backtracking)."""
    parsed = _parse_progress_line_with_lr_mult(line)
    if parsed is None:
        return None
    s_cur, s_tot, seq_val, tok_val, tps_val, wall_val, _lr_mult = parsed
    return s_cur, s_tot, seq_val, tok_val, tps_val, wall_val


_FP8_TO_BF16_DECAY_MARKER = "OCP FP8 -> BF16 decay at step "


def _parse_fp8_to_bf16_decay_step_linear(line: str) -> int | None:
    """Extract ``<STEP>`` from ``OCP FP8 -> BF16 decay at step <STEP>/<TOTAL>`` in O(n) linear time (zero regex)."""
    idx = line.find(_FP8_TO_BF16_DECAY_MARKER)
    if idx < 0:
        return None
    rest = line[idx + len(_FP8_TO_BF16_DECAY_MARKER) :].lstrip()
    if not rest:
        return None
    tok = rest.split(None, 1)[0]
    step_tok = tok.split("/", 1)[0]
    if not step_tok or not step_tok.isascii() or not step_tok.isdigit() or len(step_tok) > _MAX_INT_DIGITS:
        return None
    try:
        return int(step_tok)
    except ValueError:
        return None


def _finite_float_or_none(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        fv = float(value)
    except OverflowError:
        return None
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
    latest_lr_mult: float | None = None
    fp8_to_bf16_decay_step: int | None = None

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

        prog = _parse_progress_line_with_lr_mult(line)
        if prog is not None:
            step, tot, seq, tok, tps, wall, lr_mult = prog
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
            if lr_mult is not None:
                latest_lr_mult = lr_mult
            continue

        decay_step = _parse_fp8_to_bf16_decay_step_linear(line)
        if decay_step is not None:
            fp8_to_bf16_decay_step = decay_step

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
        best_idx = min(range(len(pts)), key=lambda i: (pts[i]["val_bpb"], pts[i]["step"]))
        best_pt = pts[best_idx]
        first_pt = pts[0]
        last_pt = pts[-1]
        prev_pt = pts[-2] if len(pts) >= 2 else None
        prev2_pt = pts[-3] if len(pts) >= 3 else None
        d_prev = (last_pt["val_bpb"] - prev_pt["val_bpb"]) if prev_pt is not None else None
        last_two_gain = (prev2_pt["val_bpb"] - last_pt["val_bpb"]) if prev2_pt is not None else None
        d_init = last_pt["val_bpb"] - first_pt["val_bpb"]
        vel_1k = (
            (d_prev / (last_pt["step"] - prev_pt["step"])) * 1000.0
            if prev_pt is not None and d_prev is not None and last_pt["step"] > prev_pt["step"]
            else None
        )
        running_min = math.inf
        atl_flags: list[bool] = []
        for p in pts:
            if p["val_bpb"] <= running_min + 1e-12:
                running_min = min(running_min, p["val_bpb"])
                atl_flags.append(True)
            else:
                atl_flags.append(False)
        atl_streak = 0
        for flag in reversed(atl_flags):
            if flag:
                atl_streak += 1
            else:
                break
        at_atl = bool(last_pt["val_bpb"] <= best_pt["val_bpb"] + 1e-12)
        if at_atl:
            families_at_atl += 1
        steps_since_atl = 0 if at_atl else int(last_pt["step"] - best_pt["step"])
        families_summary[fam_name] = {
            "initial_bpb": _round_or_none(first_pt["val_bpb"]),
            "latest_bpb": _round_or_none(last_pt["val_bpb"]),
            "best_bpb": _round_or_none(best_pt["val_bpb"]),
            "best_step": best_pt["step"],
            "delta_prev_bpb": _round_or_none(d_prev),
            "last_two_intervals_bpb_gain": _round_or_none(last_two_gain),
            "delta_initial_bpb": _round_or_none(d_init),
            "velocity_bpb_per_1k_steps": _round_or_none(vel_1k),
            "at_all_time_low": at_atl,
            "atl_streak": atl_streak,
            "steps_since_atl": steps_since_atl,
            "eval_count": len(pts),
            "latest_val_loss": _round_or_none(last_pt["val_loss"]),
            "latest_val_ppl": _round_or_none(last_pt["val_ppl"], 4),
            "latest_val_tokens": last_pt["val_tokens"],
            "latest_val_bytes": last_pt["val_bytes"],
        }

    total_families = len(families_summary)
    max_family_atl_streak = max((info["atl_streak"] for info in families_summary.values()), default=0)
    active_atl_families = sorted(name for name, info in families_summary.items() if info["at_all_time_low"])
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
        "latest_lr_mult": _round_or_none(latest_lr_mult, 6),
        "fp8_to_bf16_decay_step": fp8_to_bf16_decay_step,
        "overall_delta_bpb_prev": eval_points[-1]["delta_bpb_prev"] if eval_points else None,
        "overall_delta_bpb_initial": eval_points[-1]["delta_bpb_initial"] if eval_points else None,
        "overall_bpb_per_1k_steps": eval_points[-1]["bpb_per_1k_steps"] if eval_points else None,
        "overall_bpb_per_100m_tokens": eval_points[-1]["bpb_per_100m_tokens"] if eval_points else None,
        "eval_points": eval_points,
        "families": families_summary,
        "families_at_all_time_low_count": families_at_atl,
        "total_families": total_families,
        "max_family_atl_streak": max_family_atl_streak,
        "active_atl_families": active_atl_families,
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


def _validate_run_label(label: Any) -> str:
    """Validate a clean ASCII run label in linear time (zero regex)."""
    if not isinstance(label, str) or not (1 <= len(label) <= 64):
        raise ValueError("Run label must be a string of length 1..64")
    for ch in label:
        if not (ch.isascii() and (ch.isalnum() or ch in "_.-")):
            raise ValueError("Run label must match ASCII [A-Za-z0-9_.-]+")
    return label


def _parse_compare_log_spec(spec: str) -> tuple[str, Path]:
    """Parse ``<label>=<path>`` using linear ``str.partition('=')`` (zero regex)."""
    if not isinstance(spec, str):
        raise ValueError("compare-log entry must be a string")
    label, sep, raw_path = spec.partition("=")
    if sep != "=" or not raw_path:
        raise ValueError("compare-log must be formatted as <label>=<path>")
    clean_label = _validate_run_label(label)
    if "\x00" in raw_path:
        raise ValueError("NUL byte in compare-log path")
    return clean_label, Path(raw_path)


def _count_delta_sign_flips(eval_points: Sequence[Mapping[str, Any]]) -> int:
    flips = 0
    prev_sign = 0
    for pt in eval_points:
        d = _finite_float_or_none(pt.get("delta_bpb_prev"))
        if d is None or d == 0.0:
            continue
        cur_sign = 1 if d > 0.0 else -1
        if prev_sign != 0 and cur_sign != prev_sign:
            flips += 1
        prev_sign = cur_sign
    return flips


def compare_eval_trajectories(
    runs: Mapping[str, Mapping[str, Any]],
    *,
    target_tokens: int = 2_000_000_000,
    plateau_abs_bpb_per_100m: float = 0.0005,
    min_evals_for_anneal: int = 3,
    anneal_start_fraction: float = 0.82,
) -> dict[str, Any]:
    """Compare 1..16 Orrery eval trajectory reports and advise cosine-anneal readiness (zero regex/mmap)."""
    if not isinstance(runs, Mapping) or not (1 <= len(runs) <= MAX_COMPARE_RUNS):
        raise ValueError(f"runs must be a mapping containing 1..{MAX_COMPARE_RUNS} entries")
    if isinstance(target_tokens, bool) or not isinstance(target_tokens, int) or target_tokens <= 0:
        raise ValueError("target_tokens must be a positive integer")
    plat_100m = _finite_float_or_none(plateau_abs_bpb_per_100m)
    if plat_100m is None or plat_100m < 0.0:
        raise ValueError("plateau_abs_bpb_per_100m must be a finite non-negative number")
    if isinstance(min_evals_for_anneal, bool) or not isinstance(min_evals_for_anneal, int) or min_evals_for_anneal < 1:
        raise ValueError("min_evals_for_anneal must be a positive integer")
    asf = _finite_float_or_none(anneal_start_fraction)
    if asf is None or not (0.0 < asf <= 1.0):
        raise ValueError("anneal_start_fraction must be a finite float in (0.0, 1.0]")

    run_summaries: dict[str, dict[str, Any]] = {}
    family_across_runs: dict[str, dict[str, dict[str, Any]]] = {}

    for raw_label, report in runs.items():
        label = _validate_run_label(raw_label)
        if label in run_summaries:
            raise ValueError("Duplicate run label after validation")
        if not isinstance(report, Mapping) or report.get("schema") != EVAL_TRAJECTORY_SCHEMA:
            raise ValueError(f"Run {label!r} does not match schema {EVAL_TRAJECTORY_SCHEMA!r}")
        raw_pts = report.get("eval_points")
        if not isinstance(raw_pts, Sequence) or isinstance(raw_pts, (str, bytes)):
            raise ValueError(f"Run {label!r} missing valid eval_points list")

        valid_bpb_pts: list[tuple[int, float, Mapping[str, Any]]] = []
        for pt in raw_pts:
            if not isinstance(pt, Mapping):
                continue
            step_v = _strict_int_or_none(pt.get("step"))
            bpb_v = _finite_float_or_none(pt.get("val_bpb"))
            if step_v is not None and bpb_v is not None:
                valid_bpb_pts.append((step_v, bpb_v, pt))

        eval_count_raw = _strict_int_or_none(report.get("eval_count"))
        eval_count = eval_count_raw if eval_count_raw is not None else len(raw_pts)
        tps = _strict_int_or_none(report.get("tokens_per_step"))

        latest_pt: Mapping[str, Any] | None = raw_pts[-1] if raw_pts and isinstance(raw_pts[-1], Mapping) else None
        latest_eval_step = _strict_int_or_none(latest_pt.get("step")) if latest_pt is not None else None
        latest_val_bpb = _finite_float_or_none(latest_pt.get("val_bpb")) if latest_pt is not None else None
        latest_val_ppl = _finite_float_or_none(latest_pt.get("val_ppl")) if latest_pt is not None else None
        eval_est_tok = _strict_int_or_none(latest_pt.get("estimated_tokens")) if latest_pt is not None else None
        rep_latest_tok = _strict_int_or_none(report.get("latest_tokens"))
        if eval_est_tok is not None and rep_latest_tok is not None:
            est_tok = max(eval_est_tok, rep_latest_tok)
        elif eval_est_tok is not None:
            est_tok = eval_est_tok
        else:
            est_tok = rep_latest_tok
        rep_latest_step = _strict_int_or_none(report.get("latest_step"))
        if latest_eval_step is not None and rep_latest_step is not None:
            live_step = max(latest_eval_step, rep_latest_step)
        elif latest_eval_step is not None:
            live_step = latest_eval_step
        else:
            live_step = rep_latest_step
        eval_est_tok_f = _finite_float_or_none(eval_est_tok)
        est_tok_f = _finite_float_or_none(est_tok)
        target_tokens_f = _finite_float_or_none(target_tokens)
        eval_pct_target = (
            _round_or_none(100.0 * eval_est_tok_f / target_tokens_f, 4)
            if (eval_est_tok_f is not None and target_tokens_f is not None and target_tokens_f > 0.0)
            else None
        )
        live_pct_target = (
            _round_or_none(100.0 * est_tok_f / target_tokens_f, 4)
            if (est_tok_f is not None and target_tokens_f is not None and target_tokens_f > 0.0)
            else None
        )
        pct_target = live_pct_target

        best_val_bpb: float | None = None
        best_eval_step: int | None = None
        if valid_bpb_pts:
            best_step_pair, best_bpb_val, _ = min(valid_bpb_pts, key=lambda x: (x[1], x[0]))
            best_eval_step = best_step_pair
            best_val_bpb = best_bpb_val

        recent_bpb_per_100m = _finite_float_or_none(report.get("overall_bpb_per_100m_tokens"))
        recent_bpb_per_1k = _finite_float_or_none(report.get("overall_bpb_per_1k_steps"))
        sign_flips = _count_delta_sign_flips(raw_pts)

        # Convert 100M-token plateau threshold to 1k-step threshold using tokens_per_step when available.
        tps_f = _finite_float_or_none(tps)
        plateau_abs_bpb_per_1k = (
            plat_100m * (tps_f * 1000.0) / 100_000_000.0
            if (tps_f is not None and tps_f > 0.0)
            else plat_100m
        )

        fams_raw = report.get("families")
        fam_map = fams_raw if isinstance(fams_raw, Mapping) else {}
        fam_statuses: dict[str, str] = {}
        active_atl_fams: list[str] = []
        improving_atl_count = 0
        plateaued_count = 0
        bouncing_count = 0
        families_at_atl = 0

        for fname in sorted(fam_map):
            finfo = fam_map[fname]
            if not isinstance(fname, str) or not isinstance(finfo, Mapping):
                continue
            f_latest = _finite_float_or_none(finfo.get("latest_bpb"))
            f_best = _finite_float_or_none(finfo.get("best_bpb"))
            f_vel = _finite_float_or_none(finfo.get("velocity_bpb_per_1k_steps"))
            f_gain2 = _finite_float_or_none(finfo.get("last_two_intervals_bpb_gain"))
            raw_at_atl = finfo.get("at_all_time_low")
            if isinstance(raw_at_atl, bool):
                f_at_atl = raw_at_atl
            else:
                f_at_atl = bool(f_latest is not None and f_best is not None and f_latest <= f_best + 1e-12)
            f_ecount = _strict_int_or_none(finfo.get("eval_count")) or 0
            if f_at_atl:
                families_at_atl += 1
                active_atl_fams.append(fname)

            if f_latest is not None and f_best is not None and f_latest > f_best + 1e-6:
                f_status = "bouncing"
                bouncing_count += 1
            elif not f_at_atl:
                if (
                    (f_vel is not None and abs(f_vel) <= plateau_abs_bpb_per_1k)
                    or (f_ecount >= 3 and f_gain2 is not None and f_gain2 < 0.0005)
                    or (f_latest is not None and f_best is not None and abs(f_latest - f_best) <= 1e-6)
                ):
                    f_status = "plateaued"
                    plateaued_count += 1
                else:
                    f_status = "bouncing"
                    bouncing_count += 1
            elif (f_vel is not None and abs(f_vel) <= plateau_abs_bpb_per_1k) or (
                f_ecount >= 3 and f_gain2 is not None and f_gain2 < 0.0005
            ):
                f_status = "plateaued"
                plateaued_count += 1
            else:
                f_status = "improving_atl"
                improving_atl_count += 1

            fam_statuses[fname] = f_status
            family_across_runs.setdefault(fname, {})[label] = {
                "latest_bpb": _round_or_none(f_latest),
                "best_bpb": _round_or_none(f_best),
                "velocity_bpb_per_1k_steps": _round_or_none(f_vel),
                "status": f_status,
            }

        total_fams = len(fam_statuses)
        atl_frac = round(families_at_atl / float(total_fams), 4) if total_fams > 0 else 0.0
        plat_or_bounce_frac = (
            round((plateaued_count + bouncing_count) / float(total_fams), 4) if total_fams > 0 else 0.0
        )

        # Fallback: trust report counter if families dict was omitted.
        if total_fams == 0:
            rep_atl = _strict_int_or_none(report.get("families_at_all_time_low_count"))
            if rep_atl is not None:
                families_at_atl = rep_atl

        raw_latest_atl = latest_pt.get("at_all_time_low") if latest_pt is not None else None
        if not isinstance(raw_latest_atl, bool) and latest_pt is not None:
            raw_latest_atl = latest_pt.get("is_all_time_low")
        if isinstance(raw_latest_atl, bool):
            latest_at_atl = raw_latest_atl
        else:
            latest_at_atl = bool(
                latest_val_bpb is not None
                and best_val_bpb is not None
                and latest_val_bpb <= best_val_bpb + 1e-12
            )

        macro_bounce = bool(
            latest_val_bpb is not None
            and best_val_bpb is not None
            and latest_val_bpb > best_val_bpb + 1e-6
            and families_at_atl >= 1
        )

        raw_lr_mult = _finite_float_or_none(report.get("latest_lr_mult"))
        if raw_lr_mult is not None and raw_lr_mult >= 0.0:
            rep_lr_mult: float | None = 0.0 if raw_lr_mult == 0.0 else raw_lr_mult
        else:
            rep_lr_mult = None
        raw_fp8_decay_step = _strict_int_or_none(report.get("fp8_to_bf16_decay_step"))
        fp8_decay_step = raw_fp8_decay_step if (raw_fp8_decay_step is not None and raw_fp8_decay_step >= 0) else None
        is_actively_annealing = (rep_lr_mult is not None and rep_lr_mult < 0.9999) or (fp8_decay_step is not None)

        shallow_overall = recent_bpb_per_100m is not None and abs(recent_bpb_per_100m) <= plat_100m
        if eval_count < min_evals_for_anneal:
            anneal_status = "insufficient_evals"
            recommended_checkpoint_action = "await_more_evals"
            recommendation = (
                f"Collect at least {min_evals_for_anneal} eval points before deciding cosine anneal "
                f"(currently {eval_count})."
            )
        elif is_actively_annealing:
            anneal_status = "actively_annealing"
            recommended_checkpoint_action = "monitor_active_cooldown_to_completion"
            cooldown_details: list[str] = []
            if rep_lr_mult is not None and rep_lr_mult < 0.9999:
                cooldown_details.append(f"lr_mult={rep_lr_mult:.4f}")
            if fp8_decay_step is not None:
                cooldown_details.append(f"fp8_to_bf16_decay_step={fp8_decay_step}")
            if cooldown_details:
                recommendation = (
                    f"Run is actively annealing in cooldown ({', '.join(cooldown_details)}); "
                    "monitor evals to completion."
                )
            else:
                recommendation = (
                    "Run is actively annealing in cooldown (LR decay / BF16 precision active); "
                    "monitor evals to completion."
                )
        elif (pct_target is not None and pct_target >= asf * 100.0) or (
            shallow_overall and (total_fams == 0 or atl_frac < 0.25)
        ):
            anneal_status = "ready_for_cosine_anneal"
            recommended_checkpoint_action = "trigger_cosine_anneal_from_latest_ckpt"
            recommendation = (
                "Run is ready for cosine anneal: target token horizon reached or overall/sub-family gains plateaued."
            )
        elif (pct_target is not None and pct_target >= 75.0) or (
            not macro_bounce
            and total_fams > 0
            and atl_frac < 0.25
            and plat_or_bounce_frac >= 0.50
            and (shallow_overall or recent_bpb_per_100m is None or abs(recent_bpb_per_100m) <= plat_100m * 4.0)
        ):
            anneal_status = "approaching_anneal_window"
            recommended_checkpoint_action = "prepare_anneal_checkpoint_next_eval"
            recommendation = (
                "Approaching cosine-anneal window; monitor the next eval interval before dropping LR."
            )
        else:
            anneal_status = "hold_constant_lr"
            recommended_checkpoint_action = "continue_constant_lr_harvesting_atls"
            if macro_bounce:
                recommendation = (
                    "Hold constant LR: overall val_bpb bounced at high LR while sub-families continue hitting all-time lows."
                )
            else:
                recommendation = (
                    "Hold constant LR: sub-families are still breaking all-time lows below the anneal threshold."
                )

        latest_tok_per_s = _finite_float_or_none(report.get("latest_tok_per_s"))
        try:
            anneal_trigger_tokens: int | None = int(round(target_tokens * asf))
        except OverflowError:
            anneal_trigger_tokens = None
        tokens_to_anneal_window = (
            max(0, anneal_trigger_tokens - est_tok)
            if (anneal_trigger_tokens is not None and est_tok is not None)
            else None
        )
        tokens_to_anneal_f = _finite_float_or_none(tokens_to_anneal_window)
        if tokens_to_anneal_f is not None and tps_f is not None and tps_f > 0.0:
            raw_steps = tokens_to_anneal_f / tps_f
            steps_to_anneal_window = int(math.ceil(raw_steps)) if math.isfinite(raw_steps) else None
        else:
            steps_to_anneal_window = None
        estimated_seconds_to_anneal_window = (
            _round_or_none(tokens_to_anneal_f / latest_tok_per_s, 1)
            if (tokens_to_anneal_f is not None and latest_tok_per_s is not None and latest_tok_per_s > 0.0)
            else None
        )
        fam_streaks = [
            _strict_int_or_none(finfo.get("atl_streak"))
            for finfo in fam_map.values()
            if isinstance(finfo, Mapping) and _strict_int_or_none(finfo.get("atl_streak")) is not None
        ]
        if fam_streaks:
            max_fam_streak = max(s for s in fam_streaks if s is not None)
        else:
            max_fam_streak = _strict_int_or_none(report.get("max_family_atl_streak")) or 0
        if not fam_map:
            raw_active = report.get("active_atl_families")
            active_atl_fams = sorted(x for x in raw_active if isinstance(x, str)) if isinstance(raw_active, list) else []

        checkpoint_anneal_projection = {
            "anneal_start_fraction": round(asf, 4),
            "anneal_trigger_tokens": anneal_trigger_tokens,
            "tokens_to_anneal_window": tokens_to_anneal_window,
            "steps_to_anneal_window": steps_to_anneal_window,
            "estimated_seconds_to_anneal_window": estimated_seconds_to_anneal_window,
            "max_family_atl_streak": max_fam_streak,
            "active_atl_families": active_atl_fams,
            "recommended_checkpoint_action": recommended_checkpoint_action,
            "latest_lr_mult": _round_or_none(rep_lr_mult, 6),
            "fp8_to_bf16_decay_step": fp8_decay_step,
        }

        run_summaries[label] = {
            "latest_eval_step": latest_eval_step,
            "live_step": live_step,
            "eval_count": eval_count,
            "estimated_tokens": est_tok,
            "live_tokens": est_tok,
            "pct_target_tokens": pct_target,
            "eval_pct_target": eval_pct_target,
            "live_pct_target": live_pct_target,
            "latest_lr_mult": _round_or_none(rep_lr_mult, 6),
            "fp8_to_bf16_decay_step": fp8_decay_step,
            "latest_val_bpb": _round_or_none(latest_val_bpb),
            "best_val_bpb": _round_or_none(best_val_bpb),
            "best_eval_step": best_eval_step,
            "latest_at_all_time_low": latest_at_atl,
            "latest_val_ppl": _round_or_none(latest_val_ppl, 4),
            "recent_bpb_per_100m_tokens": _round_or_none(recent_bpb_per_100m),
            "recent_bpb_per_1k_steps": _round_or_none(recent_bpb_per_1k),
            "sign_flip_count": sign_flips,
            "constant_lr_macro_bounce": macro_bounce,
            "families_at_all_time_low_count": families_at_atl,
            "total_families": total_fams,
            "anneal_readiness": {
                "anneal_status": anneal_status,
                "atl_families_fraction": atl_frac,
                "plateau_or_bouncing_fraction": plat_or_bounce_frac,
                "improving_atl_count": improving_atl_count,
                "plateaued_count": plateaued_count,
                "bouncing_count": bouncing_count,
                "plateau_abs_bpb_per_100m": plat_100m,
                "plateau_abs_bpb_per_1k": _round_or_none(plateau_abs_bpb_per_1k),
                "recommendation": recommendation,
                "checkpoint_anneal_projection": checkpoint_anneal_projection,
            },
            "family_statuses": fam_statuses,
        }

    shared_families: dict[str, dict[str, Any]] = {}
    for fname in sorted(family_across_runs):
        per_run = family_across_runs[fname]
        if len(per_run) < 2:
            continue
        ranked = [
            (rlabel, info["latest_bpb"])
            for rlabel, info in sorted(per_run.items())
            if info["latest_bpb"] is not None
        ]
        leader_run: str | None = None
        bpb_spread: float | None = None
        if ranked:
            leader_run = min(ranked, key=lambda x: (x[1], x[0]))[0]
            bpb_vals = [x[1] for x in ranked]
            bpb_spread = _round_or_none(max(bpb_vals) - min(bpb_vals))
        shared_families[fname] = {
            "runs": {k: per_run[k] for k in sorted(per_run)},
            "leader_run": leader_run,
            "bpb_spread": bpb_spread,
        }

    bpb_candidates = [
        (rlabel, info["latest_val_bpb"])
        for rlabel, info in sorted(run_summaries.items())
        if info["latest_val_bpb"] is not None
    ]
    leader_by_bpb = min(bpb_candidates, key=lambda x: (x[1], x[0]))[0] if bpb_candidates else None

    vel_candidates = [
        (rlabel, info["recent_bpb_per_100m_tokens"])
        for rlabel, info in sorted(run_summaries.items())
        if info["recent_bpb_per_100m_tokens"] is not None
    ]
    fastest_improving = min(vel_candidates, key=lambda x: (x[1], x[0]))[0] if vel_candidates else None

    bounce_runs = [rlabel for rlabel, info in sorted(run_summaries.items()) if info["constant_lr_macro_bounce"]]
    headline_parts = [f"Compared {len(run_summaries)} run(s)"]
    if leader_by_bpb is not None:
        headline_parts.append(
            f"leader_by_bpb={leader_by_bpb} ({run_summaries[leader_by_bpb]['latest_val_bpb']:.4f} bpb)"
        )
    if fastest_improving is not None:
        headline_parts.append(
            f"fastest={fastest_improving} ({run_summaries[fastest_improving]['recent_bpb_per_100m_tokens']:+.4f} bpb/100M)"
        )
    if shared_families:
        headline_parts.append(f"{len(shared_families)} shared sub-family(ies)")
    if bounce_runs:
        headline_parts.append(f"macro-bounce detected on {', '.join(bounce_runs)}")
    headline = "; ".join(headline_parts) + "."

    return {
        "schema": EVAL_COMPARISON_SCHEMA,
        "target_tokens": target_tokens,
        "run_count": len(run_summaries),
        "leader_by_bpb": leader_by_bpb,
        "fastest_improving_by_100m_tokens": fastest_improving,
        "runs": run_summaries,
        "shared_families": shared_families,
        "headline": headline,
    }


def compare_eval_trajectory_logs(
    named_logs: Sequence[tuple[str, Path | str]],
    *,
    allowed_root: Path | str,
    tokens_per_step: int | None = None,
    target_tokens: int = 2_000_000_000,
    anneal_start_fraction: float = 0.82,
) -> dict[str, Any]:
    """Stream multiple confined training logs via ``_confine_and_open_log`` and compare their trajectories."""
    if not named_logs or len(named_logs) > MAX_COMPARE_RUNS:
        raise ValueError(f"named_logs must contain 1..{MAX_COMPARE_RUNS} entries")
    reports: dict[str, dict[str, Any]] = {}
    for entry in named_logs:
        if not isinstance(entry, tuple) or len(entry) != 2:
            raise ValueError("Each named_logs entry must be a (label, path) 2-tuple")
        raw_label, log_path = entry
        label = _validate_run_label(raw_label)
        if label in reports:
            raise ValueError(f"Duplicate compare run label: {label!r}")
        reports[label] = analyze_eval_trajectory(
            log_path,
            allowed_root=allowed_root,
            tokens_per_step=tokens_per_step,
        )
    return compare_eval_trajectories(
        reports,
        target_tokens=target_tokens,
        anneal_start_fraction=anneal_start_fraction,
    )


def format_eval_trajectory_markdown(report: Mapping[str, Any]) -> str:
    """Render a GitHub-Flavored Markdown summary for a single training-log trajectory report."""
    lines = [
        "### Eval Trajectory Summary",
        "",
        str(report.get("headline", "")),
        "",
        "| Step | Est. Tokens | val_bpb | val_ppl | Δ prev | bpb/1k steps | bpb/100M tok | ATL |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |",
    ]
    for pt in report.get("eval_points", ()):
        lines.append(
            f"| {pt['step']} | {pt['estimated_tokens']} | {pt['val_bpb']} | {pt['val_ppl']} | "
            f"{pt['delta_bpb_prev']} | {pt['bpb_per_1k_steps']} | {pt['bpb_per_100m_tokens']} | "
            f"{'yes' if pt['is_all_time_low'] else 'no'} |"
        )
    fams = report.get("families") or {}
    if isinstance(fams, Mapping) and fams:
        lines.extend([
            "",
            "| Sub-family | Latest BPB | Best BPB | Best Step | vel_1k | ATL |",
            "| :--- | ---: | ---: | ---: | ---: | :---: |",
        ])
        for name, info in sorted(fams.items()):
            lines.append(
                f"| {name} | {info['latest_bpb']} | {info['best_bpb']} | {info['best_step']} | "
                f"{info['velocity_bpb_per_1k_steps']} | {'yes' if info['at_all_time_low'] else 'no'} |"
            )
    return "\n".join(lines) + "\n"


def _resolve_live_progress_display(run_summary: Mapping[str, Any]) -> tuple[Any, Any, Any, Any, bool]:
    """Compute ``(eval_step, live_step, live_pct, eval_pct, live_ahead)`` for comparison formatters."""
    eval_step = run_summary.get("latest_eval_step")
    live_step = run_summary.get("live_step")
    live_pct = run_summary.get("live_pct_target")
    if live_pct is None:
        live_pct = run_summary.get("pct_target_tokens")
    eval_pct = run_summary.get("eval_pct_target")
    live_ahead = (
        (live_step is not None and (eval_step is None or live_step > eval_step))
        or (live_pct is not None and eval_pct is not None and live_pct > eval_pct + 1e-6)
    )
    return eval_step, live_step, live_pct, eval_pct, live_ahead


def format_eval_comparison_markdown(report: Mapping[str, Any]) -> str:
    """Render a GitHub-Flavored Markdown comparison table + plain-English takeaway (zero regex)."""
    lines = [
        "### Multi-Run Eval Trajectory Comparison",
        "",
        str(report.get("headline", "")),
        "",
        "| Run | Step | Evals | % Target | Latest BPB | Best BPB (Step) | bpb/100M | Flips | Macro Bounce | Max ATL Streak | Steps to Anneal | Anneal Status | Checkpoint Action |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: | :--- | :--- |",
    ]
    runs = report.get("runs") or {}
    for label in sorted(runs):
        r = runs[label]
        ar = r.get("anneal_readiness") or {}
        proj = ar.get("checkpoint_anneal_projection") or {}
        eval_step, live_step, live_pct, eval_pct, live_ahead = _resolve_live_progress_display(r)
        eval_step_s = "n/a" if eval_step is None else f"{eval_step}"
        if live_ahead and live_step is not None:
            step_s = f"{eval_step_s} (live {live_step})"
        else:
            step_s = eval_step_s
        if live_pct is None:
            pct_s = "n/a"
        elif live_ahead and eval_pct is not None and live_pct > eval_pct + 1e-6:
            pct_s = f"{live_pct:.2f}% (eval {eval_pct:.2f}%)"
        else:
            pct_s = f"{live_pct:.2f}%"
        best_s = f"{r['best_val_bpb']} ({r['best_eval_step']})" if r.get("best_val_bpb") is not None else "n/a"
        lines.append(
            f"| {label} | {step_s} | {r.get('eval_count')} | {pct_s} | "
            f"{r.get('latest_val_bpb')} | {best_s} | {r.get('recent_bpb_per_100m_tokens')} | "
            f"{r.get('sign_flip_count')} | {'yes' if r.get('constant_lr_macro_bounce') else 'no'} | "
            f"{proj.get('max_family_atl_streak')} | {proj.get('steps_to_anneal_window')} | "
            f"{ar.get('anneal_status')} | {proj.get('recommended_checkpoint_action')} |"
        )
    if runs:
        lines.append("")
        for label in sorted(runs):
            rec = (runs[label].get("anneal_readiness") or {}).get("recommendation", "")
            if rec:
                lines.append(f"- **{label}:** {rec}")
    shared = report.get("shared_families") or {}
    if isinstance(shared, Mapping) and shared:
        lines.extend([
            "",
            "#### Shared Sub-Families",
            "",
            "| Sub-family | Leader | Spread (BPB) | Per-Run Latest BPB |",
            "| :--- | :--- | ---: | :--- |",
        ])
        for fname in sorted(shared):
            sinfo = shared[fname]
            per_run_s = ", ".join(
                f"{rl}={rv.get('latest_bpb')}" for rl, rv in sorted((sinfo.get("runs") or {}).items())
            )
            lines.append(f"| {fname} | {sinfo.get('leader_run')} | {sinfo.get('bpb_spread')} | {per_run_s} |")
    return "\n".join(lines) + "\n"


def format_eval_comparison_text(report: Mapping[str, Any]) -> str:
    """Render a compact plain-text comparison report."""
    lines = [str(report.get("headline", ""))]
    for label, r in sorted((report.get("runs") or {}).items()):
        ar = r.get("anneal_readiness") or {}
        proj = ar.get("checkpoint_anneal_projection") or {}
        eval_step, live_step, live_pct, _eval_pct, live_ahead = _resolve_live_progress_display(r)
        eval_step_s = "n/a" if eval_step is None else f"{eval_step}"
        live_suffix = f" live_step={live_step} live_pct={live_pct}" if live_ahead else ""
        lines.append(
            f"  {label}: step={eval_step_s}{live_suffix} bpb={r.get('latest_val_bpb')} "
            f"best={r.get('best_val_bpb')}@{r.get('best_eval_step')} "
            f"per_100m={r.get('recent_bpb_per_100m_tokens')} pct={r.get('pct_target_tokens')} "
            f"flips={r.get('sign_flip_count')} bounce={r.get('constant_lr_macro_bounce')} "
            f"max_atl_streak={proj.get('max_family_atl_streak')} "
            f"steps_to_anneal={proj.get('steps_to_anneal_window')} "
            f"anneal={ar.get('anneal_status')} "
            f"action={proj.get('recommended_checkpoint_action')}"
        )
    shared = report.get("shared_families") or {}
    if isinstance(shared, Mapping) and shared:
        lines.append("shared_families:")
        for fname, sinfo in sorted(shared.items()):
            lines.append(f"  {fname}: leader={sinfo.get('leader_run')} spread={sinfo.get('bpb_spread')}")
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    """Confined CLI for streaming Orrery training-log EVAL step trajectory analysis."""
    parser = argparse.ArgumentParser(
        description="Zero-mmap streaming MoE training-log EVAL step trajectory & sub-family BPB velocity analyzer."
    )
    parser.add_argument("--log", type=Path, default=None, help="Single training log path to stream")
    parser.add_argument(
        "--compare-log",
        action="append",
        default=None,
        metavar="LABEL=PATH",
        help="Repeatable labeled training log for multi-run comparison (zero regex)",
    )
    parser.add_argument("--allowed-root", type=Path, required=True, help="Root confinement directory")
    parser.add_argument("--tokens-per-step", type=int, default=None, help="Optional explicit tokens per step override")
    parser.add_argument(
        "--target-tokens",
        type=int,
        default=2_000_000_000,
        help="Target token horizon for anneal readiness percentages",
    )
    parser.add_argument("--format", choices=("json", "text", "markdown"), default="json", help="Output format")
    args = parser.parse_args(argv)

    has_single = args.log is not None
    has_compare = bool(args.compare_log)
    if has_single == has_compare:
        parser.error("Specify either --log <path> or one or more --compare-log <label>=<path>")

    err_label = os.path.basename(str(args.log)) if has_single else "compare-log"
    try:
        if has_compare:
            parsed_logs = [_parse_compare_log_spec(spec) for spec in args.compare_log]
            report = compare_eval_trajectory_logs(
                parsed_logs,
                allowed_root=args.allowed_root,
                tokens_per_step=args.tokens_per_step,
                target_tokens=args.target_tokens,
            )
        else:
            report = analyze_eval_trajectory(
                args.log,
                allowed_root=args.allowed_root,
                tokens_per_step=args.tokens_per_step,
            )
    except OSError as exc:
        msg = exc.strerror or type(exc).__name__
        print(f"error ({err_label}): {msg}", file=sys.stderr)
        return 2
    except ValueError as exc:
        msg = " ".join(str(exc).splitlines())
        print(f"error ({err_label}): {msg}", file=sys.stderr)
        return 2

    if has_compare:
        if args.format == "markdown":
            print(format_eval_comparison_markdown(report), end="")
        elif args.format == "text":
            print(format_eval_comparison_text(report), end="")
        else:
            print(json.dumps(report, indent=2, sort_keys=True, allow_nan=False))
    else:
        if args.format == "markdown":
            print(format_eval_trajectory_markdown(report), end="")
        elif args.format == "text":
            print(format_eval_trajectory_text(report), end="")
        else:
            print(json.dumps(report, indent=2, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
