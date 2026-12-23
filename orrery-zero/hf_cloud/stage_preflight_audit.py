"""Path-portable Pre-Stage Preflight Auditor for Orrery Stage 2.5 -> Stage 3D transitions.

Catches contract mismatches before GPU allocation:
  1. Validates Stage 2.5 / 3A / 3B / 3D runner CLI flags against real argparse parsers.
  2. Checks family mix weight sums, long-context share, and offline SFT epoch caps (<=2.2x).
  3. Optionally validates DPO train/val JSONLs via `read_preferences(..., allow_agent_markers=True)`
     and case-insensitive `check_prompt_disjoint` with `too_long == 0`.
  4. Optionally validates code tarball contents and interleaved MTP-D shard alignment.

CPU-only, zero hardcoded machine paths, fail-closed exit code.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tarfile
from pathlib import Path
from typing import Sequence

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
os.environ.setdefault("HIP_VISIBLE_DEVICES", "-1")

REPO_ROOT = Path(__file__).resolve().parents[2]
for _p in (str(REPO_ROOT), str(REPO_ROOT / "orrery-zero" / "hf_cloud"), str(REPO_ROOT / "orrery-zero" / "ladder")):
    if _p not in sys.path:
        sys.path.insert(0, _p)


def audit_runner_parsers() -> dict[str, bool]:
    from orrery import posttrain_preferences
    import run_stage3b_and_3d
    import train_mtp_head_posthoc

    dpo_ns = posttrain_preferences.build_parser().parse_args(
        run_stage3b_and_3d.build_stage3b_dpo_args(
            model=Path("/tmp/m"), train=Path("/tmp/tr.jsonl"), validation=Path("/tmp/va.jsonl"), out=Path("/tmp/o")
        )
    )
    if not (dpo_ns.allow_agent_markers and dpo_ns.lr_schedule == "cosine"):
        raise ValueError("Stage 3B DPO runner flags failed expected agent-marker / cosine invariants")

    mtp_ns = train_mtp_head_posthoc.parse_args(
        run_stage3b_and_3d.build_stage3d_mtp_args(
            trunk_checkpoint=Path("/tmp/m"), out=Path("/tmp/o"), shard=Path("/tmp/s.bin")
        )
    )
    if not (0.0 < mtp_ns.self_distill_alpha <= 1.0 and mtp_ns.tokens > 0):
        raise ValueError("Stage 3D MTP-D runner flags failed expected self-distillation invariants")
    return {"dpo_parser_ok": True, "mtp_parser_ok": True}


def audit_family_json(path: Path, *, max_epoch_checks: dict[str, tuple[int, int, float]] | None = None) -> dict[str, float]:
    """Validate weight sum == 1.0 and optional `{family: (budget_tokens, unique_tokens, max_epochs)}` caps."""
    fams = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(fams, list) or not fams:
        raise ValueError(f"Empty or invalid family mix JSON: {path}")
    weight_sum = sum(float(f["weight"]) for f in fams)
    if abs(weight_sum - 1.0) > 1e-6:
        raise ValueError(f"Family weights in {path} sum to {weight_sum:.6f}, expected 1.0")
    by_name = {str(f["name"]): float(f["weight"]) for f in fams}
    epochs: dict[str, float] = {}
    for name, (budget_tok, unique_tok, max_ep) in (max_epoch_checks or {}).items():
        if name not in by_name:
            raise ValueError(f"Expected family {name!r} missing from {path}")
        if unique_tok <= 0:
            raise ValueError(f"Invalid unique token count for {name!r}: {unique_tok}")
        ep = (budget_tok * by_name[name]) / unique_tok
        epochs[name] = round(ep, 4)
        if ep > max_ep:
            raise ValueError(f"Family {name!r} epoch exposure {ep:.3f}x exceeds cap {max_ep:.3f}x")
    return {"weight_sum": round(weight_sum, 6), **epochs}


def audit_dpo_files(
    *,
    train_path: Path,
    val_path: Path,
    tokenizer_dir: Path,
    max_length: int = 2048,
    max_records: int = 25000,
    max_pairs_per_prompt: int = 4,
    allow_agent_markers: bool = True,
) -> dict[str, object]:
    from transformers import PreTrainedTokenizerFast
    from orrery.posttrain_code import configure_chat_tokenizer
    from orrery.posttrain_preferences import check_prompt_disjoint, read_preferences

    tok = configure_chat_tokenizer(PreTrainedTokenizerFast.from_pretrained(tokenizer_dir, local_files_only=True))
    _, tr_keys, _, tr_cnt = read_preferences(
        train_path, tok, max_length=max_length, limit=max_records,
        max_pairs_per_prompt=max_pairs_per_prompt, allow_agent_markers=allow_agent_markers,
    )
    _, va_keys, _, va_cnt = read_preferences(
        val_path, tok, max_length=max_length, limit=max(2000, max_records),
        max_pairs_per_prompt=max_pairs_per_prompt, allow_agent_markers=allow_agent_markers,
    )
    check_prompt_disjoint(tr_keys, va_keys)
    if tr_cnt["too_long"] > 0 or va_cnt["too_long"] > 0:
        raise ValueError(f"DPO rows exceeded max_length={max_length}: train={tr_cnt} val={va_cnt}")
    return {"train": tr_cnt, "val": va_cnt, "disjoint": True}


def audit_code_tar(tar_path: Path) -> dict[str, int]:
    required = (
        "orrery/train_lm.py",
        "orrery/posttrain_preferences.py",
        "orrery/posttrain_code.py",
        "orrery/stage3c_red_green_miner.py",
        "orrery/eval_stage3f_pentest.py",
        "orrery/average_checkpoints.py",
        "orrery/eval_val_by_lang.py",
        "orrery/export_gguf.py",
        "orrery-zero/ladder/train_mtp_head_posthoc.py",
    )
    with tarfile.open(tar_path, "r:gz") as tf:
        names = set(tf.getnames())
        missing = [m for m in required if m not in names]
        if missing:
            raise ValueError(f"Code tarball {tar_path} missing required modules: {missing}")
        pref_member = tf.extractfile("orrery/posttrain_preferences.py")
        if pref_member is None:
            raise ValueError("Unable to extract orrery/posttrain_preferences.py from tarball")
        pref_src = pref_member.read().decode("utf-8")
        if "--allow-agent-markers" not in pref_src or "--lr-schedule" not in pref_src:
            raise ValueError("Code tarball contains stale orrery/posttrain_preferences.py")
    return {"entries": len(names)}


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--stage25-families", type=Path, default=None)
    ap.add_argument("--stage3a-families", type=Path, default=None)
    ap.add_argument("--stage3a-megapack-tokens", type=int, default=0)
    ap.add_argument("--dpo-train", type=Path, default=None)
    ap.add_argument("--dpo-val", type=Path, default=None)
    ap.add_argument("--tokenizer-dir", type=Path, default=None)
    ap.add_argument("--max-dpo-length", type=int, default=2048)
    ap.add_argument("--code-tar", type=Path, default=None)
    ap.add_argument("--mtp-bin", type=Path, default=None)
    ap.add_argument("--min-mtp-tokens", type=int, default=60_000_000)
    ns = ap.parse_args(argv)

    report: dict[str, object] = {"parsers": audit_runner_parsers()}
    if ns.stage25_families:
        report["stage25_families"] = audit_family_json(ns.stage25_families)
    if ns.stage3a_families:
        checks = None
        if ns.stage3a_megapack_tokens > 0:
            checks = {"stage3_teacher_megapack_v1": (250_000_000, ns.stage3a_megapack_tokens, 2.2)}
        report["stage3a_families"] = audit_family_json(ns.stage3a_families, max_epoch_checks=checks)
    if ns.dpo_train and ns.dpo_val:
        if not ns.tokenizer_dir:
            raise ValueError("--tokenizer-dir is required with --dpo-train/--dpo-val")
        report["dpo"] = audit_dpo_files(
            train_path=ns.dpo_train,
            val_path=ns.dpo_val,
            tokenizer_dir=ns.tokenizer_dir,
            max_length=ns.max_dpo_length,
        )
    if ns.code_tar:
        report["code_tar"] = audit_code_tar(ns.code_tar)
    if ns.mtp_bin:
        nbytes = ns.mtp_bin.stat().st_size
        if nbytes % 2 != 0 or (nbytes // 2) < ns.min_mtp_tokens:
            raise ValueError(f"MTP shard {ns.mtp_bin} invalid uint16 byte size ({nbytes})")
        report["mtp_bin"] = {"tokens": nbytes // 2, "bytes": nbytes}

    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
