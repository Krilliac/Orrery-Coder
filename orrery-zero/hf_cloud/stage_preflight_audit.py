"""Path-portable Pre-Stage Preflight Auditor for Orrery Stage 2.5 -> Stage 3D transitions.

Catches contract mismatches before GPU allocation:
  1. Dry-parses AND validates Stage 2.5 / 3A / 3B / 3D cloud runner CLI flags against the real
     `orrery.train_lm` (`build_arg_parser` + `_validate_run_args` + `_refuse_overrides_with_resume`),
     `orrery.posttrain_preferences.build_parser`, and `train_mtp_head_posthoc.parse_args`.
  2. Validates family mix JSON schemas (dict entries, unique non-empty names, non-empty manifest
     paths, finite positive weights summing to 1.0) and optional offline SFT epoch caps (<=2.2x).
  3. Optionally validates DPO train/val JSONLs via `read_preferences(..., allow_agent_markers=True)`
     and case-insensitive `check_prompt_disjoint` with `too_long == 0`.
  4. Optionally validates code tarball safety/required modules (including `export_training_core.py`)
     and interleaved MTP-D uint16 shard alignment/size.

CPU-only, zero hardcoded machine paths, fail-closed exit code.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import tarfile
import tempfile
from pathlib import Path
from typing import Sequence

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
os.environ.setdefault("HIP_VISIBLE_DEVICES", "-1")

REPO_ROOT = Path(__file__).resolve().parents[2]
for _p in (str(REPO_ROOT), str(REPO_ROOT / "orrery-zero" / "hf_cloud"), str(REPO_ROOT / "orrery-zero" / "ladder")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from stage_runner_common import normalize_and_validate_tar_member_name, validate_code_tar_members

_MAX_TAR_SOURCE_READ_BYTES: int = 2_000_000


def audit_runner_parsers() -> dict[str, bool]:
    """Dry-parse and run real validators on all four cloud runners (Stages 2.5, 3A, 3B, 3D)."""
    from orrery import posttrain_preferences, train_lm
    import run_stage25_8k
    import run_stage3a_sft
    import run_stage3b_and_3d
    import train_mtp_head_posthoc

    train_parser = train_lm.build_arg_parser()
    with tempfile.TemporaryDirectory(prefix="orrery_audit_parsers_") as tmp_dir_str:
        tmp = Path(tmp_dir_str)
        dummy_manifest = tmp / "manifest.json"
        dummy_manifest.write_text("{}", encoding="utf-8")
        dummy_families = tmp / "families.json"
        dummy_families.write_text(
            json.dumps([{"name": "code", "manifest": str(dummy_manifest), "weight": 1.0}]),
            encoding="utf-8",
        )
        dummy_model = tmp / "model"
        dummy_tok = tmp / "tok"

        # Stage 2.5 fresh + resumed
        for label, resume_state in (("stage25_fresh", None), ("stage25_resume", "latest")):
            argv = run_stage25_8k.build_stage25_train_args(
                tmp / f"out_{label}",
                stage2_winner=dummy_model,
                families_json=dummy_families,
                tok_dir=dummy_tok,
                resume_state=resume_state,
            )
            ns = train_parser.parse_args(argv)
            train_lm._validate_run_args(ns)
            train_lm._refuse_overrides_with_resume(ns)
            if ns.seq_len != 8192 or float(ns.rope_theta) != 150000.0 or ns.intra_doc_mask:
                raise ValueError(f"Stage 2.5 ({label}) invariants violated")

        # Stage 3A fresh + resumed
        for label, resume_state in (("stage3a_fresh", None), ("stage3a_resume", "latest")):
            argv = run_stage3a_sft.build_stage3a_train_args(
                tmp / f"out_{label}",
                stage25_winner=dummy_model,
                families_json=dummy_families,
                tok_dir=dummy_tok,
                resume_state=resume_state,
            )
            ns = train_parser.parse_args(argv)
            train_lm._validate_run_args(ns)
            train_lm._refuse_overrides_with_resume(ns)
            if ns.seq_len != 4096 or getattr(ns, "ocp_fp8_linear", False) or ns.intra_doc_mask:
                raise ValueError(f"Stage 3A ({label}) invariants violated")

        # Stage 3B DPO
        dpo_ns = posttrain_preferences.build_parser().parse_args(
            run_stage3b_and_3d.build_stage3b_dpo_args(
                model=dummy_model,
                train=tmp / "tr.jsonl",
                validation=tmp / "va.jsonl",
                out=tmp / "dpo_out",
            )
        )
        if not (dpo_ns.allow_agent_markers and dpo_ns.lr_schedule == "cosine"):
            raise ValueError("Stage 3B DPO runner flags failed expected agent-marker / cosine invariants")

        # Stage 3D MTP-D
        mtp_ns = train_mtp_head_posthoc.parse_args(
            run_stage3b_and_3d.build_stage3d_mtp_args(
                trunk_checkpoint=dummy_model,
                out=tmp / "mtp_out",
                shard=tmp / "s.bin",
            )
        )
        if not (0.0 < mtp_ns.self_distill_alpha <= 1.0 and mtp_ns.tokens > 0):
            raise ValueError("Stage 3D MTP-D runner flags failed expected self-distillation invariants")

    return {
        "stage25_parser_ok": True,
        "stage25_resume_parser_ok": True,
        "stage3a_parser_ok": True,
        "stage3a_resume_parser_ok": True,
        "dpo_parser_ok": True,
        "mtp_parser_ok": True,
    }


def audit_family_json(
    path: Path, *, max_epoch_checks: dict[str, tuple[int, int, float]] | None = None
) -> dict[str, float]:
    """Validate schema, unique names, finite positive weights summing to 1.0, and epoch caps."""
    fams = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(fams, list) or not fams:
        raise ValueError(f"Empty or invalid family mix JSON: {path}")

    by_name: dict[str, float] = {}
    weight_sum = 0.0
    for idx, entry in enumerate(fams):
        if not isinstance(entry, dict):
            raise ValueError(f"Family entry #{idx} in {path} must be a JSON object")
        raw_name = entry.get("name")
        if not isinstance(raw_name, str) or not raw_name.strip():
            raise ValueError(f"Family entry #{idx} in {path} missing non-empty string 'name'")
        name = raw_name.strip()
        if name in by_name:
            raise ValueError(f"Duplicate family name {name!r} in {path}")

        raw_manifest = entry.get("manifest")
        if not isinstance(raw_manifest, str) or not raw_manifest.strip():
            raise ValueError(f"Family {name!r} in {path} missing non-empty string 'manifest'")

        raw_weight = entry.get("weight")
        if isinstance(raw_weight, bool) or not isinstance(raw_weight, (int, float)):
            raise ValueError(f"Family {name!r} in {path} has non-numeric weight {raw_weight!r}")
        weight = float(raw_weight)
        if not (math.isfinite(weight) and weight > 0.0):
            raise ValueError(f"Family {name!r} in {path} weight must be finite and > 0, got {weight!r}")

        by_name[name] = weight
        weight_sum += weight

    if not (math.isfinite(weight_sum) and abs(weight_sum - 1.0) <= 1e-6):
        raise ValueError(f"Family weights in {path} sum to {weight_sum:.6f}, expected 1.0")

    epochs: dict[str, float] = {}
    for name, (budget_tok, unique_tok, max_ep) in (max_epoch_checks or {}).items():
        if name not in by_name:
            raise ValueError(f"Expected family {name!r} missing from {path}")
        if budget_tok <= 0 or unique_tok <= 0 or not (math.isfinite(max_ep) and max_ep > 0.0):
            raise ValueError(f"Invalid epoch check params for {name!r}: {(budget_tok, unique_tok, max_ep)}")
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


def audit_family_doc_starts(path: Path, tokenizer_dir: Path) -> dict[str, object]:
    """Verify every locally accessible family manifest shares one document-start token."""
    from transformers import PreTrainedTokenizerFast
    from orrery.document_prompts import resolve_doc_start

    tok = PreTrainedTokenizerFast.from_pretrained(tokenizer_dir, local_files_only=True)
    fams = json.loads(path.read_text(encoding="utf-8"))
    resolved: dict[str, list[object]] = {}
    missing: list[str] = []
    for entry in fams:
        name = str(entry["name"]).strip()
        raw_manifest = Path(str(entry["manifest"]))
        cand = raw_manifest if raw_manifest.is_absolute() else (path.parent / raw_manifest)
        if not cand.is_file():
            missing.append(name)
            continue
        manifest = json.loads(cand.read_text(encoding="utf-8"))
        doc_id, kind = resolve_doc_start(manifest, tok)
        resolved[name] = [doc_id, kind]

    if not resolved:
        raise ValueError(f"No readable family manifests found for doc-start audit: {path} (missing={missing})")
    unique = {tuple(v) for v in resolved.values()}
    if len(unique) != 1:
        raise ValueError(f"Family manifests in {path} disagree on document_start: {resolved}")
    only_id, only_kind = next(iter(unique))
    if only_id is None:
        raise ValueError(f"Family manifests in {path} resolved empty document_start id: {resolved}")
    return {"document_start": [only_id, only_kind], "checked": resolved, "missing_local": missing}


def audit_code_tar(tar_path: Path) -> dict[str, int]:
    required = (
        "orrery/train_lm.py",
        "orrery/export_training_core.py",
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
        members, norm_names = validate_code_tar_members(tf)
        missing = [m for m in required if m not in norm_names]
        if missing:
            raise ValueError(f"Code tarball {tar_path} missing required modules: {missing}")

        pref_info = next(
            (
                m for m in members
                if m.isreg()
                and normalize_and_validate_tar_member_name(m.name, is_dir=False) == "orrery/posttrain_preferences.py"
            ),
            None,
        )
        if pref_info is None:
            raise ValueError("Unable to locate regular file orrery/posttrain_preferences.py in tarball")
        pref_handle = tf.extractfile(pref_info)
        if pref_handle is None:
            raise ValueError("Unable to extract orrery/posttrain_preferences.py from tarball")
        raw = pref_handle.read(_MAX_TAR_SOURCE_READ_BYTES + 1)
        if len(raw) > _MAX_TAR_SOURCE_READ_BYTES:
            raise ValueError(f"orrery/posttrain_preferences.py exceeds {_MAX_TAR_SOURCE_READ_BYTES} bytes")
        pref_src = raw.decode("utf-8")
        if "--allow-agent-markers" not in pref_src or "--lr-schedule" not in pref_src:
            raise ValueError("Code tarball contains stale orrery/posttrain_preferences.py")
    return {"entries": len(norm_names)}


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--stage25-families", type=Path, default=None)
    ap.add_argument("--stage3a-families", type=Path, default=None)
    ap.add_argument("--stage3a-megapack-tokens", type=int, default=0)
    ap.add_argument("--check-doc-starts", action="store_true")
    ap.add_argument("--dpo-train", type=Path, default=None)
    ap.add_argument("--dpo-val", type=Path, default=None)
    ap.add_argument("--tokenizer-dir", type=Path, default=None)
    ap.add_argument("--max-dpo-length", type=int, default=2048)
    ap.add_argument("--code-tar", type=Path, default=None)
    ap.add_argument("--mtp-bin", type=Path, default=None)
    ap.add_argument("--min-mtp-tokens", type=int, default=60_000_000)
    ns = ap.parse_args(argv)

    if ns.stage3a_megapack_tokens < 0:
        raise ValueError(f"--stage3a-megapack-tokens must be >= 0, got {ns.stage3a_megapack_tokens}")
    if ns.stage3a_megapack_tokens > 0 and ns.stage3a_families is None:
        raise ValueError("--stage3a-megapack-tokens requires --stage3a-families")
    if bool(ns.dpo_train) != bool(ns.dpo_val):
        raise ValueError("Both --dpo-train and --dpo-val must be passed together")

    report: dict[str, object] = {"parsers": audit_runner_parsers()}
    if ns.stage25_families:
        report["stage25_families"] = audit_family_json(ns.stage25_families)
        if ns.check_doc_starts:
            if not ns.tokenizer_dir:
                raise ValueError("--tokenizer-dir is required with --check-doc-starts")
            report["stage25_doc_starts"] = audit_family_doc_starts(ns.stage25_families, ns.tokenizer_dir)
    if ns.stage3a_families:
        checks = None
        if ns.stage3a_megapack_tokens > 0:
            checks = {"stage3_teacher_megapack_v1": (250_000_000, ns.stage3a_megapack_tokens, 2.2)}
        report["stage3a_families"] = audit_family_json(ns.stage3a_families, max_epoch_checks=checks)
        if ns.check_doc_starts:
            if not ns.tokenizer_dir:
                raise ValueError("--tokenizer-dir is required with --check-doc-starts")
            report["stage3a_doc_starts"] = audit_family_doc_starts(ns.stage3a_families, ns.tokenizer_dir)
    if ns.check_doc_starts and not (ns.stage25_families or ns.stage3a_families):
        raise ValueError("--check-doc-starts requires --stage25-families or --stage3a-families")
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
