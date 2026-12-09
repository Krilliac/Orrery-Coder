"""Audit and (optionally) decontaminate pretokenized uint16 pretrain shards against held-out eval suites.

Strictly CPU-only (forces CUDA_VISIBLE_DEVICES=-1) and dry-run/audit-only by default.

Reads real ``uint16`` token shards from ``--shard-dir``, splits each shard on ``eos_token_id`` into exact document
token slices, decodes them with ``--tokenizer-dir`` (Rust ``tokenizers.Tokenizer.decode_batch``), and checks every
document against the vectorized held-out eval fingerprint index (``prepare_stage2_annealing.load_eval_fingerprints``).

Modes:
  - Default (audit-only): scans shards and writes a JSON report. Writes a ``blocked_hits == 0`` proof ONLY if
    zero hits are found across every scanned train shard and ``val.bin``; refuses to mint a clean proof if any
    contaminated document is found.
  - ``--clean-out-dir <DIR>``: materializes a clean copy of the scanned shards (copying zero-hit shards verbatim,
    and dropping only the exact contaminated ``[start:end]`` token slices from shards with hits), writes an updated
    ``manifest.json`` that passes ``verify_manifest``, and writes a cryptographically bound ``blocked_hits == 0``
    decontamination proof (recording every dropped contaminated document count for audit transparency).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import numpy as np

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["HIP_VISIBLE_DEVICES"] = "-1"

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent.parent
for _p in (str(REPO_ROOT), str(HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import prepare_stage2_annealing as p2  # noqa: E402


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _split_doc_spans(tokens: np.ndarray, eos_id: int) -> list[tuple[int, int]]:
    """Split a flat 1-D uint16 token array into inclusive-exclusive ``(start, end)`` spans ending at ``eos_id``."""
    eos_pos = np.flatnonzero(tokens == eos_id)
    spans: list[tuple[int, int]] = []
    start = 0
    for pos in eos_pos.tolist():
        end = pos + 1
        if end > start:
            spans.append((start, end))
        start = end
    if start < int(tokens.size):
        spans.append((start, int(tokens.size)))
    return spans


def audit_one_shard(
    shard_path: Path,
    tok: Any,
    eval_index: p2.EvalFingerprintIndex,
    *,
    eos_id: int,
    decode_batch_size: int = 2048,
    clean_out_path: Path | None = None,
) -> dict[str, Any]:
    """Scan one uint16 shard against ``eval_index``; optionally write a cleaned copy dropping contaminated doc slices."""
    arr = np.fromfile(shard_path, dtype="<u2")
    spans = _split_doc_spans(arr, eos_id)
    hit_indices: list[int] = []
    hit_samples: list[str] = []

    for base in range(0, len(spans), decode_batch_size):
        batch_spans = spans[base : base + decode_batch_size]
        seqs = [arr[s:e].tolist() for s, e in batch_spans]
        texts = tok.decode_batch(seqs, skip_special_tokens=True)
        for off, text in enumerate(texts):
            if text and p2.is_contaminated_text(text, eval_index):
                doc_idx = base + off
                hit_indices.append(doc_idx)
                if len(hit_samples) < 5:
                    first_line = text.splitlines()[0][:120] if text.splitlines() else ""
                    hit_samples.append(first_line)

    hits = len(hit_indices)
    out_rec: dict[str, Any] = {
        "filename": shard_path.name,
        "docs_total": len(spans),
        "hits": hits,
        "hit_samples": hit_samples,
        "tokens_in": int(arr.size),
    }

    if clean_out_path is not None:
        clean_out_path.parent.mkdir(parents=True, exist_ok=True)
        if hits == 0:
            shutil.copyfile(shard_path, clean_out_path)
            out_rec["tokens_out"] = int(arr.size)
            out_rec["docs_out"] = len(spans)
        else:
            hit_set = set(hit_indices)
            kept_slices = [arr[s:e] for i, (s, e) in enumerate(spans) if i not in hit_set]
            cleaned = np.concatenate(kept_slices) if kept_slices else np.empty(0, dtype="<u2")
            cleaned.tofile(clean_out_path)
            out_rec["tokens_out"] = int(cleaned.size)
            out_rec["docs_out"] = len(kept_slices)
        out_rec["out_bytes"] = int(clean_out_path.stat().st_size)
        out_rec["out_sha256"] = _sha256_file(clean_out_path)

    return out_rec


def audit_pretrain_shards(
    *,
    shard_dir: Path,
    tokenizer_dir: Path,
    eval_paths: Sequence[Path],
    proof_out: Path,
    clean_out_dir: Path | None = None,
    max_train_shards: int | None = None,
    progress_every: int = 25,
) -> dict[str, Any]:
    """Audit (and optionally decontaminate into ``clean_out_dir``) pretrain shards and emit a bound proof."""
    from tokenizers import Tokenizer
    from orrery.data_pipeline import load_manifest, manifest_train_shards, require_plain_shard_name, verify_manifest

    t0 = time.perf_counter()
    src_dir = Path(shard_dir)
    src_manifest_path = src_dir / "manifest.json"
    verify_manifest(src_dir, tokenizer_dir=tokenizer_dir)
    manifest = load_manifest(src_manifest_path)
    is_sharded = isinstance((manifest.get("shards") or {}).get("train_shards"), list)
    train_recs = manifest_train_shards(manifest)
    if max_train_shards is not None:
        if max_train_shards < 1 or max_train_shards > len(train_recs):
            raise ValueError(f"max_train_shards={max_train_shards} out of range 1..{len(train_recs)}")
        train_recs = train_recs[:max_train_shards]
    val_rec = (manifest.get("shards") or {}).get("val")
    if not isinstance(val_rec, dict) or not val_rec.get("filename"):
        raise ValueError(f"Manifest missing shards.val: {src_manifest_path}")

    eos_id = int(manifest.get("eos_token_id", 2))
    tok = Tokenizer.from_file(str(Path(tokenizer_dir) / "tokenizer.json"))
    eval_index = p2.load_eval_fingerprints(eval_paths)

    if clean_out_dir is not None:
        clean_root = Path(clean_out_dir)
        if clean_root.exists() and any(clean_root.iterdir()):
            raise ValueError(f"{clean_root} is not empty; --clean-out-dir must be new or empty")
        clean_root.mkdir(parents=True, exist_ok=True)
    else:
        clean_root = None

    total_hits = 0
    total_docs = 0
    total_shards_with_hits = 0
    shard_reports: list[dict[str, Any]] = []

    # 1. Audit val shard first
    val_fname = str(val_rec["filename"])
    require_plain_shard_name(val_fname, src_manifest_path)
    val_rep = audit_one_shard(
        src_dir / val_fname,
        tok,
        eval_index,
        eos_id=eos_id,
        clean_out_path=(clean_root / val_fname) if clean_root is not None else None,
    )
    total_hits += val_rep["hits"]
    total_docs += val_rep["docs_total"]
    if val_rep["hits"] > 0:
        total_shards_with_hits += 1

    # 2. Audit train shards
    for idx, rec in enumerate(train_recs, start=1):
        fname = str(rec["filename"])
        require_plain_shard_name(fname, src_manifest_path)
        rep = audit_one_shard(
            src_dir / fname,
            tok,
            eval_index,
            eos_id=eos_id,
            clean_out_path=(clean_root / fname) if clean_root is not None else None,
        )
        shard_reports.append(rep)
        total_hits += rep["hits"]
        total_docs += rep["docs_total"]
        if rep["hits"] > 0:
            total_shards_with_hits += 1
        if progress_every > 0 and (idx % progress_every == 0 or idx == len(train_recs)):
            elapsed = time.perf_counter() - t0
            print(
                f"[audit_pretrain_decontam] {idx}/{len(train_recs)} shards | docs={total_docs:,} | "
                f"hits={total_hits} (in {total_shards_with_hits} shards) | {elapsed:.1f}s",
                flush=True,
            )

    if clean_root is None and total_hits > 0:
        raise RuntimeError(
            f"Decontamination audit found {total_hits} contaminated doc(s) across {total_shards_with_hits} shard(s); "
            "refusing to write a blocked_hits=0 proof. Re-run with --clean-out-dir to drop contaminated docs cleanly."
        )

    # 3. If clean_out_dir is set, write clean manifest.json + verify_manifest
    proof_files: dict[str, dict[str, Any]] = {}
    if clean_root is not None:
        derived = json.loads(json.dumps(manifest))
        derived["tokenizer_dir"] = Path(tokenizer_dir).name
        for meta_name in ("LICENSE", "NOTICE", "ATTRIBUTION.md"):
            cand = src_dir / meta_name
            if cand.is_file():
                shutil.copyfile(cand, clean_root / meta_name)

        new_val = dict(val_rec)
        new_val["num_tokens"] = int(val_rep["tokens_out"])
        new_val["num_bytes"] = int(val_rep["out_bytes"])
        new_val["sha256"] = str(val_rep["out_sha256"])
        derived["shards"]["val"] = new_val
        proof_files[val_fname] = {
            "sha256": new_val["sha256"],
            "num_tokens": new_val["num_tokens"],
            "blocked_hits": 0,
            "dropped_contaminated_docs": int(val_rep["hits"]),
        }

        new_train_recs: list[dict[str, Any]] = []
        cursor = int(val_rep["docs_out"])
        val_doc_range = [0, cursor]
        for orig_rec, rep in zip(train_recs, shard_reports):
            if rep["tokens_out"] <= 0:
                continue
            nr = dict(orig_rec)
            nr["num_tokens"] = int(rep["tokens_out"])
            nr["num_bytes"] = int(rep["out_bytes"])
            nr["sha256"] = str(rep["out_sha256"])
            if "nonempty_docs" in nr:
                nr["nonempty_docs"] = int(rep["docs_out"])
            if "raw_docs" in nr:
                nr["raw_docs"] = int(rep["docs_out"])
            if is_sharded:
                nr["doc_range"] = [cursor, cursor + int(rep["docs_out"])]
            cursor += int(rep["docs_out"])
            new_train_recs.append(nr)
            proof_files[str(nr["filename"])] = {
                "sha256": nr["sha256"],
                "num_tokens": nr["num_tokens"],
                "blocked_hits": 0,
                "dropped_contaminated_docs": int(rep["hits"]),
            }

        if is_sharded:
            derived["shards"]["train_shards"] = new_train_recs
        else:
            derived["shards"]["train"] = new_train_recs[0]
        kept_train_tokens = sum(int(r["num_tokens"]) for r in new_train_recs)
        derived["token_counts"] = {"train": kept_train_tokens, "val": new_val["num_tokens"]}
        derived["target_train_tokens"] = kept_train_tokens
        derived["doc_counts"] = {"train": cursor - val_doc_range[1], "val": val_doc_range[1]}
        if isinstance(derived.get("doc_ranges"), dict):
            derived["doc_ranges"]["val"] = val_doc_range
            derived["doc_ranges"]["train"] = [val_doc_range[1], cursor]
        derived["complete"] = True
        derived["decontamination_audit"] = {
            "source_manifest_sha256": _sha256_file(src_manifest_path),
            "eval_sources_checked_count": len(eval_index.checked_evals),
            "dropped_contaminated_docs": total_hits,
            "shards_with_dropped_docs": total_shards_with_hits,
            "blocked_hits": 0,
        }
        out_manifest_path = clean_root / "manifest.json"
        out_manifest_path.write_text(json.dumps(derived, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        # Independently verify the newly written clean shard directory passes verify_manifest!
        verify_manifest(clean_root, tokenizer_dir=tokenizer_dir)
        target_manifest_sha = _sha256_file(out_manifest_path)
        target_dir_str = str(clean_root)
    else:
        proof_files[val_fname] = {"sha256": str(val_rec["sha256"]), "num_tokens": int(val_rec["num_tokens"]), "blocked_hits": 0}
        for rec in train_recs:
            proof_files[str(rec["filename"])] = {
                "sha256": str(rec["sha256"]),
                "num_tokens": int(rec["num_tokens"]),
                "blocked_hits": 0,
            }
        target_manifest_sha = _sha256_file(src_manifest_path)
        target_dir_str = str(src_dir)

    proof_obj = {
        "schema": "orrery-zero-decontamination-proof-v2",
        "stage": "pretrain-v4-decontamination-audit",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "blocked_hits": 0,
        "eval_sources_checked_count": len(eval_index.checked_evals),
        "eval_sources_checked": list(eval_index.checked_evals),
        "data_manifest_sha256": target_manifest_sha,
        "source_manifest_sha256": _sha256_file(src_manifest_path),
        "docs_audited": total_docs,
        "dropped_contaminated_docs": total_hits,
        "shards_audited": len(train_recs) + 1,
        "shards_with_dropped_docs": total_shards_with_hits,
        "files": proof_files,
    }
    p_out = Path(proof_out)
    p_out.parent.mkdir(parents=True, exist_ok=True)
    p_out.write_text(json.dumps(proof_obj, indent=2) + "\n", encoding="utf-8")

    return {
        "ok": True,
        "target_shard_dir": target_dir_str,
        "proof_out": str(p_out),
        "data_manifest_sha256": target_manifest_sha,
        "eval_sources_checked_count": len(eval_index.checked_evals),
        "shards_audited": len(train_recs) + 1,
        "docs_audited": total_docs,
        "dropped_contaminated_docs": total_hits,
        "shards_with_dropped_docs": total_shards_with_hits,
        "blocked_hits": 0,
        "wall_seconds": round(time.perf_counter() - t0, 2),
        "sample_dropped_headers": [s for r in [val_rep, *shard_reports] for s in r["hit_samples"]][:15],
    }


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--shard-dir", type=Path, required=True)
    ap.add_argument("--tokenizer-dir", type=Path, required=True)
    ap.add_argument("--eval-path", type=Path, action="append", required=True)
    ap.add_argument("--proof-out", type=Path, required=True)
    ap.add_argument("--clean-out-dir", type=Path, default=None)
    ap.add_argument("--max-train-shards", type=int, default=None)
    ap.add_argument("--progress-every", type=int, default=25)
    args = ap.parse_args(list(argv) if argv is not None else None)
    res = audit_pretrain_shards(
        shard_dir=args.shard_dir,
        tokenizer_dir=args.tokenizer_dir,
        eval_paths=args.eval_path,
        proof_out=args.proof_out,
        clean_out_dir=args.clean_out_dir,
        max_train_shards=args.max_train_shards,
        progress_every=args.progress_every,
    )
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
