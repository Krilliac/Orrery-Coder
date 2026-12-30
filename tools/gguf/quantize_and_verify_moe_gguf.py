#!/usr/bin/env python3
"""CPU-only GGUF matrix runner, fit planner, parity gate, and SHA-256 manifest.

The input to --execute is an existing *unquantized GGUF*, not a checkpoint.
No model is loaded here. The lane-local streaming quantizer is the only export
backend. Parity and runtime usage are supplied as separate, measured receipts.
"""
from __future__ import annotations

import os
import sys

sys.dont_write_bytecode = True
os.environ.update(
    CUDA_VISIBLE_DEVICES="-1", HIP_VISIBLE_DEVICES="", ROCR_VISIBLE_DEVICES="",
    OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
    BLIS_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1",
)


def _audit(event: str, _args: tuple[object, ...]) -> None:
    if event == "mmap.__new__":
        raise RuntimeError("mmap is prohibited")


if __name__ == "__main__":
    sys.addaudithook(_audit)

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import re
import stat
import struct
import subprocess
from typing import Any

GIB = 1 << 30
MIB = 1 << 20
TIERS = ("BF16", "Q8_0", "Q6_K", "Q5_K_M", "Q4_K_M")
# Expert-only planning estimates from ORRERY_MOE_32X1B_ROADMAP.md, table at lines 24-30.
EXPERT_GIB = {"BF16": 1.29, "Q8_0": 0.68, "Q6_K": 0.53,
              "Q5_K_M": 0.45, "Q4_K_M": 0.37}
# The roadmap budgets approximately 12/26 GiB for experts after GPU reserves.
# Applied conservatively to the entire measured GGUF when checking file fit.
WEIGHT_BUDGET_GIB = {"single": 12.0, "dual": 26.0}
GPU_BUDGET_GIB = {"single": (16.0,), "dual": (16.0, 16.0)}
# Host budgets/reserves are explicit local planning policy, not roadmap claims.
RAM_BUDGET_GIB = {"single": 16.0, "dual": 32.0}
RAM_RESERVE_GIB = {"single": 2.0, "dual": 4.0}
DEFAULT_MAX_KL = 0.02            # nats per evaluated token, reference || candidate
DEFAULT_MIN_TOP1 = 0.98         # fraction of evaluated tokens
DEFAULT_MAX_PPL_INCREASE = 0.02  # relative to reference PPL
DEFAULT_MIN_TOKENS = 128
MAX_JSONL_LINE = 16 * MIB
SHA256_RE = re.compile(r"[0-9a-f]{64}\Z")
GGUF_FILE_TYPE = {"BF16": 32, "Q8_0": 7, "Q6_K": 18, "Q5_K_M": 17, "Q4_K_M": 15}
GGUF_SCALAR_WIDTH = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4,
                     6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
MAX_GGUF_METADATA = 64 * MIB


def _finite_number(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (float, int)):
        raise ValueError(f"{label} must be a finite number")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{label} must be finite")
    return number


def regular_file(path: Path) -> os.stat_result:
    info = path.lstat()
    if not stat.S_ISREG(info.st_mode):
        raise ValueError(f"not a regular file: {path}")
    return info


def inspect_gguf_metadata(path: Path, expected_experts: int, expected_tier: str) -> dict[str, Any]:
    """Read bounded GGUF metadata without mmap or tensor payload access."""
    info = regular_file(path)
    limit = min(info.st_size, MAX_GGUF_METADATA)
    needed = {"general.architecture": 8, "general.file_type": 4,
              "glm4moe.expert_count": 4, "glm4moe.expert_used_count": 4,
              "general.quantization_version": 4, "general.alignment": 4,
              "split.count": 2}
    with path.open("rb", buffering=256 * 1024) as source:
        def read_exact(n: int) -> bytes:
            if n < 0 or n > MIB or source.tell() + n > limit:
                raise ValueError(f"invalid or oversized GGUF metadata: {path}")
            data = source.read(n)
            if len(data) != n:
                raise ValueError(f"truncated GGUF metadata: {path}")
            return data

        def u32() -> int:
            return struct.unpack("<I", read_exact(4))[0]

        def u64() -> int:
            return struct.unpack("<Q", read_exact(8))[0]

        def skip(n: int) -> None:
            if n < 0 or source.tell() + n > limit:
                raise ValueError(f"invalid GGUF metadata length: {path}")
            source.seek(n, os.SEEK_CUR)

        def string(max_length: int | None = None) -> str | None:
            length = u64()
            if max_length is not None:
                if length > max_length:
                    raise ValueError(f"oversized GGUF string: {path}")
                return read_exact(length).decode("utf-8")
            skip(length)
            return None

        magic, version, tensors, kv_count = struct.unpack("<4sIQQ", read_exact(24))
        if magic != b"GGUF" or version != 3 or not 1 <= tensors <= 16384 or not 1 <= kv_count <= 16384:
            raise ValueError(f"expected unsplit GGUF v3 metadata: {path}")
        values: dict[str, Any] = {}
        seen: set[str] = set()
        for _ in range(kv_count):
            key = string(1024)
            if not key or "\0" in key or key in seen:
                raise ValueError(f"invalid or duplicate GGUF key: {path}")
            seen.add(key)
            tag = u32()
            if key in needed and tag != needed[key]:
                raise ValueError(f"wrong GGUF metadata type for {key}: {path}")
            if tag in GGUF_SCALAR_WIDTH:
                raw = read_exact(GGUF_SCALAR_WIDTH[tag])
                if key in needed:
                    values[key] = int.from_bytes(raw, "little")
            elif tag == 8:
                values[key] = string(64) if key in needed else string()
            elif tag == 9:
                item_tag, count = u32(), u64()
                if item_tag == 8:
                    if count > MAX_GGUF_METADATA // 8:
                        raise ValueError(f"oversized GGUF string array: {path}")
                    for _ in range(count):
                        string()
                elif item_tag in GGUF_SCALAR_WIDTH:
                    skip(count * GGUF_SCALAR_WIDTH[item_tag])
                else:
                    raise ValueError(f"unsupported GGUF array type: {path}")
            else:
                raise ValueError(f"unsupported GGUF metadata type: {path}")
        if (values.get("general.architecture") != "glm4moe"
                or values.get("general.file_type") != GGUF_FILE_TYPE[expected_tier]
                or values.get("glm4moe.expert_count") != expected_experts
                or values.get("glm4moe.expert_used_count") != 2
                or values.get("general.alignment", 32) != 32
                or values.get("split.count", 1) != 1
                or (expected_tier != "BF16" and values.get("general.quantization_version") != 2)):
            raise ValueError(f"GGUF artifact identity does not match selected model/tier: {path}")
        return {"architecture": values["general.architecture"], "file_type": values["general.file_type"],
                "expert_count": values["glm4moe.expert_count"], "expert_used_count": 2,
                "quantization_version": values.get("general.quantization_version"),
                "tensors": tensors, "metadata_bytes": source.tell()}


def artifact_name(experts: int, tier: str) -> str:
    return f"Orrery-MoE-{experts}x1B-{tier}.gguf"


def sha256_stream(path: Path, chunk_bytes: int = MIB) -> tuple[int, str]:
    """Hash with bounded ordinary reads; never mmap or load the whole artifact."""
    if not 0 < chunk_bytes <= 16 * MIB:
        raise ValueError("chunk_bytes must be within (0, 16 MiB]")
    before = regular_file(path)
    digest = hashlib.sha256()
    total = 0
    with path.open("rb", buffering=chunk_bytes) as source:
        while block := source.read(chunk_bytes):
            digest.update(block)
            total += len(block)
        after = os.fstat(source.fileno())
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns) or total != before.st_size:
        raise ValueError(f"file changed while hashing: {path}")
    return total, digest.hexdigest()


def _shifted_log_partition(shifted: list[float]) -> float:
    """Log normalizer after subtracting the maximum, avoiding huge offsets."""
    return math.log(math.fsum(math.exp(v) for v in shifted))


def _read_jsonl_bounded(path: Path):
    regular_file(path)
    with path.open("r", encoding="utf-8", newline="") as source:
        line_number = 0
        while True:
            line = source.readline(MAX_JSONL_LINE + 1)
            if not line:
                break
            line_number += 1
            if len(line) > MAX_JSONL_LINE:
                raise ValueError(f"{path}:{line_number}: JSONL line exceeds 16 MiB")
            if not line.strip():
                continue
            try:
                yield line_number, json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_number}: invalid JSON: {exc.msg}") from exc


def parity_from_jsonl(path: Path, *, expected_artifact_sha256: str | None = None,
                      max_kl: float = DEFAULT_MAX_KL,
                      min_top1: float = DEFAULT_MIN_TOP1,
                      max_ppl_increase: float = DEFAULT_MAX_PPL_INCREASE,
                      min_tokens: int = DEFAULT_MIN_TOKENS) -> dict[str, Any]:
    """Compare paired, full-vocabulary next-token logits in token-aligned JSONL.

    The optional first record binds the candidate artifact and provenance:
    {"schema":"orrery-paired-logits-v1", "artifact_sha256":"...",
     "tokenizer_sha256":"...", "reference_id":"..."}.
    It is required when expected_artifact_sha256 is supplied. Data records are
    {"reference_logits": [..], "candidate_logits": [..], "target_id": int}.
    Both arrays must share token order and tokenizer/vocabulary.
    KL is mean D_KL(P_ref || P_candidate); top-1 ties choose the first index.
    PPL is exp(mean target negative log likelihood). All metrics are corpus-level.
    """
    if max_kl < 0 or not 0 <= min_top1 <= 1 or max_ppl_increase < 0 or min_tokens < 1:
        raise ValueError("invalid parity thresholds")
    count = top1 = 0
    kl_total = ref_nll_total = cand_nll_total = 0.0
    vocabulary = None
    provenance = None
    for number, record in _read_jsonl_bounded(path):
        if not isinstance(record, dict):
            raise ValueError(f"{path}:{number}: record must be an object")
        if "schema" in record:
            if provenance is not None or count or record["schema"] != "orrery-paired-logits-v1":
                raise ValueError(f"{path}:{number}: invalid or misplaced parity header")
            digest, tokenizer, reference = (record.get("artifact_sha256"),
                                            record.get("tokenizer_sha256"), record.get("reference_id"))
            if not isinstance(digest, str) or not SHA256_RE.fullmatch(digest):
                raise ValueError(f"{path}:{number}: invalid artifact_sha256")
            if not isinstance(tokenizer, str) or not SHA256_RE.fullmatch(tokenizer):
                raise ValueError(f"{path}:{number}: invalid tokenizer_sha256")
            if not isinstance(reference, str) or not reference.strip():
                raise ValueError(f"{path}:{number}: missing reference_id")
            if expected_artifact_sha256 is not None and digest != expected_artifact_sha256:
                raise ValueError(f"{path}:{number}: parity receipt names a different artifact")
            provenance = {"artifact_sha256": digest, "tokenizer_sha256": tokenizer,
                          "reference_id": reference}
            continue
        ref, cand, target = (record.get("reference_logits"),
                             record.get("candidate_logits"), record.get("target_id"))
        if not isinstance(ref, list) or not isinstance(cand, list) or len(ref) < 2 or len(ref) != len(cand):
            raise ValueError(f"{path}:{number}: paired logits need the same vocabulary (at least 2)")
        if vocabulary is None:
            vocabulary = len(ref)
        if len(ref) != vocabulary:
            raise ValueError(f"{path}:{number}: vocabulary changed within corpus")
        if isinstance(target, bool) or not isinstance(target, int) or not 0 <= target < len(ref):
            raise ValueError(f"{path}:{number}: invalid target_id")
        r = [_finite_number(v, f"reference_logits[{i}]") for i, v in enumerate(ref)]
        c = [_finite_number(v, f"candidate_logits[{i}]") for i, v in enumerate(cand)]
        rpeak, cpeak = max(r), max(c)
        rs, cs = [v - rpeak for v in r], [v - cpeak for v in c]
        zr, zc = _shifted_log_partition(rs), _shifted_log_partition(cs)
        terms = []
        for i, shifted in enumerate(rs):
            probability = math.exp(shifted - zr)
            if probability == 0.0:
                continue
            log_ratio = (shifted - zr) - (cs[i] - zc)
            term = probability * log_ratio
            if not math.isfinite(term):
                raise ValueError(f"{path}:{number}: nonfinite KL term")
            terms.append(term)
        try:
            kl = math.fsum(terms)
        except OverflowError as exc:
            raise ValueError(f"{path}:{number}: KL overflow") from exc
        ref_nll, cand_nll = zr - rs[target], zc - cs[target]
        if not all(math.isfinite(v) for v in (kl, ref_nll, cand_nll)):
            raise ValueError(f"{path}:{number}: nonfinite parity metric")
        if kl < -1e-9:
            raise ValueError(f"{path}:{number}: negative KL from numerical instability")
        kl_total += max(0.0, kl)
        ref_nll_total += ref_nll
        cand_nll_total += cand_nll
        top1 += r.index(max(r)) == c.index(max(c))
        count += 1
    if not count:
        raise ValueError(f"{path}: no parity records")
    if expected_artifact_sha256 is not None and provenance is None:
        raise ValueError(f"{path}: parity header with artifact digest required")
    mean_ref_nll, mean_cand_nll = ref_nll_total / count, cand_nll_total / count
    if not all(math.isfinite(v) for v in (kl_total, mean_ref_nll, mean_cand_nll)):
        raise ValueError("nonfinite corpus parity metric")
    if max(mean_ref_nll, mean_cand_nll) > 700:
        raise ValueError("PPL exceeds safe exponential range")
    reference_ppl = math.exp(mean_ref_nll)
    candidate_ppl = math.exp(mean_cand_nll)
    result = {
        "tokens": count, "vocabulary": vocabulary, "mean_kl_nats": kl_total / count,
        "top1_agreement": top1 / count, "reference_ppl": reference_ppl,
        "candidate_ppl": candidate_ppl,
        "relative_ppl_increase": candidate_ppl / reference_ppl - 1.0,
        "provenance": provenance,
        "thresholds": {"max_kl_nats": max_kl, "min_top1_agreement": min_top1,
                       "max_relative_ppl_increase": max_ppl_increase, "min_tokens": min_tokens},
    }
    result["status"] = ("PASS" if count >= min_tokens and result["mean_kl_nats"] <= max_kl
                        and result["top1_agreement"] >= min_top1
                        and result["relative_ppl_increase"] <= max_ppl_increase else "FAIL")
    return result


def fit_row(experts: int, tier: str, artifact_bytes: int | None,
            *, ram_single_gib: float = 16.0, ram_dual_gib: float = 32.0) -> dict[str, Any]:
    """Roadmap expert planning and conservative whole-file size/host-RAM checks."""
    if experts not in (8, 16) or tier not in TIERS:
        raise ValueError("unsupported model/tier")
    estimate = experts * EXPERT_GIB[tier]
    row: dict[str, Any] = {
        "experts": experts, "tier": tier, "roadmap_expert_gib": round(estimate, 3),
        "roadmap_expert_fit_single": estimate <= WEIGHT_BUDGET_GIB["single"],
        "roadmap_expert_fit_dual": estimate <= WEIGHT_BUDGET_GIB["dual"],
        "artifact_bytes": artifact_bytes,
    }
    for mode, ram_budget in (("single", ram_single_gib), ("dual", ram_dual_gib)):
        if artifact_bytes is None:
            row[f"{mode}_file_fit"] = "PENDING"
            row[f"{mode}_ram_fit"] = "PENDING"
        else:
            gib = artifact_bytes / GIB
            row[f"{mode}_file_fit"] = "PASS" if gib <= WEIGHT_BUDGET_GIB[mode] else "FAIL"
            row[f"{mode}_ram_fit"] = "PASS" if gib + RAM_RESERVE_GIB[mode] <= ram_budget else "FAIL"
    return row


def runtime_fit(path: Path, mode: str, ram_budget_gib: float,
                expected_artifact_sha256: str | None = None) -> dict[str, Any]:
    """Check a separately measured peak-usage receipt. No GPU is queried here."""
    regular_file(path)
    if path.stat().st_size > MIB:
        raise ValueError(f"oversized runtime receipt: {path}")
    receipt = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(receipt, dict):
        raise ValueError("runtime receipt must be a JSON object")
    if expected_artifact_sha256 is not None and receipt.get("artifact_sha256") != expected_artifact_sha256:
        raise ValueError(f"runtime receipt names a different artifact: {path}")
    gpu = receipt.get("gpu_vram_gib")
    budget = GPU_BUDGET_GIB[mode]
    if not isinstance(gpu, list) or len(gpu) != len(budget):
        raise ValueError(f"{mode} runtime receipt needs {len(budget)} GPU peaks")
    vram = [_finite_number(v, "gpu_vram_gib") for v in gpu]
    ram = _finite_number(receipt.get("host_ram_gib"), "host_ram_gib")
    if min(*vram, ram) < 0:
        raise ValueError("runtime usage must be nonnegative")
    return {"status": "PASS" if all(v <= b for v, b in zip(vram, budget))
            and ram <= ram_budget_gib else "FAIL", "gpu_vram_gib": vram,
            "host_ram_gib": ram, "gpu_budgets_gib": list(budget), "ram_budget_gib": ram_budget_gib}


def run_quantizer(source: Path, output: Path, tier: str, expected_experts: int) -> dict[str, Any]:
    """Invoke only the lane-local Python streaming backend with CPU isolation."""
    backend = Path(__file__).resolve().with_name("streaming_moe_gguf_quantizer.py")
    regular_file(backend)
    regular_file(source)
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"refusing to overwrite {output}")
    command = [sys.executable, "-I", "-B", "-S", str(backend),
               "--expected-experts", str(expected_experts), str(source), str(output), tier]
    env = os.environ.copy()
    env.update(CUDA_VISIBLE_DEVICES="-1", HIP_VISIBLE_DEVICES="", ROCR_VISIBLE_DEVICES="")
    flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
    completed = subprocess.run(command, env=env, capture_output=True, text=True,
                               creationflags=flags, timeout=24 * 60 * 60, check=False)
    if completed.returncode:
        raise RuntimeError(f"quantizer failed ({completed.returncode}): {completed.stderr[-3000:]}")
    try:
        receipt = json.loads(completed.stdout)
    except json.JSONDecodeError as exc:
        raise RuntimeError("quantizer did not return a JSON receipt") from exc
    if receipt.get("mmap_attempts") != 0 or receipt.get("gpu_vram_mib") != 0:
        raise RuntimeError("quantizer safety receipt did not show zero mmap and GPU use")
    if receipt.get("expert_count") != expected_experts:
        raise RuntimeError("quantizer source expert count differs from selected matrix row")
    if regular_file(output).st_size != receipt.get("file_bytes"):
        raise RuntimeError("quantizer output length differs from receipt")
    return receipt


def build_matrix(args: argparse.Namespace) -> dict[str, Any]:
    out_dir: Path = args.output_dir
    variants: list[dict[str, Any]] = []
    if args.execute:
        if any(getattr(args, f"source_{n}") is None for n in args.models):
            raise ValueError("--execute requires --source-8/--source-16 for selected models")
        # Preflight all targets before any export to avoid an avoidable partial matrix.
        for n in args.models:
            for tier in args.tiers:
                p = out_dir / artifact_name(n, tier)
                if p.exists() or p.is_symlink():
                    raise FileExistsError(f"refusing to overwrite {p}")
        out_dir.mkdir(parents=True, exist_ok=True)
    for n in args.models:
        source = getattr(args, f"source_{n}")
        for tier in args.tiers:
            path = out_dir / artifact_name(n, tier)
            receipt = run_quantizer(source, path, tier, n) if args.execute else None
            size = regular_file(path).st_size if path.exists() else None
            identity = inspect_gguf_metadata(path, n, tier) if size is not None else None
            row = fit_row(n, tier, size, ram_single_gib=args.single_ram_gib,
                          ram_dual_gib=args.dual_ram_gib)
            row["filename"] = path.name
            row["gguf_metadata"] = identity
            row["quantizer_receipt"] = receipt
            parity_path = args.parity_dir / (path.stem + ".parity.jsonl") if args.parity_dir else None
            usage_paths = {mode: args.runtime_dir / (path.stem + f".{mode}.usage.json")
                           for mode in ("single", "dual")} if args.runtime_dir else {}
            hash_needed = size is not None and (
                parity_path is not None and parity_path.exists() or
                any(p.exists() for p in usage_paths.values()))
            row["sha256"] = sha256_stream(path)[1] if hash_needed else None
            row["parity"] = (parity_from_jsonl(parity_path, expected_artifact_sha256=row["sha256"],
                max_kl=args.max_kl,
                min_top1=args.min_top1, max_ppl_increase=args.max_ppl_increase,
                min_tokens=args.min_tokens) if parity_path and parity_path.exists() else {"status": "PENDING"})
            for mode, ram_budget in (("single", args.single_ram_gib), ("dual", args.dual_ram_gib)):
                usage = usage_paths.get(mode)
                row[f"{mode}_runtime"] = (runtime_fit(usage, mode, ram_budget, row["sha256"])
                    if usage and usage.exists() else {"status": "PENDING"})
            for mode in ("single", "dual"):
                if (row["parity"]["status"] == "FAIL" or row[f"{mode}_file_fit"] == "FAIL"
                        or row[f"{mode}_ram_fit"] == "FAIL" or row[f"{mode}_runtime"]["status"] == "FAIL"):
                    row[f"{mode}_gate"] = "FAIL"
                elif (size is None or row["parity"]["status"] != "PASS"
                      or row[f"{mode}_runtime"]["status"] != "PASS"):
                    row[f"{mode}_gate"] = "PENDING"
                else:
                    row[f"{mode}_gate"] = "PASS"
            gates = (row["single_gate"], row["dual_gate"])
            row["release_gate"] = ("PASS" if "PASS" in gates else
                                   "FAIL" if all(v == "FAIL" for v in gates) else "PENDING")
            variants.append(row)
    return {"schema": "orrery-moe-gguf-matrix-v1", "matrix": variants,
            "budgets_gib": {"weight": WEIGHT_BUDGET_GIB, "gpu": GPU_BUDGET_GIB,
                            "host_ram": {"single": args.single_ram_gib, "dual": args.dual_ram_gib},
                            "host_reserve": RAM_RESERVE_GIB}}


def write_manifest(report: dict[str, Any], output_dir: Path, path: Path) -> dict[str, Any]:
    rows = [row for row in report["matrix"] if row["artifact_bytes"] is not None]
    if not rows:
        raise ValueError("no GGUF artifacts exist to hash")
    files = []
    for row in rows:
        source = output_dir / row["filename"]
        size, digest = sha256_stream(source)
        if size != row["artifact_bytes"]:
            raise ValueError(f"artifact size changed after fit check: {source}")
        if row["sha256"] is not None and digest != row["sha256"]:
            raise ValueError(f"artifact digest changed after receipt check: {source}")
        files.append({"path": source.name, "size_bytes": size, "sha256": digest,
                      "release_gate": row["release_gate"]})
    manifest = {"schema": "orrery-moe-gguf-sha256-v1",
                "generated_at_utc": datetime.now(timezone.utc).isoformat(),
                "upload_ready": len(files) == len(report["matrix"]) and all(
                    file["release_gate"] == "PASS" for file in files),
                "files": files}
    if path.exists() or path.is_symlink():
        raise FileExistsError(f"refusing to overwrite manifest {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="\n") as destination:
        json.dump(manifest, destination, indent=2, sort_keys=True)
        destination.write("\n")
    return manifest


def _print_table(report: dict[str, Any]) -> None:
    print("model tier    expertGiB roadmap-1/2 file-1/2 RAM-1/2 parity runtime-1/2 release")
    for row in report["matrix"]:
        yesno = lambda v: "Y" if v else "N"
        print(f"{row['experts']:>2}x1B {row['tier']:<7} {row['roadmap_expert_gib']:>8.2f} "
              f"{yesno(row['roadmap_expert_fit_single'])}/{yesno(row['roadmap_expert_fit_dual'])} "
              f"{row['single_file_fit']}/{row['dual_file_fit']} "
              f"{row['single_ram_fit']}/{row['dual_ram_fit']} {row['parity']['status']} "
              f"{row['single_runtime']['status']}/{row['dual_runtime']['status']} {row['release_gate']}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--models", nargs="+", type=int, choices=(8, 16), default=[8, 16])
    parser.add_argument("--tiers", nargs="+", choices=TIERS, default=list(TIERS))
    parser.add_argument("--source-8", type=Path, help="existing 8-expert F32/BF16 GGUF")
    parser.add_argument("--source-16", type=Path, help="existing 16-expert F32/BF16 GGUF")
    parser.add_argument("--output-dir", type=Path, default=Path("gguf_exports"))
    parser.add_argument("--execute", action="store_true", help="run lane-local CPU streaming quantizer")
    parser.add_argument("--parity-dir", type=Path, help="paired-logits JSONL files named <artifact>.parity.jsonl")
    parser.add_argument("--runtime-dir", type=Path, help="measured <artifact>.<single|dual>.usage.json receipts")
    parser.add_argument("--single-ram-gib", type=float, default=16.0)
    parser.add_argument("--dual-ram-gib", type=float, default=32.0)
    parser.add_argument("--max-kl", type=float, default=DEFAULT_MAX_KL)
    parser.add_argument("--min-top1", type=float, default=DEFAULT_MIN_TOP1)
    parser.add_argument("--max-ppl-increase", type=float, default=DEFAULT_MAX_PPL_INCREASE)
    parser.add_argument("--min-tokens", type=int, default=DEFAULT_MIN_TOKENS)
    parser.add_argument("--report", type=Path, help="write machine-readable matrix JSON")
    parser.add_argument("--manifest", type=Path, help="stream SHA-256 of existing GGUFs to JSON")
    parser.add_argument("--require-pass", action="store_true", help="nonzero exit unless every release gate passes")
    args = parser.parse_args(argv)
    if (not math.isfinite(args.single_ram_gib) or not math.isfinite(args.dual_ram_gib)
            or args.single_ram_gib <= 0 or args.dual_ram_gib <= 0):
        parser.error("host RAM budgets must be positive and finite")
    if len(set(args.models)) != len(args.models) or len(set(args.tiers)) != len(args.tiers):
        parser.error("duplicate model or tier selection")
    if (not math.isfinite(args.max_kl) or not math.isfinite(args.min_top1)
            or not math.isfinite(args.max_ppl_increase)):
        parser.error("parity thresholds must be finite")
    try:
        report = build_matrix(args)
        _print_table(report)
        if args.report:
            if args.report.exists() or args.report.is_symlink():
                raise FileExistsError(f"refusing to overwrite report {args.report}")
            args.report.parent.mkdir(parents=True, exist_ok=True)
            args.report.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        if args.manifest:
            manifest = write_manifest(report, args.output_dir, args.manifest)
            print(f"manifest: {args.manifest} ({len(manifest['files'])} files, upload_ready={manifest['upload_ready']})")
        if args.require_pass and any(row["release_gate"] != "PASS" for row in report["matrix"]):
            return 2
        return 0
    except (ValueError, OSError, RuntimeError, subprocess.SubprocessError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
