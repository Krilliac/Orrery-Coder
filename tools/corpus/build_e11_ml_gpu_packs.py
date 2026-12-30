"""Offline streaming E11 candidate-text packer and shared E11/E12 admission core.

Inputs are self-attested UTF-8 JSONL or JSONL.gz, never executables or weights.
The writer owns its files; callers retain their inputs and classifier. Functions
have no thread affinity, but concurrent writers must use distinct output paths.
Only one bounded JSON row is held at once. No tokenizer, trainer, GPU, network,
subprocess, model-weight reader, or memory mapping API is used.
"""
from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import argparse
from collections import Counter
from contextlib import ExitStack
import gzip
import hashlib
import json
import math
from pathlib import Path, PurePosixPath
import re
import stat
import sys
from typing import Any, Callable, Iterator, Sequence
from uuid import uuid4
import zlib


LANE_ROOT = Path(__file__).resolve().parent
MAX_ROW_BYTES = 2 * 1024 * 1024
MAX_FAMILIES = 64
PERMISSIVE_LICENSES = frozenset({
    "MIT", "Apache-2.0", "BSD-2-Clause", "BSD-3-Clause", "ISC", "CC0-1.0",
})
FORBIDDEN_SUFFIXES = frozenset({
    ".pt", ".pth", ".safetensors", ".gguf", ".bin", ".onnx", ".ckpt",
    ".pkl", ".pickle", ".npy", ".npz", ".dll", ".so", ".exe",
})
EXCLUDED_COMPONENTS = frozenset({
    ".git", "vendor", "vendored", "third_party", "thirdparty", "third-party",
    "external", "extern", "generated", "build", "dist", "node_modules",
    "weights", "models", "checkpoints", "datasets", "__pycache__",
})
REQUIRED_FIELDS = (
    "text", "source_id", "source_path", "source_revision", "license",
    "attribution", "file_license_evidence",
)
SHA1_RE = re.compile(r"[0-9a-fA-F]{40}\Z")
SHA256_RE = re.compile(r"[0-9a-fA-F]{64}\Z")
NAME_RE = re.compile(r"[a-z][a-z0-9_]{0,95}\Z")
SPDX_RE = re.compile(r"SPDX-License-Identifier:\s*([^\r\n]+)", re.I)
COPYLEFT_RE = re.compile(
    r"\b(?:A?GPL|LGPL|SSPL|GFDL)(?:[- ]?[vV]?[0-9][A-Za-z0-9.+-]*)?\b"
    r"|\b(?:GNU\s+(?:Affero\s+|Lesser\s+)?General\s+Public\s+License)\b"
    r"|\bMPL[- ]?2\.0\b|\bEPL[- ]?[12]\.0\b"
    r"|\bCC[- ]BY[- ](?:NC|ND|SA)\b|\bCC[- ]BY[- ]NC[- ](?:SA|ND)\b"
    r"|\b(?:noncommercial|non-commercial|share-alike|no-derivatives)\b"
    r"|\b(?:no[- ]training|do\s+not\s+train|not\s+for\s+(?:AI|ML|machine\s+learning)\s+training)\b"
    r"|\b(?:may|must|shall)\s+not\s+be\s+used\s+for\s+training\b"
    r"|\b(?:may|must|shall)\s+not\s+be\s+used\s+to\s+train\b"
    r"|\b(?:AI|ML|machine\s+learning)\s+training\s+(?:is\s+)?prohibited\b",
    re.I,
)
SECRET_PATTERNS = (
    re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH |DSA |ENCRYPTED )?PRIVATE KEY-----", re.I),
    re.compile(r"\b(?:hf_[A-Za-z0-9]{20,}|gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|AKIA[A-Z0-9]{16}|sk-[A-Za-z0-9_-]{20,})\b"),
    re.compile(r"\b(?:[A-Za-z0-9_]{1,96}[_-])?(?:password|passwd|api[_-]?key|access[_-]?token|auth[_-]?token|client[_-]?secret|secret[_-]?key|secret[_-]?access[_-]?key|session[_-]?token|authorization)[\"']?\s*[=:]\s*[\"']?[^\s\"',;}{]{8,}", re.I),
    re.compile(r"https?://[^/\s:@]+:[^/\s@]+@", re.I),
    re.compile(r"[?&;](?:token|access[_-]?token|auth[_-]?token|api[_-]?key|key|secret|password|client[_-]?secret|signature|x-amz-signature|x-amz-credential)=[^\s&#;]+", re.I),
)
PRIVATE_PATTERNS = (
    re.compile(r"(?<![A-Za-z0-9])[A-Za-z]:[\\/]|\\\\[^\\\s]+\\|/(?:home|Users|root)/|file://", re.I),
    re.compile(r"\b(?:10(?:\.\d{1,3}){3}|192\.168(?:\.\d{1,3}){2}|172\.(?:1[6-9]|2\d|3[01])(?:\.\d{1,3}){2})\b"),
)
DOMAIN_TOKEN_RE = re.compile(r"[A-Za-z0-9.-]+")
EMAIL_LOCAL_CHARS = frozenset("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789.!#$%&'*+/=?^_`{|}~-")
SENSITIVE_KEYS = frozenset({
    "apikey", "accesstoken", "authtoken", "clientsecret", "secretkey",
    "secretaccesskey", "awssecretaccesskey", "awssessiontoken", "sessiontoken",
    "password", "passwd", "credential", "credentials", "token", "authorization",
    "bearertoken", "privatekey", "awsaccesskeyid", "accesskeyid",
})
SENSITIVE_KEY_SUFFIXES = tuple(sorted({
    "apikey", "accesstoken", "authtoken", "clientsecret", "secretkey",
    "secretaccesskey", "sessiontoken", "password", "passwd", "privatekey",
}))
Classifier = Callable[[str, str, str], tuple[str, tuple[str, ...]] | None]


def _strings(value: Any) -> Iterator[str]:
    """Yield decoded strings, including metadata keys, without copying a row."""
    pending = [value]
    while pending:
        item = pending.pop()
        if isinstance(item, str):
            yield item
        elif isinstance(item, dict):
            pending.extend(item.keys())
            pending.extend(item.values())
        elif isinstance(item, list):
            pending.extend(item)


def _sensitive_metadata(value: Any) -> bool:
    """Inspect key/value associations in linear total row size; retain no values."""
    pending = [value]
    while pending:
        item = pending.pop()
        if isinstance(item, dict):
            for key, child in item.items():
                if isinstance(key, str):
                    normalized = "".join(char for char in key.casefold() if char.isascii() and char.isalnum())
                    if (normalized in SENSITIVE_KEYS or normalized.endswith(SENSITIVE_KEY_SUFFIXES)) and child not in (None, "", False):
                        return True
                pending.append(child)
        elif isinstance(item, list):
            pending.extend(item)
    return False


def _private_identifier(value: str) -> bool:
    """Scan disjoint maximal tokens instead of retrying overlapping suffixes.

    Each token and its copies are visited a constant number of times, including
    very long dotted text with no email address or private-domain suffix.
    """
    if any(pattern.search(value) for pattern in PRIVATE_PATTERNS):
        return True
    if "@" in value:
        start = 0
        while True:
            at = value.find("@", start)
            if at < 0:
                break
            start = at + 1
            if at == 0 or value[at - 1] not in EMAIL_LOCAL_CHARS:
                continue
            match = DOMAIN_TOKEN_RE.match(value, at + 1)
            if match is None:
                continue
            domain = match.group(0).rstrip(".")
            host, dot, tld = domain.rpartition(".")
            if dot and host and len(tld) >= 2 and tld.isalpha():
                return True
    for match in DOMAIN_TOKEN_RE.finditer(value):
        token = match.group(0).rstrip(".").casefold()
        if token.endswith((".internal", ".local", ".lan")):
            return True
    return False


def _duplicate_safe_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON key")
        result[key] = value
    return result


def _reject_constant(value: str) -> None:
    raise ValueError("non-finite JSON number")


def _finite_float(value: str) -> float:
    result = float(value)
    if not math.isfinite(result):
        raise ValueError("non-finite JSON number")
    return result


def rejection_reason(row: Any) -> str | None:
    """Validate caller-owned row without mutation; return only a fixed reason."""
    if not isinstance(row, dict):
        return "not_object"
    if any(field not in row for field in REQUIRED_FIELDS):
        return "missing_fields"
    if any(not isinstance(row[field], str) or not row[field].strip()
           for field in REQUIRED_FIELDS if field != "file_license_evidence"):
        return "invalid_fields"
    if not SHA1_RE.fullmatch(row["source_revision"]):
        return "invalid_revision"
    license_id = row["license"]
    if license_id not in PERMISSIVE_LICENSES:
        return "license_not_permissive"
    evidence = row["file_license_evidence"]
    if (not isinstance(evidence, dict)
            or set(evidence) != {"license", "license_sha256", "reviewed"}
            or evidence.get("license") != license_id
            or evidence.get("reviewed") is not True
            or not isinstance(evidence.get("license_sha256"), str)
            or not SHA256_RE.fullmatch(evidence["license_sha256"])):
        return "invalid_license_evidence"
    if any(row.get(key) not in (None, False) for key in ("synthetic", "is_synthetic", "generated", "is_generated")):
        return "synthetic_or_generated"
    path = row["source_path"]
    parts = path.split("/")
    if ("\\" in path or ":" in path or path.startswith("/")
            or any(part in ("", ".", "..") for part in parts)):
        return "unsafe_source_path"
    if any(part.casefold() in EXCLUDED_COMPONENTS for part in parts):
        return "excluded_source_path"
    if any(suffix.casefold() in FORBIDDEN_SUFFIXES for suffix in PurePosixPath(path).suffixes):
        return "forbidden_source_type"
    if _sensitive_metadata(row):
        return "secret"
    for value in _strings(row):
        if any(ord(char) < 32 and char not in "\t\r\n" for char in value):
            return "binary_or_control_text"
        if any(0xD800 <= ord(char) <= 0xDFFF for char in value):
            return "invalid_unicode"
        if any(pattern.search(value) for pattern in SECRET_PATTERNS):
            return "secret"
        if _private_identifier(value):
            return "private_data"
        if COPYLEFT_RE.search(value):
            return "restricted_terms"
        for match in SPDX_RE.finditer(value):
            embedded = match.group(1).strip().removesuffix("*/").strip()
            if embedded != license_id:
                return "conflicting_license"
    return None


def classify_e11(source_path: str, text: str, source_id: str) -> tuple[str, tuple[str, ...]] | None:
    """Tag text without execution; pure, thread-safe candidate routing only.

    Known upstream IDs route all admitted files, including general project docs.
    Source identity and topical relevance still require external verification.
    """
    path = source_path.casefold()
    body = text.casefold()
    source = source_id.casefold()
    suffix = PurePosixPath(path).suffix
    tags: list[str] = []
    if suffix == ".py":
        tags.append("Python")
    elif suffix in {".c", ".cc", ".cpp", ".h", ".hpp", ".cu", ".cuh", ".hip"}:
        tags.append("C++" if suffix != ".c" else "C")
    if "triton" in source or re.search(r"\b(?:import\s+triton|from\s+triton|triton\.jit|tl\.load|tl\.store)\b", body):
        tags.append("Triton")
    if suffix == ".hip" or "rocm" in source or "hip/hip_runtime" in body or "hiplaunchkernel" in body:
        tags.append("ROCm")
    if suffix in {".cu", ".cuh"} or "cuda_runtime" in body or "__global__" in body or "torch.cuda" in body:
        tags.append("CUDA")
    if "pytorch" in source or re.search(r"\b(?:import\s+torch|from\s+torch|torch\.[a-z_][a-z0-9_]*|pytorch)\b", body):
        tags.append("PyTorch")
    source_families = {
        "pytorch/pytorch": "e11_pytorch_pytorch_clean",
        "triton-lang/triton": "e11_triton_lang_triton_clean",
        "rocm/rocm-examples": "e11_rocm_rocm_examples_clean",
        "huggingface/transformers": "e11_huggingface_transformers_clean",
        "huggingface/peft": "e11_huggingface_peft_clean",
        "ggml-org/llama.cpp": "e11_ggml_org_llama_cpp_clean",
    }
    family = source_families.get(source)
    if family is None:
        for tag, candidate in (("Triton", "e11_triton_lang_triton_clean"),
                               ("ROCm", "e11_rocm_rocm_examples_clean"),
                               ("CUDA", "e11_cuda_clean"),
                               ("PyTorch", "e11_pytorch_pytorch_clean")):
            if tag in tags:
                family = candidate
                break
    return (family, tuple(tags or ("Text",))) if family else None


def _input_path(path: Path) -> Path:
    """Resolve and validate a regular corpus file before opening any bytes."""
    path = Path(path)
    if any(suffix.casefold() in FORBIDDEN_SUFFIXES for suffix in path.suffixes):
        raise ValueError("forbidden input type")
    resolved = path.resolve(strict=True)
    if any(suffix.casefold() in FORBIDDEN_SUFFIXES for suffix in resolved.suffixes):
        raise ValueError("forbidden input type")
    if path.is_symlink() or resolved != path.absolute():
        raise ValueError("input symlinks or redirected paths are not allowed")
    if not (resolved.name.casefold().endswith(".jsonl") or resolved.name.casefold().endswith(".jsonl.gz")):
        raise ValueError("input must be JSONL or JSONL.gz")
    if not stat.S_ISREG(resolved.stat().st_mode):
        raise ValueError("input must be a regular file")
    return resolved


def _output_path(path: Path) -> Path:
    """Constrain all generated files to this lane, including resolved parents."""
    path = Path(path).absolute()
    resolved = path.resolve()
    if resolved == LANE_ROOT or not resolved.is_relative_to(LANE_ROOT):
        raise ValueError("output must be a child of this lane directory")
    if resolved != path:
        raise ValueError("output symlinks or redirected paths are not allowed")
    return resolved


def _rows(path: Path) -> Iterator[tuple[Any, str | None]]:
    """Read at most MAX_ROW_BYTES per chunk, draining oversized physical lines."""
    opener = gzip.open if path.name.casefold().endswith(".gz") else open
    try:
        with opener(path, "rb") as stream:
            while True:
                raw = stream.readline(MAX_ROW_BYTES + 1)
                if not raw:
                    return
                if len(raw) > MAX_ROW_BYTES:
                    while not raw.endswith(b"\n"):
                        raw = stream.readline(MAX_ROW_BYTES + 1)
                        if not raw:
                            break
                    yield None, "row_too_large"
                    continue
                if not raw.strip():
                    continue
                try:
                    decoded = raw.decode("utf-8", errors="strict")
                    row = json.loads(decoded, object_pairs_hook=_duplicate_safe_object,
                                     parse_constant=_reject_constant, parse_float=_finite_float)
                except UnicodeDecodeError:
                    yield None, "invalid_utf8"
                except (ValueError, RecursionError):
                    yield None, "invalid_json"
                else:
                    yield row, None
    except zlib.error:
        raise ValueError("invalid compressed input") from None


def build_packs(inputs: Sequence[Path], output_dir: Path, *, expert: str,
                classify: Classifier, dry_run: bool = False) -> dict[str, Any]:
    """Stream reviewed rows into new candidate-text packs, or count without writes.

    Input rows and the callback remain caller-owned and unmodified. Memory is
    bounded by one 2 MiB JSON row plus at most 64 family writers/counters. A whole
    run is staged then directory-renamed; the destination must not exist. Failed
    runs remove only their own staging files. No existing output is overwritten.
    """
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    if expert not in {"E11", "E12"}:
        raise ValueError("unsupported expert")
    if not inputs:
        raise ValueError("at least one input is required")
    checked_inputs = [_input_path(Path(path)) for path in inputs]
    destination = _output_path(Path(output_dir))
    if destination.exists() and not dry_run:
        raise ValueError("output directory already exists")
    if destination.exists() and not destination.is_dir():
        raise ValueError("output must be a directory")
    manifest: dict[str, Any] = {
        "schema_version": 1, "expert": expert,
        "status": "self_attested_candidate_text_only", "dry_run": bool(dry_run),
        "input_files": len(checked_inputs), "rows_seen": 0,
        "accepted": 0, "rejected": 0, "rejection_reasons": {},
        "families": {}, "languages": {},
        "external_gates": ["source_rights_verification", "eval_decontamination",
                           "deduplication", "tokenization", "trainer_pack_validation"],
    }
    reasons: Counter[str] = Counter()
    languages: Counter[str] = Counter()
    family_stats: dict[str, dict[str, Any]] = {}
    digests: dict[str, Any] = {}
    writers: dict[str, Any] = {}
    stage: Path | None = None
    created: list[Path] = []
    try:
        if not dry_run:
            destination.parent.mkdir(parents=True, exist_ok=True)
            stage = destination.parent / ("_packer_stage_" + uuid4().hex)
            stage.mkdir()
        with ExitStack() as stack:
            for path in checked_inputs:
                for row, parsing_reason in _rows(path):
                    manifest["rows_seen"] += 1
                    reason = parsing_reason or rejection_reason(row)
                    routing = None if reason else classify(row["source_path"], row["text"], row["source_id"])
                    if not reason and routing is None:
                        reason = "off_topic"
                    if reason:
                        reasons[reason] += 1
                        manifest["rejected"] += 1
                        continue
                    family, tags = routing
                    if (not isinstance(family, str) or not NAME_RE.fullmatch(family)
                            or not family.startswith(expert.casefold() + "_")
                            or not isinstance(tags, tuple) or not tags
                            or any(not isinstance(tag, str) or not tag or len(tag) > 40 for tag in tags)):
                        raise ValueError("classifier returned invalid routing")
                    if family not in family_stats:
                        if len(family_stats) >= MAX_FAMILIES:
                            raise ValueError("too many output families")
                        family_stats[family] = {"records": 0, "bytes": 0}
                        digests[family] = hashlib.sha256()
                        if stage is not None:
                            target = stage / (family + ".jsonl")
                            writer = target.open("xb")
                            created.append(target)
                            writers[family] = stack.enter_context(writer)
                    output = {field: row[field] for field in REQUIRED_FIELDS}
                    for field in ("notice", "notices", "license_text", "source_url", "license_url"):
                        if field in row:
                            output[field] = row[field]
                    output.update(expert=expert, family=family, languages=list(dict.fromkeys(tags)),
                                  content_sha256=hashlib.sha256(row["text"].encode("utf-8")).hexdigest())
                    encoded = (json.dumps(output, ensure_ascii=False, allow_nan=False,
                                          sort_keys=True, separators=(",", ":")) + "\n").encode("utf-8")
                    if stage is not None:
                        writers[family].write(encoded)
                    digests[family].update(encoded)
                    family_stats[family]["records"] += 1
                    family_stats[family]["bytes"] += len(encoded)
                    languages.update(set(tags))
                    manifest["accepted"] += 1
        manifest["rejection_reasons"] = dict(sorted(reasons.items()))
        manifest["languages"] = dict(sorted(languages.items()))
        manifest["families"] = {
            family: {**family_stats[family], "sha256": digests[family].hexdigest()}
            for family in sorted(family_stats)
        }
        if stage is not None:
            target = stage / "manifest.json"
            with target.open("x", encoding="utf-8", newline="\n") as stream:
                created.append(target)
                json.dump(manifest, stream, ensure_ascii=False, allow_nan=False, sort_keys=True, indent=2)
                stream.write("\n")
            if destination.exists():
                raise ValueError("output directory appeared during run")
            stage.rename(destination)
            stage = None
        return manifest
    finally:
        if stage is not None:
            for target in reversed(created):
                try:
                    target.unlink()
                except OSError:
                    pass
            try:
                stage.rmdir()
            except OSError:
                pass


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", action="append", type=Path, required=True,
                        help="Reviewed JSONL or JSONL.gz input; repeat for multiple files")
    parser.add_argument("--output-dir", type=Path, required=True,
                        help="New output directory under this lane")
    parser.add_argument("--dry-run", action="store_true", help="Read and count without creating files")
    args = parser.parse_args(argv)
    try:
        result = build_packs(args.input, args.output_dir, expert="E11",
                             classify=classify_e11, dry_run=args.dry_run)
    except (OSError, ValueError, EOFError, gzip.BadGzipFile):
        print("E11 packer failed: invalid paths, input, or output; no completed pack published.", file=sys.stderr)
        return 2
    print(json.dumps(result, sort_keys=True, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
