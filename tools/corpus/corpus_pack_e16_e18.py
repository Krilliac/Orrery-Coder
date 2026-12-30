"""Offline, CPU-only JSONL corpus admission shared by the E16--E18 CLIs.

Run a wrapper with --source-root SNAPSHOT --manifest reviewed.jsonl --dry-run.
Manifest paths are relative to SNAPSHOT; each row describes one reviewed file.
No directory traversal, network access, source execution, or model loading occurs.
Input snapshots must remain unchanged while packing. License receipts are supplied
attestations; these checks do not independently establish ownership or licensing.
"""
from __future__ import annotations

import argparse
from collections import Counter, deque
from functools import lru_cache
import fnmatch
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import stat
import tempfile
from typing import Any
import unicodedata

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

LANE_ROOT = Path(__file__).resolve().parent
WAVE3_CONFIGS_DIR = LANE_ROOT / "configs" / "wave3_e16_e23"
MAX_TEXT_BYTES = 1_048_576
MAX_MANIFEST_LINE_BYTES = 32_768
MAX_RECIPE_BYTES = 1_048_576
MAX_RECORDS = 1_000_000
MAX_REFERENCE_BYTES = 8_388_608
MAX_EVAL_NGRAMS = 250_000
PERMISSIVE_LICENSES = frozenset({
    "MIT", "Apache-2.0", "BSD-2-Clause", "BSD-3-Clause", "ISC", "CC0-1.0", "CC-BY-4.0",
})
FORBIDDEN_WEIGHT_SUFFIXES = frozenset({
    ".pt", ".pth", ".safetensors", ".gguf", ".bin", ".onnx", ".ckpt",
    ".pkl", ".pickle", ".npy", ".npz", ".dll", ".so", ".exe",
})
FORBIDDEN_EXTENSIONS = FORBIDDEN_WEIGHT_SUFFIXES | frozenset({
    ".zip", ".gz", ".tar", ".png", ".jpg", ".pdf",
})
EXCLUDED_COMPONENTS = frozenset({
    ".git", ".hg", ".svn", "vendor", "vendored", "third_party", "thirdparty",
    "third-party", "external", "extern", "dependencies", "generated", "build",
    "dist", "assets", "models", "weights", "checkpoints", "datasets",
    "node_modules", "testdata", "fixtures", "benchmarks", "humaneval", "mbpp",
    "cryptanalysis", "attacks", "exploits",
})
MANIFEST_FIELDS = frozenset({
    "source_id", "source_path", "source_revision", "license",
    "license_sha256", "attribution", "file_license_evidence",
})
_FILE_ATTRIBUTE_REPARSE_POINT = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x0400)
SHA_RE = re.compile(r"[0-9a-f]{40}\Z")
SHA256_RE = re.compile(r"[0-9a-f]{64}\Z")
WORD_RE = re.compile(r"\w+")
SPDX_RE = re.compile(r"SPDX-License-Identifier:\s*([^\r\n]+)", re.I)
COPYLEFT_RE = re.compile(
    r"\b(?:AGPL|LGPL|GPL)(?:[- ]\d|\b)|GNU\s+(?:AFFERO\s+|LESSER\s+)?GENERAL\s+PUBLIC\s+LICENSE"
    r"|Mozilla\s+Public\s+License|\bMPL-\d|\bEPL-\d|\bCC-BY-(?:SA|NC)(?:-|\b)|\bcopyleft\b",
    re.I,
)
SECRET_PATTERNS = (
    (
        "private_key",
        re.compile(r"-----BEGIN (?:[A-Z0-9 ]{1,40} )?PRIVATE KEY(?: BLOCK)?-----", re.I),
    ),
    (
        "access_token",
        re.compile(
            r"\b(?:hf_[A-Za-z0-9]{20,}|gh[pousr]_[A-Za-z0-9_]{20,}|github_pat_[A-Za-z0-9_]{20,}"
            r"|glpat-[A-Za-z0-9_-]{20,}|xox[baprs]-[A-Za-z0-9-]{10,}|AIza[A-Za-z0-9_-]{35}"
            r"|(?:AKIA|ASIA)[A-Z0-9]{16}|sk-[A-Za-z0-9_-]{20,})\b"
        ),
    ),
    (
        "access_token",
        re.compile(r"\bBearer\s+[A-Za-z0-9._+/=-]{12,}", re.I),
    ),
    (
        "credential",
        re.compile(
            r"""(?:^|[^A-Za-z0-9_])['"]?(?:[A-Za-z0-9_]{1,64}[_-])?(?:aws_secret_access_key|db_password|client[_-]?secret|api[_-]?key|secret[_-]?key|secret[_-]?access[_-]?key|(?:access|auth|refresh|session)[_-]?token|hf[_-]?token|password|passwd|secret|authorization)['"]?\s*[:=]\s*['"]?[^\s"',;}{]{6,256}""",
            re.I,
        ),
    ),
    (
        "private_path",
        re.compile(
            r"(?:(?<![A-Za-z0-9])[A-Za-z]:[\\/]"
            r"|\\\\[A-Za-z0-9_.-]{1,128}\\[A-Za-z0-9_.$+-]+"
            r"|(?:(?<![A-Za-z0-9_./-])|(?<=/mnt/[A-Za-z])|(?<=/var))/(?:home|Users|users|root)/[A-Za-z0-9_.-]+"
            r"|\bfile://)"
        ),
    ),
    (
        "url_credentials",
        re.compile(r"https?://[^/\s:@]{1,256}:[^/\s@]{1,256}@", re.I),
    ),
    (
        "private_address",
        re.compile(
            r"\b(?:10(?:\.\d{1,3}){3}|192\.168(?:\.\d{1,3}){2}|172\.(?:1[6-9]|2\d|3[01])(?:\.\d{1,3}){2})\b"
        ),
    ),
    (
        "private_hostname",
        re.compile(r"\b(?:[A-Za-z][A-Za-z0-9-]{0,62}\.){1,8}(?:internal|local|lan)\b", re.I),
    ),
)


class PackError(Exception):
    """An opaque fatal input or output failure, safe to include in statistics."""


def _is_link_or_reparse(path: Path) -> bool:
    if path.is_symlink() or (hasattr(path, "is_junction") and path.is_junction()):
        return True
    try:
        info = os.lstat(path)
    except FileNotFoundError:
        return False
    except OSError:
        return True
    return stat.S_ISLNK(info.st_mode) or bool(
        getattr(info, "st_file_attributes", 0) & _FILE_ATTRIBUTE_REPARSE_POINT
    )


def _no_reparse(path: Path) -> bool:
    """Check all existing ancestors, including Windows junction/reparse points."""
    return not any(_is_link_or_reparse(candidate) for candidate in (path, *path.parents))


def _has_forbidden_weight_suffix(path: Path) -> bool:
    return any(
        s.lower() in FORBIDDEN_WEIGHT_SUFFIXES
        for cur in (path, *path.parents)
        for s in cur.suffixes
    )


def _preflight_local_path(value: Path, *, reason: str) -> Path:
    raw = str(value)
    if (
        not raw
        or raw.replace("/", "\\").startswith("\\\\")
        or (value.drive and not value.root)
        or ":" in raw.replace("\\", "/")[len(value.drive):]
        or ".." in value.parts
        or ".." in raw.replace("\\", "/").split("/")
        or _has_forbidden_weight_suffix(value)
    ):
        raise PackError(reason)
    abs_path = value.absolute()
    if _has_forbidden_weight_suffix(abs_path) or not _no_reparse(abs_path):
        raise PackError(reason)
    resolved = abs_path.resolve()
    if _has_forbidden_weight_suffix(resolved):
        raise PackError(reason)
    return abs_path


def _input_path(value: Path, suffixes: set[str] | None = None) -> Path:
    path = _preflight_local_path(value, reason="unsafe_input")
    try:
        st = os.lstat(path)
    except OSError:
        raise PackError("unsafe_input") from None
    if (
        not stat.S_ISREG(st.st_mode)
        or stat.S_ISLNK(st.st_mode)
        or bool(getattr(st, "st_file_attributes", 0) & _FILE_ATTRIBUTE_REPARSE_POINT)
        or (suffixes is not None and path.suffix.lower() not in suffixes)
    ):
        raise PackError("unsafe_input")
    return path


def _source_root_path(value: Path) -> Path:
    root = _preflight_local_path(value, reason="unsafe_source_root")
    if not root.is_dir():
        raise PackError("unsafe_source_root")
    return root


def _output_path(value: Path) -> Path:
    path = _preflight_local_path(value, reason="unsafe_output")
    if (
        path == LANE_ROOT
        or path.suffix.lower() != ".jsonl"
        or not path.parent.is_dir()
        or path.is_dir()
    ):
        raise PackError("unsafe_output")
    return path


def _loads(data: str) -> Any:
    def unique(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, value in pairs:
            if key in result:
                raise ValueError("duplicate key")
            result[key] = value
        return result

    def reject_constant(_: str) -> Any:
        raise ValueError("nonfinite")

    return json.loads(data, object_pairs_hook=unique, parse_constant=reject_constant)


def _safe_source_path(value: Any) -> bool:
    if not isinstance(value, str) or not value or len(value) > 1024 or any(ord(c) < 32 for c in value):
        return False
    if "\\" in value or ":" in value or value.startswith("/"):
        return False
    parts = value.split("/")
    if any(part in {"", ".", ".."} or part.endswith((" ", ".")) for part in parts):
        return False
    for part in parts:
        stem = part.split(".", 1)[0].casefold()
        if stem in {
            "con", "prn", "aux", "nul",
            *(f"com{i}" for i in range(1, 10)),
            *(f"lpt{i}" for i in range(1, 10)),
        }:
            return False
    return True


def _matches(value: str, pattern: str) -> bool:
    """Segment-aware glob matching; root-only patterns never cross '/'."""
    if "/" not in pattern and "/" in value:
        return False
    parts, tokens = value.split("/"), pattern.split("/")

    @lru_cache(maxsize=None)
    def match(i: int, j: int) -> bool:
        if j == len(tokens):
            return i == len(parts)
        if tokens[j] == "**":
            return match(i, j + 1) or (i < len(parts) and match(i + 1, j))
        return i < len(parts) and fnmatch.fnmatchcase(parts[i], tokens[j]) and match(i + 1, j + 1)

    return match(0, 0)


def _secret_reason(text: str) -> str | None:
    normalized = unicodedata.normalize("NFKC", text)
    for reason, pattern in SECRET_PATTERNS:
        if pattern.search(normalized):
            return reason
    return None


def _spdx_reason(text: str, license_id: str) -> str | None:
    if COPYLEFT_RE.search(text):
        return "copyleft_content"
    for match in SPDX_RE.finditer(text):
        expression = match.group(1).strip().removesuffix("*/").strip()
        tokens = re.findall(r"[A-Za-z0-9.+-]+|[()]|\S", expression)
        identifiers: list[str] = []
        expected_id, depth = True, 0
        for token in tokens:
            if token == "(" and expected_id:
                depth += 1
            elif token == ")" and not expected_id and depth > 0:
                depth -= 1
            elif token in {"AND", "OR"} and not expected_id:
                expected_id = True
            elif token in PERMISSIVE_LICENSES and expected_id:
                identifiers.append(token)
                expected_id = False
            else:
                return "file_license_override"
        if expected_id or depth or license_id not in identifiers:
            return "file_license_override"
    return None


def _grams(text: str):
    window: deque[str] = deque(maxlen=13)
    for match in WORD_RE.finditer(unicodedata.normalize("NFKC", text).casefold()):
        window.append(match.group())
        if len(window) == 13:
            yield hashlib.sha256(" ".join(window).encode("utf-8")).digest()


def _reference(path: Path | None) -> set[bytes]:
    if path is None:
        return set()
    path = _input_path(path, {".txt", ".md", ".jsonl"})
    with path.open("rb") as stream:
        data = stream.read(MAX_REFERENCE_BYTES + 1)
    if len(data) > MAX_REFERENCE_BYTES:
        raise PackError("oversized_eval_reference")
    text = data.decode("utf-8", errors="strict")
    if "\x00" in text:
        raise PackError("invalid_eval_reference")
    result: set[bytes] = set()

    def include(value: str) -> None:
        for gram in _grams(value):
            result.add(gram)
            if len(result) > MAX_EVAL_NGRAMS:
                raise PackError("eval_ngram_limit")

    if path.suffix.lower() == ".jsonl":
        for line in text.splitlines():
            if not line.strip():
                continue
            try:
                row = _loads(line)
            except (ValueError, RecursionError):
                raise PackError("invalid_eval_jsonl") from None
            if not isinstance(row, dict) or not isinstance(row.get("text"), str) or not row["text"].strip():
                raise PackError("invalid_eval_jsonl")
            include(row["text"])
    else:
        include(text)
    if not result:
        raise PackError("eval_reference_too_short")
    return result


def _load_recipe_pins(
    recipe_path: Path, expert: str, sources: dict[str, Any]
) -> dict[str, tuple[str | None, str | None]]:
    checked = _input_path(recipe_path, {".json"})
    with checked.open("rb") as stream:
        raw = stream.read(MAX_RECIPE_BYTES + 1)
    if len(raw) > MAX_RECIPE_BYTES:
        raise PackError("oversized_recipe")
    try:
        recipe = _loads(raw.decode("utf-8", errors="strict"))
    except (UnicodeError, ValueError, RecursionError):
        raise PackError("invalid_recipe") from None
    if (
        not isinstance(recipe, dict)
        or recipe.get("schema_version") != 1
        or recipe.get("expert") != expert.upper()
    ):
        raise PackError("invalid_recipe")
    rows = recipe.get("sources")
    if not isinstance(rows, list) or len(rows) != len(sources):
        raise PackError("invalid_recipe")
    recipe_pins: dict[str, tuple[str | None, str | None]] = {}
    for entry in rows:
        if not isinstance(entry, dict) or not isinstance(entry.get("id"), str):
            raise PackError("invalid_recipe")
        sid = entry["id"]
        spec = sources.get(sid)
        if spec is None or sid in recipe_pins:
            raise PackError("invalid_recipe")
        if entry.get("license") != spec["license"] or entry.get("include_globs") != spec["include_globs"]:
            raise PackError("invalid_recipe")
        rev = entry.get("revision")
        lic_sha = entry.get("license_sha256")
        if rev is not None and (not isinstance(rev, str) or SHA_RE.fullmatch(rev) is None):
            raise PackError("invalid_recipe")
        if lic_sha is not None and (not isinstance(lic_sha, str) or SHA256_RE.fullmatch(lic_sha) is None):
            raise PackError("invalid_recipe")
        recipe_pins[sid] = (rev, lic_sha)
    return recipe_pins


def _row_reason(
    row: Any,
    sources: dict[str, Any],
    extensions: set[str],
    recipe_pins: dict[str, tuple[str | None, str | None]] | None = None,
) -> str | None:
    if not isinstance(row, dict) or set(row) != MANIFEST_FIELDS:
        return "invalid_provenance"
    source_id = row["source_id"]
    if not isinstance(source_id, str) or source_id not in sources:
        return "unknown_source"
    source = sources[source_id]
    license_id = row["license"]
    if not isinstance(license_id, str) or license_id not in PERMISSIVE_LICENSES or license_id != source["license"]:
        return "disallowed_license"
    if not isinstance(row["source_revision"], str) or SHA_RE.fullmatch(row["source_revision"]) is None:
        return "unpinned_revision"
    if not isinstance(row["license_sha256"], str) or SHA256_RE.fullmatch(row["license_sha256"]) is None:
        return "unpinned_license"
    if recipe_pins and source_id in recipe_pins:
        exp_rev, exp_sha = recipe_pins[source_id]
        if exp_rev is not None and row["source_revision"] != exp_rev:
            return "revision_mismatch"
        if exp_sha is not None and row["license_sha256"] != exp_sha:
            return "invalid_file_license_evidence"
    evidence = row["file_license_evidence"]
    if (
        not isinstance(evidence, dict)
        or set(evidence) != {"license", "license_sha256", "reviewed"}
        or evidence.get("reviewed") is not True
        or evidence.get("license") != license_id
        or evidence.get("license_sha256") != row["license_sha256"]
    ):
        return "invalid_file_license_evidence"
    if not isinstance(row["attribution"], str) or not row["attribution"].strip():
        return "missing_attribution"
    if license_id == "CC-BY-4.0" and "https://" not in row["attribution"]:
        return "missing_cc_by_source_link"
    value = row["source_path"]
    if not _safe_source_path(value):
        return "unsafe_source_path"
    path = PurePosixPath(value)
    if (
        any(s.lower() in FORBIDDEN_EXTENSIONS for s in path.suffixes)
        or any(part.casefold() in EXCLUDED_COMPONENTS for part in path.parts)
    ):
        return "excluded_source_path"
    allowed_extensions = source.get("extensions", extensions)
    if path.suffix.lower() not in allowed_extensions:
        return "unsupported_extension"
    if (
        not any(_matches(value, pattern) for pattern in source["include_globs"])
        or any(_matches(value.casefold(), pattern.casefold()) for pattern in source.get("exclude_globs", []))
    ):
        return "source_path_not_allowed"
    for item in row.values():
        values = item.values() if isinstance(item, dict) else (item,)
        for candidate in values:
            if isinstance(candidate, str):
                reason = _secret_reason(candidate)
                if reason is not None:
                    return reason
    return None


def _read_source(root: Path, source_path: str) -> tuple[str | None, str | None]:
    path = root.joinpath(*source_path.split("/"))
    if _has_forbidden_weight_suffix(path) or not _no_reparse(path):
        return None, "unsafe_source_file"
    try:
        if not path.is_file():
            return None, "missing_source_file"
        with path.open("rb") as stream:
            if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
                return None, "unsafe_source_file"
            data = stream.read(MAX_TEXT_BYTES + 1)
    except OSError:
        return None, "unreadable_source_file"
    if len(data) > MAX_TEXT_BYTES:
        return None, "oversized_text"
    try:
        text = data.decode("utf-8", errors="strict")
    except UnicodeError:
        return None, "invalid_utf8"
    if any(ord(char) < 32 and char not in "\t\r\n" for char in text):
        return None, "binary_text"
    if not text.strip():
        return None, "empty_text"
    return text, None


def default_recipe_path(expert: str) -> Path:
    return WAVE3_CONFIGS_DIR / f"{expert.lower()}_recipe_node1.json"


def run_cli(
    expert: str,
    sources: dict[str, Any],
    extensions: set[str],
    argv: list[str] | None = None,
) -> int:
    """Run admission synchronously, owning its streams and temporary output.

    Memory is bounded by one 1 MiB document, a 250k-entry evaluation index,
    and at most one million 32-byte exact-dedup digests. No threads are started.
    """
    default_recipe = default_recipe_path(expert)
    parser = argparse.ArgumentParser(
        description=f"Offline streaming {expert.upper()} corpus packer; inputs must be reviewed local snapshots."
    )
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument(
        "--manifest", type=Path, required=True,
        help="Reviewed JSONL manifest; paths relative to source root",
    )
    parser.add_argument(
        "--recipe", type=Path, default=default_recipe if default_recipe.is_file() else None,
        help="Wave-3 recipe JSON under tools/corpus/configs/wave3_e16_e23/",
    )
    parser.add_argument(
        "--output", type=Path, default=LANE_ROOT / f"{expert}_pack.jsonl",
        help="Existing parent directory; atomic JSONL output",
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help="Apply every admission check and print counts without creating files",
    )
    parser.add_argument(
        "--eval-reference", type=Path,
        help="Optional bounded UTF-8 text or JSONL rows with text for normalized 13-word overlap",
    )
    args = parser.parse_args(argv)
    stats: dict[str, Any] = {
        "expert": expert,
        "dry_run": args.dry_run,
        "records_seen": 0,
        "accepted": 0,
        "rejected": 0,
        "reasons": {},
        "output_written": False,
        "complete": False,
    }
    reasons: Counter[str] = Counter()
    temp_path: Path | None = None
    output_stream = None
    try:
        root = _source_root_path(args.source_root)
        manifest = _input_path(args.manifest, {".jsonl"})
        output = _output_path(args.output)
        recipe_pins = _load_recipe_pins(args.recipe, expert, sources) if args.recipe is not None else None
        reference = (
            _input_path(args.eval_reference, {".txt", ".md", ".jsonl"})
            if args.eval_reference is not None
            else None
        )
        if output == manifest or output == reference or (
            args.recipe is not None and output == _input_path(args.recipe, {".json"})
        ):
            raise PackError("output_aliases_input")
        eval_grams = _reference(reference)
        if not args.dry_run:
            output_stream = tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                newline="\n",
                prefix=f".{expert}_",
                suffix=".tmp",
                dir=output.parent,
                delete=False,
            )
            temp_path = Path(output_stream.name)
        seen: set[bytes] = set()
        pins: dict[str, tuple[str, str]] = {}
        with manifest.open("rb") as stream:
            while True:
                line = stream.readline(MAX_MANIFEST_LINE_BYTES + 1)
                if not line:
                    break
                stats["records_seen"] += 1
                if stats["records_seen"] > MAX_RECORDS:
                    raise PackError("record_limit_exceeded")
                if len(line) > MAX_MANIFEST_LINE_BYTES:
                    raise PackError("oversized_manifest_record")
                try:
                    row = _loads(line.decode("utf-8", errors="strict"))
                except (ValueError, UnicodeError, RecursionError):
                    raise PackError("invalid_manifest_jsonl") from None
                reason = _row_reason(row, sources, extensions, recipe_pins)
                text: str | None = None
                if reason is None:
                    pin = (row["source_revision"], row["license_sha256"])
                    if row["source_id"] in pins and pins[row["source_id"]] != pin:
                        reason = "inconsistent_source_pin"
                    else:
                        pins[row["source_id"]] = pin
                        text, reason = _read_source(root, row["source_path"])
                if reason is None and text is not None:
                    reason = _secret_reason(text) or _spdx_reason(text, row["license"])
                if reason is None and text is not None:
                    digest = hashlib.sha256(
                        " ".join(WORD_RE.findall(unicodedata.normalize("NFKC", text).casefold())).encode("utf-8")
                    ).digest()
                    if digest in seen:
                        reason = "duplicate_document"
                    elif eval_grams and any(gram in eval_grams for gram in _grams(text)):
                        reason = "eval_overlap_13gram"
                if reason is not None:
                    stats["rejected"] += 1
                    reasons[reason] += 1
                    continue
                assert text is not None
                packed = {
                    key: row[key]
                    for key in (
                        "source_id", "source_path", "source_revision",
                        "license", "attribution", "file_license_evidence",
                    )
                }
                packed["text"] = text
                serialized = json.dumps(packed, ensure_ascii=False, separators=(",", ":")) + "\n"
                if len(serialized.encode("utf-8")) > 2 * MAX_TEXT_BYTES:
                    stats["rejected"] += 1
                    reasons["oversized_output_record"] += 1
                    del packed, serialized
                    text = None
                    continue
                if output_stream is not None:
                    output_stream.write(serialized)
                seen.add(digest)
                stats["accepted"] += 1
                del packed, serialized
                text = None
        stats["complete"] = True
        if stats["accepted"] == 0:
            raise PackError("no_accepted_records")
        if output_stream is not None:
            output_stream.flush()
            os.fsync(output_stream.fileno())
            output_stream.close()
            output_stream = None
            if not _no_reparse(output) or not _no_reparse(output.parent):
                raise PackError("unsafe_output")
            os.replace(temp_path, output)
            temp_path = None
            stats["output_written"] = True
    except PackError as exc:
        stats["error"] = str(exc)
    except (OSError, UnicodeError, ValueError, TypeError, KeyError, RecursionError):
        stats["error"] = "input_or_output_failure"
    finally:
        if output_stream is not None:
            output_stream.close()
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)
        stats["reasons"] = dict(sorted(reasons.items()))
    print(json.dumps(stats, sort_keys=True))
    return 2 if "error" in stats else 0
