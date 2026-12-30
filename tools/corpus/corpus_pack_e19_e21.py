#!/usr/bin/env python3
"""Offline, bounded JSONL packer for pinned Wave-3 E19-E21 corpus candidates.

This module never fetches repositories or opens paths named by corpus records.
Only explicitly supplied JSONL and recipe files are read. The recipe is an
admission receipt, not independent proof of a source file's rights or content.
"""

from __future__ import annotations

import argparse
from collections import Counter
from functools import lru_cache
import fnmatch
import hashlib
import json
import math
import os
from pathlib import Path, PurePosixPath
import re
import stat
import sys
import tempfile
from typing import Any, Iterable, Mapping
import unicodedata

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

LANE_ROOT = Path(__file__).resolve().parent
WAVE3_CONFIGS_DIR = LANE_ROOT / "configs" / "wave3_e16_e23"
MAX_LINE_BYTES = 2 * 1024 * 1024
MAX_TEXT_BYTES = 1024 * 1024
MAX_RECIPE_BYTES = 1024 * 1024
MAX_RECORDS = 1_000_000
MAX_INPUTS = 256
PERMISSIVE_LICENSES = frozenset({
    "0BSD", "Apache-2.0", "BSD-2-Clause", "BSD-3-Clause", "CC0-1.0",
    "ISC", "MIT", "Unlicense", "Zlib",
})
BLOCKED_PARTS = frozenset({
    ".git", ".svn", "vendor", "vendors", "vendored", "third_party", "third-party",
    "thirdparty", "external", "externals", "node_modules", "generated",
    "genfiles", "assets", "weights", "checkpoints", "datasets", "testdata",
    "fixtures", "benchmarks", "humaneval", "mbpp", "cryptanalysis",
    "attacks", "exploits", "secrets", "private", "credentials",
})
FORBIDDEN_WEIGHT_SUFFIXES = frozenset({
    ".pt", ".pth", ".safetensors", ".gguf", ".bin", ".onnx", ".ckpt",
    ".pkl", ".pickle", ".npy", ".npz", ".dll", ".so", ".exe",
})
BLOCKED_SUFFIXES = FORBIDDEN_WEIGHT_SUFFIXES | frozenset({
    ".dylib", ".a", ".o", ".obj", ".png", ".jpg", ".jpeg",
    ".gif", ".webp", ".pdf", ".zip", ".tar", ".gz", ".7z",
})
_FILE_ATTRIBUTE_REPARSE_POINT = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x0400)
SHA40 = re.compile(r"[0-9a-fA-F]{40}\Z")
SHA64 = re.compile(r"[0-9a-fA-F]{64}\Z")
SPDX_HEADER = re.compile(r"SPDX-License-Identifier:[ \t]*([^\r\n]+)", re.IGNORECASE)
SECRET_PATTERNS = (
    re.compile(
        r"-----BEGIN[ \t]+(?:[A-Z0-9 ]{1,40}[ \t]+)?PRIVATE KEY(?: BLOCK)?-----",
        re.IGNORECASE,
    ),
    re.compile(r"\b(?:AKIA|ASIA)[A-Z0-9]{16}\b"),
    re.compile(r"\bgh[pousr]_[A-Za-z0-9_]{20,}\b"),
    re.compile(r"\bgithub_pat_[A-Za-z0-9_]{20,255}\b"),
    re.compile(r"\bglpat-[A-Za-z0-9_-]{20,128}\b"),
    re.compile(r"\bxox[baprs]-[A-Za-z0-9-]{10,200}\b"),
    re.compile(r"\bhf_[A-Za-z0-9]{20,128}\b"),
    re.compile(r"\bAIza[A-Za-z0-9_-]{35}\b"),
    re.compile(r"\bsk-[A-Za-z0-9_-]{20,}\b"),
    re.compile(r"\bBearer[ \t]+[A-Za-z0-9._+/=-]{12,512}", re.IGNORECASE),
    re.compile(
        r"""(?:^|[^A-Za-z0-9_])['"]?(?:[A-Za-z0-9_]{1,64}[_-])?(?:aws[_-]?secret[_-]?access[_-]?key|aws[_-]?session[_-]?token|database[_-]?url|db[_-]?password|api[_-]?key|client[_-]?secret|secret[_-]?key|secret[_-]?access[_-]?key|(?:access|auth|refresh|session)[_-]?token|hf[_-]?token|password|passwd|token|secret|authorization)['"]?[ \t]*[:=][ \t]*['"]?[^'"\s,;}{]{8,}""",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:https?|postgres(?:ql)?|mysql|mariadb|mongodb(?:\+srv)?|redis|rediss)://[^\s/:@]{1,128}:[^\s/@]{1,256}@",
        re.IGNORECASE,
    ),
    re.compile(
        r"(?:(?<![A-Za-z0-9])[A-Za-z]:[\\/]"
        r"|\\\\[A-Za-z0-9_.-]+\\[A-Za-z0-9_.$+-]+"
        r"|(?:(?<![A-Za-z0-9_./-])|(?<=/mnt/[A-Za-z])|(?<=/var))/(?:home|Users|users|root)/[A-Za-z0-9_.-]+"
        r"|\bfile://)"
    ),
)
_SENSITIVE_KEYS = frozenset({
    "apikey", "accesstoken", "authtoken", "clientsecret", "secretkey",
    "secretaccesskey", "awssecretaccesskey", "awssessiontoken", "sessiontoken",
    "password", "passwd", "credential", "credentials", "token", "authorization",
    "bearertoken", "privatekey", "awsaccesskeyid", "accesskeyid", "hftoken",
})
_SENSITIVE_KEY_SUFFIXES = (
    "apikey", "accesstoken", "authtoken", "clientsecret", "secretkey",
    "secretaccesskey", "sessiontoken", "password", "passwd", "privatekey", "hftoken",
)
COPYLEFT_MARKER = re.compile(
    r"\b(?:GNU\s+(?:(?:AFFERO|LESSER)\s+)?GENERAL\s+PUBLIC\s+LICENSE|"
    r"MOZILLA\s+PUBLIC\s+LICENSE|ECLIPSE\s+PUBLIC\s+LICENSE|"
    r"COMMON\s+DEVELOPMENT\s+AND\s+DISTRIBUTION\s+LICENSE|"
    r"GPL|LGPL|AGPL|MPL|EPL|CDDL|CC-BY-SA)(?:-?v?\d[.0-9A-Za-z-]*)?\b",
    re.IGNORECASE,
)


class PackError(Exception):
    """A configuration or I/O error that prevents a trustworthy pack."""


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON key")
        result[key] = value
    return result


def _reject_constant(_value: str) -> Any:
    raise ValueError("nonfinite JSON number")


def _finite_float(value: str) -> float:
    parsed = float(value)
    if not math.isfinite(parsed):
        raise ValueError("nonfinite JSON number")
    return parsed


def _parse_json(data: str) -> Any:
    return json.loads(
        data,
        object_pairs_hook=_unique_object,
        parse_constant=_reject_constant,
        parse_float=_finite_float,
    )


def _is_link_or_reparse(path: Path) -> bool:
    if path.is_symlink() or (hasattr(path, "is_junction") and path.is_junction()):
        return True
    try:
        st = os.lstat(path)
    except FileNotFoundError:
        return False
    except OSError:
        return True
    return stat.S_ISLNK(st.st_mode) or bool(
        getattr(st, "st_file_attributes", 0) & _FILE_ATTRIBUTE_REPARSE_POINT
    )


def _has_forbidden_weight_suffix(path: Path) -> bool:
    return any(
        s.lower() in FORBIDDEN_WEIGHT_SUFFIXES
        for cur in (path, *path.parents)
        for s in cur.suffixes
    )


def _preflight_path_chain(path: Path, *, reason: str) -> Path:
    raw = str(path)
    if (
        not raw
        or raw.replace("/", "\\").startswith("\\\\")
        or (path.drive and not path.root)
        or ":" in raw.replace("\\", "/")[len(path.drive):]
        or ".." in path.parts
        or ".." in raw.replace("\\", "/").split("/")
        or _has_forbidden_weight_suffix(path)
    ):
        raise PackError(reason)
    abs_path = path.absolute()
    if _has_forbidden_weight_suffix(abs_path) or any(
        _is_link_or_reparse(cur) for cur in (abs_path, *abs_path.parents)
    ):
        raise PackError(reason)
    resolved = abs_path.resolve()
    if _has_forbidden_weight_suffix(resolved):
        raise PackError(reason)
    return abs_path


def _checked_readable(path: Path, *, suffix: str) -> Path:
    abs_path = _preflight_path_chain(
        path,
        reason="input or recipe must be a regular file with the expected suffix",
    )
    if abs_path.suffix.lower() != suffix:
        raise PackError("input or recipe must be a regular file with the expected suffix")
    try:
        st = os.lstat(abs_path)
    except OSError as exc:
        raise PackError("input or recipe must be a regular file with the expected suffix") from exc
    if (
        not stat.S_ISREG(st.st_mode)
        or stat.S_ISLNK(st.st_mode)
        or bool(getattr(st, "st_file_attributes", 0) & _FILE_ATTRIBUTE_REPARSE_POINT)
    ):
        raise PackError("input or recipe must be a regular file with the expected suffix")
    return abs_path


def _checked_output(path: Path) -> Path:
    abs_path = _preflight_path_chain(
        path,
        reason="output must be a JSONL path in an existing directory",
    )
    if (
        abs_path == LANE_ROOT
        or abs_path.suffix.lower() != ".jsonl"
        or not abs_path.parent.is_dir()
        or abs_path.is_dir()
    ):
        raise PackError("output must be a JSONL path in an existing directory")
    return abs_path


def _load_recipe(path: Path, expert: str, families: Iterable[Mapping[str, Any]]) -> dict[str, dict[str, Any]]:
    checked_path = _checked_readable(path, suffix=".json")
    try:
        with checked_path.open("rb") as stream:
            raw = stream.read(MAX_RECIPE_BYTES + 1)
        if len(raw) > MAX_RECIPE_BYTES:
            raise PackError("recipe exceeds size limit")
        recipe = _parse_json(raw.decode("utf-8"))
    except PackError:
        raise
    except (OSError, UnicodeError, ValueError, RecursionError) as exc:
        raise PackError("invalid recipe JSON") from exc
    if not isinstance(recipe, dict) or recipe.get("schema_version") != 1 or recipe.get("expert") != expert:
        raise PackError("recipe schema or expert mismatch")
    rows = recipe.get("sources")
    expected = {family["id"]: family for family in families}
    if not isinstance(rows, list) or len(rows) != len(expected):
        raise PackError("recipe source family mismatch")
    pinned: dict[str, dict[str, Any]] = {}
    for row in rows:
        if not isinstance(row, dict) or not isinstance(row.get("id"), str):
            raise PackError("invalid recipe source")
        source_id = row["id"]
        family = expected.get(source_id)
        if family is None or source_id in pinned:
            raise PackError("unknown or duplicate recipe source")
        if row.get("license") != family["license"] or row["license"] not in PERMISSIVE_LICENSES:
            raise PackError("recipe license mismatch")
        if row.get("include_globs") != list(family["include_globs"]):
            raise PackError("recipe source allowlist mismatch")
        if (
            row.get("file_license_required") is not True
            or row.get("attribution_required") is not True
            or row.get("preserve_license_and_notice") is not True
        ):
            raise PackError("recipe lacks required review gates")
        revision, receipt = row.get("revision"), row.get("license_sha256")
        if not isinstance(revision, str) or not SHA40.fullmatch(revision):
            raise PackError("recipe has unpinned source revision")
        if not isinstance(receipt, str) or not SHA64.fullmatch(receipt):
            raise PackError("recipe has unpinned license evidence")
        excludes = row.get("exclude_globs", [])
        if (
            not isinstance(excludes, list)
            or len(excludes) > 64
            or any(not isinstance(g, str) or not g or len(g) > 256 for g in excludes)
        ):
            raise PackError("invalid recipe exclusions")
        pinned[source_id] = row
    return pinned


def _glob_match(path: str, pattern: str) -> bool:
    """Match anchored POSIX path globs without regexes or recursive backtracking."""
    if "/" not in pattern and "/" in path:
        return False
    parts, tokens = path.split("/"), pattern.split("/")

    @lru_cache(maxsize=None)
    def match(i: int, j: int) -> bool:
        if j == len(tokens):
            return i == len(parts)
        if tokens[j] == "**":
            return match(i, j + 1) or (i < len(parts) and match(i + 1, j))
        return i < len(parts) and fnmatch.fnmatchcase(parts[i], tokens[j]) and match(i + 1, j + 1)

    return match(0, 0)


def _safe_source_path(value: Any) -> bool:
    if (
        not isinstance(value, str)
        or not value
        or len(value) > 1024
        or "\\" in value
        or ":" in value
        or value.startswith("/")
    ):
        return False
    try:
        value.encode("utf-8")
    except UnicodeError:
        return False
    parts = value.split("/")
    if any(
        not part
        or part in {".", ".."}
        or part.endswith((" ", "."))
        or any(ord(ch) < 32 or ord(ch) == 127 for ch in part)
        for part in parts
    ):
        return False
    if any(part.casefold() in BLOCKED_PARTS for part in parts):
        return False
    if any(s.casefold() in BLOCKED_SUFFIXES for s in PurePosixPath(parts[-1]).suffixes):
        return False
    return True


def _has_secret(value: str) -> bool:
    normalized = unicodedata.normalize("NFKC", value)
    return any(pattern.search(normalized) for pattern in SECRET_PATTERNS)


def _row_contains_secret(value: Any) -> bool:
    stack = [value]
    nodes = 0
    while stack:
        item = stack.pop()
        nodes += 1
        if nodes > 100_000:
            return True
        if isinstance(item, dict):
            for key, child in item.items():
                if isinstance(key, str):
                    norm_key = "".join(
                        ch for ch in unicodedata.normalize("NFKC", key).casefold()
                        if ch.isascii() and ch.isalnum()
                    )
                    if (
                        norm_key in _SENSITIVE_KEYS
                        or norm_key.endswith(_SENSITIVE_KEY_SUFFIXES)
                    ) and child not in (None, "", False):
                        return True
                stack.append(key)
                stack.append(child)
        elif isinstance(item, list):
            stack.extend(item)
        elif isinstance(item, str):
            if _has_secret(item):
                return True
    return False


def _license_header_ok(text: str, license_id: str) -> bool:
    for match in SPDX_HEADER.finditer(text):
        value = match.group(1).strip().removesuffix("*/").strip()
        if value != license_id:
            return False
    return True


def _filter_row(
    row: Any,
    sources: Mapping[str, Mapping[str, Any]],
    families: Mapping[str, Mapping[str, Any]],
) -> tuple[dict[str, Any] | None, str]:
    if not isinstance(row, dict):
        return None, "invalid_schema"
    required = {
        "text", "source_id", "source_path", "source_revision",
        "license", "attribution", "file_license_evidence",
    }
    if not required.issubset(row):
        return None, "missing_provenance"
    text = row["text"]
    if (
        not isinstance(text, str)
        or not text.strip()
        or any(ord(ch) < 32 and ch not in "\n\r\t" for ch in text)
    ):
        return None, "invalid_text"
    try:
        if len(text.encode("utf-8")) > MAX_TEXT_BYTES:
            return None, "invalid_text"
    except UnicodeError:
        return None, "invalid_text"
    source_id = row["source_id"]
    if not isinstance(source_id, str) or source_id not in sources:
        return None, "unknown_source"
    source = sources[source_id]
    family = families[source_id]
    path = row["source_path"]
    if not _safe_source_path(path):
        return None, "unsafe_path"
    if not any(_glob_match(path, g) for g in family["include_globs"]):
        return None, "outside_allowlist"
    if any(
        _glob_match(path.casefold(), g.casefold())
        for g in (*source.get("exclude_globs", []), *family.get("exclude_globs", ()))
    ):
        return None, "excluded_path"
    if row["source_revision"] != source["revision"]:
        return None, "revision_mismatch"
    license_id = row["license"]
    if (
        license_id != source["license"]
        or license_id not in PERMISSIVE_LICENSES
        or not _license_header_ok(text, license_id)
        or COPYLEFT_MARKER.search(text)
    ):
        return None, "disallowed_license"
    evidence = row["file_license_evidence"]
    if (
        not isinstance(evidence, dict)
        or set(evidence) != {"license", "license_sha256", "reviewed"}
        or evidence["reviewed"] is not True
        or evidence["license"] != license_id
        or evidence["license_sha256"] != source["license_sha256"]
    ):
        return None, "invalid_file_license_evidence"
    attribution = row["attribution"]
    if not isinstance(attribution, str) or not attribution.strip() or len(attribution) > 2048:
        return None, "invalid_attribution"
    try:
        attribution.encode("utf-8")
    except UnicodeError:
        return None, "invalid_attribution"
    if _row_contains_secret(row):
        return None, "secret_marker"
    clean = {
        key: row[key]
        for key in (
            "text", "source_id", "source_path", "source_revision",
            "license", "attribution", "file_license_evidence",
        )
    }
    return clean, "accepted"


def _records(path: Path) -> Iterable[tuple[bytes | None, str | None]]:
    with path.open("rb") as stream:
        while True:
            raw = stream.readline(MAX_LINE_BYTES + 1)
            if not raw:
                return
            if len(raw) > MAX_LINE_BYTES:
                while raw and not raw.endswith(b"\n"):
                    raw = stream.readline(MAX_LINE_BYTES + 1)
                yield None, "oversized_record"
            else:
                yield raw, None


def default_recipe_path(expert: str) -> Path:
    return WAVE3_CONFIGS_DIR / f"{expert.lower()}_recipe_node1.json"


def build_pack(
    *,
    expert: str,
    families: Iterable[Mapping[str, Any]],
    inputs: Iterable[Path],
    recipe: Path,
    output: Path | None,
    dry_run: bool,
    force: bool = False,
) -> dict[str, Any]:
    """Validate a pinned recipe, then stream candidate records into one pack."""
    families = tuple(families)
    family_map = {item["id"]: item for item in families}
    if len(family_map) != len(families):
        raise PackError("duplicate family configuration")
    raw_inputs = tuple(Path(path) for path in inputs)
    if not raw_inputs or len(raw_inputs) > MAX_INPUTS:
        raise PackError("expected 1 to 256 input JSONL files")
    input_paths = tuple(_checked_readable(path, suffix=".jsonl") for path in raw_inputs)
    recipe_path = _checked_readable(Path(recipe), suffix=".json")
    output_path: Path | None = None
    if output is not None:
        output_path = _checked_output(Path(output))
    if not dry_run:
        if output_path is None:
            raise PackError("output must be a JSONL path in an existing directory")
        if output_path.exists() and not force:
            raise PackError("output already exists; use --force to replace")
    if output_path is not None and output_path.resolve() in {
        path.resolve() for path in (*input_paths, recipe_path)
    }:
        raise PackError("output cannot replace an input or recipe")
    sources = _load_recipe(recipe_path, expert, families)
    stats: dict[str, Any] = {
        "expert": expert,
        "seen": 0,
        "accepted": 0,
        "rejected": Counter(),
        "accepted_by_source": Counter(),
        "dry_run": dry_run,
    }
    seen_hashes: set[bytes] = set()
    temp_path: Path | None = None
    writer = None
    try:
        if not dry_run:
            assert output_path is not None
            writer = tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                newline="\n",
                delete=False,
                dir=output_path.parent,
                prefix=f".{output_path.name}.",
                suffix=".partial",
            )
            temp_path = Path(writer.name)
        for path in input_paths:
            for raw, read_error in _records(path):
                stats["seen"] += 1
                if stats["seen"] > MAX_RECORDS:
                    raise PackError("record count exceeds safety limit")
                if read_error is not None:
                    stats["rejected"][read_error] += 1
                    continue
                assert raw is not None
                try:
                    row = _parse_json(raw.decode("utf-8"))
                except (ValueError, UnicodeError, RecursionError):
                    stats["rejected"]["invalid_json"] += 1
                    continue
                clean, reason = _filter_row(row, sources, family_map)
                if clean is None:
                    stats["rejected"][reason] += 1
                    continue
                digest = hashlib.sha256(clean["text"].encode("utf-8")).digest()
                if digest in seen_hashes:
                    stats["rejected"]["duplicate_text"] += 1
                    continue
                seen_hashes.add(digest)
                clean["expert"] = expert
                clean["text_sha256"] = digest.hex()
                stats["accepted"] += 1
                stats["accepted_by_source"][clean["source_id"]] += 1
                if writer is not None:
                    writer.write(json.dumps(clean, ensure_ascii=False, sort_keys=True) + "\n")
        if writer is not None:
            writer.flush()
            os.fsync(writer.fileno())
            writer.close()
            writer = None
            assert output_path is not None and temp_path is not None
            if any(_is_link_or_reparse(cur) for cur in (output_path, *output_path.parents)):
                raise PackError("output must be a JSONL path in an existing directory")
            if force:
                os.replace(temp_path, output_path)
            else:
                try:
                    os.link(temp_path, output_path)
                except FileExistsError as exc:
                    raise PackError("output appeared during scan; use --force to replace") from exc
                temp_path.unlink()
            temp_path = None
    except OSError as exc:
        raise PackError("I/O failure during corpus scan or output") from exc
    finally:
        if writer is not None:
            writer.close()
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)
    stats["rejected"] = dict(sorted(stats["rejected"].items()))
    stats["accepted_by_source"] = dict(sorted(stats["accepted_by_source"].items()))
    return stats


def run_cli(
    *,
    expert: str,
    families: Iterable[Mapping[str, Any]],
    description: str,
    argv: list[str] | None = None,
) -> int:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument(
        "--input", action="append", type=Path, required=True,
        help="Candidate JSONL; repeat for multiple files",
    )
    parser.add_argument(
        "--recipe", type=Path, default=default_recipe_path(expert),
        help="Expert recipe with pinned source revision and license receipt",
    )
    parser.add_argument(
        "--output", type=Path,
        help="Destination expert pack JSONL; parent directory must exist",
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help="Validate and count without creating a pack",
    )
    parser.add_argument(
        "--force", action="store_true",
        help="Replace an existing output pack",
    )
    args = parser.parse_args(argv)
    if not args.dry_run and args.output is None:
        parser.error("--output is required unless --dry-run is set")
    try:
        stats = build_pack(
            expert=expert,
            families=families,
            inputs=args.input,
            recipe=args.recipe,
            output=args.output,
            dry_run=args.dry_run,
            force=args.force,
        )
    except PackError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(stats, sort_keys=True))
    return 0
