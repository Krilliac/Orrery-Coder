"""Bounded, CPU-only JSONL admission and pack writing for E13-E15.

Input is reviewed, human-authored document JSONL. This module does not
download sources, tokenize text, or claim to prove upstream review attestations.
"""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import ipaddress
import json
import math
import os
from pathlib import Path
import re
import shutil
import stat
import sys
import unicodedata
from typing import Any, Callable
from urllib.parse import urlsplit
from uuid import uuid4


# This packer has no accelerator code; keep any indirect imports CPU-only too.
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"


MAX_RECORD_BYTES = 8 * 1024 * 1024
MAX_TEXT_CHARS = 4 * 1024 * 1024
REQUIRED_FIELDS = frozenset(
    "family source_id revision doc_id group_id url license license_url notice "
    "notice_sha256 attribution provenance text num_tokens pii_redactions checks".split()
)
REQUIRED_CHECKS = frozenset(
    "rights_and_training_terms human_origin no_unlicensed_embeds pii_and_secrets "
    "topic_and_quality heldout_24_clean dedup_and_split".split()
)
LICENSES = frozenset(
    {"CC-BY-4.0", "CC0-1.0", "MIT", "Apache-2.0", "BSD-2-Clause", "BSD-3-Clause", "ISC"}
)
FORBIDDEN_WEIGHT_SUFFIXES = frozenset({
    ".pt", ".pth", ".safetensors", ".gguf", ".bin", ".onnx", ".ckpt",
    ".pkl", ".pickle", ".npy", ".npz", ".dll", ".so", ".exe",
})
_FILE_ATTRIBUTE_REPARSE_POINT = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x0400)
_SHA256 = re.compile(r"[0-9a-f]{64}\Z")
_REVISION = re.compile(r"(?:[0-9a-f]{40}|[0-9a-f]{64})\Z")
_EMAIL = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_SECRET_PATTERNS = (
    re.compile(r"-----BEGIN (?:[A-Z0-9 ]{1,40} )?PRIVATE KEY(?: BLOCK)?-----", re.I),
    re.compile(r"\b(?:AKIA|ASIA)[A-Z0-9]{16}\b"),
    re.compile(r"\b(?:hf_[A-Za-z0-9]{20,}|gh[pousr]_[A-Za-z0-9_]{20,}|github_pat_[A-Za-z0-9_]{20,})\b"),
    re.compile(r"\b(?:glpat-[A-Za-z0-9_-]{20,}|xox[baprs]-[A-Za-z0-9-]{10,}|AIza[A-Za-z0-9_-]{35})\b"),
    re.compile(r"\bsk-[A-Za-z0-9_-]{20,}\b"),
    re.compile(r"https?://[^/\s:@]+:[^/\s@]+@", re.I),
    re.compile(r"\bBearer\s+[A-Za-z0-9._+/=-]{12,}", re.I),
    re.compile(
        r"[?&;](?:token|access[_-]?token|auth[_-]?token|api[_-]?key|secret|password|client[_-]?secret)=[^\s&#;]{8,}",
        re.I,
    ),
    re.compile(
        r"""(?:^|[^A-Za-z0-9_])['"]?(?:[A-Za-z0-9_]{1,64}[_-])?(?:aws_secret_access_key|db_password|client[_-]?secret|api[_-]?key|secret[_-]?key|secret[_-]?access[_-]?key|(?:access|auth|refresh|session)[_-]?token|password|passwd|secret|authorization)['"]?\s*[:=]\s*['"]?[^\s"',;}{]{8,}""",
        re.I,
    ),
)
_PRIVATE_PATH_RE = re.compile(
    r"(?:(?<![A-Za-z0-9])[A-Za-z]:[\\/]"
    r"|\\\\[A-Za-z0-9_.-]+\\[A-Za-z0-9_.$+-]+"
    r"|(?:(?<![A-Za-z0-9_./-])|(?<=/mnt/[A-Za-z])|(?<=/var))/(?:home|Users|users|root)/[A-Za-z0-9_.-]+"
    r"|\bfile://)"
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
_FORBIDDEN_TERMS = re.compile(
    r"\b(?:A?GPL(?:v?[- ]?\d+(?:\.\d+)?)?|LGPL(?:v?[- ]?\d+(?:\.\d+)?)?|MPL(?:-\d+(?:\.\d+)?)?|"
    r"EPL(?:-\d+(?:\.\d+)?)?|CC[- ]BY[- ](?:SA|NC|ND)(?:[- ](?:SA|NC|ND))?|"
    r"GNU (?:Affero |Lesser )?General Public License|share[- ]?alike|"
    r"non[- ]?commercial|no[- ]?derivatives|all rights reserved|"
    r"no[- ](?:AI |model )?training)\b",
    re.I,
)


class PackError(ValueError):
    """An input or output preflight failure without untrusted row contents."""


def require(condition: bool, reason: str) -> None:
    if not condition:
        raise PackError(reason)


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in pairs:
        require(key not in out, "duplicate_json_key")
        out[key] = value
    return out


def _reject_constant(_value: str) -> None:
    raise PackError("nonfinite_json_number")


def parse_json_strict(raw: bytes | str) -> Any:
    """Parse one JSON value, rejecting duplicate keys and nonfinite numbers."""
    try:
        if isinstance(raw, bytes):
            raw = raw.decode("utf-8")
        return json.loads(raw, object_pairs_hook=_unique_object, parse_constant=_reject_constant)
    except PackError:
        raise
    except (UnicodeError, ValueError, RecursionError):
        raise PackError("invalid_json") from None


def _scan_strings(value: Any) -> None:
    stack = [value]
    nodes = 0
    while stack:
        item = stack.pop()
        nodes += 1
        require(nodes <= 100_000, "record_too_complex")
        if isinstance(item, dict):
            for key, child in item.items():
                if isinstance(key, str):
                    normalized_key = "".join(
                        ch for ch in unicodedata.normalize("NFKC", key).casefold()
                        if ch.isascii() and ch.isalnum()
                    )
                    if (
                        normalized_key in _SENSITIVE_KEYS
                        or normalized_key.endswith(_SENSITIVE_KEY_SUFFIXES)
                    ) and child not in (None, "", False):
                        raise PackError("secret_pattern")
                stack.append(key)
                stack.append(child)
        elif isinstance(item, list):
            stack.extend(item)
        elif isinstance(item, str):
            text = unicodedata.normalize("NFKC", item)
            for pattern in _SECRET_PATTERNS:
                require(not pattern.search(text), "secret_pattern")
            require(not _EMAIL.search(text), "contact_identifier")
            require(not _PRIVATE_PATH_RE.search(text), "private_path")
            require(not _FORBIDDEN_TERMS.search(text), "restricted_terms")
        elif isinstance(item, float):
            require(math.isfinite(item), "nonfinite_json_number")


def _check_https(url: str) -> None:
    try:
        parsed = urlsplit(url)
        host = parsed.hostname
        valid = (
            parsed.scheme == "https"
            and bool(host)
            and not parsed.username
            and not parsed.password
            and not parsed.query
            and not parsed.fragment
            and not re.search(r"[\s\\]", url)
        )
        if host:
            valid = valid and host.lower() not in {"localhost", "localhost.localdomain"}
            valid = valid and not host.lower().endswith((".local", ".internal"))
            try:
                valid = valid and ipaddress.ip_address(host).is_global
            except ValueError:
                pass
    except ValueError:
        valid = False
    require(bool(valid), "invalid_evidence_url")


def _license_url_matches(license_id: str, url: str) -> bool:
    p = urlsplit(url)
    path = p.path.rstrip("/")
    if p.hostname == "spdx.org" and path == f"/licenses/{license_id}.html":
        return True
    cc = {
        "CC-BY-4.0": "/licenses/by/4.0",
        "CC0-1.0": "/publicdomain/zero/1.0",
    }
    return p.hostname == "creativecommons.org" and cc.get(license_id) == path


def validate_common(row: Any, expert: str, families: tuple[str, ...]) -> None:
    require(isinstance(row, dict), "row_not_object")
    require(REQUIRED_FIELDS <= row.keys(), "missing_common_field")
    require(row["family"] in families, "unknown_family")
    for key in (
        "source_id", "revision", "doc_id", "group_id", "url", "license", "license_url",
        "notice", "notice_sha256", "attribution", "provenance", "text",
    ):
        require(isinstance(row[key], str) and bool(row[key].strip()), "invalid_common_field")
    for key in ("source_id", "doc_id", "group_id"):
        require(len(row[key]) <= 200 and "\n" not in row[key] and "\r" not in row[key], "invalid_identifier")
    require(bool(_REVISION.fullmatch(row["revision"])), "unpinned_revision")
    require(row["provenance"] == "human", "nonhuman_provenance")
    require(row["license"] in LICENSES, "license_not_permitted")
    _check_https(row["url"])
    _check_https(row["license_url"])
    require(_license_url_matches(row["license"], row["license_url"]), "license_url_mismatch")
    require(len(row["notice"]) <= 65536, "notice_too_large")
    require(bool(_SHA256.fullmatch(row["notice_sha256"])), "invalid_notice_digest")
    require(hashlib.sha256(row["notice"].encode("utf-8")).hexdigest() == row["notice_sha256"], "notice_digest_mismatch")
    require(len(row["text"]) <= MAX_TEXT_CHARS, "text_too_large")
    require(type(row["num_tokens"]) is int and 0 < row["num_tokens"] <= 16384, "invalid_token_count")
    require(type(row["pii_redactions"]) is int and row["pii_redactions"] >= 0, "invalid_pii_count")
    checks = row["checks"]
    require(isinstance(checks, dict) and REQUIRED_CHECKS <= checks.keys(), "missing_review_checks")
    require(all(value is True for value in checks.values()), "failed_review_check")
    _scan_strings(row)


def split_for(group_id: str) -> str:
    value = int.from_bytes(hashlib.sha256(group_id.encode("utf-8")).digest()[:8], "big")
    return "validation" if value % 100 == 0 else "train"


def _iter_lines(path: Path):
    with path.open("rb") as stream:
        while True:
            raw = stream.readline(MAX_RECORD_BYTES + 1)
            if not raw:
                break
            if len(raw) > MAX_RECORD_BYTES:
                while raw and not raw.endswith(b"\n"):
                    raw = stream.readline(MAX_RECORD_BYTES + 1)
                yield None
            else:
                yield raw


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


def _preflight_path_chain(path: Path, *, reason: str) -> Path:
    """Reject traversal, weight suffixes, symlinks, and Windows junctions before resolve()."""
    require(".." not in path.parts, reason)
    require(not any(s.lower() in FORBIDDEN_WEIGHT_SUFFIXES for s in path.suffixes), reason)
    abs_path = path.absolute()
    for cur in (abs_path, *abs_path.parents):
        require(not _is_link_or_reparse(cur), reason)
    return abs_path


def _preflight_inputs(inputs: list[str]) -> list[Path]:
    paths: list[Path] = []
    for name in inputs:
        p = Path(name)
        abs_p = _preflight_path_chain(p, reason="input_must_be_regular_jsonl")
        require(abs_p.suffix.lower() == ".jsonl", "input_must_be_regular_jsonl")
        try:
            st = os.lstat(abs_p)
        except OSError:
            raise PackError("input_must_be_regular_jsonl") from None
        require(
            stat.S_ISREG(st.st_mode)
            and not stat.S_ISLNK(st.st_mode)
            and not bool(getattr(st, "st_file_attributes", 0) & _FILE_ATTRIBUTE_REPARSE_POINT),
            "input_must_be_regular_jsonl",
        )
        resolved = abs_p.resolve()
        require(
            not any(s.lower() in FORBIDDEN_WEIGHT_SUFFIXES for s in resolved.suffixes),
            "input_must_be_regular_jsonl",
        )
        paths.append(resolved)
    require(len(set(paths)) == len(paths), "duplicate_input")
    return paths


def _write_manifest(stage: Path, expert: str, families: tuple[str, ...], counts: Counter,
                    hashes: dict[tuple[str, str], Any], seen: int, reasons: Counter) -> None:
    files = []
    for family in families:
        for split in ("train", "validation"):
            files.append({
                "path": f"{family}/{split}.jsonl",
                "records": counts[(family, split)],
                "sha256": hashes[(family, split)].hexdigest(),
            })
    manifest = {
        "schema": "orrery-reviewed-jsonl-pack-v1",
        "expert": expert,
        "seen": seen,
        "accepted": sum(counts.values()),
        "rejected": sum(reasons.values()),
        "rejection_reasons": dict(sorted(reasons.items())),
        "files": files,
        "limitations": [
            "Review flags, token counts, and source rights require independent upstream evidence.",
            "These JSONL packs are not tokenized training shards.",
        ],
    }
    (stage / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8"
    )


def run_packer(*, expert: str, families: tuple[str, ...], validator: Callable[[dict], None],
               argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=f"Stream reviewed {expert} JSONL into family packs")
    parser.add_argument("--input", action="append", required=True, metavar="FILE.jsonl",
                        help="Repeat for multiple reviewed JSONL inputs")
    parser.add_argument("--output-dir", help="New directory for pack JSONL and manifest")
    parser.add_argument("--dry-run", action="store_true", help="Validate and count; write no files")
    parser.add_argument("--fail-on-reject", action="store_true",
                        help="Abort without publishing a pack if any row is rejected")
    args = parser.parse_args(argv)
    stage: Path | None = None
    try:
        inputs = _preflight_inputs(args.input)
        require(args.dry_run or bool(args.output_dir), "output_dir_required")
        output: Path | None = None
        if args.output_dir:
            abs_out = _preflight_path_chain(Path(args.output_dir), reason="unsafe_output_path")
            output = abs_out.resolve()
            require(
                not any(s.lower() in FORBIDDEN_WEIGHT_SUFFIXES for s in output.suffixes),
                "unsafe_output_path",
            )
        if output is not None and not args.dry_run:
            require(not output.exists() and not _is_link_or_reparse(output), "output_dir_exists")
            require(output not in inputs, "output_is_input")
            output.parent.mkdir(parents=True, exist_ok=True)
            for cur in (output.parent, *output.parent.parents):
                require(not _is_link_or_reparse(cur), "unsafe_output_path")
            stage = output.parent / f".{output.name}.stage-{uuid4().hex}"
            stage.mkdir()
        seen = 0
        reasons: Counter = Counter()
        counts: Counter = Counter()
        hashes = {(f, s): hashlib.sha256() for f in families for s in ("train", "validation")}
        writers = {}
        try:
            if stage is not None:
                for family in families:
                    (stage / family).mkdir()
                    for split in ("train", "validation"):
                        writers[(family, split)] = (stage / family / f"{split}.jsonl").open("wb")
            for input_path in inputs:
                for raw in _iter_lines(input_path):
                    seen += 1
                    try:
                        require(raw is not None, "record_too_large")
                        row = parse_json_strict(raw)
                        validate_common(row, expert, families)
                        validator(row)
                        split = split_for(row["group_id"])
                        key = (row["family"], split)
                        rendered = (json.dumps(row, ensure_ascii=False, sort_keys=True,
                                               separators=(",", ":"), allow_nan=False) + "\n").encode("utf-8")
                        counts[key] += 1
                        hashes[key].update(rendered)
                        if stage is not None:
                            writers[key].write(rendered)
                    except (PackError, TypeError, ValueError, OverflowError, RecursionError) as exc:
                        reason = str(exc) if isinstance(exc, PackError) else "invalid_record"
                        reasons[reason] += 1
        finally:
            for stream in writers.values():
                stream.close()
        require(not args.fail_on_reject or not reasons, "rows_rejected")
        require(args.dry_run or bool(sum(counts.values())), "no_accepted_records")
        if stage is not None:
            _write_manifest(stage, expert, families, counts, hashes, seen, reasons)
            os.replace(stage, output)
            stage = None
        print(json.dumps({"expert": expert, "seen": seen, "accepted": sum(counts.values()),
                          "rejected": sum(reasons.values()), "rejection_reasons": dict(sorted(reasons.items())),
                          "dry_run": args.dry_run}, sort_keys=True))
        return 0
    except (PackError, OSError) as exc:
        print(f"packer_error: {exc}", file=sys.stderr)
        return 2
    finally:
        if stage is not None and output is not None and stage.is_dir() and not stage.is_symlink():
            # Only this invocation's UUID-named sibling of the requested output is removed.
            if stage.resolve().parent == output.parent.resolve() and stage.name.startswith(f".{output.name}.stage-"):
                shutil.rmtree(stage)
