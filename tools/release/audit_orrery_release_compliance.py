"""Offline, CPU-only Orrery pre-release contamination, license, attribution, and leak gate.

Read private provenance, pinned UTF-8 JSONL exports and a text-only HF staging
tree. Generate or verify NOTICES.md in the staging tree, or write a private
NOTICES.draft.md in the working directory. Stdout is a public-safe JSON decision.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path, PureWindowsPath
import re
import stat
import unicodedata
from urllib.parse import unquote, urlsplit

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")

SUITES = ("HumanEval", "MBPP", "GSM8K", "MMLU")
N = 13
ALLOWED = frozenset({
    "MIT", "MIT-0", "Apache-2.0", "BSD-2-Clause", "BSD-3-Clause", "0BSD",
    "ISC", "Zlib", "BSL-1.0", "PSF-2.0", "Python-2.0", "PostgreSQL",
    "Unlicense", "CC0-1.0", "CDLA-Permissive-2.0",
})
RELEASE_IDS = {label.casefold() for label in ALLOWED}
WEIGHTS = (".pt", ".safetensors", ".gguf", ".pth", ".ckpt", ".bin")
MAX_TEXT = 32 * 1024 * 1024
MAX_RECORD = 8 * 1024 * 1024
WORD = re.compile(r"\w+")
NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*")
PLACEHOLDER = re.compile(
    r"(?i)^(?:unknown|unspecified|other|tbd|todo|none|null|n/?a|missing|"
    r"pending|unverified|noassertion|see manifest(?:\.json)?|[-?.]+)$"
)

# Only fixed category names may leave the scanner. Never log a matching line,
# filename, value or exception from an untrusted input.
HOST_PATH = re.compile(
    r"""(?ix)
    (?<![a-z0-9]) [a-z]:[\\/] | \bfile:[\\/]+ |
    \\\\+[a-z0-9_.$?-]+[\\/] | (?<![:/\w])//[a-z0-9_.-]+/ |
    (?<![\w./+]) (?: ~[\\/]|/[^/\\\s<>"']+/ ) |
    (?:%USERPROFILE%|%APPDATA%|\$HOME|\$\{HOME\})[\\/]
    """
)
SECRET = re.compile(
    r"""(?ix)
    (?<![\w\u2581-])(?:
      (?:hf_|gh[pousr]_|github_pat_|glpat-|sk-(?:proj-|ant-)?|xox[baprs]-)
      [a-z0-9_-]{10,} | (?:AKIA|ASIA)[a-z0-9]{16} | AIza[a-z0-9_-]{30,} |
      eyJ[a-z0-9_-]{6,}\.[a-z0-9_-]{6,}\.[a-z0-9_-]{6,}
    ) |
    -----BEGIN[ A-Z0-9-]*PRIVATE[ ]KEY----- |
    \bbearer\s+[a-z0-9_+/=.-]{6,} | \bbasic\s+[a-z0-9_+/=-]{16,} |
    \b[a-z][a-z0-9+.-]{1,15}://[^/\s@"']+@ |
    (?<![\w\u2581-])(?:
      (?:[a-z0-9]+[_-]+)*(?:
        api[_-]?key |
        access[_-]?key(?:[_-]?id)? |
        secret[_-]?access[_-]?key |
        private[_-]?key |
        client[_-]?secret |
        secret[_-]?key |
        (?:access|auth|refresh|hf|github|private|api|bearer|session|oauth)[_-]?token
      ) |
      (?:token|secret|password|passwd|pwd|authorization|x-amz-signature|signature)
    )(?![\w-])
    ["']?\s*[:=]\s*
    (?:
      (["'])(?!<[^>\r\n]{1,64}>\1)(?!(?:true|false|null|none)\1)[^\r\n"']{3,}\1 |
      (?![\"'])
      (?!(?:true|false|null|none)(?![\w-]))
      (?![+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:e[+-]?\d+)?(?![\w.-]))
      (?!<[^>\s]{1,64}>)
      [^\s"'&,}\];)]+
    )
    """
)
ESCAPE = re.compile(r"""\\(?:u([0-9a-fA-F]{4})|x([0-9a-fA-F]{2})|(/))""")


def _scan_once(candidate: str, found: set[str]) -> None:
    if HOST_PATH.search(candidate):
        found.add("host_path")
    if SECRET.search(candidate):
        found.add("secret")


def leak_kinds(text: str) -> set[str]:
    """Scan raw and decoded representations, including common JSON/URL escapes."""
    found: set[str] = set()
    for _ in range(3):
        _scan_once(text, found)
        decoded = text
        if "%" in decoded:
            decoded = unquote(decoded)
            _scan_once(decoded, found)
        if "\\" in decoded:
            unescaped = ESCAPE.sub(
                lambda m: "/" if m[3] else chr(int(m[1] or m[2], 16)), decoded
            )
            _scan_once(unescaped, found)
            decoded = unescaped.replace("\\\\", "\\").replace('\\"', '"')
            _scan_once(decoded, found)
        if decoded == text:
            break
        text = decoded
    return found


class Invalid(Exception):
    """A fixed diagnostic code, never input data."""


def require(condition, code: str):
    if not condition:
        raise Invalid(code)


def unique_object(pairs):
    result = {}
    for key, value in pairs:
        require(key not in result, "duplicate_json_key")
        result[key] = value
    return result


def invalid_number(_):
    raise Invalid("invalid_json_number")


def parse_json(raw: str):
    return json.loads(raw, object_pairs_hook=unique_object, parse_constant=invalid_number)


def fields(obj, expected, code):
    require(isinstance(obj, dict) and set(obj) == set(expected), code)


def _is_unc_or_device_path(raw: str) -> bool:
    trimmed = raw.lstrip()
    norm = trimmed.replace("/", "\\")
    return (
        norm.startswith(("\\\\", "\\??\\"))
        or PureWindowsPath(trimmed).drive.startswith("\\\\")
    )


def no_link_chain(path: Path) -> None:
    raw = os.fspath(path)
    require(not _is_unc_or_device_path(raw), "device_or_unc_path")
    abs_raw = os.path.abspath(raw)
    require(not _is_unc_or_device_path(abs_raw), "device_or_unc_path")
    abs_path = Path(abs_raw)
    for candidate in (path, *path.parents, abs_path, *abs_path.parents):
        require(
            not candidate.is_symlink()
            and not (hasattr(candidate, "is_junction") and candidate.is_junction()),
            "linked_input",
        )


def regular(path: Path, *, directory=False):
    no_link_chain(path)
    info = path.lstat()
    require(not (getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT)
            and not stat.S_ISLNK(info.st_mode), "linked_input")
    if directory:
        require(stat.S_ISDIR(info.st_mode), "directory_required")
    else:
        require(stat.S_ISREG(info.st_mode), "non_regular_input")
        require(not path.name.lower().rstrip(" .").endswith(WEIGHTS), "opaque_model")


def read_text(path: Path) -> bytes:
    regular(path)
    with path.open("rb") as stream:
        data = stream.read(MAX_TEXT + 1)
    require(len(data) <= MAX_TEXT, "text_file_too_large")
    require(b"\0" not in data, "binary_input")
    return data


@dataclass(frozen=True)
class Pack:
    key: str
    description: str
    complete: bool


def cells(line: str):
    require(line.startswith("|") and line.endswith("|"), "malformed_table")
    return [s.strip().strip("`") for s in line[1:-1].split("|")]


def inventory(raw: bytes) -> tuple[list[Pack], set[str]]:
    """Parse the actual pack table, preserving distinct occurrences in order."""
    lines = [line.strip() for line in raw.decode("utf-8-sig").splitlines()]
    heading = re.compile(r"^## (?:\d+\.\s+)?Complete Pretokenized Pack Manifest Inventory "
                         r"\((\d+) packs?\)$", re.I)
    matches = [(i, m) for i, line in enumerate(lines) if (m := heading.fullmatch(line))]
    require(len(matches) == 1, "missing_or_duplicate_inventory")
    start, match = matches[0]
    count = int(match[1])
    table = [line for line in lines[start + 1:] if line]
    require(count > 0 and len(table) == count + 2, "inventory_count_mismatch")
    require(cells(table[0]) == ["Pack Name", "Train Tokens", "Val Tokens", "Complete",
                                 "Source / Provenance", "Path"], "inventory_header")
    divider = cells(table[1])
    require(len(divider) == 6 and all(re.fullmatch(":?-+:?", d) for d in divider),
            "inventory_divider")
    seen = Counter()
    packs = []
    for line in table[2:]:
        row = cells(line)
        require(len(row) == 6, "inventory_row")
        name, train, val, complete, source, _private_path = row
        require(NAME.fullmatch(name) and not leak_kinds(name), "unsafe_pack_name")
        require(train and val and complete.lower() in ("true", "false"), "inventory_metadata")
        seen[name] += 1
        key = name if seen[name] == 1 else f"{name}#{seen[name]}"
        packs.append(Pack(key, source, complete.lower() == "true"))
    # Expert mixes in the provenance also reference derived subset names.
    mixes = set()
    for line in lines[:start]:
        if line.startswith("|") and "%" in line.split("|")[1]:
            mix = cells(line)
            require(len(mix) == 4 and NAME.fullmatch(mix[1]) and not leak_kinds(mix[1]),
                    "invalid_mix_reference")
            mixes.add(mix[1])
    return packs, mixes.difference(seen)


# Negative evidence in the private record cannot be erased by a permissive
# sidecar label. Do not infer grant of rights from unstructured prose.
RESTRICTED = re.compile(
    r"(?i)\b(?:[al]?gpl|gfdl|mpl|epl|cddl|sspl|agplv?\d*|lgplv?\d*|gplv?\d*|"
    r"odbl|odc[- ]by|cc[- ]by(?:[- ](?:nc|nd|sa))?|share[- ]?alike|copyleft|"
    r"proprietary|unlicensed|non[- ]?commercial|unknown|noassertion|other|"
    r"openmdw|elastic|all rights reserved)\b"
)
ALLOWED_HINT = re.compile(r"(?<![\w.-])(?:" + "|".join(map(re.escape, sorted(ALLOWED)))
                          + r")(?![\w.-])", re.I)
UPSTREAM = re.compile(r"(?<![\w./-])((?!\d+/\d+\b)[A-Za-z0-9][\w.-]*/[\w][\w.-]*)(?![\w./-])")
SOURCE_GRANT = re.compile(UPSTREAM.pattern + r"\s*\((" + ALLOWED_HINT.pattern + r")", re.I)


def license_issues(pack: Pack):
    issues = []
    if not pack.complete:
        issues.append("incomplete_pack")
    if not pack.description or PLACEHOLDER.fullmatch(pack.description):
        issues.append("missing_provenance")
    if RESTRICTED.search(pack.description):
        issues.append("disallowed_provenance")
    for label in re.findall(r"(?i)\blicen[cs]e\s*[:=]\s*([^\s,;)]+)", pack.description):
        if label not in ALLOWED:
            issues.append("disallowed_provenance")
    issues.extend(sorted(leak_kinds(pack.description)))
    return set(issues)


def visible(value):
    return (isinstance(value, str) and any(c.isalnum() for c in value)
            and not PLACEHOLDER.fullmatch(value.strip())
            and all(c in "\n\t" or unicodedata.category(c)[0] != "C" for c in value))


def pinned_revision(value):
    return (visible(value) and re.fullmatch(r"[\w.+-]+", value)
            and value.lower() not in {"main", "master", "latest", "head"})


def validate_sources(pack, sources):
    require(isinstance(sources, list) and sources, "missing_sources")
    grants = {}
    for src in sources:
        fields(src, ("id", "license", "revision", "url", "attribution"), "source_schema")
        require(all(visible(value) for value in src.values()), "missing_attribution")
        require(not any(leak_kinds(value) for value in src.values()), "unsafe_attribution")
        require(src["license"] in ALLOWED, "license_not_allowed")
        require(re.fullmatch(r"[\w.-]+(?:/[\w.-]+)?", src["id"])
                and src["id"].casefold() not in grants, "invalid_or_duplicate_source")
        require(pinned_revision(src["revision"]), "unpinned_revision")
        url = urlsplit(src["url"])
        require(url.scheme == "https" and url.hostname and "." in url.hostname
                and not (url.username or url.password or url.query or url.fragment)
                and re.fullmatch(r"https://[A-Za-z0-9.-]+(?:/[\w.~%+@/-]*)?", src["url"]),
                "invalid_source_url")
        grants[src["id"].casefold()] = src["license"].lower()
    # Local trajectory descriptions use slashes for tools and PII categories.
    if not pack.description.startswith(("Local ", "Sonder ")):
        require(all(name.casefold() in grants for name in UPSTREAM.findall(pack.description)),
                "missing_named_source")
    require(all(grants.get(name.casefold()) == label.lower()
                for name, label in SOURCE_GRANT.findall(pack.description)), "license_conflict")
    require(all(hint.lower() in grants.values() for hint in ALLOWED_HINT.findall(pack.description)),
            "license_conflict")
    return {src["id"] for src in sources}


def records(base: Path, spec):
    """Read one pinned export once. Counts and hashes are checked on exhaustion."""
    fields(spec, ("file", "sha256", "records"), "export_schema")
    filename = spec["file"]
    require(isinstance(filename, str) and filename.lower().endswith(".jsonl")
            and all(NAME.fullmatch(piece) for piece in filename.split("/")), "export_filename")
    require(type(spec["records"]) is int and spec["records"] > 0
            and isinstance(spec["sha256"], str) and re.fullmatch("[a-f0-9]{64}", spec["sha256"]),
            "export_pin")
    path = base
    for component in filename.split("/")[:-1]:
        path = path / component
        regular(path, directory=True)
    path = base / filename
    regular(path)
    digest = hashlib.sha256()
    count = 0
    with path.open("rb") as stream:
        while line := stream.readline(MAX_RECORD + 1):
            require(len(line) <= MAX_RECORD, "record_too_large")
            digest.update(line)
            count += 1
            record = parse_json(line.decode("utf-8-sig" if count == 1 else "utf-8"))
            require(isinstance(record, dict), "record_schema")
            yield record
    require(count == spec["records"], "record_count_mismatch")
    require(digest.hexdigest() == spec["sha256"], "export_digest_mismatch")


def strings(value):
    if isinstance(value, str):
        yield value
    elif isinstance(value, (dict, list)):
        for child in value.values() if isinstance(value, dict) else value:
            yield from strings(child)


def words(text):
    return [match[0].casefold() for match in WORD.finditer(text)]


class OverlapIndex:
    """Exact word tuples, shared across suites. Never span fields or documents."""

    def __init__(self):
        self.grams = defaultdict(int)
        self.lengths = defaultdict(set)

    def add(self, item, bit):
        require(any(isinstance(item.get(key), str) and WORD.search(item[key])
                    for key in ("prompt", "text", "question", "instruction", "problem")),
                "missing_benchmark_prompt")
        longest = []
        for field in strings(item):
            tokens = words(field)
            if len(tokens) > len(longest):
                longest = tokens
            for i in range(len(tokens) - N + 1):
                self.insert(tuple(tokens[i:i + N]), bit)
        if len(longest) < N:
            require(len(longest) >= 3, "unscorable_benchmark")
            self.insert(tuple(longest), bit)
            return True
        return False

    def insert(self, gram, bit):
        self.lengths[gram[:2]].add(len(gram))
        self.grams[gram] |= bit

    def match(self, text):
        tokens = words(text)
        require(tokens, "empty_training_text")
        hits = 0
        for i in range(len(tokens) - 1):
            prefix = (tokens[i], tokens[i + 1])
            for size in self.lengths.get(prefix, ()):
                if i + size <= len(tokens):
                    hits |= self.grams.get(tuple(tokens[i:i + size]), 0)
        return hits


def benchmarks(base, specs, report):
    fields(specs, SUITES, "four_benchmarks_required")
    require(all(isinstance(spec, dict) and isinstance(spec.get("sha256"), str)
                for spec in specs.values()), "export_schema")
    require(len({spec["sha256"] for spec in specs.values()}) == len(SUITES),
            "duplicate_benchmark_export")
    index = OverlapIndex()
    for pos, suite in enumerate(SUITES):
        stats = {"records": 0, "short_records": 0, "overlap_documents": 0}
        spec = specs[suite].copy()
        require(pinned_revision(spec.pop("revision", None))
                and spec.pop("split", None) in ("test", "all"), "benchmark_scope")
        for item in records(base, spec):
            stats["short_records"] += int(index.add(item, 1 << pos))
            stats["records"] += 1
        report["benchmarks"][suite] = stats
    return index


def check_corpus(base, entry, source_ids, index, row, report):
    files = entry["corpus"]
    require(isinstance(files, list) and files, "missing_corpus")
    observed = set()
    for spec in files:
        for record in records(base, spec):
            fields(record, ("source", "text"), "corpus_schema")
            require(isinstance(record["source"], str) and record["source"] in source_ids,
                    "uncredited_training_source")
            observed.add(record["source"])
            require(isinstance(record["text"], str), "corpus_text_required")
            leaks = leak_kinds(record["text"])
            require("secret" not in leaks, "training_secret")
            require("host_path" not in leaks, "training_host_path")
            hits = index.match(record["text"])
            report["training_documents"] += 1
            for pos, suite in enumerate(SUITES):
                if hits & (1 << pos):
                    stats = report["benchmarks"][suite]
                    stats["overlap_documents"] += 1
                    stats.setdefault("first_overlap_row", row)
    require(observed == source_ids, "source_without_corpus")


def verify_evidence(path, approved_digest, packs, aliases, report):
    raw = read_text(path)
    require(approved_digest, "missing_evidence_approval")
    require(hashlib.sha256(raw).hexdigest() == approved_digest, "unapproved_evidence")
    evidence = parse_json(raw.decode("utf-8-sig"))
    fields(evidence, ("provenance_sha256", "packs", "aliases", "benchmarks"), "evidence_schema")
    require(evidence["provenance_sha256"] == report["provenance_sha256"], "provenance_mismatch")
    entries = evidence["packs"]
    fields(entries, [pack.key for pack in packs], "inventory_coverage")
    fields(evidence["aliases"], aliases, "mix_coverage")
    require(all(isinstance(key, str) and key in entries for key in evidence["aliases"].values()),
            "unknown_mix_target")
    # Check metadata before reading any potentially very large training exports.
    credits = {}
    for row, pack in enumerate(packs, 1):
        entry = entries[pack.key]
        try:
            fields(entry, ("sources", "corpus"), "pack_schema")
            credits[pack.key] = validate_sources(pack, entry["sources"])
        except Invalid as exc:
            report["errors"].append({"row": row, "code": str(exc)})
    report["credited_rows"] = len(credits)
    if len(credits) != len(packs):
        return None
    index = benchmarks(path.parent, evidence["benchmarks"], report)
    for row, pack in enumerate(packs, 1):
        try:
            check_corpus(path.parent, entries[pack.key], credits[pack.key], index, row, report)
        except Invalid as exc:
            report["errors"].append({"row": row, "code": str(exc)})
            continue
        report["verified_corpus_rows"] += 1
    if any(stats["overlap_documents"] for stats in report["benchmarks"].values()):
        report["errors"].append({"code": "benchmark_overlap"})
    return evidence


def check_spdx(text):
    for label in re.findall(r"(?im)\bSPDX-License-Identifier:[ \t]*([^\r\n]*)", text):
        require(label.strip().casefold() in RELEASE_IDS, "release_license_not_allowed")


def check_declared_licenses(value):
    """Reject disallowed or ambiguous license metadata in staged JSON."""
    if isinstance(value, dict):
        for key, item in value.items():
            if key.lower() in ("license", "licence", "spdx-license-identifier"):
                require(isinstance(item, str) and item.casefold() in RELEASE_IDS,
                        "release_license_not_allowed")
            else:
                check_declared_licenses(item)
    elif isinstance(value, list):
        for item in value:
            check_declared_licenses(item)


def scan_release(root, report):
    """Scan every filename and UTF-8 file, including dotfiles and extensionless text."""
    regular(root, directory=True)
    stack = [root]
    total_bytes = 0
    while stack:
        for path in sorted(stack.pop().iterdir()):
            kinds = leak_kinds(path.name)
            if path.name.lower().startswith((".env", ".netrc", "id_rsa", "id_ed25519")):
                kinds.add("sensitive_filename")
            if path.name.casefold() == "notices.draft.md":
                kinds.add("draft_in_release")
            if stat.S_ISDIR(path.lstat().st_mode):
                regular(path, directory=True)
                stack.append(path)
            else:
                data = read_text(path)
                text = data.decode("utf-8-sig")
                kinds.update(leak_kinds(text))
                if path.suffix.lower() == ".json":
                    # JSON decoding also exposes escaped keys and string values.
                    parsed = parse_json(text)
                    check_declared_licenses(parsed)
                    kinds.update(leak_kinds(json.dumps(parsed, ensure_ascii=False)))
                elif path.name.casefold() == "readme.md" and text.startswith("---"):
                    header = text.splitlines()[1:]
                    for line in header:
                        if line.strip() == "---":
                            break
                        key, sep, value = line.partition(":")
                        if sep and key.strip().strip("\"'").lower() in ("license", "licence"):
                            require(value.strip().strip("\"'").casefold() in RELEASE_IDS,
                                    "release_license_not_allowed")
                check_spdx(text)
                report["release_files"] += 1
                if path != root / "NOTICES.md":
                    total_bytes += len(text.strip())
            for kind in sorted(kinds):
                report["errors"].append({"code": kind, "entry": report["release_entries"] + 1})
            report["release_entries"] += 1
    require(total_bytes, "empty_release")


def render_notices(packs, aliases, evidence, digest):
    """Render from projected public fields only. Never copy the private Path column."""
    lines = ["# Orrery-MoE training data notices", ""]
    if evidence is None:
        lines.extend(["**DRAFT — UNVERIFIED. DO NOT PUBLISH.**",
                      "Source credits, rights and corpus checks remain unresolved.", ""])
    lines.extend([f"Provenance SHA-256 {digest}", "", f"Inventory rows — {len(packs)}", ""])
    for row, pack in enumerate(packs, 1):
        lines.extend([f"## {row}. `{pack.key}`", ""])
        if evidence is None:
            description = pack.description
            if leak_kinds(description) or not visible(description):
                description = "[withheld or missing]"
            lines.extend([f"    {description}", ""])
            if license_issues(pack):
                lines.extend(["**Review required.**", ""])
            continue
        for src in evidence["packs"][pack.key]["sources"]:
            lines.extend([f"### `{src['id']}`", "",
                          f"Revision `{src['revision']}`  ",
                          f"License `{src['license']}`  ",
                          f"Source <{src['url']}>", ""])
            lines.extend("    " + line for line in src["attribution"].split("\n"))
            lines.append("")
    if aliases:
        lines.extend(["## Expert mix references", ""])
        for alias in sorted(aliases):
            target = evidence["aliases"][alias] if evidence else "unresolved"
            lines.append(f"- `{alias}` → `{target}`")
    output = "\n".join(lines).rstrip("\n") + "\n"
    require(not leak_kinds(output), "unsafe_notice_output")
    if evidence is not None:
        check_spdx(output)
    return output.encode("utf-8")


def write_notice(output: Path, content: bytes, allowed_dir: Path | None = None):
    """Read back the exact staged file. Never overwrite an existing notice."""
    target_dir = output.parent if allowed_dir is None else allowed_dir
    regular(target_dir, directory=True)
    no_link_chain(output)
    require(
        output.parent.resolve() == target_dir.resolve()
        and output.resolve().is_relative_to(target_dir.resolve()),
        "output_outside_workspace",
    )
    require(len(content) <= MAX_TEXT, "notice_too_large")
    try:
        stream = output.open("xb")
    except FileExistsError:
        created = False
    else:
        with stream:
            stream.write(content)
        created = True
    require(read_text(output) == content, "existing_notice_differs")
    return created


def audit(provenance: Path, evidence: Path | None, release_dir: Path | None,
          draft=False, *, approved_digest=None):
    report = {
        "decision": "BLOCK", "errors": [], "ngram": N, "benchmarks": {},
        "training_documents": 0, "verified_corpus_rows": 0, "credited_rows": 0,
        "release_files": 0, "release_entries": 0, "notice_written": False,
    }
    errors = report["errors"]

    def check(stage, action, *args):
        try:
            return action(*args)
        except Invalid as exc:
            code = str(exc)
        except (OSError, ValueError, RecursionError, OverflowError):
            code = "unreadable_or_malformed_input"
        errors.append({"stage": stage, "code": code})
        return None

    raw = check("provenance", read_text, provenance)
    parsed = check("provenance", inventory, raw) if raw is not None else None
    validated = None
    if parsed is not None:
        packs, aliases = parsed
        report.update(provenance_sha256=hashlib.sha256(raw).hexdigest(),
                      inventory_rows=len(packs), mix_aliases=len(aliases),
                      duplicate_rows=sum("#" in pack.key for pack in packs),
                      manifest_references=sum("see manifest.json" in pack.description.lower()
                                              for pack in packs))
        for row, pack in enumerate(packs, 1):
            errors.extend({"code": issue, "row": row} for issue in sorted(license_issues(pack)))
        if evidence is None:
            errors.append({"code": "missing_evidence"})
        else:
            validated = check("evidence", verify_evidence, evidence, approved_digest,
                              packs, aliases, report)
    if release_dir is None:
        errors.append({"code": "missing_release_tree"})
    else:
        check("release", scan_release, release_dir, report)
    if draft:
        errors.append({"code": "draft_only"})
    if parsed is not None and (draft or not errors):
        content = check("notices", render_notices, packs, aliases, None if draft else validated,
                        report["provenance_sha256"])
        if content is not None:
            target_dir = Path.cwd() if draft else release_dir
            output = Path("NOTICES.draft.md") if draft else release_dir / "NOTICES.md"
            created = check("notices", write_notice, output, content, target_dir)
            if created is not None:
                report["notice_written"] = created
                report["notice_sha256"] = hashlib.sha256(content).hexdigest()
                if created and not draft:
                    report["release_entries"] += 1
                    report["release_files"] += 1
    if not errors:
        report["decision"] = "PASS"
    return report


class SafeParser(argparse.ArgumentParser):
    def error(self, message):
        self.exit(2, "Invalid arguments. See --help.\n")


def main(argv=None):
    parser = SafeParser(prog="audit_orrery_release_compliance.py", description=__doc__,
                        allow_abbrev=False)
    parser.add_argument("--provenance", type=Path, default=Path("ORRERY_FULL_DATA_PROVENANCE.md"),
                        help="private Orrery Markdown inventory")
    parser.add_argument("--evidence", type=Path, help="pinned credits, benchmarks and corpus JSON")
    parser.add_argument("--approved-evidence-sha256", help="independently approved evidence digest")
    parser.add_argument("--release-dir", type=Path, help="UTF-8 HF staging tree directory")
    parser.add_argument("--draft", action="store_true",
                        help="write an unverified inventory draft only, always block release")
    args = parser.parse_args(argv)
    report = audit(args.provenance, args.evidence, args.release_dir, args.draft,
                   approved_digest=args.approved_evidence_sha256)
    print(json.dumps(report, sort_keys=True))
    return 0 if report["decision"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
