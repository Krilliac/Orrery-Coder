"""Stream reviewed Wave 4 JSONL into private, per-family E28–E31 candidate packs.

No network, execution of input text, or training. Without inputs --dry-run prints
the plan. With inputs it runs admission and optional literal tokenization without
publishing a pack. Run with --help for the review contract and output layout.
"""

from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import argparse
from collections import Counter
from contextlib import ExitStack, closing, contextmanager
from dataclasses import dataclass
from functools import lru_cache
import fnmatch
import gzip
import hashlib
import json
import math
from pathlib import Path
import re
import shutil
import sqlite3
import stat
import struct
import sys
import unicodedata
from urllib.parse import unquote, urlsplit
from uuid import uuid4
import zlib

LANE = Path(__file__).resolve().parent
WAVE4_CONFIGS_DIR = LANE / "configs" / "wave4_e24_e31"
DEFAULT_BUILDERS_DIR = WAVE4_CONFIGS_DIR / "builders"
MAX_LINE = 2 * 1024 * 1024
# Keep the same JSON nesting bound as orrery.cplm_turnkey, before recursive decoding.
MAX_JSON_DEPTH = 256
_JSON_STRUCTURE = re.compile(r'["\\{}\[\]]')
TOKENIZER_SHA256 = "4fd99c5408976bba5de83b7ad31ea21c2fecdf97e0e82b9916ebf497899166ba"
SHARD_TOKENS = 64_000_000
FORBIDDEN_WEIGHT_SUFFIXES = frozenset({
    ".pt", ".pth", ".safetensors", ".gguf", ".bin", ".onnx", ".ckpt",
    ".pkl", ".pickle", ".npy", ".npz", ".dll", ".so", ".exe",
})
_FILE_ATTRIBUTE_REPARSE_POINT = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x0400)
EXPERTS = {
    "e28": "Medicine & Life Sciences",
    "e29": "Humanities, History & Tutoring",
    "e30": "Statistics & Data Science",
    "e31": "Verification & Self-Correction",
}


@dataclass(frozen=True)
class Source:
    licenses: tuple[str, ...]
    hosts: tuple[str, ...]
    repo: str = ""
    revision: str = ""
    notice_file: str = ""
    include: tuple[str, ...] = ()
    exclude: tuple[str, ...] = ()

    def blob(self, revision, path):
        return f"https://github.com/{self.repo}/blob/{revision}/{path}"


# Frozen projection of tools/corpus/configs/wave4_e24_e31/builders/e28..e31_builder.json.
# A snapshot hash supplied in a document is never by itself a trusted pin.
BY = "CC-BY-4.0"
CC0 = "CC0-1.0"
BSD = "BSD-3-Clause"
SOURCES = {
    "pmc_oa": Source((BY, CC0), ("pmc.ncbi.nlm.nih.gov", "www.ncbi.nlm.nih.gov", "doi.org")),
    "plos": Source((BY,), ("plos.org", "journals.plos.org", "doi.org")),
    "ebi_training": Source((BY,), ("ebi.ac.uk", "www.ebi.ac.uk")),
    "open_book_history": Source(
        (BY,), ("www.openbookpublishers.com", "books.openbookpublishers.com", "doi.org")
    ),
    "open_book_philosophy": Source(
        (BY,), ("www.openbookpublishers.com", "books.openbookpublishers.com", "doi.org")
    ),
    "programming_historian": Source((BY,), ("programminghistorian.org",)),
    "smithsonian": Source((CC0,), ("si.edu", "www.si.edu", "collections.si.edu", "edan.si.edu", "n2t.net")),
    "statsmodels": Source(
        (BSD,),
        ("github.com",),
        "statsmodels/statsmodels",
        "32fbed496782bde11235eba0d293ccf43887d1f5",
        "LICENSE.txt",
        ("statsmodels/**/*.py", "docs/**/*.rst", "examples/**/*.py"),
        ("statsmodels/**/tests/results/**", "**/datasets/**"),
    ),
    "sklearn": Source(
        (BSD,),
        ("github.com",),
        "scikit-learn/scikit-learn",
        "af6b2ded95bc87cde6f62a328260deaf922dcd43",
        "COPYING",
        ("sklearn/**/*.py", "doc/**/*.rst", "examples/**/*.py"),
        ("sklearn/**/tests/data/**", "**/datasets/**"),
    ),
    "sympy": Source(
        (BSD,),
        ("github.com",),
        "sympy/sympy",
        "81f462d5af0068abe0afc91b503134f3e0f4dbf1",
        "LICENSE",
        ("sympy/stats/**/*.py", "sympy/**/tests/**/*.py", "doc/**/*.rst"),
        ("sympy/crypto/**", "**/test_external/**"),
    ),
    "pytest": Source(
        ("MIT",),
        ("github.com",),
        "pytest-dev/pytest",
        "9ccaf9df2ba287d92b4e25588ec7dbe7e1d34ebc",
        "LICENSE",
        ("src/**/*.py", "testing/**/*.py", "doc/**/*.rst"),
        ("testing/**/data/**",),
    ),
    "proptest": Source(
        ("MIT",),
        ("github.com",),
        "proptest-rs/proptest",
        "16f810ab7d8d492ab61b5e868bf1dd413734382f",
        "LICENSE-MIT",
        ("proptest/src/**/*.rs", "proptest/tests/**/*.rs"),
        ("**/fixtures/**",),
    ),
}


@dataclass(frozen=True)
class Family:
    weight_millionths: int
    sources: tuple[str, ...]
    terms: tuple[str, ...]
    kind: str = "text"
    extensions: tuple[str, ...] = ()

    def loader(self):
        if self.kind == "code":
            return {"fim_rate": 0.25, "fim_spm_rate": 0.5, "fim_mode": "random", "loss_mask_sidecar": ""}
        return {"fim_rate": 0.0, "loss_mask_sidecar": "lossmask" if self.kind == "paired" else ""}


MED = ("pmc_oa", "plos", "ebi_training")
STATS = ("statsmodels", "sklearn", "sympy")
PY_DOC = (".py", ".rst")
FIX = (".py", ".rs", ".rst")
FAMILIES = {
    "e28_clinical_literature": Family(300000, MED[:2], ("clinical", "trial", "patient cohort")),
    "e28_pharmacology": Family(200000, MED, ("pharmacolog", "drug", "receptor")),
    "e28_genomics": Family(180000, MED, ("genom", "gene", "variant")),
    "e28_bioinformatics": Family(170000, MED, ("bioinformatic", "sequence", "alignment")),
    "e28_medical_education": Family(150000, ("ebi_training", "pmc_oa"), ("biology", "clinical", "training")),
    "e29_world_history": Family(
        350000, ("open_book_history", "programming_historian"), ("history", "century", "empire")
    ),
    "e29_philosophy": Family(200000, ("open_book_philosophy",), ("philosoph", "ethics", "argument")),
    "e29_tutoring": Family(
        250000, ("programming_historian", "open_book_philosophy"), ("lesson", "learn", "explain")
    ),
    "e29_cultural_metadata": Family(200000, ("smithsonian",), ()),
    "e30_statistical_models": Family(
        300000, STATS, ("regression", "confidence interval", "model.fit", "statistic"), "code", PY_DOC
    ),
    "e30_causal_inference": Family(
        200000, STATS[:2], ("causal", "treatment", "counterfactual", "instrumental"), "code", PY_DOC
    ),
    "e30_data_pipelines": Family(
        250000, STATS[:2], ("pipeline", "cross_validation", "dataframe", "preprocess"), "code", PY_DOC
    ),
    "e30_probability": Family(
        250000,
        ("sympy", "statsmodels"),
        ("probability", "distribution", "random variable", "stats"),
        "code",
        PY_DOC,
    ),
    "e31_regression_assertions": Family(
        300000, ("pytest", "sympy"), ("assert", "regression", "raises"), "code", PY_DOC
    ),
    "e31_property_tests": Family(
        250000,
        ("proptest", "pytest"),
        ("proptest", "property", "given", "assert"),
        "code",
        (".rs", ".py", ".rst"),
    ),
    "e31_fix_pairs": Family(250000, ("pytest", "proptest", "sympy"), (), "paired", FIX),
    "e31_review_guidance": Family(
        200000, ("pytest", "sympy"), ("debug", "review", "error", "test"), "text", (".rst",)
    ),
}

BASE_FIELDS = frozenset([
    "family",
    "source_id",
    "revision",
    "doc_id",
    "group_id",
    "url",
    "raw_license",
    "license",
    "license_url",
    "notice_sha256",
    "attribution",
    "provenance",
    "text",
    "num_tokens",
    "pii_redactions",
    "checks",
])
BASE_CHECKS = frozenset([
    "rights_at_revision",
    "file_or_work_license",
    "human_origin",
    "no_unlicensed_embeds",
    "pii_and_secrets",
    "topic_and_quality",
    "heldout_clean",
    "dedup_and_split",
])


def contract(name):
    fields, checks = set(BASE_FIELDS), set(BASE_CHECKS)
    family = FAMILIES[name]
    if name.startswith("e28_"):
        checks.update(("no_phi", "article_license_and_exceptions"))
    if name.startswith("e29_"):
        checks.add(
            "object_cc0_designation" if name == "e29_cultural_metadata" else "edition_and_asset_rights"
        )
    if name.startswith("e31_"):
        checks.add("human_correction_provenance")
    if family.extensions:
        fields.add("path")
        checks.add("headers_and_repository_agree")
    if family.kind == "paired":
        fields.update(("context", "context_revision", "target_revision", "context_url"))
        checks.update(("before_after_same_rights", "authored_pair_same_rights"))
    return fields, checks


class Rejected(ValueError):
    """A fixed, non-reflective per-row reason."""


class PackError(Exception):
    """An invalid run or I/O contract. No pack may be published."""


def require(ok, reason):
    if not ok:
        raise Rejected(reason)


def digest(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def normalized(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def source_text(text):
    # Case, indentation and literal whitespace can all change a program.
    return text.replace("\r\n", "\n").replace("\r", "\n").strip("\n")


def canonical(obj):
    return (
        json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"
    ).encode()


def unique_keys(pairs):
    result = {}
    for key, value in pairs:
        require(key not in result, "duplicate_json_key")
        result[key] = value
    return result


def invalid_number(_):
    raise Rejected("invalid_number")


def _check_json_depth(text):
    """Apply a portable container-depth limit without counting string content."""
    depth = 0
    in_string = False
    escaped_at = -1
    # Skip nonstructural runs (which include most document text) in the regex engine.
    for match in _JSON_STRUCTURE.finditer(text):
        ch = match.group()
        if in_string:
            if match.start() == escaped_at:
                continue
            if ch == "\\":
                escaped_at = match.start() + 1
            elif ch == '"':
                in_string = False
        elif ch == '"':
            in_string = True
        elif ch in "[{":
            depth += 1
            require(depth <= MAX_JSON_DEPTH, "invalid_json")
        elif ch in "]}":
            depth -= 1
            require(depth >= 0, "invalid_json")


def parse(raw):
    try:
        text = raw.decode("utf-8")
        _check_json_depth(text)
        # The record schema has no floating-point fields. Reject exponent overflow too.
        return json.loads(
            text,
            object_pairs_hook=unique_keys,
            parse_float=invalid_number,
            parse_constant=invalid_number,
        )
    except Rejected:
        raise
    except (ValueError, RecursionError):
        raise Rejected("invalid_json") from None


def lines(stream):
    """Bound decompressed physical lines, including when draining a rejected row."""
    while chunk := stream.readline(MAX_LINE + 1):
        if len(chunk) > MAX_LINE:
            while chunk and not chunk.endswith(b"\n"):
                chunk = stream.readline(MAX_LINE + 1)
            yield None
        else:
            yield chunk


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


def _has_forbidden_weight_suffix(path: Path) -> bool:
    return any(
        s.lower() in FORBIDDEN_WEIGHT_SUFFIXES
        for cur in (path, *path.parents)
        for s in cur.suffixes
    )


def _preflight_path_chain(path) -> Path:
    path = Path(path)
    raw = str(path)
    if (
        not raw
        or raw.replace("/", "\\").startswith("\\\\")
        or (path.drive and not path.root)
        or ":" in raw.replace("\\", "/")[len(path.drive):]
        or ".." in path.parts
        or ".." in raw.replace("\\", "/").split("/")
        or any(
            ":" in part or part.endswith((" ", "."))
            for part in path.parts
            if part != path.anchor
        )
        or _has_forbidden_weight_suffix(path)
    ):
        raise PackError("unsafe local path")
    abs_path = path.absolute()
    if _has_forbidden_weight_suffix(abs_path):
        raise PackError("unsafe local path")
    for part in (*reversed(abs_path.parents), abs_path):
        if _is_link_or_reparse(part):
            raise PackError("linked paths are refused")
    return abs_path


def local_path(path, *, output=False):
    abs_path = _preflight_path_chain(path)
    resolved = abs_path.resolve()
    if _has_forbidden_weight_suffix(resolved):
        raise PackError("unsafe local path")
    if output:
        if (
            abs_path == LANE
            or resolved == LANE
            or abs_path.exists()
            or not abs_path.parent.is_dir()
        ):
            raise PackError("choose a new output directory with an existing parent")
    elif not abs_path.is_file():
        raise PackError("expected a regular local input file")
    return abs_path


def read_small_json(path, limit):
    path = Path(path)
    if path.suffix.lower() != ".json":
        raise PackError("expected a JSON file")
    with local_path(path).open("rb") as f:
        raw = f.read(limit + 1)
    if len(raw) > limit:
        raise PackError("oversized JSON configuration")
    return raw


def verify_builder_recipes(recipes_dir: Path, experts: list[str]) -> None:
    abs_dir = _preflight_path_chain(recipes_dir)
    if not abs_dir.is_dir():
        raise PackError("expected a builder recipes directory")

    def finite_float(token: str) -> float:
        val = float(token)
        if not math.isfinite(val):
            raise Rejected("invalid_number")
        return val

    for exp in experts:
        raw = read_small_json(abs_dir / f"{exp}_builder.json", 2 * 1024 * 1024)
        try:
            recipe = json.loads(
                raw.decode("utf-8"),
                object_pairs_hook=unique_keys,
                parse_constant=invalid_number,
                parse_float=finite_float,
            )
        except (Rejected, ValueError, RecursionError) as exc:
            raise PackError("invalid builder recipe") from exc
        if (
            not isinstance(recipe, dict)
            or recipe.get("schema") != "orrery-wave4-corpus-recipe-v1"
            or recipe.get("expert") != exp.upper()
            or not isinstance(recipe.get("families"), list)
        ):
            raise PackError("builder recipe mismatch")
        observed = {
            item.get("name"): item.get("weight_millionths")
            for item in recipe["families"]
            if isinstance(item, dict)
        }
        expected = {
            name: fam.weight_millionths
            for name, fam in FAMILIES.items()
            if name.startswith(exp + "_")
        }
        if observed != expected:
            raise PackError("builder recipe families mismatch")


def is_sha(value):
    return isinstance(value, str) and bool(re.fullmatch("[a-f0-9]{64}", value))


def load_pins(path):
    if path is None:
        return {}
    try:
        pins = parse(read_small_json(path, 64 * 1024))
    except Rejected:
        raise PackError("invalid pins JSON") from None
    if not isinstance(pins, dict) or not pins:
        raise PackError("expected a nonempty snapshot pin map")
    for key, pin in pins.items():
        if (
            key not in SOURCES
            or SOURCES[key].repo
            or not isinstance(pin, dict)
            or set(pin) != {"revision", "rights_evidence_sha256"}
            or not all(map(is_sha, pin.values()))
        ):
            raise PackError("invalid or non-snapshot source pin")
    return pins


# A second line of defence behind mandatory upstream review. Scan metadata too,
# and never include rejected text, a URL, a path or an identifier in a reason.
PRIVATE = re.compile(
    r"[\x00-\x08\x0b\x0c\x0e-\x1f\ud800-\udfff]|[\w.+-]{1,64}@[\w.-]{1,190}\.[a-z]{2,24}\b|"
    r"(?<![a-z0-9])[a-z]:[/\\]|\\\\|file:/|"
    r"(?:(?<![a-z0-9_./-])|(?<=/mnt/[a-z])|(?<=/var))/(?:home|users|root|mnt|tmp|private|var/tmp)(?:/|$)|"
    r"\blocalhost\b|\[::1\]|\b(?:127\.\d+|10\.\d+|192\.168|169\.254|172\.(?:1[6-9]|2\d|3[01]))\.\d+\.\d+\b|"
    r"(?:hf_|gh[pousr]_|github_pat_|glpat-|xox[baprs]-|AIza|sk-(?:proj-)?)[\w-]{8,}|(?:AKIA|ASIA)[A-Z0-9]{16}|"
    r"-----BEGIN [A-Z0-9 ]{0,48}PRIVATE KEY(?: BLOCK)?-----|\bbearer\s+\S+|https?://[^/\s]{1,255}@|"
    r"(?:^|[^a-z0-9_])[\"']?(?:[a-z0-9_]{1,64}[_-])?"
    r"(?:aws_secret_access_key|db_password|password|passwd|api[_-]?key|client[_-]?secret|"
    r"(?:access|auth|refresh|session)[_-]?token|secret(?:[_-]?key)?|hf[_-]?token|authorization)"
    r"[\"']?\s*[:=]|"
    r"\b\d{3}-\d{2}-\d{4}\b",
    re.IGNORECASE,
)
PHI = re.compile(
    r"\b(?:mrn|dob|patient (?:name|id|identifier)|date of birth|medical record (?:number|id)|"
    r"patient narrative|case report|case presentation|discharge summary)\b|"
    r"\b\d{1,3}[ -]year[ -]old (?:man|woman|male|female|boy|girl|patient)\b|"
    r"\b\d{3}[-. ]\d{3}[-. ]\d{4}\b",
    re.IGNORECASE,
)
RESTRICTED = re.compile(
    r"\b(?:a?gpl|lgpl|mpl|epl)(?:[- ]?v?\d(?:\.\d)?)?\b|gnu (?:affero |lesser )?general public license|"
    r"\bcc[ -](?:by[ -])?(?:nc|nd|sa)\b|\b(?:copyleft|non[- ]?commercial|share[- ]?alike|"
    r"no[- ]?derivatives|all rights reserved|research use only|noai)\b|"
    r"\b(?:no|not|never|without|do not|forbid(?:s|den)?|prohibit(?:s|ed)?)\b.{0,54}"
    r"\b(?:training|train (?:a |an )?(?:model|ai)|commercial use|machine learning|ai use)\b|"
    r"\b(?:training|commercial use|machine learning|ai use)\b.{0,40}\b(?:prohibited|forbidden|not permitted|not allowed)\b|"
    r"\b(?:do not train|no[- ]?train|no[- ]ai|auto[- ]?generated|generated by|(?:model|llm|machine)[- ]generated|ai[- ](?:generated|authored)|"
    r"synthetic (?:text|response)|as an ai language model|do not edit)\b",
    re.IGNORECASE,
)
CC_PAGES = {
    BY: "https://creativecommons.org/licenses/by/4.0",
    CC0: "https://creativecommons.org/publicdomain/zero/1.0",
}


def scanned(value):
    value = unicodedata.normalize("NFKC", value)
    for _ in range(3):
        decoded = unicodedata.normalize("NFKC", unquote(value))
        if decoded == value:
            break
        value = decoded
    require(
        not re.search(r"%[\da-fA-F]{2}|[\u200b-\u200f\u202a-\u202e\u2066-\u2069\ufeff]", value),
        "obfuscated_value",
    )
    require(not PRIVATE.search(value), "privacy")
    require(not RESTRICTED.search(" ".join(value.split())), "restricted_terms")
    return value


def check_url(url, hosts):
    require(not re.search(r"[\s\\@?#%]", url) and url.startswith("https://"), "evidence_url")
    try:
        parts = urlsplit(url)
    except ValueError:
        raise Rejected("evidence_url") from None
    require(
        parts.netloc in hosts
        and parts.path.strip("/")
        and not {".", ".."}.intersection(parts.path.split("/")),
        "evidence_url",
    )


def license_choice(source, value):
    # The single documented dual-offer exception in the Wave 4 recipes.
    if source == "proptest" and value in ("MIT OR Apache-2.0", "Apache-2.0 OR MIT"):
        return "MIT"
    return value


def matches(path: str, pattern: str) -> bool:
    """Segment-aware glob matching; root-only patterns never cross '/'."""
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


def check_git(row, family, source):
    path = row["path"]
    excluded = {
        "",
        ".",
        "..",
        "vendor",
        "vendored",
        "third_party",
        "third-party",
        "thirdparty",
        "generated",
        "node_modules",
        "fixtures",
        "weights",
        "checkpoints",
        "models",
    }
    require(
        re.fullmatch(r"[A-Za-z0-9_./+-]+", path)
        and not excluded.intersection(path.casefold().split("/"))
        and not _has_forbidden_weight_suffix(Path(path))
        and path.endswith(family.extensions)
        and any(matches(path, p) for p in source.include)
        and not any(matches(path.casefold(), p.casefold()) for p in source.exclude),
        "source_path",
    )
    require(row["url"] == source.blob(source.revision, path), "source_url")
    require(row["license_url"] == source.blob(source.revision, source.notice_file), "license_url")
    if family.kind == "paired":
        previous = row["context_revision"]
        require(
            re.fullmatch("[a-f0-9]{40}", previous)
            and previous != source.revision
            and row["target_revision"] == source.revision
            and row["context_url"] == source.blob(previous, path),
            "pair_revision",
        )
        require(source_text(row["text"]).strip() not in source_text(row["context"]), "copied_target")


def validate_record(row, pins, experts=EXPERTS):
    require(isinstance(row, dict) and isinstance(row.get("family"), str), "invalid_record")
    name = row["family"]
    require(name in FAMILIES and name[:3] in experts, "family")
    family = FAMILIES[name]
    fields, checks = contract(name)
    require(set(row) == fields, "fields")
    require(
        isinstance(row["checks"], dict)
        and set(row["checks"]) == checks
        and all(flag is True for flag in row["checks"].values()),
        "review",
    )
    for key in fields - {"checks", "num_tokens", "pii_redactions"}:
        require(isinstance(row[key], str) and row[key].strip(), "invalid_string")
    require(type(row["num_tokens"]) is int and 16 <= row["num_tokens"] <= 8192, "token_window")
    require(type(row["pii_redactions"]) is int and row["pii_redactions"] >= 0, "pii_count")
    require(row["provenance"] == "human", "provenance")
    require(is_sha(row["notice_sha256"]), "notice")
    source_id = row["source_id"]
    require(source_id in family.sources, "source")
    source = SOURCES[source_id]
    revision = source.revision or pins.get(source_id, {}).get("revision")
    require(revision and row["revision"] == revision, "revision")
    require(
        row["license"] in source.licenses and license_choice(source_id, row["raw_license"]) == row["license"],
        "license",
    )
    if source.repo:
        check_git(row, family, source)
    else:
        check_url(row["url"], source.hosts)
        if row["license_url"].rstrip("/") != CC_PAGES[row["license"]]:
            check_url(row["license_url"], source.hosts)
    for key, value in row.items():
        if not isinstance(value, str):
            continue
        clean = scanned(value)
        if name.startswith("e28_"):
            require(not PHI.search(clean), "patient_data")
        for header in re.findall(r"spdx-license-identifier:[ \t]*([^\r\n]*)", clean, re.IGNORECASE):
            label = header.strip().removesuffix("*/").strip()
            require(license_choice(source_id, label) == row["license"], "conflicting_header")
    body = row["text"].casefold()
    require(not family.terms or any(term in body for term in family.terms), "topic")
    return family


def split_for(group):
    return "val" if int(digest(group)[:16], 16) % 100 == 0 else "train"


def records(paths):
    for path in paths:
        path = Path(path)
        if not path.name.lower().endswith((".jsonl", ".jsonl.gz")):
            raise PackError("expected .jsonl or .jsonl.gz input")
        checked = local_path(path)
        opener = gzip.open if path.suffix.lower() == ".gz" else open
        with opener(checked, "rb") as stream:
            yield from lines(stream)


def fingerprints(text):
    words = re.findall(r"\w+", unicodedata.normalize("NFKC", text).casefold())
    if len(words) < 13:
        yield digest("short:" + (" ".join(words) or normalized(text)))
    else:
        for i in range(len(words) - 12):
            yield digest("13:" + " ".join(words[i : i + 13]))


class Index:
    """Exact cross-input deduplication. Only digests and source keys go to disk."""

    def __init__(self, db, references=()):
        self.db = db
        db.execute("PRAGMA mmap_size=0")
        db.execute("PRAGMA cache_size=-2048")
        db.execute("PRAGMA temp_store=MEMORY")
        db.execute("CREATE TABLE seen (hash TEXT PRIMARY KEY) WITHOUT ROWID")
        db.execute("CREATE TABLE works (id TEXT PRIMARY KEY, grp TEXT, src TEXT) WITHOUT ROWID")
        db.execute("CREATE TABLE heldout (hash TEXT PRIMARY KEY) WITHOUT ROWID")
        self.reference_count = 0
        self.reference_hash = hashlib.sha256()
        for path in references:
            before = self.reference_count
            for line in records([path]):
                try:
                    ref = parse(line) if line is not None else None
                except Rejected:
                    raise PackError("malformed held-out reference") from None
                if (
                    not isinstance(ref, dict)
                    or not isinstance(ref.get("text"), str)
                    or not ref["text"].strip()
                    or re.search(r"[\ud800-\udfff]", ref["text"])
                ):
                    raise PackError("expected nonempty held-out text")
                self.reference_count += 1
                self.reference_hash.update(canonical(ref["text"]))
                db.executemany(
                    "INSERT OR IGNORE INTO heldout VALUES(?)", ((h,) for h in fingerprints(ref["text"]))
                )
            if before == self.reference_count:
                raise PackError("empty held-out reference file")

    def admit(self, row):
        if self.reference_count:
            for field in ("context", "text"):
                if field in row:
                    for token in fingerprints(row[field]):
                        require(
                            not self.db.execute("SELECT 1 FROM heldout WHERE hash=?", (token,)).fetchone(),
                            "heldout_overlap",
                        )
        src, group = row["source_id"], row["group_id"]
        keys = [digest("id\0" + src + "\0" + row["doc_id"]), digest("literal\0" + source_text(row["text"]))]
        if not SOURCES[src].repo:
            keys.append(digest("prose\0" + normalized(row["text"])))
        if "context" in row:
            keys.append(digest("literal\0" + source_text(row["context"])))
        for key in keys:
            require(not self.db.execute("SELECT 1 FROM seen WHERE hash=?", (key,)).fetchone(), "duplicate")
        # Catch re-grouping of a file across families and dual publication via
        # PMC/PLOS. Multiple different passages of the same chosen work are OK.
        works = [src + ":" + row.get("path", row["url"])]
        if src in ("pmc_oa", "plos"):
            works.append("article:" + normalized(group))
            dois = {
                normalized(match.group())
                for value in (group, row["url"])
                if (match := re.search(r"10\.\d{4,9}/\S+", value))
            }
            require(len(dois) <= 1, "doi_conflict")
            works.extend("doi:" + doi for doi in dois)
        group_key = digest(group)
        for work in works:
            prior = self.db.execute("SELECT grp,src FROM works WHERE id=?", (digest(work),)).fetchone()
            require(prior is None or prior == (group_key, src), "work_conflict")
        self.db.executemany(
            "INSERT OR IGNORE INTO works VALUES(?,?,?)", ((digest(work), group_key, src) for work in works)
        )
        self.db.executemany("INSERT INTO seen VALUES(?)", ((key,) for key in keys))


def load_tokenizer(path):
    raw = read_small_json(path, 8 * 1024 * 1024)
    if hashlib.sha256(raw).hexdigest() != TOKENIZER_SHA256:
        raise PackError("tokenizer hash mismatch")
    try:
        from tokenizers import Tokenizer
    except ImportError:
        raise PackError("binary packing requires the tokenizers package") from None
    tokenizer = Tokenizer.from_str(raw.decode("utf-8"))
    if (
        tokenizer.get_vocab_size() != 32768
        or tokenizer.token_to_id("<|file_sep|>") != 15
        or tokenizer.token_to_id("<eos>") != 2
        or not hasattr(tokenizer, "encode_special_tokens")
    ):
        raise PackError("incompatible tokenizer")
    tokenizer.no_padding()
    tokenizer.no_truncation()
    tokenizer.encode_special_tokens = True  # Encode special spellings as ordinary bytes.
    return tokenizer


def encode(row, family, tokenizer):
    def literal(text):
        ids = tokenizer.encode(text, add_special_tokens=False).ids
        require(ids and all(40 <= i < 32768 for i in ids), "content_ids")
        return ids

    text = row["text"]
    if family.kind == "code":
        text = row["path"] + "\n" + text
    context = literal(row["context"]) if family.kind == "paired" else []
    target = literal(text)
    ids = [15, *context, *target, 2]
    require(len(ids) == row["num_tokens"], "token_count_mismatch")
    mask = bytes(len(context) + 1) + b"\x01" * (len(target) + 1) if context else None
    return struct.pack(f"<{len(ids)}H", *ids), mask


class DataFile:
    """Hash as we stream, then check the actual staged bytes before publishing."""

    def __init__(self, folder, name, stack):
        self.path = folder / name
        self.file = self.path.open("xb")
        stack.callback(self.file.close)
        self.hash = hashlib.sha256()
        self.size = 0

    def append(self, raw):
        self.file.write(raw)
        self.hash.update(raw)
        self.size += len(raw)

    def finish(self):
        self.file.close()
        with self.path.open("rb") as reader:
            actual = hashlib.file_digest(reader, "sha256").hexdigest()
        if self.size != self.path.stat().st_size or actual != self.hash.hexdigest():
            raise PackError("staged data failed verification")
        return {"filename": self.path.name, "num_bytes": self.size, "sha256": actual}


def write_manifest(folder, data):
    raw = canonical(data)
    with (folder / "manifest.json").open("xb") as file:
        file.write(raw)
    return hashlib.sha256(raw).hexdigest()


class FamilyOutput:
    """A family is opened lazily. Train rolls at document boundaries. Val stays contiguous."""

    def __init__(self, root, name, stack, limit):
        self.folder = root / name
        self.folder.mkdir()
        self.stack = stack
        self.spec = FAMILIES[name]
        self.limit = limit
        self.ledgers = {}
        self.open_shards = {}
        self.finished = {"train": [], "val": []}

    def close_shard(self, split):
        data, mask, count = self.open_shards.pop(split)
        entry = dict(data.finish(), num_tokens=data.size // 2)
        if mask and mask.size != entry["num_tokens"]:
            raise PackError("loss mask alignment failure")
        self.finished[split].append((entry, mask.finish() if mask else None, count))

    def add(self, row, split, encoded):
        if split not in self.ledgers:
            self.ledgers[split] = DataFile(self.folder, split + ".jsonl", self.stack)
        self.ledgers[split].append(canonical(row))
        if encoded is None:
            return
        raw, mask = encoded
        current = self.open_shards.get(split)
        if split == "train" and current and current[0].size + len(raw) > self.limit * 2:
            self.close_shard(split)
        if split not in self.open_shards:
            stem = "val" if split == "val" else f"train_{len(self.finished[split]):03d}"
            data = DataFile(self.folder, stem + ".bin", self.stack)
            side = DataFile(self.folder, stem + ".lossmask.bin", self.stack) if mask else None
            self.open_shards[split] = data, side, 0
        data, side, count = self.open_shards[split]
        data.append(raw)
        if side:
            side.append(mask)
        self.open_shards[split] = data, side, count + 1

    def finish(self, stats):
        result = dict(
            stats,
            schema="orrery-wave4-candidates-v1",
            complete=False,
            reviewed_jsonl={k: v.finish() for k, v in self.ledgers.items()},
        )
        if not self.open_shards:
            return write_manifest(self.folder, result)
        for split in ("train", "val"):
            self.close_shard(split)
        ((val, val_mask, n_val),) = self.finished["val"]
        cursor = n_val
        train, masks = [], []
        for shard, mask, count in self.finished["train"]:
            shard["doc_range"] = [cursor, cursor + count]
            cursor += count
            train.append(shard)
            if mask:
                masks.append(mask)
        if (
            cursor != sum(stats["doc_counts"].values())
            or sum(s["num_tokens"] for s in train) != stats["token_counts"]["train"]
            or val["num_tokens"] != stats["token_counts"]["val"]
        ):
            raise PackError("shard totals failed verification")
        body = {"text": "{text}", "code": "{path}\\n{code}", "paired": "{context}{target}"}[self.spec.kind]
        result.update(
            format_version=2,
            complete=True,
            dtype="uint16",
            vocab_size=32768,
            file_sep_token_id=15,
            eos_token_id=2,
            file_sep_encoding="special-token-id",
            tokenizer_json_sha256=TOKENIZER_SHA256,
            document_format="<|file_sep|>" + body + "<eos>",
            doc_ranges={"tokenizer_skip": [0, 0], "val": [0, n_val], "train": [n_val, cursor]},
            shards={"val": val, "train_shards": train},
        )
        if self.spec.kind == "paired":
            result.update(
                kind="midtrain-structured",
                format="orrery-midtrain-structured-v1",
                allowed_special_ids=[2, 15],
                sidecars={
                    "lossmask": {
                        "semantics": "0 context, 1 correction and eos",
                        "fill_inserted": 1,
                        "fill_pad": 0,
                        "val": val_mask,
                        "train_shards": masks,
                    }
                },
            )
        return write_manifest(self.folder, result)


def plan(experts, pins):
    selected = {}
    for name, family in FAMILIES.items():
        if name[:3] not in experts:
            continue
        fields, checks = contract(name)
        selected[name] = {
            "weight_millionths": family.weight_millionths,
            "kind": family.kind,
            "loader": family.loader(),
            "sources": family.sources,
            "match_any_casefold": family.terms,
            "extensions": family.extensions,
            "required_fields": sorted(fields),
            "required_checks": sorted(checks),
        }
    sources = {}
    for key in sorted({s for f in selected.values() for s in f["sources"]}):
        spec = SOURCES[key]
        sources[key] = {"licenses": spec.licenses, "hosts": spec.hosts}
        if spec.repo:
            sources[key].update(
                repo=spec.repo,
                revision=spec.revision,
                rights_url=spec.blob(spec.revision, spec.notice_file),
                include=spec.include,
                exclude=spec.exclude,
            )
        else:
            sources[key].update(pins.get(key, {"revision": None, "rights_evidence_sha256": None}))
    return {
        "experts": {e: EXPERTS[e] for e in experts},
        "families": selected,
        "sources": sources,
        "min_tokens": 16,
        "max_tokens": 8192,
        "tokenizer_json_sha256": TOKENIZER_SHA256,
    }


@contextmanager
def staging(dest):
    if not dest:
        yield None
        return
    # Use the parent's inherited ACL on Windows. A mode-0700 temp directory
    # can deny its own creator access under a restricted Windows token.
    tmp = dest.parent / (".wave4-" + uuid4().hex[:16])
    tmp.mkdir(mode=0o777 if os.name == "nt" else 0o700)
    try:
        yield tmp
    finally:
        if tmp.resolve().parent != dest.resolve().parent or _is_link_or_reparse(tmp):
            raise PackError("unsafe staging path during cleanup")
        shutil.rmtree(tmp)


def run(args):
    experts = sorted(set(args.expert or EXPERTS))
    if args.recipes_dir is not None:
        verify_builder_recipes(args.recipes_dir, experts)
    pins = load_pins(args.pins)
    recipe = plan(experts, pins)
    if args.shard_tokens < 16:
        raise PackError("shard token budget must be at least 16")
    if args.tokenizer_dir is not None:
        _preflight_path_chain(args.tokenizer_dir)
    tokenizer_path = args.tokenizer_dir / "tokenizer.json" if args.tokenizer_dir else args.tokenizer
    tok = load_tokenizer(tokenizer_path) if tokenizer_path else None
    if not args.input:
        if args.dry_run and not args.eval_reference:
            return dict(mode="plan", dry_run=True, **recipe)
        raise PackError("supply --input or use --dry-run to view the plan")
    if not args.dry_run and not args.output_dir:
        raise PackError("a build requires --output-dir")
    if args.dry_run and args.output_dir:
        _preflight_path_chain(args.output_dir)
    dest = local_path(args.output_dir, output=True) if not args.dry_run else None
    counts, reject = Counter(), Counter()
    families, writers = {}, {}
    summary = {
        "schema": "orrery-wave4-pack-v1",
        "dry_run": args.dry_run,
        "experts": experts,
        "admission": "candidate only",
        "mode": "uint16" if tok else "reviewed_jsonl",
        "token_counts_verified": tok is not None,
        "recipe_sha256": hashlib.sha256(canonical(recipe)).hexdigest(),
        "families": families,
        "rejected_by_reason": reject,
        "sources": recipe["sources"],
    }
    # A dry run does not create even temporary files. Bound the in-memory
    # index and fail explicitly on overflow rather than forgetting duplicates.
    with staging(dest) as tmp:
        stage = tmp / "pack" if tmp else None
        if stage:
            stage.mkdir()
        db_path = tmp / "dedup.sqlite" if tmp else ":memory:"
        with closing(sqlite3.connect(db_path)) as db, ExitStack() as stack:
            if not stage:
                db.execute("PRAGMA page_size=4096")
                db.execute("PRAGMA max_page_count=32768")
            index = Index(db, args.eval_reference)
            summary.update(
                heldout_references=index.reference_count,
                heldout_texts_sha256=index.reference_hash.hexdigest() if index.reference_count else None,
            )
            for raw in records(args.input):
                counts["seen"] += 1
                try:
                    require(raw is not None, "oversize")
                    row = parse(raw)
                    spec = validate_record(row, pins, experts)
                    split = split_for(row["group_id"])
                    encoded = encode(row, spec, tok) if tok else None
                    if tok and split == "train":
                        require(row["num_tokens"] <= args.shard_tokens, "over_shard_budget")
                    index.admit(row)
                except Rejected as exc:
                    reject[str(exc)] += 1
                    continue
                name = row["family"]
                if name not in families:
                    families[name] = {
                        "family": name,
                        "weight_millionths": spec.weight_millionths,
                        "loader": spec.loader(),
                        "doc_counts": {"train": 0, "val": 0},
                        "token_counts": {"train": 0, "val": 0},
                        "license_counts": Counter(),
                        "source_counts": Counter(),
                    }
                    if stage:
                        writers[name] = FamilyOutput(stage, name, stack, args.shard_tokens)
                stats = families[name]
                stats["doc_counts"][split] += 1
                stats["token_counts"][split] += row["num_tokens"]
                stats["license_counts"][row["license"]] += 1
                stats["source_counts"][row["source_id"]] += 1
                counts["accepted"] += 1
                if stage:
                    writers[name].add(row, split, encoded)
            missing = sorted(name for name, f in families.items() if not all(f["doc_counts"].values()))
            summary.update(
                seen=counts["seen"],
                accepted=counts["accepted"],
                rejected=sum(reject.values()),
                missing_splits=missing,
                absent_families=sorted(set(recipe["families"]) - set(families)),
            )
            if reject and args.fail_on_reject:
                summary["error"] = "rejected records"
            elif stage and not counts["accepted"]:
                summary["error"] = "no admitted records"
            elif stage and tok and missing:
                summary["error"] = "binary output needs train and val for every represented family"
            if "error" in summary or not stage:
                return summary
            for name, writer in writers.items():
                families[name]["manifest_sha256"] = writer.finish(families[name])
            write_manifest(stage, summary)
        if dest.exists() or _is_link_or_reparse(dest.parent):
            raise PackError("output appeared during build")
        stage.rename(dest)
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument(
        "--input", action="append", type=Path, default=[], help="reviewed JSONL[.gz], repeatable"
    )
    parser.add_argument(
        "--expert", action="append", type=str.lower, choices=EXPERTS, help="restrict admission, repeatable"
    )
    parser.add_argument("--pins", type=Path, help="JSON snapshot revision and rights-evidence digests")
    parser.add_argument(
        "--recipes-dir",
        type=Path,
        default=DEFAULT_BUILDERS_DIR if DEFAULT_BUILDERS_DIR.is_dir() else None,
        help="Wave-4 builder recipes directory (tools/corpus/configs/wave4_e24_e31/builders/)",
    )
    parser.add_argument(
        "--eval-reference", type=Path, action="append", default=[], help="held-out JSONL[.gz] with text"
    )
    parser.add_argument("--output-dir", "--out", "--out-dir", type=Path, help="new output directory")
    parser.add_argument(
        "--dry-run", action="store_true", help="count without writes, or print plan without inputs"
    )
    parser.add_argument(
        "--fail-on-reject", action="store_true", help="return failure and withhold output on any rejected row"
    )
    token = parser.add_mutually_exclusive_group()
    token.add_argument(
        "--tokenizer", "--tokenizer-json", type=Path, help="also pack uint16 using pinned tokenizer JSON"
    )
    token.add_argument("--tokenizer-dir", type=Path, help="directory containing pinned tokenizer.json")
    parser.add_argument("--shard-tokens", type=int, default=SHARD_TOKENS, help="train shard token ceiling")
    try:
        report = run(parser.parse_args(argv))
    except PackError as exc:
        print(f"pack failed: {exc}", file=sys.stderr)
        return 2
    except (OSError, EOFError, zlib.error, sqlite3.Error, UnicodeError, ValueError, OverflowError) as exc:
        print(f"pack failed: {type(exc).__name__} while reading, indexing or writing data", file=sys.stderr)
        return 2
    print(json.dumps(report, sort_keys=True, indent=2))
    return int("error" in report)


if __name__ == "__main__":
    raise SystemExit(main())
