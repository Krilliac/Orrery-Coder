"""E9 DevOps, Cloud & Linux packer and the shared Wave-31 JSONL pipeline.

No downloads, source execution, model libraries or tokenization. Run --dry-run
alone to inspect the recipe. With --input, dry runs exercise the same filters
and shard accounting as builds but publish no files.
"""

from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import argparse
import fnmatch
import hashlib
import json
import re
import shutil
import sqlite3
import sys
import tempfile
import unicodedata
import uuid
from collections import Counter, deque
from contextlib import ExitStack, closing, contextmanager
from pathlib import Path, PurePosixPath
from typing import Callable, Iterator


LANE = Path(__file__).resolve().parent
WAVE31 = LANE / "configs" / "wave2_e8_e11"
MAX_RECORD = 2 * 1_048_576
MAX_REFERENCE = 64 * 1_048_576
MAX_RECIPE = 4 * 1_048_576
MAX_SHARD_ROWS = 1_000_000
ShaderClassifier = Callable[[str], str | None]

# SHA-256 over the canonical JSON of the inspected v1 recipes after removing
# only operator-controlled fields (see read_recipe). Both profiles agree.
CONTRACT = {
    "E9": "8a72b85db6633820b1e47e1ac7e8ea7e75f4412f7e66ddc2422410c3800e3eff",
    "E10": "d3bf8185ddce5206977d7ac2390c782d198bb736a9bf94d8223f36a86bf272d1",
}
WEIGHT_EXTENSIONS = {".pt", ".pth", ".safetensors", ".gguf", ".ckpt", ".onnx"}
NON_TEXT = re.compile(r"[\x00-\x08\x0b\x0e-\x1f\x7f\ud800-\udfff]")
WORDS = re.compile(r"\w+")


class PackError(Exception):
    """Only fixed, non-sensitive messages from this exception reach the CLI."""


def _unique(pairs):
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError("duplicate field")
        obj[key] = value
    return obj


def _invalid_number(_):
    raise ValueError("invalid number")


def _recipe_weight(literal: str) -> float:
    # The only fractional numbers in the v1 recipes are six-place weights.
    if not re.fullmatch(r"0\.[0-9]{6}", literal):
        raise ValueError("expected a six-place recipe weight")
    return float(literal)


def decode(data: bytes, *, parse_float=float) -> dict:
    obj = json.loads(data.decode("utf-8", "strict"), object_pairs_hook=_unique,
                     parse_constant=_invalid_number, parse_float=parse_float)
    if not isinstance(obj, dict):
        raise ValueError("expected object")
    return obj


def encode(obj: dict) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                      allow_nan=False).encode("utf-8")


def has_link(path: Path) -> bool:
    return any(p.is_symlink() or (os.name == "nt" and p.is_junction())
               for p in (path, *path.parents))


def input_file(path: Path, extensions: set[str]) -> Path:
    if (path.suffix.lower() not in extensions or ".." in path.parts
            or WEIGHT_EXTENSIONS.intersection(s.lower() for s in path.suffixes)
            or has_link(path) or not path.is_file()):
        raise PackError("expected a regular local text input with the specified extension")
    return path


def read_recipe(path: Path, expert: str) -> tuple[dict, str]:
    """Check the full policy, source catalog and family assignments before use."""
    with input_file(path, {".json"}).open("rb") as stream:
        data = stream.read(MAX_RECIPE + 1)
    if len(data) > MAX_RECIPE:
        raise PackError("oversized recipe")
    try:
        recipe = decode(data, parse_float=_recipe_weight)
        policy = recipe.copy()
        root, profile = policy.pop("storage_root"), policy.pop("profile")
        match = re.fullmatch(r"(e8|e9|e10|e11)_recipe_(node1|bucket)\.json", path.name)
        if match and (match[1].upper() != expert or match[2] != profile):
            raise ValueError
        if (profile not in {"node1", "bucket"} or not re.fullmatch(r"(/[A-Za-z0-9_-]+)+", root)
                or (profile == "bucket" and not re.fullmatch(r"/bucket/[A-Za-z0-9_-]+", root))
                or contains_secret(root)):
            raise ValueError
        policy["families"] = []
        for family in recipe["families"]:
            item = family.copy()
            if item.pop("manifest") != f"{root}/data/{item['name']}/manifest.json":
                raise ValueError
            policy["families"].append(item)
        policy["sources"] = []
        for source in recipe["sources"]:
            item = source.copy()
            for key, size in (("revision", 40), ("license_sha256", 64)):
                pin = item.pop(key)
                if pin is not None and not re.fullmatch(r"[0-9a-f]{%d}" % size, pin):
                    raise ValueError
            policy["sources"].append(item)
        if hashlib.sha256(encode(policy)).hexdigest() != CONTRACT[expert]:
            raise ValueError
    except (ValueError, TypeError, AttributeError, KeyError, RecursionError) as exc:
        raise PackError(f"invalid or altered Wave-31 {expert} recipe") from exc
    return recipe, hashlib.sha256(data).hexdigest()


# Check both decoded metadata and document text. Keep diagnostics categorical.
SECRET_KEYS = re.compile(
    r"(?:password|passwd|apikey|accesstoken|authtoken|clientsecret|secretkey|"
    r"secret|token|authorization|awssecretaccesskey|privatekey|clientkeydata)"
)
SECRET_PATTERNS = tuple(re.compile(pattern, re.I) for pattern in (
    r"-----BEGIN [A-Z0-9 ]{0,40}PRIVATE KEY(?: BLOCK)?-----",
    r"\b(?:AKIA|ASIA)[A-Z0-9]{16}\b",
    r"\b(?:(?:gh[pousr]_|hf_|github_pat_|sk-|[sr]k_(?:test|live)_|glpat-|xox[baprs]-)[\w-]{16,}|"
    r"AIza[\w-]{35}|eyJ[\w-]{8,}\.[\w-]{8,}\.[\w-]{8,})",
    r"\b(?:Bearer|Basic)\s+[a-z0-9_.+/=-]{8,}",
    r"(?<![a-z0-9])(?:password|passwd|api[ _-]?key|(?:access|auth|refresh)[ _-]?token|"
    r"client[ _-]?secret|secret(?:[ _-]?(?:access[ _-]?)?key)?|token|authorization|"
    r"""private[_-]?key|client-key-data|connectionstring)["']?\s*[:=]\s*\S""",
    r"""\bkind["']?\s*:\s*["']?Secret\b""",
    r"\b[a-z][a-z0-9+.-]{1,20}://[^/\s:@]+:[^/\s@]+@",
    r"(?<![A-Za-z0-9])[a-z]:[\\/]|\\\\[^\\\s]+\\|/(?:home|users|root)/|file://",
    r"[\w.!#$%&'*+/=?^_\x60{}|~+-]@[\w.-]{1,253}\.[a-z]{2,}\b",
    r"\b(?:10(?:\.\d{1,3}){3}|192\.168(?:\.\d{1,3}){2}|172\.(?:1[6-9]|2\d|3[01])(?:\.\d{1,3}){2})\b",
    r"\b[a-z][a-z0-9-]{0,62}\.(?:internal|local|lan)\b",
))
COPYLEFT = re.compile(
    r"\b(?:[al]?gplv?|mpl|epl|eupl|cddl|sspl|osl|cpl)"
    r"(?=\b|[0-9])|\b(?:general|mozilla|eclipse|european union|server side)"
    r"[\s/#*>-]+public[\s/#*>-]+licen[cs]e"
    r"|\bCC[ -]BY[ -](?:SA|NC|ND)\b|\b(?:proprietary|copyleft|non[- ]?commercial)\b"
    r"|\b(?:business source|common development and distribution) licen[cs]e\b", re.I,
)
SPDX = re.compile(r"\bSPDX-License-Identifier\b([^\r\n]*)", re.I)
LICENSE_HEADER = re.compile(
    r"""^[ \t]*(?:[/#*;!>-]+[ \t]*)?["']?licen[cs]e["']?[ \t]*[:=]([^\r\n]*)""",
    re.I | re.M,
)


def contains_secret(value) -> bool:
    pending = [value]
    while pending:
        item = pending.pop()
        if isinstance(item, str):
            text = unicodedata.normalize("NFKC", item)
            if NON_TEXT.search(text) or any(p.search(text) for p in SECRET_PATTERNS):
                return True
        elif isinstance(item, dict):
            for key, child in item.items():
                if SECRET_KEYS.fullmatch(re.sub("[^a-z]", "", key.casefold())):
                    return True
                pending.extend((key, child))
        elif isinstance(item, list):
            pending.extend(item)
    return False


def conflicting_license(value: str, license_id: str) -> bool:
    text = unicodedata.normalize("NFKC", value)
    if COPYLEFT.search(text):
        return True
    for marker in SPDX.finditer(text):
        header = marker[1].strip().removesuffix("*/").strip()
        if not header.startswith(":") or header[1:].strip() != license_id:
            return True
    for marker in LICENSE_HEADER.finditer(text):
        header = marker[1].strip().removesuffix("*/").strip().removesuffix(",")
        if header.strip("\"'") != license_id:
            return True
    return False


def allowed_path(path: str, source: dict, builder: dict) -> bool:
    if (not path or len(path) > 4096 or any(c in path for c in "\\:%\r\n\t")
            or unicodedata.normalize("NFKC", path) != path):
        return False
    parts = path.split("/")
    if any(p in {"", ".", ".."} or p.endswith((" ", "."))
           or p.casefold() in builder["exclude_components"] for p in parts):
        return False
    suffixes = [s.lower() for s in PurePosixPath(path).suffixes]
    if (not suffixes or suffixes[-1] not in builder["allowed_text_extensions"]
            or WEIGHT_EXTENSIONS.intersection(suffixes)):
        return False
    # All reviewed excludes are **/component/**. Apply them at every depth.
    excluded = {glob.split("/")[1].casefold() for glob in source["exclude_globs"]}
    if any(p.casefold() in excluded for p in parts):
        return False
    return any(fnmatch.fnmatchcase(path, glob) and ("/" in glob or "/" not in path)
               for glob in source["include_globs"])


def rejection(row: dict, sources: dict, builder: dict) -> str | None:
    if not all(isinstance(row.get(k), str) and row[k].strip()
               for k in builder["provenance_fields"] if k != "file_license_evidence"):
        return "missing_provenance"
    source = sources.get(row["source_id"])
    if source is None:
        return "unknown_source"
    if not source["revision"] or not source["license_sha256"]:
        return "unpinned_source"
    if row["source_revision"] != source["revision"]:
        return "revision_mismatch"
    license_id = row["license"]
    if license_id != source["license"] or license_id not in builder["permitted_licenses"]:
        return "disallowed_license"
    for key in ("file_license", "spdx_license_id", "license_spdx"):
        if key in row and row[key] != license_id:
            return "license_conflict"
    evidence = row.get("file_license_evidence")
    if (not isinstance(evidence, dict) or evidence.get("reviewed") is not True
            or evidence != {"license": license_id, "reviewed": True,
                            "license_sha256": source["license_sha256"]}):
        return "invalid_license_evidence"
    if license_id == "CC-BY-4.0" and not re.search(r"https://[^\s/]+", row["attribution"]):
        return "missing_attribution_link"
    if not allowed_path(row["source_path"], source, builder):
        return "disallowed_path"
    if NON_TEXT.search(row["text"]) or len(row["text"].encode()) > builder["max_document_bytes"]:
        return "invalid_text"
    if contains_secret(row):
        return "secret_or_private_data"
    for field in ("text", "attribution", "notice", "license_text"):
        value = row.get(field, "")
        if not isinstance(value, str) or conflicting_license(value, license_id):
            return "license_conflict"
    return None


def records(path: Path, *, checksum=None) -> Iterator[bytes | None]:
    """Drain an oversized line in fixed chunks and resume at the next record."""
    with path.open("rb") as stream:
        while line := stream.readline(MAX_RECORD + 1):
            if len(line) <= MAX_RECORD:
                if checksum is not None:
                    checksum.update(line)
                yield line
            else:
                while line and not line.endswith(b"\n"):
                    line = stream.readline(MAX_RECORD + 1)
                yield None


def words(text: str) -> Iterator[str]:
    for match in WORDS.finditer(unicodedata.normalize("NFKC", text).casefold()):
        yield match[0]


def grams(tokens: Iterator[str]) -> Iterator[bytes]:
    window = deque(maxlen=13)
    for word in tokens:
        window.append(word)
        if len(window) == 13:
            yield hashlib.sha256(" ".join(window).encode()).digest()


def reference_grams(path: Path, checksum) -> Iterator[bytes]:
    if path.stat().st_size > MAX_REFERENCE:
        raise PackError("evaluation reference exceeds 64 MiB")
    if path.suffix.lower() == ".txt":
        def tokens():
            for line in records(path, checksum=checksum):
                if line is None or b"\x00" in line:
                    raise PackError("invalid evaluation text line")
                yield from words(line.decode("utf-8"))
        yield from grams(tokens())
        return
    for line in records(path, checksum=checksum):
        if line is None:
            raise PackError("oversized evaluation record")
        if line.strip():
            text = decode(line).get("text")
            if not isinstance(text, str) or not text.strip() or NON_TEXT.search(text):
                raise PackError("evaluation JSONL requires nonempty text")
            yield from grams(words(text))


class Index:
    """Store only hashes. Keep a bounded fast path for small evaluation sets."""

    def __init__(self, db: sqlite3.Connection, reference: Path):
        self.db = db
        db.execute("PRAGMA journal_mode=OFF")
        db.execute("PRAGMA mmap_size=0")
        db.execute("PRAGMA cache_size=-8192")
        db.execute("CREATE TABLE seen (digest BLOB PRIMARY KEY) WITHOUT ROWID")
        self.small = set()
        self.reference_hash = hashlib.sha256()
        items = reference_grams(reference, self.reference_hash)
        for gram in items:
            self.small.add(gram)
            if len(self.small) > 100_000:
                db.execute("CREATE TABLE heldout (digest BLOB PRIMARY KEY) WITHOUT ROWID")
                insert = "INSERT OR IGNORE INTO heldout VALUES (?)"
                db.executemany(insert, ((x,) for x in self.small))
                db.executemany(insert, ((x,) for x in items))
                self.small.clear()
                return
        if not self.small:
            raise PackError("evaluation reference requires at least 13 consecutive words")

    def overlap(self, text: str) -> bool:
        candidates = grams(words(text))
        if self.small:
            return not self.small.isdisjoint(candidates)
        return any(self.db.execute("SELECT 1 FROM heldout WHERE digest=?", (g,)).fetchone()
                   for g in candidates)

    def duplicate(self, digest: bytes) -> bool:
        return self.db.execute("INSERT OR IGNORE INTO seen VALUES (?)", (digest,)).rowcount == 0


@contextmanager
def index_for(reference: Path):
    with tempfile.NamedTemporaryFile(dir=LANE, prefix=".pack-", suffix=".sqlite",
                                     delete=False) as tmp:
        path = Path(tmp.name)
    try:
        with closing(sqlite3.connect(path)) as conn:
            yield Index(conn, reference)
    finally:
        path.unlink(missing_ok=True)


def split_for(source: dict, seed: int) -> str:
    """Bucket the repository at its pinned revision, never individual files."""
    key = f"{seed}\0{source['id']}\0{source['revision']}".encode()
    bucket = int.from_bytes(hashlib.sha256(key).digest()[:8], "big") % 100
    return "validation" if bucket == 0 else "train"


@contextmanager
def staging(output: Path | None):
    if output is None:
        yield None
        return
    if (".." in output.parts or has_link(output) or not output.resolve().is_relative_to(LANE)
            or output.exists()):
        raise PackError("output must be a new directory inside the packer lane")
    stage = output.with_name(".pack-" + uuid.uuid4().hex)
    stage.mkdir(parents=True)
    try:
        yield stage
        if output.exists() or has_link(output):
            raise PackError("output appeared during packing")
        stage.rename(output)
    finally:
        if stage.exists():
            shutil.rmtree(stage)


class Shards:
    """One open shard per active family. The shard catalog is streamed too."""

    def __init__(self, root: Path | None, family: dict, catalog, target: int):
        self.root = root
        self.family = family
        self.catalog = catalog
        self.target = target
        self.handle = None
        self.size = self.count = 0

    def close(self):
        if self.handle is not None:
            self.handle.close()
            self.handle = None
            self.catalog.write(encode({
                "path": self.relative, "sha256": self.digest.hexdigest(),
                "bytes": self.size, "rows": self.count,
            }) + b"\n")

    def add(self, line: bytes):
        if not self.count or self.size + len(line) > self.target or self.count >= MAX_SHARD_ROWS:
            self.close()
            self.size = self.count = 0
            n = self.family["shards"]
            self.relative = f"{self.family['name']}/{self.family['split']}-{n:05d}.jsonl"
            if self.root:
                path = self.root / self.relative
                path.parent.mkdir(exist_ok=True)
                self.handle = path.open("xb")
                self.digest = hashlib.sha256()
            self.family["shards"] += 1
        if self.handle:
            self.handle.write(line)
            self.digest.update(line)
        self.size += len(line)
        self.count += 1
        self.family["bytes"] += len(line)
        self.family["accepted"] += 1


def plan(recipe: dict, checksum: str, dry_run: bool) -> dict:
    sources = {s["id"]: s for s in recipe["sources"]}
    families = {}
    for item in recipe["families"]:
        source = sources[item["source_ids"][0]]
        pinned = bool(source["revision"] and source["license_sha256"])
        families[source["id"]] = {
            "name": item["name"], "license": source["license"], "pinned": pinned,
            "weight": item["weight"], "train_token_target": item["train_token_target"],
            "split": split_for(source, recipe["builder"]["split"]["seed"]) if pinned else None,
            "accepted": 0, "shards": 0, "bytes": 0,
        }
    return {
        "expert": recipe["expert"], "profile": recipe["profile"], "recipe_sha256": checksum,
        "format": "offline_text_jsonl_v1", "dry_run": dry_run, "tokenized": False,
        "all_sources_pinned": all(f["pinned"] for f in families.values()),
        "families": families, "seen": 0, "accepted": 0, "rejected": 0,
        "reasons": Counter(), "shader_languages": Counter(), "splits": Counter(),
    }


def pack_record(raw: bytes | None, sources: dict, builder: dict, report: dict,
                classify: ShaderClassifier, index: Index, writers: dict) -> str | None:
    if raw is None:
        return "oversized_record"
    try:
        row = decode(raw)
    except (ValueError, RecursionError):
        return "invalid_jsonl"
    reason = rejection(row, sources, builder)
    if reason:
        return reason
    text = row["text"]
    normalized = " ".join(words(text))
    if not normalized:
        return "no_words"
    if index.overlap(text):
        return "eval_overlap_13gram"
    digest = hashlib.sha256(normalized.encode()).digest()
    source = sources[row["source_id"]]
    family = report["families"][source["id"]]
    shader = classify(row["source_path"])
    packed = {key: row[key] for key in builder["provenance_fields"]}
    for key in ("notice", "license_text"):
        if key in row:
            packed[key] = row[key]
    packed.update(
        expert=report["expert"], family=family["name"], split=family["split"],
        source_url=source["url"], shader_language=shader, normalized_sha256=digest.hex(),
    )
    line = encode(packed) + b"\n"
    if len(line) > MAX_RECORD:
        return "oversized_output_record"
    if index.duplicate(digest):
        return "duplicate_document"
    writers[source["id"]].add(line)
    report["splits"][family["split"]] += 1
    if shader is not None:
        report["shader_languages"][shader] += 1
    return None


def build(args: argparse.Namespace, expert: str, classify: ShaderClassifier) -> dict:
    recipe, checksum = read_recipe(args.recipe, expert)
    report = plan(recipe, checksum, args.dry_run)
    if args.shard_bytes <= 0:
        raise PackError("shard byte target must be positive")
    if args.dry_run and not args.input and args.eval_reference is None:
        return report
    if not args.input or not args.eval_reference:
        raise PackError("scanning requires --input and --eval-reference")
    if not args.dry_run and (not args.output_dir or not report["all_sources_pinned"]):
        raise PackError("writing requires --output-dir and all revision and license pins")
    inputs = [input_file(path, {".jsonl"}) for path in args.input]
    reference = input_file(args.eval_reference, {".jsonl", ".txt"})
    sources = {s["id"]: s for s in recipe["sources"]}
    with staging(None if args.dry_run else args.output_dir) as root:
        with ExitStack() as stack:
            index = stack.enter_context(index_for(reference))
            report["eval_reference_sha256"] = index.reference_hash.hexdigest()
            catalog = stack.enter_context((root / "shards.jsonl").open("xb")) if root else None
            writers = {}
            for source_id, family in report["families"].items():
                writer = Shards(root, family, catalog, args.shard_bytes)
                stack.callback(writer.close)
                writers[source_id] = writer
            for path in inputs:
                for raw in records(path):
                    report["seen"] += 1
                    reason = pack_record(raw, sources, recipe["builder"], report,
                                         classify, index, writers)
                    if reason:
                        report["reasons"][reason] += 1
                        report["rejected"] += 1
                    else:
                        report["accepted"] += 1
        if root:
            if not report["accepted"]:
                raise PackError("no eligible rows to publish. Inspect with --dry-run")
            (root / "report.json").write_bytes(encode(report) + b"\n")
    return report


def run_cli(expert: str, classify: ShaderClassifier, argv: list[str] | None = None) -> int:
    configs = Path(os.environ.get("ORRERY_WAVE31_CONFIGS", WAVE31))
    parser = argparse.ArgumentParser(
        description=f"Stream offline {expert} candidates to private, untokenized JSONL shards.",
        allow_abbrev=False,
    )
    parser.add_argument("--recipe", type=Path, default=configs / f"{expert.lower()}_recipe_node1.json",
                        help="Wave-31 node1 or bucket JSON recipe (default: sibling node1 recipe)")
    parser.add_argument("--input", "--corpus", type=Path, action="append", default=[],
                        help="candidate JSONL, repeat in deterministic order")
    parser.add_argument("--eval-reference", type=Path, help="held-out JSONL or TXT for 13-word matching")
    parser.add_argument("--output-dir", "--out-dir", type=Path, help="new directory inside this lane")
    parser.add_argument("--shard-bytes", type=int, default=64 * 1024 * 1024,
                        help="soft target in bytes per shard, never splitting a row (default 64 MiB)")
    parser.add_argument("--dry-run", action="store_true",
                        help="plan without input, or scan using temporary indexes without publishing")
    args = parser.parse_args(argv)
    try:
        report = build(args, expert, classify)
    except PackError as exc:
        print(json.dumps({"error": str(exc)}), file=sys.stderr)
        return 2
    except (OSError, sqlite3.Error, ValueError, RecursionError):
        print('{"error":"invalid reference or local input/output failure"}', file=sys.stderr)
        return 2
    print(encode(report).decode())
    return 0


def main(argv: list[str] | None = None) -> int:
    return run_cli("E9", lambda path: None, argv)


if __name__ == "__main__":
    raise SystemExit(main())
