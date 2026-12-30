"""Stream Wave-31 E8 offline_text_jsonl_v1 candidates into private family packs.

Only local, reviewed JSONL exports are inputs. Nothing in a source_path, URL
or manifest is fetched, opened or executed. This stage precedes global MinHash
and tokenization. Run with --help for the command line and see SUMMARY.md.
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
import tomllib
import unicodedata
import uuid
from collections import Counter, deque
from contextlib import ExitStack, closing, contextmanager
from itertools import islice
from pathlib import Path
from typing import BinaryIO, Iterable, Iterator
from urllib.parse import urlsplit


LANE = Path(__file__).resolve().parent
DEFAULT_RECIPE = LANE / "configs" / "wave2_e8_e11" / "e8_recipe_node1.json"
# Both reviewed Wave-31 E8 profiles have this canonical digest after clearing
# deployment locations and operator pins. Changes to *policy* need re-review.
POLICY_SHA256 = "ed85bbf62678738c31345c17c801b9a74639b67a7c4c2f900e3577a701036f73"
MAX_RECORD = 2 * 1024 * 1024
MAX_CONFIG = 4 * 1024 * 1024
MAX_METADATA = 64 * 1024
MODEL_SUFFIXES = {".pt", ".pth", ".gguf", ".safetensors", ".onnx", ".ckpt"}
OPTIONAL_FIELDS = {"license_text", "notice", "license_notice"}
PIN_FIELDS = {"revision": 40, "license_sha256": 64}


class PackError(ValueError):
    """Only fixed, non-sensitive diagnostics may reach the CLI."""


def require(ok: object, reason: str) -> None:
    if not ok:
        raise PackError(reason)


def _unique(pairs: list[tuple]) -> dict:
    result = dict(pairs)
    require(len(result) == len(pairs), "duplicate_json_key")
    return result


def _invalid_number(_: str) -> None:
    raise PackError("invalid_number")


def parse(raw: bytes) -> dict:
    value = json.loads(raw.decode("utf-8"), object_pairs_hook=_unique, parse_constant=_invalid_number)
    require(isinstance(value, dict), "expected_object")
    return value


def serialize(value: dict) -> bytes:
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
                       allow_nan=False) + "\n").encode("utf-8")


def local_path(path: Path, *, output: bool = False) -> Path:
    """Reject network/device paths and link traversal before opening files."""
    raw = str(path).replace("\\", "/")
    require(not raw.startswith("//") and ".." not in path.parts
            and ":" not in raw[len(path.drive):] and (not path.drive or path.is_absolute()),
            "unsafe_path")
    absolute = path.absolute()
    if output:
        require(absolute != LANE and absolute.is_relative_to(LANE), "output_outside_lane")
    for part in (*reversed(absolute.parents), absolute):
        require(not part.is_symlink() and not part.is_junction() and not part.is_reserved(),
                "unsafe_path")
    if output:
        require(not absolute.exists() and absolute.parent.is_dir(), "output_must_be_new")
        require(absolute.resolve().is_relative_to(LANE), "output_outside_lane")
    return absolute


def input_file(path: Path, *extensions: str) -> Path:
    require(path.suffix.lower() in extensions
            and not MODEL_SUFFIXES.intersection(s.lower() for s in path.suffixes),
            "unsupported_input_type")
    path = local_path(path)
    require(path.is_file(), "input_not_regular_file")
    return path


def config(path: Path) -> dict:
    with input_file(path, ".json").open("rb") as stream:
        data = stream.read(MAX_CONFIG + 1)
    require(len(data) <= MAX_CONFIG, "oversized_config")
    return parse(data)


def load_recipe(path: Path, pins_path: Path | None = None) -> dict:
    """Pin sources without loading any Python code from the recipe directory."""
    recipe = config(path)
    pins = config(pins_path) if pins_path else {}
    verify_recipe(recipe, pins)
    return recipe


def verify_recipe(recipe: dict, pins: dict) -> None:
    """Validate all policy fields and merge only matching operator pins."""
    profile, root = recipe.get("profile"), recipe.get("storage_root")
    require(profile in ("node1", "bucket") and isinstance(root, str)
            and re.fullmatch(r"(?:/[A-Za-z0-9_-]+)+", root)
            and (profile != "bucket" or re.fullmatch(r"/bucket/[A-Za-z0-9_-]+", root)),
            "invalid_profile")
    screen(root)
    sources, families = recipe.get("sources"), recipe.get("families")
    require(isinstance(sources, list) and isinstance(families, list)
            and len(sources) == len(families) == 5, "invalid_e8_recipe")
    normalized = dict(recipe, storage_root=None, profile=None, sources=[], families=[])
    for family in families:
        require(isinstance(family, dict) and isinstance(family.get("name"), str)
                and family.get("manifest") == f"{root}/data/{family['name']}/manifest.json",
                "invalid_family")
        normalized["families"].append(dict(family, manifest=None))
    for source in sources:
        require(isinstance(source, dict) and isinstance(source.get("id"), str)
                and PIN_FIELDS.keys() <= source.keys(), "invalid_source")
        override = {}
        if source["id"] in pins:
            override = pins.pop(source["id"])
            require(isinstance(override, dict) and override.keys() == PIN_FIELDS.keys(), "invalid_pins")
        for key, length in PIN_FIELDS.items():
            value = override.get(key, source[key])
            require(source[key] is None or source[key] == value, "conflicting_pins")
            require((value is None and not override)
                    or (isinstance(value, str) and re.fullmatch(f"[0-9a-f]{{{length}}}", value)),
                    "invalid_pins")
            source[key] = value
        normalized["sources"].append(dict(source, revision=None, license_sha256=None))
    require(not pins, "unknown_pin_source")
    canonical = json.dumps(normalized, sort_keys=True, separators=(",", ":"), allow_nan=False)
    require(hashlib.sha256(canonical.encode()).hexdigest() == POLICY_SHA256, "unreviewed_e8_policy")


def lines(stream: BinaryIO) -> Iterator[bytes | None]:
    """One result per physical line. Drain overlong rows without retaining them."""
    while chunk := stream.readline(MAX_RECORD + 1):
        if len(chunk) <= MAX_RECORD:
            yield chunk
            continue
        while chunk and not chunk.endswith(b"\n"):
            chunk = stream.readline(65536)
        yield None


def candidates(paths: Iterable[Path]) -> Iterator[bytes | None]:
    for path in paths:
        with input_file(path, ".jsonl").open("rb") as stream:
            yield from lines(stream)


def words(text: str) -> Iterator[str]:
    normalized = unicodedata.normalize("NFKC", text).casefold()
    for match in re.finditer(r"\w+", normalized):
        yield match[0]


def grams(tokens: Iterable[str]) -> Iterator[bytes]:
    window: deque[str] = deque(maxlen=13)
    for word in tokens:
        window.append(word)
        if len(window) == 13:
            yield hashlib.sha256(" ".join(window).encode()).digest()


def eval_grams(path: Path, digest) -> Iterator[tuple[bytes]]:
    """Text references span lines. JSONL references never span documents."""
    with input_file(path, ".jsonl", ".txt").open("rb") as stream:
        def records() -> Iterator[bytes]:
            for line in lines(stream):
                require(line is not None and b"\0" not in line, "invalid_eval_reference")
                digest.update(line)
                if line.strip():
                    yield line

        if path.suffix.lower() == ".txt":
            tokens = (w for line in records() for w in words(line.decode("utf-8")))
            for gram in grams(tokens):
                yield (gram,)
        else:
            for line in records():
                text = parse(line).get("text")
                require(isinstance(text, str) and text.strip() and "\0" not in text,
                        "invalid_eval_reference")
                text.encode("utf-8", "strict")
                for gram in grams(words(text)):
                    yield (gram,)


class Index:
    """Disk-backed digests keep memory independent of corpus and reference sizes."""

    def __init__(self, db: sqlite3.Connection, reference: Path):
        self.db = db
        db.executescript("""
            PRAGMA mmap_size=0;
            PRAGMA cache_size=-8192;
            PRAGMA journal_mode=OFF;
            PRAGMA synchronous=OFF;
            CREATE TABLE heldout (digest BLOB PRIMARY KEY) WITHOUT ROWID;
            CREATE TABLE seen (digest BLOB PRIMARY KEY) WITHOUT ROWID;
        """)
        digest = hashlib.sha256()
        db.executemany("INSERT OR IGNORE INTO heldout VALUES (?)", eval_grams(reference, digest))
        require(db.execute("SELECT 1 FROM heldout LIMIT 1").fetchone(), "no_eval_13grams")
        self.eval_sha256 = digest.hexdigest()

    def admit(self, text: str) -> None:
        digest = hashlib.sha256()

        def hashed_words() -> Iterator[str]:
            for i, word in enumerate(words(text)):
                if i:
                    digest.update(b" ")
                digest.update(word.encode())
                yield word

        stream = grams(hashed_words())
        while batch := list(islice(stream, 128)):
            marks = ",".join("?" for _ in batch)
            hit = self.db.execute(f"SELECT 1 FROM heldout WHERE digest IN ({marks}) LIMIT 1", batch)
            require(not hit.fetchone(), "eval_overlap_13gram")
        require(digest.digest() != hashlib.sha256().digest(), "empty_text")
        inserted = self.db.execute("INSERT OR IGNORE INTO seen VALUES (?)", (digest.digest(),))
        require(inserted.rowcount == 1, "duplicate_document")


# Fixed patterns return reasons only. Scan decoded fields, including attribution
# and notices. Do not rewrite a document to remove only the suspicious fragment.
CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f\u200b-\u200f\u202a-\u202e\u2060-\u206f\ufeff]")
COPYLEFT = re.compile(
    r"(?<![a-z0-9])(?:[al]?gpl|mpl|epl|eupl|cddl|sspl|osl|ms-rl|gfdl)(?:v?\d|(?![a-z0-9]))"
    r"|\b(?:gnu\s+)?(?:(?:lesser|affero|library)\s+)?general\s+public\s+licen[cs]e"
    r"|\b(?:mozilla|eclipse|european union|server side)\s+public\s+licen[cs]e"
    r"|\bcreative commons.{0,60}(?:sharealike|share.alike|noncommercial|noderivatives)"
    r"|\bcc[- ](?:by[- ])?(?:sa|nc|nd)\b|\bcopyleft\b|\bproprietary licen[cs]e\b"
    r"|\b(?:non[- ]commercial (?:use|licen[cs]e)|source.available licen[cs]e)\b", re.I)
SECRET = re.compile(
    r"-----\s*begin [a-z0-9 -]{0,60}private key(?: block)?\s*-----"
    r"|(?<![a-z0-9])(?:password|passwd|pwd|api[_-]?key|(?:access|auth|refresh|session)[_-]?token"
    r"|token|secret|client[_-]?secret|(?:secret|private)[_-]?(?:access[_-]?)?key|authorization)"
    r"""["']?\s*(?::=|=|:)\s*["']?[^\s"',;}{]{4,}"""
    r"|\bbearer\s+[a-z0-9+/_.=-]{10,}"
    r"|(?<![a-z0-9])(?:hf_[a-z0-9]{20,}|gh[pousr]_[a-z0-9_]{20,}|github_pat_[a-z0-9_]{20,}"
    r"|(?:akia|asia)[a-z0-9]{16}|sk-[a-z0-9_-]{20,}|xox[baprs]-[a-z0-9-]{10,}"
    r"|aiza[a-z0-9_-]{30,}|eyj[a-z0-9_-]{6,}\.[a-z0-9_-]{6,}\.[a-z0-9_-]{6,})"
    r"|://[^/\s@]+@|\b(?:credential|password)[-_ ]dumps?\b", re.I)
PRIVATE = re.compile(
    r"(?<![a-z0-9])[a-z]:[\\/]|\\\\[^\\\s]+\\|/(?:home|users|root)/|file://"
    r"|\b(?:10(?:\.\d{1,3}){3}|192\.168(?:\.\d{1,3}){2}|172\.(?:1[6-9]|2\d|3[01])(?:\.\d{1,3}){2})\b"
    r"|\b[a-z0-9-]{1,63}\.(?:internal|local|lan)\b"
    r"|[a-z0-9.!#$%&'*+/=?^\x60_{|}~-]{1,128}@[a-z0-9.-]{1,255}\.[a-z]{2,}\b", re.I)
BLOB = re.compile(
    r"[a-z0-9+/=_-]{256}|[0-9a-f]{128}|(?:\\x[0-9a-f]{2}[\s,]*){8}"
    r"|(?:0x[0-9a-f]{2}\s*,\s*){12}|(?:[a-z0-9+/]{60,80}\r?\n){3}"
    r"|data:[^,\s]{0,80};base64,|-----begin (?:pgp message|certificate)-----", re.I)
UNSAFE = re.compile(
    r"cryptanalys|cryptanalytic|(?:cryptographic|encryption|auth(?:entication)?|signature)[-_ ]+(?:protection[-_ ]+)?bypass"
    r"|bypass(?:ing)?[-_ ]+(?:cryptographic|encryption|authentication)"
    r"|(?:exploit|malware|weaponized|ransomware)[-_ ]*(?:code|payload|sample|kit|poc)"
    r"|(?:proof[-_ ]of[-_ ]concept|poc)[-_ :]*(?:exploit|payload|code)"
    r"|(?:reverse|bind|web)[-_ ]*shell|shellcode|meterpreter|mimikatz|keylogger"
    r"|(?:payload|exploit|dropper|malware|ransomware|backdoor|poc)s?(?![a-z])(?=[._/\\-]|[ \t]*[=:])"
    r"|\b(?:weaponized|ransomware|droppers?|botnets?|trojans?|backdoors?|rootkits?)\b"
    r"|\b(?:exploit|malicious|encoded|binary|executable)[-_ ]+payloads?\b"
    r"|\b(?:powershell|pwsh)(?:\.exe)?\s+-(?:e|enc|encodedcommand)\b"
    r"|/dev/(?:tcp|udp)/|(?:curl|wget)\b[^\n|]{0,512}\|\s*(?:ba)?sh\b"
    r"|(?:exec|eval)\s*\(\s*(?:base64|atob|b64decode)|\bfrombase64string\s*\("
    r"|<\|(?:file_sep|im_start|im_end|fim_\w+|repo_name)\|>|<(?:bos|eos)>", re.I)
TOPIC = re.compile(
    r"\b(?:appsec|application security|secur(?:ity|e|ely)|defensive|hardening|threat[- ]modell?ing"
    r"|threat[- ]models?|trust boundar(?:y|ies)|stride|least privilege|attack surface|mitigations?"
    r"|remediat(?:e|ed|ion)|advisory|vulnerabilit(?:y|ies)|cve(?:-\d{4}-\d{4,})?|cwe-\d+|rustsec-\d+"
    r"|audit(?:s|ing|ed)?|supply[- ]chain|sbom|slsa|dependency pinning|code signing"
    r"|crypto(?:graph(?:y|ic|ically))?|openssl|tls|x509|aes|aead|hmac|hkdf|signatures?"
    r"|certificates?|encrypt(?:ed|ion)?|decrypt(?:ed|ion)?|key management|key rotation"
    r"|authenticat(?:e|ed|ion)|authori[sz]ation|access control|input validation|saniti[sz]ation"
    r"|memory safety|buffer overflow|parameterized quer(?:y|ies)|injection prevention"
    r"|fuzz(?:ing|er|ers)?|oss-fuzz|sanitizers?)\b", re.I)


def screen(value: str) -> str:
    require(not CONTROL.search(value), "unsafe_control")
    normalized = unicodedata.normalize("NFKC", value)
    for pattern, reason in ((BLOB, "binary_or_encoded"), (COPYLEFT, "license_conflict"),
                            (SECRET, "secret"), (PRIVATE, "private_data"),
                            (UNSAFE, "excluded_content")):
        require(not pattern.search(normalized), reason)
    return normalized


def check_path(name: str, source: dict, builder: dict) -> None:
    # Parse metadata as text. pathlib interns unique path components on 3.12.
    require(len(name) <= 1024 and name == unicodedata.normalize("NFKC", name)
            and not re.search(r'[\\:%?*<>"|\s]', name), "unsafe_source_path")
    parts = name.split("/")
    suffixes = ["." + s for s in parts[-1].lower().split(".")[1:]]
    require(all(part and not part.startswith(".") and not part.endswith(".")
                and part.casefold() not in builder["exclude_components"] for part in parts)
            and suffixes and suffixes[-1] in builder["allowed_text_extensions"]
            and not MODEL_SUFFIXES.intersection(suffixes),
            "unsafe_source_path")
    require(any(fnmatch.fnmatchcase(name, pat) for pat in source["include_globs"])
            and not any(fnmatch.fnmatchcase("x/" + name.casefold(), pat.casefold())
                        for pat in source["exclude_globs"]), "excluded_source_path")


def check_spdx(text: str, license_id: str, allowed: list[str]) -> None:
    for match in re.finditer(r"SPDX-License-Identifier[ \t]*:[ \t]*([^\r\n]*)", text, re.I):
        header = match[1].strip().removesuffix("*/").removesuffix("-->").strip()
        # Only an unambiguous single license or approved alternatives.
        if header.startswith("(") and header.endswith(")"):
            header = header[1:-1]
        parts = header.split()
        choices = parts[::2]
        require(len(parts) % 2 and all(op == "OR" for op in parts[1::2])
                and license_id in choices and all(choice in allowed for choice in choices),
                "license_conflict")


def rustsec(text: str, license_id: str, attribution: str) -> None:
    # Parse advisory metadata, leaving prose outside the TOML fence untouched.
    fence = re.search(r"^[ \t]*\x60{3}toml[ \t]*\r?$", text, re.I | re.M)
    if fence:
        rest = text[fence.end():]
        close = re.search(r"^[ \t]*\x60{3}[ \t]*\r?$", rest, re.M)
        require(close, "invalid_rustsec")
        text = rest[:close.start()]
    try:
        advisory = tomllib.loads(text).get("advisory")
    except (ValueError, RecursionError, OverflowError):
        raise PackError("invalid_rustsec") from None
    require(isinstance(advisory, dict), "invalid_rustsec")
    require(advisory.get("license", "CC0-1.0") == license_id, "license_conflict")
    if license_id == "CC-BY-4.0":
        url = advisory.get("url")
        require(isinstance(url, str) and url.startswith("https://") and not re.search(r"\s", url)
                and urlsplit(url).hostname and not urlsplit(url).username
                and any(link.strip("<>()[]\"'.,;") == url for link in attribution.split()),
                "missing_cc_by_link")


def validate(row: dict, sources: dict, builder: dict) -> None:
    required = set(builder["provenance_fields"])
    require(required <= row.keys() <= required | OPTIONAL_FIELDS, "invalid_fields")
    for key, value in row.items():
        if key == "file_license_evidence":
            continue
        require(isinstance(value, str) and value.strip(), "invalid_field")
        limit = builder["max_document_bytes"] if key == "text" else MAX_METADATA
        require(len(value.encode("utf-8")) <= limit, "oversized_field")
    source = sources.get(row["source_id"])
    require(source, "unknown_source")
    require(source["revision"] and source["license_sha256"], "unpinned_source")
    require(row["source_revision"] == source["revision"], "revision_mismatch")
    license_id = row["license"]
    allowed = source["license"]
    if isinstance(allowed, str):
        allowed = [allowed]
    require(license_id in allowed and license_id in builder["permitted_licenses"],
            "disallowed_license")
    evidence = row["file_license_evidence"]
    require(isinstance(evidence, dict) and evidence.keys() == {"license", "license_sha256", "reviewed"}
            and evidence["license"] == license_id and evidence["reviewed"] is True
            and evidence["license_sha256"] == source["license_sha256"], "invalid_evidence")
    check_path(row["source_path"], source, builder)
    for field in ("source_path", "attribution", "text", *sorted(OPTIONAL_FIELDS & row.keys())):
        normalized = screen(row[field])
        check_spdx(normalized, license_id, allowed)
    if source["id"] == "rustsec/advisory-db":
        rustsec(row["text"], license_id, row["attribution"])
    require(TOPIC.search(row["text"]), "off_topic")


def split_for(source: dict, seed: int) -> str:
    """Keep a whole (repository, revision) in one deterministic 1% bucket."""
    key = f"{seed}\0{source['id']}\0{source['revision']}".encode()
    return "val" if int.from_bytes(hashlib.sha256(key).digest(), "big") % 100 == 0 else "train"


class Family:
    """A single open shard per family, with the same byte accounting in dry runs."""

    def __init__(self, family: dict, source: dict, seed: int, root: Path | None, stack: ExitStack):
        self.family = family
        self.source = source
        self.split = split_for(source, seed) if source["revision"] else None
        self.root = root
        self.shards = self.docs = self.size = self.count = 0
        self.handle = None
        stack.callback(self.close)

    def close(self) -> None:
        if self.handle is not None:
            self.handle.close()
            self.handle = None

    def append(self, data: bytes, writer: Writer) -> None:
        if self.count and (self.size + len(data) > writer.shard_bytes or self.count == 1_000_000):
            self.finish(writer)
        if not self.count:
            self.filename = f"{self.family['name']}/{self.split}-{self.shards:05d}.jsonl"
            self.digest = hashlib.sha256()
            if self.root is not None:
                path = self.root / self.filename
                path.parent.mkdir(exist_ok=True)
                self.handle = path.open("xb")
        if self.handle is not None:
            self.handle.write(data)
        self.digest.update(data)
        self.size += len(data)
        self.count += 1
        self.docs += 1

    def finish(self, writer: Writer) -> None:
        if not self.count:
            return
        self.close()
        writer.index({
            "family": self.family["name"], "split": self.split, "filename": self.filename,
            "num_documents": self.count, "num_bytes": self.size, "sha256": self.digest.hexdigest(),
        })
        self.shards += 1
        self.size = self.count = 0

    def summary(self) -> dict:
        return {"source_id": self.source["id"], "revision": self.source["revision"],
                "license_sha256": self.source["license_sha256"],
                "weight": f"{self.family['weight']:.6f}", "split": self.split,
                "train_token_target": self.family["train_token_target"],
                "documents": self.docs, "shards": self.shards}


class Writer:
    """Stream the shard index too, so metadata does not grow with the input."""

    def __init__(self, recipe: dict, root: Path | None, shard_bytes: int, stack: ExitStack):
        self.shard_bytes = shard_bytes
        self.digest = hashlib.sha256()
        self.handle = stack.enter_context((root / "shards.jsonl").open("xb")) if root else None
        seed = recipe["builder"]["split"]["seed"]
        self.families = {
            s["id"]: Family(f, s, seed, root, stack)
            for f, s in zip(recipe["families"], recipe["sources"], strict=True)
        }

    def index(self, entry: dict) -> None:
        data = serialize(entry)
        self.digest.update(data)
        if self.handle is not None:
            self.handle.write(data)

    def finish(self) -> dict:
        for family in self.families.values():
            family.finish(self)
        return {
            "families": {f.family["name"]: f.summary() for f in self.families.values()},
            "shard_index": {"filename": "shards.jsonl", "sha256": self.digest.hexdigest()},
        }


@contextmanager
def scratch(parent: Path) -> Iterator[Path]:
    # Inherit the lane ACL on Windows. Never reuse a directory or follow a
    # caller-supplied cleanup target. This also contains SQLite scratch files.
    path = parent / (".e8-" + uuid.uuid4().hex)
    path.mkdir(mode=0o777 if os.name == "nt" else 0o700)
    try:
        yield path
    finally:
        shutil.rmtree(path)


def pack(recipe: dict, inputs: list[Path], reference: Path, output: Path | None,
         max_docs: int | None, shard_bytes: int) -> dict:
    """Stage accepted JSONL atomically. output=None previews the identical stream."""
    verify_recipe(recipe, {})
    require(inputs and (max_docs is None or max_docs > 0) and shard_bytes > 0, "invalid_limits")
    sources = {s["id"]: s for s in recipe["sources"]}
    missing = [name for name, s in sources.items() if not all(s[k] for k in PIN_FIELDS)]
    if output is not None:
        require(not missing, "pins_required_for_all_sources")
        output = local_path(output, output=True)
    builder = recipe["builder"]
    rejected = Counter()
    scanned = accepted = 0
    with scratch(output.parent if output else LANE) as tmp:
        stage = tmp / "packs" if output else None
        if stage:
            stage.mkdir()
        with ExitStack() as stack:
            db = stack.enter_context(closing(sqlite3.connect(tmp / "index.sqlite")))
            index = Index(db, reference)
            writer = Writer(recipe, stage, shard_bytes, stack)
            rows = stack.enter_context(closing(candidates(inputs)))
            for raw in islice(rows, max_docs):
                scanned += 1
                try:
                    require(raw is not None, "oversized_record")
                    row = parse(raw)
                    validate(row, sources, builder)
                    data = serialize(row)
                    require(len(data) <= MAX_RECORD, "oversized_record")
                    index.admit(row["text"])
                except PackError as exc:
                    rejected[str(exc)] += 1
                    continue
                except (ValueError, RecursionError, OverflowError):
                    rejected["malformed_record"] += 1
                    continue
                writer.families[row["source_id"]].append(data, writer)
                accepted += 1
            report = {
                "expert": "E8", "profile": recipe["profile"],
                "format": builder["implementation_contract"], "policy_sha256": POLICY_SHA256,
                "publication": builder["publication"], "dry_run": stage is None,
                "complete": False, "tokenized": False,
                "pending_gates": ["cross_expert_global_index", "minhash", "tokenizer_sha256",
                                  "file_sep_framing", "tokenized_manifest_verification"],
                "missing_pins": missing, "eval_sha256": index.eval_sha256,
                "split": builder["split"], "document_framing": builder["document_framing"],
                "max_docs": max_docs, "limit_reached": scanned == max_docs,
                "shard_bytes_target": shard_bytes, "scanned": scanned, "accepted": accepted,
                "rejected": scanned - accepted, "rejection_counts": dict(rejected),
                **writer.finish(),
            }
        if stage and accepted:
            (stage / "pack_manifest.json").write_bytes(serialize(report))
            require(not output.exists(), "output_must_be_new")
            stage.rename(output)
    return report


class Parser(argparse.ArgumentParser):
    def error(self, message: str) -> None:
        # argparse can otherwise echo sensitive command-line arguments.
        self.print_usage(sys.stderr)
        self.exit(2, "Invalid arguments. See --help.\n")


def positive(value: str) -> int:
    n = int(value)
    require(0 < n <= sys.maxsize, "invalid_limit")
    return n


def arguments(argv: list[str] | None) -> argparse.Namespace:
    parser = Parser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--recipe", type=Path, default=DEFAULT_RECIPE, help="Wave-31 E8 JSON recipe")
    parser.add_argument("--pins", type=Path, help="JSON source_id to revision and license_sha256")
    parser.add_argument("--input", "--corpus", nargs="+", action="extend", type=Path,
                        help="local candidate JSONL files in processing order")
    parser.add_argument("--eval-reference", type=Path, help="held-out .jsonl or .txt, at least 13 words")
    parser.add_argument("--output-dir", "--output", type=Path, help="new directory within this lane")
    parser.add_argument("--dry-run", action="store_true",
                        help="preview without output, or check recipe pins alone without --input")
    parser.add_argument("--max-docs", type=positive, help="limit input records examined, including rejects")
    parser.add_argument("--shard-bytes", type=positive, default=64 * 1024 * 1024,
                        help="soft byte target per JSONL shard, never split a document (default 64 MiB)")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = arguments(argv)
    try:
        recipe = load_recipe(args.recipe, args.pins)
        if args.dry_run and not args.input and not args.eval_reference and args.max_docs is None:
            missing = [s["id"] for s in recipe["sources"] if not all(s[k] for k in PIN_FIELDS)]
            report = {"expert": "E8", "profile": recipe["profile"], "dry_run": True,
                      "recipe_only": True, "missing_pins": missing, "scanned": 0, "accepted": 0}
        else:
            require(args.input and args.eval_reference, "input_and_eval_reference_required")
            require(args.dry_run or args.output_dir, "output_dir_required")
            report = pack(recipe, args.input, args.eval_reference,
                          None if args.dry_run else args.output_dir, args.max_docs, args.shard_bytes)
        print(json.dumps(report, sort_keys=True))
        return 0 if args.dry_run or report["accepted"] else 1
    except PackError as exc:
        reason = str(exc)
    except (ValueError, RecursionError, OverflowError):
        reason = "invalid_config_or_reference"
    except (OSError, sqlite3.Error):
        reason = "local_io_error"
    print(json.dumps({"error": reason}), file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
